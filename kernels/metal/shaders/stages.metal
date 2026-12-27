// The float stages, one simdgroup a row or one thread a value, and the integer GEMM without Metal 4.
// A kernel marked [32 a group] runs in threadgroups of one simdgroup of 32 threads.

// ---- normalisation ---- [32 a group], one group a row

// out[t] = w * x[t] / sqrt(mean(x[t]^2) + eps) (+ res[t]). out may be x or res.
template <typename E>
kernel void rmsnorm(device const E* x [[buffer(0)]], device const float* w [[buffer(1)]], device const E* res [[buffer(2)]], device E* out [[buffer(3)]],
                    constant NormP& p [[buffer(4)]], uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    const uint b = t * p.cols;
    float s = 0;
    for (uint k = l; k < p.cols; k += 32) { const float v = float(x[b + k]); s += v * v; }
    const float r = 1.0f / sqrt(simd_sum(s) / float(p.cols) + p.eps);
    for (uint k = l; k < p.cols; k += 32) {
        float v = w[k] * (float(x[b + k]) * r);
        if (p.has_res) v += float(res[b + k]);
        out[b + k] = E(v);
    }
}
BOTH(rmsnorm)

// out[t] = w * (x[t] - mean) / sqrt(var + eps) + bias. out may be x.
template <typename E>
kernel void layernorm(device const E* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* bias [[buffer(2)]], device E* out [[buffer(3)]],
                      constant NormP& p [[buffer(4)]], uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    const uint b = t * p.cols;
    float s = 0;
    for (uint k = l; k < p.cols; k += 32) s += float(x[b + k]);
    const float mean = simd_sum(s) / float(p.cols);
    s = 0;
    for (uint k = l; k < p.cols; k += 32) { const float v = float(x[b + k]) - mean; s += v * v; }
    const float r = 1.0f / sqrt(simd_sum(s) / float(p.cols) + p.eps);
    for (uint k = l; k < p.cols; k += 32) out[b + k] = E(w[k] * ((float(x[b + k]) - mean) * r) + bias[k]);
}
BOTH(layernorm)

// ---- the quantizer ---- [32 a group]

// step[t] = alpha * max(sqrt(mean(x[t]^2)), 1e-12): the rotation is orthonormal, so x has the mean square of its rotation.
template <typename E>
kernel void rowstep(device const E* x [[buffer(0)]], device float* step_ [[buffer(1)]], constant QuantP& p [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                    uint l [[thread_index_in_simdgroup]]) {
    const uint b = t * p.cols;
    float s = 0;
    for (uint k = l; k < p.cols; k += 32) { const float v = float(x[b + k]); s += v * v; }
    s = simd_sum(s);
    if (l == 0) step_[t] = p.alpha * max(sqrt(s / float(p.cols)), 1e-12f);
}
BOTH(rowstep)

// One group a block of 128: four values a thread, the Hadamard butterflies of the two lowest index bits inside a
// thread and of the other five between threads. Then round half to even and clamp.
template <typename E>
kernel void quant(device const vec<E, 4>* x [[buffer(0)]], device const char4* signs [[buffer(1)]], device const float* step_ [[buffer(2)]], device char4* codes [[buffer(3)]],
                  constant QuantP& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    const uint at = g.y * (p.cols / 4) + g.x * 32 + l;
    float4 v = float4(x[at]) * float4(signs[g.x * 32 + l]);
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    for (uint b = 1; b < 32; b <<= 1) {
        const float4 o = simd_shuffle(v, ushort(l ^ b));
        v = (l & b) ? o - v : v + o;
    }
    codes[at] = char4(clamp(rint(v * 0.08838834764831845f / step_[g.y]), p.lo, p.hi)); // 1 / sqrt(128)
}
BOTH(quant)

// ---- the integer GEMM on simdgroup matrices, for a system without Metal 4 tensor operations ----
// A product of two int8 codes is at most 2^14 in size, so 1,024 of them sum exactly in float32's 24-bit significand:
// the partial sums go to int32 every 1,024 columns. A group is four simdgroups side by side along the outputs, which
// share 32 activation rows; each owns 32 x 16 sums. SEL 1: every width is a multiple of 4 and is loaded four at a time.
constant int RT = 4, RO = 2, NS = 4;
constant uint KB = 32;

inline void load_codes(device const char* src, threadgroup float* dst, uint rows, uint row0, uint n, uint K, uint k, uint first, uint every) {
    if (SEL == 1) {
        for (uint e = first; e < rows * KB / 4; e += every) {
            const uint r = row0 + e / (KB / 4), c = k + 4 * (e % (KB / 4));
            ((threadgroup float4*) dst)[e] = r < n && c < K ? float4(*(device const char4*) (src + r * K + c)) : float4(0);
        }
    } else {
        for (uint e = first; e < rows * KB; e += every) {
            const uint r = row0 + e / KB, c = k + e % KB;
            dst[e] = r < n && c < K ? float(src[r * K + c]) : 0.0f;
        }
    }
}

template <typename Sink>
inline void gemm_simdmat(device const char* a, device const char* w, constant GemmP& p, threadgroup float* ta, threadgroup float* tw, uint2 g, uint sg, uint sl, uint l, Sink sink) {
    const uint t0 = g.y * RT * 8, o0 = g.x * RO * 8 * NS + sg * RO * 8;
    threadgroup float* mw = tw + sg * RO * 8 * KB;
    simdgroup_float8x8 acc[RT][RO];
    int total[2 * RT * RO];
    for (int i = 0; i < 2 * RT * RO; i++) total[i] = 0;
    for (int i = 0; i < RT; i++) for (int j = 0; j < RO; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < p.K; k += KB) {
        load_codes(a, ta, RT * 8, t0, p.T, p.K, k, l, NS * 32);
        load_codes(w, mw, RO * 8, o0, p.O, p.K, k, sl, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < KB; q += 8) {
            simdgroup_float8x8 A[RT], W[RO];
            for (int i = 0; i < RT; i++) simdgroup_load(A[i], ta + i * 8 * KB + q, KB);
            for (int j = 0; j < RO; j++) simdgroup_load(W[j], mw + j * 8 * KB + q, KB, ulong2(0, 0), true);
            for (int i = 0; i < RT; i++) for (int j = 0; j < RO; j++) simdgroup_multiply_accumulate(acc[i][j], A[i], W[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (((k + KB) & 1023) == 0 || k + KB >= p.K) {
            for (int i = 0; i < RT; i++)
                for (int j = 0; j < RO; j++) {
                    simdgroup_store(acc[i][j], mw, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint h = 0; h < 2; h++) total[2 * (i * RO + j) + h] += int(mw[32 * h + sl]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
        }
    }
    for (int i = 0; i < RT; i++)
        for (int j = 0; j < RO; j++)
            for (uint h = 0; h < 2; h++) {
                const uint e = 32 * h + sl, t = t0 + i * 8 + e / 8, o = o0 + j * 8 + e % 8;
                if (t < p.T && o < p.O) sink(t, o, total[2 * (i * RO + j) + h]);
            }
}
template <typename E> struct Scaled {
    device E* c; device const float* step_; device const float* scale; uint O;
    void operator()(uint t, uint o, int v) const { c[t * O + o] = E(float(v) * (step_[t] * scale[o])); }
};
struct Raw {
    device int* c; uint O;
    void operator()(uint t, uint o, int v) const { c[t * O + o] = v; }
};
template <typename E>
kernel void gemm_simd(device const char* a [[buffer(0)]], device const char* w [[buffer(1)]], device const float* step_ [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device E* c [[buffer(4)]], constant GemmP& p [[buffer(5)]], threadgroup float* ta [[threadgroup(0)]], threadgroup float* tw [[threadgroup(1)]],
                      uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]], uint l [[thread_index_in_threadgroup]]) {
    gemm_simdmat(a, w, p, ta, tw, g, sg, sl, l, Scaled<E>{c, step_, scale, p.O});
}
BOTH(gemm_simd)
kernel void gemm_simd_i32(device const char* a [[buffer(0)]], device const char* w [[buffer(1)]], device int* c [[buffer(4)]], constant GemmP& p [[buffer(5)]],
                          threadgroup float* ta [[threadgroup(0)]], threadgroup float* tw [[threadgroup(1)]], uint2 g [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]], uint l [[thread_index_in_threadgroup]]) {
    gemm_simdmat(a, w, p, ta, tw, g, sg, sl, l, Raw{c, p.O});
}

// ---- rows ---- one thread a value, grid [cols, rows]

// out[r] = table[ids[r]]; SEL: the table's type
template <typename E>
kernel void embed(device const void* table [[buffer(0)]], device const int* ids [[buffer(1)]], device E* out [[buffer(2)]], constant RowsP& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    out[g.y * p.cols + g.x] = E(constant_at(table, uint(ids[g.y]) * p.cols + g.x));
}
BOTH(embed)
template <typename E>
kernel void gather(device const E* x [[buffer(0)]], device const int* rows [[buffer(1)]], device E* out [[buffer(2)]], constant RowsP& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    out[g.y * p.cols + g.x] = x[uint(rows[g.y]) * p.cols + g.x];
}
BOTH(gather)
template <typename ES, typename E>
kernel void scatter(device const ES* x [[buffer(0)]], device const int* rows [[buffer(1)]], device E* out [[buffer(2)]], constant RowsP& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    out[uint(rows[g.y]) * p.cols + g.x] = E(x[g.y * p.cols + g.x]);
}
template [[host_name("scatter_h")]] kernel decltype(scatter<half, half>) scatter<half, half>;
template [[host_name("scatter_f")]] kernel decltype(scatter<float, float>) scatter<float, float>;
template [[host_name("scatter_f_h")]] kernel decltype(scatter<float, half>) scatter<float, half>;

// ---- element by element ---- one thread a value

// SEL: 0 x + y, 1 x * sigmoid(y), 2 silu(x), 3 gelu(x), 4 x, 5 the tanh form of gelu(x)
template <typename E>
kernel void elementwise(device const E* x [[buffer(0)]], device const E* y [[buffer(1)]], device E* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float v = float(x[i]);
    if (SEL == 0) out[i] = E(v + float(y[i]));
    else if (SEL == 1) out[i] = E(v * sigmoid(float(y[i])));
    else if (SEL == 2) out[i] = E(v * sigmoid(v));
    else if (SEL == 3) out[i] = E(gelu(v));
    else if (SEL == 5) out[i] = E(v * 0.5f * (1.0f + tanh(clamp(0.79788456080286535588f * (v + 0.044715f * v * v * v), -20.0f, 20.0f))));
    else out[i] = x[i];
}
BOTH(elementwise)

// x [T, 2n] -> out [T, n]: silu(first half) * second half
template <typename E>
kernel void swiglu(device const E* x [[buffer(0)]], device E* out [[buffer(1)]], constant RowsP& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    const uint b = g.y * 2 * p.cols + g.x;
    const float a = float(x[b]);
    out[g.y * p.cols + g.x] = E(a * sigmoid(a) * float(x[b + p.cols]));
}
BOTH(swiglu)

// v = x + bias, then SEL: GLINT_ACT_NONE 0, RELU 1, GELU 2, GEGLU 3
template <typename E>
kernel void activate(device const E* x [[buffer(0)]], device const float* bias [[buffer(1)]], device E* out [[buffer(2)]], constant ActP& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint b = g.y * p.cols;
    float v = float(x[b + g.x]);
    if (p.has_bias) v += bias[g.x];
    if (SEL == 1) v = max(v, 0.0f);
    if (SEL == 2 || SEL == 3) v = gelu(v);
    if (SEL == 3) {
        float u = float(x[b + p.n + g.x]);
        if (p.has_bias) u += bias[p.n + g.x];
        v *= u;
    }
    out[g.y * p.n + g.x] = E(v);
}
BOTH(activate)

// ---- convolutions ---- one thread a value

// x [T, 3C] = B, C, X: out[t][c] = C[t][c] * sum_i kernel[c][i] * (B * X)[row of tap i][c]. Tap i of row t is row
// t - (K - 1) + i, or src[t][i] where a table is given (a branched sequence); a negative row counts as 0.
template <typename E>
kernel void conv_gate(device const E* x [[buffer(0)]], device const float* kern [[buffer(1)]], device const int* src [[buffer(2)]], device E* out [[buffer(3)]],
                      constant ConvP& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, w = 3 * p.C;
    float s = 0;
    for (uint i = 0; i < p.K; i++) {
        const int r = p.has_table ? src[g.y * p.K + i] : int(g.y + i) - int(p.K - 1);
        if (r >= 0) s += kern[c * p.K + i] * (float(x[uint(r) * w + c]) * float(x[uint(r) * w + 2 * p.C + c]));
    }
    out[g.y * p.C + c] = E(s * float(x[g.y * w + p.C + c]));
}
BOTH(conv_gate)

// The gated 2-D convolution over one frame, rows in merge-block order.
template <typename E>
kernel void conv2d_gate(device const E* x [[buffer(0)]], device const float* kern [[buffer(1)]], device E* out [[buffer(2)]], constant Conv2dP& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y, w = 3 * p.C, m = p.m, across = p.W / m, block = r / (m * m), in = r % (m * m);
    const int y = int((block / across) * m + in / m), xx = int((block % across) * m + in % m), h = int(p.K / 2);
    float s = 0;
    for (uint i = 0; i < p.K; i++) {
        const int yy = y + int(i) - h;
        if (yy < 0 || yy >= int(p.H)) continue;
        for (uint j = 0; j < p.K; j++) {
            const int xj = xx + int(j) - h;
            if (xj < 0 || xj >= int(p.W)) continue;
            const uint uy = uint(yy), ux = uint(xj), q = ((uy / m) * across + ux / m) * m * m + (uy % m) * m + ux % m;
            s += kern[(c * p.K + i) * p.K + j] * (float(x[q * w + c]) * float(x[q * w + 2 * p.C + c]));
        }
    }
    out[r * p.C + c] = E(s * float(x[r * w + p.C + c]));
}
BOTH(conv2d_gate)

// The plain depthwise 2-D convolution with a stride and a bias, rows in raster order.
template <typename E>
kernel void conv2d_depthwise(device const E* x [[buffer(0)]], device const float* kern [[buffer(1)]], device const float* bias [[buffer(2)]], device E* out [[buffer(3)]],
                             constant Conv2dP& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x;
    const int y = int(g.y / p.OW * p.stride), xx = int(g.y % p.OW * p.stride), h = int(p.K / 2);
    float s = 0;
    for (uint i = 0; i < p.K; i++) {
        const int yy = y + int(i) - h;
        if (yy < 0 || yy >= int(p.H)) continue;
        for (uint j = 0; j < p.K; j++) {
            const int xj = xx + int(j) - h;
            if (xj < 0 || xj >= int(p.W)) continue;
            s += kern[(c * p.K + i) * p.K + j] * float(x[(uint(yy) * p.W + uint(xj)) * p.C + c]);
        }
    }
    out[g.y * p.C + c] = E(s + bias[c]);
}
BOTH(conv2d_depthwise)

// ---- float products ----

// out[t][o] = dot(x[t], w[o]) (+ bias[o]), one group a value. [32 a group]. SEL: the weight's type.
template <typename E>
kernel void linear(device const E* x [[buffer(0)]], device const void* w [[buffer(1)]], device const float* bias [[buffer(2)]], device E* out [[buffer(3)]],
                   constant LinearP& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    float s = 0;
    for (uint k = l; k < p.K; k += 32) s += float(x[g.y * p.K + k]) * constant_at(w, g.x * p.K + k);
    s = simd_sum(s);
    if (l == 0) out[g.y * p.O + g.x] = E(p.has_bias ? s + bias[g.x] : s);
}
BOTH(linear)

// The answer read: out[r][j] = dot(x[r], table[ids[j]]) in float32. [32 a group]. SEL: the table's type.
template <typename E>
kernel void head(device const E* x [[buffer(0)]], device const void* table [[buffer(1)]], device const int* ids [[buffer(2)]], device float* out [[buffer(3)]],
                 constant LinearP& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    float s = 0;
    for (uint k = l; k < p.K; k += 32) s += float(x[g.y * p.K + k]) * constant_at(table, uint(ids[g.x]) * p.K + k);
    s = simd_sum(s);
    if (l == 0) out[g.y * p.O + g.x] = s;
}
BOTH(head)

// linear with a bias, the result in float32 whatever x is: the two sides of a pointer head. [32 a group]
template <typename E>
kernel void pointer(device const E* x [[buffer(0)]], device const void* w [[buffer(1)]], device const float* bias [[buffer(2)]], device float* out [[buffer(3)]],
                    constant LinearP& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    float s = 0;
    for (uint k = l; k < p.K; k += 32) s += float(x[g.y * p.K + k]) * constant_at(w, g.x * p.K + k);
    s = simd_sum(s);
    if (l == 0) out[g.y * p.O + g.x] = s + bias[g.x];
}
BOTH(pointer)
