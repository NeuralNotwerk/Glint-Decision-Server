// The gated delta net (glint_gdn), in batches of rows the host chooses. [32 a group] throughout.

// Steps 1 and 2 for rows of one batch: the short convolution along each row's chain and SiLU, then unit-length queries
// and keys. src [n][K]: the row (of the whole sequence) under each tap, negative for none. One group a (head, row):
// Hk query heads, Hk key heads, Hv value heads. c [n][2 Hk Dk + Hv Dv] float32.
template <typename E>
kernel void gdn_conv(device const E* qkv [[buffer(0)]], device const float* kern [[buffer(1)]], device const int* src [[buffer(2)]], device float* c [[buffer(3)]],
                     constant GdnConvP& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    const bool unit = g.x < 2 * p.Hk;
    const uint len = unit ? p.Dk : p.Dv, ch0 = unit ? g.x * p.Dk : 2 * p.Hk * p.Dk + (g.x - 2 * p.Hk) * p.Dv;
    device float* o = c + g.y * p.C + ch0;
    float ss = 0;
    for (uint e = l; e < len; e += 32) {
        const uint ch = ch0 + e;
        float v = 0;
        for (uint i = 0; i < p.K; i++) {
            const int r = src[g.y * p.K + i];
            if (r >= 0) v += kern[ch * p.K + i] * float(qkv[uint(r) * p.C + ch]);
        }
        v *= sigmoid(v);
        o[e] = v;
        ss += v * v;
    }
    if (!unit) return;
    float r = 1.0f / sqrt(simd_sum(ss) + 1e-6f);
    if (g.x < p.Hk) r /= sqrt(float(p.Dk));
    for (uint e = l; e < len; e += 32) o[e] *= r;
}
BOTH(gdn_conv)

// Step 3, the recurrence. Column j of a head's state S [Dk, Dv] is only ever combined with itself, so one thread owns
// one column, keeps it in threadgroup memory and walks the rows of its segment in order:
//     S <- decay * S;  u = beta * (V[j] - S . k);  S += k * u;  o[j] = S . q
// touching the column once a row: the write of row t is done while the sums of row t + 1 are taken, with
//     o[j] = decay * (S . q) + (k . q) * u            (S before row t).
// A segment is a run of rows of one chain. Segments of one call are independent (branches) and start from the same
// state: `from` (load 1) or zero. save 1 writes the state after the last row to `to` (one segment only).
//   c, o   rows relative to the batch; ab rows of the whole sequence, the batch starting at t0
inline float total(float v) { return v; }
inline float total(float4 v) { return (v.x + v.y) + (v.z + v.w); }
template <typename V, typename E>
inline void recurrence(device const float* c, device const E* ab, float rate, float bias, device const float* from, device float* to, device float* o, threadgroup V* S,
                       constant GdnStepP& p, GdnSeg seg, uint h, uint j) {
    const uint n = p.Dk / (sizeof(V) / 4), key = h / (p.Hv / p.Hk), at = (h * p.Dv + j) * p.Dk;
    for (uint i = 0; i < n; i++) S[i] = p.load ? ((device const V*) (from + at))[i] : V(0);
    float pd = 1, pu = 0; // the pending write: S <- pd * S + (k of the row before) * pu
    device const V* pk = (device const V*) (c + (p.Hk + key) * p.Dk);
    for (uint r = seg.at; r < seg.at + seg.n; r++) {
        device const float* row = c + r * p.C;
        device const V* q = (device const V*) (row + key * p.Dk);
        device const V* k = (device const V*) (row + (p.Hk + key) * p.Dk);
        const float a = float(ab[(p.t0 + r) * 2 * p.Hv + h]) + bias, beta = sigmoid(float(ab[(p.t0 + r) * 2 * p.Hv + p.Hv + h]));
        const float decay = exp(-rate * (a > 20.0f ? a : log(1.0f + exp(a))));
        V sk = V(0), sq = V(0), kq = V(0);
        for (uint i = 0; i < n; i++) {
            const V ki = k[i], qi = q[i], s = fma(S[i], V(pd), pk[i] * pu);
            S[i] = s;
            sk = fma(s, ki, sk);
            sq = fma(s, qi, sq);
            kq = fma(ki, qi, kq);
        }
        const float u = beta * (row[2 * p.Hk * p.Dk + h * p.Dv + j] - decay * total(sk));
        o[(r * p.Hv + h) * p.Dv + j] = decay * total(sq) + total(kq) * u;
        pd = decay;
        pu = u;
        pk = k;
    }
    if (p.save)
        for (uint i = 0; i < n; i++) ((device V*) (to + at))[i] = S[i] * pd + pk[i] * pu;
}
// grid [ceil(Dv / 32), Hv, segments]. SEL 1: Dk and C are multiples of 4.
template <typename E>
kernel void gdn_step(device const float* c [[buffer(0)]], device const E* ab [[buffer(1)]], device const float* a_log [[buffer(2)]], device const float* dt_bias [[buffer(3)]],
                     device const float* from [[buffer(4)]], device float* to [[buffer(5)]], device float* o [[buffer(6)]], device const GdnSeg* segs [[buffer(7)]],
                     constant GdnStepP& p [[buffer(8)]], threadgroup float* S [[threadgroup(0)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    const uint j = g.x * 32 + l, h = g.y;
    if (j >= p.Dv) return;
    const float rate = exp(a_log[h]), bias = dt_bias[h];
    if (SEL == 1) recurrence(c, ab, rate, bias, from, to, o, (threadgroup float4*) (S + l * p.Dk), p, segs[g.z], h, j);
    else recurrence(c, ab, rate, bias, from, to, o, S + l * p.Dk, p, segs[g.z], h, j);
}
BOTH(gdn_step)

// Step 4: out[t][h][j] = norm[j] * o[h][j] / sqrt(mean_j(o[h]^2) + eps) * silu(z[t][h][j]). One group a (head, row).
template <typename E>
kernel void gdn_norm(device const float* o [[buffer(0)]], device const E* z [[buffer(1)]], device const float* norm [[buffer(2)]], device E* out [[buffer(3)]],
                     constant GdnNormP& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const float* v = o + (g.y * p.Hv + g.x) * p.Dv;
    const uint b = ((p.t0 + g.y) * p.Hv + g.x) * p.Dv;
    float s = 0;
    for (uint j = l; j < p.Dv; j += 32) s += v[j] * v[j];
    const float r = 1.0f / sqrt(simd_sum(s) / float(p.Dv) + p.eps);
    for (uint j = l; j < p.Dv; j += 32) {
        const float zz = float(z[b + j]);
        out[b + j] = E(norm[j] * (v[j] * r) * (zz * sigmoid(zz)));
    }
}
BOTH(gdn_norm)
