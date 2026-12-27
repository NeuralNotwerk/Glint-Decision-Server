// Attention. Scores go through a [heads, queries, keys] float32 buffer the host bounds (attn_mb): it runs ranges of
// query rows, never T x T at once.

// Step 1, in place on Q and K [32 a group], one group a head vector: RMS norm (where given), then the pairs
// (i, i + dist), i < pairs, turn by position * inv[i]; pairs below `split` take the first position list, the others the
// second (an axis each). Queries are then scaled by 1 + beta * ln(1 + floor(position / span)) where span is not 0.
template <typename E>
kernel void prepare(device E* qkv [[buffer(0)]], device const float* qn [[buffer(1)]], device const float* kn [[buffer(2)]], device const float* inv [[buffer(3)]],
                    device const int* pos_y [[buffer(4)]], device const int* pos_x [[buffer(5)]], constant PrepP& p [[buffer(6)]],
                    uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device E* v = qkv + g.y * p.cols + g.x * p.D;
    const bool query = g.x < p.H, norm = (p.has_norm & (query ? 1u : 2u)) != 0;
    device const float* w = query ? qn : kn;
    float r = 1;
    if (norm) {
        float s = 0;
        for (uint k = l; k < p.D; k += 32) { const float e = float(v[k]); s += e * e; }
        r = 1.0f / sqrt(simd_sum(s) / float(p.D) + p.eps);
    }
    const float py = p.has_pos ? float(pos_y[g.y]) : float(p.pos0 + g.y), px = p.split < p.pairs ? float(pos_x[g.y]) : py;
    if (query && p.span > 0) r *= 1.0f + p.beta * log(1.0f + floor(py / p.span));
    for (uint i = l; i < p.pairs; i += 32) {
        float a = float(v[i]) * r, b = float(v[i + p.dist]) * r;
        if (norm) { a *= w[i]; b *= w[i + p.dist]; }
        const float ang = (i < p.split ? py : px) * inv[i];
        const float c = precise::cos(ang), s = precise::sin(ang);
        v[i] = E(a * c - b * s);
        v[i + p.dist] = E(b * c + a * s);
    }
    if (norm)
        for (uint k = 2 * p.pairs + l; k < p.D; k += 32) v[k] = E(w[k] * (float(v[k]) * r));
}
BOTH(prepare)

// Softmax of one score row in place, keys the mask excludes being -inf already. [32 a group], grid [nq, heads].
kernel void softmax(device float* s [[buffer(0)]], constant AttnP& p [[buffer(1)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device float* row = s + (g.y * p.nq + g.x) * p.span;
    float m = -INFINITY;
    for (uint j = l; j < p.span; j += 32) m = max(m, row[j]);
    m = simd_max(m);
    float sum = 0;
    for (uint j = l; j < p.span; j += 32) {
        const float e = row[j] == -INFINITY ? 0.0f : exp(row[j] - m);
        row[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    const float inv = sum > 0 ? 1.0f / sum : 0.0f;
    for (uint j = l; j < p.span; j += 32) row[j] *= inv;
}

// The two products without Metal 4 tensor operations. [32 a group], one group a value.
template <typename E>
kernel void attn_qk(device const E* qkv [[buffer(0)]], device const int* group [[buffer(1)]], device float* s [[buffer(2)]], constant AttnP& p [[buffer(3)]],
                    uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const E* q = qkv + (p.q0 + g.y) * p.cols + g.z * p.D;
    device const E* k = qkv + (p.j0 + g.x) * p.cols + (p.H + g.z / p.rep) * p.D;
    float v = 0;
    for (uint i = l; i < p.D; i += 32) v += float(q[i]) * float(k[i]);
    v = simd_sum(v);
    if (l == 0) s[(g.z * p.nq + g.y) * p.span + g.x] = allowed(p, group, p.q0 + g.y, p.j0 + g.x) ? v * p.scale : -INFINITY;
}
BOTH(attn_qk)
template <typename E>
kernel void attn_pv(device const E* qkv [[buffer(0)]], device const E* gate [[buffer(1)]], device const float* s [[buffer(2)]], device E* out [[buffer(3)]],
                    constant AttnP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const E* v = qkv + p.j0 * p.cols + (p.H + p.Hk + g.z / p.rep) * p.D + g.x;
    device const float* row = s + (g.z * p.nq + g.y) * p.span;
    float a = 0;
    for (uint j = l; j < p.span; j += 32) a += row[j] * float(v[j * p.cols]);
    a = simd_sum(a);
    if (l != 0) return;
    const uint i = p.q0 + g.y;
    if (p.has_gate) a *= sigmoid(float(gate[i * p.H + g.z]));
    out[(i * p.H + g.z) * p.D + g.x] = E(a);
}
BOTH(attn_pv)
