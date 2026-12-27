// Glint SYCL kernels: the remaining float stages of the forward pass. Written for correctness first:
// plain data-parallel kernels (one work item per output element or vector) except attention, which
// keeps the query, the running sum and one key / value in registers. fp16 in memory, fp32 arithmetic.
// Nothing here is tuned; attention in particular is the next thing to move onto the matrix engine.
#pragma once
#include "gsk_gemm.hpp"

#include <cmath>

namespace gsk {

// out[t, o] = sum_k x[t, k] * w[o, k].  x fp16 [T, K], w fp16 [O, K], out fp16 [T, O].
inline sycl::event linear_f(sycl::queue & q, const sycl::half * x, const sycl::half * w, sycl::half * out, size_t T, size_t K, size_t O) {
    return q.parallel_for(sycl::range<2>(T, O), [=](sycl::id<2> idx) {
        const sycl::half * xr = x + idx[0] * K, * wr = w + idx[1] * K;
        float s = 0.0f;
        for (size_t k = 0; k < K; ++k) s += (float) xr[k] * (float) wr[k];
        out[idx[0] * O + idx[1]] = (sycl::half) s;
    });
}

// Gated causal depthwise convolution. bcx [T, 3C] = B, C, X; kernel fp16 [C, KW]; out [T, C]:
//   out[t, c] = Cg[t, c] * sum_i kernel[c, i] * (B * X)[t - (KW - 1) + i, c]
inline sycl::event conv_gate_f(sycl::queue & q, const sycl::half * bcx, const sycl::half * kernel, sycl::half * out, size_t T, size_t C, size_t KW) {
    return q.parallel_for(sycl::range<2>(T, C), [=](sycl::id<2> idx) {
        const size_t t = idx[0], c = idx[1];
        float s = 0.0f;
        for (size_t i = 0; i < KW; ++i) {
            if (t + i + 1 < KW) continue;  // rows before the first are zero
            const sycl::half * r = bcx + (t + i + 1 - KW) * 3 * C;
            s += (float) kernel[c * KW + i] * ((float) r[c] * (float) r[2 * C + c]);
        }
        out[t * C + c] = (sycl::half) ((float) bcx[t * 3 * C + C + c] * s);
    });
}

// The same over a branched sequence (glint_conv_gate_branch): a tap reads the row so many steps back
// along the row's own chain, pred [T] being the row before each row (-1: none). Taps add up in the
// order above, so a chain gives the same bits either way.
inline sycl::event conv_gate_branch_f(sycl::queue & q, const sycl::half * bcx, const sycl::half * kernel, const int32_t * pred, sycl::half * out, size_t T, size_t C,
                                      size_t KW) {
    return q.parallel_for(sycl::range<2>(T, C), [=](sycl::id<2> idx) {
        const size_t t = idx[0], c = idx[1];
        float s = 0.0f;
        for (size_t i = 0; i < KW; ++i) {
            int64_t src = (int64_t) t;
            for (size_t back = KW - 1 - i; back > 0 && src >= 0; --back) src = pred[src];
            if (src < 0) continue;  // before the chain's first row
            const sycl::half * r = bcx + (size_t) src * 3 * C;
            s += (float) kernel[c * KW + i] * ((float) r[c] * (float) r[2 * C + c]);
        }
        out[t * C + c] = (sycl::half) ((float) bcx[t * 3 * C + C + c] * s);
    });
}

// Attention step 1, in place: RMS-normalise each Q and K head vector (weights qn / kn, float [D]),
// then rotate by the precomputed cos / sin tables (float [T, D / 2]).
inline sycl::event attn_prepare_f(sycl::queue & q, sycl::half * qkv, size_t T, size_t cols, size_t H, size_t Hk, size_t D, const float * qn,
                                  const float * kn, float eps, const float * cs, const float * sn) {
    return q.parallel_for(sycl::range<2>(T, H + Hk), [=](sycl::id<2> idx) {
        const size_t  t = idx[0], h = idx[1], half_d = D / 2;
        sycl::half *  v = qkv + t * cols + h * D;
        const float * w = h < H ? qn : kn;
        float ss = 0.0f;
        for (size_t k = 0; k < D; ++k) ss += (float) v[k] * (float) v[k];
        const float r = 1.0f / sycl::sqrt(ss / (float) D + eps);
        for (size_t i = 0; i < half_d; ++i) {
            const float a = w[i] * ((float) v[i] * r), b = w[i + half_d] * ((float) v[i + half_d] * r);
            const float c = cs[t * half_d + i], s = sn[t * half_d + i];
            v[i]          = (sycl::half) (a * c - b * s);
            v[i + half_d] = (sycl::half) (b * c + a * s);
        }
    });
}

template <int N> ESIMD_INLINE float hsum(es::simd<float, N> v) SYCL_ESIMD_FUNCTION {
    if constexpr (N == 1) return v[0];
    else {
        es::simd<float, N / 2> a = v.template select<N / 2, 1>(0), b = v.template select<N / 2, 1>(N / 2);
        return hsum<N / 2>(a + b);
    }
}

// ---- attention on the matrix engine ----
// Both products of attention are fp16 dpas: scores = Q K^T (8 queries x 16 keys per instruction,
// 16 of the head's dimensions deep) and out = P V (8 queries x 16 output dimensions, 16 keys deep).
// K and V are first repacked per kv head into dpas weight operands, 16 keys x 16 dimensions each:
//   kp[((kvh * nb + jb) * ns + ds) * 256 + ((dd / 2) * 16 + jj) * 2 + dd % 2] = K[jb * 16 + jj][ds * 16 + dd]
//   vp[((kvh * nb + jb) * ns + ds) * 256 + ((jj / 2) * 16 + n) * 2 + jj % 2]  = V[jb * 16 + jj][ds * 16 + n]
// with nb = ceil(T / 16) key blocks and ns = head_dim / 16 slices; keys past T are zero.
inline sycl::event attn_pack(sycl::queue & q, const sycl::half * qkv, size_t cols, size_t T, size_t H, size_t Hk, size_t D, sycl::half * kp, sycl::half * vp) {
    const size_t nb = (T + 15) / 16, ns = D / 16;
    return q.parallel_for(sycl::range<2>(Hk * nb * ns, 256), [=](sycl::id<2> idx) {
        const size_t u = idx[0], e = idx[1], kvh = u / (nb * ns), jb = (u / ns) % nb, ds = u % ns, pair = e / 2;
        const size_t kj = jb * 16 + pair % 16, kd = ds * 16 + (pair / 16) * 2 + e % 2;
        const size_t vj = jb * 16 + (pair / 16) * 2 + e % 2, vd = ds * 16 + pair % 16;
        kp[u * 256 + e] = kj < T ? qkv[kj * cols + (H + kvh) * D + kd] : sycl::half(0.0f);
        vp[u * 256 + e] = vj < T ? qkv[vj * cols + (H + Hk + kvh) * D + vd] : sycl::half(0.0f);
    });
}

struct attn_args {
    const sycl::half * qkv; size_t cols; uint32_t T, H, Hk;
    uint32_t mode;            // 0: window; 1: set mask (state_len, group); 2: branch mask (state_len, group);
                              // 3: near mask (window each way, group)
    uint32_t window; uint32_t state_len;
    const int32_t * group;    // set and branch masks: group ids, padded to whole key blocks
    const uint32_t * blocks;  // set and branch masks: per query tile, two ranges of key blocks [b0, b1) and [b2, b3)
                              // that together hold every key any of its rows sees (the second may be empty)
                              // near mask: the rows [lo, hi) of the sequences its rows belong to, in the first two
    const sycl::half * gate;  // [T, H] logits or null
    sycl::half * out;         // [T, H * D]
    uint32_t q0, nq;
    const sycl::half * kp, * vp;
};

// Query rows [q0, q0 + nq). One hardware thread owns 8 query rows of one head and walks the key
// blocks its rows can see, keeping a streaming softmax (running maximum, rescaled sums) in
// registers, so nothing of size T x T is ever stored. NS = head_dim / 16.
template <int NS> sycl::event attention_x(sycl::queue & q, attn_args a) {
    namespace xmx = sycl::ext::intel::esimd::xmx;
    constexpr int D = NS * 16;
    const uint32_t tile0 = a.q0 / 8, ntiles = (a.q0 + a.nq + 7) / 8 - tile0, nb = (a.T + 15) / 16;
    return q.parallel_for(sycl::range<2>(ntiles, a.H), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        using half = sycl::half;
        const uint32_t tile = tile0 + (uint32_t) idx[0], i0 = tile * 8, h = (uint32_t) idx[1], kvh = h / (a.H / a.Hk);
        const half * kb = a.kp + (size_t) kvh * nb * NS * 256, * vb = a.vp + (size_t) kvh * nb * NS * 256;
        es::simd<half, 128> A[NS];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const half * row = a.qkv + (size_t) (i0 + r) * a.cols + (size_t) h * D;  // rows past T exist as padding
            #pragma unroll
            for (int s = 0; s < NS; ++s) A[s].template select<16, 1>(r * 16) = es::block_load<half, 16>(row + s * 16);
        }
        es::simd<float, 128> acc[NS];
        #pragma unroll
        for (int s = 0; s < NS; ++s) acc[s] = 0.0f;
        es::simd<float, 8> m(-1e30f), l(0.0f);
        const es::simd<int, 16> iota(0, 1);
        uint32_t b0 = 0, b1 = nb, b2 = 0, b3 = 0;
        int gi[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (a.mode) {
            b0 = a.blocks[4 * tile]; b1 = a.blocks[4 * tile + 1]; b2 = a.blocks[4 * tile + 2]; b3 = a.blocks[4 * tile + 3];
            #pragma unroll
            for (int r = 0; r < 8; ++r) gi[r] = a.group[i0 + r < a.T ? i0 + r : a.T - 1];
            if (a.mode == 3) {  // cut to the window (window <= T)
                const uint32_t lo = i0 > a.window ? i0 - a.window : 0, hi = i0 + 8 + a.window;
                b0 = (b0 > lo ? b0 : lo) / 16;
                b1 = ((b1 < hi ? b1 : hi) + 15) / 16;
            }
        } else {
            b0 = i0 + 1 > a.window ? (i0 + 1 - a.window) / 16 : 0;
            b1 = (i0 + 7 < a.T ? i0 + 7 : a.T - 1) / 16 + 1;
        }
        const float scale = 1.0f / std::sqrt((float) D);
        const uint32_t n1 = b1 - b0, nall = n1 + (b3 - b2);
        for (uint32_t bi = 0; bi < nall; ++bi) {
            const uint32_t b = bi < n1 ? b0 + bi : b2 + (bi - n1);
            es::simd<float, 128> S(0.0f);
            #pragma unroll
            for (int s = 0; s < NS; ++s) {
                es::simd<half, 256> B;
                B.copy_from(kb + ((size_t) b * NS + s) * 256);
                S = xmx::dpas<8, 8, float, float, half, half>(S, B, A[s]);
            }
            // F: 1 where the query row may see the key, else 0
            const es::simd<int, 16> jv = iota + (int) (b * 16);
            es::simd<int, 16> gj(0);
            if (a.mode) gj.copy_from(a.group + (size_t) b * 16);
            es::simd<float, 128> F;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int i = (int) (i0 + r);
                es::simd_mask<16> ok = jv < (int) a.T;
                if (a.mode == 1) { if (i >= (int) a.state_len) ok &= (jv < (int) a.state_len) | (gj == gi[r]); }
                else if (a.mode == 3) ok &= (gj == gi[r]) & (jv >= i - (int) a.window) & (jv <= i + (int) a.window);
                else if (a.mode == 2) ok &= (jv <= i) & ((jv < (int) a.state_len) | (gj == gi[r]));
                else ok &= (jv <= i) & (jv > i - (int) a.window);
                es::simd<float, 16> f(0.0f);
                f.merge(1.0f, ok);
                F.template select<16, 1>(r * 16) = f;
            }
            S = S * (F * scale) + (F - 1.0f) * 1e30f;  // hidden keys sit at -1e30
            es::simd<float, 8> bm;
            #pragma unroll
            for (int r = 0; r < 8; ++r) bm[r] = es::hmax<float>(es::simd<float, 16>(S.template select<16, 1>(r * 16)));
            const es::simd<float, 8> m2 = es::max<float>(m, bm), c = es::exp(m - m2);
            m = m2;
            es::simd<float, 128> M, C;
            #pragma unroll
            for (int r = 0; r < 8; ++r) { M.template select<16, 1>(r * 16) = (float) m2[r]; C.template select<16, 1>(r * 16) = (float) c[r]; }
            es::simd<float, 128> P = es::exp(S - M) * F;
            #pragma unroll
            for (int r = 0; r < 8; ++r) l[r] = (float) l[r] * (float) c[r] + hsum<16>(es::simd<float, 16>(P.template select<16, 1>(r * 16)));
            const es::simd<half, 128> Ph = es::convert<half>(P);
            #pragma unroll
            for (int s = 0; s < NS; ++s) {
                es::simd<half, 256> B;
                B.copy_from(vb + ((size_t) b * NS + s) * 256);
                acc[s] = xmx::dpas<8, 8, float, float, half, half>(acc[s] * C, B, Ph);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t i = i0 + r;
            if (i < a.q0 || i >= a.q0 + a.nq) continue;
            const float lr = l[r];
            float f = lr > 0.0f ? 1.0f / lr : 0.0f;
            if (a.gate) {
                const float g = (float) a.gate[(size_t) i * a.H + h];
                f = f / (1.0f + es::exp(es::simd<float, 1>(-g))[0]);
            }
            #pragma unroll
            for (int s = 0; s < NS; ++s) {
                es::simd<float, 16> v = acc[s].template select<16, 1>(r * 16);
                es::simd<half, 16>  o = es::convert<half>(v * f);
                o.copy_to(a.out + (size_t) i * a.H * D + (size_t) h * D + s * 16);
            }
        }
    });
}

// out[r * n + j] = dot(x[r], table[ids[j]]).  x fp16 [R, d], table fp16 [vocab, d], out float [R * n].
inline sycl::event head_f(sycl::queue & q, const sycl::half * x, const sycl::half * table, const int32_t * ids, float * out, size_t R, size_t n, size_t d) {
    return q.parallel_for(sycl::range<2>(R, n), [=](sycl::id<2> idx) {
        const sycl::half * xr = x + idx[0] * d, * tr = table + (size_t) ids[idx[1]] * d;
        float s = 0.0f;
        for (size_t k = 0; k < d; ++k) s += (float) xr[k] * (float) tr[k];
        out[idx[0] * n + idx[1]] = s;
    });
}

}  // namespace gsk
