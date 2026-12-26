// Glint SYCL kernels: the operations of ABI feature level 2 (../glint_backend.h, final section).
// Element-wise add and gate, linear with bias, the partial rotary embedding by position, the
// pointer head, and the gated delta net. fp16 in buffers as everywhere in this backend; the gated
// delta net's recurrence (state, correction, read-out, the norm over the read-out) is float32.
#pragma once
#include "gsk_stage.hpp"

namespace gsk {

// out = a + b, element-wise over n fp16 values. out may alias either input.
inline sycl::event add_f(sycl::queue & q, const sycl::half * a, const sycl::half * b, sycl::half * out, size_t n) {
    if (n % 128 == 0)
        return q.parallel_for(sycl::range<1>(n / 128), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t o = idx[0] * 128;
            es::simd<sycl::half, 128> ha, hb;
            ha.copy_from(a + o);
            hb.copy_from(b + o);
            es::simd<float, 128>      r = es::convert<float>(ha) + es::convert<float>(hb);
            es::simd<sycl::half, 128> h = es::convert<sycl::half>(r);
            h.copy_to(out + o);
        });
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i[0]] = (sycl::half) ((float) a[i[0]] + (float) b[i[0]]); });
}

// out = x * sigmoid(g), element-wise over n fp16 values. out may alias x.
inline sycl::event gate_f(sycl::queue & q, const sycl::half * x, const sycl::half * g, sycl::half * out, size_t n) {
    if (n % 128 == 0)
        return q.parallel_for(sycl::range<1>(n / 128), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t o = idx[0] * 128;
            es::simd<sycl::half, 128> hx, hg;
            hx.copy_from(x + o);
            hg.copy_from(g + o);
            es::simd<float, 128> fx = es::convert<float>(hx), fg = es::convert<float>(hg);
            es::simd<float, 128> e  = es::exp(es::simd<float, 128>(0.0f) - fg);
            es::simd<float, 128> r  = fx / (e + 1.0f);
            es::simd<sycl::half, 128> h = es::convert<sycl::half>(r);
            h.copy_to(out + o);
        });
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        out[i[0]] = (sycl::half) ((float) x[i[0]] / (1.0f + sycl::exp(-(float) g[i[0]])));
    });
}

// out[t, o] = sum_k x[t, k] * w[o, k] + bias[o].  x fp16 [T, K], w fp16 [O, K], bias fp16 [O], out fp16 [T, O].
inline sycl::event linear_bias_f(sycl::queue & q, const sycl::half * x, const sycl::half * w, const sycl::half * bias, sycl::half * out, size_t T, size_t K,
                                 size_t O) {
    return q.parallel_for(sycl::range<2>(T, O), [=](sycl::id<2> idx) {
        const sycl::half * xr = x + idx[0] * K, * wr = w + idx[1] * K;
        float s = 0.0f;
        for (size_t k = 0; k < K; ++k) s += (float) xr[k] * (float) wr[k];
        out[idx[0] * O + idx[1]] = (sycl::half) (s + (float) bias[idx[1]]);
    });
}

// Attention step 1 with the rotation on the first 2 * hr elements of each head, in pairs
// (i, i + hr), by the precomputed cos / sin tables (float [T, hr]). Every Q and K head vector is
// RMS-normalised over its D elements first (weights qn / kn, float [D]).
inline sycl::event attn_prepare_rope_f(sycl::queue & q, sycl::half * qkv, size_t T, size_t cols, size_t H, size_t Hk, size_t D, size_t hr, const float * qn,
                                       const float * kn, float eps, const float * cs, const float * sn) {
    return q.parallel_for(sycl::range<2>(T, H + Hk), [=](sycl::id<2> idx) {
        const size_t  t = idx[0], h = idx[1];
        sycl::half *  v = qkv + t * cols + h * D;
        const float * w = h < H ? qn : kn;
        float ss = 0.0f;
        for (size_t k = 0; k < D; ++k) ss += (float) v[k] * (float) v[k];
        const float r = 1.0f / sycl::sqrt(ss / (float) D + eps);
        for (size_t i = 0; i < hr; ++i) {
            const float a = w[i] * ((float) v[i] * r), b = w[i + hr] * ((float) v[i + hr] * r);
            const float c = cs[t * hr + i], s = sn[t * hr + i];
            v[i]      = (sycl::half) (a * c - b * s);
            v[i + hr] = (sycl::half) (b * c + a * s);
        }
        for (size_t k = 2 * hr; k < D; ++k) v[k] = (sycl::half) (w[k] * ((float) v[k] * r));
    });
}

// Pointer head. proj[r, o] = dot(x[r], (r is a decide row ? wq : wk)[o]) + bias[o], float32;
// then out[r] = scale * dot(proj[r], proj[decide[r]]) (the value at a decide row itself is unused).
// decide[r]: the decide row of r's question.
inline sycl::event pointer_head_f(sycl::queue & q, const sycl::half * x, const sycl::half * wq, const sycl::half * bq, const sycl::half * wk,
                                  const sycl::half * bk, const int32_t * decide, float scale, float * proj, float * out, size_t n, size_t d, size_t p) {
    q.parallel_for(sycl::range<2>(n, p), [=](sycl::id<2> idx) {
        const size_t r = idx[0], o = idx[1];
        const bool   isq = (size_t) decide[r] == r;
        const sycl::half * xr = x + r * d, * wr = (isq ? wq : wk) + o * d;
        float s = 0.0f;
        for (size_t k = 0; k < d; ++k) s += (float) xr[k] * (float) wr[k];
        proj[r * p + o] = s + (float) (isq ? bq : bk)[o];
    });
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const float * a = proj + idx[0] * p, * b = proj + (size_t) decide[idx[0]] * p;
        float s = 0.0f;
        for (size_t o = 0; o < p; ++o) s += a[o] * b[o];
        out[idx[0]] = s * scale;
    });
}

// ---- gated delta net ----
//
// The recurrence as the header writes it, no chunked form: in S [Dk, Dv] every column j is its own
// recurrence over a vector of Dk floats,
//     s_j = decay * s_j;  u = beta * (v[j] - s_j . k);  s_j += u * k;  o[j] = s_j . q
// and Dk floats (128 for the model this was added for) are 8 registers. So one hardware thread owns
// one (value head, column) pair for the whole sequence and keeps its s_j in registers from the
// first row to the last: no state in memory, T dependent steps per thread, Hv * Dv threads' worth
// of work side by side. A branch restarts from a second register copy taken at the end of the
// state, so a branched sequence is one launch too. Per row a thread loads k and q of its key head;
// v, decay and beta come 16 rows per load and o goes back 16 rows per store.
//
// Three launches:
//   gdn_pre   convolution along the chain, SiLU, unit q and k, decay and beta, into float32 scratch
//             laid out for the recurrence (below)
//   gdn_scan  the recurrence; overwrites v with o
//   gdn_post  the gated RMS norm over each head's read-out, to the fp16 output
//
// Scratch layouts, Tp = T rounded up to 16 rows, N = Dk rounded up to a register width the scan is
// built for (16, 32, 64, 128, 256), the rows past T and the elements past Dk zero:
//   kq  float [Hk][Tp][2 N]     k then q of one key head at one row
//   vo  float [Hv * Dv][Tp]     v, then o, of one column along the sequence
//   db  float [Hv][2][Tp]       decay (1 past T), beta (0 past T)
//   pred  int32 [T]             the row before each row on its chain, -1 for none
//   flags int32 [Tp]            1: this row is the first of a branch (start from the state's s)
//                               2: this row is the last of the state (keep s for the branches)
struct gdn_args {
    const sycl::half * qkv, * z, * ab;  // [T, C], [T, Hv Dv], [T, 2 Hv]
    const sycl::half * kernel;          // [C, K]
    const float * a_log, * dt_bias, * norm;
    const int32_t * pred, * flags;
    float * kq, * vo, * db;
    sycl::half * out;                   // [T, Hv Dv]
    uint32_t T, Tp, Hk, Hv, Dk, Dv, K, N;
    float eps;
};

inline sycl::event gdn_pre(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.Tp, 2 * a.Hk + a.Hv + 1), [=](sycl::id<2> idx) {
        const size_t t = idx[0], unit = idx[1], C = 2 * (size_t) a.Hk * a.Dk + (size_t) a.Hv * a.Dv;
        const bool   live = t < a.T;
        // the convolution walks back along the chain from row t, newest tap first
        auto conv = [&](size_t ch) {
            float   s = 0.0f;
            int32_t at = (int32_t) t;
            for (uint32_t n = 0; n < a.K && at >= 0; ++n) {
                s += (float) a.kernel[ch * a.K + (a.K - 1 - n)] * (float) a.qkv[(size_t) at * C + ch];
                at = a.pred[at];
            }
            return s / (1.0f + sycl::exp(-s));
        };
        if (unit < 2 * (size_t) a.Hk) {  // one query or key head vector
            const bool   isq = unit < a.Hk;
            const size_t g = isq ? unit : unit - a.Hk;
            float *      dst = a.kq + ((g * a.Tp + t) * 2 + (isq ? 1 : 0)) * a.N;
            float ss = 0.0f;
            for (uint32_t k = 0; k < a.N; ++k) {
                const float v = live && k < a.Dk ? conv(unit * a.Dk + k) : 0.0f;
                dst[k] = v;
                ss += v * v;
            }
            float r = 1.0f / sycl::sqrt(ss + 1e-6f);
            if (isq) r = r / sycl::sqrt((float) a.Dk);
            for (uint32_t k = 0; k < a.Dk; ++k) dst[k] = dst[k] * r;
        } else if (unit < 2 * (size_t) a.Hk + a.Hv) {  // one value head
            const size_t h = unit - 2 * a.Hk;
            for (uint32_t j = 0; j < a.Dv; ++j)
                a.vo[(h * a.Dv + j) * a.Tp + t] = live ? conv(2 * (size_t) a.Hk * a.Dk + h * a.Dv + j) : 0.0f;
        } else {
            for (uint32_t h = 0; h < a.Hv; ++h) {
                float decay = 1.0f, beta = 0.0f;
                if (live) {
                    const float x  = (float) a.ab[t * 2 * a.Hv + h] + a.dt_bias[h];
                    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
                    decay = sycl::exp(-sycl::exp(a.a_log[h]) * sp);
                    beta  = 1.0f / (1.0f + sycl::exp(-(float) a.ab[t * 2 * a.Hv + a.Hv + h]));
                }
                a.db[((size_t) h * 2) * a.Tp + t]     = decay;
                a.db[((size_t) h * 2 + 1) * a.Tp + t] = beta;
            }
        }
    });
}

template <int N> sycl::event gdn_scan(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.Hv, a.Dv), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t  h = idx[0], j = idx[1], g = h / (a.Hv / a.Hk);
        const float * kq = a.kq + g * a.Tp * 2 * N;
        float *       vo = a.vo + (h * a.Dv + j) * a.Tp;
        const float * db = a.db + h * 2 * a.Tp;
        es::simd<float, N> s(0.0f), kept(0.0f);
        for (uint32_t t0 = 0; t0 < a.Tp; t0 += 16) {
            es::simd<float, 16> v, decay, beta, o;
            es::simd<int, 16>   fl;
            v.copy_from(vo + t0);
            decay.copy_from(db + t0);
            beta.copy_from(db + a.Tp + t0);
            fl.copy_from(a.flags + t0);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int f = fl[r];
                if (f & 1) s = kept;
                es::simd<float, N> k, qv;
                k.copy_from(kq + (size_t) (t0 + r) * 2 * N);
                qv.copy_from(kq + (size_t) (t0 + r) * 2 * N + N);
                s = s * (float) decay[r];
                const float u = ((float) v[r] - hsum<N>(s * k)) * (float) beta[r];
                s = s + k * u;
                o[r] = hsum<N>(s * qv);
                if (f & 2) kept = s;
            }
            o.copy_to(vo + t0);
        }
    });
}

inline sycl::event gdn_post(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.T, a.Hv), [=](sycl::id<2> idx) {
        const size_t  t = idx[0], h = idx[1], W = (size_t) a.Hv * a.Dv;
        const float * o = a.vo + (h * a.Dv) * a.Tp + t;  // element j at o[j * Tp]
        float ss = 0.0f;
        for (uint32_t j = 0; j < a.Dv; ++j) ss += o[(size_t) j * a.Tp] * o[(size_t) j * a.Tp];
        const float r = 1.0f / sycl::sqrt(ss / (float) a.Dv + a.eps);
        for (uint32_t j = 0; j < a.Dv; ++j) {
            const float zz = (float) a.z[t * W + h * a.Dv + j];
            a.out[t * W + h * a.Dv + j] = (sycl::half) (a.norm[j] * (o[(size_t) j * a.Tp] * r) * (zz / (1.0f + sycl::exp(-zz))));
        }
    });
}

}  // namespace gsk
