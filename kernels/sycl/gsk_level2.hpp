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

// The same product without bias, K a multiple of 128: 128 elements per register operation.
inline sycl::event linear_x(sycl::queue & q, const sycl::half * x, const sycl::half * w, sycl::half * out, size_t T, size_t K, size_t O) {
    return q.parallel_for(sycl::range<2>(T, O), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const sycl::half * xr = x + idx[0] * K, * wr = w + idx[1] * K;
        es::simd<float, 128> acc(0.0f);
        for (size_t b = 0; b < K / 128; ++b) {
            es::simd<sycl::half, 128> hx, hw;
            hx.copy_from(xr + b * 128);
            hw.copy_from(wr + b * 128);
            acc = acc + es::convert<float>(hx) * es::convert<float>(hw);
        }
        es::simd<sycl::half, 1> r = es::convert<sycl::half>(es::simd<float, 1>(hsum<128>(acc)));
        r.copy_to(out + idx[0] * O + idx[1]);
    });
}

// Attention step 1 with the rotation on the first 2 * hr elements of each head, in pairs
// (i, i + hr), by the precomputed cos / sin tables (float [T, hr]). Every Q and K head vector is
// RMS-normalised over its D elements first (weights qn / kn, float [D]; both null: not normalised).
inline sycl::event attn_prepare_rope_f(sycl::queue & q, sycl::half * qkv, size_t T, size_t cols, size_t H, size_t Hk, size_t D, size_t hr, const float * qn,
                                       const float * kn, float eps, const float * cs, const float * sn) {
    return q.parallel_for(sycl::range<2>(T, H + Hk), [=](sycl::id<2> idx) {
        const size_t  t = idx[0], h = idx[1];
        sycl::half *  v = qkv + t * cols + h * D;
        const float * w = h < H ? qn : kn;
        if (!w) {  // no norms: the rotation alone
            for (size_t i = 0; i < hr; ++i) {
                const float a = (float) v[i], b = (float) v[i + hr], c = cs[t * hr + i], s = sn[t * hr + i];
                v[i]      = (sycl::half) (a * c - b * s);
                v[i + hr] = (sycl::half) (b * c + a * s);
            }
            return;
        }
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

// Attention step 1 without norms: every Q and K head vector is rotated in pairs (i, i + D / 2) by the
// precomputed cos / sin tables (float [T, D / 2]), and every Q vector of row t scaled by qs[t].
inline sycl::event attn_prepare_table_f(sycl::queue & q, sycl::half * qkv, size_t T, size_t cols, size_t H, size_t Hk, size_t D, const float * cs, const float * sn,
                                        const float * qs) {
    return q.parallel_for(sycl::range<3>(T, H + Hk, D / 2), [=](sycl::id<3> idx) {
        const size_t t = idx[0], h = idx[1], i = idx[2], half_d = D / 2;
        sycl::half * v = qkv + t * cols + h * D;
        const float  f = h < H ? qs[t] : 1.0f, a = (float) v[i], b = (float) v[i + half_d];
        const float  c = cs[t * half_d + i], s = sn[t * half_d + i];
        v[i]          = (sycl::half) ((a * c - b * s) * f);
        v[i + half_d] = (sycl::half) ((b * c + a * s) * f);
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
// and the columns of one head share k, q, decay and beta. One hardware thread owns G = 16 columns
// of one value head for the whole sequence and keeps that 16 x Dk piece of S in registers (128 of
// the 256 at Dk = 128), one register per key element with the columns across its lanes. A row is
// then, per key element, four register operations with a broadcast scalar of k or q, and no sum
// across lanes anywhere: the 16 dot products with k and the 16 with q build up lane by lane. Per
// row a thread loads k and q of its key head (two loads), v (one), decay and beta, and stores o
// (one): the state never touches memory on a single chain. A branched sequence is the same launch:
// the thread writes its piece of S to memory once, after the last row of the state, and reloads it
// at the first row of every branch.
//
// Why not the chunked form (64 rows solved against each other, S touched once per chunk): it
// exists to make a memory-resident S affordable. Here S is in registers, T dependent steps per
// thread cost T * 4 Dk register operations, and the Hv * Dv / 16 threads' worth of work (256 for
// the model this was added for) fit the card's hardware threads side by side.
//
// Launches:
//   gdn_aux   decay and beta per row and head; the convolution kernel transposed for gdn_pre_x
//   gdn_pre   convolution along the chain, SiLU, unit q and k, into float32 scratch
//             (gdn_pre_x: the same, 128 channels per register operation, when every head is whole
//             128-channel blocks)
//   gdn_scan  the recurrence; overwrites v with o
//   gdn_post  the gated RMS norm over each head's read-out, to the fp16 output (gdn_post_x likewise)
//
// Scratch, float32. N = Dk rounded up to a width the scan is built for (16, 32, 64, 128 with 16
// columns per thread; 256 with 8), Dvp = Dv rounded up to whole column groups; the elements past
// Dk and Dv are zero:
//   kq    [Hk][T][2 N]        k then q of one key head at one row
//   vo    [T][Hv][Dvp]        v, then o
//   db    [T][Hv][2]          decay, beta
//   kt    [K][C]              the convolution kernel, tap major (gdn_pre_x only)
//   kept  [Hv][Dvp / G][N][G] S at the end of the state (branched sequences only)
//   pred  int32 [T]           the row before each row on its chain, -1 for none
//   flags int32 [T]           1: first row of a branch, start from the kept S
//                             2: last row of the state, keep S
//                             4: first row of a chain with nothing before it, start from zero
struct gdn_args {
    const sycl::half * qkv, * z, * ab;  // [T, C], [T, Hv Dv], [T, 2 Hv]
    const sycl::half * kernel;          // [C, K]
    const float * a_log, * dt_bias, * norm;
    const int32_t * pred, * flags;
    float * kq, * vo, * db, * kt, * kept;
    sycl::half * out;                   // [T, Hv Dv]
    uint32_t T, Hk, Hv, Dk, Dv, K, N, Dvp;
    float eps;
    // Chains with no state before them (flag 4 at each one's first row): [n_runs][2], first row and one past the
    // last. The scan then walks every chain at once, each as it walks it alone. Null: the rows in order.
    const int32_t * runs = nullptr;
    uint32_t n_runs = 0;
};

inline sycl::event gdn_aux(sycl::queue & q, gdn_args a, bool transpose) {
    const size_t C = 2 * (size_t) a.Hk * a.Dk + (size_t) a.Hv * a.Dv, n_db = (size_t) a.T * a.Hv, n_kt = transpose ? C * a.K : 0;
    return q.parallel_for(sycl::range<1>(std::max(n_db, n_kt)), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        if (i < n_kt) a.kt[(i % a.K) * C + i / a.K] = (float) a.kernel[i];
        if (i < n_db) {
            const size_t t = i / a.Hv, h = i % a.Hv;
            const float  x  = (float) a.ab[t * 2 * a.Hv + h] + a.dt_bias[h];
            const float  sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
            a.db[i * 2]     = sycl::exp(-sycl::exp(a.a_log[h]) * sp);
            a.db[i * 2 + 1] = 1.0f / (1.0f + sycl::exp(-(float) a.ab[t * 2 * a.Hv + a.Hv + h]));
        }
    });
}

inline sycl::event gdn_pre(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.T, 2 * a.Hk + a.Hv), [=](sycl::id<2> idx) {
        const size_t t = idx[0], unit = idx[1], C = 2 * (size_t) a.Hk * a.Dk + (size_t) a.Hv * a.Dv;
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
        if (unit < 2 * (size_t) a.Hk) {  // one key or query head vector
            const bool   isq = unit < a.Hk;
            const size_t g = isq ? unit : unit - a.Hk;
            float *      dst = a.kq + ((g * a.T + t) * 2 + (isq ? 1 : 0)) * a.N;
            float ss = 0.0f;
            for (uint32_t k = 0; k < a.N; ++k) {
                const float v = k < a.Dk ? conv(unit * a.Dk + k) : 0.0f;
                dst[k] = v;
                ss += v * v;
            }
            float r = 1.0f / sycl::sqrt(ss + 1e-6f);
            if (isq) r = r / sycl::sqrt((float) a.Dk);
            for (uint32_t k = 0; k < a.Dk; ++k) dst[k] = dst[k] * r;
        } else {  // one value head
            const size_t h = unit - 2 * a.Hk;
            for (uint32_t j = 0; j < a.Dvp; ++j)
                a.vo[(t * a.Hv + h) * a.Dvp + j] = j < a.Dv ? conv(2 * (size_t) a.Hk * a.Dk + h * a.Dv + j) : 0.0f;
        }
    });
}

// The same with Dk and Dv multiples of 128 (N == Dk, Dvp == Dv) and the kernel tap major in a.kt.
inline sycl::event gdn_pre_x(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.T, 2 * a.Hk + a.Hv), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t t = idx[0], unit = idx[1], C = 2 * (size_t) a.Hk * a.Dk + (size_t) a.Hv * a.Dv;
        const bool   isv = unit >= 2 * (size_t) a.Hk, isq = unit < a.Hk;
        const size_t h = unit - 2 * a.Hk, g = isq ? unit : unit - a.Hk;
        const size_t ch0 = isv ? 2 * (size_t) a.Hk * a.Dk + h * a.Dv : unit * a.Dk;
        const uint32_t nblk = (isv ? a.Dv : a.Dk) / 128;
        float * dst = isv ? a.vo + (t * a.Hv + h) * a.Dv : a.kq + ((g * a.T + t) * 2 + (isq ? 1 : 0)) * a.N;
        float ss = 0.0f;
        for (uint32_t b = 0; b < nblk; ++b) {
            es::simd<float, 128> acc(0.0f);
            int32_t at = (int32_t) t;
            for (uint32_t n = 0; n < a.K && at >= 0; ++n) {
                es::simd<sycl::half, 128> x;
                es::simd<float, 128>      w;
                x.copy_from(a.qkv + (size_t) at * C + ch0 + b * 128);
                w.copy_from(a.kt + (size_t) (a.K - 1 - n) * C + ch0 + b * 128);
                acc = acc + es::convert<float>(x) * w;
                at = a.pred[at];
            }
            es::simd<float, 128> c = acc / (es::exp(es::simd<float, 128>(0.0f) - acc) + 1.0f);
            c.copy_to(dst + b * 128);
            if (!isv) ss += hsum<128>(c * c);
        }
        if (!isv) {
            es::simd<float, 1> r = es::div_ieee<float, 1>(es::simd<float, 1>(1.0f), es::sqrt_ieee<float, 1>(es::simd<float, 1>(ss + 1e-6f)));
            if (isq) r = es::div_ieee<float, 1>(r, es::sqrt_ieee<float, 1>(es::simd<float, 1>((float) a.Dk)));
            const float rr = r[0];
            for (uint32_t b = 0; b < nblk; ++b) {
                es::simd<float, 128> c;
                c.copy_from(dst + b * 128);
                c = c * rr;
                c.copy_to(dst + b * 128);
            }
        }
    });
}

// N key elements (registers), G columns per thread (lanes). N * G is a multiple of 128.
template <int N, int G> sycl::event gdn_scan(sycl::queue & q, gdn_args a) {
    const sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<256> };
    const uint32_t ng = a.Dvp / G;
    return q.parallel_for(sycl::range<2>((size_t) a.Hv * (a.runs ? a.n_runs : 1), ng), props, [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t   run = idx[0] / a.Hv;
        const uint32_t t0 = a.runs ? (uint32_t) a.runs[2 * run] : 0, t1 = a.runs ? (uint32_t) a.runs[2 * run + 1] : a.T;
        const size_t  h = idx[0] - run * a.Hv, jb = idx[1], g = h / (a.Hv / a.Hk), stride = (size_t) a.Hv * a.Dvp;
        const float * kq = a.kq + g * a.T * 2 * N;
        float *       vo = a.vo + h * a.Dvp + jb * G;
        const float * db = a.db + h * 2;
        float *       kept = a.kept + (h * ng + jb) * (size_t) (N * G);
        es::simd<float, G> S[N];
        #pragma unroll
        for (int i = 0; i < N; ++i) S[i] = 0.0f;
        for (uint32_t t = t0; t < t1; ++t) {
            const int f = a.flags[t];
            if (f & 1) {
                #pragma unroll
                for (int c = 0; c < N * G / 128; ++c) {
                    es::simd<float, 128> blk;
                    blk.copy_from(kept + c * 128);
                    #pragma unroll
                    for (int e = 0; e < 128 / G; ++e) S[c * (128 / G) + e] = blk.template select<G, 1>(e * G);
                }
            }
            if (f & 4) {
                #pragma unroll
                for (int i = 0; i < N; ++i) S[i] = 0.0f;
            }
            es::simd<float, N> k, qv;
            k.copy_from(kq + (size_t) t * 2 * N);
            qv.copy_from(kq + (size_t) t * 2 * N + N);
            const float decay = db[(size_t) t * a.Hv * 2], beta = db[(size_t) t * a.Hv * 2 + 1];
            es::simd<float, G> u;
            u.copy_from(vo + t * stride);
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                S[i] = S[i] * decay;
                u    = u - S[i] * (float) k[i];
            }
            u = u * beta;
            es::simd<float, G> o(0.0f);
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                S[i] = S[i] + u * (float) k[i];
                o    = o + S[i] * (float) qv[i];
            }
            o.copy_to(vo + t * stride);
            if (f & 2) {
                #pragma unroll
                for (int c = 0; c < N * G / 128; ++c) {
                    es::simd<float, 128> blk;
                    #pragma unroll
                    for (int e = 0; e < 128 / G; ++e) blk.template select<G, 1>(e * G) = S[c * (128 / G) + e];
                    blk.copy_to(kept + c * 128);
                }
            }
        }
    });
}

inline sycl::event gdn_post(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.T, a.Hv), [=](sycl::id<2> idx) {
        const size_t  t = idx[0], h = idx[1], W = (size_t) a.Hv * a.Dv;
        const float * o = a.vo + (t * a.Hv + h) * a.Dvp;
        float ss = 0.0f;
        for (uint32_t j = 0; j < a.Dv; ++j) ss += o[j] * o[j];
        const float r = 1.0f / sycl::sqrt(ss / (float) a.Dv + a.eps);
        for (uint32_t j = 0; j < a.Dv; ++j) {
            const float zz = (float) a.z[t * W + h * a.Dv + j];
            a.out[t * W + h * a.Dv + j] = (sycl::half) (a.norm[j] * (o[j] * r) * (zz / (1.0f + sycl::exp(-zz))));
        }
    });
}

// The same with Dv a multiple of 128.
inline sycl::event gdn_post_x(sycl::queue & q, gdn_args a) {
    return q.parallel_for(sycl::range<2>(a.T, a.Hv), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t  t = idx[0], h = idx[1], W = (size_t) a.Hv * a.Dv;
        const float * o = a.vo + (t * a.Hv + h) * a.Dv;
        float ss = 0.0f;
        for (uint32_t b = 0; b < a.Dv / 128; ++b) {
            es::simd<float, 128> v;
            v.copy_from(o + b * 128);
            ss += hsum<128>(v * v);
        }
        const es::simd<float, 1> m = es::div_ieee<float, 1>(es::simd<float, 1>(ss), es::simd<float, 1>((float) a.Dv)) + a.eps;
        const float r = es::div_ieee<float, 1>(es::simd<float, 1>(1.0f), es::sqrt_ieee<float, 1>(m))[0];
        for (uint32_t b = 0; b < a.Dv / 128; ++b) {
            es::simd<float, 128>      v, w;
            es::simd<sycl::half, 128> hz;
            v.copy_from(o + b * 128);
            w.copy_from(a.norm + b * 128);
            hz.copy_from(a.z + t * W + h * a.Dv + b * 128);
            es::simd<float, 128> zz = es::convert<float>(hz);
            es::simd<float, 128> y  = (w * (v * r)) * (zz / (es::exp(es::simd<float, 128>(0.0f) - zz) + 1.0f));
            es::simd<sycl::half, 128> hy = es::convert<sycl::half>(y);
            hy.copy_to(a.out + t * W + h * a.Dv + b * 128);
        }
    });
}

}  // namespace gsk
