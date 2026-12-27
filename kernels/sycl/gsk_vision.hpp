// Glint SYCL kernels: ABI feature level 3, the vision path (../glint_backend.h, final sections).
//
// A vision tower does not survive float16 buffers (docs/multimodal.md, section 9), so it runs in
// float32 buffers (glint_buffer_alloc_f32): float32 in device memory and in registers. Constants
// stay as the rest of this backend holds them: float16, which holds a file's bfloat16 exactly.
// Kernels templated on E run on either kind of buffer (E = sycl::half or float); the two products
// that carry the tower's time (linear, attention) are register-level float32 kernels of their own.
#pragma once
#include "gsk_level2.hpp"

namespace gsk {

// ---- element-wise and per-row operations, either kind of buffer ----

// out[rows[r]] = src[r].  src [n, d] of ES, dst [T, d] of ED.
template <typename ES, typename ED> sycl::event scatter_k(sycl::queue & q, const ES * src, const int32_t * rows, ED * dst, size_t n, size_t d) {
    return q.parallel_for(sycl::range<2>(n, d), [=](sycl::id<2> i) { dst[(size_t) rows[i[0]] * d + i[1]] = (ED) (float) src[i[0] * d + i[1]]; });
}

// Layer normalisation over each row; weight, bias float [d]. out may alias x.
template <typename E> sycl::event layernorm_k(sycl::queue & q, const E * x, const float * w, const float * b, float eps, E * out, size_t T, size_t d) {
    return q.parallel_for(sycl::range<1>(T), [=](sycl::id<1> t) {
        const E * v = x + t[0] * d;
        E *       o = out + t[0] * d;
        // four running sums: the order of a wide float32 sum, not a chain of d additions
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (size_t k = 0; k < d; ++k) s[k & 3] += (float) v[k];
        const float mean = ((s[0] + s[1]) + (s[2] + s[3])) / (float) d;
        float ss[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (size_t k = 0; k < d; ++k) { const float c = (float) v[k] - mean; ss[k & 3] += c * c; }
        const float r = 1.0f / sycl::sqrt(((ss[0] + ss[1]) + (ss[2] + ss[3])) / (float) d + eps);
        for (size_t k = 0; k < d; ++k) o[k] = (E) (w[k] * (((float) v[k] - mean) * r) + b[k]);
    });
}

// glint_activate: v = x + bias, then kind (GLINT_ACT_*): 0 v, 1 max(v, 0), 2 gelu(v),
// 3 gelu(v[c]) * v[n + c] with n = d / 2. bias float [d] or null; out may be x but for kind 3.
inline sycl::event activate_f(sycl::queue & q, const sycl::half * x, const float * bias, uint32_t kind, sycl::half * out, size_t T, size_t d) {
    const size_t n = kind == 3 ? d / 2 : d;
    return q.parallel_for(sycl::range<2>(T, n), [=](sycl::id<2> idx) {
        const sycl::half * row = x + idx[0] * d;
        const size_t c = idx[1];
        float v = (float) row[c] + (bias ? bias[c] : 0.0f);
        if (kind == 1) v = v > 0.0f ? v : 0.0f;
        else if (kind >= 2) v = v * 0.5f * (1.0f + sycl::erf(v * 0.70710678118654752440f));
        if (kind == 3) v *= (float) row[n + c] + (bias ? bias[n + c] : 0.0f);
        out[idx[0] * n + c] = (sycl::half) v;
    });
}

// The exact GELU, element-wise over n values. out may alias x.
template <typename E> sycl::event gelu_k(sycl::queue & q, const E * x, E * out, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float v = (float) x[i[0]];
        out[i[0]] = (E) (v * 0.5f * (1.0f + sycl::erf(v * 0.70710678118654752440f)));
    });
}

// The tanh form of the GELU, element-wise over n values. out may alias x.
template <typename E> sycl::event gelu_tanh_k(sycl::queue & q, const E * x, E * out, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float v = (float) x[i[0]];
        out[i[0]] = (E) (v * 0.5f * (1.0f + sycl::tanh(0.79788456080286535588f * (v + 0.044715f * v * v * v))));
    });
}

// Gated depthwise 2-D convolution over one frame whose rows are in merge-block order.
// bcx [T, 3C] = B, C, X; kernel [C, KW * KW] (float32 copy kf when the tensor has one, else kh).
template <typename E>
sycl::event conv2d_gate_k(sycl::queue & q, const E * bcx, const float * kf, const sycl::half * kh, E * out, uint32_t H, uint32_t W, uint32_t m, uint32_t C,
                          uint32_t KW) {
    const uint32_t wb = W / m, mm = m * m;
    return q.parallel_for(sycl::range<2>((size_t) H * W, C), [=](sycl::id<2> idx) {
        const uint32_t r = (uint32_t) idx[0], c = (uint32_t) idx[1], blk = r / mm, in = r % mm;
        const int y = (int) ((blk / wb) * m + in / m), x = (int) ((blk % wb) * m + in % m), half = (int) (KW / 2);
        float s = 0.0f;
        for (int i = 0; i < (int) KW; ++i) {
            const int yy = y + i - half;
            if (yy < 0 || yy >= (int) H) continue;
            for (int j = 0; j < (int) KW; ++j) {
                const int xx = x + j - half;
                if (xx < 0 || xx >= (int) W) continue;
                const uint32_t uy = (uint32_t) yy, ux = (uint32_t) xx;
                const size_t   rr = (size_t) ((uy / m) * wb + ux / m) * mm + (uy % m) * m + ux % m;
                const E *      p = bcx + rr * 3 * C;
                const size_t   ki = (size_t) c * KW * KW + (size_t) i * KW + (size_t) j;
                const float    kv = kf ? kf[ki] : (float) kh[ki];
                s += kv * ((float) p[c] * (float) p[2 * C + c]);
            }
        }
        out[(size_t) r * C + c] = (E) ((float) bcx[(size_t) r * 3 * C + C + c] * s);
    });
}

// Attention step 1 with a rotary embedding per image axis, in place: each Q and K head vector is
// RMS-normalised when its norm weight is given (qn / kn, float [D], or null), then every pair
// (i, i + D / 2) is rotated by the precomputed cos / sin tables (float [T, D / 2]).
template <typename E>
sycl::event attn_prepare_axial_k(sycl::queue & q, E * qkv, size_t T, size_t cols, size_t H, size_t Hk, size_t D, const float * qn, const float * kn, float eps,
                                 const float * cs, const float * sn) {
    return q.parallel_for(sycl::range<2>(T, H + Hk), [=](sycl::id<2> idx) {
        const size_t  t = idx[0], h = idx[1], hd = D / 2;
        E *           v = qkv + t * cols + h * D;
        const float * w = h < H ? qn : kn;
        float r = 1.0f;
        if (w) {
            float ss[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (size_t k = 0; k < D; ++k) ss[k & 3] += (float) v[k] * (float) v[k];
            r = 1.0f / sycl::sqrt(((ss[0] + ss[1]) + (ss[2] + ss[3])) / (float) D + eps);
        }
        for (size_t i = 0; i < hd; ++i) {
            float a = (float) v[i], b = (float) v[i + hd];
            if (w) { a = w[i] * (a * r); b = w[i + hd] * (b * r); }
            const float c = cs[t * hd + i], s = sn[t * hd + i];
            v[i]      = (E) (a * c - b * s);
            v[i + hd] = (E) (b * c + a * s);
        }
    });
}

// ---- float32 buffers: the level 1 and 2 float stages the tower uses ----

// RMSNorm over each row, weight float [d], optional residual. out may alias x or res.
inline sycl::event rmsnorm_w(sycl::queue & q, const float * x, const float * w, float eps, const float * res, float * out, size_t T, size_t d) {
    return q.parallel_for(sycl::range<1>(T), [=](sycl::id<1> t) {
        const float * v = x + t[0] * d;
        float *       o = out + t[0] * d;
        float ss[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (size_t k = 0; k < d; ++k) ss[k & 7] += v[k] * v[k];
        const float r = 1.0f / sycl::sqrt((((ss[0] + ss[1]) + (ss[2] + ss[3])) + ((ss[4] + ss[5]) + (ss[6] + ss[7]))) / (float) d + eps);
        for (size_t k = 0; k < d; ++k) {
            float y = w[k] * (v[k] * r);
            if (res) y += res[t[0] * d + k];
            o[k] = y;
        }
    });
}

inline sycl::event add_w(sycl::queue & q, const float * a, const float * b, float * out, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i[0]] = a[i[0]] + b[i[0]]; });
}

// ab [T, 2n] = a, b; out [T, n] = silu(a) * b.
inline sycl::event swiglu_w(sycl::queue & q, const float * ab, float * out, size_t T, size_t n) {
    return q.parallel_for(sycl::range<2>(T, n), [=](sycl::id<2> i) {
        const float a = ab[i[0] * 2 * n + i[1]], b = ab[i[0] * 2 * n + n + i[1]];
        out[i[0] * n + i[1]] = (a / (1.0f + sycl::exp(-a))) * b;
    });
}

// out[t, o] = sum_k x[t, k] * w[o, k] (+ bias[o]).  x float32 [T, K], w fp16 [O, K], bias [O] as its
// float32 copy bf when the tensor has one, else its fp16 values bh, or neither; out float32 [T, O].
// Any shape: one work item per output value.
inline sycl::event linear_w_plain(sycl::queue & q, const float * x, const sycl::half * w, const float * bf, const sycl::half * bh, float * out, size_t T, size_t K,
                                  size_t O) {
    return q.parallel_for(sycl::range<2>(T, O), [=](sycl::id<2> idx) {
        const float *      xr = x + idx[0] * K;
        const sycl::half * wr = w + idx[1] * K;
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (size_t k = 0; k < K; ++k) s[k & 3] += xr[k] * (float) wr[k];
        out[idx[0] * O + idx[1]] = ((s[0] + s[1]) + (s[2] + s[3])) + (bf ? bf[idx[1]] : bh ? (float) bh[idx[1]] : 0.0f);
    });
}

// The same product for K a multiple of 16 and O a multiple of 4, in register tiles: one hardware
// thread owns 4 rows x 4 outputs, 16 accumulators of 16 lanes, and walks K sixteen elements at a
// time (4 input loads, 4 weight loads widened from fp16, 16 multiply-adds). Rows are taken in
// fours: x and out must hold whole tiles of rows (float32 buffers are padded to 16 rows).
inline sycl::event linear_w(sycl::queue & q, const float * x, const sycl::half * w, const float * bf, const sycl::half * bh, float * out, size_t T, size_t K,
                            size_t O) {
    constexpr int R = 4, C = 4;
    return q.parallel_for(sycl::range<2>((T + R - 1) / R, O / C), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t t0 = idx[0] * R, o0 = idx[1] * C;
        es::simd<float, 16> acc[R][C];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int c = 0; c < C; ++c) acc[r][c] = 0.0f;
        for (size_t kb = 0; kb < K / 16; ++kb) {
            es::simd<float, 16> xv[R], wv[C];
            #pragma unroll
            for (int r = 0; r < R; ++r) xv[r].copy_from(x + (t0 + r) * K + kb * 16);
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                es::simd<sycl::half, 16> hw;
                hw.copy_from(w + (o0 + c) * K + kb * 16);
                wv[c] = es::convert<float>(hw);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int c = 0; c < C; ++c) acc[r][c] = acc[r][c] + xv[r] * wv[c];
        }
        es::simd<float, C> bv(0.0f);
        if (bf) bv.copy_from(bf + o0);
        else if (bh) {
            es::simd<sycl::half, C> hb;
            hb.copy_from(bh + o0);
            bv = es::convert<float>(hb);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, C> o;
            #pragma unroll
            for (int c = 0; c < C; ++c) o[c] = hsum<16>(acc[r][c]);
            o = o + bv;
            o.copy_to(out + (t0 + r) * O + o0);
        }
    });
}

// ---- float32 attention under the set mask ----
// K is first laid out per kv head in blocks of 16 keys, one 16-lane vector per head dimension:
//   kp[((kvh * nb + jb) * D + d) * 16 + jj] = K[jb * 16 + jj][d],  keys past T zero
// so a score block is D broadcast-multiply-adds. V is read where it is.
inline sycl::event attn_pack_w(sycl::queue & q, const float * qkv, size_t cols, size_t T, size_t H, size_t Hk, size_t D, float * kp) {
    const size_t nb = (T + 15) / 16;
    return q.parallel_for(sycl::range<2>(Hk * nb * D, 16), [=](sycl::id<2> idx) {
        const size_t u = idx[0], kvh = u / (nb * D), jb = (u / D) % nb, d = u % D, j = jb * 16 + idx[1];
        kp[u * 16 + idx[1]] = j < T ? qkv[j * cols + (H + kvh) * D + d] : 0.0f;
    });
}

struct attn_w_args {
    const float * qkv; size_t cols; uint32_t T, H, Hk;
    uint32_t state_len;       // set mask: query i sees key j iff i < state_len or j < state_len or group[i] == group[j]
    const int32_t * group;    // padded to whole key blocks
    float * out;              // [T, H * D]
    uint32_t q0, nq;
    const float * kp;
};

// Vector s of a head of D values: 16 of them, or the last 8 and zeros.
template <int D> SYCL_ESIMD_FUNCTION es::simd<float, 16> load_head(const float * head, int s) {
    es::simd<float, 16> v(0.0f);
    if (D - s * 16 >= 16) v.copy_from(head + s * 16);
    else v.template select<8, 1>(0) = es::simd<float, 8>(head + s * 16);
    return v;
}

// Query rows [q0, q0 + nq). One hardware thread owns 4 query rows of one head and walks every key
// block with a streaming softmax (running maximum, rescaled sums) in registers; nothing of size
// T x T is stored. D: the head's width, whole vectors of 16 and at most one of 8 after them (SigLIP2's
// 72), which is a register half used: the other half stays 0. qkv must hold whole tiles of 4 rows.
template <int D> sycl::event attention_w(sycl::queue & q, attn_w_args a) {
    constexpr int NS = (D + 15) / 16, R = 4;
    static_assert(D % 16 == 0 || D % 16 == 8);
    const uint32_t tile0 = a.q0 / R, ntiles = (a.q0 + a.nq + R - 1) / R - tile0, nb = (a.T + 15) / 16;
    return q.parallel_for(sycl::range<2>(ntiles, a.H), [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
        const uint32_t tile = tile0 + (uint32_t) idx[0], i0 = tile * R, h = (uint32_t) idx[1], kvh = h / (a.H / a.Hk);
        const float * kb = a.kp + (size_t) kvh * nb * D * 16;
        const float * vb = a.qkv + (size_t) (a.H + a.Hk + kvh) * D;
        es::simd<float, 16> Q[R][NS], acc[R][NS];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int s = 0; s < NS; ++s) {
                Q[r][s] = load_head<D>(a.qkv + (size_t) (i0 + r) * a.cols + (size_t) h * D, s);  // rows past T exist as padding
                acc[r][s] = 0.0f;
            }
        es::simd<float, R> m(-1e30f), l(0.0f);
        const es::simd<int, 16> iota(0, 1);
        int gi[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) gi[r] = a.group[i0 + r < a.T ? i0 + r : a.T - 1];
        const float scale = 1.0f / std::sqrt((float) D);
        for (uint32_t b = 0; b < nb; ++b) {
            es::simd<float, 16> S[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) S[r] = 0.0f;
            const float * kk = kb + (size_t) b * D * 16;
            #pragma unroll
            for (int s = 0; s < NS; ++s)
                for (int e = 0; e < std::min(16, D - s * 16); ++e) {
                    es::simd<float, 16> kv;
                    kv.copy_from(kk + (size_t) (s * 16 + e) * 16);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) S[r] = S[r] + kv * (float) Q[r][s][e];
                }
            // F: 1 where the query row may see the key, else 0
            const es::simd<int, 16> jv = iota + (int) (b * 16);
            es::simd<int, 16> gj;
            gj.copy_from(a.group + (size_t) b * 16);
            es::simd<float, 16> P[R];
            es::simd<float, R>  bm;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd_mask<16> ok = jv < (int) a.T;
                if ((int) (i0 + r) >= (int) a.state_len) ok &= (jv < (int) a.state_len) | (gj == gi[r]);
                es::simd<float, 16> f(0.0f);
                f.merge(1.0f, ok);
                P[r]  = f;
                S[r]  = S[r] * (f * scale) + (f - 1.0f) * 1e30f;  // hidden keys sit at -1e30
                bm[r] = es::hmax<float>(S[r]);
            }
            const es::simd<float, R> m2 = es::max<float>(m, bm), c = es::exp(m - m2);
            m = m2;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                P[r] = es::exp(S[r] - (float) m2[r]) * P[r];
                l[r] = (float) l[r] * (float) c[r] + hsum<16>(P[r]);
                #pragma unroll
                for (int s = 0; s < NS; ++s) acc[r][s] = acc[r][s] * (float) c[r];
            }
            for (int jj = 0; jj < 16; ++jj) {
                const uint32_t j = b * 16 + (uint32_t) jj;
                if (j >= a.T) break;  // rows past T are padding and may hold anything
                const float * vr = vb + (size_t) j * a.cols;
                #pragma unroll
                for (int s = 0; s < NS; ++s) {
                    const es::simd<float, 16> vv = load_head<D>(vr, s);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][s] = acc[r][s] + vv * (float) P[r][jj];
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t i = i0 + r;
            if (i < a.q0 || i >= a.q0 + a.nq) continue;
            const float lr = l[r];
            const float f = lr > 0.0f ? 1.0f / lr : 0.0f;
            #pragma unroll
            for (int s = 0; s < NS; ++s) {
                es::simd<float, 16> o = acc[r][s] * f;
                float * to = a.out + (size_t) i * a.H * D + (size_t) h * D + s * 16;
                if (D - s * 16 >= 16) o.copy_to(to);
                else es::simd<float, 8>(o.template select<8, 1>(0)).copy_to(to);
            }
        }
    });
}

// ---- audio encoders (../glint_backend.h, "Audio encoders"): two stages on either kind of buffer, and
// the causal stages on float32 buffers (the rotation is attn_prepare_axial_k with one table a row) ----

// Depthwise K x K convolution with a stride and a bias over a grid in raster order.
// kernel [C, K * K]: the float32 copy kf when the tensor has one, else kh; bias float [C].
template <typename E>
sycl::event conv2d_depthwise_k(sycl::queue & q, const E * x, const float * kf, const sycl::half * kh, const float * bias, E * out, uint32_t H, uint32_t W,
                               uint32_t stride, uint32_t C, uint32_t K) {
    const size_t oh = (H + stride - 1) / stride, ow = (W + stride - 1) / stride;
    return q.parallel_for(sycl::range<2>(oh * ow, C), [=](sycl::id<2> idx) {
        const size_t p = idx[0], c = idx[1];
        const int    y = (int) (p / ow * stride) - (int) (K / 2), xx = (int) (p % ow * stride) - (int) (K / 2);
        float s = 0.0f;
        for (int i = 0; i < (int) K; ++i) {
            if (y + i < 0 || y + i >= (int) H) continue;
            for (int j = 0; j < (int) K; ++j) {
                if (xx + j < 0 || xx + j >= (int) W) continue;
                const size_t ki = c * K * K + (size_t) i * K + (size_t) j;
                s += (kf ? kf[ki] : (float) kh[ki]) * (float) x[((size_t) (y + i) * W + (size_t) (xx + j)) * C + c];
            }
        }
        out[p * C + c] = (E) (s + bias[c]);
    });
}

// silu(x) = x * sigmoid(x), element-wise over n values. out may alias x.
template <typename E> sycl::event silu_k(sycl::queue & q, const E * x, E * out, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float v = (float) x[i[0]];
        out[i[0]] = (E) (v / (1.0f + sycl::exp(-v)));
    });
}

// The gated causal convolution: out = B * conv(C * X), bcx [T, 3d] = B, C, X; kernel [d, K] oldest tap first.
inline sycl::event conv_gate_w(sycl::queue & q, const float * bcx, const float * kf, const sycl::half * kh, float * out, size_t T, size_t d, size_t K) {
    return q.parallel_for(sycl::range<2>(T, d), [=](sycl::id<2> idx) {
        const size_t t = idx[0], c = idx[1];
        float s = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            if (t + k + 1 < K) continue;  // rows before the first contribute nothing
            const float * p = bcx + (t + k + 1 - K) * 3 * d;
            s += (kf ? kf[c * K + k] : (float) kh[c * K + k]) * (p[c] * p[2 * d + c]);
        }
        out[t * d + c] = bcx[t * 3 * d + d + c] * s;
    });
}

// Causal attention within a window: query i sees keys i - window < j <= i. One work item a query and
// head, over at most `window` keys: a softmax kept relative to the largest score so far, so the
// scores are computed once. For short windows (a speech encoder's 32); D <= WIN_MAX_D.
constexpr size_t WIN_MAX_D = 256;
inline sycl::event attn_window_w(sycl::queue & q, const float * qkv, float * out, size_t q0, size_t nq, size_t cols, size_t H, size_t Hk, size_t D, size_t window) {
    return q.parallel_for(sycl::range<2>(nq, H), [=](sycl::id<2> idx) {
        const size_t  i = q0 + idx[0], h = idx[1], kv = h / (H / Hk), lo = i + 1 > window ? i + 1 - window : 0;
        const float * qv = qkv + i * cols + h * D;
        const float   scale = 1.0f / sycl::sqrt((float) D);
        float acc[WIN_MAX_D];
        for (size_t d = 0; d < D; ++d) acc[d] = 0.0f;
        float top = 0.0f, sum = 0.0f;
        for (size_t j = lo; j <= i; ++j) {
            const float * k = qkv + j * cols + (H + kv) * D;
            const float * v = k + Hk * D;
            float s = 0.0f;
            for (size_t d = 0; d < D; ++d) s += qv[d] * k[d];
            s *= scale;
            if (j == lo) top = s;
            if (s > top) {
                const float f = sycl::exp(top - s);
                for (size_t d = 0; d < D; ++d) acc[d] *= f;
                sum *= f;
                top = s;
            }
            const float e = sycl::exp(s - top);
            sum += e;
            for (size_t d = 0; d < D; ++d) acc[d] += e * v[d];
        }
        float * o = out + i * H * D + h * D;
        for (size_t d = 0; d < D; ++d) o[d] = acc[d] / sum;
    });
}

}  // namespace gsk
