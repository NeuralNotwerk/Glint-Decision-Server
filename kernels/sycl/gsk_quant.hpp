// Glint SYCL kernels: the activation quantizer in front of every integer product.
//
//   x  [T x K] fp16, one token per row
//   x' = H128 (s * x) per block of 128        s = +-1 per column (fused into the weights), H orthonormal
//   step[t] = alpha * sqrt(mean(x'[t]^2))     (floor 1e-12 on the root)
//   code = clamp(round_half_even(x' / step), -2^(b-1), 2^(b-1) - 1)
//
// written straight into the layout the product kernel reads, Ap[t / 8][k / K'][t % 8][K' elements]
// (int8, or two 4-bit codes per byte, lower element in the low nibble).
//
// Arithmetic, fixed so that a CPU reference can reproduce it bit for bit (tests/ref.hpp):
//   fp16 -> fp32 exactly; sign flip on the fp16 bits; butterflies at strides 1, 2, 4, ..., 64 as
//   (a + b, a - b); then one multiply by 1/sqrt(128). Sum of squares: per block the 128 squares are
//   added lane-wise (lane = index mod 16) in index order into 16 running sums over the whole row,
//   which are then reduced pairwise (8 + 8, 4 + 4, 2 + 2, 1 + 1). IEEE divide and square root.
//
// One hardware thread per token row; the row is transformed twice (once for the step, once to emit
// codes), which costs less than holding the transformed row in memory.
#pragma once
#include "gsk_gemm.hpp"

namespace gsk {

inline constexpr int   HB     = 128;                    // Hadamard block
inline constexpr float HSCALE = 0.088388347648318441f;  // 1 / sqrt(128)

// device array of K fp16 sign-bit masks from K signs (+1 / -1)
inline void sign_masks(const int8_t * signs, size_t K, uint16_t * out) {
    for (size_t k = 0; k < K; ++k) out[k] = signs[k] < 0 ? 0x8000 : 0;
}

template <int H> ESIMD_INLINE void fwht_stage(es::simd<float, HB> & v) SYCL_ESIMD_FUNCTION {
    constexpr int R = HB / (2 * H);
    auto          m = v.template bit_cast_view<float, R, 2 * H>();
    es::simd<float, HB / 2> a = m.template select<R, 1, H, 1>(0, 0);
    es::simd<float, HB / 2> b = m.template select<R, 1, H, 1>(0, H);
    m.template select<R, 1, H, 1>(0, 0) = a + b;
    m.template select<R, 1, H, 1>(0, H) = a - b;
}

// one rotated block: H128 (s * x[0..127])
ESIMD_INLINE es::simd<float, HB> rot_block(const sycl::half * xp, const uint16_t * mp) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, HB> xb, m;
    xb.copy_from((const uint16_t *) xp, es::overaligned_tag<64>{});
    m.copy_from(mp, es::overaligned_tag<64>{});
    xb ^= m;
    es::simd<sycl::half, HB> h = xb.template bit_cast_view<sycl::half>();
    es::simd<float, HB>      v = es::convert<float>(h);
    fwht_stage<1>(v);
    fwht_stage<2>(v);
    fwht_stage<4>(v);
    fwht_stage<8>(v);
    fwht_stage<16>(v);
    fwht_stage<32>(v);
    fwht_stage<64>(v);
    return v * HSCALE;
}

// BITS = 8 or 4. x: [T x K] fp16 (64-byte aligned, K a multiple of 128). masks: [K] from sign_masks.
// ap: packed activations for `tiles` tiles (>= ceil(T / 8)); rows T .. 8 * tiles - 1 get zero codes.
// step: [8 * tiles] floats (zero for the padding rows).
template <int BITS>
sycl::event quantize(sycl::queue & q, const sycl::half * x, uint32_t T, uint32_t K, const uint16_t * masks, float alpha,
                     uint32_t tiles, uint8_t * ap, float * step, const std::vector<sycl::event> & deps = {}) {
    using namespace sycl;
    constexpr int  KP = BITS == 8 ? 32 : 64;  // codes per product instruction
    constexpr int  PB = HB / KP;              // 32-byte pieces per Hadamard block
    const uint32_t nblk = K / HB, ks = K / KP;
    return q.parallel_for(range<1>((size_t) tiles * RC), deps, [=](id<1> idx) SYCL_ESIMD_KERNEL {
        const uint32_t t  = (uint32_t) idx[0];
        uint8_t *      op = ap + (size_t) (t / RC) * ks * AB + (t % RC) * (AB / RC);
        if (t >= T) {
            es::simd<uint8_t, 32> z(0);
            for (uint32_t d = 0; d < ks; ++d) z.copy_to(op + (size_t) d * AB, es::overaligned_tag<32>{});
            step[t] = 0.0f;
            return;
        }
        const half * xr = x + (size_t) t * K;
        es::simd<float, 16> acc(0.0f);
        for (uint32_t b = 0; b < nblk; ++b) {
            es::simd<float, HB> v = rot_block(xr + (size_t) b * HB, masks + (size_t) b * HB);
            v                     = v * v;
#pragma unroll
            for (int g = 0; g < HB / 16; ++g) acc += v.template select<16, 1>(g * 16);
        }
        es::simd<float, 8> s8 = acc.template select<8, 1>(0) + acc.template select<8, 1>(8);
        es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
        es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
        es::simd<float, 1> ss = s2.template select<1, 1>(0) + s2.template select<1, 1>(1);
        es::simd<float, 1> rms = es::sqrt_ieee<float, 1>(es::div_ieee<float, 1>(ss, es::simd<float, 1>((float) K)));
        rms                    = es::max<float, 1>(rms, es::simd<float, 1>(1e-12f));
        const float st = alpha * (float) rms[0];
        step[t]        = st;
        const es::simd<float, HB> stv(st);
        constexpr float lo = (float) -(1 << (BITS - 1)), hi = (float) ((1 << (BITS - 1)) - 1);
        for (uint32_t b = 0; b < nblk; ++b) {
            es::simd<float, HB> v = rot_block(xr + (size_t) b * HB, masks + (size_t) b * HB);
            v                     = es::rnde<float, HB>(es::div_ieee<float, HB>(v, stv));
            v                     = es::min<float, HB>(es::max<float, HB>(v, es::simd<float, HB>(lo)), es::simd<float, HB>(hi));
            es::simd<int8_t, HB> c = es::convert<int8_t>(v);
            if constexpr (BITS == 8) {
#pragma unroll
                for (int p = 0; p < PB; ++p) {
                    es::simd<int8_t, 32> piece = c.template select<32, 1>(p * 32);
                    piece.copy_to((int8_t *) op + (size_t) (b * PB + p) * AB, es::overaligned_tag<32>{});
                }
            } else {
                es::simd<uint8_t, HB>     u  = c.template bit_cast_view<uint8_t>();
                es::simd<uint8_t, HB / 2> lo4 = u.template select<HB / 2, 2>(0);
                es::simd<uint8_t, HB / 2> hi4 = u.template select<HB / 2, 2>(1);
                es::simd<uint8_t, HB / 2> pk  = (lo4 & (uint8_t) 0xF) | (hi4 << (uint8_t) 4);
#pragma unroll
                for (int p = 0; p < PB; ++p) {
                    es::simd<uint8_t, 32> piece = pk.template select<32, 1>(p * 32);
                    piece.copy_to(op + (size_t) (b * PB + p) * AB, es::overaligned_tag<32>{});
                }
            }
        }
    });
}

// Float codes: step[t] = max(max|x[t]|, 1e-12) / 448, value = the E4M3 value nearest to x / step, ties to the even code,
// written as fp16 into the layout the product reads. No rotation. Rows T .. 8 * tiles - 1 get zeros.
inline sycl::event quantize_e4m3(sycl::queue & q, const sycl::half * x, uint32_t T, uint32_t K, uint32_t tiles, uint8_t * ap, float * step,
                                 const std::vector<sycl::event> & deps = {}) {
    using namespace sycl;
    constexpr int  W = 64;
    const uint32_t ks = K / 16;
    return q.parallel_for(range<1>((size_t) tiles * RC), deps, [=](id<1> idx) SYCL_ESIMD_KERNEL {
        const uint32_t t  = (uint32_t) idx[0];
        uint8_t *      op = ap + (size_t) (t / RC) * ks * AB + (t % RC) * (AB / RC);
        if (t >= T) {
            es::simd<uint8_t, 32> z(0);
            for (uint32_t d = 0; d < ks; ++d) z.copy_to(op + (size_t) d * AB, es::overaligned_tag<32>{});
            step[t] = 0.0f;
            return;
        }
        const half * xr = x + (size_t) t * K;
        es::simd<float, W> top(1e-12f);
        for (uint32_t k = 0; k < K; k += W) {
            es::simd<half, W> h;
            h.copy_from(xr + k, es::overaligned_tag<64>{});
            es::simd<float, W> v = es::convert<float>(h);
            top = es::max<float, W>(top, es::abs<float, W>(v));
        }
        const float st = (float) es::div_ieee<float, 1>(es::simd<float, 1>(es::hmax<float, float, W>(top)), es::simd<float, 1>(448.0f))[0];
        step[t]        = st;
        const es::simd<float, W> stv(st);
        for (uint32_t k = 0; k < K; k += W) {
            es::simd<half, W> h;
            h.copy_from(xr + k, es::overaligned_tag<64>{});
            es::simd<float, W>    v = es::div_ieee<float, W>(es::convert<float>(h), stv);
            es::simd<uint32_t, W> u = v.template bit_cast_view<uint32_t>();
            es::simd<uint32_t, W> a = es::min<uint32_t, W>(u & 0x7FFFFFFFu, es::simd<uint32_t, W>(0x43E00000u));  // |v|, at most 448
            // from 2^-6 on: the 23-bit fraction rounded to 3 bits; below: a multiple of 2^-9, by adding and taking off 2^14
            es::simd<uint32_t, W> r = (a + 0x7FFFFu + ((a >> 20) & 1u)) & 0xFFF00000u;
            es::simd<float, W>    f = a.template bit_cast_view<float>();
            es::simd<float, W>    s = f + 0x1p14f;
            s                       = s - 0x1p14f;
            es::simd<uint32_t, W> su = s.template bit_cast_view<uint32_t>();
            r.merge(su, a < 0x3C800000u);
            es::simd<uint32_t, W> sg = u & 0x80000000u;
            sg.merge(0u, r == 0u);  // zero has one code, 0x00
            r |= sg;
            es::simd<float, W> out = r.template bit_cast_view<float>();
            es::simd<half, W>  oh  = es::convert<half>(out);
#pragma unroll
            for (int p = 0; p < W / 16; ++p) {
                es::simd<half, 16> piece = oh.template select<16, 1>(p * 16);
                piece.copy_to((half *) (op + (size_t) (k / 16 + p) * AB), es::overaligned_tag<32>{});
            }
        }
    });
}

// Option "inputs=float16": the activations of float codes as fp16 values, x / step, without the step to E4M3 or NVFP4. The product
// multiplies fp16 either way, so this only leaves a rounding out. step[t] = max(max|x[t]|, 1e-12) / 448.
inline sycl::event quantize_half(sycl::queue & q, const sycl::half * x, uint32_t T, uint32_t K, uint32_t tiles, uint8_t * ap, float * step) {
    using namespace sycl;
    constexpr int  W = 64;
    const uint32_t ks = K / 16;
    return q.parallel_for(range<1>((size_t) tiles * RC), [=](id<1> idx) SYCL_ESIMD_KERNEL {
        const uint32_t t  = (uint32_t) idx[0];
        uint8_t *      op = ap + (size_t) (t / RC) * ks * AB + (t % RC) * (AB / RC);
        if (t >= T) {
            es::simd<uint8_t, 32> z(0);
            for (uint32_t d = 0; d < ks; ++d) z.copy_to(op + (size_t) d * AB, es::overaligned_tag<32>{});
            step[t] = 0.0f;
            return;
        }
        const half * xr = x + (size_t) t * K;
        es::simd<float, W> top(1e-12f);
        for (uint32_t k = 0; k < K; k += W) {
            es::simd<half, W> h;
            h.copy_from(xr + k, es::overaligned_tag<64>{});
            es::simd<float, W> v = es::convert<float>(h);
            top = es::max<float, W>(top, es::abs<float, W>(v));
        }
        const float st = (float) es::div_ieee<float, 1>(es::simd<float, 1>(es::hmax<float, float, W>(top)), es::simd<float, 1>(448.0f))[0];
        step[t]        = st;
        const es::simd<float, W> stv(st);
        for (uint32_t k = 0; k < K; k += W) {
            es::simd<half, W> h;
            h.copy_from(xr + k, es::overaligned_tag<64>{});
            es::simd<float, W> v  = es::div_ieee<float, W>(es::convert<float>(h), stv);
            es::simd<half, W>  oh = es::convert<half>(v);
#pragma unroll
            for (int p = 0; p < W / 16; ++p) {
                es::simd<half, 16> piece = oh.template select<16, 1>(p * 16);
                piece.copy_to((half *) (op + (size_t) (k / 16 + p) * AB), es::overaligned_tag<32>{});
            }
        }
    });
}

// NVFP4 activations (glint_backend.h, "Float codes"): step[t] = max(max|x[t]|, 1e-12) / 2688; a block of 16 takes the
// E4M3 scale S nearest to its largest magnitude / step / 6 (at least 2^-9), and each value the E2M1 value v nearest to
// x / (step * S), ties to the even code. v * S is written as fp16, exactly, and S as a byte to scales[T][K / 16].
inline sycl::event quantize_nvfp4(sycl::queue & q, const sycl::half * x, uint32_t T, uint32_t K, uint32_t tiles, uint8_t * ap, uint8_t * scales, float * step) {
    using namespace sycl;
    constexpr int  W = 128, NBK = W / 16;
    const uint32_t ks = K / 16;
    return q.parallel_for(range<1>((size_t) tiles * RC), [=](id<1> idx) SYCL_ESIMD_KERNEL {
        const uint32_t t  = (uint32_t) idx[0];
        uint8_t *      op = ap + (size_t) (t / RC) * ks * AB + (t % RC) * (AB / RC);
        if (t >= T) {
            es::simd<uint8_t, 32> z(0);
            for (uint32_t d = 0; d < ks; ++d) z.copy_to(op + (size_t) d * AB, es::overaligned_tag<32>{});
            step[t] = 0.0f;
            return;
        }
        const half * xr = x + (size_t) t * K;
        es::simd<float, W> top(1e-12f);
        for (uint32_t k = 0; k < K; k += W) {
            es::simd<half, W> h;
            h.copy_from(xr + k, es::overaligned_tag<64>{});
            es::simd<float, W> v = es::convert<float>(h);
            top = es::max<float, W>(top, es::abs<float, W>(v));
        }
        const float st = (float) es::div_ieee<float, 1>(es::simd<float, 1>(es::hmax<float, float, W>(top)), es::simd<float, 1>(2688.0f))[0];
        step[t]        = st;
        for (uint32_t k = 0; k < K; k += W) {
            es::simd<half, W> h;
            h.copy_from(xr + k, es::overaligned_tag<64>{});
            es::simd<float, W>   v = es::convert<float>(h), m = es::abs<float, W>(v);
            es::simd<float, NBK> bm;
#pragma unroll
            for (int b = 0; b < NBK; ++b) {
                es::simd<float, 16> g = m.template select<16, 1>(b * 16);
                bm[b] = es::hmax<float, float, 16>(g);
            }
            bm = es::div_ieee<float, NBK>(es::div_ieee<float, NBK>(bm, es::simd<float, NBK>(st)), es::simd<float, NBK>(6.0f));
            // the E4M3 code of a value that is not negative, at least 1
            es::simd<uint32_t, NBK> bu = bm.template bit_cast_view<uint32_t>();
            bu = es::min<uint32_t, NBK>(bu, es::simd<uint32_t, NBK>(0x43E00000u));
            es::simd<uint32_t, NBK> bc = ((bu + 0x7FFFFu + ((bu >> 20) & 1u)) >> 20) - 960u;
            es::simd<float, NBK>    bf = bu.template bit_cast_view<float>();
            bf                         = bf + 0x1p14f;
            es::simd<uint32_t, NBK> lo = bf.template bit_cast_view<uint32_t>();
            lo &= 0xFu;
            bc.merge(lo, bu < 0x3C800000u);
            bc.merge(1u, bc == 0u);
            es::simd<uint8_t, NBK> bytes = es::convert<uint8_t>(bc);
            bytes.copy_to(scales + (size_t) t * (K / 16) + k / 16, es::overaligned_tag<8>{});
            es::simd<uint32_t, NBK> hv = (bc + 960u) << 20;
            es::simd<float, NBK>    S = hv.template bit_cast_view<float>(), sub = es::convert<float>(bc) * 0x1p-9f;
            S.merge(sub, bc < 8u);
            es::simd<float, W> Sv;
#pragma unroll
            for (int b = 0; b < NBK; ++b) Sv.template select<16, 1>(b * 16) = es::simd<float, 16>((float) S[b]);
            es::simd<float, W>    r = es::div_ieee<float, W>(v, Sv * st);
            es::simd<uint32_t, W> u = r.template bit_cast_view<uint32_t>();
            es::simd<uint32_t, W> a = es::min<uint32_t, W>(u & 0x7FFFFFFFu, es::simd<uint32_t, W>(0x40C00000u));  // |r|, at most 6
            // from 1 on: one fraction bit; below: a multiple of a half, by adding and taking off 2^22
            es::simd<uint32_t, W> e = (a + 0x1FFFFFu + ((a >> 22) & 1u)) & 0xFFC00000u;
            es::simd<float, W>    f = a.template bit_cast_view<float>();
            f                       = f + 0x1p22f;
            f                       = f - 0x1p22f;
            es::simd<uint32_t, W> fu = f.template bit_cast_view<uint32_t>();
            e.merge(fu, a < 0x3F800000u);
            es::simd<uint32_t, W> sg = u & 0x80000000u;
            sg.merge(0u, e == 0u);  // zero has one code
            e |= sg;
            es::simd<float, W> o = e.template bit_cast_view<float>();
            es::simd<half, W>  oh = es::convert<half>(es::simd<float, W>(o * Sv));
#pragma unroll
            for (int p = 0; p < W / 16; ++p) {
                es::simd<half, 16> piece = oh.template select<16, 1>(p * 16);
                piece.copy_to((half *) (op + (size_t) (k / 16 + p) * AB), es::overaligned_tag<32>{});
            }
        }
    });
}

// Epilogue on its own (the product kernel can also apply it on store): y[t, o] = float(acc[t, o]) *
// (scale[o] * step[t]) as fp16. One thread per (token, 16 outputs x 16).
inline sycl::event scale_out(sycl::queue & q, const int32_t * acc, uint32_t T, uint32_t O, const float * step,
                             const float * scale, sycl::half * y, const std::vector<sycl::event> & deps = {}) {
    using namespace sycl;
    constexpr int  W = 128;
    return q.parallel_for(range<2>(T, O / W), deps, [=](id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t t = idx[0], o0 = idx[1] * W;
        es::simd<int, W> a;
        a.copy_from(acc + t * O + o0, es::overaligned_tag<64>{});
        es::simd<float, W> sc;
        sc.copy_from(scale + o0);
        es::simd<float, W>      f = es::convert<float>(a) * (sc * step[t]);
        es::simd<sycl::half, W> h = es::convert<sycl::half>(f);
        h.copy_to(y + t * O + o0, es::overaligned_tag<64>{});
    });
}

}  // namespace gsk
