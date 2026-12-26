// Glint SYCL kernels: float operations between the integer products. fp16 in device memory, fp32 in
// registers. Only the two below exist so far; depthwise conv, RoPE and attention are not written.
#pragma once
#include "gsk_gemm.hpp"

namespace gsk {

// SwiGLU gate of the feed-forward block: y[t, j] = silu(a[t, j]) * b[t, j] = a * b / (1 + exp(-a)).
// a, b, y: fp16 rows of n elements (n a multiple of 128) at the given row strides (in elements;
// every row 64-byte aligned). y may alias a or b.
inline sycl::event swiglu(sycl::queue & q, const sycl::half * a, size_t a_stride, const sycl::half * b, size_t b_stride,
                          sycl::half * y, size_t y_stride, uint32_t T, uint32_t n, const std::vector<sycl::event> & deps = {}) {
    using namespace sycl;
    constexpr int W = 128;
    return q.parallel_for(range<2>(T, n / W), deps, [=](id<2> idx) SYCL_ESIMD_KERNEL {
        const size_t t = idx[0], o = idx[1] * W;
        es::simd<half, W> ha, hb;
        ha.copy_from(a + t * a_stride + o, es::overaligned_tag<64>{});
        hb.copy_from(b + t * b_stride + o, es::overaligned_tag<64>{});
        es::simd<float, W> fa = es::convert<float>(ha), fb = es::convert<float>(hb);
        es::simd<float, W> e  = es::exp(es::simd<float, W>(0.0f) - fa);
        es::simd<float, W> r  = (fa * fb) / (e + 1.0f);
        es::simd<half, W>  h  = es::convert<half>(r);
        h.copy_to(y + t * y_stride + o, es::overaligned_tag<64>{});
    });
}

// RMSNorm over each token row: y[t, k] = x[t, k] / sqrt(mean_k(x[t]^2) + eps) * weight[k] (+ res[t, k]).
// x, y, res: fp16 [T x K], K a multiple of 128; weight: float [K]; res may be null. y may alias x or res.
// The sum of squares is taken in the same order as the quantizer's (16 lane sums, pairwise reduce).
inline sycl::event rmsnorm(sycl::queue & q, const sycl::half * x, sycl::half * y, uint32_t T, uint32_t K, const float * weight,
                           float eps, const sycl::half * res = nullptr, const std::vector<sycl::event> & deps = {}) {
    using namespace sycl;
    constexpr int W = 128;
    return q.parallel_for(range<1>(T), deps, [=](id<1> idx) SYCL_ESIMD_KERNEL {
        const half * xr = x + idx[0] * K;
        half *       yr = y + idx[0] * K;
        es::simd<float, 16> acc(0.0f);
        for (uint32_t b = 0; b < K / W; ++b) {
            es::simd<half, W> h;
            h.copy_from(xr + (size_t) b * W, es::overaligned_tag<64>{});
            es::simd<float, W> v = es::convert<float>(h);
            v                    = v * v;
#pragma unroll
            for (int g = 0; g < W / 16; ++g) acc += v.template select<16, 1>(g * 16);
        }
        es::simd<float, 8> s8 = acc.template select<8, 1>(0) + acc.template select<8, 1>(8);
        es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
        es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
        es::simd<float, 1> ss = s2.template select<1, 1>(0) + s2.template select<1, 1>(1);
        es::simd<float, 1> m  = es::div_ieee<float, 1>(ss, es::simd<float, 1>((float) K)) + eps;
        es::simd<float, 1> rs = es::div_ieee<float, 1>(es::simd<float, 1>(1.0f), es::sqrt_ieee<float, 1>(m));
        const float inv = rs[0];
        for (uint32_t b = 0; b < K / W; ++b) {
            es::simd<half, W> h;
            h.copy_from(xr + (size_t) b * W, es::overaligned_tag<64>{});
            es::simd<float, W> wv;
            wv.copy_from(weight + (size_t) b * W, es::overaligned_tag<64>{});
            es::simd<float, W> v = (es::convert<float>(h) * inv) * wv;
            if (res) {
                es::simd<half, W> hr;
                hr.copy_from(res + idx[0] * K + (size_t) b * W, es::overaligned_tag<64>{});
                v = v + es::convert<float>(hr);
            }
            es::simd<half, W>  o = es::convert<half>(v);
            o.copy_to(yr + (size_t) b * W, es::overaligned_tag<64>{});
        }
    });
}

}  // namespace gsk
