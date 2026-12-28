// The float work between the matrix products, in NEON. Same results as ../cpu/glint_cpu.cpp up to rounding: the
// quantizers' codes are the same bit for bit (the same operations in the same order); attention, exp and erf differ in the last digits.
// The CPU backend keeps its plain loops, because it is the reference the others are held to.
#pragma once
#include "../glint_backend.h"
#include "../glint_float8.h"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace neon {

inline float32x4_t poly(float32x4_t x, const float* c, int n) { // c[0] + c[1] x + ...
    float32x4_t r = vdupq_n_f32(c[n - 1]);
    for (int i = n - 2; i >= 0; i--) r = vfmaq_f32(vdupq_n_f32(c[i]), r, x);
    return r;
}

// e^x, within 1e-7 of its size; 0 below -87, the value at 88 above it. Coefficients: our own least-maximum fits.
inline float32x4_t exp(float32x4_t x) {
    static const float C[] = {0.50000001f, 0.166665189f, 0.0416662059f, 0.0083688878f, 0.00139504861f};
    const uint32x4_t in = vcgeq_f32(x, vdupq_n_f32(-87.0f));
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
    const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693359375f), n, -2.12194440e-4f);
    const float32x4_t p = vaddq_f32(vdupq_n_f32(1.0f), vfmaq_f32(r, vmulq_f32(r, r), poly(r, C, 5)));
    const float32x4_t v = vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), in));
}

// erf(x) within 1e-7
inline float32x4_t erf(float32x4_t x) {
    static const float L[] = {0.12837915f, -0.376124943f, 0.112818028f, -0.0267655665f, 0.00499097964f, -0.00059768912f};
    static const float H[] = {1.12855774f, 0.635597296f, 0.105317479f, -0.0227323602f, 0.00296641103f, -6.28051966e-05f, -4.29690196e-05f, 4.72243136e-06f};
    const float32x4_t a = vabsq_f32(x), t = vminq_f32(a, vdupq_n_f32(3.95f));
    const float32x4_t low = vfmaq_f32(x, x, poly(vmulq_f32(x, x), L, 6));
    const float32x4_t high = vsubq_f32(vdupq_n_f32(1.0f), exp(vnegq_f32(vmulq_f32(t, poly(t, H, 8)))));
    return vbslq_f32(vcltq_f32(a, vdupq_n_f32(0.93f)), low, vbslq_f32(vdupq_n_u32(0x80000000u), x, high));
}

inline float32x4_t sigmoid(float32x4_t x) { return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), exp(vnegq_f32(x)))); }
inline float32x4_t gelu(float32x4_t x) { return vmulq_f32(vmulq_n_f32(x, 0.5f), vaddq_f32(vdupq_n_f32(1.0f), erf(vmulq_n_f32(x, 0.70710678118654752440f)))); }

// f(load) for every four, the last ones through a padded copy
template <class F>
inline void each(uint64_t n, F f) {
    uint64_t k = 0;
    for (; k + 4 <= n; k += 4) f(k, 4);
    if (k < n) f(k, static_cast<int>(n - k));
}
inline float32x4_t load(const float* p, int n) {
    if (n == 4) return vld1q_f32(p);
    float v[4] = {0, 0, 0, 0};
    std::memcpy(v, p, n * 4);
    return vld1q_f32(v);
}
inline void store(float* p, float32x4_t v, int n) {
    if (n == 4) return vst1q_f32(p, v);
    float t[4];
    vst1q_f32(t, v);
    std::memcpy(p, t, n * 4);
}

/* ------------------------------------------------------------------ attention */

// C[m, 8] = A[m, n] x B[n, 8]; m up to 8. B is one packed panel.
template <int m>
inline void panel(uint64_t n, const float* a, uint64_t lda, const float* b, float* c, uint64_t ldc) {
    float32x4_t s[m][2];
    for (int i = 0; i < m; i++) s[i][0] = s[i][1] = vdupq_n_f32(0);
    uint64_t l = 0;
    for (; l + 4 <= n; l += 4) {
        float32x4_t v[m];
        for (int i = 0; i < m; i++) v[i] = vld1q_f32(a + i * lda + l);
#define GLN_STEP(q)                                                                         \
    {                                                                                       \
        const float32x4_t b0 = vld1q_f32(b + (l + q) * 8), b1 = vld1q_f32(b + (l + q) * 8 + 4); \
        for (int i = 0; i < m; i++) {                                                       \
            s[i][0] = vfmaq_laneq_f32(s[i][0], b0, v[i], q);                                \
            s[i][1] = vfmaq_laneq_f32(s[i][1], b1, v[i], q);                                \
        }                                                                                   \
    }
        GLN_STEP(0) GLN_STEP(1) GLN_STEP(2) GLN_STEP(3)
#undef GLN_STEP
    }
    for (; l < n; l++)
        for (int i = 0; i < m; i++) {
            s[i][0] = vfmaq_n_f32(s[i][0], vld1q_f32(b + l * 8), a[i * lda + l]);
            s[i][1] = vfmaq_n_f32(s[i][1], vld1q_f32(b + l * 8 + 4), a[i * lda + l]);
        }
    for (int i = 0; i < m; i++) vst1q_f32(c + i * ldc, s[i][0]), vst1q_f32(c + i * ldc + 4, s[i][1]);
}
inline void rows(uint64_t m, uint64_t n, const float* a, uint64_t lda, const float* b, float* c, uint64_t ldc) {
    for (; m >= 8; m -= 8, a += 8 * lda, c += 8 * ldc) panel<8>(n, a, lda, b, c, ldc);
    if (m & 4) panel<4>(n, a, lda, b, c, ldc), a += 4 * lda, c += 4 * ldc;
    if (m & 2) panel<2>(n, a, lda, b, c, ldc), a += 2 * lda, c += 2 * ldc;
    if (m & 1) panel<1>(n, a, lda, b, c, ldc);
}

// [first, last) of the keys row i sees, when they are one run; false for a mask with holes
struct Mask {
    const glint_mask* m;
    uint64_t T;
    bool allows(uint64_t i, uint64_t j) const {
        if (m->kind == GLINT_MASK_WINDOW) return j <= i && j + m->window > i;
        if (m->kind == GLINT_MASK_BRANCH) return j <= i && (j < m->state_len || m->group[j] == m->group[i]);
        if (m->kind == GLINT_MASK_NEAR) return (i > j ? i - j : j - i) <= m->window && (!m->group || m->group[i] == m->group[j]);
        return i < m->state_len || j < m->state_len || m->group[i] == m->group[j];
    }
    bool one_run() const { return m->kind == GLINT_MASK_WINDOW || m->kind == GLINT_MASK_NEAR; }
    void run(uint64_t i, uint64_t* first, uint64_t* last) const {
        if (m->kind == GLINT_MASK_WINDOW) {
            *first = i + 1 > m->window ? i + 1 - m->window : 0, *last = i + 1;
            return;
        }
        uint64_t lo = i > m->window ? i - m->window : 0, hi = std::min<uint64_t>(T, i + static_cast<uint64_t>(m->window) + 1);
        if (m->group) { // rows of one group are one run
            while (m->group[lo] != m->group[i]) lo++;
            while (m->group[hi - 1] != m->group[i]) hi--;
        }
        *first = lo, *last = hi;
    }
};

// e^(row - its largest) / their sum, over [0, n); `hole` (or nullptr): 0 where a key is not seen
inline void softmax(float* row, uint64_t n, const uint32_t* seen) {
    const float32x4_t low = vdupq_n_f32(-INFINITY);
    float32x4_t top = low;
    const auto at = [&](uint64_t j, int k) {
        float32x4_t v = load(row + j, k);
        if (seen || k < 4) {
            uint32_t s[4] = {0, 0, 0, 0};
            for (int l = 0; l < k; l++) s[l] = seen ? seen[j + l] : 0xffffffffu;
            v = vbslq_f32(vld1q_u32(s), v, low);
        }
        return v;
    };
    each(n, [&](uint64_t j, int k) { top = vmaxq_f32(top, at(j, k)); });
    const float32x4_t m = vdupq_n_f32(vmaxvq_f32(top));
    float32x4_t sum = vdupq_n_f32(0);
    each(n, [&](uint64_t j, int k) {
        const float32x4_t p = exp(vsubq_f32(at(j, k), m));
        sum = vaddq_f32(sum, p);
        store(row + j, p, k);
    });
    const float total = vaddvq_f32(sum), inv = total > 0 ? 1.0f / total : 0.0f;
    each(n, [&](uint64_t j, int k) { store(row + j, vmulq_n_f32(load(row + j, k), inv), k); });
}

// glint_attention, its arguments checked by the caller.
inline void attention(int threads, const float* qkv, uint64_t T, uint64_t D, uint64_t H, uint64_t Hk, const float* gate, const glint_mask* mask, uint64_t q0,
                      uint64_t nq, float* out) {
    if (!nq) return;
    const Mask see{mask, T};
    const uint64_t QB = 32, rep = H / Hk, cols = (H + 2 * Hk) * D, blocks = (nq + QB - 1) / QB;
    uint64_t k0 = 0, k1 = T, none;
    if (see.one_run()) see.run(q0, &k0, &none), see.run(q0 + nq - 1, &none, &k1);
    else if (mask->kind == GLINT_MASK_BRANCH) k1 = q0 + nq;
    const uint64_t n = k1 - k0, wide = (n + 7) / 8 * 8, Dw = (D + 7) / 8 * 8;
    // keys [n / 8][D][8], values [D / 8][n][8]: what one inner product of the kernel reads lies together
    std::vector<float> keys(Hk * wide * D), vals(Hk * Dw * n);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
#pragma omp parallel num_threads(threads)
    {
#pragma omp for collapse(2) schedule(static)
        for (int64_t g = 0; g < static_cast<int64_t>(Hk); g++)
            for (int64_t p = 0; p < static_cast<int64_t>(wide / 8); p++) {
                for (uint64_t j = p * 8; j < std::min<uint64_t>(n, p * 8 + 8); j++) {
                    const float* k = qkv + (k0 + j) * cols + (H + g) * D;
                    const float* v = k + Hk * D;
                    float* kp = &keys[(g * wide + p * 8) * D + j % 8];
                    for (uint64_t d = 0; d < D; d++) kp[d * 8] = k[d] * scale;
                    for (uint64_t d = 0; d < D; d += 8) std::memcpy(&vals[(g * Dw + d) * n + j * 8], v + d, std::min<uint64_t>(8, D - d) * 4);
                }
            }
        std::vector<float> sc, acc(QB * Dw);
        std::vector<uint32_t> seen;
        int64_t seen_block = -1;
#pragma omp for collapse(2) schedule(dynamic, 1)
        for (int64_t blk = 0; blk < static_cast<int64_t>(blocks); blk++)
            for (int64_t h = 0; h < static_cast<int64_t>(H); h++) {
                const uint64_t i0 = q0 + blk * QB, nb = std::min(QB, q0 + nq - i0), g = h / rep;
                uint64_t j0 = 0, j1 = n, lo[QB], hi[QB];
                if (see.one_run()) {
                    for (uint64_t q = 0; q < nb; q++) see.run(i0 + q, &lo[q], &hi[q]), lo[q] -= k0, hi[q] -= k0;
                    j0 = lo[0] / 8 * 8, j1 = hi[nb - 1]; // both ends grow with the row
                } else {
                    if (mask->kind == GLINT_MASK_BRANCH) j1 = i0 + nb;
                    if (seen_block != blk) {
                        seen.resize(QB * n);
                        for (uint64_t q = 0; q < nb; q++)
                            for (uint64_t j = 0; j < j1; j++) seen[q * n + j] = see.allows(i0 + q, j) ? 0xffffffffu : 0;
                        seen_block = blk;
                    }
                }
                const uint64_t span = j1 - j0, ld = (span + 7) / 8 * 8;
                if (sc.size() < QB * ld) sc.resize(QB * ld);
                for (uint64_t p = 0; p < ld; p += 8) rows(nb, D, qkv + i0 * cols + h * D, cols, &keys[(g * wide + j0 + p) * D], &sc[p], ld);
                for (uint64_t q = 0; q < nb; q++) {
                    float* row = &sc[q * ld];
                    if (see.one_run()) {
                        const uint64_t a = lo[q] - j0, b = hi[q] - j0;
                        std::fill(row, row + a, 0.0f), std::fill(row + b, row + span, 0.0f);
                        softmax(row + a, b - a, nullptr);
                    } else softmax(row, span, &seen[q * n]);
                }
                for (uint64_t d = 0; d < D; d += 8) rows(nb, span, sc.data(), ld, &vals[(g * Dw + d) * n + j0 * 8], &acc[d], Dw);
                for (uint64_t q = 0; q < nb; q++) {
                    float* o = out + (i0 + q) * H * D + h * D;
                    const float by = gate ? 1.0f / (1.0f + std::exp(-gate[(i0 + q) * H + h])) : 1.0f;
                    for (uint64_t d = 0; d < D; d++) o[d] = acc[q * Dw + d] * by;
                }
            }
    }
}

/* ------------------------------------------------------------------ quantizers: the reference's codes, bit for bit */

// The transform of ../cpu/glint_cpu.cpp (fwht128), its stages in the same order, so with the same roundings.
inline void fwht128(float* x) {
    for (int i = 0; i < 128; i += 8) { // the stages of 1 and 2, inside a register
        const float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
        const float32x4_t e = vtrn1q_f32(a, b), o = vtrn2q_f32(a, b), s = vaddq_f32(e, o), d = vsubq_f32(e, o);
        const float64x2_t p = vreinterpretq_f64_f32(vtrn1q_f32(s, d)), q = vreinterpretq_f64_f32(vtrn2q_f32(s, d));
        const float32x4_t l = vreinterpretq_f32_f64(vtrn1q_f64(p, q)), h = vreinterpretq_f32_f64(vtrn2q_f64(p, q));
        const float64x2_t t = vreinterpretq_f64_f32(vaddq_f32(l, h)), u = vreinterpretq_f64_f32(vsubq_f32(l, h));
        vst1q_f32(x + i, vreinterpretq_f32_f64(vtrn1q_f64(t, u))), vst1q_f32(x + i + 4, vreinterpretq_f32_f64(vtrn2q_f64(t, u)));
    }
    const auto two = [x](int h) { // the stages of h and 2h
        for (int i = 0; i < 128; i += 4 * h)
            for (int j = i; j < i + h; j += 4) {
                const float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + j + h), c = vld1q_f32(x + j + 2 * h), d = vld1q_f32(x + j + 3 * h);
                const float32x4_t p = vaddq_f32(a, b), q = vsubq_f32(a, b), r = vaddq_f32(c, d), s = vsubq_f32(c, d);
                vst1q_f32(x + j, vaddq_f32(p, r)), vst1q_f32(x + j + h, vaddq_f32(q, s));
                vst1q_f32(x + j + 2 * h, vsubq_f32(p, r)), vst1q_f32(x + j + 3 * h, vsubq_f32(q, s));
            }
    };
    two(4), two(16);
    for (int j = 0; j < 64; j += 4) {
        const float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + j + 64);
        vst1q_f32(x + j, vaddq_f32(a, b)), vst1q_f32(x + j + 64, vsubq_f32(a, b));
    }
}

// One row of the integer quantizer; d is a multiple of 128. Returns the step.
inline float quantize(const float* x, const float* signs, uint64_t d, float alpha, uint32_t bits, float* tmp, int8_t* codes) {
    const float norm = 1.0f / std::sqrt(128.0f);
    for (uint64_t k = 0; k < d; k += 4) vst1q_f32(tmp + k, vmulq_f32(vld1q_f32(x + k), vld1q_f32(signs + k)));
    float64x2_t ss[4] = {vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)}; // float64: the order of the adds does not reach the float32 below
    for (uint64_t b = 0; b < d; b += 128) {
        fwht128(tmp + b);
        for (uint64_t k = b; k < b + 128; k += 8) {
            const float32x4_t p = vmulq_n_f32(vld1q_f32(tmp + k), norm), q = vmulq_n_f32(vld1q_f32(tmp + k + 4), norm);
            vst1q_f32(tmp + k, p), vst1q_f32(tmp + k + 4, q);
            const float64x2_t p0 = vcvt_f64_f32(vget_low_f32(p)), p1 = vcvt_high_f64_f32(p), q0 = vcvt_f64_f32(vget_low_f32(q)), q1 = vcvt_high_f64_f32(q);
            ss[0] = vfmaq_f64(ss[0], p0, p0), ss[1] = vfmaq_f64(ss[1], p1, p1), ss[2] = vfmaq_f64(ss[2], q0, q0), ss[3] = vfmaq_f64(ss[3], q1, q1);
        }
    }
    const double sum = vaddvq_f64(vaddq_f64(vaddq_f64(ss[0], ss[1]), vaddq_f64(ss[2], ss[3])));
    const float rms = std::max(std::sqrt(static_cast<float>(sum / static_cast<double>(d))), 1e-12f), step = alpha * rms;
    const float32x4_t s = vdupq_n_f32(step);
    const int8x16_t lo = vdupq_n_s8(static_cast<int8_t>(-(1 << (bits - 1)))), hi = vdupq_n_s8(static_cast<int8_t>((1 << (bits - 1)) - 1));
    for (uint64_t k = 0; k < d; k += 16) { // to the nearest, ties to even; the narrowing saturates
        int32x4_t v[4];
        for (int i = 0; i < 4; i++) v[i] = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(tmp + k + 4 * i), s));
        const int8x16_t c = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(v[0]), vqmovn_s32(v[1]))), vqmovn_s16(vcombine_s16(vqmovn_s32(v[2]), vqmovn_s32(v[3]))));
        vst1q_s8(codes + k, vminq_s8(vmaxq_s8(c, lo), hi));
    }
    return step;
}

// glf::e4m3_code, four at a time
inline uint32x4_t e4m3_code(float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v), a = vminq_u32(vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x43E00000u));
    const uint32x4_t big = vsubq_u32(vshrq_n_u32(vaddq_u32(vaddq_u32(a, vdupq_n_u32(0x7FFFFu)), vandq_u32(vshrq_n_u32(a, 20), vdupq_n_u32(1))), 20), vdupq_n_u32(120u << 3));
    const uint32x4_t small = vandq_u32(vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(a), vdupq_n_f32(0x1p14f))), vdupq_n_u32(0xF));
    const uint32x4_t c = vbslq_u32(vcgeq_u32(a, vdupq_n_u32(0x3C800000u)), big, small);
    return vorrq_u32(c, vandq_u32(vandq_u32(vshrq_n_u32(u, 24), vdupq_n_u32(0x80)), vtstq_u32(c, c)));
}
inline float quantize_e4m3(const float* x, uint64_t d, int8_t* codes) {
    float32x4_t t = vdupq_n_f32(1e-12f);
    each(d, [&](uint64_t k, int n) { t = vmaxq_f32(t, vabsq_f32(load(x + k, n))); });
    const float step = vmaxvq_f32(t) / glf::E4M3_MAX;
    const float32x4_t s = vdupq_n_f32(step);
    uint64_t k = 0;
    for (; k + 8 <= d; k += 8) {
        const uint16x8_t c = vcombine_u16(vmovn_u32(e4m3_code(vdivq_f32(vld1q_f32(x + k), s))), vmovn_u32(e4m3_code(vdivq_f32(vld1q_f32(x + k + 4), s))));
        vst1_s8(codes + k, vreinterpret_s8_u8(vmovn_u16(c)));
    }
    for (; k < d; k++) codes[k] = static_cast<int8_t>(glf::e4m3_code(x[k] / step));
    return step;
}

/* ------------------------------------------------------------------ activations and norms */

// glint_activate for one row; false: not one of these
inline bool activate(uint32_t kind, const float* v, const float* bias, uint64_t n, float* o) {
    const auto at = [&](uint64_t k, int c) { return bias ? vaddq_f32(load(v + k, c), load(bias + k, c)) : load(v + k, c); };
    if (kind == GLINT_ACT_GEGLU) each(n, [&](uint64_t k, int c) { store(o + k, vmulq_f32(gelu(at(k, c)), at(n + k, c)), c); });
    else if (kind == GLINT_ACT_GELU) each(n, [&](uint64_t k, int c) { store(o + k, gelu(at(k, c)), c); });
    else return false;
    return true;
}
inline float32x4_t silu(float32x4_t x) { return vmulq_f32(x, sigmoid(x)); }
inline void swiglu(const float* a, const float* b, uint64_t n, float* o) {
    each(n, [&](uint64_t k, int c) { store(o + k, vmulq_f32(silu(load(a + k, c)), load(b + k, c)), c); });
}
} // namespace neon
