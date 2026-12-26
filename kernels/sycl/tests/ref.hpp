// CPU references for the quantizer and the epilogue, in the arithmetic the device kernels document
// (gsk_quant.hpp). Compile with -fp-model=precise -ffp-contract=off: the operation order is the point.
#pragma once
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace ref {

inline float  h2f(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t f2h(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }

inline constexpr int   HB     = 128;
inline constexpr float HSCALE = 0.088388347648318441f;

// H128 (s * x[0..127]) for one block
inline void rot_block(const uint16_t * x, const int8_t * signs, float * v) {
    for (int i = 0; i < HB; ++i) v[i] = h2f((uint16_t) (x[i] ^ (signs[i] < 0 ? 0x8000 : 0)));
    for (int h = 1; h < HB; h *= 2)
        for (int i = 0; i < HB; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b; v[j + h] = a - b;
            }
    for (int i = 0; i < HB; ++i) v[i] = v[i] * HSCALE;
}

// One row. codes: K int8. Returns the step. If `pre` is given it receives x' / step before rounding.
inline float quant_row(const uint16_t * x, size_t K, const int8_t * signs, float alpha, int bits, int8_t * codes, float * pre = nullptr) {
    float acc[16] = { 0 }, v[HB];
    for (size_t b = 0; b < K / HB; ++b) {
        rot_block(x + b * HB, signs + b * HB, v);
        for (int i = 0; i < HB; ++i) { float s = v[i] * v[i]; acc[i % 16] = acc[i % 16] + s; }
    }
    float s8[8], s4[4], s2[2];
    for (int i = 0; i < 8; ++i) s8[i] = acc[i] + acc[i + 8];
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    for (int i = 0; i < 2; ++i) s2[i] = s4[i] + s4[i + 2];
    float ss = s2[0] + s2[1];
    float rms = std::sqrt(ss / (float) K);
    if (rms < 1e-12f) rms = 1e-12f;
    const float step = alpha * rms, lo = (float) -(1 << (bits - 1)), hi = (float) ((1 << (bits - 1)) - 1);
    for (size_t b = 0; b < K / HB; ++b) {
        rot_block(x + b * HB, signs + b * HB, v);
        for (int i = 0; i < HB; ++i) {
            float r = v[i] / step;
            if (pre) pre[b * HB + i] = r;
            r = std::nearbyintf(r);  // default rounding mode: to nearest, ties to even
            r = r < lo ? lo : r > hi ? hi : r;
            codes[b * HB + i] = (int8_t) r;
        }
    }
    return step;
}

// epilogue: fp16 of float(acc) * (scale * step)
inline uint16_t scale_one(int32_t acc, float step, float scale) { return f2h((float) acc * (scale * step)); }

}  // namespace ref
