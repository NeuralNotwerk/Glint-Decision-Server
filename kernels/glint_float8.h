// Small floats, shared by every backend: the E4M3, E5M2, E2M1 and E8M0 codes of glint_backend.h's "Float codes"
// section, and the conversion of a weight in any of its formats to the narrowest type that holds it exactly.
//
// Two targets, because cards multiply two things: E4M3 bytes (AMD RDNA4, NVIDIA from Ada on) and fp16 (all). A block
// scale is folded into the elements here, once, so that one kernel per target serves every format. The conversion
// never rounds: `widen` tries the target and says why it does not fit.
//
// The inline functions compile for host and device: define GLF_FN before the include to add a device attribute.
#pragma once

#include "glint_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifndef GLF_FN
#define GLF_FN inline
#endif

namespace glf {

constexpr float E4M3_MAX = 448.0f, E2M1_MAX = 6.0f;

GLF_FN uint32_t bits_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
GLF_FN float float_of(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// The value of an E4M3 byte (the NaN codes 0x7F / 0xFF, which are never written, give +-480). No branch: the 7 bits
// placed at the top of a float's fraction, then rebiased by a product, which also normalises the subnormals.
GLF_FN float e4m3_value(uint8_t c) {
    const float m = float_of(static_cast<uint32_t>(c & 0x7F) << 20) * 0x1p120f;
    return float_of(bits_of(m) | (static_cast<uint32_t>(c & 0x80) << 24));
}

// The E4M3 byte nearest to v: ties to the even code, |v| limited to 448, zero always 0x00.
GLF_FN uint8_t e4m3_code(float v) {
    const uint32_t u = bits_of(v);
    uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x43E00000u) a = 0x43E00000u; // 448 (a NaN lands here too)
    uint32_t c;
    if (a >= 0x3C800000u) { // 2^-6, the smallest normal: round the 23-bit fraction to 3 bits
        c = ((a + 0x7FFFFu + ((a >> 20) & 1u)) >> 20) - (120u << 3);
    } else {
        // multiples of 2^-9: adding 2^23 * 2^-9 leaves the rounded count in the low bits
        c = bits_of(float_of(a) + 0x1p14f) & 0xFu;
    }
    return static_cast<uint8_t>(c ? c | ((u >> 24) & 0x80u) : 0u);
}

// The E2M1 nibble nearest to v: ties to the even code, |v| limited to 6, zero always 0x0.
GLF_FN uint8_t e2m1_code(float v) {
    const uint32_t u = bits_of(v);
    uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x40C00000u) a = 0x40C00000u; // 6 (a NaN lands here too)
    uint32_t c;
    if (a >= 0x3F800000u) c = ((a + 0x1FFFFFu + ((a >> 22) & 1u)) >> 22) - (126u << 1); // 1, the smallest normal
    else c = bits_of(float_of(a) + 0x1p22f) & 0x7u;                                       // multiples of a half
    return static_cast<uint8_t>(c ? c | ((u >> 28) & 0x8u) : 0u);
}
GLF_FN float e2m1_value(uint8_t c) {
    const float m = float_of(static_cast<uint32_t>(c & 7) << 22) * 0x1p126f;
    return float_of(bits_of(m) | (static_cast<uint32_t>(c & 8) << 28));
}

// NVFP4 activations: the step of a row whose largest magnitude is `top`, and the scale byte of a block with `m`.
constexpr uint32_t NVFP4_BLOCK = 16;
GLF_FN float nvfp4_step(float top) { return (top > 1e-12f ? top : 1e-12f) / (E4M3_MAX * E2M1_MAX); }
GLF_FN uint8_t nvfp4_block(float m, float step) {
    const uint8_t c = e4m3_code(m / step / E2M1_MAX);
    return c ? c : static_cast<uint8_t>(1);
}

inline float fp16_value(uint16_t h) {
    const float m = float_of(static_cast<uint32_t>(h & 0x7FFF) << 13) * 0x1p112f;
    return float_of(bits_of(m) | (static_cast<uint32_t>(h & 0x8000) << 16));
}

// The E4M3 byte of an fp16 that holds an E4M3 value; unlike e4m3_code it keeps the sign of a zero.
inline uint8_t e4m3_of_fp16(uint16_t h) { return static_cast<uint8_t>(e4m3_code(fp16_value(h)) | ((h >> 8) & 0x80)); }

// Value of a code of element grid `element` (GLINT_ELEMENT_*); false for a NaN or infinity.
inline bool element_value(uint32_t element, uint8_t c, float* v) {
    if (element == GLINT_ELEMENT_E4M3) {
        *v = e4m3_value(c);
        return (c & 0x7F) != 0x7F;
    }
    if (element == GLINT_ELEMENT_E5M2) { // the upper byte of an fp16
        *v = fp16_value(static_cast<uint16_t>(c << 8));
        return (c & 0x7F) < 0x7C;
    }
    static const float grid[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    *v = (c & 8) ? -grid[c & 7] : grid[c & 7];
    return true;
}

inline bool to_e4m3(float v, uint8_t* c) {
    *c = e4m3_code(v);
    return e4m3_value(*c) == v;
}
inline bool to_fp16(float v, uint16_t* h) {
    const float a = std::fabs(v);
    if (!(a <= 65504.0f)) return false;
    const uint32_t sign = (bits_of(v) >> 16) & 0x8000u;
    uint32_t r;
    if (a >= 0x1p-14f) {
        const uint32_t u = bits_of(a);
        if (u & 0x1FFFu) return false;
        r = (u >> 13) - (112u << 10);
    } else {
        const float n = a * 0x1p24f;
        r = static_cast<uint32_t>(n);
        if (static_cast<float>(r) != n) return false;
    }
    *h = static_cast<uint16_t>(sign | r);
    return true;
}

// The fp16 nearest to v, ties to even; |v| must be below 65520.
inline uint16_t fp16_nearest(float v) {
    const float a = std::fabs(v);
    const uint32_t sign = (bits_of(v) >> 16) & 0x8000u;
    if (a < 0x1p-14f) return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::nearbyint(a * 0x1p24f)));
    const uint32_t u = bits_of(a) - (112u << 23), low = u & 0x1FFFu, r = u >> 13;
    return static_cast<uint16_t>(sign | (r + (low > 0x1000u || (low == 0x1000u && (r & 1u)))));
}

// What is wrong with a format, or empty.
inline std::string format_error(const glint_float_format& f) {
    if (f.element < GLINT_ELEMENT_E4M3 || f.element > GLINT_ELEMENT_E2M1) return "unknown element grid";
    if (f.scale_type > GLINT_SCALE_E4M3) return "unknown block scale type";
    if ((f.scale_type == GLINT_SCALE_NONE) != (f.block == 0)) return "a block size goes with a block scale type, and only with one";
    if (f.reserved) return "reserved field is not 0";
    return "";
}

// The weight as `Code` (uint8_t: E4M3 bytes; uint16_t: fp16) [rows, cols] and one scale per row, equal to the given
// one value for value. A row's block scales may be far from 1 together, so a power of two moves into its row scale.
template <class Code>
std::string widen(const glint_float_format& f, const void* codes, const void* block_scales, uint64_t rows, uint64_t cols, const float* scale,
                  std::vector<Code>* out, std::vector<float>* out_scale) {
    std::string bad = format_error(f);
    if (!bad.empty()) return bad;
    if (f.scale_type != GLINT_SCALE_NONE && !block_scales) return "block scales are missing";
    const uint8_t* in = static_cast<const uint8_t*>(codes);
    const uint8_t* bs = static_cast<const uint8_t*>(block_scales);
    const bool nibbles = f.element == GLINT_ELEMENT_E2M1;
    const uint64_t stride = nibbles ? (cols + 1) / 2 : cols;
    const uint64_t blocks = f.block ? (cols + f.block - 1) / f.block : 1;
    out->resize(rows * cols);
    out_scale->assign(scale, scale + rows);
    int failed = 0; // 1 the range, 2 a code, 3 a block scale: the most telling reason wins
#pragma omp parallel for reduction(max : failed)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); r++) {
        std::vector<float> v(cols), s(blocks, 1.0f);
        for (uint64_t b = 0; b < blocks && f.block; b++) {
            const uint8_t c = bs[r * blocks + b];
            const bool power = f.scale_type == GLINT_SCALE_E8M0;
            if (power ? c == 0xFF : c >= 0x7F) failed = std::max(failed, 3);
            // 2^-127 is a float32 subnormal, which a build may flush: it is made as a double
            s[b] = power ? static_cast<float>(std::ldexp(1.0, static_cast<int>(c) - 127)) : e4m3_value(c);
        }
        float top = 0;
        for (uint64_t k = 0; k < cols; k++) {
            const uint8_t c = nibbles ? (in[r * stride + k / 2] >> ((k & 1) * 4)) & 0xF : in[r * stride + k];
            if (!element_value(f.element, c, &v[k])) failed = std::max(failed, 2);
            if (f.block) v[k] *= s[k / f.block];
            top = std::max(top, std::fabs(v[k]));
        }
        // the largest magnitude goes to the top octave of the target, so the small ones have the most room below
        int shift = 0;
        if (f.block && top > 0) {
            int e;
            std::frexp(top, &e); // top in [2^(e-1), 2^e)
            shift = (sizeof(Code) == 1 ? 9 : 16) - e;
            if (sizeof(Code) == 1 && std::ldexp(top, shift) > E4M3_MAX) shift--;
            const float moved = std::ldexp((*out_scale)[r], -shift);
            if (!std::isfinite(moved) || std::ldexp(moved, shift) != (*out_scale)[r]) failed = std::max(failed, 1);
            (*out_scale)[r] = moved;
        }
        for (uint64_t k = 0; k < cols; k++) {
            const float x = shift ? std::ldexp(v[k], shift) : v[k];
            bool ok;
            if constexpr (sizeof(Code) == 1) ok = to_e4m3(x, &(*out)[r * cols + k]);
            else ok = to_fp16(x, &(*out)[r * cols + k]);
            if (!ok) failed = std::max(failed, 1);
        }
    }
    if (failed == 2) return "a weight code is a NaN or an infinity";
    if (failed == 3) return "a block scale is not a number, or is negative";
    if (failed == 1) return std::string("a row's values do not fit ") + (sizeof(Code) == 1 ? "E4M3" : "fp16") + " exactly";
    return "";
}

// The same weight for a kernel that multiplies E4M3 bytes and applies a power of two for every 32 inputs itself, for rows whose
// block scales are too far apart for `widen`: the element codes as E4M3 bytes, a scale per row, and `power` [rows, ceil(cols / 32)],
// the exponent bits of each block's float32 scale (127: 1, the largest of a row).
inline std::string widen_apart(const glint_float_format& f, const void* codes, const void* block_scales, uint64_t rows, uint64_t cols, const float* scale,
                               std::vector<uint8_t>* out, std::vector<float>* out_scale, std::vector<uint8_t>* power) {
    if (f.scale_type != GLINT_SCALE_E8M0 || f.block % 32) return "a row's values do not fit E4M3 exactly";
    const glint_float_format plain{f.element, GLINT_SCALE_NONE, 0, 0};
    std::string bad = widen(plain, codes, nullptr, rows, cols, scale, out, out_scale);
    if (!bad.empty()) return bad;
    const uint8_t* bs = static_cast<const uint8_t*>(block_scales);
    const uint64_t blocks = (cols + f.block - 1) / f.block, mine = (cols + 31) / 32;
    if (std::find(bs, bs + rows * blocks, uint8_t{0xFF}) != bs + rows * blocks) return "a block scale is not a number";
    power->assign(rows * mine, 0);
    for (uint64_t r = 0; r < rows; r++) {
        int top = -1; // over the blocks that hold anything
        for (uint64_t k = 0; k < cols; k++)
            if ((*out)[r * cols + k] & 0x7F) top = std::max(top, static_cast<int>(bs[r * blocks + k / f.block]));
        if (top < 0) continue;
        for (uint64_t b = 0; b < mine; b++) (*power)[r * mine + b] = static_cast<uint8_t>(std::max(0, std::min(127, 127 - top + bs[r * blocks + b * 32 / f.block])));
        const float moved = std::ldexp((*out_scale)[r], top - 127);
        if (!std::isfinite(moved) || std::ldexp(moved, 127 - top) != (*out_scale)[r]) return "a row's scale does not fit float32";
        (*out_scale)[r] = moved;
    }
    return "";
}

// The six formats with a name, for glint_get_float_formats.
constexpr glint_float_format FP8{GLINT_ELEMENT_E4M3, GLINT_SCALE_NONE, 0, 0}, FP8_E5M2{GLINT_ELEMENT_E5M2, GLINT_SCALE_NONE, 0, 0},
    FP4{GLINT_ELEMENT_E2M1, GLINT_SCALE_NONE, 0, 0}, MXFP8{GLINT_ELEMENT_E4M3, GLINT_SCALE_E8M0, 32, 0}, MXFP4{GLINT_ELEMENT_E2M1, GLINT_SCALE_E8M0, 32, 0},
    NVFP4{GLINT_ELEMENT_E2M1, GLINT_SCALE_E4M3, 16, 0};

// glint_get_float_formats for a backend given its table.
// (an entry: the weight format and the activation codes it is multiplied with)
inline void list_formats(const std::vector<glint_float_support>& mine, glint_float_support* list, uint32_t cap, uint32_t* n) {
    *n = static_cast<uint32_t>(mine.size());
    for (uint32_t i = 0; i < cap && i < *n; i++) list[i] = mine[i];
}

// One row of NVFP4 activation codes, `cols` E2M1 codes then a scale byte per 16 of them, as fp16 values (always exact:
// a product of a 2-bit and a 4-bit significand), and back from the values and the scale bytes. False: not such codes.
inline bool nvfp4_decode(const uint8_t* codes, uint64_t cols, uint16_t* h) {
    for (uint64_t k = 0; k < cols; k++) {
        const uint8_t s = codes[cols + k / NVFP4_BLOCK];
        if (codes[k] > 0xF || !s || s >= 0x7F) return false;
        h[k] = 0;
        to_fp16(e2m1_value(codes[k]) * e4m3_value(s), &h[k]);
    }
    return true;
}
inline void nvfp4_encode(const uint16_t* h, const uint8_t* scales, uint64_t cols, uint8_t* codes) {
    for (uint64_t k = 0; k < cols; k++)
        codes[k] = static_cast<uint8_t>((e2m1_code(fp16_value(h[k] & 0x7FFF) / e4m3_value(scales[k / NVFP4_BLOCK]))) | ((h[k] >> 12) & 8));
    memcpy(codes + cols, scales, (cols + NVFP4_BLOCK - 1) / NVFP4_BLOCK);
}

// Packed 4-bit integer codes [rows][(cols + 1) / 2 bytes], low nibble first, as one signed byte a code.
inline std::vector<int8_t> unpack4(const uint8_t* packed, uint64_t rows, uint64_t cols) {
    std::vector<int8_t> v(rows * cols);
    const uint64_t rb = (cols + 1) / 2;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); r++)
        for (uint64_t c = 0; c < cols; c++) {
            const int n = packed[r * rb + c / 2] >> (c % 2 * 4) & 0xF;
            v[r * cols + c] = static_cast<int8_t>(n > 7 ? n - 16 : n);
        }
    return v;
}

} // namespace glf
