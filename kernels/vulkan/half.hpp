// IEEE float16 and OFP8 E4M3 conversions on the host (round to nearest even), no CPU extension needed.
#ifndef GLINT_HALF_HPP
#define GLINT_HALF_HPP
#include <cmath>
#include <cstdint>
#include <cstring>

namespace gvk {

inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127;
    uint32_t man = x & 0x7fffffu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7c00u | (man ? 0x200u : 0)); // inf / nan
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);                          // overflow
    if (exp >= -14) {                                                                    // normal
        uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++; // may carry into the exponent: still right
        return static_cast<uint16_t>(sign | h);
    }
    if (exp < -25) return static_cast<uint16_t>(sign); // below half the smallest subnormal
    man |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(-exp - 14 + 13); // 14..24
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) h++;
    return static_cast<uint16_t>(sign | h);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu, u;
    if (exp == 0) {
        if (man == 0) u = sign << 31;
        else {
            int e = -1;
            do { man <<= 1; e++; } while (!(man & 0x400u));
            u = (sign << 31) | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) u = (sign << 31) | 0x7f800000u | (man << 13);
    else u = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// OFP8 E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits; subnormals at exponent 0;
// 0x7f / 0xff are NaN, there is no infinity; largest finite value 448.
inline float e4m3_to_f32(uint8_t b) {
    const int exp = (b >> 3) & 15, man = b & 7;
    float v;
    if (exp == 15 && man == 7) v = NAN;
    else if (exp == 0) v = std::ldexp(static_cast<float>(man), -9);
    else v = std::ldexp(static_cast<float>(8 + man), exp - 10);
    return (b & 0x80) ? -v : v;
}

} // namespace gvk
#endif
