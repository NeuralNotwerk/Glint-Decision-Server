// Exact int8 dot-product kernels for the CPU backend, chosen at run time.
//
// Every kernel computes out[r] = sum_k a[r][k] * w[k] for four activation
// rows against one weight row, in int32, exactly: integer addition is
// associative, so vector width and order do not change a sum, and each
// kernel is written so that no intermediate saturates.
//
//   scalar        plain loop; the reference the others are checked against
//   avx2          bytes sign-extended to int16, vpmaddwd into int32. (The
//                 shorter vpmaddubsw route saturates its int16 pair sums and
//                 needs one operand unsigned; it is not used.)
//   avx512bw      the same, 32 bytes at a time
//   avx-vnni      vpdpbusd (unsigned x signed, no saturation): the activation
//   avx512-vnni   is biased by +128 to make it unsigned, and 128 * sum(w),
//                 accumulated by the same instruction, is taken back off
//   neon          vmull_s8 into int16, vpadalq_s16 into int32
//   neon-dotprod  sdot (ARMv8.2 dot product)
//
// Status. Run by the authors: scalar, avx2 (Zen 2), neon, neon-dotprod
// (Apple M4, Cortex-A76 and A55). Compiled but never run on hardware that has them: avx512bw,
// avx-vnni, avx512-vnni. A kernel is therefore checked
// against the scalar one when the device is opened (`self_check`), on the
// machine that will use it, and is not used if it disagrees.

#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define GLINT_X86 1
#include <immintrin.h>
#elif defined(__aarch64__)
#define GLINT_ARM64 1
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace glint_cpu {

typedef void (*Dot4)(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]);

inline int32_t dot_scalar(const int8_t* a, const int8_t* b, uint64_t n) {
    int32_t s = 0;
    for (uint64_t k = 0; k < n; k++) s += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
    return s;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline void dot4_scalar(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    for (int r = 0; r < 4; r++) {
        int32_t s = 0;
        for (uint64_t k = 0; k < n; k++) s += static_cast<int32_t>(a[r * stride + k]) * static_cast<int32_t>(w[k]);
        out[r] = s;
    }
}

inline void tail4(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t k, uint64_t n, int32_t out[4]) {
    for (int r = 0; r < 4; r++) out[r] += dot_scalar(a + r * stride + k, w + k, n - k);
}

#ifdef GLINT_X86
#define GLINT_TARGET(x) __attribute__((target(x)))

GLINT_TARGET("avx2") inline int32_t hsum256(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

GLINT_TARGET("avx2") inline void dot4_avx2(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
    uint64_t k = 0;
#define GLINT_LD(p) _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>((p))))
    for (; k + 16 <= n; k += 16) {
        const __m256i wv = GLINT_LD(w + k);
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(GLINT_LD(a + k), wv));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(GLINT_LD(a + stride + k), wv));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(GLINT_LD(a + 2 * stride + k), wv));
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(GLINT_LD(a + 3 * stride + k), wv));
    }
    out[0] = hsum256(s0), out[1] = hsum256(s1), out[2] = hsum256(s2), out[3] = hsum256(s3);
    tail4(a, stride, w, k, n, out);
}
#undef GLINT_LD

GLINT_TARGET("avx512f,avx512bw") inline void dot4_avx512bw(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
    uint64_t k = 0;
#define GLINT_LD(p) _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((p))))
    for (; k + 32 <= n; k += 32) {
        const __m512i wv = GLINT_LD(w + k);
        s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(GLINT_LD(a + k), wv));
        s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(GLINT_LD(a + stride + k), wv));
        s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(GLINT_LD(a + 2 * stride + k), wv));
        s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(GLINT_LD(a + 3 * stride + k), wv));
    }
    out[0] = _mm512_reduce_add_epi32(s0), out[1] = _mm512_reduce_add_epi32(s1);
    out[2] = _mm512_reduce_add_epi32(s2), out[3] = _mm512_reduce_add_epi32(s3);
    tail4(a, stride, w, k, n, out);
}
#undef GLINT_LD

// vpdpbusd multiplies unsigned bytes by signed bytes and adds the four
// products of each lane into int32 without saturating. (a + 128) is a ^ 0x80
// read as unsigned; sum((a + 128) * w) = sum(a * w) + 128 * sum(w).
GLINT_TARGET("avx2,avxvnni") inline void dot4_avxvnni(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0, sw = s0;
    uint64_t k = 0;
#define GLINT_LD(p) _mm256_loadu_si256(reinterpret_cast<const __m256i*>((p)))
    for (; k + 32 <= n; k += 32) {
        const __m256i wv = GLINT_LD(w + k);
        sw = _mm256_dpbusd_avx_epi32(sw, bias, wv); // 128 * sum(w)
        s0 = _mm256_dpbusd_avx_epi32(s0, _mm256_xor_si256(GLINT_LD(a + k), bias), wv);
        s1 = _mm256_dpbusd_avx_epi32(s1, _mm256_xor_si256(GLINT_LD(a + stride + k), bias), wv);
        s2 = _mm256_dpbusd_avx_epi32(s2, _mm256_xor_si256(GLINT_LD(a + 2 * stride + k), bias), wv);
        s3 = _mm256_dpbusd_avx_epi32(s3, _mm256_xor_si256(GLINT_LD(a + 3 * stride + k), bias), wv);
    }
    const int32_t off = hsum256(sw);
    out[0] = hsum256(s0) - off, out[1] = hsum256(s1) - off, out[2] = hsum256(s2) - off, out[3] = hsum256(s3) - off;
    tail4(a, stride, w, k, n, out);
}
#undef GLINT_LD

GLINT_TARGET("avx512f,avx512bw,avx512vnni") inline void dot4_avx512vnni(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    const __m512i bias = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0, sw = s0;
    uint64_t k = 0;
#define GLINT_LD(p) _mm512_loadu_si512((p))
    for (; k + 64 <= n; k += 64) {
        const __m512i wv = GLINT_LD(w + k);
        sw = _mm512_dpbusd_epi32(sw, bias, wv);
        s0 = _mm512_dpbusd_epi32(s0, _mm512_xor_si512(GLINT_LD(a + k), bias), wv);
        s1 = _mm512_dpbusd_epi32(s1, _mm512_xor_si512(GLINT_LD(a + stride + k), bias), wv);
        s2 = _mm512_dpbusd_epi32(s2, _mm512_xor_si512(GLINT_LD(a + 2 * stride + k), bias), wv);
        s3 = _mm512_dpbusd_epi32(s3, _mm512_xor_si512(GLINT_LD(a + 3 * stride + k), bias), wv);
    }
    const int32_t off = _mm512_reduce_add_epi32(sw);
    out[0] = _mm512_reduce_add_epi32(s0) - off, out[1] = _mm512_reduce_add_epi32(s1) - off;
    out[2] = _mm512_reduce_add_epi32(s2) - off, out[3] = _mm512_reduce_add_epi32(s3) - off;
    tail4(a, stride, w, k, n, out);
}
#undef GLINT_LD
#endif // GLINT_X86

#ifdef GLINT_ARM64
// int8 * int8 fits int16 (at most 16384); two of them are added pairwise
// into int32 lanes, so nothing saturates.
inline void dot4_neon(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    int32x4_t s[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    uint64_t k = 0;
    for (; k + 16 <= n; k += 16) {
        const int8x16_t wv = vld1q_s8(w + k);
        for (int r = 0; r < 4; r++) {
            const int8x16_t av = vld1q_s8(a + r * stride + k);
            s[r] = vpadalq_s16(s[r], vmull_s8(vget_low_s8(av), vget_low_s8(wv)));
            s[r] = vpadalq_s16(s[r], vmull_high_s8(av, wv));
        }
    }
    for (int r = 0; r < 4; r++) out[r] = vaddvq_s32(s[r]);
    tail4(a, stride, w, k, n, out);
}

__attribute__((target("+dotprod"))) inline void dot4_neon_dotprod(const int8_t* a, uint64_t stride, const int8_t* w, uint64_t n, int32_t out[4]) {
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    uint64_t k = 0;
    for (; k + 16 <= n; k += 16) {
        const int8x16_t wv = vld1q_s8(w + k);
        s0 = vdotq_s32(s0, vld1q_s8(a + k), wv);
        s1 = vdotq_s32(s1, vld1q_s8(a + stride + k), wv);
        s2 = vdotq_s32(s2, vld1q_s8(a + 2 * stride + k), wv);
        s3 = vdotq_s32(s3, vld1q_s8(a + 3 * stride + k), wv);
    }
    out[0] = vaddvq_s32(s0), out[1] = vaddvq_s32(s1), out[2] = vaddvq_s32(s2), out[3] = vaddvq_s32(s3);
    tail4(a, stride, w, k, n, out);
}
#endif // GLINT_ARM64

struct Kernel {
    const char* name;
    Dot4 fn;
    bool on_this_cpu;   // the processor has the instructions
    bool run_by_authors; // exercised on real hardware before release
};

// Fastest first; the last entry is always the scalar reference.
inline std::vector<Kernel> kernels() {
    std::vector<Kernel> k;
#ifdef GLINT_X86
    __builtin_cpu_init();
    const bool avx2 = __builtin_cpu_supports("avx2");
    const bool bw = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    k.push_back({"avx512-vnni", dot4_avx512vnni, bw && __builtin_cpu_supports("avx512vnni"), false});
    k.push_back({"avx-vnni", dot4_avxvnni, avx2 && __builtin_cpu_supports("avxvnni"), false});
    k.push_back({"avx512bw", dot4_avx512bw, bw, false});
    k.push_back({"avx2", dot4_avx2, avx2, true});
#endif
#ifdef GLINT_ARM64
    bool dotprod = false;
#if defined(__linux__) && defined(HWCAP_ASIMDDP)
    dotprod = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__APPLE__)
    dotprod = true; // every Apple arm64 core has it
#endif
    k.push_back({"neon-dotprod", dot4_neon_dotprod, dotprod, true});
    k.push_back({"neon", dot4_neon, true, true});
#endif
    k.push_back({"scalar", dot4_scalar, true, true});
    return k;
}

// A kernel against the scalar reference: every length around its vector
// width, random codes, and rows of the extreme codes (-128 * -128 and
// -128 * 127 across a whole row are where a saturating or wrongly signed
// multiply-add shows).
inline bool self_check(Dot4 fn) {
    const uint64_t stride = 400;
    std::vector<int8_t> a(4 * stride), w(stride);
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    auto next = [&seed]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return static_cast<int8_t>(seed >> 56); };
    for (int pass = 0; pass < 6; pass++) {
        for (auto& v : a) v = next();
        for (auto& v : w) v = next();
        if (pass == 1) { std::memset(a.data(), 0x80, a.size()); std::memset(w.data(), 0x80, w.size()); }      // -128 * -128
        if (pass == 2) { std::memset(a.data(), 0x80, a.size()); std::memset(w.data(), 0x7f, w.size()); }      // -128 * 127
        if (pass == 3) { std::memset(a.data(), 0x7f, a.size()); std::memset(w.data(), 0x80, w.size()); }      // 127 * -128
        if (pass == 4) { std::memset(a.data(), 0x7f, a.size()); std::memset(w.data(), 0x7f, w.size()); }      // 127 * 127
        for (uint64_t n : {0ull, 1ull, 15ull, 16ull, 17ull, 31ull, 32ull, 33ull, 63ull, 64ull, 65ull, 127ull, 128ull, 257ull, 384ull, 400ull}) {
            int32_t got[4], want[4];
            fn(a.data(), stride, w.data(), n, got);
            dot4_scalar(a.data(), stride, w.data(), n, want);
            if (std::memcmp(got, want, sizeof got) != 0) return false;
        }
    }
    return true;
}

struct Choice {
    Kernel kernel{"scalar", dot4_scalar, true, true};
    std::string note; // kernels passed over, and why
};

// The kernel to use: the one asked for ("auto": the fastest this processor
// has), provided it agrees with the scalar reference here and now.
inline bool choose(const std::string& want, Choice* out, std::string* err) {
    std::string known;
    for (const Kernel& k : kernels()) {
        known += (known.empty() ? "" : ", ") + std::string(k.name);
        if (want != "auto" && want != k.name) continue;
        if (!k.on_this_cpu) {
            if (want != "auto") { *err = "kernel '" + want + "': this processor does not have the instructions"; return false; }
            continue;
        }
        if (!self_check(k.fn)) {
            if (want != "auto") { *err = "kernel '" + want + "' disagrees with the scalar reference on this processor"; return false; }
            out->note += std::string(k.name) + " FAILED its self-check and is not used; ";
            continue;
        }
        out->kernel = k;
        return true;
    }
    *err = "kernel '" + want + "' is not one of: auto, " + known;
    return false;
}

} // namespace glint_cpu
