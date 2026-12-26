// Shared by the test and benchmark programs: device pick, timing, random codes, CPU references.
#pragma once
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace tst {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// First Intel GPU on the Level Zero backend. The container is given exactly one card.
inline sycl::device pick_device() {
    for (auto & p : sycl::platform::get_platforms())
        for (auto & d : p.get_devices())
            if (d.is_gpu() && d.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
                d.get_backend() == sycl::backend::ext_oneapi_level_zero)
                return d;
    fprintf(stderr, "no Intel Level Zero GPU visible\n");
    exit(2);
}

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    // signed codes of `bits` bits, full range
    void codes(int8_t * p, size_t n, int bits) {
        const int lo = -(1 << (bits - 1)), span = 1 << bits;
        for (size_t i = 0; i < n; ++i) p[i] = (int8_t) (lo + (int) ((next() >> 24) % span));
    }
};

// y[t, o] = sum_k a[t, k] * w[o, k], exact, wrapped to 32 bits like the instruction's accumulator
inline int32_t ref_dot(const int8_t * a, const int8_t * w, size_t K) {
    int64_t s = 0;
    for (size_t k = 0; k < K; ++k) s += (int) a[k] * (int) w[k];
    return (int32_t) (uint32_t) (uint64_t) s;
}

inline void ref_gemm(const int8_t * a, size_t T, const int8_t * w, size_t O, size_t K, int32_t * y) {
#pragma omp parallel for schedule(static)
    for (size_t o = 0; o < O; ++o) {
        const int8_t * wr = w + o * K;
        for (size_t t = 0; t < T; ++t) {
            const int8_t * ar = a + t * K;
            int32_t        s  = 0;
            for (size_t k = 0; k < K; ++k) s += (int32_t) ((int16_t) ar[k] * (int16_t) wr[k]);
            y[t * O + o] = s;
        }
    }
}

inline std::vector<std::string> split(const std::string & s, char c) {
    std::vector<std::string> out;
    size_t                   b = 0;
    while (true) {
        size_t e = s.find(c, b);
        out.push_back(s.substr(b, e == std::string::npos ? e : e - b));
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

}  // namespace tst
