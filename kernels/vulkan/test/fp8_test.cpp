// Standalone proof of the 8-bit float weight product against a CPU reference:
//   out[t][o] = scale[o] * sum_k x[t][k] * e4m3(w[o][k])
// with x as the device holds it (rounded to float16 when the backend works in float16) and
// sums in double on the CPU. Also times the product. Needs no model file.
//   fp8_test <libglint_vulkan.so> "<backend options>" [rows outputs K]...
#include <dlfcn.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "glint_backend.h"
#include "vulkan/half.hpp"

template <class F> static F sym(void* lib, const char* name) {
    void* p = dlsym(lib, name);
    if (!p) { std::fprintf(stderr, "missing symbol %s\n", name); std::exit(2); }
    return reinterpret_cast<F>(p);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: fp8_test LIB OPTIONS [rows outputs K]...\n"); return 2; }
    void* lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
#define FN(n) auto n = sym<decltype(&::n)>(lib, #n)
    FN(glint_open); FN(glint_close); FN(glint_last_error); FN(glint_get_caps); FN(glint_sync); FN(glint_buffer_alloc); FN(glint_buffer_free);
    FN(glint_buffer_write); FN(glint_buffer_read); FN(glint_weight_free);
    auto upload = sym<int (*)(glint_device*, const uint8_t*, uint64_t, uint64_t, const float*, glint_weight**)>(lib, "glint_x_weight_upload_e4m3");
    auto gemm = sym<int (*)(glint_device*, const glint_buffer*, const glint_weight*, glint_buffer*)>(lib, "glint_x_gemm_float");
    glint_device* dev = nullptr;
    if (glint_open(argv[2], &dev)) { std::fprintf(stderr, "open: %s\n", glint_last_error(nullptr)); return 1; }
    glint_caps caps{}; caps.struct_size = sizeof(caps);
    glint_get_caps(dev, &caps);
    std::printf("%s\n", caps.device_name);
    std::vector<std::array<uint64_t, 3>> shapes;
    for (int i = 3; i + 2 < argc; i += 3) shapes.push_back({std::strtoull(argv[i], 0, 10), std::strtoull(argv[i + 1], 0, 10), std::strtoull(argv[i + 2], 0, 10)});
    if (shapes.empty()) shapes = {{5, 7, 24}, {33, 70, 128}, {300, 1000, 2048}, {1024, 7680, 2048}, {1024, 2048, 7680}};
    bool all_ok = true;
    for (auto& sh : shapes) {
        const uint64_t T = sh[0], O = sh[1], K = sh[2];
        std::mt19937 rng(1234 + T + O + K);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        std::vector<float> x(T * K), scale(O);
        std::vector<uint8_t> w(O * K);
        for (auto& v : x) { v = nx(rng); if (caps.float_bits == 16) v = gvk::f16_to_f32(gvk::f32_to_f16(v)); }
        for (auto& b : w) { do b = static_cast<uint8_t>(rng()); while ((b & 0x7f) == 0x7f); } // every finite byte, subnormals and both zeros included
        for (auto& s : scale) s = std::ldexp(1.0f + 0.5f * (rng() % 1000) / 1000.0f, -9);
        glint_buffer *bx = nullptr, *bo = nullptr;
        glint_weight* gw = nullptr;
        if (glint_buffer_alloc(dev, T, K, &bx) || glint_buffer_alloc(dev, T, O, &bo) || glint_buffer_write(dev, bx, x.data()) ||
            upload(dev, w.data(), O, K, scale.data(), &gw)) { std::fprintf(stderr, "setup: %s\n", glint_last_error(dev)); return 1; }
        std::vector<float> got(T * O);
        if (gemm(dev, bx, gw, bo) || glint_buffer_read(dev, bo, 0, T, got.data())) { std::fprintf(stderr, "gemm: %s\n", glint_last_error(dev)); return 1; }
        // reference on a sample of rows (all rows when small), every output
        float lut[256];
        for (int i = 0; i < 256; i++) lut[i] = gvk::e4m3_to_f32(static_cast<uint8_t>(i));
        const uint64_t stride = T > 64 ? T / 48 : 1;
        double worst = 0, sq = 0; uint64_t n = 0, off16 = 0;
        std::vector<uint64_t> rows;
        for (uint64_t t = 0; t < T; t += stride) rows.push_back(t);
        if (rows.back() != T - 1) rows.push_back(T - 1);
        std::vector<double> ref(rows.size() * O);
#pragma omp parallel for
        for (int64_t ri = 0; ri < static_cast<int64_t>(rows.size()); ri++)
            for (uint64_t o = 0; o < O; o++) {
                double acc = 0;
                const float* xr = &x[rows[ri] * K];
                const uint8_t* wr = &w[o * K];
                for (uint64_t k = 0; k < K; k++) acc += static_cast<double>(xr[k]) * lut[wr[k]];
                ref[ri * O + o] = acc * scale[o];
            }
        for (double v : ref) sq += v * v;
        const double rms = std::sqrt(sq / ref.size());
        for (size_t ri = 0; ri < rows.size(); ri++)
            for (uint64_t o = 0; o < O; o++) {
                const double want = ref[ri * O + o], g = got[rows[ri] * O + o];
                worst = std::max(worst, std::fabs(g - want) / rms);
                n++;
                // the stored result is float16 on a float16 backend: count results that are not the nearest float16 or its neighbour
                if (caps.float_bits == 16) {
                    const uint16_t a = gvk::f32_to_f16(static_cast<float>(want)), b = gvk::f32_to_f16(static_cast<float>(g));
                    if (std::abs(static_cast<int>(a & 0x7fff) - static_cast<int>(b & 0x7fff)) > 1) off16++;
                }
            }
        // rate: enough repeats to run about half a second
        glint_sync(dev);
        int reps = 1;
        double dt = 0;
        for (;;) {
            const double t0 = now();
            for (int i = 0; i < reps; i++) gemm(dev, bx, gw, bo);
            glint_sync(dev);
            dt = now() - t0;
            if (dt > 0.4 || reps > 4096) break;
            reps *= 4;
        }
        const double rate = static_cast<double>(T) * O * K * reps / dt;
        const bool ok = worst < (caps.float_bits == 16 ? 2e-3 : 2e-5);
        all_ok = all_ok && ok;
        std::printf("rows %5llu outputs %5llu K %5llu: %llu results checked, largest error %.2e of the result rms%s; %8.1f x10^9 MAC/s  %s\n",
                    (unsigned long long)T, (unsigned long long)O, (unsigned long long)K, (unsigned long long)n, worst,
                    caps.float_bits == 16 ? (off16 ? " (some more than one float16 step off)" : " (every one within one float16 step)") : "", rate / 1e9, ok ? "ok" : "FAIL");
        glint_buffer_free(dev, bx); glint_buffer_free(dev, bo); glint_weight_free(dev, gw);
    }
    glint_close(dev);
    std::printf(all_ok ? "fp8 product: PASS\n" : "fp8 product: FAIL\n");
    return all_ok ? 0 : 1;
}
