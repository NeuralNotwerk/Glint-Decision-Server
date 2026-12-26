// Times the gated-delta-net stage (glint_gdn) on random data at a model-sized shape and
// checks a sample of rows against the plain recurrence on the CPU. Needs no model file.
//   gdn_time <libglint_vulkan.so> "<backend options>" [rows [key_heads value_heads key_dim value_dim]]
#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "glint_backend.h"

template <class F> static F sym(void* lib, const char* name) {
    void* p = dlsym(lib, name);
    if (!p) { std::fprintf(stderr, "missing symbol %s\n", name); std::exit(2); }
    return reinterpret_cast<F>(p);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float silu(float v) { return v / (1.0f + std::exp(-v)); }

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: gdn_time LIB OPTIONS [rows [Hk Hv Dk Dv]]\n"); return 2; }
    void* lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
#define FN(n) auto n = sym<decltype(&::n)>(lib, #n)
    FN(glint_open); FN(glint_close); FN(glint_last_error); FN(glint_get_caps); FN(glint_sync); FN(glint_buffer_alloc); FN(glint_buffer_write);
    FN(glint_buffer_read); FN(glint_tensor_upload); FN(glint_gdn);
    const uint64_t T = argc > 3 ? std::strtoull(argv[3], 0, 10) : 1024;
    glint_gdn_shape sh{16, 32, 128, 128};
    if (argc > 7) sh = {static_cast<uint32_t>(std::atoi(argv[4])), static_cast<uint32_t>(std::atoi(argv[5])), static_cast<uint32_t>(std::atoi(argv[6])), static_cast<uint32_t>(std::atoi(argv[7]))};
    const uint64_t Hk = sh.key_heads, Hv = sh.value_heads, Dk = sh.key_dim, Dv = sh.value_dim, C = 2 * Hk * Dk + Hv * Dv, K = 4, rep = Hv / Hk;
    glint_device* dev = nullptr;
    if (glint_open(argv[2], &dev)) { std::fprintf(stderr, "open: %s\n", glint_last_error(nullptr)); return 1; }
    glint_caps caps{}; caps.struct_size = sizeof(caps);
    glint_get_caps(dev, &caps);
    std::printf("%s\n", caps.device_name);
    std::mt19937 rng(7);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::vector<float> qkv(T * C), z(T * Hv * Dv), ab(T * 2 * Hv), kernel(C * K), a_log(Hv), dt(Hv), norm(Dv);
    for (auto& v : qkv) v = n01(rng);
    for (auto& v : z) v = n01(rng);
    for (auto& v : ab) v = n01(rng);
    for (auto& v : kernel) v = 0.5f * n01(rng);
    for (auto& v : a_log) v = 0.3f * n01(rng) - 1.0f;
    for (auto& v : dt) v = 0.3f * n01(rng);
    for (auto& v : norm) v = 1.0f + 0.1f * n01(rng);
    glint_buffer *bq = nullptr, *bz = nullptr, *bab = nullptr, *bo = nullptr;
    glint_tensor *tk = nullptr, *ta = nullptr, *td = nullptr, *tn = nullptr;
    if (glint_buffer_alloc(dev, T, C, &bq) || glint_buffer_alloc(dev, T, Hv * Dv, &bz) || glint_buffer_alloc(dev, T, 2 * Hv, &bab) || glint_buffer_alloc(dev, T, Hv * Dv, &bo) ||
        glint_buffer_write(dev, bq, qkv.data()) || glint_buffer_write(dev, bz, z.data()) || glint_buffer_write(dev, bab, ab.data()) ||
        glint_tensor_upload(dev, GLINT_DTYPE_F32, kernel.data(), C, K, &tk) || glint_tensor_upload(dev, GLINT_DTYPE_F32, a_log.data(), 1, Hv, &ta) ||
        glint_tensor_upload(dev, GLINT_DTYPE_F32, dt.data(), 1, Hv, &td) || glint_tensor_upload(dev, GLINT_DTYPE_F32, norm.data(), 1, Dv, &tn)) {
        std::fprintf(stderr, "setup: %s\n", glint_last_error(dev));
        return 1;
    }
    // what the device holds: read the inputs back so the reference starts from the same (float16) values
    glint_buffer_read(dev, bq, 0, T, qkv.data());
    glint_buffer_read(dev, bz, 0, T, z.data());
    glint_buffer_read(dev, bab, 0, T, ab.data());
    if (glint_gdn(dev, bq, bz, bab, &sh, tk, ta, td, tn, 1e-6f, nullptr, bo)) { std::fprintf(stderr, "gdn: %s\n", glint_last_error(dev)); return 1; }
    glint_sync(dev);
    int reps = 0;
    const double t0 = now();
    do {
        glint_gdn(dev, bq, bz, bab, &sh, tk, ta, td, tn, 1e-6f, nullptr, bo);
        glint_sync(dev);
        reps++;
    } while (now() - t0 < 1.0);
    const double per = (now() - t0) / reps;
    std::vector<float> got(T * Hv * Dv);
    glint_buffer_read(dev, bo, 0, T, got.data());
    // reference: value heads 0 and Hv - 1, every row (the kernel and vectors as the device rounds them are close enough for a tolerance check)
    std::vector<float> c(T * C);
#pragma omp parallel for
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        float* o = &c[t * C];
        for (uint64_t ch = 0; ch < C; ch++) {
            float v = 0;
            for (uint64_t i = 0; i < K; i++) {
                const int64_t src = t - static_cast<int64_t>(K - 1 - i);
                if (src >= 0) v += kernel[ch * K + i] * qkv[src * C + ch];
            }
            o[ch] = silu(v);
        }
        for (uint64_t g = 0; g < 2 * Hk; g++) {
            float ss = 0;
            for (uint64_t k = 0; k < Dk; k++) ss += o[g * Dk + k] * o[g * Dk + k];
            const float r = (1.0f / std::sqrt(ss + 1e-6f)) * (g < Hk ? 1.0f / std::sqrt(static_cast<float>(Dk)) : 1.0f);
            for (uint64_t k = 0; k < Dk; k++) o[g * Dk + k] *= r;
        }
    }
    double worst = 0, sq = 0;
    uint64_t cnt = 0;
    for (uint64_t h : {uint64_t(0), Hv - 1}) {
        const uint64_t g = h / rep;
        std::vector<double> S(Dk * Dv, 0.0), u(Dv), o(Dv);
        for (uint64_t t = 0; t < T; t++) {
            const float* row = &c[t * C];
            const float *q = row + g * Dk, *k = row + (Hk + g) * Dk, *v = row + 2 * Hk * Dk + h * Dv;
            const double a = ab[t * 2 * Hv + h] + dt[h];
            const double decay = std::exp(-std::exp(static_cast<double>(a_log[h])) * (a > 20 ? a : std::log1p(std::exp(a))));
            const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(ab[t * 2 * Hv + Hv + h])));
            for (uint64_t j = 0; j < Dv; j++) u[j] = v[j], o[j] = 0;
            for (uint64_t i = 0; i < Dk; i++)
                for (uint64_t j = 0; j < Dv; j++) { S[i * Dv + j] *= decay; u[j] -= S[i * Dv + j] * k[i]; }
            for (uint64_t i = 0; i < Dk; i++)
                for (uint64_t j = 0; j < Dv; j++) { S[i * Dv + j] += k[i] * beta * u[j]; o[j] += S[i * Dv + j] * q[i]; }
            double ss = 0;
            for (uint64_t j = 0; j < Dv; j++) ss += o[j] * o[j];
            const double r = 1.0 / std::sqrt(ss / Dv + 1e-6);
            for (uint64_t j = 0; j < Dv; j++) {
                const double want = norm[j] * o[j] * r * silu(z[(t * Hv + h) * Dv + j]);
                worst = std::max(worst, std::fabs(want - got[(t * Hv + h) * Dv + j]));
                sq += want * want;
                cnt++;
            }
        }
    }
    const double rms = std::sqrt(sq / cnt);
    std::printf("gdn rows %llu, Hk %llu Hv %llu Dk %llu Dv %llu: %.1f ms a call (%.1f us a row); largest error %.2e of the output rms over %llu values\n",
                (unsigned long long)T, (unsigned long long)Hk, (unsigned long long)Hv, (unsigned long long)Dk, (unsigned long long)Dv, per * 1e3, per * 1e6 / T, worst / rms,
                (unsigned long long)cnt);
    glint_close(dev);
    return worst / rms < 2e-2 ? 0 : 1;
}
