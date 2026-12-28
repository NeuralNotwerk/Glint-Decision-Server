// The NVFP4 product (gck_nvfp4.cuh) on the card: the native instruction where this device and this build have it, and
// the decoded path, each against a float64 reference; the quantizer against the host's; and their rates.
//
//   test_nvfp4 check          every shape, both tiles, each path; the quantizer. Needs no model file.
//   test_nvfp4 bench [O K [seconds]]
//
// docs/testing-nvfp4-blackwell.md asks for both outputs from a Blackwell card: no such card has run the native path.
#define GLF_FN __host__ __device__ inline
#include "../../glint_float8.h"
#include "../gck_ops.cuh"
#include "../gck_nvfp4.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

using namespace gck;

#define CK(...)                                                                                                       \
    do {                                                                                                              \
        cudaError_t e_ = (__VA_ARGS__);                                                                               \
        if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } \
    } while (0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s >> 16; }
    float    unit() { return (float) ((double) (next() % 2000001) / 1e6 - 1.0); }
};
template <typename T> struct dbuf {
    T * p = nullptr; size_t n;
    explicit dbuf(size_t n_) : n(n_) { CK(cudaMalloc(&p, n * sizeof(T))); }
    explicit dbuf(const std::vector<T> & v) : dbuf(v.size()) { CK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~dbuf() { cudaFree(p); }
    std::vector<T> down() { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
static gemm_tuning g_tu;

// rows of random codes and scales in the backend's layout, and their values; the first row at the format's largest value
struct side {
    size_t kb;
    std::vector<uint8_t> packed;
    std::vector<float>   v;
    side(rng & g, size_t rows, size_t K) : kb(row_bytes(K, NVFP4)), packed(rows * kb, 0), v(rows * K) {
        for (size_t r = 0; r < rows; ++r) {
            uint8_t * c = &packed[r * kb], * s = c + kb / (BK + BS) * BK;
            for (size_t b = 0; b < (K + 15) / 16; ++b) s[b] = r ? (uint8_t) (1 + g.next() % 0x7E) : 0x7E;
            for (size_t k = 0; k < K; ++k) {
                const uint8_t code = r ? (uint8_t) (g.next() & 15) : 7;
                c[k / 2] |= (uint8_t) (code << (4 * (k & 1)));
                v[r * K + k] = glf::e2m1_value(code) * glf::e4m3_value(s[k / 16]);
            }
        }
    }
};

static int check_products(int native) {
    rng g(1);
    int cases = 0, fails = 0;
    double worst = 0;
    const int shapes[][2] = { { 2048, 2048 }, { 512, 2560 }, { 37, 256 }, { 300, 384 }, { 129, 100 }, { 1, 31 }, { 255, 129 }, { 8, 64 }, { 16, 1000 } };
    for (auto & sh : shapes)
        for (int T : { 1, 7, 9, 31, 32, 33, 64, 105, 129, 257 }) {
            const size_t O = sh[0], K = sh[1], ld = O + 3;
            const side   a(g, T, K), w(g, O, K);
            std::vector<double> sum((size_t) T * O), mag((size_t) T * O);
#pragma omp parallel for
            for (size_t o = 0; o < O; ++o)
                for (int t = 0; t < T; ++t) {
                    double s = 0, m = 0;
                    for (size_t k = 0; k < K; ++k) { const double p = (double) a.v[t * K + k] * w.v[o * K + k]; s += p; m += std::fabs(p); }
                    sum[t * O + o] = s; mag[t * O + o] = m;
                }
            std::vector<float> step(T), scale(O);
            for (auto & v : step) v = 1e-3f * (float) (1 + g.next() % 1000);
            const double top = *std::max_element(mag.begin(), mag.end());
            for (auto & v : scale) v = (float) (3e4 / std::max(top, 1e-9) * (0.5 + 0.5 * std::fabs(g.unit())));
            dbuf<uint8_t> da(a.packed), dw(w.packed); dbuf<float> ds(step), dc(scale);
            for (int tile : { TILE_MID, TILE_SMALL, TILE_AUTO }) {
                dbuf<uint16_t> out(std::vector<uint16_t>(T * ld, 0x5A5A));
                gemm_args p{};
                p.a = da.p; p.w = dw.p; p.step = ds.p; p.scale = dc.p; p.out = out.p; p.ld = (int64_t) ld; p.kb = p.kw = (int64_t) a.kb; p.T = T; p.O = (int) O;
                gemm_tuning tu = g_tu; tu.tile = tile;
                CK(nvfp4_launch(p, tu, native, 0));
                CK(cudaDeviceSynchronize());
                const auto h = out.down();
                long bad = 0;
                for (int t = 0; t < T; ++t)
                    for (size_t o = 0; o < ld; ++o) {
                        if (o >= O) { bad += h[t * ld + o] != 0x5A5A; continue; }  // nothing is written past a row
                        const double by = (double) step[t] * scale[o], want = sum[t * O + o] * by, got = _cvtsh_ss(h[t * ld + o]);
                        // float32 sums of K products (generous), then one rounding to fp16
                        const double allowed = 4e-6 * mag[t * O + o] * by + std::fabs(want) * 0x1.02p-11 + 0x1p-25, r = std::fabs(got - want) / allowed;
                        worst = std::max(worst, r);
                        bad += !(r <= 1.0);
                    }
                ++cases; fails += bad != 0;
                if (bad) printf("  O=%zu K=%zu T=%d tile %d: %ld wrong\n", O, K, T, tile, bad);
            }
        }
    printf("check, %s path: %d cases, %d failing, worst error %.3f of the allowed\n", native ? "NATIVE" : "decoded", cases, fails, worst);
    return fails;
}

static int check_quantizer() {
    rng g(5);
    int fails = 0;
    for (size_t d : { (size_t) 256, (size_t) 2048, (size_t) 2560, (size_t) 384, (size_t) 7680 }) {
        const size_t T = 9, kb = row_bytes(d, NVFP4), at = kb / (BK + BS) * BK;
        std::vector<uint16_t> x(T * d);
        for (size_t i = 0; i < x.size(); ++i) x[i] = i < d ? 0 : _cvtss_sh(g.unit() * std::ldexp(1.0f, -(int) (i / 16 * 7 % 13)), 0);
        dbuf<uint16_t> dx(x); dbuf<uint8_t> dc(std::vector<uint8_t>(T * kb, 0)); dbuf<float> ds(T);
        quantize_nvfp4_kernel<<<(unsigned) T, ROW_THREADS>>>((const __half *) dx.p, dc.p, ds.p, (int) d, (int64_t) kb);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        const auto c = dc.down(); const auto s = ds.down();
        long bad = 0;
        for (size_t t = 0; t < T; ++t) {
            float top = 0;
            for (size_t k = 0; k < d; ++k) top = std::max(top, std::fabs(_cvtsh_ss(x[t * d + k])));
            const float step = glf::nvfp4_step(top);
            bad += s[t] != step;
            for (size_t b = 0; b < d / 16; ++b) {
                float m = 0;
                for (size_t k = b * 16; k < b * 16 + 16; ++k) m = std::max(m, std::fabs(_cvtsh_ss(x[t * d + k])));
                const uint8_t q = glf::nvfp4_block(m, step);
                bad += c[t * kb + at + b] != q;
                for (size_t k = b * 16; k < b * 16 + 16; ++k) bad += ((c[t * kb + k / 2] >> (4 * (k & 1))) & 15) != glf::e2m1_code(_cvtsh_ss(x[t * d + k]) / (step * glf::e4m3_value(q)));
            }
        }
        fails += bad != 0;
        printf("quantizer, width %zu: %s\n", d, bad ? "DIFFERS from the host's" : "the host's codes, scales and steps");
    }
    return fails;
}

static void bench(int has_native, size_t O, size_t K, double secs) {
    printf("bench O=%zu K=%zu: x10^12 multiply-accumulates a second\n", O, K);
    rng g(3);
    const side w(g, O, K);
    dbuf<uint8_t> dw(w.packed);
    for (size_t T : { (size_t) 128, (size_t) 1024, (size_t) 4096 }) {
        const side a(g, T, K);
        dbuf<uint8_t> da(a.packed); dbuf<float> ds(std::vector<float>(T, 1e-4f)), dc(std::vector<float>(O, 1e-4f)); dbuf<uint16_t> out(T * O);
        printf("T=%-5zu", T);
        for (int native = has_native;; native = 0) {
            gemm_args p{};
            p.a = da.p; p.w = dw.p; p.step = ds.p; p.scale = dc.p; p.out = out.p; p.ld = (int64_t) O; p.kb = p.kw = (int64_t) a.kb; p.T = (int) T; p.O = (int) O;
            auto run = [&] { CK(nvfp4_launch(p, g_tu, native, 0)); };
            run(); CK(cudaDeviceSynchronize());
            long n = 0; const double t0 = now_s(); double dt;
            do { for (int i = 0; i < 4; ++i) run(); CK(cudaDeviceSynchronize()); n += 4; dt = now_s() - t0; } while (dt < secs);
            printf("  %s %.1f", native ? "native" : "decoded", (double) n * T * O * K / dt / 1e12);
            if (!native) break;
        }
        printf("\n");
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string mode = argc > 1 ? argv[1] : "check";
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    int l2 = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
    g_tu.l2_bytes = l2; g_tu.sms = pr.multiProcessorCount;
    dbuf<int> has(1);
    nvfp4_native_probe<<<1, 1>>>(has.p);
    CK(cudaGetLastError());
    const int native = has.down()[0];
    printf("test_nvfp4: %s, compute capability %d.%d, native NVFP4 kernel in the code running here: %s\n", pr.name, pr.major, pr.minor, native == 2 ? "yes (tcgen05.mma)" : native ? "yes (mma.sync)" : "no");
    int rc = 0;
    if (mode == "check") {
        if (native) rc += check_products(native);
        rc += check_products(0) + check_quantizer();
        printf("test_nvfp4 check: %s\n", rc ? "FAIL" : "PASS");
    } else if (mode == "bench") bench(native, argc > 3 ? atoi(argv[2]) : 7680, argc > 3 ? atoi(argv[3]) : 2048, argc > 4 ? atof(argv[4]) : 0.5);
    else { fprintf(stderr, "usage: test_nvfp4 check | bench [O K [seconds]]\n"); return 2; }
    return rc != 0;
}
