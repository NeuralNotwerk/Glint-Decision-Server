// The integer product on the card against CPU references, and its rate.
//
//   test_gemm random [quick]
//       random full-range codes, s8 and s4, model shapes and odd ones, token counts on and off
//       the tile sizes, every tile shape: int32 sums bit for bit, the fused fp16 store bit for bit
//   test_gemm golden MODEL.d1q.safetensors GOLDEN.safetensors
//       every product of the golden request: sums from the golden codes against the golden sums
//   test_gemm codes MODEL.d1q.safetensors [rows]
//       every product of a d1q file (any mix of widths) on random activation codes of the
//       layer's width against a CPU reference
//   test_gemm bench [O K [seconds]]
//       MAC/s by token count and tile shape, s8 and s4, and cuBLAS fp16 on the same shape
#include "../gck_gemm.cuh"
#include "safetensors.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <immintrin.h>
#include <string>
#include <vector>

using namespace gck;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(...)                                                                                             \
    do {                                                                                                   \
        cudaError_t e_ = (__VA_ARGS__);                                                                             \
        if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } \
    } while (0)

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    void codes(int8_t * p, size_t n, int bits) {
        const int lo = -(1 << (bits - 1)), span = 1 << bits;
        for (size_t i = 0; i < n; ++i) p[i] = (int8_t) (lo + (int) ((next() >> 24) % span));
    }
};

static void ref_gemm(const int8_t * a, size_t T, const int8_t * w, size_t O, size_t K, int32_t * y) {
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
static uint16_t f2h(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
static uint16_t scale_one(int32_t acc, float step, float scale) { return f2h(((float) acc * step) * scale); }

// codes [rows][cols], one per byte -> the backend's packed rows [rows][row_bytes]
static std::vector<uint8_t> pack(const int8_t * c, size_t rows, size_t cols, int bits) {
    const size_t kb = row_bytes(cols, bits);
    std::vector<uint8_t> p(rows * kb, 0);
#pragma omp parallel for
    for (size_t r = 0; r < rows; ++r)
        for (size_t k = 0; k < cols; ++k) {
            if (bits == 8) p[r * kb + k] = (uint8_t) c[r * cols + k];
            else p[r * kb + k / 2] |= (uint8_t) ((c[r * cols + k] & 0xF) << (4 * (k & 1)));
        }
    return p;
}

template <typename T> struct dbuf {
    T * p = nullptr; size_t n;
    explicit dbuf(size_t n_) : n(n_) { CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    ~dbuf() { cudaFree(p); }
    void up(const void * src, size_t count) { CK(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice)); }
    void down(void * dst, size_t count) { CK(cudaMemcpy(dst, p, count * sizeof(T), cudaMemcpyDeviceToHost)); }
};

static gemm_tuning g_tu;

// a "mode" is 8, 4, W4A8 (packed 4-bit weights x 8-bit activations) or S4D (4 x 4 on the 8-bit instruction)
static int wbits_of(int m) { return m == 8 ? 8 : 4; }
static int abits_of(int m) { return m == 8 || m == W4A8 ? 8 : 4; }
static const char * name_of(int m) { return m == 8 ? "w8a8" : m == 4 ? "w4a4" : m == W4A8 ? "w4a8 packed" : "w4a4 decoded"; }

static void launch(int bits, int out, gemm_args p, int tile) {
    gemm_tuning tu = g_tu; tu.tile = tile;
    if (bits == W4A8) { CK(out == OUT_I32 ? gemm_launch<W4A8, OUT_I32>(p, tu, 0) : gemm_launch<W4A8, OUT_F16>(p, tu, 0)); return; }
    if (bits == S4D) { CK(out == OUT_I32 ? gemm_launch<S4D, OUT_I32>(p, tu, 0) : gemm_launch<S4D, OUT_F16>(p, tu, 0)); return; }
    if (bits == 8) CK(out == OUT_I32 ? gemm_launch<8, OUT_I32>(p, tu, 0) : gemm_launch<8, OUT_F16>(p, tu, 0));
    else CK(out == OUT_I32 ? gemm_launch<4, OUT_I32>(p, tu, 0) : gemm_launch<4, OUT_F16>(p, tu, 0));
}

// one product against the reference; returns the number of wrong values (sums + fp16)
static long check_one(int bits, const int8_t * ha, size_t T, const int8_t * hw, size_t O, size_t K, int tile, const int32_t * want_or_null, rng & g, long * bad_f16 = nullptr) {
    const size_t kb = row_bytes(K, abits_of(bits)), kw = row_bytes(K, wbits_of(bits));
    auto pa = pack(ha, T, K, abits_of(bits)), pw = pack(hw, O, K, wbits_of(bits));
    std::vector<float> step(T), scale(O);
    for (auto & v : step) v = 1e-3f * (float) (1 + g.next() % 1000);
    for (auto & v : scale) v = 1e-4f * (float) (1 + g.next() % 1000);
    const size_t ld = O + 3;  // an output stride that is not the width
    dbuf<uint8_t> da(pa.size()), dw(pw.size()); dbuf<int32_t> dy(T * ld); dbuf<uint16_t> dh(T * ld); dbuf<float> dstep(T), dscale(O);
    da.up(pa.data(), pa.size()); dw.up(pw.data(), pw.size()); dstep.up(step.data(), T); dscale.up(scale.data(), O);
    CK(cudaMemset(dy.p, 0x5A, T * ld * 4)); CK(cudaMemset(dh.p, 0x5A, T * ld * 2));
    gemm_args p{};
    p.a = da.p; p.w = dw.p; p.step = dstep.p; p.scale = dscale.p; p.ld = (int64_t) ld; p.kb = (int64_t) kb; p.kw = (int64_t) kw; p.T = (int) T; p.O = (int) O;
    if (bits == W4A8) {  // to the layout this product reads; there and back must change nothing
        const int64_t n = (int64_t) (pw.size() / 16);
        std::vector<uint8_t> back(pw.size());
        for (int dir : { 1, 0 }) relay_kernel<<<(unsigned) ((n + 255) / 256), 256>>>((uint4 *) dw.p, n, dir);
        dw.down(back.data(), back.size());
        if (back != pw) return -1;
        relay_kernel<<<(unsigned) ((n + 255) / 256), 256>>>((uint4 *) dw.p, n, 1);
    }
    p.out = dy.p; launch(bits, OUT_I32, p, tile);
    p.out = dh.p; launch(bits, OUT_F16, p, tile);
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> y(T * ld), yr;
    std::vector<uint16_t> h(T * ld);
    dy.down(y.data(), T * ld); dh.down(h.data(), T * ld);
    const int32_t * want = want_or_null;
    if (!want) { yr.resize(T * O); ref_gemm(ha, T, hw, O, K, yr.data()); want = yr.data(); }
    long bad = 0, badh = 0, badpad = 0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t o = 0; o < O; ++o) {
            bad += y[t * ld + o] != want[t * O + o];
            badh += h[t * ld + o] != scale_one(want[t * O + o], step[t], scale[o]);
        }
        for (size_t o = O; o < ld; ++o) badpad += y[t * ld + o] != 0x5A5A5A5A || h[t * ld + o] != 0x5A5A;  // nothing written past a row
    }
    if (bad_f16) *bad_f16 = badh;
    return bad + badh + badpad;
}

static int run_random(bool quick) {
    int fails = 0, cases = 0;
    rng g(1);
    const int shapes[][2] = { { 2048, 2048 }, { 6144, 2048 }, { 7680, 2048 }, { 2048, 7680 }, { 512, 2048 }, { 37, 256 }, { 300, 384 }, { 129, 100 }, { 1, 31 }, { 255, 129 } };
    const int Ts[] = { 1, 7, 9, 31, 32, 33, 64, 105, 128, 129, 257, 370, 1001 };
    for (int bits : { 8, 4, (int) W4A8, (int) S4D })
        for (auto & sh : shapes) {
            const size_t O = sh[0], K = sh[1];
            std::vector<int8_t> hw(O * K);
            g.codes(hw.data(), hw.size(), wbits_of(bits));
            // the extremes in the first row, so a saturating or unsigned multiply would show
            std::fill(hw.begin(), hw.begin() + K, (int8_t) -(1 << (wbits_of(bits) - 1)));
            for (int T : Ts) {
                if ((double) T * O * K > (quick ? 3e9 : 2.2e10)) continue;
                std::vector<int8_t> ha((size_t) T * K);
                g.codes(ha.data(), ha.size(), abits_of(bits));
                std::fill(ha.begin(), ha.begin() + K, (int8_t) -(1 << (abits_of(bits) - 1)));
                std::vector<int32_t> yr((size_t) T * O);
                ref_gemm(ha.data(), T, hw.data(), O, K, yr.data());
                for (int tile : { TILE_BIG, TILE_MID, TILE_SMALL, TILE_AUTO }) {
                    const long bad = check_one(bits, ha.data(), T, hw.data(), O, K, tile, yr.data(), g);
                    ++cases; fails += bad != 0;
                    if (bad) printf("random %s O=%-4zu K=%-4zu T=%-4d tile %d : %ld wrong  FAIL\n", name_of(bits), O, K, T, tile, bad);
                }
            }
            printf("random %s O=%-4zu K=%-4zu : done (%d cases so far, %d failing)\n", name_of(bits), O, K, cases, fails);
        }
    printf("random: %d cases, %d failing (int32 sums, fused fp16 store, no write past a row; tiles big/mid/small/auto)\n", cases, fails);
    return fails;
}

static int run_golden(const std::string & model_path, const std::string & golden_path) {
    st::file model(model_path), gold(golden_path);
    st::json man = st::parse_json(model.meta("manifest").data(), model.meta("manifest").size());
    int fails = 0, n = 0; long values = 0;
    rng g(5);
    for (auto & kv : man.at("linears").obj) {
        const std::string & name = kv.first;
        if (!gold.t.count(name + ".acc")) continue;
        const int wbits = (int) kv.second.at("weight_bits").num;
        if (wbits != 8) { printf("%s: weight is %d-bit in this file, skipped\n", name.c_str(), wbits); continue; }
        const st::tensor & tc = gold.at(name + ".codes"), & tacc = gold.at(name + ".acc"), & tw = model.at(name + ".codes");
        const size_t T = tc.shape[0], K = tc.shape[1], O = tw.shape[0];
        // file data is copied to ordinary memory before it goes near the driver
        std::vector<int8_t> ha((const int8_t *) tc.data, (const int8_t *) tc.data + T * K), hw((const int8_t *) tw.data, (const int8_t *) tw.data + O * K);
        std::vector<int32_t> want(T * O);
        memcpy(want.data(), tacc.data, T * O * 4);
        long bad = 0;
        for (int tile : { TILE_AUTO, TILE_BIG, TILE_MID, TILE_SMALL }) {
            long badh = 0;
            bad += check_one(8, ha.data(), T, hw.data(), O, K, tile, want.data(), g, &badh) - badh;  // sums only: the golden file defines those
        }
        ++n; values += (long) (T * O); fails += bad != 0;
        if (bad || n % 24 == 1) printf("[%3d] %-28s O=%-4zu K=%-4zu T=%zu : %s\n", n, name.c_str(), O, K, T, bad ? "MISMATCH" : "exact");
    }
    printf("golden: %d products, %ld sums each checked under 4 tile shapes, %d products failing\n", n, values, fails);
    return fails + (n == 0);
}

static int run_codes(const std::string & model_path, size_t T) {
    st::file model(model_path);
    st::json man = st::parse_json(model.meta("manifest").data(), model.meta("manifest").size());
    int fails = 0, n8 = 0, n4 = 0, n48 = 0, skipped = 0;
    rng g(9);
    for (auto & kv : man.at("linears").obj) {
        const std::string & name = kv.first;
        const int wbits = (int) kv.second.at("weight_bits").num;
        const int abits = (int) man.at("groups").at(kv.second.at("input").str).at("act_bits").num;
        if (wbits != abits && abits != 8) { ++skipped; continue; }
        const st::tensor & tw = model.at(name + ".codes");
        const size_t O = (size_t) kv.second.at("shape").arr[0].num, K = (size_t) kv.second.at("shape").arr[1].num;
        std::vector<int8_t> hw(O * K);
        if (wbits == 8) memcpy(hw.data(), tw.data, O * K);
        else {
            const size_t rb = (K + 1) / 2;
            for (size_t o = 0; o < O; ++o)
                for (size_t k = 0; k < K; ++k) {
                    const int v = (tw.data[o * rb + k / 2] >> (4 * (k & 1))) & 0xF;
                    hw[o * K + k] = (int8_t) (v > 7 ? v - 16 : v);
                }
        }
        std::vector<int8_t> ha(T * K);
        g.codes(ha.data(), ha.size(), abits);
        const long bad = check_one(wbits != abits ? (int) W4A8 : wbits, ha.data(), T, hw.data(), O, K, TILE_AUTO, nullptr, g);
        (wbits == 8 ? n8 : wbits == abits ? n4 : n48)++; fails += bad != 0;
        if (bad) printf("%-28s w%d a%d O=%-4zu K=%-4zu : %ld wrong\n", name.c_str(), wbits, abits, O, K, bad);
    }
    printf("codes %s: %d products at 8x8, %d at 4x8 and %d at 4x4 against the CPU reference on %zu random rows (sums and fused fp16), %d failing; %d mixed-width products skipped\n",
           model_path.c_str(), n8, n48, n4, T, fails, skipped);
    return fails;
}

static int run_bench(size_t O, size_t K, double secs) {
    cublasHandle_t cb;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }
    const size_t Ts[] = { 128, 1024, 4096, 12500 };
    rng g(3);
    printf("bench O=%zu K=%zu : x10^12 multiply-accumulates per second (best tile first where auto picks it)\n", O, K);
    for (size_t T : Ts) {
        std::vector<int8_t> ha(T * K), hw(O * K);
        std::vector<float> step(T, 0.01f), scale(O, 0.001f);
        dbuf<uint16_t> dh(T * O); dbuf<float> dstep(T), dscale(O);
        dstep.up(step.data(), T); dscale.up(scale.data(), O);
        auto time = [&](auto && fn) {
            fn(); CK(cudaDeviceSynchronize());
            long   n = 0;
            double t0 = now_s(), dt;
            do { for (int i = 0; i < 4; ++i) fn(); CK(cudaDeviceSynchronize()); n += 4; dt = now_s() - t0; } while (dt < secs);
            return (double) n * T * O * K / dt / 1e12;
        };
        printf("T=%-6zu", T);
        for (int bits : { 8, (int) W4A8, 4, (int) S4D }) {  // rates only: the order of the nibbles does not matter here
            g.codes(ha.data(), ha.size(), abits_of(bits)); g.codes(hw.data(), hw.size(), wbits_of(bits));
            auto pa = pack(ha.data(), T, K, abits_of(bits)), pw = pack(hw.data(), O, K, wbits_of(bits));
            dbuf<uint8_t> da(pa.size()), dw(pw.size());
            da.up(pa.data(), pa.size()); dw.up(pw.data(), pw.size());
            gemm_args p{};
            p.a = da.p; p.w = dw.p; p.step = dstep.p; p.scale = dscale.p; p.out = dh.p; p.ld = (int64_t) O; p.kb = (int64_t) row_bytes(K, abits_of(bits)); p.kw = (int64_t) row_bytes(K, wbits_of(bits)); p.T = (int) T; p.O = (int) O;
            printf("  %s: auto %.1f", name_of(bits), time([&] { launch(bits, OUT_F16, p, TILE_AUTO); }));
            printf(" big %.1f mid %.1f small %.1f", time([&] { launch(bits, OUT_F16, p, TILE_BIG); }), time([&] { launch(bits, OUT_F16, p, TILE_MID); }),
                   time([&] { launch(bits, OUT_F16, p, TILE_SMALL); }));
        }
        {   // cuBLAS fp16: out [T][O] row-major = (W as K x O column-major)^T (A as K x T column-major)
            std::vector<uint16_t> fa(T * K), fw(O * K);
            for (auto & v : fa) v = f2h((float) ((int) (g.next() % 255) - 127) / 64.0f);
            for (auto & v : fw) v = f2h((float) ((int) (g.next() % 255) - 127) / 64.0f);
            dbuf<uint16_t> da(fa.size()), dw(fw.size());
            da.up(fa.data(), fa.size()); dw.up(fw.data(), fw.size());
            const __half one = __float2half(1.0f), zero = __float2half(0.0f);
            printf("  cuBLAS fp16: %.1f", time([&] {
                cublasHgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) O, (int) T, (int) K, &one, (const __half *) dw.p, (int) K, (const __half *) da.p, (int) K, &zero, (__half *) dh.p, (int) O);
            }));
        }
        printf("\n");
        fflush(stdout);
    }
    cublasDestroy(cb);
    return 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string mode = argc > 1 ? argv[1] : "";
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    int l2 = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
    g_tu.l2_bytes = l2; g_tu.sms = pr.multiProcessorCount;
    if (getenv("GCK_GROUP")) g_tu.group = atoi(getenv("GCK_GROUP"));
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    printf("test_gemm %s: %s, sm_%d%d, %d multiprocessors, L2 %d MiB, %zu MiB free of %zu\n", mode.c_str(), pr.name, pr.major, pr.minor, pr.multiProcessorCount, l2 >> 20, fr >> 20, tot >> 20);
    int rc = 2;
    if (mode == "random") rc = run_random(argc > 2);
    else if (mode == "golden" && argc >= 4) rc = run_golden(argv[2], argv[3]);
    else if (mode == "codes" && argc >= 3) rc = run_codes(argv[2], argc > 3 ? (size_t) atoi(argv[3]) : 105);
    else if (mode == "bench") rc = run_bench(argc > 3 ? atoi(argv[2]) : 7680, argc > 3 ? atoi(argv[3]) : 2048, argc > 4 ? atof(argv[4]) : 0.5);
    else fprintf(stderr, "usage: test_gemm random [quick] | golden MODEL GOLDEN | codes MODEL [rows] | bench [O K [seconds]]\n");
    printf("test_gemm %s: rc=%d\n", mode.c_str(), rc ? 1 : 0);
    return rc ? 1 : 0;
}
