// The feature level 2 operations of the SYCL backend against the CPU reference backend, through the
// C ABI of both, at the shapes of a real gated-delta-net model (16 key heads, 32 value heads of
// 128 x 128) and at the register widths the conformance test does not reach; with times.
// No model file needed.
//
//   test_level2 /path/libglint_sycl.so /path/libglint_cpu.so [largest T, default 2048] [SYCL backend options]
// With "profile=1" in the options every kernel is waited for and the backend prints the time of
// each after every case (the totals of the case's calls, the kernel compilation included).
#include "../../glint_backend.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

struct api {
    void * h;
#define F(name) decltype(&::name) name;
#define ALL(F) F(glint_open) F(glint_close) F(glint_last_error) F(glint_sync) F(glint_tensor_upload) F(glint_buffer_alloc) F(glint_buffer_free) \
    F(glint_buffer_read) F(glint_buffer_write) F(glint_backend_name) F(glint_get_features) F(glint_gdn) F(glint_attention_prepare_rope) F(glint_attention) \
    F(glint_gate) F(glint_add) F(glint_head)
    ALL(F)
#undef F
    glint_device * dev = nullptr;
    explicit api(const char * path, const char * options = nullptr) {
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); exit(2); }
#define F(name) name = (decltype(name)) dlsym(h, #name); if (!name) { fprintf(stderr, "%s lacks %s\n", path, #name); exit(2); }
        ALL(F)
#undef F
        if (glint_open(options, &dev)) { fprintf(stderr, "open %s: %s\n", path, glint_last_error(nullptr)); exit(2); }
    }
};
static uint64_t g_s = 88172645463325252ull;
static float    rnd() { g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17; return (float) ((g_s >> 20) % 20001) / 10000.0f - 1.0f; }
static std::vector<float> rvec(size_t n, float mag = 1.0f) { std::vector<float> v(n); for (auto & x : v) x = (rnd() + rnd() + rnd()) * mag; return v; }

static int g_fail = 0;
#define OK(a, x) do { if ((x) != 0) { fprintf(stderr, "FAILED on %s: %s: %s\n", a.glint_backend_name(), #x, a.glint_last_error(a.dev)); exit(1); } } while (0)

static void compare(const char * what, const std::vector<float> & s, const std::vector<float> & c, double tol) {
    double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < c.size(); ++i) { const double d = (double) s[i] - c[i]; se += d * d; sr += (double) c[i] * c[i]; mx = std::max(mx, std::fabs(d)); }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool   ok = rel <= tol && std::isfinite(rel);
    g_fail += !ok;
    printf("%-58s %9zu values  rms error / rms reference %.2e  max abs error %.4g (reference rms %.3g)  %s\n", what, c.size(), rel, mx, std::sqrt(sr / c.size()), ok ? "PASS" : "FAIL");
}
static glint_buffer * buf(api & A, uint64_t r, uint64_t c, const std::vector<float> * data = nullptr) {
    glint_buffer * b = nullptr;
    OK(A, A.glint_buffer_alloc(A.dev, r, c, &b));
    if (data) OK(A, A.glint_buffer_write(A.dev, b, data->data()));
    return b;
}
static glint_tensor * tens(api & A, uint64_t r, uint64_t c, const std::vector<float> & d) {
    glint_tensor * t = nullptr;
    OK(A, A.glint_tensor_upload(A.dev, GLINT_DTYPE_F32, d.data(), r, c, &t));
    return t;
}
// the backend prints its per-stage times at an answer read
static void report(api & S) {
    const std::vector<float> one(16, 1.0f);
    glint_buffer * x = buf(S, 1, 16, &one);
    glint_tensor * t = tens(S, 1, 16, one);
    const int32_t  id = 0;
    float          out = 0;
    OK(S, S.glint_head(S.dev, x, t, &id, 1, &out));
    S.glint_buffer_free(S.dev, x);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// a state of `state` rows, then branches of 3 to 40 rows
static std::vector<int32_t> branches(uint64_t T, uint64_t state) {
    std::vector<int32_t> g(T, -1);
    int32_t id = 1;
    for (uint64_t t = state; t < T; ++id) {
        const uint64_t n = 3 + (uint64_t) (id * 7) % 38;
        for (uint64_t i = 0; i < n && t < T; ++i) g[t++] = id;
    }
    return g;
}

struct gdn_case { uint32_t Hk, Hv, Dk, Dv, K; uint64_t T, state; bool reference; };

static void gdn(api & S, api & C, const gdn_case & g) {
    const uint64_t Cc = 2 * (uint64_t) g.Hk * g.Dk + (uint64_t) g.Hv * g.Dv, Z = (uint64_t) g.Hv * g.Dv, T = g.T;
    const auto qkv = rvec(T * Cc, 0.6f), z = rvec(T * Z, 1.0f), ab = rvec(T * 2 * g.Hv, 1.5f), kernel = rvec(Cc * g.K, 0.4f), dt = rvec(g.Hv, 0.5f);
    std::vector<float> a_log(g.Hv), norm(g.Dv);
    for (uint32_t h = 0; h < g.Hv; ++h) a_log[h] = -4.0f + 5.0f * (float) h / (float) g.Hv;
    for (uint32_t j = 0; j < g.Dv; ++j) norm[j] = 1.0f + 0.2f * rnd();
    const glint_gdn_shape shape{ g.Hk, g.Hv, g.Dk, g.Dv };
    const auto            group = branches(T, g.state);
    const glint_run_context ctx{ 0, g.state, group.data() };
    std::vector<float>    got[2];
    double                sec = 0;
    for (int which = 0; which < (g.reference ? 2 : 1); ++which) {
        api & A = which ? C : S;
        glint_buffer * bq = buf(A, T, Cc, &qkv), * bz = buf(A, T, Z, &z), * bab = buf(A, T, 2 * g.Hv, &ab), * bo = buf(A, T, Z);
        glint_tensor * tk = tens(A, Cc, g.K, kernel), * ta = tens(A, 1, g.Hv, a_log), * td = tens(A, 1, g.Hv, dt), * tn = tens(A, 1, g.Dv, norm);
        const int reps = which ? 1 : 4;  // the first SYCL call compiles the kernels
        for (int r = 0; r < reps; ++r) {
            OK(A, A.glint_sync(A.dev));
            const double t0 = now();
            OK(A, A.glint_gdn(A.dev, bq, bz, bab, &shape, tk, ta, td, tn, 1e-6f, g.state < T ? &ctx : nullptr, bo));
            OK(A, A.glint_sync(A.dev));
            const double dt = now() - t0;
            if (!which && r) sec = r == 1 ? dt : std::min(sec, dt);
        }
        got[which].resize(T * Z);
        OK(A, A.glint_buffer_read(A.dev, bo, 0, T, got[which].data()));
        A.glint_buffer_free(A.dev, bq); A.glint_buffer_free(A.dev, bz); A.glint_buffer_free(A.dev, bab); A.glint_buffer_free(A.dev, bo);
    }
    char what[160];
    snprintf(what, sizeof(what), "gdn %ux%u heads %ux%u T=%llu %s: %.2f ms", g.Hk, g.Hv, g.Dk, g.Dv, (unsigned long long) T,
             g.state < T ? "branched" : "one chain", sec * 1e3);
    report(S);
    if (g.reference) compare(what, got[0], got[1], 1e-2);
    else {
        bool finite = true;
        for (float v : got[0]) finite = finite && std::isfinite(v);
        g_fail += !finite;
        printf("%-58s %s\n", what, finite ? "(time only)" : "NOT FINITE");
    }
}

// gated attention's float part at a real shape: prepare with a partial rotation by position, the
// branch mask, the element gate
static void attention(api & S, api & C, uint64_t T, uint64_t state, uint32_t H, uint32_t Hk, uint32_t D, uint32_t rope_dim) {
    const uint64_t cols = (uint64_t) (H + 2 * Hk) * D, oc = (uint64_t) H * D;
    const auto     qkv = rvec(T * cols, 1.0f), gate = rvec(T * oc, 1.0f);
    std::vector<float> qn(D), kn(D);
    for (uint32_t i = 0; i < D; ++i) { qn[i] = 1.0f + 0.3f * rnd(); kn[i] = 1.0f + 0.3f * rnd(); }
    const auto group = branches(T, state);
    std::vector<int32_t> pos(T);
    for (uint64_t t = 0; t < T; ++t) pos[t] = t < state ? (int32_t) t : (t == state || group[t] != group[t - 1]) ? (int32_t) state : pos[t - 1] + 1;
    const glint_attn_shape shape{ H, Hk, D, 0 };
    const glint_mask       mask{ GLINT_MASK_BRANCH, 0, state, group.data() };
    std::vector<float>     got[2];
    double                 sec = 0;
    for (int which = 0; which < 2; ++which) {
        api & A = which ? C : S;
        glint_buffer * bg = buf(A, T, oc, &gate), * bo = buf(A, T, oc);
        glint_tensor * tq = tens(A, 1, D, qn), * tk = tens(A, 1, D, kn);
        for (int r = 0; r < (which ? 1 : 3); ++r) {
            glint_buffer * bq = buf(A, T, cols, &qkv);
            OK(A, A.glint_sync(A.dev));
            const double t0 = now();
            OK(A, A.glint_attention_prepare_rope(A.dev, bq, &shape, tq, tk, 1e-6f, 10000000.0, rope_dim, pos.data()));
            OK(A, A.glint_attention(A.dev, bq, nullptr, &shape, &mask, 0, T, bo));
            OK(A, A.glint_gate(A.dev, bo, bg, bo));
            OK(A, A.glint_sync(A.dev));
            const double dt = now() - t0;
            if (!which && r) sec = r == 1 ? dt : std::min(sec, dt);
            A.glint_buffer_free(A.dev, bq);
        }
        got[which].resize(T * oc);
        OK(A, A.glint_buffer_read(A.dev, bo, 0, T, got[which].data()));
        A.glint_buffer_free(A.dev, bg); A.glint_buffer_free(A.dev, bo);
    }
    char what[160];
    snprintf(what, sizeof(what), "attention %u/%u x %u rope %u T=%llu state %llu: %.2f ms", H, Hk, D, rope_dim, (unsigned long long) T, (unsigned long long) state, sec * 1e3);
    compare(what, got[0], got[1], 2e-2);
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s libglint_sycl.so libglint_cpu.so [largest T]\n", argv[0]); return 2; }
    api S(argv[1], argc > 4 ? argv[4] : nullptr), C(argv[2]);
    const uint64_t top = argc > 3 ? strtoull(argv[3], nullptr, 10) : 2048;
    glint_features f{};
    f.struct_size = sizeof(f);
    OK(S, S.glint_get_features(S.dev, &f));
    printf("%s: feature level %u, ops 0x%llx, block kinds 0x%llx, flags 0x%llx\n", S.glint_backend_name(), f.feature_level, (unsigned long long) f.ops,
           (unsigned long long) f.block_kinds, (unsigned long long) f.flags);
    // every register width of the recurrence, and key widths between them (padded)
    for (uint32_t dk : { 16u, 24u, 32u, 64u, 100u, 128u, 256u }) gdn(S, C, { 2, 4, dk, 40, 4, 150, 150, true });
    gdn(S, C, { 2, 4, 128, 40, 4, 150, 70, true });
    gdn(S, C, { 2, 2, 256, 24, 3, 77, 0, true });
    // the real shape
    for (uint64_t T = 128; T <= top; T *= 4) {
        gdn(S, C, { 16, 32, 128, 128, 4, T, T, T <= 2048 });
        gdn(S, C, { 16, 32, 128, 128, 4, T, T * 3 / 4, T <= 2048 });
    }
    attention(S, C, 300, 300, 16, 4, 256, 64);
    attention(S, C, 1000, 700, 16, 4, 256, 64);
    attention(S, C, 1000, 0, 8, 2, 128, 128);
    printf(g_fail ? "FAILED: %d\n" : "ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
