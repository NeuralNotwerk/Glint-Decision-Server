// Every stage operation and every block kind of the SYCL backend against the CPU reference backend,
// through the C ABI of both (loaded side by side), on the same random inputs. No model file needed.
// The CPU backend works in fp32 and the SYCL backend in fp16, so results are compared by error
// relative to the reference's rms, not bit for bit.
//
//   test_stages /path/libglint_sycl.so /path/libglint_cpu.so [T]
#include "../../glint_backend.h"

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
#define ALL(F) F(glint_open) F(glint_close) F(glint_last_error) F(glint_get_caps) F(glint_sync) F(glint_tensor_upload) F(glint_weight_upload) \
    F(glint_quant_upload) F(glint_buffer_alloc) F(glint_buffer_free) F(glint_buffer_read) F(glint_buffer_write) F(glint_codes_alloc) F(glint_embed) \
    F(glint_rmsnorm) F(glint_quantize) F(glint_gemm) F(glint_linear) F(glint_swiglu) F(glint_conv_gate) F(glint_attention_prepare) F(glint_attention) \
    F(glint_gather) F(glint_head) F(glint_block_create) F(glint_block_run) F(glint_backend_name)
    ALL(F)
#undef F
    glint_device * dev = nullptr;
    explicit api(const char * path) {
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); exit(2); }
#define F(name) name = (decltype(name)) dlsym(h, #name); if (!name) { fprintf(stderr, "%s lacks %s\n", path, #name); exit(2); }
        ALL(F)
#undef F
        if (glint_open(nullptr, &dev)) { fprintf(stderr, "open %s: %s\n", path, glint_last_error(nullptr)); exit(2); }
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
    printf("%-34s %9zu values  rms error / rms reference %.2e  max abs error %.4g (reference rms %.3g)  %s\n", what, c.size(), rel, mx, std::sqrt(sr / c.size()), ok ? "PASS" : "FAIL");
}
struct both { glint_buffer * s, * c; };
static both mk(api & S, api & C, uint64_t r, uint64_t c, const std::vector<float> * data = nullptr) {
    both b{};
    OK(S, S.glint_buffer_alloc(S.dev, r, c, &b.s)); OK(C, C.glint_buffer_alloc(C.dev, r, c, &b.c));
    if (data) { OK(S, S.glint_buffer_write(S.dev, b.s, data->data())); OK(C, C.glint_buffer_write(C.dev, b.c, data->data())); }
    return b;
}
static void cmp_buf(const char * what, api & S, api & C, both b, uint64_t r, uint64_t c, double tol, uint64_t row0 = 0) {
    std::vector<float> vs(r * c), vc(r * c);
    OK(S, S.glint_buffer_read(S.dev, b.s, row0, r, vs.data())); OK(C, C.glint_buffer_read(C.dev, b.c, row0, r, vc.data()));
    compare(what, vs, vc, tol);
}
struct tens { glint_tensor * s, * c; };
static tens mkt(api & S, api & C, uint64_t r, uint64_t c, const std::vector<float> & d) {
    tens t{};
    OK(S, S.glint_tensor_upload(S.dev, GLINT_DTYPE_F32, d.data(), r, c, &t.s)); OK(C, C.glint_tensor_upload(C.dev, GLINT_DTYPE_F32, d.data(), r, c, &t.c));
    return t;
}
struct wq { glint_weight * ws, * wc; glint_quant * qs, * qc; };
static wq mkw(api & S, api & C, uint64_t O, uint64_t K) {
    wq w{};
    std::vector<int8_t> codes(O * K), signs(K);
    for (auto & v : codes) { g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17; v = (int8_t) ((int) ((g_s >> 24) % 255) - 127); }
    for (auto & v : signs) v = rnd() < 0 ? -1 : 1;
    std::vector<float> scale(O);
    for (auto & v : scale) v = (1.5f + rnd()) * 2e-4f;
    OK(S, S.glint_weight_upload(S.dev, 8, codes.data(), O, K, scale.data(), &w.ws)); OK(C, C.glint_weight_upload(C.dev, 8, codes.data(), O, K, scale.data(), &w.wc));
    OK(S, S.glint_quant_upload(S.dev, signs.data(), K, 0.031f, 8, &w.qs)); OK(C, C.glint_quant_upload(C.dev, signs.data(), K, 0.031f, 8, &w.qc));
    return w;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 3) { fprintf(stderr, "usage: test_stages libglint_sycl.so libglint_cpu.so [T]\n"); return 2; }
    api S(argv[1]), C(argv[2]);
    const uint64_t T = argc > 3 ? atoi(argv[3]) : 301, d = 512, H = 8, Hk = 2, D = 64, n = 1024, Cc = 256, KW = 7, vocab = 1000;
    printf("test_stages: %s vs %s, T=%llu d=%llu\n", S.glint_backend_name(), C.glint_backend_name(), (unsigned long long) T, (unsigned long long) d);
    const double tol = 4e-3;  // fp16 buffers against fp32

    auto xh = rvec(T * d);
    both x = mk(S, C, T, d, &xh), res = mk(S, C, T, d, &xh), o = mk(S, C, T, d);
    tens nw = mkt(S, C, 1, d, rvec(d, 0.5f));
    OK(S, S.glint_rmsnorm(S.dev, x.s, nw.s, 1e-5f, nullptr, o.s)); OK(C, C.glint_rmsnorm(C.dev, x.c, nw.c, 1e-5f, nullptr, o.c));
    cmp_buf("rmsnorm", S, C, o, T, d, tol);
    OK(S, S.glint_rmsnorm(S.dev, x.s, nw.s, 1e-5f, res.s, o.s)); OK(C, C.glint_rmsnorm(C.dev, x.c, nw.c, 1e-5f, res.c, o.c));
    cmp_buf("rmsnorm + residual", S, C, o, T, d, tol);

    tens lw = mkt(S, C, H, d, rvec(H * d, 0.05f));
    both gate = mk(S, C, T, H);
    OK(S, S.glint_linear(S.dev, x.s, lw.s, gate.s)); OK(C, C.glint_linear(C.dev, x.c, lw.c, gate.c));
    cmp_buf("linear", S, C, gate, T, H, tol);

    auto abh = rvec(T * 2 * n, 2.0f);
    both ab = mk(S, C, T, 2 * n, &abh), sw = mk(S, C, T, n);
    OK(S, S.glint_swiglu(S.dev, ab.s, sw.s)); OK(C, C.glint_swiglu(C.dev, ab.c, sw.c));
    cmp_buf("swiglu", S, C, sw, T, n, tol);

    auto bcxh = rvec(T * 3 * Cc);
    both bcx = mk(S, C, T, 3 * Cc, &bcxh), cv = mk(S, C, T, Cc);
    tens kern = mkt(S, C, Cc, KW, rvec(Cc * KW, 0.3f));
    OK(S, S.glint_conv_gate(S.dev, bcx.s, kern.s, cv.s)); OK(C, C.glint_conv_gate(C.dev, bcx.c, kern.c, cv.c));
    cmp_buf("conv_gate", S, C, cv, T, Cc, tol);

    // attention
    glint_attn_shape shp{ (uint32_t) H, (uint32_t) Hk, (uint32_t) D, 0 };
    auto qkvh = rvec(T * (H + 2 * Hk) * D);
    tens qn = mkt(S, C, 1, D, rvec(D, 0.8f)), kn = mkt(S, C, 1, D, rvec(D, 0.8f));
    both qkv = mk(S, C, T, (H + 2 * Hk) * D, &qkvh);
    OK(S, S.glint_attention_prepare(S.dev, qkv.s, &shp, qn.s, kn.s, 1e-5f, 10000.0, (uint32_t) (D / 2), 3));
    OK(C, C.glint_attention_prepare(C.dev, qkv.c, &shp, qn.c, kn.c, 1e-5f, 10000.0, (uint32_t) (D / 2), 3));
    cmp_buf("attention_prepare (norm + RoPE)", S, C, qkv, T, (H + 2 * Hk) * D, tol);
    // the next step reads the same prepared values on both sides: copy the reference's into the device
    { std::vector<float> v(T * (H + 2 * Hk) * D); OK(C, C.glint_buffer_read(C.dev, qkv.c, 0, T, v.data())); OK(S, S.glint_buffer_write(S.dev, qkv.s, v.data())); }
    std::vector<int32_t> group(T);
    const uint64_t state_len = T * 2 / 3;
    for (uint64_t t = 0; t < T; ++t) group[t] = t < state_len ? -1 : (int32_t) ((t - state_len) / 7);
    for (int kind = 0; kind < 3; ++kind) {
        glint_mask mask{ kind == 0 ? GLINT_MASK_SET : GLINT_MASK_WINDOW, kind == 1 ? 37u : (uint32_t) (2 * T), state_len, group.data() };
        both ao = mk(S, C, T, H * D);
        std::vector<float> z(T * H * D, 0.0f);
        OK(S, S.glint_buffer_write(S.dev, ao.s, z.data())); OK(C, C.glint_buffer_write(C.dev, ao.c, z.data()));
        // two query ranges, as a host driving long inputs would
        const uint64_t cut = T / 3;
        OK(S, S.glint_attention(S.dev, qkv.s, gate.s, &shp, &mask, 0, cut, ao.s)); OK(S, S.glint_attention(S.dev, qkv.s, gate.s, &shp, &mask, cut, T - cut, ao.s));
        OK(C, C.glint_attention(C.dev, qkv.c, gate.c, &shp, &mask, 0, T, ao.c));
        cmp_buf(kind == 0 ? "attention, set mask, gated" : kind == 1 ? "attention, window 37, gated" : "attention, causal, gated", S, C, ao, T, H * D, tol);
    }

    // embed, gather, head
    tens table = mkt(S, C, vocab, d, rvec(vocab * d, 0.1f));
    std::vector<int32_t> ids(T), rows = { 0, (int32_t) T - 1, 5, 5, (int32_t) T / 2 }, tok = { 1, 999, 500, 7 };
    for (auto & v : ids) { g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17; v = (int32_t) ((g_s >> 20) % vocab); }
    both e = mk(S, C, T, d), gth = mk(S, C, rows.size(), d);
    OK(S, S.glint_embed(S.dev, table.s, ids.data(), T, e.s)); OK(C, C.glint_embed(C.dev, table.c, ids.data(), T, e.c));
    cmp_buf("embed", S, C, e, T, d, tol);
    OK(S, S.glint_gather(S.dev, e.s, rows.data(), rows.size(), gth.s)); OK(C, C.glint_gather(C.dev, e.c, rows.data(), rows.size(), gth.c));
    cmp_buf("gather", S, C, gth, rows.size(), d, tol);
    std::vector<float> hs(rows.size() * tok.size()), hc(hs.size());
    OK(S, S.glint_head(S.dev, gth.s, table.s, tok.data(), tok.size(), hs.data())); OK(C, C.glint_head(C.dev, gth.c, table.c, tok.data(), tok.size(), hc.data()));
    compare("head", hs, hc, tol);

    // quantize + integer product (8-bit): same codes expected except at near ties, so compare outputs
    wq w1 = mkw(S, C, 2 * n, d);
    glint_codes * cs = nullptr, * cc = nullptr;
    OK(S, S.glint_codes_alloc(S.dev, T, d, 8, &cs)); OK(C, C.glint_codes_alloc(C.dev, T, d, 8, &cc));
    both go = mk(S, C, T, 2 * n);
    OK(S, S.glint_quantize(S.dev, o.s, w1.qs, cs)); OK(C, C.glint_quantize(C.dev, o.c, w1.qc, cc));
    OK(S, S.glint_gemm(S.dev, cs, w1.ws, go.s)); OK(C, C.glint_gemm(C.dev, cc, w1.wc, go.c));
    cmp_buf("quantize + gemm (s8 x s8)", S, C, go, T, 2 * n, 2e-2);

    // blocks: h <- h + norm_out(F(norm_in(h))), each kind once, on the same h
    const double btol = 3e-2;  // two quantizers per block: differences at rounding boundaries are a full step each
    tens n_in = mkt(S, C, 1, d, rvec(d, 0.5f)), n_out = mkt(S, C, 1, d, rvec(d, 0.5f));
    glint_run_context ctx{ 0, state_len, group.data() };
    {
        wq wa = mkw(S, C, 2 * n, d), wo = mkw(S, C, d, n);
        glint_ffn_block fs{ n_in.s, wa.qs, wa.ws, wo.qs, wo.ws, n_out.s, 1e-5f }, fc{ n_in.c, wa.qc, wa.wc, wo.qc, wo.wc, n_out.c, 1e-5f };
        glint_block * bs = nullptr, * bc = nullptr;
        OK(S, S.glint_block_create(S.dev, GLINT_BLOCK_FFN, &fs, &bs)); OK(C, C.glint_block_create(C.dev, GLINT_BLOCK_FFN, &fc, &bc));
        both h = mk(S, C, T, d, &xh);
        OK(S, S.glint_block_run(S.dev, bs, &ctx, h.s)); OK(C, C.glint_block_run(C.dev, bc, &ctx, h.c));
        cmp_buf("block: feed-forward", S, C, h, T, d, btol);
    }
    {
        wq wi = mkw(S, C, 3 * Cc, d), wo = mkw(S, C, d, Cc);
        glint_conv_block fs{ n_in.s, wi.qs, wi.ws, kern.s, wo.qs, wo.ws, n_out.s, 1e-5f }, fc{ n_in.c, wi.qc, wi.wc, kern.c, wo.qc, wo.wc, n_out.c, 1e-5f };
        glint_block * bs = nullptr, * bc = nullptr;
        OK(S, S.glint_block_create(S.dev, GLINT_BLOCK_CONV, &fs, &bs)); OK(C, C.glint_block_create(C.dev, GLINT_BLOCK_CONV, &fc, &bc));
        both h = mk(S, C, T, d, &xh);
        OK(S, S.glint_block_run(S.dev, bs, &ctx, h.s)); OK(C, C.glint_block_run(C.dev, bc, &ctx, h.c));
        cmp_buf("block: conv", S, C, h, T, d, btol);
    }
    for (int kind = 0; kind < 2; ++kind) {
        wq wqkv = mkw(S, C, (H + 2 * Hk) * D, d), wo = mkw(S, C, d, H * D);
        glint_attention_block fs{ n_in.s, wqkv.qs, wqkv.ws, lw.s, qn.s, kn.s, wo.qs, wo.ws, n_out.s, 1e-5f, shp, 10000.0, (uint32_t) (D / 2), kind == 0 ? GLINT_MASK_SET : GLINT_MASK_WINDOW, 37, 0 };
        glint_attention_block fc{ n_in.c, wqkv.qc, wqkv.wc, lw.c, qn.c, kn.c, wo.qc, wo.wc, n_out.c, 1e-5f, shp, 10000.0, (uint32_t) (D / 2), kind == 0 ? GLINT_MASK_SET : GLINT_MASK_WINDOW, 37, 0 };
        glint_block * bs = nullptr, * bc = nullptr;
        OK(S, S.glint_block_create(S.dev, GLINT_BLOCK_ATTENTION, &fs, &bs)); OK(C, C.glint_block_create(C.dev, GLINT_BLOCK_ATTENTION, &fc, &bc));
        both h = mk(S, C, T, d, &xh);
        OK(S, S.glint_block_run(S.dev, bs, &ctx, h.s)); OK(C, C.glint_block_run(C.dev, bc, &ctx, h.c));
        cmp_buf(kind == 0 ? "block: attention, set mask" : "block: attention, window 37", S, C, h, T, d, btol);
    }
    OK(S, S.glint_sync(S.dev));
    printf("test_stages: %d failing comparisons\n", g_fail);
    return g_fail ? 1 : 0;
}
