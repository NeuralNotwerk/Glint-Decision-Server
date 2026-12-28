// Times a whole forward of a random model at a real model's widths, through the ABI, on any backend.
//   bench_stack LIBRARY OPTIONS MODEL WBITS ROWS[,ROWS...] [SECONDS] [LAYERS]
// MODEL: 2b, 4b (the Qwen3.5 trunk: gated delta nets, every fourth layer gated attention) or lfm (the d1 trunk:
// convolutions, full and sliding attention). One chain of ROWS tokens, one read-out. The codes are random numbers: this
// is a clock, not a model. With SECONDS, the first length then runs that long, its speed printed every ten seconds.
#include "../../glint_backend.h"
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static void* lib;
template <class F> static F* sym(const char* name) {
    void* p = dlsym(lib, name);
    if (!p) { std::fprintf(stderr, "no %s in the library\n", name); std::exit(1); }
    return reinterpret_cast<F*>(p);
}
#define CALL(f) sym<decltype(f)>(#f)
static glint_device* dev;
static void ok(int rc) {
    if (rc) { std::fprintf(stderr, "error: %s\n", CALL(glint_last_error)(dev)); std::exit(1); }
}
static uint64_t seed = 1;
static uint64_t next() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
static float uniform() { return static_cast<float>(next() >> 40) / 16777216.0f * 2 - 1; } // -1 .. 1
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static glint_tensor* tensor(uint64_t r, uint64_t c, float mean, float spread) {
    std::vector<float> v(r * c);
    for (float& x : v) x = mean + spread * uniform();
    glint_tensor* t;
    ok(CALL(glint_tensor_upload)(dev, GLINT_DTYPE_F32, v.data(), r, c, &t));
    return t;
}
static uint32_t wbits = 8;
static glint_weight* weight(uint64_t r, uint64_t c) {
    std::vector<uint64_t> codes(r * c * wbits / 64 + 1);
    for (uint64_t& x : codes) x = next();
    // outputs of the size of the inputs: uniform codes have a mean square of 4^bits / 12
    std::vector<float> scale(r, 0.3f / (std::sqrt(static_cast<float>(c) / 12) * static_cast<float>(1 << wbits)));
    glint_weight* w;
    ok(CALL(glint_weight_upload)(dev, wbits, codes.data(), r, c, scale.data(), &w));
    return w;
}
static glint_quant* quant(uint64_t c) {
    std::vector<int8_t> s(c);
    for (int8_t& x : s) x = next() & 1024 ? 1 : -1;
    glint_quant* q;
    ok(CALL(glint_quant_upload)(dev, s.data(), c, 0.03f, 8, &q));
    return q;
}
static std::vector<glint_block*> blocks;
template <class D> static void block(uint32_t kind, const D& d) {
    glint_block* b;
    ok(CALL(glint_block_create)(dev, kind, &d, &b));
    blocks.push_back(b);
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "bench_stack LIBRARY OPTIONS 2b|4b|lfm WBITS ROWS[,ROWS...] [SECONDS] [LAYERS]\n"); return 2; }
    lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr, "%s\n", dlerror()); return 1; }
    ok(CALL(glint_open)(argv[2], &dev));
    const std::string model = argv[3];
    wbits = static_cast<uint32_t>(std::atoi(argv[4]));
    const double seconds = argc > 6 ? std::atof(argv[6]) : 0;
    const bool lfm = model == "lfm", big = model == "4b";
    const uint64_t d = big ? 2560 : 2048, ff = lfm ? 7680 : big ? 9216 : 6144, vocab = 4096;
    const int layers = argc > 7 ? std::atoi(argv[7]) : big ? 32 : 24;
    const char* order = "ccfcscfcscfcscfcscfcscfc"; // d1's: convolution, full, sliding
    for (int l = 0; l < layers; l++) {
        const auto norm = [&](uint64_t n) { return tensor(1, n, 1, 0.2f); };
        glint_tensor* out = nullptr;
        if (lfm) {
            out = norm(d);
            const char k = order[l % 24];
            if (k == 'c') {
                glint_conv_block b{};
                b.norm_in = norm(d), b.q_in = quant(d), b.w_in = weight(3 * d, d), b.kernel = tensor(d, 7, 0, 0.5f), b.q_out = quant(d), b.w_out = weight(d, d), b.norm_out = out, b.eps = 1e-5f;
                block(GLINT_BLOCK_CONV, b);
            } else {
                glint_attention_block b{};
                b.shape = {16, 4, 128, 0};
                b.norm_in = norm(d), b.q_in = quant(d), b.w_qkv = weight(24 * 128, d), b.gate = tensor(16, d, 0, 0.02f), b.q_norm = norm(128), b.k_norm = norm(128);
                b.q_out = quant(d), b.w_o = weight(d, d), b.norm_out = out, b.eps = 1e-5f, b.rope_theta = 1e6, b.rope_angles = k == 'f' ? 32 : 64;
                b.mask_kind = k == 'f' ? GLINT_MASK_SET : GLINT_MASK_WINDOW, b.window = 256;
                block(GLINT_BLOCK_ATTENTION, b);
            }
        } else if (l % 4 != 3) {
            const uint32_t Hk = 16, Hv = big ? 32 : 16;
            glint_gdn_block b{};
            b.shape = {Hk, Hv, 128, 128};
            const uint64_t v = Hv * 128, c = 2 * Hk * 128 + v;
            b.norm_in = norm(d), b.q_in = quant(d), b.w_qkv = weight(c, d), b.w_z = weight(v, d), b.ab = tensor(2 * Hv, d, 0, 0.02f), b.kernel = tensor(c, 4, 0, 0.5f);
            b.a_log = tensor(1, Hv, 0, 1), b.dt_bias = tensor(1, Hv, 0, 1), b.norm = norm(128), b.q_out = quant(v), b.w_out = weight(d, v), b.eps = 1e-6f;
            block(GLINT_BLOCK_GDN, b);
        } else {
            const uint32_t H = big ? 16 : 8, Hk = H / 4;
            glint_gated_attention_block b{};
            b.shape = {H, Hk, 256, 0};
            b.norm_in = norm(d), b.q_in = quant(d), b.w_qkv = weight((H + 2 * Hk) * 256, d), b.w_gate = weight(H * 256, d), b.q_norm = norm(256), b.k_norm = norm(256);
            b.q_out = quant(H * 256), b.w_o = weight(d, H * 256), b.eps = 1e-6f, b.rope_theta = 1e7, b.rope_dim = 64, b.mask_kind = GLINT_MASK_BRANCH;
            block(GLINT_BLOCK_GATED_ATTENTION, b);
        }
        glint_ffn_block f{};
        f.norm_in = norm(d), f.q_in = quant(d), f.w_ab = weight(2 * ff, d), f.q_mid = quant(ff), f.w_out = weight(d, ff), f.norm_out = lfm ? out : nullptr, f.eps = 1e-6f;
        block(GLINT_BLOCK_FFN, f);
    }
    glint_tensor* embed = tensor(vocab, d, 0, 1);
    glint_graph* g;
    ok(CALL(glint_graph_create)(dev, blocks.data(), blocks.size(), embed, tensor(1, d, 1, 0.2f), 1e-6f, &g));
    glint_caps caps{};
    caps.struct_size = sizeof caps;
    ok(CALL(glint_get_caps)(dev, &caps));
    std::printf("%s | %s, %d layers, w%ua8, options '%s'\n", caps.device_name, model.c_str(), layers, wbits, argv[2]);

    const auto forward = [&](uint64_t T) {
        std::vector<int32_t> ids(T), group(T, 0);
        for (int32_t& i : ids) i = static_cast<int32_t>(next() % vocab);
        const int32_t slot = static_cast<int32_t>(T - 1), tokens[4] = {1, 2, 3, 4};
        glint_forward_request r{};
        r.ids = ids.data(), r.n_tokens = T, r.state_len = T, r.group = group.data(), r.slot_rows = &slot, r.n_slots = 1, r.token_ids = tokens, r.n_head_tokens = 4;
        float out[4];
        const double t = now();
        ok(CALL(glint_graph_run)(dev, g, &r, out));
        const double s = now() - t;
        for (float x : out)
            if (!(x - x == 0)) { std::fprintf(stderr, "a result is not finite\n"); std::exit(1); }
        return s;
    };
    std::vector<uint64_t> rows;
    for (char* p = std::strtok(argv[5], ","); p; p = std::strtok(nullptr, ",")) rows.push_back(std::strtoull(p, nullptr, 10));
    for (uint64_t T : rows) {
        forward(T);
        double best = 1e9, sum = 0;
        int n = 0;
        for (const double t0 = now(); n < 3 || (n < 20 && now() - t0 < 2); n++) {
            const double s = forward(T);
            best = std::min(best, s), sum += s;
        }
        std::printf("%7llu rows: best %9.2f ms, mean %9.2f ms, %8.0f tok/s\n", static_cast<unsigned long long>(T), best * 1e3, sum / n * 1e3, static_cast<double>(T) / best);
        std::fflush(stdout);
    }
    for (double t0 = now(), end = t0 + seconds; now() < end;) {
        uint64_t done = 0;
        const double from = now();
        while (now() - from < 10) forward(rows[0]), done += rows[0];
        std::printf("  at %4.0f s: %8.0f tok/s\n", now() - t0, static_cast<double>(done) / (now() - from));
        std::fflush(stdout);
    }
    CALL(glint_close)(dev); // prints the profile of a backend that keeps one
    return 0;
}
