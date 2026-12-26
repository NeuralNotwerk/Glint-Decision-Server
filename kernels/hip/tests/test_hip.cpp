// Tests and benchmarks of a Glint backend library through the C ABI only (no device code here), written
// for libglint_hip.so. The oracle is plain arithmetic, the golden vectors, or a second library (the
// CPU backend).
//
//   test_hip <lib> [--opt "k=v;..."] random
//       integer sums of random codes at awkward shapes against a CPU sum, at every listed width,
//       and the scaled fp16 product against fp16(float(sum) * (scale * step)) bit for bit
//   test_hip <lib> golden <model.d1q.safetensors> <golden.safetensors>
//       every weight product of a d1q file: sums from the golden codes against the golden sums
//       (8-bit layers), then the device's own quantizer on the golden input and the product of the
//       device's codes against a CPU sum (every layer whose widths the device multiplies)
//   test_hip <lib> bench [rows,rows,...] [outputs] [K] [seconds]
//       product rate at one shape (default 7680 x 2048: the feed-forward shape)
//   test_hip <lib> attn <reference lib> [rows]
//       attention (both masks) and the stages around it against the reference library
#include "../../glint_backend.h"
#include "../../sycl/tests/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

struct Lib {
    void* h = nullptr;
#define GLINT_FN(name) decltype(&::name) name = nullptr;
#define GLINT_FNS \
    GLINT_FN(glint_open) GLINT_FN(glint_close) GLINT_FN(glint_last_error) GLINT_FN(glint_get_caps) GLINT_FN(glint_sync) \
    GLINT_FN(glint_tensor_upload) GLINT_FN(glint_tensor_free) GLINT_FN(glint_weight_upload) GLINT_FN(glint_weight_free) \
    GLINT_FN(glint_quant_upload) GLINT_FN(glint_quant_free) GLINT_FN(glint_buffer_alloc) GLINT_FN(glint_buffer_free) \
    GLINT_FN(glint_codes_alloc) GLINT_FN(glint_codes_free) GLINT_FN(glint_buffer_read) GLINT_FN(glint_buffer_write) \
    GLINT_FN(glint_codes_read) GLINT_FN(glint_codes_write) GLINT_FN(glint_quantize) GLINT_FN(glint_gemm) GLINT_FN(glint_gemm_i32) \
    GLINT_FN(glint_attention_prepare) GLINT_FN(glint_attention) GLINT_FN(glint_linear)
    GLINT_FNS
#undef GLINT_FN
    glint_device* dev = nullptr;
    glint_caps    caps{};
    void load(const char* path, const char* opt) {
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); exit(2); }
#define GLINT_FN(name) name = (decltype(name)) dlsym(h, #name); if (!name) { fprintf(stderr, "%s lacks %s\n", path, #name); exit(2); }
        GLINT_FNS
#undef GLINT_FN
        if (glint_open(opt, &dev)) { fprintf(stderr, "glint_open: %s\n", glint_last_error(nullptr)); exit(2); }
        caps.struct_size = sizeof(caps);
        must(glint_get_caps(dev, &caps));
    }
    void must(int rc) const {
        if (rc) { fprintf(stderr, "backend error: %s\n", glint_last_error(dev)); exit(1); }
    }
    bool has(uint32_t wb, uint32_t ab) const {
        for (uint32_t i = 0; i < caps.n_precisions; ++i)
            if (caps.precisions[i].weight_bits == wb && caps.precisions[i].activation_bits == ab) return true;
        return false;
    }
};

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    void codes(int8_t* p, size_t n, int bits) {
        const int lo = -(1 << (bits - 1)), span = 1 << bits;
        for (size_t i = 0; i < n; ++i) p[i] = (int8_t) (lo + (int) ((next() >> 24) % span));
    }
    float unit() { return (float) ((next() >> 11) & 0xFFFFFF) / (float) 0x1000000 * 2.0f - 1.0f; }
};

static std::vector<uint8_t> pack4(const int8_t* c, size_t rows, size_t cols) {
    const size_t rb = (cols + 1) / 2;
    std::vector<uint8_t> p(rows * rb, 0);
    for (size_t r = 0; r < rows; ++r)
        for (size_t k = 0; k < cols; ++k) p[r * rb + k / 2] |= (uint8_t) ((c[r * cols + k] & 0xF) << (4 * (k % 2)));
    return p;
}
static void unpack4(const uint8_t* p, size_t rows, size_t cols, size_t rb, int8_t* c) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t k = 0; k < cols; ++k) {
            const int v = (p[r * rb + k / 2] >> (4 * (k % 2))) & 0xF;
            c[r * cols + k] = (int8_t) (v > 7 ? v - 16 : v);
        }
}
static void ref_gemm(const int8_t* a, size_t T, const int8_t* w, size_t O, size_t K, int32_t* y) {
#pragma omp parallel for schedule(static)
    for (int64_t o = 0; o < (int64_t) O; ++o) {
        const int8_t* wr = w + o * K;
        for (size_t t = 0; t < T; ++t) {
            const int8_t* ar = a + t * K;
            int32_t       s = 0;
            for (size_t k = 0; k < K; ++k) s += (int32_t) ((int16_t) ar[k] * (int16_t) wr[k]);
            y[t * O + o] = s;
        }
    }
}
static int32_t ref_dot(const int8_t* a, const int8_t* w, size_t K) {
    int32_t s = 0;
    for (size_t k = 0; k < K; ++k) s += (int32_t) a[k] * (int32_t) w[k];
    return s;
}
static uint16_t f2h(float f) { _Float16 h = (_Float16) f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float    h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float) h; }

// A stored fp16 value against the reference formula: equal, one fp16 step away (the device rounds the
// exact product once, the formula rounds twice), or wrong.
static void half_cmp(float got, float want, long* near, long* wrong) {
    const uint16_t a = f2h(got), b = f2h(want);
    if (a == b) return;
    const int ia = (a & 0x8000) ? -(int) (a & 0x7FFF) : (int) (a & 0x7FFF), ib = (b & 0x8000) ? -(int) (b & 0x7FFF) : (int) (b & 0x7FFF);
    if (std::abs(ia - ib) <= 1) ++*near; else ++*wrong;
}

static glint_weight* up_weight(Lib& L, int bits, const int8_t* w, size_t O, size_t K, const float* scale) {
    glint_weight* gw = nullptr;
    if (bits == 8) L.must(L.glint_weight_upload(L.dev, 8, w, O, K, scale, &gw));
    else { auto p = pack4(w, O, K); L.must(L.glint_weight_upload(L.dev, 4, p.data(), O, K, scale, &gw)); }
    return gw;
}

// ---- random shapes ----
static int run_random(Lib& L) {
    struct shape { size_t T, O, K; };
    const shape shapes[] = { { 1, 16, 64 },    { 9, 37, 256 },    { 105, 128, 128 },  { 129, 200, 384 },  { 300, 2048, 2048 },
                             { 17, 513, 1000 }, { 128, 129, 2048 }, { 1031, 6144, 2048 }, { 1200, 2048, 7680 }, { 2, 7680, 2048 },
                             { 1025, 1, 127 } };
    int fails = 0;
    for (uint32_t pi = 0; pi < L.caps.n_precisions; ++pi) {
        const int wb = L.caps.precisions[pi].weight_bits, ab = L.caps.precisions[pi].activation_bits;
        for (const auto& s : shapes) {
            Rng rng(s.T * 131 + s.O * 7 + s.K + wb);
            std::vector<int8_t> w(s.O * s.K), a(s.T * s.K);
            rng.codes(w.data(), w.size(), wb); rng.codes(a.data(), a.size(), ab);
            // extremes: a saturating or wrapping multiply-add would show
            for (size_t k = 0; k < s.K; ++k) { w[k] = (int8_t) -(1 << (wb - 1)); a[k] = (int8_t) -(1 << (ab - 1)); }
            std::vector<float> scale(s.O), step(s.T);
            for (auto& v : scale) v = 0.001f + 0.002f * std::fabs(rng.unit());
            for (auto& v : step) v = 0.01f + 0.05f * std::fabs(rng.unit());
            glint_weight* gw = up_weight(L, wb, w.data(), s.O, s.K, scale.data());
            glint_codes*  gc = nullptr;
            L.must(L.glint_codes_alloc(L.dev, s.T, s.K, ab, &gc));
            L.must(L.glint_codes_write(L.dev, gc, a.data(), step.data()));
            std::vector<int8_t> back(s.T * s.K); std::vector<float> bstep(s.T);
            L.must(L.glint_codes_read(L.dev, gc, back.data(), bstep.data()));
            const bool rt = back == a && bstep == step;
            std::vector<int32_t> y(s.T * s.O), yr(s.T * s.O);
            L.must(L.glint_gemm_i32(L.dev, gc, gw, y.data()));
            ref_gemm(a.data(), s.T, w.data(), s.O, s.K, yr.data());
            long bad = 0, badh = 0, near = 0;
            for (size_t i = 0; i < y.size(); ++i) bad += y[i] != yr[i];
            glint_buffer* gb = nullptr;
            L.must(L.glint_buffer_alloc(L.dev, s.T, s.O, &gb));
            L.must(L.glint_gemm(L.dev, gc, gw, gb));
            std::vector<float> f(s.T * s.O);
            L.must(L.glint_buffer_read(L.dev, gb, 0, s.T, f.data()));
            if (L.caps.float_bits == 16)
                for (size_t i = 0; i < f.size(); ++i) half_cmp(f[i], (float) yr[i] * (scale[i % s.O] * step[i / s.O]), &near, &badh);
            printf("random w%da%d T=%-5zu O=%-5zu K=%-5zu: sums %ld wrong of %zu; fp16 products %ld off by one step, %ld wrong; codes round trip %s\n", wb, ab, s.T, s.O, s.K,
                   bad, y.size(), near, badh, rt ? "ok" : "WRONG");
            fails += (bad != 0) + (badh != 0) + !rt;
            L.glint_buffer_free(L.dev, gb); L.glint_codes_free(L.dev, gc); L.glint_weight_free(L.dev, gw);
        }
    }
    printf("random: %s\n", fails ? "FAILED" : "all exact");
    return fails;
}

// ---- a d1q file on the golden request's activations ----
static int run_golden(Lib& L, const std::string& model_path, const std::string& golden_path) {
    st::file model(model_path), gold(golden_path);
    const std::string mtext = model.meta("manifest");
    st::json man = st::parse_json(mtext.data(), mtext.size());
    const st::json &lin = man.at("linears"), &grp = man.at("groups");
    int  fails = 0, ran = 0, skipped = 0, gold_ok = 0, gold_n = 0;
    long g_codes_n = 0, g_codes_bad = 0, g_codes_off2 = 0, acc_n = 0, acc_bad = 0, h_n = 0, h_bad = 0, h_near = 0;
    double mac8 = 0, mac4 = 0, step_rel = 0;
    for (auto& kv : lin.obj) {
        const std::string& name = kv.first;
        const int          wbits = (int) kv.second.at("weight_bits").num;
        const std::string& gname = kv.second.at("input").str;
        const int          abits = (int) grp.at(gname).at("act_bits").num;
        const float        alpha = (float) grp.at(gname).at("alpha").num;
        const size_t       O = (size_t) kv.second.at("shape").arr[0].num, K = (size_t) kv.second.at("shape").arr[1].num;
        if (!L.has(wbits, abits)) { ++skipped; continue; }
        const st::tensor &tw = model.at(name + ".codes"), &tsc = model.at(name + ".scale"), &tsg = model.at(gname + ".signs");
        const st::tensor& tx = gold.at(name + ".x");
        const size_t      T = tx.shape[0];
        if (tx.shape[1] != K || tsg.count() != K || tsc.count() != O) { printf("%s: shape mismatch\n", name.c_str()); ++fails; continue; }
        // file data through ordinary memory
        std::vector<uint8_t> wraw(tw.data, tw.data + tw.bytes);
        std::vector<float>   scale(O); memcpy(scale.data(), tsc.data, O * 4);
        std::vector<int8_t>  signs(K); memcpy(signs.data(), tsg.data, K);
        std::vector<int8_t>  hw(O * K);
        if (wbits == 8) memcpy(hw.data(), wraw.data(), O * K); else unpack4(wraw.data(), O, K, tw.shape[1], hw.data());
        glint_weight* gw = nullptr;
        L.must(L.glint_weight_upload(L.dev, wbits, wraw.data(), O, K, scale.data(), &gw));
        glint_quant* gq = nullptr;
        L.must(L.glint_quant_upload(L.dev, signs.data(), K, alpha, abits, &gq));
        glint_codes* gc = nullptr;
        L.must(L.glint_codes_alloc(L.dev, T, K, abits, &gc));
        std::vector<int32_t> y(T * O), yr(T * O);
        std::string note;
        // (1) golden sums from the golden codes
        if (wbits == 8 && abits == 8 && gold.t.count(name + ".acc")) {
            std::vector<int8_t> c(T * K); memcpy(c.data(), gold.at(name + ".codes").data, T * K);
            std::vector<float>  s(T);     memcpy(s.data(), gold.at(name + ".step").data, T * 4);
            L.must(L.glint_codes_write(L.dev, gc, c.data(), s.data()));
            L.must(L.glint_gemm_i32(L.dev, gc, gw, y.data()));
            const int32_t* want = (const int32_t*) gold.at(name + ".acc").data;
            long bad = 0;
            for (size_t i = 0; i < T * O; ++i) bad += y[i] != want[i];
            ++gold_n; gold_ok += bad == 0;
            if (bad) { ++fails; note += " GOLDEN-SUMS-MISMATCH"; }
        }
        // (2) the device's quantizer on the golden input (half precision in the file)
        std::vector<float> x(T * K);
        if (tx.dtype == "F16") for (size_t i = 0; i < T * K; ++i) { uint16_t u; memcpy(&u, tx.data + 2 * i, 2); x[i] = h2f(u); }
        else memcpy(x.data(), tx.data, T * K * 4);
        glint_buffer* gx = nullptr;
        L.must(L.glint_buffer_alloc(L.dev, T, K, &gx));
        L.must(L.glint_buffer_write(L.dev, gx, x.data()));
        L.must(L.glint_quantize(L.dev, gx, gq, gc));
        std::vector<int8_t> got(T * K); std::vector<float> step(T);
        L.must(L.glint_codes_read(L.dev, gc, got.data(), step.data()));
        if (abits == 8 && gold.t.count(name + ".codes")) {
            const int8_t* c = (const int8_t*) gold.at(name + ".codes").data;
            const float*  s = (const float*) gold.at(name + ".step").data;
            for (size_t i = 0; i < T * K; ++i)
                if (got[i] != c[i]) { ++g_codes_bad; g_codes_off2 += std::abs((int) got[i] - (int) c[i]) > 1; }
            g_codes_n += (long) (T * K);
            for (size_t t = 0; t < T; ++t) step_rel = std::max(step_rel, std::fabs((double) step[t] / s[t] - 1.0));
        }
        // (3) the product of the device's own codes against a CPU sum, and the scaled fp16 store
        L.must(L.glint_gemm_i32(L.dev, gc, gw, y.data()));
        ref_gemm(got.data(), T, hw.data(), O, K, yr.data());
        long bad = 0, badh = 0;
        for (size_t i = 0; i < T * O; ++i) bad += y[i] != yr[i];
        glint_buffer* gb = nullptr;
        L.must(L.glint_buffer_alloc(L.dev, T, O, &gb));
        L.must(L.glint_gemm(L.dev, gc, gw, gb));
        std::vector<float> f(T * O);
        L.must(L.glint_buffer_read(L.dev, gb, 0, T, f.data()));
        if (L.caps.float_bits == 16)
            for (size_t i = 0; i < T * O; ++i) half_cmp(f[i], (float) yr[i] * (scale[i % O] * step[i / O]), &h_near, &badh);
        acc_n += (long) (T * O); acc_bad += bad; h_n += (long) (T * O); h_bad += badh;
        if (bad || badh) { ++fails; note += " PRODUCT-MISMATCH"; }
        (wbits == 8 ? mac8 : mac4) += (double) O * K;
        if (!note.empty() || ran % 24 == 0) printf("[%3d] %-28s w%d a%d O=%-5zu K=%-5zu T=%zu%s\n", ran, name.c_str(), wbits, abits, O, K, T, note.empty() ? " ok" : note.c_str());
        ++ran;
        L.glint_buffer_free(L.dev, gb); L.glint_buffer_free(L.dev, gx); L.glint_codes_free(L.dev, gc); L.glint_quant_free(L.dev, gq); L.glint_weight_free(L.dev, gw);
    }
    printf("model %s: %d products run, %d skipped (width pair not listed by the device); multiply work at 8-bit %.0f M, at 4-bit %.0f M per token\n",
           model_path.c_str(), ran, skipped, mac8 / 1e6, mac4 / 1e6);
    if (gold_n) printf("  golden sums from golden codes        : %d of %d products bit-exact\n", gold_ok, gold_n);
    if (g_codes_n)
        printf("  device quantizer vs golden codes     : %ld of %ld differ (%.4f%%), %ld by more than one step; largest relative step difference %.2e\n",
               g_codes_bad, g_codes_n, 100.0 * g_codes_bad / g_codes_n, g_codes_off2, step_rel);
    printf("  sums of device codes vs CPU sum      : %ld wrong of %ld\n", acc_bad, acc_n);
    printf("  scaled fp16 products vs reference    : %ld wrong, %ld one fp16 step away, of %ld\n", h_bad, h_near, h_n);
    printf("golden: %s\n", fails ? "FAILED" : "passed");
    return fails;
}

// ---- product rate ----
static int run_bench(Lib& L, const std::string& rows_arg, size_t O, size_t K, double secs) {
    std::vector<size_t> rows;
    for (size_t b = 0; b < rows_arg.size();) {
        size_t e = rows_arg.find(',', b);
        if (e == std::string::npos) e = rows_arg.size();
        rows.push_back((size_t) atoll(rows_arg.substr(b, e - b).c_str()));
        b = e + 1;
    }
    int fails = 0;
    printf("product rate, %zu outputs x K %zu, device %s\n", O, K, L.caps.device_name);
    for (uint32_t pi = 0; pi < L.caps.n_precisions; ++pi) {
        const int bits = L.caps.precisions[pi].weight_bits;
        if (bits != L.caps.precisions[pi].activation_bits) continue;
        Rng rng(99 + bits);
        std::vector<int8_t> w(O * K);
        rng.codes(w.data(), w.size(), bits);
        std::vector<float> scale(O, 0.002f);
        glint_weight* gw = up_weight(L, bits, w.data(), O, K, scale.data());
        for (size_t T : rows) {
            std::vector<int8_t> a(T * K);
            rng.codes(a.data(), a.size(), bits);
            std::vector<float> step(T, 0.03f);
            glint_codes* gc = nullptr; glint_buffer* gb = nullptr;
            L.must(L.glint_codes_alloc(L.dev, T, K, bits, &gc));
            L.must(L.glint_codes_write(L.dev, gc, a.data(), step.data()));
            L.must(L.glint_buffer_alloc(L.dev, T, O, &gb));
            // sampled exactness of the sums
            std::vector<int32_t> y(T * O);
            L.must(L.glint_gemm_i32(L.dev, gc, gw, y.data()));
            long bad = 0, n = 0;
            for (size_t i = 0; i < 20000; ++i) {
                const size_t t = rng.next() % T, o = rng.next() % O;
                bad += y[t * O + o] != ref_dot(&a[t * K], &w[o * K], K); ++n;
            }
            for (size_t o = 0; o < O; o += 97) { bad += y[(T - 1) * O + o] != ref_dot(&a[(T - 1) * K], &w[o * K], K); ++n; }
            fails += bad != 0;
            // rate of the scaled fp16 product: launches are queued in batches and waited for together
            L.must(L.glint_gemm(L.dev, gc, gw, gb)); L.must(L.glint_sync(L.dev));
            double t0 = now_s(); L.must(L.glint_gemm(L.dev, gc, gw, gb)); L.must(L.glint_sync(L.dev));
            const double one = now_s() - t0;
            const int    batch = std::max(1, (int) (0.05 / std::max(one, 1e-6)));
            long launches = 0; double best = 1e30;
            t0 = now_s();
            double dt = 0;
            do {
                const double b0 = now_s();
                for (int i = 0; i < batch; ++i) L.must(L.glint_gemm(L.dev, gc, gw, gb));
                L.must(L.glint_sync(L.dev));
                best = std::min(best, (now_s() - b0) / batch);
                launches += batch;
                dt = now_s() - t0;
            } while (dt < secs);
            const double mac = (double) T * O * K;
            printf("  s%d x s%d rows %-6zu: %7.2f x10^12 MAC/s mean, %7.2f best batch (%.3f ms a product, single launch %.3f ms); sampled sums %ld wrong of %ld\n",
                   bits, bits, T, mac * launches / dt / 1e12, mac / best / 1e12, dt / launches * 1e3, one * 1e3, bad, n);
            fflush(stdout);
            L.glint_buffer_free(L.dev, gb); L.glint_codes_free(L.dev, gc);
        }
        L.glint_weight_free(L.dev, gw);
    }
    return fails;
}

// ---- attention against a reference library ----
static int run_attn(Lib& L, Lib& R, size_t T) {
    const glint_attn_shape shape{ 16, 4, 128, 0 };
    const size_t D = 128, H = 16, Hk = 4, cols = (H + 2 * Hk) * D;
    Rng rng(5);
    std::vector<float> raw(T * cols), gate(T * H), qn(D), kn(D);
    for (auto& v : raw) v = 2.0f * rng.unit();
    for (auto& v : gate) v = 2.0f * rng.unit();
    for (auto& v : qn) v = 1.0f + 0.5f * rng.unit();
    for (auto& v : kn) v = 1.0f + 0.5f * rng.unit();
    // a few sharp rows: one key dominates, so the streamed softmax has to rescale
    for (size_t t = 0; t < T; t += 37)
        for (size_t k = 0; k < D; ++k) raw[t * cols + H * D + k] *= 6.0f;
    const size_t state_len = T * 3 / 4;
    std::vector<int32_t> group(T);
    for (size_t t = 0; t < T; ++t) group[t] = t < state_len ? -1 : (int32_t) ((t - state_len) / 23);
    int fails = 0;
    auto run = [&](Lib& X, const glint_mask& mask, bool gated, std::vector<float>& out, std::vector<float>& prepared, double* secs) {
        glint_tensor *tq = nullptr, *tk = nullptr; glint_buffer *bq = nullptr, *bg = nullptr, *bo = nullptr;
        X.must(X.glint_tensor_upload(X.dev, GLINT_DTYPE_F32, qn.data(), 1, D, &tq));
        X.must(X.glint_tensor_upload(X.dev, GLINT_DTYPE_F32, kn.data(), 1, D, &tk));
        X.must(X.glint_buffer_alloc(X.dev, T, cols, &bq)); X.must(X.glint_buffer_alloc(X.dev, T, H, &bg)); X.must(X.glint_buffer_alloc(X.dev, T, H * D, &bo));
        X.must(X.glint_buffer_write(X.dev, bq, raw.data())); X.must(X.glint_buffer_write(X.dev, bg, gate.data()));
        X.must(X.glint_attention_prepare(X.dev, bq, &shape, tq, tk, 1e-5f, 1000000.0, 64, 0));
        prepared.resize(T * cols);
        X.must(X.glint_buffer_read(X.dev, bq, 0, T, prepared.data()));
        const uint64_t step = X.caps.attention_query_rows ? X.caps.attention_query_rows : T;
        X.must(X.glint_sync(X.dev));
        const double t0 = now_s();
        for (uint64_t q0 = 0; q0 < T; q0 += step) X.must(X.glint_attention(X.dev, bq, gated ? bg : nullptr, &shape, &mask, q0, std::min<uint64_t>(step, T - q0), bo));
        X.must(X.glint_sync(X.dev));
        if (secs) *secs = now_s() - t0;
        out.resize(T * H * D);
        X.must(X.glint_buffer_read(X.dev, bo, 0, T, out.data()));
        X.glint_buffer_free(X.dev, bq); X.glint_buffer_free(X.dev, bg); X.glint_buffer_free(X.dev, bo); X.glint_tensor_free(X.dev, tq); X.glint_tensor_free(X.dev, tk);
    };
    const glint_mask masks[3] = { { GLINT_MASK_SET, 0, state_len, group.data() }, { GLINT_MASK_WINDOW, 200, 0, nullptr }, { GLINT_MASK_WINDOW, (uint32_t) (4 * T), 0, nullptr } };
    const char* names[3] = { "set mask", "window 200", "causal" };
    for (int mi = 0; mi < 3; ++mi)
        for (int gated = 0; gated < 2; ++gated) {
            std::vector<float> a, b, pa, pb;
            double secs = 0;
            run(L, masks[mi], gated, a, pa, &secs);
            run(R, masks[mi], gated, b, pb, nullptr);
            double maxd = 0, sumd = 0, scale = 0, pmax = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs((double) a[i] - b[i]); maxd = std::max(maxd, d); sumd += d; scale = std::max(scale, std::fabs((double) b[i])); }
            for (size_t i = 0; i < pa.size(); ++i) pmax = std::max(pmax, std::fabs((double) pa[i] - pb[i]));
            const bool ok = maxd <= 0.03 * scale && std::isfinite(maxd);
            fails += !ok;
            printf("attention %-10s %s T=%zu: largest difference %.5f, mean %.6f (largest value %.3f); prepare differs by at most %.5f; %.2f ms  %s\n", names[mi],
                   gated ? "gated  " : "ungated", T, maxd, sumd / a.size(), scale, pmax, secs * 1e3, ok ? "ok" : "FAILED");
        }
    return fails;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_hip <lib> [--opt \"k=v;...\"] random | golden <model> <golden> | bench [rows] [O] [K] [secs] | attn <reference lib> [rows]\n"); return 2; }
    int         at = 2;
    const char* opt = "";
    if (!strcmp(argv[at], "--opt") && at + 1 < argc) { opt = argv[at + 1]; at += 2; }
    Lib L;
    L.load(argv[1], opt);
    printf("backend %s, float %u bits, pairs:", L.caps.device_name, L.caps.float_bits);
    for (uint32_t i = 0; i < L.caps.n_precisions; ++i) printf(" w%da%d", L.caps.precisions[i].weight_bits, L.caps.precisions[i].activation_bits);
    printf("\n");
    const std::string mode = at < argc ? argv[at] : "";
    int rc = 2;
    if (mode == "random") rc = run_random(L);
    else if (mode == "golden" && at + 2 < argc) rc = run_golden(L, argv[at + 1], argv[at + 2]);
    else if (mode == "bench")
        rc = run_bench(L, at + 1 < argc ? argv[at + 1] : "128,1024,4096,12500", at + 2 < argc ? (size_t) atoll(argv[at + 2]) : 7680,
                       at + 3 < argc ? (size_t) atoll(argv[at + 3]) : 2048, at + 4 < argc ? atof(argv[at + 4]) : 1.5);
    else if (mode == "attn" && at + 1 < argc) {
        Lib R;
        R.load(argv[at + 1], "");
        rc = run_attn(L, R, at + 2 < argc ? (size_t) atoll(argv[at + 2]) : 700);
        R.glint_close(R.dev);
    } else fprintf(stderr, "unknown mode\n");
    L.glint_close(L.dev);
    return rc ? 1 : 0;
}
