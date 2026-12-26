// Time of the float stages through the ABI on random data (the library under test is linked in).
//   bench_ops attention T [options]     prepare + set-mask attention + window attention, heads 16 / 4 x 128
//   bench_ops attn256 T [options]       causal and branch-mask attention at heads 16 / 4 x 256: the fused
//                                       kernel against the cuBLAS path (two devices), then its time
//   bench_ops gdn T [options]           gated delta net at 16 / 32 heads x 128: against plain double
//                                       arithmetic on min(T, 300) rows (one chain and branched), then its time
#include "../../glint_backend.h"

#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define OK(x) do { if ((x) != 0) { fprintf(stderr, "failed: %s: %s\n", #x, glint_last_error(dev)); return 1; } } while (0)

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const uint64_t    T = argc > 2 ? (uint64_t) atoll(argv[2]) : 2346;
    glint_device *    dev = nullptr;
    if (glint_open(argc > 3 ? argv[3] : "", &dev)) { fprintf(stderr, "open: %s\n", glint_last_error(nullptr)); return 1; }
    uint64_t s = 88172645463325252ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float) (s % 2001) / 1000.0f - 1.0f; };
    if (mode == "attn256") {
        const glint_attn_shape sh{ 16, 4, 256, 0 };
        const uint64_t cols = (sh.heads + 2 * sh.kv_heads) * sh.head_dim, oc = sh.heads * sh.head_dim;
        std::vector<float> x(T * cols), nw(sh.head_dim, 1.0f);
        for (auto & v : x) v = rnd();
        const uint64_t state = T > 96 ? T - 64 : T / 2;
        std::vector<int32_t> group(T, -1);
        for (uint64_t t = state; t < T; ++t) group[t] = (int32_t) ((t - state) / 16);
        std::string o2 = std::string(argc > 3 ? argv[3] : "") + ";attn=blas";
        glint_device * ref = nullptr;
        if (glint_open(o2.c_str(), &ref)) { fprintf(stderr, "open: %s\n", glint_last_error(nullptr)); return 1; }
        std::vector<float> got[2][2];
        glint_device * ds[2] = { dev, ref };
        int bad = 0;
        for (int w = 0; w < 2; ++w) {
            glint_device * dev = ds[w];
            glint_buffer * qkv, * out; glint_tensor * norm;
            OK(glint_buffer_alloc(dev, T, cols, &qkv)); OK(glint_buffer_alloc(dev, T, oc, &out));
            OK(glint_buffer_write(dev, qkv, x.data()));
            OK(glint_tensor_upload(dev, GLINT_DTYPE_F32, nw.data(), 1, sh.head_dim, &norm));
            OK(glint_attention_prepare_rope(dev, qkv, &sh, norm, norm, 1e-6f, 1e7, 64, nullptr));
            for (int kind = 0; kind < 2; ++kind) {
                glint_mask m{ kind ? GLINT_MASK_BRANCH : GLINT_MASK_WINDOW, 0xffffffffu, state, group.data() };
                OK(glint_attention(dev, qkv, nullptr, &sh, &m, 0, T, out));
                got[w][kind].resize(T * oc);
                OK(glint_buffer_read(dev, out, 0, T, got[w][kind].data()));
                if (w == 0) {
                    int n = 0; double t0 = now_s(), dt;
                    do { OK(glint_attention(dev, qkv, nullptr, &sh, &m, 0, T, out)); OK(glint_sync(dev)); ++n; dt = now_s() - t0; } while (dt < 0.5 && n < 50);
                    printf("attention 16/4 x 256 %s T=%llu: %.2f ms a layer\n", kind ? "branch mask" : "causal", (unsigned long long) T, dt / n * 1e3);
                }
            }
            glint_buffer_free(dev, qkv); glint_buffer_free(dev, out); glint_tensor_free(dev, norm);
        }
        for (int kind = 0; kind < 2; ++kind) {
            double worst = 0, scale = 1e-3;
            for (float v : got[1][kind]) scale = std::max(scale, (double) std::fabs(v));
            for (size_t i = 0; i < got[0][kind].size(); ++i) worst = std::max(worst, (double) std::fabs(got[0][kind][i] - got[1][kind][i]));
            printf("fused against cuBLAS path, %s: largest difference %.2e of scale %.2f %s\n", kind ? "branch mask" : "causal", worst, scale, worst <= 5e-3 * scale ? "ok" : "FAIL");
            bad += worst > 5e-3 * scale;
        }
        glint_close(ref); glint_close(dev);
        return bad ? 1 : 0;
    }
    if (mode == "gdn") {
        const glint_gdn_shape sh{ 16, 32, 128, 128 };
        const uint64_t Hk = 16, Hv = 32, Dk = 128, Dv = 128, K = 4, C = 2 * Hk * Dk + Hv * Dv, zc = Hv * Dv;
        std::vector<float> ker(C * K), alog(Hv), dtb(Hv), nrm(Dv);
        for (auto & v : ker) v = 0.7f * rnd();
        for (uint64_t h = 0; h < Hv; ++h) { alog[h] = -4.0f + 5.0f * (float) h / (float) Hv; dtb[h] = rnd(); }
        for (auto & v : nrm) v = 1.0f + 0.3f * rnd();
        glint_tensor * kt, * at, * dt, * nt;
        OK(glint_tensor_upload(dev, GLINT_DTYPE_F32, ker.data(), C, K, &kt)); OK(glint_tensor_upload(dev, GLINT_DTYPE_F32, alog.data(), 1, Hv, &at));
        OK(glint_tensor_upload(dev, GLINT_DTYPE_F32, dtb.data(), 1, Hv, &dt)); OK(glint_tensor_upload(dev, GLINT_DTYPE_F32, nrm.data(), 1, Dv, &nt));
        int bad = 0;
        for (int pass = 0; pass < 3; ++pass) {  // 0: one chain against the reference; 1: branched against it; 2: time at T
            const uint64_t n = pass == 2 ? T : std::min<uint64_t>(T, 300);
            std::vector<float> q(n * C), z(n * zc), ab(n * 2 * Hv), got(n * zc);
            for (auto & v : q) v = 2.0f * rnd();
            for (auto & v : z) v = 2.0f * rnd();
            for (auto & v : ab) v = 3.0f * rnd();
            glint_buffer * qb, * zb, * abb, * ob;
            OK(glint_buffer_alloc(dev, n, C, &qb)); OK(glint_buffer_alloc(dev, n, zc, &zb)); OK(glint_buffer_alloc(dev, n, 2 * Hv, &abb)); OK(glint_buffer_alloc(dev, n, zc, &ob));
            OK(glint_buffer_write(dev, qb, q.data())); OK(glint_buffer_write(dev, zb, z.data())); OK(glint_buffer_write(dev, abb, ab.data()));
            const uint64_t state = pass == 1 ? n / 2 : n;
            std::vector<int32_t> group(n, -1);
            for (uint64_t t = state; t < n; ++t) group[t] = (int32_t) ((t - state) / 41);
            const glint_run_context ctx{ 0, state, group.data() };
            if (pass == 2) {
                OK(glint_gdn(dev, qb, zb, abb, &sh, kt, at, dt, nt, 1e-6f, nullptr, ob)); OK(glint_sync(dev));
                int runs = 0; double t0 = now_s(), el;
                do { OK(glint_gdn(dev, qb, zb, abb, &sh, kt, at, dt, nt, 1e-6f, nullptr, ob)); OK(glint_sync(dev)); ++runs; el = now_s() - t0; } while (el < 0.5 && runs < 50);
                printf("gated delta net 16/32 x 128 T=%llu: %.2f ms a layer (%.2f us a row)\n", (unsigned long long) n, el / runs * 1e3, el / runs * 1e6 / (double) n);
            } else {
                OK(glint_gdn(dev, qb, zb, abb, &sh, kt, at, dt, nt, 1e-6f, &ctx, ob));
                OK(glint_buffer_read(dev, ob, 0, n, got.data()));
                // the device read fp16 inputs: read them back so the reference has the same numbers
                OK(glint_buffer_read(dev, qb, 0, n, q.data())); OK(glint_buffer_read(dev, zb, 0, n, z.data())); OK(glint_buffer_read(dev, abb, 0, n, ab.data()));
                std::vector<int64_t> pred(n);
                for (uint64_t t = 0; t < n; ++t) {
                    const bool first = t >= state && (t == state || group[t] != group[t - 1]);
                    pred[t] = first ? (int64_t) state - 1 : (int64_t) t - 1;
                }
                std::vector<double> c(n * C);
                #pragma omp parallel for
                for (int64_t t = 0; t < (int64_t) n; ++t) {
                    double * o = &c[t * C];
                    int64_t src = t;
                    for (uint64_t m = 0; m < K && src >= 0; ++m, src = pred[src])
                        for (uint64_t ch = 0; ch < C; ++ch) o[ch] += (double) ker[ch * K + K - 1 - m] * q[src * C + ch];
                    for (uint64_t ch = 0; ch < C; ++ch) o[ch] = o[ch] / (1.0 + std::exp(-o[ch]));
                    for (uint64_t g = 0; g < 2 * Hk; ++g) {
                        double ss = 0;
                        for (uint64_t k = 0; k < Dk; ++k) ss += o[g * Dk + k] * o[g * Dk + k];
                        const double r = 1.0 / std::sqrt(ss + 1e-6) * (g < Hk ? 1.0 / std::sqrt((double) Dk) : 1.0);
                        for (uint64_t k = 0; k < Dk; ++k) o[g * Dk + k] *= r;
                    }
                }
                std::vector<double> want(n * zc);
                #pragma omp parallel for
                for (int64_t hh = 0; hh < (int64_t) Hv; ++hh) {
                    const uint64_t h = hh, g = h / (Hv / Hk);
                    std::vector<double> S(Dk * Dv, 0.0), S0(Dk * Dv, 0.0), u(Dv);
                    for (uint64_t t = 0; t < n; ++t) {
                        if (t >= state && pred[t] == (int64_t) state - 1) S = S0;
                        const double * row = &c[t * C], * qq = row + g * Dk, * kk = row + (Hk + g) * Dk, * vv = row + 2 * Hk * Dk + h * Dv;
                        const double a = (double) ab[t * 2 * Hv + h] + dtb[h], decay = std::exp(-std::exp((double) alog[h]) * std::log1p(std::exp(a)));
                        const double beta = 1.0 / (1.0 + std::exp(-(double) ab[t * 2 * Hv + Hv + h]));
                        for (uint64_t j = 0; j < Dv; ++j) u[j] = vv[j];
                        for (uint64_t i = 0; i < Dk; ++i) for (uint64_t j = 0; j < Dv; ++j) { S[i * Dv + j] *= decay; u[j] -= S[i * Dv + j] * kk[i]; }
                        double ss = 0;
                        std::vector<double> o(Dv, 0.0);
                        for (uint64_t i = 0; i < Dk; ++i) for (uint64_t j = 0; j < Dv; ++j) { S[i * Dv + j] += kk[i] * beta * u[j]; o[j] += S[i * Dv + j] * qq[i]; }
                        for (uint64_t j = 0; j < Dv; ++j) ss += o[j] * o[j];
                        const double r = 1.0 / std::sqrt(ss / (double) Dv + 1e-6);
                        for (uint64_t j = 0; j < Dv; ++j) { const double zz = z[t * zc + h * Dv + j]; want[t * zc + h * Dv + j] = nrm[j] * o[j] * r * zz / (1.0 + std::exp(-zz)); }
                        if (t + 1 == state) S0 = S;
                    }
                }
                double worst = 0, scale = 1e-3;
                for (double v : want) scale = std::max(scale, std::fabs(v));
                for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
                printf("gated delta net against double arithmetic, %llu rows, %s: largest difference %.2e of scale %.2f %s\n", (unsigned long long) n, pass ? "branched" : "one chain", worst,
                       scale, worst <= 2e-3 * scale ? "ok" : "FAIL");
                bad += worst > 2e-3 * scale;
            }
            glint_buffer_free(dev, qb); glint_buffer_free(dev, zb); glint_buffer_free(dev, abb); glint_buffer_free(dev, ob);
        }
        glint_close(dev);
        return bad ? 1 : 0;
    }
    if (mode != "attention") { fprintf(stderr, "usage: bench_ops attention|attn256|gdn T [options]\n"); return 2; }
    const glint_attn_shape sh{ 16, 4, 128, 0 };
    const uint64_t cols = (sh.heads + 2 * sh.kv_heads) * sh.head_dim;
    std::vector<float> x(T * cols), g(T * sh.heads), nw(sh.head_dim, 1.0f);
    for (auto & v : x) v = rnd();
    for (auto & v : g) v = rnd();
    glint_buffer * qkv, * gate, * out;
    glint_tensor * norm;
    OK(glint_buffer_alloc(dev, T, cols, &qkv)); OK(glint_buffer_alloc(dev, T, sh.heads, &gate)); OK(glint_buffer_alloc(dev, T, sh.heads * sh.head_dim, &out));
    OK(glint_buffer_write(dev, qkv, x.data())); OK(glint_buffer_write(dev, gate, g.data()));
    OK(glint_tensor_upload(dev, GLINT_DTYPE_F32, nw.data(), 1, sh.head_dim, &norm));
    OK(glint_attention_prepare(dev, qkv, &sh, norm, norm, 1e-5f, 1e6, 32, 0));
    std::vector<int32_t> group(T, -1);
    const uint64_t state = T > 96 ? T - 64 : T / 2;
    for (uint64_t t = state; t < T; ++t) group[t] = (int32_t) ((t - state) / 16);
    for (int kind = 0; kind < 2; ++kind) {
        glint_mask m{ kind ? GLINT_MASK_WINDOW : GLINT_MASK_SET, 256, state, group.data() };
        OK(glint_attention(dev, qkv, gate, &sh, &m, 0, T, out)); OK(glint_sync(dev));
        int    n = 0;
        double t0 = now_s(), dt;
        do { OK(glint_attention(dev, qkv, gate, &sh, &m, 0, T, out)); OK(glint_sync(dev)); ++n; dt = now_s() - t0; } while (dt < 0.5 && n < 50);
        printf("attention %s T=%llu: %.2f ms a layer (%d runs)\n", kind ? "window 256" : "set mask", (unsigned long long) T, dt / n * 1e3, n);
    }
    glint_close(dev);
    return 0;
}
