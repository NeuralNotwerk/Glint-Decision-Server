// Time of the float stages through the ABI on random data (the library under test is linked in).
//   bench_ops attention T [options]     prepare + set-mask attention + window attention at d1's shape
#include "../../glint_backend.h"

#include <chrono>
#include <cstdio>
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
    if (mode != "attention") { fprintf(stderr, "usage: bench_ops attention T [options]\n"); return 2; }
    const glint_attn_shape sh{ 16, 4, 128, 0 };
    const uint64_t cols = (sh.heads + 2 * sh.kv_heads) * sh.head_dim;
    std::vector<float> x(T * cols), g(T * sh.heads), nw(sh.head_dim, 1.0f);
    uint64_t s = 88172645463325252ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float) (s % 2001) / 1000.0f - 1.0f; };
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
