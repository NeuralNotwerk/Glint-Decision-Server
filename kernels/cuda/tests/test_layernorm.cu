// The two layer norm kernels of this backend give the same bits: a block a row (default) against a thread a row
// (layernorm=thread, the kernel shared with the HIP backend), over float16 and float32 buffers, widths that are and are
// not multiples of four, in place and not. Also times them.
//   ./build.sh lib test_layernorm && ./run.sh ln 120 build/test_layernorm
#include "../../glint_backend.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

static void must(glint_device * dev, int rc, const char * what) {
    if (rc) { printf("%s: %s\n", what, glint_last_error(dev)); exit(1); }
}

static std::vector<float> run(const char * options, uint64_t rows, uint64_t d, bool f32, bool in_place, double * ms) {
    glint_device * dev = nullptr;
    must(nullptr, glint_open(options, &dev), "open");
    std::vector<float> x(rows * d), w(d), b(d), out(rows * d);
    uint64_t s = 88172645463325252ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float) ((double) (s >> 11) / 9007199254740992.0 * 2.0 - 1.0); };
    for (auto & v : x) v = rnd() * 3.0f;
    for (uint64_t r = 0; r < rows; r += 7) for (uint64_t k = 0; k < d; ++k) x[r * d + k] += 40.0f * rnd();  // rows of another scale
    for (auto & v : w) v = 1.0f + 0.5f * rnd();
    for (auto & v : b) v = rnd();
    glint_tensor * tw = nullptr, * tb = nullptr;
    must(dev, glint_tensor_upload(dev, GLINT_DTYPE_F32, w.data(), 1, d, &tw), "weight");
    must(dev, glint_tensor_upload(dev, GLINT_DTYPE_F32, b.data(), 1, d, &tb), "bias");
    glint_buffer * bx = nullptr, * bo = nullptr;
    must(dev, f32 ? glint_buffer_alloc_f32(dev, rows, d, &bx) : glint_buffer_alloc(dev, rows, d, &bx), "x");
    must(dev, f32 ? glint_buffer_alloc_f32(dev, rows, d, &bo) : glint_buffer_alloc(dev, rows, d, &bo), "out");
    must(dev, glint_buffer_write(dev, bx, x.data()), "write");
    glint_buffer * to = in_place ? bx : bo;
    if (!in_place) {  // timed where the input is left alone
        for (int i = 0; i < 3; ++i) must(dev, glint_layernorm(dev, bx, tw, tb, 1e-5f, bo), "layernorm");
        must(dev, glint_sync(dev), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 50; ++i) must(dev, glint_layernorm(dev, bx, tw, tb, 1e-5f, bo), "layernorm");
        must(dev, glint_sync(dev), "sync");
        *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50;
    } else {
        must(dev, glint_layernorm(dev, bx, tw, tb, 1e-5f, to), "layernorm");
    }
    must(dev, glint_buffer_read(dev, to, 0, rows, out.data()), "read");
    glint_buffer_free(dev, bx); glint_buffer_free(dev, bo);
    glint_tensor_free(dev, tw); glint_tensor_free(dev, tb);
    glint_close(dev);
    return out;
}

int main() {
    int bad = 0;
    for (int f32 = 0; f32 < 2; ++f32)
        for (uint64_t d : { 1ull, 3ull, 6ull, 127ull, 384ull, 768ull, 1024ull, 1027ull, 1536ull })
            for (uint64_t rows : { 1ull, 36ull, 1024ull, 5000ull })
                for (int in_place = 0; in_place < 2; ++in_place) {
                    double t_rows = 0, t_thread = 0;
                    const auto a = run("layernorm=rows", rows, d, f32, in_place, &t_rows), b = run("layernorm=thread", rows, d, f32, in_place, &t_thread);
                    const bool same = !memcmp(a.data(), b.data(), a.size() * 4);
                    bad += !same;
                    if (!in_place || !same)
                        printf("%s rows %5llu width %4llu%s: %s; a block a row %.3f ms, a thread a row %.3f ms\n", f32 ? "float32" : "float16", (unsigned long long) rows, (unsigned long long) d,
                               in_place ? " in place" : "", same ? "same bits" : "DIFFERENT", t_rows, t_thread);
                }
    printf("%s\n", bad ? "FAILED" : "all the same bits");
    return bad != 0;
}
