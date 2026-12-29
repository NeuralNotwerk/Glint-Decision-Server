// CPU reference backend for the Glint device ABI (../glint_backend.h).
//
// Two jobs. It is the device-free oracle the other backends are checked
// against: plain code, exact int32 sums, float32 around them, no vendor
// library. And it is a supported way to serve: the integer GEMM is threaded,
// cache-blocked and runs on the widest exact SIMD kernel the processor has,
// chosen when the device is opened (int8_kernels.hpp). Every kernel gives
// the same sums as the scalar one, so the oracle does not depend on which
// is in use; "kernel=scalar" selects the reference itself.
//
// 4-bit codes are unpacked to one int8 per code at upload: on a CPU there is
// no narrower multiply to protect, and the oracle has to be able to run every
// model file. The capability report says so (GLINT_CAP_REFERENCE).
//
// Options (glint_open): "threads=N", "kernel=auto|scalar|avx2|avx512bw|
// avx-vnni|avx512-vnni|neon|neon-dotprod", and "report=all|chains|level1|level2":
// what glint_get_features lists (everything; everything but branched
// sequences; nothing beyond feature level 1; with "report=level2", nothing of
// feature level 3, the encoder section or the audio encoders'; with
// "report=level3", nothing of those last two). The operations themselves stay,
// so the host's handling of a lesser backend can be tested against the oracle.

#include "../glint_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#include "int8_kernels.hpp"
#include "../glint_float8.h"
// Another backend is this file with an offload unit: GLINT_OFFLOAD names a header with a `glint_offload` that may take a
// product off the CPU (../rockchip/offload.hpp), and that backend's name. Everything else stays as it is here.
#ifdef GLINT_OFFLOAD
#include GLINT_OFFLOAD
#else
#define GLINT_BACKEND_NAME "cpu"
#define GLINT_BACKEND_FLAGS GLINT_CAP_REFERENCE
struct glint_offload { // no unit: the CPU computes everything
    struct Held {};
    bool option(const std::string&, const std::string&) { return false; }
    const char* options() const { return ""; }
    bool open(std::string*) { return true; }
    std::string describe() const { return ""; }
    Held* hold(const int8_t*, const uint16_t*, uint64_t, uint64_t, uint32_t /*bits*/) { return nullptr; }
    void free(Held*) {}
    bool alone(const Held*) const { return false; } // true: its copy is enough, the CPU's is dropped, and read back when it is needed
    bool read(const Held*, uint64_t, uint64_t, int8_t*, uint16_t*) { return false; }
    // out[t, o] = the sum * step[t] * scale[o], as glint_gemm says; or the bare sums
    template <class Codes> bool gemm(const Held*, const Codes*, const float* /*scale*/, uint64_t /*rows of w*/, int /*threads*/, float*) { return false; }
    template <class Codes> bool gemm_i32(const Held*, const Codes*, uint64_t, int, int32_t*) { return false; }
    // Other operations it may have a faster way for; true: done. Arguments are checked before.
    template <class... A> bool attention(A&&...) { return false; }
    template <class... A> bool quantize(A&&...) { return false; }
    template <class... A> bool activate(A&&...) { return false; }
    template <class... A> bool swiglu(A&&...) { return false; }
};
#endif

namespace {

thread_local std::string g_open_error;

constexpr uint64_t BLOCK = 128; // Hadamard block

} // namespace

struct glint_device {
    std::string err;
    int threads = 1;
    bool float16_inputs = false; // option inputs=float16: the inputs of float weights are not rounded to codes
    glint_cpu::Choice int8; // the integer GEMM kernel (int8_kernels.hpp)
    int report = 0;         // what glint_get_features lists: 0 everything, 1 no branches, 2 level 1 only, 3 level 2 only, 4 no encoder section
    uint32_t request_mb = 0; // option request_mb=N: what glint_get_caps says of request memory (this backend has no such limit; for tests of the host)
    mutable glint_offload unit;
};
struct glint_tensor {
    uint64_t rows = 0, cols = 0;
    std::vector<float> v;
};
struct glint_weight {
    uint64_t rows = 0, cols = 0;
    uint32_t bits = 8;
    mutable std::vector<int8_t> codes; // [rows, cols], one code per byte; empty when only the offload unit has them
    std::vector<float> scale;  // [rows]
    mutable std::vector<uint16_t> half; // a float weight instead: fp16 [rows, cols]; bits is GLINT_CODES_E4M3
    glint_offload::Held* held = nullptr; // the offload unit's copy, if it took one
};
struct glint_quant {
    uint64_t cols = 0;
    uint32_t bits = 8;
    float alpha = 0;
    std::vector<float> signs;
};
struct glint_buffer {
    uint64_t rows = 0, cols = 0;
    std::vector<float> v;
};
struct glint_codes {
    uint64_t rows = 0, cols = 0, width = 0; // width: bytes of a row; NVFP4 has its block scales after the codes
    uint32_t bits = 8;
    std::vector<int8_t> codes;
    std::vector<uint16_t> half; // with inputs=float16, in place of codes: x / step as fp16
    std::vector<float> step;
};

namespace {

bool float_codes(uint32_t bits) { return bits == GLINT_CODES_E4M3 || bits == GLINT_CODES_NVFP4; }

int fail(glint_device* dev, const std::string& what) {
    if (dev) dev->err = what;
    else g_open_error = what;
    return -1;
}

#define GUARD_BEGIN try {
#define GUARD_END(dev)                                            \
    }                                                             \
    catch (const std::bad_alloc&) { return fail(dev, "out of memory"); } \
    catch (const std::exception& e) { return fail(dev, e.what()); }     \
    catch (...) { return fail(dev, "unknown error"); }

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, u;
    if (exp == 0) {
        if (man == 0) u = sign << 31;
        else {
            int e = -1;
            do { man <<= 1; e++; } while (!(man & 0x400u));
            u = (sign << 31) | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) u = (sign << 31) | 0x7f800000u | (man << 13);
    else u = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}


// Float dot product in 32 independent partial sums (four 8-wide or eight
// 4-wide registers), so the adds do not wait on each other.
inline float dot_f32(const float* a, const float* b, uint64_t n) {
    float p[32] = {0};
    uint64_t k = 0;
    for (; k + 32 <= n; k += 32)
        for (int l = 0; l < 32; l++) p[l] += a[k + l] * b[k + l];
    for (int w = 16; w >= 1; w >>= 1)
        for (int l = 0; l < w; l++) p[l] += p[l + w];
    float s = p[0];
    for (; k < n; k++) s += a[k] * b[k];
    return s;
}

// In-place fast Walsh-Hadamard transform of 128 values, natural (Sylvester)
// order, unnormalised: y = H x with H[i][j] = (-1)^popcount(i & j).
inline void fwht128(float* x) {
    for (uint64_t h = 1; h < BLOCK; h <<= 1)
        for (uint64_t i = 0; i < BLOCK; i += h << 1)
            for (uint64_t j = i; j < i + h; j++) {
                float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
}

// The CPU's copy of a weight, fetched from the offload unit if only that has it.
bool on_cpu(glint_device* dev, const glint_weight* w) {
    if (!w->held || !w->codes.empty() || !w->half.empty()) return true;
    const bool real = float_codes(w->bits);
    if (real) w->half.resize(w->rows * w->cols);
    else w->codes.resize(w->rows * w->cols);
    if (dev->unit.read(w->held, w->rows, w->cols, real ? nullptr : w->codes.data(), real ? w->half.data() : nullptr)) return true;
    w->codes.clear(), w->half.clear();
    return false;
}

// The integer GEMM: acc[t][o] = sum_k a[t][k] * w[o][k], handed to `sink`
// (t, o, acc). Blocked so a block of activation rows and a block of weight
// rows stay in cache together.
template <class Sink>
void gemm_blocks(const glint_codes* a, const glint_weight* w, const glint_device* dev, Sink sink) {
    const int threads = dev->threads;
    const glint_cpu::Dot4 dot4 = dev->int8.kernel.fn;
    const uint64_t T = a->rows, O = w->rows, d = w->cols;
    const uint64_t tb = std::max<uint64_t>(4, (256u << 10) / d); // ~256 KiB of activations
    const uint64_t ob = std::max<uint64_t>(4, (128u << 10) / d); // ~128 KiB of weights
    const int64_t ntb = static_cast<int64_t>((T + tb - 1) / tb), nob = static_cast<int64_t>((O + ob - 1) / ob);
#pragma omp parallel for collapse(2) schedule(dynamic, 1) num_threads(threads)
    for (int64_t bt = 0; bt < ntb; bt++)
        for (int64_t bo = 0; bo < nob; bo++) {
            const uint64_t t0 = bt * tb, t1 = std::min(T, t0 + tb), o0 = bo * ob, o1 = std::min(O, o0 + ob);
            std::vector<int8_t> few;
            if (t1 - t0 < 4) few.assign(4 * d, 0), std::memcpy(few.data(), &a->codes[t0 * d], (t1 - t0) * d);
            for (uint64_t o = o0; o < o1; o++) {
                const int8_t* wr = &w->codes[o * d];
                uint64_t t = t0;
                for (; t + 4 <= t1; t += 4) {
                    int32_t acc[4];
                    dot4(&a->codes[t * d], d, wr, d, acc);
                    for (uint64_t r = 0; r < 4; r++) sink(t + r, o, acc[r]);
                }
                if (t == t1) continue;
                int32_t acc[4]; // the last one to three rows: with some before them again, or with zeros where there are none
                const uint64_t from = t1 - t0 >= 4 ? t1 - 4 : t0;
                dot4(t1 - t0 >= 4 ? &a->codes[from * d] : few.data(), d, wr, d, acc);
                for (; t < t1; t++) sink(t, o, acc[t - from]);
            }
        }
}

// The float GEMM: sum_k v(a[t][k]) * W[o][k] / scale[o], handed to `sink`. Weight rows are widened a block at a time.
template <class Sink>
void gemm_float(const glint_codes* a, const glint_weight* w, const glint_device* dev, Sink sink) {
    const uint64_t T = a->rows, O = w->rows, d = w->cols;
    float value[256];
    for (int c = 0; c < 256; c++) value[c] = glf::e4m3_value(static_cast<uint8_t>(c));
    std::vector<float> x(T * d);
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        if (!a->half.empty()) {
            for (uint64_t k = 0; k < d; k++) x[t * d + k] = glf::fp16_value(a->half[t * d + k]);
            continue;
        }
        const uint8_t* c = reinterpret_cast<const uint8_t*>(&a->codes[t * a->width]);
        if (a->bits == GLINT_CODES_NVFP4)
            for (uint64_t k = 0; k < d; k++) x[t * d + k] = glf::e2m1_value(c[k]) * value[c[d + k / glf::NVFP4_BLOCK]];
        else
            for (uint64_t k = 0; k < d; k++) x[t * d + k] = value[c[k]];
    }
    const uint64_t ob = std::max<uint64_t>(1, (64u << 10) / (4 * d)); // ~64 KiB of weights
#pragma omp parallel num_threads(dev->threads)
    {
        std::vector<float> rows(ob * d);
#pragma omp for schedule(dynamic, 1)
        for (int64_t bo = 0; bo < static_cast<int64_t>((O + ob - 1) / ob); bo++) {
            const uint64_t o0 = bo * ob, o1 = std::min(O, o0 + ob);
            for (uint64_t i = 0; i < (o1 - o0) * d; i++) rows[i] = glf::fp16_value(w->half[o0 * d + i]);
            for (uint64_t t = 0; t < T; t++)
                for (uint64_t o = o0; o < o1; o++) sink(t, o, dot_f32(&x[t * d], &rows[(o - o0) * d], d));
        }
    }
}

bool mask_allows(const glint_mask* m, uint64_t i, uint64_t j) {
    if (m->kind == GLINT_MASK_WINDOW) return j <= i && j + m->window > i;
    if (m->kind == GLINT_MASK_BRANCH) return j <= i && (j < m->state_len || m->group[j] == m->group[i]);
    if (m->kind == GLINT_MASK_NEAR) return (i > j ? i - j : j - i) <= m->window && (!m->group || m->group[i] == m->group[j]);
    return i < m->state_len || j < m->state_len || m->group[i] == m->group[j];
}

// The rows [first, second) that row i sees under GLINT_MASK_NEAR.
std::pair<uint64_t, uint64_t> near_range(const glint_mask* m, uint64_t T, uint64_t i) {
    uint64_t lo = i, hi = i + 1;
    while (lo > 0 && mask_allows(m, i, lo - 1)) lo--;
    while (hi < T && mask_allows(m, i, hi)) hi++;
    return {lo, hi};
}

} // namespace

extern "C" {

uint32_t glint_abi_version(void) { return GLINT_ABI_VERSION; }
const char* glint_backend_name(void) { return GLINT_BACKEND_NAME; }

int glint_open(const char* options, glint_device** out) {
    if (!out) return fail(nullptr, "glint_open: out is NULL");
    *out = nullptr;
    GUARD_BEGIN
    auto* dev = new glint_device();
#ifdef _OPENMP
    dev->threads = omp_get_max_threads();
#endif
    std::string kernel = "auto";
    std::string opts = options ? options : "";
    size_t at = 0;
    while (at < opts.size()) {
        size_t end = opts.find(';', at);
        if (end == std::string::npos) end = opts.size();
        std::string kv = opts.substr(at, end - at);
        at = end + 1;
        if (kv.empty()) continue;
        size_t eq = kv.find('=');
        std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
        if (key == "threads") {
            int n = std::atoi(val.c_str());
            if (n < 1) {
                delete dev;
                return fail(nullptr, GLINT_BACKEND_NAME " backend: threads must be at least 1");
            }
            dev->threads = n;
        } else if (key == "kernel") {
            kernel = val;
        } else if (key == "inputs" && (val == "codes" || val == "float16")) {
            dev->float16_inputs = val == "float16";
        } else if (key == "report" && (val == "all" || val == "chains" || val == "level1" || val == "level2" || val == "level3")) {
            dev->report = val == "all" ? 0 : val == "chains" ? 1 : val == "level1" ? 2 : val == "level2" ? 3 : 4;
        } else if (key == "request_mb" && std::atoi(val.c_str()) >= 0) {
            dev->request_mb = (uint32_t) std::atoi(val.c_str());
        } else if (!dev->unit.option(key, val)) {
            delete dev;
            return fail(nullptr, GLINT_BACKEND_NAME " backend: unknown option '" + kv + "' (known: threads=N, kernel=NAME, inputs=codes|float16, report=all|chains|level1|level2|level3, request_mb=N" + glint_offload().options() + ")");
        }
    }
    std::string why;
    if (!glint_cpu::choose(kernel, &dev->int8, &why)) {
        delete dev;
        return fail(nullptr, GLINT_BACKEND_NAME " backend: " + why);
    }
    if (!dev->unit.open(&why)) {
        delete dev;
        return fail(nullptr, GLINT_BACKEND_NAME " backend: " + why);
    }
    *out = dev;
    return 0;
    GUARD_END(nullptr)
}

void glint_close(glint_device* dev) { delete dev; }

const char* glint_last_error(glint_device* dev) { return dev ? dev->err.c_str() : g_open_error.c_str(); }

int glint_get_caps(glint_device* dev, glint_caps* caps) {
    if (!dev || !caps) return fail(dev, "glint_get_caps: NULL argument");
    if (caps->struct_size != sizeof(glint_caps)) return fail(dev, "glint_get_caps: struct_size mismatch");
    std::memset(caps, 0, sizeof(*caps));
    caps->struct_size = sizeof(glint_caps);
    caps->abi_version = GLINT_ABI_VERSION;
    caps->flags = GLINT_CAP_STAGES | GLINT_CAP_BLOCKS | GLINT_CAP_WHOLE_FORWARD | GLINT_BACKEND_FLAGS;
    caps->preferred_level = GLINT_LEVEL_STAGES;
    caps->float_bits = 32;
    const uint8_t pairs[4][2] = {{8, 8}, {4, 8}, {8, 4}, {4, 4}};
    caps->n_precisions = 4;
    for (int i = 0; i < 4; i++) {
        caps->precisions[i].weight_bits = pairs[i][0];
        caps->precisions[i].activation_bits = pairs[i][1];
        caps->precisions[i].relative_rate = 1.0f; // all run as int8 here
    }
    caps->attention_query_rows = 1024;
    caps->request_mb = dev->request_mb;
#if defined(GLINT_X86)
    const char* arch = "x86-64";
#elif defined(GLINT_ARM64)
    const char* arch = "arm64";
#else
    const char* arch = "generic";
#endif
    // The report says which integer kernel runs and whether it has ever been
    // run on real hardware by its authors; one that has not is trusted only
    // as far as its self-check at open.
    std::snprintf(caps->device_name, sizeof(caps->device_name), "CPU %s, int8 kernel %s (%s), %d threads%s%s%s", arch, dev->int8.kernel.name,
                  dev->int8.kernel.run_by_authors ? "tested" : "UNTESTED by its authors; self-check passed", dev->threads,
                  dev->int8.note.empty() ? "" : "; ", dev->int8.note.c_str(), dev->unit.describe().c_str());
    return 0;
}

int glint_sync(glint_device*) { return 0; }

/* ------------------------------------------------------------------ uploads */

int glint_tensor_upload(glint_device* dev, uint32_t dtype, const void* data, uint64_t rows, uint64_t cols,
                        glint_tensor** out) {
    if (!dev || !data || !out) return fail(dev, "glint_tensor_upload: NULL argument");
    GUARD_BEGIN
    auto* t = new glint_tensor();
    t->rows = rows;
    t->cols = cols;
    const uint64_t n = rows * cols;
    t->v.resize(n);
    if (dtype == GLINT_DTYPE_F32) std::memcpy(t->v.data(), data, n * 4);
    else if (dtype == GLINT_DTYPE_BF16 || dtype == GLINT_DTYPE_F16) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        const bool bf = dtype == GLINT_DTYPE_BF16;
#pragma omp parallel for num_threads(dev->threads) if (n > (1u << 20))
        for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
            uint16_t h;
            std::memcpy(&h, p + 2 * i, 2);
            t->v[i] = bf ? bf16_to_f32(h) : f16_to_f32(h);
        }
    } else {
        delete t;
        return fail(dev, "glint_tensor_upload: unknown dtype");
    }
    *out = t;
    return 0;
    GUARD_END(dev)
}
void glint_tensor_free(glint_device*, glint_tensor* t) { delete t; }

int glint_weight_upload(glint_device* dev, uint32_t bits, const void* codes, uint64_t rows, uint64_t cols,
                        const float* scale, glint_weight** out) {
    if (!dev || !codes || !scale || !out) return fail(dev, "glint_weight_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_weight_upload: bits must be 8 or 4");
    GUARD_BEGIN
    auto* w = new glint_weight();
    w->rows = rows;
    w->cols = cols;
    w->bits = bits;
    w->codes.resize(rows * cols);
    w->scale.assign(scale, scale + rows);
    if (bits == 8) std::memcpy(w->codes.data(), codes, rows * cols);
    else {
        const uint8_t* p = static_cast<const uint8_t*>(codes);
        const uint64_t stride = (cols + 1) / 2;
        for (uint64_t r = 0; r < rows; r++)
            for (uint64_t c = 0; c < cols; c++) {
                uint8_t nib = (p[r * stride + c / 2] >> ((c & 1) * 4)) & 0xf;
                w->codes[r * cols + c] = static_cast<int8_t>(nib > 7 ? static_cast<int>(nib) - 16 : nib);
            }
    }
    w->held = dev->unit.hold(w->codes.data(), nullptr, rows, cols, bits);
    if (w->held && dev->unit.alone(w->held)) std::vector<int8_t>().swap(w->codes);
    *out = w;
    return 0;
    GUARD_END(dev)
}
void glint_weight_free(glint_device* dev, glint_weight* w) {
    if (w && w->held) dev->unit.free(w->held);
    delete w;
}

// Held as fp16, which every named format fits; the products are float32.
int glint_weight_upload_float(glint_device* dev, const glint_float_format* format, const void* codes, const void* block_scales, uint64_t rows,
                              uint64_t cols, const float* scale, glint_weight** out) {
    if (!dev || !format || !codes || !scale || !out) return fail(dev, "glint_weight_upload_float: NULL argument");
    GUARD_BEGIN
    auto w = std::make_unique<glint_weight>();
    w->rows = rows;
    w->cols = cols;
    w->bits = GLINT_CODES_E4M3;
    const std::string bad = glf::widen(*format, codes, block_scales, rows, cols, scale, &w->half, &w->scale);
    if (!bad.empty()) return fail(dev, "glint_weight_upload_float: " + bad);
    w->held = dev->unit.hold(nullptr, w->half.data(), rows, cols, 0);
    if (w->held && dev->unit.alone(w->held)) std::vector<uint16_t>().swap(w->half);
    *out = w.release();
    return 0;
    GUARD_END(dev)
}

int glint_get_float_formats(glint_device* dev, glint_float_support* list, uint32_t cap, uint32_t* n) {
    if (!dev || !n || (cap && !list)) return fail(dev, "glint_get_float_formats: NULL argument");
    std::vector<glint_float_support> mine;
    for (const auto& f : {glf::FP8, glf::FP8_E5M2, glf::FP4, glf::MXFP8, glf::MXFP4, glf::NVFP4})
        mine.push_back({f, GLINT_CODES_E4M3, 16, 0, 0.35f}); // measured on an EPYC 7532 (AVX2): 67 against 190 x10^9 products a second
    mine.push_back({glf::NVFP4, GLINT_CODES_NVFP4, 16, 0, 0.35f}); // the same loop
    glf::list_formats(mine, list, cap, n);
    return 0;
}

int glint_quant_upload(glint_device* dev, const int8_t* signs, uint64_t cols, float alpha, uint32_t bits,
                       glint_quant** out) {
    if (dev && out && float_codes(bits)) {
        if (signs) return fail(dev, "glint_quant_upload: float codes take no signs");
        GUARD_BEGIN
        auto* q = new glint_quant();
        q->cols = cols;
        q->bits = bits;
        *out = q;
        return 0;
        GUARD_END(dev)
    }
    if (!dev || !signs || !out) return fail(dev, "glint_quant_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_quant_upload: bits must be 8 or 4");
    if (cols % BLOCK) return fail(dev, "glint_quant_upload: width must be a multiple of 128");
    GUARD_BEGIN
    auto* q = new glint_quant();
    q->cols = cols;
    q->bits = bits;
    q->alpha = alpha;
    q->signs.resize(cols);
    for (uint64_t i = 0; i < cols; i++) {
        if (signs[i] != 1 && signs[i] != -1) {
            delete q;
            return fail(dev, "glint_quant_upload: signs must be +1 or -1");
        }
        q->signs[i] = signs[i];
    }
    *out = q;
    return 0;
    GUARD_END(dev)
}
void glint_quant_free(glint_device*, glint_quant* q) { delete q; }

/* ------------------------------------------------------------------ buffers */

int glint_buffer_alloc(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc: NULL argument");
    GUARD_BEGIN
    auto* b = new glint_buffer();
    b->rows = rows;
    b->cols = cols;
    b->v.resize(rows * cols);
    *out = b;
    return 0;
    GUARD_END(dev)
}
void glint_buffer_free(glint_device*, glint_buffer* b) { delete b; }
// Every buffer of this backend is float32 already.
int glint_buffer_alloc_f32(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out) {
    return glint_buffer_alloc(dev, rows, cols, out);
}

int glint_codes_alloc(glint_device* dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if (bits != 8 && bits != 4 && !float_codes(bits)) return fail(dev, "glint_codes_alloc: bits must be 8, 4 or a GLINT_CODES_*");
    GUARD_BEGIN
    auto* c = new glint_codes();
    c->rows = rows;
    c->cols = cols;
    c->bits = bits;
    c->width = bits == GLINT_CODES_NVFP4 ? cols + (cols + glf::NVFP4_BLOCK - 1) / glf::NVFP4_BLOCK : cols;
    if (dev->float16_inputs && float_codes(bits)) c->half.resize(rows * cols);
    else c->codes.resize(rows * c->width);
    c->step.resize(rows);
    *out = c;
    return 0;
    GUARD_END(dev)
}
void glint_codes_free(glint_device*, glint_codes* c) { delete c; }

int glint_buffer_read(glint_device* dev, const glint_buffer* b, uint64_t row0, uint64_t nrows, float* out) {
    if (!dev || !b || !out) return fail(dev, "glint_buffer_read: NULL argument");
    if (row0 + nrows > b->rows) return fail(dev, "glint_buffer_read: rows out of range");
    std::memcpy(out, &b->v[row0 * b->cols], nrows * b->cols * 4);
    return 0;
}
int glint_buffer_write(glint_device* dev, glint_buffer* b, const float* data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    std::memcpy(b->v.data(), data, b->v.size() * 4);
    return 0;
}
int glint_codes_read(glint_device* dev, const glint_codes* c, int8_t* codes, float* step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_read: NULL argument");
    if (!c->half.empty()) return fail(dev, "glint_codes_read: with inputs=float16 the inputs are not codes");
    std::memcpy(codes, c->codes.data(), c->codes.size());
    std::memcpy(step, c->step.data(), c->step.size() * 4);
    return 0;
}
int glint_codes_write(glint_device* dev, glint_codes* c, const int8_t* codes, const float* step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_write: NULL argument");
    if (!c->half.empty()) return fail(dev, "glint_codes_write: with inputs=float16 the inputs are not codes");
    if (c->bits == GLINT_CODES_E4M3) {
        for (uint64_t i = 0; i < c->codes.size(); i++)
            if ((codes[i] & 0x7F) == 0x7F) return fail(dev, "glint_codes_write: an E4M3 code is a NaN");
    } else if (c->bits == GLINT_CODES_NVFP4) {
        for (uint64_t i = 0; i < c->codes.size(); i++)
            if (static_cast<uint8_t>(codes[i]) > (i % c->width < c->cols ? 0xF : 0x7E)) return fail(dev, "glint_codes_write: not an NVFP4 code or block scale");
    } else {
        const int lo = -(1 << (c->bits - 1)), hi = (1 << (c->bits - 1)) - 1;
        for (uint64_t i = 0; i < c->codes.size(); i++)
            if (codes[i] < lo || codes[i] > hi) return fail(dev, "glint_codes_write: code outside the buffer's width");
    }
    std::memcpy(c->codes.data(), codes, c->codes.size());
    std::memcpy(c->step.data(), step, c->step.size() * 4);
    return 0;
}

/* --------------------------------------------------------------- operations */

int glint_embed(glint_device* dev, const glint_tensor* table, const int32_t* ids, uint64_t n, glint_buffer* out) {
    if (!dev || !table || !ids || !out) return fail(dev, "glint_embed: NULL argument");
    if (out->rows != n || out->cols != table->cols) return fail(dev, "glint_embed: out must be [n, table.cols]");
    for (uint64_t r = 0; r < n; r++) {
        if (ids[r] < 0 || static_cast<uint64_t>(ids[r]) >= table->rows) return fail(dev, "glint_embed: token id out of range");
        std::memcpy(&out->v[r * out->cols], &table->v[static_cast<uint64_t>(ids[r]) * table->cols], table->cols * 4);
    }
    return 0;
}

int glint_rmsnorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight, float eps,
                  const glint_buffer* residual, glint_buffer* out) {
    if (!dev || !x || !weight || !out) return fail(dev, "glint_rmsnorm: NULL argument");
    const uint64_t T = x->rows, d = x->cols;
    if (weight->rows * weight->cols != d) return fail(dev, "glint_rmsnorm: weight width mismatch");
    if (out->rows != T || out->cols != d) return fail(dev, "glint_rmsnorm: out shape mismatch");
    if (residual && (residual->rows != T || residual->cols != d)) return fail(dev, "glint_rmsnorm: residual shape mismatch");
    const float* w = weight->v.data();
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* xr = &x->v[t * d];
        float* o = &out->v[t * d];
        double ss = 0;
        for (uint64_t k = 0; k < d; k++) ss += static_cast<double>(xr[k]) * xr[k];
        const float var = static_cast<float>(ss / static_cast<double>(d));
        const float r = 1.0f / std::sqrt(var + eps);
        if (residual) {
            const float* res = &residual->v[t * d];
            for (uint64_t k = 0; k < d; k++) o[k] = w[k] * (xr[k] * r) + res[k];
        } else {
            for (uint64_t k = 0; k < d; k++) o[k] = w[k] * (xr[k] * r);
        }
    }
    return 0;
}

int glint_quantize(glint_device* dev, const glint_buffer* x, const glint_quant* q, glint_codes* out) {
    if (!dev || !x || !q || !out) return fail(dev, "glint_quantize: NULL argument");
    const uint64_t T = x->rows, d = x->cols;
    if (q->cols != d) return fail(dev, "glint_quantize: quantizer width mismatch");
    if (out->rows != T || out->cols != d || out->bits != q->bits) return fail(dev, "glint_quantize: out shape or width mismatch");
    if (!out->half.empty()) {
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float* xr = &x->v[t * d];
            float top = 1e-12f;
            for (uint64_t k = 0; k < d; k++) top = std::max(top, std::fabs(xr[k]));
            const float step = out->step[t] = top / glf::E4M3_MAX;
            for (uint64_t k = 0; k < d; k++) out->half[t * d + k] = glf::fp16_nearest(xr[k] / step);
        }
        return 0;
    }
    if (dev->unit.quantize(dev->threads, x->v.data(), T, d, q->bits, q->signs.data(), q->alpha, out->codes.data(), out->step.data())) return 0;
    if (q->bits == GLINT_CODES_E4M3) {
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float* xr = &x->v[t * d];
            float top = 1e-12f;
            for (uint64_t k = 0; k < d; k++) top = std::max(top, std::fabs(xr[k]));
            const float step = top / glf::E4M3_MAX;
            out->step[t] = step;
            for (uint64_t k = 0; k < d; k++) out->codes[t * d + k] = static_cast<int8_t>(glf::e4m3_code(xr[k] / step));
        }
        return 0;
    }
    if (q->bits == GLINT_CODES_NVFP4) {
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float* xr = &x->v[t * d];
            uint8_t* c = reinterpret_cast<uint8_t*>(&out->codes[t * out->width]);
            float top = 0;
            for (uint64_t k = 0; k < d; k++) top = std::max(top, std::fabs(xr[k]));
            const float step = out->step[t] = glf::nvfp4_step(top);
            for (uint64_t k = 0; k < d; k += glf::NVFP4_BLOCK) {
                const uint64_t end = std::min<uint64_t>(d, k + glf::NVFP4_BLOCK);
                float m = 0;
                for (uint64_t i = k; i < end; i++) m = std::max(m, std::fabs(xr[i]));
                const uint8_t s = c[d + k / glf::NVFP4_BLOCK] = glf::nvfp4_block(m, step);
                const float unit = step * glf::e4m3_value(s);
                for (uint64_t i = k; i < end; i++) c[i] = glf::e2m1_code(xr[i] / unit);
            }
        }
        return 0;
    }
    const float lo = -static_cast<float>(1 << (q->bits - 1)), hi = static_cast<float>((1 << (q->bits - 1)) - 1);
    const float norm = 1.0f / std::sqrt(static_cast<float>(BLOCK));
#pragma omp parallel num_threads(dev->threads) if (T > 4)
    {
        std::vector<float> tmp(d);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float* xr = &x->v[t * d];
            for (uint64_t k = 0; k < d; k++) tmp[k] = xr[k] * q->signs[k];
            for (uint64_t b = 0; b < d; b += BLOCK) fwht128(&tmp[b]);
            double ss = 0;
            for (uint64_t k = 0; k < d; k++) {
                tmp[k] *= norm;
                ss += static_cast<double>(tmp[k]) * tmp[k];
            }
            const float rms = std::max(std::sqrt(static_cast<float>(ss / static_cast<double>(d))), 1e-12f);
            const float step = q->alpha * rms;
            out->step[t] = step;
            int8_t* c = &out->codes[t * d];
            // nearbyint under the default rounding mode is round-half-to-even
            for (uint64_t k = 0; k < d; k++)
                c[k] = static_cast<int8_t>(std::min(hi, std::max(lo, std::nearbyint(tmp[k] / step))));
        }
    }
    return 0;
}

int glint_gemm(glint_device* dev, const glint_codes* a, const glint_weight* w, glint_buffer* out) {
    if (!dev || !a || !w || !out) return fail(dev, "glint_gemm: NULL argument");
    if (a->cols != w->cols) return fail(dev, "glint_gemm: activation width does not match the weight");
    if (out->rows != a->rows || out->cols != w->rows) return fail(dev, "glint_gemm: out must be [a.rows, w.rows]");
    const uint64_t O = w->rows;
    float* o = out->v.data();
    const float* step = a->step.data();
    const float* scale = w->scale.data();
    if (float_codes(a->bits) != float_codes(w->bits)) return fail(dev, "glint_gemm: float codes need a float weight, integer codes an integer one");
    GUARD_BEGIN
    if (w->held && a->half.empty() && dev->unit.gemm(w->held, a, scale, O, dev->threads, o)) return 0;
    if (!on_cpu(dev, w)) return fail(dev, "glint_gemm: the weight could not be read back");
    GUARD_END(dev)
    if (float_codes(w->bits)) {
        GUARD_BEGIN
        gemm_float(a, w, dev, [=](uint64_t t, uint64_t r, float sum) {
            o[t * O + r] = static_cast<float>(static_cast<double>(sum) * static_cast<double>(step[t]) * static_cast<double>(scale[r]));
        });
        return 0;
        GUARD_END(dev)
    }
    gemm_blocks(a, w, dev, [=](uint64_t t, uint64_t r, int32_t acc) {
        o[t * O + r] = static_cast<float>(static_cast<double>(acc) * static_cast<double>(step[t]) * static_cast<double>(scale[r]));
    });
    return 0;
}

int glint_gemm_i32(glint_device* dev, const glint_codes* a, const glint_weight* w, int32_t* out) {
    if (!dev || !a || !w || !out) return fail(dev, "glint_gemm_i32: NULL argument");
    if (a->cols != w->cols) return fail(dev, "glint_gemm_i32: activation width does not match the weight");
    if (float_codes(a->bits) || float_codes(w->bits)) return fail(dev, "glint_gemm_i32: float codes have no integer sums");
    const uint64_t O = w->rows;
    GUARD_BEGIN
    if (w->held && dev->unit.gemm_i32(w->held, a, O, dev->threads, out)) return 0;
    if (!on_cpu(dev, w)) return fail(dev, "glint_gemm_i32: the weight could not be read back");
    GUARD_END(dev)
    gemm_blocks(a, w, dev, [=](uint64_t t, uint64_t r, int32_t acc) { out[t * O + r] = acc; });
    return 0;
}

int glint_linear(glint_device* dev, const glint_buffer* x, const glint_tensor* w, glint_buffer* out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    if (w->cols != x->cols) return fail(dev, "glint_linear: weight width mismatch");
    if (out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear: out must be [x.rows, w.rows]");
    const uint64_t T = x->rows, d = x->cols, O = w->rows;
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++)
        for (uint64_t o = 0; o < O; o++) out->v[t * O + o] = dot_f32(&x->v[t * d], &w->v[o * d], d);
    return 0;
}

int glint_swiglu(glint_device* dev, const glint_buffer* ab, glint_buffer* out) {
    if (!dev || !ab || !out) return fail(dev, "glint_swiglu: NULL argument");
    if (ab->cols % 2 || out->cols * 2 != ab->cols || out->rows != ab->rows) return fail(dev, "glint_swiglu: out must be [T, ab.cols / 2]");
    const uint64_t T = ab->rows, n = out->cols;
    if (dev->unit.swiglu(dev->threads, ab->v.data(), T, n, out->v.data())) return 0;
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* a = &ab->v[t * 2 * n];
        const float* b = a + n;
        float* o = &out->v[t * n];
        for (uint64_t k = 0; k < n; k++) o[k] = (a[k] * (1.0f / (1.0f + std::exp(-a[k])))) * b[k];
    }
    return 0;
}

int glint_conv_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    const uint64_t T = bcx->rows, C = out->cols, K = kernel->cols;
    if (bcx->cols != 3 * C || out->rows != T || kernel->rows != C || K < 1) return fail(dev, "glint_conv_gate: shape mismatch");
    GUARD_BEGIN
    std::vector<float> h(T * C);
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* b = &bcx->v[t * 3 * C];
        const float* x = b + 2 * C;
        float* o = &h[t * C];
        for (uint64_t c = 0; c < C; c++) o[c] = b[c] * x[c];
    }
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* gate = &bcx->v[t * 3 * C + C];
        float* o = &out->v[t * C];
        for (uint64_t c = 0; c < C; c++) o[c] = 0.0f;
        for (uint64_t i = 0; i < K; i++) {
            const int64_t src = t - static_cast<int64_t>(K - 1) + static_cast<int64_t>(i);
            if (src < 0) continue;
            const float* hr = &h[src * C];
            for (uint64_t c = 0; c < C; c++) o[c] += kernel->v[c * K + i] * hr[c];
        }
        for (uint64_t c = 0; c < C; c++) o[c] *= gate[c];
    }
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm,
                            const glint_tensor* k_norm, float eps, double rope_theta, uint32_t rope_angles, uint64_t pos0) {
    if (!dev || !qkv || !s || !q_norm || !k_norm) return fail(dev, "glint_attention_prepare: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = D / 2, T = qkv->rows;
    if (D % 2 || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D) return fail(dev, "glint_attention_prepare: norm width mismatch");
    if (rope_angles > half) return fail(dev, "glint_attention_prepare: rope_angles exceeds head_dim / 2");
    GUARD_BEGIN
    std::vector<float> inv(half, 0.0f);
    for (uint64_t i = 0; i < rope_angles; i++)
        inv[i] = 1.0f / std::pow(static_cast<float>(rope_theta), static_cast<float>(2 * i) / static_cast<float>(D));
#pragma omp parallel num_threads(dev->threads) if (T > 8)
    {
        std::vector<float> cs(half), sn(half);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float pos = static_cast<float>(pos0 + static_cast<uint64_t>(t));
            for (uint64_t i = 0; i < half; i++) {
                const float ang = pos * inv[i];
                cs[i] = std::cos(ang);
                sn[i] = std::sin(ang);
            }
            float* row = &qkv->v[t * qkv->cols];
            for (uint64_t h = 0; h < H + Hk; h++) {
                float* v = row + h * D;
                const float* w = (h < H ? q_norm : k_norm)->v.data();
                double ss = 0;
                for (uint64_t k = 0; k < D; k++) ss += static_cast<double>(v[k]) * v[k];
                const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + eps);
                for (uint64_t k = 0; k < D; k++) v[k] = w[k] * (v[k] * r);
                for (uint64_t i = 0; i < half; i++) {
                    const float a = v[i], b = v[i + half];
                    v[i] = a * cs[i] - b * sn[i];
                    v[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_attention(glint_device* dev, const glint_buffer* qkv, const glint_buffer* gate, const glint_attn_shape* s,
                    const glint_mask* mask, uint64_t q0, uint64_t nq, glint_buffer* out) {
    if (!dev || !qkv || !s || !mask || !out) return fail(dev, "glint_attention: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, T = qkv->rows;
    if (!Hk || H % Hk || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention: qkv shape mismatch");
    if (out->rows != T || out->cols != H * D) return fail(dev, "glint_attention: out must be [T, heads * head_dim]");
    if (gate && (gate->rows != T || gate->cols != H)) return fail(dev, "glint_attention: gate must be [T, heads]");
    if (q0 + nq > T) return fail(dev, "glint_attention: query rows out of range");
    if (mask->kind == GLINT_MASK_SET) {
        if (!mask->group) return fail(dev, "glint_attention: set mask needs group ids");
    } else if (mask->kind == GLINT_MASK_WINDOW) {
        if (!mask->window) return fail(dev, "glint_attention: window must be at least 1");
    } else if (mask->kind == GLINT_MASK_BRANCH) {
        if (!mask->group && mask->state_len < T) return fail(dev, "glint_attention: branch mask needs group ids for the rows after the state");
    } else if (mask->kind != GLINT_MASK_NEAR) return fail(dev, "glint_attention: unknown mask kind");
    // a branch mask with no rows after the state is plain causal attention
    glint_mask causal{GLINT_MASK_WINDOW, 0xffffffffu, 0, nullptr};
    if (mask->kind == GLINT_MASK_BRANCH && mask->state_len >= T) mask = &causal;
    // no query sees a key after itself under these two
    const bool causal_span = mask->kind == GLINT_MASK_BRANCH;
    GUARD_BEGIN
    if (dev->unit.attention(dev->threads, qkv->v.data(), T, D, H, Hk, gate ? gate->v.data() : nullptr, mask, q0, nq, out->v.data())) return 0;
    const uint64_t QB = 32; // queries per block: each key and value row is read once per block
    const uint64_t rep = H / Hk, cols = qkv->cols;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int64_t nblocks = static_cast<int64_t>((nq + QB - 1) / QB);
    // The keys and values this call can touch, one contiguous [rows, D] run
    // per key/value head: the walk over keys is then a plain forward read.
    uint64_t k0 = 0, k1 = T;
    if (mask->kind == GLINT_MASK_WINDOW) {
        k0 = q0 + 1 > mask->window ? q0 + 1 - mask->window : 0;
        k1 = q0 + nq;
    } else if (causal_span) k1 = q0 + nq;
    else if (mask->kind == GLINT_MASK_NEAR && nq) {
        k0 = near_range(mask, T, q0).first;
        k1 = near_range(mask, T, q0 + nq - 1).second;
    }
    const uint64_t kn = k1 - k0;
    std::vector<float> keys(Hk * kn * D), vals(Hk * kn * D);
#pragma omp parallel for collapse(2) num_threads(dev->threads) if (kn > 64)
    for (int64_t g = 0; g < static_cast<int64_t>(Hk); g++)
        for (int64_t j = 0; j < static_cast<int64_t>(kn); j++) {
            const float* row = &qkv->v[(k0 + j) * cols];
            std::memcpy(&keys[(g * kn + j) * D], row + (H + g) * D, D * sizeof(float));
            std::memcpy(&vals[(g * kn + j) * D], row + (H + Hk + g) * D, D * sizeof(float));
        }
#pragma omp parallel num_threads(dev->threads)
    {
        std::vector<float> sc; // [block queries, key span]
        std::vector<float> acc(QB * D), qs(QB * D);
#pragma omp for collapse(2) schedule(dynamic, 1)
        for (int64_t blk = 0; blk < nblocks; blk++)
            for (int64_t hh = 0; hh < static_cast<int64_t>(H); hh++) {
                const uint64_t h = static_cast<uint64_t>(hh);
                const uint64_t i0 = q0 + blk * QB, i1 = std::min(q0 + nq, i0 + QB), nb = i1 - i0;
                // keys any query of the block may see
                uint64_t j0 = 0, j1 = T;
                if (mask->kind == GLINT_MASK_WINDOW) {
                    j0 = i0 + 1 > mask->window ? i0 + 1 - mask->window : 0;
                    j1 = i1;
                } else if (causal_span) j1 = i1;
                else if (mask->kind == GLINT_MASK_NEAR) { // both ends of the range a row sees grow with the row
                    j0 = near_range(mask, T, i0).first;
                    j1 = near_range(mask, T, i1 - 1).second;
                }
                const uint64_t span = j1 - j0;
                if (sc.size() < QB * span) sc.resize(QB * span);
                const float* kh = &keys[((h / rep) * kn + (j0 - k0)) * D];
                const float* vh = &vals[((h / rep) * kn + (j0 - k0)) * D];
                for (uint64_t q = 0; q < nb; q++) std::memcpy(&qs[q * D], &qkv->v[(i0 + q) * cols + h * D], D * sizeof(float));
                for (uint64_t j = 0; j < span; j++) {
                    const float* k = kh + j * D;
                    for (uint64_t q = 0; q < nb; q++) sc[q * span + j] = dot_f32(&qs[q * D], k, D) * scale;
                }
                for (uint64_t q = 0; q < nb; q++) {
                    float* row = &sc[q * span];
                    const uint64_t i = i0 + q;
                    float m = -INFINITY;
                    for (uint64_t j = j0; j < j1; j++) {
                        if (!mask_allows(mask, i, j)) row[j - j0] = -INFINITY;
                        else m = std::max(m, row[j - j0]);
                    }
                    float sum = 0;
                    for (uint64_t j = 0; j < span; j++) {
                        row[j] = row[j] == -INFINITY ? 0.0f : std::exp(row[j] - m);
                        sum += row[j];
                    }
                    const float inv = sum > 0 ? 1.0f / sum : 0.0f;
                    for (uint64_t j = 0; j < span; j++) row[j] *= inv;
                }
                std::fill(acc.begin(), acc.begin() + nb * D, 0.0f);
                for (uint64_t j = 0; j < span; j++) {
                    const float* v = vh + j * D;
                    for (uint64_t q = 0; q < nb; q++) {
                        const float p = sc[q * span + j];
                        if (p == 0.0f) continue;
                        float* a = &acc[q * D];
                        for (uint64_t k = 0; k < D; k++) a[k] += p * v[k];
                    }
                }
                for (uint64_t q = 0; q < nb; q++) {
                    const uint64_t i = i0 + q;
                    const float g = gate ? 1.0f / (1.0f + std::exp(-gate->v[i * H + h])) : 1.0f;
                    float* o = &out->v[i * H * D + h * D];
                    for (uint64_t k = 0; k < D; k++) o[k] = acc[q * D + k] * g;
                }
            }
    }
    return 0;
    GUARD_END(dev)
}

int glint_gather(glint_device* dev, const glint_buffer* x, const int32_t* rows, uint64_t n, glint_buffer* out) {
    if (!dev || !x || !rows || !out) return fail(dev, "glint_gather: NULL argument");
    if (out->rows != n || out->cols != x->cols) return fail(dev, "glint_gather: out must be [n, x.cols]");
    for (uint64_t r = 0; r < n; r++) {
        if (rows[r] < 0 || static_cast<uint64_t>(rows[r]) >= x->rows) return fail(dev, "glint_gather: row out of range");
        std::memcpy(&out->v[r * x->cols], &x->v[static_cast<uint64_t>(rows[r]) * x->cols], x->cols * 4);
    }
    return 0;
}

int glint_head(glint_device* dev, const glint_buffer* x, const glint_tensor* table, const int32_t* token_ids,
               uint64_t n_tokens, float* out) {
    if (!dev || !x || !table || !token_ids || !out) return fail(dev, "glint_head: NULL argument");
    if (x->cols != table->cols) return fail(dev, "glint_head: width mismatch");
    const uint64_t d = x->cols;
    for (uint64_t j = 0; j < n_tokens; j++)
        if (token_ids[j] < 0 || static_cast<uint64_t>(token_ids[j]) >= table->rows) return fail(dev, "glint_head: token id out of range");
    for (uint64_t r = 0; r < x->rows; r++)
        for (uint64_t j = 0; j < n_tokens; j++) {
            const float* e = &table->v[static_cast<uint64_t>(token_ids[j]) * d];
            double s = 0;
            for (uint64_t k = 0; k < d; k++) s += static_cast<double>(x->v[r * d + k]) * e[k];
            out[r * n_tokens + j] = static_cast<float>(s);
        }
    return 0;
}

/* ------------------------------------------- feature level 2: stage operations */

int glint_get_features(glint_device* dev, glint_features* f) {
    if (!dev || !f) return fail(dev, "glint_get_features: NULL argument");
    if (f->struct_size < 2 * sizeof(uint32_t)) return fail(dev, "glint_get_features: struct_size too small");
    const uint64_t audio_ops = GLINT_OP_CONV2D_DEPTHWISE | GLINT_OP_SILU |
               GLINT_OP_GELU_TANH | GLINT_OP_ATTENTION_AXES;
    const uint64_t encoder_ops = GLINT_OP_ACTIVATE | GLINT_OP_MASK_NEAR | GLINT_OP_ROPE_NO_NORM;
    const uint64_t encoder_blocks = (1ull << GLINT_BLOCK_ENCODER_ATTENTION) | (1ull << GLINT_BLOCK_ENCODER_FFN);
    glint_features mine{};
    mine.struct_size = std::min<uint32_t>(f->struct_size, sizeof(glint_features));
    mine.feature_level = GLINT_ABI_FEATURE_LEVEL_ENCODER;
    mine.ops = GLINT_OP_ADD | GLINT_OP_LINEAR_BIAS | GLINT_OP_ATTENTION_ROPE | GLINT_OP_GATE | GLINT_OP_GDN |
               GLINT_OP_POINTER_HEAD | GLINT_OP_MASK_BRANCH | GLINT_OP_GDN_BRANCH | GLINT_OP_SCATTER | GLINT_OP_LAYERNORM |
               GLINT_OP_GELU | GLINT_OP_MERGE_ROWS | GLINT_OP_CONV2D_GATE | GLINT_OP_ATTENTION_AXIAL | GLINT_OP_CONV_BRANCH | GLINT_OP_ATTENTION_TABLE |
               encoder_ops | audio_ops;
    mine.block_kinds = (1ull << GLINT_BLOCK_CONV) | (1ull << GLINT_BLOCK_ATTENTION) | (1ull << GLINT_BLOCK_FFN) |
                       (1ull << GLINT_BLOCK_GDN) | (1ull << GLINT_BLOCK_GATED_ATTENTION) | (1ull << GLINT_BLOCK_CONV_BRANCH) |
                       (1ull << GLINT_BLOCK_PLAIN_ATTENTION) | encoder_blocks;
    mine.flags = GLINT_FEATURE_PRENORM | GLINT_FEATURE_BRANCH | GLINT_FEATURE_GRAPH_POINTER | GLINT_FEATURE_GRAPH_FEATURES |
                 GLINT_FEATURE_BUFFER_F32 | GLINT_FEATURE_FULL_ATTENTION | GLINT_FEATURE_GRAPH_POINTER_LAYERNORM | GLINT_FEATURE_GRAPH_TAPS |
                 GLINT_FEATURE_UNGATED | GLINT_FEATURE_GRAPH_SCORER | GLINT_FEATURE_CAUSAL_F32 | GLINT_FEATURE_FLOAT_CODES;
    if (dev->report == 3 || dev->report == 4) { // nothing of the encoder section or the audio encoders'
        mine.feature_level = GLINT_ABI_FEATURE_LEVEL_3;
        mine.ops &= ~(encoder_ops | audio_ops);
        mine.block_kinds &= ~encoder_blocks;
        mine.flags &= ~static_cast<uint64_t>(GLINT_FEATURE_GRAPH_SCORER | GLINT_FEATURE_CAUSAL_F32 | GLINT_FEATURE_FLOAT_CODES);
    }
    if (dev->report == 3) { // "report=level2"
        mine.feature_level = GLINT_ABI_FEATURE_LEVEL_2;
        mine.ops &= (1ull << 8) - 1;
        mine.block_kinds &= ~((1ull << GLINT_BLOCK_CONV_BRANCH) | (1ull << GLINT_BLOCK_PLAIN_ATTENTION));
        mine.flags &= ~static_cast<uint64_t>(GLINT_FEATURE_GRAPH_FEATURES | GLINT_FEATURE_BUFFER_F32 | GLINT_FEATURE_GRAPH_POINTER_LAYERNORM | GLINT_FEATURE_GRAPH_TAPS |
                                             GLINT_FEATURE_UNGATED);
    } else if (dev->report == 1) { // "report=chains"
        mine.ops &= ~static_cast<uint64_t>(GLINT_OP_MASK_BRANCH | GLINT_OP_GDN_BRANCH | GLINT_OP_CONV_BRANCH);
        mine.block_kinds &= ~(1ull << GLINT_BLOCK_CONV_BRANCH);
        mine.flags &= ~static_cast<uint64_t>(GLINT_FEATURE_BRANCH);
    } else if (dev->report == 2) { // "report=level1"
        mine.feature_level = 1;
        mine.ops = 0;
        mine.block_kinds = (1ull << GLINT_BLOCK_CONV) | (1ull << GLINT_BLOCK_ATTENTION) | (1ull << GLINT_BLOCK_FFN);
        mine.flags = 0;
    }
    std::memcpy(f, &mine, mine.struct_size);
    return 0;
}

int glint_add(glint_device* dev, const glint_buffer* a, const glint_buffer* b, glint_buffer* out) {
    if (!dev || !a || !b || !out) return fail(dev, "glint_add: NULL argument");
    if (a->rows != b->rows || a->cols != b->cols || out->rows != a->rows || out->cols != a->cols) return fail(dev, "glint_add: shape mismatch");
    const int64_t n = static_cast<int64_t>(a->v.size());
    const float* x = a->v.data();
    const float* y = b->v.data();
    float* o = out->v.data();
#pragma omp parallel for num_threads(dev->threads) if (n > (1 << 16))
    for (int64_t i = 0; i < n; i++) o[i] = x[i] + y[i];
    return 0;
}

int glint_linear_bias(glint_device* dev, const glint_buffer* x, const glint_tensor* w, const glint_tensor* bias, glint_buffer* out) {
    if (!dev || !x || !w || !bias || !out) return fail(dev, "glint_linear_bias: NULL argument");
    if (w->cols != x->cols) return fail(dev, "glint_linear_bias: weight width mismatch");
    if (bias->rows * bias->cols != w->rows) return fail(dev, "glint_linear_bias: bias must be [1, w.rows]");
    if (out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear_bias: out must be [x.rows, w.rows]");
    const uint64_t T = x->rows, d = x->cols, O = w->rows;
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++)
        for (uint64_t o = 0; o < O; o++) out->v[t * O + o] = dot_f32(&x->v[t * d], &w->v[o * d], d) + bias->v[o];
    return 0;
}

int glint_attention_prepare_rope(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm,
                                 const glint_tensor* k_norm, float eps, double rope_theta, uint32_t rope_dim, const int32_t* positions) {
    if (!dev || !qkv || !s) return fail(dev, "glint_attention_prepare_rope: NULL argument");
    if (!q_norm != !k_norm) return fail(dev, "glint_attention_prepare_rope: q_norm and k_norm are both given or both NULL");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = rope_dim / 2, T = qkv->rows;
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_rope: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm && (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D)) return fail(dev, "glint_attention_prepare_rope: norm width mismatch");
    if (rope_dim % 2 || rope_dim > D) return fail(dev, "glint_attention_prepare_rope: rope_dim must be even and at most head_dim");
    GUARD_BEGIN
    std::vector<float> inv(half);
    for (uint64_t i = 0; i < half; i++)
        inv[i] = 1.0f / std::pow(static_cast<float>(rope_theta), static_cast<float>(2 * i) / static_cast<float>(rope_dim));
#pragma omp parallel num_threads(dev->threads) if (T > 8)
    {
        std::vector<float> cs(half), sn(half);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float pos = static_cast<float>(positions ? positions[t] : static_cast<int32_t>(t));
            for (uint64_t i = 0; i < half; i++) {
                const float ang = pos * inv[i];
                cs[i] = std::cos(ang);
                sn[i] = std::sin(ang);
            }
            float* row = &qkv->v[t * qkv->cols];
            for (uint64_t h = 0; h < H + Hk; h++) {
                float* v = row + h * D;
                if (q_norm) {
                    const float* w = (h < H ? q_norm : k_norm)->v.data();
                    double ss = 0;
                    for (uint64_t k = 0; k < D; k++) ss += static_cast<double>(v[k]) * v[k];
                    const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + eps);
                    for (uint64_t k = 0; k < D; k++) v[k] = w[k] * (v[k] * r);
                }
                for (uint64_t i = 0; i < half; i++) {
                    const float a = v[i], b = v[i + half];
                    v[i] = a * cs[i] - b * sn[i];
                    v[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare_table(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_rope_table* rope,
                                  const int32_t* positions) {
    if (!dev || !qkv || !s || !rope || !rope->inv_freq) return fail(dev, "glint_attention_prepare_table: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = D / 2, T = qkv->rows;
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_table: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (D % 2 || rope->pairs != half) return fail(dev, "glint_attention_prepare_table: the table must hold head_dim / 2 frequencies");
    if (positions)
        for (uint64_t t = 0; t < T; t++)
            if (positions[t] < 0) return fail(dev, "glint_attention_prepare_table: a position is negative");
    GUARD_BEGIN
    const float span = static_cast<float>(rope->scale_span), beta = static_cast<float>(rope->scale_beta);
#pragma omp parallel num_threads(dev->threads) if (T > 8)
    {
        std::vector<float> cs(half), sn(half);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float pos = static_cast<float>(positions ? positions[t] : static_cast<int32_t>(t));
            for (uint64_t i = 0; i < half; i++) {
                const float ang = pos * rope->inv_freq[i];
                cs[i] = std::cos(ang);
                sn[i] = std::sin(ang);
            }
            const float scale = rope->scale_span ? 1.0f + beta * std::log(1.0f + std::floor(pos / span)) : 1.0f;
            float* row = &qkv->v[t * qkv->cols];
            for (uint64_t h = 0; h < H + Hk; h++) {
                float* v = row + h * D;
                const float f = h < H ? scale : 1.0f;
                for (uint64_t i = 0; i < half; i++) {
                    const float a = v[i], b = v[i + half];
                    v[i] = (a * cs[i] - b * sn[i]) * f;
                    v[i + half] = (b * cs[i] + a * sn[i]) * f;
                }
            }
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_gate(glint_device* dev, const glint_buffer* x, const glint_buffer* gate, glint_buffer* out) {
    if (!dev || !x || !gate || !out) return fail(dev, "glint_gate: NULL argument");
    if (gate->rows != x->rows || gate->cols != x->cols || out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gate: shape mismatch");
    const int64_t n = static_cast<int64_t>(x->v.size());
    const float* a = x->v.data();
    const float* g = gate->v.data();
    float* o = out->v.data();
#pragma omp parallel for num_threads(dev->threads) if (n > (1 << 14))
    for (int64_t i = 0; i < n; i++) o[i] = a[i] * (1.0f / (1.0f + std::exp(-g[i])));
    return 0;
}

namespace {
inline float silu(float v) { return v * (1.0f / (1.0f + std::exp(-v))); }

// The row before each row along its own chain (-1: none), for a branched
// sequence; a NULL context, or one with no rows after the state, is one chain.
std::vector<int64_t> predecessors(const glint_run_context* ctx, uint64_t T) {
    std::vector<int64_t> pred(T);
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
    for (uint64_t t = 0; t < T; t++) {
        const bool first = t >= state && (t == state || ctx->group[t] != ctx->group[t - 1]);
        pred[t] = first ? static_cast<int64_t>(state) - 1 : static_cast<int64_t>(t) - 1;
    }
    return pred;
}

// pos(t) of a branched sequence.
std::vector<int32_t> branch_positions(const glint_run_context* ctx, uint64_t T) {
    std::vector<int32_t> pos(T);
    const std::vector<int64_t> pred = predecessors(ctx, T);
    for (uint64_t t = 0; t < T; t++) pos[t] = pred[t] < 0 ? static_cast<int32_t>(ctx ? ctx->pos0 : 0) : pos[pred[t]] + 1;
    return pos;
}
} // namespace

// glint_conv_gate along each row's own chain. The taps are summed oldest
// first, as glint_conv_gate sums them, so a chain gives the same bits.
int glint_conv_gate_branch(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, const glint_run_context* ctx,
                           glint_buffer* out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate_branch: NULL argument");
    const uint64_t T = bcx->rows, C = out->cols, K = kernel->cols;
    if (bcx->cols != 3 * C || out->rows != T || kernel->rows != C || K < 1) return fail(dev, "glint_conv_gate_branch: shape mismatch");
    if (out == bcx) return fail(dev, "glint_conv_gate_branch: out must not alias bcx");
    if (ctx && ctx->state_len < T && !ctx->group) return fail(dev, "glint_conv_gate_branch: a branched sequence needs group ids for the rows after the state");
    GUARD_BEGIN
    const std::vector<int64_t> pred = predecessors(ctx, T);
    std::vector<float> h(T * C);
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* b = &bcx->v[t * 3 * C];
        const float* x = b + 2 * C;
        for (uint64_t c = 0; c < C; c++) h[t * C + c] = b[c] * x[c];
    }
#pragma omp parallel num_threads(dev->threads) if (T > 8)
    {
        std::vector<int64_t> src(K);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            int64_t p = t;
            for (uint64_t n = 0; n < K; n++) {
                src[K - 1 - n] = p;
                if (p >= 0) p = pred[p];
            }
            const float* gate = &bcx->v[t * 3 * C + C];
            float* o = &out->v[t * C];
            for (uint64_t c = 0; c < C; c++) o[c] = 0.0f;
            for (uint64_t i = 0; i < K; i++) {
                if (src[i] < 0) continue;
                const float* hr = &h[src[i] * C];
                for (uint64_t c = 0; c < C; c++) o[c] += kernel->v[c * K + i] * hr[c];
            }
            for (uint64_t c = 0; c < C; c++) o[c] *= gate[c];
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_gdn(glint_device* dev, const glint_buffer* qkv, const glint_buffer* z, const glint_buffer* ab, const glint_gdn_shape* s,
              const glint_tensor* kernel, const glint_tensor* a_log, const glint_tensor* dt_bias, const glint_tensor* norm, float eps,
              const glint_run_context* ctx, glint_buffer* out) {
    if (!dev || !qkv || !z || !ab || !s || !kernel || !a_log || !dt_bias || !norm || !out) return fail(dev, "glint_gdn: NULL argument");
    const uint64_t Hk = s->key_heads, Hv = s->value_heads, Dk = s->key_dim, Dv = s->value_dim, T = qkv->rows;
    if (!Hk || !Hv || Hv % Hk || !Dk || !Dv) return fail(dev, "glint_gdn: value_heads must be a multiple of key_heads");
    const uint64_t C = 2 * Hk * Dk + Hv * Dv, K = kernel->cols, rep = Hv / Hk;
    if (qkv->cols != C || kernel->rows != C || K < 1) return fail(dev, "glint_gdn: qkv and kernel must have 2 Hk Dk + Hv Dv channels");
    if (z->rows != T || z->cols != Hv * Dv || ab->rows != T || ab->cols != 2 * Hv) return fail(dev, "glint_gdn: z must be [T, Hv Dv] and ab [T, 2 Hv]");
    if (a_log->rows * a_log->cols != Hv || dt_bias->rows * dt_bias->cols != Hv || norm->rows * norm->cols != Dv)
        return fail(dev, "glint_gdn: a_log and dt_bias must hold Hv values, norm Dv");
    if (out->rows != T || out->cols != Hv * Dv) return fail(dev, "glint_gdn: out must be [T, Hv Dv]");
    if (out == qkv || out == z || out == ab) return fail(dev, "glint_gdn: out must not alias an input");
    if (ctx && ctx->state_len < T && !ctx->group) return fail(dev, "glint_gdn: a branched sequence needs group ids for the rows after the state");
    GUARD_BEGIN
    const std::vector<int64_t> pred = predecessors(ctx, T);
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
    // 1 and 2: convolution along the chain, SiLU, then unit-length queries and keys
    std::vector<float> c(T * C);
    const float qscale = 1.0f / std::sqrt(static_cast<float>(Dk));
#pragma omp parallel for num_threads(dev->threads) if (T > 4)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        float* o = &c[t * C];
        std::fill(o, o + C, 0.0f);
        int64_t src = t;
        for (uint64_t n = 0; n < K && src >= 0; n++, src = pred[src]) {
            const float* x = &qkv->v[src * C];
            const uint64_t i = K - 1 - n;
            for (uint64_t ch = 0; ch < C; ch++) o[ch] += kernel->v[ch * K + i] * x[ch];
        }
        for (uint64_t ch = 0; ch < C; ch++) o[ch] = silu(o[ch]);
        for (uint64_t g = 0; g < 2 * Hk; g++) {
            float* v = o + g * Dk;
            float ss = 0;
            for (uint64_t k = 0; k < Dk; k++) ss += v[k] * v[k];
            const float r = (1.0f / std::sqrt(ss + 1e-6f)) * (g < Hk ? qscale : 1.0f);
            for (uint64_t k = 0; k < Dk; k++) v[k] *= r;
        }
    }
    // 3: the recurrence, one value head per thread; a branch starts from the state's S
#pragma omp parallel num_threads(dev->threads)
    {
        std::vector<float> S(Dk * Dv), S_state(Dk * Dv), u(Dv);
#pragma omp for schedule(dynamic, 1)
        for (int64_t hh = 0; hh < static_cast<int64_t>(Hv); hh++) {
            const uint64_t h = static_cast<uint64_t>(hh), g = h / rep;
            const float rate = std::exp(a_log->v[h]), bias = dt_bias->v[h];
            std::fill(S.begin(), S.end(), 0.0f);
            if (state == 0) S_state = S;
            for (uint64_t t = 0; t < T; t++) {
                if (t >= state && pred[t] == static_cast<int64_t>(state) - 1) S = S_state;
                const float* row = &c[t * C];
                const float* q = row + g * Dk;
                const float* k = row + (Hk + g) * Dk;
                const float* v = row + 2 * Hk * Dk + h * Dv;
                const float a = ab->v[t * 2 * Hv + h] + bias;
                const float softplus = a > 20.0f ? a : std::log1p(std::exp(a));
                const float decay = std::exp(-rate * softplus);
                const float beta = 1.0f / (1.0f + std::exp(-ab->v[t * 2 * Hv + Hv + h]));
                for (uint64_t j = 0; j < Dv; j++) u[j] = v[j];
                for (uint64_t i = 0; i < Dk; i++) {
                    float* Si = &S[i * Dv];
                    const float ki = k[i];
                    for (uint64_t j = 0; j < Dv; j++) {
                        Si[j] *= decay;
                        u[j] -= Si[j] * ki;
                    }
                }
                for (uint64_t j = 0; j < Dv; j++) u[j] *= beta;
                float* o = &out->v[t * Hv * Dv + h * Dv];
                std::fill(o, o + Dv, 0.0f);
                for (uint64_t i = 0; i < Dk; i++) {
                    float* Si = &S[i * Dv];
                    const float ki = k[i], qi = q[i];
                    for (uint64_t j = 0; j < Dv; j++) {
                        Si[j] += ki * u[j];
                        o[j] += Si[j] * qi;
                    }
                }
                if (t + 1 == state) S_state = S;
            }
        }
    }
    // 4: gated RMS norm per head
#pragma omp parallel for num_threads(dev->threads) if (T > 4)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++)
        for (uint64_t h = 0; h < Hv; h++) {
            float* o = &out->v[t * Hv * Dv + h * Dv];
            const float* zz = &z->v[t * Hv * Dv + h * Dv];
            double ss = 0;
            for (uint64_t j = 0; j < Dv; j++) ss += static_cast<double>(o[j]) * o[j];
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(Dv)) + eps);
            for (uint64_t j = 0; j < Dv; j++) o[j] = norm->v[j] * (o[j] * r) * silu(zz[j]);
        }
    return 0;
    GUARD_END(dev)
}

int glint_pointer_head(glint_device* dev, const glint_buffer* x, const glint_pointer* head, const uint32_t* counts, uint64_t n_questions,
                       float* out) {
    if (!dev || !x || !head || !counts || !out) return fail(dev, "glint_pointer_head: NULL argument");
    if (!head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, "glint_pointer_head: NULL tensor in the head");
    const uint64_t d = x->cols, p = head->wq->rows;
    if (head->wq->cols != d || head->wk->cols != d || head->wk->rows != p || head->bq->rows * head->bq->cols != p || head->bk->rows * head->bk->cols != p)
        return fail(dev, "glint_pointer_head: wq and wk must be [p, x.cols], bq and bk [1, p]");
    uint64_t n = 0;
    for (uint64_t i = 0; i < n_questions; i++) {
        if (counts[i] < 1) return fail(dev, "glint_pointer_head: a question has at least its decide row");
        n += counts[i];
    }
    if (n != x->rows) return fail(dev, "glint_pointer_head: x must hold sum(counts) rows");
    GUARD_BEGIN
    std::vector<float> q(p), k(p);
    uint64_t row = 0, at = 0;
    for (uint64_t i = 0; i < n_questions; i++) {
        for (uint64_t o = 0; o < p; o++) q[o] = dot_f32(&x->v[row * d], &head->wq->v[o * d], d) + head->bq->v[o];
        for (uint64_t j = 1; j < counts[i]; j++) {
            for (uint64_t o = 0; o < p; o++) k[o] = dot_f32(&x->v[(row + j) * d], &head->wk->v[o * d], d) + head->bk->v[o];
            double sum = 0;
            for (uint64_t o = 0; o < p; o++) sum += static_cast<double>(k[o]) * q[o];
            out[at++] = static_cast<float>(sum * static_cast<double>(head->scale));
        }
        row += counts[i];
    }
    return 0;
    GUARD_END(dev)
}

/* ------------------------------------------------------- blocks and graph */
// Levels 2 and 3 here are the stage operations run in the documented order:
// the reference for what a fused backend must reproduce, not a fast path.

namespace {
struct Scratch {
    glint_device* dev;
    std::vector<glint_buffer*> bufs;
    std::vector<glint_codes*> codes;
    ~Scratch() {
        for (auto* b : bufs) delete b;
        for (auto* c : codes) delete c;
    }
    glint_buffer* buf(uint64_t rows, uint64_t cols) {
        glint_buffer* b = nullptr;
        if (glint_buffer_alloc(dev, rows, cols, &b)) throw std::runtime_error(dev->err);
        bufs.push_back(b);
        return b;
    }
    glint_codes* quantize(const glint_buffer* x, const glint_quant* q) {
        glint_codes* c = nullptr;
        if (glint_codes_alloc(dev, x->rows, q->cols, q->bits, &c)) throw std::runtime_error(dev->err);
        codes.push_back(c);
        if (glint_quantize(dev, x, q, c)) throw std::runtime_error(dev->err);
        return c;
    }
};
// One chain with one group id for every row: the only context a block with full attention takes.
bool one_chain(const glint_run_context* ctx, uint64_t T) {
    if (ctx->state_len != T || !ctx->group) return false;
    for (uint64_t t = 1; t < T; t++)
        if (ctx->group[t] != ctx->group[0]) return false;
    return true;
}
void must(glint_device* dev, int rc) {
    if (rc) throw std::runtime_error(dev->err);
}
} // namespace

#include "../glint_encoder.h"

struct glint_block {
    uint32_t kind;
    glint_conv_block conv;
    glint_attention_block attn;
    glint_ffn_block ffn;
    glint_gdn_block gdn;
    glint_gated_attention_block gattn;
    glint_plain_attention_block pattn;
    std::vector<float> inv_freq; // what pattn.rope points at
    glenc::Block enc;
};
struct glint_graph {
    std::vector<const glint_block*> blocks;
    const glint_tensor* embed;
    const glint_tensor* final_norm;
    float eps;
    bool pointer = false;
    glint_pointer head{};
    const glint_tensor* ln_weight = nullptr; // a layer norm in front of the pointer head, when the model has one
    const glint_tensor* ln_bias = nullptr;
    float ln_eps = 0;
    bool scorer = false;
    glenc::Scorer score;
};

int glint_block_create(glint_device* dev, uint32_t kind, const void* desc, glint_block** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    GUARD_BEGIN
    if (glenc::is_block(kind)) {
        std::unique_ptr<glint_block> e(new glint_block());
        e->kind = kind;
        glenc::block_init(dev, kind, desc, &e->enc);
        *out = e.release();
        return 0;
    }
    auto* b = new glint_block();
    b->kind = kind;
    bool ok = true;
    if (kind == GLINT_BLOCK_CONV || kind == GLINT_BLOCK_CONV_BRANCH) {
        b->conv = *static_cast<const glint_conv_block*>(desc);
        const auto& c = b->conv;
        ok = c.norm_in && c.q_in && c.w_in && c.kernel && c.q_out && c.w_out;
    } else if (kind == GLINT_BLOCK_GDN) {
        b->gdn = *static_cast<const glint_gdn_block*>(desc);
        const auto& c = b->gdn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.w_z && c.ab && c.kernel && c.a_log && c.dt_bias && c.norm && c.q_out && c.w_out;
    } else if (kind == GLINT_BLOCK_GATED_ATTENTION) {
        b->gattn = *static_cast<const glint_gated_attention_block*>(desc);
        const auto& c = b->gattn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.q_norm && c.k_norm && c.q_out && c.w_o &&
             (c.mask_kind == GLINT_MASK_SET || c.mask_kind == GLINT_MASK_BRANCH || c.mask_kind == GLINT_MASK_WINDOW);
    } else if (kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        b->pattn = *static_cast<const glint_plain_attention_block*>(desc);
        auto& c = b->pattn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.q_out && c.w_o && c.rope.inv_freq;
        if (ok && (c.mask_kind != GLINT_MASK_SET || c.shape.head_dim % 2 || c.rope.pairs != c.shape.head_dim / 2)) {
            delete b;
            return fail(dev, "glint_block_create: a plain attention block takes GLINT_MASK_SET and head_dim / 2 rotary frequencies");
        }
        if (ok) {
            b->inv_freq.assign(c.rope.inv_freq, c.rope.inv_freq + c.rope.pairs);
            c.rope.inv_freq = b->inv_freq.data();
        }
    } else if (kind == GLINT_BLOCK_ATTENTION) {
        b->attn = *static_cast<const glint_attention_block*>(desc);
        const auto& c = b->attn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.gate && c.q_norm && c.k_norm && c.q_out && c.w_o &&
             (c.mask_kind == GLINT_MASK_SET || c.mask_kind == GLINT_MASK_WINDOW);
    } else if (kind == GLINT_BLOCK_FFN) {
        b->ffn = *static_cast<const glint_ffn_block*>(desc);
        const auto& c = b->ffn;
        ok = c.norm_in && c.q_in && c.w_ab && c.q_mid && c.w_out;
    } else ok = false;
    if (!ok) {
        delete b;
        return fail(dev, "glint_block_create: unknown kind or a NULL handle in the description");
    }
    *out = b;
    return 0;
    GUARD_END(dev)
}
void glint_block_free(glint_device* dev, glint_block* b) {
    if (b) glenc::block_free(dev, &b->enc);
    delete b;
}

int glint_block_run(glint_device* dev, const glint_block* block, const glint_run_context* ctx, glint_buffer* h) {
    if (!dev || !block || !ctx || !h) return fail(dev, "glint_block_run: NULL argument");
    GUARD_BEGIN
    if (glenc::is_block(block->kind)) {
        glenc::block_run(dev, block->kind, block->enc, ctx, h);
        return 0;
    }
    Scratch s{dev, {}, {}};
    const uint64_t T = h->rows, d = h->cols;
    glint_buffer* n = s.buf(T, d);
    // the block's end: h + rmsnorm(F, norm_out), or h + F for a pre-norm block
    auto residual = [&](const glint_tensor* norm_out, float eps) {
        if (norm_out) must(dev, glint_rmsnorm(dev, n, norm_out, eps, h, h));
        else must(dev, glint_add(dev, h, n, h));
    };
    if (block->kind == GLINT_BLOCK_GDN) {
        const auto& c = block->gdn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_codes* codes = s.quantize(n, c.q_in);
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
        glint_buffer* z = s.buf(T, c.w_z->rows);
        must(dev, glint_gemm(dev, codes, c.w_z, z));
        glint_buffer* ab = s.buf(T, c.ab->rows);
        must(dev, glint_linear(dev, n, c.ab, ab));
        glint_buffer* y = s.buf(T, c.w_z->rows);
        must(dev, glint_gdn(dev, qkv, z, ab, &c.shape, c.kernel, c.a_log, c.dt_bias, c.norm, c.eps, ctx, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_out, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_GATED_ATTENTION) {
        const auto& c = block->gattn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_codes* codes = s.quantize(n, c.q_in);
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
        glint_buffer* gate = nullptr; // no w_gate: no output gate
        if (c.w_gate) {
            gate = s.buf(T, c.w_gate->rows);
            must(dev, glint_gemm(dev, codes, c.w_gate, gate));
        }
        const bool branch = c.mask_kind == GLINT_MASK_BRANCH;
        const bool full = c.mask_kind == GLINT_MASK_SET;
        if (full) { // full attention: one complete sequence; anything else is refused, never read as this case
            bool one = ctx->group && ctx->state_len == T;
            for (uint64_t i = 1; one && i < T; ++i) one = ctx->group[i] == ctx->group[0];
            if (!one) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        }
        glint_run_context chain{ctx->pos0, T, nullptr};
        const std::vector<int32_t> pos = branch_positions(branch ? ctx : &chain, T);
        must(dev, glint_attention_prepare_rope(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_dim, pos.data()));
        glint_mask mask{c.mask_kind, c.window, full ? 0 : (branch ? ctx->state_len : 0), (full || branch) ? ctx->group : nullptr};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
        if (gate) must(dev, glint_gate(dev, y, gate, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        const auto& c = block->pattn;
        if (!one_chain(ctx, T)) return fail(dev, "glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_qkv, qkv));
        std::vector<int32_t> pos(T);
        for (uint64_t t = 0; t < T; t++) pos[t] = static_cast<int32_t>(ctx->pos0 + t);
        must(dev, glint_attention_prepare_table(dev, qkv, &c.shape, &c.rope, pos.data()));
        glint_mask mask{GLINT_MASK_SET, 0, T, ctx->group};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_CONV || block->kind == GLINT_BLOCK_CONV_BRANCH) {
        const auto& c = block->conv;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* bcx = s.buf(T, c.w_in->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_in, bcx));
        glint_buffer* y = s.buf(T, c.kernel->rows);
        if (block->kind == GLINT_BLOCK_CONV) must(dev, glint_conv_gate(dev, bcx, c.kernel, y));
        else must(dev, glint_conv_gate_branch(dev, bcx, c.kernel, ctx, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_out, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_ATTENTION) {
        const auto& c = block->attn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_qkv, qkv));
        glint_buffer* gate = s.buf(T, c.gate->rows);
        must(dev, glint_linear(dev, n, c.gate, gate));
        must(dev, glint_attention_prepare(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_angles, ctx->pos0));
        glint_mask mask{c.mask_kind, c.window, ctx->state_len, ctx->group};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, gate, &c.shape, &mask, 0, T, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        residual(c.norm_out, c.eps);
    } else {
        const auto& c = block->ffn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* ab = s.buf(T, c.w_ab->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_ab, ab));
        glint_buffer* mid = s.buf(T, c.w_ab->rows / 2);
        must(dev, glint_swiglu(dev, ab, mid));
        must(dev, glint_gemm(dev, s.quantize(mid, c.q_mid), c.w_out, n));
        residual(c.norm_out, c.eps);
    }
    return 0;
    GUARD_END(dev)
}

int glint_graph_create(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_tensor* embed,
                       const glint_tensor* final_norm, float eps, glint_graph** out) {
    if (!dev || !blocks || !embed || !final_norm || !out) return fail(dev, "glint_graph_create: NULL argument");
    GUARD_BEGIN
    auto* g = new glint_graph();
    g->blocks.assign(blocks, blocks + n_blocks);
    g->embed = embed;
    g->final_norm = final_norm;
    g->eps = eps;
    *out = g;
    return 0;
    GUARD_END(dev)
}
int glint_graph_create_pointer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_tensor* embed,
                               const glint_tensor* final_norm, float eps, const glint_pointer* head, glint_graph** out) {
    if (!head || !head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, "glint_graph_create_pointer: NULL argument");
    if (glint_graph_create(dev, blocks, n_blocks, embed, final_norm, eps, out)) return -1;
    (*out)->pointer = true;
    (*out)->head = *head;
    return 0;
}
int glint_graph_create_pointer_layernorm(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_tensor* embed,
                                         const glint_tensor* final_norm, float eps, const glint_tensor* ln_weight, const glint_tensor* ln_bias,
                                         float ln_eps, const glint_pointer* head, glint_graph** out) {
    if (!dev || !embed || !ln_weight || !ln_bias) return fail(dev, "glint_graph_create_pointer_layernorm: NULL argument");
    if (ln_weight->rows * ln_weight->cols != embed->cols || ln_bias->rows * ln_bias->cols != embed->cols)
        return fail(dev, "glint_graph_create_pointer_layernorm: weight and bias must be [1, d]");
    if (glint_graph_create_pointer(dev, blocks, n_blocks, embed, final_norm, eps, head, out)) return -1;
    (*out)->ln_weight = ln_weight;
    (*out)->ln_bias = ln_bias;
    (*out)->ln_eps = ln_eps;
    return 0;
}
int glint_graph_load(glint_device* dev, const char*, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, GLINT_BACKEND_NAME " backend: no compiled-graph loader (it takes the model as blocks)");
}
void glint_graph_free(glint_device* dev, glint_graph* g) {
    if (g) glenc::scorer_free(dev, &g->score);
    delete g;
}

int glint_graph_run_taps(glint_device* dev, const glint_graph* g, const glint_forward_request* r, const glint_taps* taps, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->group || !r->slot_rows || !r->token_ids)
        return fail(dev, "glint_graph_run_taps: NULL argument");
    const uint64_t n_after = taps ? taps->n_after : 0;
    if (n_after && (!taps->after || !taps->rows || !taps->out)) return fail(dev, "glint_graph_run_taps: NULL argument in the taps");
    if (n_after && r->state_len < r->n_tokens) return fail(dev, "glint_graph_run_taps: taps are read from a single chain");
    if (g->pointer) return fail(dev, "glint_graph_run: this graph is read by a pointer head (glint_graph_run_pointer)");
    for (uint64_t i = 0; i < n_after; i++)
        if (taps->after[i] > g->blocks.size() || (i && taps->after[i] <= taps->after[i - 1]))
            return fail(dev, "glint_graph_run_taps: taps must ascend and lie within the graph");
    if (g->scorer) return fail(dev, "glint_graph_run: this graph is read by a scorer (glint_graph_run_scorer)");
    GUARD_BEGIN
    Scratch s{dev, {}, {}};
    const uint64_t d = g->embed->cols;
    glint_buffer* h = s.buf(r->n_tokens, d);
    must(dev, glint_embed(dev, g->embed, r->ids, r->n_tokens, h));
    glint_run_context ctx{0, r->state_len, r->group};
    glint_buffer* t = n_after ? s.buf(taps->n_rows, d) : nullptr;
    uint64_t next = 0;
    for (uint64_t b = 0; b <= g->blocks.size(); b++) { // b blocks have run
        if (next < n_after && taps->after[next] == b) {
            must(dev, glint_gather(dev, h, taps->rows, taps->n_rows, t));
            std::memcpy(taps->out + next++ * taps->n_rows * d, t->v.data(), taps->n_rows * d * sizeof(float));
        }
        if (b < g->blocks.size()) must(dev, glint_block_run(dev, g->blocks[b], &ctx, h));
    }
    glint_buffer* x = s.buf(r->n_slots, d);
    must(dev, glint_gather(dev, h, r->slot_rows, r->n_slots, x));
    must(dev, glint_rmsnorm(dev, x, g->final_norm, g->eps, nullptr, x));
    must(dev, glint_head(dev, x, g->embed, r->token_ids, r->n_head_tokens, out));
    return 0;
    GUARD_END(dev)
}

int glint_graph_run(glint_device* dev, const glint_graph* g, const glint_forward_request* r, float* out) {
    return glint_graph_run_taps(dev, g, r, nullptr, out);
}

int glint_graph_run_pointer(glint_device* dev, const glint_graph* g, const glint_pointer_request* r, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->rows || !r->counts) return fail(dev, "glint_graph_run_pointer: NULL argument");
    if (!g->pointer) return fail(dev, "glint_graph_run_pointer: this graph has no pointer head (glint_graph_run)");
    if (r->state_len < r->n_tokens && !r->group) return fail(dev, "glint_graph_run_pointer: a branched sequence needs group ids");
    GUARD_BEGIN
    Scratch s{dev, {}, {}};
    glint_buffer* h = s.buf(r->n_tokens, g->embed->cols);
    must(dev, glint_embed(dev, g->embed, r->ids, r->n_tokens, h));
    glint_run_context ctx{0, r->state_len, r->group};
    for (const glint_block* b : g->blocks) must(dev, glint_block_run(dev, b, &ctx, h));
    uint64_t n = 0;
    for (uint64_t i = 0; i < r->n_questions; i++) n += r->counts[i];
    glint_buffer* x = s.buf(n, g->embed->cols);
    must(dev, glint_gather(dev, h, r->rows, n, x));
    must(dev, glint_rmsnorm(dev, x, g->final_norm, g->eps, nullptr, x));
    if (g->ln_weight) must(dev, glint_layernorm(dev, x, g->ln_weight, g->ln_bias, g->ln_eps, x));
    must(dev, glint_pointer_head(dev, x, &g->head, r->counts, r->n_questions, out));
    return 0;
    GUARD_END(dev)
}

/* ------------------------------------------- feature level 3: the vision path */
// All float, in the plain form the header defines: the reference a device
// backend's vision operations are compared with.

int glint_scatter(glint_device* dev, const glint_buffer* src, const int32_t* rows, uint64_t n, glint_buffer* dst) {
    if (!dev || !src || !dst || (!rows && n)) return fail(dev, "glint_scatter: NULL argument");
    if (src->rows != n || src->cols != dst->cols) return fail(dev, "glint_scatter: src must be [n, dst.cols]");
    for (uint64_t r = 0; r < n; r++)
        if (rows[r] < 0 || static_cast<uint64_t>(rows[r]) >= dst->rows) return fail(dev, "glint_scatter: row out of range");
    const uint64_t d = dst->cols;
    for (uint64_t r = 0; r < n; r++) std::memcpy(&dst->v[static_cast<uint64_t>(rows[r]) * d], &src->v[r * d], d * sizeof(float));
    return 0;
}

int glint_layernorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight, const glint_tensor* bias, float eps,
                    glint_buffer* out) {
    if (!dev || !x || !weight || !bias || !out) return fail(dev, "glint_layernorm: NULL argument");
    const uint64_t T = x->rows, d = x->cols;
    if (weight->rows * weight->cols != d || bias->rows * bias->cols != d) return fail(dev, "glint_layernorm: weight and bias must be [1, cols]");
    if (out->rows != T || out->cols != d) return fail(dev, "glint_layernorm: out must have x's shape");
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* v = &x->v[t * d];
        float* o = &out->v[t * d];
        double sum = 0;
        for (uint64_t k = 0; k < d; k++) sum += v[k];
        const double mean = sum / static_cast<double>(d);
        double ss = 0;
        for (uint64_t k = 0; k < d; k++) ss += (v[k] - mean) * (v[k] - mean);
        const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
        const float m = static_cast<float>(mean);
        for (uint64_t k = 0; k < d; k++) o[k] = weight->v[k] * ((v[k] - m) * r) + bias->v[k];
    }
    return 0;
}

int glint_gelu(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gelu: out must have x's shape");
    const int64_t n = static_cast<int64_t>(x->v.size());
    const float* v = x->v.data();
    float* o = out->v.data();
#pragma omp parallel for num_threads(dev->threads) if (n > (1 << 14))
    for (int64_t i = 0; i < n; i++) o[i] = v[i] * 0.5f * (1.0f + std::erf(v[i] * 0.70710678118654752440f));
    return 0;
}

int glint_merge_rows(glint_device* dev, const glint_buffer* x, uint32_t n, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_merge_rows: NULL argument");
    if (n == 0 || x->rows % n) return fail(dev, "glint_merge_rows: x.rows must be a multiple of n");
    if (out == x || out->rows != x->rows / n || out->cols != x->cols * n) return fail(dev, "glint_merge_rows: out must be [x.rows / n, x.cols * n]");
    std::memcpy(out->v.data(), x->v.data(), x->v.size() * sizeof(float));
    return 0;
}

namespace {
// Row of the patch at (y, x) of a grid in merge-block order.
inline uint64_t grid_row(const glint_grid* g, uint64_t y, uint64_t x) {
    const uint64_t m = g->merge;
    return ((y / m) * (g->width / m) + (x / m)) * m * m + (y % m) * m + (x % m);
}
} // namespace

int glint_conv2d_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, const glint_grid* grid, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !grid || !out) return fail(dev, "glint_conv2d_gate: NULL argument");
    const uint64_t H = grid->height, W = grid->width, m = grid->merge, T = bcx->rows, C = kernel->rows;
    if (m == 0 || H % m || W % m || H * W != T) return fail(dev, "glint_conv2d_gate: the grid must be height x width == rows, both multiples of merge");
    if (bcx->cols != 3 * C) return fail(dev, "glint_conv2d_gate: bcx must be [T, 3 * kernel.rows]");
    uint64_t K = 1;
    while (K * K < kernel->cols) K += 2;
    if (K * K != kernel->cols) return fail(dev, "glint_conv2d_gate: kernel must be [C, K * K] with K odd");
    if (out == bcx || out->rows != T || out->cols != C) return fail(dev, "glint_conv2d_gate: out must be [T, C] and not bcx");
    GUARD_BEGIN
    // g = B * X, in raster order so a neighbour is a fixed offset
    std::vector<float> g(T * C);
    std::vector<uint64_t> row_of(T);
    for (uint64_t y = 0; y < H; y++)
        for (uint64_t x = 0; x < W; x++) row_of[y * W + x] = grid_row(grid, y, x);
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t p = 0; p < static_cast<int64_t>(T); p++) {
        const float* r = &bcx->v[row_of[p] * 3 * C];
        float* o = &g[p * C];
        for (uint64_t c = 0; c < C; c++) o[c] = r[c] * r[2 * C + c];
    }
    const int64_t half = static_cast<int64_t>(K / 2);
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t p = 0; p < static_cast<int64_t>(T); p++) {
        const int64_t y = p / static_cast<int64_t>(W), x = p % static_cast<int64_t>(W);
        const uint64_t r = row_of[p];
        const float* gate = &bcx->v[r * 3 * C + C];
        float* o = &out->v[r * C];
        for (uint64_t c = 0; c < C; c++) o[c] = 0.0f;
        for (int64_t i = 0; i < static_cast<int64_t>(K); i++) {
            const int64_t yy = y + i - half;
            if (yy < 0 || yy >= static_cast<int64_t>(H)) continue;
            for (int64_t j = 0; j < static_cast<int64_t>(K); j++) {
                const int64_t xx = x + j - half;
                if (xx < 0 || xx >= static_cast<int64_t>(W)) continue;
                const float* src = &g[(yy * W + xx) * C];
                const uint64_t tap = static_cast<uint64_t>(i) * K + static_cast<uint64_t>(j);
                for (uint64_t c = 0; c < C; c++) o[c] += kernel->v[c * K * K + tap] * src[c];
            }
        }
        for (uint64_t c = 0; c < C; c++) o[c] *= gate[c];
    }
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare_axial(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm,
                                  const glint_tensor* k_norm, float eps, double rope_theta, const int32_t* pos_y, const int32_t* pos_x) {
    if (!dev || !qkv || !s || !pos_y || !pos_x) return fail(dev, "glint_attention_prepare_axial: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = D / 2, quarter = D / 4, T = qkv->rows;
    if (D == 0 || D % 4) return fail(dev, "glint_attention_prepare_axial: head_dim must be a multiple of 4");
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_axial: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if ((q_norm && q_norm->rows * q_norm->cols != D) || (k_norm && k_norm->rows * k_norm->cols != D))
        return fail(dev, "glint_attention_prepare_axial: norm width mismatch");
    GUARD_BEGIN
    std::vector<float> inv(quarter);
    for (uint64_t i = 0; i < quarter; i++)
        inv[i] = 1.0f / std::pow(static_cast<float>(rope_theta), static_cast<float>(2 * i) / static_cast<float>(half));
#pragma omp parallel num_threads(dev->threads) if (T > 8)
    {
        std::vector<float> cs(half), sn(half);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            const float py = static_cast<float>(pos_y[t]), px = static_cast<float>(pos_x[t]);
            for (uint64_t i = 0; i < half; i++) {
                const float ang = (i < quarter ? py : px) * inv[i % quarter];
                cs[i] = std::cos(ang);
                sn[i] = std::sin(ang);
            }
            float* row = &qkv->v[t * qkv->cols];
            for (uint64_t h = 0; h < H + Hk; h++) {
                float* v = row + h * D;
                if (const glint_tensor* norm = h < H ? q_norm : k_norm) {
                    const float* w = norm->v.data();
                    double ss = 0;
                    for (uint64_t k = 0; k < D; k++) ss += static_cast<double>(v[k]) * v[k];
                    const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + eps);
                    for (uint64_t k = 0; k < D; k++) v[k] = w[k] * (v[k] * r);
                }
                for (uint64_t i = 0; i < half; i++) {
                    const float a = v[i], b = v[i + half];
                    v[i] = a * cs[i] - b * sn[i];
                    v[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_graph_run_features(glint_device* dev, const glint_graph* g, const glint_forward_request* r, const glint_buffer* features,
                             const int32_t* rows, uint64_t n_rows, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->group || !r->slot_rows || !r->token_ids || !features || !rows)
        return fail(dev, "glint_graph_run_features: NULL argument");
    if (g->pointer || g->scorer) return fail(dev, "glint_graph_run_features: this graph is not read by vocabulary logits");
    GUARD_BEGIN
    Scratch s{dev, {}, {}};
    glint_buffer* h = s.buf(r->n_tokens, g->embed->cols);
    must(dev, glint_embed(dev, g->embed, r->ids, r->n_tokens, h));
    must(dev, glint_scatter(dev, features, rows, n_rows, h));
    glint_run_context ctx{0, r->state_len, r->group};
    for (const glint_block* b : g->blocks) must(dev, glint_block_run(dev, b, &ctx, h));
    glint_buffer* x = s.buf(r->n_slots, g->embed->cols);
    must(dev, glint_gather(dev, h, r->slot_rows, r->n_slots, x));
    must(dev, glint_rmsnorm(dev, x, g->final_norm, g->eps, nullptr, x));
    must(dev, glint_head(dev, x, g->embed, r->token_ids, r->n_head_tokens, out));
    return 0;
    GUARD_END(dev)
}

/* ---------------------------------------------------------- encoder section */

int glint_activate(glint_device* dev, const glint_buffer* x, uint32_t activation, const glint_tensor* bias, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_activate: NULL argument");
    if (activation > GLINT_ACT_GEGLU) return fail(dev, "glint_activate: unknown activation");
    const bool glu = activation == GLINT_ACT_GEGLU;
    const uint64_t T = x->rows, d = x->cols, n = glu ? d / 2 : d;
    if (bias && bias->rows * bias->cols != d) return fail(dev, "glint_activate: bias must be [1, x.cols]");
    if ((glu && (d % 2 || out == x)) || out->rows != T || out->cols != n)
        return fail(dev, "glint_activate: out must have x's shape, or for GEGLU be another buffer of [T, x.cols / 2]");
    if (dev->unit.activate(dev->threads, activation, x->v.data(), bias ? bias->v.data() : nullptr, T, d, n, out->v.data())) return 0;
    const auto gelu = [](float v) { return v * 0.5f * (1.0f + std::erf(v * 0.70710678118654752440f)); };
#pragma omp parallel for num_threads(dev->threads) if (T > 8)
    for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
        const float* v = &x->v[t * d];
        float* o = &out->v[t * n];
        const auto at = [&](uint64_t c) { return bias ? v[c] + bias->v[c] : v[c]; };
        for (uint64_t c = 0; c < n; c++) {
            const float a = at(c);
            o[c] = glu ? gelu(a) * at(n + c) : activation == GLINT_ACT_GELU ? gelu(a) : activation == GLINT_ACT_RELU ? std::max(a, 0.0f) : a;
        }
    }
    return 0;
}

int glint_graph_create_scorer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_scorer* head, glint_graph** out) {
    if (!dev || !blocks || !head || !out) return fail(dev, "glint_graph_create_scorer: NULL argument");
    GUARD_BEGIN
    std::unique_ptr<glint_graph> g(new glint_graph());
    g->scorer = true;
    glenc::scorer_init(dev, blocks, n_blocks, head, &g->score);
    *out = g.release();
    return 0;
    GUARD_END(dev)
}

int glint_graph_run_scorer(glint_device* dev, const glint_graph* g, const glint_scorer_request* r, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->types || !r->rows) return fail(dev, "glint_graph_run_scorer: NULL argument");
    if (!g->scorer) return fail(dev, "glint_graph_run_scorer: this graph has no scorer");
    GUARD_BEGIN
    glenc::scorer_run(dev, g->score, r, out);
    return 0;
    GUARD_END(dev)
}

/* ------------------------------------------------------------ audio encoders */

int glint_conv2d_depthwise(glint_device* dev, const glint_buffer* x, const glint_tensor* kernel, const glint_tensor* bias, uint32_t height, uint32_t width,
                           uint32_t stride, glint_buffer* out) {
    if (!dev || !x || !kernel || !bias || !out) return fail(dev, "glint_conv2d_depthwise: NULL argument");
    const int64_t H = height, W = width, S = stride;
    const uint64_t C = kernel->rows;
    if (!H || !W || !S || x->rows != static_cast<uint64_t>(H * W) || x->cols != C) return fail(dev, "glint_conv2d_depthwise: x must be [height * width, kernel.rows]");
    int64_t K = 1;
    while (static_cast<uint64_t>(K * K) < kernel->cols) K += 2;
    if (static_cast<uint64_t>(K * K) != kernel->cols) return fail(dev, "glint_conv2d_depthwise: kernel must be [C, K * K] with K odd");
    if (bias->rows * bias->cols != C) return fail(dev, "glint_conv2d_depthwise: bias must be [1, C]");
    const int64_t OH = (H + S - 1) / S, OW = (W + S - 1) / S, half = K / 2;
    if (out == x || out->rows != static_cast<uint64_t>(OH * OW) || out->cols != C)
        return fail(dev, "glint_conv2d_depthwise: out must be [ceil(height / stride) * ceil(width / stride), C] and not x");
#pragma omp parallel for num_threads(dev->threads) if (OH * OW > 8)
    for (int64_t p = 0; p < OH * OW; p++) {
        const int64_t y = p / OW * S, xx = p % OW * S;
        float* o = &out->v[p * C];
        for (uint64_t c = 0; c < C; c++) o[c] = 0.0f;
        for (int64_t i = 0; i < K; i++) {
            const int64_t yy = y + i - half;
            if (yy < 0 || yy >= H) continue;
            for (int64_t j = 0; j < K; j++) {
                const int64_t xj = xx + j - half;
                if (xj < 0 || xj >= W) continue;
                const float* src = &x->v[(yy * W + xj) * C];
                for (uint64_t c = 0; c < C; c++) o[c] += kernel->v[c * K * K + i * K + j] * src[c];
            }
        }
        for (uint64_t c = 0; c < C; c++) o[c] += bias->v[c];
    }
    return 0;
}

int glint_gelu_tanh(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu_tanh: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gelu_tanh: out must have x's shape");
    const int64_t n = static_cast<int64_t>(x->v.size());
    const float* v = x->v.data();
    float* o = out->v.data();
#pragma omp parallel for num_threads(dev->threads) if (n > (1 << 14))
    for (int64_t i = 0; i < n; i++) {
        const float a = v[i];
        o[i] = a * 0.5f * (1.0f + std::tanh(0.79788456080286535588f * (a + 0.044715f * a * a * a)));
    }
    return 0;
}

int glint_attention_prepare_axes(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                                 double rope_theta, uint32_t rope_dim, uint32_t axes, const uint32_t* axis_of, const int32_t* positions) {
    if (!dev || !qkv || !s || !axis_of || !positions || !q_norm != !k_norm) return fail(dev, "glint_attention_prepare_axes: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = rope_dim / 2, T = qkv->rows;
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_axes: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm && (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D)) return fail(dev, "glint_attention_prepare_axes: norm width mismatch");
    if (!rope_dim || rope_dim % 2 || rope_dim > D) return fail(dev, "glint_attention_prepare_axes: rope_dim must be even, above 0 and at most head_dim");
    for (uint64_t i = 0; i < half; i++)
        if (axis_of[i] >= axes) return fail(dev, "glint_attention_prepare_axes: axis_of names an axis that is not there");
    GUARD_BEGIN
    std::vector<float> inv(half);
    for (uint64_t i = 0; i < half; i++)
        inv[i] = 1.0f / std::pow(static_cast<float>(rope_theta), static_cast<float>(2 * i) / static_cast<float>(rope_dim));
#pragma omp parallel num_threads(dev->threads) if (T > 8)
    {
        std::vector<float> cs(half), sn(half);
#pragma omp for
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) {
            for (uint64_t i = 0; i < half; i++) {
                const float ang = static_cast<float>(positions[axis_of[i] * T + t]) * inv[i];
                cs[i] = std::cos(ang);
                sn[i] = std::sin(ang);
            }
            float* row = &qkv->v[t * qkv->cols];
            for (uint64_t h = 0; h < H + Hk; h++) {
                float* v = row + h * D;
                if (q_norm) {
                    const float* w = (h < H ? q_norm : k_norm)->v.data();
                    double ss = 0;
                    for (uint64_t k = 0; k < D; k++) ss += static_cast<double>(v[k]) * v[k];
                    const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + eps);
                    for (uint64_t k = 0; k < D; k++) v[k] = w[k] * (v[k] * r);
                }
                for (uint64_t i = 0; i < half; i++) {
                    const float a = v[i], b = v[i + half];
                    v[i] = a * cs[i] - b * sn[i];
                    v[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_silu(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_silu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_silu: out must have x's shape");
    const int64_t n = static_cast<int64_t>(x->v.size());
    const float* v = x->v.data();
    float* o = out->v.data();
#pragma omp parallel for num_threads(dev->threads) if (n > (1 << 14))
    for (int64_t i = 0; i < n; i++) o[i] = v[i] * (1.0f / (1.0f + std::exp(-v[i])));
    return 0;
}

} // extern "C"
