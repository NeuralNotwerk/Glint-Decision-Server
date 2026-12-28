// libglint_hip.so: the AMD ROCm/HIP backend behind ../glint_backend.h, for RDNA4 (gfx12).
//
// Levels 1 (every stage operation) and 2 (blocks, composed from the stages) are implemented;
// the whole-graph level returns -1 and is not reported. The integer product (ghk_gemm.h) multiplies
// s8 x s8, s4 x s4 and E4M3 x E4M3 codes with the WMMA forms; the stages around it are in ghk_float.h.
// ABI feature level 3 (../glint_vision_gpu.h, shared with the CUDA backend): the six vision stages
// and float32 buffers, in which a vision tower runs (linear, linear with bias, RMSNorm, add, SwiGLU
// and set-mask attention take them); no whole forward with features (there is no graph level).
//
// Private layouts: float buffers are fp16, row-major; float32 buffers (glint_buffer_alloc_f32) are
// float32, row-major; codes are bytes, row-major, the K extent
// padded to 64 bytes (4-bit codes two a byte); weights are repacked once at upload into WMMA
// fragment order with the outputs padded to 128.
//
// Options (glint_open): "device=<n>" (HIP device index, default 0), "pci=<text>" (the device whose
// PCI bus id contains the text), "w4a4=0" (do not list the 4 x 4 pair),
// "w4a8=packed|wide" (4-bit weights under 8-bit activations: packed on the card and widened in the kernel, the
// default, or widened to bytes at upload, which hides the 4 x 4 pair), "pool_mb=<n>" (idle request
// memory kept for reuse, default 4096), "profile=1" (every stage waits for the device; times on
// stderr, one line per answer read).
#include "../glint_backend.h"

#include "ghk_float.h"
#include "ghk_gdn.h"
#include "ghk_gemm.h"

#define GLV_HALF _Float16
#define GLV_H2F(h) ((float) (h))
#define GLV_F2H(f) ((_Float16) (f))
#include "../glint_vision_gpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ghk;

namespace {
thread_local std::string g_open_error;

// Stored bits of a code type: E4M3 codes are bytes, NVFP4 is held as the fp16 values of its codes.
uint32_t width(uint32_t bits) { return bits == GLINT_CODES_E4M3 ? 8 : bits == GLINT_CODES_NVFP4 ? 16 : bits; }
bool float_codes(uint32_t bits) { return bits == GLINT_CODES_E4M3 || bits == GLINT_CODES_NVFP4; }

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
uint16_t f2h(float f) { _Float16 h = (_Float16) f; uint16_t u; memcpy(&u, &h, 2); return u; }
float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float) h; }
}  // namespace

struct glint_device {
    int         id = 0;
    std::string err, name;
    bool        w4a8_wide = false, list_w4a4 = true, profile = false, act_half = false;
    // Request memory is recycled by (rounded) size: launches are in order on one stream, so a block
    // handed back while kernels that use it are still queued is safe to hand out again.
    std::unordered_map<size_t, std::vector<void*>> pool;
    std::unordered_map<void*, size_t>              pool_size;
    size_t pooled = 0, pool_cap = (size_t) 4096 << 20;
    struct rope_table { uint64_t n, dim; double theta; uint32_t angles; float* inv; };  // angle rates of one RoPE setting
    std::vector<rope_table> rope;
    struct freq_table { std::vector<float> host; float* inv; };  // glint_attention_prepare_table: tables by content
    std::vector<freq_table> freqs;
    std::vector<int32_t> group_host; int32_t* group_dev = nullptr; size_t group_cap = 0;
    // feature level 3: the per-axis angle rates of the vision tower's rotary embedding
    struct axial_table { uint64_t quarter; double theta; float* inv; };
    std::vector<axial_table> axial;
    std::map<std::string, std::pair<double, uint64_t>> times;

    void* raw(size_t bytes) {
        void* p = nullptr;
        ck(hipMalloc(&p, bytes ? bytes : 16), "device allocation");
        return p;
    }
    void raw_free(void* p) {
        if (!p) return;
        hipDeviceSynchronize();
        hipFree(p);
    }
    // sizes in steps of a quarter octave, so requests of different lengths reuse each other's memory
    static size_t round_up(size_t bytes) {
        size_t b = bytes < 4096 ? 4096 : bytes, p = 4096;
        while (p * 2 <= b) p *= 2;
        const size_t q = p / 4;
        return (b + q - 1) / q * q;
    }
    template <typename T> T* take(size_t n) {
        const size_t bytes = round_up(n * sizeof(T));
        auto it = pool.find(bytes);
        if (it != pool.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            pooled -= bytes;
            return (T*) p;
        }
        void* p = raw(bytes);
        pool_size[p] = bytes;
        return (T*) p;
    }
    void give(void* p) {
        if (!p) return;
        const size_t bytes = pool_size[p];
        if (pooled + bytes > pool_cap) {
            pool_size.erase(p);
            raw_free(p);
            return;
        }
        pool[bytes].push_back(p);
        pooled += bytes;
    }
    void up(void* dst, const void* src, size_t bytes) { if (bytes) ck(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "copy to device"); }
    void down(void* dst, const void* src, size_t bytes) { if (bytes) ck(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "copy from device"); }
};
struct glint_tensor { uint64_t rows, cols; _Float16* h; float* f; };  // f: float32 copy of small tensors
struct glint_weight { uint64_t rows, cols, prows, kb; uint32_t bits; uint8_t* w; float* scale; mutable bool half = false; uint8_t* power = nullptr; };  // kb: padded bytes of K; half: 4-bit codes paired for 8-bit activations
struct glint_quant  { uint64_t cols; uint32_t bits; float alpha; int8_t* signs; };
struct glint_buffer { uint64_t rows, cols; _Float16* p; float* f = nullptr; };  // exactly one of p (fp16) and f (float32) is set
struct glint_codes  { uint64_t rows, cols, kb; uint32_t bits; uint8_t* a; float* step; uint8_t* scales = nullptr; bool half = false; };  // scales: NVFP4 block scale bytes [rows][cols / 16]

namespace {
struct prof {
    glint_device* d; std::string n; std::chrono::steady_clock::time_point t0;
    prof(glint_device* dev, const char* name) : d(dev && dev->profile ? dev : nullptr), n(name) { if (d) t0 = std::chrono::steady_clock::now(); }
    ~prof() {
        if (!d) return;
        hipDeviceSynchronize();
        auto& e = d->times[n];
        e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        e.second++;
    }
};
void prof_report(glint_device* dev, uint64_t rows) {
    if (!dev->profile) return;
    std::string line = "glint_hip profile (ms, calls) up to this head, " + std::to_string(rows) + " rows read out:";
    char b[160];
    for (auto& kv : dev->times) { snprintf(b, sizeof(b), " %s %.2f/%llu", kv.first.c_str(), kv.second.first * 1e3, (unsigned long long) kv.second.second); line += b; }
    fprintf(stderr, "%s\n", line.c_str());
    dev->times.clear();
}
int fail(glint_device* dev, const std::string& m) {
    if (dev) dev->err = m; else g_open_error = m;
    return -1;
}
// host data goes through our own heap copy (the caller's pointer may be a file mapping)
void convert_tensor(uint32_t dtype, const void* data, size_t n, uint16_t* h, float* f) {
#pragma omp parallel for schedule(static) if (n > (1u << 16))
    for (int64_t i = 0; i < (int64_t) n; ++i) {
        float v;
        if (dtype == GLINT_DTYPE_F32) memcpy(&v, (const char*) data + 4 * i, 4);
        else {
            uint16_t u;
            memcpy(&u, (const char*) data + 2 * i, 2);
            if (dtype == GLINT_DTYPE_BF16) { uint32_t b = (uint32_t) u << 16; memcpy(&v, &b, 4); }
            else v = h2f(u);
        }
        h[i] = f2h(v);
        if (f) f[i] = v;
    }
}
uint32_t grid1(size_t n, uint32_t per = 256) { return (uint32_t) ((n + per - 1) / per); }
}  // namespace

#define GUARD(dev, ...)                                                                                                \
    try { __VA_ARGS__ } catch (const std::exception& e) { return fail(dev, e.what()); } catch (...) { return fail(dev, "unknown error"); }
// A float32 buffer (glint_buffer_alloc_f32) is taken only by the operations the header lists for it.
#define NO_F32(dev, name, ...)                                                                                         \
    for (const glint_buffer* b_ : std::initializer_list<const glint_buffer*>{ __VA_ARGS__ })                           \
        if (b_ && b_->f) return fail(dev, name ": a float32 buffer is not taken here")
// 0: every buffer fp16; 1: every buffer float32; -1: mixed (an error)
static int kind_of(std::initializer_list<const glint_buffer*> bs) {
    int n = 0, w = 0;
    for (const glint_buffer* b : bs)
        if (b) { ++n; w += b->f ? 1 : 0; }
    return w == 0 ? 0 : w == n ? 1 : -1;
}

extern "C" {

uint32_t    glint_abi_version(void) { return GLINT_ABI_VERSION; }
const char* glint_backend_name(void) { return "hip"; }
const char* glint_last_error(glint_device* dev) { return dev ? dev->err.c_str() : g_open_error.c_str(); }

int glint_open(const char* options, glint_device** out) {
    if (!out) return fail(nullptr, "glint_open: NULL out");
    *out = nullptr;
    GUARD(nullptr, {
        int want = 0; std::string pci; bool w4a4 = true, wide = false, profile = false, act_half = false; size_t pool_mb = 4096;
        const std::string o = options ? options : "";
        for (size_t at = 0; at < o.size();) {
            size_t end = o.find(';', at);
            if (end == std::string::npos) end = o.size();
            const std::string kv = o.substr(at, end - at);
            at = end + 1;
            if (kv.empty()) continue;
            const size_t eq = kv.find('=');
            const std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
            if (key == "device") want = atoi(val.c_str());
            else if (key == "pci") pci = val;
            else if (key == "w4a4") w4a4 = val != "0";
            else if (key == "w4a8" && (val == "packed" || val == "wide")) wide = val == "wide";
            else if (key == "inputs" && (val == "codes" || val == "float16")) act_half = val == "float16";
            else if (key == "profile") profile = val == "1";
            else if (key == "pool_mb") pool_mb = (size_t) atoll(val.c_str());
            else return fail(nullptr, "hip backend: unknown option '" + key + "' (known: device, pci, w4a4, w4a8=packed|wide, inputs=codes|float16, pool_mb, profile)");
        }
        int n = 0;
        if (hipGetDeviceCount(&n) != hipSuccess || n <= 0) return fail(nullptr, "glint_open: no HIP device visible");
        int id = -1; char bus[64] = {};
        for (int i = 0; i < n; ++i) {
            char b[64] = {};
            hipDeviceGetPCIBusId(b, sizeof(b), i);
            std::string s(b);
            for (auto& ch : s) ch = (char) tolower(ch);
            std::string p = pci;
            for (auto& ch : p) ch = (char) tolower(ch);
            if (pci.empty() ? i == want : s.find(p) != std::string::npos) { id = i; snprintf(bus, sizeof(bus), "%s", s.c_str()); break; }
        }
        if (id < 0) return fail(nullptr, "glint_open: no HIP device matches the options (" + std::to_string(n) + " visible)");
        ck(hipSetDevice(id), "hipSetDevice");
        hipDeviceProp_t pr;
        ck(hipGetDeviceProperties(&pr, id), "hipGetDeviceProperties");
        const std::string arch = pr.gcnArchName;
        // the kernels use the gfx12 forms of WMMA (and are compiled for one target)
        if (arch.find("gfx12") == std::string::npos)
            return fail(nullptr, "glint_open: device " + std::string(pr.name) + " is " + arch + "; this backend is built for RDNA4 (gfx12)");
        auto* dev = new glint_device();
        dev->id = id;
        dev->name = std::string(pr.name) + " (" + arch.substr(0, arch.find(':')) + ", " + bus + ")";
        dev->list_w4a4 = w4a4 && !wide; dev->w4a8_wide = wide; dev->profile = profile; dev->act_half = act_half; dev->pool_cap = pool_mb << 20;
        *out = dev;
        return 0;
    })
}
void glint_close(glint_device* dev) {
    if (!dev) return;
    hipDeviceSynchronize();
    if (dev->profile && !dev->times.empty()) prof_report(dev, 0);  // stages run after the last head (a vision tower alone)
    for (auto& r : dev->rope) hipFree(r.inv);
    for (auto& r : dev->freqs) hipFree(r.inv);
    for (auto& r : dev->axial) hipFree(r.inv);
    if (dev->group_dev) hipFree(dev->group_dev);
    for (auto& kv : dev->pool)
        for (void* p : kv.second) hipFree(p);
    delete dev;  // handles still held by the host are the host's to free first
}

int glint_get_caps(glint_device* dev, glint_caps* caps) {
    if (!dev || !caps) return fail(dev, "glint_get_caps: NULL argument");
    GUARD(dev, {
        const uint32_t sz = caps->struct_size;
        glint_caps c{};
        c.struct_size = sizeof(glint_caps);
        c.abi_version = GLINT_ABI_VERSION;
        c.flags = GLINT_CAP_ASYNC | GLINT_CAP_STAGES | GLINT_CAP_BLOCKS;
        c.float_bits = 16;
        // v_wmma_i32_16x16x32_iu4 issues at the rate of v_wmma_i32_16x16x16_iu8 for twice the
        // elements; measured in the product kernel on an R9700 (see README.md)
        c.n_precisions = 0;
        if (dev->list_w4a4) c.precisions[c.n_precisions++] = { 4, 4, 0, 2.0f };
        c.precisions[c.n_precisions++] = { 8, 8, 0, 1.0f };
        c.precisions[c.n_precisions++] = { 4, 8, 0, 1.0f };
        snprintf(c.preferred_build, sizeof(c.preferred_build), "w8a8");
        c.preferred_level = GLINT_LEVEL_BLOCKS;
        c.attention_query_rows = 0;
        c.max_rows = 0;
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) == hipSuccess) { c.memory_total = tot; c.memory_free = fr; }
        snprintf(c.device_name, sizeof(c.device_name), "%s", dev->name.c_str());
        memcpy(caps, &c, std::min<size_t>(sz ? sz : sizeof(c), sizeof(c)));
        return 0;
    })
}
int glint_sync(glint_device* dev) {
    if (!dev) return -1;
    GUARD(dev, { ck(hipDeviceSynchronize(), "sync"); return 0; })
}

// ---- uploads ----
int glint_tensor_upload(glint_device* dev, uint32_t dtype, const void* data, uint64_t rows, uint64_t cols, glint_tensor** out) {
    if (!dev || !data || !out) return fail(dev, "glint_tensor_upload: NULL argument");
    if (dtype != GLINT_DTYPE_F32 && dtype != GLINT_DTYPE_BF16 && dtype != GLINT_DTYPE_F16) return fail(dev, "glint_tensor_upload: unknown dtype");
    GUARD(dev, {
        const size_t n = rows * cols;
        std::vector<uint16_t> h(n);
        std::vector<float>    f(n <= ((size_t) 1 << 20) ? n : 0);
        convert_tensor(dtype, data, n, h.data(), f.empty() ? nullptr : f.data());
        auto* t = new glint_tensor{ rows, cols, nullptr, nullptr };
        try {
            t->h = (_Float16*) dev->raw(n * 2);
            dev->up(t->h, h.data(), n * 2);
            if (!f.empty()) { t->f = (float*) dev->raw(n * 4); dev->up(t->f, f.data(), n * 4); }
        } catch (...) { hipFree(t->h); hipFree(t->f); delete t; throw; }
        *out = t;
        return 0;
    })
}
void glint_tensor_free(glint_device* dev, glint_tensor* t) {
    if (!dev || !t) return;
    dev->raw_free(t->h); dev->raw_free(t->f);
    delete t;
}

int glint_weight_upload(glint_device* dev, uint32_t bits, const void* codes, uint64_t rows, uint64_t cols, const float* scale, glint_weight** out) {
    if (!dev || !codes || !scale || !out) return fail(dev, "glint_weight_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_weight_upload: bits must be 8 or 4");
    if (!rows || !cols) return fail(dev, "glint_weight_upload: empty weight");
    if (bits == 4 && dev->w4a8_wide) return glint_weight_upload(dev, 8, glf::unpack4((const uint8_t*) codes, rows, cols).data(), rows, cols, scale, out);
    GUARD(dev, {
        const uint64_t kbn = k_bytes(cols, bits), kbp = k_bytes_padded(cols, bits), prows = rows_padded(rows);
        std::vector<uint8_t> pw(prows * kbp);
        if (bits == 4 && (cols & 1)) {  // an odd width: the last byte's high nibble is padding, cleared
            std::vector<uint8_t> src((const uint8_t*) codes, (const uint8_t*) codes + rows * kbn);
            for (uint64_t r = 0; r < rows; ++r) src[r * kbn + kbn - 1] &= 0x0F;
            pack_weight(src.data(), rows, kbn, kbn, pw.data());
        } else pack_weight((const uint8_t*) codes, rows, kbn, kbn, pw.data());
        std::vector<float> sc(prows, 0.0f);
        std::copy(scale, scale + rows, sc.begin());
        auto* w = new glint_weight{ rows, cols, prows, kbp, bits, nullptr, nullptr };
        try {
            w->w = (uint8_t*) dev->raw(pw.size());
            w->scale = (float*) dev->raw(prows * 4);
            dev->up(w->w, pw.data(), pw.size());
            dev->up(w->scale, sc.data(), prows * 4);
        } catch (...) { hipFree(w->w); hipFree(w->scale); delete w; throw; }
        *out = w;
        return 0;
    })
}
int glint_weight_upload_float(glint_device* dev, const glint_float_format* format, const void* codes, const void* block_scales, uint64_t rows,
                              uint64_t cols, const float* scale, glint_weight** out) {
    if (!dev || !format || !codes || !scale || !out) return fail(dev, "glint_weight_upload_float: NULL argument");
    if (!rows || !cols) return fail(dev, "glint_weight_upload_float: empty weight");
    std::vector<uint8_t> e;
    std::vector<float> sc;
    const bool nv = format->element == GLINT_ELEMENT_E2M1 && format->scale_type == GLINT_SCALE_E4M3;
    if (nv || dev->act_half) {  // held as fp16
        std::vector<uint16_t> v;
        const std::string no = glf::widen(*format, codes, block_scales, rows, cols, scale, &v, &sc);
        if (!no.empty()) return fail(dev, "glint_weight_upload_float: " + no);
        GUARD(dev, {
            const uint64_t kbp = k_bytes_padded(cols, 16), prows = rows_padded(rows);
            std::vector<uint8_t> pw(prows * kbp);
            pack_weight<16>((const uint8_t*) v.data(), rows, cols * 2, cols * 2, pw.data());
            sc.resize(prows, 0.0f);
            auto* w = new glint_weight{ rows, cols, prows, kbp, nv ? GLINT_CODES_NVFP4 : GLINT_CODES_E4M3, nullptr, nullptr };
            try {
                w->w = (uint8_t*) dev->raw(pw.size());
                w->scale = (float*) dev->raw(prows * 4);
                dev->up(w->w, pw.data(), pw.size());
                dev->up(w->scale, sc.data(), prows * 4);
            } catch (...) { hipFree(w->w); hipFree(w->scale); delete w; throw; }
            *out = w;
            return 0;
        })
    }
    std::string bad = glf::widen(*format, codes, block_scales, rows, cols, scale, &e, &sc);
    std::vector<uint8_t> power;  // block scales too far apart to fold in: the product applies them (Op::e4m3b)
    if (!bad.empty() && format->scale_type == GLINT_SCALE_E8M0 && block_scales) bad = glf::widen_apart(*format, codes, block_scales, rows, cols, scale, &e, &sc, &power);
    if (!bad.empty()) return fail(dev, "glint_weight_upload_float: " + bad + " (this card multiplies E4M3 bytes)");
    if (glint_weight_upload(dev, 8, e.data(), rows, cols, sc.data(), out)) return -1;
    (*out)->bits = GLINT_CODES_E4M3;
    if (!power.empty()) GUARD(dev, {
        glint_weight* w = *out;
        *out = nullptr;
        const uint64_t blocks = (cols + 31) / 32;
        std::vector<uint8_t> pw(w->kb / 32 * w->prows, 0);
        for (uint64_t r = 0; r < rows; ++r)
            for (uint64_t b = 0; b < blocks; ++b) pw[b * w->prows + r] = power[r * blocks + b];
        try {
            w->power = (uint8_t*) dev->raw(pw.size());
            dev->up(w->power, pw.data(), pw.size());
        } catch (...) { glint_weight_free(dev, w); throw; }
        *out = w;
        return 0;
    })
    return 0;
}
int glint_get_float_formats(glint_device* dev, glint_float_support* list, uint32_t cap, uint32_t* n) {
    if (!dev || !n || (cap && !list)) return fail(dev, "glint_get_float_formats: NULL argument");
    // nvfp4 block scales do not fit E4M3 and go through fp16
    const uint32_t a = GLINT_CODES_E4M3;
    // rates against w8a8, R9700: 0.98 to 1.02 at 1,024 tokens
    glf::list_formats({ { glf::FP8, a, 8, 1, 1.0f }, { glf::MXFP8, a, 8, 1, 1.0f }, { glf::MXFP4, a, 8, 1, 1.0f }, { glf::FP4, a, 8, 1, 1.0f }, { glf::NVFP4, GLINT_CODES_NVFP4, 16, 0, 0 } }, list, cap, n);
    return 0;
}
void glint_weight_free(glint_device* dev, glint_weight* w) {
    if (!dev || !w) return;
    dev->raw_free(w->w); dev->raw_free(w->scale);
    if (w->power) dev->raw_free(w->power);
    delete w;
}

int glint_quant_upload(glint_device* dev, const int8_t* signs, uint64_t cols, float alpha, uint32_t bits, glint_quant** out) {
    if (!dev || !out || (!signs && !float_codes(bits))) return fail(dev, "glint_quant_upload: NULL argument");
    if (float_codes(bits)) {
        if (!cols || cols % 128) return fail(dev, "glint_quant_upload: width must be a multiple of 128");
        *out = new glint_quant{ cols, bits, 0.0f, nullptr };
        return 0;
    }
    if (bits != 8 && bits != 4) return fail(dev, "glint_quant_upload: bits must be 8 or 4");
    if (!cols || cols % 128) return fail(dev, "glint_quant_upload: width must be a multiple of 128");
    for (uint64_t i = 0; i < cols; ++i)
        if (signs[i] != 1 && signs[i] != -1) return fail(dev, "glint_quant_upload: signs must be +1 or -1");
    GUARD(dev, {
        const std::vector<int8_t> s(signs, signs + cols);
        auto* q = new glint_quant{ cols, bits, alpha, (int8_t*) dev->raw(cols) };
        try { dev->up(q->signs, s.data(), cols); } catch (...) { hipFree(q->signs); delete q; throw; }
        *out = q;
        return 0;
    })
}
void glint_quant_free(glint_device* dev, glint_quant* q) {
    if (!dev || !q) return;
    if (q->signs) dev->raw_free(q->signs);
    delete q;
}

// ---- buffers ----
int glint_buffer_alloc(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc: NULL argument");
    if (!cols) return fail(dev, "glint_buffer_alloc: zero columns");
    GUARD(dev, {
        *out = new glint_buffer{ rows, cols, dev->take<_Float16>(rows * cols + 8) };
        return 0;
    })
}
int glint_buffer_alloc_f32(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc_f32: NULL argument");
    if (!cols) return fail(dev, "glint_buffer_alloc_f32: zero columns");
    GUARD(dev, {
        *out = new glint_buffer{ rows, cols, nullptr, dev->take<float>(rows * cols + 8) };
        return 0;
    })
}
void glint_buffer_free(glint_device* dev, glint_buffer* b) {
    if (!dev || !b) return;
    dev->give(b->p); dev->give(b->f);
    delete b;
}
int glint_codes_alloc(glint_device* dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if (bits != 8 && bits != 4 && !float_codes(bits)) return fail(dev, "glint_codes_alloc: bits must be 8, 4 or a GLINT_CODES_*");
    if (!cols) return fail(dev, "glint_codes_alloc: zero columns");
    GUARD(dev, {
        const bool half = dev->act_half && float_codes(bits);
        const uint64_t kbp = k_bytes_padded(cols, half ? 16 : width(bits));
        auto* c = new glint_codes{ rows, cols, kbp, bits, dev->take<uint8_t>(rows * kbp), nullptr };
        try {
            c->step = dev->take<float>(rows);
            c->half = half;
            if (bits == GLINT_CODES_NVFP4) c->scales = dev->take<uint8_t>(rows * ((cols + 15) / 16));
        } catch (...) { dev->give(c->a); dev->give(c->step); delete c; throw; }
        *out = c;
        return 0;
    })
}
void glint_codes_free(glint_device* dev, glint_codes* c) {
    if (!dev || !c) return;
    dev->give(c->a); dev->give(c->step); dev->give(c->scales);
    delete c;
}

int glint_buffer_read(glint_device* dev, const glint_buffer* b, uint64_t row0, uint64_t nrows, float* out) {
    if (!dev || !b || !out) return fail(dev, "glint_buffer_read: NULL argument");
    if (row0 + nrows > b->rows) return fail(dev, "glint_buffer_read: rows out of range");
    GUARD(dev, {
        if (b->f) {
            std::vector<float> v(nrows * b->cols);
            dev->down(v.data(), b->f + row0 * b->cols, v.size() * 4);
            memcpy(out, v.data(), v.size() * 4);
            return 0;
        }
        std::vector<uint16_t> h(nrows * b->cols);
        dev->down(h.data(), b->p + row0 * b->cols, h.size() * 2);
        for (size_t i = 0; i < h.size(); ++i) out[i] = h2f(h[i]);
        return 0;
    })
}
int glint_buffer_write(glint_device* dev, glint_buffer* b, const float* data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    GUARD(dev, {
        if (b->f) {
            const std::vector<float> v(data, data + b->rows * b->cols);  // our own heap copy
            dev->up(b->f, v.data(), v.size() * 4);
            return 0;
        }
        std::vector<uint16_t> h(b->rows * b->cols);
        for (size_t i = 0; i < h.size(); ++i) h[i] = f2h(data[i]);
        dev->up(b->p, h.data(), h.size() * 2);
        return 0;
    })
}
int glint_codes_read(glint_device* dev, const glint_codes* c, int8_t* codes, float* step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_read: NULL argument");
    if (c->half) return fail(dev, "glint_codes_read: with inputs=float16 the inputs are not codes");
    GUARD(dev, {
        std::vector<uint8_t> a(c->rows * c->kb);
        dev->down(a.data(), c->a, a.size());
        dev->down(step, c->step, c->rows * 4);
        if (c->bits == GLINT_CODES_NVFP4) {
            const uint64_t nb = (c->cols + 15) / 16;
            std::vector<uint8_t> bs(c->rows * nb);
            dev->down(bs.data(), c->scales, bs.size());
            for (size_t t = 0; t < c->rows; ++t) glf::nvfp4_encode((const uint16_t*) (a.data() + t * c->kb), &bs[t * nb], c->cols, (uint8_t*) codes + t * (c->cols + nb));
            return 0;
        }
        for (size_t t = 0; t < c->rows; ++t) {
            const uint8_t* src = a.data() + t * c->kb;
            int8_t*        dst = codes + t * c->cols;
            if (width(c->bits) == 8) memcpy(dst, src, c->cols);
            else
                for (size_t k = 0; k < c->cols; ++k) {
                    const int v = (src[k / 2] >> (4 * (k % 2))) & 0xF;
                    dst[k] = (int8_t) (v > 7 ? v - 16 : v);
                }
        }
        return 0;
    })
}
int glint_codes_write(glint_device* dev, glint_codes* c, const int8_t* codes, const float* step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_write: NULL argument");
    if (c->half) return fail(dev, "glint_codes_write: with inputs=float16 the inputs are not codes");
    if (c->bits == GLINT_CODES_NVFP4) GUARD(dev, {
        const uint64_t nb = (c->cols + 15) / 16;
        std::vector<uint8_t> a(c->rows * c->kb, 0), bs(c->rows * nb);
        for (size_t t = 0; t < c->rows; ++t) {
            const uint8_t* src = (const uint8_t*) codes + t * (c->cols + nb);
            if (!glf::nvfp4_decode(src, c->cols, (uint16_t*) (a.data() + t * c->kb))) return fail(dev, "glint_codes_write: not an NVFP4 code or block scale");
            memcpy(&bs[t * nb], src + c->cols, nb);
        }
        const std::vector<float> st(step, step + c->rows);
        dev->up(c->a, a.data(), a.size());
        dev->up(c->scales, bs.data(), bs.size());
        dev->up(c->step, st.data(), c->rows * 4);
        return 0;
    })
    const bool fl = c->bits == GLINT_CODES_E4M3;
    const int lo = -(1 << (width(c->bits) - 1)), hi = (1 << (width(c->bits) - 1)) - 1;
    for (uint64_t i = 0; i < c->rows * c->cols; ++i)
        if (codes[i] < lo || codes[i] > hi || (fl && (codes[i] & 0x7F) == 0x7F)) return fail(dev, "glint_codes_write: code outside the buffer's width");
    GUARD(dev, {
        std::vector<uint8_t> a(c->rows * c->kb, 0);
        for (size_t t = 0; t < c->rows; ++t) {
            const int8_t* src = codes + t * c->cols;
            uint8_t*      dst = a.data() + t * c->kb;
            if (width(c->bits) == 8) memcpy(dst, src, c->cols);
            else
                for (size_t k = 0; k < c->cols; ++k) dst[k / 2] |= (uint8_t) ((src[k] & 0xF) << (4 * (k % 2)));
        }
        const std::vector<float> st(step, step + c->rows);
        dev->up(c->a, a.data(), a.size());
        dev->up(c->step, st.data(), c->rows * 4);
        return 0;
    })
}

// ---- stages ----
}  // extern "C"
// The angle rates of one RoPE setting, in the reference's float arithmetic, kept on the device for
// the life of the model (a model has a few settings).
template <class F> static const float* rope_inv(glint_device* dev, uint64_t n, F rate, double theta, uint32_t angles, uint64_t dim) {
    for (auto& r : dev->rope)
        if (r.n == n && r.dim == dim && r.theta == theta && r.angles == angles) return r.inv;
    std::vector<float> inv(n);
    for (uint64_t i = 0; i < n; ++i) inv[i] = rate(i);
    glint_device::rope_table r{ n, dim, theta, angles, (float*) dev->raw(n * 4) };
    try { dev->up(r.inv, inv.data(), n * 4); } catch (...) { hipFree(r.inv); throw; }
    dev->rope.push_back(r);
    return r.inv;
}

static void prepare_launch(glint_buffer* qkv, const glint_tensor* q_norm, const glint_tensor* k_norm, const float* inv, const int32_t* positions,
                           float pos0, float eps, uint64_t H, uint64_t Hk, uint64_t D, uint64_t rope_dim) {
    const uint64_t T = qkv->rows;
    if (H + Hk <= 256 && rope_dim / 2 <= 256)
        hipLaunchKernelGGL(attn_prepare_row_kernel, dim3((uint32_t) T), dim3(256), 0, 0, qkv->p, (const float*) (q_norm ? q_norm->f : nullptr), (const float*) (k_norm ? k_norm->f : nullptr), inv,
                           positions, pos0, eps, (uint32_t) qkv->cols, (uint32_t) H, (uint32_t) Hk, (uint32_t) D, (uint32_t) rope_dim);
    else
        hipLaunchKernelGGL(attn_prepare_kernel, dim3(grid1(T * (H + Hk))), dim3(256), 0, 0, qkv->p, (const float*) (q_norm ? q_norm->f : nullptr), (const float*) (k_norm ? k_norm->f : nullptr), inv,
                           positions, pos0, eps, (uint32_t) T, (uint32_t) qkv->cols, (uint32_t) H, (uint32_t) Hk, (uint32_t) D, (uint32_t) rope_dim);
}

extern "C" {
static int rows_from(glint_device* dev, const _Float16* table, uint64_t table_rows, const int32_t* ids, uint64_t n, uint64_t d, _Float16* out,
                     const char* who) {
    for (uint64_t i = 0; i < n; ++i)
        if (ids[i] < 0 || (uint64_t) ids[i] >= table_rows) return fail(dev, std::string(who) + ": index out of range");
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "embed/gather");
        int32_t* di = dev->take<int32_t>(n);
        const std::vector<int32_t> hi(ids, ids + n);
        dev->up(di, hi.data(), n * 4);
        hipLaunchKernelGGL(rows_kernel, dim3(grid1(n * d)), dim3(256), 0, 0, table, (const int32_t*) di, out, (uint32_t) n, (uint32_t) d);
        dev->give(di);
        return 0;
    })
}
int glint_embed(glint_device* dev, const glint_tensor* table, const int32_t* ids, uint64_t n, glint_buffer* out) {
    if (!dev || !table || !ids || !out) return fail(dev, "glint_embed: NULL argument");
    NO_F32(dev, "glint_embed", out);
    if (out->rows != n || out->cols != table->cols) return fail(dev, "glint_embed: out must be [n, table.cols]");
    return rows_from(dev, table->h, table->rows, ids, n, table->cols, out->p, "glint_embed");
}
int glint_gather(glint_device* dev, const glint_buffer* x, const int32_t* rows, uint64_t n, glint_buffer* out) {
    if (!dev || !x || !rows || !out) return fail(dev, "glint_gather: NULL argument");
    NO_F32(dev, "glint_gather", x, out);
    if (out->rows != n || out->cols != x->cols) return fail(dev, "glint_gather: out must be [n, x.cols]");
    if (out->p == x->p) return fail(dev, "glint_gather: out may not be x");
    return rows_from(dev, x->p, x->rows, rows, n, x->cols, out->p, "glint_gather");
}

int glint_rmsnorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight, float eps, const glint_buffer* residual, glint_buffer* out) {
    if (!dev || !x || !weight || !out) return fail(dev, "glint_rmsnorm: NULL argument");
    if (weight->rows * weight->cols != x->cols || !weight->f) return fail(dev, "glint_rmsnorm: weight width mismatch");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_rmsnorm: out shape mismatch");
    if (residual && (residual->rows != x->rows || residual->cols != x->cols)) return fail(dev, "glint_rmsnorm: residual shape mismatch");
    if (!x->rows) return 0;
    const int kind = kind_of({ x, residual, out });
    if (kind < 0) return fail(dev, "glint_rmsnorm: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, {
        prof PF(dev, "rmsnorm_f32");
        hipLaunchKernelGGL(glv::rmsnorm32_kernel, dim3(grid1(x->rows)), dim3(256), 0, 0, (const float*) x->f, (const float*) weight->f, eps,
                           residual ? (const float*) residual->f : nullptr, out->f, (int64_t) x->rows, (int) x->cols);
        return 0;
    })
    GUARD(dev, {
        prof PF(dev, "rmsnorm");
        if (x->cols % 8 == 0)
            hipLaunchKernelGGL(rmsnorm_kernel<true>, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, (const float*) weight->f, eps,
                               residual ? (const _Float16*) residual->p : nullptr, out->p, (uint32_t) x->cols);
        else
            hipLaunchKernelGGL(rmsnorm_kernel<false>, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, (const float*) weight->f, eps,
                               residual ? (const _Float16*) residual->p : nullptr, out->p, (uint32_t) x->cols);
        return 0;
    })
}

int glint_quantize(glint_device* dev, const glint_buffer* x, const glint_quant* q, glint_codes* out) {
    if (!dev || !x || !q || !out) return fail(dev, "glint_quantize: NULL argument");
    NO_F32(dev, "glint_quantize", x);
    if (x->cols != q->cols) return fail(dev, "glint_quantize: quantizer width mismatch");
    if (out->cols != x->cols || out->rows != x->rows || out->bits != q->bits) return fail(dev, "glint_quantize: out shape or width mismatch");
    if (!x->rows) return 0;
    GUARD(dev, {
        prof PF(dev, "quantize");
        if (out->half)
            hipLaunchKernelGGL(quantize_half_kernel, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, out->a, out->step, (uint32_t) x->cols, (uint32_t) out->kb);
        else if (q->bits == GLINT_CODES_NVFP4)
            hipLaunchKernelGGL(quantize_nvfp4_kernel, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, out->a, out->scales, out->step,
                               (uint32_t) x->cols, (uint32_t) out->kb);
        else if (q->bits == GLINT_CODES_E4M3)
            hipLaunchKernelGGL(quantize_e4m3_kernel, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, out->a, out->step, (uint32_t) x->cols,
                               (uint32_t) out->kb);
        else if (q->bits == 8)
            hipLaunchKernelGGL(quantize_kernel<8>, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, (const int8_t*) q->signs, q->alpha,
                               out->a, out->step, (uint32_t) x->cols, (uint32_t) out->kb);
        else
            hipLaunchKernelGGL(quantize_kernel<4>, dim3((uint32_t) x->rows), dim3(256), 0, 0, (const _Float16*) x->p, (const int8_t*) q->signs, q->alpha,
                               out->a, out->step, (uint32_t) x->cols, (uint32_t) out->kb);
        return 0;
    })
}

static int gemm_check(glint_device* dev, const glint_codes* a, const glint_weight* w, const char* who) {
    if (!dev || !a || !w) return fail(dev, std::string(who) + ": NULL argument");
    if (a->cols != w->cols) return fail(dev, std::string(who) + ": activation width does not match the weight");
    if (a->bits != w->bits && !(w->bits == 4 && a->bits == 8))
        return fail(dev, std::string(who) + ": this device multiplies weights x activations of 8 x 8, 4 x 8, 4 x 4, E4M3 x E4M3 and NVFP4 x NVFP4 only");
    return 0;
}
extern "C++" template <Out OUT> static void gemm_launch(const glint_codes* a, const glint_weight* w, void* y, size_t stride) {
    const dim3 grid((uint32_t) ((a->rows + kBM - 1) / kBM), (uint32_t) (w->prows / kBN));
    if constexpr (OUT == Out::f16)
        if (a->bits == GLINT_CODES_NVFP4 || a->half) {
            hipLaunchKernelGGL((gemm_kernel<Op::f16, OUT>), grid, dim3(256), 0, 0, (const uint8_t*) a->a, (const uint8_t*) w->w, y, (const float*) a->step,
                               (const float*) w->scale, (uint32_t) a->rows, (uint32_t) w->kb, (uint32_t) w->rows, (uint32_t) a->kb, (uint32_t) stride);
            return;
        }
    if constexpr (OUT == Out::f16)
        if (w->power) {
            hipLaunchKernelGGL((gemm_kernel<Op::e4m3b, OUT>), grid, dim3(256), 0, 0, (const uint8_t*) a->a, (const uint8_t*) w->w, y, (const float*) a->step,
                               (const float*) w->scale, (uint32_t) a->rows, (uint32_t) w->kb, (uint32_t) w->rows, (uint32_t) a->kb, (uint32_t) stride, (const uint8_t*) w->power);
            return;
        }
    if constexpr (OUT == Out::f16)
        if (a->bits == GLINT_CODES_E4M3) {
            hipLaunchKernelGGL((gemm_kernel<Op::e4m3, OUT>), grid, dim3(256), 0, 0, (const uint8_t*) a->a, (const uint8_t*) w->w, y, (const float*) a->step,
                               (const float*) w->scale, (uint32_t) a->rows, (uint32_t) w->kb, (uint32_t) w->rows, (uint32_t) a->kb, (uint32_t) stride);
            return;
        }
    if (w->bits == 4 && w->half != (a->bits == 8)) {  // once a weight, at its first product
        const uint64_t n = w->prows * w->kb / kUnit;
        hipLaunchKernelGGL(relay_kernel, dim3((uint32_t) ((n * 64 + 255) / 256)), dim3(256), 0, 0, w->w, n, (int) (a->bits == 8));
        w->half = a->bits == 8;
    }
    if (w->bits == 4 && a->bits == 8)
        hipLaunchKernelGGL((gemm_kernel<Op::s4s8, OUT>), grid, dim3(256), 0, 0, (const uint8_t*) a->a, (const uint8_t*) w->w, y, (const float*) a->step,
                           (const float*) w->scale, (uint32_t) a->rows, (uint32_t) a->kb, (uint32_t) w->rows, (uint32_t) a->kb, (uint32_t) stride);
    else if (a->bits == 8)
        hipLaunchKernelGGL((gemm_kernel<Op::s8, OUT>), grid, dim3(256), 0, 0, (const uint8_t*) a->a, (const uint8_t*) w->w, y, (const float*) a->step,
                           (const float*) w->scale, (uint32_t) a->rows, (uint32_t) w->kb, (uint32_t) w->rows, (uint32_t) a->kb, (uint32_t) stride);
    else
        hipLaunchKernelGGL((gemm_kernel<Op::s4, OUT>), grid, dim3(256), 0, 0, (const uint8_t*) a->a, (const uint8_t*) w->w, y, (const float*) a->step,
                           (const float*) w->scale, (uint32_t) a->rows, (uint32_t) w->kb, (uint32_t) w->rows, (uint32_t) a->kb, (uint32_t) stride);
}
int glint_gemm(glint_device* dev, const glint_codes* a, const glint_weight* w, glint_buffer* out) {
    if (gemm_check(dev, a, w, "glint_gemm")) return -1;
    NO_F32(dev, "glint_gemm", out);
    if (!out || out->rows != a->rows || out->cols != w->rows) return fail(dev, "glint_gemm: out must be [a.rows, w.rows]");
    if (!a->rows) return 0;
    GUARD(dev, {
        char pname[64] = "gemm";
        if (dev->profile) {
            const std::string kind = w->bits == GLINT_CODES_E4M3 ? "e4m3" : w->bits == GLINT_CODES_NVFP4 ? "nvfp4" : "w" + std::to_string(w->bits) + "a" + std::to_string(a->bits);
            snprintf(pname, sizeof(pname), "gemm_%s_%llux%llu", kind.c_str(), (unsigned long long) w->rows, (unsigned long long) w->cols);
        }
        prof PF(dev, pname);
        gemm_launch<Out::f16>(a, w, out->p, w->rows);
        return 0;
    })
}
int glint_gemm_i32(glint_device* dev, const glint_codes* a, const glint_weight* w, int32_t* out) {
    if (gemm_check(dev, a, w, "glint_gemm_i32")) return -1;
    if (float_codes(a->bits)) return fail(dev, "glint_gemm_i32: float codes have no integer sums");
    if (!out) return fail(dev, "glint_gemm_i32: NULL out");
    if (!a->rows) return 0;
    GUARD(dev, {
        const size_t n = (size_t) a->rows * w->rows;
        int32_t* y = dev->take<int32_t>(n);
        gemm_launch<Out::i32>(a, w, y, w->rows);
        try { dev->down(out, y, n * 4); } catch (...) { dev->give(y); throw; }
        dev->give(y);
        return 0;
    })
}

int glint_swiglu(glint_device* dev, const glint_buffer* ab, glint_buffer* out) {
    if (!dev || !ab || !out) return fail(dev, "glint_swiglu: NULL argument");
    if (ab->cols != 2 * out->cols || ab->rows != out->rows) return fail(dev, "glint_swiglu: out must be [T, ab.cols / 2]");
    if (!ab->rows) return 0;
    const int kind = kind_of({ ab, out });
    if (kind < 0) return fail(dev, "glint_swiglu: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, {
        prof PF(dev, "swiglu_f32");
        hipLaunchKernelGGL(glv::swiglu32_kernel, dim3(grid1(out->rows * out->cols)), dim3(256), 0, 0, (const float*) ab->f, out->f, (int64_t) out->rows,
                           (int) out->cols);
        return 0;
    })
    GUARD(dev, {
        prof PF(dev, "swiglu");
        hipLaunchKernelGGL(swiglu_kernel, dim3(grid1(out->rows * out->cols)), dim3(256), 0, 0, (const _Float16*) ab->p, out->p, (uint32_t) out->rows,
                           (uint32_t) out->cols);
        return 0;
    })
}

// The float32 product (bias: its float32 copy, its fp16 values, or neither).
static void linear_wide(glint_device* dev, const glint_buffer* x, const glint_tensor* w, const glint_tensor* bias, glint_buffer* out) {
    char pname[64] = "linear_f32";
    if (dev->profile) snprintf(pname, sizeof(pname), "linear_f32_%llux%llu", (unsigned long long) w->rows, (unsigned long long) w->cols);
    prof PF(dev, pname);
    const dim3 grid((uint32_t) ((w->rows + glv::LIN_TILE - 1) / glv::LIN_TILE), (uint32_t) ((x->rows + glv::LIN_TILE - 1) / glv::LIN_TILE));
    hipLaunchKernelGGL(glv::linear32_kernel, grid, dim3(256), 0, 0, (const float*) x->f, (const _Float16*) w->h, bias ? (const float*) bias->f : nullptr,
                       bias ? (const _Float16*) bias->h : nullptr, out->f, (int) x->rows, (int) x->cols, (int) w->rows);
}

int glint_linear(glint_device* dev, const glint_buffer* x, const glint_tensor* w, glint_buffer* out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    if (w->cols != x->cols || out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear: shape mismatch");
    if (!x->rows) return 0;
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_linear: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, { linear_wide(dev, x, w, nullptr, out); return 0; })
    GUARD(dev, {
        prof PF(dev, "linear");
        hipLaunchKernelGGL(linear_kernel, dim3(grid1(x->rows * w->rows)), dim3(256), 0, 0, (const _Float16*) x->p, (const _Float16*) w->h,
                           (const float*) nullptr, out->p, (uint32_t) x->rows, (uint32_t) x->cols, (uint32_t) w->rows);
        return 0;
    })
}

int glint_conv_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    const int kind = kind_of({ bcx, out });
    if (kind < 0) return fail(dev, "glint_conv_gate: float32 and float16 buffers in one call");
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows || kernel->cols < 1 || !kernel->f)
        return fail(dev, "glint_conv_gate: shape mismatch");
    if (!bcx->rows) return 0;
    GUARD(dev, {
        prof PF(dev, kind ? "conv_gate_f32" : "conv_gate");
        if (kind) hipLaunchKernelGGL(glv::conv_gate32_kernel, dim3(grid1(out->rows * out->cols)), dim3(256), 0, 0, (const float*) bcx->f, (const float*) kernel->f,
                                     out->f, (int64_t) out->rows, (int) out->cols, (int) kernel->cols);
        else hipLaunchKernelGGL(conv_gate_kernel, dim3(grid1(out->rows * out->cols)), dim3(256), 0, 0, (const _Float16*) bcx->p, (const float*) kernel->f,
                           out->p, (uint32_t) out->rows, (uint32_t) out->cols, (uint32_t) kernel->cols);
        return 0;
    })
}

int glint_attention_prepare(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm,
                            float eps, double rope_theta, uint32_t rope_angles, uint64_t pos0) {
    if (!dev || !qkv || !s || !q_norm || !k_norm) return fail(dev, "glint_attention_prepare: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hd = D / 2, T = qkv->rows;
    if (!D || D % 2 || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f)
        return fail(dev, "glint_attention_prepare: norm width mismatch");
    if (rope_angles > hd) return fail(dev, "glint_attention_prepare: rope_angles exceeds head_dim / 2");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        const float* inv = rope_inv(dev, hd, [&](uint64_t i) { return i < rope_angles ? 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) D) : 0.0f; },
                                    rope_theta, rope_angles, D);
        if (qkv->f) hipLaunchKernelGGL(glv::attn_prepare32_kernel, dim3(grid1(T * (H + Hk))), dim3(256), 0, 0, qkv->f, (const float*) q_norm->f, (const float*) k_norm->f, inv,
                                       (float) pos0, eps, (int64_t) T, (int) qkv->cols, (int) H, (int) Hk, (int) D);
        else prepare_launch(qkv, q_norm, k_norm, inv, nullptr, (float) pos0, eps, H, Hk, D, D);
        return 0;
    })
}

// The first row of every row's sequence and one past its last (sequences are contiguous runs of one id).
static void spans_of(const int32_t* group, uint64_t T, int32_t* first, int32_t* end) {
    for (uint64_t t = 0; t < T; ++t) first[t] = t && group[t] == group[t - 1] ? first[t - 1] : (int32_t) t;
    for (uint64_t t = T; t-- > 0;) end[t] = t + 1 < T && group[t] == group[t + 1] ? end[t + 1] : (int32_t) t + 1;
}
int glint_attention(glint_device* dev, const glint_buffer* qkv, const glint_buffer* gate, const glint_attn_shape* s, const glint_mask* mask, uint64_t q0,
                    uint64_t nq, glint_buffer* out) {
    if (!dev || !qkv || !s || !mask || !out) return fail(dev, "glint_attention: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, T = qkv->rows;
    if (!D || !Hk || H % Hk || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention: qkv shape mismatch");
    if (out->rows != T || out->cols != H * D) return fail(dev, "glint_attention: out must be [T, heads * head_dim]");
    if (gate && (gate->rows != T || gate->cols != H)) return fail(dev, "glint_attention: gate must be [T, heads]");
    if (q0 + nq > T) return fail(dev, "glint_attention: query rows out of range");
    if (mask->kind == GLINT_MASK_SET) { if (!mask->group) return fail(dev, "glint_attention: set mask needs group ids"); }
    else if (mask->kind == GLINT_MASK_WINDOW) { if (!mask->window) return fail(dev, "glint_attention: window must be at least 1"); }
    else if (mask->kind == GLINT_MASK_BRANCH) { if (mask->state_len < T && !mask->group) return fail(dev, "glint_attention: branch mask needs group ids"); }
    else if (mask->kind != GLINT_MASK_NEAR) return fail(dev, "glint_attention: unknown mask kind");
    if (!nq) return 0;
    const int kind = kind_of({ qkv, gate, out });
    if (kind < 0) return fail(dev, "glint_attention: float32 and float16 buffers in one call");
    if (kind) {
        if ((mask->kind != GLINT_MASK_SET && mask->kind != GLINT_MASK_WINDOW) || gate)
            return fail(dev, "glint_attention: float32 buffers are taken under the set and window masks without a gate only");
        if (mask->kind == GLINT_MASK_WINDOW) {
            if (D > (uint64_t) glv::WIN_MAX_D) return fail(dev, "glint_attention: a head wider than 256 is not taken in float32 buffers under the window mask");
            GUARD(dev, {
                prof PF(dev, "attention_window_f32");
                hipLaunchKernelGGL(glv::attn_window32_kernel, dim3(grid1(nq * H)), dim3(256), 0, 0, (const float*) qkv->f, out->f, (int64_t) q0, (int64_t) nq, (int) qkv->cols,
                                   (int) H, (int) Hk, (int) D, mask->window);
                return 0;
            })
        }
        GUARD(dev, {
            prof PF(dev, "attention_f32");
            // a head at a time: scores of a range of queries against every key, their softmax, the sum of the values
            const uint64_t step = std::max<uint64_t>(1, std::min<uint64_t>(nq, ((uint64_t) 256 << 20) / (4 * T)));
            int32_t* gd = dev->take<int32_t>(T);
            float*   sc = nullptr;
            try {
                dev->up(gd, mask->group, T * 4);
                sc = dev->take<float>(step * T);
            } catch (...) { dev->give(gd); throw; }
            const int64_t cols = (int64_t) qkv->cols;
            const int     sl = (int) std::min<uint64_t>(mask->state_len, T);
            const float   scale = 1.0f / std::sqrt((float) D);
            for (uint64_t a0 = q0; a0 < q0 + nq; a0 += step) {
                const int n = (int) std::min<uint64_t>(step, q0 + nq - a0);
                for (uint64_t h = 0; h < H; ++h) {
                    const uint64_t kvh = h / (H / Hk);
                    const float* q = qkv->f + a0 * cols + h * D;
                    const float* k = qkv->f + (H + kvh) * D;
                    const float* v = qkv->f + (H + Hk + kvh) * D;
                    hipLaunchKernelGGL(glv::gemm32_kernel, dim3((uint32_t) ((T + 63) / 64), (uint32_t) ((n + 63) / 64)), dim3(256), 0, 0, q, cols, k, cols, 1, sc,
                                       (int64_t) T, n, (int) T, (int) D);
                    hipLaunchKernelGGL(glv::softmax32_kernel, dim3((uint32_t) n), dim3(256), 0, 0, sc, (const int32_t*) gd, (int) T, (int) a0, sl, scale);
                    hipLaunchKernelGGL(glv::gemm32_kernel, dim3((uint32_t) ((D + 63) / 64), (uint32_t) ((n + 63) / 64)), dim3(256), 0, 0, (const float*) sc, (int64_t) T, v,
                                       cols, 0, out->f + a0 * out->cols + h * D, (int64_t) out->cols, n, (int) D, (int) T);
                }
            }
            dev->give(gd); dev->give(sc);  // in order on the stream: still ours until the kernels have run
            return 0;
        })
    }
    GUARD(dev, {
        prof PF(dev, "attention");
        const uint64_t nb = (T + 15) / 16;
        AttnArgs a{};
        a.qkv = qkv->p; a.gate = gate ? gate->p : nullptr; a.out = out->p;
        a.T = (uint32_t) T; a.cols = (uint32_t) qkv->cols; a.H = (uint32_t) H; a.Hk = (uint32_t) Hk; a.D = (uint32_t) D;
        a.q0 = (uint32_t) q0; a.nq = (uint32_t) nq; a.nb = (uint32_t) nb;
        // a branch mask with no rows after the state is plain causal attention
        const bool branch = mask->kind == GLINT_MASK_BRANCH && mask->state_len < T;
        const bool near = mask->kind == GLINT_MASK_NEAR;
        a.mask = mask->kind == GLINT_MASK_SET ? 1u : branch ? 2u : near ? 3u : 0u;
        a.window = mask->kind == GLINT_MASK_WINDOW ? mask->window : near ? (uint32_t) std::min<uint64_t>(mask->window, T) : 0xffffffffu;
        a.state_len = near ? 0u : (uint32_t) std::min<uint64_t>(mask->state_len, T);
        const std::vector<int32_t> one(near && !mask->group ? T : 0, 0);  // no ids: all rows are one sequence
        const int32_t* ids = one.empty() ? mask->group : one.data();
        a.sscale = (float) (1.4426950408889634 / std::sqrt((double) D));
        if (a.mask) {  // uploaded once per request: the same ids come with every set-mask layer
            if (dev->group_host.size() != T || memcmp(dev->group_host.data(), ids, T * 4) != 0) {
                dev->group_host.assign(ids, ids + T);
                std::vector<int32_t> gp(3 * nb * 16, 0);  // the ids, then each row's sequence as rows (the near mask's)
                memcpy(gp.data(), ids, T * 4);
                spans_of(ids, T, &gp[nb * 16], &gp[2 * nb * 16]);
                if (dev->group_cap < gp.size()) {
                    dev->raw_free(dev->group_dev); dev->group_dev = nullptr; dev->group_cap = 0;
                    dev->group_dev = (int32_t*) dev->raw(gp.size() * 4);
                    dev->group_cap = gp.size();
                }
                dev->up(dev->group_dev, gp.data(), gp.size() * 4);
            }
            a.group = dev->group_dev;
        }
        const uint64_t ns = D / 16;
        if (D % 16 == 0 && (ns == 1 || ns == 2 || ns == 4 || ns == 8 || ns == 16)) {
            // K and V as WMMA operands, laid out on every call (cheap beside the products; a host
            // that splits a layer into many small query ranges pays it once per range)
            const size_t n = Hk * nb * ns * 256;
            _Float16* kf = dev->take<_Float16>(n);
            _Float16* vf = nullptr;
            try { vf = dev->take<_Float16>(n); } catch (...) { dev->give(kf); throw; }
            hipLaunchKernelGGL(attn_pack_kernel, dim3(grid1(n / 8)), dim3(256), 0, 0, (const _Float16*) qkv->p, kf, vf, a.T, a.cols, a.H, a.Hk, a.D, a.nb);
            a.kf = kf; a.vf = vf;
            const dim3 grid(grid1(((nq + 15) / 16) * H, 8));
            switch (ns) {
                case 1: hipLaunchKernelGGL(attn_kernel<1>, grid, dim3(256), 0, 0, a); break;
                case 2: hipLaunchKernelGGL(attn_kernel<2>, grid, dim3(256), 0, 0, a); break;
                case 4: hipLaunchKernelGGL(attn_kernel<4>, grid, dim3(256), 0, 0, a); break;
                case 16: hipLaunchKernelGGL(attn_kernel<16>, grid, dim3(256), 0, 0, a); break;
                default: hipLaunchKernelGGL(attn_kernel<8>, grid, dim3(256), 0, 0, a); break;
            }
            dev->give(kf); dev->give(vf);  // in order on the stream: still ours until the kernel has run
        } else {
            hipLaunchKernelGGL(attn_scalar_kernel, dim3(grid1(nq * H * ((D + 7) / 8))), dim3(256), 0, 0, a);
        }
        return 0;
    })
}

int glint_head(glint_device* dev, const glint_buffer* x, const glint_tensor* table, const int32_t* token_ids, uint64_t n_tokens, float* out) {
    if (!dev || !x || !table || !token_ids || !out) return fail(dev, "glint_head: NULL argument");
    NO_F32(dev, "glint_head", x);
    if (x->cols != table->cols) return fail(dev, "glint_head: width mismatch");
    for (uint64_t j = 0; j < n_tokens; ++j)
        if (token_ids[j] < 0 || (uint64_t) token_ids[j] >= table->rows) return fail(dev, "glint_head: token id out of range");
    GUARD(dev, {
        prof_report(dev, x->rows);
        const size_t n = x->rows * n_tokens;
        if (!n) { ck(hipDeviceSynchronize(), "sync"); return 0; }
        const std::vector<int32_t> hi(token_ids, token_ids + n_tokens);
        int32_t* di = dev->take<int32_t>(n_tokens);
        float*   dout = nullptr;
        try { dout = dev->take<float>(n); } catch (...) { dev->give(di); throw; }
        try {
            dev->up(di, hi.data(), n_tokens * 4);
            hipLaunchKernelGGL(head_kernel, dim3(grid1(n)), dim3(256), 0, 0, (const _Float16*) x->p, (const _Float16*) table->h, (const int32_t*) di, dout,
                               (uint32_t) x->rows, (uint32_t) n_tokens, (uint32_t) x->cols);
            dev->down(out, dout, n * 4);
            ck(hipGetLastError(), "device error");
        } catch (...) { dev->give(di); dev->give(dout); throw; }
        dev->give(di); dev->give(dout);
        return 0;
    })
}

// ---- feature level 2 ----
int glint_get_features(glint_device* dev, glint_features* f) {
    if (!dev || !f) return fail(dev, "glint_get_features: NULL argument");
    if (f->struct_size < 2 * sizeof(uint32_t)) return fail(dev, "glint_get_features: struct_size too small");
    glint_features mine{};
    mine.struct_size = std::min<uint32_t>(f->struct_size, sizeof(glint_features));
    mine.feature_level = GLINT_ABI_FEATURE_LEVEL_ENCODER;
    mine.ops = GLINT_OP_ADD | GLINT_OP_LINEAR_BIAS | GLINT_OP_ATTENTION_ROPE | GLINT_OP_GATE | GLINT_OP_GDN | GLINT_OP_POINTER_HEAD |
               GLINT_OP_MASK_BRANCH | GLINT_OP_GDN_BRANCH | GLINT_OP_SCATTER | GLINT_OP_LAYERNORM | GLINT_OP_GELU | GLINT_OP_MERGE_ROWS |
               GLINT_OP_CONV2D_GATE | GLINT_OP_ATTENTION_AXIAL | GLINT_OP_CONV_BRANCH | GLINT_OP_ATTENTION_TABLE |
               GLINT_OP_ACTIVATE | GLINT_OP_MASK_NEAR | GLINT_OP_ROPE_NO_NORM |
               GLINT_OP_CONV2D_DEPTHWISE | GLINT_OP_SILU |
               GLINT_OP_GELU_TANH | GLINT_OP_ATTENTION_AXES;
    mine.block_kinds = (1ull << GLINT_BLOCK_CONV) | (1ull << GLINT_BLOCK_ATTENTION) | (1ull << GLINT_BLOCK_FFN) | (1ull << GLINT_BLOCK_GDN) |
                       (1ull << GLINT_BLOCK_GATED_ATTENTION) | (1ull << GLINT_BLOCK_CONV_BRANCH) |
                       (1ull << GLINT_BLOCK_PLAIN_ATTENTION) | (1ull << GLINT_BLOCK_ENCODER_ATTENTION) | (1ull << GLINT_BLOCK_ENCODER_FFN);
    // no graph level, so neither whole forward (pointer head, vision features)
    mine.flags = GLINT_FEATURE_PRENORM | GLINT_FEATURE_BRANCH | GLINT_FEATURE_BUFFER_F32 | GLINT_FEATURE_FULL_ATTENTION | GLINT_FEATURE_UNGATED |
                 GLINT_FEATURE_CAUSAL_F32 | GLINT_FEATURE_FLOAT_CODES;
    memcpy(f, &mine, mine.struct_size);
    return 0;
}

int glint_add(glint_device* dev, const glint_buffer* a, const glint_buffer* b, glint_buffer* out) {
    if (!dev || !a || !b || !out) return fail(dev, "glint_add: NULL argument");
    if (b->rows != a->rows || b->cols != a->cols || out->rows != a->rows || out->cols != a->cols) return fail(dev, "glint_add: shape mismatch");
    const size_t n = a->rows * a->cols;
    if (!n) return 0;
    const int kind = kind_of({ a, b, out });
    if (kind < 0) return fail(dev, "glint_add: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, {
        prof PF(dev, "add_f32");
        hipLaunchKernelGGL(glv::add32_kernel, dim3(grid1(n)), dim3(256), 0, 0, (const float*) a->f, (const float*) b->f, out->f, (int64_t) n);
        return 0;
    })
    GUARD(dev, {
        prof PF(dev, "add");
        hipLaunchKernelGGL(add_kernel, dim3(grid1(n)), dim3(256), 0, 0, (const _Float16*) a->p, (const _Float16*) b->p, out->p, n);
        return 0;
    })
}

int glint_gate(glint_device* dev, const glint_buffer* x, const glint_buffer* gate, glint_buffer* out) {
    if (!dev || !x || !gate || !out) return fail(dev, "glint_gate: NULL argument");
    NO_F32(dev, "glint_gate", x, gate, out);
    if (gate->rows != x->rows || gate->cols != x->cols || out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gate: shape mismatch");
    const size_t n = x->rows * x->cols;
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "gate");
        hipLaunchKernelGGL(gate_kernel, dim3(grid1(n)), dim3(256), 0, 0, (const _Float16*) x->p, (const _Float16*) gate->p, out->p, n);
        return 0;
    })
}

int glint_linear_bias(glint_device* dev, const glint_buffer* x, const glint_tensor* w, const glint_tensor* bias, glint_buffer* out) {
    if (!dev || !x || !w || !bias || !out) return fail(dev, "glint_linear_bias: NULL argument");
    if (w->cols != x->cols || out->rows != x->rows || out->cols != w->rows || bias->rows * bias->cols != w->rows || !bias->f)
        return fail(dev, "glint_linear_bias: shape mismatch");
    if (!x->rows) return 0;
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_linear_bias: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, { linear_wide(dev, x, w, bias, out); return 0; })
    GUARD(dev, {
        prof PF(dev, "linear");
        hipLaunchKernelGGL(linear_kernel, dim3(grid1(x->rows * w->rows)), dim3(256), 0, 0, (const _Float16*) x->p, (const _Float16*) w->h,
                           (const float*) bias->f, out->p, (uint32_t) x->rows, (uint32_t) x->cols, (uint32_t) w->rows);
        return 0;
    })
}

// ---- feature level 3: the vision path (kernels in ../glint_vision_gpu.h) ----
int glint_scatter(glint_device* dev, const glint_buffer* src, const int32_t* rows, uint64_t n, glint_buffer* dst) {
    if (!dev || !src || !dst || (!rows && n)) return fail(dev, "glint_scatter: NULL argument");
    if (src->rows != n || src->cols != dst->cols) return fail(dev, "glint_scatter: src must be [n, dst.cols]");
    for (uint64_t r = 0; r < n; ++r)
        if (rows[r] < 0 || (uint64_t) rows[r] >= dst->rows) return fail(dev, "glint_scatter: row out of range");
    if (dst->f && !src->f) return fail(dev, "glint_scatter: float16 rows are not scattered into a float32 buffer");
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "scatter");
        int32_t* di = dev->take<int32_t>(n);
        const std::vector<int32_t> hi(rows, rows + n);
        try { dev->up(di, hi.data(), n * 4); } catch (...) { dev->give(di); throw; }
        const dim3 grid(grid1(n * src->cols));
        const int64_t nn = (int64_t) n; const int d = (int) src->cols;
        if (src->f && dst->f) hipLaunchKernelGGL((glv::scatter_kernel<float, float>), grid, dim3(256), 0, 0, (const float*) src->f, (const int32_t*) di, dst->f, nn, d);
        else if (src->f) hipLaunchKernelGGL((glv::scatter_kernel<float, _Float16>), grid, dim3(256), 0, 0, (const float*) src->f, (const int32_t*) di, dst->p, nn, d);
        else hipLaunchKernelGGL((glv::scatter_kernel<_Float16, _Float16>), grid, dim3(256), 0, 0, (const _Float16*) src->p, (const int32_t*) di, dst->p, nn, d);
        dev->give(di);
        return 0;
    })
}

int glint_layernorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight, const glint_tensor* bias, float eps, glint_buffer* out) {
    if (!dev || !x || !weight || !bias || !out) return fail(dev, "glint_layernorm: NULL argument");
    const uint64_t d = x->cols;
    if (weight->rows * weight->cols != d || bias->rows * bias->cols != d || !weight->f || !bias->f) return fail(dev, "glint_layernorm: weight and bias must be [1, cols]");
    if (out->rows != x->rows || out->cols != d) return fail(dev, "glint_layernorm: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_layernorm: float32 and float16 buffers in one call");
    if (!x->rows) return 0;
    GUARD(dev, {
        prof PF(dev, "layernorm");
        const dim3 grid(grid1(x->rows));
        if (kind) hipLaunchKernelGGL(glv::layernorm_kernel<float>, grid, dim3(256), 0, 0, (const float*) x->f, (const float*) weight->f, (const float*) bias->f, eps, out->f, (int64_t) x->rows, (int) d);
        else hipLaunchKernelGGL(glv::layernorm_kernel<_Float16>, grid, dim3(256), 0, 0, (const _Float16*) x->p, (const float*) weight->f, (const float*) bias->f, eps, out->p, (int64_t) x->rows, (int) d);
        return 0;
    })
}

int glint_gelu(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gelu: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_gelu: float32 and float16 buffers in one call");
    const int64_t n = (int64_t) (x->rows * x->cols);
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "gelu");
        if (kind) hipLaunchKernelGGL(glv::gelu_kernel<float>, dim3(grid1(n)), dim3(256), 0, 0, (const float*) x->f, out->f, n);
        else hipLaunchKernelGGL(glv::gelu_kernel<_Float16>, dim3(grid1(n)), dim3(256), 0, 0, (const _Float16*) x->p, out->p, n);
        return 0;
    })
}

int glint_merge_rows(glint_device* dev, const glint_buffer* x, uint32_t n, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_merge_rows: NULL argument");
    if (n == 0 || x->rows % n) return fail(dev, "glint_merge_rows: x.rows must be a multiple of n");
    if (out == x || out->rows != x->rows / n || out->cols != x->cols * n) return fail(dev, "glint_merge_rows: out must be [x.rows / n, x.cols * n]");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_merge_rows: float32 and float16 buffers in one call");
    const int64_t nn = (int64_t) (x->rows * x->cols);
    if (!nn) return 0;
    GUARD(dev, {
        prof PF(dev, "merge_rows");
        // rows are contiguous in both layouts: the values in order
        if (kind) hipLaunchKernelGGL(glv::copy_kernel<float>, dim3(grid1(nn)), dim3(256), 0, 0, (const float*) x->f, out->f, nn);
        else hipLaunchKernelGGL(glv::copy_kernel<_Float16>, dim3(grid1(nn)), dim3(256), 0, 0, (const _Float16*) x->p, out->p, nn);
        return 0;
    })
}

int glint_conv2d_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, const glint_grid* grid, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !grid || !out) return fail(dev, "glint_conv2d_gate: NULL argument");
    const uint64_t H = grid->height, W = grid->width, m = grid->merge, T = bcx->rows, C = kernel->rows;
    if (m == 0 || H % m || W % m || H * W != T) return fail(dev, "glint_conv2d_gate: the grid must be height x width == rows, both multiples of merge");
    if (bcx->cols != 3 * C) return fail(dev, "glint_conv2d_gate: bcx must be [T, 3 * kernel.rows]");
    uint64_t K = 1;
    while (K * K < kernel->cols) K += 2;
    if (K * K != kernel->cols) return fail(dev, "glint_conv2d_gate: kernel must be [C, K * K] with K odd");
    if (out == bcx || out->rows != T || out->cols != C) return fail(dev, "glint_conv2d_gate: out must be [T, C] and not bcx");
    const int kind = kind_of({ bcx, out });
    if (kind < 0) return fail(dev, "glint_conv2d_gate: float32 and float16 buffers in one call");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "conv2d_gate");
        const dim3 g(grid1(T * C));
        if (kind) hipLaunchKernelGGL(glv::conv2d_gate_kernel<float>, g, dim3(256), 0, 0, (const float*) bcx->f, (const float*) kernel->f, (const _Float16*) kernel->h, out->f, (int) H, (int) W, (int) m, (int) C, (int) K);
        else hipLaunchKernelGGL(glv::conv2d_gate_kernel<_Float16>, g, dim3(256), 0, 0, (const _Float16*) bcx->p, (const float*) kernel->f, (const _Float16*) kernel->h, out->p, (int) H, (int) W, (int) m, (int) C, (int) K);
        return 0;
    })
}

int glint_attention_prepare_axial(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm,
                                  float eps, double rope_theta, const int32_t* pos_y, const int32_t* pos_x) {
    if (!dev || !qkv || !s || !pos_y || !pos_x) return fail(dev, "glint_attention_prepare_axial: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hd = D / 2, quarter = D / 4, T = qkv->rows;
    if (D == 0 || D % 4) return fail(dev, "glint_attention_prepare_axial: head_dim must be a multiple of 4");
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_axial: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if ((q_norm && (q_norm->rows * q_norm->cols != D || !q_norm->f)) || (k_norm && (k_norm->rows * k_norm->cols != D || !k_norm->f)))
        return fail(dev, "glint_attention_prepare_axial: norm width mismatch");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare_axial");
        // the angle rates in the reference's float arithmetic, kept for the life of the device
        const float* inv = nullptr;
        for (auto& r : dev->axial)
            if (r.quarter == quarter && r.theta == rope_theta) inv = r.inv;
        if (!inv) {
            std::vector<float> v(quarter);
            for (uint64_t i = 0; i < quarter; ++i) v[i] = 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) hd);
            glint_device::axial_table r{ quarter, rope_theta, (float*) dev->raw(quarter * 4) };
            try { dev->up(r.inv, v.data(), quarter * 4); } catch (...) { hipFree(r.inv); throw; }
            dev->axial.push_back(r);
            inv = r.inv;
        }
        int32_t* dy = dev->take<int32_t>(T);
        int32_t* dx = nullptr;
        try {
            dx = dev->take<int32_t>(T);
            const std::vector<int32_t> hy(pos_y, pos_y + T), hx(pos_x, pos_x + T);
            dev->up(dy, hy.data(), T * 4);
            dev->up(dx, hx.data(), T * 4);
        } catch (...) { dev->give(dy); dev->give(dx); throw; }
        const float* qn = q_norm ? q_norm->f : nullptr;
        const float* kn = k_norm ? k_norm->f : nullptr;
        const dim3 g(grid1(T * (H + Hk)));
        if (qkv->f) hipLaunchKernelGGL(glv::attn_prepare_axial_kernel<float>, g, dim3(256), 0, 0, qkv->f, qn, kn, inv, (const int32_t*) dy, (const int32_t*) dx, eps, (int64_t) T, (int) qkv->cols, (int) H, (int) Hk, (int) D);
        else hipLaunchKernelGGL(glv::attn_prepare_axial_kernel<_Float16>, g, dim3(256), 0, 0, qkv->p, qn, kn, inv, (const int32_t*) dy, (const int32_t*) dx, eps, (int64_t) T, (int) qkv->cols, (int) H, (int) Hk, (int) D);
        dev->give(dy); dev->give(dx);  // in order on the stream: still ours until the kernel has run
        return 0;
    })
}

int glint_graph_run_features(glint_device* dev, const glint_graph*, const glint_forward_request*, const glint_buffer*, const int32_t*, uint64_t, float*) {
    return fail(dev, "glint_graph_run_features: the HIP backend serves at the block level; whole-forward is not implemented");
}

// positions on the device (NULL: pos0 + t)
static int prepare_rope(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                        double rope_theta, uint32_t rope_dim, const int32_t* positions, uint64_t pos0) {
    if (!dev || !qkv || !s || !q_norm != !k_norm) return fail(dev, "glint_attention_prepare_rope: NULL argument");
    NO_F32(dev, "glint_attention_prepare_rope", qkv);
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, T = qkv->rows;
    if (!D || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_rope: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm && (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f))
        return fail(dev, "glint_attention_prepare_rope: norm width mismatch");
    if (rope_dim % 2 || rope_dim > D) return fail(dev, "glint_attention_prepare_rope: rope_dim must be even and at most head_dim");
    if (!T || (!q_norm && !rope_dim)) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        const float* inv = rope_inv(dev, rope_dim / 2, [&](uint64_t i) { return 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) rope_dim); },
                                    rope_theta, 0xffffffffu, rope_dim);
        int32_t* dp = nullptr;
        if (positions) {
            dp = dev->take<int32_t>(T);
            try { dev->up(dp, positions, T * 4); } catch (...) { dev->give(dp); throw; }
        }
        prepare_launch(qkv, q_norm, k_norm, inv, dp, (float) pos0, eps, H, Hk, D, rope_dim);
        dev->give(dp);
        return 0;
    })
}
int glint_attention_prepare_rope(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm,
                                 float eps, double rope_theta, uint32_t rope_dim, const int32_t* positions) {
    return prepare_rope(dev, qkv, s, q_norm, k_norm, eps, rope_theta, rope_dim, positions, 0);
}

// ---- attention without Q/K norms: the rotary embedding by a table of frequencies ----
// positions on the device (NULL: pos0 + t)
static int prepare_table(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_rope_table* rope, const int32_t* positions, uint64_t pos0) {
    if (!dev || !qkv || !s || !rope || !rope->inv_freq) return fail(dev, "glint_attention_prepare_table: NULL argument");
    NO_F32(dev, "glint_attention_prepare_table", qkv);
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = D / 2, T = qkv->rows;
    if (!D || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_table: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (D % 2 || rope->pairs != half) return fail(dev, "glint_attention_prepare_table: the table must hold head_dim / 2 frequencies");
    if (half > 256) return fail(dev, "glint_attention_prepare_table: this backend takes a head_dim of at most 512");
    if (positions)
        for (uint64_t t = 0; t < T; ++t)
            if (positions[t] < 0) return fail(dev, "glint_attention_prepare_table: a position is negative");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        const std::vector<float> host(rope->inv_freq, rope->inv_freq + half);
        const float* inv = nullptr;
        for (auto& r : dev->freqs)
            if (r.host == host) inv = r.inv;
        if (!inv) {
            float* p = (float*) dev->raw(half * 4);
            try { dev->up(p, host.data(), half * 4); } catch (...) { hipFree(p); throw; }
            dev->freqs.push_back({ host, p });
            inv = p;
        }
        int32_t* dp = nullptr;
        if (positions) {
            dp = dev->take<int32_t>(T);
            try { dev->up(dp, positions, T * 4); } catch (...) { dev->give(dp); throw; }
        }
        hipLaunchKernelGGL(attn_prepare_table_kernel, dim3((uint32_t) T), dim3(256), 0, 0, qkv->p, inv, (const int32_t*) dp, (uint32_t) pos0,
                           (float) rope->scale_span, (float) rope->scale_beta, (uint32_t) qkv->cols, (uint32_t) H, (uint32_t) Hk, (uint32_t) half);
        dev->give(dp);
        return 0;
    })
}
int glint_attention_prepare_table(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_rope_table* rope, const int32_t* positions) {
    return prepare_table(dev, qkv, s, rope, positions, 0);
}
// One chain with one group id for every row: the only context a block with full attention takes.
static bool one_chain(const glint_run_context* ctx, uint64_t T) {
    if (ctx->state_len != T || !ctx->group) return false;
    for (uint64_t t = 1; t < T; ++t)
        if (ctx->group[t] != ctx->group[0]) return false;
    return true;
}

// the row before each row along its chain (-1: none)
static std::vector<int32_t> predecessors(const glint_run_context* ctx, uint64_t T) {
    std::vector<int32_t> pred(T);
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
    for (uint64_t t = 0; t < T; ++t) {
        const bool first = t >= state && (t == state || ctx->group[t] != ctx->group[t - 1]);
        pred[t] = first ? (int32_t) state - 1 : (int32_t) t - 1;
    }
    return pred;
}

int glint_conv_gate_branch(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, const glint_run_context* ctx, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate_branch: NULL argument");
    if (!ctx || ctx->state_len >= bcx->rows) return glint_conv_gate(dev, bcx, kernel, out);
    NO_F32(dev, "glint_conv_gate_branch", bcx, out);
    const uint64_t T = bcx->rows;
    if (bcx->cols != 3 * kernel->rows || out->rows != T || out->cols != kernel->rows || kernel->cols < 1 || !kernel->f)
        return fail(dev, "glint_conv_gate_branch: shape mismatch");
    if (out->p == bcx->p) return fail(dev, "glint_conv_gate_branch: out must not alias bcx");
    if (!ctx->group) return fail(dev, "glint_conv_gate_branch: a branched sequence needs group ids for the rows after the state");
    GUARD(dev, {
        prof PF(dev, "conv_gate");
        const std::vector<int32_t> pred = predecessors(ctx, T);
        int32_t* dpred = nullptr;
        try {
            dpred = dev->take<int32_t>(T);
            dev->up(dpred, pred.data(), T * 4);
            hipLaunchKernelGGL(conv_gate_branch_kernel, dim3(grid1(T * out->cols)), dim3(256), 0, 0, (const _Float16*) bcx->p, (const float*) kernel->f,
                               (const int32_t*) dpred, out->p, (uint32_t) T, (uint32_t) out->cols, (uint32_t) kernel->cols);
        } catch (...) { dev->give(dpred); throw; }
        dev->give(dpred);
        return 0;
    })
}

int glint_gdn(glint_device* dev, const glint_buffer* qkv, const glint_buffer* z, const glint_buffer* ab, const glint_gdn_shape* s,
              const glint_tensor* kernel, const glint_tensor* a_log, const glint_tensor* dt_bias, const glint_tensor* norm, float eps,
              const glint_run_context* ctx, glint_buffer* out) {
    if (!dev || !qkv || !z || !ab || !s || !kernel || !a_log || !dt_bias || !norm || !out) return fail(dev, "glint_gdn: NULL argument");
    NO_F32(dev, "glint_gdn", qkv, z, ab, out);
    const uint64_t Hk = s->key_heads, Hv = s->value_heads, Dk = s->key_dim, Dv = s->value_dim, T = qkv->rows;
    if (!Hk || !Hv || Hv % Hk || !Dk || !Dv) return fail(dev, "glint_gdn: value_heads must be a multiple of key_heads");
    const uint64_t C = 2 * Hk * Dk + Hv * Dv, K = kernel->cols, NC = Hv * Dv;
    if (qkv->cols != C || kernel->rows != C || K < 1) return fail(dev, "glint_gdn: qkv and kernel must have 2 Hk Dk + Hv Dv channels");
    if (z->rows != T || z->cols != NC || ab->rows != T || ab->cols != 2 * Hv) return fail(dev, "glint_gdn: z must be [T, Hv Dv] and ab [T, 2 Hv]");
    if (a_log->rows * a_log->cols != Hv || dt_bias->rows * dt_bias->cols != Hv || norm->rows * norm->cols != Dv)
        return fail(dev, "glint_gdn: a_log and dt_bias must hold Hv values, norm Dv");
    if (out->rows != T || out->cols != NC) return fail(dev, "glint_gdn: out must be [T, Hv Dv]");
    if (out->p == qkv->p || out->p == z->p || out->p == ab->p) return fail(dev, "glint_gdn: out must not alias an input");
    if (ctx && ctx->state_len < T && !ctx->group) return fail(dev, "glint_gdn: a branched sequence needs group ids for the rows after the state");
    if (Hk > 128 || Hv > 256 || K > 8) return fail(dev, "glint_gdn: this backend takes at most 128 key heads, 256 value heads and 8 convolution taps");
    if (!kernel->f || !a_log->f || !dt_bias->f || !norm->f) return fail(dev, "glint_gdn: a constant is too large for this backend");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "gdn");
        const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
        const std::vector<int32_t> pred = predecessors(ctx, T);
        const bool reg = Dk == 128 && Dv % 32 == 0;
        int32_t* dpred = nullptr; float* c32 = nullptr; float4* sc = nullptr; float* S = nullptr; float* snap = nullptr;
        auto done = [&] { dev->give(dpred); dev->give(c32); dev->give(sc); dev->give(S); dev->give(snap); };
        try {
            dpred = dev->take<int32_t>(T);
            c32 = dev->take<float>(T * C);
            sc = dev->take<float4>(T * Hv);
            if (!reg) S = dev->take<float>(Dk * NC);
            if (state < T && state) snap = dev->take<float>(Dk * NC);
            dev->up(dpred, pred.data(), T * 4);
            hipLaunchKernelGGL(gdn_pre_kernel, dim3((uint32_t) T), dim3(256), 0, 0, (const _Float16*) qkv->p, (const _Float16*) ab->p,
                               (const float*) kernel->f, (const float*) a_log->f, (const float*) dt_bias->f, (const int32_t*) dpred, c32, sc, (uint32_t) C,
                               (uint32_t) K, (uint32_t) Hk, (uint32_t) Hv, (uint32_t) Dk);
            if (reg)
                hipLaunchKernelGGL(gdn_seq128_kernel, dim3(grid1(NC)), dim3(256), 0, 0, c32, (const float4*) sc, (const int32_t*) dpred, snap, (uint32_t) T,
                                   (uint32_t) C, (uint32_t) Hk, (uint32_t) Hv, (uint32_t) Dv, (uint32_t) state);
            else
                hipLaunchKernelGGL(gdn_seq_kernel, dim3(grid1(NC)), dim3(256), 0, 0, c32, (const float4*) sc, (const int32_t*) dpred, S, snap, (uint32_t) T,
                                   (uint32_t) C, (uint32_t) Hk, (uint32_t) Hv, (uint32_t) Dk, (uint32_t) Dv, (uint32_t) state);
            hipLaunchKernelGGL(gdn_post_kernel, dim3((uint32_t) T), dim3(256), 0, 0, (const float*) c32, (const _Float16*) z->p, (const float*) norm->f,
                               out->p, (uint32_t) C, (uint32_t) Hk, (uint32_t) Dk, (uint32_t) Hv, (uint32_t) Dv, eps);
        } catch (...) { done(); throw; }
        done();
        return 0;
    })
}

int glint_pointer_head(glint_device* dev, const glint_buffer* x, const glint_pointer* head, const uint32_t* counts, uint64_t n_questions, float* out) {
    if (!dev || !x || !head || !counts || !out) return fail(dev, "glint_pointer_head: NULL argument");
    NO_F32(dev, "glint_pointer_head", x);
    if (!head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, "glint_pointer_head: NULL tensor in the head");
    const uint64_t d = x->cols, p = head->wq->rows;
    if (head->wq->cols != d || head->wk->cols != d || head->wk->rows != p || head->bq->rows * head->bq->cols != p ||
        head->bk->rows * head->bk->cols != p || !head->bq->f || !head->bk->f)
        return fail(dev, "glint_pointer_head: wq and wk must be [p, x.cols], bq and bk [1, p]");
    std::vector<int32_t> decide, rows;
    for (uint64_t i = 0; i < n_questions; ++i) {
        if (counts[i] < 1) return fail(dev, "glint_pointer_head: a question has at least its decide row");
        const int32_t r0 = (int32_t) decide.size();
        for (uint32_t j = 0; j < counts[i]; ++j) {
            if (j) rows.push_back((int32_t) decide.size());
            decide.push_back(r0);
        }
    }
    const uint64_t n = decide.size(), n_out = rows.size();
    if (n != x->rows) return fail(dev, "glint_pointer_head: x must hold sum(counts) rows");
    GUARD(dev, {
        prof_report(dev, x->rows);
        if (!n_out) { ck(hipDeviceSynchronize(), "sync"); return 0; }
        int32_t* dd = nullptr; int32_t* dr = nullptr; float* proj = nullptr; float* dout = nullptr;
        auto done = [&] { dev->give(dd); dev->give(dr); dev->give(proj); dev->give(dout); };
        try {
            dd = dev->take<int32_t>(n); dr = dev->take<int32_t>(n_out); proj = dev->take<float>(n * p); dout = dev->take<float>(n_out);
            dev->up(dd, decide.data(), n * 4);
            dev->up(dr, rows.data(), n_out * 4);
            hipLaunchKernelGGL(pointer_proj_kernel, dim3(grid1(n * p)), dim3(256), 0, 0, (const _Float16*) x->p, (const _Float16*) head->wq->h,
                               (const _Float16*) head->wk->h, (const float*) head->bq->f, (const float*) head->bk->f, (const int32_t*) dd, proj, (uint32_t) n,
                               (uint32_t) p, (uint32_t) d);
            hipLaunchKernelGGL(pointer_score_kernel, dim3(grid1(n_out)), dim3(256), 0, 0, (const float*) proj, (const int32_t*) dd, (const int32_t*) dr, dout,
                               (uint32_t) n_out, (uint32_t) p, head->scale);
            dev->down(out, dout, n_out * 4);
            ck(hipGetLastError(), "device error");
        } catch (...) { done(); throw; }
        done();
        return 0;
    })
}

// ---- level 2: blocks, as the stage operations in the order the header writes them ----
#include "../glint_encoder.h"

struct glint_block {
    uint32_t kind;
    glenc::Block enc;
    glint_conv_block conv; glint_attention_block attn; glint_ffn_block ffn; glint_gdn_block gdn; glint_gated_attention_block gattn;
    glint_plain_attention_block pattn; std::vector<float> inv_freq;  // what pattn.rope points at
};
int glint_block_create(glint_device* dev, uint32_t kind, const void* desc, glint_block** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    *out = nullptr;
    if (glenc::is_block(kind)) GUARD(dev, {
        std::unique_ptr<glint_block> e(new glint_block{});
        e->kind = kind;
        glenc::block_init(dev, kind, desc, &e->enc);
        *out = e.release();
        return 0;
    })
    auto* b = new glint_block{};
    b->kind = kind;
    bool ok = true;
    if (kind == GLINT_BLOCK_CONV || kind == GLINT_BLOCK_CONV_BRANCH) {
        b->conv = *(const glint_conv_block*) desc;
        const auto& c = b->conv;
        ok = c.norm_in && c.q_in && c.w_in && c.kernel && c.q_out && c.w_out;
    } else if (kind == GLINT_BLOCK_ATTENTION) {
        b->attn = *(const glint_attention_block*) desc;
        const auto& c = b->attn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.gate && c.q_norm && c.k_norm && c.q_out && c.w_o &&
             (c.mask_kind == GLINT_MASK_SET || c.mask_kind == GLINT_MASK_WINDOW);
    } else if (kind == GLINT_BLOCK_FFN) {
        b->ffn = *(const glint_ffn_block*) desc;
        const auto& c = b->ffn;
        ok = c.norm_in && c.q_in && c.w_ab && c.q_mid && c.w_out;
    } else if (kind == GLINT_BLOCK_GDN) {
        b->gdn = *(const glint_gdn_block*) desc;
        const auto& c = b->gdn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.w_z && c.ab && c.kernel && c.a_log && c.dt_bias && c.norm && c.q_out && c.w_out;
    } else if (kind == GLINT_BLOCK_GATED_ATTENTION) {
        b->gattn = *(const glint_gated_attention_block*) desc;
        const auto& c = b->gattn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.q_norm && c.k_norm && c.q_out && c.w_o &&
             (c.mask_kind == GLINT_MASK_SET || c.mask_kind == GLINT_MASK_BRANCH || c.mask_kind == GLINT_MASK_WINDOW);
    } else if (kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        b->pattn = *(const glint_plain_attention_block*) desc;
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
    } else ok = false;
    if (!ok) { delete b; return fail(dev, "glint_block_create: unknown kind or a NULL handle in the description"); }
    *out = b;
    return 0;
}
void glint_block_free(glint_device* dev, glint_block* b) {
    if (b) glenc::block_free(dev, &b->enc);
    delete b;
}

namespace {
// per-call temporaries, handed back to the pool when the block has been queued
struct scratch {
    glint_device* dev; std::vector<glint_buffer*> bufs; std::vector<glint_codes*> codes;
    glint_buffer* buf(uint64_t r, uint64_t c) {
        glint_buffer* b = nullptr;
        if (glint_buffer_alloc(dev, r, c, &b)) throw std::runtime_error(dev->err);
        bufs.push_back(b);
        return b;
    }
    glint_codes* quant(const glint_buffer* x, const glint_quant* qn) {
        glint_codes* c = nullptr;
        if (glint_codes_alloc(dev, x->rows, x->cols, qn->bits, &c)) throw std::runtime_error(dev->err);
        codes.push_back(c);
        if (glint_quantize(dev, x, qn, c)) throw std::runtime_error(dev->err);
        return c;
    }
    ~scratch() { for (auto* b : bufs) glint_buffer_free(dev, b); for (auto* c : codes) glint_codes_free(dev, c); }
};
void must(glint_device* dev, int rc) { if (rc) throw std::runtime_error(dev->err); }
}  // namespace

int glint_block_run(glint_device* dev, const glint_block* block, const glint_run_context* ctx, glint_buffer* h) {
    if (!dev || !block || !ctx || !h) return fail(dev, "glint_block_run: NULL argument");
    NO_F32(dev, "glint_block_run", h);
    GUARD(dev, {
        if (glenc::is_block(block->kind)) { glenc::block_run(dev, block->kind, block->enc, ctx, h); return 0; }
        scratch s{ dev, {}, {} };
        const uint64_t T = h->rows;
        glint_buffer* n = s.buf(T, h->cols);
        // the block's end: h + rmsnorm(F, norm_out), or h + F for a pre-norm block
        auto residual = [&](const glint_tensor* norm_out, float eps) {
            if (norm_out) must(dev, glint_rmsnorm(dev, n, norm_out, eps, h, h));
            else must(dev, glint_add(dev, h, n, h));
        };
        if (block->kind == GLINT_BLOCK_GDN) {
            const auto& c = block->gdn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_codes*  codes = s.quant(n, c.q_in);
            glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
            glint_buffer* z = s.buf(T, c.w_z->rows);
            must(dev, glint_gemm(dev, codes, c.w_z, z));
            glint_buffer* ab = s.buf(T, c.ab->rows);
            must(dev, glint_linear(dev, n, c.ab, ab));
            glint_buffer* y = s.buf(T, c.w_z->rows);
            must(dev, glint_gdn(dev, qkv, z, ab, &c.shape, c.kernel, c.a_log, c.dt_bias, c.norm, c.eps, ctx, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_out, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_GATED_ATTENTION) {
            const auto& c = block->gattn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_codes*  codes = s.quant(n, c.q_in);
            glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
            glint_buffer* gate = c.w_gate ? s.buf(T, c.w_gate->rows) : nullptr;
            if (gate) must(dev, glint_gemm(dev, codes, c.w_gate, gate));
            const bool branch = c.mask_kind == GLINT_MASK_BRANCH && ctx->state_len < T;
            const bool full = c.mask_kind == GLINT_MASK_SET;
            if (full) { // full attention: one complete sequence; anything else is refused, never read as this case
            bool one = ctx->group && ctx->state_len == T;
            for (uint64_t i = 1; one && i < T; ++i) one = ctx->group[i] == ctx->group[0];
            if (!one) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        }
            if (branch) {
                if (!ctx->group) throw std::runtime_error("glint_block_run: a branched sequence needs group ids");
                const std::vector<int32_t> pred = predecessors(ctx, T);
                std::vector<int32_t> pos(T);
                for (uint64_t t = 0; t < T; ++t) pos[t] = pred[t] < 0 ? (int32_t) ctx->pos0 : pos[pred[t]] + 1;
                must(dev, prepare_rope(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_dim, pos.data(), 0));
            } else {
                must(dev, prepare_rope(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_dim, nullptr, ctx->pos0));
            }
            glint_mask    mask{ c.mask_kind, c.window, full ? 0 : (branch ? ctx->state_len : T), (full || branch) ? ctx->group : nullptr };
            glint_buffer* y = s.buf(T, (uint64_t) c.shape.heads * c.shape.head_dim);
            must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
            if (gate) must(dev, glint_gate(dev, y, gate, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_o, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_PLAIN_ATTENTION) {
            const auto& c = block->pattn;
            if (!one_chain(ctx, T)) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_qkv, qkv));
            must(dev, prepare_table(dev, qkv, &c.shape, &c.rope, nullptr, ctx->pos0));
            glint_mask    mask{ GLINT_MASK_SET, 0, T, ctx->group };
            glint_buffer* y = s.buf(T, (uint64_t) c.shape.heads * c.shape.head_dim);
            must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_o, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_CONV || block->kind == GLINT_BLOCK_CONV_BRANCH) {
            const auto& c = block->conv;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer* bcx = s.buf(T, c.w_in->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_in, bcx));
            glint_buffer* y = s.buf(T, c.kernel->rows);
            if (block->kind == GLINT_BLOCK_CONV_BRANCH) must(dev, glint_conv_gate_branch(dev, bcx, c.kernel, ctx, y));
            else must(dev, glint_conv_gate(dev, bcx, c.kernel, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_out, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_ATTENTION) {
            const auto& c = block->attn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_qkv, qkv));
            glint_buffer* gate = s.buf(T, c.gate->rows);
            must(dev, glint_linear(dev, n, c.gate, gate));
            must(dev, glint_attention_prepare(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_angles, ctx->pos0));
            glint_mask    mask{ c.mask_kind, c.window, ctx->state_len, ctx->group };
            glint_buffer* y = s.buf(T, (uint64_t) c.shape.heads * c.shape.head_dim);
            must(dev, glint_attention(dev, qkv, gate, &c.shape, &mask, 0, T, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_o, n));
            residual(c.norm_out, c.eps);
        } else {
            const auto& c = block->ffn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer* ab = s.buf(T, c.w_ab->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_ab, ab));
            glint_buffer* mid = s.buf(T, c.w_ab->rows / 2);
            must(dev, glint_swiglu(dev, ab, mid));
            must(dev, glint_gemm(dev, s.quant(mid, c.q_mid), c.w_out, n));
            residual(c.norm_out, c.eps);
        }
        return 0;
    })
}

int glint_graph_create(glint_device* dev, const glint_block* const*, uint64_t, const glint_tensor*, const glint_tensor*, float, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, "glint_graph_create: the HIP backend serves at the block level; whole-forward is not implemented");
}
int glint_graph_load(glint_device* dev, const char*, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, "glint_graph_load: the HIP backend takes the model as blocks");
}
int glint_graph_create_pointer(glint_device* dev, const glint_block* const*, uint64_t, const glint_tensor*, const glint_tensor*, float,
                               const glint_pointer*, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, "glint_graph_create_pointer: the HIP backend serves at the block level; whole-forward is not implemented");
}
int glint_graph_create_pointer_layernorm(glint_device* dev, const glint_block* const*, uint64_t, const glint_tensor*, const glint_tensor*, float,
                                         const glint_tensor*, const glint_tensor*, float, const glint_pointer*, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, "glint_graph_create_pointer_layernorm: the HIP backend serves at the block level; whole-forward is not implemented");
}
int glint_graph_run_pointer(glint_device* dev, const glint_graph*, const glint_pointer_request*, float*) {
    return fail(dev, "glint_graph_run_pointer: the HIP backend serves at the block level; whole-forward is not implemented");
}
void glint_graph_free(glint_device*, glint_graph*) {}
int  glint_graph_run(glint_device* dev, const glint_graph*, const glint_forward_request*, float*) {
    return fail(dev, "glint_graph_run: the HIP backend serves at the block level; whole-forward is not implemented");
}

// ---- audio encoders (kernels in ../glint_vision_gpu.h) ----
int glint_conv2d_depthwise(glint_device* dev, const glint_buffer* x, const glint_tensor* kernel, const glint_tensor* bias, uint32_t height, uint32_t width,
                           uint32_t stride, glint_buffer* out) {
    if (!dev || !x || !kernel || !bias || !out) return fail(dev, "glint_conv2d_depthwise: NULL argument");
    const uint64_t H = height, W = width, S = stride, C = kernel->rows;
    if (!H || !W || !S || x->rows != H * W || x->cols != C) return fail(dev, "glint_conv2d_depthwise: x must be [height * width, kernel.rows]");
    uint64_t K = 1;
    while (K * K < kernel->cols) K += 2;
    if (K * K != kernel->cols) return fail(dev, "glint_conv2d_depthwise: kernel must be [C, K * K] with K odd");
    if (bias->rows * bias->cols != C || !bias->f || (!kernel->f && !kernel->h)) return fail(dev, "glint_conv2d_depthwise: bias must be [1, C]");
    const uint64_t OT = ((H + S - 1) / S) * ((W + S - 1) / S);
    if (out == x || out->rows != OT || out->cols != C)
        return fail(dev, "glint_conv2d_depthwise: out must be [ceil(height / stride) * ceil(width / stride), C] and not x");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_conv2d_depthwise: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "conv2d_depthwise");
        const dim3 g(grid1(OT * C));
        if (kind) hipLaunchKernelGGL(glv::conv2d_depthwise_kernel<float>, g, dim3(256), 0, 0, (const float*) x->f, (const float*) kernel->f, (const _Float16*) kernel->h, (const float*) bias->f, out->f, (int) H, (int) W, (int) S, (int) C, (int) K);
        else hipLaunchKernelGGL(glv::conv2d_depthwise_kernel<_Float16>, g, dim3(256), 0, 0, (const _Float16*) x->p, (const float*) kernel->f, (const _Float16*) kernel->h, (const float*) bias->f, out->p, (int) H, (int) W, (int) S, (int) C, (int) K);
        return 0;
    })
}

int glint_silu(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_silu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_silu: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_silu: float32 and float16 buffers in one call");
    const int64_t n = (int64_t) (x->rows * x->cols);
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "silu");
        if (kind) hipLaunchKernelGGL(glv::silu_kernel<float>, dim3(grid1(n)), dim3(256), 0, 0, (const float*) x->f, out->f, n);
        else hipLaunchKernelGGL(glv::silu_kernel<_Float16>, dim3(grid1(n)), dim3(256), 0, 0, (const _Float16*) x->p, out->p, n);
        return 0;
    })
}

int glint_gelu_tanh(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu_tanh: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gelu_tanh: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_gelu_tanh: float32 and float16 buffers in one call");
    const int64_t n = (int64_t) (x->rows * x->cols);
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "gelu_tanh");
        if (kind) hipLaunchKernelGGL(glv::gelu_tanh_kernel<float>, dim3(grid1(n)), dim3(256), 0, 0, (const float*) x->f, out->f, n);
        else hipLaunchKernelGGL(glv::gelu_tanh_kernel<_Float16>, dim3(grid1(n)), dim3(256), 0, 0, (const _Float16*) x->p, out->p, n);
        return 0;
    })
}

// each pair of a head turns by one of the row's positions
int glint_attention_prepare_axes(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                                 double rope_theta, uint32_t rope_dim, uint32_t axes, const uint32_t* axis_of, const int32_t* positions) {
    if (!dev || !qkv || !s || !axis_of || !positions || !q_norm != !k_norm) return fail(dev, "glint_attention_prepare_axes: NULL argument");
    NO_F32(dev, "glint_attention_prepare_axes", qkv);
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, half = rope_dim / 2, T = qkv->rows;
    if (!D || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_axes: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm && (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f))
        return fail(dev, "glint_attention_prepare_axes: norm width mismatch");
    if (!rope_dim || rope_dim % 2 || rope_dim > D) return fail(dev, "glint_attention_prepare_axes: rope_dim must be even, above 0 and at most head_dim");
    for (uint64_t i = 0; i < half; ++i)
        if (axis_of[i] >= axes) return fail(dev, "glint_attention_prepare_axes: axis_of names an axis that is not there");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        const float* inv = rope_inv(dev, half, [&](uint64_t i) { return 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) rope_dim); }, rope_theta,
                                    0xffffffffu, rope_dim);
        const std::vector<int32_t> hp(positions, positions + axes * T), ha(axis_of, axis_of + half);
        int32_t* dp = dev->take<int32_t>(hp.size());
        int32_t* da = nullptr;
        try {
            da = dev->take<int32_t>(half);
            dev->up(dp, hp.data(), hp.size() * 4);
            dev->up(da, ha.data(), half * 4);
        } catch (...) { dev->give(dp); dev->give(da); throw; }
        hipLaunchKernelGGL(glv::attn_prepare_axes_kernel<_Float16>, dim3(grid1(T * (H + Hk))), dim3(256), 0, 0, qkv->p, q_norm ? (const float*) q_norm->f : nullptr,
                           k_norm ? (const float*) k_norm->f : nullptr, inv, (const int32_t*) da, (const int32_t*) dp, eps, (int64_t) T, (int) qkv->cols, (int) H, (int) Hk,
                           (int) D, (int) rope_dim);
        dev->give(dp); dev->give(da);  // in order on the stream: still ours until the kernel has run
        return 0;
    })
}

// ---- the encoder section (blocks in ../glint_encoder.h, the kernel in ../glint_vision_gpu.h) ----
int glint_activate(glint_device* dev, const glint_buffer* x, uint32_t activation, const glint_tensor* bias, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_activate: NULL argument");
    if (activation > GLINT_ACT_GEGLU) return fail(dev, "glint_activate: unknown activation");
    NO_F32(dev, "glint_activate", x, out);
    const bool     glu = activation == GLINT_ACT_GEGLU;
    const uint64_t T = x->rows, d = x->cols, n = glu ? d / 2 : d;
    if (bias && (bias->rows * bias->cols != d || !bias->f)) return fail(dev, "glint_activate: bias must be [1, x.cols]");
    if ((glu && (d % 2 || out == x)) || out->rows != T || out->cols != n)
        return fail(dev, "glint_activate: out must have x's shape, or for GEGLU be another buffer of [T, x.cols / 2]");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "activate");
        hipLaunchKernelGGL(glv::activate_kernel<_Float16>, dim3(grid1(T * n)), dim3(256), 0, 0, (const _Float16*) x->p, (const float*) (bias ? bias->f : nullptr), activation, out->p,
                           (int64_t) T, (int) d);
        return 0;
    })
}

int glint_graph_create_scorer(glint_device* dev, const glint_block* const*, uint64_t, const glint_scorer*, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, "glint_graph_create_scorer: the HIP backend serves at the block level; whole-forward is not implemented");
}
int glint_graph_run_scorer(glint_device* dev, const glint_graph*, const glint_scorer_request*, float*) {
    return fail(dev, "glint_graph_run_scorer: the HIP backend serves at the block level; whole-forward is not implemented");
}

}  // extern "C"
