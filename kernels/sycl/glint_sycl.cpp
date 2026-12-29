// libglint_sycl.so: the Intel SYCL backend behind ../glint_backend.h.
//
// Levels 1 (every stage operation) and 2 (blocks, composed from the stages) are implemented; the
// whole-graph level returns -1 and is not reported. The product of codes, the quantizer, RMSNorm and
// SwiGLU are register-level kernels; the other float stages (gsk_stage.hpp) are simple and untuned.
// ABI feature level 2 (gsk_level2.hpp): every stage operation, the gated-delta-net and
// gated-attention blocks, pre-norm blocks and branched sequences; no pointer graph.
// ABI feature level 3 (gsk_vision.hpp): the six vision stages and float32 buffers, in which a
// vision tower runs (linear, linear with bias, RMSNorm, add, SwiGLU and set-mask attention take
// them); no whole forward with features (there is no graph level).
//
// Private layouts: float buffers are fp16, row-major, with the row count padded to whole product
// blocks (the product kernel writes whole 8-row tiles); float32 buffers (glint_buffer_alloc_f32)
// are float32, row-major, padded to 16 rows; codes are held in the product kernel's tiled layout
// (gsk_gemm.hpp); weights are repacked once at upload.
#include "../glint_backend.h"

#include "gsk_float.hpp"
#include "gsk_gemm.hpp"
#include "../glint_float8.h"
#include "gsk_quant.hpp"
#include "gsk_stage.hpp"
#include "gsk_level2.hpp"
#include "gsk_vision.hpp"

#include <chrono>
#include <immintrin.h>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>

using namespace gsk;

namespace {
constexpr int MA = 4, NB = 2;  // production block: 4 activation tiles x 2 weight tiles, 128 registers
thread_local std::string g_open_error;
uint32_t tiles_for(uint64_t rows) { return (uint32_t) std::max<uint64_t>((rows + RC - 1) / RC, MA); }
}  // namespace

struct glint_device {
    sycl::queue q;
    std::string err;
    bool     w4a8_wide = false;  // 4-bit weights widened to bytes at upload
    int      w4a4 = 2;  // the 4x4 pair: 0 hidden, 1 listed first, 2 listed after 8x8 (default)
    struct rope_table { uint64_t T, hd, pos0; double theta; uint32_t angles; float * cs, * sn; };
    std::vector<rope_table> rope;  // RoPE cos / sin tables of the current request length
    // Memory. Both kinds are carved from a few large device allocations rather than one allocation
    // per tensor (every allocation in the context is something the driver must account for at every
    // kernel launch). Model memory (uploads) is bump-allocated and a chunk is returned when its last
    // tensor is freed. Request memory (buffers, codes, scratch) is also recycled by size; the queue
    // is in order, so memory handed back while kernels that use it are still queued is safe to hand
    // out again: its next user queues behind them.
    struct chunk { size_t size, used, live; };
    struct arena {
        std::map<char *, chunk> chunks;
        size_t chunk_bytes;
        void * get(sycl::queue & q, size_t bytes) {
            for (auto & c : chunks)
                if (c.second.size - c.second.used >= bytes) {
                    void * p = c.first + c.second.used;
                    c.second.used += bytes; c.second.live++;
                    return p;
                }
            const size_t sz = std::max(chunk_bytes, bytes);
            char * base = (char *) sycl::aligned_alloc_device(4096, sz, q);
            if (!base) throw std::runtime_error("device allocation of " + std::to_string(sz) + " bytes failed");
            chunks[base] = chunk{ sz, bytes, 1 };
            return base;
        }
        std::map<char *, chunk>::iterator of(void * p) { auto it = chunks.upper_bound((char *) p); return --it; }
    };
    arena model{ {}, (size_t) 256 << 20 }, request{ {}, (size_t) 64 << 20 };
    static size_t round_up(size_t bytes) { return (std::max<size_t>(bytes, 1) + 4095) & ~(size_t) 4095; }
    template <typename T> T * alloc(size_t n) { return (T *) model.get(q, round_up(n * sizeof(T))); }
    // memory that outlives a request but not the model (RoPE tables, group ids): its own allocation
    template <typename T> T * own(size_t n) {
        T * p = (T *) sycl::aligned_alloc_device(4096, round_up(n * sizeof(T)), q);
        if (!p) throw std::runtime_error("device allocation failed");
        return p;
    }
    void disown(void * p) {
        if (!p) return;
        try { q.wait(); } catch (...) {}
        sycl::free(p, q);
    }
    void release(void * p) {
        if (!p) return;
        auto it = model.of(p);
        if (--it->second.live == 0) {
            try { q.wait(); } catch (...) {}
            sycl::free(it->first, q);
            model.chunks.erase(it);
        }
    }
    std::unordered_map<size_t, std::vector<void *>> pool;       // idle request memory by size
    std::unordered_map<void *, size_t>              pool_size;  // size of every request block handed out or idle
    size_t pooled = 0, pool_cap = (size_t) 192 << 20;
    std::vector<int32_t> group_host; int32_t * group_dev = nullptr;  // the last set or branch mask's group ids
    uint32_t * blocks_dev = nullptr; uint32_t group_state = 0;      // and the key-block ranges of each query tile
    uint32_t group_mode = 0;
    // feature level 2: RoPE tables by explicit positions, and the last branched sequence's chain
    struct rope2_table { uint64_t T, hr; double theta; std::vector<int32_t> pos; float * cs, * sn; };
    std::vector<rope2_table> rope2;
    // glint_attention_prepare_table: cos / sin per row and pair, and the query scale per row
    struct rope3_table { std::vector<float> inv; uint32_t span; double beta; std::vector<int32_t> pos; float * cs, * sn, * qs; };
    std::vector<rope3_table> rope3;
    std::vector<int32_t> seq_pred, seq_flags; int32_t * pred_dev = nullptr, * flags_dev = nullptr;
    // that sequence's chains when it has no state and several of them: [n_runs][2] rows, for the delta net's scan
    int32_t * runs_dev = nullptr; uint32_t n_runs = 0;
    bool gdn_chains = true;  // option "gdn_chains=0": the scan walks the rows in order
    // feature level 3: the per-axis rotary tables of the current frame
    struct axial_table { uint64_t T, hd; double theta; std::vector<int32_t> py, px; float * cs, * sn; };
    std::vector<axial_table> axial;
    // option "profile=1": every stage waits for the device and its time is summed, printed per request
    uint32_t gemm_tiles = 480;  // most 16-output tiles per product launch (option "gemm_cols=<outputs>")
    bool profile = false;
    bool act_half = false;      // option "inputs=float16": float codes' activations stay fp16
    bool vision_plain = false;  // option "vision=plain": the float32 linear product as one work item per value (a reference for the register kernel)
    std::map<std::string, std::pair<double, uint64_t>> times;
    explicit glint_device(const sycl::device & d) : q(d, sycl::property::queue::in_order()) {}
    template <typename T> T * take(size_t n) {
        const size_t bytes = round_up(n * sizeof(T));
        auto it = pool.find(bytes);
        if (it != pool.end() && !it->second.empty()) {
            void * p = it->second.back();
            it->second.pop_back(); pooled -= bytes;
            request.of(p)->second.live++;
            return (T *) p;
        }
        void * p = request.get(q, bytes);
        pool_size[p] = bytes;
        return (T *) p;
    }
    void give(void * p) {
        if (!p) return;
        const size_t bytes = pool_size[p];
        pool[bytes].push_back(p); pooled += bytes;
        request.of(p)->second.live--;
        if (pooled > pool_cap)
            for (auto & c : request.chunks)
                if (!c.second.live) { drain(); break; }
    }
    // returns every request chunk with nothing handed out (and forgets the idle blocks inside it)
    void drain() {
        try { q.wait(); } catch (...) {}
        for (auto it = request.chunks.begin(); it != request.chunks.end();) {
            if (it->second.live) { ++it; continue; }
            char * lo = it->first, * hi = lo + it->second.size;
            for (auto & kv : pool) {
                auto & v = kv.second;
                for (size_t i = 0; i < v.size();)
                    if ((char *) v[i] >= lo && (char *) v[i] < hi) { pooled -= kv.first; pool_size.erase(v[i]); v[i] = v.back(); v.pop_back(); } else ++i;
            }
            sycl::free(lo, q);
            it = request.chunks.erase(it);
        }
    }
};
struct glint_tensor { uint64_t rows, cols; sycl::half * h; float * f; };  // f: float32 copy of small tensors only
struct glint_weight { uint64_t rows, cols, prows; uint32_t bits; uint8_t * w; float * scale; };  // prows: rows padded to whole 16-output tiles
struct glint_quant  { uint64_t cols; uint32_t bits; float alpha; uint16_t * masks; };
struct glint_buffer { uint64_t rows, cols, prows; sycl::half * p; float * f = nullptr; };  // exactly one of p (fp16) and f (float32) is set
struct glint_codes  { uint64_t rows, cols; uint32_t bits, tiles; uint8_t * a; float * step; uint8_t * scales = nullptr; };  // scales: NVFP4 block scale bytes [rows][cols / 16]

namespace {
struct prof {
    glint_device * d; std::string n; std::chrono::steady_clock::time_point t0;
    prof(glint_device * dev, const char * name) : d(dev && dev->profile ? dev : nullptr), n(name) { if (d) t0 = std::chrono::steady_clock::now(); }
    ~prof() {
        if (!d) return;
        try { d->q.wait(); } catch (...) {}
        auto & e = d->times[n];
        e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); e.second++;
    }
};
void prof_report(glint_device * dev, uint64_t rows) {
    if (!dev->profile) return;
    std::string line = "glint_sycl profile (ms, calls) up to this head, " + std::to_string(rows) + " rows read out:";
    char b[128];
    for (auto & kv : dev->times) { snprintf(b, sizeof(b), " %s %.2f/%llu", kv.first.c_str(), kv.second.first * 1e3, (unsigned long long) kv.second.second); line += b; }
    fprintf(stderr, "%s\n", line.c_str());
    dev->times.clear();
}
}  // namespace

static int fail(glint_device * dev, const std::string & m) {
    if (dev) dev->err = m; else g_open_error = m;
    return -1;
}
#define GUARD(dev, ...)                                                                                                \
    try { __VA_ARGS__ } catch (const std::exception & e) { return fail(dev, e.what()); } catch (...) { return fail(dev, "unknown error"); }
#define NOT_YET(dev, name) return fail(dev, name ": not implemented in the SYCL backend yet")
// A float32 buffer (glint_buffer_alloc_f32) is taken only by the operations the header lists for it.
static bool wide(const glint_buffer * b) { return b && b->f; }
#define NO_F32(dev, name, ...)                                                                                         \
    for (const glint_buffer * b_ : std::initializer_list<const glint_buffer *>{ __VA_ARGS__ })                                                               \
        if (wide(b_)) return fail(dev, name ": a float32 buffer is not taken here")
// 0: every buffer fp16; 1: every buffer float32; -1: mixed (an error)
static int kind_of(std::initializer_list<const glint_buffer *> bs) {
    int n = 0, w = 0;
    for (const glint_buffer * b : bs)
        if (b) { ++n; w += b->f ? 1 : 0; }
    return w == 0 ? 0 : w == n ? 1 : -1;
}

extern "C" {

uint32_t     glint_abi_version(void) { return GLINT_ABI_VERSION; }
const char * glint_backend_name(void) { return "sycl"; }
const char * glint_last_error(glint_device * dev) { return dev ? dev->err.c_str() : g_open_error.c_str(); }

// options: "device=<n>" picks the n-th Intel Level Zero GPU (default 0); "w4a4=0" hides the 4x4 pair, "w4a4=1" lists it first;
// "w4a8=wide" widens 4-bit weights to bytes at upload (default "packed": multiplied as they are; hides the 4x4 pair);
// "gemm_cols=<n>" sets the most outputs one product launch covers (default 7680);
// "pool_mb=<n>" caps the idle request memory kept for reuse (default 192); "profile=1" times every stage;
// "inputs=float16" keeps the activations of fp8, mxfp8, mxfp4 and nvfp4 files as fp16 values instead of FP8 or NVFP4 codes;
// "vision=plain" runs the float32 linear products one work item a value, without the register kernel;
// "gdn_chains=0" has the delta net walk the chains of a pass that several requests share one after another.
int glint_open(const char * options, glint_device ** out) {
    if (!out) return fail(nullptr, "glint_open: NULL out");
    *out = nullptr;
    GUARD(nullptr, {
        int want = 0;
        const std::string o = options ? options : "";
        const size_t at = o.find("device=");
        if (at != std::string::npos) want = atoi(o.c_str() + at + 7);
        int n = 0;
        for (auto & p : sycl::platform::get_platforms())
            for (auto & d : p.get_devices())
                if (d.is_gpu() && d.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
                    d.get_backend() == sycl::backend::ext_oneapi_level_zero && n++ == want) {
                    *out = new glint_device(d);
                    (*out)->w4a4 = o.find("w4a4=1") != std::string::npos ? 1 : o.find("w4a4=0") != std::string::npos ? 0 : 2;
                    (*out)->w4a8_wide = o.find("w4a8=wide") != std::string::npos;
                    if ((*out)->w4a8_wide) (*out)->w4a4 = 0;
                    (*out)->profile = o.find("profile=1") != std::string::npos;
                    (*out)->act_half = o.find("inputs=float16") != std::string::npos;
                    (*out)->vision_plain = o.find("vision=plain") != std::string::npos;
                    (*out)->gdn_chains = o.find("gdn_chains=0") == std::string::npos;
                    const size_t gc = o.find("gemm_cols=");
                    if (gc != std::string::npos) (*out)->gemm_tiles = (uint32_t) std::max(atoi(o.c_str() + gc + 10) / NW, NB);
                    const size_t pm = o.find("pool_mb=");
                    if (pm != std::string::npos) (*out)->pool_cap = (size_t) atoll(o.c_str() + pm + 8) << 20;
                    return 0;
                }
        return fail(nullptr, "glint_open: no Intel Level Zero GPU number " + std::to_string(want));
    })
}
void glint_close(glint_device * dev) {
    if (!dev) return;
    try { dev->q.wait(); } catch (...) {}
    for (auto & r : dev->rope3) { dev->disown(r.cs); dev->disown(r.sn); dev->disown(r.qs); }
    for (auto & r : dev->rope) { dev->disown(r.cs); dev->disown(r.sn); }
    for (auto & r : dev->rope2) { dev->disown(r.cs); dev->disown(r.sn); }
    for (auto & r : dev->axial) { dev->disown(r.cs); dev->disown(r.sn); }
    dev->disown(dev->group_dev); dev->disown(dev->blocks_dev);
    dev->disown(dev->pred_dev); dev->disown(dev->flags_dev); dev->disown(dev->runs_dev);
    for (auto & c : dev->request.chunks) sycl::free(c.first, dev->q);
    for (auto & c : dev->model.chunks) sycl::free(c.first, dev->q);
    delete dev;  // handles still held by the host are the host's to free first
}

int glint_get_caps(glint_device * dev, glint_caps * caps) {
    if (!dev || !caps) return fail(dev, "glint_get_caps: NULL argument");
    GUARD(dev, {
        const uint32_t sz = caps->struct_size;
        glint_caps c{};
        c.struct_size = sizeof(glint_caps);
        c.abi_version = GLINT_ABI_VERSION;
        c.flags = GLINT_CAP_ASYNC | GLINT_CAP_STAGES | GLINT_CAP_BLOCKS;
        c.float_bits = 16;
        // measured on an Arc Pro B50, feed-forward shape, 4096 rows: 4x4 at 2.0-2.1x the 8x8 rate.
        // Both pairs are listed; 8x8 stays first and the preferred build is the 8-bit one, because no
        // calibrated build with 4-bit layers holds the 8-bit build's answers everywhere yet. "w4a4=1"
        // puts 4x4 first (tests run their blocks at precisions[0]); "w4a4=0" hides it.
        c.n_precisions = 0;
        if (dev->w4a4 == 1) c.precisions[c.n_precisions++] = { 4, 4, 0, 2.0f };
        c.precisions[c.n_precisions++] = { 8, 8, 0, 1.0f };
        c.precisions[c.n_precisions++] = { 4, 8, 0, 1.0f };
        if (dev->w4a4 == 2) c.precisions[c.n_precisions++] = { 4, 4, 0, 2.0f };
        snprintf(c.preferred_build, sizeof(c.preferred_build), "w8a8");
        c.preferred_level = GLINT_LEVEL_BLOCKS;
        c.attention_query_rows = 0;
        c.max_rows = 0;
        auto d = dev->q.get_device();
        c.memory_total = d.get_info<sycl::info::device::global_mem_size>();
        if (d.has(sycl::aspect::ext_intel_free_memory)) c.memory_free = d.get_info<sycl::ext::intel::info::device::free_memory>();
        snprintf(c.device_name, sizeof(c.device_name), "%s", d.get_info<sycl::info::device::name>().c_str());
        memcpy(caps, &c, std::min<size_t>(sz ? sz : sizeof(c), sizeof(c)));
        return 0;
    })
}
int glint_sync(glint_device * dev) {
    if (!dev) return -1;
    GUARD(dev, { dev->q.wait_and_throw(); return 0; })
}

// ---- uploads ----
int glint_tensor_upload(glint_device * dev, uint32_t dtype, const void * data, uint64_t rows, uint64_t cols, glint_tensor ** out) {
    if (!dev || !data || !out) return fail(dev, "glint_tensor_upload: NULL argument");
    GUARD(dev, {
        const size_t n = rows * cols;
        std::vector<uint16_t> h(n);
        std::vector<float>    f(n <= 65536 ? n : 0);
        for (size_t i = 0; i < n; ++i) {
            float v;
            if (dtype == GLINT_DTYPE_F32) v = ((const float *) data)[i];
            else if (dtype == GLINT_DTYPE_BF16) { uint32_t b = (uint32_t) ((const uint16_t *) data)[i] << 16; memcpy(&v, &b, 4); }
            else if (dtype == GLINT_DTYPE_F16) v = _cvtsh_ss(((const uint16_t *) data)[i]);
            else return fail(dev, "glint_tensor_upload: unknown dtype");
            h[i] = _cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            if (!f.empty()) f[i] = v;
        }
        auto * t = new glint_tensor{ rows, cols, dev->alloc<sycl::half>(n), f.empty() ? nullptr : dev->alloc<float>(n) };
        dev->q.memcpy(t->h, h.data(), n * 2);
        if (t->f) dev->q.memcpy(t->f, f.data(), n * 4);
        dev->q.wait();
        *out = t;
        return 0;
    })
}
void glint_tensor_free(glint_device * dev, glint_tensor * t) {
    if (!dev || !t) return;
    dev->release(t->h); dev->release(t->f);
    delete t;
}

int glint_weight_upload(glint_device * dev, uint32_t bits, const void * codes, uint64_t rows, uint64_t cols, const float * scale, glint_weight ** out) {
    if (!dev || !codes || !scale || !out) return fail(dev, "glint_weight_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_weight_upload: bits must be 8 or 4");
    if (!rows || !cols || cols % 128) return fail(dev, "glint_weight_upload: cols must be a multiple of 128");
    if (bits == 4 && dev->w4a8_wide) return glint_weight_upload(dev, 8, glf::unpack4((const uint8_t *) codes, rows, cols).data(), rows, cols, scale, out);
    GUARD(dev, {
        std::vector<int8_t> un;
        const int8_t * src = (const int8_t *) codes;
        if (bits == 4) {
            un = glf::unpack4((const uint8_t *) codes, rows, cols);
            src = un.data();
        }
        // outputs padded with zero rows to whole tiles (and to one block at least)
        const uint64_t prows = std::max<uint64_t>((rows + NW - 1) / NW, NB) * NW;
        const size_t   bytes = prows / NW * (cols / kstep((int) bits)) * BB;
        std::vector<uint8_t> pw(bytes, 0);
        pack_weight(src, rows, cols, (int) bits, pw.data());
        auto * w = new glint_weight{ rows, cols, prows, bits, dev->alloc<uint8_t>(bytes), dev->alloc<float>(prows) };
        // host data goes through our own heap copy: the caller's pointer may be a file mapping,
        // which the driver's copy engine cannot always pin (seen as an engine reset / DEVICE_LOST)
        std::vector<float> sc(prows, 0.0f);
        std::copy(scale, scale + rows, sc.begin());
        dev->q.memcpy(w->w, pw.data(), bytes);
        dev->q.memcpy(w->scale, sc.data(), prows * 4);
        dev->q.wait_and_throw();
        *out = w;
        return 0;
    })
}
void glint_weight_free(glint_device * dev, glint_weight * w) {
    if (!dev || !w) return;
    dev->release(w->w); dev->release(w->scale);
    delete w;
}

int glint_weight_upload_float(glint_device * dev, const glint_float_format * format, const void * codes, const void * block_scales, uint64_t rows,
                              uint64_t cols, const float * scale, glint_weight ** out) {
    if (!dev || !format || !codes || !scale || !out) return fail(dev, "glint_weight_upload_float: NULL argument");
    if (!rows || !cols || cols % 128) return fail(dev, "glint_weight_upload_float: rows must not be 0 and cols a multiple of 128");
    std::vector<uint16_t> v;
    std::vector<float>    sc;
    const std::string     bad = glf::widen(*format, codes, block_scales, rows, cols, scale, &v, &sc);
    if (!bad.empty()) return fail(dev, "glint_weight_upload_float: " + bad);
    GUARD(dev, {
        const uint64_t need = std::max<uint64_t>((rows + NW - 1) / NW, NB) * NW;  // whole tiles, and one block at least
        v.resize(need * cols, 0);
        sc.resize(need, 0.0f);
        std::vector<uint8_t> pw(need / NW * (cols / kstep(E4M3)) * BB);
        pack_weight_half(v.data(), need, cols, pw.data());
        auto * w = new glint_weight{ rows, cols, need, (uint32_t) E4M3, dev->alloc<uint8_t>(pw.size()), dev->alloc<float>(need) };
        dev->q.memcpy(w->w, pw.data(), pw.size());
        dev->q.memcpy(w->scale, sc.data(), need * 4);
        dev->q.wait_and_throw();
        *out = w;
        return 0;
    })
}
int glint_get_float_formats(glint_device * dev, glint_float_support * list, uint32_t cap, uint32_t * n) {
    if (!dev || !n || (cap && !list)) return fail(dev, "glint_get_float_formats: NULL argument");
    const uint32_t a = GLINT_CODES_E4M3;
const float r = 0.47f;  // Arc Pro B70, 7,680 x 2,048, 1,024 tokens, against w8a8
        glf::list_formats({ { glf::FP8, a, 16, 0, r }, { glf::FP8_E5M2, a, 16, 0, r }, { glf::MXFP8, a, 16, 0, r }, { glf::MXFP4, a, 16, 0, r }, { glf::NVFP4, a, 16, 0, r }, { glf::FP4, a, 16, 0, r }, { glf::NVFP4, GLINT_CODES_NVFP4, 16, 0, r } },
                      list, cap, n);
    return 0;
}
int glint_quant_upload(glint_device * dev, const int8_t * signs, uint64_t cols, float alpha, uint32_t bits, glint_quant ** out) {
    if (!dev || !out || (!signs && !float_codes(bits))) return fail(dev, "glint_quant_upload: NULL argument");
    if (float_codes(bits) && cols && cols % 128 == 0) {
        *out = new glint_quant{ cols, bits, 0.0f, nullptr };
        return 0;
    }
    if ((bits != 8 && bits != 4) || cols % 128) return fail(dev, "glint_quant_upload: bits must be 8 or 4 and cols a multiple of 128");
    GUARD(dev, {
        std::vector<uint16_t> m(cols);
        sign_masks(signs, cols, m.data());
        auto * qn = new glint_quant{ cols, bits, alpha, dev->alloc<uint16_t>(cols) };
        dev->q.memcpy(qn->masks, m.data(), cols * 2).wait();
        *out = qn;
        return 0;
    })
}
void glint_quant_free(glint_device * dev, glint_quant * qn) {
    if (!dev || !qn) return;
    if (qn->masks) dev->release(qn->masks);
    delete qn;
}

// ---- buffers ----
int glint_buffer_alloc(glint_device * dev, uint64_t rows, uint64_t cols, glint_buffer ** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc: NULL argument");
    if (!cols) return fail(dev, "glint_buffer_alloc: zero columns");
    GUARD(dev, {
        const uint64_t prows = (uint64_t) tiles_for(rows) * RC;
        *out = new glint_buffer{ rows, cols, prows, dev->take<sycl::half>(prows * cols) };
        return 0;
    })
}
// Float32 whatever the working precision; rows padded to 16 (the float32 kernels take rows in fours
// and keys in sixteens).
int glint_buffer_alloc_f32(glint_device * dev, uint64_t rows, uint64_t cols, glint_buffer ** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc_f32: NULL argument");
    if (!cols) return fail(dev, "glint_buffer_alloc_f32: zero columns");
    GUARD(dev, {
        const uint64_t prows = std::max<uint64_t>((rows + 15) / 16, 1) * 16;
        *out = new glint_buffer{ rows, cols, prows, nullptr, dev->take<float>(prows * cols) };
        return 0;
    })
}
void glint_buffer_free(glint_device * dev, glint_buffer * b) {
    if (!dev || !b) return;
    dev->give(b->p); dev->give(b->f);
    delete b;
}
int glint_codes_alloc(glint_device * dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes ** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if ((bits != 8 && bits != 4 && !float_codes(bits)) || cols % 128) return fail(dev, "glint_codes_alloc: bits must be 8, 4 or a GLINT_CODES_* and cols a multiple of 128");
    GUARD(dev, {
        const uint32_t tiles = tiles_for(rows);
        *out = new glint_codes{ rows, cols, bits, tiles, dev->take<uint8_t>((size_t) tiles * (cols / kstep((int) bits)) * AB), dev->take<float>((size_t) tiles * RC),
                                bits == NVFP4 ? dev->take<uint8_t>(std::max<size_t>(rows * (cols / 16), 1)) : nullptr };
        return 0;
    })
}
void glint_codes_free(glint_device * dev, glint_codes * c) {
    if (!dev || !c) return;
    dev->give(c->a); dev->give(c->step);
    if (c->scales) dev->give(c->scales);
    delete c;
}

int glint_buffer_read(glint_device * dev, const glint_buffer * b, uint64_t row0, uint64_t nrows, float * out) {
    if (!dev || !b || !out) return fail(dev, "glint_buffer_read: NULL argument");
    if (row0 + nrows > b->rows) return fail(dev, "glint_buffer_read: rows out of range");
    GUARD(dev, {
        if (b->f) {
            std::vector<float> v(nrows * b->cols);  // our own heap copy: see glint_weight_upload
            dev->q.memcpy(v.data(), b->f + row0 * b->cols, v.size() * 4).wait_and_throw();
            memcpy(out, v.data(), v.size() * 4);
            return 0;
        }
        std::vector<uint16_t> h(nrows * b->cols);
        dev->q.memcpy(h.data(), b->p + row0 * b->cols, h.size() * 2).wait_and_throw();
        for (size_t i = 0; i < h.size(); ++i) out[i] = _cvtsh_ss(h[i]);
        return 0;
    })
}
int glint_buffer_write(glint_device * dev, glint_buffer * b, const float * data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    GUARD(dev, {
        if (b->f) {
            const std::vector<float> v(data, data + b->rows * b->cols);
            dev->q.memcpy(b->f, v.data(), v.size() * 4).wait_and_throw();
            return 0;
        }
        std::vector<uint16_t> h(b->rows * b->cols);
        for (size_t i = 0; i < h.size(); ++i) h[i] = _cvtss_sh(data[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        dev->q.memcpy(b->p, h.data(), h.size() * 2).wait_and_throw();
        return 0;
    })
}
int glint_codes_read(glint_device * dev, const glint_codes * c, int8_t * codes, float * step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_read: NULL argument");
    if (dev->act_half && float_codes(c->bits)) return fail(dev, "glint_codes_read: with inputs=float16 the inputs are not codes");
    GUARD(dev, {
        const size_t kp = kstep((int) c->bits), ks = c->cols / kp;
        std::vector<uint8_t> pa((size_t) c->tiles * ks * AB);
        dev->q.memcpy(pa.data(), c->a, pa.size());
        dev->q.memcpy(step, c->step, c->rows * 4).wait_and_throw();
        if (c->bits == NVFP4) {
            const size_t nb = c->cols / 16;
            std::vector<uint8_t>  bs(c->rows * nb);
            std::vector<uint16_t> h(c->cols);
            dev->q.memcpy(bs.data(), c->scales, bs.size()).wait_and_throw();
            for (size_t t = 0; t < c->rows; ++t) {
                for (size_t d = 0; d < ks; ++d) memcpy(&h[d * kp], pa.data() + ((t / RC) * ks + d) * AB + (t % RC) * (AB / RC), AB / RC);
                glf::nvfp4_encode(h.data(), &bs[t * nb], c->cols, (uint8_t *) codes + t * (c->cols + nb));
            }
            return 0;
        }
        for (size_t t = 0; t < c->rows; ++t)
            for (size_t d = 0; d < ks; ++d) {
                const uint8_t * src = pa.data() + ((t / RC) * ks + d) * AB + (t % RC) * (AB / RC);
                int8_t *        dst = codes + t * c->cols + d * kp;
                if (c->bits == 8) memcpy(dst, src, kp);
                else if (c->bits == E4M3)
                    for (size_t e = 0; e < kp; ++e) {
                        uint16_t h;
                        memcpy(&h, src + 2 * e, 2);
                        dst[e] = (int8_t) glf::e4m3_of_fp16(h);
                    }
                else
                    for (size_t e = 0; e < kp; ++e) {
                        const int v = (src[e / 2] >> (4 * (e % 2))) & 0xF;
                        dst[e] = (int8_t) (v > 7 ? v - 16 : v);
                    }
            }
        return 0;
    })
}
int glint_codes_write(glint_device * dev, glint_codes * c, const int8_t * codes, const float * step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_write: NULL argument");
    if (dev->act_half && float_codes(c->bits)) return fail(dev, "glint_codes_write: with inputs=float16 the inputs are not codes");
    GUARD(dev, {
        std::vector<uint8_t> pa((size_t) c->tiles * (c->cols / kstep((int) c->bits)) * AB);
        if (c->bits == NVFP4) {
            const size_t nb = c->cols / 16;
            std::vector<uint16_t> v(c->rows * c->cols);
            std::vector<uint8_t>  bs(c->rows * nb);
            for (size_t t = 0; t < c->rows; ++t) {
                const uint8_t * src = (const uint8_t *) codes + t * (c->cols + nb);
                if (!glf::nvfp4_decode(src, c->cols, &v[t * c->cols])) return fail(dev, "glint_codes_write: not an NVFP4 code or block scale");
                memcpy(&bs[t * nb], src + c->cols, nb);
            }
            pack_act_half(v.data(), c->rows, c->cols, c->tiles, pa.data());
            dev->q.memcpy(c->scales, bs.data(), bs.size()).wait_and_throw();
        } else if (c->bits == E4M3) {
            std::vector<uint16_t> v(c->rows * c->cols);
            for (size_t i = 0; i < v.size(); ++i) {
                if ((codes[i] & 0x7F) == 0x7F) return fail(dev, "glint_codes_write: an E4M3 code is a NaN");
                glf::to_fp16(glf::e4m3_value((uint8_t) codes[i]), &v[i]);  // always exact
            }
            pack_act_half(v.data(), c->rows, c->cols, c->tiles, pa.data());
        } else pack_act(codes, c->rows, c->cols, (int) c->bits, c->tiles, pa.data());
        std::vector<float> st((size_t) c->tiles * RC, 0.0f);
        memcpy(st.data(), step, c->rows * 4);
        dev->q.memcpy(c->a, pa.data(), pa.size());
        dev->q.memcpy(c->step, st.data(), st.size() * 4).wait_and_throw();
        return 0;
    })
}

// ---- stages ----
int glint_embed(glint_device * dev, const glint_tensor * table, const int32_t * ids, uint64_t n, glint_buffer * out) {
    if (!dev || !table || !ids || !out) return fail(dev, "glint_embed: NULL argument");
    NO_F32(dev, "glint_embed", out);
    if (out->rows != n || out->cols != table->cols) return fail(dev, "glint_embed: out shape mismatch");
    for (uint64_t i = 0; i < n; ++i)
        if (ids[i] < 0 || (uint64_t) ids[i] >= table->rows) return fail(dev, "glint_embed: id out of range");
    GUARD(dev, {
        prof PF(dev, "embed/gather");
        int32_t * di = dev->take<int32_t>(n);
        const std::vector<int32_t> hi(ids, ids + n);  // heap copy: see glint_weight_upload
        dev->q.memcpy(di, hi.data(), n * 4).wait_and_throw();
        const sycl::half * tp = table->h; sycl::half * op = out->p;
        const size_t d = table->cols;
        dev->q.parallel_for(sycl::range<2>(n, d), [=](sycl::id<2> idx) { op[idx[0] * d + idx[1]] = tp[(size_t) di[idx[0]] * d + idx[1]]; });
        dev->give(di);
        return 0;
    })
}
int glint_gather(glint_device * dev, const glint_buffer * x, const int32_t * rows, uint64_t n, glint_buffer * out) {
    if (!dev || !x || !rows || !out) return fail(dev, "glint_gather: NULL argument");
    NO_F32(dev, "glint_gather", x, out);
    if (out->rows != n || out->cols != x->cols) return fail(dev, "glint_gather: out shape mismatch");
    for (uint64_t i = 0; i < n; ++i)
        if (rows[i] < 0 || (uint64_t) rows[i] >= x->rows) return fail(dev, "glint_gather: row out of range");
    glint_tensor t{ x->rows, x->cols, x->p, nullptr };
    return glint_embed(dev, &t, rows, n, out);
}

int glint_rmsnorm(glint_device * dev, const glint_buffer * x, const glint_tensor * weight, float eps, const glint_buffer * residual, glint_buffer * out) {
    if (!dev || !x || !weight || !out) return fail(dev, "glint_rmsnorm: NULL argument");
    if (weight->rows * weight->cols != x->cols || !weight->f) return fail(dev, "glint_rmsnorm: weight width mismatch");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_rmsnorm: out shape mismatch");
    if (residual && (residual->rows != x->rows || residual->cols != x->cols)) return fail(dev, "glint_rmsnorm: residual shape mismatch");
    const int kind = kind_of({ x, residual, out });
    if (kind < 0) return fail(dev, "glint_rmsnorm: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, kind ? "rmsnorm_f32" : "rmsnorm");
        if (kind) { rmsnorm_w(dev->q, x->f, weight->f, eps, residual ? residual->f : nullptr, out->f, x->rows, x->cols); return 0; }
        if (x->cols % 128 == 0) { rmsnorm(dev->q, x->p, out->p, (uint32_t) x->rows, (uint32_t) x->cols, weight->f, eps, residual ? residual->p : nullptr); return 0; }
        // widths off the register block: one work item per row
        const sycl::half * xp = x->p, * rp = residual ? residual->p : nullptr; sycl::half * op = out->p;
        const float * wp = weight->f; const size_t d = x->cols;
        dev->q.parallel_for(sycl::range<1>(x->rows), [=](sycl::id<1> t) {
            float ss = 0.0f;
            for (size_t k = 0; k < d; ++k) ss += (float) xp[t[0] * d + k] * (float) xp[t[0] * d + k];
            const float r = 1.0f / sycl::sqrt(ss / (float) d + eps);
            for (size_t k = 0; k < d; ++k) {
                float v = wp[k] * ((float) xp[t[0] * d + k] * r);
                if (rp) v += (float) rp[t[0] * d + k];
                op[t[0] * d + k] = (sycl::half) v;
            }
        });
        return 0;
    })
}

int glint_quantize(glint_device * dev, const glint_buffer * x, const glint_quant * qn, glint_codes * out) {
    if (!dev || !x || !qn || !out) return fail(dev, "glint_quantize: NULL argument");
    NO_F32(dev, "glint_quantize", x);
    if (x->cols != qn->cols || out->cols != x->cols || out->rows != x->rows || out->bits != qn->bits) return fail(dev, "glint_quantize: shape or width mismatch");
    GUARD(dev, {
        prof PF(dev, "quantize");
        if (dev->act_half && float_codes(qn->bits)) quantize_half(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, out->tiles, out->a, out->step);
        else if (qn->bits == NVFP4) quantize_nvfp4(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, out->tiles, out->a, out->scales, out->step);
        else if (qn->bits == E4M3) quantize_e4m3(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, out->tiles, out->a, out->step);
        else if (qn->bits == 8) quantize<8>(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, qn->masks, qn->alpha, out->tiles, out->a, out->step);
        else quantize<4>(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, qn->masks, qn->alpha, out->tiles, out->a, out->step);
        return 0;
    })
}

static int gemm_check(glint_device * dev, const glint_codes * a, const glint_weight * w, const char * who) {
    if (!dev || !a || !w) return fail(dev, std::string(who) + ": NULL argument");
    if (a->cols != w->cols) return fail(dev, std::string(who) + ": width mismatch");
    if (a->bits != w->bits && !(w->bits == 4 && a->bits == 8) && !(a->bits == NVFP4 && w->bits == E4M3)) return fail(dev, std::string(who) + ": this backend multiplies weights x activations of 8x8, 4x8, 4x4 and float codes with float weights only");
    return 0;
}
// One product, launched in column ranges: measured on an Arc Pro B50, a launch over 15,360 outputs
// (two stacked 7,680-output layers) runs at a third of the rate of the same work as two launches.
extern "C++" template <out_kind OUT> static void gemm_launch(glint_device * dev, const glint_codes * a, const glint_weight * w, void * y, size_t stride) {
    const uint32_t ks = (uint32_t) (a->cols / kstep((int) a->bits)), nbt = (uint32_t) (w->prows / NW);
    const size_t   el = OUT == out_kind::i32 ? 4 : 2;
    const bool     half = w->bits == 4 && a->bits == 8;
    for (uint32_t c0 = 0; c0 < nbt;) {
        uint32_t n = std::min<uint32_t>(dev->gemm_tiles, nbt - c0);
        if (nbt - c0 - n < (uint32_t) NB) n = nbt - c0;  // never leave a range narrower than one block
        gemm_shape s{ a->tiles, n, ks, (uint32_t) stride };
        const uint8_t * wp = w->w + (size_t) c0 * ks * (half ? BB / 2 : BB);
        void *          yp = (char *) y + (size_t) c0 * NW * el;
        if (float_codes(a->bits)) gemm_int<PT::fp16, MA, NB, true, OUT>(dev->q, s, {}, a->a, wp, yp, a->step, w->scale + (size_t) c0 * NW);
        else if (half) gemm_int<PT::s8, MA, NB, true, OUT, 128, true>(dev->q, s, {}, a->a, wp, yp, a->step, w->scale + (size_t) c0 * NW);
        else if (a->bits == 8) gemm_int<PT::s8, MA, NB, true, OUT>(dev->q, s, {}, a->a, wp, yp, a->step, w->scale + (size_t) c0 * NW);
        else gemm_int<PT::s4, MA, NB, true, OUT>(dev->q, s, {}, a->a, wp, yp, a->step, w->scale + (size_t) c0 * NW);
        c0 += n;
    }
}
int glint_gemm(glint_device * dev, const glint_codes * a, const glint_weight * w, glint_buffer * out) {
    if (gemm_check(dev, a, w, "glint_gemm")) return -1;
    NO_F32(dev, "glint_gemm", out);
    if (!out || out->rows != a->rows || out->cols != w->rows) return fail(dev, "glint_gemm: out shape mismatch");
    GUARD(dev, {
        char pname[48] = "gemm";
        if (dev->profile) snprintf(pname, sizeof(pname), "gemm_%llux%llu", (unsigned long long) w->rows, (unsigned long long) w->cols);
        prof PF(dev, pname);
        if (w->prows == w->rows) {  // whole tiles: scale and store from the product kernel
            gemm_launch<out_kind::f16>(dev, a, w, out->p, w->rows);
            return 0;
        }
        // an output count off the tile size: sums to a padded scratch matrix, then a separate epilogue
        int32_t * y = dev->take<int32_t>((size_t) a->tiles * RC * w->prows);
        gemm_launch<out_kind::i32>(dev, a, w, y, w->prows);
        const size_t O = w->rows, P = w->prows;
        const float * st = a->step, * sc = w->scale;
        sycl::half *  op = out->p;
        const float * yf = float_codes(a->bits) ? (const float *) y : nullptr;  // float sums in the same scratch
        dev->q.parallel_for(sycl::range<2>(a->rows, O), [=](sycl::id<2> idx) {
            op[idx[0] * O + idx[1]] = (sycl::half) ((yf ? yf[idx[0] * P + idx[1]] : (float) y[idx[0] * P + idx[1]]) * (sc[idx[1]] * st[idx[0]]));
        });
        dev->give(y);
        return 0;
    })
}
int glint_gemm_i32(glint_device * dev, const glint_codes * a, const glint_weight * w, int32_t * out) {
    if (gemm_check(dev, a, w, "glint_gemm_i32")) return -1;
    if (float_codes(a->bits)) return fail(dev, "glint_gemm_i32: float codes have no integer sums");
    if (!out) return fail(dev, "glint_gemm_i32: NULL out");
    GUARD(dev, {
        const size_t n = (size_t) a->tiles * RC * w->prows;
        int32_t * y = dev->take<int32_t>(n);
        gemm_launch<out_kind::i32>(dev, a, w, y, w->prows);
        std::vector<int32_t> hy(n);
        dev->q.memcpy(hy.data(), y, n * 4);
        dev->give(y);
        dev->q.wait_and_throw();
        for (size_t t = 0; t < a->rows; ++t) memcpy(out + t * w->rows, hy.data() + t * w->prows, w->rows * 4);
        return 0;
    })
}

int glint_swiglu(glint_device * dev, const glint_buffer * ab, glint_buffer * out) {
    if (!dev || !ab || !out) return fail(dev, "glint_swiglu: NULL argument");
    if (ab->cols != 2 * out->cols || ab->rows != out->rows) return fail(dev, "glint_swiglu: shape mismatch");
    const int kind = kind_of({ ab, out });
    if (kind < 0) return fail(dev, "glint_swiglu: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, kind ? "swiglu_f32" : "swiglu");
        if (kind) { swiglu_w(dev->q, ab->f, out->f, ab->rows, out->cols); return 0; }
        if (out->cols % 128 == 0) { swiglu(dev->q, ab->p, ab->cols, ab->p + out->cols, ab->cols, out->p, out->cols, (uint32_t) ab->rows, (uint32_t) out->cols); return 0; }
        const sycl::half * ap = ab->p; sycl::half * op = out->p; const size_t n = out->cols;
        dev->q.parallel_for(sycl::range<2>(ab->rows, n), [=](sycl::id<2> i) {
            const float a = (float) ap[i[0] * 2 * n + i[1]], b = (float) ap[i[0] * 2 * n + n + i[1]];
            op[i[0] * n + i[1]] = (sycl::half) (a * b / (1.0f + sycl::exp(-a)));
        });
        return 0;
    })
}

// The float32 product: register tiles where the shape allows, else one work item per value.
static void linear_wide(glint_device * dev, const glint_buffer * x, const glint_tensor * w, const glint_tensor * bias, glint_buffer * out) {
    char pname[48] = "linear_f32";
    if (dev->profile) snprintf(pname, sizeof(pname), "linear_f32_%llux%llu", (unsigned long long) w->rows, (unsigned long long) w->cols);
    prof PF(dev, pname);
    const float *      bf = bias ? bias->f : nullptr;
    const sycl::half * bh = bias ? bias->h : nullptr;
    if (x->cols % 16 == 0 && w->rows % 4 == 0 && !dev->vision_plain) linear_w(dev->q, x->f, w->h, bf, bh, out->f, x->rows, x->cols, w->rows);
    else linear_w_plain(dev->q, x->f, w->h, bf, bh, out->f, x->rows, x->cols, w->rows);
}

int glint_linear(glint_device * dev, const glint_buffer * x, const glint_tensor * w, glint_buffer * out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    if (w->cols != x->cols || out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear: shape mismatch");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_linear: float32 and float16 buffers in one call");
    GUARD(dev, {
        if (kind) { linear_wide(dev, x, w, nullptr, out); return 0; }
        prof PF(dev, "linear"); linear_f(dev->q, x->p, w->h, out->p, x->rows, x->cols, w->rows); return 0; })
}

int glint_conv_gate(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, glint_buffer * out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    const int kind = kind_of({ bcx, out });
    if (kind < 0) return fail(dev, "glint_conv_gate: float32 and float16 buffers in one call");
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows) return fail(dev, "glint_conv_gate: shape mismatch");
    GUARD(dev, {
        prof PF(dev, kind ? "conv_gate_f32" : "conv_gate");
        if (kind) conv_gate_w(dev->q, bcx->f, kernel->f, kernel->h, out->f, bcx->rows, kernel->rows, kernel->cols);
        else conv_gate_f(dev->q, bcx->p, kernel->h, out->p, bcx->rows, kernel->rows, kernel->cols); return 0; })
}

int glint_attention_prepare(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm,
                            float eps, double rope_theta, uint32_t rope_angles, uint64_t pos0) {
    if (!dev || !qkv || !s || !q_norm || !k_norm) return fail(dev, "glint_attention_prepare: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hd = D / 2, T = qkv->rows;
    if (D % 2 || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f) return fail(dev, "glint_attention_prepare: norm width mismatch");
    if (rope_angles > hd) return fail(dev, "glint_attention_prepare: rope_angles exceeds head_dim / 2");
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        // angle tables in the reference's float arithmetic, kept per (rows, theta, angles, start): a
        // model's layers may alternate between a few settings, and a request reuses them at every layer
        const float * cs_d = nullptr, * sn_d = nullptr;
        for (auto & r : dev->rope)
            if (r.T == T && r.hd == hd && r.theta == rope_theta && r.angles == rope_angles && r.pos0 == pos0) { cs_d = r.cs; sn_d = r.sn; }
        if (!cs_d) {
            prof PT(dev, "rope_tables");
            if (dev->rope.size() >= 4 || (!dev->rope.empty() && dev->rope[0].T != T)) {
                for (auto & r : dev->rope) { dev->disown(r.cs); dev->disown(r.sn); }
                dev->rope.clear();
            }
            std::vector<float> inv(hd, 0.0f), cs(T * hd), sn(T * hd);
            for (uint64_t i = 0; i < rope_angles; ++i) inv[i] = 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) D);
            for (uint64_t t = 0; t < T; ++t)
                for (uint64_t i = 0; i < hd; ++i) {
                    const float ang = (float) (pos0 + t) * inv[i];
                    cs[t * hd + i] = std::cos(ang); sn[t * hd + i] = std::sin(ang);
                }
            glint_device::rope_table r{ T, hd, pos0, rope_theta, rope_angles, dev->own<float>(T * hd), nullptr };
            try { r.sn = dev->own<float>(T * hd); } catch (...) { dev->disown(r.cs); throw; }
            dev->rope.push_back(r);
            dev->q.memcpy(r.cs, cs.data(), T * hd * 4);
            dev->q.memcpy(r.sn, sn.data(), T * hd * 4).wait_and_throw();
            cs_d = r.cs; sn_d = r.sn;
        }
        if (qkv->f) attn_prepare_axial_k<float>(dev->q, qkv->f, T, qkv->cols, H, Hk, D, q_norm->f, k_norm->f, eps, cs_d, sn_d);
        else attn_prepare_f(dev->q, qkv->p, T, qkv->cols, H, Hk, D, q_norm->f, k_norm->f, eps, cs_d, sn_d);
        return 0;
    })
}

int glint_attention(glint_device * dev, const glint_buffer * qkv, const glint_buffer * gate, const glint_attn_shape * s, const glint_mask * mask, uint64_t q0,
                    uint64_t nq, glint_buffer * out) {
    if (!dev || !qkv || !s || !mask || !out) return fail(dev, "glint_attention: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, T = qkv->rows;
    if (!Hk || H % Hk || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention: qkv shape mismatch");
    if (out->rows != T || out->cols != H * D) return fail(dev, "glint_attention: out must be [T, heads * head_dim]");
    if (gate && (gate->rows != T || gate->cols != H)) return fail(dev, "glint_attention: gate must be [T, heads]");
    if (q0 + nq > T) return fail(dev, "glint_attention: query rows out of range");
    const int kind = kind_of({ qkv, gate, out });
    if (kind < 0) return fail(dev, "glint_attention: float32 and float16 buffers in one call");
    if (kind) {
        if (gate || (mask->kind == GLINT_MASK_SET ? !mask->group : mask->kind != GLINT_MASK_WINDOW))
            return fail(dev, "glint_attention: float32 buffers are taken under the set and window masks without a gate only");
        if (!T) return 0;
        if (mask->kind == GLINT_MASK_WINDOW) {
            if (!mask->window) return fail(dev, "glint_attention: window must be at least 1");
            if (D > WIN_MAX_D) return fail(dev, "glint_attention: a head wider than 256 is not taken in float32 buffers under the window mask");
            if (!nq) return 0;
            GUARD(dev, {
                prof PF(dev, "attention_window_f32");
                attn_window_w(dev->q, qkv->f, out->f, q0, nq, qkv->cols, H, Hk, D, mask->window);
                return 0;
            })
        }
        if (D != 16 && D != 32 && D != 64 && D != 72 && D != 128) return fail(dev, "glint_attention: head_dim must be 16, 32, 64, 72 or 128 in float32 buffers on this backend");
        GUARD(dev, {
            prof PF(dev, "attention_f32");
            const uint64_t nb = (T + 15) / 16;
            std::vector<int32_t> gp(nb * 16, 0);
            memcpy(gp.data(), mask->group, T * 4);
            int32_t * gd = dev->take<int32_t>(gp.size());
            float *   kp = dev->take<float>(Hk * nb * D * 16);
            dev->q.memcpy(gd, gp.data(), gp.size() * 4).wait_and_throw();
            attn_pack_w(dev->q, qkv->f, qkv->cols, T, H, Hk, D, kp);
            dev->give(gd); dev->give(kp);  // in-order queue: still ours until the kernel below has run
            attn_w_args a{ qkv->f, qkv->cols, (uint32_t) T, (uint32_t) H, (uint32_t) Hk, (uint32_t) std::min<uint64_t>(mask->state_len, T), gd, out->f, (uint32_t) q0, (uint32_t) nq, kp };
            switch (D) {
                case 16: attention_w<16>(dev->q, a); break;
                case 32: attention_w<32>(dev->q, a); break;
                case 64: attention_w<64>(dev->q, a); break;
                case 72: attention_w<72>(dev->q, a); break;
                default: attention_w<128>(dev->q, a); break;
            }
            return 0;
        })
    }
    if (mask->kind == GLINT_MASK_SET) { if (!mask->group) return fail(dev, "glint_attention: set mask needs group ids"); }
    else if (mask->kind == GLINT_MASK_WINDOW) { if (!mask->window) return fail(dev, "glint_attention: window must be at least 1"); }
    else if (mask->kind == GLINT_MASK_BRANCH) { if (!mask->group && mask->state_len < T) return fail(dev, "glint_attention: branch mask needs group ids for the rows after the state"); }
    else if (mask->kind != GLINT_MASK_NEAR) return fail(dev, "glint_attention: unknown mask kind");
    if (!T) return 0;
    // kernel modes: 0 window, 1 set, 2 branch, 3 near; a branch mask with no rows after the state is plain
    // causal attention, and a window wider than the input is the input
    const uint32_t mode = mask->kind == GLINT_MASK_SET ? 1 : mask->kind == GLINT_MASK_BRANCH && mask->state_len < T ? 2 : mask->kind == GLINT_MASK_NEAR ? 3 : 0;
    const uint32_t window = mask->kind == GLINT_MASK_WINDOW || mode == 3 ? (uint32_t) std::min<uint64_t>(mask->window, T) : (uint32_t) T;
    if (D % 16 || D > 256) return fail(dev, "glint_attention: head_dim must be a multiple of 16, at most 256, on this backend");
    GUARD(dev, {
        prof PF(dev, "attention");
        const uint64_t nb = (T + 15) / 16, ns = D / 16, tiles = (T + 7) / 8;
        attn_args a{ qkv->p, qkv->cols, (uint32_t) T, (uint32_t) H, (uint32_t) Hk, mode, window,
                     mode == 3 ? 0u : (uint32_t) std::min<uint64_t>(mask->state_len, T), nullptr, nullptr, gate ? gate->p : nullptr, out->p, (uint32_t) q0, (uint32_t) nq, nullptr, nullptr };
        if (a.mode) {  // uploaded once per request: the same ids come with every masked layer
            // a branch mask's ids are defined only after the state
            std::vector<int32_t> ids(T, 0);
            const uint64_t from = mode == 2 ? a.state_len : 0;
            if (mask->group) std::copy(mask->group + from, mask->group + T, ids.begin() + from);  // none (near mask only): all rows are one sequence
            if (dev->group_host != ids || dev->group_state != a.state_len || dev->group_mode != mode) {
                dev->group_host = ids;
                dev->group_state = a.state_len;
                dev->group_mode = mode;
                // the key blocks each tile of 8 query rows can see: all of them for a state row, else
                // from the state's first block to the last row of the tile's groups
                std::unordered_map<int32_t, uint32_t> last;
                for (uint64_t t = a.state_len; t < T; ++t) last[ids[t]] = (uint32_t) t;
                std::vector<uint32_t> br(tiles * 4, 0);
                std::vector<int32_t>  gp(nb * 16, 0);
                memcpy(gp.data(), ids.data(), T * 4);
                for (uint64_t tl = 0; mode == 1 && tl < tiles; ++tl) {
                    uint32_t lo = (uint32_t) nb, hi = 0;
                    for (uint64_t i = tl * 8; i < std::min<uint64_t>(tl * 8 + 8, T); ++i) {
                        if (i < a.state_len) { lo = 0; hi = (uint32_t) nb; break; }
                        const uint32_t e = last[mask->group[i]] / 16 + 1;
                        hi = std::max(hi, e);
                        lo = 0;  // the state's blocks come first; a group's own first block is not tracked
                    }
                    br[4 * tl] = std::min(lo, hi); br[4 * tl + 1] = hi;
                }
                // branch mask: the state's blocks up to the tile's last row, then from the first row
                // of the tile's branches to its last row; the branches in between are skipped
                std::unordered_map<int32_t, uint32_t> first;
                for (uint64_t t = T; mode == 2 && t-- > a.state_len;) first[mask->group[t]] = (uint32_t) t;
                for (uint64_t tl = 0; mode == 2 && tl < tiles; ++tl) {
                    const uint64_t imax = std::min<uint64_t>(tl * 8 + 8, T) - 1;
                    const uint32_t e1 = (uint32_t) ((std::min<uint64_t>(a.state_len, imax + 1) + 15) / 16);
                    uint32_t lo = (uint32_t) nb, hi = 0;
                    for (uint64_t i = std::max<uint64_t>(tl * 8, a.state_len); i <= imax; ++i) {
                        lo = std::min(lo, first[mask->group[i]] / 16);
                        hi = (uint32_t) (i / 16 + 1);
                    }
                    lo = std::max(lo, e1);
                    br[4 * tl + 1] = e1;
                    if (lo < hi) { br[4 * tl + 2] = lo; br[4 * tl + 3] = hi; }
                }
                // near mask: the rows of the sequences the tile's rows belong to; the kernel cuts them to its
                // window, so the layers of a request, whatever their windows, share one upload
                if (mode == 3) {
                    std::vector<uint32_t> lo(T), hi(T);
                    for (uint64_t t = 0; t < T; ++t) lo[t] = t && ids[t] == ids[t - 1] ? lo[t - 1] : (uint32_t) t;
                    for (uint64_t t = T; t-- > 0;) hi[t] = t + 1 < T && ids[t] == ids[t + 1] ? hi[t + 1] : (uint32_t) t + 1;
                    for (uint64_t tl = 0; tl < tiles; ++tl) { br[4 * tl] = lo[tl * 8]; br[4 * tl + 1] = hi[std::min<uint64_t>(tl * 8 + 8, T) - 1]; }
                }
                dev->disown(dev->group_dev); dev->group_dev = nullptr;
                dev->disown(dev->blocks_dev); dev->blocks_dev = nullptr;
                dev->group_dev = dev->own<int32_t>(gp.size());
                dev->blocks_dev = dev->own<uint32_t>(br.size());
                dev->q.memcpy(dev->group_dev, gp.data(), gp.size() * 4);
                dev->q.memcpy(dev->blocks_dev, br.data(), br.size() * 4).wait_and_throw();
            }
            a.group = dev->group_dev; a.blocks = dev->blocks_dev;
        }
        // K and V as dpas operands, repacked on every call (cheap beside the products; a host that
        // splits one layer into many small query ranges pays it once per range)
        sycl::half * pk = dev->take<sycl::half>(Hk * nb * ns * 256), * pv = dev->take<sycl::half>(Hk * nb * ns * 256);
        attn_pack(dev->q, qkv->p, qkv->cols, T, H, Hk, D, pk, pv);
        dev->give(pk); dev->give(pv);  // in-order queue: still ours until the kernel below has run
        a.kp = pk; a.vp = pv;
        switch (ns) {
            case 1: attention_x<1>(dev->q, a); break;
            case 2: attention_x<2>(dev->q, a); break;
            case 4: attention_x<4>(dev->q, a); break;
            case 8: attention_x<8>(dev->q, a); break;
            case 16: attention_x<16>(dev->q, a); break;
            default: return fail(dev, "glint_attention: head_dim must be 16, 32, 64, 128 or 256 on this backend");
        }
        return 0;
    })
}

int glint_head(glint_device * dev, const glint_buffer * x, const glint_tensor * table, const int32_t * token_ids, uint64_t n_tokens, float * out) {
    if (!dev || !x || !table || !token_ids || !out) return fail(dev, "glint_head: NULL argument");
    NO_F32(dev, "glint_head", x);
    if (x->cols != table->cols) return fail(dev, "glint_head: width mismatch");
    for (uint64_t j = 0; j < n_tokens; ++j)
        if (token_ids[j] < 0 || (uint64_t) token_ids[j] >= table->rows) return fail(dev, "glint_head: token id out of range");
    GUARD(dev, {
        prof_report(dev, x->rows);
        const std::vector<int32_t> hi(token_ids, token_ids + n_tokens);
        int32_t * di = dev->take<int32_t>(n_tokens);
        float *   dout = dev->take<float>(x->rows * n_tokens);
        dev->q.memcpy(di, hi.data(), n_tokens * 4);
        head_f(dev->q, x->p, table->h, di, dout, x->rows, n_tokens, x->cols);
        std::vector<float> res(x->rows * n_tokens);
        dev->q.memcpy(res.data(), dout, res.size() * 4);
        dev->give(di); dev->give(dout);
        dev->q.wait_and_throw();
        memcpy(out, res.data(), res.size() * 4);
        return 0;
    })
}

// ---- feature level 2: stage operations ----
int glint_get_features(glint_device * dev, glint_features * f) {
    if (!dev || !f) return fail(dev, "glint_get_features: NULL argument");
    if (f->struct_size < 2 * sizeof(uint32_t)) return fail(dev, "glint_get_features: struct_size too small");
    glint_features mine{};
    mine.struct_size = std::min<uint32_t>(f->struct_size, sizeof(glint_features));
    mine.feature_level = GLINT_ABI_FEATURE_LEVEL_ENCODER;
    mine.ops = GLINT_OP_ADD | GLINT_OP_LINEAR_BIAS | GLINT_OP_ATTENTION_ROPE | GLINT_OP_GATE | GLINT_OP_GDN | GLINT_OP_POINTER_HEAD | GLINT_OP_MASK_BRANCH |
               GLINT_OP_GDN_BRANCH | GLINT_OP_SCATTER | GLINT_OP_LAYERNORM | GLINT_OP_GELU | GLINT_OP_MERGE_ROWS | GLINT_OP_CONV2D_GATE |
               GLINT_OP_ATTENTION_AXIAL | GLINT_OP_CONV_BRANCH | GLINT_OP_ATTENTION_TABLE |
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

int glint_add(glint_device * dev, const glint_buffer * a, const glint_buffer * b, glint_buffer * out) {
    if (!dev || !a || !b || !out) return fail(dev, "glint_add: NULL argument");
    if (a->rows != b->rows || a->cols != b->cols || out->rows != a->rows || out->cols != a->cols) return fail(dev, "glint_add: shape mismatch");
    const int kind = kind_of({ a, b, out });
    if (kind < 0) return fail(dev, "glint_add: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, kind ? "add_f32" : "add");
        const size_t n = a->rows * a->cols;
        if (kind) { add_w(dev->q, a->f, b->f, out->f, n); return 0; }
        add_f(dev->q, a->p, b->p, out->p, n);
        return 0;
    })
}

int glint_gate(glint_device * dev, const glint_buffer * x, const glint_buffer * gate, glint_buffer * out) {
    if (!dev || !x || !gate || !out) return fail(dev, "glint_gate: NULL argument");
    NO_F32(dev, "glint_gate", x, gate, out);
    if (gate->rows != x->rows || gate->cols != x->cols || out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gate: shape mismatch");
    GUARD(dev, {
        prof PF(dev, "gate");
        gate_f(dev->q, x->p, gate->p, out->p, x->rows * x->cols);
        return 0;
    })
}

int glint_linear_bias(glint_device * dev, const glint_buffer * x, const glint_tensor * w, const glint_tensor * bias, glint_buffer * out) {
    if (!dev || !x || !w || !bias || !out) return fail(dev, "glint_linear_bias: NULL argument");
    if (w->cols != x->cols) return fail(dev, "glint_linear_bias: weight width mismatch");
    if (bias->rows * bias->cols != w->rows) return fail(dev, "glint_linear_bias: bias must be [1, w.rows]");
    if (out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear_bias: out must be [x.rows, w.rows]");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_linear_bias: float32 and float16 buffers in one call");
    GUARD(dev, {
        if (kind) { linear_wide(dev, x, w, bias, out); return 0; }
        prof PF(dev, "linear_bias");
        linear_bias_f(dev->q, x->p, w->h, bias->h, out->p, x->rows, x->cols, w->rows);
        return 0;
    })
}

int glint_attention_prepare_rope(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm,
                                 float eps, double rope_theta, uint32_t rope_dim, const int32_t * positions) {
    if (!dev || !qkv || !s || !q_norm != !k_norm) return fail(dev, "glint_attention_prepare_rope: NULL argument");
    NO_F32(dev, "glint_attention_prepare_rope", qkv);
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hr = rope_dim / 2, T = qkv->rows;
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_rope: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (q_norm && (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f))
        return fail(dev, "glint_attention_prepare_rope: norm width mismatch");
    if (rope_dim % 2 || rope_dim > D) return fail(dev, "glint_attention_prepare_rope: rope_dim must be even and at most head_dim");
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        std::vector<int32_t> pos(T);
        for (uint64_t t = 0; t < T; ++t) pos[t] = positions ? positions[t] : (int32_t) t;
        // angle tables in the reference's float arithmetic, kept per (positions, theta, width): the
        // attention layers of a request all ask for the same one
        const float * cs_d = nullptr, * sn_d = nullptr;
        for (auto & r : dev->rope2)
            if (r.T == T && r.hr == hr && r.theta == rope_theta && r.pos == pos) { cs_d = r.cs; sn_d = r.sn; }
        if (!cs_d) {
            prof PT(dev, "rope_tables");
            if (dev->rope2.size() >= 4 || (!dev->rope2.empty() && dev->rope2[0].T != T)) {
                for (auto & r : dev->rope2) { dev->disown(r.cs); dev->disown(r.sn); }
                dev->rope2.clear();
            }
            std::vector<float> inv(hr), cs(T * hr + 1), sn(T * hr + 1);
            for (uint64_t i = 0; i < hr; ++i) inv[i] = 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) rope_dim);
            for (uint64_t t = 0; t < T; ++t)
                for (uint64_t i = 0; i < hr; ++i) {
                    const float ang = (float) pos[t] * inv[i];
                    cs[t * hr + i] = std::cos(ang); sn[t * hr + i] = std::sin(ang);
                }
            glint_device::rope2_table r{ T, hr, rope_theta, pos, dev->own<float>(cs.size()), nullptr };
            try { r.sn = dev->own<float>(sn.size()); } catch (...) { dev->disown(r.cs); throw; }
            dev->rope2.push_back(r);
            dev->q.memcpy(r.cs, cs.data(), cs.size() * 4);
            dev->q.memcpy(r.sn, sn.data(), sn.size() * 4).wait_and_throw();
            cs_d = r.cs; sn_d = r.sn;
        }
        attn_prepare_rope_f(dev->q, qkv->p, T, qkv->cols, H, Hk, D, hr, q_norm ? q_norm->f : nullptr, k_norm ? k_norm->f : nullptr, eps, cs_d, sn_d);
        return 0;
    })
}

namespace {
// A (possibly branched) sequence as the header defines it: the row before each row on its own chain
// (-1: none) and each row's position.
void chain_of(const glint_run_context * ctx, uint64_t T, std::vector<int32_t> & pred, std::vector<int32_t> * pos) {
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
    pred.resize(T);
    if (pos) pos->resize(T);
    for (uint64_t t = 0; t < T; ++t) {
        const bool first = t >= state && (t == state || ctx->group[t] != ctx->group[t - 1]);
        pred[t] = first ? (int32_t) state - 1 : (int32_t) t - 1;
        if (pos) (*pos)[t] = pred[t] < 0 ? (int32_t) (ctx ? ctx->pos0 : 0) : (*pos)[pred[t]] + 1;
    }
}

// The chain on the device (pred_dev, flags_dev), uploaded once per request: every layer that follows it
// walks the same one. Returns the state's length, at most T.
uint64_t chain_upload(glint_device * dev, const glint_run_context * ctx, uint64_t T) {
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
    std::vector<int32_t> pred, flags(T, 0);
    chain_of(ctx, T, pred, nullptr);
    for (uint64_t t = state; t < T; ++t)
        if (pred[t] == (int32_t) state - 1) flags[t] |= state ? 1 : 4;
    if (state && state < T) flags[state - 1] |= 2;
    if (pred != dev->seq_pred || flags != dev->seq_flags) {
        dev->disown(dev->pred_dev); dev->pred_dev = nullptr;
        dev->disown(dev->flags_dev); dev->flags_dev = nullptr;
        dev->seq_pred.clear(); dev->seq_flags.clear();
        dev->pred_dev = dev->own<int32_t>(T);
        dev->flags_dev = dev->own<int32_t>(T);
        dev->disown(dev->runs_dev); dev->runs_dev = nullptr; dev->n_runs = 0;
        std::vector<int32_t> runs;
        for (uint64_t t = 0; !state && t < T; ++t) {
            if (flags[t] & 4) { if (!runs.empty()) runs.push_back((int32_t) t); runs.push_back((int32_t) t); }
        }
        if (runs.size() > 1) {
            runs.push_back((int32_t) T);
            dev->runs_dev = dev->own<int32_t>(runs.size());
            dev->q.memcpy(dev->runs_dev, runs.data(), runs.size() * 4);
        }
        dev->q.memcpy(dev->pred_dev, pred.data(), T * 4);
        dev->q.memcpy(dev->flags_dev, flags.data(), T * 4).wait_and_throw();
        dev->n_runs = (uint32_t) (runs.size() / 2);
        dev->seq_pred = pred; dev->seq_flags = flags;
    }
    return state;
}
}  // namespace

int glint_conv_gate_branch(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, const glint_run_context * ctx, glint_buffer * out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate_branch: NULL argument");
    if (!ctx || ctx->state_len >= bcx->rows) return glint_conv_gate(dev, bcx, kernel, out);
    NO_F32(dev, "glint_conv_gate_branch", bcx, out);
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows || kernel->cols < 1) return fail(dev, "glint_conv_gate_branch: shape mismatch");
    if (out->p == bcx->p) return fail(dev, "glint_conv_gate_branch: out must not alias bcx");
    if (!ctx->group) return fail(dev, "glint_conv_gate_branch: a branched sequence needs group ids for the rows after the state");
    GUARD(dev, {
        prof PF(dev, "conv_gate");
        chain_upload(dev, ctx, bcx->rows);
        conv_gate_branch_f(dev->q, bcx->p, kernel->h, dev->pred_dev, out->p, bcx->rows, kernel->rows, kernel->cols);
        return 0;
    })
}

int glint_gdn(glint_device * dev, const glint_buffer * qkv, const glint_buffer * z, const glint_buffer * ab, const glint_gdn_shape * s,
              const glint_tensor * kernel, const glint_tensor * a_log, const glint_tensor * dt_bias, const glint_tensor * norm, float eps,
              const glint_run_context * ctx, glint_buffer * out) {
    if (!dev || !qkv || !z || !ab || !s || !kernel || !a_log || !dt_bias || !norm || !out) return fail(dev, "glint_gdn: NULL argument");
    NO_F32(dev, "glint_gdn", qkv, z, ab, out);
    const uint64_t Hk = s->key_heads, Hv = s->value_heads, Dk = s->key_dim, Dv = s->value_dim, T = qkv->rows;
    if (!Hk || !Hv || Hv % Hk || !Dk || !Dv) return fail(dev, "glint_gdn: value_heads must be a multiple of key_heads");
    const uint64_t C = 2 * Hk * Dk + Hv * Dv, K = kernel->cols;
    if (qkv->cols != C || kernel->rows != C || K < 1) return fail(dev, "glint_gdn: qkv and kernel must have 2 Hk Dk + Hv Dv channels");
    if (z->rows != T || z->cols != Hv * Dv || ab->rows != T || ab->cols != 2 * Hv) return fail(dev, "glint_gdn: z must be [T, Hv Dv] and ab [T, 2 Hv]");
    if (a_log->rows * a_log->cols != Hv || dt_bias->rows * dt_bias->cols != Hv || norm->rows * norm->cols != Dv || !a_log->f || !dt_bias->f || !norm->f)
        return fail(dev, "glint_gdn: a_log and dt_bias must hold Hv values, norm Dv");
    if (out->rows != T || out->cols != Hv * Dv) return fail(dev, "glint_gdn: out must be [T, Hv Dv]");
    if (out == qkv || out == z || out == ab || out->p == qkv->p || out->p == z->p || out->p == ab->p) return fail(dev, "glint_gdn: out must not alias an input");
    if (ctx && ctx->state_len < T && !ctx->group) return fail(dev, "glint_gdn: a branched sequence needs group ids for the rows after the state");
    if (Dk > 256) return fail(dev, "glint_gdn: key_dim above 256 is not supported on this backend");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "gdn");
        uint32_t N = 16;
        while (N < Dk) N *= 2;
        const uint32_t G = N > 128 ? 8 : 16, Dvp = (uint32_t) ((Dv + G - 1) / G * G);
        const bool     whole = Dk % 128 == 0 && Dv % 128 == 0;  // every head is whole 128-channel blocks
        const uint64_t state = chain_upload(dev, ctx, T);
        gdn_args a{ qkv->p, z->p, ab->p, kernel->h, a_log->f, dt_bias->f, norm->f, dev->pred_dev, dev->flags_dev,
                    dev->take<float>(Hk * T * 2 * N), dev->take<float>(T * Hv * Dvp), dev->take<float>(T * Hv * 2),
                    whole ? dev->take<float>(K * C) : nullptr, state && state < T ? dev->take<float>(Hv * Dvp * N) : nullptr, out->p,
                    (uint32_t) T, (uint32_t) Hk, (uint32_t) Hv, (uint32_t) Dk, (uint32_t) Dv, (uint32_t) K, N, Dvp, eps };
        // in-order queue: the scratch is still ours until the kernels below have run
        dev->give(a.kq); dev->give(a.vo); dev->give(a.db); dev->give(a.kt); dev->give(a.kept);
        if (dev->gdn_chains && dev->n_runs > 1) { a.runs = dev->runs_dev; a.n_runs = dev->n_runs; }
        { prof P0(dev, "gdn_aux"); gdn_aux(dev->q, a, whole); }
        { prof P1(dev, "gdn_pre"); if (whole) gdn_pre_x(dev->q, a); else gdn_pre(dev->q, a); }
        {
            prof P2(dev, "gdn_scan");
            switch (N) {
                case 16: gdn_scan<16, 16>(dev->q, a); break;
                case 32: gdn_scan<32, 16>(dev->q, a); break;
                case 64: gdn_scan<64, 16>(dev->q, a); break;
                case 128: gdn_scan<128, 16>(dev->q, a); break;
                default: gdn_scan<256, 8>(dev->q, a); break;
            }
        }
        { prof P3(dev, "gdn_post"); if (whole) gdn_post_x(dev->q, a); else gdn_post(dev->q, a); }
        return 0;
    })
}

int glint_pointer_head(glint_device * dev, const glint_buffer * x, const glint_pointer * head, const uint32_t * counts, uint64_t n_questions, float * out) {
    if (!dev || !x || !head || !counts || !out) return fail(dev, "glint_pointer_head: NULL argument");
    NO_F32(dev, "glint_pointer_head", x);
    if (!head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, "glint_pointer_head: NULL tensor in the head");
    const uint64_t d = x->cols, p = head->wq->rows;
    if (head->wq->cols != d || head->wk->cols != d || head->wk->rows != p || head->bq->rows * head->bq->cols != p || head->bk->rows * head->bk->cols != p)
        return fail(dev, "glint_pointer_head: wq and wk must be [p, x.cols], bq and bk [1, p]");
    uint64_t n = 0;
    for (uint64_t i = 0; i < n_questions; ++i) {
        if (counts[i] < 1) return fail(dev, "glint_pointer_head: a question has at least its decide row");
        n += counts[i];
    }
    if (n != x->rows) return fail(dev, "glint_pointer_head: x must hold sum(counts) rows");
    if (!n) return 0;
    GUARD(dev, {
        prof_report(dev, x->rows);
        std::vector<int32_t> decide(n);
        for (uint64_t i = 0, row = 0; i < n_questions; row += counts[i++])
            for (uint64_t j = 0; j < counts[i]; ++j) decide[row + j] = (int32_t) row;
        int32_t * dd = dev->take<int32_t>(n);
        float *   proj = dev->take<float>(n * p), * dout = dev->take<float>(n);
        dev->q.memcpy(dd, decide.data(), n * 4);
        pointer_head_f(dev->q, x->p, head->wq->h, head->bq->h, head->wk->h, head->bk->h, dd, head->scale, proj, dout, n, d, p);
        std::vector<float> res(n);
        dev->q.memcpy(res.data(), dout, n * 4);
        dev->give(dd); dev->give(proj); dev->give(dout);
        dev->q.wait_and_throw();
        for (uint64_t r = 0, at = 0; r < n; ++r)
            if ((uint64_t) decide[r] != r) out[at++] = res[r];
        return 0;
    })
}

// ---- feature level 3: the vision path ----
int glint_scatter(glint_device * dev, const glint_buffer * src, const int32_t * rows, uint64_t n, glint_buffer * dst) {
    if (!dev || !src || !dst || (!rows && n)) return fail(dev, "glint_scatter: NULL argument");
    if (src->rows != n || src->cols != dst->cols) return fail(dev, "glint_scatter: src must be [n, dst.cols]");
    for (uint64_t r = 0; r < n; ++r)
        if (rows[r] < 0 || (uint64_t) rows[r] >= dst->rows) return fail(dev, "glint_scatter: row out of range");
    if (dst->f && !src->f) return fail(dev, "glint_scatter: float16 rows are not scattered into a float32 buffer");
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "scatter");
        int32_t * di = dev->take<int32_t>(n);
        const std::vector<int32_t> hi(rows, rows + n);  // heap copy: see glint_weight_upload
        dev->q.memcpy(di, hi.data(), n * 4).wait_and_throw();
        const size_t d = src->cols;
        if (src->f && dst->f) scatter_k<float, float>(dev->q, src->f, di, dst->f, n, d);
        else if (src->f) scatter_k<float, sycl::half>(dev->q, src->f, di, dst->p, n, d);
        else scatter_k<sycl::half, sycl::half>(dev->q, src->p, di, dst->p, n, d);
        dev->give(di);
        return 0;
    })
}

int glint_layernorm(glint_device * dev, const glint_buffer * x, const glint_tensor * weight, const glint_tensor * bias, float eps, glint_buffer * out) {
    if (!dev || !x || !weight || !bias || !out) return fail(dev, "glint_layernorm: NULL argument");
    const uint64_t d = x->cols;
    if (weight->rows * weight->cols != d || bias->rows * bias->cols != d || !weight->f || !bias->f) return fail(dev, "glint_layernorm: weight and bias must be [1, cols]");
    if (out->rows != x->rows || out->cols != d) return fail(dev, "glint_layernorm: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_layernorm: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "layernorm");
        if (kind) layernorm_k<float>(dev->q, x->f, weight->f, bias->f, eps, out->f, x->rows, d);
        else layernorm_k<sycl::half>(dev->q, x->p, weight->f, bias->f, eps, out->p, x->rows, d);
        return 0;
    })
}

int glint_gelu(glint_device * dev, const glint_buffer * x, glint_buffer * out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gelu: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_gelu: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "gelu");
        if (kind) gelu_k<float>(dev->q, x->f, out->f, x->rows * x->cols);
        else gelu_k<sycl::half>(dev->q, x->p, out->p, x->rows * x->cols);
        return 0;
    })
}

int glint_merge_rows(glint_device * dev, const glint_buffer * x, uint32_t n, glint_buffer * out) {
    if (!dev || !x || !out) return fail(dev, "glint_merge_rows: NULL argument");
    if (n == 0 || x->rows % n) return fail(dev, "glint_merge_rows: x.rows must be a multiple of n");
    if (out == x || out->rows != x->rows / n || out->cols != x->cols * n) return fail(dev, "glint_merge_rows: out must be [x.rows / n, x.cols * n]");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_merge_rows: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "merge_rows");
        // rows are contiguous in both layouts: the values in order
        if (kind) dev->q.memcpy(out->f, x->f, x->rows * x->cols * 4);
        else dev->q.memcpy(out->p, x->p, x->rows * x->cols * 2);
        return 0;
    })
}

int glint_conv2d_gate(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, const glint_grid * grid, glint_buffer * out) {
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
        if (kind) conv2d_gate_k<float>(dev->q, bcx->f, kernel->f, kernel->h, out->f, (uint32_t) H, (uint32_t) W, (uint32_t) m, (uint32_t) C, (uint32_t) K);
        else conv2d_gate_k<sycl::half>(dev->q, bcx->p, kernel->f, kernel->h, out->p, (uint32_t) H, (uint32_t) W, (uint32_t) m, (uint32_t) C, (uint32_t) K);
        return 0;
    })
}

int glint_attention_prepare_axial(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm,
                                  float eps, double rope_theta, const int32_t * pos_y, const int32_t * pos_x) {
    if (!dev || !qkv || !s || !pos_y || !pos_x) return fail(dev, "glint_attention_prepare_axial: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hd = D / 2, quarter = D / 4, T = qkv->rows;
    if (D == 0 || D % 4) return fail(dev, "glint_attention_prepare_axial: head_dim must be a multiple of 4");
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_axial: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if ((q_norm && (q_norm->rows * q_norm->cols != D || !q_norm->f)) || (k_norm && (k_norm->rows * k_norm->cols != D || !k_norm->f)))
        return fail(dev, "glint_attention_prepare_axial: norm width mismatch");
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare_axial");
        // angle tables in the reference's float arithmetic, kept per frame shape: the attention
        // layers of a frame all ask for the same one
        const std::vector<int32_t> py(pos_y, pos_y + T), px(pos_x, pos_x + T);
        const float * cs_d = nullptr, * sn_d = nullptr;
        for (auto & r : dev->axial)
            if (r.T == T && r.hd == hd && r.theta == rope_theta && r.py == py && r.px == px) { cs_d = r.cs; sn_d = r.sn; }
        if (!cs_d) {
            prof PT(dev, "rope_tables");
            if (dev->axial.size() >= 2) {
                for (auto & r : dev->axial) { dev->disown(r.cs); dev->disown(r.sn); }
                dev->axial.clear();
            }
            std::vector<float> inv(quarter), cs(T * hd), sn(T * hd);
            for (uint64_t i = 0; i < quarter; ++i) inv[i] = 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) hd);
            for (uint64_t t = 0; t < T; ++t)
                for (uint64_t i = 0; i < hd; ++i) {
                    const float ang = (float) (i < quarter ? py[t] : px[t]) * inv[i % quarter];
                    cs[t * hd + i] = std::cos(ang); sn[t * hd + i] = std::sin(ang);
                }
            glint_device::axial_table r{ T, hd, rope_theta, py, px, dev->own<float>(cs.size()), nullptr };
            try { r.sn = dev->own<float>(sn.size()); } catch (...) { dev->disown(r.cs); throw; }
            dev->axial.push_back(r);
            dev->q.memcpy(r.cs, cs.data(), cs.size() * 4);
            dev->q.memcpy(r.sn, sn.data(), sn.size() * 4).wait_and_throw();
            cs_d = r.cs; sn_d = r.sn;
        }
        const float * qn = q_norm ? q_norm->f : nullptr, * kn = k_norm ? k_norm->f : nullptr;
        if (qkv->f) attn_prepare_axial_k<float>(dev->q, qkv->f, T, qkv->cols, H, Hk, D, qn, kn, eps, cs_d, sn_d);
        else attn_prepare_axial_k<sycl::half>(dev->q, qkv->p, T, qkv->cols, H, Hk, D, qn, kn, eps, cs_d, sn_d);
        return 0;
    })
}

int glint_graph_run_features(glint_device * dev, const glint_graph *, const glint_forward_request *, const glint_buffer *, const int32_t *, uint64_t, float *) {
    NOT_YET(dev, "glint_graph_run_features");
}

// ---- attention without Q/K norms: the rotary embedding by a table of frequencies ----
int glint_attention_prepare_table(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_rope_table * rope, const int32_t * positions) {
    if (!dev || !qkv || !s || !rope || !rope->inv_freq) return fail(dev, "glint_attention_prepare_table: NULL argument");
    NO_F32(dev, "glint_attention_prepare_table", qkv);
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hd = D / 2, T = qkv->rows;
    if (!D || qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_table: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if (D % 2 || rope->pairs != hd) return fail(dev, "glint_attention_prepare_table: the table must hold head_dim / 2 frequencies");
    std::vector<int32_t> pos(T);
    for (uint64_t t = 0; t < T; ++t) {
        pos[t] = positions ? positions[t] : (int32_t) t;
        if (pos[t] < 0) return fail(dev, "glint_attention_prepare_table: a position is negative");
    }
    if (!T) return 0;
    GUARD(dev, {
        prof PF(dev, "attn_prepare");
        // tables in float32 as the reference model forms them, kept while the layers of a request ask for the same one
        const std::vector<float> inv(rope->inv_freq, rope->inv_freq + hd);
        const glint_device::rope3_table * use = nullptr;
        for (auto & r : dev->rope3)
            if (r.span == rope->scale_span && r.beta == rope->scale_beta && r.inv == inv && r.pos == pos) use = &r;
        if (!use) {
            prof PT(dev, "rope_tables");
            for (auto & r : dev->rope3) { dev->disown(r.cs); dev->disown(r.sn); dev->disown(r.qs); }
            dev->rope3.clear();
            std::vector<float> cs(T * hd), sn(T * hd), qs(T, 1.0f);
            for (uint64_t t = 0; t < T; ++t) {
                const float p = (float) pos[t];
                if (rope->scale_span) qs[t] = 1.0f + (float) rope->scale_beta * std::log(1.0f + std::floor(p / (float) rope->scale_span));
                for (uint64_t i = 0; i < hd; ++i) { const float ang = p * inv[i]; cs[t * hd + i] = std::cos(ang); sn[t * hd + i] = std::sin(ang); }
            }
            dev->rope3.push_back({ inv, rope->scale_span, rope->scale_beta, pos, nullptr, nullptr, nullptr });
            auto & r = dev->rope3.back();
            try { r.cs = dev->own<float>(T * hd); r.sn = dev->own<float>(T * hd); r.qs = dev->own<float>(T); }
            catch (...) { for (float * p : { r.cs, r.sn, r.qs }) if (p) dev->disown(p); dev->rope3.pop_back(); throw; }
            dev->q.memcpy(r.cs, cs.data(), T * hd * 4);
            dev->q.memcpy(r.qs, qs.data(), T * 4);
            dev->q.memcpy(r.sn, sn.data(), T * hd * 4).wait_and_throw();
            use = &r;
        }
        attn_prepare_table_f(dev->q, qkv->p, T, qkv->cols, H, Hk, D, use->cs, use->sn, use->qs);
        return 0;
    })
}
// One chain with one group id for every row: the only context a block with full attention takes.
static bool one_chain(const glint_run_context * ctx, uint64_t T) {
    if (ctx->state_len != T || !ctx->group) return false;
    for (uint64_t t = 1; t < T; ++t)
        if (ctx->group[t] != ctx->group[0]) return false;
    return true;
}

// ---- level 2: blocks, as the stage operations in the order the header writes them ----
#include "../glint_encoder.h"

struct glint_block {
    uint32_t kind;
    glenc::Block enc;
    glint_conv_block conv; glint_attention_block attn; glint_ffn_block ffn;
    glint_gdn_block gdn; glint_gated_attention_block gattn;
    glint_plain_attention_block pattn; std::vector<float> inv_freq;  // what pattn.rope points at
};
int glint_block_create(glint_device * dev, uint32_t kind, const void * desc, glint_block ** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    *out = nullptr;
    if (glenc::is_block(kind)) GUARD(dev, {
        std::unique_ptr<glint_block> e(new glint_block{});
        e->kind = kind;
        glenc::block_init(dev, kind, desc, &e->enc);
        *out = e.release();
        return 0;
    })
    auto * b = new glint_block{};
    b->kind = kind;
    if (kind == GLINT_BLOCK_CONV || kind == GLINT_BLOCK_CONV_BRANCH) b->conv = *(const glint_conv_block *) desc;
    else if (kind == GLINT_BLOCK_ATTENTION) b->attn = *(const glint_attention_block *) desc;
    else if (kind == GLINT_BLOCK_FFN) b->ffn = *(const glint_ffn_block *) desc;
    else if (kind == GLINT_BLOCK_GDN) {
        b->gdn = *(const glint_gdn_block *) desc;
        const auto & c = b->gdn;
        if (!(c.norm_in && c.q_in && c.w_qkv && c.w_z && c.ab && c.kernel && c.a_log && c.dt_bias && c.norm && c.q_out && c.w_out)) {
            delete b;
            return fail(dev, "glint_block_create: a NULL handle in the gated-delta-net block");
        }
    } else if (kind == GLINT_BLOCK_GATED_ATTENTION) {
        b->gattn = *(const glint_gated_attention_block *) desc;
        const auto & c = b->gattn;
        if (!(c.norm_in && c.q_in && c.w_qkv && c.q_norm && c.k_norm && c.q_out && c.w_o) ||
            (c.mask_kind != GLINT_MASK_SET && c.mask_kind != GLINT_MASK_BRANCH && c.mask_kind != GLINT_MASK_WINDOW)) {
            delete b;
            return fail(dev, "glint_block_create: a NULL handle or an unknown mask kind in the gated-attention block");
        }
    } else if (kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        b->pattn = *(const glint_plain_attention_block *) desc;
        auto & c = b->pattn;
        if (!(c.norm_in && c.q_in && c.w_qkv && c.q_out && c.w_o && c.rope.inv_freq) || c.mask_kind != GLINT_MASK_SET || c.shape.head_dim % 2 ||
            c.rope.pairs != c.shape.head_dim / 2) {
            delete b;
            return fail(dev, "glint_block_create: a plain attention block takes GLINT_MASK_SET and head_dim / 2 rotary frequencies");
        }
        b->inv_freq.assign(c.rope.inv_freq, c.rope.inv_freq + c.rope.pairs);
        c.rope.inv_freq = b->inv_freq.data();
    } else { delete b; return fail(dev, "glint_block_create: unknown block kind"); }
    *out = b;
    return 0;
}
void glint_block_free(glint_device * dev, glint_block * b) {
    if (b) glenc::block_free(dev, &b->enc);
    delete b;
}

namespace {
// per-call temporaries, released (after the queue drains) when the block is done
struct scratch {
    glint_device * dev; std::vector<glint_buffer *> bufs; std::vector<glint_codes *> codes;
    glint_buffer * buf(uint64_t r, uint64_t c) { glint_buffer * b = nullptr; if (glint_buffer_alloc(dev, r, c, &b)) throw std::runtime_error(dev->err); bufs.push_back(b); return b; }
    glint_codes * quant(const glint_buffer * x, const glint_quant * qn) {
        glint_codes * c = nullptr;
        if (glint_codes_alloc(dev, x->rows, x->cols, qn->bits, &c)) throw std::runtime_error(dev->err);
        codes.push_back(c);
        if (glint_quantize(dev, x, qn, c)) throw std::runtime_error(dev->err);
        return c;
    }
    ~scratch() { for (auto * b : bufs) glint_buffer_free(dev, b); for (auto * c : codes) glint_codes_free(dev, c); }
};
void must(glint_device * dev, int rc) { if (rc) throw std::runtime_error(dev->err); }
}  // namespace

int glint_block_run(glint_device * dev, const glint_block * block, const glint_run_context * ctx, glint_buffer * h) {
    if (!dev || !block || !ctx || !h) return fail(dev, "glint_block_run: NULL argument");
    NO_F32(dev, "glint_block_run", h);
    GUARD(dev, {
        if (glenc::is_block(block->kind)) { glenc::block_run(dev, block->kind, block->enc, ctx, h); return 0; }
        scratch s{ dev, {}, {} };
        const uint64_t T = h->rows;
        glint_buffer * n = s.buf(T, h->cols);
        // the block's end: h + rmsnorm(F, norm_out), or h + F for a pre-norm block
        auto residual = [&](const glint_tensor * norm_out, float eps) {
            if (norm_out) must(dev, glint_rmsnorm(dev, n, norm_out, eps, h, h));
            else must(dev, glint_add(dev, h, n, h));
        };
        if (block->kind == GLINT_BLOCK_GDN) {
            const auto & c = block->gdn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_codes *  codes = s.quant(n, c.q_in);
            glint_buffer * qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
            glint_buffer * z = s.buf(T, c.w_z->rows);
            must(dev, glint_gemm(dev, codes, c.w_z, z));
            glint_buffer * ab = s.buf(T, c.ab->rows);
            if (c.ab->cols == n->cols && n->cols % 128 == 0) { prof PL(dev, "linear"); linear_x(dev->q, n->p, c.ab->h, ab->p, T, n->cols, c.ab->rows); }
            else must(dev, glint_linear(dev, n, c.ab, ab));
            glint_buffer * y = s.buf(T, c.w_z->rows);
            must(dev, glint_gdn(dev, qkv, z, ab, &c.shape, c.kernel, c.a_log, c.dt_bias, c.norm, c.eps, ctx, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_out, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_GATED_ATTENTION) {
            const auto & c = block->gattn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_codes *  codes = s.quant(n, c.q_in);
            glint_buffer * qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
            glint_buffer * gate = c.w_gate ? s.buf(T, c.w_gate->rows) : nullptr;
            if (gate) must(dev, glint_gemm(dev, codes, c.w_gate, gate));
            const bool branch = c.mask_kind == GLINT_MASK_BRANCH;
            const bool full = c.mask_kind == GLINT_MASK_SET;
            if (full) { // full attention: one complete sequence; anything else is refused, never read as this case
            bool one = ctx->group && ctx->state_len == T;
            for (uint64_t i = 1; one && i < T; ++i) one = ctx->group[i] == ctx->group[0];
            if (!one) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        }
            if (branch && ctx->state_len < T && !ctx->group) throw std::runtime_error("glint_block_run: a branched sequence needs group ids");
            glint_run_context    chain{ ctx->pos0, T, nullptr };
            std::vector<int32_t> pred, pos;
            chain_of(branch ? ctx : &chain, T, pred, &pos);
            must(dev, glint_attention_prepare_rope(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_dim, pos.data()));
            glint_mask     mask{ c.mask_kind, c.window, full ? 0 : (branch ? ctx->state_len : 0), (full || branch) ? ctx->group : nullptr };
            glint_buffer * y = s.buf(T, (uint64_t) c.shape.heads * c.shape.head_dim);
            must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
            if (gate) must(dev, glint_gate(dev, y, gate, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_o, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_PLAIN_ATTENTION) {
            const auto & c = block->pattn;
            if (!one_chain(ctx, T)) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer * qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_qkv, qkv));
            std::vector<int32_t> pos(T);
            for (uint64_t t = 0; t < T; ++t) pos[t] = (int32_t) (ctx->pos0 + t);
            must(dev, glint_attention_prepare_table(dev, qkv, &c.shape, &c.rope, pos.data()));
            glint_mask     mask{ GLINT_MASK_SET, 0, T, ctx->group };
            glint_buffer * y = s.buf(T, (uint64_t) c.shape.heads * c.shape.head_dim);
            must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_o, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_CONV || block->kind == GLINT_BLOCK_CONV_BRANCH) {
            const auto & c = block->conv;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer * bcx = s.buf(T, c.w_in->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_in, bcx));
            glint_buffer * y = s.buf(T, c.kernel->rows);
            if (block->kind == GLINT_BLOCK_CONV_BRANCH) must(dev, glint_conv_gate_branch(dev, bcx, c.kernel, ctx, y));
            else must(dev, glint_conv_gate(dev, bcx, c.kernel, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_out, n));
            residual(c.norm_out, c.eps);
        } else if (block->kind == GLINT_BLOCK_ATTENTION) {
            const auto & c = block->attn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer * qkv = s.buf(T, c.w_qkv->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_qkv, qkv));
            glint_buffer * gate = s.buf(T, c.gate->rows);
            must(dev, glint_linear(dev, n, c.gate, gate));
            must(dev, glint_attention_prepare(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_angles, ctx->pos0));
            glint_mask    mask{ c.mask_kind, c.window, ctx->state_len, ctx->group };
            glint_buffer * y = s.buf(T, (uint64_t) c.shape.heads * c.shape.head_dim);
            must(dev, glint_attention(dev, qkv, gate, &c.shape, &mask, 0, T, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_o, n));
            residual(c.norm_out, c.eps);
        } else {
            const auto & c = block->ffn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer * ab = s.buf(T, c.w_ab->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_ab, ab));
            glint_buffer * mid = s.buf(T, c.w_ab->rows / 2);
            must(dev, glint_swiglu(dev, ab, mid));
            must(dev, glint_gemm(dev, s.quant(mid, c.q_mid), c.w_out, n));
            residual(c.norm_out, c.eps);
        }
        return 0;
    })
}

int  glint_graph_create(glint_device * dev, const glint_block * const *, uint64_t, const glint_tensor *, const glint_tensor *, float, glint_graph ** out) {
    if (out) *out = nullptr;
    NOT_YET(dev, "glint_graph_create");
}
int  glint_graph_load(glint_device * dev, const char *, glint_graph ** out) { if (out) *out = nullptr; NOT_YET(dev, "glint_graph_load"); }
void glint_graph_free(glint_device *, glint_graph *) {}
int  glint_graph_run(glint_device * dev, const glint_graph *, const glint_forward_request *, float *) { NOT_YET(dev, "glint_graph_run"); }
int  glint_graph_create_pointer(glint_device * dev, const glint_block * const *, uint64_t, const glint_tensor *, const glint_tensor *, float, const glint_pointer *,
                                glint_graph ** out) {
    if (out) *out = nullptr;
    NOT_YET(dev, "glint_graph_create_pointer");
}
int  glint_graph_create_pointer_layernorm(glint_device * dev, const glint_block * const *, uint64_t, const glint_tensor *, const glint_tensor *, float, const glint_tensor *,
                                          const glint_tensor *, float, const glint_pointer *, glint_graph ** out) {
    if (out) *out = nullptr;
    NOT_YET(dev, "glint_graph_create_pointer_layernorm");
}
int  glint_graph_run_pointer(glint_device * dev, const glint_graph *, const glint_pointer_request *, float *) { NOT_YET(dev, "glint_graph_run_pointer"); }

// ---- audio encoders (kernels in gsk_vision.hpp) ----
int glint_conv2d_depthwise(glint_device * dev, const glint_buffer * x, const glint_tensor * kernel, const glint_tensor * bias, uint32_t height, uint32_t width,
                           uint32_t stride, glint_buffer * out) {
    if (!dev || !x || !kernel || !bias || !out) return fail(dev, "glint_conv2d_depthwise: NULL argument");
    const uint64_t H = height, W = width, S = stride, C = kernel->rows;
    if (!H || !W || !S || x->rows != H * W || x->cols != C) return fail(dev, "glint_conv2d_depthwise: x must be [height * width, kernel.rows]");
    uint64_t K = 1;
    while (K * K < kernel->cols) K += 2;
    if (K * K != kernel->cols) return fail(dev, "glint_conv2d_depthwise: kernel must be [C, K * K] with K odd");
    if (bias->rows * bias->cols != C || !bias->f) return fail(dev, "glint_conv2d_depthwise: bias must be [1, C]");
    if (out == x || out->rows != ((H + S - 1) / S) * ((W + S - 1) / S) || out->cols != C)
        return fail(dev, "glint_conv2d_depthwise: out must be [ceil(height / stride) * ceil(width / stride), C] and not x");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_conv2d_depthwise: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "conv2d_depthwise");
        if (kind) conv2d_depthwise_k<float>(dev->q, x->f, kernel->f, kernel->h, bias->f, out->f, height, width, stride, (uint32_t) C, (uint32_t) K);
        else conv2d_depthwise_k<sycl::half>(dev->q, x->p, kernel->f, kernel->h, bias->f, out->p, height, width, stride, (uint32_t) C, (uint32_t) K);
        return 0;
    })
}

int glint_gelu_tanh(glint_device * dev, const glint_buffer * x, glint_buffer * out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu_tanh: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gelu_tanh: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_gelu_tanh: float32 and float16 buffers in one call");
    const int64_t n = (int64_t) (x->rows * x->cols);
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "gelu_tanh");
        if (kind) gelu_tanh_k<float>(dev->q, x->f, out->f, (size_t) n);
        else gelu_tanh_k<sycl::half>(dev->q, x->p, out->p, (size_t) n);
        return 0;
    })
}

// each pair of a head turns by one of the row's positions
int glint_attention_prepare_axes(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm, float eps,
                                 double rope_theta, uint32_t rope_dim, uint32_t axes, const uint32_t * axis_of, const int32_t * positions) {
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
        // the angle tables as glint_attention_prepare_rope's, in the same cache: the positions of every
        // axis, then the axis of every pair, tell one table from another
        std::vector<int32_t> key(positions, positions + axes * T);
        key.insert(key.end(), axis_of, axis_of + half);
        const float * cs_d = nullptr, * sn_d = nullptr;
        for (auto & r : dev->rope2)
            if (r.T == T && r.hr == half && r.theta == rope_theta && r.pos == key) { cs_d = r.cs; sn_d = r.sn; }
        if (!cs_d) {
            prof PT(dev, "rope_tables");
            if (dev->rope2.size() >= 4 || (!dev->rope2.empty() && dev->rope2[0].T != T)) {
                for (auto & r : dev->rope2) { dev->disown(r.cs); dev->disown(r.sn); }
                dev->rope2.clear();
            }
            std::vector<float> inv(half), cs(T * half), sn(T * half);
            for (uint64_t i = 0; i < half; ++i) inv[i] = 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) rope_dim);
            for (uint64_t t = 0; t < T; ++t)
                for (uint64_t i = 0; i < half; ++i) {
                    const float ang = (float) positions[axis_of[i] * T + t] * inv[i];
                    cs[t * half + i] = std::cos(ang); sn[t * half + i] = std::sin(ang);
                }
            glint_device::rope2_table r{ T, half, rope_theta, key, dev->own<float>(cs.size()), nullptr };
            try { r.sn = dev->own<float>(sn.size()); } catch (...) { dev->disown(r.cs); throw; }
            dev->rope2.push_back(r);
            dev->q.memcpy(r.cs, cs.data(), cs.size() * 4);
            dev->q.memcpy(r.sn, sn.data(), sn.size() * 4).wait_and_throw();
            cs_d = r.cs; sn_d = r.sn;
        }
        attn_prepare_rope_f(dev->q, qkv->p, T, qkv->cols, H, Hk, D, half, q_norm ? q_norm->f : nullptr, k_norm ? k_norm->f : nullptr, eps, cs_d, sn_d);
        return 0;
    })
}

int glint_silu(glint_device * dev, const glint_buffer * x, glint_buffer * out) {
    if (!dev || !x || !out) return fail(dev, "glint_silu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_silu: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_silu: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "silu");
        if (kind) silu_k<float>(dev->q, x->f, out->f, x->rows * x->cols);
        else silu_k<sycl::half>(dev->q, x->p, out->p, x->rows * x->cols);
        return 0;
    })
}

// ---- the encoder section (blocks in ../glint_encoder.h) ----
int glint_activate(glint_device * dev, const glint_buffer * x, uint32_t activation, const glint_tensor * bias, glint_buffer * out) {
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
        activate_f(dev->q, x->p, bias ? bias->f : nullptr, activation, out->p, T, d);
        return 0;
    })
}
int  glint_graph_create_scorer(glint_device * dev, const glint_block * const *, uint64_t, const glint_scorer *, glint_graph ** out) {
    if (out) *out = nullptr;
    NOT_YET(dev, "glint_graph_create_scorer");
}
int  glint_graph_run_scorer(glint_device * dev, const glint_graph *, const glint_scorer_request *, float *) { NOT_YET(dev, "glint_graph_run_scorer"); }

}  // extern "C"
