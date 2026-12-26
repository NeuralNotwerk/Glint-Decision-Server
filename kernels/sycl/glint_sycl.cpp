// libglint_sycl.so: the Intel SYCL backend behind ../glint_backend.h.
//
// Levels 1 (every stage operation) and 2 (blocks, composed from the stages) are implemented; level 3
// returns -1 and is not reported. The integer product, the quantizer, RMSNorm and SwiGLU are
// register-level kernels; the other float stages (gsk_stage.hpp) are simple and untuned.
//
// Private layouts: float buffers are fp16, row-major, with the row count padded to whole product
// blocks (the product kernel writes whole 8-row tiles); codes are held in the product kernel's
// tiled layout (gsk_gemm.hpp); weights are repacked once at upload.
#include "../glint_backend.h"

#include "gsk_float.hpp"
#include "gsk_gemm.hpp"
#include "gsk_quant.hpp"
#include "gsk_stage.hpp"

#include <chrono>
#include <immintrin.h>
#include <map>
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
    bool     list_w4a4 = false;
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
    size_t pooled = 0, pool_cap = (size_t) 512 << 20;
    std::vector<int32_t> group_host; int32_t * group_dev = nullptr;  // the last set mask's group ids
    uint32_t * blocks_dev = nullptr; uint32_t group_state = 0;      // and the key-block range of each query tile
    // option "profile=1": every stage waits for the device and its time is summed, printed per request
    uint32_t gemm_tiles = 480;  // most 16-output tiles per product launch (option "gemm_cols=<outputs>")
    bool profile = false;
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
struct glint_buffer { uint64_t rows, cols, prows; sycl::half * p; };
struct glint_codes  { uint64_t rows, cols; uint32_t bits, tiles; uint8_t * a; float * step; };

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

extern "C" {

uint32_t     glint_abi_version(void) { return GLINT_ABI_VERSION; }
const char * glint_backend_name(void) { return "sycl"; }
const char * glint_last_error(glint_device * dev) { return dev ? dev->err.c_str() : g_open_error.c_str(); }

// options: "device=<n>" picks the n-th Intel Level Zero GPU (default 0); "w4a4=1" lists the 4x4 pair;
// "gemm_cols=<n>" sets the most outputs one product launch covers (default 7680);
// "pool_mb=<n>" caps the idle request memory kept for reuse (default 512); "profile=1" times every stage.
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
                    (*out)->list_w4a4 = o.find("w4a4=1") != std::string::npos;
                    (*out)->profile = o.find("profile=1") != std::string::npos;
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
    for (auto & r : dev->rope) { dev->disown(r.cs); dev->disown(r.sn); }
    dev->disown(dev->group_dev); dev->disown(dev->blocks_dev);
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
        // measured on an Arc Pro B50, feed-forward shape, 4096 rows: 4x4 at 2.0-2.1x the 8x8 rate
        // (the 4x4 kernel is proven too, but is listed only on request until the float stages around
        // it have been through a whole-model check: option "w4a4=1")
        c.n_precisions = 0;
        if (dev->list_w4a4) c.precisions[c.n_precisions++] = { 4, 4, 0, 2.0f };
        c.precisions[c.n_precisions++] = { 8, 8, 0, 1.0f };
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
    GUARD(dev, {
        std::vector<int8_t> un;
        const int8_t * src = (const int8_t *) codes;
        if (bits == 4) {
            un.resize(rows * cols);
            const size_t rb = (cols + 1) / 2;
            const uint8_t * pk = (const uint8_t *) codes;
            for (size_t o = 0; o < rows; ++o)
                for (size_t k = 0; k < cols; ++k) {
                    const int v = (pk[o * rb + k / 2] >> (4 * (k % 2))) & 0xF;
                    un[o * cols + k] = (int8_t) (v > 7 ? v - 16 : v);
                }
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

int glint_quant_upload(glint_device * dev, const int8_t * signs, uint64_t cols, float alpha, uint32_t bits, glint_quant ** out) {
    if (!dev || !signs || !out) return fail(dev, "glint_quant_upload: NULL argument");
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
    dev->release(qn->masks);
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
void glint_buffer_free(glint_device * dev, glint_buffer * b) {
    if (!dev || !b) return;
    dev->give(b->p);
    delete b;
}
int glint_codes_alloc(glint_device * dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes ** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if ((bits != 8 && bits != 4) || cols % 128) return fail(dev, "glint_codes_alloc: bits must be 8 or 4 and cols a multiple of 128");
    GUARD(dev, {
        const uint32_t tiles = tiles_for(rows);
        *out = new glint_codes{ rows, cols, bits, tiles, dev->take<uint8_t>((size_t) tiles * (cols / kstep((int) bits)) * AB), dev->take<float>((size_t) tiles * RC) };
        return 0;
    })
}
void glint_codes_free(glint_device * dev, glint_codes * c) {
    if (!dev || !c) return;
    dev->give(c->a); dev->give(c->step);
    delete c;
}

int glint_buffer_read(glint_device * dev, const glint_buffer * b, uint64_t row0, uint64_t nrows, float * out) {
    if (!dev || !b || !out) return fail(dev, "glint_buffer_read: NULL argument");
    if (row0 + nrows > b->rows) return fail(dev, "glint_buffer_read: rows out of range");
    GUARD(dev, {
        std::vector<uint16_t> h(nrows * b->cols);
        dev->q.memcpy(h.data(), b->p + row0 * b->cols, h.size() * 2).wait_and_throw();
        for (size_t i = 0; i < h.size(); ++i) out[i] = _cvtsh_ss(h[i]);
        return 0;
    })
}
int glint_buffer_write(glint_device * dev, glint_buffer * b, const float * data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    GUARD(dev, {
        std::vector<uint16_t> h(b->rows * b->cols);
        for (size_t i = 0; i < h.size(); ++i) h[i] = _cvtss_sh(data[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        dev->q.memcpy(b->p, h.data(), h.size() * 2).wait_and_throw();
        return 0;
    })
}
int glint_codes_read(glint_device * dev, const glint_codes * c, int8_t * codes, float * step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_read: NULL argument");
    GUARD(dev, {
        const size_t kp = kstep((int) c->bits), ks = c->cols / kp;
        std::vector<uint8_t> pa((size_t) c->tiles * ks * AB);
        dev->q.memcpy(pa.data(), c->a, pa.size());
        dev->q.memcpy(step, c->step, c->rows * 4).wait_and_throw();
        for (size_t t = 0; t < c->rows; ++t)
            for (size_t d = 0; d < ks; ++d) {
                const uint8_t * src = pa.data() + ((t / RC) * ks + d) * AB + (t % RC) * (AB / RC);
                int8_t *        dst = codes + t * c->cols + d * kp;
                if (c->bits == 8) memcpy(dst, src, kp);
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
    GUARD(dev, {
        std::vector<uint8_t> pa((size_t) c->tiles * (c->cols / kstep((int) c->bits)) * AB);
        pack_act(codes, c->rows, c->cols, (int) c->bits, c->tiles, pa.data());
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
    GUARD(dev, {
        prof PF(dev, "rmsnorm");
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
    if (x->cols != qn->cols || out->cols != x->cols || out->rows != x->rows || out->bits != qn->bits) return fail(dev, "glint_quantize: shape or width mismatch");
    GUARD(dev, {
        prof PF(dev, "quantize");
        if (qn->bits == 8) quantize<8>(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, qn->masks, qn->alpha, out->tiles, out->a, out->step);
        else quantize<4>(dev->q, x->p, (uint32_t) x->rows, (uint32_t) x->cols, qn->masks, qn->alpha, out->tiles, out->a, out->step);
        return 0;
    })
}

static int gemm_check(glint_device * dev, const glint_codes * a, const glint_weight * w, const char * who) {
    if (!dev || !a || !w) return fail(dev, std::string(who) + ": NULL argument");
    if (a->cols != w->cols) return fail(dev, std::string(who) + ": width mismatch");
    if (a->bits != w->bits) return fail(dev, std::string(who) + ": weight and activation widths differ; this backend multiplies 8x8 and 4x4 only");
    return 0;
}
// One product, launched in column ranges: measured on an Arc Pro B50, a launch over 15,360 outputs
// (two stacked 7,680-output layers) runs at a third of the rate of the same work as two launches.
extern "C++" template <out_kind OUT> static void gemm_launch(glint_device * dev, const glint_codes * a, const glint_weight * w, void * y, size_t stride) {
    const uint32_t ks = (uint32_t) (a->cols / kstep((int) a->bits)), nbt = (uint32_t) (w->prows / NW);
    const size_t   el = OUT == out_kind::i32 ? 4 : 2;
    for (uint32_t c0 = 0; c0 < nbt;) {
        uint32_t n = std::min<uint32_t>(dev->gemm_tiles, nbt - c0);
        if (nbt - c0 - n < (uint32_t) NB) n = nbt - c0;  // never leave a range narrower than one block
        gemm_shape s{ a->tiles, n, ks, (uint32_t) stride };
        const uint8_t * wp = w->w + (size_t) c0 * ks * BB;
        void *          yp = (char *) y + (size_t) c0 * NW * el;
        if (a->bits == 8) gemm_int<PT::s8, MA, NB, true, OUT>(dev->q, s, {}, a->a, wp, yp, a->step, w->scale + (size_t) c0 * NW);
        else gemm_int<PT::s4, MA, NB, true, OUT>(dev->q, s, {}, a->a, wp, yp, a->step, w->scale + (size_t) c0 * NW);
        c0 += n;
    }
}
int glint_gemm(glint_device * dev, const glint_codes * a, const glint_weight * w, glint_buffer * out) {
    if (gemm_check(dev, a, w, "glint_gemm")) return -1;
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
        dev->q.parallel_for(sycl::range<2>(a->rows, O), [=](sycl::id<2> idx) {
            op[idx[0] * O + idx[1]] = (sycl::half) ((float) y[idx[0] * P + idx[1]] * (sc[idx[1]] * st[idx[0]]));
        });
        dev->give(y);
        return 0;
    })
}
int glint_gemm_i32(glint_device * dev, const glint_codes * a, const glint_weight * w, int32_t * out) {
    if (gemm_check(dev, a, w, "glint_gemm_i32")) return -1;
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
    GUARD(dev, {
        prof PF(dev, "swiglu");
        if (out->cols % 128 == 0) { swiglu(dev->q, ab->p, ab->cols, ab->p + out->cols, ab->cols, out->p, out->cols, (uint32_t) ab->rows, (uint32_t) out->cols); return 0; }
        const sycl::half * ap = ab->p; sycl::half * op = out->p; const size_t n = out->cols;
        dev->q.parallel_for(sycl::range<2>(ab->rows, n), [=](sycl::id<2> i) {
            const float a = (float) ap[i[0] * 2 * n + i[1]], b = (float) ap[i[0] * 2 * n + n + i[1]];
            op[i[0] * n + i[1]] = (sycl::half) (a * b / (1.0f + sycl::exp(-a)));
        });
        return 0;
    })
}

int glint_linear(glint_device * dev, const glint_buffer * x, const glint_tensor * w, glint_buffer * out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    if (w->cols != x->cols || out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear: shape mismatch");
    GUARD(dev, {
        prof PF(dev, "linear"); linear_f(dev->q, x->p, w->h, out->p, x->rows, x->cols, w->rows); return 0; })
}

int glint_conv_gate(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, glint_buffer * out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows) return fail(dev, "glint_conv_gate: shape mismatch");
    GUARD(dev, {
        prof PF(dev, "conv_gate"); conv_gate_f(dev->q, bcx->p, kernel->h, out->p, bcx->rows, kernel->rows, kernel->cols); return 0; })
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
        attn_prepare_f(dev->q, qkv->p, T, qkv->cols, H, Hk, D, q_norm->f, k_norm->f, eps, cs_d, sn_d);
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
    if (mask->kind == GLINT_MASK_SET) { if (!mask->group) return fail(dev, "glint_attention: set mask needs group ids"); }
    else if (mask->kind == GLINT_MASK_WINDOW) { if (!mask->window) return fail(dev, "glint_attention: window must be at least 1"); }
    else return fail(dev, "glint_attention: unknown mask kind");
    if (D % 16 || D > 256) return fail(dev, "glint_attention: head_dim must be a multiple of 16, at most 256, on this backend");
    GUARD(dev, {
        prof PF(dev, "attention");
        const uint64_t nb = (T + 15) / 16, ns = D / 16, tiles = (T + 7) / 8;
        attn_args a{ qkv->p, qkv->cols, (uint32_t) T, (uint32_t) H, (uint32_t) Hk, mask->kind == GLINT_MASK_SET, mask->window,
                     (uint32_t) std::min<uint64_t>(mask->state_len, T), nullptr, nullptr, gate ? gate->p : nullptr, out->p, (uint32_t) q0, (uint32_t) nq, nullptr, nullptr };
        if (a.mask_set) {  // uploaded once per request: the same ids come with every set-mask layer
            if (dev->group_host.size() != T || dev->group_state != a.state_len || memcmp(dev->group_host.data(), mask->group, T * 4) != 0) {
                dev->group_host.assign(mask->group, mask->group + T);
                dev->group_state = a.state_len;
                // the key blocks each tile of 8 query rows can see: all of them for a state row, else
                // from the state's first block to the last row of the tile's groups
                std::unordered_map<int32_t, uint32_t> last;
                for (uint64_t t = a.state_len; t < T; ++t) last[mask->group[t]] = (uint32_t) t;
                std::vector<uint32_t> br(tiles * 2);
                std::vector<int32_t>  gp(nb * 16, 0);
                memcpy(gp.data(), mask->group, T * 4);
                for (uint64_t tl = 0; tl < tiles; ++tl) {
                    uint32_t lo = (uint32_t) nb, hi = 0;
                    for (uint64_t i = tl * 8; i < std::min<uint64_t>(tl * 8 + 8, T); ++i) {
                        if (i < a.state_len) { lo = 0; hi = (uint32_t) nb; break; }
                        const uint32_t e = last[mask->group[i]] / 16 + 1;
                        hi = std::max(hi, e);
                        lo = 0;  // the state's blocks come first; a group's own first block is not tracked
                    }
                    br[2 * tl] = std::min(lo, hi); br[2 * tl + 1] = hi;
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

// ---- level 2: blocks, as the stage operations in the order the header writes them ----
struct glint_block {
    uint32_t kind;
    glint_conv_block conv; glint_attention_block attn; glint_ffn_block ffn;
};
int glint_block_create(glint_device * dev, uint32_t kind, const void * desc, glint_block ** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    *out = nullptr;
    auto * b = new glint_block{};
    b->kind = kind;
    if (kind == GLINT_BLOCK_CONV) b->conv = *(const glint_conv_block *) desc;
    else if (kind == GLINT_BLOCK_ATTENTION) b->attn = *(const glint_attention_block *) desc;
    else if (kind == GLINT_BLOCK_FFN) b->ffn = *(const glint_ffn_block *) desc;
    else { delete b; return fail(dev, "glint_block_create: unknown block kind"); }
    *out = b;
    return 0;
}
void glint_block_free(glint_device *, glint_block * b) { delete b; }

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
    GUARD(dev, {
        scratch s{ dev, {}, {} };
        const uint64_t T = h->rows;
        glint_buffer * n = s.buf(T, h->cols);
        if (block->kind == GLINT_BLOCK_CONV) {
            const auto & c = block->conv;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer * bcx = s.buf(T, c.w_in->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_in, bcx));
            glint_buffer * y = s.buf(T, c.kernel->rows);
            must(dev, glint_conv_gate(dev, bcx, c.kernel, y));
            must(dev, glint_gemm(dev, s.quant(y, c.q_out), c.w_out, n));
            must(dev, glint_rmsnorm(dev, n, c.norm_out, c.eps, h, h));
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
            must(dev, glint_rmsnorm(dev, n, c.norm_out, c.eps, h, h));
        } else {
            const auto & c = block->ffn;
            must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
            glint_buffer * ab = s.buf(T, c.w_ab->rows);
            must(dev, glint_gemm(dev, s.quant(n, c.q_in), c.w_ab, ab));
            glint_buffer * mid = s.buf(T, c.w_ab->rows / 2);
            must(dev, glint_swiglu(dev, ab, mid));
            must(dev, glint_gemm(dev, s.quant(mid, c.q_mid), c.w_out, n));
            must(dev, glint_rmsnorm(dev, n, c.norm_out, c.eps, h, h));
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

}  // extern "C"
