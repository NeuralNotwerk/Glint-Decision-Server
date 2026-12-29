// libglint_cuda.so: the NVIDIA CUDA backend behind ../glint_backend.h.
//
// All three levels are implemented, at feature level 2; ABI feature level 3 (the vision path:
// ../glint_vision_gpu.h, shared with the HIP backend) adds the six vision stages and float32
// buffers, in which a vision tower runs (linear, linear with bias, RMSNorm, add, SwiGLU and
// set-mask attention take them), without the whole forward with features. The integer product is this backend's own
// tensor-core kernel (gck_gemm.cuh: s8 x s8 `mma m16n8k32`, s4 x s4 `mma m16n8k64`, whole-K int32
// sums; E4M3 x E4M3 with float32 sums from compute capability 8.9 on); attention is a fused tensor-core kernel (gck_attn.cuh); the gated delta net keeps its
// state in registers (gck_gdn.cuh); small float projections go through cuBLAS; the remaining
// stages are the plain kernels of gck_ops.cuh. Blocks and the whole forward are the stages in the
// documented order, queued on one stream with nothing read back in between; the feed-forward
// block runs in ranges of token rows so that its widest intermediate stays small on a long
// request. A branched sequence runs in one pass (branch mask, a state copy per branch).
//
// Private layouts: float buffers are fp16, row-major; float32 buffers (glint_buffer_alloc_f32) are
// float32, row-major; codes and weights are row-major bytes
// (packed nibbles at 4 bits), each row padded with zero codes to a multiple of 128 bytes.
//
// Options (glint_open, "key=value;key=value"):
//   device=<n>      CUDA device ordinal (default 0)
//   tables=host     keep float tables of 64 MiB and more (the token embedding) in host memory and
//                   upload only the rows a request uses; default "device"
//   w4a4=0|1|decode do not list the 4 x 4 pair; list it (default); run it on the 8-bit instruction, as cards from
//                   compute capability 9.0 on do, which have no 4-bit one
//   w4a8=packed|wide  4-bit weights under 8-bit activations: kept packed and widened in the kernel (default), or
//                   widened to bytes at upload (twice the memory; hides the 4 x 4 pair)
//   fp8=native|half E4M3 codes on the 8-bit float instruction (default from compute capability 9.0; an RTX 40
//                   runs it and loses small products), or decoded in registers and multiplied as fp16, exactly but for
//                   the float32 sum (default on compute capability 8)
//   mxfp4=auto|wide compute capability 12: MXFP4 weights kept packed for the block-scaled instruction (auto; from the documentation,
//                   never run), or widened to E4M3 bytes at upload, as on every other card
//   tile=auto|big|mid|small, group=<n>   product tile shape and raster (default auto)
//   ffn_rows=<n>    token rows a feed-forward range covers (default 2048)
//   gdn_rows=<n>    token rows a gated-delta-net range covers (default 1024)
//   layernorm=rows|thread  layer norm a block a row (default), or a thread a row; the same bits
//   linear=blas|rows  float products of at most 256 outputs by cuBLAS (default), or by a kernel whose sums for a row
//                   do not depend on the rows around it: with it requests that share a pass answer bit for bit
//                   as alone
//   attn_chains=0|1 attention over chains with no state before them reads each chain's keys only (default 1)
//   gdn_chain_rows=<n>  most rows of branches the gated delta net runs side by side in one launch (default 8192; 0: one after another)
//   attn=fused|blas attention by the fused kernel (default, head widths 32 / 64 / 128) or through cuBLAS
//   attn_mb=<n>     most memory for one range of attention scores on the cuBLAS path (default 128)
//   pool_mb=<n>     idle request memory kept for reuse (default 512)
//   profile=1       wait after every stage and print the time by stage on stderr, per request
#include "../glint_backend.h"

#define GLF_FN __host__ __device__ inline
#include "../glint_float8.h"

#include "gck_attn.cuh"
#include "gck_gdn.cuh"
#include "gck_gemm.cuh"
#include "gck_ops.cuh"
#include "gck_nvfp4.cuh"

#define GLV_HALF __half
#define GLV_H2F(h) __half2float(h)
#define GLV_F2H(f) __float2half(f)
#include "../glint_vision_gpu.h"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace gck;

namespace {
thread_local std::string g_open_error;

uint16_t f2h(float f) { return (uint16_t) _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
float    h2f(uint16_t h) { return _cvtsh_ss(h); }

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
uint64_t g_launches = 0;  // kernel launches since the last profile line (cuBLAS calls and copies are not counted)
void launched(const char * what) { ++g_launches; ck(cudaGetLastError(), what); }
unsigned blocks_for(uint64_t n, unsigned per) { return (unsigned) ((n + per - 1) / per); }
}  // namespace

struct glint_device {
    std::string    err;
    int            ordinal = 0, cc_major = 0, cc_minor = 0;
    cudaDeviceProp prop{};
    cublasHandle_t cb = nullptr;
    gemm_tuning    tu;
    bool           fp8_half = false;   // E4M3 codes multiplied as fp16 (option fp8)
    bool           w4a8_wide = false, s4_native = false;  // 4-bit weights widened at upload; the 4 x 4 instruction exists and is used
    bool           list_w4a4 = false, host_tables = false, profile = false, attn_blas = false;
    int            nvfp4_native = 0;      // the NVFP4 product by a block-scaled tensor-core instruction: which (nvfp4_native_probe)
    bool           mxfp4_native = false;  // MXFP4 weights stay packed for the block-scaled instruction (option mxfp4)
    uint64_t       ffn_rows = 2048, gdn_rows = 1024, attn_bytes = (uint64_t) 128 << 20;
    bool           layernorm_rows = true;  // layer norm a block a row (option layernorm=thread: a thread a row, the kernel shared with HIP; the same bits)
    bool           linear_rows = false;  // option linear=rows: float products of at most 256 outputs by our kernel, a row's sums the same whatever the rows around it (cuBLAS's depend on the number of rows)
    bool           attn_chains = true;  // attention over chains with no state: tiles by chain (option attn_chains=0: tiles of consecutive rows, every key from row 0)
    uint64_t       gdn_chain_rows = 8192;  // most rows of branches that the gated delta net runs side by side in one launch (0: one branch after another)

    // Request memory (buffers, codes, scratch) is recycled by size class: allocation is slow
    // beside a short request. Everything runs on one stream in call order, so a block handed
    // back while kernels that use it are still queued is safe to hand out again.
    std::unordered_map<size_t, std::vector<void *>> pool;
    std::unordered_map<void *, size_t>              size_of;
    size_t pooled = 0, pool_cap = (size_t) 512 << 20;
    static size_t klass(size_t bytes) {
        bytes = std::max<size_t>(bytes, 4096);
        size_t top = 1;
        while (top * 2 <= bytes) top *= 2;
        const size_t step = top / 8;
        return (bytes + step - 1) / step * step;
    }
    void drain() {
        cudaDeviceSynchronize();
        for (auto & kv : pool)
            for (void * p : kv.second) { cudaFree(p); size_of.erase(p); }
        pool.clear();
        pooled = 0;
    }
    void * take_bytes(size_t bytes) {
        const size_t c = klass(bytes);
        auto it = pool.find(c);
        if (it != pool.end() && !it->second.empty()) {
            void * p = it->second.back();
            it->second.pop_back();
            pooled -= c;
            return p;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, c) != cudaSuccess) {
            cudaGetLastError();
            drain();
            ck(cudaMalloc(&p, c), "device allocation");
        }
        size_of[p] = c;
        return p;
    }
    template <typename T> T * take(size_t n) { return (T *) take_bytes(n * sizeof(T)); }
    void give(void * p) {
        if (!p) return;
        const size_t c = size_of[p];
        pool[c].push_back(p);
        pooled += c;
        if (pooled > pool_cap) drain();
    }

    // per-request constants kept between calls
    struct ints { std::vector<int32_t> host; int * dev = nullptr; };
    ints                 cached[4];  // 0: a mask's group ids; 1: a branched sequence's predecessors and positions; 2: its branches' rows; 3: attention's tiles over chains
    struct rope { double theta; uint32_t angles, D; float * inv; };
    std::vector<rope> ropes;
    struct freq_table { std::vector<float> host; float * inv; };  // glint_attention_prepare_table: tables by content
    std::vector<freq_table> freqs;
    // feature level 3: the per-axis angle rates of a vision tower's rotary embedding
    struct axial_table { uint64_t quarter; double theta; float * inv; };
    std::vector<axial_table> axial;

    std::map<std::string, std::pair<double, uint64_t>> times;
};

struct glint_tensor {
    uint64_t rows = 0, cols = 0;
    __half * h = nullptr;         // on the device (null for a table kept in host memory)
    float *  f = nullptr;         // fp32 copy of small tensors (norm weights, conv kernels)
    std::vector<uint16_t> host;   // a table kept in host memory
};
struct glint_weight { uint64_t rows, cols, kb; uint32_t bits; uint8_t * w; float * scale; mutable bool half = false; uint8_t * blocks = nullptr; bool mx4 = false; };  // mx4: MXFP4 as stored (MXF4)  // half: 4-bit codes paired for 8-bit activations (relay_kernel)
struct glint_quant  { uint64_t cols; uint32_t bits; float alpha; float * signs; };
struct glint_buffer { uint64_t rows, cols; __half * p; bool owned; float * f = nullptr; };  // exactly one of p (fp16) and f (float32) is set
struct glint_codes  { uint64_t rows, cols, kb; uint32_t bits; uint8_t * a; float * step; };

namespace {

int fail(glint_device * dev, const std::string & m) {
    if (dev) dev->err = m; else g_open_error = m;
    return -1;
}
#define GUARD(dev, ...)                                                                                                \
    try { if (dev) cudaSetDevice((dev)->ordinal); __VA_ARGS__ }                                                        \
    catch (const std::bad_alloc &) { return fail(dev, "out of host memory"); }                                         \
    catch (const std::exception & e) { return fail(dev, e.what()); }                                                   \
    catch (...) { return fail(dev, "unknown error"); }
// A float32 buffer (glint_buffer_alloc_f32) is taken only by the operations the header lists for it.
#define NO_F32(dev, name, ...)                                                                                         \
    for (const glint_buffer * b_ : std::initializer_list<const glint_buffer *>{ __VA_ARGS__ })                         \
        if (b_ && b_->f) return fail(dev, name ": a float32 buffer is not taken here")
// Request memory of one call, handed back when it returns (the stream runs in call order, so a
// block handed back while kernels that use it are queued is safe to hand out again).
struct scratch {
    glint_device * dev; std::vector<void *> mem;
    template <typename T> T * get(size_t n) { T * p = dev->take<T>(std::max<size_t>(n, 1)); mem.push_back(p); return p; }
    ~scratch() { for (void * p : mem) dev->give(p); }
};
// 0: every buffer fp16; 1: every buffer float32; -1: mixed (an error)
int kind_of(std::initializer_list<const glint_buffer *> bs) {
    int n = 0, w = 0;
    for (const glint_buffer * b : bs)
        if (b) { ++n; w += b->f ? 1 : 0; }
    return w == 0 ? 0 : w == n ? 1 : -1;
}

struct prof {
    glint_device * d; std::string n; std::chrono::steady_clock::time_point t0;
    prof(glint_device * dev, const char * name) : d(dev && dev->profile ? dev : nullptr), n(name) { if (d) t0 = std::chrono::steady_clock::now(); }
    ~prof() {
        if (!d) return;
        cudaDeviceSynchronize();
        auto & e = d->times[n];
        e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); e.second++;
    }
};
void prof_report(glint_device * dev, uint64_t rows) {
    if (!dev->profile) return;
    std::string line = "glint_cuda profile (ms/calls) up to this head, " + std::to_string(rows) + " rows read out:";
    char b[160];
    for (auto & kv : dev->times) { snprintf(b, sizeof(b), " %s %.3f/%llu", kv.first.c_str(), kv.second.first * 1e3, (unsigned long long) kv.second.second); line += b; }
    line += " | kernel launches " + std::to_string(g_launches);
    g_launches = 0;
    fprintf(stderr, "%s\n", line.c_str());
    dev->times.clear();
}

// ---- the stages on raw pointers (validated by the callers) ----

void op_gather(glint_device * dev, const __half * table, const int32_t * ids, uint64_t n, uint64_t d, __half * out) {
    int * di = dev->take<int>(n);
    const std::vector<int32_t> hi(ids, ids + n);  // our own copy: the caller's pointer may be a file mapping
    ck(cudaMemcpy(di, hi.data(), n * 4, cudaMemcpyHostToDevice), "upload of row ids");
    gather_kernel<<<blocks_for(n * d, 256), 256>>>(table, di, out, (int64_t) n, (int) d);
    launched("gather");
    dev->give(di);
}

void op_rmsnorm(glint_device * dev, const __half * x, const float * w, float eps, const __half * res, __half * out, uint64_t rows, uint64_t d) {
    prof PF(dev, "rmsnorm");
    if (!rows) return;
    rmsnorm_kernel<<<(unsigned) rows, ROW_THREADS>>>(x, w, eps, res, out, (int) d);
    launched("rmsnorm");
}

// Layer normalisation, a block a row. glv::layernorm_kernel (a thread a row, shared with the HIP backend) walks a row's d
// values three times in one thread; its two sums are four running sums over k mod 4, joined as (s0 + s1) + (s2 + s3). Here
// four threads keep one of those sums each, in the same order, and every thread of the block writes the outputs: the same
// arithmetic, so the same bits. out may be x.
template <class E> __global__ void layernorm_row_kernel(const E * x, const float * w, const float * b, float eps, E * out, int d) {
    __shared__ float sm[4];
    const int64_t base = (int64_t) blockIdx.x * d;
    const int     tid = threadIdx.x, d4 = d - d % 4;
    if (tid < 4) {
        float s = 0.0f;
        for (int k = tid; k < d4; k += 4) s += glv::ld(x, base + k);
        if (tid == 0)
            for (int k = d4; k < d; ++k) s += glv::ld(x, base + k);
        sm[tid] = s;
    }
    __syncthreads();
    const float mean = ((sm[0] + sm[1]) + (sm[2] + sm[3])) / (float) d;
    __syncthreads();
    if (tid < 4) {
        float s = 0.0f;
        for (int k = tid; k < d4; k += 4) { const float c = glv::ld(x, base + k) - mean; s += c * c; }
        if (tid == 0)
            for (int k = d4; k < d; ++k) { const float c = glv::ld(x, base + k) - mean; s += c * c; }
        sm[tid] = s;
    }
    __syncthreads();
    const float r = 1.0f / sqrtf(((sm[0] + sm[1]) + (sm[2] + sm[3])) / (float) d + eps);
    for (int k = tid; k < d; k += blockDim.x) glv::st(out, base + k, w[k] * ((glv::ld(x, base + k) - mean) * r) + b[k]);
}

template <class E> void layernorm_launch(glint_device * dev, const E * x, const float * w, const float * b, float eps, E * out, uint64_t rows, uint64_t d) {
    if (dev->layernorm_rows) layernorm_row_kernel<E><<<(unsigned) rows, 128>>>(x, w, b, eps, out, (int) d);
    else glv::layernorm_kernel<E><<<blocks_for(rows, 256), 256>>>(x, w, b, eps, out, (int64_t) rows, (int) d);
    launched("layernorm");
}

void op_layernorm(glint_device * dev, const __half * x, const float * w, const float * b, float eps, __half * out, uint64_t rows, uint64_t d) {
    prof PF(dev, "layernorm");
    if (!rows) return;
    layernorm_launch(dev, x, w, b, eps, out, rows, d);
}

void op_quantize(glint_device * dev, const __half * x, const glint_quant * q, uint8_t * codes, float * step, uint64_t rows) {
    prof PF(dev, "quantize");
    if (!rows) return;
    const int64_t kb = (int64_t) row_bytes(q->cols, q->bits);
    if (q->bits == E4M3) quantize_e4m3_kernel<<<(unsigned) rows, ROW_THREADS>>>(x, codes, step, (int) q->cols, kb);
    else if (q->bits == NVFP4) quantize_nvfp4_kernel<<<(unsigned) rows, ROW_THREADS>>>(x, codes, step, (int) q->cols, kb);
    else if (q->bits == 8) quantize_kernel<8><<<(unsigned) rows, ROW_THREADS>>>(x, q->signs, q->alpha, codes, step, (int) q->cols, kb);
    else quantize_kernel<4><<<(unsigned) rows, ROW_THREADS>>>(x, q->signs, q->alpha, codes, step, (int) q->cols, kb);
    launched("quantize");
}

// abits: the width of the activation codes
template <int OUT> void op_gemm(glint_device * dev, const uint8_t * a, uint32_t abits, const float * step, uint64_t rows, const glint_weight * w, void * out, uint64_t ld) {
    if (!rows) return;
    ++g_launches;
    gemm_args p{};
    p.a = a; p.w = w->w; p.step = step; p.scale = w->scale; p.out = out; p.ld = (int64_t) ld; p.kb = (int64_t) row_bytes(w->cols, abits); p.kw = (int64_t) w->kb; p.T = (int) rows; p.O = (int) w->rows;
    if constexpr (OUT == OUT_F16) {
        if (w->bits == NVFP4) {
            ck(nvfp4_launch(p, dev->tu, dev->nvfp4_native, 0), "NVFP4 product");
            return;
        }
        if (w->bits == E4M3) {
            p.blocks = w->blocks;
            if (w->mx4) { ck(gemm_launch<MXF4, OUT>(p, dev->tu, 0), "MXFP4 product"); return; }
            ck(dev->fp8_half ? (p.blocks ? gemm_launch<E4M3HB, OUT>(p, dev->tu, 0) : gemm_launch<E4M3H, OUT>(p, dev->tu, 0))
                             : (p.blocks ? gemm_launch<E4M3B, OUT>(p, dev->tu, 0) : gemm_launch<E4M3, OUT>(p, dev->tu, 0)), "float product");
            return;
        }
    }
    if (w->bits == 4 && w->half != (abits == 8)) {  // once a weight, at its first product
        relay_kernel<<<blocks_for(w->rows * w->kb / 16, 256), 256>>>((uint4 *) w->w, (int64_t) (w->rows * w->kb / 16), abits == 8);
        launched("weight layout");
        w->half = abits == 8;
    }
    ck(w->bits == 8 ? gemm_launch<8, OUT>(p, dev->tu, 0) : abits == 8 ? gemm_launch<W4A8, OUT>(p, dev->tu, 0)
       : dev->s4_native ? gemm_launch<4, OUT>(p, dev->tu, 0) : gemm_launch<S4D, OUT>(p, dev->tu, 0), "integer product");
}

void op_swiglu(glint_device * dev, const __half * ab, __half * out, uint64_t rows, uint64_t n) {
    prof PF(dev, "swiglu");
    if (!rows) return;
    swiglu_kernel<<<blocks_for(rows * n, 256), 256>>>(ab, out, (int64_t) rows, (int) n);
    launched("swiglu");
}

void cb_ok(cublasStatus_t s, const char * what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) s));
}

// out [rows][O] = x [rows][d] @ w[O][d]^T
void op_linear(glint_device * dev, const __half * x, const __half * w, __half * out, uint64_t rows, uint64_t d, uint64_t O) {
    prof PF(dev, "linear");
    if (!rows) return;
    if (dev->linear_rows && O <= 256) {  // the gates' projections: a kernel whose rows do not depend on each other
        linear_rows_kernel<<<blocks_for(rows * O, 8), 256>>>(x, w, out, (int64_t) rows, (int) d, (int) O);
        launched("linear");
        return;
    }
    const __half one = __float2half(1.0f), zero = __float2half(0.0f);
    cb_ok(cublasHgemm(dev->cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) O, (int) rows, (int) d, &one, w, (int) d, x, (int) d, &zero, out, (int) O), "linear");
}

void op_conv_gate(glint_device * dev, const __half * bcx, const float * kernel, __half * out, uint64_t rows, uint64_t C, uint64_t K) {
    prof PF(dev, "conv_gate");
    if (!rows) return;
    conv_gate_kernel<<<blocks_for(rows * C, 256), 256>>>(bcx, kernel, out, (int64_t) rows, (int) C, (int) K);
    launched("conv_gate");
}

const float * rope_inv(glint_device * dev, double theta, uint32_t angles, uint32_t D) {
    for (auto & r : dev->ropes)
        if (r.theta == theta && r.angles == angles && r.D == D) return r.inv;
    // the reference's float arithmetic, so the angles are the same numbers
    std::vector<float> inv(D / 2, 0.0f);
    for (uint32_t i = 0; i < angles; ++i) inv[i] = 1.0f / std::pow((float) theta, (float) (2 * i) / (float) D);
    float * p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(inv.size(), 1) * 4), "device allocation");
    ck(cudaMemcpy(p, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice), "upload of rotation frequencies");
    dev->ropes.push_back({ theta, angles, D, p });
    return p;
}

void op_attn_prepare(glint_device * dev, __half * qkv, uint64_t rows, uint64_t cols, const glint_attn_shape * s, const float * qn, const float * kn, float eps, double theta,
                     uint32_t angles, uint64_t pos0) {
    prof PF(dev, "attn_prepare");
    if (!rows) return;
    const float * inv = rope_inv(dev, theta, angles, s->head_dim);
    const uint64_t units = rows * (s->heads + s->kv_heads);
    attn_prepare_kernel<<<blocks_for(units, 8), 256>>>(qkv, (int64_t) rows, (int) cols, (int) s->heads, (int) s->kv_heads, (int) s->head_dim, qn, kn, eps, inv, pos0);
    launched("attention_prepare");
}

// A request's row tables on the device, kept while the next call brings the same ones (every
// block of a forward does).
const int * cache_ints(glint_device * dev, int slot, std::vector<int32_t> && v) {
    auto & c = dev->cached[slot];
    if (c.dev && c.host == v) return c.dev;
    if (c.dev) dev->give(c.dev);
    c.dev = nullptr;
    c.host = std::move(v);
    c.dev = dev->take<int>(std::max<size_t>(c.host.size(), 1));
    if (!c.host.empty()) ck(cudaMemcpy(c.dev, c.host.data(), c.host.size() * 4, cudaMemcpyHostToDevice), "upload of row tables");
    return c.dev;
}
// The first row of every row's sequence and one past its last (sequences are contiguous runs of one id).
static void spans_of(const int32_t* group, uint64_t T, int32_t* first, int32_t* end) {
    for (uint64_t t = 0; t < T; ++t) first[t] = t && group[t] == group[t - 1] ? first[t - 1] : (int32_t) t;
    for (uint64_t t = T; t-- > 0;) end[t] = t + 1 < T && group[t] == group[t + 1] ? end[t + 1] : (int32_t) t + 1;
}
// the group ids a mask reads; under the branch mask only the rows after the state are the host's
// (the near mask: the ids, or one id for all rows, then each row's sequence as rows)
const int * mask_group(glint_device * dev, const glint_mask * mask, uint64_t T) {
    if (mask->kind == GLINT_MASK_NEAR) {
        std::vector<int32_t> v(3 * T, 0);
        if (mask->group) memcpy(v.data(), mask->group, T * 4);
        spans_of(v.data(), T, v.data() + T, v.data() + 2 * T);
        return cache_ints(dev, 0, std::move(v));
    }
    std::vector<int32_t> v(T, -1);
    const uint64_t from = mask->kind == GLINT_MASK_BRANCH ? std::min<uint64_t>(mask->state_len, T) : 0;
    if (from < T) memcpy(&v[from], mask->group + from, (T - from) * 4);
    return cache_ints(dev, 0, std::move(v));
}

// A run context as rows: one chain, or a state followed by branches (glint_backend.h, "Branched
// sequences"): the row before each row along its chain, each row's position, and the branches.
struct chain_info {
    bool        branched = false;
    uint64_t    state = 0, pos0 = 0;
    const int * pred = nullptr, * pos = nullptr;         // on the device, [T] each (branched only)
    std::vector<std::pair<uint64_t, uint64_t>> runs;     // the branches' row ranges
};
chain_info chain_of(glint_device * dev, const glint_run_context * ctx, uint64_t T) {
    chain_info c;
    c.state = T;
    c.pos0 = ctx ? ctx->pos0 : 0;
    if (!ctx || ctx->state_len >= T) return c;
    if (!ctx->group) throw std::runtime_error("a branched sequence needs group ids for the rows after the state");
    c.branched = true;
    c.state = ctx->state_len;
    std::vector<int32_t> v(2 * T);
    for (uint64_t t = 0; t < T; ++t) {
        const bool first = t >= c.state && (t == c.state || ctx->group[t] != ctx->group[t - 1]);
        const int64_t pred = first ? (int64_t) c.state - 1 : (int64_t) t - 1;
        v[t] = (int32_t) pred;
        v[T + t] = pred < 0 ? (int32_t) c.pos0 : v[T + pred] + 1;
        if (first) c.runs.push_back({ t, t + 1 });
        else if (t >= c.state) c.runs.back().second = t + 1;
    }
    c.pred = cache_ints(dev, 1, std::move(v));
    c.pos = c.pred + T;
    return c;
}

// the gated convolution along the chains of a run context
void op_conv_gate_branch(glint_device * dev, const __half * bcx, const float * kernel, const chain_info & chain, __half * out, uint64_t rows, uint64_t C, uint64_t K) {
    if (!chain.branched) return op_conv_gate(dev, bcx, kernel, out, rows, C, K);
    prof PF(dev, "conv_gate");
    if (!rows) return;
    conv_gate_branch_kernel<<<blocks_for(rows * C, 256), 256>>>(bcx, kernel, chain.pred, out, (int64_t) rows, (int) C, (int) K);
    launched("conv_gate_branch");
}

// Attention for query rows [q0, q0 + nq). Head widths of 32, 64 and 128 run the fused kernel of
// gck_attn.cuh. Any other width (and option attn=blas) goes through cuBLAS in ranges of queries: the head
// vectors are first laid out contiguously per head; then, per range and per key/value head, one
// batched product gives the fp32 scores of its query heads (fp16 operands), one kernel does every
// masked softmax of the range (times the gate), and one batched product with the values writes
// the output rows in place.
void op_attention(glint_device * dev, const __half * qkv, uint64_t T, uint64_t cols, const __half * gate, const glint_attn_shape * s, const glint_mask * mask, uint64_t q0,
                  uint64_t nq, __half * out) {
    if (!nq) return;
    const int mode = mask->kind == GLINT_MASK_SET ? 1 : mask->kind == GLINT_MASK_BRANCH ? 2 : mask->kind == GLINT_MASK_NEAR ? 3 : 0;
    if (!dev->attn_blas && attn_supported(s->head_dim)) {  // the fused tensor-core kernel
        prof PF(dev, "attention");
        attn_args p{};
        p.qkv = qkv; p.gate = gate; p.out = out; p.T = (int64_t) T; p.cols = (int64_t) cols;
        p.mode = mode;
        p.group = mode ? mask_group(dev, mask, T) : nullptr;
        p.state_len = mode == 3 ? 0 : (int64_t) std::min<uint64_t>(mask->state_len, T);
        p.window = mask->window; p.H = (int) s->heads; p.Hk = (int) s->kv_heads; p.q0 = (int) q0; p.nq = (int) nq;
        p.scale = 1.0f / std::sqrt((float) s->head_dim);
        if (mode == 2 && mask->state_len == 0 && dev->attn_chains) {
            // chains with no state before them: tiles of one chain each, reading that chain's keys only (gck_attn.cuh)
            const int64_t QT = attn_big(p.H, p.nq, dev->tu.sms) ? 128 : 32, end = (int64_t) (q0 + nq);
            std::vector<int32_t> tiles;
            for (int64_t a = 0; a < (int64_t) T;) {
                int64_t b = a + 1;
                while (b < (int64_t) T && mask->group[b] == mask->group[a]) ++b;
                for (int64_t q = std::max<int64_t>(a, (int64_t) q0); q < std::min(b, end); q += QT) {
                    tiles.push_back((int32_t) q); tiles.push_back((int32_t) std::min({ q + QT, b, end })); tiles.push_back((int32_t) a);
                }
                a = b;
            }
            p.n_tiles = (int) (tiles.size() / 3);
            p.tiles = cache_ints(dev, 3, std::move(tiles));
        }
        ++g_launches; ck(attn_launch(p, (int) s->head_dim, dev->tu.sms, 0), "attention");
        return;
    }
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, rep = H / Hk, ocols = H * D;
    const bool     set = mode != 0;  // keys from row 0
    const int *    group = mode ? mask_group(dev, mask, T) : nullptr;
    const uint64_t window = set ? 0 : std::min<uint64_t>(mask->window, T);
    // rows a range of queries may take: its scores are [H][rows][keys] floats and as many halves
    uint64_t step = nq;
    if (set) step = std::max<uint64_t>(1, std::min<uint64_t>(nq, dev->attn_bytes / (H * T * 6)));
    else {
        step = std::min<uint64_t>(nq, std::max<uint64_t>(window, 256));
        while (step > 1 && H * step * (step + window) * 6 > dev->attn_bytes) step = (step + 1) / 2;
    }
    const uint64_t max_keys = set ? T : std::min<uint64_t>(T, step + window);
    __half *       pl = dev->take<__half>(T * cols);
    float *        sc = dev->take<float>(H * step * max_keys);
    __half *       pr = dev->take<__half>(H * step * max_keys);
    {
        prof PF(dev, "attn_pack");
        attn_pack_kernel<<<blocks_for(T * cols, 256), 256>>>(qkv, pl, (int64_t) T, (int) (H + 2 * Hk), (int) D);
        launched("attention layout");
    }
    const __half * Q = pl, * K = pl + H * T * D, * V = K + Hk * T * D;
    const float    one = 1.0f, zero = 0.0f;
    for (uint64_t i0 = q0; i0 < q0 + nq; i0 += step) {
        const uint64_t n = std::min(step, q0 + nq - i0);
        const uint64_t k0 = set ? 0 : (i0 + 1 > window ? i0 + 1 - window : 0), k1 = mode == 1 || mode == 3 ? T : i0 + n, nk = k1 - k0;
        {
            prof PF(dev, "attn_scores");
            for (uint64_t g = 0; g < Hk; ++g)
                cb_ok(cublasGemmStridedBatchedEx(dev->cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) nk, (int) n, (int) D, &one, K + (g * T + k0) * D, CUDA_R_16F, (int) D, 0,
                                                 Q + (g * rep * T + i0) * D, CUDA_R_16F, (int) D, (long long) (T * D), &zero, sc + g * rep * n * nk, CUDA_R_32F, (int) nk,
                                                 (long long) (n * nk), (int) rep, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                      "attention scores");
        }
        {
            prof PF(dev, "attn_softmax");
            softmax_args a{};
            a.s = sc; a.p = pr; a.gate = gate; a.group = group; a.scale = 1.0f / std::sqrt((float) D);
            a.H = (int) H; a.nq = (int) n; a.nk = (int) nk; a.q0 = (int) i0; a.k0 = (int) k0;
            a.mode = mode; a.window = mask->window; a.state_len = (int64_t) std::min<uint64_t>(mask->state_len, T);
            softmax_kernel<<<(unsigned) (H * n), ROW_THREADS>>>(a);
            launched("attention softmax");
        }
        {
            prof PF(dev, "attn_values");
            for (uint64_t g = 0; g < Hk; ++g)
                cb_ok(cublasGemmStridedBatchedEx(dev->cb, CUBLAS_OP_N, CUBLAS_OP_N, (int) D, (int) n, (int) nk, &one, V + (g * T + k0) * D, CUDA_R_16F, (int) D, 0,
                                                 pr + g * rep * n * nk, CUDA_R_16F, (int) nk, (long long) (n * nk), &zero, out + i0 * ocols + g * rep * D, CUDA_R_16F, (int) ocols,
                                                 (long long) D, (int) rep, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                      "attention values");
        }
    }
    dev->give(pl); dev->give(sc); dev->give(pr);
}

void op_add(glint_device * dev, const __half * a, const __half * b, __half * out, uint64_t n) {
    prof PF(dev, "add");
    if (!n) return;
    add_kernel<<<blocks_for(n, 256), 256>>>(a, b, out, (int64_t) n);
    launched("add");
}
void op_gate(glint_device * dev, const __half * x, const __half * gate, __half * out, uint64_t n) {
    prof PF(dev, "gate");
    if (!n) return;
    gate_kernel<<<blocks_for(n, 256), 256>>>(x, gate, out, (int64_t) n);
    launched("gate");
}

void op_attn_prepare_rope(glint_device * dev, __half * qkv, uint64_t rows, uint64_t cols, const glint_attn_shape * s, const float * qn, const float * kn, float eps, double theta,
                          uint32_t rope_dim, const int * positions, uint64_t pos0) {
    prof PF(dev, "attn_prepare");
    if (!rows) return;
    const float *  inv = rope_inv(dev, theta, rope_dim / 2, rope_dim);  // 1 / theta^(2 i / rope_dim)
    const uint64_t units = rows * (s->heads + s->kv_heads);
    attn_prepare_rope_kernel<<<blocks_for(units, 8), 256>>>(qkv, (int64_t) rows, (int) cols, (int) s->heads, (int) s->kv_heads, (int) s->head_dim, qn, kn, eps, inv, (int) rope_dim,
                                                            positions, pos0);
    launched("attention_prepare_rope");
}

void op_attn_prepare_table(glint_device * dev, __half * qkv, uint64_t rows, uint64_t cols, const glint_attn_shape * s, const glint_rope_table * rope, const int * positions,
                           uint64_t pos0) {
    prof PF(dev, "attn_prepare");
    if (!rows) return;
    const std::vector<float> host(rope->inv_freq, rope->inv_freq + rope->pairs);
    const float * inv = nullptr;
    for (auto & r : dev->freqs)
        if (r.host == host) inv = r.inv;
    if (!inv) {
        float * p = nullptr;
        ck(cudaMalloc(&p, host.size() * 4), "device allocation");
        dev->freqs.push_back({ host, p });
        const cudaError_t e = cudaMemcpy(p, host.data(), host.size() * 4, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { dev->freqs.pop_back(); cudaFree(p); ck(e, "upload of rotation frequencies"); }
        inv = p;
    }
    const uint64_t units = rows * (s->heads + s->kv_heads);
    attn_prepare_table_kernel<<<blocks_for(units, 8), 256>>>(qkv, (int64_t) rows, (int) cols, (int) s->heads, (int) s->kv_heads, (int) s->head_dim, inv, positions, pos0,
                                                             (float) rope->scale_span, (float) rope->scale_beta);
    launched("attention_prepare_table");
}

// The gated delta net over the rows of `chain`, in ranges of rows; a range hands its state to
// the next one through memory, and every branch starts from the state's.
void op_gdn(glint_device * dev, const __half * qkv, const __half * z, const __half * ab, const glint_gdn_shape * sh, const glint_tensor * kernel, const float * a_log,
            const float * dt_bias, const float * norm, float eps, const chain_info & chain, __half * out, uint64_t T) {
    prof PF(dev, "gdn");
    if (!T) return;
    const uint64_t Hk = sh->key_heads, Hv = sh->value_heads, Dk = sh->key_dim, Dv = sh->value_dim, C = 2 * Hk * Dk + Hv * Dv;
    const uint64_t R = std::min<uint64_t>(T, std::max<uint64_t>(dev->gdn_rows, 1)), ssize = Hv * Dk * Dv;
    // Branches side by side: consecutive branches whose rows together are at most gdn_chain_rows share one
    // launch, a block of the recurrence a head and branch (gck_gdn.cuh). [first, last) of chain.runs each.
    std::vector<std::pair<size_t, size_t>> sets;
    uint64_t wide = R;
    for (size_t i = 0; i < chain.runs.size();) {
        size_t j = i + 1;
        while (j < chain.runs.size() && chain.runs[j].second - chain.runs[i].first <= dev->gdn_chain_rows) ++j;
        if (j - i > 1) wide = std::max(wide, chain.runs[j - 1].second - chain.runs[i].first);
        sets.push_back({ i, j });
        i = j;
    }
    gdn_args p{};
    p.qkv = qkv; p.z = z; p.ab = ab; p.pred = chain.pred; p.kernel = kernel->f; p.a_log = a_log; p.dt_bias = dt_bias; p.norm = norm; p.out = out;
    p.Hk = (int) Hk; p.Hv = (int) Hv; p.Dk = (int) Dk; p.Dv = (int) Dv; p.K = (int) kernel->cols; p.C = (int) C; p.eps = eps;
    p.cf = dev->take<float>(wide * C); p.sc = dev->take<float2>(wide * Hv); p.of = dev->take<float>(wide * Hv * Dv);
    float * carry = dev->take<float>(ssize), * at_state = chain.runs.empty() ? nullptr : dev->take<float>(ssize);
    try {
        // rows [a, b) of one chain: from the state `init` (null: zero), leaving it in `keep` if asked
        auto run = [&](uint64_t a, uint64_t b, const float * init, float * keep) {
            for (uint64_t r0 = a; r0 < b; r0 += R) {
                const uint64_t n = std::min(R, b - r0);
                p.r0 = (int64_t) r0; p.n = (int) n;
                p.s_in = r0 == a ? init : carry;
                p.s_out = r0 + n == b ? keep : carry;
                g_launches += 4; ck(gdn_launch(p, 0), "gated delta net");
            }
        };
        const float * from = chain.state ? at_state : nullptr;
        run(0, chain.state, nullptr, chain.state ? at_state : nullptr);
        for (const auto & set : sets) {
            if (set.second - set.first == 1) { run(chain.runs[set.first].first, chain.runs[set.first].second, from, nullptr); continue; }
            std::vector<int32_t> rows;
            for (size_t k = set.first; k < set.second; ++k) { rows.push_back((int32_t) chain.runs[k].first); rows.push_back((int32_t) chain.runs[k].second); }
            p.runs = cache_ints(dev, 2, std::move(rows)); p.n_runs = (int) (set.second - set.first);
            p.r0 = (int64_t) chain.runs[set.first].first; p.n = (int) (chain.runs[set.second - 1].second - chain.runs[set.first].first);
            p.s_in = from; p.s_out = nullptr;
            g_launches += 4; ck(gdn_launch(p, 0), "gated delta net");
            p.runs = nullptr; p.n_runs = 0;
        }
    } catch (...) {
        dev->give(p.cf); dev->give(p.sc); dev->give(p.of); dev->give(carry); dev->give(at_state);
        throw;
    }
    dev->give(p.cf); dev->give(p.sc); dev->give(p.of); dev->give(carry); dev->give(at_state);
}

void op_pointer_head(glint_device * dev, const __half * x, uint64_t n, uint64_t d, const glint_pointer * head, const uint32_t * counts, uint64_t n_questions, float * out) {
    if (!n) return;
    const uint64_t p = head->wq->rows;
    std::vector<int32_t> is_q(n, 0);
    for (uint64_t i = 0, row = 0; i < n_questions; row += counts[i++]) is_q[row] = 1;
    int *   dq = dev->take<int>(n);
    float * proj = dev->take<float>(n * p);
    std::vector<float> pr(n * p);
    try {
        ck(cudaMemcpy(dq, is_q.data(), n * 4, cudaMemcpyHostToDevice), "upload of question rows");
        pointer_proj_kernel<<<(unsigned) (n * p), ROW_THREADS>>>(x, dq, head->wq->f, head->wq->h, head->bq->f, head->wk->f, head->wk->h, head->bk->f, proj, (int) p, (int) d);
        launched("pointer head");
        ck(cudaMemcpy(pr.data(), proj, pr.size() * 4, cudaMemcpyDeviceToHost), "answer read");
    } catch (...) { dev->give(dq); dev->give(proj); throw; }
    dev->give(dq); dev->give(proj);
    uint64_t row = 0, at = 0;
    for (uint64_t i = 0; i < n_questions; ++i) {
        const float * q = &pr[row * p];
        for (uint64_t j = 1; j < counts[i]; ++j) {
            const float * k = &pr[(row + j) * p];
            double sum = 0;
            for (uint64_t o = 0; o < p; ++o) sum += (double) k[o] * q[o];
            out[at++] = (float) (sum * (double) head->scale);
        }
        row += counts[i];
    }
}

void op_head(glint_device * dev, const __half * x, uint64_t rows, uint64_t d, const glint_tensor * table, const int32_t * token_ids, uint64_t n_tokens, float * out) {
    if (!rows || !n_tokens) return;
    int *    di   = dev->take<int>(n_tokens);
    float *  dout = dev->take<float>(rows * n_tokens);
    __half * rows_dev = nullptr;
    std::vector<int32_t> hi(token_ids, token_ids + n_tokens);
    const __half * tp = table->h;
    if (!tp) {  // a host table: only the rows asked for go to the card
        std::vector<uint16_t> pick(n_tokens * d);
        for (uint64_t j = 0; j < n_tokens; ++j) {
            memcpy(&pick[j * d], &table->host[(uint64_t) token_ids[j] * d], d * 2);
            hi[j] = (int32_t) j;
        }
        rows_dev = dev->take<__half>(n_tokens * d);
        ck(cudaMemcpy(rows_dev, pick.data(), pick.size() * 2, cudaMemcpyHostToDevice), "upload of head rows");
        tp = rows_dev;
    }
    ck(cudaMemcpy(di, hi.data(), n_tokens * 4, cudaMemcpyHostToDevice), "upload of token ids");
    head_kernel<<<(unsigned) (rows * n_tokens), ROW_THREADS>>>(x, tp, di, dout, (int) n_tokens, (int) d);
    launched("head");
    std::vector<float> res(rows * n_tokens);
    ck(cudaMemcpy(res.data(), dout, res.size() * 4, cudaMemcpyDeviceToHost), "answer read");
    memcpy(out, res.data(), res.size() * 4);
    dev->give(di); dev->give(dout); dev->give(rows_dev);
}

void op_embed(glint_device * dev, const glint_tensor * table, const int32_t * ids, uint64_t n, __half * out) {
    prof PF(dev, "embed");
    if (!n) return;
    const uint64_t d = table->cols;
    if (table->h) { op_gather(dev, table->h, ids, n, d, out); return; }
    std::vector<uint16_t> pick(n * d);
#pragma omp parallel for if (n > 512)
    for (int64_t r = 0; r < (int64_t) n; ++r) memcpy(&pick[(uint64_t) r * d], &table->host[(uint64_t) ids[r] * d], d * 2);
    ck(cudaMemcpy(out, pick.data(), pick.size() * 2, cudaMemcpyHostToDevice), "upload of embedding rows");
}

// host-side conversions of an upload (kept out of the GUARD macro: they carry pragmas)
void to_half(uint32_t dtype, const void * data, size_t n, uint16_t * h, float * f) {
#pragma omp parallel for if (n > (1u << 20))
    for (int64_t i = 0; i < (int64_t) n; ++i) {
        float v;
        if (dtype == GLINT_DTYPE_F32) memcpy(&v, (const char *) data + 4 * i, 4);
        else {
            uint16_t b;
            memcpy(&b, (const char *) data + 2 * i, 2);
            if (dtype == GLINT_DTYPE_BF16) { const uint32_t u = (uint32_t) b << 16; memcpy(&v, &u, 4); }
            else v = h2f(b);
        }
        h[i] = f2h(v);
        if (f) f[i] = v;
    }
}
void pad_rows(const uint8_t * src, uint64_t rows, uint64_t rb, uint64_t kb, uint8_t * dst) {
#pragma omp parallel for if (rows * kb > (1u << 22))
    for (int64_t r = 0; r < (int64_t) rows; ++r) memcpy(dst + (uint64_t) r * kb, src + (uint64_t) r * rb, rb);
}

}  // namespace

extern "C" {

uint32_t     glint_abi_version(void) { return GLINT_ABI_VERSION; }
const char * glint_backend_name(void) { return "cuda"; }
const char * glint_last_error(glint_device * dev) { return dev ? dev->err.c_str() : g_open_error.c_str(); }

int glint_open(const char * options, glint_device ** out) {
    if (!out) return fail(nullptr, "glint_open: NULL out");
    *out = nullptr;
    glint_device * dev = nullptr;
    try {
        dev = new glint_device();
        int         w4a4 = -1;
        bool        decode = false, mx_wide = false;
        int         native8 = -1;  // option fp8: 1 native, 0 half, -1 by the card
        std::string opts = options ? options : "";
        for (size_t at = 0; at < opts.size();) {
            size_t end = opts.find(';', at);
            if (end == std::string::npos) end = opts.size();
            const std::string kv = opts.substr(at, end - at);
            at = end + 1;
            if (kv.empty()) continue;
            const size_t      eq = kv.find('=');
            const std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
            if (key == "device") dev->ordinal = atoi(val.c_str());
            else if (key == "tables" && (val == "host" || val == "device")) dev->host_tables = val == "host";
            else if (key == "w4a4" && (val == "0" || val == "1" || val == "decode")) w4a4 = val == "0" ? 0 : val == "1" ? 1 : 2;
            else if (key == "w4a8" && (val == "packed" || val == "wide")) dev->w4a8_wide = val == "wide";
            else if (key == "fp8" && (val == "native" || val == "half")) native8 = val == "native";
            else if (key == "nvfp4" && (val == "auto" || val == "decode")) decode = val == "decode";
            else if (key == "mxfp4" && (val == "auto" || val == "wide")) mx_wide = val == "wide";
            else if (key == "profile") dev->profile = atoi(val.c_str()) != 0;
            else if (key == "tile" && (val == "auto" || val == "big" || val == "mid" || val == "small"))
                dev->tu.tile = val == "big" ? TILE_BIG : val == "mid" ? TILE_MID : val == "small" ? TILE_SMALL : TILE_AUTO;
            else if (key == "group") dev->tu.group = atoi(val.c_str());
            else if (key == "attn" && (val == "fused" || val == "blas")) dev->attn_blas = val == "blas";
            else if (key == "ffn_rows" && atoll(val.c_str()) > 0) dev->ffn_rows = (uint64_t) atoll(val.c_str());
            else if (key == "gdn_rows" && atoll(val.c_str()) > 0) dev->gdn_rows = (uint64_t) atoll(val.c_str());
            else if (key == "gdn_chain_rows" && atoll(val.c_str()) >= 0) dev->gdn_chain_rows = (uint64_t) atoll(val.c_str());
            else if (key == "attn_chains" && (val == "0" || val == "1")) dev->attn_chains = val == "1";
            else if (key == "linear" && (val == "rows" || val == "blas")) dev->linear_rows = val == "rows";
            else if (key == "layernorm" && (val == "rows" || val == "thread")) dev->layernorm_rows = val == "rows";
            else if (key == "attn_mb" && atoll(val.c_str()) > 0) dev->attn_bytes = (uint64_t) atoll(val.c_str()) << 20;
            else if (key == "pool_mb") dev->pool_cap = (size_t) atoll(val.c_str()) << 20;
            else throw std::runtime_error("cuda backend: unknown option or value '" + kv + "' (known: device, tables, w4a4, w4a8, fp8, nvfp4, mxfp4, tile, group, attn, ffn_rows, gdn_rows, gdn_chain_rows, attn_chains, linear, layernorm, attn_mb, pool_mb, profile)");
        }
        int count = 0;
        ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (dev->ordinal < 0 || dev->ordinal >= count) throw std::runtime_error("cuda backend: no CUDA device " + std::to_string(dev->ordinal) + " (" + std::to_string(count) + " visible)");
        ck(cudaSetDevice(dev->ordinal), "cudaSetDevice");
        ck(cudaGetDeviceProperties(&dev->prop, dev->ordinal), "cudaGetDeviceProperties");
        dev->cc_major = dev->prop.major; dev->cc_minor = dev->prop.minor;
        if (dev->cc_major < 8) throw std::runtime_error("cuda backend: this build's product kernel needs compute capability 8.0 or later");
        // The integer 4-bit tensor-core forms exist on compute capability 7.5 .. 8.9 and are documented as
        // removed from 9.0: there the 4 x 4 product runs on the 8-bit form, nibbles widened in registers.
        // Below 8.9 there is no 8-bit float instruction. An RTX 40's drops the small products of a step beside a large one (kernels/cuda/README.md):
        // on a real model 4 of 148 products were off by up to 0.6%, so float16 is the default there.
        dev->fp8_half = dev->cc_major == 8 && dev->cc_minor < 9 ? true : native8 < 0 ? dev->cc_major == 8 : native8 == 0;
        const bool has_s4 = dev->cc_major == 8 || (dev->cc_major == 7 && dev->cc_minor >= 5);
        dev->s4_native = has_s4 && w4a4 != 2;
        dev->list_w4a4 = w4a4 != 0 && !dev->w4a8_wide;
        if ((!decode || !mx_wide) && (dev->cc_major == 12 || dev->cc_major == 10)) {  // asked of the code that runs here: a library built for other cards has no such kernel
            int * d = nullptr, has = 0;
            ck(cudaMalloc(&d, sizeof(int)), "device allocation");
            nvfp4_native_probe<<<1, 1>>>(d);
            const cudaError_t e = cudaMemcpy(&has, d, sizeof(int), cudaMemcpyDeviceToHost);
            cudaFree(d);
            ck(e, "NVFP4 probe");
            dev->nvfp4_native = decode ? 0 : has;
            dev->mxfp4_native = has == 1 && !mx_wide;  // the instruction is mma.sync's: compute capability 12 only
        }
        int l2 = 0;
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev->ordinal);
        dev->tu.l2_bytes = l2; dev->tu.sms = dev->prop.multiProcessorCount;
        cb_ok(cublasCreate(&dev->cb), "cublasCreate");
        *out = dev;
        return 0;
    } catch (const std::exception & e) {
        delete dev;
        return fail(nullptr, e.what());
    } catch (...) {
        delete dev;
        return fail(nullptr, "glint_open: unknown error");
    }
}

void glint_close(glint_device * dev) {
    if (!dev) return;
    cudaSetDevice(dev->ordinal);
    cudaDeviceSynchronize();
    if (!dev->times.empty()) prof_report(dev, 0);
    for (auto & c : dev->cached) dev->give(c.dev);
    dev->drain();
    for (auto & r : dev->ropes) cudaFree(r.inv);
    for (auto & r : dev->freqs) cudaFree(r.inv);
    for (auto & r : dev->axial) cudaFree(r.inv);
    for (auto & kv : dev->size_of) cudaFree(kv.first);  // request memory the host never handed back
    if (dev->cb) cublasDestroy(dev->cb);
    delete dev;  // model handles still held by the host are the host's to free first
}

int glint_get_caps(glint_device * dev, glint_caps * caps) {
    if (!dev || !caps) return fail(dev, "glint_get_caps: NULL argument");
    GUARD(dev, {
        const uint32_t sz = caps->struct_size;
        glint_caps     c{};
        c.struct_size = sizeof(glint_caps);
        c.abi_version = GLINT_ABI_VERSION;
        c.flags = GLINT_CAP_ASYNC | GLINT_CAP_STAGES | GLINT_CAP_BLOCKS | GLINT_CAP_WHOLE_FORWARD;
        c.float_bits = 16;
        // measured on an RTX 4090 (sm_89) at its 150 W cap: 4 x 4 at 1.7-1.8x the 8 x 8 rate in the product kernel
        if (dev->list_w4a4 && dev->s4_native) c.precisions[c.n_precisions++] = { 4, 4, 0, 1.7f };
        c.precisions[c.n_precisions++] = { 8, 8, 0, 1.0f };
        c.precisions[c.n_precisions++] = { 4, 8, 0, 1.0f };
        if (dev->list_w4a4 && !dev->s4_native) c.precisions[c.n_precisions++] = { 4, 4, 0, 1.0f };
        snprintf(c.preferred_build, sizeof(c.preferred_build), "w8a8");
        c.preferred_level = GLINT_LEVEL_BLOCKS;
        c.attention_query_rows = 0;
        c.max_rows = 0;
        c.request_mb = (uint32_t) (dev->pool_cap >> 20);  // beyond the pool every block is allocated and freed again
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) { c.memory_total = tot; c.memory_free = fr + dev->pooled; }
        snprintf(c.device_name, sizeof(c.device_name), "%.100s (sm_%d%d)", dev->prop.name, dev->cc_major, dev->cc_minor);
        memcpy(caps, &c, std::min<size_t>(sz ? sz : sizeof(c), sizeof(c)));
        return 0;
    })
}

int glint_sync(glint_device * dev) {
    if (!dev) return -1;
    GUARD(dev, { ck(cudaDeviceSynchronize(), "glint_sync"); return 0; })
}

// ---- uploads ----
int glint_tensor_upload(glint_device * dev, uint32_t dtype, const void * data, uint64_t rows, uint64_t cols, glint_tensor ** out) {
    if (!dev || !data || !out) return fail(dev, "glint_tensor_upload: NULL argument");
    if (dtype != GLINT_DTYPE_F32 && dtype != GLINT_DTYPE_BF16 && dtype != GLINT_DTYPE_F16) return fail(dev, "glint_tensor_upload: unknown dtype");
    if (!rows || !cols) return fail(dev, "glint_tensor_upload: empty tensor");
    GUARD(dev, {
        const size_t n = rows * cols;
        const bool   small = n <= ((size_t) 1 << 20);
        std::vector<uint16_t> h(n);
        std::vector<float>    f(small ? n : 0);
        to_half(dtype, data, n, h.data(), small ? f.data() : nullptr);
        auto * t = new glint_tensor();
        t->rows = rows; t->cols = cols;
        try {
            if (dev->host_tables && n * 2 >= ((size_t) 64 << 20)) t->host = std::move(h);
            else {
                ck(cudaMalloc(&t->h, n * 2), "device allocation for a float tensor (option tables=host keeps large tables off the card)");
                ck(cudaMemcpy(t->h, h.data(), n * 2, cudaMemcpyHostToDevice), "tensor upload");
            }
            if (small) {
                ck(cudaMalloc(&t->f, n * 4), "device allocation");
                ck(cudaMemcpy(t->f, f.data(), n * 4, cudaMemcpyHostToDevice), "tensor upload");
            }
        } catch (...) {
            cudaFree(t->h); cudaFree(t->f);
            delete t;
            throw;
        }
        *out = t;
        return 0;
    })
}
void glint_tensor_free(glint_device * dev, glint_tensor * t) {
    if (!dev || !t) return;
    cudaSetDevice(dev->ordinal);
    cudaDeviceSynchronize();
    cudaFree(t->h); cudaFree(t->f);
    delete t;
}

int glint_weight_upload(glint_device * dev, uint32_t bits, const void * codes, uint64_t rows, uint64_t cols, const float * scale, glint_weight ** out) {
    if (!dev || !codes || !scale || !out) return fail(dev, "glint_weight_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_weight_upload: bits must be 8 or 4");
    if (!rows || !cols) return fail(dev, "glint_weight_upload: empty weight");
    if (bits == 4 && dev->w4a8_wide) {
        const std::vector<int8_t> b = glf::unpack4((const uint8_t *) codes, rows, cols);
        return glint_weight_upload(dev, 8, b.data(), rows, cols, scale, out);
    }
    GUARD(dev, {
        // the file's rows (already bytes or packed nibbles) copied to padded rows in ordinary memory
        const uint64_t kb = row_bytes(cols, bits), rb = bits == 8 ? cols : (cols + 1) / 2;
        std::vector<uint8_t> pw(rows * kb, 0);
        pad_rows((const uint8_t *) codes, rows, rb, kb, pw.data());
        if (bits == 4 && (cols & 1))  // an odd width: the pad nibble of every row is zero whatever the file holds
            for (uint64_t r = 0; r < rows; ++r) pw[r * kb + rb - 1] &= 0x0F;
        const std::vector<float> sc(scale, scale + rows);
        auto * w = new glint_weight{ rows, cols, kb, bits, nullptr, nullptr };
        try {
            ck(cudaMalloc(&w->w, pw.size()), "device allocation for a weight");
            ck(cudaMalloc(&w->scale, rows * 4), "device allocation");
            ck(cudaMemcpy(w->w, pw.data(), pw.size(), cudaMemcpyHostToDevice), "weight upload");
            ck(cudaMemcpy(w->scale, sc.data(), rows * 4, cudaMemcpyHostToDevice), "weight upload");
        } catch (...) {
            cudaFree(w->w); cudaFree(w->scale);
            delete w;
            throw;
        }
        *out = w;
        return 0;
    })
}
// NVFP4 weights stay as they are, in rows of codes and scales (gck_nvfp4.cuh).
static int upload_nvfp4(glint_device * dev, const uint8_t * codes, const uint8_t * bs, uint64_t rows, uint64_t cols, const float * scale, glint_weight ** out) {
    if (!bs) return fail(dev, "glint_weight_upload_float: block scales are missing");
    GUARD(dev, {
        const uint64_t kb = row_bytes(cols, NVFP4), rb = (cols + 1) / 2, nb = (cols + 15) / 16, at = kb / (BK + BS) * BK;
        for (uint64_t i = 0; i < rows * nb; ++i)
            if (bs[i] >= 0x7F) return fail(dev, "glint_weight_upload_float: a block scale is not a number, or is negative");
        std::vector<uint8_t> pw(rows * kb, 0);
        for (uint64_t r = 0; r < rows; ++r) {
            memcpy(&pw[r * kb], codes + r * rb, rb);
            if (cols & 1) pw[r * kb + rb - 1] &= 0x0F;
            memcpy(&pw[r * kb + at], bs + r * nb, nb);
        }
        const std::vector<float> sc(scale, scale + rows);
        auto * w = new glint_weight{ rows, cols, kb, NVFP4, nullptr, nullptr };
        try {
            ck(cudaMalloc(&w->w, pw.size()), "device allocation for a weight");
            ck(cudaMalloc(&w->scale, rows * 4), "device allocation");
            ck(cudaMemcpy(w->w, pw.data(), pw.size(), cudaMemcpyHostToDevice), "weight upload");
            ck(cudaMemcpy(w->scale, sc.data(), rows * 4, cudaMemcpyHostToDevice), "weight upload");
        } catch (...) {
            cudaFree(w->w); cudaFree(w->scale);
            delete w;
            throw;
        }
        *out = w;
        return 0;
    })
}
// MXFP4 weights for the block-scaled instruction (MXF4 in gck_gemm.cuh): codes i and i + 16 of every 32 in one byte, scales as they are.
static int upload_mxfp4(glint_device * dev, const uint8_t * codes, const uint8_t * bs, uint64_t rows, uint64_t cols, const float * scale, glint_weight ** out) {
    if (!bs) return fail(dev, "glint_weight_upload_float: block scales are missing");
    GUARD(dev, {
        const uint64_t kb = row_bytes(cols, 8) / 2, rb = (cols + 1) / 2, nb = (cols + 31) / 32, stages = kb * 2 / BK;
        for (uint64_t i = 0; i < rows * nb; ++i)
            if (bs[i] == 0xFF) return fail(dev, "glint_weight_upload_float: a block scale is not a number");
        std::vector<uint8_t> pw(rows * kb, 0), ps((rows + 255) / 256 * 128 * stages * 8, 0);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t k = 0; k < cols; ++k)
                pw[r * kb + k / 32 * 16 + k % 16] |= (uint8_t) ((codes[r * rb + k / 2] >> (k % 2 * 4) & 0xF) << (k % 32 / 16 * 4));
            for (uint64_t b = 0; b < nb; ++b) ps[(r / 2 * stages * 4 + b) * 2 + r % 2] = bs[r * nb + b];
        }
        const std::vector<float> sc(scale, scale + rows);
        auto * w = new glint_weight{ rows, cols, kb, E4M3, nullptr, nullptr };
        w->mx4 = true;
        try {
            ck(cudaMalloc(&w->w, pw.size()), "device allocation for a weight");
            ck(cudaMalloc(&w->scale, rows * 4), "device allocation");
            ck(cudaMalloc(&w->blocks, ps.size()), "device allocation");
            ck(cudaMemcpy(w->w, pw.data(), pw.size(), cudaMemcpyHostToDevice), "weight upload");
            ck(cudaMemcpy(w->scale, sc.data(), rows * 4, cudaMemcpyHostToDevice), "weight upload");
            ck(cudaMemcpy(w->blocks, ps.data(), ps.size(), cudaMemcpyHostToDevice), "weight upload");
        } catch (...) { glint_weight_free(dev, w); throw; }
        *out = w;
        return 0;
    })
}
int glint_weight_upload_float(glint_device * dev, const glint_float_format * format, const void * codes, const void * block_scales, uint64_t rows,
                              uint64_t cols, const float * scale, glint_weight ** out) {
    if (!dev || !format || !codes || !scale || !out) return fail(dev, "glint_weight_upload_float: NULL argument");
    const bool nvfp4 = format->element == GLINT_ELEMENT_E2M1 && format->scale_type == GLINT_SCALE_E4M3 && format->block == glf::NVFP4_BLOCK && !format->reserved;
    if (nvfp4 && rows && cols) return upload_nvfp4(dev, (const uint8_t *) codes, (const uint8_t *) block_scales, rows, cols, scale, out);
    if (!rows || !cols) return fail(dev, "glint_weight_upload_float: empty weight");
    const bool mxfp4 = format->element == GLINT_ELEMENT_E2M1 && format->scale_type == GLINT_SCALE_E8M0 && format->block == 32 && !format->reserved;
    if (mxfp4 && dev->mxfp4_native) return upload_mxfp4(dev, (const uint8_t *) codes, (const uint8_t *) block_scales, rows, cols, scale, out);
    std::vector<uint8_t> e;
    std::vector<float>   sc;
    std::string          bad = glf::widen(*format, codes, block_scales, rows, cols, scale, &e, &sc);
    std::vector<uint8_t> power;  // block scales too far apart to fold in: the product applies them
    if (!bad.empty() && format->scale_type == GLINT_SCALE_E8M0 && block_scales) bad = glf::widen_apart(*format, codes, block_scales, rows, cols, scale, &e, &sc, &power);
    if (!bad.empty()) return fail(dev, "glint_weight_upload_float: " + bad + " (this backend multiplies E4M3 bytes)");
    if (glint_weight_upload(dev, 8, e.data(), rows, cols, sc.data(), out)) return -1;
    (*out)->bits = E4M3;
    if (!power.empty()) GUARD(dev, {
        const uint64_t blocks = (cols + 31) / 32, stages = row_bytes(cols, 8) / BK;
        std::vector<uint8_t> pw((rows + 255) / 256 * 128 * stages * 8, 0);  // gemm_args::blocks, to whole tiles of rows
        for (uint64_t r = 0; r < rows; ++r)
            for (uint64_t b = 0; b < blocks; ++b) pw[(r / 2 * stages * 4 + b) * 2 + r % 2] = power[r * blocks + b];
        glint_weight * w = *out;
        *out = nullptr;
        try {
            ck(cudaMalloc(&w->blocks, pw.size()), "device allocation for a weight");
            ck(cudaMemcpy(w->blocks, pw.data(), pw.size(), cudaMemcpyHostToDevice), "weight upload");
        } catch (...) { glint_weight_free(dev, w); throw; }
        *out = w;
        return 0;
    })
    return 0;
}
int glint_get_float_formats(glint_device * dev, glint_float_support * list, uint32_t cap, uint32_t * n) {
    if (!dev || !n || (cap && !list)) return fail(dev, "glint_get_float_formats: NULL argument");
    // nvfp4 weights against E4M3 codes are not offered: their block
    // scales do not fold into E4M3, and no NVIDIA card multiplies the pair as it is.
    const uint32_t a = GLINT_CODES_E4M3;
    const uint32_t as = 8, own = dev->fp8_half ? 0 : 1;
    const float    rate = dev->fp8_half ? 0.45f : 0.7f; // RTX 4090, 7,680 x 2,048, 1,024 tokens, against w8a8
    std::vector<glint_float_support> mine = { { glf::FP8, a, as, own, rate }, { glf::MXFP8, a, as, own, rate }, { glf::MXFP4, a, dev->mxfp4_native ? 4u : as, dev->mxfp4_native ? 1u : own, dev->mxfp4_native ? 0.0f : rate }, { glf::FP4, a, as, own, rate } };
    mine.push_back({ glf::NVFP4, GLINT_CODES_NVFP4, 4, dev->nvfp4_native ? 1u : 0u, dev->nvfp4_native ? 0.0f : 0.23f });
    glf::list_formats(mine, list, cap, n);
    return 0;
}
void glint_weight_free(glint_device * dev, glint_weight * w) {
    if (!dev || !w) return;
    cudaSetDevice(dev->ordinal);
    cudaDeviceSynchronize();
    cudaFree(w->w); cudaFree(w->scale); cudaFree(w->blocks);
    delete w;
}

int glint_quant_upload(glint_device * dev, const int8_t * signs, uint64_t cols, float alpha, uint32_t bits, glint_quant ** out) {
    if (!dev || !out || (!signs && bits != E4M3 && bits != NVFP4)) return fail(dev, "glint_quant_upload: NULL argument");
    if (bits == E4M3 || bits == NVFP4) {
        if (!cols || cols % 128) return fail(dev, "glint_quant_upload: width must be a multiple of 128");
        *out = new glint_quant{ cols, bits, 0.0f, nullptr };
        return 0;
    }
    if (bits != 8 && bits != 4) return fail(dev, "glint_quant_upload: bits must be 8 or 4");
    if (!cols || cols % 128) return fail(dev, "glint_quant_upload: width must be a multiple of 128");
    for (uint64_t i = 0; i < cols; ++i)
        if (signs[i] != 1 && signs[i] != -1) return fail(dev, "glint_quant_upload: signs must be +1 or -1");
    GUARD(dev, {
        std::vector<float> s(cols);
        for (uint64_t i = 0; i < cols; ++i) s[i] = (float) signs[i];
        auto * q = new glint_quant{ cols, bits, alpha, nullptr };
        try {
            ck(cudaMalloc(&q->signs, cols * 4), "device allocation");
            ck(cudaMemcpy(q->signs, s.data(), cols * 4, cudaMemcpyHostToDevice), "quantizer upload");
        } catch (...) {
            cudaFree(q->signs);
            delete q;
            throw;
        }
        *out = q;
        return 0;
    })
}
void glint_quant_free(glint_device * dev, glint_quant * q) {
    if (!dev || !q) return;
    cudaSetDevice(dev->ordinal);
    cudaDeviceSynchronize();
    cudaFree(q->signs);
    delete q;
}

// ---- buffers ----
int glint_buffer_alloc(glint_device * dev, uint64_t rows, uint64_t cols, glint_buffer ** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc: NULL argument");
    if (!cols) return fail(dev, "glint_buffer_alloc: zero columns");
    GUARD(dev, {
        *out = new glint_buffer{ rows, cols, dev->take<__half>(std::max<uint64_t>(rows * cols, 1)), true };
        return 0;
    })
}
int glint_buffer_alloc_f32(glint_device * dev, uint64_t rows, uint64_t cols, glint_buffer ** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc_f32: NULL argument");
    if (!cols) return fail(dev, "glint_buffer_alloc_f32: zero columns");
    GUARD(dev, {
        *out = new glint_buffer{ rows, cols, nullptr, true, dev->take<float>(std::max<uint64_t>(rows * cols, 1)) };
        return 0;
    })
}
void glint_buffer_free(glint_device * dev, glint_buffer * b) {
    if (!dev || !b) return;
    if (b->owned) { dev->give(b->p); dev->give(b->f); }
    delete b;
}
int glint_codes_alloc(glint_device * dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes ** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if (bits != 8 && bits != 4 && bits != E4M3 && bits != NVFP4) return fail(dev, "glint_codes_alloc: bits must be 8, 4 or a GLINT_CODES_*");
    if (!cols) return fail(dev, "glint_codes_alloc: zero columns");
    GUARD(dev, {
        const uint64_t kb = row_bytes(cols, bits);
        auto * c = new glint_codes{ rows, cols, kb, bits, nullptr, nullptr };
        c->a = dev->take<uint8_t>(std::max<uint64_t>(rows * kb, 1));
        c->step = dev->take<float>(std::max<uint64_t>(rows, 1));
        // padding codes must be zero; recycled memory is not
        if (kb != (bits != 4 ? cols : cols / 2) && rows) {
            const cudaError_t e = cudaMemset(c->a, 0, rows * kb);
            if (e != cudaSuccess) { dev->give(c->a); dev->give(c->step); delete c; ck(e, "glint_codes_alloc"); }
        }
        *out = c;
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
        if (b->f) {
            std::vector<float> v(nrows * b->cols);
            if (!v.empty()) ck(cudaMemcpy(v.data(), b->f + row0 * b->cols, v.size() * 4, cudaMemcpyDeviceToHost), "glint_buffer_read");
            memcpy(out, v.data(), v.size() * 4);
            return 0;
        }
        std::vector<uint16_t> h(nrows * b->cols);
        if (!h.empty()) ck(cudaMemcpy(h.data(), b->p + row0 * b->cols, h.size() * 2, cudaMemcpyDeviceToHost), "glint_buffer_read");
        for (size_t i = 0; i < h.size(); ++i) out[i] = h2f(h[i]);
        return 0;
    })
}
int glint_buffer_write(glint_device * dev, glint_buffer * b, const float * data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    GUARD(dev, {
        if (b->f) {
            const std::vector<float> v(data, data + b->rows * b->cols);
            if (!v.empty()) ck(cudaMemcpy(b->f, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "glint_buffer_write");
            return 0;
        }
        std::vector<uint16_t> h(b->rows * b->cols);
        for (size_t i = 0; i < h.size(); ++i) h[i] = f2h(data[i]);
        if (!h.empty()) ck(cudaMemcpy(b->p, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "glint_buffer_write");
        return 0;
    })
}
int glint_codes_read(glint_device * dev, const glint_codes * c, int8_t * codes, float * step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_read: NULL argument");
    GUARD(dev, {
        if (!c->rows) return 0;
        std::vector<uint8_t> pa(c->rows * c->kb);
        std::vector<float>   st(c->rows);
        ck(cudaMemcpy(pa.data(), c->a, pa.size(), cudaMemcpyDeviceToHost), "glint_codes_read");
        ck(cudaMemcpy(st.data(), c->step, c->rows * 4, cudaMemcpyDeviceToHost), "glint_codes_read");
        memcpy(step, st.data(), c->rows * 4);
        for (uint64_t t = 0; t < c->rows; ++t) {
            const uint8_t * src = &pa[t * c->kb];
            int8_t *        dst = codes + t * c->cols;
            if (c->bits == NVFP4) {
                const uint64_t w = c->cols + (c->cols + 15) / 16;
                dst = codes + t * w;
                for (uint64_t k = 0; k < c->cols; ++k) dst[k] = (int8_t) ((src[k / 2] >> (4 * (k & 1))) & 0xF);
                memcpy(dst + c->cols, src + c->kb / (BK + BS) * BK, w - c->cols);
            } else if (c->bits != 4) memcpy(dst, src, c->cols);
            else
                for (uint64_t k = 0; k < c->cols; ++k) {
                    const int v = (src[k / 2] >> (4 * (k & 1))) & 0xF;
                    dst[k] = (int8_t) (v > 7 ? v - 16 : v);
                }
        }
        return 0;
    })
}
int glint_codes_write(glint_device * dev, glint_codes * c, const int8_t * codes, const float * step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_write: NULL argument");
    GUARD(dev, {
        if (!c->rows) return 0;
        const bool fl = c->bits == E4M3;
        const int  lo = c->bits == 4 ? -8 : -128, hi = c->bits == 4 ? 7 : 127;
        std::vector<uint8_t> pa(c->rows * c->kb, 0);
        const uint64_t nb = (c->cols + 15) / 16;
        for (uint64_t t = 0; c->bits == NVFP4 && t < c->rows; ++t) {
            const uint8_t * src = (const uint8_t *) codes + t * (c->cols + nb);
            uint8_t *       dst = &pa[t * c->kb];
            for (uint64_t k = 0; k < c->cols + nb; ++k)
                if (src[k] > (k < c->cols ? 0xF : 0x7E)) return fail(dev, "glint_codes_write: not an NVFP4 code or block scale");
            for (uint64_t k = 0; k < c->cols; ++k) dst[k / 2] |= (uint8_t) (src[k] << (4 * (k & 1)));
            memcpy(dst + c->kb / (BK + BS) * BK, src + c->cols, nb);
        }
        for (uint64_t t = 0; c->bits != NVFP4 && t < c->rows; ++t)
            for (uint64_t k = 0; k < c->cols; ++k) {
                const int v = codes[t * c->cols + k];
                if (v < lo || v > hi || (fl && (v & 0x7F) == 0x7F)) return fail(dev, "glint_codes_write: code outside the buffer's width");
                if (c->bits != 4) pa[t * c->kb + k] = (uint8_t) v;
                else pa[t * c->kb + k / 2] |= (uint8_t) ((v & 0xF) << (4 * (k & 1)));
            }
        const std::vector<float> st(step, step + c->rows);
        ck(cudaMemcpy(c->a, pa.data(), pa.size(), cudaMemcpyHostToDevice), "glint_codes_write");
        ck(cudaMemcpy(c->step, st.data(), c->rows * 4, cudaMemcpyHostToDevice), "glint_codes_write");
        return 0;
    })
}

// ---- level 1: stages ----
int glint_embed(glint_device * dev, const glint_tensor * table, const int32_t * ids, uint64_t n, glint_buffer * out) {
    if (!dev || !table || !ids || !out) return fail(dev, "glint_embed: NULL argument");
    NO_F32(dev, "glint_embed", out);
    if (out->rows != n || out->cols != table->cols) return fail(dev, "glint_embed: out must be [n, table.cols]");
    for (uint64_t i = 0; i < n; ++i)
        if (ids[i] < 0 || (uint64_t) ids[i] >= table->rows) return fail(dev, "glint_embed: token id out of range");
    GUARD(dev, { op_embed(dev, table, ids, n, out->p); return 0; })
}
int glint_gather(glint_device * dev, const glint_buffer * x, const int32_t * rows, uint64_t n, glint_buffer * out) {
    if (!dev || !x || !rows || !out) return fail(dev, "glint_gather: NULL argument");
    NO_F32(dev, "glint_gather", x, out);
    if (out->rows != n || out->cols != x->cols) return fail(dev, "glint_gather: out must be [n, x.cols]");
    if (out->p == x->p) return fail(dev, "glint_gather: out must not be x");
    for (uint64_t i = 0; i < n; ++i)
        if (rows[i] < 0 || (uint64_t) rows[i] >= x->rows) return fail(dev, "glint_gather: row out of range");
    GUARD(dev, { if (n) op_gather(dev, x->p, rows, n, x->cols, out->p); return 0; })
}

int glint_rmsnorm(glint_device * dev, const glint_buffer * x, const glint_tensor * weight, float eps, const glint_buffer * residual, glint_buffer * out) {
    if (!dev || !x || !weight || !out) return fail(dev, "glint_rmsnorm: NULL argument");
    if (weight->rows * weight->cols != x->cols || !weight->f) return fail(dev, "glint_rmsnorm: weight width mismatch");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_rmsnorm: out shape mismatch");
    if (residual && (residual->rows != x->rows || residual->cols != x->cols)) return fail(dev, "glint_rmsnorm: residual shape mismatch");
    const int kind = kind_of({ x, residual, out });
    if (kind < 0) return fail(dev, "glint_rmsnorm: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, {
        prof PF(dev, "rmsnorm_f32");
        if (!x->rows) return 0;
        glv::rmsnorm32_kernel<<<blocks_for(x->rows, 256), 256>>>(x->f, weight->f, eps, residual ? residual->f : nullptr, out->f, (int64_t) x->rows, (int) x->cols);
        launched("rmsnorm");
        return 0;
    })
    GUARD(dev, { op_rmsnorm(dev, x->p, weight->f, eps, residual ? residual->p : nullptr, out->p, x->rows, x->cols); return 0; })
}

int glint_quantize(glint_device * dev, const glint_buffer * x, const glint_quant * q, glint_codes * out) {
    if (!dev || !x || !q || !out) return fail(dev, "glint_quantize: NULL argument");
    NO_F32(dev, "glint_quantize", x);
    if (x->cols != q->cols) return fail(dev, "glint_quantize: quantizer width mismatch");
    if (out->rows != x->rows || out->cols != x->cols || out->bits != q->bits) return fail(dev, "glint_quantize: out shape or width mismatch");
    GUARD(dev, { op_quantize(dev, x->p, q, out->a, out->step, x->rows); return 0; })
}

static int gemm_check(glint_device * dev, const glint_codes * a, const glint_weight * w, const char * who) {
    if (!dev || !a || !w) return fail(dev, std::string(who) + ": NULL argument");
    if (a->cols != w->cols) return fail(dev, std::string(who) + ": activation width does not match the weight");
    if (a->bits != w->bits && !(w->bits == 4 && a->bits == 8))
        return fail(dev, std::string(who) + ": this backend multiplies weights x activations of 8x8, 4x8, 4x4, E4M3 x E4M3 and NVFP4 x NVFP4 only");
    return 0;
}
int glint_gemm(glint_device * dev, const glint_codes * a, const glint_weight * w, glint_buffer * out) {
    if (gemm_check(dev, a, w, "glint_gemm")) return -1;
    NO_F32(dev, "glint_gemm", out);
    if (!out || out->rows != a->rows || out->cols != w->rows) return fail(dev, "glint_gemm: out must be [a.rows, w.rows]");
    GUARD(dev, {
        prof PF(dev, "gemm");
        op_gemm<OUT_F16>(dev, a->a, a->bits, a->step, a->rows, w, out->p, w->rows);
        return 0;
    })
}
int glint_gemm_i32(glint_device * dev, const glint_codes * a, const glint_weight * w, int32_t * out) {
    if (gemm_check(dev, a, w, "glint_gemm_i32")) return -1;
    if (a->bits == E4M3 || a->bits == NVFP4) return fail(dev, "glint_gemm_i32: float codes have no integer sums");
    if (!out) return fail(dev, "glint_gemm_i32: NULL out");
    GUARD(dev, {
        const size_t n = a->rows * w->rows;
        if (!n) return 0;
        int32_t * y = dev->take<int32_t>(n);
        try {
            op_gemm<OUT_I32>(dev, a->a, a->bits, a->step, a->rows, w, y, w->rows);
            std::vector<int32_t> hy(n);
            ck(cudaMemcpy(hy.data(), y, n * 4, cudaMemcpyDeviceToHost), "glint_gemm_i32");
            memcpy(out, hy.data(), n * 4);
        } catch (...) { dev->give(y); throw; }
        dev->give(y);
        return 0;
    })
}

// The float32 product (bias: its float32 copy, or none).
static void linear_wide(glint_device * dev, const glint_buffer * x, const glint_tensor * w, const glint_tensor * bias, glint_buffer * out) {
    char pname[64] = "linear_f32";
    if (dev->profile) snprintf(pname, sizeof(pname), "linear_f32_%llux%llu", (unsigned long long) w->rows, (unsigned long long) w->cols);
    prof PF(dev, pname);
    if (!x->rows) return;
    const dim3 grid(blocks_for(w->rows, glv::LIN_TILE), blocks_for(x->rows, glv::LIN_TILE));
    glv::linear32_kernel<<<grid, 256>>>(x->f, w->h, bias ? bias->f : nullptr, nullptr, out->f, (int) x->rows, (int) x->cols, (int) w->rows);
    launched("linear");
}

int glint_linear(glint_device * dev, const glint_buffer * x, const glint_tensor * w, glint_buffer * out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    if (w->cols != x->cols || !w->h) return fail(dev, "glint_linear: weight width mismatch");
    if (out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear: out must be [x.rows, w.rows]");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_linear: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, { linear_wide(dev, x, w, nullptr, out); return 0; })
    GUARD(dev, { op_linear(dev, x->p, w->h, out->p, x->rows, x->cols, w->rows); return 0; })
}

int glint_swiglu(glint_device * dev, const glint_buffer * ab, glint_buffer * out) {
    if (!dev || !ab || !out) return fail(dev, "glint_swiglu: NULL argument");
    if (ab->cols != 2 * out->cols || ab->rows != out->rows) return fail(dev, "glint_swiglu: out must be [T, ab.cols / 2]");
    const int kind = kind_of({ ab, out });
    if (kind < 0) return fail(dev, "glint_swiglu: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, {
        prof PF(dev, "swiglu_f32");
        if (!ab->rows) return 0;
        glv::swiglu32_kernel<<<blocks_for(out->rows * out->cols, 256), 256>>>(ab->f, out->f, (int64_t) out->rows, (int) out->cols);
        launched("swiglu");
        return 0;
    })
    GUARD(dev, { op_swiglu(dev, ab->p, out->p, ab->rows, out->cols); return 0; })
}

int glint_conv_gate(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, glint_buffer * out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    const int kind = kind_of({ bcx, out });
    if (kind < 0) return fail(dev, "glint_conv_gate: float32 and float16 buffers in one call");
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows || kernel->cols < 1 || !kernel->f) return fail(dev, "glint_conv_gate: shape mismatch");
    if (kind) GUARD(dev, {
        prof PF(dev, "conv_gate_f32");
        const uint64_t n = bcx->rows * kernel->rows;
        if (!n) return 0;
        glv::conv_gate32_kernel<<<blocks_for(n, 256), 256>>>(bcx->f, kernel->f, out->f, (int64_t) bcx->rows, (int) kernel->rows, (int) kernel->cols);
        launched("conv_gate");
        return 0;
    })
    GUARD(dev, { op_conv_gate(dev, bcx->p, kernel->f, out->p, bcx->rows, kernel->rows, kernel->cols); return 0; })
}

int glint_conv_gate_branch(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, const glint_run_context * ctx, glint_buffer * out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate_branch: NULL argument");
    NO_F32(dev, "glint_conv_gate_branch", bcx, out);
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows || kernel->cols < 1 || !kernel->f)
        return fail(dev, "glint_conv_gate_branch: shape mismatch");
    if (out->p == bcx->p) return fail(dev, "glint_conv_gate_branch: out must not alias bcx");
    GUARD(dev, { op_conv_gate_branch(dev, bcx->p, kernel->f, chain_of(dev, ctx, bcx->rows), out->p, bcx->rows, kernel->rows, kernel->cols); return 0; })
}

static int attn_shape_check(glint_device * dev, const glint_attn_shape * s, uint64_t cols, const char * who) {
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads;
    if (!D || !H || !Hk || H % Hk || cols != (H + 2 * Hk) * D) return fail(dev, std::string(who) + ": qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    return 0;
}
int glint_attention_prepare(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm, float eps,
                            double rope_theta, uint32_t rope_angles, uint64_t pos0) {
    if (!dev || !qkv || !s || !q_norm || !k_norm) return fail(dev, "glint_attention_prepare: NULL argument");
    if (attn_shape_check(dev, s, qkv->cols, "glint_attention_prepare")) return -1;
    const uint64_t D = s->head_dim;
    if (D % 2) return fail(dev, "glint_attention_prepare: head_dim must be even");
    if (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f) return fail(dev, "glint_attention_prepare: norm width mismatch");
    if (rope_angles > D / 2) return fail(dev, "glint_attention_prepare: rope_angles exceeds head_dim / 2");
    if (qkv->f) GUARD(dev, {
        prof PF(dev, "attn_prepare_f32");
        if (!qkv->rows) return 0;
        glv::attn_prepare32_kernel<<<blocks_for(qkv->rows * (s->heads + s->kv_heads), 256), 256>>>(qkv->f, q_norm->f, k_norm->f, rope_inv(dev, rope_theta, rope_angles, s->head_dim),
                                                                                                  (float) pos0, eps, (int64_t) qkv->rows, (int) qkv->cols, (int) s->heads,
                                                                                                  (int) s->kv_heads, (int) D);
        launched("attention_prepare");
        return 0;
    })
    GUARD(dev, { op_attn_prepare(dev, qkv->p, qkv->rows, qkv->cols, s, q_norm->f, k_norm->f, eps, rope_theta, rope_angles, pos0); return 0; })
}

int glint_attention(glint_device * dev, const glint_buffer * qkv, const glint_buffer * gate, const glint_attn_shape * s, const glint_mask * mask, uint64_t q0, uint64_t nq,
                    glint_buffer * out) {
    if (!dev || !qkv || !s || !mask || !out) return fail(dev, "glint_attention: NULL argument");
    if (attn_shape_check(dev, s, qkv->cols, "glint_attention")) return -1;
    const uint64_t T = qkv->rows;
    if (out->rows != T || out->cols != (uint64_t) s->heads * s->head_dim) return fail(dev, "glint_attention: out must be [T, heads * head_dim]");
    if (gate && (gate->rows != T || gate->cols != s->heads)) return fail(dev, "glint_attention: gate must be [T, heads]");
    if (q0 + nq > T) return fail(dev, "glint_attention: query rows out of range");
    if (mask->kind == GLINT_MASK_SET) { if (!mask->group) return fail(dev, "glint_attention: set mask needs group ids"); }
    else if (mask->kind == GLINT_MASK_WINDOW) { if (!mask->window) return fail(dev, "glint_attention: window must be at least 1"); }
    else if (mask->kind == GLINT_MASK_BRANCH) { if (!mask->group && mask->state_len < T) return fail(dev, "glint_attention: branch mask needs group ids for the rows after the state"); }
    else if (mask->kind != GLINT_MASK_NEAR) return fail(dev, "glint_attention: unknown mask kind");
    const int kind = kind_of({ qkv, gate, out });
    if (kind < 0) return fail(dev, "glint_attention: float32 and float16 buffers in one call");
    if (kind) {
        if ((mask->kind != GLINT_MASK_SET && mask->kind != GLINT_MASK_WINDOW) || gate)
            return fail(dev, "glint_attention: float32 buffers are taken under the set and window masks without a gate only");
        if (mask->kind == GLINT_MASK_WINDOW) {
            if (s->head_dim > (uint32_t) glv::WIN_MAX_D) return fail(dev, "glint_attention: a head wider than 256 is not taken in float32 buffers under the window mask");
            GUARD(dev, {
                prof PF(dev, "attention_window_f32");
                if (!nq) return 0;
                glv::attn_window32_kernel<<<blocks_for(nq * s->heads, 256), 256>>>(qkv->f, out->f, (int64_t) q0, (int64_t) nq, (int) qkv->cols, (int) s->heads, (int) s->kv_heads,
                                                                                   (int) s->head_dim, mask->window);
                launched("attention");
                return 0;
            })
        }
        GUARD(dev, {
            prof PF(dev, "attention_f32");
            if (!nq) return 0;
            // a head at a time: scores of a range of queries against every key, their softmax, the sum of the values
            const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads;
            const uint64_t step = std::max<uint64_t>(1, std::min<uint64_t>(nq, ((uint64_t) 256 << 20) / (4 * T)));
            scratch sm{ dev, {} };
            int *   gd = sm.get<int>(T);
            float * sc = sm.get<float>(step * T);
            const std::vector<int32_t> hg(mask->group, mask->group + T);
            ck(cudaMemcpy(gd, hg.data(), T * 4, cudaMemcpyHostToDevice), "upload of group ids");
            const int64_t cols = (int64_t) qkv->cols;
            const int     sl = (int) std::min<uint64_t>(mask->state_len, T);
            const float   scale = 1.0f / std::sqrt((float) D);
            for (uint64_t a0 = q0; a0 < q0 + nq; a0 += step) {
                const int n = (int) std::min<uint64_t>(step, q0 + nq - a0);
                for (uint64_t h = 0; h < H; ++h) {
                    const uint64_t kvh = h / (H / Hk);
                    glv::gemm32_kernel<<<dim3(blocks_for(T, 64), blocks_for(n, 64)), 256>>>(qkv->f + a0 * cols + h * D, cols, qkv->f + (H + kvh) * D, cols, 1, sc, (int64_t) T, n,
                                                                                         (int) T, (int) D);
                    glv::softmax32_kernel<<<(unsigned) n, 256>>>(sc, gd, (int) T, (int) a0, sl, scale);
                    glv::gemm32_kernel<<<dim3(blocks_for(D, 64), blocks_for(n, 64)), 256>>>(sc, (int64_t) T, qkv->f + (H + Hk + kvh) * D, cols, 0,
                                                                                         out->f + a0 * out->cols + h * D, (int64_t) out->cols, n, (int) D, (int) T);
                }
            }
            launched("attention");
            return 0;
        })
    }
    // a branch mask with no rows after the state is plain causal attention
    const glint_mask causal{ GLINT_MASK_WINDOW, 0xffffffffu, 0, nullptr };
    if (mask->kind == GLINT_MASK_BRANCH && mask->state_len >= T) mask = &causal;
    GUARD(dev, { op_attention(dev, qkv->p, T, qkv->cols, gate ? gate->p : nullptr, s, mask, q0, nq, out->p); return 0; })
}

int glint_head(glint_device * dev, const glint_buffer * x, const glint_tensor * table, const int32_t * token_ids, uint64_t n_tokens, float * out) {
    if (!dev || !x || !table || !token_ids || !out) return fail(dev, "glint_head: NULL argument");
    NO_F32(dev, "glint_head", x);
    if (x->cols != table->cols) return fail(dev, "glint_head: width mismatch");
    for (uint64_t j = 0; j < n_tokens; ++j)
        if (token_ids[j] < 0 || (uint64_t) token_ids[j] >= table->rows) return fail(dev, "glint_head: token id out of range");
    GUARD(dev, {
        prof_report(dev, x->rows);
        op_head(dev, x->p, x->rows, x->cols, table, token_ids, n_tokens, out);
        return 0;
    })
}

// ---- feature level 2: stages ----
int glint_get_features(glint_device * dev, glint_features * f) {
    if (!dev || !f) return fail(dev, "glint_get_features: NULL argument");
    if (f->struct_size < 2 * sizeof(uint32_t)) return fail(dev, "glint_get_features: struct_size too small");
    glint_features mine{};
    mine.struct_size = std::min<uint32_t>(f->struct_size, sizeof(glint_features));
    mine.feature_level = GLINT_ABI_FEATURE_LEVEL_ENCODER;
    mine.ops = GLINT_OP_ADD | GLINT_OP_LINEAR_BIAS | GLINT_OP_ATTENTION_ROPE | GLINT_OP_GATE | GLINT_OP_GDN | GLINT_OP_POINTER_HEAD | GLINT_OP_MASK_BRANCH | GLINT_OP_GDN_BRANCH |
               GLINT_OP_SCATTER | GLINT_OP_LAYERNORM | GLINT_OP_GELU | GLINT_OP_MERGE_ROWS | GLINT_OP_CONV2D_GATE | GLINT_OP_ATTENTION_AXIAL |
               GLINT_OP_CONV_BRANCH | GLINT_OP_ATTENTION_TABLE |
               GLINT_OP_ACTIVATE | GLINT_OP_MASK_NEAR | GLINT_OP_ROPE_NO_NORM |
               GLINT_OP_CONV2D_DEPTHWISE | GLINT_OP_SILU |
               GLINT_OP_GELU_TANH | GLINT_OP_ATTENTION_AXES;
    mine.block_kinds = (1ull << GLINT_BLOCK_CONV) | (1ull << GLINT_BLOCK_ATTENTION) | (1ull << GLINT_BLOCK_FFN) | (1ull << GLINT_BLOCK_GDN) | (1ull << GLINT_BLOCK_GATED_ATTENTION) |
                       (1ull << GLINT_BLOCK_CONV_BRANCH) |
                       (1ull << GLINT_BLOCK_PLAIN_ATTENTION) | (1ull << GLINT_BLOCK_ENCODER_ATTENTION) | (1ull << GLINT_BLOCK_ENCODER_FFN);
    // no whole forward with features: requests with media are driven at the block level
    mine.flags = GLINT_FEATURE_PRENORM | GLINT_FEATURE_BRANCH | GLINT_FEATURE_GRAPH_POINTER | GLINT_FEATURE_BUFFER_F32 | GLINT_FEATURE_FULL_ATTENTION | GLINT_FEATURE_UNGATED | GLINT_FEATURE_GRAPH_POINTER_LAYERNORM | GLINT_FEATURE_GRAPH_TAPS | GLINT_FEATURE_GRAPH_SCORER | GLINT_FEATURE_CAUSAL_F32;
    mine.flags |= GLINT_FEATURE_FLOAT_CODES;
    memcpy(f, &mine, mine.struct_size);
    return 0;
}

int glint_add(glint_device * dev, const glint_buffer * a, const glint_buffer * b, glint_buffer * out) {
    if (!dev || !a || !b || !out) return fail(dev, "glint_add: NULL argument");
    if (a->rows != b->rows || a->cols != b->cols || out->rows != a->rows || out->cols != a->cols) return fail(dev, "glint_add: shape mismatch");
    const int kind = kind_of({ a, b, out });
    if (kind < 0) return fail(dev, "glint_add: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, {
        prof PF(dev, "add_f32");
        const int64_t n = (int64_t) (a->rows * a->cols);
        if (!n) return 0;
        glv::add32_kernel<<<blocks_for(n, 256), 256>>>(a->f, b->f, out->f, n);
        launched("add");
        return 0;
    })
    GUARD(dev, { op_add(dev, a->p, b->p, out->p, a->rows * a->cols); return 0; })
}

int glint_linear_bias(glint_device * dev, const glint_buffer * x, const glint_tensor * w, const glint_tensor * bias, glint_buffer * out) {
    if (!dev || !x || !w || !bias || !out) return fail(dev, "glint_linear_bias: NULL argument");
    if (w->cols != x->cols || !w->h) return fail(dev, "glint_linear_bias: weight width mismatch");
    if (bias->rows * bias->cols != w->rows || !bias->f) return fail(dev, "glint_linear_bias: bias must be [1, w.rows]");
    if (out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear_bias: out must be [x.rows, w.rows]");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_linear_bias: float32 and float16 buffers in one call");
    if (kind) GUARD(dev, { linear_wide(dev, x, w, bias, out); return 0; })
    GUARD(dev, {
        op_linear(dev, x->p, w->h, out->p, x->rows, x->cols, w->rows);
        if (x->rows) {
            bias_kernel<<<blocks_for(x->rows * w->rows, 256), 256>>>(out->p, bias->f, (int64_t) (x->rows * w->rows), (int) w->rows);
            launched("linear_bias");
        }
        return 0;
    })
}

int glint_attention_prepare_rope(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm, float eps,
                                 double rope_theta, uint32_t rope_dim, const int32_t * positions) {
    if (!dev || !qkv || !s || !q_norm != !k_norm) return fail(dev, "glint_attention_prepare_rope: NULL argument");
    NO_F32(dev, "glint_attention_prepare_rope", qkv);
    if (attn_shape_check(dev, s, qkv->cols, "glint_attention_prepare_rope")) return -1;
    const uint64_t D = s->head_dim, T = qkv->rows;
    if (q_norm && (q_norm->rows * q_norm->cols != D || k_norm->rows * k_norm->cols != D || !q_norm->f || !k_norm->f)) return fail(dev, "glint_attention_prepare_rope: norm width mismatch");
    if (rope_dim % 2 || rope_dim > D) return fail(dev, "glint_attention_prepare_rope: rope_dim must be even and at most head_dim");
    GUARD(dev, {
        if (!T || (!q_norm && !rope_dim)) return 0;
        int * pos = nullptr;
        if (positions) {
            const std::vector<int32_t> hp(positions, positions + T);
            pos = dev->take<int>(T);
            const cudaError_t e = cudaMemcpy(pos, hp.data(), T * 4, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { dev->give(pos); ck(e, "upload of positions"); }
        }
        try { op_attn_prepare_rope(dev, qkv->p, T, qkv->cols, s, q_norm ? q_norm->f : nullptr, k_norm ? k_norm->f : nullptr, eps, rope_theta, rope_dim, pos, 0); } catch (...) { dev->give(pos); throw; }
        dev->give(pos);
        return 0;
    })
}

int glint_attention_prepare_table(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_rope_table * rope, const int32_t * positions) {
    if (!dev || !qkv || !s || !rope || !rope->inv_freq) return fail(dev, "glint_attention_prepare_table: NULL argument");
    NO_F32(dev, "glint_attention_prepare_table", qkv);
    if (attn_shape_check(dev, s, qkv->cols, "glint_attention_prepare_table")) return -1;
    const uint64_t D = s->head_dim, T = qkv->rows;
    if (D % 2 || rope->pairs != D / 2) return fail(dev, "glint_attention_prepare_table: the table must hold head_dim / 2 frequencies");
    if (positions)
        for (uint64_t t = 0; t < T; ++t)
            if (positions[t] < 0) return fail(dev, "glint_attention_prepare_table: a position is negative");
    GUARD(dev, {
        if (!T) return 0;
        int * pos = nullptr;
        if (positions) {
            pos = dev->take<int>(T);
            const cudaError_t e = cudaMemcpy(pos, positions, T * 4, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { dev->give(pos); ck(e, "upload of positions"); }
        }
        try { op_attn_prepare_table(dev, qkv->p, T, qkv->cols, s, rope, pos, 0); } catch (...) { dev->give(pos); throw; }
        dev->give(pos);
        return 0;
    })
}

int glint_gate(glint_device * dev, const glint_buffer * x, const glint_buffer * gate, glint_buffer * out) {
    if (!dev || !x || !gate || !out) return fail(dev, "glint_gate: NULL argument");
    NO_F32(dev, "glint_gate", x, gate, out);
    if (gate->rows != x->rows || gate->cols != x->cols || out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_gate: shape mismatch");
    GUARD(dev, { op_gate(dev, x->p, gate->p, out->p, x->rows * x->cols); return 0; })
}

static const char * gdn_shape_bad(const glint_gdn_shape * s) {
    if (!s->key_heads || !s->value_heads || s->value_heads % s->key_heads || !s->key_dim || !s->value_dim) return "value_heads must be a multiple of key_heads";
    if (!gdn_supported(s->key_dim, s->value_dim)) return "this backend runs a key_dim of 16, 32, 64 or 128 and a value_dim of at most 256";
    return nullptr;
}
int glint_gdn(glint_device * dev, const glint_buffer * qkv, const glint_buffer * z, const glint_buffer * ab, const glint_gdn_shape * s, const glint_tensor * kernel,
              const glint_tensor * a_log, const glint_tensor * dt_bias, const glint_tensor * norm, float eps, const glint_run_context * ctx, glint_buffer * out) {
    if (!dev || !qkv || !z || !ab || !s || !kernel || !a_log || !dt_bias || !norm || !out) return fail(dev, "glint_gdn: NULL argument");
    NO_F32(dev, "glint_gdn", qkv, z, ab, out);
    if (const char * bad = gdn_shape_bad(s)) return fail(dev, std::string("glint_gdn: ") + bad);
    const uint64_t Hk = s->key_heads, Hv = s->value_heads, Dk = s->key_dim, Dv = s->value_dim, T = qkv->rows, C = 2 * Hk * Dk + Hv * Dv;
    if (qkv->cols != C || kernel->rows != C || kernel->cols < 1 || !kernel->f) return fail(dev, "glint_gdn: qkv and kernel must have 2 Hk Dk + Hv Dv channels");
    if (z->rows != T || z->cols != Hv * Dv || ab->rows != T || ab->cols != 2 * Hv) return fail(dev, "glint_gdn: z must be [T, Hv Dv] and ab [T, 2 Hv]");
    if (a_log->rows * a_log->cols != Hv || dt_bias->rows * dt_bias->cols != Hv || norm->rows * norm->cols != Dv || !a_log->f || !dt_bias->f || !norm->f)
        return fail(dev, "glint_gdn: a_log and dt_bias must hold Hv values, norm Dv");
    if (out->rows != T || out->cols != Hv * Dv) return fail(dev, "glint_gdn: out must be [T, Hv Dv]");
    if (out->p == qkv->p || out->p == z->p || out->p == ab->p) return fail(dev, "glint_gdn: out must not alias an input");
    if (ctx && ctx->state_len < T && !ctx->group) return fail(dev, "glint_gdn: a branched sequence needs group ids for the rows after the state");
    GUARD(dev, {
        const chain_info chain = chain_of(dev, ctx, T);
        op_gdn(dev, qkv->p, z->p, ab->p, s, kernel, a_log->f, dt_bias->f, norm->f, eps, chain, out->p, T);
        return 0;
    })
}

static int pointer_check(glint_device * dev, const glint_pointer * head, uint64_t d, const char * who) {
    if (!head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, std::string(who) + ": NULL tensor in the head");
    const uint64_t p = head->wq->rows;
    if (head->wq->cols != d || head->wk->cols != d || head->wk->rows != p || head->bq->rows * head->bq->cols != p || head->bk->rows * head->bk->cols != p)
        return fail(dev, std::string(who) + ": wq and wk must be [p, width], bq and bk [1, p]");
    if (!head->bq->f || !head->bk->f || (!head->wq->f && !head->wq->h) || (!head->wk->f && !head->wk->h)) return fail(dev, std::string(who) + ": a tensor of the head is not on the device");
    return 0;
}
int glint_pointer_head(glint_device * dev, const glint_buffer * x, const glint_pointer * head, const uint32_t * counts, uint64_t n_questions, float * out) {
    if (!dev || !x || !head || !counts || !out) return fail(dev, "glint_pointer_head: NULL argument");
    NO_F32(dev, "glint_pointer_head", x);
    if (pointer_check(dev, head, x->cols, "glint_pointer_head")) return -1;
    uint64_t n = 0;
    for (uint64_t i = 0; i < n_questions; ++i) {
        if (counts[i] < 1) return fail(dev, "glint_pointer_head: a question has at least its decide row");
        n += counts[i];
    }
    if (n != x->rows) return fail(dev, "glint_pointer_head: x must hold sum(counts) rows");
    GUARD(dev, {
        prof_report(dev, x->rows);
        op_pointer_head(dev, x->p, n, x->cols, head, counts, n_questions, out);
        return 0;
    })
}

// ---- level 2: blocks ----
#include "../glint_encoder.h"

struct glint_block {
    uint32_t kind;
    glenc::Block enc;  // the encoder section's kinds
    uint64_t width;  // of the hidden state
    glint_conv_block conv; glint_attention_block attn; glint_ffn_block ffn; glint_gdn_block gdn; glint_gated_attention_block gattn;
    glint_plain_attention_block pattn; std::vector<float> inv_freq;  // what pattn.rope points at
};
struct glint_graph {
    std::vector<const glint_block *> blocks;
    const glint_tensor * embed, * final_norm;
    float eps;
    bool pointer = false;
    glint_pointer head{};
    const glint_tensor * ln_weight = nullptr, * ln_bias = nullptr;  // a layer norm in front of the pointer head, when the model has one
    float ln_eps = 0;
    bool scorer = false;
    glenc::Scorer score;
};
// an output norm is optional (a pre-norm block has none); when there is one it must fit
static bool norm_out_ok(const glint_tensor * n, uint64_t d) { return !n || (n->f && n->rows * n->cols == d); }

static bool pair_ok(const glint_quant * q, const glint_weight * w) { return q->cols == w->cols && (q->bits == w->bits || (w->bits == 4 && q->bits == 8)); }

int glint_block_create(glint_device * dev, uint32_t kind, const void * desc, glint_block ** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    *out = nullptr;
    GUARD(dev, {
        if (glenc::is_block(kind)) {
            std::unique_ptr<glint_block> e(new glint_block{});
            e->kind = kind;
            glenc::block_init(dev, kind, desc, &e->enc);
            e->width = kind == GLINT_BLOCK_ENCODER_ATTENTION ? e->enc.attn.q_in->cols : e->enc.ffn.q_in->cols;
            *out = e.release();
            return 0;
        }
        auto b = std::make_unique<glint_block>();
        b->kind = kind;
        const char * bad = nullptr;
        if (kind == GLINT_BLOCK_CONV || kind == GLINT_BLOCK_CONV_BRANCH) {
            const auto & c = b->conv = *(const glint_conv_block *) desc;
            if (!(c.norm_in && c.q_in && c.w_in && c.kernel && c.q_out && c.w_out)) bad = "a NULL handle in the description";
            else if (!c.norm_in->f || !c.kernel->f) bad = "a norm weight or kernel too large for this backend";
            else if (!pair_ok(c.q_in, c.w_in) || !pair_ok(c.q_out, c.w_out)) bad = "a quantizer does not match its weight (width or bits)";
            else if (c.norm_in->rows * c.norm_in->cols != c.q_in->cols || c.w_in->rows != 3 * c.kernel->rows || c.q_out->cols != c.kernel->rows ||
                     c.w_out->rows != c.q_in->cols || !norm_out_ok(c.norm_out, c.w_out->rows))
                bad = "conv block shapes do not chain";
            b->width = c.q_in ? c.q_in->cols : 0;
        } else if (kind == GLINT_BLOCK_ATTENTION) {
            const auto & c = b->attn = *(const glint_attention_block *) desc;
            const uint64_t D = c.shape.head_dim, H = c.shape.heads, Hk = c.shape.kv_heads;
            if (!(c.norm_in && c.q_in && c.w_qkv && c.gate && c.q_norm && c.k_norm && c.q_out && c.w_o)) bad = "a NULL handle in the description";
            else if (c.mask_kind != GLINT_MASK_SET && c.mask_kind != GLINT_MASK_WINDOW) bad = "unknown mask kind";
            else if (c.mask_kind == GLINT_MASK_WINDOW && !c.window) bad = "window must be at least 1";
            else if (!c.norm_in->f || !c.q_norm->f || !c.k_norm->f || !c.gate->h) bad = "a float tensor of the block is not on the device";
            else if (!pair_ok(c.q_in, c.w_qkv) || !pair_ok(c.q_out, c.w_o)) bad = "a quantizer does not match its weight (width or bits)";
            else if (!D || D % 2 || !H || !Hk || H % Hk || c.w_qkv->rows != (H + 2 * Hk) * D || c.q_out->cols != H * D || c.gate->rows != H || c.gate->cols != c.q_in->cols ||
                     c.q_norm->rows * c.q_norm->cols != D || c.k_norm->rows * c.k_norm->cols != D || c.rope_angles > D / 2 || c.w_o->rows != c.q_in->cols ||
                     c.norm_in->rows * c.norm_in->cols != c.q_in->cols || !norm_out_ok(c.norm_out, c.w_o->rows))
                bad = "attention block shapes do not chain";
            b->width = c.q_in ? c.q_in->cols : 0;
        } else if (kind == GLINT_BLOCK_FFN) {
            const auto & c = b->ffn = *(const glint_ffn_block *) desc;
            if (!(c.norm_in && c.q_in && c.w_ab && c.q_mid && c.w_out)) bad = "a NULL handle in the description";
            else if (!c.norm_in->f) bad = "a norm weight too large for this backend";
            else if (!pair_ok(c.q_in, c.w_ab) || !pair_ok(c.q_mid, c.w_out)) bad = "a quantizer does not match its weight (width or bits)";
            else if (c.w_ab->rows != 2 * c.q_mid->cols || c.w_out->rows != c.q_in->cols || c.norm_in->rows * c.norm_in->cols != c.q_in->cols ||
                     !norm_out_ok(c.norm_out, c.w_out->rows))
                bad = "feed-forward block shapes do not chain";
            b->width = c.q_in ? c.q_in->cols : 0;
        } else if (kind == GLINT_BLOCK_GDN) {
            const auto & c = b->gdn = *(const glint_gdn_block *) desc;
            const uint64_t Hk = c.shape.key_heads, Hv = c.shape.value_heads, Dk = c.shape.key_dim, Dv = c.shape.value_dim, C = 2 * Hk * Dk + Hv * Dv;
            if (!(c.norm_in && c.q_in && c.w_qkv && c.w_z && c.ab && c.kernel && c.a_log && c.dt_bias && c.norm && c.q_out && c.w_out)) bad = "a NULL handle in the description";
            else if (gdn_shape_bad(&c.shape)) bad = gdn_shape_bad(&c.shape);
            else if (!c.norm_in->f || !c.ab->h || !c.kernel->f || !c.a_log->f || !c.dt_bias->f || !c.norm->f) bad = "a float tensor of the block is not on the device";
            else if (!pair_ok(c.q_in, c.w_qkv) || !pair_ok(c.q_in, c.w_z) || !pair_ok(c.q_out, c.w_out)) bad = "a quantizer does not match its weight (width or bits)";
            else if (c.w_qkv->rows != C || c.w_z->rows != Hv * Dv || c.ab->rows != 2 * Hv || c.ab->cols != c.q_in->cols || c.kernel->rows != C || c.kernel->cols < 1 ||
                     c.a_log->rows * c.a_log->cols != Hv || c.dt_bias->rows * c.dt_bias->cols != Hv || c.norm->rows * c.norm->cols != Dv || c.q_out->cols != Hv * Dv ||
                     c.w_out->rows != c.q_in->cols || c.norm_in->rows * c.norm_in->cols != c.q_in->cols || !norm_out_ok(c.norm_out, c.w_out->rows))
                bad = "gated-delta-net block shapes do not chain";
            b->width = c.q_in ? c.q_in->cols : 0;
        } else if (kind == GLINT_BLOCK_GATED_ATTENTION) {
            const auto & c = b->gattn = *(const glint_gated_attention_block *) desc;
            const uint64_t D = c.shape.head_dim, H = c.shape.heads, Hk = c.shape.kv_heads;
            if (!(c.norm_in && c.q_in && c.w_qkv && c.q_norm && c.k_norm && c.q_out && c.w_o)) bad = "a NULL handle in the description";
            else if (c.mask_kind != GLINT_MASK_SET && c.mask_kind != GLINT_MASK_BRANCH && c.mask_kind != GLINT_MASK_WINDOW) bad = "a gated attention block takes the set, branch or window mask";
            else if (c.mask_kind == GLINT_MASK_WINDOW && !c.window) bad = "window must be at least 1";
            else if (!c.norm_in->f || !c.q_norm->f || !c.k_norm->f) bad = "a float tensor of the block is not on the device";
            else if (!pair_ok(c.q_in, c.w_qkv) || (c.w_gate && !pair_ok(c.q_in, c.w_gate)) || !pair_ok(c.q_out, c.w_o)) bad = "a quantizer does not match its weight (width or bits)";
            else if (!D || !H || !Hk || H % Hk || c.w_qkv->rows != (H + 2 * Hk) * D || (c.w_gate && c.w_gate->rows != H * D) || c.q_out->cols != H * D || c.q_norm->rows * c.q_norm->cols != D ||
                     c.k_norm->rows * c.k_norm->cols != D || c.rope_dim % 2 || c.rope_dim > D || c.w_o->rows != c.q_in->cols || c.norm_in->rows * c.norm_in->cols != c.q_in->cols ||
                     !norm_out_ok(c.norm_out, c.w_o->rows))
                bad = "gated attention block shapes do not chain";
            b->width = c.q_in ? c.q_in->cols : 0;
        } else if (kind == GLINT_BLOCK_PLAIN_ATTENTION) {
            auto & c = b->pattn = *(const glint_plain_attention_block *) desc;
            const uint64_t D = c.shape.head_dim, H = c.shape.heads, Hk = c.shape.kv_heads;
            if (!(c.norm_in && c.q_in && c.w_qkv && c.q_out && c.w_o && c.rope.inv_freq)) bad = "a NULL handle in the description";
            else if (c.mask_kind != GLINT_MASK_SET || D % 2 || c.rope.pairs != D / 2) bad = "a plain attention block takes GLINT_MASK_SET and head_dim / 2 rotary frequencies";
            else if (!c.norm_in->f) bad = "a float tensor of the block is not on the device";
            else if (!pair_ok(c.q_in, c.w_qkv) || !pair_ok(c.q_out, c.w_o)) bad = "a quantizer does not match its weight (width or bits)";
            else if (!D || !H || !Hk || H % Hk || c.w_qkv->rows != (H + 2 * Hk) * D || c.q_out->cols != H * D || c.w_o->rows != c.q_in->cols ||
                     c.norm_in->rows * c.norm_in->cols != c.q_in->cols || !norm_out_ok(c.norm_out, c.w_o->rows))
                bad = "plain attention block shapes do not chain";
            else {
                b->inv_freq.assign(c.rope.inv_freq, c.rope.inv_freq + c.rope.pairs);
                c.rope.inv_freq = b->inv_freq.data();
            }
            b->width = c.q_in ? c.q_in->cols : 0;
        } else bad = "unknown block kind";
        if (bad) return fail(dev, std::string("glint_block_create: ") + bad);
        *out = b.release();
        return 0;
    })
}
void glint_block_free(glint_device * dev, glint_block * b) {
    if (b) glenc::block_free(dev, &b->enc);
    delete b;
}

}  // extern "C"

namespace {
// request memory of one block call, handed back when the call returns (the stream keeps order)
// rows of codes are padded to whole stages: clear them when the quantizer will not fill them
void pad_codes(uint8_t * codes, const glint_quant * q, uint64_t rows) {
    const uint64_t kb = row_bytes(q->cols, q->bits);
    if (kb != (q->bits != 4 ? q->cols : q->cols / 2)) ck(cudaMemset(codes, 0, rows * kb), "codes padding");
}
// quantize rows of x and multiply by w, fp16 result to out [rows][w.rows]
void quant_gemm(glint_device * dev, scratch & s, const __half * x, uint64_t rows, const glint_quant * q, const glint_weight * w, __half * out, uint8_t * codes = nullptr,
                float * step = nullptr) {
    if (!codes) {
        codes = s.get<uint8_t>(rows * row_bytes(q->cols, q->bits));
        step = s.get<float>(rows);
        pad_codes(codes, q, rows);
    }
    op_quantize(dev, x, q, codes, step, rows);
    prof PF(dev, "gemm");
    op_gemm<OUT_F16>(dev, codes, q->bits, step, rows, w, out, w->rows);
}

// One chain with one group id for every row: the only context a block with full attention takes.
bool one_chain(const glint_run_context * ctx, uint64_t T) {
    if (ctx->state_len != T || !ctx->group) return false;
    for (uint64_t t = 1; t < T; ++t)
        if (ctx->group[t] != ctx->group[0]) return false;
    return true;
}

void block_run(glint_device * dev, const glint_block * block, const glint_run_context * ctx, __half * h, uint64_t T, uint64_t d) {
    scratch s{ dev, {} };
    __half * n = s.get<__half>(T * d);
    // the block's end: h + rmsnorm(F, norm_out), or h + F for a pre-norm block
    auto residual = [&](const glint_tensor * norm_out, float eps) {
        if (norm_out) op_rmsnorm(dev, n, norm_out->f, eps, h, h, T, d);
        else op_add(dev, h, n, h, T * d);
    };
    // one set of codes for the products that read the same input
    auto quantized = [&](const glint_quant * q, const glint_weight * w, uint8_t *& codes, float *& step) {
        codes = s.get<uint8_t>(T * row_bytes(q->cols, q->bits));
        step = s.get<float>(T);
        pad_codes(codes, q, T);
        op_quantize(dev, n, q, codes, step, T);
    };
    auto product = [&](const glint_quant * q, const uint8_t * codes, const float * step, const glint_weight * w, __half * out) {
        prof PF(dev, "gemm");
        op_gemm<OUT_F16>(dev, codes, q->bits, step, T, w, out, w->rows);
    };
    if (block->kind == GLINT_BLOCK_GDN) {
        const auto &     c = block->gdn;
        const uint64_t   Hv = c.shape.value_heads, vc = Hv * c.shape.value_dim;
        const chain_info chain = chain_of(dev, ctx, T);
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        uint8_t * codes; float * step;
        quantized(c.q_in, c.w_qkv, codes, step);
        __half * qkv = s.get<__half>(T * c.w_qkv->rows), * z = s.get<__half>(T * vc), * ab = s.get<__half>(T * 2 * Hv), * y = s.get<__half>(T * vc);
        product(c.q_in, codes, step, c.w_qkv, qkv);
        product(c.q_in, codes, step, c.w_z, z);
        op_linear(dev, n, c.ab->h, ab, T, d, 2 * Hv);
        op_gdn(dev, qkv, z, ab, &c.shape, c.kernel, c.a_log->f, c.dt_bias->f, c.norm->f, c.eps, chain, y, T);
        quant_gemm(dev, s, y, T, c.q_out, c.w_out, n);
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_GATED_ATTENTION) {
        const auto &   c = block->gattn;
        const uint64_t H = c.shape.heads, D = c.shape.head_dim, qc = c.w_qkv->rows;
        // positions and mask of the run context; the window mask reads the rows as one chain
        const glint_run_context one{ ctx->pos0, T, nullptr };
        const bool full = c.mask_kind == GLINT_MASK_SET;
        if (full) { // full attention: one complete sequence; anything else is refused, never read as this case
            bool one = ctx->group && ctx->state_len == T;
            for (uint64_t i = 1; one && i < T; ++i) one = ctx->group[i] == ctx->group[0];
            if (!one) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        }
        const chain_info chain = chain_of(dev, c.mask_kind == GLINT_MASK_BRANCH ? ctx : &one, T);
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        uint8_t * codes; float * step;
        quantized(c.q_in, c.w_qkv, codes, step);
        __half * qkv = s.get<__half>(T * qc), * gate = c.w_gate ? s.get<__half>(T * H * D) : nullptr, * y = s.get<__half>(T * H * D);
        product(c.q_in, codes, step, c.w_qkv, qkv);
        if (gate) product(c.q_in, codes, step, c.w_gate, gate);
        op_attn_prepare_rope(dev, qkv, T, qc, &c.shape, c.q_norm->f, c.k_norm->f, c.eps, c.rope_theta, c.rope_dim, chain.pos, chain.pos0);
        const glint_mask mask = full ? glint_mask{ GLINT_MASK_SET, 0, 0, ctx->group }
                                               : chain.branched ? glint_mask{ GLINT_MASK_BRANCH, 0, ctx->state_len, ctx->group }
                                               : glint_mask{ GLINT_MASK_WINDOW, c.mask_kind == GLINT_MASK_BRANCH ? 0xffffffffu : c.window, 0, nullptr };
        op_attention(dev, qkv, T, qc, nullptr, &c.shape, &mask, 0, T, y);
        if (gate) op_gate(dev, y, gate, y, T * H * D);
        quant_gemm(dev, s, y, T, c.q_out, c.w_o, n);
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        const auto &   c = block->pattn;
        const uint64_t H = c.shape.heads, D = c.shape.head_dim, qc = c.w_qkv->rows;
        if (!one_chain(ctx, T)) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        __half * qkv = s.get<__half>(T * qc), * y = s.get<__half>(T * H * D);
        quant_gemm(dev, s, n, T, c.q_in, c.w_qkv, qkv);
        op_attn_prepare_table(dev, qkv, T, qc, &c.shape, &c.rope, nullptr, ctx->pos0);
        const glint_mask mask{ GLINT_MASK_SET, 0, T, ctx->group };
        op_attention(dev, qkv, T, qc, nullptr, &c.shape, &mask, 0, T, y);
        quant_gemm(dev, s, y, T, c.q_out, c.w_o, n);
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_CONV || block->kind == GLINT_BLOCK_CONV_BRANCH) {
        const auto & c = block->conv;
        const uint64_t C = c.kernel->rows;
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        __half * bcx = s.get<__half>(T * 3 * C);
        quant_gemm(dev, s, n, T, c.q_in, c.w_in, bcx);
        __half * y = s.get<__half>(T * C);
        if (block->kind == GLINT_BLOCK_CONV_BRANCH) op_conv_gate_branch(dev, bcx, c.kernel->f, chain_of(dev, ctx, T), y, T, C, c.kernel->cols);
        else op_conv_gate(dev, bcx, c.kernel->f, y, T, C, c.kernel->cols);
        quant_gemm(dev, s, y, T, c.q_out, c.w_out, n);
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_ATTENTION) {
        const auto & c = block->attn;
        const uint64_t H = c.shape.heads, D = c.shape.head_dim, qc = c.w_qkv->rows;
        if (c.mask_kind == GLINT_MASK_SET && !ctx->group) throw std::runtime_error("glint_block_run: the set mask needs group ids in the run context");
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        __half * qkv = s.get<__half>(T * qc);
        quant_gemm(dev, s, n, T, c.q_in, c.w_qkv, qkv);
        __half * gate = s.get<__half>(T * H);
        op_linear(dev, n, c.gate->h, gate, T, d, H);
        op_attn_prepare(dev, qkv, T, qc, &c.shape, c.q_norm->f, c.k_norm->f, c.eps, c.rope_theta, c.rope_angles, ctx->pos0);
        glint_mask mask{ c.mask_kind, c.window, ctx->state_len, ctx->group };
        __half *   y = s.get<__half>(T * H * D);
        op_attention(dev, qkv, T, qc, gate, &c.shape, &mask, 0, T, y);
        quant_gemm(dev, s, y, T, c.q_out, c.w_o, n);
        residual(c.norm_out, c.eps);
    } else {
        // rows are independent here, so the block runs in ranges of rows: the [rows][2m] product
        // output is the widest thing a request holds, and a range keeps it (and the codes the
        // product kernel streams) small and in cache
        const auto &   c = block->ffn;
        const uint64_t m = c.q_mid->cols, R = std::min<uint64_t>(T, dev->ffn_rows);
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        __half *  ab = s.get<__half>(R * 2 * m), * mid = s.get<__half>(R * m);
        uint8_t * c1 = s.get<uint8_t>(R * row_bytes(c.q_in->cols, c.q_in->bits)), * c2 = s.get<uint8_t>(R * row_bytes(c.q_mid->cols, c.q_mid->bits));
        float *   s1 = s.get<float>(R), * s2 = s.get<float>(R);
        pad_codes(c1, c.q_in, R);
        pad_codes(c2, c.q_mid, R);
        for (uint64_t r0 = 0; r0 < T; r0 += R) {
            const uint64_t r = std::min(R, T - r0);
            quant_gemm(dev, s, n + r0 * d, r, c.q_in, c.w_ab, ab, c1, s1);
            op_swiglu(dev, ab, mid, r, m);
            quant_gemm(dev, s, mid, r, c.q_mid, c.w_out, n + r0 * d, c2, s2);
        }
        residual(c.norm_out, c.eps);
    }
}
}  // namespace

extern "C" {

int glint_block_run(glint_device * dev, const glint_block * block, const glint_run_context * ctx, glint_buffer * h) {
    if (!dev || !block || !ctx || !h) return fail(dev, "glint_block_run: NULL argument");
    NO_F32(dev, "glint_block_run", h);
    const uint64_t d = block->width;
    if (h->cols != d) return fail(dev, "glint_block_run: the hidden state's width does not match the block");
    GUARD(dev, {
        if (glenc::is_block(block->kind)) glenc::block_run(dev, block->kind, block->enc, ctx, h);
        else if (h->rows) block_run(dev, block, ctx, h->p, h->rows, d);
        return 0;
    })
}

// ---- level 3: whole forward ----
int glint_graph_create(glint_device * dev, const glint_block * const * blocks, uint64_t n_blocks, const glint_tensor * embed, const glint_tensor * final_norm, float eps,
                       glint_graph ** out) {
    if (!dev || !blocks || !embed || !final_norm || !out) return fail(dev, "glint_graph_create: NULL argument");
    *out = nullptr;
    if (final_norm->rows * final_norm->cols != embed->cols || !final_norm->f) return fail(dev, "glint_graph_create: final norm width mismatch");
    for (uint64_t i = 0; i < n_blocks; ++i)
        if (!blocks[i]) return fail(dev, "glint_graph_create: NULL block");
    GUARD(dev, {
        auto * g = new glint_graph();
        g->blocks.assign(blocks, blocks + n_blocks);
        g->embed = embed; g->final_norm = final_norm; g->eps = eps;
        *out = g;
        return 0;
    })
}
int glint_graph_create_pointer(glint_device * dev, const glint_block * const * blocks, uint64_t n_blocks, const glint_tensor * embed, const glint_tensor * final_norm, float eps,
                               const glint_pointer * head, glint_graph ** out) {
    if (!dev || !head || !embed) return fail(dev, "glint_graph_create_pointer: NULL argument");
    if (pointer_check(dev, head, embed->cols, "glint_graph_create_pointer")) return -1;
    if (glint_graph_create(dev, blocks, n_blocks, embed, final_norm, eps, out)) return -1;
    (*out)->pointer = true;
    (*out)->head = *head;
    return 0;
}
int glint_graph_create_pointer_layernorm(glint_device * dev, const glint_block * const * blocks, uint64_t n_blocks, const glint_tensor * embed, const glint_tensor * final_norm,
                                         float eps, const glint_tensor * ln_weight, const glint_tensor * ln_bias, float ln_eps, const glint_pointer * head, glint_graph ** out) {
    if (!dev || !embed || !ln_weight || !ln_bias) return fail(dev, "glint_graph_create_pointer_layernorm: NULL argument");
    if (ln_weight->rows * ln_weight->cols != embed->cols || ln_bias->rows * ln_bias->cols != embed->cols || !ln_weight->f || !ln_bias->f)
        return fail(dev, "glint_graph_create_pointer_layernorm: weight and bias must be [1, d]");
    if (glint_graph_create_pointer(dev, blocks, n_blocks, embed, final_norm, eps, head, out)) return -1;
    (*out)->ln_weight = ln_weight;
    (*out)->ln_bias = ln_bias;
    (*out)->ln_eps = ln_eps;
    return 0;
}
int glint_graph_load(glint_device * dev, const char *, glint_graph ** out) {
    if (out) *out = nullptr;
    return fail(dev, "cuda backend: no compiled-graph loader (it takes the model as blocks)");
}
void glint_graph_free(glint_device * dev, glint_graph * g) {
    if (g) glenc::scorer_free(dev, &g->score);
    delete g;
}

int glint_graph_run(glint_device * dev, const glint_graph * g, const glint_forward_request * r, float * out) {
    return glint_graph_run_taps(dev, g, r, nullptr, out);
}

int glint_graph_run_taps(glint_device * dev, const glint_graph * g, const glint_forward_request * r, const glint_taps * taps, float * out) {
    if (!dev || !g || !r || !out || !r->ids || !r->slot_rows || !r->token_ids) return fail(dev, "glint_graph_run: NULL argument");
    if (g->scorer) return fail(dev, "glint_graph_run: this graph is read by a scorer (glint_graph_run_scorer)");
    if (g->pointer) return fail(dev, "glint_graph_run: this graph is read by a pointer head (glint_graph_run_pointer)");
    const uint64_t T = r->n_tokens, d = g->embed->cols;
    for (uint64_t i = 0; i < T; ++i)
        if (r->ids[i] < 0 || (uint64_t) r->ids[i] >= g->embed->rows) return fail(dev, "glint_graph_run: token id out of range");
    for (uint64_t i = 0; i < r->n_slots; ++i)
        if (r->slot_rows[i] < 0 || (uint64_t) r->slot_rows[i] >= T) return fail(dev, "glint_graph_run: slot row out of range");
    for (uint64_t j = 0; j < r->n_head_tokens; ++j)
        if (r->token_ids[j] < 0 || (uint64_t) r->token_ids[j] >= g->embed->rows) return fail(dev, "glint_graph_run: head token id out of range");
    const uint64_t n_after = taps ? taps->n_after : 0, n_tap = n_after ? taps->n_rows : 0;
    if (n_after) {
        if (!taps->after || !taps->rows || !taps->out) return fail(dev, "glint_graph_run_taps: NULL argument in the taps");
        if (r->state_len < T) return fail(dev, "glint_graph_run_taps: taps are read from a single chain");
        for (uint64_t i = 0; i < n_after; ++i)
            if (taps->after[i] > g->blocks.size() || (i && taps->after[i] <= taps->after[i - 1])) return fail(dev, "glint_graph_run_taps: taps must ascend and lie within the graph");
        for (uint64_t i = 0; i < n_tap; ++i)
            if (taps->rows[i] < 0 || (uint64_t) taps->rows[i] >= T) return fail(dev, "glint_graph_run_taps: tapped row out of range");
    }
    GUARD(dev, {
        if (!T || !r->n_slots || !r->n_head_tokens) return 0;
        scratch  s{ dev, {} };
        // the tapped rows stay on the device until the answer is read, so a tap does not stall the queue
        __half * kept = n_tap ? s.get<__half>(n_after * n_tap * d) : nullptr;
        uint64_t next = 0, ran = 0;
        __half * h = s.get<__half>(T * d), * x = s.get<__half>(r->n_slots * d);
        op_embed(dev, g->embed, r->ids, T, h);
        const glint_run_context ctx{ 0, r->state_len, r->group };
        auto tap = [&] {  // the rows asked for once `ran` blocks have run
            if (next == n_after || taps->after[next] != ran) return;
            if (n_tap) op_gather(dev, h, taps->rows, n_tap, d, kept + next * n_tap * d);
            ++next;
        };
        for (const glint_block * b : g->blocks) {
            if (b->width != d) return fail(dev, "glint_graph_run: a block's width does not match the embedding");
            tap();
            block_run(dev, b, &ctx, h, T, d);
            ++ran;
        }
        tap();
        op_gather(dev, h, r->slot_rows, r->n_slots, d, x);
        op_rmsnorm(dev, x, g->final_norm->f, g->eps, nullptr, x, r->n_slots, d);
        prof_report(dev, r->n_slots);
        op_head(dev, x, r->n_slots, d, g->embed, r->token_ids, r->n_head_tokens, out);
        if (n_tap) {
            std::vector<uint16_t> v(n_after * n_tap * d);
            ck(cudaMemcpy(v.data(), kept, v.size() * 2, cudaMemcpyDeviceToHost), "read of the tapped rows");
            for (size_t i = 0; i < v.size(); ++i) taps->out[i] = h2f(v[i]);
        }
        return 0;
    })
}

int glint_graph_run_pointer(glint_device * dev, const glint_graph * g, const glint_pointer_request * r, float * out) {
    if (!dev || !g || !r || !out || !r->ids || !r->rows || !r->counts) return fail(dev, "glint_graph_run_pointer: NULL argument");
    if (!g->pointer) return fail(dev, "glint_graph_run_pointer: this graph has no pointer head (glint_graph_run)");
    if (r->state_len < r->n_tokens && !r->group) return fail(dev, "glint_graph_run_pointer: a branched sequence needs group ids");
    const uint64_t T = r->n_tokens, d = g->embed->cols;
    uint64_t       n = 0;
    for (uint64_t i = 0; i < r->n_questions; ++i) {
        if (r->counts[i] < 1) return fail(dev, "glint_graph_run_pointer: a question has at least its decide row");
        n += r->counts[i];
    }
    for (uint64_t i = 0; i < T; ++i)
        if (r->ids[i] < 0 || (uint64_t) r->ids[i] >= g->embed->rows) return fail(dev, "glint_graph_run_pointer: token id out of range");
    for (uint64_t i = 0; i < n; ++i)
        if (r->rows[i] < 0 || (uint64_t) r->rows[i] >= T) return fail(dev, "glint_graph_run_pointer: row out of range");
    GUARD(dev, {
        if (!T || !n) return 0;
        scratch  s{ dev, {} };
        __half * h = s.get<__half>(T * d), * x = s.get<__half>(n * d);
        op_embed(dev, g->embed, r->ids, T, h);
        const glint_run_context ctx{ 0, r->state_len, r->group };
        for (const glint_block * b : g->blocks) {
            if (b->width != d) return fail(dev, "glint_graph_run_pointer: a block's width does not match the embedding");
            block_run(dev, b, &ctx, h, T, d);
        }
        op_gather(dev, h, r->rows, n, d, x);
        op_rmsnorm(dev, x, g->final_norm->f, g->eps, nullptr, x, n, d);
        if (g->ln_weight) op_layernorm(dev, x, g->ln_weight->f, g->ln_bias->f, g->ln_eps, x, n, d);
        prof_report(dev, n);
        op_pointer_head(dev, x, n, d, &g->head, r->counts, r->n_questions, out);
        return 0;
    })
}

// ---- feature level 3: the vision path (kernels in ../glint_vision_gpu.h) ----
int glint_scatter(glint_device * dev, const glint_buffer * src, const int32_t * rows, uint64_t n, glint_buffer * dst) {
    if (!dev || !src || !dst || (!rows && n)) return fail(dev, "glint_scatter: NULL argument");
    if (src->rows != n || src->cols != dst->cols) return fail(dev, "glint_scatter: src must be [n, dst.cols]");
    for (uint64_t r = 0; r < n; ++r)
        if (rows[r] < 0 || (uint64_t) rows[r] >= dst->rows) return fail(dev, "glint_scatter: row out of range");
    if (dst->f && !src->f) return fail(dev, "glint_scatter: float16 rows are not scattered into a float32 buffer");
    GUARD(dev, {
        prof PF(dev, "scatter");
        if (!n) return 0;
        scratch sm{ dev, {} };
        int *   di = sm.get<int>(n);
        const std::vector<int32_t> hi(rows, rows + n);
        ck(cudaMemcpy(di, hi.data(), n * 4, cudaMemcpyHostToDevice), "upload of rows");
        const unsigned g = blocks_for(n * src->cols, 256);
        const int64_t  nn = (int64_t) n;
        const int      d = (int) src->cols;
        if (src->f && dst->f) glv::scatter_kernel<float, float><<<g, 256>>>(src->f, di, dst->f, nn, d);
        else if (src->f) glv::scatter_kernel<float, __half><<<g, 256>>>(src->f, di, dst->p, nn, d);
        else glv::scatter_kernel<__half, __half><<<g, 256>>>(src->p, di, dst->p, nn, d);
        launched("scatter");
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
        if (!x->rows) return 0;
        if (kind) layernorm_launch(dev, x->f, weight->f, bias->f, eps, out->f, x->rows, d);
        else layernorm_launch(dev, x->p, weight->f, bias->f, eps, out->p, x->rows, d);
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
        const int64_t n = (int64_t) (x->rows * x->cols);
        if (!n) return 0;
        if (kind) glv::gelu_kernel<float><<<blocks_for(n, 256), 256>>>(x->f, out->f, n);
        else glv::gelu_kernel<__half><<<blocks_for(n, 256), 256>>>(x->p, out->p, n);
        launched("gelu");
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
        const int64_t nn = (int64_t) (x->rows * x->cols);
        if (!nn) return 0;
        // rows are contiguous in both layouts: the values in order
        if (kind) glv::copy_kernel<float><<<blocks_for(nn, 256), 256>>>(x->f, out->f, nn);
        else glv::copy_kernel<__half><<<blocks_for(nn, 256), 256>>>(x->p, out->p, nn);
        launched("merge_rows");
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
    if (!kernel->f && !kernel->h) return fail(dev, "glint_conv2d_gate: the kernel is not on the device");
    const int kind = kind_of({ bcx, out });
    if (kind < 0) return fail(dev, "glint_conv2d_gate: float32 and float16 buffers in one call");
    GUARD(dev, {
        prof PF(dev, "conv2d_gate");
        if (!T) return 0;
        const unsigned g = blocks_for(T * C, 256);
        if (kind) glv::conv2d_gate_kernel<float><<<g, 256>>>(bcx->f, kernel->f, kernel->h, out->f, (int) H, (int) W, (int) m, (int) C, (int) K);
        else glv::conv2d_gate_kernel<__half><<<g, 256>>>(bcx->p, kernel->f, kernel->h, out->p, (int) H, (int) W, (int) m, (int) C, (int) K);
        launched("conv2d_gate");
        return 0;
    })
}

int glint_attention_prepare_axial(glint_device * dev, glint_buffer * qkv, const glint_attn_shape * s, const glint_tensor * q_norm, const glint_tensor * k_norm, float eps,
                                  double rope_theta, const int32_t * pos_y, const int32_t * pos_x) {
    if (!dev || !qkv || !s || !pos_y || !pos_x) return fail(dev, "glint_attention_prepare_axial: NULL argument");
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, hd = D / 2, quarter = D / 4, T = qkv->rows;
    if (D == 0 || D % 4) return fail(dev, "glint_attention_prepare_axial: head_dim must be a multiple of 4");
    if (qkv->cols != (H + 2 * Hk) * D) return fail(dev, "glint_attention_prepare_axial: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    if ((q_norm && (q_norm->rows * q_norm->cols != D || !q_norm->f)) || (k_norm && (k_norm->rows * k_norm->cols != D || !k_norm->f)))
        return fail(dev, "glint_attention_prepare_axial: norm width mismatch");
    GUARD(dev, {
        prof PF(dev, "attn_prepare_axial");
        if (!T) return 0;
        // the angle rates in the reference's float arithmetic, kept for the life of the device
        const float * inv = nullptr;
        for (auto & r : dev->axial)
            if (r.quarter == quarter && r.theta == rope_theta) inv = r.inv;
        if (!inv) {
            std::vector<float> v(quarter);
            for (uint64_t i = 0; i < quarter; ++i) v[i] = 1.0f / std::pow((float) rope_theta, (float) (2 * i) / (float) hd);
            float * p = nullptr;
            ck(cudaMalloc(&p, quarter * 4), "device allocation");
            const cudaError_t e = cudaMemcpy(p, v.data(), quarter * 4, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { cudaFree(p); ck(e, "upload of rotation frequencies"); }
            dev->axial.push_back({ quarter, rope_theta, p });
            inv = p;
        }
        scratch sm{ dev, {} };
        int *   dy = sm.get<int>(T);
        int *   dx = sm.get<int>(T);
        const std::vector<int32_t> hy(pos_y, pos_y + T), hx(pos_x, pos_x + T);
        ck(cudaMemcpy(dy, hy.data(), T * 4, cudaMemcpyHostToDevice), "upload of positions");
        ck(cudaMemcpy(dx, hx.data(), T * 4, cudaMemcpyHostToDevice), "upload of positions");
        const float *  qn = q_norm ? q_norm->f : nullptr;
        const float *  kn = k_norm ? k_norm->f : nullptr;
        const unsigned g = blocks_for(T * (H + Hk), 256);
        if (qkv->f) glv::attn_prepare_axial_kernel<float><<<g, 256>>>(qkv->f, qn, kn, inv, dy, dx, eps, (int64_t) T, (int) qkv->cols, (int) H, (int) Hk, (int) D);
        else glv::attn_prepare_axial_kernel<__half><<<g, 256>>>(qkv->p, qn, kn, inv, dy, dx, eps, (int64_t) T, (int) qkv->cols, (int) H, (int) Hk, (int) D);
        launched("attention_prepare_axial");
        return 0;
    })
}

int glint_graph_run_features(glint_device * dev, const glint_graph *, const glint_forward_request *, const glint_buffer *, const int32_t *, uint64_t, float *) {
    return fail(dev, "glint_graph_run_features: not implemented on the CUDA backend; requests with media are driven at the block level");
}

// ---- the encoder section (blocks and scorer graph in ../glint_encoder.h, the kernel in ../glint_vision_gpu.h) ----
// ---- audio encoders (kernels in ../glint_vision_gpu.h) ----
int glint_conv2d_depthwise(glint_device * dev, const glint_buffer * x, const glint_tensor * kernel, const glint_tensor * bias, uint32_t height, uint32_t width,
                           uint32_t stride, glint_buffer * out) {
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
        const unsigned g = blocks_for(OT * C, 256);
        if (kind) glv::conv2d_depthwise_kernel<float><<<g, 256>>>(x->f, kernel->f, kernel->h, bias->f, out->f, (int) H, (int) W, (int) S, (int) C, (int) K);
        else glv::conv2d_depthwise_kernel<__half><<<g, 256>>>(x->p, kernel->f, kernel->h, bias->f, out->p, (int) H, (int) W, (int) S, (int) C, (int) K);
        launched("conv2d_depthwise");
        return 0;
    })
}

int glint_silu(glint_device * dev, const glint_buffer * x, glint_buffer * out) {
    if (!dev || !x || !out) return fail(dev, "glint_silu: NULL argument");
    if (out->rows != x->rows || out->cols != x->cols) return fail(dev, "glint_silu: out must have x's shape");
    const int kind = kind_of({ x, out });
    if (kind < 0) return fail(dev, "glint_silu: float32 and float16 buffers in one call");
    const int64_t n = (int64_t) (x->rows * x->cols);
    if (!n) return 0;
    GUARD(dev, {
        prof PF(dev, "silu");
        if (kind) glv::silu_kernel<float><<<blocks_for(n, 256), 256>>>(x->f, out->f, n);
        else glv::silu_kernel<__half><<<blocks_for(n, 256), 256>>>(x->p, out->p, n);
        launched("silu");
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
        if (kind) glv::gelu_tanh_kernel<float><<<blocks_for(n, 256), 256>>>(x->f, out->f, n);
        else glv::gelu_tanh_kernel<__half><<<blocks_for(n, 256), 256>>>(x->p, out->p, n);
        launched("gelu_tanh");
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
        const float * inv = rope_inv(dev, rope_theta, (uint32_t) half, rope_dim);
        const std::vector<int32_t> hp(positions, positions + axes * T);
        const std::vector<int32_t> ha(axis_of, axis_of + half);
        int * dp = dev->take<int>(hp.size());
        int * da = nullptr;
        try {
            da = dev->take<int>(half);
            ck(cudaMemcpy(dp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "upload of positions");
            ck(cudaMemcpy(da, ha.data(), half * 4, cudaMemcpyHostToDevice), "upload of axes");
            glv::attn_prepare_axes_kernel<__half><<<blocks_for(T * (H + Hk), 256), 256>>>(qkv->p, q_norm ? q_norm->f : nullptr, k_norm ? k_norm->f : nullptr, inv, da, dp, eps,
                                                                                         (int64_t) T, (int) qkv->cols, (int) H, (int) Hk, (int) D, (int) rope_dim);
            launched("attention_prepare_axes");
        } catch (...) { dev->give(dp); dev->give(da); throw; }
        dev->give(dp);
        dev->give(da);
        return 0;
    })
}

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
        glv::activate_kernel<__half><<<blocks_for(T * n, 256), 256>>>(x->p, bias ? bias->f : nullptr, activation, out->p, (int64_t) T, (int) d);
        launched("activate");
        return 0;
    })
}

int glint_graph_create_scorer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_scorer* head, glint_graph** out) {
    if (!dev || !blocks || !head || !out) return fail(dev, "glint_graph_create_scorer: NULL argument");
    GUARD(dev, {
    std::unique_ptr<glint_graph> g(new glint_graph());
    g->scorer = true;
    g->embed = head->embed;
    glenc::scorer_init(dev, blocks, n_blocks, head, &g->score);
    *out = g.release();
    return 0;
    })
}

int glint_graph_run_scorer(glint_device* dev, const glint_graph* g, const glint_scorer_request* r, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->types || !r->rows) return fail(dev, "glint_graph_run_scorer: NULL argument");
    if (!g->scorer) return fail(dev, "glint_graph_run_scorer: this graph has no scorer");
    GUARD(dev, {
    glenc::scorer_run(dev, g->score, r, out);
    return 0;
    })
}

}  // extern "C"
