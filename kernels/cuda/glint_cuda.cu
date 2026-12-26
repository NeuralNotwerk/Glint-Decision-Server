// libglint_cuda.so: the NVIDIA CUDA backend behind ../glint_backend.h.
//
// All three levels are implemented. The integer product is this backend's own tensor-core kernel
// (gck_gemm.cuh: s8 x s8 `mma m16n8k32`, s4 x s4 `mma m16n8k64`, whole-K int32 sums); the two fp16
// products of attention and the gate projection go through cuBLAS; the remaining stages are the
// plain kernels of gck_ops.cuh. Blocks and the whole forward are the stages in the documented
// order, queued on one stream with nothing read back in between; the feed-forward block runs in
// ranges of token rows so that its widest intermediate stays small on a long request.
//
// Private layouts: float buffers are fp16, row-major; codes and weights are row-major bytes
// (packed nibbles at 4 bits), each row padded with zero codes to a multiple of 128 bytes.
//
// Options (glint_open, "key=value;key=value"):
//   device=<n>      CUDA device ordinal (default 0)
//   tables=host     keep float tables of 64 MiB and more (the token embedding) in host memory and
//                   upload only the rows a request uses; default "device"
//   w4a4=0|1        list the 4 x 4 pair (default: listed on compute capability 7.5 .. 8.9)
//   tile=auto|big|mid|small, group=<n>   product tile shape and raster (default auto)
//   ffn_rows=<n>    token rows a feed-forward range covers (default 2048)
//   attn=fused|blas attention by the fused kernel (default, head widths 32 / 64 / 128) or through cuBLAS
//   attn_mb=<n>     most memory for one range of attention scores on the cuBLAS path (default 128)
//   pool_mb=<n>     idle request memory kept for reuse (default 512)
//   profile=1       wait after every stage and print the time by stage on stderr, per request
#include "../glint_backend.h"

#include "gck_attn.cuh"
#include "gck_gemm.cuh"
#include "gck_ops.cuh"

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
void launched(const char * what) { ck(cudaGetLastError(), what); }
unsigned blocks_for(uint64_t n, unsigned per) { return (unsigned) ((n + per - 1) / per); }
}  // namespace

struct glint_device {
    std::string    err;
    int            ordinal = 0, cc_major = 0, cc_minor = 0;
    cudaDeviceProp prop{};
    cublasHandle_t cb = nullptr;
    gemm_tuning    tu;
    bool           list_w4a4 = false, host_tables = false, profile = false, attn_blas = false;
    uint64_t       ffn_rows = 2048, attn_bytes = (uint64_t) 128 << 20;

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
    std::vector<int32_t> group_host;
    int *                group_dev = nullptr;
    struct rope { double theta; uint32_t angles, D; float * inv; };
    std::vector<rope> ropes;

    std::map<std::string, std::pair<double, uint64_t>> times;
};

struct glint_tensor {
    uint64_t rows = 0, cols = 0;
    __half * h = nullptr;         // on the device (null for a table kept in host memory)
    float *  f = nullptr;         // fp32 copy of small tensors (norm weights, conv kernels)
    std::vector<uint16_t> host;   // a table kept in host memory
};
struct glint_weight { uint64_t rows, cols, kb; uint32_t bits; uint8_t * w; float * scale; };
struct glint_quant  { uint64_t cols; uint32_t bits; float alpha; float * signs; };
struct glint_buffer { uint64_t rows, cols; __half * p; bool owned; };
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

void op_quantize(glint_device * dev, const __half * x, const glint_quant * q, uint8_t * codes, float * step, uint64_t rows) {
    prof PF(dev, "quantize");
    if (!rows) return;
    const int64_t kb = (int64_t) row_bytes(q->cols, q->bits);
    if (q->bits == 8) quantize_kernel<8><<<(unsigned) rows, ROW_THREADS>>>(x, q->signs, q->alpha, codes, step, (int) q->cols, kb);
    else quantize_kernel<4><<<(unsigned) rows, ROW_THREADS>>>(x, q->signs, q->alpha, codes, step, (int) q->cols, kb);
    launched("quantize");
}

template <int OUT> void op_gemm(glint_device * dev, const uint8_t * a, const float * step, uint64_t rows, const glint_weight * w, void * out, uint64_t ld) {
    if (!rows) return;
    gemm_args p{};
    p.a = a; p.w = w->w; p.step = step; p.scale = w->scale; p.out = out; p.ld = (int64_t) ld; p.kb = (int64_t) w->kb; p.T = (int) rows; p.O = (int) w->rows;
    ck(w->bits == 8 ? gemm_launch<8, OUT>(p, dev->tu, 0) : gemm_launch<4, OUT>(p, dev->tu, 0), "integer product");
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

const int * group_on_device(glint_device * dev, const int32_t * group, uint64_t T) {
    if (dev->group_dev && dev->group_host.size() == T && memcmp(dev->group_host.data(), group, T * 4) == 0) return dev->group_dev;
    dev->group_host.assign(group, group + T);
    if (dev->group_dev) dev->give(dev->group_dev);
    dev->group_dev = dev->take<int>(T);
    ck(cudaMemcpy(dev->group_dev, dev->group_host.data(), T * 4, cudaMemcpyHostToDevice), "upload of group ids");
    return dev->group_dev;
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
    if (!dev->attn_blas && attn_supported(s->head_dim)) {  // the fused tensor-core kernel
        prof PF(dev, "attention");
        attn_args p{};
        p.qkv = qkv; p.gate = gate; p.out = out; p.T = (int64_t) T; p.cols = (int64_t) cols;
        p.mask_set = mask->kind == GLINT_MASK_SET;
        p.group = p.mask_set ? group_on_device(dev, mask->group, T) : nullptr;
        p.state_len = (int64_t) std::min<uint64_t>(mask->state_len, T);
        p.window = mask->window; p.H = (int) s->heads; p.Hk = (int) s->kv_heads; p.q0 = (int) q0; p.nq = (int) nq;
        p.scale = 1.0f / std::sqrt((float) s->head_dim);
        ck(attn_launch(p, (int) s->head_dim, dev->tu.sms, 0), "attention");
        return;
    }
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, rep = H / Hk, ocols = H * D;
    const bool     set = mask->kind == GLINT_MASK_SET;
    const int *    group = set ? group_on_device(dev, mask->group, T) : nullptr;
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
        const uint64_t k0 = set ? 0 : (i0 + 1 > window ? i0 + 1 - window : 0), k1 = set ? T : i0 + n, nk = k1 - k0;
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
            a.mask_set = set; a.window = mask->window; a.state_len = (int64_t) std::min<uint64_t>(mask->state_len, T);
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
            else if (key == "w4a4") w4a4 = atoi(val.c_str()) != 0;
            else if (key == "profile") dev->profile = atoi(val.c_str()) != 0;
            else if (key == "tile" && (val == "auto" || val == "big" || val == "mid" || val == "small"))
                dev->tu.tile = val == "big" ? TILE_BIG : val == "mid" ? TILE_MID : val == "small" ? TILE_SMALL : TILE_AUTO;
            else if (key == "group") dev->tu.group = atoi(val.c_str());
            else if (key == "attn" && (val == "fused" || val == "blas")) dev->attn_blas = val == "blas";
            else if (key == "ffn_rows" && atoll(val.c_str()) > 0) dev->ffn_rows = (uint64_t) atoll(val.c_str());
            else if (key == "attn_mb" && atoll(val.c_str()) > 0) dev->attn_bytes = (uint64_t) atoll(val.c_str()) << 20;
            else if (key == "pool_mb") dev->pool_cap = (size_t) atoll(val.c_str()) << 20;
            else throw std::runtime_error("cuda backend: unknown option or value '" + kv + "' (known: device, tables, w4a4, tile, group, attn, ffn_rows, attn_mb, pool_mb, profile)");
        }
        int count = 0;
        ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (dev->ordinal < 0 || dev->ordinal >= count) throw std::runtime_error("cuda backend: no CUDA device " + std::to_string(dev->ordinal) + " (" + std::to_string(count) + " visible)");
        ck(cudaSetDevice(dev->ordinal), "cudaSetDevice");
        ck(cudaGetDeviceProperties(&dev->prop, dev->ordinal), "cudaGetDeviceProperties");
        dev->cc_major = dev->prop.major; dev->cc_minor = dev->prop.minor;
        if (dev->cc_major < 8) throw std::runtime_error("cuda backend: this build's product kernel needs compute capability 8.0 or later");
        // The integer 4-bit tensor-core forms exist on compute capability 7.5 .. 8.9 and are
        // documented as removed from 9.0: never list the pair elsewhere, whatever the option says.
        const bool has_s4 = dev->cc_major == 8 || (dev->cc_major == 7 && dev->cc_minor >= 5);
        dev->list_w4a4 = has_s4 && w4a4 == 1;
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
    if (dev->group_dev) dev->give(dev->group_dev);
    dev->drain();
    for (auto & r : dev->ropes) cudaFree(r.inv);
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
        if (dev->list_w4a4) c.precisions[c.n_precisions++] = { 4, 4, 0, 1.7f };
        c.precisions[c.n_precisions++] = { 8, 8, 0, 1.0f };
        snprintf(c.preferred_build, sizeof(c.preferred_build), "w8a8");
        c.preferred_level = GLINT_LEVEL_BLOCKS;
        c.attention_query_rows = 0;
        c.max_rows = 0;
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
void glint_weight_free(glint_device * dev, glint_weight * w) {
    if (!dev || !w) return;
    cudaSetDevice(dev->ordinal);
    cudaDeviceSynchronize();
    cudaFree(w->w); cudaFree(w->scale);
    delete w;
}

int glint_quant_upload(glint_device * dev, const int8_t * signs, uint64_t cols, float alpha, uint32_t bits, glint_quant ** out) {
    if (!dev || !signs || !out) return fail(dev, "glint_quant_upload: NULL argument");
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
void glint_buffer_free(glint_device * dev, glint_buffer * b) {
    if (!dev || !b) return;
    if (b->owned) dev->give(b->p);
    delete b;
}
int glint_codes_alloc(glint_device * dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes ** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_codes_alloc: bits must be 8 or 4");
    if (!cols) return fail(dev, "glint_codes_alloc: zero columns");
    GUARD(dev, {
        const uint64_t kb = row_bytes(cols, bits);
        auto * c = new glint_codes{ rows, cols, kb, bits, nullptr, nullptr };
        c->a = dev->take<uint8_t>(std::max<uint64_t>(rows * kb, 1));
        c->step = dev->take<float>(std::max<uint64_t>(rows, 1));
        // padding codes must be zero; recycled memory is not
        if (kb != (bits == 8 ? cols : cols / 2) && rows) {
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
        std::vector<uint16_t> h(nrows * b->cols);
        if (!h.empty()) ck(cudaMemcpy(h.data(), b->p + row0 * b->cols, h.size() * 2, cudaMemcpyDeviceToHost), "glint_buffer_read");
        for (size_t i = 0; i < h.size(); ++i) out[i] = h2f(h[i]);
        return 0;
    })
}
int glint_buffer_write(glint_device * dev, glint_buffer * b, const float * data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    GUARD(dev, {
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
            if (c->bits == 8) memcpy(dst, src, c->cols);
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
        const int lo = -(1 << (c->bits - 1)), hi = (1 << (c->bits - 1)) - 1;
        std::vector<uint8_t> pa(c->rows * c->kb, 0);
        for (uint64_t t = 0; t < c->rows; ++t)
            for (uint64_t k = 0; k < c->cols; ++k) {
                const int v = codes[t * c->cols + k];
                if (v < lo || v > hi) return fail(dev, "glint_codes_write: code outside the buffer's width");
                if (c->bits == 8) pa[t * c->kb + k] = (uint8_t) v;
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
    if (out->rows != n || out->cols != table->cols) return fail(dev, "glint_embed: out must be [n, table.cols]");
    for (uint64_t i = 0; i < n; ++i)
        if (ids[i] < 0 || (uint64_t) ids[i] >= table->rows) return fail(dev, "glint_embed: token id out of range");
    GUARD(dev, { op_embed(dev, table, ids, n, out->p); return 0; })
}
int glint_gather(glint_device * dev, const glint_buffer * x, const int32_t * rows, uint64_t n, glint_buffer * out) {
    if (!dev || !x || !rows || !out) return fail(dev, "glint_gather: NULL argument");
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
    GUARD(dev, { op_rmsnorm(dev, x->p, weight->f, eps, residual ? residual->p : nullptr, out->p, x->rows, x->cols); return 0; })
}

int glint_quantize(glint_device * dev, const glint_buffer * x, const glint_quant * q, glint_codes * out) {
    if (!dev || !x || !q || !out) return fail(dev, "glint_quantize: NULL argument");
    if (x->cols != q->cols) return fail(dev, "glint_quantize: quantizer width mismatch");
    if (out->rows != x->rows || out->cols != x->cols || out->bits != q->bits) return fail(dev, "glint_quantize: out shape or width mismatch");
    GUARD(dev, { op_quantize(dev, x->p, q, out->a, out->step, x->rows); return 0; })
}

static int gemm_check(glint_device * dev, const glint_codes * a, const glint_weight * w, const char * who) {
    if (!dev || !a || !w) return fail(dev, std::string(who) + ": NULL argument");
    if (a->cols != w->cols) return fail(dev, std::string(who) + ": activation width does not match the weight");
    if (a->bits != w->bits) return fail(dev, std::string(who) + ": weight and activation widths differ; this backend multiplies 8x8 and 4x4 only");
    if (a->bits == 4 && !(dev->cc_major == 8 || (dev->cc_major == 7 && dev->cc_minor >= 5))) return fail(dev, std::string(who) + ": this device has no integer 4-bit matrix instruction");
    return 0;
}
int glint_gemm(glint_device * dev, const glint_codes * a, const glint_weight * w, glint_buffer * out) {
    if (gemm_check(dev, a, w, "glint_gemm")) return -1;
    if (!out || out->rows != a->rows || out->cols != w->rows) return fail(dev, "glint_gemm: out must be [a.rows, w.rows]");
    GUARD(dev, {
        prof PF(dev, "gemm");
        op_gemm<OUT_F16>(dev, a->a, a->step, a->rows, w, out->p, w->rows);
        return 0;
    })
}
int glint_gemm_i32(glint_device * dev, const glint_codes * a, const glint_weight * w, int32_t * out) {
    if (gemm_check(dev, a, w, "glint_gemm_i32")) return -1;
    if (!out) return fail(dev, "glint_gemm_i32: NULL out");
    GUARD(dev, {
        const size_t n = a->rows * w->rows;
        if (!n) return 0;
        int32_t * y = dev->take<int32_t>(n);
        try {
            op_gemm<OUT_I32>(dev, a->a, a->step, a->rows, w, y, w->rows);
            std::vector<int32_t> hy(n);
            ck(cudaMemcpy(hy.data(), y, n * 4, cudaMemcpyDeviceToHost), "glint_gemm_i32");
            memcpy(out, hy.data(), n * 4);
        } catch (...) { dev->give(y); throw; }
        dev->give(y);
        return 0;
    })
}

int glint_linear(glint_device * dev, const glint_buffer * x, const glint_tensor * w, glint_buffer * out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    if (w->cols != x->cols || !w->h) return fail(dev, "glint_linear: weight width mismatch");
    if (out->rows != x->rows || out->cols != w->rows) return fail(dev, "glint_linear: out must be [x.rows, w.rows]");
    GUARD(dev, { op_linear(dev, x->p, w->h, out->p, x->rows, x->cols, w->rows); return 0; })
}

int glint_swiglu(glint_device * dev, const glint_buffer * ab, glint_buffer * out) {
    if (!dev || !ab || !out) return fail(dev, "glint_swiglu: NULL argument");
    if (ab->cols != 2 * out->cols || ab->rows != out->rows) return fail(dev, "glint_swiglu: out must be [T, ab.cols / 2]");
    GUARD(dev, { op_swiglu(dev, ab->p, out->p, ab->rows, out->cols); return 0; })
}

int glint_conv_gate(glint_device * dev, const glint_buffer * bcx, const glint_tensor * kernel, glint_buffer * out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    if (bcx->cols != 3 * kernel->rows || out->rows != bcx->rows || out->cols != kernel->rows || kernel->cols < 1 || !kernel->f) return fail(dev, "glint_conv_gate: shape mismatch");
    GUARD(dev, { op_conv_gate(dev, bcx->p, kernel->f, out->p, bcx->rows, kernel->rows, kernel->cols); return 0; })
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
    else return fail(dev, "glint_attention: unknown mask kind");
    GUARD(dev, { op_attention(dev, qkv->p, T, qkv->cols, gate ? gate->p : nullptr, s, mask, q0, nq, out->p); return 0; })
}

int glint_head(glint_device * dev, const glint_buffer * x, const glint_tensor * table, const int32_t * token_ids, uint64_t n_tokens, float * out) {
    if (!dev || !x || !table || !token_ids || !out) return fail(dev, "glint_head: NULL argument");
    if (x->cols != table->cols) return fail(dev, "glint_head: width mismatch");
    for (uint64_t j = 0; j < n_tokens; ++j)
        if (token_ids[j] < 0 || (uint64_t) token_ids[j] >= table->rows) return fail(dev, "glint_head: token id out of range");
    GUARD(dev, {
        prof_report(dev, x->rows);
        op_head(dev, x->p, x->rows, x->cols, table, token_ids, n_tokens, out);
        return 0;
    })
}

// ---- level 2: blocks ----
struct glint_block {
    uint32_t kind;
    glint_conv_block conv; glint_attention_block attn; glint_ffn_block ffn;
};
struct glint_graph {
    std::vector<const glint_block *> blocks;
    const glint_tensor * embed, * final_norm;
    float eps;
};

static bool pair_ok(const glint_quant * q, const glint_weight * w) { return q->bits == w->bits && q->cols == w->cols; }

int glint_block_create(glint_device * dev, uint32_t kind, const void * desc, glint_block ** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    *out = nullptr;
    GUARD(dev, {
        auto b = std::make_unique<glint_block>();
        b->kind = kind;
        const char * bad = nullptr;
        if (kind == GLINT_BLOCK_CONV) {
            const auto & c = b->conv = *(const glint_conv_block *) desc;
            if (!(c.norm_in && c.q_in && c.w_in && c.kernel && c.q_out && c.w_out && c.norm_out)) bad = "a NULL handle in the description";
            else if (!c.norm_in->f || !c.norm_out->f || !c.kernel->f) bad = "a norm weight or kernel too large for this backend";
            else if (!pair_ok(c.q_in, c.w_in) || !pair_ok(c.q_out, c.w_out)) bad = "a quantizer does not match its weight (width or bits)";
            else if (c.norm_in->rows * c.norm_in->cols != c.q_in->cols || c.w_in->rows != 3 * c.kernel->rows || c.q_out->cols != c.kernel->rows ||
                     c.w_out->rows != c.q_in->cols || c.norm_out->rows * c.norm_out->cols != c.w_out->rows)
                bad = "conv block shapes do not chain";
        } else if (kind == GLINT_BLOCK_ATTENTION) {
            const auto & c = b->attn = *(const glint_attention_block *) desc;
            const uint64_t D = c.shape.head_dim, H = c.shape.heads, Hk = c.shape.kv_heads;
            if (!(c.norm_in && c.q_in && c.w_qkv && c.gate && c.q_norm && c.k_norm && c.q_out && c.w_o && c.norm_out)) bad = "a NULL handle in the description";
            else if (c.mask_kind != GLINT_MASK_SET && c.mask_kind != GLINT_MASK_WINDOW) bad = "unknown mask kind";
            else if (c.mask_kind == GLINT_MASK_WINDOW && !c.window) bad = "window must be at least 1";
            else if (!c.norm_in->f || !c.norm_out->f || !c.q_norm->f || !c.k_norm->f || !c.gate->h) bad = "a float tensor of the block is not on the device";
            else if (!pair_ok(c.q_in, c.w_qkv) || !pair_ok(c.q_out, c.w_o)) bad = "a quantizer does not match its weight (width or bits)";
            else if (!D || D % 2 || !H || !Hk || H % Hk || c.w_qkv->rows != (H + 2 * Hk) * D || c.q_out->cols != H * D || c.gate->rows != H || c.gate->cols != c.q_in->cols ||
                     c.q_norm->rows * c.q_norm->cols != D || c.k_norm->rows * c.k_norm->cols != D || c.rope_angles > D / 2 || c.w_o->rows != c.q_in->cols ||
                     c.norm_in->rows * c.norm_in->cols != c.q_in->cols || c.norm_out->rows * c.norm_out->cols != c.w_o->rows)
                bad = "attention block shapes do not chain";
        } else if (kind == GLINT_BLOCK_FFN) {
            const auto & c = b->ffn = *(const glint_ffn_block *) desc;
            if (!(c.norm_in && c.q_in && c.w_ab && c.q_mid && c.w_out && c.norm_out)) bad = "a NULL handle in the description";
            else if (!c.norm_in->f || !c.norm_out->f) bad = "a norm weight too large for this backend";
            else if (!pair_ok(c.q_in, c.w_ab) || !pair_ok(c.q_mid, c.w_out)) bad = "a quantizer does not match its weight (width or bits)";
            else if (c.w_ab->rows != 2 * c.q_mid->cols || c.w_out->rows != c.q_in->cols || c.norm_in->rows * c.norm_in->cols != c.q_in->cols ||
                     c.norm_out->rows * c.norm_out->cols != c.w_out->rows)
                bad = "feed-forward block shapes do not chain";
        } else bad = "unknown block kind";
        if (bad) return fail(dev, std::string("glint_block_create: ") + bad);
        *out = b.release();
        return 0;
    })
}
void glint_block_free(glint_device *, glint_block * b) { delete b; }

}  // extern "C"

namespace {
// request memory of one block call, handed back when the call returns (the stream keeps order)
struct scratch {
    glint_device * dev; std::vector<void *> mem;
    template <typename T> T * get(size_t n) { T * p = dev->take<T>(std::max<size_t>(n, 1)); mem.push_back(p); return p; }
    ~scratch() { for (void * p : mem) dev->give(p); }
};
// quantize rows of x and multiply by w, fp16 result to out [rows][w.rows]
void quant_gemm(glint_device * dev, scratch & s, const __half * x, uint64_t rows, const glint_quant * q, const glint_weight * w, __half * out, uint8_t * codes = nullptr,
                float * step = nullptr) {
    if (!codes) {
        codes = s.get<uint8_t>(rows * w->kb);
        step = s.get<float>(rows);
        if (w->kb != (q->bits == 8 ? q->cols : q->cols / 2)) ck(cudaMemset(codes, 0, rows * w->kb), "codes padding");
    }
    op_quantize(dev, x, q, codes, step, rows);
    prof PF(dev, "gemm");
    op_gemm<OUT_F16>(dev, codes, step, rows, w, out, w->rows);
}

void block_run(glint_device * dev, const glint_block * block, const glint_run_context * ctx, __half * h, uint64_t T, uint64_t d) {
    scratch s{ dev, {} };
    __half * n = s.get<__half>(T * d);
    if (block->kind == GLINT_BLOCK_CONV) {
        const auto & c = block->conv;
        const uint64_t C = c.kernel->rows;
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        __half * bcx = s.get<__half>(T * 3 * C);
        quant_gemm(dev, s, n, T, c.q_in, c.w_in, bcx);
        __half * y = s.get<__half>(T * C);
        op_conv_gate(dev, bcx, c.kernel->f, y, T, C, c.kernel->cols);
        quant_gemm(dev, s, y, T, c.q_out, c.w_out, n);
        op_rmsnorm(dev, n, c.norm_out->f, c.eps, h, h, T, d);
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
        op_rmsnorm(dev, n, c.norm_out->f, c.eps, h, h, T, d);
    } else {
        // rows are independent here, so the block runs in ranges of rows: the [rows][2m] product
        // output is the widest thing a request holds, and a range keeps it (and the codes the
        // product kernel streams) small and in cache
        const auto &   c = block->ffn;
        const uint64_t m = c.q_mid->cols, R = std::min<uint64_t>(T, dev->ffn_rows);
        op_rmsnorm(dev, h, c.norm_in->f, c.eps, nullptr, n, T, d);
        __half *  ab = s.get<__half>(R * 2 * m), * mid = s.get<__half>(R * m);
        uint8_t * c1 = s.get<uint8_t>(R * c.w_ab->kb), * c2 = s.get<uint8_t>(R * c.w_out->kb);
        float *   s1 = s.get<float>(R), * s2 = s.get<float>(R);
        if (c.w_ab->kb != (c.q_in->bits == 8 ? c.q_in->cols : c.q_in->cols / 2)) ck(cudaMemset(c1, 0, R * c.w_ab->kb), "codes padding");
        if (c.w_out->kb != (c.q_mid->bits == 8 ? c.q_mid->cols : c.q_mid->cols / 2)) ck(cudaMemset(c2, 0, R * c.w_out->kb), "codes padding");
        for (uint64_t r0 = 0; r0 < T; r0 += R) {
            const uint64_t r = std::min(R, T - r0);
            quant_gemm(dev, s, n + r0 * d, r, c.q_in, c.w_ab, ab, c1, s1);
            op_swiglu(dev, ab, mid, r, m);
            quant_gemm(dev, s, mid, r, c.q_mid, c.w_out, n + r0 * d, c2, s2);
        }
        op_rmsnorm(dev, n, c.norm_out->f, c.eps, h, h, T, d);
    }
}
}  // namespace

extern "C" {

int glint_block_run(glint_device * dev, const glint_block * block, const glint_run_context * ctx, glint_buffer * h) {
    if (!dev || !block || !ctx || !h) return fail(dev, "glint_block_run: NULL argument");
    const uint64_t d = block->kind == GLINT_BLOCK_CONV ? block->conv.q_in->cols : block->kind == GLINT_BLOCK_ATTENTION ? block->attn.q_in->cols : block->ffn.q_in->cols;
    if (h->cols != d) return fail(dev, "glint_block_run: the hidden state's width does not match the block");
    GUARD(dev, { if (h->rows) block_run(dev, block, ctx, h->p, h->rows, d); return 0; })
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
int glint_graph_load(glint_device * dev, const char *, glint_graph ** out) {
    if (out) *out = nullptr;
    return fail(dev, "cuda backend: no compiled-graph loader (it takes the model as blocks)");
}
void glint_graph_free(glint_device *, glint_graph * g) { delete g; }

int glint_graph_run(glint_device * dev, const glint_graph * g, const glint_forward_request * r, float * out) {
    if (!dev || !g || !r || !out || !r->ids || !r->slot_rows || !r->token_ids) return fail(dev, "glint_graph_run: NULL argument");
    const uint64_t T = r->n_tokens, d = g->embed->cols;
    for (uint64_t i = 0; i < T; ++i)
        if (r->ids[i] < 0 || (uint64_t) r->ids[i] >= g->embed->rows) return fail(dev, "glint_graph_run: token id out of range");
    for (uint64_t i = 0; i < r->n_slots; ++i)
        if (r->slot_rows[i] < 0 || (uint64_t) r->slot_rows[i] >= T) return fail(dev, "glint_graph_run: slot row out of range");
    for (uint64_t j = 0; j < r->n_head_tokens; ++j)
        if (r->token_ids[j] < 0 || (uint64_t) r->token_ids[j] >= g->embed->rows) return fail(dev, "glint_graph_run: head token id out of range");
    GUARD(dev, {
        if (!T || !r->n_slots || !r->n_head_tokens) return 0;
        scratch  s{ dev, {} };
        __half * h = s.get<__half>(T * d), * x = s.get<__half>(r->n_slots * d);
        op_embed(dev, g->embed, r->ids, T, h);
        const glint_run_context ctx{ 0, r->state_len, r->group };
        for (const glint_block * b : g->blocks) {
            const uint64_t bd = b->kind == GLINT_BLOCK_CONV ? b->conv.q_in->cols : b->kind == GLINT_BLOCK_ATTENTION ? b->attn.q_in->cols : b->ffn.q_in->cols;
            if (bd != d) return fail(dev, "glint_graph_run: a block's width does not match the embedding");
            block_run(dev, b, &ctx, h, T, d);
        }
        op_gather(dev, h, r->slot_rows, r->n_slots, d, x);
        op_rmsnorm(dev, x, g->final_norm->f, g->eps, nullptr, x, r->n_slots, d);
        prof_report(dev, r->n_slots);
        op_head(dev, x, r->n_slots, d, g->embed, r->token_ids, r->n_head_tokens, out);
        return 0;
    })
}

}  // extern "C"
