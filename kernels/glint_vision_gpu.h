// ABI feature level 3 (glint_backend.h, final sections) as kernels in the CUDA dialect, shared by
// the HIP and CUDA backends: the six vision stages on either kind of buffer, and the float stages a
// vision tower uses on float32 buffers (linear, RMSNorm, add, SwiGLU, set-mask attention); and what an
// audio encoder adds (a strided depthwise convolution, SiLU, the causal stages on float32 buffers).
//
// A vision tower does not survive float16 buffers (docs/multimodal.md, section 9), so it runs in
// float32 buffers (glint_buffer_alloc_f32): float32 in device memory and in registers. Constants
// stay as these backends hold them, float16, which holds a file's bfloat16 exactly.
//
// The includer defines, before including this file:
//   GLV_HALF        the device's 16-bit float type (__half, _Float16)
//   GLV_H2F(h)      its value as float
//   GLV_F2H(f)      a float rounded to it
// Everything here is plain kernels (no vendor intrinsic, no library): one thread per value or per
// row, except the two products that carry a tower's time, which are tiled through shared memory.
#pragma once

#include <cstdint>

namespace glv {

// one element of either kind of buffer, as float
__device__ __forceinline__ float ld(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float ld(const GLV_HALF* p, int64_t i) { return GLV_H2F(p[i]); }
__device__ __forceinline__ void  st(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void  st(GLV_HALF* p, int64_t i, float v) { p[i] = GLV_F2H(v); }

// ---- the six level 3 stages; ES / ED / E: float (a float32 buffer) or GLV_HALF ----

// dst[rows[r]] = src[r]
template <class ES, class ED> __global__ void scatter_kernel(const ES* src, const int32_t* rows, ED* dst, int64_t n, int d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    const int64_t r = i / d, c = i - r * d;
    st(dst, (int64_t) rows[r] * d + c, ld(src, i));
}

// Layer normalisation; one thread a row. weight, bias float [d]. out may be x.
template <class E> __global__ void layernorm_kernel(const E* x, const float* w, const float* b, float eps, E* out, int64_t T, int d) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const int64_t base = t * d;
    // four running sums: the order of a wide float32 sum, not a chain of d additions
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 4 <= d; k += 4) { s0 += ld(x, base + k); s1 += ld(x, base + k + 1); s2 += ld(x, base + k + 2); s3 += ld(x, base + k + 3); }
    for (; k < d; ++k) s0 += ld(x, base + k);
    const float mean = ((s0 + s1) + (s2 + s3)) / (float) d;
    s0 = s1 = s2 = s3 = 0.0f;
    for (k = 0; k + 4 <= d; k += 4) {
        const float c0 = ld(x, base + k) - mean, c1 = ld(x, base + k + 1) - mean, c2 = ld(x, base + k + 2) - mean, c3 = ld(x, base + k + 3) - mean;
        s0 += c0 * c0; s1 += c1 * c1; s2 += c2 * c2; s3 += c3 * c3;
    }
    for (; k < d; ++k) { const float c = ld(x, base + k) - mean; s0 += c * c; }
    const float r = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float) d + eps);
    for (k = 0; k < d; ++k) st(out, base + k, w[k] * ((ld(x, base + k) - mean) * r) + b[k]);
}

// The exact GELU. out may be x.
template <class E> __global__ void gelu_kernel(const E* x, E* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = ld(x, i);
    st(out, i, v * 0.5f * (1.0f + erff(v * 0.70710678118654752440f)));
}

// The tanh form of the GELU. out may be x.
template <class E> __global__ void gelu_tanh_kernel(const E* x, E* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = ld(x, i);
    st(out, i, v * 0.5f * (1.0f + tanhf(0.79788456080286535588f * (v + 0.044715f * v * v * v))));
}

// The encoder section's glint_activate: v = x + bias, then kind (GLINT_ACT_*): 0 v, 1 max(v, 0),
// 2 gelu(v), 3 gelu(v[c]) * v[n + c] with n = d / 2. One thread a value; out may be x but for kind 3.
template <class E> __global__ void activate_kernel(const E* x, const float* bias, uint32_t kind, E* out, int64_t T, int d) {
    const int     n = kind == 3u ? d / 2 : d;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n) return;
    const int64_t r = i / n;
    const int     c = (int) (i - r * n);
    float v = ld(x, r * d + c) + (bias ? bias[c] : 0.0f);
    if (kind == 1u) v = v > 0.0f ? v : 0.0f;
    else if (kind >= 2u) v = v * 0.5f * (1.0f + erff(v * 0.70710678118654752440f));
    if (kind == 3u) v *= ld(x, r * d + n + c) + (bias ? bias[n + c] : 0.0f);
    st(out, i, v);
}

// out = x, value for value (a merge of rows is a reshape where rows are contiguous)
template <class E> __global__ void copy_kernel(const E* x, E* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}

// Gated depthwise 2-D convolution over one frame whose rows are in merge-block order.
// bcx [T, 3C] = B, C, X; kernel [C, KW * KW]: the float32 copy kf when the tensor has one, else kh.
template <class E>
__global__ void conv2d_gate_kernel(const E* bcx, const float* kf, const GLV_HALF* kh, E* out, int H, int W, int m, int C, int KW) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) H * W * C) return;
    const int r = (int) (i / C), c = (int) (i - (int64_t) r * C), wb = W / m, mm = m * m, blk = r / mm, in = r % mm;
    const int y = (blk / wb) * m + in / m, x = (blk % wb) * m + in % m, half = KW / 2;
    float s = 0.0f;
    for (int a = 0; a < KW; ++a) {
        const int yy = y + a - half;
        if (yy < 0 || yy >= H) continue;
        for (int b = 0; b < KW; ++b) {
            const int xx = x + b - half;
            if (xx < 0 || xx >= W) continue;
            const int64_t rr = (int64_t) ((yy / m) * wb + xx / m) * mm + (yy % m) * m + xx % m;
            const int64_t ki = (int64_t) c * KW * KW + a * KW + b;
            const float   kv = kf ? kf[ki] : GLV_H2F(kh[ki]);
            s += kv * (ld(bcx, rr * 3 * C + c) * ld(bcx, rr * 3 * C + 2 * C + c));
        }
    }
    st(out, i, ld(bcx, (int64_t) r * 3 * C + C + c) * s);
}

// Attention step 1 with a rotary embedding per image axis, in place; one thread a head vector.
// qn / kn: float [D] or null (that side is not normalised). inv: float [D / 4], the angle rates.
template <class E>
__global__ void attn_prepare_axial_kernel(E* qkv, const float* qn, const float* kn, const float* inv, const int32_t* pos_y, const int32_t* pos_x, float eps,
                                          int64_t T, int cols, int H, int Hk, int D) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (H + Hk)) return;
    const int64_t t = i / (H + Hk);
    const int     h = (int) (i - t * (H + Hk)), hd = D / 2, quarter = D / 4;
    const int64_t base = t * cols + (int64_t) h * D;
    const float*  w = h < H ? qn : kn;
    float r = 1.0f;
    if (w) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k = 0; k < D; k += 4) {
            const float a = ld(qkv, base + k), b = ld(qkv, base + k + 1), c = ld(qkv, base + k + 2), e = ld(qkv, base + k + 3);
            s0 += a * a; s1 += b * b; s2 += c * c; s3 += e * e;
        }
        r = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float) D + eps);
    }
    const float py = (float) pos_y[t], px = (float) pos_x[t];
    for (int k = 0; k < hd; ++k) {
        float a = ld(qkv, base + k), b = ld(qkv, base + k + hd);
        if (w) { a = w[k] * (a * r); b = w[k + hd] * (b * r); }
        const float ang = (k < quarter ? py : px) * inv[k < quarter ? k : k - quarter];
        const float c = cosf(ang), s = sinf(ang);
        st(qkv, base + k, a * c - b * s);
        st(qkv, base + k + hd, b * c + a * s);
    }
}

// Attention step 1 with several positions a row (glint_attention_prepare_axes), in place; one thread
// a head vector. qn and kn: float [D], or both null. inv [rope_dim / 2]: the angle rates; axis_of
// [rope_dim / 2]: the axis each pair turns by; pos [axes * T], one axis after another.
template <class E>
__global__ void attn_prepare_axes_kernel(E* qkv, const float* qn, const float* kn, const float* inv, const int32_t* axis_of, const int32_t* pos, float eps, int64_t T,
                                         int cols, int H, int Hk, int D, int rope_dim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (H + Hk)) return;
    const int64_t t = i / (H + Hk);
    const int     h = (int) (i - t * (H + Hk)), half = rope_dim / 2;
    const int64_t base = t * cols + (int64_t) h * D;
    const float*  w = h < H ? qn : kn;
    float r = 1.0f;
    if (w) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int k = 0;
        for (; k + 4 <= D; k += 4) {
            const float a = ld(qkv, base + k), b = ld(qkv, base + k + 1), c = ld(qkv, base + k + 2), e = ld(qkv, base + k + 3);
            s0 += a * a; s1 += b * b; s2 += c * c; s3 += e * e;
        }
        for (; k < D; ++k) { const float a = ld(qkv, base + k); s0 += a * a; }
        r = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float) D + eps);
        for (k = rope_dim; k < D; ++k) st(qkv, base + k, w[k] * (ld(qkv, base + k) * r));
    }
    for (int k = 0; k < half; ++k) {
        float a = ld(qkv, base + k), b = ld(qkv, base + k + half);
        if (w) { a = w[k] * (a * r); b = w[k + half] * (b * r); }
        const float ang = (float) pos[(int64_t) axis_of[k] * T + t] * inv[k];
        const float c = cosf(ang), s = sinf(ang);
        st(qkv, base + k, a * c - b * s);
        st(qkv, base + k + half, b * c + a * s);
    }
}

// ---- float32 buffers: the level 1 and 2 float stages a tower uses ----

// RMSNorm, one thread a row; weight float [d], optional residual. out may be x or res.
__global__ void rmsnorm32_kernel(const float* x, const float* w, float eps, const float* res, float* out, int64_t T, int d) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* v = x + t * d;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 4 <= d; k += 4) { s0 += v[k] * v[k]; s1 += v[k + 1] * v[k + 1]; s2 += v[k + 2] * v[k + 2]; s3 += v[k + 3] * v[k + 3]; }
    for (; k < d; ++k) s0 += v[k] * v[k];
    const float r = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float) d + eps);
    for (k = 0; k < d; ++k) {
        float y = w[k] * (v[k] * r);
        if (res) y += res[t * d + k];
        out[t * d + k] = y;
    }
}

__global__ void add32_kernel(const float* a, const float* b, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// ab [T, 2n] = a, b; out [T, n] = silu(a) * b
__global__ void swiglu32_kernel(const float* ab, float* out, int64_t T, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n) return;
    const int64_t t = i / n, c = i - t * n;
    const float a = ab[t * 2 * n + c], b = ab[t * 2 * n + n + c];
    out[i] = (a / (1.0f + expf(-a))) * b;
}

// out[t, o] = sum_k x[t, k] * w[o, k] (+ bias[o]).  x float32 [T, K], w fp16 [O, K], bias [O] as its
// float32 copy bf when the tensor has one, else its fp16 values bh, or neither; out float32 [T, O].
// A block of 256 threads owns 64 rows x 64 outputs, each thread a 4 x 4 piece of it in registers;
// K is walked 32 elements at a time through shared memory (the weights widened to float32 as they
// are loaded). Any shape. Launch with a grid of (ceil(O / 64), ceil(T / 64)) and 256 threads.
constexpr int LIN_TILE = 64, LIN_KC = 32;
__global__ void linear32_kernel(const float* __restrict__ x, const GLV_HALF* __restrict__ w, const float* __restrict__ bf, const GLV_HALF* __restrict__ bh,
                                float* __restrict__ out, int T, int K, int O) {
    __shared__ float xs[LIN_TILE * LIN_KC], ws[LIN_TILE * LIN_KC];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int o0 = blockIdx.x * LIN_TILE, r0 = blockIdx.y * LIN_TILE;
    float acc[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += LIN_KC) {
#pragma unroll
        for (int e = 0; e < LIN_TILE * LIN_KC / 256; ++e) {
            const int idx = tid + e * 256, rr = idx / LIN_KC, kk = idx % LIN_KC;
            const bool in_k = k0 + kk < K;
            xs[idx] = (in_k && r0 + rr < T) ? x[(int64_t) (r0 + rr) * K + k0 + kk] : 0.0f;
            ws[idx] = (in_k && o0 + rr < O) ? GLV_H2F(w[(int64_t) (o0 + rr) * K + k0 + kk]) : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < LIN_KC; ++kk) {
            float xa[4], wb[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) { xa[a] = xs[(ty * 4 + a) * LIN_KC + kk]; wb[a] = ws[(tx * 4 + a) * LIN_KC + kk]; }
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) acc[a][b] += xa[a] * wb[b];
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int r = r0 + ty * 4 + a;
        if (r >= T) continue;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int o = o0 + tx * 4 + b;
            if (o < O) out[(int64_t) r * O + o] = acc[a][b] + (bf ? bf[o] : bh ? GLV_H2F(bh[o]) : 0.0f);
        }
    }
}

// c[i * ldc + j] = sum_k a[i * lda + k] * B(j, k), i < M, j < N, k < K, all float32; B(j, k) is
// b[j * ldb + k] when bt (a product of rows with rows) and b[k * ldb + j] otherwise (the plain
// matrix product). The tiles of linear32_kernel. Launch with a grid of (ceil(N / 64), ceil(M / 64))
// and 256 threads.
__global__ void gemm32_kernel(const float* __restrict__ a, int64_t lda, const float* __restrict__ b, int64_t ldb, int bt, float* __restrict__ c, int64_t ldc, int M,
                              int N, int K) {
    __shared__ float xs[LIN_TILE * LIN_KC], ws[LIN_TILE * LIN_KC];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int o0 = blockIdx.x * LIN_TILE, r0 = blockIdx.y * LIN_TILE;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += LIN_KC) {
#pragma unroll
        for (int e = 0; e < LIN_TILE * LIN_KC / 256; ++e) {
            const int idx = tid + e * 256, rr = idx / LIN_KC, kk = idx % LIN_KC;
            const bool in_k = k0 + kk < K;
            xs[idx] = (in_k && r0 + rr < M) ? a[(int64_t) (r0 + rr) * lda + k0 + kk] : 0.0f;
            ws[idx] = (in_k && o0 + rr < N) ? (bt ? b[(int64_t) (o0 + rr) * ldb + k0 + kk] : b[(int64_t) (k0 + kk) * ldb + o0 + rr]) : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < LIN_KC; ++kk) {
            float xa[4], wb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { xa[i] = xs[(ty * 4 + i) * LIN_KC + kk]; wb[i] = ws[(tx * 4 + i) * LIN_KC + kk]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += xa[i] * wb[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty * 4 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o = o0 + tx * 4 + j;
            if (o < N) c[(int64_t) r * ldc + o] = acc[i][j];
        }
    }
}

// Attention under the set mask over float32 buffers is three steps a head (the caller's loop):
// the scores of a range of query rows against every key (gemm32_kernel, rows with rows), this
// kernel, and the weighted sum of the values (gemm32_kernel, the plain product).
// s [n, T]: row r holds the scores of query q0 + r. In place, each row becomes
// softmax(scale * s) over the keys the query sees: query i sees key j iff i < state_len or
// j < state_len or group[i] == group[j]; the others get 0. One block of 256 threads a row.
__global__ __launch_bounds__(256) void softmax32_kernel(float* __restrict__ s, const int32_t* __restrict__ group, int T, int q0, int state_len, float scale) {
    __shared__ float red[256];
    const int tid = threadIdx.x, i = q0 + (int) blockIdx.x;
    float* const r = s + (int64_t) blockIdx.x * T;
    const int  gi = group[i];
    const bool all = i < state_len;
    float m = -1e30f;
    for (int j = tid; j < T; j += 256)
        if (all || j < state_len || group[j] == gi) m = fmaxf(m, r[j] * scale);
    red[tid] = m;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) red[tid] = fmaxf(red[tid], red[tid + w]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float l = 0.0f;
    for (int j = tid; j < T; j += 256) {
        const float p = (all || j < state_len || group[j] == gi) ? expf(r[j] * scale - m) : 0.0f;
        r[j] = p;
        l += p;
    }
    red[tid] = l;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        __syncthreads();
    }
    const float f = red[0] > 0.0f ? 1.0f / red[0] : 0.0f;
    for (int j = tid; j < T; j += 256) r[j] *= f;
}

// ---- audio encoders (glint_backend.h, "Audio encoders"): two stages on either kind of buffer, and
// the three causal stages on float32 buffers (GLINT_FEATURE_CAUSAL_F32) ----

// Depthwise K x K convolution with a stride and a bias over a grid in raster order; one thread a
// value. kernel [C, K * K]: the float32 copy kf when the tensor has one, else kh; bias float [C].
template <class E>
__global__ void conv2d_depthwise_kernel(const E* x, const float* kf, const GLV_HALF* kh, const float* bias, E* out, int H, int W, int stride, int C, int K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int     ow = (W + stride - 1) / stride, oh = (H + stride - 1) / stride, half = K / 2;
    if (i >= (int64_t) oh * ow * C) return;
    const int64_t p = i / C;
    const int     c = (int) (i - p * C), y = (int) (p / ow) * stride - half, xx = (int) (p % ow) * stride - half;
    float s = 0.0f;
    for (int a = 0; a < K; ++a) {
        if (y + a < 0 || y + a >= H) continue;
        for (int b = 0; b < K; ++b) {
            if (xx + b < 0 || xx + b >= W) continue;
            const int64_t ki = (int64_t) c * K * K + a * K + b;
            s += (kf ? kf[ki] : GLV_H2F(kh[ki])) * ld(x, ((int64_t) (y + a) * W + xx + b) * C + c);
        }
    }
    st(out, i, s + bias[c]);
}

// silu(x) = x * sigmoid(x). out may be x.
template <class E> __global__ void silu_kernel(const E* x, E* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = ld(x, i);
    st(out, i, v / (1.0f + expf(-v)));
}

// The gated causal convolution: out = B * conv(C * X), bcx [T, 3d] = B, C, X, kernel float [d, K]
// oldest tap first, rows before the first contribute 0. One thread a value.
__global__ void conv_gate32_kernel(const float* bcx, const float* kernel, float* out, int64_t T, int d, int K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * d) return;
    const int64_t t = i / d, c = i - t * d;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int64_t r = t - (K - 1) + k;
        if (r >= 0) s += kernel[c * K + k] * (bcx[r * 3 * d + c] * bcx[r * 3 * d + 2 * d + c]);
    }
    out[i] = bcx[t * 3 * d + d + c] * s;
}

// Attention step 1 in place: RMS-normalise each Q and K head and rotate it by its row (pos0 + t).
// inv: float [D / 2], the angle rates. One thread a head vector.
__global__ void attn_prepare32_kernel(float* qkv, const float* qn, const float* kn, const float* inv, float pos0, float eps, int64_t T, int cols, int H, int Hk,
                                      int D) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (H + Hk)) return;
    const int64_t t = i / (H + Hk);
    const int     h = (int) (i - t * (H + Hk)), hd = D / 2;
    float* const  v = qkv + t * cols + (int64_t) h * D;
    const float*  w = h < H ? qn : kn;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = 0; k < D; k += 2) { s0 += v[k] * v[k]; s1 += v[k + 1] * v[k + 1]; }
    const float r = 1.0f / sqrtf((s0 + s1) / (float) D + eps), pos = pos0 + (float) t;
    for (int k = 0; k < hd; ++k) {
        const float a = w[k] * (v[k] * r), b = w[k + hd] * (v[k + hd] * r), ang = pos * inv[k];
        const float c = cosf(ang), s = sinf(ang);
        v[k] = a * c - b * s;
        v[k + hd] = b * c + a * s;
    }
}

// Causal attention within a window: query i sees keys i - window < j <= i. One thread a query and
// head, over at most `window` keys: a softmax kept relative to the largest score so far, so the
// scores are computed once. For short windows (a speech encoder's 32); D <= WIN_MAX_D.
constexpr int WIN_MAX_D = 256;
__global__ void attn_window32_kernel(const float* __restrict__ qkv, float* __restrict__ out, int64_t q0, int64_t nq, int cols, int H, int Hk, int D, uint32_t window) {
    const int64_t n = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nq * H) return;
    const int64_t i = q0 + n / H, lo = i + 1 > (int64_t) window ? i + 1 - (int64_t) window : 0;
    const int     h = (int) (n % H), kv = h / (H / Hk);
    const float*  q = qkv + i * cols + (int64_t) h * D;
    const float   scale = 1.0f / sqrtf((float) D);
    float acc[WIN_MAX_D];
    for (int d = 0; d < D; ++d) acc[d] = 0.0f;
    float top = 0.0f, sum = 0.0f;
    for (int64_t j = lo; j <= i; ++j) {
        const float* k = qkv + j * cols + (int64_t) (H + kv) * D;
        const float* v = k + (int64_t) Hk * D;
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += q[d] * k[d];
        s *= scale;
        if (j == lo) top = s;
        if (s > top) {
            const float f = expf(top - s);
            for (int d = 0; d < D; ++d) acc[d] *= f;
            sum *= f;
            top = s;
        }
        const float e = expf(s - top);
        sum += e;
        for (int d = 0; d < D; ++d) acc[d] += e * v[d];
    }
    float* const o = out + i * (int64_t) H * D + (int64_t) h * D;
    for (int d = 0; d < D; ++d) o[d] = acc[d] / sum;
}

}  // namespace glv
