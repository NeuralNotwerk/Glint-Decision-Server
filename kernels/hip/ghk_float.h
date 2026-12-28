// ghk_float.h: everything around the integer product, for AMD RDNA4 (gfx12, wave32).
// Float buffers are fp16, row-major [rows][cols]; arithmetic is fp32 in registers.
//
//   quantize_kernel   sign flip, Hadamard-128, row rms, round half even, clamp, packed codes.
//                     A wave holds one 128-block as 32 lanes x 4 values; the two inner butterfly
//                     stages are inside a lane and the five outer ones are lane exchanges.
//   quantize_e4m3_kernel  float codes: the row's largest magnitude, then one E4M3 byte a value.
//   attn_kernel       attention as two fp16 WMMA products with the softmax streamed in registers
//                     between them (see the comment at the kernel).
//   the rest          simple kernels, one thread per element or per row.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#define GLF_FN __host__ __device__ inline
#include "../glint_float8.h"

namespace ghk {

typedef _Float16 h4v __attribute__((ext_vector_type(4)));
typedef _Float16 h8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));

constexpr float kHScale = 0.088388347648318441f;  // 1 / sqrt(128)
constexpr float kNegInf = -__builtin_inff();

// The value another lane of this wave holds.
__device__ __forceinline__ float lane_get(float v, uint32_t src_lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((int) (src_lane * 4u), __builtin_bit_cast(int, v)));
}

// 1 / (1 + e^-x) through the base-2 exponential instruction
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __builtin_exp2f(-1.4426950408889634f * x)); }

// Sum of 256 per-thread partials through LDS (every thread gets the same total).
__device__ __forceinline__ float block_sum(float* s, float mine) {
    s[threadIdx.x] = mine;
    __syncthreads();
    float p[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint32_t i = 0; i < 256u; i += 8u)
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) p[j] += s[i + j];
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// ---- quantizer ---------------------------------------------------------------------------------
// One block (8 waves) a row. x' = H128(signs * x) per 128 columns, step = alpha * max(rms(x'), 1e-12),
// code = clamp(round_half_even(x' / step)). The rotation is computed twice (once for the rms, once
// for the codes) so nothing is kept between the passes.
// codes: [T][a_ld] bytes; BITS 8: one code a byte, BITS 4: two a byte, low nibble first.
template <int BITS>
__global__ __launch_bounds__(256) void quantize_kernel(const _Float16* __restrict__ X, const int8_t* __restrict__ signs, float alpha,
                                                       uint8_t* __restrict__ codes, float* __restrict__ step, uint32_t d, uint32_t a_ld) {
    __shared__ float s_ss[256];
    const uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / 32u);
    const uint32_t nb = d / 128u;
    const _Float16* const xr = X + (size_t) row * d;
    auto rot = [&](uint32_t b, float (&v)[4]) {
        const uint32_t e = b * 128u + lane * 4u;
        h4v x;
        __builtin_memcpy(&x, xr + e, 8);
        uint32_t sg;
        __builtin_memcpy(&sg, signs + e, 4);
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) v[i] = ((sg >> (8u * i + 7u)) & 1u) ? -(float) x[i] : (float) x[i];
        const float a = v[0] + v[1], bb = v[0] - v[1], c = v[2] + v[3], dd = v[2] - v[3];
        v[0] = a + c; v[1] = bb + dd; v[2] = a - c; v[3] = bb - dd;
#pragma unroll
        for (uint32_t s = 1; s < 32u; s <<= 1)
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                const float p = lane_get(v[i], lane ^ s);
                v[i] = (lane & s) ? p - v[i] : v[i] + p;
            }
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) v[i] *= kHScale;
    };
    float ss = 0.0f;
    for (uint32_t b = wave; b < nb; b += 8u) {
        float v[4];
        rot(b, v);
        ss += (v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]);
    }
    const float total = block_sum(s_ss, ss);
    const float rms = max(sqrtf(total / (float) d), 1e-12f);
    const float st = alpha * rms;
    if (tid == 0) step[row] = st;
    const float lo = -(float) (1 << (BITS - 1)), hi = (float) ((1 << (BITS - 1)) - 1);
    uint8_t* const cr = codes + (size_t) row * a_ld;
    for (uint32_t b = wave; b < nb; b += 8u) {
        float v[4];
        rot(b, v);
        uint32_t q[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) q[i] = (uint32_t) (int) min(hi, max(lo, __builtin_rintf(v[i] / st)));
        if constexpr (BITS == 8) {
            const uint32_t w = (q[0] & 255u) | ((q[1] & 255u) << 8) | ((q[2] & 255u) << 16) | (q[3] << 24);
            __builtin_memcpy(cr + b * 128u + lane * 4u, &w, 4);
        } else {
            const uint16_t w = (uint16_t) ((q[0] & 15u) | ((q[1] & 15u) << 4) | ((q[2] & 15u) << 8) | ((q[3] & 15u) << 12));
            __builtin_memcpy(cr + b * 64u + lane * 2u, &w, 2);
        }
    }
}

// ---- quantizer to E4M3 (float codes) ------------------------------------------------------------
// One block a row, no rotation: step = max(max|x|, 1e-12) / 448, code = the E4M3 value nearest to x / step.
// A thread takes four neighbouring columns at a time (the width is a multiple of 4).
__global__ __launch_bounds__(256) void quantize_e4m3_kernel(const _Float16* __restrict__ X, uint8_t* __restrict__ codes, float* __restrict__ step,
                                                            uint32_t d, uint32_t a_ld) {
    __shared__ float s_mx[256];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const _Float16* const xr = X + (size_t) row * d;
    float m = 0.0f;
    for (uint32_t k = tid * 4u; k < d; k += 1024u) {
        h4v x;
        __builtin_memcpy(&x, xr + k, 8);
        m = max(m, max(max(fabsf((float) x[0]), fabsf((float) x[1])), max(fabsf((float) x[2]), fabsf((float) x[3]))));
    }
    s_mx[tid] = m;
    __syncthreads();
    m = 0.0f;
    for (uint32_t i = 0; i < 256u; i += 4u) m = max(m, max(max(s_mx[i], s_mx[i + 1]), max(s_mx[i + 2], s_mx[i + 3])));
    const float st = max(m, 1e-12f) / glf::E4M3_MAX;
    if (tid == 0) step[row] = st;
    uint8_t* const cr = codes + (size_t) row * a_ld;
    for (uint32_t k = tid * 4u; k < d; k += 1024u) {
        h4v x;
        __builtin_memcpy(&x, xr + k, 8);
        uint32_t w = 0;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) w |= (uint32_t) glf::e4m3_code((float) x[i] / st) << (8u * i);
        __builtin_memcpy(cr + k, &w, 4);
    }
}

// ---- option inputs=float16: the inputs of float codes as fp16 values, x / step, without the step to E4M3 or NVFP4 ----
// step = max(max|x|, 1e-12) / 448. codes: [T][a_ld bytes] of fp16, what the fp16 product reads.
__global__ __launch_bounds__(256) void quantize_half_kernel(const _Float16* __restrict__ X, uint8_t* __restrict__ codes, float* __restrict__ step,
                                                            uint32_t d, uint32_t a_ld) {
    __shared__ float s_mx[256];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const _Float16* const xr = X + (size_t) row * d;
    float m = 0.0f;
    for (uint32_t k = tid * 4u; k < d; k += 1024u) {
        h4v x;
        __builtin_memcpy(&x, xr + k, 8);
        m = max(m, max(max(fabsf((float) x[0]), fabsf((float) x[1])), max(fabsf((float) x[2]), fabsf((float) x[3]))));
    }
    s_mx[tid] = m;
    __syncthreads();
    m = 0.0f;
    for (uint32_t i = 0; i < 256u; i += 4u) m = max(m, max(max(s_mx[i], s_mx[i + 1]), max(s_mx[i + 2], s_mx[i + 3])));
    const float st = max(m, 1e-12f) / glf::E4M3_MAX;
    if (tid == 0) step[row] = st;
    _Float16* const cr = (_Float16*) (codes + (size_t) row * a_ld);
    for (uint32_t k = tid * 4u; k < d; k += 1024u) {
        h4v x;
        __builtin_memcpy(&x, xr + k, 8);
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) x[i] = (_Float16) ((float) x[i] / st);
        __builtin_memcpy(cr + k, &x, 8);
    }
}

// ---- quantizer to NVFP4 (glint_backend.h, "Float codes") -----------------------------------------
// One block a row, one block of 16 inputs a thread and pass. codes: the fp16 values the codes stand for, [T][a_ld bytes];
// scales: the block scale bytes [T][d / 16], from which the codes themselves can be read back. d is a multiple of 16.
__global__ __launch_bounds__(256) void quantize_nvfp4_kernel(const _Float16* __restrict__ X, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                             float* __restrict__ step, uint32_t d, uint32_t a_ld) {
    __shared__ float s_mx[256];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const _Float16* const xr = X + (size_t) row * d;
    auto load = [&](uint32_t k, h8v (&x)[2]) { __builtin_memcpy(x, xr + k, 32); };
    auto top = [&](const h8v (&x)[2]) {
        float m = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) m = max(m, fabsf((float) x[i / 8][i % 8]));
        return m;
    };
    float m = 0.0f;
    h8v x[2];
    for (uint32_t k = tid * 16u; k < d; k += 4096u) { load(k, x); m = max(m, top(x)); }
    s_mx[tid] = m;
    __syncthreads();
    m = 0.0f;
    for (uint32_t i = 0; i < 256u; i += 4u) m = max(m, max(max(s_mx[i], s_mx[i + 1]), max(s_mx[i + 2], s_mx[i + 3])));
    const float st = glf::nvfp4_step(m);
    if (tid == 0) step[row] = st;
    _Float16* const cr = (_Float16*) (codes + (size_t) row * a_ld);
    for (uint32_t k = tid * 16u; k < d; k += 4096u) {
        load(k, x);
        const uint8_t s = glf::nvfp4_block(top(x), st);
        const float sv = glf::e4m3_value(s), unit = st * sv;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) x[i / 8][i % 8] = (_Float16) (glf::e2m1_value(glf::e2m1_code((float) x[i / 8][i % 8] / unit)) * sv);
        __builtin_memcpy(cr + k, x, 32);
        scales[(size_t) row * (d / 16u) + k / 16u] = s;
    }
}

// ---- RMSNorm (+ residual) ----------------------------------------------------------------------
// One block a row; a thread takes 8 columns a step (W8: the width is a multiple of 8) or one.
// O may alias X or R.
template <bool W8>
__global__ __launch_bounds__(256) void rmsnorm_kernel(const _Float16* X, const float* __restrict__ w, float eps, const _Float16* R,
                                                      _Float16* O, uint32_t d) {
    __shared__ float s_ss[256];
    const size_t   base = (size_t) blockIdx.x * d;
    const uint32_t tid = threadIdx.x;
    float ss = 0.0f;
    if constexpr (W8) {
        for (uint32_t k = tid * 8u; k < d; k += 2048u) {
            h8v x;
            __builtin_memcpy(&x, X + base + k, 16);
            float p[8];
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) { const float v = (float) x[j]; p[j] = v * v; }
            ss += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        }
    } else {
        for (uint32_t k = tid; k < d; k += 256u) {
            const float x = (float) X[base + k];
            ss += x * x;
        }
    }
    const float total = block_sum(s_ss, ss);
    const float r = 1.0f / sqrtf(total / (float) d + eps);
    if constexpr (W8) {
        for (uint32_t k = tid * 8u; k < d; k += 2048u) {
            h8v x, res, o;
            __builtin_memcpy(&x, X + base + k, 16);
            if (R) __builtin_memcpy(&res, R + base + k, 16);
            const float4 w0 = *(const float4*) (w + k), w1 = *(const float4*) (w + k + 4);
            const float  ww[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                float v = ww[j] * ((float) x[j] * r);
                if (R) v += (float) res[j];
                o[j] = (_Float16) v;
            }
            __builtin_memcpy(O + base + k, &o, 16);
        }
    } else {
        for (uint32_t k = tid; k < d; k += 256u) {
            float v = w[k] * ((float) X[base + k] * r);
            if (R) v += (float) R[base + k];
            O[base + k] = (_Float16) v;
        }
    }
}

// ---- elementwise -------------------------------------------------------------------------------
__global__ void swiglu_kernel(const _Float16* __restrict__ AB, _Float16* __restrict__ O, uint32_t T, uint32_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * n) return;
    const size_t t = idx / n, k = idx % n;
    const float a = (float) AB[t * 2u * n + k], b = (float) AB[t * 2u * n + n + k];
    O[idx] = (_Float16) ((a * sigmoid(a)) * b);
}

// bcx [T][3C] = B, C, X; kernel [C][K] f32; out[t][c] = C * sum_i kernel[c][i] * (B * X)[t - (K-1) + i][c]
__global__ void conv_gate_kernel(const _Float16* __restrict__ bcx, const float* __restrict__ kernel, _Float16* __restrict__ O, uint32_t T,
                                 uint32_t C, uint32_t K) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * C) return;
    const uint32_t t = (uint32_t) (idx / C), c = (uint32_t) (idx % C);
    float s = 0.0f;
    for (uint32_t i = 0; i < K; ++i) {
        const int64_t src = (int64_t) t - (int64_t) (K - 1u) + (int64_t) i;
        if (src < 0) continue;
        const _Float16* r = bcx + (size_t) src * 3u * C;
        s += kernel[(size_t) c * K + i] * ((float) r[c] * (float) r[2u * C + c]);
    }
    O[idx] = (_Float16) (s * (float) bcx[(size_t) t * 3u * C + C + c]);
}

// The same over a branched sequence (glint_conv_gate_branch): a tap reads the row so many steps back
// along the row's own chain, pred [T] being the row before each row (-1: none). Taps add up in the
// order above, so a chain gives the same bits either way.
__global__ void conv_gate_branch_kernel(const _Float16* __restrict__ bcx, const float* __restrict__ kernel, const int32_t* __restrict__ pred,
                                        _Float16* __restrict__ O, uint32_t T, uint32_t C, uint32_t K) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * C) return;
    const uint32_t t = (uint32_t) (idx / C), c = (uint32_t) (idx % C);
    float s = 0.0f;
    for (uint32_t i = 0; i < K; ++i) {
        int32_t src = (int32_t) t;
        for (uint32_t back = K - 1u - i; back > 0 && src >= 0; --back) src = pred[src];
        if (src < 0) continue;
        const _Float16* r = bcx + (size_t) src * 3u * C;
        s += kernel[(size_t) c * K + i] * ((float) r[c] * (float) r[2u * C + c]);
    }
    O[idx] = (_Float16) (s * (float) bcx[(size_t) t * 3u * C + C + c]);
}

// out[r] = table[ids[r]]
__global__ void rows_kernel(const _Float16* __restrict__ table, const int32_t* __restrict__ ids, _Float16* __restrict__ O, uint32_t n,
                            uint32_t d) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * d) return;
    const size_t r = idx / d, k = idx % d;
    O[idx] = table[(size_t) ids[r] * d + k];
}

__device__ __forceinline__ float dot_h(const _Float16* __restrict__ a, const _Float16* __restrict__ b, uint32_t d) {
    float p[4] = { 0, 0, 0, 0 };
    uint32_t k = 0;
    for (; k + 4u <= d; k += 4u)
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) p[j] += (float) a[k + j] * (float) b[k + j];
    float s = (p[0] + p[1]) + (p[2] + p[3]);
    for (; k < d; ++k) s += (float) a[k] * (float) b[k];
    return s;
}

// out [T][O] = x [T][d] @ w[O][d]^T (+ bias [O] when given)
__global__ void linear_kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ W, const float* __restrict__ bias,
                              _Float16* __restrict__ Y, uint32_t T, uint32_t d, uint32_t O) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * O) return;
    const size_t t = idx / O, o = idx % O;
    Y[idx] = (_Float16) (dot_h(X + t * d, W + o * d, d) + (bias ? bias[o] : 0.0f));
}

// out[r * nt + j] = dot(x[r], table[tok[j]])   (float32 out)
__global__ void head_kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ table, const int32_t* __restrict__ tok,
                            float* __restrict__ Y, uint32_t n, uint32_t nt, uint32_t d) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * nt) return;
    const size_t r = idx / nt, j = idx % nt;
    Y[idx] = dot_h(X + r * d, table + (size_t) tok[j] * d, d);
}

// ---- attention, step 1: per-head RMSNorm of Q and K, then RoPE ----------------------------------
// One thread per (row, head) over the H + Hk normalised heads. The first rope_dim elements of a head
// turn in pairs (i, i + rope_dim / 2) by pos * inv[i]; inv [rope_dim / 2] (0 = no turn). pos is
// positions[t], or pos0 + t when positions is NULL. qn and kn NULL: rotated without being normalised.
__global__ void attn_prepare_kernel(_Float16* qkv, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ inv,
                                    const int32_t* __restrict__ positions, float pos0, float eps, uint32_t T, uint32_t cols, uint32_t H,
                                    uint32_t Hk, uint32_t D, uint32_t rope_dim) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nh = H + Hk;
    if (idx >= (size_t) T * nh) return;
    const uint32_t t = (uint32_t) (idx / nh), h = (uint32_t) (idx % nh), half = rope_dim / 2u;
    _Float16* v = qkv + (size_t) t * cols + (size_t) h * D;
    const float* w = h < H ? qn : kn;
    const float pos = positions ? (float) positions[t] : pos0 + (float) t;
    if (!w) {  // no norms: the rotation alone
        for (uint32_t i = 0; i < half; ++i) {
            const float a = (float) v[i], b = (float) v[i + half], ang = pos * inv[i], c = cosf(ang), s = sinf(ang);
            v[i] = (_Float16) (a * c - b * s);
            v[i + half] = (_Float16) (b * c + a * s);
        }
        return;
    }
    float p[4] = { 0, 0, 0, 0 };
    for (uint32_t k = 0; k < D; ++k) {
        const float x = (float) v[k];
        p[k & 3u] += x * x;
    }
    const float r = 1.0f / sqrtf(((p[0] + p[1]) + (p[2] + p[3])) / (float) D + eps);
    for (uint32_t i = 0; i < half; ++i) {
        const float a = w[i] * ((float) v[i] * r), b = w[i + half] * ((float) v[i + half] * r);
        const float ang = pos * inv[i], c = cosf(ang), s = sinf(ang);
        v[i] = (_Float16) (a * c - b * s);
        v[i + half] = (_Float16) (b * c + a * s);
    }
    for (uint32_t k = rope_dim; k < D; ++k) v[k] = (_Float16) (w[k] * ((float) v[k] * r));
}

// The same, one block a row, for at most 256 heads and 256 angle pairs: the row's cos / sin are
// computed once and shared by its heads through LDS (the trigonometry is most of the work).
__global__ __launch_bounds__(256) void attn_prepare_row_kernel(_Float16* qkv, const float* __restrict__ qn, const float* __restrict__ kn,
                                                               const float* __restrict__ inv, const int32_t* __restrict__ positions, float pos0,
                                                               float eps, uint32_t cols, uint32_t H, uint32_t Hk, uint32_t D, uint32_t rope_dim) {
    __shared__ float s_r[256], s_c[256], s_s[256];
    const uint32_t t = blockIdx.x, tid = threadIdx.x, nh = H + Hk, half = rope_dim / 2u;
    _Float16* const row = qkv + (size_t) t * cols;
    if (tid < nh && qn) {
        const _Float16* v = row + (size_t) tid * D;
        float p[4] = { 0, 0, 0, 0 };
        for (uint32_t k = 0; k < D; ++k) {
            const float x = (float) v[k];
            p[k & 3u] += x * x;
        }
        s_r[tid] = 1.0f / sqrtf(((p[0] + p[1]) + (p[2] + p[3])) / (float) D + eps);
    }
    if (tid < half) {
        const float ang = (positions ? (float) positions[t] : pos0 + (float) t) * inv[tid];
        s_c[tid] = cosf(ang);
        s_s[tid] = sinf(ang);
    }
    __syncthreads();
    for (uint32_t p = tid; p < nh * half; p += 256u) {
        const uint32_t h = p / half, i = p % half;
        _Float16* v = row + (size_t) h * D;
        const float* w = h < H ? qn : kn;
        const float r = qn ? s_r[h] : 1.0f;
        const float a = qn ? w[i] * ((float) v[i] * r) : (float) v[i], b = qn ? w[i + half] * ((float) v[i + half] * r) : (float) v[i + half];
        v[i] = (_Float16) (a * s_c[i] - b * s_s[i]);
        v[i + half] = (_Float16) (b * s_c[i] + a * s_s[i]);
    }
    if (!qn) return;
    const uint32_t tail = D - rope_dim;
    for (uint32_t p = tid; p < nh * tail; p += 256u) {
        const uint32_t h = p / tail, k = rope_dim + p % tail;
        _Float16* v = row + (size_t) h * D;
        v[k] = (_Float16) ((h < H ? qn : kn)[k] * ((float) v[k] * s_r[h]));
    }
}

// Attention, step 1, without norms (glint_attention_prepare_table): one block a row, for at most 256
// pairs. The first `half` threads compute the row's cos / sin once for all its heads; every Q and K
// head vector is rotated in pairs (i, i + half), and Q scaled by 1 + beta ln(1 + floor(p / span)).
// p is positions[t], or pos0 + t when positions is NULL; angles are float32.
__global__ __launch_bounds__(256) void attn_prepare_table_kernel(_Float16* qkv, const float* __restrict__ inv, const int32_t* __restrict__ positions,
                                                                 uint32_t pos0, float span, float beta, uint32_t cols, uint32_t H, uint32_t Hk,
                                                                 uint32_t half) {
    __shared__ float s_c[256], s_s[256];
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    const float pos = positions ? (float) positions[t] : (float) (pos0 + t);
    if (tid < half) {
        const float ang = pos * inv[tid];
        s_c[tid] = cosf(ang);
        s_s[tid] = sinf(ang);
    }
    __syncthreads();
    const float qs = span > 0.0f ? 1.0f + beta * logf(1.0f + floorf(pos / span)) : 1.0f;
    _Float16* const row = qkv + (size_t) t * cols;
    for (uint32_t p = tid; p < (H + Hk) * half; p += 256u) {
        const uint32_t h = p / half, i = p % half;
        _Float16* v = row + (size_t) h * 2u * half;
        const float f = h < H ? qs : 1.0f, a = (float) v[i], b = (float) v[i + half];
        v[i] = (_Float16) ((a * s_c[i] - b * s_s[i]) * f);
        v[i + half] = (_Float16) ((b * s_c[i] + a * s_s[i]) * f);
    }
}

// ---- attention, step 2 -------------------------------------------------------------------------
// K and V of every key/value head, laid out per block of 16 keys as WMMA operands:
//   kf[g][kb][s][lane][8] = K[g][key kb*16 + (lane & 15)][dim s*16 + (lane >> 4)*8 + j]    (an A operand)
//   vf[g][kb][s][lane][8] = V[g][key kb*16 + (lane >> 4)*8 + j][dim s*16 + (lane & 15)]    (a B operand)
// Keys past T are zero (and masked). One thread per (g, kb, s, lane).
__global__ void attn_pack_kernel(const _Float16* __restrict__ qkv, _Float16* __restrict__ kf, _Float16* __restrict__ vf, uint32_t T,
                                 uint32_t cols, uint32_t H, uint32_t Hk, uint32_t D, uint32_t nb) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ns = D / 16u;
    if (idx >= (size_t) Hk * nb * ns * 32u) return;
    const uint32_t lane = (uint32_t) (idx % 32u), s = (uint32_t) ((idx / 32u) % ns), kb = (uint32_t) ((idx / (32u * ns)) % nb),
                   g = (uint32_t) (idx / ((size_t) 32u * ns * nb));
    const uint32_t c = lane & 15u, hh = lane >> 4;
    h8v k, v;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) { k[j] = (_Float16) 0.0f; v[j] = (_Float16) 0.0f; }
    const uint32_t key = kb * 16u + c;
    if (key < T) __builtin_memcpy(&k, qkv + (size_t) key * cols + (size_t) (H + g) * D + s * 16u + hh * 8u, 16);
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t kj = kb * 16u + hh * 8u + j;
        if (kj < T) v[j] = qkv[(size_t) kj * cols + (size_t) (H + Hk + g) * D + s * 16u + c];
    }
    __builtin_memcpy(kf + idx * 8u, &k, 16);
    __builtin_memcpy(vf + idx * 8u, &v, 16);
}

struct AttnArgs {
    const _Float16* qkv;   // [T][cols], prepared
    const _Float16* kf;    // packed keys
    const _Float16* vf;    // packed values
    const _Float16* gate;  // [T][H] logits, or NULL
    _Float16*       out;   // [T][H * D]
    const int32_t*  group; // [nb * 16] (set, branch and near masks); then the first row of each row's run of one id
                           // and one past its last, [nb * 16] each (read by the near mask)
    uint32_t T, cols, H, Hk, D, q0, nq, nb;
    uint32_t mask, window, state_len;  // mask: 0 window (also causal: a window of T), 1 set, 2 branch (window = all ones), 3 near
    float    sscale;       // log2(e) / sqrt(D): scores are kept as base-2 exponents
};

__device__ __forceinline__ bool attn_allowed(const AttnArgs& a, uint32_t i, uint32_t j, int gi) {
    if (j >= a.T) return false;
    if (a.mask == 1u) return i < a.state_len || j < a.state_len || gi == a.group[j];
    if (a.mask == 2u) return j <= i && (j < a.state_len || gi == a.group[j]);
    if (a.mask == 3u) return gi == a.group[j] && (i > j ? i - j : j - i) <= a.window;
    return j <= i && i - j < a.window;
}

// One wave owns 16 query rows of one head and walks the key blocks. With lane l, c = l % 16,
// h = l / 16 (the fragment map in ghk_gemm.h, which the fp16 form shares):
//   scores   S = K Q^T: A = 16 keys x 16 dims (packed kf), B = 16 dims x 16 queries (rows of qkv as
//            they lie). Slot j of lane l is S[key h*8 + j][query c].
//   softmax  streamed: m = running maximum per query (lanes c and c + 16 hold the same query and
//            keep the same m), P = 2^(S - m), l = running sum. When a maximum rises the sums so far
//            are scaled down by 2^(old - new); that is rare after the first blocks, so it is one
//            wave-uniform branch.
//   values   O = P V: P's slots are already an A operand (query c, keys h*8 + j), so it goes from
//            registers straight into the second product with V (packed vf) as B. Slot j of lane l
//            in dim tile s is O[query h*8 + j][dim s*16 + c].
// Nothing proportional to T * T is stored. Blocks no query of the wave can see are skipped for the
// window mask; the set mask is tested per element only in blocks that are not wholly visible.
template <int NS>
__global__ __launch_bounds__(256) void attn_kernel(AttnArgs a) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, c = lane & 15u, hh = lane >> 4;
    const uint32_t wid = __builtin_amdgcn_readfirstlane(blockIdx.x * 8u + tid / 32u);
    const uint32_t nqt = (a.nq + 15u) / 16u;
    if (wid >= nqt * a.H) return;
    const uint32_t qt = wid / a.H, head = wid % a.H, g = head / (a.H / a.Hk);
    const uint32_t qr0 = a.q0 + qt * 16u;
    const uint32_t qi = min(qr0 + c, a.T - 1u);
    const int      gi = a.mask ? a.group[qi] : 0;

    h8v qf[NS];
    f8v O[NS];
#pragma unroll
    for (uint32_t s = 0; s < (uint32_t) NS; ++s) {
        __builtin_memcpy(&qf[s], a.qkv + (size_t) qi * a.cols + (size_t) head * a.D + s * 16u + hh * 8u, 16);
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) O[s][j] = 0.0f;
    }
    float m = kNegInf, l = 0.0f;

    uint32_t kb0 = 0, kb1 = a.nb;
    if (a.mask == 3u) {  // the sequences of the wave's rows, cut to the window (window <= T)
        const uint32_t ql = min(qr0 + 15u, a.T - 1u), first = (uint32_t) a.group[a.nb * 16u + qr0], end = (uint32_t) a.group[a.nb * 32u + ql];
        kb0 = max(first, qr0 > a.window ? qr0 - a.window : 0u) / 16u;
        kb1 = (min(end, ql + 1u + a.window) + 15u) / 16u;
    } else if (a.mask != 1u) {
        kb0 = (qr0 + 1u > a.window ? qr0 + 1u - a.window : 0u) / 16u;
        kb1 = min(a.nb, (min(qr0 + 15u, a.T - 1u)) / 16u + 1u);
    }
    const _Float16* const kfp = a.kf + (size_t) g * a.nb * NS * 256u + lane * 8u;
    const _Float16* const vfp = a.vf + (size_t) g * a.nb * NS * 256u + lane * 8u;

    for (uint32_t kb = kb0; kb < kb1; ++kb) {
        f8v S;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) S[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < (uint32_t) NS; ++s) {
            h8v kfr;
            __builtin_memcpy(&kfr, kfp + ((size_t) kb * NS + s) * 256u, 16);
            S = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kfr, qf[s], S);
        }
        const uint32_t klast = kb * 16u + 15u;
        const bool full = klast < a.T && a.mask != 3u && (a.mask == 1u   ? (qr0 + 15u < a.state_len || klast < a.state_len)
                                          : a.mask == 2u ? (klast <= qr0 && klast < a.state_len)
                                                         : (klast <= qr0 && qr0 + 15u - kb * 16u < a.window));
        float sv[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) sv[j] = S[j] * a.sscale;
        if (!full) {
            const uint32_t k0 = kb * 16u + hh * 8u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j)
                if (!attn_allowed(a, qi, k0 + j, gi)) sv[j] = kNegInf;
        }
        float bm = max(max(max(sv[0], sv[1]), max(sv[2], sv[3])), max(max(sv[4], sv[5]), max(sv[6], sv[7])));
        bm = max(bm, lane_get(bm, lane ^ 16u));
        const float mnew = max(m, bm);
        if (__builtin_amdgcn_ballot_w32(mnew > m) != 0u) {
            const float f = mnew > m ? __builtin_exp2f(m - mnew) : 1.0f;
            l *= f;
            float fq[8];
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) fq[j] = lane_get(f, hh * 8u + j);
#pragma unroll
            for (uint32_t s = 0; s < (uint32_t) NS; ++s)
#pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) O[s][j] *= fq[j];
            m = mnew;
        }
        h8v ph;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            ph[j] = (_Float16) (sv[j] == kNegInf ? 0.0f : __builtin_exp2f(sv[j] - m));
            l += (float) ph[j];
        }
#pragma unroll
        for (uint32_t s = 0; s < (uint32_t) NS; ++s) {
            h8v vfr;
            __builtin_memcpy(&vfr, vfp + ((size_t) kb * NS + s) * 256u, 16);
            O[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ph, vfr, O[s]);
        }
    }

    const float ltot = l + lane_get(l, lane ^ 16u);
    float gs = 1.0f;
    if (a.gate) gs = sigmoid((float) a.gate[(size_t) qi * a.H + head]);
    const float fin = ltot > 0.0f ? gs / ltot : 0.0f;
    float fq[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) fq[j] = lane_get(fin, hh * 8u + j);
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row = qr0 + hh * 8u + j;
        if (row >= a.q0 + a.nq) continue;
        _Float16* o = a.out + (size_t) row * a.H * a.D + (size_t) head * a.D + c;
#pragma unroll
        for (uint32_t s = 0; s < (uint32_t) NS; ++s) o[s * 16u] = (_Float16) (O[s][j] * fq[j]);
    }
}

// The same attention with no matrix instruction, for head sizes the kernel above does not take:
// one thread per (query, head, 8 output dims), two walks over the keys. Slow; also the on-card
// cross-check of attn_kernel.
__global__ void attn_scalar_kernel(AttnArgs a) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nch = (a.D + 7u) / 8u;
    if (idx >= (size_t) a.nq * a.H * nch) return;
    const uint32_t ch = (uint32_t) (idx % nch), head = (uint32_t) ((idx / nch) % a.H), i = a.q0 + (uint32_t) (idx / ((size_t) nch * a.H));
    const uint32_t g = head / (a.H / a.Hk);
    const _Float16* q = a.qkv + (size_t) i * a.cols + (size_t) head * a.D;
    const int gi = a.mask ? a.group[i] : 0;
    uint32_t j0 = 0, j1 = a.T;
    if (a.mask == 3u) { j0 = i > a.window ? i - a.window : 0u; j1 = min(a.T, i + 1u + a.window); }
    else if (a.mask != 1u) { j0 = i + 1u > a.window ? i + 1u - a.window : 0u; j1 = i + 1u; }
    float m = kNegInf;
    for (uint32_t j = j0; j < j1; ++j) {
        if (!attn_allowed(a, i, j, gi)) continue;
        m = max(m, dot_h(q, a.qkv + (size_t) j * a.cols + (size_t) (a.H + g) * a.D, a.D) * a.sscale);
    }
    float l = 0.0f, acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint32_t j = j0; j < j1; ++j) {
        if (!attn_allowed(a, i, j, gi)) continue;
        const float p = __builtin_exp2f(dot_h(q, a.qkv + (size_t) j * a.cols + (size_t) (a.H + g) * a.D, a.D) * a.sscale - m);
        l += p;
        const _Float16* v = a.qkv + (size_t) j * a.cols + (size_t) (a.H + a.Hk + g) * a.D + ch * 8u;
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k)
            if (ch * 8u + k < a.D) acc[k] += p * (float) v[k];
    }
    float gs = 1.0f;
    if (a.gate) gs = sigmoid((float) a.gate[(size_t) i * a.H + head]);
    const float fin = l > 0.0f ? gs / l : 0.0f;
    _Float16* o = a.out + (size_t) i * a.H * a.D + (size_t) head * a.D + ch * 8u;
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k)
        if (ch * 8u + k < a.D) o[k] = (_Float16) (acc[k] * fin);
}

}  // namespace ghk
