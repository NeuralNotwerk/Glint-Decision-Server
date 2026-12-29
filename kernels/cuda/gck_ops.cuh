// The float stages of the CUDA backend and the quantizer. Buffers are fp16, row-major; every
// kernel computes in fp32 and rounds once at its store. These are plain kernels: the products
// that carry the time are in gck_gemm.cuh (integer) and cuBLAS fp16 (attention).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace gck {

constexpr int ROW_THREADS = 256;  // threads of a one-row-a-block kernel

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
// Sum (or maximum) over the block's threads; `sm` is shared scratch of one float per warp.
// A float product with few outputs, a warp an output of a row: out[r][o] = sum_k x[r][k] w[o][k], summed in fp32
// in an order that depends on d alone. A row's values are then the same however many rows the call has, which a
// library product does not promise (it chooses its method by the shape).
__global__ void linear_rows_kernel(const __half * x, const __half * w, __half * out, int64_t rows, int d, int O) {
    const int     lane = threadIdx.x & 31;
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= rows * O) return;
    const int64_t r = unit / O;
    const int     o = (int) (unit - r * O);
    const __half * xr = x + r * d, * wo = w + (int64_t) o * d;
    float         s = 0.0f;
    for (int k = lane; k < d; k += 32) s += __half2float(xr[k]) * __half2float(wo[k]);
    s = warp_sum(s);
    if (lane == 0) out[r * O + o] = __float2half_rn(s);
}

template <bool MAX> __device__ __forceinline__ float block_reduce(float v, float * sm) {
    const int tid = threadIdx.x, nw = (blockDim.x + 31) >> 5;
    v = MAX ? warp_max(v) : warp_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        v = tid < nw ? sm[tid] : (MAX ? -INFINITY : 0.0f);
        v = MAX ? warp_max(v) : warp_sum(v);
        if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    v = sm[0];
    __syncthreads();  // sm is free for the next reduction
    return v;
}

// out[r] = table[ids[r]]
__global__ void gather_kernel(const __half * __restrict__ table, const int * __restrict__ ids, __half * __restrict__ out, int64_t n, int d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    const int64_t r = i / d, c = i - r * d;
    out[i] = table[(int64_t) ids[r] * d + c];
}

// out[t] = w * x[t] / sqrt(mean(x[t]^2) + eps) (+ res[t]); one row a block. out may be x or res.
__global__ void rmsnorm_kernel(const __half * x, const float * __restrict__ w, float eps, const __half * res, __half * out, int d) {
    __shared__ float sm[32];
    const int64_t    base = (int64_t) blockIdx.x * d;
    float            ss   = 0.0f;
    for (int k = threadIdx.x; k < d; k += blockDim.x) {
        const float v = __half2float(x[base + k]);
        ss += v * v;
    }
    ss = block_reduce<false>(ss, sm);
    const float r = 1.0f / sqrtf(ss / (float) d + eps);
    for (int k = threadIdx.x; k < d; k += blockDim.x) {
        float v = w[k] * (__half2float(x[base + k]) * r);
        if (res) v += __half2float(res[base + k]);
        out[base + k] = __float2half_rn(v);
    }
}

// One 128-value block held by a warp, four values a lane: v'[] = H128 v[] (unnormalised, natural
// order), with the butterflies in the reference's order (h = 1, 2 inside a lane, 4 .. 64 across).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
}

// Rotate and quantize one row a block (the arithmetic at the top of glint_backend.h):
//   x' = H128 (signs * x) / sqrt(128); step = alpha * max(rms(x'), 1e-12); code = clamp(rint(x' / step))
// Codes go out packed as the product kernel reads them: a byte a code, or two codes a byte.
template <int BITS>
__global__ void quantize_kernel(const __half * __restrict__ x, const float * __restrict__ signs, float alpha, uint8_t * __restrict__ codes, float * __restrict__ step, int d,
                                int64_t kb) {
    __shared__ float sm[32];
    const int        lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, nblk = d / 128;
    const __half *   xr   = x + (int64_t) blockIdx.x * d;
    const float      norm = 0.088388347648318441f;  // 1 / sqrt(128)
    auto rotated = [&](int b, float (&v)[4]) {
        const int k = b * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(xr[k + i]) * signs[k + i];
        fwht128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= norm;
    };
    float ss = 0.0f;
    for (int b = warp; b < nblk; b += nw) {
        float v[4];
        rotated(b, v);
        ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }
    ss = block_reduce<false>(ss, sm);
    const float st = alpha * fmaxf(sqrtf(ss / (float) d), 1e-12f);
    if (threadIdx.x == 0) step[blockIdx.x] = st;
    const float lo = (float) -(1 << (BITS - 1)), hi = (float) ((1 << (BITS - 1)) - 1);
    uint8_t *   cr = codes + (int64_t) blockIdx.x * kb;
    for (int b = warp; b < nblk; b += nw) {
        float v[4];
        rotated(b, v);
        unsigned word = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = (int) fminf(hi, fmaxf(lo, rintf(__fdiv_rn(v[i], st))));  // rintf: to nearest, ties to even
            word |= ((unsigned) c & ((1u << BITS) - 1u)) << (BITS * i);
        }
        if (BITS == 8) *reinterpret_cast<unsigned *>(cr + b * 128 + lane * 4) = word;
        else *reinterpret_cast<unsigned short *>(cr + b * 64 + lane * 2) = (unsigned short) word;
    }
}

// Float codes, one row a block, no rotation: step = max(max|x|, 1e-12) / 448, code = the E4M3 value nearest to x / step.
__global__ void quantize_e4m3_kernel(const __half * __restrict__ x, uint8_t * __restrict__ codes, float * __restrict__ step, int d, int64_t kb) {
    __shared__ float sm[32];
    const __half *   xr = x + (int64_t) blockIdx.x * d;
    const int        hop = 4 * blockDim.x;
    float            m = 0.0f;
    for (int k = 4 * threadIdx.x; k < d; k += hop)
#pragma unroll
        for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(__half2float(xr[k + i])));
    const float st = fmaxf(block_reduce<true>(m, sm), 1e-12f) / glf::E4M3_MAX;
    if (threadIdx.x == 0) step[blockIdx.x] = st;
    uint8_t * cr = codes + (int64_t) blockIdx.x * kb;
    for (int k = 4 * threadIdx.x; k < d; k += hop) {
        unsigned word = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) word |= (unsigned) glf::e4m3_code(__fdiv_rn(__half2float(xr[k + i]), st)) << (8 * i);
        *reinterpret_cast<unsigned *>(cr + k) = word;
    }
}

// out[t][k] = silu(ab[t][k]) * ab[t][n + k]
__global__ void swiglu_kernel(const __half * __restrict__ ab, __half * __restrict__ out, int64_t rows, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const int64_t t = i / n, k = i - t * n;
    const float   a = __half2float(ab[t * 2 * n + k]), b = __half2float(ab[t * 2 * n + n + k]);
    out[i] = __float2half_rn((a * (1.0f / (1.0f + expf(-a)))) * b);
}

// Gated causal depthwise convolution (glint_conv_gate): bcx [T][3C] = B, C, X; kernel [C][K].
__global__ void conv_gate_kernel(const __half * __restrict__ bcx, const float * __restrict__ kernel, __half * __restrict__ out, int64_t rows, int C, int K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * C) return;
    const int64_t t = i / C, c = i - t * C;
    float         s = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int64_t src = t - (K - 1) + j;
        if (src < 0) continue;
        const __half * r = bcx + src * 3 * C;
        s += kernel[c * K + j] * (__half2float(r[c]) * __half2float(r[2 * C + c]));
    }
    out[i] = __float2half_rn(s * __half2float(bcx[t * 3 * C + C + c]));
}

// The same over a branched sequence (glint_conv_gate_branch): a tap reads the row so many steps back
// along the row's own chain, pred [T] being the row before each row (-1: none). The taps add up in
// conv_gate_kernel's order, so a chain gives the same bits either way.
__global__ void conv_gate_branch_kernel(const __half * __restrict__ bcx, const float * __restrict__ kernel, const int * __restrict__ pred, __half * __restrict__ out, int64_t rows,
                                        int C, int K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * C) return;
    const int64_t t = i / C, c = i - t * C;
    float         s = 0.0f;
    for (int j = 0; j < K; ++j) {
        int64_t src = t;
        for (int back = K - 1 - j; back > 0 && src >= 0; --back) src = pred[src];
        if (src < 0) continue;
        const __half * r = bcx + src * 3 * C;
        s += kernel[c * K + j] * (__half2float(r[c]) * __half2float(r[2 * C + c]));
    }
    out[i] = __float2half_rn(s * __half2float(bcx[t * 3 * C + C + c]));
}

// glint_attention_prepare: one head vector (query or key) of one row a warp. inv [D / 2] are the
// rotation frequencies as the reference computes them (zero past rope_angles).
__global__ void attn_prepare_kernel(__half * qkv, int64_t rows, int cols, int H, int Hk, int D, const float * __restrict__ qn, const float * __restrict__ kn, float eps,
                                    const float * __restrict__ inv, uint64_t pos0) {
    const int     lane = threadIdx.x & 31;
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= rows * (H + Hk)) return;
    const int64_t t = unit / (H + Hk);
    const int     h = (int) (unit - t * (H + Hk)), half = D / 2;
    __half *      v = qkv + t * cols + (int64_t) h * D;
    const float * w = h < H ? qn : kn;
    float         ss = 0.0f;
    for (int k = lane; k < D; k += 32) {
        const float e = __half2float(v[k]);
        ss += e * e;
    }
    ss = warp_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) D + eps), pos = (float) (pos0 + (uint64_t) t);
    for (int i = lane; i < half; i += 32) {
        const float a = w[i] * (__half2float(v[i]) * r), b = w[i + half] * (__half2float(v[i + half]) * r);
        const float ang = pos * inv[i];
        float       sn, cs;
        sincosf(ang, &sn, &cs);
        v[i]        = __float2half_rn(a * cs - b * sn);
        v[i + half] = __float2half_rn(b * cs + a * sn);
    }
}

// glint_attention_prepare_rope: as above, with the rotation on the first rope_dim elements in
// pairs (i, i + rope_dim / 2) and a position per row (pos [rows], or null for pos0 + t).
// inv [rope_dim / 2] are the frequencies as the reference computes them. qn and kn null: Q and K are
// rotated without being normalised.
__global__ void attn_prepare_rope_kernel(__half * qkv, int64_t rows, int cols, int H, int Hk, int D, const float * __restrict__ qn, const float * __restrict__ kn, float eps,
                                         const float * __restrict__ inv, int rope_dim, const int * __restrict__ positions, uint64_t pos0) {
    const int     lane = threadIdx.x & 31;
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= rows * (H + Hk)) return;
    const int64_t t = unit / (H + Hk);
    const int     h = (int) (unit - t * (H + Hk)), half = rope_dim / 2;
    __half *      v = qkv + t * cols + (int64_t) h * D;
    const float * w = h < H ? qn : kn;
    if (!w) {  // no norms: the rotation alone
        const float at = positions ? (float) positions[t] : (float) (pos0 + (uint64_t) t);
        for (int i = lane; i < half; i += 32) {
            const float a = __half2float(v[i]), b = __half2float(v[i + half]);
            float       sn, cs;
            sincosf(at * inv[i], &sn, &cs);
            v[i]        = __float2half_rn(a * cs - b * sn);
            v[i + half] = __float2half_rn(b * cs + a * sn);
        }
        return;
    }
    float         ss = 0.0f;
    for (int k = lane; k < D; k += 32) {
        const float e = __half2float(v[k]);
        ss += e * e;
    }
    ss = warp_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) D + eps), pos = positions ? (float) positions[t] : (float) (pos0 + (uint64_t) t);
    for (int i = lane; i < D; i += 32) {
        if (i < half) {
            const float a = w[i] * (__half2float(v[i]) * r), b = w[i + half] * (__half2float(v[i + half]) * r);
            float       sn, cs;
            sincosf(pos * inv[i], &sn, &cs);
            v[i]        = __float2half_rn(a * cs - b * sn);
            v[i + half] = __float2half_rn(b * cs + a * sn);
        } else if (i >= rope_dim) v[i] = __float2half_rn(w[i] * (__half2float(v[i]) * r));
    }
}

// glint_attention_prepare_table: no norms; one Q or K head vector of one row a warp, rotated in
// pairs (i, i + D / 2) by p * inv[i] (float32), Q scaled by 1 + beta ln(1 + floor(p / span)) when
// span > 0. p is positions[t], or pos0 + t when positions is null.
__global__ void attn_prepare_table_kernel(__half * qkv, int64_t rows, int cols, int H, int Hk, int D, const float * __restrict__ inv, const int * __restrict__ positions,
                                          uint64_t pos0, float span, float beta) {
    const int     lane = threadIdx.x & 31;
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= rows * (H + Hk)) return;
    const int64_t t = unit / (H + Hk);
    const int     h = (int) (unit - t * (H + Hk)), half = D / 2;
    __half *      v = qkv + t * cols + (int64_t) h * D;
    const float   pos = positions ? (float) positions[t] : (float) (pos0 + (uint64_t) t);
    const float   f = h < H && span > 0.0f ? 1.0f + beta * logf(1.0f + floorf(pos / span)) : 1.0f;
    for (int i = lane; i < half; i += 32) {
        const float a = __half2float(v[i]), b = __half2float(v[i + half]);
        float       sn, cs;
        sincosf(pos * inv[i], &sn, &cs);
        v[i]        = __float2half_rn((a * cs - b * sn) * f);
        v[i + half] = __float2half_rn((b * cs + a * sn) * f);
    }
}

// out = a + b; out may be a or b.
__global__ void add_kernel(const __half * a, const __half * b, __half * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
}
// out = x * sigmoid(gate); out may be x.
__global__ void gate_kernel(const __half * x, const __half * gate, __half * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__half2float(x[i]) * (1.0f / (1.0f + expf(-__half2float(gate[i])))));
}
// y[r][o] += bias[o]
__global__ void bias_kernel(__half * y, const float * __restrict__ bias, int64_t n, int O) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(__half2float(y[i]) + bias[i % O]);
}
// The projections of a pointer head in fp32, one (row, output) a block:
// out[r][o] = dot(x[r], w[o]) + b[o], with (w, b) the question set for a row marked 1 in `is_q`
// and the key set otherwise. Weights are read in fp32 when the tensor has that copy.
__global__ void pointer_proj_kernel(const __half * __restrict__ x, const int * __restrict__ is_q, const float * wqf, const __half * wqh, const float * __restrict__ bq, const float * wkf,
                                    const __half * wkh, const float * __restrict__ bk, float * __restrict__ out, int p, int d) {
    __shared__ float sm[32];
    const int        r = blockIdx.x / p, o = blockIdx.x - r * p;
    const bool       q = is_q[r] != 0;
    const __half *   xr = x + (int64_t) r * d;
    const float *    wf = (q ? wqf : wkf);
    const __half *   wh = (q ? wqh : wkh);
    float            s  = 0.0f;
    if (wf) for (int k = threadIdx.x; k < d; k += blockDim.x) s += __half2float(xr[k]) * wf[(int64_t) o * d + k];
    else for (int k = threadIdx.x; k < d; k += blockDim.x) s += __half2float(xr[k]) * __half2float(wh[(int64_t) o * d + k]);
    s = block_reduce<false>(s, sm);
    if (threadIdx.x == 0) out[blockIdx.x] = s + (q ? bq : bk)[o];
}

// qkv [T][heads][D] -> planar [heads][T][D] (heads = query, key and value heads together): every
// head's vectors contiguous, as the fp16 products want their operands.
__global__ void attn_pack_kernel(const __half * __restrict__ qkv, __half * __restrict__ pl, int64_t rows, int heads, int D) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, per = (int64_t) heads * D;
    if (i >= rows * per) return;
    const int64_t t = i / per, r = i - t * per, h = r / D, k = r - h * D;
    pl[(h * rows + t) * D + k] = qkv[i];
}

struct softmax_args {
    float *        s;         // [H][nq][nk]: raw scores Q . K (fp32); overwritten
    __half *       p;         // [H][nq][nk]: gated probabilities out
    const __half * gate;      // [T][H] logits, or null
    const int *    group;     // [T] (set, branch and near masks)
    float          scale;     // 1 / sqrt(head_dim)
    int            H, nq, nk; // heads; query rows q0 .. q0 + nq; key rows k0 .. k0 + nk
    int            q0, k0;
    int            mode;      // the mask: 0 window, 1 set, 2 branch, 3 near
    unsigned       window;
    int64_t        state_len;
};
__device__ __forceinline__ bool sees(const softmax_args & p, int64_t i, int64_t j, int gi) {
    if (p.mode == 1) return i < p.state_len || j < p.state_len || gi == p.group[j];
    if (p.mode == 2) return j <= i && (j < p.state_len || gi == p.group[j]);
    if (p.mode == 3) return gi == p.group[j] && j + (int64_t) p.window >= i && j <= i + (int64_t) p.window;
    return j <= i && j + (int64_t) p.window > i;
}
// One (head, query) row a block: masked softmax of the scaled scores, times sigmoid(gate).
// A row with no visible key becomes zeros.
__global__ void softmax_kernel(const softmax_args p) {
    __shared__ float sm[32];
    const int     h = blockIdx.x / p.nq, qi = blockIdx.x - h * p.nq;
    const int64_t i = (int64_t) p.q0 + qi;
    float *       row = p.s + ((int64_t) h * p.nq + qi) * p.nk;
    __half *      prow = p.p + ((int64_t) h * p.nq + qi) * p.nk;
    const int     gi = p.mode ? p.group[i] : 0;
    float         m = -INFINITY;
    for (int k = threadIdx.x; k < p.nk; k += blockDim.x)
        if (sees(p, i, (int64_t) p.k0 + k, gi)) m = fmaxf(m, row[k] * p.scale);
    m = block_reduce<true>(m, sm);
    float sum = 0.0f;
    for (int k = threadIdx.x; k < p.nk; k += blockDim.x) {
        const float e = sees(p, i, (int64_t) p.k0 + k, gi) ? expf(row[k] * p.scale - m) : 0.0f;
        row[k] = e;
        sum += e;
    }
    sum = block_reduce<false>(sum, sm);
    float f = sum > 0.0f ? 1.0f / sum : 0.0f;
    if (p.gate) f *= 1.0f / (1.0f + expf(-__half2float(p.gate[i * p.H + h])));
    for (int k = threadIdx.x; k < p.nk; k += blockDim.x) prow[k] = __float2half_rn(row[k] * f);
}

// out[r][j] = dot(x[r], table[ids[j]]) in fp32; one (row, token) a block.
__global__ void head_kernel(const __half * __restrict__ x, const __half * __restrict__ table, const int * __restrict__ ids, float * __restrict__ out, int n_tokens, int d) {
    __shared__ float sm[32];
    const int        r = blockIdx.x / n_tokens, j = blockIdx.x - r * n_tokens;
    const __half *   xr = x + (int64_t) r * d;
    const __half *   e  = table + (int64_t) ids[j] * d;
    float            s  = 0.0f;
    for (int k = threadIdx.x; k < d; k += blockDim.x) s += __half2float(xr[k]) * __half2float(e[k]);
    s = block_reduce<false>(s, sm);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

}  // namespace gck
