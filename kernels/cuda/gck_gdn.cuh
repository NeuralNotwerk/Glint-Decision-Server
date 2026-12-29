// The gated delta net (glint_gdn) on a CUDA device: the token mixer of a "linear attention"
// layer. Per value head a matrix S [Dk][Dv] is carried along the chain of rows,
//     S <- decay S;  u = beta (v - S^T k);  S <- S + k u^T;  o = S^T q,
// so the rows of one chain are sequential, and the heads (and the Dv columns of S) independent.
//
// The recurrence kernel takes one CTA a value head and holds S in REGISTERS, in fp32: a column
// of S is owned by four neighbouring lanes of a warp (Dk / 4 rows each), so a step needs no
// shared memory and no barrier, only two shuffles to sum the lanes' partial dot products. The
// rank-one update of a step is folded into the read of the next one,
//     s = (S + k_prev u_prev) decay;  S^T k and S^T q accumulate from s;  o = S^T q + (k . q) u,
// which is one pass over the column per row. State can enter from and leave to memory, which is
// how a long chain runs in ranges of rows and how every branch starts from the end of the state.
//
// Around it, per range of rows: the causal convolution along the chain with SiLU (fp32 out), the
// unit-length queries and keys, the per-row decay and write strength, and at the end the gated
// RMS norm that rounds to the fp16 output.
#pragma once

#include "gck_ops.cuh"

namespace gck {

struct gdn_args {
    const __half * qkv;     // [T][C]  C = 2 Hk Dk + Hv Dv
    const __half * z;       // [T][Hv Dv]
    const __half * ab;      // [T][2 Hv]
    const int *    pred;    // [T] the row before each row on its chain (-1 none), or null for t - 1
    const float *  kernel;  // [C][K]
    const float *  a_log, * dt_bias, * norm;
    float *        cf;      // [n][C]      fp32: convolved, SiLU, q and k normalised
    float2 *       sc;      // [n][Hv]     (decay, beta)
    float *        of;      // [n][Hv Dv]  fp32 read-out of the recurrence
    const float *  s_in;    // [Hv][Dk][Dv] state before row r0, or null for zero
    float *        s_out;   // state after the last row, or null
    __half *       out;     // [T][Hv Dv]
    int64_t        r0;      // the range is rows r0 .. r0 + n
    int            n, Hk, Hv, Dk, Dv, K, C;
    float          eps;
    // Several chains in the range, side by side: [n_runs][2], each chain's first row and one past its last (rows
    // of the whole sequence, inside the range). Every chain starts from s_in; s_out is not written. Null: one chain.
    const int *    runs = nullptr;
    int            n_runs = 0;
};

__device__ __forceinline__ float silu(float v) { return v * (1.0f / (1.0f + expf(-v))); }

// step 1 for every channel: cf[t][ch] = silu(sum_i kernel[ch][i] * qkv[t^(K-1-i)][ch])
__global__ void gdn_conv_kernel(const gdn_args p) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) p.n * p.C) return;
    const int64_t t = i / p.C;
    const int     ch = (int) (i - t * p.C);
    int64_t       src = p.r0 + t;
    float         s = 0.0f;
    for (int n = 0; n < p.K && src >= 0; ++n) {
        s += p.kernel[(int64_t) ch * p.K + (p.K - 1 - n)] * __half2float(p.qkv[src * p.C + ch]);
        src = p.pred ? (int64_t) p.pred[src] : src - 1;
    }
    p.cf[i] = silu(s);
}

// step 2, one query or key head of one row a warp; and the row's scalars of step 3
__global__ void gdn_unit_kernel(const gdn_args p) {
    const int     lane = threadIdx.x & 31;
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t) p.n * 2 * p.Hk) return;
    const int64_t t = unit / (2 * p.Hk);
    const int     g = (int) (unit - t * 2 * p.Hk);
    float *       v = p.cf + t * p.C + (int64_t) g * p.Dk;
    float         ss = 0.0f;
    for (int k = lane; k < p.Dk; k += 32) ss += v[k] * v[k];
    ss = warp_sum(ss);
    const float r = (1.0f / sqrtf(ss + 1e-6f)) * (g < p.Hk ? 1.0f / sqrtf((float) p.Dk) : 1.0f);
    for (int k = lane; k < p.Dk; k += 32) v[k] *= r;
    if (g == 0)
        for (int h = lane; h < p.Hv; h += 32) {
            const float a = __half2float(p.ab[(p.r0 + t) * 2 * p.Hv + h]) + p.dt_bias[h], b = __half2float(p.ab[(p.r0 + t) * 2 * p.Hv + p.Hv + h]);
            const float sp = a > 20.0f ? a : log1pf(expf(a));
            p.sc[t * p.Hv + h] = make_float2(expf(-expf(p.a_log[h]) * sp), 1.0f / (1.0f + expf(-b)));
        }
}

// step 3. R = Dk / 4 rows of one column of S a thread; threads 4 c .. 4 c + 3 own column c.
// With p.runs a block is one value head of one chain: the chains do not wait for each other, and
// a row's arithmetic is what it is when its chain runs alone.
template <int R> __global__ void gdn_recur_kernel(const gdn_args p) {
    const int     run = p.runs ? blockIdx.x / p.Hv : 0;
    const int     t0 = p.runs ? (int) (p.runs[2 * run] - p.r0) : 0, t1 = p.runs ? (int) (p.runs[2 * run + 1] - p.r0) : p.n;
    const int     h = blockIdx.x - run * p.Hv, g = h / (p.Hv / p.Hk), col = threadIdx.x >> 2, part = threadIdx.x & 3;
    const bool    live = col < p.Dv;
    const int     cc = live ? col : p.Dv - 1;  // spare threads of the last warp shadow a column and store nothing
    const int64_t sbase = ((int64_t) h * p.Dk + part * R) * p.Dv + cc;
    float         S[R], kp[R], up = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        S[r] = p.s_in ? p.s_in[sbase + (int64_t) r * p.Dv] : 0.0f;
        kp[r] = 0.0f;
    }
    const int64_t qo = (int64_t) g * p.Dk + part * R, ko = (int64_t) (p.Hk + g) * p.Dk + part * R, vo = (int64_t) 2 * p.Hk * p.Dk + (int64_t) h * p.Dv + cc;
    const int64_t ocols = (int64_t) p.Hv * p.Dv;
    for (int t = t0; t < t1; ++t) {
        const float * row = p.cf + (int64_t) t * p.C;
        const float2  db = p.sc[(int64_t) t * p.Hv + h];
        float         ak = 0.0f, aq = 0.0f, kq = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float kt = row[ko + r], qt = row[qo + r];
            const float s = (S[r] + kp[r] * up) * db.x;
            S[r] = s; kp[r] = kt;
            ak += s * kt; aq += s * qt; kq += kt * qt;
        }
        ak += __shfl_xor_sync(0xffffffffu, ak, 1); aq += __shfl_xor_sync(0xffffffffu, aq, 1); kq += __shfl_xor_sync(0xffffffffu, kq, 1);
        ak += __shfl_xor_sync(0xffffffffu, ak, 2); aq += __shfl_xor_sync(0xffffffffu, aq, 2); kq += __shfl_xor_sync(0xffffffffu, kq, 2);
        up = db.y * (row[vo] - ak);
        if (part == 0 && live) p.of[(int64_t) t * ocols + (int64_t) h * p.Dv + col] = aq + kq * up;
    }
    if (p.s_out && !p.runs && live)
#pragma unroll
        for (int r = 0; r < R; ++r) p.s_out[sbase + (int64_t) r * p.Dv] = S[r] + kp[r] * up;
}

// step 4, one value head of one row a warp
__global__ void gdn_norm_kernel(const gdn_args p) {
    const int     lane = threadIdx.x & 31;
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t) p.n * p.Hv) return;
    const float * o = p.of + unit * p.Dv;
    const int64_t at = p.r0 * p.Hv * p.Dv + unit * p.Dv;
    float         ss = 0.0f;
    for (int j = lane; j < p.Dv; j += 32) ss += o[j] * o[j];
    ss = warp_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) p.Dv + p.eps);
    for (int j = lane; j < p.Dv; j += 32) p.out[at + j] = __float2half_rn(p.norm[j] * (o[j] * r) * silu(__half2float(p.z[at + j])));
}

inline bool gdn_supported(uint64_t Dk, uint64_t Dv) { return (Dk == 16 || Dk == 32 || Dk == 64 || Dk == 128) && Dv >= 1 && Dv <= 256; }

// One range of rows of one chain, queued on the stream: p.r0, p.n, p.s_in, p.s_out and the
// scratch are the caller's.
inline cudaError_t gdn_launch(const gdn_args & p, cudaStream_t stream) {
    if (!p.n) return cudaSuccess;
    const int64_t n = p.n;
    gdn_conv_kernel<<<(unsigned) ((n * p.C + 255) / 256), 256, 0, stream>>>(p);
    gdn_unit_kernel<<<(unsigned) ((n * 2 * p.Hk + 7) / 8), 256, 0, stream>>>(p);
    const unsigned threads = (unsigned) ((4 * p.Dv + 31) / 32 * 32);
    const unsigned heads = (unsigned) p.Hv * (unsigned) (p.runs ? p.n_runs : 1);
    switch (p.Dk) {
        case 16: gdn_recur_kernel<4><<<heads, threads, 0, stream>>>(p); break;
        case 32: gdn_recur_kernel<8><<<heads, threads, 0, stream>>>(p); break;
        case 64: gdn_recur_kernel<16><<<heads, threads, 0, stream>>>(p); break;
        default: gdn_recur_kernel<32><<<heads, threads, 0, stream>>>(p); break;
    }
    gdn_norm_kernel<<<(unsigned) ((n * p.Hv + 7) / 8), 256, 0, stream>>>(p);
    return cudaGetLastError();
}

}  // namespace gck
