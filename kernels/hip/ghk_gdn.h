// Glint HIP backend: the gated delta net (glint_gdn) and the small level 2 stages.
//
// The recurrence keeps, per value head, a matrix S [Dk, Dv] that every row decays, corrects and
// reads. Its columns never mix: column j of head h needs only its own Dk numbers, the row's key and
// query (shared by the whole head) and one value. So on this card ONE LANE owns one column and
// keeps all of it in registers (128 of a wave32 lane's 256), the wave reads the row's key and query
// once into its own corner of LDS, and a row is one pass over the lane's registers:
//     s    = (S[i] + kprev[i] * uprev) * decay      the previous row's write, folded into this pass
//     A   += s * k[i];   B += s * q[i];   S[i] = s
//     u    = beta * (v - A);   o = B + u * (k . q)
// No lane talks to another, nothing waits at a barrier, and the only memory traffic per row is 1 KiB
// of key and query per wave and one value in, one out, per lane. Everything here is float32.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace ghk {

// ---- rows before the recurrence: convolution along the chain, SiLU, unit keys and queries ------
// One block a row. c32 [T][C] float32: q and k normalised, v convolved. sc [T][Hv] = {decay, beta,
// k . q of the head's key group, 0}. pred[t] = the row before t along its chain, or -1.
// At most 128 key heads, 256 value heads and 8 taps.
__global__ __launch_bounds__(256) void gdn_pre_kernel(const _Float16* __restrict__ qkv, const _Float16* __restrict__ ab,
                                                      const float* __restrict__ kernel, const float* __restrict__ a_log,
                                                      const float* __restrict__ dt_bias, const int32_t* __restrict__ pred, float* c32, float4* sc,
                                                      uint32_t C, uint32_t K, uint32_t Hk, uint32_t Hv, uint32_t Dk) {
    __shared__ float s_r[256], s_kq[128];
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    float* const row = c32 + (size_t) t * C;
    int32_t src[8];
    src[0] = (int32_t) t;
    for (uint32_t n = 1; n < K; ++n) src[n] = src[n - 1] < 0 ? -1 : pred[src[n - 1]];
    for (uint32_t ch = tid; ch < C; ch += 256u) {
        float acc = 0.0f;
        for (uint32_t n = 0; n < K; ++n)
            if (src[n] >= 0) acc += kernel[(size_t) ch * K + (K - 1u - n)] * (float) qkv[(size_t) src[n] * C + ch];
        row[ch] = acc * sigmoid(acc);
    }
    __syncthreads();
    if (tid < 2u * Hk) {
        const float* v = row + (size_t) tid * Dk;
        float p[4] = { 0, 0, 0, 0 };
        for (uint32_t i = 0; i < Dk; ++i) p[i & 3u] += v[i] * v[i];
        const float r = 1.0f / sqrtf(((p[0] + p[1]) + (p[2] + p[3])) + 1e-6f);
        s_r[tid] = tid < Hk ? r / sqrtf((float) Dk) : r;
    }
    __syncthreads();
    for (uint32_t i = tid; i < 2u * Hk * Dk; i += 256u) row[i] *= s_r[i / Dk];
    __syncthreads();
    if (tid < Hk) {
        const float* q = row + (size_t) tid * Dk;
        const float* k = row + (size_t) (Hk + tid) * Dk;
        float p[4] = { 0, 0, 0, 0 };
        for (uint32_t i = 0; i < Dk; ++i) p[i & 3u] += q[i] * k[i];
        s_kq[tid] = (p[0] + p[1]) + (p[2] + p[3]);
    }
    __syncthreads();
    if (tid < Hv) {
        const float a = (float) ab[(size_t) t * 2u * Hv + tid] + dt_bias[tid];
        const float sp = a > 20.0f ? a : log1pf(expf(a));
        float4 o;
        o.x = expf(-expf(a_log[tid]) * sp);
        o.y = 1.0f / (1.0f + expf(-(float) ab[(size_t) t * 2u * Hv + Hv + tid]));
        o.z = s_kq[tid / (Hv / Hk)];
        o.w = 0.0f;
        sc[(size_t) t * Hv + tid] = o;
    }
}

// ---- the recurrence, a column a lane, S in registers --------------------------------------------
// For key_dim == 128 and value_dim a multiple of 32 (a wave is then inside one head). The value slot
// of c32 is overwritten by the read o. `snap` [Dk][Hv Dv] keeps S at the end of the state for the
// branches (state < T); a branch's first row has pred == state - 1.
__global__ __launch_bounds__(256) void gdn_seq128_kernel(float* c32, const float4* __restrict__ sc, const int32_t* __restrict__ pred, float* snap,
                                                         uint32_t T, uint32_t C, uint32_t Hk, uint32_t Hv, uint32_t Dv, uint32_t state) {
    enum : uint32_t { DK = 128 };
    __shared__ float s_kq[8][2][2 * DK];
    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t NC = Hv * Dv, cidx = blockIdx.x * 256u + tid;
    if (cidx >= NC) return;
    const uint32_t h = __builtin_amdgcn_readfirstlane(cidx / Dv), g = h / (Hv / Hk);
    float S[DK];
#pragma unroll
    for (uint32_t i = 0; i < DK; ++i) S[i] = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < 2u; ++b)
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) s_kq[wave][b][lane * 4u + j] = 0.0f;
    float uprev = 0.0f;
    float* const vcol = c32 + (size_t) 2u * Hk * DK + cidx;
    const float* const kcol = c32 + (size_t) (Hk + g) * DK + lane * 4u;
    const float* const qcol = c32 + (size_t) g * DK + lane * 4u;
    for (uint32_t t = 0; t < T; ++t) {
        float* const       cb = s_kq[wave][t & 1u];
        const float* const pb = s_kq[wave][(t + 1u) & 1u];
        if (t >= state && pred[t] == (int32_t) state - 1) {
            if (state) {
#pragma unroll
                for (uint32_t i = 0; i < DK; ++i) S[i] = snap[(size_t) i * NC + cidx];
            } else {
#pragma unroll
                for (uint32_t i = 0; i < DK; ++i) S[i] = 0.0f;
            }
            uprev = 0.0f;
        }
        const size_t ro = (size_t) t * C;
        const float4 k4 = *(const float4*) (kcol + ro), q4 = *(const float4*) (qcol + ro);
        *(float4*) (cb + lane * 4u) = k4;
        *(float4*) (cb + DK + lane * 4u) = q4;
        const float4 s4 = sc[(size_t) t * Hv + h];
        const float  v = vcol[ro];
        float A[4] = { 0, 0, 0, 0 }, B[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (uint32_t i = 0; i < DK; i += 4u) {
            const float4 kc = *(const float4*) (cb + i), qc = *(const float4*) (cb + DK + i), kp = *(const float4*) (pb + i);
            const float  s0 = (S[i] + kp.x * uprev) * s4.x, s1 = (S[i + 1] + kp.y * uprev) * s4.x;
            const float  s2 = (S[i + 2] + kp.z * uprev) * s4.x, s3 = (S[i + 3] + kp.w * uprev) * s4.x;
            A[0] += s0 * kc.x; A[1] += s1 * kc.y; A[2] += s2 * kc.z; A[3] += s3 * kc.w;
            B[0] += s0 * qc.x; B[1] += s1 * qc.y; B[2] += s2 * qc.z; B[3] += s3 * qc.w;
            S[i] = s0; S[i + 1] = s1; S[i + 2] = s2; S[i + 3] = s3;
        }
        const float u = s4.y * (v - ((A[0] + A[1]) + (A[2] + A[3])));
        vcol[ro] = ((B[0] + B[1]) + (B[2] + B[3])) + u * s4.z;
        uprev = u;
        if (t + 1u == state && state < T) {
#pragma unroll
            for (uint32_t i = 0; i < DK; ++i) snap[(size_t) i * NC + cidx] = S[i] + cb[i] * u;
        }
    }
}

// The same for any shape, S in memory ([Dk][Hv Dv], a column a thread). Slow.
__global__ void gdn_seq_kernel(float* c32, const float4* __restrict__ sc, const int32_t* __restrict__ pred, float* S, float* snap, uint32_t T,
                               uint32_t C, uint32_t Hk, uint32_t Hv, uint32_t Dk, uint32_t Dv, uint32_t state) {
    const uint32_t NC = Hv * Dv, cidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cidx >= NC) return;
    const uint32_t h = cidx / Dv, g = h / (Hv / Hk);
    for (uint32_t i = 0; i < Dk; ++i) S[(size_t) i * NC + cidx] = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        if (t >= state && pred[t] == (int32_t) state - 1)
            for (uint32_t i = 0; i < Dk; ++i) S[(size_t) i * NC + cidx] = state ? snap[(size_t) i * NC + cidx] : 0.0f;
        float* const       row = c32 + (size_t) t * C;
        const float* const q = row + (size_t) g * Dk;
        const float* const k = row + (size_t) (Hk + g) * Dk;
        const float4       s4 = sc[(size_t) t * Hv + h];
        float A = 0.0f, B = 0.0f;
        for (uint32_t i = 0; i < Dk; ++i) {
            const float s = S[(size_t) i * NC + cidx] * s4.x;
            A += s * k[i];
            B += s * q[i];
            S[(size_t) i * NC + cidx] = s;
        }
        const float u = s4.y * (row[(size_t) 2u * Hk * Dk + cidx] - A);
        for (uint32_t i = 0; i < Dk; ++i) S[(size_t) i * NC + cidx] += k[i] * u;
        row[(size_t) 2u * Hk * Dk + cidx] = B + u * s4.z;
        if (t + 1u == state && state < T)
            for (uint32_t i = 0; i < Dk; ++i) snap[(size_t) i * NC + cidx] = S[(size_t) i * NC + cidx];
    }
}

// ---- rows after it: RMS norm of each head's read, times SiLU(z) ---------------------------------
__global__ __launch_bounds__(256) void gdn_post_kernel(const float* __restrict__ c32, const _Float16* __restrict__ z, const float* __restrict__ norm,
                                                       _Float16* __restrict__ out, uint32_t C, uint32_t Hk, uint32_t Dk, uint32_t Hv, uint32_t Dv,
                                                       float eps) {
    __shared__ float s_r[256];
    const uint32_t t = blockIdx.x, tid = threadIdx.x;
    const float* const o = c32 + (size_t) t * C + (size_t) 2u * Hk * Dk;
    if (tid < Hv) {
        float p[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; j < Dv; ++j) {
            const float x = o[(size_t) tid * Dv + j];
            p[j & 3u] += x * x;
        }
        s_r[tid] = 1.0f / sqrtf(((p[0] + p[1]) + (p[2] + p[3])) / (float) Dv + eps);
    }
    __syncthreads();
    for (uint32_t i = tid; i < Hv * Dv; i += 256u) {
        const float zz = (float) z[(size_t) t * Hv * Dv + i];
        out[(size_t) t * Hv * Dv + i] = (_Float16) (norm[i % Dv] * (o[i] * s_r[i / Dv]) * (zz * sigmoid(zz)));
    }
}

// ---- elementwise ---------------------------------------------------------------------------------
__global__ void add_kernel(const _Float16* A, const _Float16* B, _Float16* O, size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) O[idx] = (_Float16) ((float) A[idx] + (float) B[idx]);
}
__global__ void gate_kernel(const _Float16* X, const _Float16* G, _Float16* O, size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) O[idx] = (_Float16) ((float) X[idx] * sigmoid((float) G[idx]));
}

// ---- pointer head --------------------------------------------------------------------------------
// proj [n][p] float32 = x[r] @ (wq if r is its question's decide row, else wk)^T + bias
__global__ void pointer_proj_kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ wq, const _Float16* __restrict__ wk,
                                    const float* __restrict__ bq, const float* __restrict__ bk, const int32_t* __restrict__ decide,
                                    float* __restrict__ proj, uint32_t n, uint32_t p, uint32_t d) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * p) return;
    const uint32_t r = (uint32_t) (idx / p), o = (uint32_t) (idx % p);
    const bool isq = decide[r] == (int32_t) r;
    proj[idx] = dot_h(X + (size_t) r * d, (isq ? wq : wk) + (size_t) o * d, d) + (isq ? bq : bk)[o];
}
// out[i] = scale * proj[rows[i]] . proj[decide[rows[i]]]
__global__ void pointer_score_kernel(const float* __restrict__ proj, const int32_t* __restrict__ decide, const int32_t* __restrict__ rows,
                                     float* __restrict__ out, uint32_t n_out, uint32_t p, float scale) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_out) return;
    const float* k = proj + (size_t) rows[idx] * p;
    const float* q = proj + (size_t) decide[rows[idx]] * p;
    float s[4] = { 0, 0, 0, 0 };
    for (uint32_t i = 0; i < p; ++i) s[i & 3u] += k[i] * q[i];
    out[idx] = ((s[0] + s[1]) + (s[2] + s[3])) * scale;
}

}  // namespace ghk
