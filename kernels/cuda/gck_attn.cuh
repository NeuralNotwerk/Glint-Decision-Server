// Attention on tensor cores, fused: for a tile of query rows of one head, the scores against a
// run of keys (fp16 operands, fp32 sums), the masked softmax and the product with the values
// are computed in registers, key block after key block, and nothing proportional to T * T is
// ever stored. Written for sm_80 .. sm_89 (`mma.sync m16n8k16` fp16, `cp.async`, `ldmatrix`).
//
// A warp owns 16 query rows. Its queries stay in registers as the A fragments of the score
// product for the whole kernel. Keys and values stream through shared memory in stages of KS
// rows (16-byte `cp.async` pieces, swizzled by row so the eight rows an `ldmatrix` reads fall in
// different banks); every warp of the CTA reads the same staged rows. Per 16 keys a warp does:
//   S  (16 x 16)  = Q (16 x D) . K^T           D / 8 mma, keys read with ldmatrix
//   e  = exp(S * scale - m), masked            the softmax runs online: a row keeps its largest
//                                              score so far (m) and its sum (l), and the sums
//                                              are rescaled when m grows
//   O  (16 x D) += e (16 x 16) . V (16 x D)    D / 8 mma: the accumulator registers of S are,
//                                              pair by pair, exactly the A fragment of this
//                                              product; values read with ldmatrix.trans
// and at the end O * sigmoid(gate) / l is stored. Exponentials are rounded to fp16 before they
// are summed, so the normaliser is the sum of what was multiplied.
//
// Masks: a causal window, the set mask, the branch mask (causal, a key after the state seen
// only by its own branch), and the near mask (keys of the row's own sequence, a window each way).
#pragma once

#include "gck_gemm.cuh"

namespace gck {

struct attn_args {
    const __half * qkv;    // [T][(H + 2 Hk) * D], prepared: Q heads, K heads, V heads
    const __half * gate;   // [T][H] logits, or null
    const int *    group;  // [T] (set, branch and near masks); for the near mask then the first row of each row's
                           // sequence and one past its last, [T] each
    __half *       out;    // [T][H * D]
    int64_t        T, cols, state_len;
    int            H, Hk;
    int            q0, nq;    // query rows q0 .. q0 + nq
    int            qtiles;    // CTAs a head
    int            mode;      // the mask: 0 window, 1 set, 2 branch, 3 near
    unsigned       window;
    float          scale;     // 1 / sqrt(D)
    // Branch mask with no state: the rows are chains that see only themselves. Then a CTA is a tile of one chain's
    // queries and reads that chain's keys only, from the chain's first row on, so a row's sums are what they are
    // when its chain runs alone. [n_tiles][3]: first query row, one past the last, the chain's first row. Null: tiles
    // of consecutive rows, keys from row 0.
    const int *    tiles = nullptr;
    int            n_tiles = 0;
};

__device__ __forceinline__ void ldsm4t(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// NS = head_dim / 16; NW warps (16 query rows each); KS key rows a stage; ST stages in flight.
template <int NS, int NW, int KS, int ST>
__global__ void __launch_bounds__(NW * 32) attn_kernel(const attn_args p) {
    constexpr int D = NS * 16, P = D / 8, RB = D * 2, NT = NW * 32, QT = NW * 16;
    constexpr int SWM = (P < 8 ? P : 8) - 1, STAGE = 2 * KS * RB;
    static_assert((2 * KS * P) % NT == 0 && KS % 16 == 0 && ST >= 2, "tile shape");
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int h = blockIdx.x / p.qtiles, qt = blockIdx.x - h * p.qtiles;
    const int64_t i0 = p.tiles ? (int64_t) p.tiles[3 * qt] : (int64_t) p.q0 + (int64_t) qt * QT;
    const int64_t ilast = p.tiles ? (int64_t) p.tiles[3 * qt + 1] - 1 : min((int64_t) p.q0 + p.nq, i0 + QT) - 1;
    const int64_t kbeg = p.tiles ? (int64_t) p.tiles[3 * qt + 2] : p.mode == 3 ? max((int64_t) p.group[p.T + i0], i0 - (int64_t) p.window) : p.mode ? 0 : max((int64_t) 0, i0 + 1 - (int64_t) p.window);
    const int64_t kend = p.mode == 3 ? min((int64_t) p.group[2 * p.T + ilast], ilast + 1 + (int64_t) p.window) : p.mode == 1 ? p.T : ilast + 1;
    const int     stages = (int) ((kend - kbeg + KS - 1) / KS), kvh = h / (p.H / p.Hk);
    const __half * kbase = p.qkv + (int64_t) (p.H + kvh) * D, * vbase = p.qkv + (int64_t) (p.H + p.Hk + kvh) * D;

    // this thread's two query rows (g and g + 8 of the warp's 16); rows past the range compute on a copy of the last one and store nothing
    const int64_t r0 = i0 + warp * 16 + g, r1 = r0 + 8, c0 = min(r0, ilast), c1 = min(r1, ilast);
    unsigned      qf[NS][4];
#pragma unroll
    for (int ks = 0; ks < NS; ++ks) {
        const __half * qa = p.qkv + c0 * p.cols + (int64_t) h * D + ks * 16 + 2 * t, * qb = p.qkv + c1 * p.cols + (int64_t) h * D + ks * 16 + 2 * t;
        qf[ks][0] = *reinterpret_cast<const unsigned *>(qa);
        qf[ks][1] = *reinterpret_cast<const unsigned *>(qb);
        qf[ks][2] = *reinterpret_cast<const unsigned *>(qa + 8);
        qf[ks][3] = *reinterpret_cast<const unsigned *>(qb + 8);
    }
    const bool all0 = p.mode == 1 && c0 < p.state_len, all1 = p.mode == 1 && c1 < p.state_len;
    const int  gi0 = p.mode ? p.group[c0] : 0, gi1 = p.mode ? p.group[c1] : 0;

    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.0f, 0.0f }, o[2 * NS][4];
#pragma unroll
    for (int j = 0; j < 2 * NS; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[j][e] = 0.0f;

    auto issue = [&](int stage, int slot) {
#pragma unroll
        for (int i = tid; i < 2 * KS * P; i += NT) {
            const int     which = i / (KS * P), rem = i - which * KS * P, key = rem / P, c = rem - key * P;
            const int64_t ka = min(kbeg + (int64_t) stage * KS + key, kend - 1);  // a row past the end is a copy of the last: finite, and masked
            cp16(smem + slot * STAGE + which * KS * RB + key * RB + ((c ^ (key & SWM)) << 4), (which ? vbase : kbase) + ka * p.cols + c * 8);
        }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < stages) issue(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < stages; ++kt) {
        cp_wait<ST - 2>();
        __syncthreads();
        const int nk = kt + ST - 1;
        if (nk < stages) issue(nk, nk % ST);
        cp_commit();
        const unsigned char * ksm = smem + (kt % ST) * STAGE;
        const unsigned char * vsm = ksm + KS * RB;
        for (int st = 0; st < KS / 16; ++st) {
            const int64_t j0 = kbeg + (int64_t) kt * KS + st * 16;
            if (j0 >= kend) break;
            float s[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
            {
                const int krow = st * 16 + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
                for (int ks = 0; ks < NS; ++ks) {
                    const int piece = ks * 2 + ((lane >> 3) & 1);
                    unsigned  b00, b01, b10, b11;
                    ldsm4(b00, b01, b10, b11, su(ksm + krow * RB + ((piece ^ (krow & SWM)) << 4)));
                    mma_f16(s[0], qf[ks], b00, b01);
                    mma_f16(s[1], qf[ks], b10, b11);
                }
            }
            // s[n][2 r + e]: this thread's row r (0: g, 1: g + 8), key j0 + 8 n + 2 t + e
            float x[2][4], bm[2] = { -INFINITY, -INFINITY };
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int64_t j = j0 + 8 * n + 2 * t + e;
                    bool          v0 = false, v1 = false;
                    if (j < kend) {
                        if (p.mode) {
                            v0 = all0 || j < p.state_len; v1 = all1 || j < p.state_len;
                            if (!v0 || !v1) {
                                const int gj = p.group[j];
                                v0 = v0 || gi0 == gj; v1 = v1 || gi1 == gj;
                            }
                            if (p.mode == 2) { v0 = v0 && j <= c0; v1 = v1 && j <= c1; }
                            else if (p.mode == 3) {
                                v0 = v0 && j + (int64_t) p.window >= c0 && j <= c0 + (int64_t) p.window;
                                v1 = v1 && j + (int64_t) p.window >= c1 && j <= c1 + (int64_t) p.window;
                            }
                        } else {
                            v0 = j <= c0 && j + (int64_t) p.window > c0; v1 = j <= c1 && j + (int64_t) p.window > c1;
                        }
                    }
                    x[n][e] = v0 ? s[n][e] * p.scale : -INFINITY;
                    x[n][2 + e] = v1 ? s[n][2 + e] * p.scale : -INFINITY;
                    bm[0] = fmaxf(bm[0], x[n][e]); bm[1] = fmaxf(bm[1], x[n][2 + e]);
                }
#pragma unroll
            for (int r = 0; r < 2; ++r) {  // a row's four lanes sit next to each other
                bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 1));
                bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 2));
            }
            if (__any_sync(0xffffffffu, bm[0] > m[0] || bm[1] > m[1])) {
                const float a0 = bm[0] > m[0] ? (m[0] == -INFINITY ? 0.0f : expf(m[0] - bm[0])) : 1.0f;
                const float a1 = bm[1] > m[1] ? (m[1] == -INFINITY ? 0.0f : expf(m[1] - bm[1])) : 1.0f;
                m[0] = fmaxf(m[0], bm[0]); m[1] = fmaxf(m[1], bm[1]);
                l[0] *= a0; l[1] *= a1;
#pragma unroll
                for (int j = 0; j < 2 * NS; ++j) { o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1; }
            }
            unsigned af[4];
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float   ea = x[n][2 * r] > -INFINITY ? expf(x[n][2 * r] - m[r]) : 0.0f, eb = x[n][2 * r + 1] > -INFINITY ? expf(x[n][2 * r + 1] - m[r]) : 0.0f;
                    const __half2 hh = __floats2half2_rn(ea, eb);
                    l[r] += __low2float(hh) + __high2float(hh);
                    af[n * 2 + r] = *reinterpret_cast<const unsigned *>(&hh);
                }
            {
                const int vrow = st * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int j = 0; j < 2 * NS; j += 2) {
                    const int piece = j + (lane >> 4);
                    unsigned  b0, b1, b2, b3;
                    ldsm4t(b0, b1, b2, b3, su(vsm + vrow * RB + ((piece ^ (vrow & SWM)) << 4)));
                    mma_f16(o[j], af, b0, b1);
                    mma_f16(o[j + 1], af, b2, b3);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    }
    const int64_t ocols = (int64_t) p.H * D;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int64_t row = r ? r1 : r0;
        if (row > ilast) continue;
        float f = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        if (p.gate) f *= 1.0f / (1.0f + expf(-__half2float(p.gate[row * p.H + h])));
        __half * orow = p.out + row * ocols + (int64_t) h * D + 2 * t;
#pragma unroll
        for (int j = 0; j < 2 * NS; ++j) *reinterpret_cast<__half2 *>(orow + 8 * j) = __floats2half2_rn(o[j][2 * r] * f, o[j][2 * r + 1] * f);
    }
}

template <int NS, int NW, int KS = 64> inline cudaError_t attn_launch_as(attn_args p, cudaStream_t stream) {
    constexpr int ST = 2, SMEM = ST * 2 * KS * NS * 32;
    static bool   once = false;
    if (!once) {
        cudaError_t e = cudaFuncSetAttribute(attn_kernel<NS, NW, KS, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (e != cudaSuccess) return e;
        once = true;
    }
    p.qtiles = p.tiles ? p.n_tiles : (p.nq + NW * 16 - 1) / (NW * 16);
    if (!p.qtiles) return cudaSuccess;
    attn_kernel<NS, NW, KS, ST><<<p.H * p.qtiles, NW * 32, SMEM, stream>>>(p);
    return cudaGetLastError();
}

// head_dim 32, 64, 128 or 256 (attn_supported); the caller fills everything but qtiles.
inline bool attn_supported(uint64_t head_dim) { return head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256; }
// 128 query rows a CTA when that still gives every multiprocessor one, else 32
inline bool attn_big(int H, int nq, int sms) { return (int64_t) H * ((nq + 127) / 128) >= (sms > 0 ? sms : 128); }
inline cudaError_t attn_launch(const attn_args & p, int head_dim, int sms, cudaStream_t stream) {
    const bool big = attn_big(p.H, p.nq, sms);
    switch (head_dim) {
        case 32: return big ? attn_launch_as<2, 8>(p, stream) : attn_launch_as<2, 2>(p, stream);
        case 64: return big ? attn_launch_as<4, 8>(p, stream) : attn_launch_as<4, 2>(p, stream);
        case 128: return big ? attn_launch_as<8, 8>(p, stream) : attn_launch_as<8, 2>(p, stream);
        default: return big ? attn_launch_as<16, 8, 32>(p, stream) : attn_launch_as<16, 2, 32>(p, stream);  // 32 key rows a stage: two stages fit shared memory
    }
}

}  // namespace gck
