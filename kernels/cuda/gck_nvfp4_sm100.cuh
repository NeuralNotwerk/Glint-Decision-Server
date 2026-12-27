// NVFP4 x NVFP4 on data-centre Blackwell (sm_100: B100, B200, GB200; sm_103: GB300): `tcgen05.mma` with E4M3 block scales.
// WRITTEN FROM THE DOCUMENTATION AND ASSEMBLED, NEVER RUN: this project has no such card.
// docs/testing-nvfp4-blackwell.md says how to run it.
//
// These cards have no `mma.sync` for the product. One thread starts it for a whole tile, both operands are read from shared
// memory by the hardware, the sums stay in tensor memory (TMEM, 128 lanes of 32-bit columns) and the block scales have to be
// there too. A block of the grid is 128 tokens x 128 weight rows and four warps:
//
//   shared memory   ST stages of K, each [tokens x 128 code bytes][weight rows x 128][4 steps x (512 + 512) scale bytes]
//   tensor memory   columns 0..127 the sums, 128..131 the tokens' scales, 132..135 the weight rows'
//
// A stage is 256 inputs, so four products of K = 64. Thread 0 copies one step's scales to tensor memory and starts its
// product, four times; the hardware runs copies and products in that order, so one place for the scales is enough. The
// stage's end is seen on an mbarrier, after which its shared memory is filled again.
//
// Sources: PTX ISA 9.x, "Tensorcore 5th Generation" (9.7.18): tables 49 (shared memory descriptor), 53 (instruction
// descriptor), 69 (types), figures 241 and 259 (where a row's four scale bytes lie), 218 (which warp reads which rows), and
// "Memory Consistency Model" for the order of copies and products. No code is shared with any other project.
#pragma once

#include "gck_gemm.cuh"

#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#if __CUDA_ARCH_FAMILY_SPECIFIC__ == 1000 || __CUDA_ARCH_FAMILY_SPECIFIC__ == 1030
#define GCK_HAS_TCGEN05 1
#endif
#endif
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
#undef GCK_HAS_TCGEN05
#define GCK_HAS_TCGEN05 1
#endif
#ifndef GCK_HAS_TCGEN05
#define GCK_HAS_TCGEN05 0
#endif

namespace gck {

namespace tc5 {
constexpr int M = 128, N = 128, ST = 3, WARPS = 4, NT = WARPS * 32;
constexpr int STEPS = BK / 32;                                  // products of 64 inputs in a stage
constexpr int SF    = 32 * 16;                                  // one operand's scales for one step: 32 lanes x 4 columns
constexpr int STAGE = (M + N) * BK + STEPS * 2 * SF;
constexpr int COLUMNS = 256, COL_SA = N, COL_SB = N + 4;        // an allocation is a power of two

// Table 49. A matrix in rows of 128 bytes under the 128-byte swizzle (sw() in gck_gemm.cuh, the pattern starting on 1024
// bytes), and one of 16-byte rows without a swizzle.
__device__ __forceinline__ uint64_t desc(unsigned addr, unsigned leading, unsigned eight_rows, unsigned swizzle) {
    return (uint64_t) ((addr & 0x3FFFF) >> 4) | (uint64_t) (leading >> 4) << 16 | (uint64_t) (eight_rows >> 4) << 32 | 1ull << 46 | (uint64_t) swizzle << 61;
}
__device__ __forceinline__ uint64_t desc_codes(const void * p) { return desc(su(p), 16, 8 * BK, 2); }
__device__ __forceinline__ uint64_t desc_scales(const void * p) { return desc(su(p), 16, 8 * 16, 0); }
// Table 53 for .kind::mxf4nvf4: E2M1 on both sides, no transpose, UE4M3 scales in 32 lanes with data ids 0, K = 64.
constexpr unsigned IDESC = 1u << 7 | 1u << 10 | (unsigned) (N >> 3) << 17 | 0u << 23 | (unsigned) (M >> 7) << 27;

#if GCK_HAS_TCGEN05
__device__ __forceinline__ void cp4(void * dst, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void scales_to_tmem(unsigned taddr, uint64_t from) {  // 32 rows of 16 bytes, to every warp's lanes
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(from) : "memory");
}
__device__ __forceinline__ void product(unsigned d, uint64_t a, uint64_t b, unsigned sa, unsigned sb, bool add) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n}"
                 ::"r"(d), "l"(a), "l"(b), "r"(IDESC), "r"(sa), "r"(sb), "r"((int) add) : "memory");
}
__device__ __forceinline__ void wait_phase(const uint64_t * bar, unsigned phase) {
    asm volatile("{\n .reg .pred p;\n$tc5_wait_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra.uni $tc5_wait_%=;\n}" ::"r"(su(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ void load16(float (&v)[16], unsigned taddr) {  // 16 columns of this thread's lane
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
                 : "r"(taddr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
#endif
}  // namespace tc5

__global__ void __launch_bounds__(tc5::NT) nvfp4_tcgen05_kernel(const gemm_args p) {
#if GCK_HAS_TCGEN05
    using namespace tc5;
    extern __shared__ __align__(1024) unsigned char smem_1024[];
    auto *        bar  = reinterpret_cast<uint64_t *>(smem_1024 + ST * STAGE);   // one a stage in flight
    auto *        tm   = reinterpret_cast<unsigned *>(bar + ST);
    const int     tid  = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int           row_tile, tok_tile;
    tile_of(p, (int) blockIdx.x, row_tile, tok_tile);
    const int     tok0 = tok_tile * M, row0 = row_tile * N;
    const int64_t scales = (int64_t) p.stages * BK;

    if (warp == 0) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(su(tm)), "r"((unsigned) COLUMNS) : "memory");
    if (tid == 0)
        for (int s = 0; s < ST; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su(bar + s)) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const unsigned t0 = *tm;

    auto issue = [&](int kt, int slot) {
        unsigned char * st = smem_1024 + slot * STAGE, * sf = st + (M + N) * BK;
#pragma unroll
        for (int i = tid; i < (M + N) * 8; i += NT) {
            const int       r = i >> 3, c = (i & 7) << 4, at = r < M ? tok0 + r : row0 + r - M;
            const uint8_t * src = (r < M ? p.a : p.w) + (int64_t) at * p.kb;
            if (at < (r < M ? p.T : p.O)) cp16(st + (r < M ? 0 : M * BK) + sw(r < M ? r : r - M, c), src + (int64_t) kt * BK + c);
        }
#pragma unroll
        for (int i = tid; i < (M + N) * STEPS; i += NT) {  // figures 241, 259: row r's four bytes in lane r % 32, column r / 32
            const int       side = i >= M * STEPS, r = (i >> 2) - side * M, ks = i & 3, at = (side ? row0 : tok0) + r;
            const uint8_t * src = (side ? p.w : p.a) + (int64_t) at * p.kb;
            if (at < (side ? p.O : p.T)) cp4(sf + (2 * ks + side) * SF + (r & 31) * 16 + (r >> 5) * 4, src + scales + (int64_t) kt * BS + ks * 4);
        }
    };

    static_assert(STEPS == 4 && M % 32 == 0 && N % 32 == 0, "scale layout");
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < p.stages) issue(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < p.stages; ++kt) {
        cp_wait<ST - 2>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the tensor core reads what these threads' copies wrote
        __syncthreads();
        if (tid == 0) {
            const unsigned char * st = smem_1024 + (kt % ST) * STAGE, * sf = st + (M + N) * BK;
#pragma unroll
            for (int ks = 0; ks < STEPS; ++ks) {
                scales_to_tmem(t0 + COL_SA, desc_scales(sf + 2 * ks * SF));
                scales_to_tmem(t0 + COL_SB, desc_scales(sf + (2 * ks + 1) * SF));
                product(t0, desc_codes(st + ks * 32), desc_codes(st + M * BK + ks * 32), t0 + COL_SA, t0 + COL_SB, kt + ks > 0);
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(su(bar + kt % ST)) : "memory");
        }
        const int nk = kt + ST - 1;  // goes where stage kt - 1 lies
        if (nk < p.stages) {
            if (kt > 0) wait_phase(bar + (kt - 1) % ST, ((kt - 1) / ST) & 1);
            issue(nk, nk % ST);
        }
        cp_commit();
    }
    wait_phase(bar + (p.stages - 1) % ST, ((p.stages - 1) / ST) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // figure 218: warp w reads lanes 32 w .. + 31, which are tokens 32 w .. + 31
    const int tk = tok0 + tid;
#pragma unroll
    for (int n = 0; n < N; n += 16) {
        float v[16];
        load16(v, t0 + ((unsigned) (warp * 32) << 16) + n);
        if (tk < p.T)
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int r = row0 + n + j;
                if (r < p.O) static_cast<__half *>(p.out)[(int64_t) tk * p.ld + r] = __float2half_rn(__fmul_rn(__fmul_rn(v[j], p.step[tk]), p.scale[r]));
            }
    }
    (void) lane;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t0), "r"((unsigned) COLUMNS) : "memory");
#else
    (void) p;
#endif
}

inline cudaError_t nvfp4_tcgen05_launch(gemm_args p, const gemm_tuning & tu, cudaStream_t stream) {
    constexpr int SMEM = tc5::ST * (tc5::STAGE + 8) + 8;
    static bool   once = false;
    if (!once) {
        cudaError_t e = cudaFuncSetAttribute(nvfp4_tcgen05_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (e != cudaSuccess) return e;
        once = true;
    }
    p.tok_tiles = (p.T + tc5::M - 1) / tc5::M;
    p.row_tiles = (p.O + tc5::N - 1) / tc5::N;
    p.stages    = (int) (p.kb / (BK + BS));
    const int64_t act = (int64_t) p.T * p.kb, budget = tu.l2_bytes > 0 ? tu.l2_bytes / 2 : INT64_MAX;
    const int     group = tu.group > 0 ? tu.group : act <= budget ? p.tok_tiles : (int) (budget / ((int64_t) tc5::M * p.kb));
    p.group = group < 1 ? 1 : group > p.tok_tiles ? p.tok_tiles : group;
    nvfp4_tcgen05_kernel<<<p.tok_tiles * p.row_tiles, tc5::NT, SMEM, stream>>>(p);
    return cudaGetLastError();
}

}  // namespace gck
