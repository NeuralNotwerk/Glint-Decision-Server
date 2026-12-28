// NVFP4 x NVFP4 on NVIDIA tensor cores: both operands E2M1 codes with an E4M3 scale for every 16 inputs.
//
//   out[t][o] = (half) (sum_k Sa[t][k / 16] a[t][k] * Sw[o][k / 16] w[o][k] * step[t] * scale[o])      float32 sums
//
// Two ways to the same sum, chosen when the device is opened (nvfp4_native_probe) or by the option nvfp4=:
//
//   native   `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 ... .f32.e2m1.e2m1.f32.ue4m3`: the
//            tensor core takes packed codes and four scale bytes a row. PTX has it for the targets sm_120a (GeForce
//            RTX 50, compute capability 12.0) and sm_121a only, and only with BOTH sides in this form: its mixed form
//            (.kind::mxf8f6f4, 4-bit weights against FP8) takes powers of two for scales, so NVFP4 weights against FP8
//            activations are not a native product anywhere. Data-centre Blackwell (sm_100, sm_103) has the product in another
//            instruction, tcgen05.mma, with a kernel of its own: gck_nvfp4_sm100.cuh.
//            WRITTEN FROM THE DOCUMENTATION AND ASSEMBLED, NEVER RUN: this project has no Blackwell card.
//            docs/testing-nvfp4-blackwell.md says how to run it.
//   decoded  every other card: each code times its scale is a fp16 number exactly (6 significant bits, 2^-10 to 2688),
//            made in registers from the same packed rows, and multiplied by the fp16 form of mma.sync.
//
// Sources: PTX ISA, "mma" and "Block Scaling for mma.sync" (tables 44 to 46: which bytes and which lanes give the
// scales); CUTLASS (BSD-3), include/cute/arch/mma_sm120.hpp and atom/mma_traits_sm120.hpp, for the operand order and
// the fragment layouts. No code is shared.
//
// The loop is gck_gemm.cuh's. A row of either operand is [stages x 128 code bytes][stages x 16 scale bytes], so a stage
// of K (256 inputs) brings nine 16-byte pieces a row. Fragments: lane l holds inputs 8 (l % 4) .. + 7 and the same + 32
// of rows l / 4 and l / 4 + 8 (of row l / 4 on the weight's side), which is the layout PTX gives for m16n8k64.
#pragma once

#include "gck_gemm.cuh"
#include "gck_nvfp4_sm100.cuh"

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define GCK_HAS_NVF4 1
#else
#define GCK_HAS_NVF4 0
#endif

namespace gck {

// Which native kernel the code that the driver picked for this device holds: 0 none, 1 mma.sync, 2 tcgen05.mma
__global__ void nvfp4_native_probe(int * out) { *out = GCK_HAS_NVF4 ? 1 : GCK_HAS_TCGEN05 ? 2 : 0; }

__device__ __forceinline__ void mma_nvf4(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2], unsigned sa, unsigned sb) {
#if GCK_HAS_NVF4
    // {byte 0, lanes 0 and 1 of a quad} give the two token rows' scales, {byte 0, lane 0} the weight row's
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "h"((unsigned short) 0));
#endif
}
__device__ __forceinline__ void mma_f16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Eight codes and their scale byte as eight fp16 values, exactly. An E2M1 code moved to the top of a fp16's exponent and
// fraction (the subnormal 0.5 too) reads 2^-14 of its value.
__device__ __forceinline__ void decode8(unsigned codes, unsigned scale, unsigned (&out)[4]) {
    const float s = __half2float(__ushort_as_half((unsigned short) ((scale & 0x7F) << 7))) * (0x1p8f * 0x1p14f);  // E4M3 the same way: 2^-8
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned p = codes >> (8 * i);
        const unsigned h = ((p & 7) << 9) | ((p & 8) << 12) | ((p & 0x70) << 21) | ((p & 0x80) << 24);
        const float2   v = __half22float2(*reinterpret_cast<const __half2 *>(&h));
        const __half2  r = __floats2half2_rn(v.x * s, v.y * s);
        out[i] = *reinterpret_cast<const unsigned *>(&r);
    }
}

template <class C, bool NATIVE>
__global__ void __launch_bounds__(C::NT) nvfp4_kernel(const gemm_args p) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int ROWS = C::BT + C::BR, STAGE = ROWS * (BK + BS);
    const int     tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    int           row_tile, tok_tile;
    tile_of(p, (int) blockIdx.x, row_tile, tok_tile);
    const int     tok0 = tok_tile * C::BT, row0 = row_tile * C::BR;
    const int64_t scales = (int64_t) p.stages * BK;  // where a row's scales start

    // this thread's copies of one stage: pieces tid, tid + NT, ... of ROWS x 9; the ninth of a row is its scales
    auto issue = [&](int kt, int slot) {
        unsigned char * st = smem + slot * STAGE;
#pragma unroll
        for (int i = tid; i < ROWS * 9; i += C::NT) {
            const int       r = i < ROWS * 8 ? i >> 3 : i - ROWS * 8, c = (i & 7) << 4;
            const bool      tok = r < C::BT;
            const int       at  = tok ? tok0 + r : row0 + r - C::BT;
            const uint8_t * src = (tok ? p.a : p.w) + (int64_t) at * p.kb;
            if (at >= (tok ? p.T : p.O)) continue;
            if (i < ROWS * 8) cp16(st + (tok ? 0 : C::BT * BK) + sw(tok ? r : r - C::BT, c), src + (int64_t) kt * BK + c);
            else cp16(st + ROWS * BK + r * BS, src + scales + (int64_t) kt * BS);
        }
    };

    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, q = lane & 3;

    float acc[C::MT][C::MR][4];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int mr = 0; mr < C::MR; ++mr)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[mt][mr][j] = 0;

#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) {
        if (s < p.stages) issue(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < p.stages; ++kt) {
        cp_wait<C::ST - 2>();
        __syncthreads();
        const int nk = kt + C::ST - 1;
        if (nk < p.stages) issue(nk, nk % C::ST);
        cp_commit();
        const unsigned char * as = smem + (kt % C::ST) * STAGE, * ws = as + C::BT * BK;
        const unsigned char * sa = as + ROWS * BK, * sb = sa + C::BT * BS;
#pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {  // 64 inputs, four blocks a step
            unsigned a[C::MT][4], b[C::MR][2];
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < C::MR; mr += 2)
                ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
            // the four scale bytes of token row g + 8 * half and of weight row g
            auto scale_a = [&](int mt, int half) { return *reinterpret_cast<const unsigned *>(sa + (wtk * C::WTOK + mt * 16 + g + 8 * half) * BS + ks * 4); };
            auto scale_b = [&](int mr) { return *reinterpret_cast<const unsigned *>(sb + (wrw * C::WROW + mr * 8 + g) * BS + ks * 4); };
            if (NATIVE) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    const unsigned x = scale_a(mt, q & 1);
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) mma_nvf4(acc[mt][mr], a[mt], b[mr], x, scale_b(mr));
                }
            } else {
                // register pair h holds blocks 2 h and 2 h + 1; this lane's eight inputs are in the first or the second
                const int shift0 = (q >> 1) * 8, shift1 = shift0 + 16;
                unsigned  bv[C::MR][2][4];
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const unsigned y = scale_b(mr);
                    decode8(b[mr][0], y >> shift0, bv[mr][0]);
                    decode8(b[mr][1], y >> shift1, bv[mr][1]);
                }
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    const unsigned x0 = scale_a(mt, 0), x1 = scale_a(mt, 1);
                    unsigned       av[4][4];
                    decode8(a[mt][0], x0 >> shift0, av[0]);
                    decode8(a[mt][1], x1 >> shift0, av[1]);
                    decode8(a[mt][2], x0 >> shift1, av[2]);
                    decode8(a[mt][3], x1 >> shift1, av[3]);
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int e = 0; e < 4; e += 2)
                                mma_f16(acc[mt][mr], av[2 * h][e], av[2 * h + 1][e], av[2 * h][e + 1], av[2 * h + 1][e + 1], bv[mr][h][e], bv[mr][h][e + 1]);
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // accumulator j: token g + 8 (j / 2), output 2 q + j % 2
            const int tk = tok0 + wtk * C::WTOK + mt * 16 + g + (j >> 1) * 8;
            if (tk >= p.T) continue;
#pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) {
                const int r = row0 + wrw * C::WROW + mr * 8 + 2 * q + (j & 1);
                if (r < p.O) static_cast<__half *>(p.out)[(int64_t) tk * p.ld + r] = __float2half_rn(__fmul_rn(__fmul_rn(acc[mt][mr][j], p.step[tk]), p.scale[r]));
            }
        }
}

template <class C, bool NATIVE> inline cudaError_t nvfp4_launch_as(gemm_args p, const gemm_tuning & tu, cudaStream_t stream) {
    constexpr int SMEM = C::ST * (C::BT + C::BR) * (BK + BS);
    static_assert(SMEM <= 99 * 1024, "tile shape");
    static bool   once = false;
    if (!once) {
        cudaError_t e = cudaFuncSetAttribute(nvfp4_kernel<C, NATIVE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (e != cudaSuccess) return e;
        once = true;
    }
    p.tok_tiles = (p.T + C::BT - 1) / C::BT;
    p.row_tiles = (p.O + C::BR - 1) / C::BR;
    p.stages    = (int) (p.kb / (BK + BS));
    const int64_t act = (int64_t) p.T * p.kb, budget = tu.l2_bytes > 0 ? tu.l2_bytes / 2 : INT64_MAX;
    const int     group = tu.group > 0 ? tu.group : act <= budget ? p.tok_tiles : (int) (budget / ((int64_t) C::BT * p.kb));
    p.group = group < 1 ? 1 : group > p.tok_tiles ? p.tok_tiles : group;
    nvfp4_kernel<C, NATIVE><<<p.tok_tiles * p.row_tiles, C::NT, SMEM, stream>>>(p);
    return cudaGetLastError();
}

// As gemm_launch, fp16 out. The large tile of the integer product does not fit beside its scales: the other two serve.
// native: what nvfp4_native_probe answered, or 0 to decode.
inline cudaError_t nvfp4_launch(const gemm_args & p, const gemm_tuning & tu, int native, cudaStream_t stream) {
    if (native == 2) return nvfp4_tcgen05_launch(p, tu, stream);
    const int     sms = tu.sms > 0 ? tu.sms : 128;
    const int64_t mid = (int64_t) ((p.T + 63) / 64) * ((p.O + 127) / 128);
    const bool    big = tu.tile == TILE_AUTO ? mid >= 2 * sms : tu.tile != TILE_SMALL;
    if (native) return big ? nvfp4_launch_as<tile_mid, true>(p, tu, stream) : nvfp4_launch_as<tile_small, true>(p, tu, stream);
    return big ? nvfp4_launch_as<tile_mid, false>(p, tu, stream) : nvfp4_launch_as<tile_small, false>(p, tu, stream);
}

// NVFP4 activation codes (glint_backend.h, "Float codes"), one row a block of threads, one block of 16 inputs a thread.
__global__ void quantize_nvfp4_kernel(const __half * __restrict__ x, uint8_t * __restrict__ codes, float * __restrict__ step, int d, int64_t kb) {
    __shared__ float sm[32];
    const __half *   xr = x + (int64_t) blockIdx.x * d;
    const int        hop = 16 * blockDim.x;
    auto top = [&](int k) {
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(__half2float(xr[k + i])));
        return m;
    };
    float m = 0.0f;
    for (int k = 16 * threadIdx.x; k < d; k += hop) m = fmaxf(m, top(k));
    const float st = glf::nvfp4_step(block_reduce<true>(m, sm));
    if (threadIdx.x == 0) step[blockIdx.x] = st;
    uint8_t * cr = codes + (int64_t) blockIdx.x * kb, * sr = cr + kb / (BK + BS) * BK;
    for (int k = 16 * threadIdx.x; k < d; k += hop) {
        const uint8_t s = glf::nvfp4_block(top(k), st);
        const float   unit = st * glf::e4m3_value(s);
        unsigned      w[2] = { 0, 0 };
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i >> 3] |= (unsigned) glf::e2m1_code(__fdiv_rn(__half2float(xr[k + i]), unit)) << (4 * (i & 7));
        sr[k / 16] = s;
        *reinterpret_cast<uint2 *>(cr + k / 2) = make_uint2(w[0], w[1]);
    }
}

}  // namespace gck
