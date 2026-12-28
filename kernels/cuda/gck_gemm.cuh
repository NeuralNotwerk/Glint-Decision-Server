// Integer GEMM on NVIDIA tensor cores for sm_80 .. sm_89 (written for and measured on Ada, sm_89):
//
//   acc[t][o] = sum_k a[t][k] * w[o][k]        exact int32 over the whole K
//   out[t][o] = (half) ((float) acc * step[t] * scale[o])        or the int32 sums themselves
//
// s8 x s8 through `mma.sync m16n8k32` and s4 x s4 through `mma.sync m16n8k64` (the long forms: the
// short ones lose 13-15% of the rate on this card). One kernel serves both: a 4-bit operand is
// packed nibbles, so a K step of 32 bytes is 32 codes at 8 bits or 64 at 4, and only the
// instruction differs. Float codes (glint_backend.h, "Float codes") are the third form of it:
// `mma.sync m16n8k32 f32.e4m3.e4m3` takes the operands of the s8 form and adds into float32
// registers, from sm_89 on. Ada has no 4-bit float product: a weight of any format is widened to
// E4M3 bytes at upload, value for value (../glint_float8.h).
//
// Packed 4-bit weights under 8-bit activations (W4A8), and the 4 x 4 product on a card without the 4-bit
// instruction (S4D; NVIDIA removed it from compute capability 9.0 on), run on the 8-bit instruction with
// the nibbles widened in registers. A nibble moved to the upper half of its byte is 16 times its code, so
// one dword of eight nibbles x gives two dwords of bytes, (x << 4) & 0xF0F0F0F0 and x & 0xF0F0F0F0, with no
// sign extension; the sums come out 16 times too large (256 times at 4 x 4) and are shifted back exactly.
// No product is larger than an 8 x 8 one's. For W4A8 the nibbles of a weight are paired differently from
// the 4 x 4 form (relay_kernel, below): byte i of a 16-byte piece holds codes i and i + 16.
//
// Layout (private to this backend). Both operands are plain row-major bytes, a row padded with
// zero codes to a multiple of 128 bytes (`row_bytes`): activations [T][kb], weights [O][kb]. A
// CTA computes a BT x BR tile of the output. It streams K in stages of 128 bytes: every thread
// issues 16-byte `cp.async` copies of both operands into shared memory, ST stages deep, and the
// warps read their fragments back with `ldmatrix`. A row of a stage is 128 bytes, so its eight
// 16-byte pieces are stored rotated by the row number (`sw`): the eight rows one `ldmatrix` reads
// then fall in eight different bank groups. (Sm_90's TMA does this copy and swizzle in hardware;
// Ada has no TMA.) Each warp owns MT x MR accumulator tiles (m16 x n8) and keeps them in registers
// for the whole K; the scales are applied once, at the store.
//
// The fragment maps, proven on the card by the exact sums of tests/test_gemm.cu: `ldmatrix.m8n8` hands lane
// l the four bytes 4 * (l % 4) .. of row l / 4 of each 8 x 16-byte matrix. For the two-register-
// per-row A operand the registers are interleaved by row half: {row g, row g + 8, row g, row g + 8}
// for lane group g = l / 4, so the four matrices of one x4 load are (rows 0-7, bytes 0-15),
// (rows 8-15, bytes 0-15), (rows 0-7, bytes 16-31), (rows 8-15, bytes 16-31). B takes two
// registers a column (a weight row): (bytes 0-15), (bytes 16-31). This orders K inside a step
// differently from the PTX tables, identically for A and B, and a sum does not depend on the order
// of its terms. The same maps hold for the 4-bit forms with two codes a byte, low nibble first.
//
// The loop structure (whole-K int32 registers, two fragment sets ping-ponged over the K steps of a
// stage, one scale at the store) follows Basalt's `src/prefill/i8_gemm.cu` (MIT; adapted there from
// NInfer, Apache-2.0), which targets Blackwell with TMA and an mbarrier ring. No code is shared.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace gck {

constexpr int BK = 128;  // bytes of K per stage: one shared-memory row
constexpr int BS = 16;   // and of NVFP4 block scales: one per 16 of its 256 4-bit codes
enum : int { E4M3H = 0x1108 };  // E4M3 codes on both sides, multiplied as the fp16 numbers they are
enum : int { E4M3 = 0x108, NVFP4 = 0x204 };  // the BITS of float codes (GLINT_CODES_*)
// The same two with a power of two for every 32 inputs of a weight row (mxfp8 as it is stored). A block is one step of K:
// its products start from zero and are scaled in registers before they join the sum.
enum : int { E4M3B = 0x2108, E4M3HB = 0x3108 };
// MXFP4 weights as they are stored, on compute capability 12 only: two E2M1 codes a byte in W4A8's order, the powers of two
// in gemm_args::blocks. `mma.sync ... kind::mxf8f6f4.block_scale` takes the 4-bit codes (each in the middle of a byte) against
// E4M3 and applies one E8M0 scale per 32 inputs and row itself. Its scales are E8M0 only, so NVFP4 weights cannot go this way.
// WRITTEN FROM THE DOCUMENTATION (PTX ISA, "mma" and "Block Scaling for mma.sync"), COMPILED, NEVER RUN.
enum : int { MXF4 = 0x4108 };
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define GCK_HAS_MXF4 1
#else
#define GCK_HAS_MXF4 0
#endif
__host__ __device__ constexpr bool half_form(int bits) { return bits == E4M3H || bits == E4M3HB; }
__host__ __device__ constexpr bool block_form(int bits) { return bits == E4M3B || bits == E4M3HB; }
enum : int { W4A8 = 0x48, S4D = 0x44 };      // and of the products that widen nibbles in registers

// bytes of one packed row of `cols` codes at `bits`, padded to whole stages
inline uint64_t row_bytes(uint64_t cols, uint32_t bits) {
    if (bits == NVFP4) return (cols + 2 * BK - 1) / (2 * BK) * (BK + BS);  // all codes, then all scales (gck_nvfp4.cuh)
    const uint64_t b = bits != 4 ? cols : (cols + 1) / 2;
    return (b + BK - 1) / BK * BK;
}

enum : int { OUT_F16 = 0, OUT_I32 = 1 };
template <int BITS> struct acc_of { typedef int type; };
template <> struct acc_of<E4M3> { typedef float type; };
template <> struct acc_of<E4M3H> { typedef float type; };
template <> struct acc_of<E4M3B> { typedef float type; };
template <> struct acc_of<E4M3HB> { typedef float type; };
template <> struct acc_of<MXF4> { typedef float type; };

struct gemm_args {
    const uint8_t * a;      // [T][kb]
    const uint8_t * w;      // [O][kb]
    const float *   step;   // [T]      (OUT_F16)
    const float *   scale;  // [O]      (OUT_F16)
    void *          out;    // half or int32 [T][ld]
    int64_t         ld;     // elements between output rows
    int64_t         kb;     // bytes a row of the activations
    int64_t         kw;     // and of the weights
    const uint8_t * blocks; // [ceil(O / 2)][stages * 4][2]: a block's power of two for the two rows, as a float's exponent bits, which is E8M0 (block_form, MXF4)
    int             T, O;
    int             stages;     // kb / BK
    int             tok_tiles;  // ceil(T / BT)
    int             row_tiles;  // ceil(O / BR)
    int             group;      // raster: token tiles walked together (see tile_of)
};

__device__ __forceinline__ unsigned su(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void * dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
template <int BITS> __device__ __forceinline__ void mma_int(int (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    if (BITS != 4)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900  // the host never lists the pair on later cards
    else
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
template <int BITS> __device__ __forceinline__ void mma_int(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    // The running sum is added in registers, not by the instruction: an RTX 40 aligns the 16 products it adds to the largest
    // number there, the accumulator included, and drops what lies below about 2^-14 of it. A long sum would lose more and more.
    float d[4];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f));
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = __fadd_rn(c[j], d[j]);
#endif
}
__device__ __forceinline__ unsigned lo16(unsigned x) { return (x << 4) & 0xF0F0F0F0u; }  // 16 x the low nibbles' codes
__device__ __forceinline__ unsigned hi16(unsigned x) { return x & 0xF0F0F0F0u; }
__device__ __forceinline__ unsigned lo_mid(unsigned x) { return (x << 2) & 0x3C3C3C3Cu; }  // the low nibbles in the middle of their bytes
__device__ __forceinline__ unsigned hi_mid(unsigned x) { return (x >> 2) & 0x3C3C3C3Cu; }
// scale: the E8M0 byte of this quad's weight row (lane l holds row l / 4, and the first thread of a quad gives it). The activations' is 1.
__device__ __forceinline__ void mma_mxf4(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2], unsigned scale) {
#if GCK_HAS_MXF4
    float d[4];  // the sum is made in registers, as for E4M3 x E4M3
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10}, {%11}, {%13,%13}, {%12}, {%13,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "r"(0x7F7F7F7Fu), "r"(scale), "h"((unsigned short) 0));
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = __fadd_rn(c[j], d[j]);
#endif
}
// Two E4M3 bytes (the low or the high half of a register) as two fp16 numbers of 2^-8 their value: the 7 bits move into the
// fp16's exponent and fraction, whose bias is 8 more, and subnormals stay subnormals.
__device__ __forceinline__ unsigned half8(unsigned x) {
    const unsigned y = (x & 0xFFu) | ((x & 0xFF00u) << 8);
    return ((y & 0x00800080u) << 8) | ((y & 0x007F007Fu) << 7);
}
__device__ __forceinline__ void mma_half(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldsm2(unsigned & r0, unsigned & r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Re-pairs a weight's nibbles in place, 16 bytes (32 codes) at a time: from two consecutive codes a byte
// (the file's order, which the 4 x 4 products read) to codes i and i + 16 in byte i (which W4A8 reads), or back.
__global__ void relay_kernel(uint4 * w, int64_t n, int to_half) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint4    v = w[i];
        const unsigned a[4] = { v.x, v.y, v.z, v.w };
        unsigned       o[4] = { 0, 0, 0, 0 };
        for (int c = 0; c < 32; ++c) {
            const int file = c, half = (c & 15) * 2 + (c >> 4), from = to_half ? file : half, to = to_half ? half : file;
            o[to >> 3] |= ((a[from >> 3] >> ((from & 7) * 4)) & 0xFu) << ((to & 7) * 4);
        }
        w[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// where the 16-byte piece holding `byte` of row `row` sits in a stage
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// A tile shape: BT tokens x BR weight rows a CTA, WT x WR warps, ST stages in flight.
template <int BT_, int BR_, int WT_, int WR_, int ST_> struct tile {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int NT    = WT * WR * 32;
    static constexpr int WTOK  = BT / WT, WROW = BR / WR;
    static constexpr int MT    = WTOK / 16, MR = WROW / 8;
    static constexpr int STAGE = (BT + BR) * BK;
    static constexpr int SMEM  = ST * STAGE;
    static_assert(WTOK % 16 == 0 && WROW % 16 == 0 && SMEM <= 99 * 1024 && ST >= 2, "tile shape");
    static_assert(((BT + BR) * 8) % NT == 0, "every thread issues the same number of copies");
};

// The raster: `group` token tiles at a time, token tiles fastest inside a group, then the next
// row tile. CTAs running together then share one weight tile (read from L2 once a group) while
// the group's activations stay in L2 as the row tiles sweep by.
__device__ __forceinline__ void tile_of(const gemm_args & p, int b, int & row_tile, int & tok_tile) {
    const int first = b / (p.group * p.row_tiles) * p.group;
    const int gsz   = min(p.group, p.tok_tiles - first), in = b - first * p.row_tiles;
    row_tile = in / gsz;
    tok_tile = first + in % gsz;
}

template <class C, int BITS, int OUT>
__global__ void __launch_bounds__(C::NT) gemm_kernel(const gemm_args p) {
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    int       row_tile, tok_tile;
    tile_of(p, (int) blockIdx.x, row_tile, tok_tile);
    const int tok0 = tok_tile * C::BT, row0 = row_tile * C::BR;

    // this thread's copies of one stage: pieces tid, tid + NT, ... of the (BT + BR) x 8 pieces
    auto issue = [&](int kt, int slot) {
        unsigned char * as = smem + slot * C::STAGE;
        unsigned char * ws = as + C::BT * BK;
        const int64_t   k0 = (int64_t) kt * BK;
#pragma unroll
        for (int i = tid; i < (C::BT + C::BR) * 8; i += C::NT) {
            const int r = i >> 3, c = (i & 7) << 4;
            if (r < C::BT) {
                if (tok0 + r < p.T) cp16(as + sw(r, c), p.a + (int64_t) (tok0 + r) * p.kb + k0 + c);
            } else if (row0 + r - C::BT < p.O) {
                // packed under 8-bit activations a stage is 64 bytes of the weight's row
                if (BITS != W4A8 && BITS != MXF4) cp16(ws + sw(r - C::BT, c), p.w + (int64_t) (row0 + r - C::BT) * p.kw + k0 + c);
                else if (c < BK / 2) cp16(ws + sw(r - C::BT, c), p.w + (int64_t) (row0 + r - C::BT) * p.kw + k0 / 2 + c);
            }
        }
    };

    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;

    typename acc_of<BITS>::type acc[C::MT][C::MR][4];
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
    // block_form, MXF4: the scales of the stage at hand (sb) and of the next, a row pair of this thread each: the pair it stores,
    // or for MXF4 the one with the row its quad multiplies
    unsigned  sb[C::MR][2] = {}, sn[C::MR][2] = {};
    const int pair0 = (row0 + wrw * C::WROW) / 2 + (BITS == MXF4 ? lane >> 3 : lane & 3);
    auto      scales = [&](int kt) {
#pragma unroll
        for (int mr = 0; mr < C::MR; ++mr) {
            const uint2 v = *reinterpret_cast<const uint2 *>(p.blocks + ((int64_t) (pair0 + mr * 4) * p.stages + kt) * 8);
            sn[mr][0] = v.x; sn[mr][1] = v.y;
        }
    };
    if constexpr (block_form(BITS) || BITS == MXF4) scales(0);
    for (int kt = 0; kt < p.stages; ++kt) {
        if constexpr (block_form(BITS) || BITS == MXF4) {
#pragma unroll
            for (int j = 0; j < C::MR * 2; ++j) sb[j / 2][j % 2] = sn[j / 2][j % 2];
            if (kt + 1 < p.stages) scales(kt + 1);
        }
        cp_wait<C::ST - 2>();  // this thread's copies of stage kt have landed
        __syncthreads();       // everyone's have, and everyone is done reading the slot refilled next
        const int nk = kt + C::ST - 1;
        if (nk < p.stages) issue(nk, nk % C::ST);
        cp_commit();
        const unsigned char * as = smem + (kt % C::ST) * C::STAGE;
        const unsigned char * ws = as + C::BT * BK;
        unsigned af[2][C::MT][4], bf[2][C::MR][2];
        auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < C::MR; mr += 2) {
                if (BITS == W4A8 || BITS == MXF4) {
                    unsigned x0, x1;
                    ldsm2(x0, x1, su(ws + sw(wrw * C::WROW + mr * 8 + (lane & 15), ks * 16)));
                    if (BITS == MXF4) { b[mr][0] = lo_mid(x0); b[mr][1] = hi_mid(x0); b[mr + 1][0] = lo_mid(x1); b[mr + 1][1] = hi_mid(x1); }
                    else { b[mr][0] = lo16(x0); b[mr][1] = hi16(x0); b[mr + 1][0] = lo16(x1); b[mr + 1][1] = hi16(x1); }
                } else ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
            }
        };
        load(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
            float d[C::MT][C::MR][4];  // block_form: this step's products alone
            if constexpr (block_form(BITS))
#pragma unroll
                for (int j = 0; j < C::MT * C::MR * 4; ++j) d[j / (C::MR * 4)][j / 4 % C::MR][j % 4] = 0.0f;
            if constexpr (BITS == S4D) {  // the low nibbles of both sides, then the high ones
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a8[C::MT][4], b8[C::MR][2];
#pragma unroll
                    for (int j = 0; j < C::MT * 4; ++j) a8[j / 4][j % 4] = half ? hi16(af[slot][j / 4][j % 4]) : lo16(af[slot][j / 4][j % 4]);
#pragma unroll
                    for (int j = 0; j < C::MR * 2; ++j) b8[j / 2][j % 2] = half ? hi16(bf[slot][j / 2][j % 2]) : lo16(bf[slot][j / 2][j % 2]);
#pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                        for (int mr = 0; mr < C::MR; ++mr) mma_int<8>(acc[mt][mr], a8[mt], b8[mr]);
                }
            } else if constexpr (half_form(BITS)) {  // bytes 0, 1 of every four, then 2, 3: a sum has no order
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned ah[C::MT][4], bh[C::MR][2];
#pragma unroll
                    for (int j = 0; j < C::MT * 4; ++j) ah[j / 4][j % 4] = half8(af[slot][j / 4][j % 4] >> (16 * half));
#pragma unroll
                    for (int j = 0; j < C::MR * 2; ++j) bh[j / 2][j % 2] = half8(bf[slot][j / 2][j % 2] >> (16 * half));
#pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                        for (int mr = 0; mr < C::MR; ++mr) {
                            if constexpr (block_form(BITS)) mma_half(d[mt][mr], ah[mt], bh[mr]);
                            else mma_half(acc[mt][mr], ah[mt], bh[mr]);
                        }
                }
            } else if constexpr (BITS == MXF4) {
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const unsigned scale = sb[mr][ks / 2] >> (16 * (ks % 2) + 8 * (lane >> 2 & 1)) & 0xFFu;
#pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt) mma_mxf4(acc[mt][mr], af[slot][mt], bf[slot][mr], scale);
                }
            } else {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    if constexpr (block_form(BITS)) mma_int<BITS>(d[mt][mr], af[slot][mt], bf[slot][mr]);
                    else mma_int<BITS>(acc[mt][mr], af[slot][mt], bf[slot][mr]);
                }
            }
            if constexpr (block_form(BITS))
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const unsigned x  = sb[mr][ks / 2] >> (16 * (ks % 2));
                    const float    s0 = __uint_as_float((x & 0xFFu) << 23), s1 = __uint_as_float((x >> 8 & 0xFFu) << 23);
#pragma unroll
                    for (int j = 0; j < C::MT * 4; ++j) acc[j / 4][mr][j % 4] = __fmaf_rn(d[j / 4][mr][j % 4], j % 2 ? s1 : s0, acc[j / 4][mr][j % 4]);
                }
        }
    }

    if constexpr (half_form(BITS))
#pragma unroll
        for (int j = 0; j < C::MT * C::MR * 4; ++j) acc[j / (C::MR * 4)][j / 4 % C::MR][j % 4] *= 65536.0f;
    if constexpr (BITS == W4A8 || BITS == S4D)
#pragma unroll
        for (int j = 0; j < C::MT * C::MR * 4; ++j) acc[j / (C::MR * 4)][j / 4 % C::MR][j % 4] >>= BITS == S4D ? 8 : 4;

    // store: accumulator j of lane (g, q) is token g + 8 * (j / 2), output 2 * q + (j % 2) of its tile
    const int  g = lane >> 2, c2 = 2 * (lane & 3);
    const bool pairs = (p.ld & 1) == 0;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * C::WTOK + mt * 16 + g + h * 8;
            if (tk >= p.T) continue;
            if (OUT == OUT_I32) {
                int * orow = static_cast<int *>(p.out) + (int64_t) tk * p.ld;
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = row0 + wrw * C::WROW + mr * 8 + c2;
                    if (r < p.O) orow[r] = (int) acc[mt][mr][2 * h];
                    if (r + 1 < p.O) orow[r + 1] = (int) acc[mt][mr][2 * h + 1];
                }
            } else {
                __half *    orow = static_cast<__half *>(p.out) + (int64_t) tk * p.ld;
                const float st   = p.step[tk];
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = row0 + wrw * C::WROW + mr * 8 + c2;
                    if (r + 1 < p.O && pairs) {  // two outputs a store when rows start on an even element
                        const float2 sc = *reinterpret_cast<const float2 *>(p.scale + r);
                        *reinterpret_cast<__half2 *>(orow + r) =
                            __floats2half2_rn(__fmul_rn(__fmul_rn((float) acc[mt][mr][2 * h], st), sc.x), __fmul_rn(__fmul_rn((float) acc[mt][mr][2 * h + 1], st), sc.y));
                    } else {
                        if (r < p.O) orow[r] = __float2half_rn(__fmul_rn(__fmul_rn((float) acc[mt][mr][2 * h], st), p.scale[r]));
                        if (r + 1 < p.O) orow[r + 1] = __float2half_rn(__fmul_rn(__fmul_rn((float) acc[mt][mr][2 * h + 1], st), p.scale[r + 1]));
                    }
                }
            }
        }
}

// the value the fused store writes, for references on the host: (float(acc) * step) * scale, to nearest half
// (see tests/ref.hpp)

using tile_big   = tile<128, 256, 2, 4, 2>;  // 96 KiB of shared memory: one CTA a multiprocessor
using tile_mid   = tile<64, 128, 2, 4, 2>;   // 48 KiB
using tile_small = tile<32, 128, 1, 4, 2>;   // 40 KiB

enum : int { TILE_AUTO = 0, TILE_BIG = 1, TILE_MID = 2, TILE_SMALL = 3 };

struct gemm_tuning {
    int tile  = TILE_AUTO;
    int group = 0;        // 0 = by the size of the activations against l2_bytes
    int64_t l2_bytes = 0; // the device's L2 cache (0: unknown, tokens fastest)
    int sms = 0;          // multiprocessors (0: unknown)
};

template <class C, int BITS, int OUT> inline cudaError_t gemm_launch_as(gemm_args p, const gemm_tuning & tu, cudaStream_t stream) {
    static bool      once = false;  // one device per process is assumed for this attribute; setting it again is harmless
    if (!once) {
        cudaError_t e = cudaFuncSetAttribute(gemm_kernel<C, BITS, OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        if (e != cudaSuccess) return e;
        once = true;
    }
    p.tok_tiles = (p.T + C::BT - 1) / C::BT;
    p.row_tiles = (p.O + C::BR - 1) / C::BR;
    p.stages    = (int) (p.kb / BK);
    int group   = tu.group;
    if (group <= 0) {
        // tokens fastest while the activations fit in half the L2 beside a weight tile; else in groups that do
        const int64_t act = (int64_t) p.T * p.kb, budget = tu.l2_bytes > 0 ? tu.l2_bytes / 2 : INT64_MAX;
        group = act <= budget ? p.tok_tiles : (int) (budget / ((int64_t) C::BT * p.kb));
    }
    p.group = group < 1 ? 1 : group > p.tok_tiles ? p.tok_tiles : group;
    gemm_kernel<C, BITS, OUT><<<p.tok_tiles * p.row_tiles, C::NT, C::SMEM, stream>>>(p);
    return cudaGetLastError();
}

// Launch one product. p.a, p.w, p.out, p.ld, p.kb, p.T, p.O (and step / scale for OUT_F16) are the
// caller's; the rest is filled in here. Asynchronous on `stream`.
template <int BITS, int OUT> inline cudaError_t gemm_launch(const gemm_args & p, const gemm_tuning & tu, cudaStream_t stream) {
    int t = tu.tile;
    if (t == TILE_AUTO) {
        // the largest tile that still gives every multiprocessor work
        const int     sms = tu.sms > 0 ? tu.sms : 128;
        const int64_t big = (int64_t) ((p.T + 127) / 128) * ((p.O + 255) / 256), mid = (int64_t) ((p.T + 63) / 64) * ((p.O + 127) / 128);
        t = big >= sms ? TILE_BIG : mid >= 2 * sms ? TILE_MID : TILE_SMALL;
    }
    if (t == TILE_BIG) return gemm_launch_as<tile_big, BITS, OUT>(p, tu, stream);
    if (t == TILE_MID) return gemm_launch_as<tile_mid, BITS, OUT>(p, tu, stream);
    return gemm_launch_as<tile_small, BITS, OUT>(p, tu, stream);
}

}  // namespace gck
