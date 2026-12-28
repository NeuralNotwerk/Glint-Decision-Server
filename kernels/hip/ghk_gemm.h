// ghk_gemm.h: the product of codes for AMD RDNA4 (gfx12, wave32): s8 x s8, s4 x s4, and E4M3 x E4M3.
//
//   acc[t][o] = sum_k a[t][k] * w[o][k]      exact int32 over the whole K
//   y[t][o]   = fp16( float(acc) * (scale[o] * step[t]) )        (or the int32 sums themselves)
//
// Both widths are one kernel over BYTES. v_wmma_i32_16x16x16_iu8 reads 8 bytes a lane as 8 codes;
// v_wmma_i32_16x16x32_iu4 reads the same 8 bytes as 16 nibbles and issues at the same rate, so a
// 4-bit product moves the same bytes per instruction for twice the multiply-accumulates. A "byte
// matrix" below is the codes row-major, one code per byte (s8) or two nibbles per byte, low nibble
// first (s4), which is how the d1q file and the quantizer store them.
//
// Float codes (glint_backend.h, "Float codes") are the same kernel once more: v_wmma_f32_16x16x16_fp8_fp8
// takes the operands of the iu8 form (the same fragments, the same rate) and adds into float32, so the
// accumulators are floats and the sum is right to rounding instead of exact. RDNA4 has no 4-bit float
// product: a weight of any format is widened to E4M3 bytes at upload, value for value (../glint_float8.h).
//
// NVFP4 block scales do not fit E4M3 (a product of a 2-bit and a 4-bit significand does not), so that format is
// held and multiplied as fp16: v_wmma_f32_16x16x16_f16, K = 16 values of 2 bytes, a lane's share 16 bytes (Op::f16).
//
// Fragment map of gfx12 (found on the card by ../probe/hip/iprobe.hip, for all three integer
// forms; the fp8 form's is the same, libr4d/r4d_fp8_wmma.h, Apache-2.0). With lane l, c = l % 16, h = l / 16:
//   A operand  lane l holds A[row c][bytes h*8 .. h*8+7] of the instruction's 16 bytes
//   B operand  lane l holds B[bytes h*8 .. h*8+7][column c]
//   D          slot j of lane l is D[row h*8 + j][column c]
// The weight is A (rows = outputs) and the activation is B (columns = tokens), so a lane's eight
// accumulator slots are eight consecutive outputs of one token: one 16-byte fp16 store.
//
// Packed 4-bit weights under 8-bit activations (Op::s4s8) run on the iu8 form with the nibbles widened in
// registers. A nibble moved to the upper half of its byte is 16 times its code, so a dword of eight nibbles
// x gives two dwords of bytes, (x << 4) & 0xF0F0F0F0 and x & 0xF0F0F0F0, without sign extension; the sums
// come out 16 times too large and are shifted back exactly (no product is larger than an 8 x 8 one's). A
// weight unit then covers two staged tiles, and its nibbles are paired for this use (relay_kernel): fragment
// f of a lane holds the codes of instruction 2f in the low nibbles and of 2f + 1 in the high ones.
//
// Structure (the design of Radiance's int8 prefill tile, libr4d/r4d_gemm_8a8_prefill.h, Apache-2.0,
// Copyright 2026 Deadcode and the radiance contributors; rewritten here for a whole-K integer sum):
//   - The weight is stored at load in fragment order: a (16 outputs, 64 bytes) unit is 1,024 bytes
//     as 32 lanes x 32 bytes, a lane's 32 bytes being its four fragments. A wave's weight load is
//     one contiguous KiB from global memory straight into registers, one K tile ahead; the weight
//     never touches LDS.
//   - The activation stays row-major and is staged through LDS 64 bytes of K at a time, double
//     buffered, with one LDS-only barrier a staged tile. The LDS row pitch is 72 bytes so sixteen
//     rows of a fragment read fall in sixteen different banks.
//   - A block is 128 outputs x 128 tokens: eight waves as 4 (outputs) x 2 (tokens), each wave
//     2 output tiles x 4 token tiles = 8 accumulator tiles.
//   - Blocks walk the grid in groups of 8 token bands so the activations of a group stay in the
//     64 MB cache while the weight is read once per group.
// What is different from Radiance: d1q has one scale per output row and one step per token, so
// the int32 accumulators run across the whole K with nothing folded inside the loop; the scale is
// applied once at the store.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ghk {

typedef int i2v __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));

typedef float f8a __attribute__((ext_vector_type(8)));
typedef _Float16 h8f __attribute__((ext_vector_type(8)));

enum class Op { s8, s4, e4m3, s4s8, f16, e4m3b };  // e4m3b: E4M3 weights with a power of two for every 32 inputs of a row
template <Op OP> struct acc_of { typedef i8v type; };
template <> struct acc_of<Op::e4m3> { typedef f8a type; };
template <> struct acc_of<Op::e4m3b> { typedef f8a type; };
template <> struct acc_of<Op::f16> { typedef f8a type; };
enum class Out { f16, i32 };

constexpr uint32_t kTW = 2, kTA = 4, kWW = 4, kWA = 2;  // tiles a wave (output x token), waves a block
constexpr uint32_t kBN = kWW * kTW * 16, kBM = kWA * kTA * 16;  // 128 outputs x 128 tokens a block
constexpr uint32_t kFK = 64;                 // bytes of K a staged tile
constexpr uint32_t kPitch = kFK + 8;         // LDS row pitch
constexpr uint32_t kUnit = 1024, kLane = 32; // a (16 outputs, 64 bytes) weight unit; a lane's share
constexpr uint32_t kGroupM = 8;              // token bands a raster group

// Bytes of K a row of codes occupies, padded to whole staged tiles.
inline uint64_t k_bytes(uint64_t cols, uint32_t bits) { return (cols * bits + 7) / 8; }
inline uint64_t k_bytes_padded(uint64_t cols, uint32_t bits) { return (k_bytes(cols, bits) + kFK - 1) / kFK * kFK; }
inline uint64_t rows_padded(uint64_t rows) { return (rows + kBN - 1) / kBN * kBN; }

// Host: a weight's byte matrix [rows][kb] (row stride `stride`) into fragment order,
// dst[rows_padded / 16][kbp / 64][1024]; outputs and K past the end are zero. FB: bytes a fragment (16 for Op::f16).
template <uint32_t FB = 8> inline void pack_weight(const uint8_t* src, uint64_t rows, uint64_t kb, uint64_t stride, uint8_t* dst) {
    const uint64_t kbp = (kb + kFK - 1) / kFK * kFK, nks = kbp / kFK, nt = rows_padded(rows) / 16;
#pragma omp parallel for schedule(static)
    for (int64_t rt = 0; rt < (int64_t) nt; ++rt)
        for (uint64_t ks = 0; ks < nks; ++ks) {
            uint8_t* u = dst + ((uint64_t) rt * nks + ks) * kUnit;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint64_t row = (uint64_t) rt * 16 + (lane & 15);
                for (uint32_t t = 0; t < kLane / FB; ++t) {
                    const uint64_t k0 = ks * kFK + (t * 2 + (lane >> 4)) * FB;
                    for (uint32_t j = 0; j < FB; ++j)
                        u[lane * kLane + t * FB + j] = (row < rows && k0 + j < kb) ? src[row * stride + k0 + j] : 0;
                }
            }
        }
}


template <Op OP>
__device__ __forceinline__ typename acc_of<OP>::type mma(i2v a, i2v b, typename acc_of<OP>::type c) {
    // always the _gfx12 builtins: the unsuffixed RDNA3 forms take operands twice as wide
    if constexpr (OP == Op::e4m3 || OP == Op::e4m3b) return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
    else if constexpr (OP == Op::s8 || OP == Op::s4s8) return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    else return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false);
}

// Re-pairs a 4-bit weight's nibbles in place, one row's 32 codes (fragment f of lanes c and c + 16) at a time:
// from two consecutive codes a byte (pack_weight's order, which the 4 x 4 product reads) to the order of Op::s4s8,
// or back. n: weight units; one thread a (unit, row, fragment).
__global__ void relay_kernel(uint8_t* __restrict__ w, uint64_t n, int to_half) {
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n * 64; i += (uint64_t) gridDim.x * blockDim.x) {
        uint8_t* const u = w + i / 64 * kUnit;
        const uint32_t c = (i % 64) / 4, f = i % 4;
        uint2* const p[2] = { (uint2*) (u + c * kLane + f * 8), (uint2*) (u + (c + 16) * kLane + f * 8) };
        const uint32_t a[4] = { p[0]->x, p[0]->y, p[1]->x, p[1]->y };
        uint32_t o[4] = { 0, 0, 0, 0 };
        for (uint32_t k = 0; k < 32; ++k) {
            const uint32_t file = k, half = (k & 15) * 2 + (k >> 4), from = to_half ? file : half, to = to_half ? half : file;
            o[to >> 3] |= ((a[from >> 3] >> ((from & 7) * 4)) & 0xFu) << ((to & 7) * 4);
        }
        *p[0] = make_uint2(o[0], o[1]);
        *p[1] = make_uint2(o[2], o[3]);
    }
}

// A barrier that waits only for LDS traffic (not for outstanding global loads).
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

struct Stage { uint4 v, w; };  // 32 bytes a thread holds between a global load and its use
__device__ __forceinline__ Stage stage_load(const uint8_t* __restrict__ p) {
    Stage s;
    s.v = *(const uint4*) p;
    s.w = *(const uint4*) (p + 16);
    return s;
}
__device__ __forceinline__ i2v frag_of(const Stage& s, uint32_t t) {
    const uint32_t g[8] = { s.v.x, s.v.y, s.v.z, s.v.w, s.w.x, s.w.y, s.w.z, s.w.w };
    i2v f;
    f[0] = (int) g[2 * t];
    f[1] = (int) g[2 * t + 1];
    return f;
}

// A [M][a_ld] activation bytes; W fragment-order weight; C [M][c_ld] fp16 or int32;
// step [M]; scale [N padded to 128]. KB = bytes of K, a multiple of 64. N = outputs stored.
// grid = (ceil(M / 128), ceil(N / 128)), 256 threads.
template <Op OP, Out OUT>
__global__ __launch_bounds__(256) void gemm_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ W, void* __restrict__ Cv,
                                                   const float* __restrict__ step, const float* __restrict__ scale, uint32_t M, uint32_t KB,
                                                   uint32_t N, uint32_t a_ld, uint32_t c_ld, const uint8_t* __restrict__ power = nullptr) {
    static_assert((OP != Op::e4m3 && OP != Op::e4m3b && OP != Op::f16) || OUT == Out::f16, "float codes have no int32 sums");
    typedef typename acc_of<OP>::type acc_t;
    __shared__ __attribute__((aligned(16))) uint8_t s_a[2][kBM * kPitch];
    const uint32_t tid = threadIdx.x, lane = tid % 32u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / 32u);
    const uint32_t ww = wave % kWW, wa = wave / kWW;

    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > kGroupM) {
        const uint32_t per = kGroupM * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * kGroupM, r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kGroupM);
        bm = first + r % gm;
        bn = r / gm;
    }
    constexpr bool HALF = OP == Op::s4s8;
    const uint32_t m0 = bm * kBM, n0 = bn * kBN, nks = KB / kFK, nku = HALF ? (nks + 1u) / 2u : nks;  // staged tiles; weight units

    // staging: two threads a token row, 32 bytes each; rows past M re-read row M - 1 (never stored)
    const uint32_t sr = tid / 2u, sc = (tid % 2u) * 32u;
    const uint8_t* const asrc = A + (size_t) min(m0 + sr, M - 1u) * a_ld + sc;
    const uint32_t wt0 = n0 / 16u + ww * kTW;
    const uint8_t* const wsrc = W + (size_t) wt0 * nku * kUnit + lane * kLane;
    const uint32_t arow = wa * kTA * 16u;
    const uint32_t fc = lane & 15u, fk = (lane >> 4) * 8u;

    acc_t acc[kTW][kTA];
#pragma unroll
    for (uint32_t i = 0; i < kTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kTA; ++j) acc[i][j] = (acc_t)(0);

    // e4m3b: power [blocks of 32 inputs][N padded] holds each block's scale as a float's exponent bits; two blocks a staged tile.
    // A block's products start from zero and are scaled before they join the sum.
    constexpr bool BLOCKS = OP == Op::e4m3b;
    const size_t   prows = (size_t) gridDim.y * kBN;
    const uint8_t* const psrc = power + n0 + ww * kTW * 16u + fk;
    uint2 pw[kTW][2];
    auto powers = [&](uint32_t c) {
#pragma unroll
        for (uint32_t i = 0; i < kTW; ++i)
#pragma unroll
            for (uint32_t b = 0; b < 2; ++b) pw[i][b] = *(const uint2*) (psrc + (c * 2u + b) * prows + i * 16u);
    };
    if constexpr (BLOCKS) powers(0);
    Stage pa = stage_load(asrc);
    Stage w0[kTW], w1[kTW];
#pragma unroll
    for (uint32_t i = 0; i < kTW; ++i) w0[i] = stage_load(wsrc + (size_t) i * nku * kUnit);

    // One staged K tile: publish the activation tile, issue the next tile's loads (the last tile
    // re-reads itself, so every load is unconditional), then four k steps from `cur`.
    auto tile = [&](uint32_t kt, Stage (&cur)[kTW], Stage (&nxt)[kTW]) {
        uint8_t* const buf = s_a[kt % 2u];
        {
            uint8_t* d = buf + (size_t) sr * kPitch + sc;
            *(uint2*) (d) = make_uint2(pa.v.x, pa.v.y);
            *(uint2*) (d + 8) = make_uint2(pa.v.z, pa.v.w);
            *(uint2*) (d + 16) = make_uint2(pa.w.x, pa.w.y);
            *(uint2*) (d + 24) = make_uint2(pa.w.z, pa.w.w);
        }
        lds_barrier();
        const uint32_t c1 = min(kt + 1u, nks - 1u);
        pa = stage_load(asrc + (size_t) c1 * kFK);
#pragma unroll
        for (uint32_t i = 0; i < kTW; ++i)
            if (!HALF) nxt[i] = stage_load(wsrc + ((size_t) i * nku + c1) * kUnit);
            else if (kt % 2u == 0u) nxt[i] = stage_load(wsrc + ((size_t) i * nku + min(kt / 2u + 1u, nku - 1u)) * kUnit);
        if constexpr (OP == Op::f16) {
#pragma unroll
            for (uint32_t ks = 0; ks < kFK / 32u; ++ks) {
                h8f bf[kTA];
#pragma unroll
                for (uint32_t j = 0; j < kTA; ++j) __builtin_memcpy(&bf[j], buf + (size_t) (arow + j * 16u + fc) * kPitch + ks * 32u + fk * 2u, 16);
#pragma unroll
                for (uint32_t i = 0; i < kTW; ++i) {
                    const h8f af = __builtin_bit_cast(h8f, ks ? cur[i].w : cur[i].v);
#pragma unroll
                    for (uint32_t j = 0; j < kTA; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf[j], acc[i][j]);
                }
            }
            return;
        } else if constexpr (BLOCKS) {
            uint2 now[kTW][2];
#pragma unroll
            for (uint32_t i = 0; i < kTW * 2; ++i) now[i / 2][i % 2] = pw[i / 2][i % 2];
            powers(c1);
#pragma unroll
            for (uint32_t b = 0; b < 2; ++b) {
                f8a part[kTW][kTA];
#pragma unroll
                for (uint32_t i = 0; i < kTW * kTA; ++i) part[i / kTA][i % kTA] = (f8a)(0.0f);
#pragma unroll
                for (uint32_t ks = b * 2u; ks < b * 2u + 2u; ++ks) {
                    i2v bf[kTA];
#pragma unroll
                    for (uint32_t j = 0; j < kTA; ++j) __builtin_memcpy(&bf[j], buf + (size_t) (arow + j * 16u + fc) * kPitch + ks * 16u + fk, 8);
#pragma unroll
                    for (uint32_t i = 0; i < kTW; ++i) {
                        const i2v af = frag_of(cur[i], ks);
#pragma unroll
                        for (uint32_t j = 0; j < kTA; ++j) part[i][j] = mma<OP>(af, bf[j], part[i][j]);
                    }
                }
#pragma unroll
                for (uint32_t i = 0; i < kTW; ++i) {
                    f8a s;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) s[t] = __uint_as_float(((t < 4 ? now[i][b].x : now[i][b].y) >> (8u * (t % 4u)) & 0xFFu) << 23);
#pragma unroll
                    for (uint32_t j = 0; j < kTA; ++j) acc[i][j] += part[i][j] * s;
                }
            }
            return;
        } else
#pragma unroll
        for (uint32_t ks = 0; ks < kFK / 16u; ++ks) {
            i2v bf[kTA];
#pragma unroll
            for (uint32_t j = 0; j < kTA; ++j) {
                const uint2 v = *(const uint2*) (buf + (size_t) (arow + j * 16u + fc) * kPitch + ks * 16u + fk);
                bf[j][0] = (int) v.x;
                bf[j][1] = (int) v.y;
            }
#pragma unroll
            for (uint32_t i = 0; i < kTW; ++i) {
                i2v af;
                if constexpr (HALF) {
                    const i2v x = frag_of(cur[i], (kt % 2u) * 2u + ks / 2u);
                    const uint32_t x0 = (uint32_t) x[0], x1 = (uint32_t) x[1];
                    af[0] = (int) ((ks % 2u ? x0 : x0 << 4) & 0xF0F0F0F0u);
                    af[1] = (int) ((ks % 2u ? x1 : x1 << 4) & 0xF0F0F0F0u);
                } else af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kTA; ++j) acc[i][j] = mma<OP>(af, bf[j], acc[i][j]);
            }
        }
    };
    uint32_t kt = 0;
    if constexpr (HALF) {
        for (; kt < nks; kt += 4u) {  // two staged tiles a weight unit
            tile(kt, w0, w1);
            if (kt + 1u < nks) tile(kt + 1u, w0, w1);
            if (kt + 2u < nks) tile(kt + 2u, w1, w0);
            if (kt + 3u < nks) tile(kt + 3u, w1, w0);
        }
    } else {
        for (; kt + 1u < nks; kt += 2u) {
            tile(kt, w0, w1);
            tile(kt + 1u, w1, w0);
        }
        if (kt < nks) tile(kt, w0, w1);
    }

    // Store: slot t of lane l in tile (i, j) is output n + t of token m.
#pragma unroll
    for (uint32_t j = 0; j < kTA; ++j) {
        const uint32_t m = m0 + arow + j * 16u + fc;
        if (m >= M) continue;
        float st = 0.0f;
        if constexpr (OUT == Out::f16) st = step[m];
#pragma unroll
        for (uint32_t i = 0; i < kTW; ++i) {
            const uint32_t n = n0 + (ww * kTW + i) * 16u + fk;
            if (n >= N) continue;
            acc_t a = acc[i][j];
            if constexpr (HALF) a = a >> 4;
            if constexpr (OUT == Out::i32) {
                int* dst = (int*) Cv + (size_t) m * c_ld + n;
                if (n + 8u <= N) {
                    __builtin_memcpy(dst, &a, 32);
                } else {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        if (n + t < N) dst[t] = a[t];
                }
            } else {
                const float4 s0 = *(const float4*) (scale + n), s1 = *(const float4*) (scale + n + 4);
                const float s[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
                _Float16 hv[8];
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) hv[t] = (_Float16) ((float) a[t] * (s[t] * st));
                _Float16* dst = (_Float16*) Cv + (size_t) m * c_ld + n;
                if (n + 8u <= N) {
                    __builtin_memcpy(dst, hv, 16);
                } else {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        if (n + t < N) dst[t] = hv[t];
                }
            }
        }
    }
}


}  // namespace ghk
