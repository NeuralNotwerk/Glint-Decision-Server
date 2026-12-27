// Glint SYCL kernels: integer matrix product on the Xe matrix engine (XMX `dpas`).
//
//   y[T x O] (int32, or fp16 after the fused epilogue) = A[T x K] * W[O x K]^T
//
// A = activation codes (one token per row), W = weight codes (one output per row).
//
// One dpas computes an 8 x 16 tile over K' reduction elements (K' = 32 at s8 x s8, 64 at s4 x s4):
//   rows    = 8 tokens     (the instruction's "A" operand, 8 rows x K' elements, row major, 256 bytes)
//   columns = 16 outputs   (the "B" operand, K' x 16, 512 bytes, laid out in 32-bit units: dword
//                           (k / E) * 16 + n holds elements k..k+E-1 of column n, E = 4 or 8)
//
// Float codes (../glint_backend.h, "Float codes") run through the same kernel as fp16 x fp16: Xe2's
// matrix engine converts 8-bit floats and does not multiply them, so both operands are held as the
// fp16 values of their codes, which every format fits exactly (../glint_float8.h). K' is 16, the
// operand bytes are the same, and the accumulators are float32.
//
// Packed 4-bit weights under 8-bit activations (W4): the instruction takes an s4 "B" beside an s8 "A" at the
// s8 x s8 shape (K' = 32), so the weight operand is 256 bytes, a word (k / 4) * 16 + n holding elements
// k..k+3 of column n. Nothing is widened. relay() turns the s4 x s4 layout into this one, in place, and back.
//
// Layouts the kernel reads (both written once: weights at load, activations by the quantize kernel):
//   packed activations  Ap[tile ti][K-step d][256 bytes]      ti = t / 8,  d = k / K'
//   packed weights      Wp[tile tj][K-step d][512 bytes]      tj = o / 16
//
// Blocking. Loads, not the matrix engine, bound a product read from memory (see BENCH notes in the
// repository ledger): a tile product needs its two operands in registers, so one hardware thread
// takes a block of MA activation tiles x NB weight tiles, keeps all MA * NB accumulators in
// registers for the whole reduction, and per K-step loads MA + NB operands for MA * NB instructions.
// Operand bytes per instruction: 256 / NB + 512 / MA. Registers: 8 * MA * NB accumulators, plus the
// operands of the "live" side and one operand of the other.
//
// One launch covers the whole product. Tails: a block that would run past the last tile is shifted
// back to end on it, so a few tiles are computed twice with identical results; T is padded to a
// multiple of 8 rows (and to 8 * MA rows) with zero codes by whoever packs the activations.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gsk {

namespace es  = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using PT      = xmx::dpas_argument_type;

inline constexpr int RC = 8;    // token rows per tile
inline constexpr int NW = 16;   // outputs per tile
inline constexpr int SD = 8;    // systolic depth
inline constexpr int AB = 256;  // bytes of one activation operand
inline constexpr int BB = 512;  // bytes of one weight operand
inline constexpr int NR = RC * NW;

// reduction elements per instruction
inline constexpr int E4M3 = 0x108, NVFP4 = 0x204;  // the `bits` of float codes (GLINT_CODES_*), both held as fp16
constexpr bool float_codes(uint32_t bits) { return bits == E4M3 || bits == NVFP4; }
constexpr int kstep(int bits) { return bits == 8 ? 32 : bits == 4 ? 64 : bits == 16 || bits == E4M3 || bits == NVFP4 ? 16 : 0; }

template <PT OP> struct acc_of { using type = int; using operand = uint8_t; };
template <> struct acc_of<PT::fp16> { using type = float; using operand = sycl::half; };

struct gemm_shape {
    uint32_t ti;  // activation tiles (padded T / 8)
    uint32_t nb;  // weight tiles (O / 16)
    uint32_t ks;  // K-steps (K / K')
    uint32_t o;   // outputs (row length of y)
};

// How the tile blocks are laid over the launch grid.
struct gemm_sched {
    uint32_t swap = 0;  // 0: weight block varies fastest (dimension 1); 1: activation block fastest
    uint32_t l0 = 0, l1 = 0;  // work-group shape; 0 = let the runtime choose
    uint32_t band = 1;  // with swap = 0: activation blocks are taken `band` at a time, and within a
                        // band the weight block is the slow index (keeps a band's operands cached)
    uint32_t pf = 0;    // prefetch this many K-steps ahead of the loads (0 = none)
};

enum class out_kind { i32, f16 };

template <int BYTES> ESIMD_INLINE void prefetch_op(const uint8_t * p) SYCL_ESIMD_FUNCTION {
    es::prefetch<uint64_t, BYTES / 8>((const uint64_t *) p, (uint32_t) 0,
                                      sycl::ext::oneapi::experimental::properties{ es::cache_hint_L1<es::cache_hint::cached>,
                                                                                   es::cache_hint_L2<es::cache_hint::cached> });
}

// One 8 x 16 tile step: acc += A * B.
template <PT OP, class T, bool W4 = false, int BW> ESIMD_INLINE es::simd<T, NR> tile_step(es::simd<T, NR> acc, es::simd<uint8_t, BW> b, es::simd<uint8_t, AB> a) SYCL_ESIMD_FUNCTION {
    if constexpr (W4) return xmx::dpas<SD, RC, int, int, uint8_t, uint8_t, PT::s4, PT::s8>(acc, b, a);
    else if constexpr (OP == PT::fp16) {
        es::simd<sycl::half, BB / 2> bh = b.template bit_cast_view<sycl::half>();
        es::simd<sycl::half, AB / 2> ah = a.template bit_cast_view<sycl::half>();
        return xmx::dpas<SD, RC, float, float, sycl::half, sycl::half>(acc, bh, ah);
    } else return xmx::dpas<SD, RC, int, int, uint8_t, uint8_t, OP, OP>(acc, b, a);
}

// A 4-bit weight's words, 64 bytes (one dword a column) at a time: {low word, high word} a column, as the 4 x 4
// product reads them, to all low words and then all high ones, as W4 reads them (to_w4), or back. bytes: a multiple of 64.
inline sycl::event relay(sycl::queue & q, uint8_t * w, size_t bytes, bool to_w4) {
    return q.parallel_for(sycl::range<1>(bytes / 64), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
        uint16_t * p = (uint16_t *) (w + i[0] * 64);
        es::simd<uint16_t, 32> a, o;
        a.copy_from(p, es::overaligned_tag<64>{});
        if (to_w4) {
            o.template select<16, 1>(0)  = a.template select<16, 2>(0);
            o.template select<16, 1>(16) = a.template select<16, 2>(1);
        } else {
            o.template select<16, 2>(0) = a.template select<16, 1>(0);
            o.template select<16, 2>(1) = a.template select<16, 1>(16);
        }
        o.copy_to(p, es::overaligned_tag<64>{});
    });
}

// The product. OP = operand precision of both sides (PT::s8, PT::s4, or PT::fp16 for float codes).
// LIVE_A: keep the MA activation operands in registers and load weight operands one at a time
// (registers 8*MA*NB + 4*MA + 8); otherwise keep the NB weight operands (8*MA*NB + 8*NB + 4).
// GRF: registers per hardware thread, 128 or 256 (256 halves the threads per execution unit).
// OUT i32: y is the sums as they are, int32 (float32 with fp16 operands) [Tpad x O]. OUT f16: y is fp16 [Tpad x O] = float(sum) * (scale[o] * step[t]).
// Nothing in the kernel may touch the stack: one spilled accumulator costs 4-5x (measured).
template <PT OP, int MA, int NB, bool LIVE_A, out_kind OUT, int GRF = 128, bool W4 = false>
sycl::event gemm_int(sycl::queue & q, gemm_shape s, gemm_sched sc, const uint8_t * a, const uint8_t * w, void * y,
                     const float * step, const float * scale, const std::vector<sycl::event> & deps = {}) {
    using namespace sycl;
    constexpr int  BB = W4 ? gsk::BB / 2 : gsk::BB;  // a K-step of one weight tile
    const uint32_t na = (s.ti + MA - 1) / MA, nbk = (s.nb + NB - 1) / NB;
    const uint32_t band = sc.swap ? 1 : std::max<uint32_t>(sc.band, 1);
    const uint32_t g0 = sc.swap ? nbk : (na + band - 1) / band, g1 = sc.swap ? na : nbk * band;
    const uint32_t swap = sc.swap, pf = sc.pf;
    auto body = [=](uint32_t i0, uint32_t i1) SYCL_ESIMD_FUNCTION {
        uint32_t ib, jb;
        if (swap) { ib = i1; jb = i0; }
        else { ib = i0 * band + i1 % band; jb = i1 / band; }
        if (ib >= na || jb >= nbk) return;
        uint32_t ti0 = ib * MA, tj0 = jb * NB;
        if (ti0 + MA > s.ti) ti0 = s.ti - MA;
        if (tj0 + NB > s.nb) tj0 = s.nb - NB;
        const uint8_t * ap = a + (size_t) ti0 * s.ks * AB;
        const uint8_t * wp = w + (size_t) tj0 * s.ks * BB;
        const size_t    astr = (size_t) s.ks * AB, wstr = (size_t) s.ks * BB;
        using acc_t = typename acc_of<OP>::type;
        es::simd<acc_t, NR> acc[MA][NB];
#pragma unroll
        for (int i = 0; i < MA; ++i)
#pragma unroll
            for (int j = 0; j < NB; ++j) acc[i][j] = 0;
        for (uint32_t d = 0; d < s.ks; ++d) {
            if (pf) {
                // never past the last K-step: a prefetch outside the allocation page-faults and the
                // driver resets the engine (seen once: UR_RESULT_ERROR_DEVICE_LOST)
                const uint32_t dp = d + pf < s.ks ? d + pf : s.ks - 1;
#pragma unroll
                for (int i = 0; i < MA; ++i) prefetch_op<AB>(ap + i * astr + (size_t) dp * AB);
#pragma unroll
                for (int j = 0; j < NB; ++j) prefetch_op<BB>(wp + j * wstr + (size_t) dp * BB);
            }
            if constexpr (LIVE_A) {
                es::simd<uint8_t, AB> A[MA];
#pragma unroll
                for (int i = 0; i < MA; ++i) A[i].copy_from(ap + i * astr + (size_t) d * AB, es::overaligned_tag<64>{});
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    es::simd<uint8_t, BB> B;
                    B.copy_from(wp + j * wstr + (size_t) d * BB, es::overaligned_tag<64>{});
#pragma unroll
                    for (int i = 0; i < MA; ++i)
                        acc[i][j] = tile_step<OP, acc_t, W4>(acc[i][j], B, A[i]);
                }
            } else {
                es::simd<uint8_t, BB> B[NB];
#pragma unroll
                for (int j = 0; j < NB; ++j) B[j].copy_from(wp + j * wstr + (size_t) d * BB, es::overaligned_tag<64>{});
#pragma unroll
                for (int i = 0; i < MA; ++i) {
                    es::simd<uint8_t, AB> A;
                    A.copy_from(ap + i * astr + (size_t) d * AB, es::overaligned_tag<64>{});
#pragma unroll
                    for (int j = 0; j < NB; ++j)
                        acc[i][j] = tile_step<OP, acc_t, W4>(acc[i][j], B[j], A);
                }
            }
        }
        if constexpr (OUT == out_kind::i32) {
            acc_t * yp = (acc_t *) y;
#pragma unroll
            for (int i = 0; i < MA; ++i)
#pragma unroll
                for (int j = 0; j < NB; ++j)
#pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        es::simd<acc_t, NW> row = acc[i][j].template select<NW, 1>(r * NW);
                        row.copy_to(yp + (size_t) ((ti0 + i) * RC + r) * s.o + (size_t) (tj0 + j) * NW,
                                    es::overaligned_tag<64>{});
                    }
        } else {
            sycl::half * yp = (sycl::half *) y;
#pragma unroll
            for (int i = 0; i < MA; ++i) {
                es::simd<float, RC> st;
                st.copy_from(step + (size_t) (ti0 + i) * RC);
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    es::simd<float, NW> scv;
                    scv.copy_from(scale + (size_t) (tj0 + j) * NW);
#pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        es::simd<acc_t, NW> row = acc[i][j].template select<NW, 1>(r * NW);
                        es::simd<float, NW> f   = es::convert<float>(row);
                        // (float) sum * (scale * step): the product of the two factors is formed first
                        f = f * (scv * (float) st[r]);
                        es::simd<sycl::half, NW> h = es::convert<sycl::half>(f);
                        h.copy_to(yp + (size_t) ((ti0 + i) * RC + r) * s.o + (size_t) (tj0 + j) * NW,
                                  es::overaligned_tag<32>{});
                    }
                }
            }
        }
    };
    const sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<GRF> };
    return q.submit([&](handler & h) {
        h.depends_on(deps);
        if (sc.l0 && sc.l1) {
            const uint32_t G0 = (g0 + sc.l0 - 1) / sc.l0 * sc.l0, G1 = (g1 + sc.l1 - 1) / sc.l1 * sc.l1;
            h.parallel_for(nd_range<2>({ G0, G1 }, { sc.l0, sc.l1 }), props, [=](nd_item<2> it) SYCL_ESIMD_KERNEL {
                body((uint32_t) it.get_global_id(0), (uint32_t) it.get_global_id(1));
            });
        } else {
            h.parallel_for(range<2>(g0, g1), props, [=](id<2> idx) SYCL_ESIMD_KERNEL { body((uint32_t) idx[0], (uint32_t) idx[1]); });
        }
    });
}

// fp16 product of the same shape and blocking, for comparison (K' = 16 halves per instruction).
// a: [ti][d][8 rows x 16 halves], w: [tj][d][16 k x 16 columns as (k/2)*16+n pairs], y: float32.
template <int MA, int NB, bool LIVE_A>
sycl::event gemm_f16(sycl::queue & q, gemm_shape s, gemm_sched sc, const sycl::half * a, const sycl::half * w,
                     float * y) {
    using namespace sycl;
    constexpr int  AN = AB / 2, BN = BB / 2;
    const uint32_t na = (s.ti + MA - 1) / MA, nbk = (s.nb + NB - 1) / NB;
    const uint32_t g0 = sc.swap ? nbk : na, g1 = sc.swap ? na : nbk;
    const uint32_t swap = sc.swap;
    auto body = [=](uint32_t i0, uint32_t i1) SYCL_ESIMD_FUNCTION {
        const uint32_t ib = swap ? i1 : i0, jb = swap ? i0 : i1;
        if (ib >= na || jb >= nbk) return;
        uint32_t ti0 = ib * MA, tj0 = jb * NB;
        if (ti0 + MA > s.ti) ti0 = s.ti - MA;
        if (tj0 + NB > s.nb) tj0 = s.nb - NB;
        const half * ap = a + (size_t) ti0 * s.ks * AN;
        const half * wp = w + (size_t) tj0 * s.ks * BN;
        const size_t astr = (size_t) s.ks * AN, wstr = (size_t) s.ks * BN;
        es::simd<float, NR> acc[MA][NB];
        for (int i = 0; i < MA; ++i)
            for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;
        for (uint32_t d = 0; d < s.ks; ++d) {
            if constexpr (LIVE_A) {
                es::simd<half, AN> A[MA];
                for (int i = 0; i < MA; ++i) A[i].copy_from(ap + i * astr + (size_t) d * AN, es::overaligned_tag<64>{});
                for (int j = 0; j < NB; ++j) {
                    es::simd<half, BN> B;
                    B.copy_from(wp + j * wstr + (size_t) d * BN, es::overaligned_tag<64>{});
                    for (int i = 0; i < MA; ++i) acc[i][j] = xmx::dpas<SD, RC, float, float, half, half>(acc[i][j], B, A[i]);
                }
            } else {
                es::simd<half, BN> B[NB];
                for (int j = 0; j < NB; ++j) B[j].copy_from(wp + j * wstr + (size_t) d * BN, es::overaligned_tag<64>{});
                for (int i = 0; i < MA; ++i) {
                    es::simd<half, AN> A;
                    A.copy_from(ap + i * astr + (size_t) d * AN, es::overaligned_tag<64>{});
                    for (int j = 0; j < NB; ++j) acc[i][j] = xmx::dpas<SD, RC, float, float, half, half>(acc[i][j], B[j], A);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MA; ++i)
#pragma unroll
            for (int j = 0; j < NB; ++j)
#pragma unroll
                for (int r = 0; r < RC; ++r) {
                    es::simd<float, NW> row = acc[i][j].template select<NW, 1>(r * NW);
                    row.copy_to(y + (size_t) ((ti0 + i) * RC + r) * s.o + (size_t) (tj0 + j) * NW, es::overaligned_tag<64>{});
                }
    };
    if (sc.l0 && sc.l1) {
        const uint32_t G0 = (g0 + sc.l0 - 1) / sc.l0 * sc.l0, G1 = (g1 + sc.l1 - 1) / sc.l1 * sc.l1;
        return q.parallel_for(nd_range<2>({ G0, G1 }, { sc.l0, sc.l1 }), [=](nd_item<2> it) SYCL_ESIMD_KERNEL {
            body((uint32_t) it.get_global_id(0), (uint32_t) it.get_global_id(1));
        });
    }
    return q.parallel_for(range<2>(g0, g1), [=](id<2> idx) SYCL_ESIMD_KERNEL { body((uint32_t) idx[0], (uint32_t) idx[1]); });
}

// ---- host-side packing (reference layouts; the quantize kernel writes the activation layout itself) ----

// codes [rows x K] int8, values within the operand range -> Ap[ti][d][r][K' elements], zero padded
// to `tiles` tiles. bits = 8: one byte per element. bits = 4: two elements per byte, low nibble first.
inline void pack_act(const int8_t * codes, size_t rows, size_t K, int bits, size_t tiles, uint8_t * out) {
    const size_t kp = kstep(bits), ks = K / kp, rb = AB / RC;
    std::memset(out, 0, tiles * ks * AB);
    for (size_t t = 0; t < rows; ++t) {
        const int8_t * src = codes + t * K;
        for (size_t d = 0; d < ks; ++d) {
            uint8_t * dst = out + ((t / RC) * ks + d) * AB + (t % RC) * rb;
            if (bits == 8) std::memcpy(dst, src + d * kp, kp);
            else
                for (size_t e = 0; e < kp; e += 2)
                    dst[e / 2] = (uint8_t) ((src[d * kp + e] & 0xF) | ((src[d * kp + e + 1] & 0xF) << 4));
        }
    }
}

// codes [O x K] int8 (unpacked) -> Wp[tj][d][512 bytes].
inline void pack_weight(const int8_t * codes, size_t O, size_t K, int bits, uint8_t * out) {
    const size_t kp = kstep(bits), ks = K / kp, E = 32 / bits;
    for (size_t o = 0; o < O; ++o) {
        const int8_t * src = codes + o * K;
        const size_t   tj = o / NW, n = o % NW;
        for (size_t d = 0; d < ks; ++d) {
            uint8_t * blk = out + (tj * ks + d) * BB;
            for (size_t kq = 0; kq < kp / E; ++kq) {
                uint8_t * dw = blk + (kq * NW + n) * 4;
                const int8_t * e = src + d * kp + kq * E;
                if (bits == 8) std::memcpy(dw, e, 4);
                else
                    for (int b = 0; b < 4; ++b) dw[b] = (uint8_t) ((e[2 * b] & 0xF) | ((e[2 * b + 1] & 0xF) << 4));
            }
        }
    }
}

// The same two layouts from fp16 values (float codes): 16 halves a row of A, pairs of halves in B.
inline void pack_act_half(const uint16_t * v, size_t rows, size_t K, size_t tiles, uint8_t * out) {
    const size_t ks = K / 16;
    std::memset(out, 0, tiles * ks * AB);
    for (size_t t = 0; t < rows; ++t)
        for (size_t d = 0; d < ks; ++d) std::memcpy(out + ((t / RC) * ks + d) * AB + (t % RC) * 32, v + t * K + d * 16, 32);
}
inline void pack_weight_half(const uint16_t * v, size_t O, size_t K, uint8_t * out) {
    const size_t ks = K / 16;
    for (size_t o = 0; o < O; ++o)
        for (size_t d = 0; d < ks; ++d)
            for (size_t kq = 0; kq < 8; ++kq) std::memcpy(out + ((o / NW) * ks + d) * BB + (kq * NW + o % NW) * 4, v + o * K + d * 16 + kq * 2, 4);
}

}  // namespace gsk
