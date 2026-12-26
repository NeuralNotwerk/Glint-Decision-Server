// Correctness of the integer product, the quantizer and the epilogue against CPU references.
//
//   test_kernels random
//       random codes / activations, s8 and s4, model shapes, token counts on and off the tile sizes
//   test_kernels float
//       RMSNorm vs CPU; rates of the quantizer and the float ops
//   test_kernels ffn MODEL.d1q.safetensors GOLDEN.safetensors
//       feed-forward chain on the card against the golden activations
//   test_kernels model MODEL.d1q.safetensors GOLDEN.safetensors [first last]
//       every weight product of a d1q file on the golden request's real activations:
//       quantizer vs CPU reference (and vs the golden codes when the layer is 8-bit),
//       product vs CPU reference (and vs the golden sums from the golden codes when 8-bit x 8-bit),
//       fused and separate epilogue vs CPU reference.
#include "../gsk_gemm.hpp"
#include "../gsk_quant.hpp"
#include "../gsk_float.hpp"
#include "common.hpp"
#include "ref.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>

using namespace gsk;

static constexpr int MA = 4, NB = 2;  // the production block (see gsk_gemm.hpp and the bench ledger)

template <typename T> struct dbuf {
    sycl::queue & q; T * p; size_t n;
    dbuf(sycl::queue & q_, size_t n_) : q(q_), p((T *) sycl::aligned_alloc_device(64, std::max<size_t>(n_, 1) * sizeof(T), q_)), n(n_) {
        if (!p) { fprintf(stderr, "device allocation of %zu bytes failed\n", n_ * sizeof(T)); exit(2); }
    }
    ~dbuf() { sycl::free(p, q); }
    void up(const void * src, size_t count) { q.memcpy(p, src, count * sizeof(T)).wait(); }
    void down(void * dst, size_t count) { q.memcpy(dst, p, count * sizeof(T)).wait(); }
};

static sycl::event gemm_i32(sycl::queue & q, int bits, gemm_shape s, const uint8_t * a, const uint8_t * w, int32_t * y) {
    return bits == 8 ? gemm_int<PT::s8, MA, NB, true, out_kind::i32>(q, s, {}, a, w, y, nullptr, nullptr)
                     : gemm_int<PT::s4, MA, NB, true, out_kind::i32>(q, s, {}, a, w, y, nullptr, nullptr);
}
static sycl::event gemm_f16o(sycl::queue & q, int bits, gemm_shape s, const uint8_t * a, const uint8_t * w, sycl::half * y, const float * step, const float * scale) {
    return bits == 8 ? gemm_int<PT::s8, MA, NB, true, out_kind::f16>(q, s, {}, a, w, y, step, scale)
                     : gemm_int<PT::s4, MA, NB, true, out_kind::f16>(q, s, {}, a, w, y, step, scale);
}
static sycl::event quant(sycl::queue & q, int bits, const sycl::half * x, uint32_t T, uint32_t K, const uint16_t * m, float alpha, uint32_t tiles, uint8_t * ap, float * step) {
    return bits == 8 ? quantize<8>(q, x, T, K, m, alpha, tiles, ap, step) : quantize<4>(q, x, T, K, m, alpha, tiles, ap, step);
}

static uint32_t tiles_for(size_t T) { return (uint32_t) std::max<size_t>((T + RC - 1) / RC, MA); }

// packed activations -> codes [T x K]
static void unpack_act(const uint8_t * ap, size_t T, size_t K, int bits, int8_t * codes) {
    const size_t kp = kstep(bits), ks = K / kp;
    for (size_t t = 0; t < T; ++t)
        for (size_t d = 0; d < ks; ++d) {
            const uint8_t * src = ap + ((t / RC) * ks + d) * AB + (t % RC) * (AB / RC);
            for (size_t e = 0; e < kp; ++e) {
                if (bits == 8) codes[t * K + d * kp + e] = (int8_t) src[e];
                else {
                    int v = (src[e / 2] >> (4 * (e % 2))) & 0xF;
                    codes[t * K + d * kp + e] = (int8_t) (v > 7 ? v - 16 : v);
                }
            }
        }
}

struct tally { long n = 0, bad = 0; void add(long a, long b) { n += a; bad += b; } };

// ---- random ---------------------------------------------------------------------------------------
static int run_random(sycl::queue & q) {
    int fails = 0;
    const int shapes[][2] = { { 2048, 2048 }, { 6144, 2048 }, { 7680, 2048 }, { 2048, 7680 }, { 512, 2048 } };
    const int Ts[] = { 1, 7, 8, 9, 31, 32, 33, 50, 105, 257, 370, 1001 };
    for (int bits : { 8, 4 })
        for (auto & sh : shapes) {
            const size_t O = sh[0], K = sh[1];
            std::vector<int8_t> hw(O * K);
            tst::rng g(bits * 100 + O + K);
            g.codes(hw.data(), hw.size(), bits);
            const size_t ks = K / kstep(bits);
            std::vector<uint8_t> pw(O / NW * ks * BB);
            pack_weight(hw.data(), O, K, bits, pw.data());
            dbuf<uint8_t> dw(q, pw.size());
            dw.up(pw.data(), pw.size());
            std::vector<float> scale(O);
            for (auto & v : scale) v = 1e-4f * (float) (1 + g.next() % 1000);
            dbuf<float> dscale(q, O);
            dscale.up(scale.data(), O);
            for (int T : Ts) {
                if ((double) T * O * K > 2.2e10) continue;  // keep the CPU reference short
                const uint32_t tiles = tiles_for(T);
                const size_t   Tp = (size_t) tiles * RC;
                std::vector<int8_t> ha((size_t) T * K);
                g.codes(ha.data(), ha.size(), bits);
                std::vector<uint8_t> pa((size_t) tiles * ks * AB);
                pack_act(ha.data(), T, K, bits, tiles, pa.data());
                std::vector<float> step(Tp, 0.0f);
                for (int t = 0; t < T; ++t) step[t] = 1e-3f * (float) (1 + g.next() % 1000);
                dbuf<uint8_t> da(q, pa.size()); dbuf<int32_t> dy(q, Tp * O); dbuf<sycl::half> dh(q, Tp * O), dh2(q, Tp * O); dbuf<float> dstep(q, Tp);
                da.up(pa.data(), pa.size()); dstep.up(step.data(), Tp);
                gemm_shape s{ tiles, (uint32_t) (O / NW), (uint32_t) ks, (uint32_t) O };
                q.memset(dy.p, 0x5A, Tp * O * 4).wait();
                gemm_i32(q, bits, s, da.p, dw.p, dy.p).wait();
                gemm_f16o(q, bits, s, da.p, dw.p, dh.p, dstep.p, dscale.p).wait();
                scale_out(q, dy.p, T, O, dstep.p, dscale.p, dh2.p).wait();
                std::vector<int32_t> y(Tp * O), yr((size_t) T * O);
                std::vector<uint16_t> h(Tp * O), h2(Tp * O);
                dy.down(y.data(), Tp * O); dh.down(h.data(), Tp * O); dh2.down(h2.data(), (size_t) T * O);
                tst::ref_gemm(ha.data(), T, hw.data(), O, K, yr.data());
                long bad = 0, badpad = 0, badh = 0, badh2 = 0;
                for (size_t i = 0; i < (size_t) T * O; ++i) {
                    bad += y[i] != yr[i];
                    const uint16_t e = ref::scale_one(yr[i], step[i / O], scale[i % O]);
                    badh += h[i] != e; badh2 += h2[i] != e;
                }
                for (size_t i = (size_t) T * O; i < Tp * O; ++i) badpad += y[i] != 0;  // padding rows: zero codes -> zero sums
                const bool ok = !bad && !badpad && !badh && !badh2;
                fails += !ok;
                printf("random s%d O=%-4zu K=%-4zu T=%-4d : sums %ld wrong of %zu, padding rows %ld nonzero, fused fp16 %ld wrong, separate fp16 %ld wrong  %s\n",
                       bits, O, K, T, bad, (size_t) T * O, badpad, badh, badh2, ok ? "PASS" : "FAIL");
            }
        }
    // quantizer on random fp16 rows of mixed magnitude, including exact ties and saturating values
    for (int bits : { 8, 4 })
        for (int K : { 2048, 7680 })
            for (int T : { 1, 9, 105, 1001 }) {
                tst::rng g(bits + K + T);
                std::vector<uint16_t> x((size_t) T * K);
                for (int t = 0; t < T; ++t) {
                    const float mag = std::ldexp(1.0f, (int) (g.next() % 12) - 6);
                    for (int k = 0; k < K; ++k) {
                        float u = 0;
                        for (int i = 0; i < 4; ++i) u += (float) (g.next() % 2001) / 1000.0f - 1.0f;
                        if (g.next() % 97 == 0) u *= 6.0f;
                        x[(size_t) t * K + k] = ref::f2h(u * mag);
                    }
                }
                if (T > 1) std::fill(x.begin() + K, x.begin() + 2 * K, (uint16_t) 0);  // an all-zero row
                std::vector<int8_t> signs(K);
                for (auto & s : signs) s = (g.next() & 1) ? 1 : -1;
                std::vector<uint16_t> masks(K);
                sign_masks(signs.data(), K, masks.data());
                const float    alpha = bits == 8 ? 0.031f : 0.335f;
                const uint32_t tiles = tiles_for(T);
                const size_t   Tp = (size_t) tiles * RC, ks = K / kstep(bits);
                dbuf<sycl::half> dx(q, (size_t) T * K); dbuf<uint16_t> dm(q, K); dbuf<uint8_t> da(q, tiles * ks * AB); dbuf<float> dstep(q, Tp);
                dx.up(x.data(), x.size()); dm.up(masks.data(), K);
                q.memset(da.p, 0x5A, tiles * ks * AB).wait();
                quant(q, bits, dx.p, T, K, dm.p, alpha, tiles, da.p, dstep.p).wait();
                std::vector<uint8_t> pa(tiles * ks * AB); std::vector<float> step(Tp);
                da.down(pa.data(), pa.size()); dstep.down(step.data(), Tp);
                std::vector<int8_t> got(Tp * K), want((size_t) T * K);
                unpack_act(pa.data(), Tp, K, bits, got.data());
                long bad = 0, badstep = 0, badpad = 0, sat = 0;
                for (int t = 0; t < T; ++t) {
                    const float st = ref::quant_row(x.data() + (size_t) t * K, K, signs.data(), alpha, bits, want.data() + (size_t) t * K);
                    badstep += memcmp(&st, &step[t], 4) != 0;
                }
                const int hi = (1 << (bits - 1)) - 1;
                for (size_t i = 0; i < (size_t) T * K; ++i) { bad += got[i] != want[i]; sat += want[i] == hi || want[i] == -hi - 1; }
                for (size_t i = (size_t) T * K; i < Tp * K; ++i) badpad += got[i] != 0;
                for (size_t t = T; t < Tp; ++t) badpad += step[t] != 0.0f;
                const bool ok = !bad && !badstep && !badpad;
                fails += !ok;
                printf("random quantize s%d K=%-4d T=%-4d : codes %ld wrong of %zu (%ld at the clamp), steps %ld wrong of %d, padding %ld wrong  %s\n",
                       bits, K, T, bad, (size_t) T * K, sat, badstep, T, badpad, ok ? "PASS" : "FAIL");
            }
    printf("random: %d failing cases\n", fails);
    return fails;
}

// ---- model ----------------------------------------------------------------------------------------
static int run_model(sycl::queue & q, const std::string & model_path, const std::string & golden_path, int first, int last) {
    st::file model(model_path), gold(golden_path);
    st::json man = st::parse_json(model.meta("manifest").data(), model.meta("manifest").size());
    const st::json & lin = man.at("linears"), & grp = man.at("groups");
    int fails = 0, idx = -1, ran = 0;
    tally g_acc, g_codes, r_codes, r_step, r_acc, r_f16, r_f16b;
    long   g_code_far = 0, g_code_off2 = 0, mac8 = 0, mac4 = 0, ties_exact = 0;
    double g_code_maxdist = 0, g_step_maxrel = 0, f16_maxrel = 0;
    for (auto & kv : lin.obj) {
        ++idx;
        if (idx < first || idx > last) continue;
        const std::string & name = kv.first;
        const int           wbits = (int) kv.second.at("weight_bits").num;
        const std::string & gname = kv.second.at("input").str;
        const int           abits = (int) grp.at(gname).at("act_bits").num;
        const float         alpha = (float) grp.at(gname).at("alpha").num;
        const size_t        O = (size_t) kv.second.at("shape").arr[0].num, K = (size_t) kv.second.at("shape").arr[1].num;
        const int           bits = std::max(wbits, abits);  // the instruction's rate is set by the wider operand
        const st::tensor &  tw = model.at(name + ".codes"), & tsc = model.at(name + ".scale"), & tsg = model.at(gname + ".signs");
        const st::tensor &  tx = gold.at(name + ".x");
        const size_t        T = tx.shape[0];
        if (tx.shape[1] != K || tsg.count() != K || tsc.count() != O) { printf("%s: shape mismatch\n", name.c_str()); ++fails; continue; }
        // weight codes, unpacked from the file
        std::vector<int8_t> hw(O * K);
        if (wbits == 8) memcpy(hw.data(), tw.data, O * K);
        else {
            const size_t rb = tw.shape[1];
            for (size_t o = 0; o < O; ++o)
                for (size_t k = 0; k < K; ++k) {
                    int v = (tw.data[o * rb + k / 2] >> (4 * (k % 2))) & 0xF;
                    hw[o * K + k] = (int8_t) (v > 7 ? v - 16 : v);
                }
        }
        const size_t ks = K / kstep(bits);
        std::vector<uint8_t> pw(O / NW * ks * BB);
        pack_weight(hw.data(), O, K, bits, pw.data());
        const uint32_t tiles = tiles_for(T);
        const size_t   Tp = (size_t) tiles * RC;
        dbuf<uint8_t> dw(q, pw.size()), da(q, tiles * ks * AB); dbuf<float> dscale(q, O), dstep(q, Tp);
        dbuf<sycl::half> dx(q, T * K), dh(q, Tp * O), dh2(q, Tp * O); dbuf<uint16_t> dm(q, K); dbuf<int32_t> dy(q, Tp * O);
        std::vector<uint16_t> masks(K);
        sign_masks((const int8_t *) tsg.data, K, masks.data());
        dw.up(pw.data(), pw.size()); dscale.up(tsc.data, O); dx.up(tx.data, T * K); dm.up(masks.data(), K);
        gemm_shape s{ tiles, (uint32_t) (O / NW), (uint32_t) ks, (uint32_t) O };
        std::vector<int32_t> y(Tp * O);
        std::string note;

        // (1) golden: sums from the golden codes
        if (wbits == 8 && abits == 8 && gold.t.count(name + ".acc")) {
            std::vector<uint8_t> pa(tiles * ks * AB);
            pack_act((const int8_t *) gold.at(name + ".codes").data, T, K, 8, tiles, pa.data());
            da.up(pa.data(), pa.size());
            gemm_i32(q, 8, s, da.p, dw.p, dy.p).wait();
            dy.down(y.data(), T * O);
            const int32_t * want = (const int32_t *) gold.at(name + ".acc").data;
            long bad = 0;
            for (size_t i = 0; i < T * O; ++i) bad += y[i] != want[i];
            g_acc.add((long) (T * O), bad);
            if (bad) { ++fails; note += " GOLDEN-SUMS-MISMATCH"; }
        }
        // (2) quantizer on the golden input
        q.memset(da.p, 0x5A, tiles * ks * AB).wait();
        quant(q, abits == bits ? bits : bits, dx.p, (uint32_t) T, (uint32_t) K, dm.p, alpha, tiles, da.p, dstep.p).wait();
        std::vector<uint8_t> pa(tiles * ks * AB); std::vector<float> step(Tp);
        da.down(pa.data(), pa.size()); dstep.down(step.data(), Tp);
        std::vector<int8_t> got(T * K), want(T * K);
        std::vector<float>  pre(T * K);
        unpack_act(pa.data(), T, K, bits, got.data());
        long badc = 0, bads = 0;
        for (size_t t = 0; t < T; ++t) {
            const float stp = ref::quant_row((const uint16_t *) tx.data + t * K, K, (const int8_t *) tsg.data, alpha, bits, want.data() + t * K, pre.data() + t * K);
            bads += memcmp(&stp, &step[t], 4) != 0;
        }
        for (size_t i = 0; i < T * K; ++i) {
            badc += got[i] != want[i];
            const float fr = pre[i] - std::floor(pre[i]);
            ties_exact += fr == 0.5f;
        }
        r_codes.add((long) (T * K), badc); r_step.add((long) T, bads);
        if (badc || bads) { ++fails; note += " QUANT-VS-REFERENCE-MISMATCH"; }
        if (abits == 8 && bits == 8 && gold.t.count(name + ".codes")) {
            const int8_t * gc = (const int8_t *) gold.at(name + ".codes").data;
            const float *  gs = (const float *) gold.at(name + ".step").data;
            long bad = 0;
            for (size_t i = 0; i < T * K; ++i)
                if (got[i] != gc[i]) {
                    ++bad;
                    if (std::abs((int) got[i] - (int) gc[i]) > 1) ++g_code_off2;
                    // distance of the pre-rounding value from the half-way point between the two codes
                    const float mid  = ((float) got[i] + (float) gc[i]) * 0.5f;
                    const double dist = std::fabs((double) pre[i] - (double) mid);
                    g_code_maxdist = std::max(g_code_maxdist, dist);
                    if (dist > 0.02) ++g_code_far;
                }
            g_codes.add((long) (T * K), bad);
            for (size_t t = 0; t < T; ++t) g_step_maxrel = std::max(g_step_maxrel, std::fabs((double) step[t] / gs[t] - 1.0));
        }
        // (3) product from the device's own codes vs CPU, and both epilogues
        gemm_i32(q, bits, s, da.p, dw.p, dy.p).wait();
        gemm_f16o(q, bits, s, da.p, dw.p, dh.p, dstep.p, dscale.p).wait();
        scale_out(q, dy.p, (uint32_t) T, (uint32_t) O, dstep.p, dscale.p, dh2.p).wait();
        std::vector<int32_t> yr(T * O);
        std::vector<uint16_t> h(T * O), h2(T * O);
        dy.down(y.data(), T * O); dh.down(h.data(), T * O); dh2.down(h2.data(), T * O);
        tst::ref_gemm(got.data(), T, hw.data(), O, K, yr.data());
        const float * sc = (const float *) tsc.data;
        long bada = 0, badh = 0, badh2 = 0;
        for (size_t i = 0; i < T * O; ++i) {
            bada += y[i] != yr[i];
            const uint16_t e = ref::scale_one(yr[i], step[i / O], sc[i % O]);
            badh += h[i] != e; badh2 += h2[i] != e;
            const double exact = (double) yr[i] * (double) step[i / O] * (double) sc[i % O];
            if (std::fabs(exact) > 1e-3) f16_maxrel = std::max(f16_maxrel, std::fabs((double) ref::h2f(h[i]) / exact - 1.0));
        }
        r_acc.add((long) (T * O), bada); r_f16.add((long) (T * O), badh); r_f16b.add((long) (T * O), badh2);
        if (bada || badh || badh2) { ++fails; note += " PRODUCT-OR-EPILOGUE-MISMATCH"; }
        (bits == 8 ? mac8 : mac4) += (long) (O * K);
        ++ran;
        if (!note.empty() || idx % 16 == 0)
            printf("[%3d] %-26s w%d a%d O=%-4zu K=%-4zu T=%zu%s\n", idx, name.c_str(), wbits, abits, O, K, T, note.empty() ? " ok" : note.c_str());
    }
    printf("model %s: %d products run (indices %d..%d), weights at 8-bit rate %ld M, at 4-bit rate %ld M\n", model_path.c_str(), ran, first, last, mac8 / 1000000, mac4 / 1000000);
    if (g_acc.n) printf("  golden sums from golden codes      : %ld wrong of %ld\n", g_acc.bad, g_acc.n);
    printf("  quantizer codes vs CPU reference   : %ld wrong of %ld (exact half-way values seen: %ld)\n", r_codes.bad, r_codes.n, ties_exact);
    printf("  quantizer steps vs CPU reference   : %ld wrong of %ld (bitwise)\n", r_step.bad, r_step.n);
    if (g_codes.n)
        printf("  quantizer codes vs golden codes    : %ld differ of %ld (%.5f%%); off by more than one: %ld; farther than 0.02 of a step from the half-way point: %ld; "
               "largest distance %.5f; step max relative difference %.2e\n",
               g_codes.bad, g_codes.n, 100.0 * g_codes.bad / g_codes.n, g_code_off2, g_code_far, g_code_maxdist, g_step_maxrel);
    printf("  sums from device codes vs CPU      : %ld wrong of %ld\n", r_acc.bad, r_acc.n);
    printf("  fused epilogue fp16 vs CPU         : %ld wrong of %ld (bitwise); max relative deviation from exact %.2e\n", r_f16.bad, r_f16.n, f16_maxrel);
    printf("  separate epilogue fp16 vs CPU      : %ld wrong of %ld (bitwise)\n", r_f16b.bad, r_f16b.n);
    printf("model: %d failing products\n", fails);
    return fails;
}

// ---- float ops and quantizer rate ----------------------------------------------------------------
// RMSNorm against a CPU reference in the same operation order (bitwise), on random rows; the rate of
// the quantizer and of the float ops at a long request's size.
static int run_float(sycl::queue & q) {
    int fails = 0;
    for (int K : { 2048, 7680 })
        for (int T : { 1, 105, 1001 }) {
            tst::rng g(K + T);
            std::vector<uint16_t> x((size_t) T * K), y((size_t) T * K);
            std::vector<float> w(K);
            for (auto & v : x) { float u = 0; for (int i = 0; i < 4; ++i) u += (float) (g.next() % 2001) / 1000.0f - 1.0f; v = ref::f2h(u * 3.0f); }
            for (auto & v : w) v = 0.5f + (float) (g.next() % 1000) / 1000.0f;
            dbuf<sycl::half> dx(q, x.size()), dy(q, x.size()); dbuf<float> dwt(q, K);
            dx.up(x.data(), x.size()); dwt.up(w.data(), K);
            rmsnorm(q, dx.p, dy.p, T, K, dwt.p, 1e-5f).wait();
            dy.down(y.data(), y.size());
            long bad = 0;
            for (int t = 0; t < T; ++t) {
                float acc[16] = { 0 };
                for (int k = 0; k < K; ++k) { float v = ref::h2f(x[(size_t) t * K + k]); acc[k % 16] = acc[k % 16] + v * v; }
                float s8[8], s4[4], s2[2];
                for (int i = 0; i < 8; ++i) s8[i] = acc[i] + acc[i + 8];
                for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
                for (int i = 0; i < 2; ++i) s2[i] = s4[i] + s4[i + 2];
                const float inv = 1.0f / std::sqrt((s2[0] + s2[1]) / (float) K + 1e-5f);
                for (int k = 0; k < K; ++k) bad += y[(size_t) t * K + k] != ref::f2h((ref::h2f(x[(size_t) t * K + k]) * inv) * w[k]);
            }
            fails += bad != 0;
            printf("rmsnorm K=%-4d T=%-4d : %ld wrong of %zu (bitwise vs CPU)  %s\n", K, T, bad, x.size(), bad ? "FAIL" : "PASS");
        }
    // rates
    for (int K : { 2048, 7680 }) {
        const int T = 4096;
        const uint32_t tiles = tiles_for(T);
        std::vector<uint16_t> x((size_t) T * K);
        tst::rng g(K);
        for (auto & v : x) v = ref::f2h((float) (g.next() % 2001) / 1000.0f - 1.0f);
        std::vector<uint16_t> masks(K, 0);
        std::vector<float> w(K, 1.0f);
        dbuf<sycl::half> dx(q, x.size()), dy(q, x.size()); dbuf<uint16_t> dm(q, K); dbuf<float> dstep(q, (size_t) tiles * RC), dwt(q, K);
        dbuf<uint8_t> da8(q, (size_t) tiles * (K / 32) * AB), da4(q, (size_t) tiles * (K / 64) * AB);
        dx.up(x.data(), x.size()); dm.up(masks.data(), K); dwt.up(w.data(), K);
        auto time = [&](const char * what, auto && launch) {
            launch().wait();
            const int reps = 20;
            const double t0 = tst::now_s();
            for (int r = 0; r < reps; ++r) launch();
            q.wait();
            const double dt = (tst::now_s() - t0) / reps;
            printf("rate %-12s K=%-4d T=%d : %7.0f us/launch  %6.2f G elements/s  %7.3f us/token-row\n", what, K, T, dt * 1e6, (double) T * K / dt / 1e9, dt * 1e6 / T);
        };
        time("quantize s8", [&] { return quantize<8>(q, dx.p, T, K, dm.p, 0.031f, tiles, da8.p, dstep.p); });
        time("quantize s4", [&] { return quantize<4>(q, dx.p, T, K, dm.p, 0.335f, tiles, da4.p, dstep.p); });
        time("rmsnorm", [&] { return rmsnorm(q, dx.p, dy.p, T, K, dwt.p, 1e-5f); });
        time("swiglu", [&] { return swiglu(q, dx.p, K, dx.p, K, dy.p, K, T, K); });
    }
    printf("float: %d failing cases\n", fails);
    return fails;
}

// Feed-forward chain on the golden request, data staying on the card: golden input x of w1/w3 ->
// quantize -> two fused products (fp16) -> SwiGLU -> compare with the golden input of w2 (the CPU
// model's fp32 value of the same thing, stored as fp16).
static int run_ffn(sycl::queue & q, const std::string & model_path, const std::string & golden_path) {
    st::file model(model_path), gold(golden_path);
    st::json man = st::parse_json(model.meta("manifest").data(), model.meta("manifest").size());
    long n = 0, within1 = 0, within2 = 0, within8 = 0; double maxerr = 0, sumsq = 0, sumref = 0;
    for (int L = 0; L < 24; ++L) {
        const std::string p = "L" + std::to_string(L) + ".feed_forward.", gname = "L" + std::to_string(L) + ".ffn_in";
        if (man.at("linears").at(p + "w1").at("weight_bits").num != 8 || man.at("groups").at(gname).at("act_bits").num != 8) continue;
        const st::tensor & tx = gold.at(p + "w1.x"), & tref = gold.at(p + "w2.x"), & tsg = model.at(gname + ".signs");
        const size_t T = tx.shape[0], K = tx.shape[1], O = tref.shape[1], ks = K / 32;
        const float alpha = (float) man.at("groups").at(gname).at("alpha").num;
        const uint32_t tiles = tiles_for(T);
        const size_t Tp = (size_t) tiles * RC;
        std::vector<uint16_t> masks(K);
        sign_masks((const int8_t *) tsg.data, K, masks.data());
        dbuf<sycl::half> dx(q, T * K), d1(q, Tp * O), d3(q, Tp * O); dbuf<uint16_t> dm(q, K); dbuf<uint8_t> da(q, tiles * ks * AB), dw1(q, O / NW * ks * BB), dw3(q, O / NW * ks * BB);
        dbuf<float> dstep(q, Tp), ds1(q, O), ds3(q, O);
        std::vector<uint8_t> pw(O / NW * ks * BB);
        pack_weight((const int8_t *) model.at(p + "w1.codes").data, O, K, 8, pw.data()); dw1.up(pw.data(), pw.size());
        pack_weight((const int8_t *) model.at(p + "w3.codes").data, O, K, 8, pw.data()); dw3.up(pw.data(), pw.size());
        dx.up(tx.data, T * K); dm.up(masks.data(), K); ds1.up(model.at(p + "w1.scale").data, O); ds3.up(model.at(p + "w3.scale").data, O);
        gemm_shape s{ tiles, (uint32_t) (O / NW), (uint32_t) ks, (uint32_t) O };
        auto e0 = quantize<8>(q, dx.p, (uint32_t) T, (uint32_t) K, dm.p, alpha, tiles, da.p, dstep.p);
        auto e1 = gemm_int<PT::s8, MA, NB, true, out_kind::f16>(q, s, {}, da.p, dw1.p, d1.p, dstep.p, ds1.p, { e0 });
        auto e3 = gemm_int<PT::s8, MA, NB, true, out_kind::f16>(q, s, {}, da.p, dw3.p, d3.p, dstep.p, ds3.p, { e0 });
        swiglu(q, d1.p, O, d3.p, O, d1.p, O, (uint32_t) Tp, (uint32_t) O, { e1, e3 }).wait();
        std::vector<uint16_t> y(T * O);
        d1.down(y.data(), T * O);
        const uint16_t * r = (const uint16_t *) tref.data;
        for (size_t i = 0; i < T * O; ++i) {
            const double a = ref::h2f(y[i]), b = ref::h2f(r[i]);
            const int    d = std::abs((int) (int16_t) y[i] - (int) (int16_t) r[i]);  // fp16 steps apart when the signs agree
            const double e = std::fabs(a - b);
            ++n; sumsq += e * e; sumref += b * b; maxerr = std::max(maxerr, e);
            const bool same_sign = ((y[i] ^ r[i]) & 0x8000) == 0;
            within1 += same_sign && d <= 1; within2 += same_sign && d <= 2; within8 += same_sign && d <= 8;
        }
    }
    printf("ffn chain (quantize -> w1, w3 -> SwiGLU) vs golden w2 input, %ld values: relative rms error %.3e, max abs error %.4f; "
           "within 1 fp16 step %.3f%%, within 2: %.3f%%, within 8: %.3f%%\n",
           n, std::sqrt(sumsq / sumref), maxerr, 100.0 * within1 / n, 100.0 * within2 / n, 100.0 * within8 / n);
    return 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string mode = argc > 1 ? argv[1] : "";
    sycl::queue q(tst::pick_device());
    printf("test_kernels %s start %.3f device %s\n", mode.c_str(), tst::now_s(), q.get_device().get_info<sycl::info::device::name>().c_str());
    int rc = 2;
    if (mode == "random") rc = run_random(q);
    else if (mode == "model" && argc >= 4) rc = run_model(q, argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 0, argc > 5 ? atoi(argv[5]) : 1 << 30);
    else if (mode == "float") rc = run_float(q);
    else if (mode == "ffn" && argc >= 4) rc = run_ffn(q, argv[2], argv[3]);
    else fprintf(stderr, "usage: test_kernels random | model MODEL GOLDEN [first last]\n");
    printf("test_kernels end %.3f rc=%d\n", tst::now_s(), rc ? 1 : 0);
    return rc ? 1 : 0;
}
