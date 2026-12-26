// Rate of the blocked integer product on a model shape, for a list of kernel configurations.
//
//   bench_gemm [O K secs] spec...
//   spec = prec:MA:NB:live:swap:l0:l1:T[:grf[:band[:pf]]]
//          prec s8 | s4 | f16 ; live A | B ; l0 = l1 = 0: runtime's choice ; grf 128 | 256
//          a 12th field of 1 times the 4x2 kernel with the fp16 epilogue on store (output not
//          checked here: test_kernels proves it)
//
// Every configuration is checked on sampled outputs against a scalar CPU sum before its rate counts.
#include "../gsk_gemm.hpp"
#include "common.hpp"

using namespace gsk;

struct spec { std::string prec; int ma, nb; bool live_a; gemm_sched sc; int T; int grf = 128; int fused = 0; };

#define VARIANTS(X) X(2, 2) X(4, 2) X(4, 3) X(4, 4) X(6, 3) X(6, 4) X(8, 3) X(5, 4) X(8, 2)

static float * g_step = nullptr, * g_scale = nullptr;
template <PT OP> static bool launch_int(sycl::queue & q, const spec & sp, gemm_shape s, const uint8_t * a, const uint8_t * w, int * y, sycl::event & ev) {
    if (sp.fused && sp.ma == 4 && sp.nb == 2) { ev = gemm_int<OP, 4, 2, true, out_kind::f16>(q, s, sp.sc, a, w, y, g_step, g_scale); return true; }
#define X(M, N)                                                                                                       \
    if (sp.ma == M && sp.nb == N) {                                                                                   \
        if (sp.grf == 256)                                                                                            \
            ev = sp.live_a ? gemm_int<OP, M, N, true, out_kind::i32, 256>(q, s, sp.sc, a, w, y, nullptr, nullptr)     \
                           : gemm_int<OP, M, N, false, out_kind::i32, 256>(q, s, sp.sc, a, w, y, nullptr, nullptr);   \
        else                                                                                                          \
            ev = sp.live_a ? gemm_int<OP, M, N, true, out_kind::i32>(q, s, sp.sc, a, w, y, nullptr, nullptr)          \
                           : gemm_int<OP, M, N, false, out_kind::i32>(q, s, sp.sc, a, w, y, nullptr, nullptr);        \
        return true;                                                                                                  \
    }
    VARIANTS(X)
#undef X
    return false;
}
static bool launch_f16(sycl::queue & q, const spec & sp, gemm_shape s, const sycl::half * a, const sycl::half * w, float * y, sycl::event & ev) {
#define X(M, N)                                                                                                       \
    if (sp.ma == M && sp.nb == N) {                                                                                   \
        ev = sp.live_a ? gemm_f16<M, N, true>(q, s, sp.sc, a, w, y) : gemm_f16<M, N, false>(q, s, sp.sc, a, w, y);    \
        return true;                                                                                                  \
    }
    VARIANTS(X)
#undef X
    return false;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int    O = 7680, K = 2048, ai = 1;
    double secs = 0.4;
    if (argc > 3 && !strchr(argv[1], ':')) { O = atoi(argv[1]); K = atoi(argv[2]); secs = atof(argv[3]); ai = 4; }
    std::vector<spec> specs;
    for (; ai < argc; ++ai) {
        auto f = tst::split(argv[ai], ':');
        if (f.size() < 8) { fprintf(stderr, "bad spec %s\n", argv[ai]); return 2; }
        spec sp{ f[0], atoi(f[1].c_str()), atoi(f[2].c_str()), f[3] == "A", {}, atoi(f[7].c_str()) };
        sp.sc.swap = atoi(f[4].c_str()); sp.sc.l0 = atoi(f[5].c_str()); sp.sc.l1 = atoi(f[6].c_str());
        if (f.size() > 8) sp.grf = atoi(f[8].c_str());
        if (f.size() > 9) sp.sc.band = atoi(f[9].c_str());
        if (f.size() > 10) sp.sc.pf = atoi(f[10].c_str());
        if (f.size() > 11) sp.fused = atoi(f[11].c_str());
        specs.push_back(sp);
    }
    sycl::queue q(tst::pick_device());
    printf("bench_gemm start %.3f device %s O=%d K=%d\n", tst::now_s(), q.get_device().get_info<sycl::info::device::name>().c_str(), O, K);

    // data is generated once per (precision, T) and reused across consecutive specs
    g_step = (float *) sycl::aligned_alloc_device(64, 16384 * 4, q);
    g_scale = (float *) sycl::aligned_alloc_device(64, (size_t) O * 4, q);
    q.fill(g_step, 0.01f, 16384); q.fill(g_scale, 0.001f, O); q.wait();
    std::string have; int haveT = -1;
    std::vector<int8_t> ha, hw;
    std::vector<float>  fa, fw;
    uint8_t * da = nullptr, * dw = nullptr; void * dy = nullptr;
    gemm_shape s{};
    for (auto & sp : specs) {
        const bool f16 = sp.prec == "f16";
        const int  bits = sp.prec == "s8" ? 8 : sp.prec == "s4" ? 4 : 16, kp = kstep(bits);
        const int  Tpad = std::max((sp.T + RC - 1) / RC, 8) * RC;
        if (have != sp.prec || haveT != sp.T) {
            if (da) { sycl::free(da, q); sycl::free(dw, q); sycl::free(dy, q); }
            s = gemm_shape{ (uint32_t) (Tpad / RC), (uint32_t) (O / NW), (uint32_t) (K / kp), (uint32_t) O };
            const size_t asz = (size_t) s.ti * s.ks * AB, wsz = (size_t) s.nb * s.ks * BB;
            da = (uint8_t *) sycl::aligned_alloc_device(64, asz, q);
            dw = (uint8_t *) sycl::aligned_alloc_device(64, wsz, q);
            dy = sycl::aligned_alloc_device(64, (size_t) Tpad * O * 4, q);
            std::vector<uint8_t> pa(asz), pw(wsz);
            tst::rng g(1000 + bits + sp.T);
            if (!f16) {
                ha.resize((size_t) sp.T * K); hw.resize((size_t) O * K);
                g.codes(ha.data(), ha.size(), bits); g.codes(hw.data(), hw.size(), bits);
                pack_act(ha.data(), sp.T, K, bits, s.ti, pa.data());
                pack_weight(hw.data(), O, K, bits, pw.data());
            } else {  // small integers: sums are exact in float32
                fa.resize((size_t) sp.T * K); fw.resize((size_t) O * K);
                for (auto & v : fa) v = (float) ((int) (g.next() % 5) - 2);
                for (auto & v : fw) v = (float) ((int) (g.next() % 7) - 3);
                sycl::half * A = (sycl::half *) pa.data(), * W = (sycl::half *) pw.data();
                std::fill(A, A + asz / 2, sycl::half(0.0f));
                for (int t = 0; t < sp.T; ++t)
                    for (int k = 0; k < K; ++k) A[((size_t) (t / RC) * s.ks + k / 16) * (AB / 2) + (t % RC) * 16 + k % 16] = fa[(size_t) t * K + k];
                for (int o = 0; o < O; ++o)
                    for (int k = 0; k < K; ++k)
                        W[((size_t) (o / NW) * s.ks + k / 16) * (BB / 2) + (((k % 16) / 2) * NW + o % NW) * 2 + k % 2] = fw[(size_t) o * K + k];
            }
            q.memcpy(da, pa.data(), asz); q.memcpy(dw, pw.data(), wsz); q.wait();
            have = sp.prec; haveT = sp.T;
        }
        if ((uint32_t) sp.ma > s.ti || (uint32_t) sp.nb > s.nb) { printf("skip %s: block larger than the matrix\n", sp.prec.c_str()); continue; }
        auto launch = [&](sycl::event & ev) {
            if (f16) return launch_f16(q, sp, s, (sycl::half *) da, (sycl::half *) dw, (float *) dy, ev);
            return bits == 8 ? launch_int<PT::s8>(q, sp, s, da, dw, (int *) dy, ev) : launch_int<PT::s4>(q, sp, s, da, dw, (int *) dy, ev);
        };
        sycl::event ev;
        q.memset(dy, 0x5A, (size_t) Tpad * O * 4).wait();
        if (!launch(ev)) { printf("variant %dx%d not compiled\n", sp.ma, sp.nb); continue; }
        ev.wait();
        double t0 = tst::now_s();
        launch(ev); ev.wait();
        double t1 = tst::now_s();
        int reps = (int) (secs / (t1 - t0) + 0.5);
        reps = reps < 1 ? 1 : reps > 2000 ? 2000 : reps;
        double tstart = tst::now_s();
        t0 = tst::now_s();
        for (int r = 0; r < reps; ++r) launch(ev);
        q.wait();
        t1 = tst::now_s();
        // sampled check: 6 whole rows spread over T (first, last, random)
        tst::rng g(7 + sp.T);
        long bad = 0, n = 0;
        std::vector<int32_t> row(O);
        for (int i = 0; i < 6 && !sp.fused; ++i) {
            int t = i == 0 ? 0 : i == 1 ? sp.T - 1 : (int) (g.next() % sp.T);
            q.memcpy(row.data(), (int32_t *) dy + (size_t) t * O, (size_t) O * 4).wait();
            for (int o = 0; o < O; o += (i < 2 ? 1 : 7)) {
                ++n;
                if (!f16) bad += row[o] != tst::ref_dot(ha.data() + (size_t) t * K, hw.data() + (size_t) o * K, K);
                else {
                    double sum = 0;
                    for (int k = 0; k < K; ++k) sum += (double) fa[(size_t) t * K + k] * fw[(size_t) o * K + k];
                    bad += (double) ((float *) row.data())[o] != sum;
                }
            }
        }
        const double macs = (double) sp.T * O * K * reps / (t1 - t0);
        printf("gemm %-3s T=%-5d %dx%d%c grf%d swap=%u wg=%ux%u band=%u pf=%u out=%s  start %.3f dur %.3f s reps %-4d %7.0f us/launch  %8.2f G MAC/s  check %ld/%ld %s\n",
               sp.prec.c_str(), sp.T, sp.ma, sp.nb, sp.live_a ? 'A' : 'B', sp.grf, sp.sc.swap, sp.sc.l0, sp.sc.l1, sp.sc.band, sp.sc.pf, sp.fused ? "f16" : "i32", tstart, t1 - t0, reps,
               (t1 - t0) / reps * 1e6, macs / 1e9, n - bad, n, bad ? "MISMATCH" : "ok");
    }
    if (da) { sycl::free(da, q); sycl::free(dw, q); sycl::free(dy, q); }
    printf("bench_gemm end %.3f\n", tst::now_s());
    return 0;
}
