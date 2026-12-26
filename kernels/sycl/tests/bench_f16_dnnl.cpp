// fp16 product of a model shape through oneDNN matmul on the same card: the route llama.cpp's SYCL
// backend takes for every weight product above 80 tokens (weights already in fp16 here; production
// additionally converts them from Q8_0 on every request).
//
//   bench_f16_dnnl O K secs T...        fp16 x fp16 -> fp16
//   bench_f16_dnnl O K secs s8 T...     the library's own s8 x s8 -> s32 matmul, for comparison
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>

#include "common.hpp"

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) { fprintf(stderr, "usage: bench_f16_dnnl O K secs T...\n"); return 2; }
    const int O = atoi(argv[1]), K = atoi(argv[2]);
    const double secs = atof(argv[3]);
    sycl::queue q(tst::pick_device());
    printf("bench_f16_dnnl start %.3f device %s O=%d K=%d\n", tst::now_s(), q.get_device().get_info<sycl::info::device::name>().c_str(), O, K);
    using namespace dnnl;
    engine eng = sycl_interop::make_engine(q.get_device(), q.get_context());
    stream strm = sycl_interop::make_stream(eng, q);
    std::vector<sycl::half> hw((size_t) O * K);
    tst::rng g(31);
    for (auto & v : hw) v = (float) ((int) (g.next() % 7) - 3);
    sycl::half * dw = (sycl::half *) sycl::aligned_alloc_device(64, hw.size() * 2, q);
    q.memcpy(dw, hw.data(), hw.size() * 2).wait();
    if (!strcmp(argv[4], "s8")) {
        std::vector<int8_t> w8((size_t) O * K);
        g.codes(w8.data(), w8.size(), 8);
        int8_t * dw8 = (int8_t *) sycl::aligned_alloc_device(64, w8.size(), q);
        q.memcpy(dw8, w8.data(), w8.size()).wait();
        for (int ai = 5; ai < argc; ++ai) {
            const int T = atoi(argv[ai]);
            std::vector<int8_t> a8((size_t) T * K);
            g.codes(a8.data(), a8.size(), 8);
            int8_t * da = (int8_t *) sycl::aligned_alloc_device(64, a8.size(), q);
            int32_t * dy = (int32_t *) sycl::aligned_alloc_device(64, (size_t) T * O * 4, q);
            q.memcpy(da, a8.data(), a8.size()).wait();
            memory::desc a_md({ T, K }, memory::data_type::s8, memory::format_tag::ab);
            memory::desc w_md({ K, O }, memory::data_type::s8, memory::format_tag::ba);
            memory::desc y_md({ T, O }, memory::data_type::s32, memory::format_tag::ab);
            matmul::primitive_desc pd(eng, a_md, w_md, y_md);
            matmul prim(pd);
            memory am = sycl_interop::make_memory(a_md, eng, sycl_interop::memory_kind::usm, da);
            memory wm = sycl_interop::make_memory(w_md, eng, sycl_interop::memory_kind::usm, dw8);
            memory ym = sycl_interop::make_memory(y_md, eng, sycl_interop::memory_kind::usm, dy);
            auto run = [&] { prim.execute(strm, { { DNNL_ARG_SRC, am }, { DNNL_ARG_WEIGHTS, wm }, { DNNL_ARG_DST, ym } }); };
            run(); strm.wait();
            double t0 = tst::now_s();
            run(); strm.wait();
            double t1 = tst::now_s();
            int reps = (int) (secs / (t1 - t0) + 0.5);
            reps = reps < 1 ? 1 : reps > 2000 ? 2000 : reps;
            const double tstart = tst::now_s();
            t0 = tst::now_s();
            for (int r = 0; r < reps; ++r) run();
            strm.wait();
            t1 = tst::now_s();
            std::vector<int32_t> row(O);
            long bad = 0, n = 0;
            for (int i = 0; i < 4; ++i) {
                const int t = i == 0 ? 0 : i == 1 ? T - 1 : (int) (g.next() % T);
                q.memcpy(row.data(), dy + (size_t) t * O, (size_t) O * 4).wait();
                for (int o = 0; o < O; o += 5) { ++n; bad += row[o] != tst::ref_dot(a8.data() + (size_t) t * K, w8.data() + (size_t) o * K, K); }
            }
            printf("gemm s8-dnnl  T=%-5d impl %s  start %.3f dur %.3f s reps %-4d %7.0f us/launch  %8.2f G MAC/s  check %ld/%ld %s\n", T, pd.impl_info_str(),
                   tstart, t1 - t0, reps, (t1 - t0) / reps * 1e6, (double) T * O * K * reps / (t1 - t0) / 1e9, n - bad, n, bad ? "MISMATCH" : "ok");
            sycl::free(da, q); sycl::free(dy, q);
        }
        sycl::free(dw8, q);
        return 0;
    }
    for (int ai = 4; ai < argc; ++ai) {
        const int T = atoi(argv[ai]);
        std::vector<sycl::half> ha((size_t) T * K);
        for (auto & v : ha) v = (float) ((int) (g.next() % 5) - 2);
        sycl::half * da = (sycl::half *) sycl::aligned_alloc_device(64, ha.size() * 2, q);
        sycl::half * dy = (sycl::half *) sycl::aligned_alloc_device(64, (size_t) T * O * 2, q);
        q.memcpy(da, ha.data(), ha.size() * 2).wait();
        // y[T x O] = a[T x K] * w^T, w stored [O x K] row major = a [K x O] matrix in "ba" order
        memory::desc a_md({ T, K }, memory::data_type::f16, memory::format_tag::ab);
        memory::desc w_md({ K, O }, memory::data_type::f16, memory::format_tag::ba);
        memory::desc y_md({ T, O }, memory::data_type::f16, memory::format_tag::ab);
        matmul::primitive_desc pd(eng, a_md, w_md, y_md);
        matmul prim(pd);
        memory am = sycl_interop::make_memory(a_md, eng, sycl_interop::memory_kind::usm, da);
        memory wm = sycl_interop::make_memory(w_md, eng, sycl_interop::memory_kind::usm, dw);
        memory ym = sycl_interop::make_memory(y_md, eng, sycl_interop::memory_kind::usm, dy);
        auto run = [&] { prim.execute(strm, { { DNNL_ARG_SRC, am }, { DNNL_ARG_WEIGHTS, wm }, { DNNL_ARG_DST, ym } }); };
        run(); strm.wait();
        double t0 = tst::now_s();
        run(); strm.wait();
        double t1 = tst::now_s();
        int reps = (int) (secs / (t1 - t0) + 0.5);
        reps = reps < 1 ? 1 : reps > 2000 ? 2000 : reps;
        const double tstart = tst::now_s();
        t0 = tst::now_s();
        for (int r = 0; r < reps; ++r) run();
        strm.wait();
        t1 = tst::now_s();
        std::vector<sycl::half> row(O);
        long bad = 0, n = 0;
        for (int i = 0; i < 4; ++i) {
            const int t = i == 0 ? 0 : i == 1 ? T - 1 : (int) (g.next() % T);
            q.memcpy(row.data(), dy + (size_t) t * O, (size_t) O * 2).wait();
            for (int o = 0; o < O; o += 5) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += (double) (float) ha[(size_t) t * K + k] * (double) (float) hw[(size_t) o * K + k];
                ++n; bad += (double) (float) row[o] != s;  // small integers, |sum| < 2048: exact in fp16
            }
        }
        printf("gemm f16-dnnl T=%-5d impl %s  start %.3f dur %.3f s reps %-4d %7.0f us/launch  %8.2f G MAC/s  check %ld/%ld %s\n", T, pd.impl_info_str(),
               tstart, t1 - t0, reps, (t1 - t0) / reps * 1e6, (double) T * O * K * reps / (t1 - t0) / 1e9, n - bad, n, bad ? "MISMATCH" : "ok");
        sycl::free(da, q); sycl::free(dy, q);
    }
    sycl::free(dw, q);
    printf("bench_f16_dnnl end %.3f\n", tst::now_s());
    return 0;
}
