// The card's own half-precision GEMM (rocBLAS) at the shape of the integer product benchmark, for
// comparison:  C [rows x outputs] = A [rows x K] * B [K x outputs], fp16 in and out.
//   bench_f16 [rows,rows,...] [outputs] [K] [seconds]
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    const std::string rows_arg = argc > 1 ? argv[1] : "128,1024,4096,12500";
    const size_t O = argc > 2 ? (size_t) atoll(argv[2]) : 7680, K = argc > 3 ? (size_t) atoll(argv[3]) : 2048;
    const double secs = argc > 4 ? atof(argv[4]) : 1.5;
    rocblas_handle h;
    if (rocblas_create_handle(&h) != rocblas_status_success) { fprintf(stderr, "rocblas_create_handle failed\n"); return 2; }
    hipDeviceProp_t pr;
    hipGetDeviceProperties(&pr, 0);
    printf("rocBLAS hgemm, %zu outputs x K %zu, device %s\n", O, K, pr.name);
    for (size_t b = 0; b < rows_arg.size();) {
        size_t e = rows_arg.find(',', b);
        if (e == std::string::npos) e = rows_arg.size();
        const size_t T = (size_t) atoll(rows_arg.substr(b, e - b).c_str());
        b = e + 1;
        std::vector<uint16_t> ha(T * K), hb(K * O);
        uint64_t s = 88172645463325252ull;
        auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; _Float16 v = (_Float16) (((float) ((s >> 11) & 0xFFFF) / 65536.0f - 0.5f) * 0.1f); uint16_t u; memcpy(&u, &v, 2); return u; };
        for (auto& v : ha) v = rnd();
        for (auto& v : hb) v = rnd();
        rocblas_half *da, *db, *dc;
        hipMalloc(&da, T * K * 2); hipMalloc(&db, K * O * 2); hipMalloc(&dc, T * O * 2);
        hipMemcpy(da, ha.data(), T * K * 2, hipMemcpyHostToDevice);
        hipMemcpy(db, hb.data(), K * O * 2, hipMemcpyHostToDevice);
        rocblas_half one, zero;
        { _Float16 v = 1.0f; memcpy(&one, &v, 2); v = 0.0f; memcpy(&zero, &v, 2); }
        auto run = [&]() {
            // column-major: C (T x O) = A (T x K) * B (K x O)
            return rocblas_hgemm(h, rocblas_operation_none, rocblas_operation_none, (rocblas_int) T, (rocblas_int) O, (rocblas_int) K, &one, da, (rocblas_int) T, db,
                                 (rocblas_int) K, &zero, dc, (rocblas_int) T);
        };
        if (run() != rocblas_status_success) { printf("  rows %zu: rocblas_hgemm failed\n", T); return 1; }
        hipDeviceSynchronize();
        double t0 = now_s(); run(); hipDeviceSynchronize();
        const double once = now_s() - t0;
        const int    batch = std::max(1, (int) (0.05 / std::max(once, 1e-6)));
        long n = 0; double dt = 0, best = 1e30;
        t0 = now_s();
        do {
            const double b0 = now_s();
            for (int i = 0; i < batch; ++i) run();
            hipDeviceSynchronize();
            best = std::min(best, (now_s() - b0) / batch);
            n += batch; dt = now_s() - t0;
        } while (dt < secs);
        const double mac = (double) T * O * K;
        printf("  fp16 rows %-6zu: %7.2f x10^12 MAC/s mean, %7.2f best batch (%.3f ms a product)\n", T, mac * n / dt / 1e12, mac / best / 1e12, dt / n * 1e3);
        fflush(stdout);
        hipFree(da); hipFree(db); hipFree(dc);
    }
    rocblas_destroy_handle(h);
    return 0;
}
