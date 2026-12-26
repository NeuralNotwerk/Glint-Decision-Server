// Scratch probe (not part of Glint): integer tensor-core mma forms on sm_89, correctness vs CPU and sustained rate.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// FORM: 0 = s8 k16 (A2 B1), 1 = s8 k32 (A4 B2), 2 = s4 k32 (A2 B1), 3 = s4 k64 (A4 B2)
static const char* kName[4] = {"m16n8k16 s8xs8", "m16n8k32 s8xs8", "m16n8k32 s4xs4", "m16n8k64 s4xs4"};
static const int kNA[4] = {2, 4, 2, 4}, kBits[4] = {8, 8, 4, 4}, kK[4] = {16, 32, 32, 64};

template <int F> __device__ __forceinline__ void mma(int* d, const uint32_t* a, const uint32_t* b) {
    if (F == 0)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    else if (F == 1)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else if (F == 2)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    else
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// one warp: frag[lane*8 + 0..3] = A regs, [4..5] = B regs; out[lane*4 + j] = d[j]
template <int F> __global__ void check(const uint32_t* frag, int* out) {
    const int l = threadIdx.x;
    uint32_t a[4] = {frag[l*8], frag[l*8+1], frag[l*8+2], frag[l*8+3]}, b[2] = {frag[l*8+4], frag[l*8+5]};
    int d[4] = {0, 0, 0, 0};
    mma<F>(d, a, b);
    for (int j = 0; j < 4; ++j) out[l*4 + j] = d[j];
}

template <int F> __global__ void peak(const uint32_t* __restrict__ src, int* out, int iters) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t* p = src + ((size_t)(blockIdx.x & 63u) * 32u + lane) * 48u;
    uint32_t a[8][4], b[8][2];
    for (int i = 0; i < 8; ++i) { for (int r = 0; r < 4; ++r) a[i][r] = p[i*4 + r]; b[i][0] = p[32 + i*2]; b[i][1] = p[33 + i*2]; }
    int c[8][4];
    for (int i = 0; i < 8; ++i) for (int r = 0; r < 4; ++r) c[i][r] = 0;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) mma<F>(c[i], a[i], b[(i + 3) & 7]);
    }
    int s = 0;
    for (int i = 0; i < 8; ++i) for (int r = 0; r < 4; ++r) s += c[i][r];
    if (s == 0x7fffffff) out[0] = s;
}

template <int F> static bool do_check(uint32_t* d_frag, int* d_out, int variant) {
    const int K = kK[F], bits = kBits[F], per = 32 / bits, rr = kNA[F] / 2;   // regs per A row-half; elements per reg
    std::mt19937 rng(99 + F);
    std::uniform_int_distribution<int> dist(-(1 << (bits - 1)), (1 << (bits - 1)) - 1);
    std::vector<int> A(16 * K), B(K * 8);
    for (auto& v : A) v = dist(rng);
    for (auto& v : B) v = dist(rng);
    std::vector<uint32_t> frag(32 * 8, 0);
    const uint32_t mask = (1u << bits) - 1u;
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, t = l & 3;
        for (int i = 0; i < rr * per; ++i) {                 // K/4 elements per thread per row
            const int k = t * (K / 4) + i, reg = i / per, sh = (i % per) * bits;
            const int r0 = variant ? reg * 2 : reg, r1 = variant ? reg * 2 + 1 : rr + reg;
            frag[l*8 + r0] |= ((uint32_t)A[g * K + k] & mask) << sh;          // rows 0..7
            frag[l*8 + r1] |= ((uint32_t)A[(g + 8) * K + k] & mask) << sh;    // rows 8..15
            frag[l*8 + 4 + reg]  |= ((uint32_t)B[k * 8 + g] & mask) << sh;
        }
    }
    cudaMemcpy(d_frag, frag.data(), frag.size() * 4, cudaMemcpyHostToDevice);
    check<F><<<1, 32>>>(d_frag, d_out);
    std::vector<int> out(128);
    cudaError_t e = cudaMemcpy(out.data(), d_out, 128 * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int l = 0; l < 32; ++l) for (int j = 0; j < 4; ++j) {
        const int g = l >> 2, t = l & 3, row = g + (j >= 2 ? 8 : 0), col = t * 2 + (j & 1);
        long ref = 0; for (int k = 0; k < K; ++k) ref += (long)A[row * K + k] * B[k * 8 + col];
        if (out[l*4 + j] != ref) ++bad;
    }
    printf("check[A-layout %d] %-16s: %s (mismatches %d/128, cuda err %d)\n", variant, kName[F], bad == 0 && e == cudaSuccess ? "EXACT vs CPU" : "MISMATCH", bad, (int)e);
    return bad == 0;
}

template <int F> static void do_rate(const uint32_t* d_src, int* d_out, double secs, int grid) {
    int iters = 2000; double dt;
    auto launch = [&]() { peak<F><<<grid, 256>>>(d_src, d_out, iters); cudaDeviceSynchronize(); };
    launch();
    auto t0 = std::chrono::steady_clock::now(); launch();
    dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    iters = (int)(iters * 0.04 / dt); if (iters < 100) iters = 100;
    for (auto w0 = std::chrono::steady_clock::now(); std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.3;) launch();
    long n = 0; t0 = std::chrono::steady_clock::now();
    do { launch(); ++n; dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (dt < secs);
    const double ins = (double)n * grid * 8.0 * 8.0 * iters, mac = ins * 128.0 * kK[F];
    printf("rate  %-16s: %.2f G instr/s, %.1f T MAC/s (%.1f 'TOPS' at 2 ops/MAC) [%.2f s, grid %d, iters %d]\n", kName[F], ins / dt / 1e9, mac / dt / 1e12, 2 * mac / dt / 1e12, dt, grid, iters);
    fflush(stdout);
}

int main(int argc, char** argv) {
    const double secs = argc > 1 ? atof(argv[1]) : 1.2; const int grid = argc > 2 ? atoi(argv[2]) : 2048;
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, 0);
    printf("device 0: %s, sm_%d%d, %d SMs\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    uint32_t *d_frag, *d_src; int* d_out;
    cudaMalloc(&d_frag, 32 * 8 * 4); cudaMalloc(&d_out, 128 * 4);
    const size_t ns = 64 * 32 * 48; std::vector<uint32_t> src(ns); std::mt19937 rng(7); for (auto& v : src) v = rng();
    cudaMalloc(&d_src, ns * 4); cudaMemcpy(d_src, src.data(), ns * 4, cudaMemcpyHostToDevice);
    bool ok = true; for (int v = 0; v < 2; ++v) { do_check<0>(d_frag, d_out, v); do_check<1>(d_frag, d_out, v); do_check<2>(d_frag, d_out, v); do_check<3>(d_frag, d_out, v); }
    if (secs > 0) { do_rate<0>(d_src, d_out, secs, grid); do_rate<1>(d_src, d_out, secs, grid); do_rate<2>(d_src, d_out, secs, grid); do_rate<3>(d_src, d_out, secs, grid); }
    cudaFree(d_frag); cudaFree(d_out); cudaFree(d_src);
    return ok ? 0 : 1;
}
