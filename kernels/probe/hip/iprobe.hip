// Scratch probe (not part of Glint): gfx1201 integer WMMA forms, correctness vs CPU and sustained rate.
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

typedef int i2v __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));
enum { kI8 = 0, kI4 = 1, kI4W = 2 };
static const char* kName[3] = {"iu8 16x16x16 (s8xs8)", "iu4 16x16x16 (s4xs4)", "iu4 16x16x32 (s4xs4)"};
static const int kDw[3] = {2, 1, 2};       // operand dwords per lane
static const int kK[3] = {16, 16, 32};     // K per instruction
static const int kBits[3] = {8, 4, 4};

template <int OP> __device__ __forceinline__ i8v mma(const uint32_t* a, const uint32_t* b, i8v c) {
    if constexpr (OP == kI8) {
        i2v x, y; x[0] = a[0]; x[1] = a[1]; y[0] = b[0]; y[1] = b[1];
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y, c, false);
    } else if constexpr (OP == kI4) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, (int)a[0], true, (int)b[0], c, false);
    } else {
        i2v x, y; x[0] = a[0]; x[1] = a[1]; y[0] = b[0]; y[1] = b[1];
        return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, x, true, y, c, false);
    }
}

// one wave: frag[lane*4 + 0..1] = A dwords, [2..3] = B dwords; out[lane*8 + j] = acc[j]
template <int OP> __global__ void check(const uint32_t* frag, int* out) {
    const uint32_t l = threadIdx.x;
    uint32_t a[2] = {frag[l * 4], frag[l * 4 + 1]}, b[2] = {frag[l * 4 + 2], frag[l * 4 + 3]};
    i8v c = (i8v)(0);
    c = mma<OP>(a, b, c);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[l * 8 + j] = c[j];
}

template <int OP> __global__ __launch_bounds__(256) void peak(const uint32_t* __restrict__ src, int* out, int iters) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t* p = src + ((size_t)(blockIdx.x & 63u) * 32u + lane) * 32u;
    uint32_t a[8][2], b[8][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) { a[i][0] = p[i*2]; a[i][1] = p[i*2+1]; b[i][0] = p[16+i*2]; b[i][1] = p[16+i*2+1]; }
    i8v c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = (i8v)(0);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = mma<OP>(a[i], b[(i + 3) & 7], c[i]);
    }
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int t = 0; t < 8; ++t) s += c[i][t];
    if (s == 0x7fffffff) out[0] = s;
}

static long rd(const std::string& p) { FILE* f = fopen(p.c_str(), "r"); if (!f) return -1; long v = -1; if (fscanf(f, "%ld", &v) != 1) v = -1; fclose(f); return v; }
static std::string hwmon(const char* bus) {
    std::string b(bus); for (auto& ch : b) ch = (char)tolower(ch);
    std::string base = "/sys/bus/pci/devices/" + b + "/hwmon"; DIR* d = opendir(base.c_str()); if (!d) return "";
    std::string f; while (dirent* e = readdir(d)) if (!strncmp(e->d_name, "hwmon", 5)) { f = base + "/" + e->d_name; break; }
    closedir(d); return f;
}

template <int OP> static bool do_check(uint32_t* d_frag, int* d_out) {
    const int K = kK[OP], KH = K / 2, bits = kBits[OP];
    std::mt19937 rng(1234 + OP);
    const int lo = -(1 << (bits - 1)), hi = (1 << (bits - 1)) - 1;
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int> A(16 * K), B(K * 16);
    for (auto& v : A) v = dist(rng);
    for (auto& v : B) v = dist(rng);
    std::vector<uint32_t> frag(32 * 4, 0);
    const uint32_t mask = (1u << bits) - 1u;
    for (int l = 0; l < 32; ++l) {
        const int c = l & 15, h = l >> 4;
        for (int e = 0; e < KH; ++e) {
            const int k = h * KH + e, sh = e * bits;
            frag[l * 4 + sh / 32]     |= ((uint32_t)A[c * K + k] & mask) << (sh % 32);
            frag[l * 4 + 2 + sh / 32] |= ((uint32_t)B[k * 16 + c] & mask) << (sh % 32);
        }
    }
    hipMemcpy(d_frag, frag.data(), frag.size() * 4, hipMemcpyHostToDevice);
    hipLaunchKernelGGL(check<OP>, dim3(1), dim3(32), 0, 0, d_frag, d_out);
    std::vector<int> out(256);
    hipMemcpy(out.data(), d_out, 256 * 4, hipMemcpyDeviceToHost);
    int bad = 0, badT = 0;
    for (int l = 0; l < 32; ++l) for (int j = 0; j < 8; ++j) {
        const int c = l & 15, r = (l >> 4) * 8 + j;
        long ref = 0, refT = 0;
        for (int k = 0; k < K; ++k) { ref += (long)A[r * K + k] * B[k * 16 + c]; refT += (long)A[c * K + k] * B[k * 16 + r]; }
        if (out[l * 8 + j] != ref) ++bad;
        if (out[l * 8 + j] != refT) ++badT;
    }
    printf("check %-22s: %s (mismatches %d/256; transposed-map mismatches %d)\n", kName[OP], bad == 0 ? "EXACT vs CPU" : "MISMATCH", bad, badT);
    return bad == 0;
}

template <int OP> static void do_rate(const uint32_t* d_src, int* d_out, double secs, const std::string& hw, int grid) {
    int iters = 2000;
    auto launch = [&]() { hipLaunchKernelGGL(peak<OP>, dim3(grid), dim3(256), 0, 0, d_src, d_out, iters); hipDeviceSynchronize(); };
    auto t0 = std::chrono::steady_clock::now(); launch();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    iters = (int)(iters * 0.04 / dt); if (iters < 100) iters = 100;
    for (auto w0 = std::chrono::steady_clock::now(); std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.3;) launch();
    std::atomic<bool> stop(false); double mhz = 0, w = 0, tmax = 0; int n = 0;
    std::thread th([&]() { while (!stop.load()) { long f = rd(hw + "/freq1_input"), p = rd(hw + "/power1_average"), t = rd(hw + "/temp1_input");
        if (f > 0) { mhz += f / 1e6; w += p > 0 ? p / 1e6 : 0; if (t / 1e3 > tmax) tmax = t / 1e3; ++n; } std::this_thread::sleep_for(std::chrono::milliseconds(40)); } });
    long launches = 0; t0 = std::chrono::steady_clock::now();
    do { launch(); ++launches; dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (dt < secs);
    stop = true; th.join();
    const double wm = (double)launches * grid * 8.0 * 8.0 * iters, mac = wm * 256.0 * kK[OP];
    printf("rate  %-22s: %.2f G instr/s, %.1f T MAC/s (%.1f 'TOPS' at 2 ops/MAC)  sclk %.0f MHz  %.0f W  %.0f C  [%.2f s, grid %d]\n",
           kName[OP], wm / dt / 1e9, mac / dt / 1e12, 2 * mac / dt / 1e12, n ? mhz / n : 0, n ? w / n : 0, tmax, dt, grid);
}

int main(int argc, char** argv) {
    const char* want = argc > 1 ? argv[1] : ""; const double secs = argc > 2 ? atof(argv[2]) : 1.2; const int grid = argc > 3 ? atoi(argv[3]) : 1536;
    int n = 0; hipGetDeviceCount(&n); int dev = -1; char bus[64] = {};
    for (int i = 0; i < n; ++i) { char b[64] = {}; hipDeviceGetPCIBusId(b, sizeof b, i); std::string s(b); for (auto& ch : s) ch = (char)tolower(ch);
        printf("device %d: %s\n", i, s.c_str()); if (dev < 0 && s.find(want) != std::string::npos) { dev = i; strcpy(bus, s.c_str()); } }
    if (dev < 0) { printf("no device matching '%s'\n", want); return 2; }
    hipSetDevice(dev); hipDeviceProp_t pr; hipGetDeviceProperties(&pr, dev);
    printf("using %d (%s) %s arch %s, %d CUs\n", dev, bus, pr.name, pr.gcnArchName, pr.multiProcessorCount);
    const std::string hw = hwmon(bus);
    uint32_t* d_frag; int* d_out; uint32_t* d_src;
    hipMalloc(&d_frag, 32 * 4 * 4); hipMalloc(&d_out, 256 * 4);
    const size_t ns = 64 * 32 * 32; std::vector<uint32_t> src(ns); std::mt19937 rng(7); for (auto& v : src) v = rng();
    hipMalloc(&d_src, ns * 4); hipMemcpy(d_src, src.data(), ns * 4, hipMemcpyHostToDevice);
    bool ok = do_check<kI8>(d_frag, d_out); ok &= do_check<kI4>(d_frag, d_out); ok &= do_check<kI4W>(d_frag, d_out);
    if (secs > 0) { do_rate<kI8>(d_src, d_out, secs, hw, grid); do_rate<kI4>(d_src, d_out, secs, hw, grid); do_rate<kI4W>(d_src, d_out, secs, hw, grid); }
    hipFree(d_frag); hipFree(d_out); hipFree(d_src);
    return ok ? 0 : 1;
}
