// int4 hardware probe for Intel Xe2 (Arc Pro B50): SYCL ESIMD xmx::dpas at 8/4/2-bit operand
// precisions, checked against a scalar CPU reference, plus a multiply-accumulate rate benchmark.
//
// Build (inside the oneAPI container):
//   icpx -fsycl -O2 -DMODE_CHECK          probe.cpp -o probe_check -lze_loader
//   icpx -fsycl -O2 -DMODE_BENCH -DNCH=2  probe.cpp -o probe_bench2 -lze_loader
// Run with UR_LOADER_USE_LEVEL_ZERO_V2=0.
//
// dpas computes Result[M x N] = C + A[M x K] * B[K x N] with M = repeat count (8 here),
// N = execution size (16 on Xe2), K = 8 (systolic depth) * OPC, OPC = min(8, 32 / max(bitsA, bitsB)).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define HAVE_ZE 1
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using PT = xmx::dpas_argument_type;

static constexpr int RC = 8;   // repeat count = rows of A
static constexpr int NW = 16;  // execution size on Xe2 = columns of B
static constexpr int SD = 8;   // systolic depth

constexpr int pbits(PT p) {
    return (p == PT::u2 || p == PT::s2) ? 2 : (p == PT::u4 || p == PT::s4) ? 4 : (p == PT::u8 || p == PT::s8) ? 8 : 16;
}
constexpr bool psigned(PT p) { return p == PT::s2 || p == PT::s4 || p == PT::s8; }
constexpr int opc(PT b, PT a) {
    int m = pbits(a) > pbits(b) ? pbits(a) : pbits(b);
    int o = 32 / m;
    return o > 8 ? 8 : o;
}
constexpr int kdim(PT b, PT a) { return SD * opc(b, a); }
constexpr int bbytes(PT b, PT a) { return kdim(b, a) * NW * pbits(b) / 8; }
constexpr int abytes(PT b, PT a) { return RC * kdim(b, a) * pbits(a) / 8; }
static const char * pname(PT p) {
    switch (p) {
        case PT::u2: return "u2"; case PT::s2: return "s2"; case PT::u4: return "u4"; case PT::s4: return "s4";
        case PT::u8: return "u8"; case PT::s8: return "s8"; case PT::fp16: return "f16"; default: return "?";
    }
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// ---- scalar reference ---------------------------------------------------------------------------
// Layout (confirmed on the card; a first version of this reference assumed B was packed per depth
// step and failed exactly the combinations where B holds fewer than 32 bits per column per step):
// elements are little-endian in bit order: element e of a p-bit operand is bits [e*p, e*p+p) of the
// byte array (so for 4 bits the LOW nibble of a byte is the lower-numbered element).
// A is row major and tight: element (r, k) is e = r*K + k.
// B is "VNNI" in 32-bit units: with E = 32 / bitsB elements per dword, element (k, n) lives in dword
// (k / E) * N + n at bit (k % E) * bitsB, i.e. e = ((k / E) * N + n) * E + k % E. For 8x8 and 4x4
// E equals OPC; for B=4-bit with A=8-bit one dword holds 8 k (two depth steps) of a column.
static inline int64_t getel(const uint8_t * p, size_t e, int bits, bool sgn) {
    size_t   bit = e * bits;
    uint32_t v   = (p[bit / 8] >> (bit % 8)) & ((1u << bits) - 1);
    if (sgn && (v >> (bits - 1))) return (int64_t) v - (1 << bits);
    return v;
}
// exact product term (no accumulator) for output (r, n)
static int64_t ref_dot(const uint8_t * B, const uint8_t * A, PT bp, PT ap, int r, int n) {
    const int K = kdim(bp, ap), O = 32 / pbits(bp);
    int64_t   s = 0;
    for (int k = 0; k < K; ++k) {
        int64_t a = getel(A, (size_t) r * K + k, pbits(ap), psigned(ap));
        int64_t b = getel(B, ((size_t) (k / O) * NW + n) * O + k % O, pbits(bp), psigned(bp));
        s += a * b;
    }
    return s;
}

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    void fill(uint8_t * p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) (next() >> 24); }
};

// ---- device report ------------------------------------------------------------------------------
static const char * mtname(int t) {
    static const char * n[] = { "bf16", "fp16", "tf32", "fp32", "fp64", "sint8", "sint16", "sint32", "sint64",
                                "uint8", "uint16", "uint32", "uint64" };
    return (t >= 0 && t < 13) ? n[t] : "?";
}

static void report_device(const device & d) {
    printf("  name            : %s\n", d.get_info<sycl::info::device::name>().c_str());
    printf("  vendor          : %s\n", d.get_info<sycl::info::device::vendor>().c_str());
    printf("  driver_version  : %s\n", d.get_info<sycl::info::device::driver_version>().c_str());
    printf("  version         : %s\n", d.get_info<sycl::info::device::version>().c_str());
    printf("  backend         : %s\n", d.get_backend() == backend::opencl ? "opencl" :
                                        d.get_backend() == backend::ext_oneapi_level_zero ? "level_zero" : "other");
#define ASP(a) printf("  aspect %-28s: %d\n", #a, (int) d.has(aspect::a))
    ASP(gpu); ASP(fp16); ASP(fp64); ASP(ext_intel_esimd); ASP(ext_intel_matrix); ASP(ext_intel_device_id);
    ASP(ext_intel_gpu_eu_count); ASP(ext_intel_gpu_hw_threads_per_eu); ASP(ext_intel_free_memory);
    ASP(ext_intel_max_mem_bandwidth);
#undef ASP
    if (d.has(aspect::ext_intel_device_id))
        printf("  device_id       : 0x%x\n", d.get_info<ext::intel::info::device::device_id>());
    if (d.has(aspect::ext_intel_gpu_eu_count))
        printf("  gpu_eu_count    : %u\n", d.get_info<ext::intel::info::device::gpu_eu_count>());
    if (d.has(aspect::ext_intel_gpu_eu_simd_width))
        printf("  gpu_eu_simd_width: %u\n", d.get_info<ext::intel::info::device::gpu_eu_simd_width>());
    if (d.has(aspect::ext_intel_gpu_slices))
        printf("  gpu_slices      : %u\n", d.get_info<ext::intel::info::device::gpu_slices>());
    if (d.has(aspect::ext_intel_gpu_subslices_per_slice))
        printf("  subslices/slice : %u\n", d.get_info<ext::intel::info::device::gpu_subslices_per_slice>());
    if (d.has(aspect::ext_intel_gpu_eu_count_per_subslice))
        printf("  eu/subslice     : %u\n", d.get_info<ext::intel::info::device::gpu_eu_count_per_subslice>());
    if (d.has(aspect::ext_intel_gpu_hw_threads_per_eu))
        printf("  hw_threads/eu   : %u\n", d.get_info<ext::intel::info::device::gpu_hw_threads_per_eu>());
    if (d.has(aspect::ext_intel_max_mem_bandwidth))
        printf("  max_mem_bandwidth: %llu\n",
               (unsigned long long) d.get_info<ext::intel::info::device::max_mem_bandwidth>());
    if (d.has(aspect::ext_intel_free_memory))
        printf("  free_memory     : %llu MiB of %llu MiB\n",
               (unsigned long long) d.get_info<ext::intel::info::device::free_memory>() >> 20,
               (unsigned long long) d.get_info<sycl::info::device::global_mem_size>() >> 20);
    try {
        auto arch = d.get_info<ext::oneapi::experimental::info::device::architecture>();
        printf("  architecture    : 0x%016llx (intel_gpu_bmg_g21 = 0x0000000500400400)\n", (unsigned long long) arch);
    } catch (const std::exception & e) { printf("  architecture    : query failed: %s\n", e.what()); }
    try {
        auto combos = d.get_info<ext::oneapi::experimental::info::device::matrix_combinations>();
        printf("  joint_matrix combinations: %zu\n", combos.size());
        for (auto & c : combos)
            printf("    max M/N/K %zu/%zu/%zu  M/N/K %zu/%zu/%zu  A=%s B=%s C=%s D=%s\n", c.max_msize, c.max_nsize,
                   c.max_ksize, c.msize, c.nsize, c.ksize, mtname((int) c.atype), mtname((int) c.btype),
                   mtname((int) c.ctype), mtname((int) c.dtype));
    } catch (const std::exception & e) { printf("  matrix_combinations: query failed: %s\n", e.what()); }
    {
        auto sg = d.get_info<sycl::info::device::sub_group_sizes>();
        printf("  sub_group_sizes :");
        for (auto s : sg) printf(" %zu", s);
        printf("\n");
    }
    if (d.get_backend() == backend::opencl) {
        std::string all;
        for (auto & e : d.get_info<sycl::info::device::extensions>()) all += e + " ";
        printf("  OpenCL extensions (all): %s\n", all.c_str());
    }
#ifdef HAVE_ZE
    if (d.get_backend() == backend::ext_oneapi_level_zero) {
        ze_device_handle_t zd = get_native<backend::ext_oneapi_level_zero>(d);
        ze_device_module_properties_t mp{};
        mp.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
        if (zeDeviceGetModuleProperties(zd, &mp) == ZE_RESULT_SUCCESS)
            printf("  L0 module flags : 0x%x (FP16=%d FP64=%d INT64_ATOMICS=%d DP4A=%d) spirv=0x%x\n", mp.flags,
                   !!(mp.flags & ZE_DEVICE_MODULE_FLAG_FP16), !!(mp.flags & ZE_DEVICE_MODULE_FLAG_FP64),
                   !!(mp.flags & ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS), !!(mp.flags & ZE_DEVICE_MODULE_FLAG_DP4A),
                   mp.spirvVersionSupported);
        ze_device_properties_t dp{};
        dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        ze_device_ip_version_ext_t ip{};
        ip.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
        dp.pNext = &ip;
        if (zeDeviceGetProperties(zd, &dp) == ZE_RESULT_SUCCESS)
            printf("  L0 device props : deviceId=0x%x coreClockRate=%u slices=%u subslices/slice=%u EUs/subslice=%u "
                   "threads/EU=%u physicalEUSimdWidth=%u ipVersion=0x%08x\n",
                   dp.deviceId, dp.coreClockRate, dp.numSlices, dp.numSubslicesPerSlice, dp.numEUsPerSubslice,
                   dp.numThreadsPerEU, dp.physicalEUSimdWidth, ip.ipVersion);
        ze_driver_handle_t zdrv = get_native<backend::ext_oneapi_level_zero>(d.get_platform());
        uint32_t n = 0;
        zeDriverGetExtensionProperties(zdrv, &n, nullptr);
        std::vector<ze_driver_extension_properties_t> ex(n);
        zeDriverGetExtensionProperties(zdrv, &n, ex.data());
        printf("  L0 driver extensions (%u):", n);
        for (auto & e : ex) printf(" %s", e.name);
        printf("\n");
    }
#endif
}

static bool is_target(const device & d) {
    return d.is_gpu() && d.get_info<sycl::info::device::vendor_id>() == 0x8086;
}

// ---- correctness --------------------------------------------------------------------------------
#ifdef MODE_CHECK
static FILE * g_dump = nullptr;
static int    g_fail = 0;

template <PT BP, PT AP, typename RT> static void check_combo(queue & q, int nt, uint64_t seed) {
    constexpr int BB = bbytes(BP, AP), AB = abytes(BP, AP), NR = RC * NW;
    uint8_t * hb = (uint8_t *) malloc_shared((size_t) nt * BB, q);
    uint8_t * ha = (uint8_t *) malloc_shared((size_t) nt * AB, q);
    RT *      hc = (RT *) malloc_shared((size_t) nt * NR * sizeof(RT), q);
    RT *      hr = (RT *) malloc_shared((size_t) nt * NR * sizeof(RT), q);
    RT *      h0 = (RT *) malloc_shared((size_t) nt * NR * sizeof(RT), q);
    rng g(seed);
    g.fill(hb, (size_t) nt * BB);
    g.fill(ha, (size_t) nt * AB);
    const bool rsigned = std::is_signed_v<RT>;
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < NR; ++i) {
            uint32_t v = (uint32_t) g.next();
            if (t % 2 == 0) v = (uint32_t) ((int32_t) v >> 2);  // half the trials: no overflow possible
            if (!rsigned && t % 2 == 0) v &= 0x3fffffffu;
            hc[t * NR + i] = (RT) v;
        }
    // directed trials. 0: all bits set. 1: sign-bit-only pattern in both, accumulator near the top.
    // 2: A sign-bit-only, B largest positive, accumulator near the bottom. 3: zero accumulator, A = ones.
    const uint8_t minpat = pbits(AP) == 8 ? 0x80 : pbits(AP) == 4 ? 0x88 : 0xAA;
    const uint8_t minpb  = pbits(BP) == 8 ? 0x80 : pbits(BP) == 4 ? 0x88 : 0xAA;
    const uint8_t maxpb  = pbits(BP) == 8 ? 0x7F : pbits(BP) == 4 ? 0x77 : 0x55;
    const uint8_t onea   = pbits(AP) == 8 ? 0x01 : pbits(AP) == 4 ? 0x11 : 0x55;
    memset(hb, 0xFF, BB); memset(ha, 0xFF, AB);
    memset(hb + BB, minpb, BB); memset(ha + AB, minpat, AB);
    memset(hb + 2 * BB, maxpb, BB); memset(ha + 2 * AB, minpat, AB);
    memset(ha + 3 * AB, onea, AB);
    for (int i = 0; i < NR; ++i) {
        hc[0 * NR + i] = (RT) (rsigned ? 0x7fffffff - 3 : 0xffffffffu - 3);
        hc[1 * NR + i] = (RT) (rsigned ? 0x7fffffff - 3 : 0xffffffffu - 3);
        hc[2 * NR + i] = (RT) (rsigned ? (int32_t) 0x80000000 + 3 : 3);
        hc[3 * NR + i] = 0;
    }
    memset(hr, 0x5A, (size_t) nt * NR * sizeof(RT));
    memset(h0, 0x5A, (size_t) nt * NR * sizeof(RT));

    q.parallel_for(range<1>(nt), [=](id<1> idx) SYCL_ESIMD_KERNEL {
        size_t            i = idx[0];
        simd<uint8_t, BB> B;
        B.copy_from(hb + i * BB);
        simd<uint8_t, AB> A;
        A.copy_from(ha + i * AB);
        simd<RT, NR> C;
        C.copy_from(hc + i * NR);
        simd<RT, NR> R = xmx::dpas<SD, RC, RT, RT, uint8_t, uint8_t, BP, AP>(C, B, A);
        R.copy_to(hr + i * NR);
        simd<RT, NR> R0 = xmx::dpas<SD, RC, RT, uint8_t, uint8_t, BP, AP>(B, A);
        R0.copy_to(h0 + i * NR);
    }).wait();

    long n = 0, ok_wrap = 0, ok_sat = 0, ok_nosrc0 = 0, ovf = 0, ovf_wrap = 0, ovf_sat = 0;
    int  first_bad = -1;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < RC; ++r)
            for (int c = 0; c < NW; ++c) {
                int     i   = t * NR + r * NW + c;
                int64_t dot = ref_dot(hb + (size_t) t * BB, ha + (size_t) t * AB, BP, AP, r, c);
                int64_t ex  = (int64_t) hc[i] + dot;
                int64_t lo = rsigned ? INT32_MIN : 0, hi = rsigned ? INT32_MAX : UINT32_MAX;
                RT      wrap = (RT) (uint32_t) (uint64_t) ex;
                RT      sat  = (RT) (ex < lo ? lo : ex > hi ? hi : ex);
                bool    o    = ex < lo || ex > hi;
                ++n;
                ok_wrap += hr[i] == wrap;
                ok_sat += hr[i] == sat;
                ok_nosrc0 += h0[i] == (RT) (uint32_t) (uint64_t) dot;
                if (o) { ++ovf; ovf_wrap += hr[i] == wrap; ovf_sat += hr[i] == sat; }
                if (hr[i] != wrap && hr[i] != sat && first_bad < 0) first_bad = i;
            }
    const bool pass = (ok_wrap == n || ok_sat == n) && ok_nosrc0 == n;
    if (!pass) ++g_fail;
    printf("B=%-2s A=%-2s res=%-3s K=%-3d Bbytes=%-3d Abytes=%-3d : %s  acc-form wrap %ld/%ld sat %ld/%ld | "
           "overflowing outputs %ld: wrap %ld sat %ld | no-acc form %ld/%ld\n",
           pname(BP), pname(AP), rsigned ? "d" : "ud", kdim(BP, AP), BB, AB, pass ? "PASS" : "FAIL", ok_wrap, n,
           ok_sat, n, ovf, ovf_wrap, ovf_sat, ok_nosrc0, n);
    if (first_bad >= 0) {
        int t = first_bad / NR, e = first_bad % NR;
        printf("   first mismatch trial %d row %d col %d: got %lld, C=%lld, ref dot=%lld\n", t, e / NW, e % NW,
               (long long) hr[first_bad], (long long) hc[first_bad],
               (long long) ref_dot(hb + (size_t) t * BB, ha + (size_t) t * AB, BP, AP, e / NW, e % NW));
    }
    if (g_dump) {
        int hdr[8] = { (int) BP, (int) AP, rsigned, nt, BB, AB, NR, (int) sizeof(RT) };
        fwrite(hdr, sizeof(hdr), 1, g_dump);
        fwrite(hb, 1, (size_t) nt * BB, g_dump);
        fwrite(ha, 1, (size_t) nt * AB, g_dump);
        fwrite(hc, sizeof(RT), (size_t) nt * NR, g_dump);
        fwrite(hr, sizeof(RT), (size_t) nt * NR, g_dump);
        fwrite(h0, sizeof(RT), (size_t) nt * NR, g_dump);
    }
    free(hb, q); free(ha, q); free(hc, q); free(hr, q); free(h0, q);
}

// one-hot layout demonstration: A row r has a single 1 at k = kr; B holds random values
template <PT BP, PT AP> static void layout_demo(queue & q) {
    constexpr int BB = bbytes(BP, AP), AB = abytes(BP, AP), NR = RC * NW, K = kdim(BP, AP);
    uint8_t * hb = (uint8_t *) malloc_shared(BB, q);
    uint8_t * ha = (uint8_t *) malloc_shared(AB, q);
    int *     hr = (int *) malloc_shared(NR * sizeof(int), q);
    rng       g(77);
    g.fill(hb, BB);
    memset(ha, 0, AB);
    int kr[RC];
    for (int r = 0; r < RC; ++r) {
        kr[r]      = (int) (g.next() % K);
        size_t bit = ((size_t) r * K + kr[r]) * pbits(AP);
        ha[bit / 8] |= (uint8_t) (1u << (bit % 8));
    }
    q.parallel_for(range<1>(1), [=](id<1>) SYCL_ESIMD_KERNEL {
        simd<uint8_t, BB> B;
        B.copy_from(hb);
        simd<uint8_t, AB> A;
        A.copy_from(ha);
        simd<int, NR> R = xmx::dpas<SD, RC, int, uint8_t, uint8_t, BP, AP>(B, A);
        R.copy_to(hr);
    }).wait();
    int ok = 0;
    for (int r = 0; r < RC; ++r)
        for (int c = 0; c < NW; ++c) {
            const int O = 32 / pbits(BP);
            ok += hr[r * NW + c] == getel(hb, ((size_t) (kr[r] / O) * NW + c) * O + kr[r] % O, pbits(BP), psigned(BP));
        }
    printf("layout one-hot B=%s A=%s: A(r,k) at bit (r*K+k)*%d selects B element ((k/%d)*16+n)*%d+k%%%d : %d/%d\n",
           pname(BP), pname(AP), pbits(AP), 32 / pbits(BP), 32 / pbits(BP), 32 / pbits(BP), ok, NR);
    if (ok != NR) ++g_fail;
    free(hb, q); free(ha, q); free(hr, q);
}

template <PT BP> static void check_row(queue & q, int nt, uint64_t & seed) {
    check_combo<BP, PT::s8, int>(q, nt, seed++);
    check_combo<BP, PT::u8, int>(q, nt, seed++);
    check_combo<BP, PT::s4, int>(q, nt, seed++);
    check_combo<BP, PT::u4, int>(q, nt, seed++);
    check_combo<BP, PT::s2, int>(q, nt, seed++);
    check_combo<BP, PT::u2, int>(q, nt, seed++);
}
#endif

// ---- benchmark ----------------------------------------------------------------------------------
#ifdef MODE_BENCH
#ifndef NCH
#define NCH 1
#endif
struct bench_res { double macs_per_s; double secs; int reps; bool ok; };

// register-only: operands loaded once, the dpas runs ITERS times per accumulator. Instruction limit.
template <PT BP, PT AP> static bench_res bench_reg(queue & q, int wi, int iters, int reps) {
    constexpr int BB = bbytes(BP, AP), AB = abytes(BP, AP), NR = RC * NW;
    uint8_t * hb = (uint8_t *) malloc_shared(NCH * BB, q);
    uint8_t * ha = (uint8_t *) malloc_shared(AB, q);
    int *     hr = (int *) malloc_shared(4 * NR * sizeof(int), q);
    rng       g(1234 + (int) BP * 16 + (int) AP);
    g.fill(hb, NCH * BB);
    g.fill(ha, AB);
    auto launch = [&](int it) {
        return q.parallel_for(range<1>(wi), [=](id<1> idx) SYCL_ESIMD_KERNEL {
            simd<uint8_t, AB> A;
            A.copy_from(ha);
            simd<uint8_t, BB> B[NCH];
            simd<int, NR>     acc[NCH];
            for (int c = 0; c < NCH; ++c) {
                B[c].copy_from(hb + c * BB);
                acc[c] = 0;
            }
            for (int i = 0; i < it; ++i)
                for (int c = 0; c < NCH; ++c)
                    acc[c] = xmx::dpas<SD, RC, int, int, uint8_t, uint8_t, BP, AP>(acc[c], B[c], A);
            simd<int, NR> s = acc[0];
            for (int c = 1; c < NCH; ++c) s += acc[c];
            if (idx[0] < 4) s.copy_to(hr + idx[0] * NR);
        });
    };
    launch(8).wait();  // JIT + warm-up
    double t0 = now_s();
    for (int r = 0; r < reps; ++r) launch(iters);
    q.wait();
    double t1 = now_s();
    bool   ok = true;  // int32 wrap-around sum
    for (int w = 0; w < 4 && ok; ++w)
        for (int r = 0; r < RC && ok; ++r)
            for (int n = 0; n < NW; ++n) {
                uint32_t s = 0;
                for (int c = 0; c < NCH; ++c) s += (uint32_t) ((uint64_t) ref_dot(hb + c * BB, ha, BP, AP, r, n) * (uint64_t) iters);
                if ((uint32_t) hr[w * NR + r * NW + n] != s) { ok = false; break; }
            }
    double macs = (double) wi * iters * reps * NCH * RC * NW * kdim(BP, AP);
    free(hb, q); free(ha, q); free(hr, q);
    return { macs / (t1 - t0), t1 - t0, reps, ok };
}

static bench_res bench_reg_f16(queue & q, int wi, int iters, int reps) {
    constexpr int K = 16, BN = K * NW, AN = RC * K, NR = RC * NW;
    half *  hb = (half *) malloc_shared(NCH * BN * sizeof(half), q);
    half *  ha = (half *) malloc_shared(AN * sizeof(half), q);
    float * hr = (float *) malloc_shared(4 * NR * sizeof(float), q);
    rng     g(99);
    for (int i = 0; i < NCH * BN; ++i) hb[i] = (half) (float) ((int) (g.next() % 5) - 2);
    for (int i = 0; i < AN; ++i) ha[i] = (half) (float) ((int) (g.next() % 3) - 1);
    auto launch = [&](int it) {
        return q.parallel_for(range<1>(wi), [=](id<1> idx) SYCL_ESIMD_KERNEL {
            simd<half, AN> A;
            A.copy_from(ha);
            simd<half, BN>  B[NCH];
            simd<float, NR> acc[NCH];
            for (int c = 0; c < NCH; ++c) {
                B[c].copy_from(hb + c * BN);
                acc[c] = 0.0f;
            }
            for (int i = 0; i < it; ++i)
                for (int c = 0; c < NCH; ++c) acc[c] = xmx::dpas<SD, RC, float, float, half, half>(acc[c], B[c], A);
            simd<float, NR> s = acc[0];
            for (int c = 1; c < NCH; ++c) s += acc[c];
            if (idx[0] < 4) s.copy_to(hr + idx[0] * NR);
        });
    };
    launch(8).wait();
    double t0 = now_s();
    for (int r = 0; r < reps; ++r) launch(iters);
    q.wait();
    double t1 = now_s();
    bool   ok = true;
    for (int r = 0; r < RC && ok; ++r)
        for (int n = 0; n < NW; ++n) {
            double s = 0;
            for (int c = 0; c < NCH; ++c) {
                double d = 0;
                for (int k = 0; k < K; ++k) d += (double) (float) ha[r * K + k] * (double) (float) hb[c * BN + ((k / 2) * NW + n) * 2 + k % 2];
                s += d * iters;
            }
            if ((double) hr[r * NW + n] != s) { ok = false; break; }  // small integers: exact in f32 below 2^24
        }
    double macs = (double) wi * iters * reps * NCH * RC * NW * K;
    free(hb, q); free(ha, q); free(hr, q);
    return { macs / (t1 - t0), t1 - t0, reps, ok };
}

// GEMM from device memory: C[M x N] = A[M x KT] * B[KT x N], M = 8*TI, N = 16*NCH*TJ.
// A and B are stored pre-tiled: A tile (ti, d) is the dpas A operand for rows ti*8.., k block d;
// B tile (tb, d) the VNNI operand for 16 columns.
static constexpr int GM = 2048, GN = 2048, GKT = 4096;

template <PT BP, PT AP> static bench_res bench_gemm(queue & q, double target_s) {
    constexpr int BB = bbytes(BP, AP), AB = abytes(BP, AP), NR = RC * NW, K = kdim(BP, AP);
    constexpr int TI = GM / RC, TJ = GN / (NW * NCH), KB = GKT / K, NB = GN / NW;
    const size_t  asz = (size_t) TI * KB * AB, bsz = (size_t) NB * KB * BB, csz = (size_t) GM * GN * sizeof(int);
    std::vector<uint8_t> ha(asz), hb(bsz);
    rng                  g(4242 + (int) BP * 16 + (int) AP);
    g.fill(ha.data(), asz);
    g.fill(hb.data(), bsz);
    uint8_t * da = (uint8_t *) aligned_alloc_device(64, asz, q);
    uint8_t * db = (uint8_t *) aligned_alloc_device(64, bsz, q);
    int *     dc = (int *) aligned_alloc_device(64, csz, q);
    q.memcpy(da, ha.data(), asz);
    q.memcpy(db, hb.data(), bsz);
    q.wait();
    auto launch = [&]() {
        return q.parallel_for(range<2>(TI, TJ), [=](id<2> idx) SYCL_ESIMD_KERNEL {
            const size_t    ti = idx[0], tj = idx[1];
            const uint8_t * a  = da + ti * KB * AB;
            simd<int, NR>   acc[NCH];
            for (int c = 0; c < NCH; ++c) acc[c] = 0;
            for (int d = 0; d < KB; ++d) {
                simd<uint8_t, AB> A;
                A.copy_from(a + (size_t) d * AB);
                for (int c = 0; c < NCH; ++c) {
                    simd<uint8_t, BB> B;
                    B.copy_from(db + ((tj * NCH + c) * KB + d) * BB);
                    acc[c] = xmx::dpas<SD, RC, int, int, uint8_t, uint8_t, BP, AP>(acc[c], B, A);
                }
            }
            for (int c = 0; c < NCH; ++c) acc[c].copy_to(dc + ((ti * TJ + tj) * NCH + c) * NR);
        });
    };
    launch().wait();
    double t0 = now_s();
    launch().wait();
    double t1   = now_s();
    int    reps = (int) (target_s / (t1 - t0) + 0.5);
    reps        = reps < 1 ? 1 : reps > 400 ? 400 : reps;
    t0          = now_s();
    for (int r = 0; r < reps; ++r) launch();
    q.wait();
    t1 = now_s();
    // verify 6 tiles
    std::vector<int> hc(NR);
    bool             ok = true;
    for (int s = 0; s < 6 && ok; ++s) {
        size_t ti = s == 0 ? 0 : s == 1 ? TI - 1 : g.next() % TI, tb = s == 0 ? 0 : s == 1 ? NB - 1 : g.next() % NB;
        q.memcpy(hc.data(), dc + (ti * NB + tb) * NR, NR * sizeof(int)).wait();
        for (int r = 0; r < RC && ok; ++r)
            for (int n = 0; n < NW; ++n) {
                int64_t sum = 0;
                for (int d = 0; d < KB; ++d)
                    sum += ref_dot(hb.data() + (tb * KB + d) * BB, ha.data() + (ti * KB + d) * AB, BP, AP, r, n);
                if (hc[r * NW + n] != (int) (uint32_t) (uint64_t) sum) { ok = false; break; }
            }
    }
    free(da, q); free(db, q); free(dc, q);
    return { (double) GM * GN * GKT * reps / (t1 - t0), t1 - t0, reps, ok };
}

static bench_res bench_gemm_f16(queue & q, double target_s) {
    constexpr int K = 16, BN = K * NW, AN = RC * K, NR = RC * NW;
    constexpr int TI = GM / RC, TJ = GN / (NW * NCH), KB = GKT / K, NB = GN / NW;
    const size_t  an = (size_t) TI * KB * AN, bn = (size_t) NB * KB * BN, csz = (size_t) GM * GN * sizeof(float);
    std::vector<half> ha(an), hb(bn);
    rng               g(555);
    for (auto & v : ha) v = (half) (float) ((int) (g.next() % 3) - 1);
    for (auto & v : hb) v = (half) (float) ((int) (g.next() % 5) - 2);
    half *  da = (half *) aligned_alloc_device(64, an * sizeof(half), q);
    half *  db = (half *) aligned_alloc_device(64, bn * sizeof(half), q);
    float * dc = (float *) aligned_alloc_device(64, csz, q);
    q.memcpy(da, ha.data(), an * sizeof(half));
    q.memcpy(db, hb.data(), bn * sizeof(half));
    q.wait();
    auto launch = [&]() {
        return q.parallel_for(range<2>(TI, TJ), [=](id<2> idx) SYCL_ESIMD_KERNEL {
            const size_t    ti = idx[0], tj = idx[1];
            const half *    a  = da + ti * KB * AN;
            simd<float, NR> acc[NCH];
            for (int c = 0; c < NCH; ++c) acc[c] = 0.0f;
            for (int d = 0; d < KB; ++d) {
                simd<half, AN> A;
                A.copy_from(a + (size_t) d * AN);
                for (int c = 0; c < NCH; ++c) {
                    simd<half, BN> B;
                    B.copy_from(db + ((tj * NCH + c) * KB + d) * BN);
                    acc[c] = xmx::dpas<SD, RC, float, float, half, half>(acc[c], B, A);
                }
            }
            for (int c = 0; c < NCH; ++c) acc[c].copy_to(dc + ((ti * TJ + tj) * NCH + c) * NR);
        });
    };
    launch().wait();
    double t0 = now_s();
    launch().wait();
    double t1   = now_s();
    int    reps = (int) (target_s / (t1 - t0) + 0.5);
    reps        = reps < 1 ? 1 : reps > 400 ? 400 : reps;
    t0          = now_s();
    for (int r = 0; r < reps; ++r) launch();
    q.wait();
    t1 = now_s();
    std::vector<float> hc(NR);
    bool               ok = true;
    for (int s = 0; s < 4 && ok; ++s) {
        size_t ti = s == 0 ? 0 : g.next() % TI, tb = s == 0 ? 0 : g.next() % NB;
        q.memcpy(hc.data(), dc + (ti * NB + tb) * NR, NR * sizeof(float)).wait();
        for (int r = 0; r < RC && ok; ++r)
            for (int n = 0; n < NW; ++n) {
                double sum = 0;
                for (int d = 0; d < KB; ++d)
                    for (int k = 0; k < K; ++k)
                        sum += (double) (float) ha[(ti * KB + d) * AN + r * K + k] *
                               (double) (float) hb[(tb * KB + d) * BN + ((k / 2) * NW + n) * 2 + k % 2];
                if ((double) hc[r * NW + n] != sum) { ok = false; break; }
            }
    }
    free(da, q); free(db, q); free(dc, q);
    return { (double) GM * GN * GKT * reps / (t1 - t0), t1 - t0, reps, ok };
}

static void show(const char * kind, const char * what, double t0, bench_res r) {
    printf("%-5s %-14s start %.3f dur %.3f s reps %-4d  %8.2f G MAC/s  = %7.2f TOPS(2 ops/MAC)  verify %s\n", kind,
           what, t0, r.secs, r.reps, r.macs_per_s / 1e9, 2 * r.macs_per_s / 1e12, r.ok ? "ok" : "MISMATCH");
    fflush(stdout);
}
#endif

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string mode = argc > 1 ? argv[1] : "";
    printf("probe start %.3f\n", now_s());
    device target;
    bool   found = false;
    for (auto & p : platform::get_platforms())
        for (auto & d : p.get_devices()) {
            if (!is_target(d)) continue;
            printf("device on platform '%s':\n", p.get_info<sycl::info::platform::name>().c_str());
            if (mode != "reg" && mode != "gemm") report_device(d);
            if (d.get_backend() == backend::ext_oneapi_level_zero && !found) { target = d; found = true; }
        }
    if (!found) { printf("no Intel Level Zero GPU found\n"); return 2; }
    if (mode == "info") return 0;
    queue q(target);
#ifdef MODE_CHECK
    g_dump = fopen(argc > 2 ? argv[2] : "check_dump.bin", "wb");
    const int nt = 64;
    uint64_t  seed = 1;
    double    t0 = now_s();
    layout_demo<PT::s8, PT::s8>(q);
    layout_demo<PT::s4, PT::s4>(q);
    layout_demo<PT::s2, PT::s2>(q);
    layout_demo<PT::s8, PT::s4>(q);
    layout_demo<PT::s4, PT::s8>(q);
    check_row<PT::s8>(q, nt, seed);
    check_row<PT::u8>(q, nt, seed);
    check_row<PT::s4>(q, nt, seed);
    check_row<PT::u4>(q, nt, seed);
    check_row<PT::s2>(q, nt, seed);
    check_row<PT::u2>(q, nt, seed);
    check_combo<PT::u8, PT::u8, unsigned>(q, nt, seed++);
    check_combo<PT::u4, PT::u4, unsigned>(q, nt, seed++);
    check_combo<PT::u2, PT::u2, unsigned>(q, nt, seed++);
    check_combo<PT::s4, PT::s4, unsigned>(q, nt, seed++);
    if (g_dump) fclose(g_dump);
    printf("check done in %.2f s, failing combos: %d\n", now_s() - t0, g_fail);
    return g_fail ? 1 : 0;
#endif
#ifdef MODE_BENCH
    printf("bench NCH=%d (independent accumulators per hardware thread)\n", NCH);
    int rounds = argc > 2 ? atoi(argv[2]) : 2;
    if (mode == "reg") {
        int wi = argc > 3 ? atoi(argv[3]) : 8192, iters = argc > 4 ? atoi(argv[4]) : 2000;
        for (int r = 0; r < rounds; ++r) {
            double t;
            auto   c8   = bench_reg<PT::s8, PT::s8>(q, wi, iters, 1);
            int    reps = (int) (0.6 / c8.secs + 0.5);
            reps        = reps < 1 ? 1 : reps > 200 ? 200 : reps;
            t = now_s(); show("reg", "B=s8 A=s8", t, bench_reg<PT::s8, PT::s8>(q, wi, iters, reps));
            t = now_s(); show("reg", "B=s4 A=s4", t, bench_reg<PT::s4, PT::s4>(q, wi, iters, reps));
            t = now_s(); show("reg", "B=s2 A=s2", t, bench_reg<PT::s2, PT::s2>(q, wi, iters, reps));
            t = now_s(); show("reg", "B=s4 A=s8", t, bench_reg<PT::s4, PT::s8>(q, wi, iters, reps));
            t = now_s(); show("reg", "B=u4 A=s4", t, bench_reg<PT::u4, PT::s4>(q, wi, iters, reps));
            t = now_s(); show("reg", "f16", t, bench_reg_f16(q, wi, iters, reps));
        }
    } else if (mode == "gemm") {
        double tgt = argc > 3 ? atof(argv[3]) : 0.6;
        printf("gemm M=%d N=%d K=%d (same logical product at every precision)\n", GM, GN, GKT);
        for (int r = 0; r < rounds; ++r) {
            double t;
            t = now_s(); show("gemm", "B=s8 A=s8", t, bench_gemm<PT::s8, PT::s8>(q, tgt));
            t = now_s(); show("gemm", "B=s4 A=s4", t, bench_gemm<PT::s4, PT::s4>(q, tgt));
            t = now_s(); show("gemm", "B=s2 A=s2", t, bench_gemm<PT::s2, PT::s2>(q, tgt));
            t = now_s(); show("gemm", "B=s4 A=s8", t, bench_gemm<PT::s4, PT::s8>(q, tgt));
            t = now_s(); show("gemm", "f16", t, bench_gemm_f16(q, tgt));
        }
    }
    printf("probe end %.3f\n", now_s());
#endif
    return 0;
}
