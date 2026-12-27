// What this Mac's GPU offers for exact int8 x int8 -> int32 matrix products, each way checked against
// the CPU (every sum compared) and timed. out[t][o] = sum_k a[t][k] * w[o][k], K = 2048.
//
//   int      plain integer arithmetic on int8 vectors widened to int16, 4 x 4 outputs a thread
//   float    the same in float32: a product of two int8 codes is at most 2^14, so 1,024 of them sum
//            exactly in float32's 24-bit significand; the partial sum goes to int32 every 1,024 terms
//   simdmat  simdgroup_float8x8 multiply-accumulate, with the same rule, operands through threadgroup memory
//   mpp      Metal 4 tensor_ops::matmul2d, int8 x int8 -> int32, where the system's compiler has it
//   mps      MPSMatrixMultiplication with int8 inputs, where it accepts them
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <arm_neon.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static const char* SRC = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct P { uint T, O, K; };

// 4 x 4 outputs a thread, 16 codes a step
kernel void gemm_int(device const packed_char4* a [[buffer(0)]], device const packed_char4* w [[buffer(1)]], device int* c [[buffer(2)]],
                     constant P& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint KW = p.K / 4, t0 = g.y * 4, o0 = g.x * 4;
    int4 acc[4] = {0, 0, 0, 0};
    for (uint k = 0; k < KW; k++) {
        short4 av[4], wv[4];
        for (uint i = 0; i < 4; i++) { av[i] = short4(char4(a[(t0 + i) * KW + k])); wv[i] = short4(char4(w[(o0 + i) * KW + k])); }
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++) {
                const int4 m = int4(av[i]) * int4(wv[j]);
                acc[i][j] += m.x + m.y + m.z + m.w;
            }
    }
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) c[(t0 + i) * p.O + o0 + j] = acc[i][j];
}
// the products kept in 16 bits as long as they fit: (-128 * -128) * 1 is 2^14, so one pair sum may reach 2^15 and overflow;
// the high and low parts are therefore widened product by product
kernel void gemm_short(device const packed_char4* a [[buffer(0)]], device const packed_char4* w [[buffer(1)]], device int* c [[buffer(2)]],
                       constant P& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint KW = p.K / 4, t0 = g.y * 4, o0 = g.x * 4;
    int acc[16] = {0};
    for (uint k = 0; k < KW; k++) {
        short4 av[4], wv[4];
        for (uint i = 0; i < 4; i++) { av[i] = short4(char4(a[(t0 + i) * KW + k])); wv[i] = short4(char4(w[(o0 + i) * KW + k])); }
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++) {
                const short4 m = av[i] * wv[j];
                acc[i * 4 + j] += int(m.x) + int(m.y) + int(m.z) + int(m.w);
            }
    }
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) c[(t0 + i) * p.O + o0 + j] = acc[i * 4 + j];
}
kernel void gemm_float(device const packed_char4* a [[buffer(0)]], device const packed_char4* w [[buffer(1)]], device int* c [[buffer(2)]],
                       constant P& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint KW = p.K / 4, t0 = g.y * 4, o0 = g.x * 4;
    int4 total[4] = {0, 0, 0, 0};
    for (uint k0 = 0; k0 < KW; k0 += 256) {
        float4 acc[4] = {0, 0, 0, 0};
        for (uint k = k0; k < min(KW, k0 + 256); k++) {
            float4 av[4], wv[4];
            for (uint i = 0; i < 4; i++) { av[i] = float4(char4(a[(t0 + i) * KW + k])); wv[i] = float4(char4(w[(o0 + i) * KW + k])); }
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) {
                    float s = acc[i][j];
                    s = fma(av[i].x, wv[j].x, s); s = fma(av[i].y, wv[j].y, s); s = fma(av[i].z, wv[j].z, s); s = fma(av[i].w, wv[j].w, s);
                    acc[i][j] = s;
                }
        }
        for (uint i = 0; i < 4; i++) total[i] += int4(acc[i]);
    }
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) c[(t0 + i) * p.O + o0 + j] = total[i][j];
}

// One simdgroup owns RT x RO tiles of 8 x 8 outputs; a threadgroup is SG simdgroups side by side along o,
// which share the activation block. Both operands are widened into threadgroup memory KB columns at a time.
template <typename E, uint KB, int RT, int RO, int NS>
void simdmat(device const char* a, device const char* w, device int* c, constant P& p, threadgroup E* ta, threadgroup E* tw,
             uint2 tg, uint sg, uint sl, uint l) {
    const uint t0 = tg.y * RT * 8, o0 = tg.x * RO * 8 * NS;
    simdgroup_float8x8 acc[RT][RO];
    int4 total[RT * RO / 2 + 1]; // 64 * RT * RO outputs over 32 lanes: 2 * RT * RO a lane
    thread int* tot = (thread int*) total;
    for (int i = 0; i < 2 * RT * RO; i++) tot[i] = 0;
    for (int i = 0; i < RT; i++) for (int j = 0; j < RO; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup E* mw = tw + sg * RO * 8 * KB;
    const uint NT = NS * 32;
    for (uint k = 0; k < p.K; k += KB) {
        // activations [RT * 8][KB] shared, weights [RO * 8][KB] a simdgroup
        for (uint e = l; e < RT * 8 * KB / 4; e += NT) {
            const uint r = e / (KB / 4), q = e % (KB / 4);
            *(threadgroup vec<E, 4>*) (ta + e * 4) = vec<E, 4>(*(device const char4*) (a + (t0 + r) * p.K + k + q * 4));
        }
        for (uint e = sl; e < RO * 8 * KB / 4; e += 32) {
            const uint r = e / (KB / 4), q = e % (KB / 4);
            *(threadgroup vec<E, 4>*) (mw + e * 4) = vec<E, 4>(*(device const char4*) (w + (o0 + sg * RO * 8 + r) * p.K + k + q * 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < KB; q += 8) {
            simdgroup_matrix<E, 8, 8> A[RT], W[RO];
            for (int i = 0; i < RT; i++) simdgroup_load(A[i], ta + i * 8 * KB + q, KB);
            for (int j = 0; j < RO; j++) simdgroup_load(W[j], mw + j * 8 * KB + q, KB, ulong2(0, 0), true);
            for (int i = 0; i < RT; i++) for (int j = 0; j < RO; j++) simdgroup_multiply_accumulate(acc[i][j], A[i], W[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (((k + KB) & 1023) == 0 || k + KB >= p.K) {
            for (int i = 0; i < RT; i++)
                for (int j = 0; j < RO; j++) {
                    threadgroup float* out = (threadgroup float*) mw;
                    simdgroup_store(acc[i][j], out, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    tot[2 * (i * RO + j)] += int(out[sl]);
                    tot[2 * (i * RO + j) + 1] += int(out[32 + sl]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
        }
    }
    for (int i = 0; i < RT; i++)
        for (int j = 0; j < RO; j++)
            for (uint h = 0; h < 2; h++) {
                const uint e = h * 32 + sl;
                c[(t0 + i * 8 + e / 8) * p.O + o0 + (sg * RO + j) * 8 + e % 8] = tot[2 * (i * RO + j) + h];
            }
}
#define SM(NAME, E, KB, RT, RO, NS) \
kernel void NAME(device const char* a [[buffer(0)]], device const char* w [[buffer(1)]], device int* c [[buffer(2)]], constant P& p [[buffer(3)]], \
                 threadgroup E* ta [[threadgroup(0)]], threadgroup E* tw [[threadgroup(1)]], uint2 tg [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]], uint l [[thread_index_in_threadgroup]]) { \
    simdmat<E, KB, RT, RO, NS>(a, w, c, p, ta, tw, tg, sg, sl, l); }
SM(sm_f32_4x2_4, float, 32, 4, 2, 4)
SM(sm_h32_4x2_4, half, 32, 4, 2, 4)
SM(sm_h64_4x2_4, half, 64, 4, 2, 4)
SM(sm_h16_4x2_4, half, 16, 4, 2, 4)
SM(sm_h32_2x4_4, half, 32, 2, 4, 4)
SM(sm_h32_3x2_4, half, 32, 3, 2, 4)
SM(sm_h32_3x3_4, half, 32, 3, 3, 4)
SM(sm_h32_4x2_8, half, 32, 4, 2, 8)
SM(sm_h64_4x2_8, half, 64, 4, 2, 8)
SM(sm_h32_4x1_8, half, 32, 4, 1, 8)
SM(sm_h32_2x2_8, half, 32, 2, 2, 8)
SM(sm_h64_4x2_2, half, 64, 4, 2, 2)
)MSL";

static const char* MPP = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
struct P { uint T, O, K; };
// The destination is a cooperative tensor (registers), converted to its final form on the way out: here int32 as it is.
#define MM(NAME, WT, WP, M, N, NS) \
kernel void NAME(device int8_t* a [[buffer(0)]], device void* w [[buffer(1)]], device int32_t* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    auto A = tensor<device int8_t, dextents<int, 2>, tensor_inline>(a, dextents<int, 2>(p.K, p.T)); \
    auto W = tensor<device WT, dextents<int, 2>, tensor_inline>((device WP*) w, dextents<int, 2>(p.K, p.O)); \
    constexpr auto d = tensor_ops::matmul2d_descriptor(M, N, static_cast<int>(dynamic_extent), false, true, false); \
    tensor_ops::matmul2d<d, execution_simdgroups<NS>> op; \
    auto As = A.slice(0, tg.y * M); \
    auto Ws = W.slice(0, tg.x * N); \
    auto C = op.template get_destination_cooperative_tensor<decltype(As), decltype(Ws), int32_t>(); \
    op.run(As, Ws, C); \
    for (ushort i = 0; i < C.get_capacity(); i++) \
        if (C.is_valid_element(i)) { \
            const auto at = C.get_multidimensional_index(i); \
            const uint o = tg.x * N + at[0], t = tg.y * M + at[1]; \
            if (o < p.O && t < p.T) c[t * p.O + o] = C[i]; \
        } \
}
#define MMD(NAME, WT, WP, M, N, NS) \
kernel void NAME(device int8_t* a [[buffer(0)]], device void* w [[buffer(1)]], device int32_t* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    auto A = tensor<device int8_t, dextents<int, 2>, tensor_inline>(a, dextents<int, 2>(p.K, p.T)); \
    auto W = tensor<device WT, dextents<int, 2>, tensor_inline>((device WP*) w, dextents<int, 2>(p.K, p.O)); \
    auto C = tensor<device int32_t, dextents<int, 2>, tensor_inline>(c, dextents<int, 2>(p.O, p.T)); \
    constexpr auto d = tensor_ops::matmul2d_descriptor(M, N, static_cast<int>(dynamic_extent), false, true, false); \
    tensor_ops::matmul2d<d, execution_simdgroups<NS>> op; \
    auto As = A.slice(0, tg.y * M); \
    auto Ws = W.slice(0, tg.x * N); \
    auto Cs = C.slice(tg.x * N, tg.y * M); \
    op.run(As, Ws, Cs); \
}
MM(coop_w8_64x64_4, int8_t, int8_t, 64, 64, 4)
MM(coop_w8_32x32_1, int8_t, int8_t, 32, 32, 1)
MM(coop_w8_16x32_1, int8_t, int8_t, 16, 32, 1)
MM(coop_w8_32x64_4, int8_t, int8_t, 32, 64, 4)
MM(coop_w8_128x64_4, int8_t, int8_t, 128, 64, 4)
MM(coop_w8_64x128_4, int8_t, int8_t, 64, 128, 4)
MM(coop_w8_128x128_4, int8_t, int8_t, 128, 128, 4)
MM(coop_w8_32x32_4, int8_t, int8_t, 32, 32, 4)
MM(coop_w8_64x32_2, int8_t, int8_t, 64, 32, 2)
MM(coop_w8_64x64_8, int8_t, int8_t, 64, 64, 8)
MM(coop_w4_64x64_4, int4b_format, uchar, 64, 64, 4)
MM(coop_w4_32x32_1, int4b_format, uchar, 32, 32, 1)
MM(coop_w4_128x64_4, int4b_format, uchar, 128, 64, 4)
MM(coop_w4_128x128_4, int4b_format, uchar, 128, 128, 4)
MMD(dev_w8_64x64_4, int8_t, int8_t, 64, 64, 4)
MMD(dev_w8_32x32_1, int8_t, int8_t, 32, 32, 1)
MMD(dev_w8_128x64_4, int8_t, int8_t, 128, 64, 4)
MMD(dev_w8_128x128_4, int8_t, int8_t, 128, 128, 4)
MMD(dev_w4_64x64_4, int4b_format, uchar, 64, 64, 4)
MMD(dev_w4_32x32_1, int4b_format, uchar, 32, 32, 1)
MMD(dev_w4_128x64_4, int4b_format, uchar, 128, 64, 4)
MMD(dev_w4_128x128_4, int4b_format, uchar, 128, 128, 4)
)MSL";

static void ref(const std::vector<int8_t>& a, const std::vector<int8_t>& w, std::vector<int32_t>& c, int T, int O, int K) {
    dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t t) {
        int32_t* o = const_cast<int32_t*>(c.data()) + t * O;
        for (int i = 0; i < O; i++) {
            int32x4_t s = vdupq_n_s32(0);
            for (int k = 0; k < K; k += 16) {
                const int8x16_t x = vld1q_s8(&a[t * K + k]), y = vld1q_s8(&w[(size_t) i * K + k]);
                s = vpadalq_s16(vpadalq_s16(s, vmull_s8(vget_low_s8(x), vget_low_s8(y))), vmull_high_s8(x, y));
            }
            o[i] = vaddvq_s32(s);
        }
    });
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const int rounds = argc > 1 ? atoi(argv[1]) : 5;
        const int T = 768, O = 6144, K = 2048;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        printf("%s; working set %.1f GiB; simdgroup matrices %s; shape [%d, %d] x K %d\n", dev.name.UTF8String, dev.recommendedMaxWorkingSetSize / 1073741824.0,
               [dev supportsFamily:MTLGPUFamilyApple7] ? "yes" : "no", T, O, K);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::vector<int8_t> a((size_t) T * K), w((size_t) O * K);
        uint64_t s = 1;
        auto next = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (int8_t) (s >> 56); };
        for (auto& v : a) v = next();
        for (auto& v : w) v = next();
        for (int k = 0; k < K; k++) a[k] = w[k] = -128, w[K + k] = 127; // the largest sums of either sign
        std::vector<int32_t> want((size_t) T * O);
        ref(a, w, want, T, O, K);
        id<MTLBuffer> A = [dev newBufferWithBytes:a.data() length:a.size() options:0], W = [dev newBufferWithBytes:w.data() length:w.size() options:0];
        id<MTLBuffer> C = [dev newBufferWithLength:want.size() * 4 options:0];
        struct { uint32_t T, O, K; } p{(uint32_t) T, (uint32_t) O, (uint32_t) K};
        // 4-bit weights: the same matrix cut to 4 bits, element 2i in the low nibble of byte i (the model file's layout)
        std::vector<int8_t> w4(w.size());
        std::vector<uint8_t> packed(w.size() / 2);
        for (size_t i = 0; i < w.size(); i++) w4[i] = (int8_t) (w[i] << 4) >> 4, packed[i / 2] |= (uint8_t) (w4[i] & 15) << (4 * (i & 1));
        std::vector<int32_t> want8 = want, want4(want.size());
        ref(a, w4, want4, T, O, K);
        id<MTLBuffer> W4 = [dev newBufferWithBytes:packed.data() length:packed.size() options:0];
        auto report = [&](const char* name, double best) {
            size_t ok = 0;
            const int32_t* c = (const int32_t*) C.contents;
            for (size_t i = 0; i < want.size(); i++) ok += c[i] == want[i];
            printf("%-18s %6.3f x10^12 products/s   %s (%zu of %zu sums)\n", name, (double) T * O * K / best / 1e12, ok == want.size() ? "exact" : "NOT EXACT", ok, want.size());
        };
        auto run = [&](const char* name, id<MTLLibrary> lib, MTLSize groups, MTLSize tg, int ta, int tw, int bits = 8) {
            NSError* e = nil;
            id<MTLFunction> f = [lib newFunctionWithName:@(name)];
            id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!ps) { printf("%-18s no pipeline: %s\n", name, e ? e.localizedDescription.UTF8String : "no function"); return; }
            memset(C.contents, 0, C.length);
            want = bits == 4 ? want4 : want8;
            double best = 1e9;
            for (int r = 0; r < rounds; r++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                [en setComputePipelineState:ps];
                [en setBuffer:A offset:0 atIndex:0]; [en setBuffer:bits == 4 ? W4 : W offset:0 atIndex:1]; [en setBuffer:C offset:0 atIndex:2];
                [en setBytes:&p length:sizeof p atIndex:3];
                if (ta) [en setThreadgroupMemoryLength:ta atIndex:0];
                if (tw) [en setThreadgroupMemoryLength:tw atIndex:1];
                [en dispatchThreadgroups:groups threadsPerThreadgroup:tg];
                [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) { printf("%-18s %s\n", name, cb.error.localizedDescription.UTF8String); return; }
                best = MIN(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            report(name, best);
        };
        NSError* e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:nil error:&e];
        if (!lib) { printf("compile: %s\n", e.localizedDescription.UTF8String); return 1; }
        for (const char* n : {"gemm_int", "gemm_short", "gemm_float"}) run(n, lib, MTLSizeMake(O / 32, T / 32, 1), MTLSizeMake(8, 8, 1), 0, 0);
        struct { const char* n; int es, kb, rt, ro, ns; } sm[] = {{"sm_f32_4x2_4", 4, 32, 4, 2, 4}, {"sm_h32_4x2_4", 2, 32, 4, 2, 4}, {"sm_h64_4x2_4", 2, 64, 4, 2, 4}, {"sm_h16_4x2_4", 2, 16, 4, 2, 4}, {"sm_h32_2x4_4", 2, 32, 2, 4, 4}, {"sm_h32_3x2_4", 2, 32, 3, 2, 4}, {"sm_h32_3x3_4", 2, 32, 3, 3, 4}, {"sm_h32_4x2_8", 2, 32, 4, 2, 8}, {"sm_h64_4x2_8", 2, 64, 4, 2, 8}, {"sm_h32_4x1_8", 2, 32, 4, 1, 8}, {"sm_h32_2x2_8", 2, 32, 2, 2, 8}, {"sm_h64_4x2_2", 2, 64, 4, 2, 2}};
        for (auto& m : sm)
            run(m.n, lib, MTLSizeMake((O + m.ro * 8 * m.ns - 1) / (m.ro * 8 * m.ns), (T + m.rt * 8 - 1) / (m.rt * 8), 1), MTLSizeMake(32 * m.ns, 1, 1), m.rt * 8 * m.kb * m.es, m.ro * 8 * m.kb * m.es * m.ns);
        // Metal 4 tensor operations: compiled only by a system that has them
        MTLCompileOptions* o4 = [MTLCompileOptions new];
        o4.languageVersion = (MTLLanguageVersion) (4 << 16);
        id<MTLLibrary> l4 = [dev newLibraryWithSource:@(MPP) options:o4 error:&e];
        if (!l4) printf("mpp: not compiled here: %.1500s\n", e.localizedDescription.UTF8String);
        else {
            struct { const char* n; int bits, m, o, ns; } mm[] = {{"coop_w8_64x64_4", 8, 64, 64, 4}, {"coop_w8_32x32_1", 8, 32, 32, 1}, {"coop_w8_16x32_1", 8, 16, 32, 1}, {"coop_w8_32x64_4", 8, 32, 64, 4}, {"coop_w8_128x64_4", 8, 128, 64, 4}, {"coop_w8_64x128_4", 8, 64, 128, 4}, {"coop_w8_128x128_4", 8, 128, 128, 4}, {"coop_w8_32x32_4", 8, 32, 32, 4}, {"coop_w8_64x32_2", 8, 64, 32, 2}, {"coop_w8_64x64_8", 8, 64, 64, 8}, {"coop_w4_64x64_4", 4, 64, 64, 4}, {"coop_w4_32x32_1", 4, 32, 32, 1}, {"coop_w4_128x64_4", 4, 128, 64, 4}, {"coop_w4_128x128_4", 4, 128, 128, 4}, {"dev_w8_64x64_4", 8, 64, 64, 4}, {"dev_w8_32x32_1", 8, 32, 32, 1}, {"dev_w8_128x64_4", 8, 128, 64, 4}, {"dev_w8_128x128_4", 8, 128, 128, 4}, {"dev_w4_64x64_4", 4, 64, 64, 4}, {"dev_w4_32x32_1", 4, 32, 32, 1}, {"dev_w4_128x64_4", 4, 128, 64, 4}, {"dev_w4_128x128_4", 4, 128, 128, 4}};
            for (auto& m : mm) run(m.n, l4, MTLSizeMake((O + m.o - 1) / m.o, (T + m.m - 1) / m.m, 1), MTLSizeMake(32 * m.ns, 1, 1), 0, 0, m.bits);
        }
        // MPS
        want = want8;
        @try {
            MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:K rowBytes:K dataType:MPSDataTypeInt8];
            MPSMatrixDescriptor* dw = [MPSMatrixDescriptor matrixDescriptorWithRows:O columns:K rowBytes:K dataType:MPSDataTypeInt8];
            MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:O rowBytes:O * 4 dataType:MPSDataTypeFloat32];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:T resultColumns:O interiorColumns:K alpha:1 beta:0];
            double best = 1e9;
            for (int r = 0; r < rounds; r++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                [mm encodeToCommandBuffer:cb leftMatrix:[[MPSMatrix alloc] initWithBuffer:A descriptor:da] rightMatrix:[[MPSMatrix alloc] initWithBuffer:W descriptor:dw]
                             resultMatrix:[[MPSMatrix alloc] initWithBuffer:C descriptor:dc]];
                [cb commit]; [cb waitUntilCompleted];
                if (cb.error) { printf("mps: %s\n", cb.error.localizedDescription.UTF8String); return 0; }
                best = MIN(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            float* f = (float*) C.contents;
            for (size_t i = 0; i < want.size(); i++) ((int32_t*) f)[i] = (int32_t) f[i];
            report("mps->f32", best);
        } @catch (NSException* x) { printf("mps int8: %s\n", x.reason.UTF8String); }
    }
}
