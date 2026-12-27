// What does this Mac's GPU do with 16-, 8- and 4-bit floating-point weights? (docs: ../../metal/README.md, "Float weight formats")
//   build.sh && build/probe_float [ROUNDS]
// Asks the shader compiler for each number format by name, then times [768, 2048] x [6144, 2048]^T with float16 rows and
// weights of each format; formats the system has no operand type for are decoded in the shader. Results are compared with
// the CPU's on a sample of the outputs (relative error of the largest).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

static const char* SRC = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
struct P { uint T, O, K; };
#define OUT(C) \
    for (ushort i = 0; i < C.get_capacity(); i++) \
        if (C.is_valid_element(i)) { const auto at = C.get_multidimensional_index(i); c[(tg.y * 32 + at[1]) * p.O + tg.x * 32 + at[0]] = C[i]; }
// an operand type of the tensor operations
#define NATIVE(NAME, AT, WT, WP) \
kernel void NAME(device AT* a [[buffer(0)]], device void* w [[buffer(1)]], device float* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    auto A = tensor<device AT, dextents<int, 2>, tensor_inline>(a, dextents<int, 2>(p.K, p.T)).slice(0, tg.y * 32); \
    auto W = tensor<device WT, dextents<int, 2>, tensor_inline>((device WP*) w, dextents<int, 2>(p.K, p.O)).slice(0, tg.x * 32); \
    constexpr auto d = tensor_ops::matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, false); \
    tensor_ops::matmul2d<d, execution_simdgroup> op; \
    auto C = op.template get_destination_cooperative_tensor<decltype(A), decltype(W), float>(); \
    op.run(A, W, C); \
    OUT(C) \
}
NATIVE(half_half, half, half, half)
NATIVE(bfloat_bfloat, bfloat, bfloat, bfloat)
NATIVE(half_int4, half, int4b_format, uchar)

// decoded in the shader, a stretch of 64 columns at a time, then multiplied as float16
constant half E2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0h, -0.5, -1, -1.5, -2, -3, -4, -6};
inline half e4m3(uchar b) { // exponent bias 7; float16's is 15. Zero and the subnormals too, by the multiplication; no NaN
    return as_type<half>(ushort(((b & 0x80) << 8) | ((b & 0x7f) << 7))) * 256.0h;
}
inline float e8m0(uchar b) { return as_type<float>(uint(b) << 23); } // not for 0 and 255
struct Fp8 { device const uchar* w; half2 pair(uint i) { return half2(e4m3(w[i]), e4m3(w[i + 1])); } };
struct Mxfp4 { // a scale byte for every 32 values, after the values
    device const uchar* w; ulong n;
    half2 pair(uint i) { const uchar b = w[i / 2]; return half2(E2M1[b & 15], E2M1[b >> 4]) * half(e8m0(w[n / 2 + i / 32])); }
};
struct Nvfp4 { // an E4M3 scale for every 16
    device const uchar* w; ulong n;
    half2 pair(uint i) { const uchar b = w[i / 2]; return half2(E2M1[b & 15], E2M1[b >> 4]) * e4m3(w[n / 2 + i / 16]); }
};
#define DECODED(NAME, ...) \
kernel void NAME(device half* a [[buffer(0)]], device const uchar* w [[buffer(1)]], device float* c [[buffer(2)]], constant P& p [[buffer(3)]], threadgroup half* s [[threadgroup(0)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) { \
    auto A = tensor<device half, dextents<int, 2>, tensor_inline>(a, dextents<int, 2>(p.K, p.T)); \
    auto S = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s, dextents<int, 2>(64, 32)); \
    constexpr auto d = tensor_ops::matmul2d_descriptor(32, 32, 64, false, true, false, tensor_ops::matmul2d_descriptor::mode::multiply_accumulate); \
    tensor_ops::matmul2d<d, execution_simdgroup> op; \
    auto C = op.template get_destination_cooperative_tensor<decltype(A), decltype(S), float>(); \
    for (ushort i = 0; i < C.get_capacity(); i++) if (C.is_valid_element(i)) C[i] = 0; \
    __VA_ARGS__; \
    for (uint k = 0; k < p.K; k += 64) { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint j = 0; j < 64; j += 2) { const half2 v = f.pair((tg.x * 32 + l) * p.K + k + j); s[l * 64 + j] = v.x; s[l * 64 + j + 1] = v.y; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        auto As = A.slice(k, tg.y * 32); \
        op.run(As, S, C); \
    } \
    OUT(C) \
}
DECODED(fp8_decoded, Fp8 f{w})
DECODED(mxfp4_decoded, Mxfp4 f{w, ulong(p.O) * p.K})
DECODED(nvfp4_decoded, Nvfp4 f{w, ulong(p.O) * p.K})
)MSL";

static const float E2M1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, 0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
static float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1 + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return b & 128 ? -v : v;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const int rounds = argc > 1 ? atoi(argv[1]) : 5;
        const size_t T = 768, O = 6144, K = 2048;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        printf("%s, macOS %s\n", dev.name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        // formats known to the shader compiler, by language version (major << 16 | minor)
        for (int minor : {0, 1})
            for (const char* f : {"int4b_format", "metal_fp4_e2m1_format", "metal_fp8_e4m3_format", "metal_fp8_e5m2_format", "metal_fp8_ue8m0_format"}) {
                MTLCompileOptions* o = [MTLCompileOptions new];
                o.languageVersion = (MTLLanguageVersion) ((4 << 16) | minor);
                NSError* e = nil;
                NSString* s = [NSString stringWithFormat:@"#include <metal_stdlib>\n#include <metal_packed_numeric>\n#include <metal_tensor>\nusing namespace metal;\nkernel void k(tensor<device %s, dextents<int, 2>> t [[buffer(0)]]) {}\n", f];
                id<MTLLibrary> lib = nil;
                NSString* why = @"";
                @try { lib = [dev newLibraryWithSource:s options:o error:&e]; if (!lib) why = e.localizedDescription; } @catch (NSException* x) { why = x.reason; }
                NSRange at = [why rangeOfString:@"error: "];
                if (at.length) why = [why substringFromIndex:at.location];
                printf("Metal 4.%d tensor of %-24s %s%.90s\n", minor, f, lib ? "yes" : "no: ", [[why stringByReplacingOccurrencesOfString:@"\n" withString:@" "] UTF8String]);
            }
        uint64_t s = 1;
        auto next = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 40); };
        const size_t n = O * K;
        std::vector<float> a(T * K);
        std::vector<__fp16> ah(T * K);
        id<MTLBuffer> A = [dev newBufferWithLength:T * K * 2 options:0], Ab = [dev newBufferWithLength:T * K * 2 options:0], C = [dev newBufferWithLength:T * O * 4 options:0];
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = ((int) (next() % 255) - 127) / 64.0f; // exact in float16 and bfloat16
            ((__fp16*) A.contents)[i] = a[i];
            uint32_t u; memcpy(&u, &a[i], 4); ((uint16_t*) Ab.contents)[i] = u >> 16;
        }
        MTLCompileOptions* o4 = [MTLCompileOptions new];
        o4.languageVersion = (MTLLanguageVersion) (4 << 16);
        NSError* e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:o4 error:&e];
        if (!lib) { printf("not compiled here: %.1500s\n", e.localizedDescription.UTF8String); return 1; }
        for (const char* name : {"half_half", "bfloat_bfloat", "half_int4", "fp8_decoded", "mxfp4_decoded", "nvfp4_decoded"}) {
            const std::string_view k = name;
            std::vector<float> w(n); // the values the bytes stand for
            id<MTLBuffer> W = [dev newBufferWithLength:n * 2 options:0];
            uint8_t* b = (uint8_t*) W.contents;
            for (size_t i = 0; i < n; i++) {
                const uint32_t r = next();
                if (k == "half_half") w[i] = ((int) (r % 255) - 127) / 64.0f, ((__fp16*) b)[i] = w[i];
                else if (k == "bfloat_bfloat") { w[i] = ((int) (r % 255) - 127) / 64.0f; uint32_t u; memcpy(&u, &w[i], 4); ((uint16_t*) b)[i] = u >> 16; }
                else if (k == "fp8_decoded") { uint8_t c = r & 255; if ((c & 127) == 127) c ^= 1; b[i] = c; w[i] = e4m3(c); }
                else { const uint8_t c = r & 15; b[i / 2] |= c << (4 * (i & 1)); w[i] = k == "half_int4" ? (float) ((int8_t) (c << 4) >> 4) : E2M1[c]; }
            }
            const size_t group = k == "mxfp4_decoded" ? 32 : k == "nvfp4_decoded" ? 16 : 0;
            for (size_t g = 0; group && g < n / group; g++) {
                const uint8_t c = group == 32 ? 124 + next() % 7 : 40 + next() % 32;
                b[n / 2 + g] = c;
                for (size_t i = 0; i < group; i++) w[g * group + i] *= group == 32 ? std::ldexp(1.0f, c - 127) : e4m3(c);
            }
            struct { uint32_t T, O, K; } p{(uint32_t) T, (uint32_t) O, (uint32_t) K};
            id<MTLFunction> f = [lib newFunctionWithName:@(name)];
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&e];
            if (!ps) { printf("%-15s no pipeline: %s\n", name, e.localizedDescription.UTF8String); continue; }
            double best = 1e9;
            for (int r = 0; r < rounds; r++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                [en setComputePipelineState:ps];
                [en setBuffer:k == "bfloat_bfloat" ? Ab : A offset:0 atIndex:0]; [en setBuffer:W offset:0 atIndex:1]; [en setBuffer:C offset:0 atIndex:2]; [en setBytes:&p length:sizeof p atIndex:3];
                [en setThreadgroupMemoryLength:64 * 32 * 2 atIndex:0];
                [en dispatchThreadgroups:MTLSizeMake(O / 32, T / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) { printf("%s: %s\n", name, cb.error.localizedDescription.UTF8String); break; }
                best = MIN(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            double worst = 0, largest = 0;
            for (size_t t = 0; t < T; t += 61)
                for (size_t o = 0; o < O; o += 37) {
                    double sum = 0;
                    for (size_t i = 0; i < K; i++) sum += (double) a[t * K + i] * w[o * K + i];
                    worst = MAX(worst, std::fabs(((float*) C.contents)[t * O + o] - sum)), largest = MAX(largest, std::fabs(sum));
                }
            printf("%-15s %6.3f x10^12 products/s   largest error %.1e of the largest result\n", name, (double) T * O * K / best / 1e12, worst / largest);
        }
    }
}
