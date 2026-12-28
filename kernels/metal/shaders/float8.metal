// Products of small-float weights (FP8, MXFP8, MXFP4, NVFP4, and E5M2 / E2M1 with a scale a row) and small-float rows
// (E4M3, or NVFP4's E2M1 with a scale per 16). Appended to common.metal and tensor.metal, as a library of its own: if it does
// not compile, the backend offers no float format and everything else runs.
//
// Rows are held as the float16 values of their codes. Weights stay as uploaded, a byte or half a byte a code, and a simdgroup
// decodes the 32 of its tile, 64 columns at a time, into float16 in threadgroup memory: every value is exact there (the
// host has checked), and matmul2d sums the products in float32.

// An E4M3 byte: its 7 bits in a float16's exponent and fraction, whose bias is 8 more. Zero and the subnormals too.
inline half e4m3(uchar b) { return as_type<half>(ushort((ushort(b & 0x80) << 8) | (ushort(b & 0x7f) << 7))) * 256.0h; }
inline half e5m2(uchar b) { return as_type<half>(ushort(ushort(b) << 8)); }
constant half E2M1[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h, -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};
inline float e8m0(uchar b) { return as_type<float>(uint(b) << 23); } // the host keeps the byte in 1..254

// The nearest E4M3 byte and E2M1 nibble of v, ties to the even code, magnitudes limited (../glint_float8.h has the same lines).
inline uchar to_e4m3(float v) {
    const uint u = as_type<uint>(v), a = min(u & 0x7fffffffu, 0x43e00000u);
    const uint c = a >= 0x3c800000u ? ((a + 0x7ffffu + ((a >> 20) & 1u)) >> 20) - (120u << 3) : as_type<uint>(as_type<float>(a) + 16384.0f) & 0xfu;
    return uchar(c ? c | ((u >> 24) & 0x80u) : 0u);
}
inline uchar to_e2m1(float v) {
    const uint u = as_type<uint>(v), a = min(u & 0x7fffffffu, 0x40c00000u);
    const uint c = a >= 0x3f800000u ? ((a + 0x1fffffu + ((a >> 22) & 1u)) >> 22) - (126u << 1) : as_type<uint>(as_type<float>(a) + 4194304.0f) & 7u;
    return uchar(c ? c | ((u >> 28) & 8u) : 0u);
}

// ---- the quantizers ---- [32 a group], one group a row. K: the row's length in the codes, padded with zeros to 64

template <typename E>
kernel void quant_e4m3(device const E* x [[buffer(0)]], device float* step_ [[buffer(1)]], device half* codes [[buffer(2)]], constant FloatP& p [[buffer(3)]],
                       uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const E* r = x + t * p.O;
    float top = 0;
    for (uint k = l; k < p.O; k += 32) top = max(top, abs(float(r[k])));
    const float s = max(simd_max(top), 1e-12f) / 448.0f;
    if (l == 0) step_[t] = s;
    for (uint k = l; k < p.K; k += 32) codes[t * p.K + k] = k < p.O ? e4m3(to_e4m3(float(r[k]) / s)) : 0.0h;
}
BOTH(quant_e4m3)

template <typename E>
kernel void quant_nvfp4(device const E* x [[buffer(0)]], device float* step_ [[buffer(1)]], device half* codes [[buffer(2)]], device uchar* scales [[buffer(3)]],
                        constant FloatP& p [[buffer(4)]], uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const E* r = x + t * p.O;
    float top = 0;
    for (uint k = l; k < p.O; k += 32) top = max(top, abs(float(r[k])));
    const float s = max(simd_max(top), 1e-12f) / 2688.0f;
    if (l == 0) step_[t] = s;
    for (uint b = l * 16; b < p.K; b += 512) { // a thread a block of 16
        float m = 0;
        for (uint k = b; k < min(b + 16, p.O); k++) m = max(m, abs(float(r[k])));
        const uchar c = max(to_e4m3(m / s / 6.0f), uchar(1));
        if (b < p.O) scales[t * ((p.O + 15) / 16) + b / 16] = c;
        const half S = e4m3(c);
        for (uint k = b; k < b + 16; k++) codes[t * p.K + k] = k < p.O ? E2M1[to_e2m1(float(r[k]) / (s * float(S)))] * S : 0.0h;
    }
}
BOTH(quant_nvfp4)

// ---- the product, decoded ----

struct FloatWeight { device const uchar* w; device const uchar* s; }; // row o's codes and scales start at these
struct Fp8 { static half2 pair(FloatWeight f, uint k) { return half2(e4m3(f.w[k]), e4m3(f.w[k + 1])); } };
struct Fp8E5 { static half2 pair(FloatWeight f, uint k) { return half2(e5m2(f.w[k]), e5m2(f.w[k + 1])); } };
struct Fp4 { static half2 pair(FloatWeight f, uint k) { const uchar b = f.w[k / 2]; return half2(E2M1[b & 15], E2M1[b >> 4]); } };
struct Mxfp8 { static half2 pair(FloatWeight f, uint k) { return half2(float2(Fp8::pair(f, k)) * e8m0(f.s[k / 32])); } };
struct Mxfp4 { static half2 pair(FloatWeight f, uint k) { return half2(float2(Fp4::pair(f, k)) * e8m0(f.s[k / 32])); } };
struct Nvfp4 { static half2 pair(FloatWeight f, uint k) { return Fp4::pair(f, k) * e4m3(f.s[k / 16]); } };

template <typename E, typename F>
kernel void fgemm(device half* a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* blocks [[buffer(2)]], device const float* step_ [[buffer(3)]],
                  device const float* scale [[buffer(4)]], device E* c [[buffer(5)]], constant FloatP& p [[buffer(6)]], threadgroup half* s [[threadgroup(0)]],
                  uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    constexpr auto shape = tensor_ops::matmul2d_descriptor(TILE, TILE, 64, false, true, false, tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    tensor_ops::matmul2d<shape, execution_simdgroup> op;
    auto A = mat<half>(a, p.T, p.K, p.K);
    auto S = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s, dextents<int, 2>(64, TILE));
    auto sum = op.template get_destination_cooperative_tensor<decltype(A), decltype(S), float>();
    for (ushort i = 0; i < sum.get_capacity(); i++)
        if (sum.is_valid_element(i)) sum[i] = 0;
    const uint o = g.x * TILE + l;
    const bool real = o < p.O;
    const FloatWeight f{w + ulong(real ? o : 0) * p.stride, blocks + ulong(real ? o : 0) * p.per_row};
    for (uint k = 0; k < p.K; k += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 64; j += 2) {
            half2 v = 0.0h;
            if (real && k + j < p.cols) v = F::pair(f, k + j);
            if (k + j + 1 >= p.cols) v.y = 0.0h; // an odd width
            s[l * 64 + j] = v.x;
            s[l * 64 + j + 1] = v.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto rows = A.slice(int(k), int(g.y * TILE));
        op.run(rows, S, sum);
    }
    for (ushort i = 0; i < sum.get_capacity(); i++) {
        if (!sum.is_valid_element(i)) continue;
        const auto at = sum.get_multidimensional_index(i);
        const uint t = g.y * TILE + uint(at[1]), col = g.x * TILE + uint(at[0]);
        if (t < p.T && col < p.O) c[t * p.O + col] = E(sum[i] * (step_[t] * scale[col]));
    }
}
#define FLOAT_GEMM(NAME, F) \
    template [[host_name("fgemm_" NAME "_h")]] kernel decltype(fgemm<half, F>) fgemm<half, F>; \
    template [[host_name("fgemm_" NAME "_f")]] kernel decltype(fgemm<float, F>) fgemm<float, F>;
FLOAT_GEMM("fp8", Fp8)
FLOAT_GEMM("fp8e5m2", Fp8E5)
FLOAT_GEMM("fp4", Fp4)
FLOAT_GEMM("mxfp8", Mxfp8)
FLOAT_GEMM("mxfp4", Mxfp4)
FLOAT_GEMM("nvfp4", Nvfp4)
