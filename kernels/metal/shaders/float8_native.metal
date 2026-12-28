// The same products with the weight as an operand type of Metal 4.1 (macOS 27): FP8 E4M3 and E5M2, FP4 E2M1, and the OCP MX
// formats with their E8M0 scales as the tensor's second plane. Appended to float8.metal, as a library of its own. Metal has no
// E4M3 scales, so NVFP4 stays decoded. Whether a GPU has hardware behind these types is its own affair: the backend times
// neither, it checks that the sums are right. Written from Apple's specification; NEVER RUN.
#include <metal_packed_numeric>
template <typename E> struct FloatScaled {
    device E* c; device const float* step_; device const float* scale; uint O;
    void operator()(uint t, uint o, float v) const thread { c[t * O + o] = E(v * (step_[t] * scale[o])); }
};
template <typename E, typename Weight>
inline void native_tile(device half* a, thread Weight& w, device const float* step_, device const float* scale, device E* c, constant FloatP& p, uint2 g) {
    auto A = mat<half>(a, p.T, p.K, p.K);
    product<float, true>(A, w, g.y * TILE, g.x * TILE, p.T, p.O, FloatScaled<E>{c, step_, scale, p.O});
}
#define ARGS device half* a [[buffer(0)]], device uchar* w [[buffer(1)]], device uchar* blocks [[buffer(2)]], device const float* step_ [[buffer(3)]], \
             device const float* scale [[buffer(4)]], device E* c [[buffer(5)]], constant FloatP& p [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]]
template <typename E, typename W>
kernel void ngemm(ARGS) {
    using T = tensor<device W, dextents<int, 2>, tensor_inline>;
    T B((typename T::data_handle_type) w, dextents<int, 2>(int(p.K), int(p.O)), array<int, 2>{1, int(p.K)});
    native_tile(a, B, step_, scale, c, p, g);
}
template <typename E, typename W>
kernel void ngemm_mx(ARGS) {
    using Plane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using T = tensor<device W, dextents<int, 2>, tensor_inline, Plane>;
    Plane s((device metal_fp8_ue8m0_format*) blocks);
    T B((typename T::data_handle_type) w, dextents<int, 2>(int(p.K), int(p.O)), array<int, 2>{1, int(p.K)}, s);
    native_tile(a, B, step_, scale, c, p, g);
}
#define NATIVE_GEMM(NAME, FN, W) \
    template [[host_name("ngemm_" NAME "_h")]] kernel decltype(FN<half, W>) FN<half, W>; \
    template [[host_name("ngemm_" NAME "_f")]] kernel decltype(FN<float, W>) FN<float, W>;
NATIVE_GEMM("fp8", ngemm, metal_fp8_e4m3_format)
NATIVE_GEMM("fp8e5m2", ngemm, metal_fp8_e5m2_format)
NATIVE_GEMM("fp4", ngemm, metal_fp4_e2m1_format)
NATIVE_GEMM("mxfp8", ngemm_mx, metal_fp8_e4m3_format)
NATIVE_GEMM("mxfp4", ngemm_mx, metal_fp4_e2m1_format)
