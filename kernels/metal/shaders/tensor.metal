// The matrix products on Metal 4 tensor operations (MSL 4.0, macOS 26): Apple's matmul2d, which runs on the shader cores
// of this generation and on the neural accelerators of GPUs that have them. int8 x int8 and int8 x int4 give int32 sums,
// exact. One simdgroup computes a tile of 32 x 32 outputs in registers, over the whole inner dimension, and its epilogue
// (scale, mask, gate, bias) is applied before anything is stored. Appended to common.metal.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp;

template <typename DT> using Mat = tensor<device DT, dextents<int, 2>, tensor_inline>;
// [rows, cols] row-major with `stride` elements from one row to the next; Metal counts the column index first
template <typename DT, typename P>
inline Mat<DT> mat(device P* p, uint rows, uint cols, uint stride) {
    return Mat<DT>(p, dextents<int, 2>(int(cols), int(rows)), array<int, 2>{1, int(stride)});
}
constant constexpr int TILE = 32;
// a [m, K] times w [n, K] transposed, or v [K, n] as it is
constant constexpr auto NT = tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false);
constant constexpr auto NN = tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, false, false);

// Runs the tile at (row0, col0) and hands every sum inside [rows, cols] to sink(row, col, sum).
template <typename R, bool TRANSPOSED, typename A, typename B, typename Sink>
inline void product(thread A& a, thread B& b, uint row0, uint col0, uint rows, uint cols, Sink sink) {
    constexpr tensor_ops::matmul2d<TRANSPOSED ? NT : NN, execution_simdgroup> op;
    auto as = a.slice(0, int(row0));
    auto bs = TRANSPOSED ? b.slice(0, int(col0)) : b.slice(int(col0), 0);
    auto c = op.template get_destination_cooperative_tensor<decltype(as), decltype(bs), R>();
    op.run(as, bs, c);
    for (ushort i = 0; i < c.get_capacity(); i++) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint row = row0 + uint(at[1]), col = col0 + uint(at[0]);
        if (row < rows && col < cols) sink(row, col, c[i]);
    }
}

// ---- integer ---- W: int8_t (one code a byte) or int4b_format (element 2i in the low nibble of byte i)
template <typename E> struct Scaled {
    device E* c; device const float* step_; device const float* scale; uint O;
    void operator()(uint t, uint o, int v) const thread { c[t * O + o] = E(float(v) * (step_[t] * scale[o])); }
};
struct Raw {
    device int* c; uint O;
    void operator()(uint t, uint o, int v) const thread { c[t * O + o] = v; }
};
template <typename E, typename W, typename WP>
kernel void gemm(device int8_t* a [[buffer(0)]], device WP* w [[buffer(1)]], device const float* step_ [[buffer(2)]], device const float* scale [[buffer(3)]],
                 device E* c [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]]) {
    auto A = mat<int8_t>(a, p.T, p.K, p.K);
    auto B = mat<W>(w, p.O, p.K, p.K);
    product<int32_t, true>(A, B, g.y * TILE, g.x * TILE, p.T, p.O, Scaled<E>{c, step_, scale, p.O});
}
template <typename W, typename WP>
kernel void gemm_i32(device int8_t* a [[buffer(0)]], device WP* w [[buffer(1)]], device int* c [[buffer(4)]], constant GemmP& p [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]]) {
    auto A = mat<int8_t>(a, p.T, p.K, p.K);
    auto B = mat<W>(w, p.O, p.K, p.K);
    product<int32_t, true>(A, B, g.y * TILE, g.x * TILE, p.T, p.O, Raw{c, p.O});
}
template [[host_name("gemm8_h")]] kernel decltype(gemm<half, int8_t, int8_t>) gemm<half, int8_t, int8_t>;
template [[host_name("gemm8_f")]] kernel decltype(gemm<float, int8_t, int8_t>) gemm<float, int8_t, int8_t>;
template [[host_name("gemm4_h")]] kernel decltype(gemm<half, int4b_format, uchar>) gemm<half, int4b_format, uchar>;
template [[host_name("gemm4_f")]] kernel decltype(gemm<float, int4b_format, uchar>) gemm<float, int4b_format, uchar>;
template [[host_name("gemm8_i32")]] kernel decltype(gemm_i32<int8_t, int8_t>) gemm_i32<int8_t, int8_t>;
template [[host_name("gemm4_i32")]] kernel decltype(gemm_i32<int4b_format, uchar>) gemm_i32<int4b_format, uchar>;

// ---- float linear ---- the weight in the type the file gave it
template <typename E> struct Biased {
    device E* c; device const float* bias; uint O; bool has;
    void operator()(uint t, uint o, float v) const thread { c[t * O + o] = E(has ? v + bias[o] : v); }
};
template <typename E, typename W>
kernel void linear_t(device E* x [[buffer(0)]], device W* w [[buffer(1)]], device const float* bias [[buffer(2)]], device E* c [[buffer(3)]], constant LinearP& p [[buffer(4)]],
                     uint2 g [[threadgroup_position_in_grid]]) {
    auto A = mat<E>(x, p.T, p.K, p.K);
    auto B = mat<W>(w, p.O, p.K, p.K);
    product<float, true>(A, B, g.y * TILE, g.x * TILE, p.T, p.O, Biased<E>{c, bias, p.O, p.has_bias != 0});
}
template [[host_name("linear_t0_h")]] kernel decltype(linear_t<half, float>) linear_t<half, float>;
template [[host_name("linear_t0_f")]] kernel decltype(linear_t<float, float>) linear_t<float, float>;
template [[host_name("linear_t1_h")]] kernel decltype(linear_t<half, bfloat>) linear_t<half, bfloat>;
template [[host_name("linear_t1_f")]] kernel decltype(linear_t<float, bfloat>) linear_t<float, bfloat>;
template [[host_name("linear_t2_h")]] kernel decltype(linear_t<half, half>) linear_t<half, half>;
template [[host_name("linear_t2_f")]] kernel decltype(linear_t<float, half>) linear_t<float, half>;

// ---- attention ---- grid [tiles across, tiles of query rows, heads]
struct Scores {
    device float* s; constant AttnP& p; device const int* group; uint base;
    void operator()(uint q, uint j, float v) const thread { s[base + q * p.span + j] = allowed(p, group, p.q0 + q, p.j0 + j) ? v * p.scale : -INFINITY; }
};
template <typename E>
kernel void attn_qk_t(device E* qkv [[buffer(0)]], device const int* group [[buffer(1)]], device float* s [[buffer(2)]], constant AttnP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]]) {
    auto Q = mat<E>(qkv + p.q0 * p.cols + g.z * p.D, p.nq, p.D, p.cols);
    auto K = mat<E>(qkv + p.j0 * p.cols + (p.H + g.z / p.rep) * p.D, p.span, p.D, p.cols);
    product<float, true>(Q, K, g.y * TILE, g.x * TILE, p.nq, p.span, Scores{s, p, group, g.z * p.nq * p.span});
}
BOTH(attn_qk_t)
template <typename E> struct Heads {
    device E* out; device const E* gate; constant AttnP& p; uint h;
    void operator()(uint q, uint c, float v) const thread {
        const uint i = p.q0 + q;
        if (p.has_gate) v *= sigmoid(float(gate[i * p.H + h]));
        out[(i * p.H + h) * p.D + c] = E(v);
    }
};
template <typename E>
kernel void attn_pv_t(device E* qkv [[buffer(0)]], device const E* gate [[buffer(1)]], device float* s [[buffer(2)]], device E* out [[buffer(3)]], constant AttnP& p [[buffer(4)]],
                      uint3 g [[threadgroup_position_in_grid]]) {
    auto P = mat<float>(s + g.z * p.nq * p.span, p.nq, p.span, p.span);
    auto V = mat<E>(qkv + p.j0 * p.cols + (p.H + p.Hk + g.z / p.rep) * p.D, p.span, p.D, p.cols);
    product<float, false>(P, V, g.y * TILE, g.x * TILE, p.nq, p.D, Heads<E>{out, gate, p, g.z});
}
BOTH(attn_pv_t)
