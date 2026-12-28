// The constants a kernel takes, one struct each: read by the shaders and by glint_metal.mm.
struct GemmP { uint T, O, K; };
// Float products: K is `cols` rounded up to 64; `stride`, `per_row`: bytes of a weight row's codes and block scales.
// For a quantizer O is the row's own width.
struct FloatP { uint T, O, K, cols, stride, per_row; };
struct QuantP { uint cols; float alpha, lo, hi; };
struct NormP { uint cols; float eps; uint has_res; };
struct RowsP { uint cols; };
struct LinearP { uint T, O, K, has_bias; };
struct ConvP { uint C, K, has_table; };
struct Conv2dP { uint H, W, m, C, K, stride, OW; };
struct ActP { uint cols, n, has_bias; };
struct PrepP { uint cols, D, H, NH, T, pairs, dist, has_norm, has_pos; float eps, span, beta; uint pos0; };
struct AttnP { uint cols, D, H, Hk, rep, q0, nq, j0, span, kind, window, state_len, has_group, has_gate; float scale; };
struct GdnConvP { uint C, K, Hk, Dk, Dv; };
struct GdnStepP { uint C, Hk, Hv, Dk, Dv, t0, load, save; };
struct GdnSeg { uint at, n; };
struct GdnNormP { uint Hv, Dv, t0; float eps; };
