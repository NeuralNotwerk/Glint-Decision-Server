#include <metal_stdlib>
using namespace metal;

// What a pipeline is specialised for: the type of a constant's values, or which operation a shared kernel does.
constant uint SEL [[function_constant(0)]];

// A model constant as the file holds it: float32, bfloat16 or float16 (SEL 0, 1, 2), read as float32, exactly.
inline float constant_at(device const void* p, uint i) {
    if (SEL == 0) return ((device const float*) p)[i];
    if (SEL == 1) return as_type<float>(uint(((device const ushort*) p)[i]) << 16);
    return float(((device const half*) p)[i]);
}

inline float sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }

// The exact GELU. MSL has no erf: erfc is the Chebyshev fit of Numerical Recipes (erfcc), within 1.2e-7 of the value
// everywhere, so the small results of large negative v keep their digits.
inline float erfc_(float v) {
    const float z = abs(v), t = 1.0f / (1.0f + 0.5f * z);
    const float r = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return v >= 0.0f ? r : 2.0f - r;
}
inline float gelu(float v) { return v * 0.5f * erfc_(-v * 0.70710678118654752440f); }

// Does query row i see key row j? kind: GLINT_MASK_SET 1, WINDOW 2, BRANCH 3, NEAR 4.
inline bool allowed(constant AttnP& p, device const int* group, uint i, uint j) {
    switch (p.kind) {
        case 1: return i < p.state_len || j < p.state_len || group[i] == group[j];
        case 2: return j <= i && i - j < p.window;
        case 3: return j <= i && (j < p.state_len || group[i] == group[j]);
        default: return (i > j ? i - j : j - i) <= p.window && (!p.has_group || group[i] == group[j]);
    }
}

// Every kernel over buffers exists for float16 buffers (_h) and float32 ones (_f). It computes in float32 either way.
#define BOTH(NAME) \
    template [[host_name(#NAME "_h")]] kernel decltype(NAME<half>) NAME<half>; \
    template [[host_name(#NAME "_f")]] kernel decltype(NAME<float>) NAME<float>;
