// What one `mma.sync m16n8k32 f32.e4m3.e4m3` rounds: every lane gets the same operands, so each of the 16 x 8
// outputs is the same sum of 32 products plus the accumulator, whatever the fragment map is. The exact sum is
// formed in float64 beside it. Prints the largest error against the largest term, for terms of one size and for
// terms spread over E4M3's range, and for a chain of 64 instructions with a carried accumulator: summed by the instruction
// itself, and in registers beside it, which is what the backend does.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#define GLF_FN __host__ __device__ inline
#include "../../glint_float8.h"
#include "../gck_gemm.cuh"
using namespace gck;

__device__ __forceinline__ void mma_chained(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void probe(const unsigned * a, const unsigned * b, const float * c0, float * out, int n, int chain, bool separate) {
    const int i = blockIdx.x;
    float     c[4] = { c0[i], c0[i], c0[i], c0[i] };
    for (int j = 0; j < chain; ++j) {
        // eight equal pairs a row: a lane's two registers of a row are the same two words on every lane
        const unsigned * pa = a + (size_t) (i * chain + j) * 2, * pb = b + (size_t) (i * chain + j) * 2;
        const unsigned ra[4] = { pa[0], pa[0], pa[1], pa[1] }, rb[2] = { pb[0], pb[1] };
        if (separate) mma_int<E4M3>(c, ra, rb); else mma_chained(c, ra, rb);
    }
    if (threadIdx.x == 0) out[i] = c[0];
}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

int main() {
    const int N = 200000;
    unsigned long long s = 7;
    auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (unsigned) (s >> 20); };
    for (bool separate : { false, true })
    for (int chain : { 1, 64 })
        for (int spread : { 0, 1, 2 })
            for (int carry : { 0, 1 }) {
                const int n = N / chain;
                std::vector<unsigned> a((size_t) n * chain * 2), b(a.size());
                std::vector<float>    c0(n), out(n);
                auto code = [&] {  // 0: one binade; 1: four binades; 2: any code but the NaN
                    const unsigned r = next();
                    unsigned c = spread == 0 ? 0x38 | (r & 7) : spread == 1 ? 0x30 + (r & 31) : (r & 127) % 127;
                    return c | (r >> 8 & 0x80);
                };
                for (auto * v : { &a, &b }) for (auto & w : *v) w = code() | code() << 8 | code() << 16 | code() << 24;
                for (auto & c : c0) c = carry ? (float) ((int) (next() % 20001) - 10000) * 0.01f : 0.0f;
                unsigned * da, * db; float * dc, * dd;
                CK(cudaMalloc(&da, a.size() * 4)); CK(cudaMalloc(&db, b.size() * 4)); CK(cudaMalloc(&dc, n * 4)); CK(cudaMalloc(&dd, n * 4));
                CK(cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dc, c0.data(), n * 4, cudaMemcpyHostToDevice));
                probe<<<n, 32>>>(da, db, dc, dd, n, chain, separate);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(out.data(), dd, n * 4, cudaMemcpyDeviceToHost));
                double worst = 0, rms = 0, sums = 0; int off = 0;
                for (int i = 0; i < n; ++i) {
                    double e = c0[i], big = std::fabs(c0[i]);
                    for (int j = 0; j < chain; ++j)
                        for (int k = 0; k < 8; ++k) {
                            const size_t at = ((size_t) i * chain + j) * 2 + k / 4;
                            const double t = (double) glf::e4m3_value((uint8_t) (a[at] >> (k % 4 * 8))) * glf::e4m3_value((uint8_t) (b[at] >> (k % 4 * 8)));
                            e += 4 * t;
                            big = std::max(big, std::fabs(t));
                        }
                    const double d = std::fabs(out[i] - e);
                    worst = std::max(worst, d / big); rms += d / big * d / big; off += d > 1e-6 * big;
                    sums = std::max(sums, std::fabs(e) / big);
                }
                printf("%s, %2d instructions, spread %d, accumulator %s: error up to %.3g of the largest term (rms %.3g); %d of %d differ from float64\n",
                       separate ? "sum in registers  " : "sum in the instruction", chain, spread, carry ? "carried" : "zero   ", worst, std::sqrt(rms / n), off, n);
                cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dd);
            }
    return 0;
}
