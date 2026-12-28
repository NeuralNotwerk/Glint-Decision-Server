// Which column and which reduction element each nibble of the s4 weight operand stands for in one
// `dpas` of s4 (B) x s8 (A), found by asking the card: one nibble is 1, the rest 0, and row r of A holds
// k + 1 (r = 0) and 1 (r = 1) at element k, so row 0 of the result names k and row 1 that the nibble counts once.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <vector>
namespace es  = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using PT      = xmx::dpas_argument_type;

int main() {
    sycl::queue q{ sycl::gpu_selector_v };
    printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr int N = 512;  // nibbles of 256 bytes
    uint8_t * b = sycl::malloc_shared<uint8_t>(N * 256, q);
    int8_t *  a = sycl::malloc_shared<int8_t>(256, q);
    int *     y = sycl::malloc_shared<int>(N * 128, q);
    std::fill(b, b + N * 256, 0); std::fill(a, a + 256, 0); std::fill(y, y + N * 128, 0);
    for (int i = 0; i < N; ++i) b[i * 256 + i / 2] = i % 2 ? 0x10 : 0x01;
    for (int k = 0; k < 32; ++k) { a[k] = (int8_t) (k + 1); a[32 + k] = 1; }
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
        es::simd<uint8_t, 256> B, A;
        B.copy_from(b + i[0] * 256); A.copy_from((const uint8_t *) a);
        es::simd<int, 128> acc = 0;
        acc = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, PT::s4, PT::s8>(acc, B, A);
        acc.copy_to(y + i[0] * 128);
    }).wait();
    int same = 0;
    for (int i = 0; i < N; ++i) {
        const int n0 = i / 4 % 16, k0 = i / 64 * 4 + i % 4;
        int hits = 0, n = -1, k = -1, c = 0;
        for (int j = 0; j < 16; ++j) if (y[i * 128 + 16 + j]) { ++hits; n = j; c = y[i * 128 + 16 + j]; k = y[i * 128 + j] / c - 1; }
        same += hits == 1 && c == 1 && n == n0 && k == k0;
        if (i < 72 || i % 64 < 2) printf("nibble %3d: %d columns, column %2d element %2d times %d   (assumed column %2d element %2d)\n", i, hits, n, k, c, n0, k0);
    }
    printf("%d of %d nibbles as assumed\n", same, N);
    return 0;
}
