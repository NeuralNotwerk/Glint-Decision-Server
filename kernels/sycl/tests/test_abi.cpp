// The SYCL backend through the C ABI only (../glint_backend.h), on a d1q file and the golden request:
//   glint_gemm_i32 from the golden codes vs the golden sums (the acceptance check, 8-bit x 8-bit layers);
//   glint_quantize from the golden inputs vs the golden codes (differences counted);
//   glint_gemm vs sum * step * scale computed on the host from what the device read back.
//
//   test_abi MODEL.d1q.safetensors GOLDEN.safetensors [first last]
#include "../../glint_backend.h"
#include "ref.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>

#define MUST(x) do { if (getenv("GLINT_TEST_TRACE")) fprintf(stderr, "call %s\n", #x); if ((x) != 0) { fprintf(stderr, "FAILED %s: %s\n", #x, glint_last_error(dev)); return 1; } } while (0)

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 3) { fprintf(stderr, "usage: test_abi MODEL GOLDEN [first last]\n"); return 2; }
    const int first = argc > 3 ? atoi(argv[3]) : 0, last = argc > 4 ? atoi(argv[4]) : 1 << 30;
    st::file model(argv[1]), gold(argv[2]);
    st::json man = st::parse_json(model.meta("manifest").data(), model.meta("manifest").size());
    glint_device * dev = nullptr;
    if (glint_open(nullptr, &dev)) { fprintf(stderr, "open: %s\n", glint_last_error(nullptr)); return 1; }
    glint_caps caps{}; caps.struct_size = sizeof(caps);
    MUST(glint_get_caps(dev, &caps));
    printf("backend %s abi %u device %s float_bits %u flags 0x%x precisions", glint_backend_name(), glint_abi_version(), caps.device_name, caps.float_bits, caps.flags);
    for (uint32_t i = 0; i < caps.n_precisions; ++i) printf(" w%ua%u(x%.1f)", caps.precisions[i].weight_bits, caps.precisions[i].activation_bits, caps.precisions[i].relative_rate);
    printf(" memory %llu / %llu MiB\n", (unsigned long long) (caps.memory_free >> 20), (unsigned long long) (caps.memory_total >> 20));
    long n_acc = 0, bad_acc = 0, n_codes = 0, diff_codes = 0, off2 = 0, n_y = 0, bad_y = 0, ran = 0;
    double max_rel = 0;
    int idx = -1;
    for (auto & kv : man.at("linears").obj) {
        ++idx;
        if (idx < first || idx > last) continue;
        const std::string & name = kv.first, & gname = kv.second.at("input").str;
        const uint32_t wbits = (uint32_t) kv.second.at("weight_bits").num, abits = (uint32_t) man.at("groups").at(gname).at("act_bits").num;
        const float    alpha = (float) man.at("groups").at(gname).at("alpha").num;
        const uint64_t O = (uint64_t) kv.second.at("shape").arr[0].num, K = (uint64_t) kv.second.at("shape").arr[1].num;
        const st::tensor & tx = gold.at(name + ".x");
        const uint64_t T = tx.shape[0];
        const float * scale = (const float *) model.at(name + ".scale").data;
        glint_weight * w = nullptr; glint_quant * qn = nullptr; glint_codes * c = nullptr, * cq = nullptr; glint_buffer * x = nullptr, * y = nullptr;
        MUST(glint_weight_upload(dev, wbits, model.at(name + ".codes").data, O, K, scale, &w));
        MUST(glint_quant_upload(dev, (const int8_t *) model.at(gname + ".signs").data, K, alpha, abits, &qn));
        MUST(glint_codes_alloc(dev, T, K, abits, &cq));
        MUST(glint_buffer_alloc(dev, T, K, &x));
        MUST(glint_buffer_alloc(dev, T, O, &y));
        std::vector<int32_t> acc(T * O);
        if (wbits == 8 && abits == 8) {
            MUST(glint_codes_alloc(dev, T, K, 8, &c));
            MUST(glint_codes_write(dev, c, (const int8_t *) gold.at(name + ".codes").data, (const float *) gold.at(name + ".step").data));
            MUST(glint_gemm_i32(dev, c, w, acc.data()));
            const int32_t * want = (const int32_t *) gold.at(name + ".acc").data;
            for (size_t i = 0; i < T * O; ++i) bad_acc += acc[i] != want[i];
            n_acc += (long) (T * O);
        }
        std::vector<float> xf(T * K), yf(T * O), step(T);
        for (size_t i = 0; i < T * K; ++i) xf[i] = ref::h2f(((const uint16_t *) tx.data)[i]);
        MUST(glint_buffer_write(dev, x, xf.data()));
        MUST(glint_quantize(dev, x, qn, cq));
        MUST(glint_gemm(dev, cq, w, y));
        std::vector<int8_t> codes(T * K);
        MUST(glint_codes_read(dev, cq, codes.data(), step.data()));
        if (abits == 8) {
            const int8_t * gc = (const int8_t *) gold.at(name + ".codes").data;
            for (size_t i = 0; i < T * K; ++i) { diff_codes += codes[i] != gc[i]; off2 += std::abs(codes[i] - gc[i]) > 1; }
            n_codes += (long) (T * K);
        }
        if (wbits == abits) {
            MUST(glint_gemm_i32(dev, cq, w, acc.data()));
            MUST(glint_buffer_read(dev, y, 0, T, yf.data()));
            for (size_t i = 0; i < T * O; ++i) {
                const float e = ref::h2f(ref::scale_one(acc[i], step[i / O], scale[i % O]));
                bad_y += yf[i] != e; ++n_y;
                const double exact = (double) acc[i] * step[i / O] * scale[i % O];
                if (std::fabs(exact) > 1e-3) max_rel = std::max(max_rel, std::fabs(yf[i] / exact - 1.0));
            }
        }
        MUST(glint_sync(dev));
        glint_weight_free(dev, w); glint_quant_free(dev, qn); glint_codes_free(dev, c); glint_codes_free(dev, cq); glint_buffer_free(dev, x); glint_buffer_free(dev, y);
        ++ran;
    }
    printf("abi: %ld products\n", ran);
    printf("  glint_gemm_i32 from golden codes vs golden sums : %ld wrong of %ld\n", bad_acc, n_acc);
    printf("  glint_quantize vs golden codes                  : %ld differ of %ld (%.4f%%), off by more than one: %ld\n", diff_codes, n_codes, n_codes ? 100.0 * diff_codes / n_codes : 0.0, off2);
    printf("  glint_gemm vs fp16(sum * (scale * step))        : %ld wrong of %ld; max relative deviation from exact %.2e\n", bad_y, n_y, max_rel);
    glint_close(dev);
    const int rc = bad_acc || bad_y || off2;
    printf("test_abi rc=%d\n", rc);
    return rc;
}
