// Glint Vulkan probe: what the driver exposes for an 8-bit integer product, whether each
// route is exact, and how fast it is, on the real device.
//
//   vkprobe [pci=dddd:bb:dd.f] [device=N] [T=256] [O=1920] [K=2048] [only=<substring>] [reps=3]
//
// Every route computes c[t][o] = sum_k a[t][k] * w[o][k] over the whole K and is compared,
// element for element, with a CPU reference on random data that includes -128. Rates are
// multiply-accumulates per second, best of `reps` runs of at least 50 ms (submit to completion,
// several dispatches in one submission where one is shorter than that).
// Shaders: probe_dot.comp (scalar and dot-product forms), probe_coop.comp (cooperative matrix).

#include "../../vulkan/gvk.hpp"
#include "../../vulkan/half.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "shaders.inc"

enum Kind { K_S8BYTES, K_S8WORDS, K_F16, K_F8, K_CM_S8, K_CM_F16, K_CM_F16F32 };
struct Variant {
    const char* name;
    const uint32_t* spv;
    size_t bytes;
    Kind kind;
    uint32_t b0, b1;
    bool coop;
};
#define DOT(n, k, bt, bo) {#n, spv_##n, sizeof(spv_##n), k, bt, bo, false},
#define COOP(n, k, bm, bn) {#n, spv_##n, sizeof(spv_##n), k, bm, bn, true},
static const Variant variants[] = {
#include "table.inc"
};

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() {
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(rng_state >> 33);
}

struct Probe {
    gvk::Ctx vk;
    gvk::Buf stage;
    uint32_t T = 256, O = 1920, K = 2048, reps = 3;

    void upload(gvk::Buf& dst, const void* data, size_t n) {
        std::memcpy(stage.map, data, n);
        vk.copy(stage.buf, 0, dst.buf, 0, n);
        vk.wait_all();
    }
    void download(gvk::Buf& src, void* data, size_t n) {
        vk.copy(src.buf, 0, stage.buf, 0, n);
        vk.wait_all();
        std::memcpy(data, stage.map, n);
    }
};

int main(int argc, char** argv) {
    Probe P;
    gvk::Options opt;
    std::string only;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        std::string k = a.substr(0, eq), v = eq == std::string::npos ? "" : a.substr(eq + 1);
        if (k == "pci") opt.pci = v;
        else if (k == "device") opt.device = std::atoi(v.c_str());
        else if (k == "T") P.T = std::atoi(v.c_str());
        else if (k == "O") P.O = std::atoi(v.c_str());
        else if (k == "K") P.K = std::atoi(v.c_str());
        else if (k == "reps") P.reps = std::atoi(v.c_str());
        else if (k == "only") only = v;
        else if (k == "cpu") opt.allow_cpu = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        gvk::Ctx& vk = P.vk;
        vk.open(opt);
        std::printf("device: %s  pci %s  api %u.%u.%u  driver 0x%x\n", vk.props.deviceName, vk.pci_address.c_str(), VK_API_VERSION_MAJOR(vk.props.apiVersion),
                    VK_API_VERSION_MINOR(vk.props.apiVersion), VK_API_VERSION_PATCH(vk.props.apiVersion), vk.props.driverVersion);
        uint64_t mt, mf;
        vk.memory(&mt, &mf);
        std::printf("device memory: %llu MiB total, %llu MiB in this process's budget\n", (unsigned long long)(mt >> 20), (unsigned long long)(mf >> 20));
        std::printf("features: shaderInt8 %d  shaderFloat16 %d  shaderInt16 %d  storage8 %d  storage16 %d  integerDotProduct %d\n", vk.has_i8, vk.has_f16, vk.has_i16,
                    vk.has_store8, vk.has_store16, vk.has_dot);
        const auto& d = vk.dotprops;
        std::printf("integer dot product reported as accelerated: 8-bit vector signed %d unsigned %d mixed %d | 4x8 packed signed %d unsigned %d mixed %d\n",
                    d.integerDotProduct8BitSignedAccelerated, d.integerDotProduct8BitUnsignedAccelerated, d.integerDotProduct8BitMixedSignednessAccelerated,
                    d.integerDotProduct4x8BitPackedSignedAccelerated, d.integerDotProduct4x8BitPackedUnsignedAccelerated,
                    d.integerDotProduct4x8BitPackedMixedSignednessAccelerated);
        std::printf("  accumulating saturating: 8-bit vector signed %d | 4x8 packed signed %d\n", d.integerDotProductAccumulatingSaturating8BitSignedAccelerated,
                    d.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated);
        std::printf("subgroup sizes %u..%u (control %d, full subgroups %d)\n", vk.sgprops.minSubgroupSize, vk.sgprops.maxSubgroupSize, vk.has_sgsize, vk.has_full_subgroups);
        std::printf("VK_EXT_shader_float8 (8-bit float types E4M3 / E5M2): extension %s, shaderFloat8 %d, in cooperative matrices %d\n",
                    vk.ext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) ? "listed" : "NOT listed", vk.has_float8, vk.has_float8_coop);
        std::printf("VK_KHR_shader_bfloat16: %d\n", vk.has_bf16);
        std::printf("VK_KHR_cooperative_matrix: %d, %zu combinations\n", vk.has_coop, vk.coop.size());
        for (auto& c : vk.coop)
            std::printf("  M %u N %u K %u  A %s x B %s + C %s -> %s%s  scope %s\n", c.m, c.n, c.k, gvk::component_name(c.a), gvk::component_name(c.b),
                        gvk::component_name(c.c), gvk::component_name(c.result), c.saturating ? " (saturating)" : "",
                        c.scope == VK_SCOPE_SUBGROUP_KHR ? "subgroup" : c.scope == VK_SCOPE_WORKGROUP_KHR ? "workgroup" : "?");
        std::fflush(stdout);

        const uint32_t T = P.T, O = P.O, K = P.K;
        if (K % 16) throw std::runtime_error("K must be a multiple of 16");
        // data
        std::vector<int8_t> a(size_t(T) * K), w(size_t(O) * K);
        for (auto& v : a) v = static_cast<int8_t>(rnd() & 255);
        for (auto& v : w) v = static_cast<int8_t>(rnd() & 255);
        a[0] = -128; w[0] = -128; a[1] = -128; w[1] = 127; // the corner products
        std::vector<uint16_t> ah(a.size()), wh(w.size());
        for (size_t i = 0; i < a.size(); i++) ah[i] = gvk::f32_to_f16(a[i] / 64.0f);
        for (size_t i = 0; i < w.size(); i++) wh[i] = gvk::f32_to_f16(w[i] / 64.0f);
        std::vector<uint8_t> w8(w.size()); // E4M3 codes, no NaN
        for (auto& v : w8) {
            do v = static_cast<uint8_t>(rnd() & 255);
            while ((v & 0x7f) == 0x7f);
        }
        std::vector<uint16_t> lut(256);
        for (int i = 0; i < 256; i++) lut[i] = gvk::f32_to_f16(gvk::e4m3_to_f32(static_cast<uint8_t>(i)));

        // references
        std::vector<int32_t> ref(size_t(T) * O);
        std::vector<double> ref8(size_t(T) * O);
        std::vector<float> w8f(w8.size());
        for (size_t i = 0; i < w8.size(); i++) w8f[i] = gvk::e4m3_to_f32(w8[i]);
#pragma omp parallel for
        for (int64_t t = 0; t < T; t++)
            for (uint32_t o = 0; o < O; o++) {
                int32_t s = 0;
                double s8 = 0;
                const int8_t* ar = &a[size_t(t) * K];
                const int8_t* wr = &w[size_t(o) * K];
                const float* fr = &w8f[size_t(o) * K];
                for (uint32_t k = 0; k < K; k++) s += int32_t(ar[k]) * wr[k];
                for (uint32_t k = 0; k < K; k++) s8 += double(ar[k] / 64.0f) * fr[k];
                ref[size_t(t) * O + o] = s;
                ref8[size_t(t) * O + o] = s8;
            }
        double ref8_rms = 0;
        for (double v : ref8) ref8_rms += v * v;
        ref8_rms = std::sqrt(ref8_rms / ref8.size());

        const size_t big = std::max<size_t>({a.size() * 2, w.size() * 2, size_t(T) * O * 4});
        P.stage = vk.make(big, true);
        gvk::Buf ba = vk.make(a.size(), false), bw = vk.make(w.size(), false), bah = vk.make(a.size() * 2, false), bwh = vk.make(w.size() * 2, false),
                 bw8 = vk.make(w8.size(), false), blut = vk.make(512, false), bc = vk.make(size_t(T) * O * 4, false);
        P.upload(ba, a.data(), a.size());
        P.upload(bw, w.data(), w.size());
        P.upload(bah, ah.data(), ah.size() * 2);
        P.upload(bwh, wh.data(), wh.size() * 2);
        P.upload(bw8, w8.data(), w8.size());
        P.upload(blut, lut.data(), 512);

        std::printf("\nshape: %u rows x %u outputs, K %u (%.2f x10^9 multiply-accumulates per dispatch)\n", T, O, K, double(T) * O * K / 1e9);
        std::printf("%-16s %-34s %-28s %10s\n", "route", "configuration", "check", "G MAC/s");
        const double macs = double(T) * O * K;
        std::vector<uint8_t> out(size_t(T) * O * 4);

        auto check_and_print = [&](const Variant& v, const std::string& cfg, double best) {
            std::string verdict;
            char buf[128];
            if (v.kind == K_S8BYTES || v.kind == K_S8WORDS || v.kind == K_CM_S8) {
                P.download(bc, out.data(), size_t(T) * O * 4);
                const int32_t* c = reinterpret_cast<const int32_t*>(out.data());
                size_t wrong = 0;
                for (size_t i = 0; i < ref.size(); i++) wrong += c[i] != ref[i];
                std::snprintf(buf, sizeof(buf), wrong ? "WRONG: %zu of %zu sums" : "exact (%zu of %zu sums)", wrong ? wrong : ref.size(), ref.size());
            } else {
                const bool half_out = v.kind == K_CM_F16;
                P.download(bc, out.data(), size_t(T) * O * (half_out ? 2 : 4));
                double worst = 0;
                size_t inexact = 0;
                for (size_t i = 0; i < ref.size(); i++) {
                    float got;
                    if (half_out) got = gvk::f16_to_f32(reinterpret_cast<const uint16_t*>(out.data())[i]);
                    else got = reinterpret_cast<const float*>(out.data())[i];
                    const double want = v.kind == K_F8 ? ref8[i] : ref[i] / 4096.0;
                    const double scale = v.kind == K_F8 ? ref8_rms : 60.0; // rms of the float product on this data is about 60
                    worst = std::max(worst, std::fabs(got - want) / scale);
                    inexact += got != static_cast<float>(want);
                }
                std::snprintf(buf, sizeof(buf), "float: max err %.2e of rms%s", worst, inexact ? "" : ", bit-equal");
            }
            std::printf("%-16s %-34s %-28s %10.2f\n", v.name, cfg.c_str(), buf, macs / best / 1e9);
            std::fflush(stdout);
        };

        // Seconds per dispatch: as many dispatches in one submission as it takes to run for 50 ms.
        auto timed = [&](const gvk::Pipe& p, const gvk::Bind* b, uint32_t nb, uint32_t gx, uint32_t gy) {
            const uint32_t push[3] = {T, O, K};
            double best = 1e30;
            uint32_t n = 1;
            for (uint32_t r = 0; r < P.reps + 1;) {
                vk.wait_all();
                const double t0 = gvk::now();
                for (uint32_t i = 0; i < n; i++) vk.dispatch(p, b, nb, push, sizeof(push), gx, gy);
                vk.wait_all();
                const double dt = gvk::now() - t0;
                if (std::getenv("PROBE_TIMES")) std::printf("  %u dispatches: %.3f ms\n", n, dt * 1e3);
                if (dt < 0.05 && n < 4096) {
                    n *= dt < 0.005 ? 8 : 2;
                    continue;
                }
                if (r) best = std::min(best, dt / n); // the first full-length run warms up
                r++;
            }
            return best;
        };

        for (const Variant& v : variants) {
            if (!only.empty() && std::string(v.name).find(only) == std::string::npos) continue;
            if (!v.coop) {
                const uint32_t shapes[][2] = {{16, 1}, {32, 1}, {8, 8}};
                for (auto& ls : shapes) {
                    char cfg[96];
                    std::snprintf(cfg, sizeof(cfg), "block %ux%u, local %ux%u", v.b0, v.b1, ls[0], ls[1]);
                    try {
                        gvk::Pipe p = vk.pipeline(v.spv, v.bytes, v.kind == K_F8 ? 4 : 3, {{0, ls[0]}, {1, ls[1]}});
                        gvk::Bind b[4];
                        uint32_t nb = 3;
                        const VkDeviceSize W = VK_WHOLE_SIZE;
                        if (v.kind == K_F16) { b[0] = {bah.buf, 0, W}; b[1] = {bwh.buf, 0, W}; }
                        else if (v.kind == K_F8) { b[0] = {bah.buf, 0, W}; b[1] = {bw8.buf, 0, W}; b[3] = {blut.buf, 0, W}; nb = 4; }
                        else { b[0] = {ba.buf, 0, W}; b[1] = {bw.buf, 0, W}; }
                        b[2] = {bc.buf, 0, W};
                        vk.fill(bc.buf, 0, bc.size);
                        const uint32_t gx = (O / v.b1 + ls[0] - 1) / ls[0], gy = (T / v.b0 + ls[1] - 1) / ls[1];
                        const double best = timed(p, b, nb, gx, gy);
                        check_and_print(v, cfg, best);
                        vk.wait_all();
                        vk.destroy(p);
                    } catch (const std::exception& e) {
                        std::printf("%-16s %-34s %s\n", v.name, cfg, e.what());
                        if (std::string(e.what()).find("VkResult -4") != std::string::npos) throw; // device lost: stop
                    }
                }
                continue;
            }
            if (!vk.has_coop) {
                std::printf("%-16s cooperative matrix not available\n", v.name);
                continue;
            }
            const VkComponentTypeKHR at = v.kind == K_CM_S8 ? VK_COMPONENT_TYPE_SINT8_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;
            const VkComponentTypeKHR ct = v.kind == K_CM_S8 ? VK_COMPONENT_TYPE_SINT32_KHR : v.kind == K_CM_F16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
            bool any = false;
            for (auto& c : vk.coop) {
                if (c.a != at || c.b != at || c.c != ct || c.result != ct || c.scope != VK_SCOPE_SUBGROUP_KHR) continue;
                any = true;
                for (uint32_t sg = vk.sgprops.minSubgroupSize; sg && sg <= vk.sgprops.maxSubgroupSize; sg *= 2) {
                    char cfg[96];
                    std::snprintf(cfg, sizeof(cfg), "M%u N%u K%u x%ux%u, subgroup %u", c.m, c.n, c.k, v.b0, v.b1, sg);
                    if (T % (c.m * v.b0) || O % (c.n * v.b1) || K % c.k) {
                        std::printf("%-16s %-34s shape not a multiple of the tile\n", v.name, cfg);
                        continue;
                    }
                    try {
                        gvk::Pipe p = vk.pipeline(v.spv, v.bytes, 3, {{0, sg}, {1, c.m}, {2, c.n}, {3, c.k}}, sg, true);
                        const VkDeviceSize W = VK_WHOLE_SIZE;
                        gvk::Bind b[3] = {{v.kind == K_CM_S8 ? ba.buf : bah.buf, 0, W}, {v.kind == K_CM_S8 ? bw.buf : bwh.buf, 0, W}, {bc.buf, 0, W}};
                        vk.fill(bc.buf, 0, bc.size);
                        const double best = timed(p, b, 3, O / (c.n * v.b1), T / (c.m * v.b0));
                        check_and_print(v, cfg, best);
                        vk.wait_all();
                        vk.destroy(p);
                    } catch (const std::exception& e) {
                        std::printf("%-16s %-34s %s\n", v.name, cfg, e.what());
                        if (std::string(e.what()).find("VkResult -4") != std::string::npos) throw;
                    }
                }
            }
            if (!any) std::printf("%-16s no %s x %s -> %s combination in the driver's list\n", v.name, gvk::component_name(at), gvk::component_name(at), gvk::component_name(ct));
        }
        vk.wait_all();
        for (gvk::Buf* b : {&ba, &bw, &bah, &bwh, &bw8, &blut, &bc, &P.stage}) vk.destroy(*b);
        vk.close();
    } catch (const std::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
