// What ../cpu/glint_cpu.cpp asks of an offload unit, answered with the RK3588's NPU (rocket_npu.hpp).
#pragma once
#include "../glint_float8.h"
#include "neon_ops.hpp"
#include "rocket_npu.hpp"

#define GLINT_BACKEND_NAME "rockchip"
#define GLINT_BACKEND_FLAGS 0 // no reference: a float sum differs in its last digits between the NPU and the CPU, and the row count decides which runs

struct glint_offload {
    using Held = rocket::Held;

    // npu-rows=N: products of fewer rows stay on the CPU (default: where the NPU overtakes two A76 cores, see worth()). npu=off: all of them do (to compare the two in one library).
    bool option(const std::string& key, const std::string& value) {
        if (key == "npu" && (value == "on" || value == "off")) off = value == "off";
        else if (key == "twice" && std::atoi(value.c_str()) >= 0) twice = static_cast<int64_t>(std::atoi(value.c_str())) << 20;
        else if (key == "int4" && (value == "on" || value == "off")) int4 = value == "on";
        else if (key == "fast" && (value == "on" || value == "off")) fast = value == "on";
        else if (key == "npu-rows" && std::atoi(value.c_str()) > 0) rows = static_cast<uint32_t>(std::atoi(value.c_str()));
        else return false;
        return true;
    }
    const char* options() const { return ", npu=on|off, npu-rows=N, twice=MiB, int4=on|off, fast=on|off"; }
    bool open(std::string* why) {
        if (off) return true;
        npu = rocket::Npu::open(why);
        if (!npu) *why += " (npu=off runs everything on the CPU, as the cpu backend does)";
        for (int c = 0; c < 256; c++) {
            e4m3[c] = half(glf::e4m3_value(static_cast<uint8_t>(c)));
            for (int m = 0; m < 16; m++) nvfp4[c][m] = half(glf::e2m1_value(static_cast<uint8_t>(m)) * glf::e4m3_value(static_cast<uint8_t>(c)));
        }
        return npu != nullptr;
    }
    std::string describe() const { return !npu ? "; NPU off" : npu->usable() ? "; NPU RK3588, 3 cores" : "; " + npu->note; }

    Held* hold(const int8_t* codes, const uint16_t* half, uint64_t O, uint64_t K, uint32_t bits) {
        if (!npu) return nullptr;
        if (Held* h = codes && bits == 4 && int4 ? npu->hold4(codes, O, K) : nullptr) return h;
        return codes ? npu->hold(rocket::I8, codes, O, K) : npu->hold(rocket::F16, half, O, K);
    }
    void free(Held* h) { npu->free(h); }

    // The weights lie in the NPU's memory only, or a 2B model would not fit a small board. One that a small product needs is
    // read back, and stays, while there is room for it (twice=MiB); beyond that small products run on the NPU too, more slowly.
    bool alone(const Held* h) const { return h->only = true; }
    bool read(const Held* h, uint64_t O, uint64_t K, int8_t* codes, uint16_t* half) {
        if (!(codes ? npu->read(h, O, K, codes) : npu->read(h, O, K, half))) return false;
        twice -= static_cast<int64_t>(h->bytes());
        h->only = false;
        return true;
    }

    // Both float activation formats are exact as fp16, and so are the weights; those sums are float32.
    template <class Codes>
    bool gemm(const Held* h, const Codes* a, const float* scale, uint64_t O, int threads, float* out) {
        if (!worth(h, a->rows)) return false;
        const float* step = a->step.data();
        if (h->type == rocket::I4)
            return gemm4(h, a, O, threads, [=](uint64_t t, uint64_t o, int32x4_t s, uint64_t n) {
                put(vcvtq_f64_s64(vmovl_s32(vget_low_s32(s))), vcvtq_f64_s64(vmovl_high_s32(s)), step[t], scale + o, n, out + t * O + o);
            });
        if (h->type == rocket::I8)
            return npu->run<int8_t, int32_t>(h, a->rows, O, threads, bytes(a), [=](uint64_t t, uint64_t o, const int32_t* sum, uint64_t n) {
                const int32x4_t s = vld1q_s32(sum);
                put(vcvtq_f64_s64(vmovl_s32(vget_low_s32(s))), vcvtq_f64_s64(vmovl_high_s32(s)), step[t], scale + o, n, out + t * O + o);
            });
        const uint64_t K = a->cols;
        const auto line = [=](uint64_t t, uint16_t* to) {
            const uint8_t* c = reinterpret_cast<const uint8_t*>(&a->codes[t * a->width]);
            if (a->bits == GLINT_CODES_NVFP4)
                for (uint64_t k = 0; k < K; k++) to[k] = nvfp4[c[K + k / glf::NVFP4_BLOCK]][c[k]];
            else
                for (uint64_t k = 0; k < K; k++) to[k] = e4m3[c[k]];
        };
        return npu->run<uint16_t, float>(h, a->rows, O, threads, line, [=](uint64_t t, uint64_t o, const float* sum, uint64_t n) {
            const float32x4_t s = vld1q_f32(sum);
            put(vcvt_f64_f32(vget_low_f32(s)), vcvt_high_f64_f32(s), step[t], scale + o, n, out + t * O + o);
        });
    }
    template <class Codes>
    bool gemm_i32(const Held* h, const Codes* a, uint64_t O, int threads, int32_t* out) {
        if (!worth(h, a->rows)) return false;
        if (h->type == rocket::I4)
            return gemm4(h, a, O, threads, [=](uint64_t t, uint64_t o, int32x4_t s, uint64_t n) {
                int32_t four[4];
                vst1q_s32(four, s);
                std::memcpy(out + t * O + o, four, n * 4);
            });
        return npu->run<int8_t, int32_t>(h, a->rows, O, threads, bytes(a), [=](uint64_t t, uint64_t o, const int32_t* sum, uint64_t n) { std::memcpy(out + t * O + o, sum, n * 4); });
    }

    /* The float work in between, in NEON. fast=off leaves it to the CPU backend's plain loops. */
    bool attention(int threads, const float* qkv, uint64_t T, uint64_t D, uint64_t H, uint64_t Hk, const float* gate, const glint_mask* mask, uint64_t q0, uint64_t nq, float* out) {
        if (!fast) return false;
        neon::attention(threads, qkv, T, D, H, Hk, gate, mask, q0, nq, out);
        return true;
    }
    bool quantize(int threads, const float* x, uint64_t T, uint64_t d, uint32_t bits, const float* signs, float alpha, int8_t* codes, float* step) {
        const bool whole = bits == 8 || bits == 4;
        if (!fast || (!whole && bits != GLINT_CODES_E4M3)) return false;
#pragma omp parallel num_threads(threads) if (T > 4)
        {
            std::vector<float> tmp(whole ? d : 0);
#pragma omp for
            for (int64_t t = 0; t < static_cast<int64_t>(T); t++)
                step[t] = whole ? neon::quantize(x + t * d, signs, d, alpha, bits, tmp.data(), codes + t * d) : neon::quantize_e4m3(x + t * d, d, codes + t * d);
        }
        return true;
    }
    bool activate(int threads, uint32_t kind, const float* x, const float* bias, uint64_t T, uint64_t d, uint64_t n, float* out) {
        if (!fast || (kind != GLINT_ACT_GEGLU && kind != GLINT_ACT_GELU)) return false;
#pragma omp parallel for num_threads(threads) if (T > 8)
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) neon::activate(kind, x + t * d, bias, n, out + t * n);
        return true;
    }
    bool swiglu(int threads, const float* ab, uint64_t T, uint64_t n, float* out) {
        if (!fast) return false;
#pragma omp parallel for num_threads(threads) if (T > 8)
        for (int64_t t = 0; t < static_cast<int64_t>(T); t++) neon::swiglu(ab + t * 2 * n, ab + t * 2 * n + n, n, out + t * n);
        return true;
    }

private:
    // 4-bit weights as int4 x int4. An 8-bit code is 16 h + l + 8 with h and l both in -8..7: two rows a token, and
    // the sum is 16 of the first + the second + 8 x the sum of the kernel. A 4-bit code is one row.
    template <class Codes, class Sink>
    bool gemm4(const Held* h, const Codes* a, uint64_t O, int threads, Sink sink) {
        const uint64_t R = a->rows, K = a->cols;
        const bool two = a->bits != 4;
        std::vector<int32_t> total(h->next ? R * O : 0); // of the pieces
        uint64_t k0 = 0;
        for (const Held* p = h; p; k0 += p->K, p = p->next.get()) {
            const uint64_t n = std::min<uint64_t>(p->K, K - k0);
            const auto row = [=](uint64_t t, uint8_t* to) {
                const int8_t* c = &a->codes[(two ? t / 2 : t) * K + k0];
                for (uint64_t k = 0; k < p->K; k += 32) {
                    int8_t pad[32];
                    if (n - k < 32) std::memset(pad, 0, 32), std::memcpy(pad, c + k, n - k);
                    const int8x16x2_t v = vld2q_s8(n - k < 32 ? pad : c + k); // the even ones, the odd ones
                    uint8x16_t e = vreinterpretq_u8_s8(v.val[0]), o = vreinterpretq_u8_s8(v.val[1]);
                    if (two && t % 2 == 0) e = vshrq_n_u8(e, 4), o = vshrq_n_u8(o, 4);
                    else if (two) e = veorq_u8(e, vdupq_n_u8(8)), o = veorq_u8(o, vdupq_n_u8(8));
                    vst1q_u8(to + k / 2, vsliq_n_u8(vandq_u8(e, vdupq_n_u8(15)), o, 4));
                }
            };
            const bool last = !p->next;
            const auto four = [&](uint64_t t, uint64_t o, int32x4_t s, uint64_t n4) {
                if (h->next) {
                    int32_t part[4], *to = &total[t * O + o];
                    vst1q_s32(part, s);
                    for (uint64_t i = 0; i < n4; i++) part[i] = to[i] += part[i];
                    if (last) sink(t, o, vld1q_s32(part), n4); // of a short last group, only n4 of them are read
                } else sink(t, o, s, n4);
            };
            const bool ok = npu->run<uint8_t, int16_t>(p, two ? R * 2 : R, O, threads, row, [&](uint64_t t, uint64_t o, const int16_t* s, uint64_t n8) {
                const int16x8_t x = vld1q_s16(s);
                int32x4_t lo = vmovl_s16(vget_low_s16(x)), hi = vmovl_high_s16(x);
                if (two) {
                    const int16x8_t y = vld1q_s16(s + 8);
                    lo = vaddw_s16(vshlq_n_s32(lo, 4), vget_low_s16(y)), hi = vaddw_high_s16(vshlq_n_s32(hi, 4), y);
                    if (last) {
                        int32_t add[8] = {0};
                        std::memcpy(add, &h->eight[o], n8 * 4);
                        lo = vaddq_s32(lo, vld1q_s32(add)), hi = vaddq_s32(hi, vld1q_s32(add + 4));
                    }
                }
                four(t, o, lo, std::min<uint64_t>(4, n8));
                if (n8 > 4) four(t, o + 4, hi, n8 - 4);
            }, two ? 2 : 1);
            if (!ok) return false; // nothing of the last piece was handed out
        }
        return true;
    }

    // The NPU reads the whole weight for every product, however few the rows. Measured at its idle clock of 200 MHz against two
    // A76 cores, weights of 1024 x 1024 to 4096 x 1024: level at 12 rows for int8 (60 x10^9 products a second on the CPU), at 1 to 2 for
    // the floats (10 x10^9), and a small product never repays the 70 us a job takes.
    bool worth(const Held* h, uint64_t R) const {
        if (h->only && twice < static_cast<int64_t>(h->bytes())) return true;
        if (rows) return R >= rows;
        const uint64_t products = R * h->bytes() * (h->type == rocket::I4 ? 2 : 1) / (h->type == rocket::F16 ? 2 : 1);
        return h->type != rocket::F16 ? R >= 12 && products >= 4000000 : R >= 2 && products >= 700000;
    }
    std::unique_ptr<rocket::Npu> npu;
    bool off = false, fast = true, int4 = false;
    uint32_t rows = 0;
    int64_t twice = 256ll << 20;
    uint16_t e4m3[256], nvfp4[256][16];
    template <class Codes>
    static auto bytes(const Codes* a) {
        return [a](uint64_t t, int8_t* to) { std::memcpy(to, &a->codes[t * a->cols], a->cols); };
    }
    // Four sums scaled in float64 and rounded once, as the CPU backend does it: the same bits for the same sums.
    static void put(float64x2_t lo, float64x2_t hi, float step, const float* scale, uint64_t n, float* out) {
        float four[4];
        if (n < 4) std::memset(four, 0, sizeof(four)), std::memcpy(four, scale, n * 4);
        const float32x4_t by = vld1q_f32(n < 4 ? four : scale);
        lo = vmulq_f64(vmulq_n_f64(lo, step), vcvt_f64_f32(vget_low_f32(by)));
        hi = vmulq_f64(vmulq_n_f64(hi, step), vcvt_high_f64_f32(by));
        const float32x4_t r = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);
        if (n == 4) return vst1q_f32(out, r);
        vst1q_f32(four, r);
        std::memcpy(out, four, n * 4);
    }
    static uint16_t half(float v) {
        uint16_t h;
        vst1_lane_u16(&h, vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(v))), 0);
        return h;
    }
};
