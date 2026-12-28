// A matrix product on the RK3588's NPU, as one register program: A[M, K] x W[N, K]^T written as a 1x1 convolution whose
// raw sums come back: int32 for int8 x int8 and int16 for int4 x int4 (both exact), float32 for float16 x float16. C and C++; used by the backend
// (rocket_npu.hpp) and by the probe (../probe/rocket/npu_matmul.c), so what was probed is what runs.
//
// Sources. Registers (names, offsets, fields; the names are in the comments below): Mesa,
// src/gallium/drivers/rocket/registers.xml, and the order Mesa's rkt_regcmd.c writes them in; both MIT. The structures
// and numbers of the ioctls: Linux, include/uapi/drm/rocket_accel.h, MIT. That the block can return unrounded sums is
// known from the type list of Rockchip's rknn_matmul_api.h; how (every stage behind the multiplier bypassed, output
// precision 4, 5 or 1) was found with the probe, and so was the code for int4, which none of them gives. No code is copied from any of them.
//
// Shapes: K a multiple of 32; N a multiple of 32 (int8), 64 (int4) or 16 (float16). Other counts of kernels stall the block until the
// driver resets it, so program() refuses them. Input rows and kernels of one program share the 384 KiB convolution
// buffer. An int32 sum cannot wrap: it would need K = 131072, and one kernel group of 32 fits only up to K = 11264.
// An int16 sum of int4 codes can: the caller sees to it that 8 x the sum of a kernel's absolute codes stays below 32768.
//
// Layouts, x in units of an element:  input  [K / C][M][C], C = 16 (int8), 32 (int4), 8 (float16)
//                                     weight [N / G][K / 32][G][32], G = 32, 64, 16     output [N / S][M][S], S = 4, 8, 4
// Of two int4 codes in a byte the first is the low half.
#pragma once
#include <stdint.h>
#include <sys/ioctl.h>

struct rocket_create_bo { uint32_t size, handle; uint64_t dma_address, offset; };
struct rocket_prep_bo { uint32_t handle, reserved; int64_t timeout_ns; };
struct rocket_fini_bo { uint32_t handle, reserved; };
struct rocket_task { uint32_t regcmd, regcmd_count; };
struct rocket_job { uint64_t tasks, in_bo_handles, out_bo_handles; uint32_t task_count, task_struct_size, in_bo_handle_count, out_bo_handle_count; };
struct rocket_submit { uint64_t jobs; uint32_t job_count, job_struct_size; uint64_t reserved; };
#define CREATE_BO _IOWR('d', 0x40, struct rocket_create_bo)
#define SUBMIT _IOW('d', 0x41, struct rocket_submit)
#define PREP_BO _IOW('d', 0x42, struct rocket_prep_bo)
#define FINI_BO _IOW('d', 0x43, struct rocket_fini_bo)

enum { ROCKET_REGS = 160 }; // room a program needs, in 64-bit words
enum { I8 = 0, I16 = 1, F16 = 2, I32 = 4, F32 = 5, I4 = 6 }; // the block's precision codes
enum { CNA = 0x201, CORE = 0x801, DPU = 0x1001, PC = 0x101 };
#define BANK 32768u // the convolution buffer: 12 banks of 32 KiB, shared by input rows and weights
#define BANKS 12u

typedef struct { uint64_t* r; int n; } Cmd;
static inline void put(Cmd* c, uint32_t target, uint32_t reg, uint32_t v) { c->r[c->n++] = (uint64_t)target << 48 | (uint64_t)v << 16 | reg; }

static inline uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static inline uint32_t span(int type, uint32_t n) { return type == I4 ? n / 2 : type == F16 ? n * 2 : n; } // bytes of n elements, n even
static inline uint32_t entry_bytes(int type, uint32_t K) { return up(span(type, K), 64) * 64; } // a row in the convolution buffer: whole 64-byte entries
static inline uint32_t group(int type) { return type == I4 ? 64 : type == F16 ? 16 : 32; }               // kernels that go together
static inline uint32_t sum_bytes(int type) { return type == I4 ? 2 : 4; }
static inline int banks_for(int type, uint32_t M, uint32_t K, uint32_t N, uint32_t* data) {
    *data = up(M * entry_bytes(type, K), BANK);
    return *data < BANKS && up(N * span(type, K), BANK) <= BANKS - *data;
}

// A[M, K] as an image of width 1, height M and K channels; W[N, K] as N kernels of 1x1xK. `data`: the banks given to the
// rows, at least those M rows need; the kernels get the others. `keep`: what already lies in the buffer,
// left there by the task before in the same job, which must have had the same `data` and the same M and K: KEEP_KERNELS (as
// Mesa's driver does it) or KEEP_ROWS (Mesa names the bit, DATA_REUSE, and does not use it; the probe's `snake` proves it).
// Returns the count of register words, or -1 for a shape that is not to be run.
enum { KEEP_ROWS = 1, KEEP_KERNELS = 2 }; // bits 12 and 13 of CBUF_CON0
static inline int program(uint64_t* at, int type, uint32_t M, uint32_t K, uint32_t N, uint32_t data, int keep, uint32_t in, uint32_t weights, uint32_t out) {
    Cmd c = {at, 0};
    const uint32_t row = span(type, K), sums = type == I8 ? I32 : type == I4 ? I16 : F32, w = type == F16 ? 3 : 7;
    uint32_t least;
    if (!M || !K || !N || K % 32 || N % group(type) || !banks_for(type, M, K, N, &least) || data < least || data >= BANKS || up(N * row, BANK) > BANKS - data) return -1;
    put(&c, DPU, 0x4004, 0xe);                                      // S_POINTER: ping-pong
    put(&c, CNA, 0x100c, (uint32_t)type << 7 | (uint32_t)type << 4); // CONV_CON1: precisions, direct convolution
    put(&c, CNA, 0x1010, (M + 1 > 1023 ? 1023 : M + 1) << 4);       // CONV_CON2: rows fetched before starting
    put(&c, CNA, 0x1014, 1 << 3 | 1);                               // CONV_CON3: strides
    put(&c, CNA, 0x1020, 1 << 16 | M);                              // DATA_SIZE0..3
    put(&c, CNA, 0x1024, (K - 1) << 16 | K);
    put(&c, CNA, 0x1028, 1);
    put(&c, CNA, 0x102c, M);
    put(&c, CNA, 0x1030, N * row);                                // WEIGHT_SIZE0..2
    put(&c, CNA, 0x1034, row);
    put(&c, CNA, 0x1038, 1 << 24 | 1 << 16 | N);
    put(&c, CNA, 0x1040, (uint32_t)keep << 12 | (BANKS - data) << 4 | data); // CBUF_CON0
    put(&c, CNA, 0x1044, up(row, 64));                            // CBUF_CON1: 64-byte entries a row
    put(&c, CNA, 0x104c, 1 << 3 | 1 << 1 | 1);                      // CVT_CON0: signed, no conversion
    for (uint32_t r = 0x1050; r <= 0x105c; r += 4) put(&c, CNA, r, 1 << 16);
    put(&c, CNA, 0x1060, 0), put(&c, CNA, 0x1064, 0), put(&c, CNA, 0x1068, 0);
    put(&c, CNA, 0x1070, in);
    put(&c, CNA, 0x1074, 0);
    put(&c, CNA, 0x1078, 15 << 16 | 15);                            // DMA_CON0..2: bursts, line and surface strides
    put(&c, CNA, 0x107c, 4);
    put(&c, CNA, 0x1080, (M - 4) & 0xfffffff);                      // rows are read four at a time: negative under four
    put(&c, CNA, 0x1084, 1 << 16 | M);
    put(&c, CNA, 0x1088, K);
    put(&c, CNA, 0x1100, 0), put(&c, CNA, 0x1104, 0);
    put(&c, CNA, 0x1110, weights);
    for (uint32_t r = 0x1140; r <= 0x117c; r += 4) put(&c, CNA, r, 0);
    put(&c, CNA, 0x1180, 0), put(&c, CNA, 0x1184, 0);
    put(&c, CORE, 0x3010, (uint32_t)type << 8 | (type == F16));     // MISC_CFG
    put(&c, CORE, 0x3014, (M - 1) << 16);
    put(&c, CORE, 0x3018, N - 1);
    put(&c, CORE, 0x301c, 0), put(&c, CORE, 0x3030, 0);             // no truncation of the accumulator
    put(&c, DPU, 0x400c, 15 << 5 | 2 << 1);                         // FEATURE_MODE_CFG: output to memory
    put(&c, DPU, 0x4010, sums << 29 | (uint32_t)type << 26 | (uint32_t)type);
    put(&c, DPU, 0x4014, 0);
    put(&c, DPU, 0x4020, out);
    put(&c, DPU, 0x4024, M << 4);
    put(&c, DPU, 0x4030, 0), put(&c, DPU, 0x4034, M - 1), put(&c, DPU, 0x4038, 0);
    put(&c, DPU, 0x403c, (N - 1) << 16 | (N - 1));
    put(&c, DPU, 0x4040, 0x53);                                     // BS_CFG: bypassed
    put(&c, DPU, 0x4044, 0), put(&c, DPU, 0x4048, 0), put(&c, DPU, 0x404c, 0);
    put(&c, DPU, 0x4050, w << 8 | w << 5 | w << 2 | 2);
    put(&c, DPU, 0x4054, 0);
    put(&c, DPU, 0x4058, N - 1), put(&c, DPU, 0x405c, (M - 1) << 16);
    put(&c, DPU, 0x4060, 0x53);                                     // BN_CFG: bypassed
    put(&c, DPU, 0x4064, 0), put(&c, DPU, 0x4068, 0), put(&c, DPU, 0x406c, 0);
    put(&c, DPU, 0x4070, 0x383);                                    // EW_CFG: bypassed
    put(&c, DPU, 0x4074, 0), put(&c, DPU, 0x4078, 1), put(&c, DPU, 0x407c, 0);
    put(&c, DPU, 0x4080, 0), put(&c, DPU, 0x4084, 1), put(&c, DPU, 0x4088, 0); // OUT_CVT: times one
    for (uint32_t r = 0x4090; r <= 0x40ac; r += 4) put(&c, DPU, r, 0);
    put(&c, DPU, 0x40c0, (type == F16 ? 4 : 8) * M << 4);            // SURFACE_ADD
    put(&c, DPU, 0x40c4, 0);
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) put(&c, DPU, r, 0);
    c.r[c.n++] = 0;
    put(&c, PC, 0x14, 0);
    c.r[c.n++] = 0x0041000000000000ull;
    put(&c, 0x81, 0x8, 0xd);                                        // start CNA, CORE and DPU
    return c.n;
}
