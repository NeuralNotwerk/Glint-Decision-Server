// What the RK3588's NPU computes, asked through the mainline `rocket` driver with no library in between: a matrix
// product written as a 1x1 convolution, its int32 sums read back raw and compared with the CPU's.
//
//   aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+dotprod+fp16 -o npu_matmul npu_matmul.c -lpthread -lm
//   npu_matmul first                       one 4 x 64 x 32 product, then stop
//   npu_matmul exact TYPE                  shapes and extreme codes; TYPE: i8 (int8 x int8 -> int32), f16 (-> float32)
//   npu_matmul rate TYPE M K N CORES S [T]   time for S seconds, T products a job (default 1)
//
// Needs read-write access to /dev/accel/accel0 (group `render`), nothing else. All buffers of a job lie in one mapping with
// wide margins, checked after every job: a wrong stride writes into a margin and is seen, and faults nothing.
//
// Register names, offsets and fields: Mesa, src/gallium/drivers/rocket/registers.xml (MIT). Structures of the four ioctls:
// Linux, include/uapi/drm/rocket_accel.h (MIT). That the block returns int32 and float32 sums when every stage behind the
// multiplier is bypassed is known from the types in Rockchip's rknn_matmul_api.h.
#define _GNU_SOURCE
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct create_bo { uint32_t size, handle; uint64_t dma_address, offset; };
struct prep_bo { uint32_t handle, reserved; int64_t timeout_ns; };
struct fini_bo { uint32_t handle, reserved; };
struct task { uint32_t regcmd, regcmd_count; };
struct job { uint64_t tasks, in_bo_handles, out_bo_handles; uint32_t task_count, task_struct_size, in_bo_handle_count, out_bo_handle_count; };
struct submit { uint64_t jobs; uint32_t job_count, job_struct_size; uint64_t reserved; };
#define CREATE_BO _IOWR('d', 0x40, struct create_bo)
#define SUBMIT _IOW('d', 0x41, struct submit)
#define PREP_BO _IOW('d', 0x42, struct prep_bo)
#define FINI_BO _IOW('d', 0x43, struct fini_bo)

enum { I8 = 0, F16 = 2, I32 = 4, F32 = 5 }; // the block's precision codes
enum { CNA = 0x201, CORE = 0x801, DPU = 0x1001, PC = 0x101 };
#define BANK 32768u // the convolution buffer: 12 banks of 32 KiB, shared by input rows and weights
#define BANKS 12u

typedef struct { uint64_t* r; int n; } Cmd;
static void put(Cmd* c, uint32_t target, uint32_t reg, uint32_t v) { c->r[c->n++] = (uint64_t)target << 48 | (uint64_t)v << 16 | reg; }

static uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static int banks_for(int type, uint32_t M, uint32_t K, uint32_t N, uint32_t* data) {
    const uint32_t b = type == I8 ? 1 : 2;
    *data = up(M * K * b, BANK);
    return *data < BANKS && up(K * N * b, BANK) <= BANKS - *data;
}

// A[M, K] as an image of width 1, height M and K channels; W[N, K] as N kernels of 1x1xK.
static int program(uint64_t* at, int type, uint32_t M, uint32_t K, uint32_t N, uint32_t in, uint32_t weights, uint32_t out) {
    Cmd c = {at, 0};
    const uint32_t b = type == I8 ? 1 : 2, sums = type == I8 ? I32 : F32, w = type == I8 ? 7 : 3;
    uint32_t data;
    if (!banks_for(type, M, K, N, &data)) return -1;
    put(&c, DPU, 0x4004, 0xe);                                      // S_POINTER: ping-pong
    put(&c, CNA, 0x100c, (uint32_t)type << 7 | (uint32_t)type << 4); // CONV_CON1: precisions, direct convolution
    put(&c, CNA, 0x1010, (M + 1 > 1023 ? 1023 : M + 1) << 4);       // CONV_CON2: rows fetched before starting
    put(&c, CNA, 0x1014, 1 << 3 | 1);                               // CONV_CON3: strides
    put(&c, CNA, 0x1020, 1 << 16 | M);                              // DATA_SIZE0..3
    put(&c, CNA, 0x1024, (K - 1) << 16 | K);
    put(&c, CNA, 0x1028, 1);
    put(&c, CNA, 0x102c, M);
    put(&c, CNA, 0x1030, K * N * b);                                // WEIGHT_SIZE0..2
    put(&c, CNA, 0x1034, K * b);
    put(&c, CNA, 0x1038, 1 << 24 | 1 << 16 | N);
    put(&c, CNA, 0x1040, (BANKS - data) << 4 | data);               // CBUF_CON0
    put(&c, CNA, 0x1044, up(K * b, 64));                            // CBUF_CON1: 64-byte entries a row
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
    put(&c, DPU, 0x40c0, (type == I8 ? 8 : 4) * M << 4);            // SURFACE_ADD
    put(&c, DPU, 0x40c4, 0);
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) put(&c, DPU, r, 0);
    c.r[c.n++] = 0;
    put(&c, PC, 0x14, 0);
    c.r[c.n++] = 0x0041000000000000ull;
    put(&c, 0x81, 0x8, 0xd);                                        // start CNA, CORE and DPU
    return c.n;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint32_t MARGIN = 1u << 20;
#define FILL 0xa5
typedef struct {
    int fd, type, regs;
    uint32_t M, K, N, handle, size, in, w, out, out_bytes;
    uint64_t dma;
    uint8_t* p;
    int8_t *a, *b;
    float *fa, *fb;
} Job;

static int cpu_own(Job* j) {
    struct prep_bo p = {j->handle, 0, (int64_t)((now() + 3.0) * 1e9)};
    return ioctl(j->fd, PREP_BO, &p) ? -errno : 0;
}
static int npu_own(Job* j) { struct fini_bo f = {j->handle, 0}; return ioctl(j->fd, FINI_BO, &f) ? -errno : 0; }

static int open_job(Job* j, int type, uint32_t M, uint32_t K, uint32_t N) {
    memset(j, 0, sizeof *j);
    j->type = type, j->M = M, j->K = K, j->N = N;
    const uint32_t b = type == I8 ? 1 : 2;
    uint32_t data;
    if (K % 32 || N % (type == I8 ? 32 : 16)) return printf("K must be a multiple of 32, N of 32 (int8) or 16 (float16): other counts of kernels stall the block until the driver resets it\n"), -1;
    if (!banks_for(type, M, K, N, &data)) return printf("%u x %u x %u does not fit the convolution buffer\n", M, K, N), -1;
    j->in = MARGIN;
    j->w = j->in + up(M * K * b, 4096) * 4096 + MARGIN;
    j->out = j->w + up(K * N * b, 4096) * 4096 + MARGIN;
    j->out_bytes = M * N * 4;
    j->size = j->out + up(j->out_bytes, 4096) * 4096 + 8 * j->out_bytes + MARGIN;
    j->size = up(j->size, 4096) * 4096;
    if ((j->fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC)) < 0) return perror("/dev/accel/accel0"), -1;
    struct create_bo c = {.size = j->size};
    if (ioctl(j->fd, CREATE_BO, &c)) return perror("CREATE_BO"), -1;
    j->handle = c.handle, j->dma = c.dma_address;
    if (c.dma_address + j->size > 0xffffffffull) return puts("mapping above 4 GiB"), -1;
    j->p = mmap(NULL, j->size, PROT_READ | PROT_WRITE, MAP_SHARED, j->fd, (off_t)c.offset);
    if (j->p == MAP_FAILED) return perror("mmap"), -1;
    j->a = malloc((size_t)M * K), j->b = malloc((size_t)N * K);
    j->fa = malloc(sizeof(float) * M * K), j->fb = malloc(sizeof(float) * N * K);
    return 0;
}
static void close_job(Job* j) { munmap(j->p, j->size); close(j->fd); free(j->a), free(j->b), free(j->fa), free(j->fb); }

static uint64_t seed = 88172645463325252ull;
static uint32_t rnd(void) { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return (uint32_t)(seed >> 32); }

// pattern 0 random; 1 -128 x -128; 2 -128 x 127; 3 127 x 127; 4 random at ends of the range
static int fill(Job* j, int pattern) {
    if (cpu_own(j)) return -1;
    memset(j->p, FILL, j->size);
    const uint32_t M = j->M, K = j->K, N = j->N;
    if (j->type == I8) {
        for (uint32_t i = 0; i < M * K; i++) j->a[i] = pattern == 0 ? (int8_t)rnd() : pattern <= 2 ? -128 : pattern == 3 ? 127 : (rnd() & 1 ? 127 : -128);
        for (uint32_t i = 0; i < N * K; i++) j->b[i] = pattern == 0 ? (int8_t)rnd() : pattern == 1 ? -128 : pattern <= 3 ? 127 : (rnd() & 1 ? 127 : -128);
        int8_t* in = (int8_t*)j->p + j->in; // 16 channels, then the next row; then the next 16 channels
        for (uint32_t m = 0; m < M; m++) for (uint32_t k = 0; k < K; k++) in[(k / 16) * M * 16 + m * 16 + k % 16] = j->a[m * K + k];
        int8_t* w = (int8_t*)j->p + j->w;   // 32 kernels at a time: 32 channels of each, then the next 32 channels
        for (uint32_t n = 0; n < N; n++) for (uint32_t k = 0; k < K; k++) w[(n / 32) * 32 * K + (k / 32) * 1024 + (n % 32) * 32 + k % 32] = j->b[n * K + k];
    } else {
        for (uint32_t i = 0; i < M * K; i++) j->fa[i] = vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(((int32_t)rnd()) * 0x1p-30f))), 0);
        for (uint32_t i = 0; i < N * K; i++) j->fb[i] = vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(((int32_t)rnd()) * 0x1p-32f))), 0);
        float16_t* in = (float16_t*)(j->p + j->in);
        for (uint32_t m = 0; m < M; m++) for (uint32_t k = 0; k < K; k++) in[(k / 8) * M * 8 + m * 8 + k % 8] = (float16_t)j->fa[m * K + k];
        float16_t* w = (float16_t*)(j->p + j->w);
        for (uint32_t n = 0; n < N; n++) for (uint32_t k = 0; k < K; k++) w[(n / 16) * 16 * K + (k / 32) * 512 + (n % 16) * 32 + k % 32] = (float16_t)j->fb[n * K + k];
    }
    j->regs = program((uint64_t*)j->p, j->type, M, K, N, (uint32_t)j->dma + j->in, (uint32_t)j->dma + j->w, (uint32_t)j->dma + j->out);
    return j->regs < 0 ? -1 : npu_own(j);
}

static int batch = 1; // the same product so many times in one job
static int go(Job* j) {
    struct task t[64];
    for (int i = 0; i < batch; i++) t[i] = (struct task){(uint32_t)j->dma, (uint32_t)j->regs};
    struct job b = {.tasks = (uintptr_t)t, .out_bo_handles = (uintptr_t)&j->handle, .task_count = (uint32_t)batch, .task_struct_size = sizeof t[0], .out_bo_handle_count = 1};
    struct submit s = {(uintptr_t)&b, 1, sizeof b, 0};
    return ioctl(j->fd, SUBMIT, &s) ? -errno : 0;
}

// 0: every sum right and every margin untouched
static int check(Job* j, const char* what) {
    const uint32_t M = j->M, K = j->K, N = j->N;
    uint64_t wrong = 0, dirty = 0;
    double worst = 0;
    int shown = 0;
    if (j->type == I8) {
        const int32_t* o = (const int32_t*)(j->p + j->out);
        for (uint32_t m = 0; m < M; m++) for (uint32_t n = 0; n < N; n++) {
            int32_t s = 0;
            for (uint32_t k = 0; k < K; k++) s += (int32_t)j->a[m * K + k] * j->b[n * K + k];
            const int32_t g = o[(n / 4) * M * 4 + m * 4 + n % 4];
            if (g != s) { wrong++; if (shown++ < 4) printf("   m %u n %u: %d, should be %d\n", m, n, g, s); }
        }
    } else {
        const float* o = (const float*)(j->p + j->out);
        for (uint32_t m = 0; m < M; m++) for (uint32_t n = 0; n < N; n++) {
            double s = 0, size = 0;
            for (uint32_t k = 0; k < K; k++) { const double p = (double)j->fa[m * K + k] * j->fb[n * K + k]; s += p, size += p * p; }
            const double e = __builtin_fabs(o[(n / 4) * M * 4 + m * 4 + n % 4] - s) / __builtin_sqrt(size);
            if (e > worst) worst = e;
            if (!(e < 1e-3)) { wrong++; if (shown++ < 4) printf("   m %u n %u: %g, should be %g\n", m, n, o[(n / 4) * M * 4 + m * 4 + n % 4], s); }
        }
    }
    const uint32_t end = j->out + j->out_bytes;
    for (uint32_t i = 4096; i < j->in; i++) dirty += j->p[i] != FILL;
    for (uint32_t i = end; i < j->size; i++) dirty += j->p[i] != FILL;
    for (uint32_t i = j->out - MARGIN; i < j->out; i++) dirty += j->p[i] != FILL;
    printf("%s %s M %u K %u N %u: %llu of %u sums wrong", wrong || dirty ? "FAIL" : "ok  ", what, M, K, N, (unsigned long long)wrong, M * N);
    if (j->type == F16) printf(", largest error %.2e of the products' root sum of squares", worst);
    printf(dirty ? ", %llu bytes written outside\n" : "\n", (unsigned long long)dirty);
    return wrong || dirty;
}

static int one(int type, uint32_t M, uint32_t K, uint32_t N, int pattern, const char* what) {
    Job j;
    if (open_job(&j, type, M, K, N)) return 1;
    int r = fill(&j, pattern) ? (puts("fill failed"), 1) : 0;
    if (!r && (r = go(&j))) printf("SUBMIT: %s\n", strerror(-r));
    const double t = now();
    if (!r && (r = cpu_own(&j))) printf("wait: %s\n", strerror(-r));
    const double d = now() - t;
    if (!r && d > 0.4) printf("the job took %.0f ms: a time-out of the driver's\n", d * 1e3), r = 2;
    r = r ? r : check(&j, what);
    close_job(&j);
    return r;
}

typedef struct { int type; uint32_t M, K, N; double s, took; uint64_t jobs; int bad; } Rate;
static void* rate(void* v) {
    Rate* r = v;
    Job j;
    r->bad = open_job(&j, r->type, r->M, r->K, r->N);
    if (r->bad || (r->bad = fill(&j, 0))) return NULL;
    for (int i = 0; i < 5; i++) if (go(&j) || cpu_own(&j) || npu_own(&j)) { r->bad = 1; return NULL; }
    const double t = now();
    while (now() - t < r->s) {
        if (go(&j) || cpu_own(&j) || npu_own(&j)) { r->bad = 1; break; }
        r->jobs++;
    }
    r->took = now() - t;
    r->bad |= cpu_own(&j) || check(&j, "after the timing");
    close_job(&j);
    return NULL;
}

int main(int n, char** v) {
    const char* mode = n > 1 ? v[1] : "";
    const int type = n > 2 && !strcmp(v[2], "f16") ? F16 : I8;
    if (!strcmp(mode, "first")) return one(type, 4, 64, 32, 0, "random");
    if (!strcmp(mode, "exact")) {
        const uint32_t s[][3] = {{4, 64, 32}, {1, 64, 32}, {2, 64, 32}, {3, 128, 64}, {5, 128, 64}, {6, 640, 96}, {7, 1024, 32}, {33, 1024, 256}, {4, 64, 96}, {4, 64, 160}, {1, 1024, 352}, {4, 8192, 32}, {8, 9728, 32}, {1, 2624, 128}, {4, 32, 32}, {8, 256, 64}, {16, 1024, 32}, {4, 2048, 32}, {4, 4096, 32}, {64, 1024, 128}, {128, 1024, 224}, {32, 2048, 96}};
        const char* p[] = {"random", "-128 x -128", "-128 x 127", "127 x 127", "random ends"};
        int bad = 0;
        for (unsigned i = 0; i < sizeof s / sizeof *s; i++) for (int q = 0; q < (type == I8 ? 5 : 1); q++) {
            uint32_t d;
            if (!banks_for(type, s[i][0], s[i][1], s[i][2], &d)) continue;
            const int r = one(type, s[i][0], s[i][1], s[i][2], q, p[q]);
            bad += r != 0;
            if (r && r != 1) return printf("stopped\n"), 2;
        }
        printf("%d shapes and patterns wrong\n", bad);
        return bad != 0;
    }
    if (!strcmp(mode, "rate") && n > 7) {
        const int cores = atoi(v[6]);
        batch = n > 8 ? atoi(v[8]) : 1, MARGIN = 8192;
        if (batch < 1 || batch > 64) return 2;
        Rate r[3] = {{0}};
        pthread_t t[3];
        if (cores < 1 || cores > 3) return 2;
        for (int i = 0; i < cores; i++) {
            r[i] = (Rate){.type = type, .M = atoi(v[3]), .K = atoi(v[4]), .N = atoi(v[5]), .s = atof(v[7])};
            pthread_create(&t[i], NULL, rate, &r[i]);
        }
        double macs = 0;
        int bad = 0;
        for (int i = 0; i < cores; i++) {
            pthread_join(t[i], NULL), bad |= r[i].bad;
            if (r[i].took > 0) macs += (double)r[i].M * r[i].K * r[i].N * r[i].jobs * batch / r[i].took;
        }
        printf("%s %u x %u x %u, %d at once, %d a job: %.1f x10^9 products a second, %.0f us a job%s\n", type == I8 ? "int8" : "float16", r[0].M, r[0].K, r[0].N, cores, batch,
               macs * 1e-9, r[0].jobs ? r[0].took / r[0].jobs * 1e6 : 0, bad ? "  FAILED" : "");
        return bad;
    }
    fprintf(stderr, "npu_matmul first [TYPE] | exact TYPE | rate TYPE M K N CORES SECONDS\n");
    return 2;
}
