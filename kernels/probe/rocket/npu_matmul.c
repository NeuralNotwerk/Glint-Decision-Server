// What the RK3588's NPU computes, asked through the mainline `rocket` driver with no library in between: a matrix
// product written as a 1x1 convolution, its int32 sums read back raw and compared with the CPU's.
//
//   aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+dotprod+fp16 -o npu_matmul npu_matmul.c -lpthread -lm
//   npu_matmul first                       one 4 x 64 x 32 product, then stop
//   npu_matmul exact TYPE                  shapes and extreme codes; TYPE: i8 (int8 x int8 -> int32), i4 (int4 -> int16), f16 (-> float32)
//   npu_matmul reuse TYPE                  the same for four sets of rows in one job that loads the kernels once
//   npu_matmul snake TYPE [first]          two sets of rows by three of kernels: a task keeps the kernels or the rows of the one before
//   npu_matmul rate TYPE M K N CORES S [T]   time for S seconds, T products a job (default 1)
//
// Needs read-write access to /dev/accel/accel0 (group `render`), nothing else. All buffers of a job lie in one mapping with
// wide margins, checked after every job: a wrong stride writes into a margin and is seen, and faults nothing.
//
// The register program and its sources: ../../rockchip/rocket_matmul.h.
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
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../../rockchip/rocket_matmul.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint32_t MARGIN = 1u << 20;
static uint32_t sets = 1, ksets = 1; // of M rows and of N kernels each: a task for every pair, what two in a row share kept in the convolution buffer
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
    struct rocket_prep_bo p = {j->handle, 0, (int64_t)((now() + 3.0) * 1e9)};
    return ioctl(j->fd, PREP_BO, &p) ? -errno : 0;
}
static int npu_own(Job* j) { struct rocket_fini_bo f = {j->handle, 0}; return ioctl(j->fd, FINI_BO, &f) ? -errno : 0; }

static int open_job(Job* j, int type, uint32_t M, uint32_t K, uint32_t N) {
    memset(j, 0, sizeof *j);
    j->type = type, j->M = M, j->K = K, j->N = N;
    uint32_t data;
    if (K % 32 || N % group(type)) return printf("K must be a multiple of 32, N of 32 (int8), 64 (int4) or 16 (float16): other counts of kernels stall the block until the driver resets it\n"), -1;
    if (!banks_for(type, M, K, N, &data)) return printf("%u x %u x %u does not fit the convolution buffer\n", M, K, N), -1;
    j->in = MARGIN;
    j->w = j->in + up(sets * M * span(type, K), 4096) * 4096 + MARGIN;
    j->out = j->w + up(ksets * N * span(type, K), 4096) * 4096 + MARGIN;
    j->out_bytes = sets * ksets * M * N * sum_bytes(type);
    j->size = j->out + up(j->out_bytes, 4096) * 4096 + 8 * j->out_bytes + MARGIN;
    j->size = up(j->size, 4096) * 4096;
    if ((j->fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC)) < 0) return perror("/dev/accel/accel0"), -1;
    struct rocket_create_bo c = {.size = j->size};
    if (ioctl(j->fd, CREATE_BO, &c)) return perror("CREATE_BO"), -1;
    j->handle = c.handle, j->dma = c.dma_address;
    if (c.dma_address + j->size > 0xffffffffull) return puts("mapping above 4 GiB"), -1;
    j->p = mmap(NULL, j->size, PROT_READ | PROT_WRITE, MAP_SHARED, j->fd, (off_t)c.offset);
    if (j->p == MAP_FAILED) return perror("mmap"), -1;
    j->a = malloc((size_t)sets * M * K), j->b = malloc((size_t)ksets * N * K);
    j->fa = malloc(sizeof(float) * sets * M * K), j->fb = malloc(sizeof(float) * ksets * N * K);
    return 0;
}
static void close_job(Job* j) { munmap(j->p, j->size); close(j->fd); free(j->a), free(j->b), free(j->fa), free(j->fb); }

static uint64_t seed = 88172645463325252ull;
static uint32_t rnd(void) { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return (uint32_t)(seed >> 32); }

// any fp16 value of an exponent field below `end`
static float any_half(uint32_t end) {
    const uint16_t h = (uint16_t)((rnd() & 0x8000) | (rnd() % end) << 10 | (rnd() & 0x3ff));
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}

// pattern 0 random; 1 -128 x -128; 2 -128 x 127; 3 127 x 127; 4 random at ends of the range
static int fill(Job* j, int pattern) {
    if (cpu_own(j)) return -1;
    memset(j->p, FILL, j->size);
    const uint32_t M = j->M, K = j->K, Nt = j->N, N = Nt * ksets; // kernel sets lie one after another: Nt is a multiple of the group
    if (j->type == I4) { // patterns as below at -8 and 7; the largest of them fit int16 only for K under 512
        const int lo = -8, hi = 7;
        for (uint32_t i = 0; i < sets * M * K; i++) j->a[i] = (int8_t)(pattern == 0 ? (int)(rnd() % 16) - 8 : pattern <= 2 ? lo : pattern == 3 ? hi : (rnd() & 1 ? hi : lo));
        for (uint32_t i = 0; i < N * K; i++) j->b[i] = (int8_t)(pattern == 0 ? (int)(rnd() % 16) - 8 : pattern == 1 ? lo : pattern <= 3 ? hi : (rnd() & 1 ? hi : lo));
        uint8_t *in = j->p + j->in, *w = j->p + j->w;
        memset(in, 0, sets * M * K / 2), memset(w, 0, N * K / 2);
        for (uint32_t s = 0; s < sets; s++) for (uint32_t m = 0; m < M; m++) for (uint32_t k = 0; k < K; k++) in[s * M * K / 2 + (k / 32) * M * 16 + m * 16 + k % 32 / 2] |= (uint8_t)((j->a[(s * M + m) * K + k] & 15) << k % 2 * 4);
        for (uint32_t n = 0; n < N; n++) for (uint32_t k = 0; k < K; k++) w[(n / 64) * 32 * K + (k / 32) * 1024 + n % 64 * 16 + k % 32 / 2] |= (uint8_t)((j->b[n * K + k] & 15) << k % 2 * 4);
    } else if (j->type == I8) {
        for (uint32_t i = 0; i < sets * M * K; i++) j->a[i] = pattern == 0 ? (int8_t)rnd() : pattern <= 2 ? -128 : pattern == 3 ? 127 : (rnd() & 1 ? 127 : -128);
        for (uint32_t i = 0; i < N * K; i++) j->b[i] = pattern == 0 ? (int8_t)rnd() : pattern == 1 ? -128 : pattern <= 3 ? 127 : (rnd() & 1 ? 127 : -128);
        int8_t* in = (int8_t*)j->p + j->in; // 16 channels, then the next row; then the next 16 channels
        for (uint32_t s = 0; s < sets; s++) for (uint32_t m = 0; m < M; m++) for (uint32_t k = 0; k < K; k++) in[s * M * K + (k / 16) * M * 16 + m * 16 + k % 16] = j->a[(s * M + m) * K + k];
        int8_t* w = (int8_t*)j->p + j->w;   // 32 kernels at a time: 32 channels of each, then the next 32 channels
        for (uint32_t n = 0; n < N; n++) for (uint32_t k = 0; k < K; k++) w[(n / 32) * 32 * K + (k / 32) * 1024 + (n % 32) * 32 + k % 32] = j->b[n * K + k];
    } else {
        // 0: even over a range. 1: any fp16 up to 2^12, subnormals too, against any up to 1. 2: subnormal weights only
        for (uint32_t i = 0; i < sets * M * K; i++) j->fa[i] = pattern == 1 ? any_half(27) : vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(((int32_t)rnd()) * 0x1p-30f))), 0);
        for (uint32_t i = 0; i < N * K; i++) j->fb[i] = pattern ? any_half(pattern == 1 ? 15 : 1) : vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(((int32_t)rnd()) * 0x1p-32f))), 0);
        float16_t* in = (float16_t*)(j->p + j->in);
        for (uint32_t s = 0; s < sets; s++) for (uint32_t m = 0; m < M; m++) for (uint32_t k = 0; k < K; k++) in[s * M * K + (k / 8) * M * 8 + m * 8 + k % 8] = (float16_t)j->fa[(s * M + m) * K + k];
        float16_t* w = (float16_t*)(j->p + j->w);
        for (uint32_t n = 0; n < N; n++) for (uint32_t k = 0; k < K; k++) w[(n / 16) * 16 * K + (k / 32) * 512 + (n % 16) * 32 + k % 32] = (float16_t)j->fb[n * K + k];
    }
    uint32_t data = 0, n = 0;
    banks_for(j->type, M, K, Nt, &data);
    // down the rows with the first kernels, up again with the next: every task but the first finds one of the two in the buffer
    for (uint32_t q = 0; q < ksets; q++)
        for (uint32_t i = 0; i < sets; i++, n++) {
            const uint32_t s = q % 2 ? sets - 1 - i : i, row = span(j->type, K);
            j->regs = program((uint64_t*)j->p + n * ROCKET_REGS, j->type, M, K, Nt, data, i ? KEEP_KERNELS : q ? KEEP_ROWS : 0, (uint32_t)j->dma + j->in + s * M * row,
                              (uint32_t)j->dma + j->w + q * Nt * row, (uint32_t)j->dma + j->out + (q * sets + s) * M * Nt * sum_bytes(j->type));
        }
    return j->regs < 0 ? -1 : npu_own(j);
}

static int batch = 1; // the same product so many times in one job
static int go(Job* j) {
    struct rocket_task t[64];
    for (int i = 0; i < batch * (int)(sets * ksets); i++) t[i] = (struct rocket_task){(uint32_t)j->dma + (uint32_t)(i % (int)(sets * ksets)) * ROCKET_REGS * 8, (uint32_t)j->regs};
    struct rocket_job b = {.tasks = (uintptr_t)t, .out_bo_handles = (uintptr_t)&j->handle, .task_count = (uint32_t)batch * sets * ksets, .task_struct_size = sizeof t[0], .out_bo_handle_count = 1};
    struct rocket_submit s = {(uintptr_t)&b, 1, sizeof b, 0};
    return ioctl(j->fd, SUBMIT, &s) ? -errno : 0;
}

#define AT8(m, n) (((n) / Nt * sets + (m) / M) * M * Nt + ((n) % Nt / 8) * M * 8 + (m) % M * 8 + (n) % 8)
#define AT(m, n) (((n) / Nt * sets + (m) / M) * M * Nt + ((n) % Nt / 4) * M * 4 + (m) % M * 4 + (n) % 4)
// 0: every sum right and every margin untouched
static int check(Job* j, const char* what) {
    const uint32_t M = j->M, K = j->K, Nt = j->N, N = Nt * ksets;
    uint64_t wrong = 0, dirty = 0;
    double worst = 0;
    int shown = 0;
    if (j->type != F16) {
        const int32_t* o = (const int32_t*)(j->p + j->out);
        for (uint32_t m = 0; m < sets * M; m++) for (uint32_t n = 0; n < N; n++) {
            int32_t s = 0;
            for (uint32_t k = 0; k < K; k++) s += (int32_t)j->a[m * K + k] * j->b[n * K + k];
            const int32_t g = j->type == I4 ? ((const int16_t*)o)[AT8(m, n)] : o[AT(m, n)];
            if (g != s) { wrong++; if (shown++ < 4) printf("   m %u n %u: %d, should be %d\n", m, n, g, s); }
        }
    } else {
        const float* o = (const float*)(j->p + j->out);
        for (uint32_t m = 0; m < sets * M; m++) for (uint32_t n = 0; n < N; n++) {
            double s = 0, size = 0;
            for (uint32_t k = 0; k < K; k++) { const double p = (double)j->fa[m * K + k] * j->fb[n * K + k]; s += p, size += p * p; }
            const double e = __builtin_fabs(o[AT(m, n)] - s) / __builtin_sqrt(size);
            if (e > worst) worst = e;
            if (!(e < 1e-3)) { wrong++; if (shown++ < 4) printf("   m %u n %u: %g, should be %g\n", m, n, o[AT(m, n)], s); }
        }
    }
    const uint32_t end = j->out + j->out_bytes;
    for (uint32_t i = sets * ksets * ROCKET_REGS * 8; i < j->in; i++) dirty += j->p[i] != FILL;
    for (uint32_t i = end; i < j->size; i++) dirty += j->p[i] != FILL;
    for (uint32_t i = j->out - MARGIN; i < j->out; i++) dirty += j->p[i] != FILL;
    printf("%s %s M %u K %u N %u: %llu of %u sums wrong", wrong || dirty ? "FAIL" : "ok  ", what, M, K, N, (unsigned long long)wrong, sets * M * N);
    if (j->type == F16) printf(", largest error %.2e of the products' root sum of squares", worst);
    printf(dirty ? ", %llu bytes written outside\n" : "\n", (unsigned long long)dirty);
    return wrong || dirty;
}

// For trials under a watchdog: the environment names a file to write each trial to before it runs, and one to touch.
static void note(const char* what, int type, uint32_t M, uint32_t K, uint32_t N, const char* state) {
    const char *log = getenv("NPU_TRIALS"), *beat = getenv("NPU_BEAT");
    if (beat) utimensat(AT_FDCWD, beat, NULL, 0);
    const int fd = log ? open(log, O_WRONLY | O_APPEND | O_CREAT, 0644) : -1;
    if (fd < 0) return;
    dprintf(fd, "%lld %s type %d M %u K %u N %u sets %u x %u: %s\n", (long long)time(NULL), what, type, M, K, N, sets, ksets, state);
    fsync(fd), close(fd);
}

static int one(int type, uint32_t M, uint32_t K, uint32_t N, int pattern, const char* what) {
    Job j;
    if (open_job(&j, type, M, K, N)) return 1;
    int r = fill(&j, pattern) ? (puts("fill failed"), 1) : 0;
    note(what, type, M, K, N, "TRYING");
    if (!r && (r = go(&j))) printf("SUBMIT: %s\n", strerror(-r));
    const double t = now();
    if (!r && (r = cpu_own(&j))) printf("wait: %s\n", strerror(-r));
    const double d = now() - t;
    if (!r && d > 0.4) printf("the job took %.0f ms: a time-out of the driver's\n", d * 1e3), r = 2;
    r = r ? r : check(&j, what);
    note(what, type, M, K, N, r == 2 ? "STALLED" : r ? "wrong" : "ok");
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
    const int type = n > 2 && !strcmp(v[2], "f16") ? F16 : n > 2 && !strcmp(v[2], "i4") ? I4 : I8;
    if (!strcmp(mode, "first")) return one(type, 4, 64, 32, 0, "random");
    const int snake = !strcmp(mode, "snake");
    if (snake) sets = 2, ksets = 3;
    if (snake && n > 3) return one(type, 4, 64, 32, 0, "random");
    if (!strcmp(mode, "exact") || !strcmp(mode, "reuse") || snake) {
        if (*mode == 'r') sets = 4;
        const uint32_t s[][3] = {{4, 64, 32}, {1, 64, 32}, {2, 64, 32}, {3, 128, 64}, {5, 128, 64}, {6, 640, 96}, {7, 1024, 32}, {33, 1024, 256}, {4, 64, 96}, {4, 64, 160}, {1, 1024, 352}, {4, 8192, 32}, {8, 9728, 32}, {1, 2624, 128}, {4, 32, 32}, {8, 256, 64}, {16, 1024, 32}, {4, 2048, 32}, {4, 4096, 32}, {64, 1024, 128}, {128, 1024, 224}, {32, 2048, 96},
                                {256, 128, 512}, {200, 384, 512}, {256, 640, 256}, {1, 64, 512}, {9, 256, 512}, {250, 1024, 128}, {37, 4096, 64}, {4, 480, 64}, {330, 1024, 192}, {256, 480, 512}, {1, 32, 64}, {165, 448, 320},
                                // rows that end inside a 64-byte entry of the buffer, as many as fill their banks
                                {31, 1056, 64}, {248, 1056, 64}, {47, 1376, 64}, {163, 352, 64}};
        const char* p[] = {"random", "-128 x -128", "-128 x 127", "127 x 127", "random ends"}, *f[] = {"random", "any size", "subnormal weights"};
        int bad = 0;
        for (unsigned i = 0; i < sizeof s / sizeof *s; i++) for (int q = 0; q < (type == F16 ? 3 : 5); q++) {
            uint32_t d;
            if (type == I4 && (s[i][2] % 64 || (q && s[i][1] >= 512))) continue; // whole groups; sums that fit int16
            if (!banks_for(type, s[i][0], s[i][1], s[i][2], &d)) continue;
            const int r = one(type, s[i][0], s[i][1], s[i][2], q, (type == F16 ? f : p)[q]);
            bad += r != 0;
            if (r && r != 1) return printf("stopped\n"), 2;
        }
        printf("%d shapes and patterns wrong\n", bad);
        return bad != 0;
    }
    if (!strcmp(mode, "rate") && n > 7) {
        const int cores = atoi(v[6]);
        batch = n > 8 ? atoi(v[8]) : 1, MARGIN = 8192;
        if (batch < 1 || batch * sets * ksets > 64) return 2;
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
        printf("%s %u x %u x %u, %d at once, %d a job: %.1f x10^9 products a second, %.0f us a job%s\n", type == I8 ? "int8" : type == I4 ? "int4" : "float16", r[0].M, r[0].K, r[0].N, cores, batch,
               macs * 1e-9, r[0].jobs ? r[0].took / r[0].jobs * 1e6 : 0, bad ? "  FAILED" : "");
        return bad;
    }
    fprintf(stderr, "npu_matmul first [TYPE] | exact TYPE | reuse TYPE | snake TYPE | rate TYPE M K N CORES SECONDS\n");
    return 2;
}
