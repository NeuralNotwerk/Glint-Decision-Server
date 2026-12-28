// The RK3588's NPU as a unit that takes matrix products off the CPU backend (../cpu/glint_cpu.cpp, GLINT_OFFLOAD).
//
// A product [T, K] x [O, K]^T is cut into programs of M rows by N kernels that fit the convolution buffer
// (rocket_matmul.h). The three cores share it by kernels, not by rows: a program is efficient only with many rows, and
// each core then holds a third of the weights. A core is reached through an open file of its own, because the driver runs
// one file's jobs one after another and a buffer is mapped for one file only. So the activations are laid out three times.
//
// Weights stay in the NPU's layout from upload on. Everything is checked: each core computes a known product when the
// device is opened, and every program's last sum is a mark no product can give before it runs. The driver resets a stalled
// core and reports the job as done, so the mark is how a lost job is seen. After any failure the unit is not used again
// in this process; the caller computes that product, and all later ones, on the CPU.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

namespace rocket {
#include "rocket_matmul.h"

constexpr int CORES = 3;
constexpr uint32_t MAX_ROWS = 256, MAX_KERNELS = 512; // of one program: the range the probe covers
constexpr uint32_t MAX_TASKS = 64;                    // of one job, far inside the driver's 500 ms limit
constexpr uint32_t MARK = 0x7fdeadbeu;                // as int32 above any sum, as float32 a NaN


struct Buffer {
    uint32_t handle = 0, size = 0, dma = 0;
    uint64_t offset = 0; // in the device's file, to map it
    uint8_t* p = nullptr;
};

struct Core {
    int fd = -1;
    Buffer in, out, regs; // of the product under way: each one of `kept`
    Buffer kept[3][32];   // by use and size class
    ~Core() {
        for (auto& use : kept)
            for (Buffer& b : use) drop(&b);
        if (fd >= 0) close(fd);
    }
    bool make(uint64_t bytes, Buffer* b) {
        const uint64_t size = (bytes + 4095) / 4096 * 4096;
        if (size > 0xfffff000ull) return false;
        rocket_create_bo c{};
        c.size = static_cast<uint32_t>(size);
        if (ioctl(fd, CREATE_BO, &c)) return false;
        *b = Buffer{c.handle, c.size, static_cast<uint32_t>(c.dma_address), c.offset, nullptr};
        return (c.dma_address + size <= 0xffffffffull && map(b)) || (drop(b), false);
    }
    bool map(Buffer* b) {
        void* p = mmap(nullptr, b->size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<off_t>(b->offset));
        if (p != MAP_FAILED) b->p = static_cast<uint8_t*>(p);
        return p != MAP_FAILED;
    }
    void unmap(Buffer* b) {
        if (b->p) munmap(b->p, b->size);
        b->p = nullptr;
    }
    void drop(Buffer* b) {
        unmap(b);
        struct { uint32_t handle, pad; } c = {b->handle, 0}; // DRM_IOCTL_GEM_CLOSE
        if (b->handle) ioctl(fd, _IOW('d', 0x09, c), &c);
        *b = Buffer();
    }
    // A buffer is flushed whole at every hand-over, so one much larger than the product costs time, and making one costs
    // more: one buffer is kept for every power of two.
    bool fit(uint64_t bytes, int use, Buffer* b) {
        int size = 16;
        while ((1ull << size) < bytes) size++;
        if (size > 30) return false;
        Buffer& k = kept[use][size];
        if (!k.p && !make(1ull << size, &k)) return false;
        *b = k;
        return true;
    }
    bool to_npu(const Buffer& b) const {
        rocket_fini_bo f{b.handle, 0};
        return !ioctl(fd, FINI_BO, &f);
    }
    bool to_cpu(const Buffer& b) const { // waits for the jobs that write it
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        rocket_prep_bo p{b.handle, 0, (t.tv_sec + 10) * 1000000000ll + t.tv_nsec};
        return !ioctl(fd, PREP_BO, &p);
    }
};

// A weight in the NPU's layout, [first, first + kernels) of the padded rows on each core.
struct Held {
    int type = I8;
    uint32_t K = 0, O = 0; // as laid out: K a multiple of 32
    uint32_t first[CORES + 1] = {0};
    Buffer part[CORES];
    mutable bool only = false; // the caller keeps no copy of its own
    // int4 only: the next piece of a weight cut along K, so that no int16 sum can wrap; and 8 x the sum of each kernel's codes over all pieces
    std::unique_ptr<Held> next;
    std::vector<int32_t> eight;
    uint64_t bytes() const { return static_cast<uint64_t>(O) * span(type, K) + (next ? next->bytes() : 0); }
};

class Npu {
public:
    std::string note;

    // nullptr and the reason when this machine has no such NPU, or it does not compute what it should.
    static std::unique_ptr<Npu> open(std::string* why) {
        std::ifstream soc("/proc/device-tree/compatible", std::ios::binary);
        const std::string names((std::istreambuf_iterator<char>(soc)), std::istreambuf_iterator<char>());
        if (names.find("rockchip,rk3588") == std::string::npos) return *why = "this is not an RK3588", nullptr;
        *why = "no /dev/accel/accel* of the kernel driver `rocket`";
        for (int i = 0; i < 8; i++) {
            const std::string path = "/dev/accel/accel" + std::to_string(i);
            if (access(path.c_str(), F_OK)) continue;
            auto n = std::unique_ptr<Npu>(new Npu());
            for (Core& c : n->cores)
                if ((c.fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC)) < 0) {
                    *why = path + ": " + std::strerror(errno) + " (its group, usually `render`, is needed)";
                    return nullptr;
                }
            if (!n->is_rocket()) continue;
            for (int type : {I8, F16, I4})
                if (!n->self_check(type)) return *why = "the NPU failed its self-check", nullptr;
            return n;
        }
        return nullptr;
    }

    bool usable() const { return !bad; }

    // codes [O, K], int8 or the bits of fp16. nullptr: it does not fit, use the CPU.
    template <class T>
    Held* hold(int type, const T* codes, uint64_t O, uint64_t K) {
        const uint32_t G = group(type), Kp = static_cast<uint32_t>((K + 31) / 32 * 32);
        if (bad || !O || !K || K > 65536 || O > (1u << 24) || !tile(type, 1, Kp, G).N) return nullptr;
        std::unique_ptr<Held> h(new Held());
        h->type = type, h->K = Kp, h->O = static_cast<uint32_t>((O + G - 1) / G * G);
        const uint32_t groups = h->O / G;
        for (int c = 0; c <= CORES; c++) h->first[c] = groups * c / CORES * G;
        for (int c = 0; c < CORES; c++) {
            const uint32_t n = h->first[c + 1] - h->first[c];
            if (!n) continue;
            if (!cores[c].make(static_cast<uint64_t>(n) * Kp * sizeof(T), &h->part[c])) return free(h.release()), nullptr;
            T* to = reinterpret_cast<T*>(h->part[c].p);
            std::memset(to, 0, static_cast<size_t>(n) * Kp * sizeof(T));
            for (uint64_t o = h->first[c]; o < std::min<uint64_t>(O, h->first[c + 1]); o++) {
                const uint64_t i = o - h->first[c];
                for (uint64_t k = 0; k < K; k += 32)
                    std::memcpy(to + i / G * G * Kp + k * G + i % G * 32, codes + o * K + k, std::min<uint64_t>(32, K - k) * sizeof(T));
            }
            if (!cores[c].to_npu(h->part[c])) return free(h.release()), nullptr;
            cores[c].unmap(&h->part[c]);
        }
        return h.release();
    }
    void free(Held* h) {
        if (!h) return;
        for (Held* p = h; p; p = p->next.get())
            for (int c = 0; c < CORES; c++) cores[c].drop(&p->part[c]);
        delete h;
    }

    // 4-bit codes, one a byte, as int4. nullptr: they do not fit, or would take more pieces than they save time; int8 does it then.
    Held* hold4(const int8_t* codes, uint64_t O, uint64_t K) {
        if (bad || !O || !K || K > 65536) return nullptr;
        const uint64_t Kp = (K + 31) / 32 * 32;
        for (uint64_t pieces = 1; pieces <= (K + 1023) / 1024; pieces++) {
            const uint64_t step = (Kp / 32 + pieces - 1) / pieces * 32;
            bool fits = true;
            for (uint64_t o = 0; o < O && fits; o++)
                for (uint64_t k0 = 0; k0 < K && fits; k0 += step) {
                    uint32_t size = 0;
                    for (uint64_t k = k0; k < std::min(K, k0 + step); k++) size += static_cast<uint32_t>(std::abs(codes[o * K + k]));
                    fits = size * 8 <= 32000; // no code of the other side is larger than 8; MARK's upper half is above this
                }
            if (!fits) continue;
            std::unique_ptr<Held> first, *to = &first;
            for (uint64_t k0 = 0; k0 < K; k0 += step, to = &(*to)->next)
                if (!((*to).reset(lay4(codes + k0, O, std::min(K, k0 + step) - k0, K)), *to)) return free(first.release()), nullptr;
            first->eight.assign(O, 0);
            for (uint64_t o = 0; o < O; o++)
                for (uint64_t k = 0; k < K; k++) first->eight[o] += 8 * codes[o * K + k];
            return first.release();
        }
        return nullptr;
    }

    // What `hold` was given, back again; a lost core changes nothing about its memory.
    template <class T>
    bool read(const Held* h, uint64_t O, uint64_t K, T* codes) {
        const uint32_t G = group(h->type);
        if (h->type == I4) {
            uint64_t k0 = 0;
            for (const Held* p = h; p; k0 += p->K, p = p->next.get())
                for (int c = 0; c < CORES; c++) {
                    Buffer b = p->part[c];
                    if (!b.handle) continue;
                    if (!cores[c].to_cpu(b) || !cores[c].map(&b)) return false;
                    for (uint64_t o = p->first[c]; o < std::min<uint64_t>(O, p->first[c + 1]); o++) {
                        const uint64_t i = o - p->first[c];
                        for (uint64_t k = 0; k < std::min<uint64_t>(p->K, K - k0); k++) {
                            const uint8_t two = b.p[i / G * 32 * p->K + k / 32 * 1024 + i % G * 16 + k % 32 / 2];
                            codes[o * K + k0 + k] = static_cast<T>(static_cast<int8_t>(static_cast<uint8_t>((k % 2 ? two >> 4 : two & 15) << 4)) >> 4);
                        }
                    }
                    const bool back = cores[c].to_npu(b);
                    cores[c].unmap(&b);
                    if (!back) return false;
                }
            return true;
        }
        for (int c = 0; c < CORES; c++) {
            Buffer b = h->part[c];
            if (!b.handle) continue;
            if (!cores[c].to_cpu(b) || !cores[c].map(&b)) return false;
            const T* from = reinterpret_cast<const T*>(b.p);
            for (uint64_t o = h->first[c]; o < std::min<uint64_t>(O, h->first[c + 1]); o++) {
                const uint64_t i = o - h->first[c];
                for (uint64_t k = 0; k < K; k += 32)
                    std::memcpy(codes + o * K + k, from + i / G * G * h->K + k * G + i % G * 32, std::min<uint64_t>(32, K - k) * sizeof(T));
            }
            const bool back = cores[c].to_npu(b);
            cores[c].unmap(&b);
            if (!back) return false;
        }
        return true;
    }

    // sink(t, o, sums, n) for every row and every real kernel, n = 1..16 / sizeof(Sum) sums from kernel o on. false: nothing was handed out,
    // compute it elsewhere. `row(t, to)` writes row t's K elements (Kp with zeros behind) to `to`.
    // together = 2: the rows come in pairs, and sink gets the first of each; the second one's sums lie 16 bytes on.
    template <class T, class Sum, class Row, class Sink>
    bool run(const Held* h, uint64_t rows, uint64_t O, int threads, Row row, Sink sink, uint32_t together = 1) {
        std::lock_guard<std::mutex> one(lock);
        if (bad || rows > (1u << 20)) return false;
        const uint32_t K = h->K, line_bytes = span(h->type, K), R = static_cast<uint32_t>(rows);
        constexpr uint32_t E = 16 / sizeof(Sum);
        uint32_t most = 0;
        for (int c = 0; c < CORES; c++) most = std::max(most, h->first[c + 1] - h->first[c]);
        const Tile best = tile(h->type, R, K, most, together);
        const uint32_t M = best.M, N = best.N, tiles = up(R, M);
        const uint64_t in_bytes = static_cast<uint64_t>(R) * line_bytes;
        if (in_bytes > (1u << 30) || static_cast<uint64_t>(R) * most * 4 > (1u << 30)) return false;
        for (int c = 0; c < CORES; c++) {
            const uint32_t n = h->first[c + 1] - h->first[c];
            if (!n) continue;
            if (!cores[c].fit(in_bytes, 0, &cores[c].in) || !cores[c].fit(static_cast<uint64_t>(R) * n * sizeof(Sum), 1, &cores[c].out) ||
                !cores[c].fit(static_cast<uint64_t>(tiles) * up(n, N) * ROCKET_REGS * 8, 2, &cores[c].regs))
                return lost("no buffer");
        }
        // the activations, a tile of rows after another, in each 16 bytes of every row, then the next 16
#pragma omp parallel num_threads(threads)
        {
            std::vector<T> line(line_bytes / sizeof(T));
#pragma omp for schedule(static)
            for (int64_t t = 0; t < static_cast<int64_t>(R); t++) {
                const uint32_t i = static_cast<uint32_t>(t) / M, t0 = i * M, m = std::min(M, R - t0), at = static_cast<uint32_t>(t) - t0;
                row(static_cast<uint64_t>(t), line.data());
                for (int c = 0; c < CORES; c++) {
                    if (h->first[c + 1] == h->first[c]) continue;
                    uint8_t* to = cores[c].in.p + static_cast<uint64_t>(t0) * line_bytes + at * 16;
                    const uint8_t* from = reinterpret_cast<const uint8_t*>(line.data());
                    for (uint32_t k = 0; k < line_bytes / 16; k++) vst1q_u8(to + static_cast<uint64_t>(k) * m * 16, vld1q_u8(from + k * 16));
                }
            }
        }
        for (int c = 0; c < CORES; c++)
            if (h->first[c + 1] > h->first[c] && !submit(cores[c], h, c, R, M, N)) {
                for (int e = 0; e < c; e++)
                    if (h->first[e + 1] > h->first[e]) cores[e].to_cpu(cores[e].out); // the jobs under way end before anything is freed
                return lost("a job was refused");
            }
        bool ok = true;
        for (int c = 0; c < CORES; c++) {
            const uint32_t n = h->first[c + 1] - h->first[c];
            if (!n) continue;
            ok &= cores[c].to_cpu(cores[c].out);
            for (uint32_t t0 = 0; t0 < R; t0 += M)
                for (uint32_t n0 = 0; n0 < n; n0 += N) ok &= *mark(cores[c], h->type, R, M, N, n, t0, n0) != MARK;
        }
        if (!ok) return lost("a job did not finish");
        // sixteen rows at a time: a cache line of the output holds four rows of one block of E kernels
        std::vector<std::pair<uint32_t, uint32_t>> strips;
        for (uint32_t t0 = 0; t0 < R; t0 += M)
            for (uint32_t t = t0; t < std::min(R, t0 + M); t += 16) strips.push_back({t0, t});
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(strips.size()); i++) {
            const uint32_t t0 = strips[i].first, m = std::min(M, R - t0), first = strips[i].second, last = std::min(t0 + m, first + 16);
            for (int c = 0; c < CORES; c++) {
                const uint32_t f = h->first[c], n = h->first[c + 1] - f;
                const Sum* s = reinterpret_cast<const Sum*>(cores[c].out.p) + static_cast<uint64_t>(t0) * n;
                for (uint64_t o = f; o < f + n && o < O; o += E, s += m * E) {
                    for (uint32_t l = 0; l < (last - first) * E; l += E * 4) __builtin_prefetch(s + m * E * 8 + (first - t0) * E + l); // eight blocks on: the jumps defeat the hardware's
                    for (uint32_t t = first; t < last; t += together) sink(static_cast<uint64_t>(t / together), o, s + (t - t0) * E, std::min<uint64_t>(E, O - o));
                }
            }
        }
        return true;
    }

private:
    // one piece: K codes of every row of [O, stride]
    Held* lay4(const int8_t* codes, uint64_t O, uint64_t K, uint64_t stride) {
        const uint32_t G = group(I4), Kp = static_cast<uint32_t>((K + 31) / 32 * 32);
        if (O > (1u << 24) || !tile(I4, 2, Kp, G, 2).N) return nullptr;
        std::unique_ptr<Held> h(new Held());
        h->type = I4, h->K = Kp, h->O = static_cast<uint32_t>((O + G - 1) / G * G);
        for (int c = 0; c <= CORES; c++) h->first[c] = h->O / G * c / CORES * G;
        for (int c = 0; c < CORES; c++) {
            const uint32_t n = h->first[c + 1] - h->first[c];
            if (!n) continue;
            if (!cores[c].make(static_cast<uint64_t>(n) * Kp / 2, &h->part[c])) return free(h.release()), nullptr;
            uint8_t* to = h->part[c].p;
            std::memset(to, 0, static_cast<size_t>(n) * Kp / 2);
            for (uint64_t o = h->first[c]; o < std::min<uint64_t>(O, h->first[c + 1]); o++) {
                const uint64_t i = o - h->first[c];
                for (uint64_t k = 0; k < K; k++)
                    to[i / G * 32 * Kp + k / 32 * 1024 + i % G * 16 + k % 32 / 2] |= static_cast<uint8_t>((codes[o * stride + k] & 15) << k % 2 * 4);
            }
            if (!cores[c].to_npu(h->part[c])) return free(h.release()), nullptr;
            cores[c].unmap(&h->part[c]);
        }
        return h.release();
    }

    Core cores[CORES];
    std::mutex lock;
    bool bad = false;

    struct Tile { uint32_t M, N; };
    // The split of the convolution buffer that moves the least. The tiles are walked down the rows with the first kernels, up
    // again with the next, and so on: the kernels are read once, and the rows at each turn stay in the buffer.
    static Tile tile(int type, uint32_t R, uint32_t K, uint32_t most, uint32_t together = 1) {
        const uint32_t row = span(type, K), G = group(type);
        Tile best{0, 0};
        double least = 1e30;
        for (uint32_t data = 1; data < BANKS; data++) {
            const uint32_t M = std::min({R, MAX_ROWS, data * BANK / entry_bytes(type, K)}) / together * together, N = std::min({most, MAX_KERNELS, (BANKS - data) * BANK / row / G * G});
            if (!M || !N) continue;
            const double a = up(R, M), b = up(most, N);
            const double cost = a * b * 20e-6 + ((b * R - (b - 1) * M) * row + 1.0 * most * row + static_cast<double>(sum_bytes(type)) * R * most) / 1.5e9; // seconds, as measured with all three cores at work
            if (cost < least) least = cost, best = Tile{M, N};
        }
        return best;
    }

    // Output of a core: tiles of rows one after another, in each the blocks of kernels one after another.
    static uint32_t* mark(const Core& c, int type, uint32_t R, uint32_t M, uint32_t N, uint32_t n, uint32_t t0, uint32_t n0) {
        const uint64_t m = std::min(M, R - t0), w = std::min(N, n - n0);
        return reinterpret_cast<uint32_t*>(c.out.p + (static_cast<uint64_t>(t0) * n + m * n0 + m * w) * sum_bytes(type)) - 1;
    }

    bool submit(Core& c, const Held* h, int which, uint32_t R, uint32_t M, uint32_t N) {
        const uint32_t n = h->first[which + 1] - h->first[which], row = span(h->type, h->K);
        const uint32_t data = up(M * entry_bytes(h->type, h->K), BANK);
        std::vector<rocket_task> tasks;
        const uint32_t down = up(R, M);
        for (uint32_t n0 = 0; n0 < n; n0 += N)
            for (uint32_t i = 0; i < down; i++) {
                const uint32_t t0 = (n0 / N % 2 ? down - 1 - i : i) * M;
                const uint32_t m = std::min(M, R - t0), w = std::min(N, n - n0), at = static_cast<uint32_t>(tasks.size()) * ROCKET_REGS * 8;
                *mark(c, h->type, R, M, N, n, t0, n0) = MARK;
                const int keep = !(tasks.size() % MAX_TASKS) ? 0 : i ? KEEP_KERNELS : KEEP_ROWS; // nothing across jobs: another process may run in between
                const int regs = program(reinterpret_cast<uint64_t*>(c.regs.p + at), h->type, m, h->K, w, data, keep, c.in.dma + t0 * row,
                                         h->part[which].dma + n0 * row, c.out.dma + (t0 * n + m * n0) * sum_bytes(h->type));
                if (regs < 0) return false;
                tasks.push_back({c.regs.dma + at, static_cast<uint32_t>(regs)});
            }
        if (!c.to_npu(c.in) || !c.to_npu(c.out) || !c.to_npu(c.regs)) return false;
        const uint32_t in[] = {c.in.handle, c.regs.handle, h->part[which].handle};
        std::vector<rocket_job> jobs;
        for (size_t i = 0; i < tasks.size(); i += MAX_TASKS) {
            rocket_job j{};
            j.tasks = reinterpret_cast<uintptr_t>(&tasks[i]);
            j.task_count = static_cast<uint32_t>(std::min<size_t>(MAX_TASKS, tasks.size() - i));
            j.task_struct_size = sizeof(rocket_task);
            j.in_bo_handles = reinterpret_cast<uintptr_t>(in);
            j.in_bo_handle_count = 3;
            j.out_bo_handles = reinterpret_cast<uintptr_t>(&c.out.handle);
            j.out_bo_handle_count = 1;
            jobs.push_back(j);
        }
        rocket_submit s{reinterpret_cast<uintptr_t>(jobs.data()), static_cast<uint32_t>(jobs.size()), sizeof(rocket_job), 0};
        return !ioctl(c.fd, SUBMIT, &s);
    }

    bool lost(const char* what) {
        bad = true;
        note = std::string("NPU given up: ") + what;
        std::fprintf(stderr, "glint rockchip: %s (%s); the CPU computes from here on\n", note.c_str(), std::strerror(errno));
        return false;
    }

    bool is_rocket() const {
        struct { int major, minor, patch; size_t name_len; char* name; size_t date_len; char* date; size_t desc_len; char* desc; } v{}; // struct drm_version
        char name[32] = {0};
        v.name = name, v.name_len = sizeof(name) - 1;
        return !ioctl(cores[0].fd, _IOWR('d', 0x00, v), &v) && !std::strcmp(name, "rocket");
    }

    bool self_check(int type) {
        const uint32_t R = 5, K = 128, O = 96 * CORES;
        std::vector<int8_t> a(R * K), w(O * K);
        std::vector<uint16_t> half(O * K);
        uint32_t x = 12345;
        const auto next = [&x] { return static_cast<int8_t>((x = x * 1664525u + 1013904223u) >> 24); };
        for (auto& v : a) v = next();
        for (auto& v : w) v = next();
        a[0] = w[0] = -128;
        if (type == I4)
            for (auto* side : {&a, &w})
                for (auto& v : *side) v = static_cast<int8_t>(v >> 4);
        const auto to_half = [](int8_t v) { uint16_t h; vst1_lane_u16(&h, vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(v))), 0); return h; };
        for (size_t i = 0; i < w.size(); i++) half[i] = to_half(w[i]);
        Held* h = type == I4 ? hold4(w.data(), O, K) : type == I8 ? hold(type, w.data(), O, K) : hold(type, half.data(), O, K);
        bool right = h != nullptr;
        const auto see = [&](uint64_t t, uint64_t o, const auto* got, uint64_t n) { // whole numbers small enough to be exact in either type
            for (uint64_t i = 0; i < n; i++) {
                int32_t s = 0;
                for (uint32_t k = 0; k < K; k++) s += a[t * K + k] * w[(o + i) * K + k];
                if (static_cast<double>(got[i]) != s) right = false; // one thread
            }
        };
        if (right) {
            const auto nibbles = [&](uint64_t t, uint8_t* to) { for (uint32_t k = 0; k < K; k += 2) to[k / 2] = static_cast<uint8_t>((a[t * K + k] & 15) | (a[t * K + k + 1] & 15) << 4); };
            const bool ran = type == I4 ? run<uint8_t, int16_t>(h, R, O, 1, nibbles, see)
                           : type == I8 ? run<int8_t, int32_t>(h, R, O, 1, [&](uint64_t t, int8_t* to) { std::memcpy(to, &a[t * K], K); }, see)
                                        : run<uint16_t, float>(h, R, O, 1, [&](uint64_t t, uint16_t* to) { for (uint32_t k = 0; k < K; k++) to[k] = to_half(a[t * K + k]); }, see);
            right = right && ran;
        }
        free(h);
        return right;
    }
};
} // namespace rocket
