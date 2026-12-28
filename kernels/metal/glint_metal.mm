// Metal backend for the Glint device ABI (../glint_backend.h), for Apple silicon.
//
// The shaders (shaders/) are compiled from source when a device is opened. Integer products run on Metal 4 tensor
// operations where the system has them (macOS 26) and on simdgroup matrices elsewhere; both are exact, and the one in
// use is checked against plain arithmetic at open. Float storage is float16 (float32 with "float=32", and in buffers
// of glint_buffer_alloc_f32); all float arithmetic is float32.
//
// Every operation encodes into one command buffer and returns; SYNC functions commit it and wait. Memory is shared
// with the CPU: uploads are not copied (adopt), and results are read where they are.
//
// Options (glint_open), "key=value;...":
//   device=N              which of the system's GPUs (default: the system's own choice)
//   float=16|32           storage of the working float buffers
//   gemm=auto|tensor|simd the integer product (auto: tensor operations if they work here); tensor also carries the
//                         float products of attention and the linears
//   a4=0                  do not list 4-bit activations; they are widened to a byte (see README.md)
//   fp8=auto|native|decode the products of small-float weights: Metal 4.1's own types (macOS 27) if they work here, or decoded in the shader
//   attn_mb=N             memory for attention scores (default 256)
//   pool_mb=N             freed request buffers kept for reuse (default 2048)
//   copy=1                copy uploads instead of sharing the caller's pages
//   profile=1             time every kernel (slow); the table goes to stderr when the device is closed
//   level=stages|blocks|graph   the level reported as preferred (default graph)

#include "../glint_backend.h"
#include "../glint_float8.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using uint = uint32_t;
#include "build/shaders.inc"
#include "shaders/params.h"

thread_local std::string g_open_error;
constexpr uint64_t BLOCK = 128; // Hadamard block
constexpr NSUInteger LANES = 32; // threads of a simdgroup on Apple GPUs

[[noreturn]] void refuse(const std::string& what) { throw std::runtime_error(what); }
} // namespace

struct glint_tensor {
    uint64_t rows = 0, cols = 0;
    uint32_t dtype = 0; // 0 float32, 1 bfloat16, 2 float16: the shaders' SEL
    id<MTLBuffer> buf;
    NSUInteger at = 0;
    mutable id<MTLBuffer> wide; // the same values in float32, made when a kernel wants them so (as_f32)
};
struct glint_weight {
    uint64_t rows = 0, cols = 0;
    uint32_t bits = 8;
    bool packed = false; // two codes a byte, as uploaded
    id<MTLBuffer> codes;
    NSUInteger at = 0;
    id<MTLBuffer> scale;
    std::string kind; // a float weight's format, as its kernels are named; empty for integers
    id<MTLBuffer> blocks; // its block scales
    uint32_t stride = 0, per_row = 0; // bytes a row of codes and of block scales
};
struct glint_quant {
    uint64_t cols = 0;
    uint32_t bits = 8;
    float alpha = 0;
    id<MTLBuffer> signs;
};
struct glint_buffer {
    uint64_t rows = 0, cols = 0;
    bool wide = false; // float32, else float16
    id<MTLBuffer> buf;
};
struct glint_codes {
    uint64_t rows = 0, cols = 0;
    uint32_t bits = 8;
    id<MTLBuffer> codes, step; // float codes: their float16 values, rows padded to 64
    id<MTLBuffer> scales;      // NVFP4: a byte per 16 columns
};

struct glint_device {
    std::string err;
    id<MTLDevice> mtl;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> stages, tensor; // tensor: nil without Metal 4 tensor operations
    id<MTLLibrary> small, native;  // small-float products: decoded, and on Metal 4.1's types; nil where they do not work
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    id<MTLBuffer> none;      // bound where a launch has no such argument (its kernel does not read it)
    std::string note; // how the integer product was chosen
    bool wide = false, a4 = true, copy = false, profile = false;
    uint64_t attn_bytes = 256ull << 20, pool_bytes = 2048ull << 20;
    uint32_t level = GLINT_LEVEL_GRAPH;

    // the open command buffer, and those committed and not waited for
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    int encoded = 0;
    std::vector<id<MTLCommandBuffer>> flying;

    // freed buffers by size; commands run in order, so one may be encoded again before earlier work on it is done
    std::multimap<NSUInteger, id<MTLBuffer>> pool;
    uint64_t pooled = 0;
    // host arrays of the running commands: used once, free again when the device is idle
    std::vector<id<MTLBuffer>> arenas;
    size_t arena = 0;
    NSUInteger arena_at = 0;

    struct Time { double s = 0; uint64_t n = 0; };
    std::map<std::string, Time> times;
};

namespace {

int fail(glint_device* dev, const std::string& what) {
    if (dev) dev->err = what;
    else g_open_error = what;
    return -1;
}
#define GUARD_BEGIN @autoreleasepool { try {
#define GUARD_END(dev)                                                           \
    }                                                                            \
    catch (const std::bad_alloc&) { return fail(dev, "out of memory"); }         \
    catch (const std::exception& e) { return fail(dev, e.what()); }              \
    catch (...) { return fail(dev, "unknown error"); } }

// ---- commands ----

void flush(glint_device* d) {
    if (!d->cb) return;
    [d->enc endEncoding];
    [d->cb commit];
    d->flying.push_back(d->cb);
    d->enc = nil;
    d->cb = nil;
    d->encoded = 0;
}
// Everything enqueued is done; throws what went wrong on the GPU since the last call.
void wait(glint_device* d) {
    flush(d);
    std::string why;
    if (!d->flying.empty()) [d->flying.back() waitUntilCompleted];
    for (id<MTLCommandBuffer> c : d->flying) {
        [c waitUntilCompleted];
        if (c.error && why.empty()) why = c.error.localizedDescription.UTF8String;
    }
    d->flying.clear();
    d->arena = 0;
    d->arena_at = 0;
    if (!why.empty()) refuse("metal: a command failed on the GPU: " + why);
}

id<MTLBuffer> new_buffer(glint_device* d, NSUInteger bytes) {
    id<MTLBuffer> b = [d->mtl newBufferWithLength:std::max<NSUInteger>(bytes, 16) options:MTLResourceStorageModeShared];
    if (!b) refuse("metal: no memory for a buffer of " + std::to_string(bytes) + " bytes");
    return b;
}
// Sizes are rounded up in steps of an eighth, so that requests of nearly one length share buffers.
NSUInteger size_class(NSUInteger bytes) {
    NSUInteger step = 4096;
    while (step * 16 <= bytes) step *= 2;
    return (std::max<NSUInteger>(bytes, 1) + step - 1) / step * step;
}
id<MTLBuffer> take(glint_device* d, uint64_t bytes) {
    const NSUInteger n = size_class(bytes);
    auto at = d->pool.find(n);
    if (at == d->pool.end()) return new_buffer(d, n);
    id<MTLBuffer> b = at->second;
    d->pool.erase(at);
    d->pooled -= n;
    return b;
}
void give(glint_device* d, id<MTLBuffer> b) {
    if (!b) return;
    if (d->pooled + b.length > d->pool_bytes) return; // freed for good once the commands that use it are done
    d->pooled += b.length;
    d->pool.emplace(b.length, b);
}

struct Bind {
    id<MTLBuffer> b;
    NSUInteger at = 0;
    Bind(id<MTLBuffer> buffer, NSUInteger offset = 0) : b(buffer), at(offset) {}
    Bind(const glint_buffer* x) : b(x ? x->buf : nil) {}
};
// A host array for the commands being encoded.
Bind host(glint_device* d, const void* data, uint64_t bytes) {
    const NSUInteger CHUNK = 1 << 20;
    if (d->arena < d->arenas.size() && d->arena_at + bytes > d->arenas[d->arena].length) d->arena++, d->arena_at = 0;
    if (d->arena < d->arenas.size() && bytes > d->arenas[d->arena].length) d->arenas[d->arena] = new_buffer(d, bytes); // the old one lives until its commands are done
    if (d->arena == d->arenas.size()) d->arenas.push_back(new_buffer(d, std::max<NSUInteger>(CHUNK, bytes)));
    Bind b(d->arenas[d->arena], d->arena_at);
    std::memcpy(static_cast<char*>(b.b.contents) + b.at, data, bytes);
    d->arena_at = (d->arena_at + bytes + 63) / 64 * 64;
    return b;
}

id<MTLComputePipelineState> pipeline(glint_device* d, const std::string& name, uint sel, bool tensor) {
    const std::string key = name + "/" + std::to_string(sel);
    auto at = d->pipelines.find(key);
    if (at != d->pipelines.end()) return at->second;
    NSError* e = nil;
    MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
    [v setConstantValue:&sel type:MTLDataTypeUInt atIndex:0];
    const bool small = !name.compare(0, 6, "fgemm_") || !name.compare(0, 6, "quant_"), native = !name.compare(0, 6, "ngemm_");
    id<MTLFunction> f = [(native ? d->native : small ? d->small : tensor ? d->tensor : d->stages) newFunctionWithName:@(name.c_str()) constantValues:v error:&e];
    id<MTLComputePipelineState> p = f ? [d->mtl newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) refuse("metal: kernel " + name + ": " + (e ? e.localizedDescription.UTF8String : "not in the library"));
    if (p.threadExecutionWidth != LANES) refuse("metal: kernel " + name + " runs on simdgroups of " + std::to_string(p.threadExecutionWidth) + " threads, not 32");
    d->pipelines[key] = p;
    return p;
}

struct Kernel {
    std::string name;
    uint sel = 0;
    bool tensor = false;
};
Kernel of(const char* name, bool wide, uint sel = 0, bool tensor = false) { return {std::string(name) + (wide ? "_f" : "_h"), sel, tensor}; }

// Encode one launch: buffers at 0.., the constants after them. Launches run one after another.
template <class P>
void launch(glint_device* d, const Kernel& k, std::initializer_list<Bind> binds, const P& p, MTLSize grid, NSUInteger group, bool threads, std::initializer_list<NSUInteger> local = {}) {
    if (!grid.width || !grid.height || !grid.depth) return;
    id<MTLComputePipelineState> ps = pipeline(d, k.name, k.sel, k.tensor);
    const NSUInteger room = ps.maxTotalThreadsPerThreadgroup;
    if (threads) group = std::min(group, room);
    else if (group > room) refuse("metal: kernel " + k.name + " needs threadgroups of " + std::to_string(group) + " threads, this GPU gives it " + std::to_string(room));
    if (!d->cb) {
        d->cb = [d->queue commandBuffer];
        d->enc = [d->cb computeCommandEncoder];
        if (!d->enc) {
            d->cb = nil; // or the next launch would encode into nothing and report success
            refuse("metal: no command encoder");
        }
    }
    [d->enc setComputePipelineState:ps];
    NSUInteger i = 0;
    for (const Bind& b : binds) {
        [d->enc setBuffer:b.b ? b.b : d->none offset:b.at atIndex:i++];
    }
    [d->enc setBytes:&p length:sizeof p atIndex:i];
    i = 0;
    for (NSUInteger n : local) [d->enc setThreadgroupMemoryLength:(n + 15) / 16 * 16 atIndex:i++];
    if (threads) [d->enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(std::min(grid.width, group), 1, 1)];
    else [d->enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    if (d->profile) {
        id<MTLCommandBuffer> c = d->cb;
        const size_t arena = d->arena;
        const NSUInteger at = d->arena_at;
        wait(d);
        d->arena = arena; // arrays already placed for the launches that follow
        d->arena_at = at;
        auto& t = d->times[k.name];
        t.s += c.GPUEndTime - c.GPUStartTime;
        t.n++;
    } else if (++d->encoded >= 64) flush(d);
}
// one simdgroup a grid point
template <class P>
void groups(glint_device* d, const Kernel& k, std::initializer_list<Bind> binds, const P& p, uint64_t x, uint64_t y, uint64_t z = 1, std::initializer_list<NSUInteger> local = {}) {
    launch(d, k, binds, p, MTLSizeMake(x, y, z), LANES, false, local);
}
// one thread a grid point
template <class P>
void threads(glint_device* d, const Kernel& k, std::initializer_list<Bind> binds, const P& p, uint64_t x, uint64_t y = 1) {
    launch(d, k, binds, p, MTLSizeMake(x, y, 1), 256, true);
}

// ---- uploads ----

// The caller's bytes as a Metal buffer without copying them: a second, copy-on-write mapping of the pages they are in,
// so they stay valid (and unchanged) after the call, whatever the caller does with its own mapping. Small ones, and any
// the system will not map, are copied.
id<MTLBuffer> adopt(glint_device* d, const void* data, uint64_t bytes, NSUInteger* at) {
    *at = 0;
    if (!d->copy && bytes >= (256u << 10)) {
        const uint64_t page = vm_page_size, p = reinterpret_cast<uint64_t>(data), base = p & ~(page - 1), len = (p + bytes - base + page - 1) & ~(page - 1);
        if ((p & 15) == 0) {
            mach_vm_address_t to = 0;
            vm_prot_t now = 0, most = 0;
            if (mach_vm_remap(mach_task_self(), &to, len, 0, VM_FLAGS_ANYWHERE, mach_task_self(), base, TRUE, &now, &most, VM_INHERIT_NONE) == KERN_SUCCESS) {
                id<MTLBuffer> b = [d->mtl newBufferWithBytesNoCopy:reinterpret_cast<void*>(to) length:len options:MTLResourceStorageModeShared
                                                       deallocator:^(void* q, NSUInteger n) { mach_vm_deallocate(mach_task_self(), reinterpret_cast<mach_vm_address_t>(q), n); }];
                if (b) {
                    *at = p - base;
                    return b;
                }
                mach_vm_deallocate(mach_task_self(), to, len);
            }
        }
    }
    id<MTLBuffer> b = new_buffer(d, bytes);
    std::memcpy(b.contents, data, bytes);
    return b;
}

float widen(uint32_t dtype, const void* p, uint64_t i) {
    if (dtype == 0) { float f; std::memcpy(&f, static_cast<const char*>(p) + 4 * i, 4); return f; }
    uint16_t h;
    std::memcpy(&h, static_cast<const char*>(p) + 2 * i, 2);
    if (dtype == 1) { const uint32_t u = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
    __fp16 half;
    std::memcpy(&half, &h, 2);
    return half;
}
// A constant's values in float32, for the kernels that take them so (norms, biases, convolution kernels).
Bind as_f32(glint_device* d, const glint_tensor* t) {
    if (t->dtype == 0) return Bind(t->buf, t->at);
    if (!t->wide) {
        const uint64_t n = t->rows * t->cols;
        id<MTLBuffer> b = new_buffer(d, n * 4);
        const char* p = static_cast<const char*>(t->buf.contents) + t->at;
        for (uint64_t i = 0; i < n; i++) static_cast<float*>(b.contents)[i] = widen(t->dtype, p, i);
        t->wide = b;
    }
    return Bind(t->wide);
}

// ---- checks ----

// The one kind (float32: true) of a call's buffers. A float32 buffer beside the working precision's is refused, and so
// is one given to an operation that does not take them.
bool kind(const glint_device* d, const char* what, std::initializer_list<const glint_buffer*> bufs, bool takes_f32 = true) {
    const bool w = (*bufs.begin())->wide;
    for (const glint_buffer* b : bufs)
        if (b && b->wide != w) refuse(std::string(what) + ": float32 and float16 buffers in one call");
    if (w && !d->wide && !takes_f32) refuse(std::string(what) + ": does not take float32 buffers");
    return w;
}
void need(bool ok, const char* why) {
    if (!ok) refuse(why);
}
bool holds(const glint_tensor* t, uint64_t n) { return t->rows * t->cols == n; }

// Can the GEMM in use be trusted here: every sum of small random products, the extreme codes among them.
bool gemm_is_exact(glint_device* d, uint32_t bits);

// Are the small-float products right here: every format against the CPU, on random codes.
bool floats_are_right(glint_device* d);

// The small-float products, after the integer ones were found to work. A library that does not compile or is wrong is dropped.
template <class Library>
void compile_floats(glint_device* d, const std::string& fp8, const Library& library) {
    std::string why;
    const auto keep = [&](id<MTLLibrary> __strong& mine) {
        try {
            if (mine && floats_are_right(d)) return true;
            if (mine) why = "its sums are not right";
        } catch (const std::exception& e) { why = e.what(); }
        mine = nil;
        for (auto at = d->pipelines.begin(); at != d->pipelines.end();) at = at->first.find("gemm_fp8") == 1 || at->first.find("gemm_mxfp") == 1 || at->first.find("gemm_fp4") == 1 || at->first.find("gemm_nvfp4") == 1 ? d->pipelines.erase(at) : std::next(at);
        return false;
    };
    std::tie(d->small, why) = library({SHADER_PARAMS, SHADER_COMMON, SHADER_TENSOR, SHADER_FLOAT8}, 4 << 16);
    if (!keep(d->small)) {
        if (fp8 != "auto") refuse("fp8=" + fp8 + ": the small-float products do not work here: " + why);
        d->note += "; no small floats: " + why.substr(0, 60);
        return;
    }
    if (fp8 == "decode") return;
    @try { std::tie(d->native, why) = library({SHADER_PARAMS, SHADER_COMMON, SHADER_TENSOR, SHADER_FLOAT8, SHADER_FLOAT8_NATIVE}, 4 << 16 | 1); }
    @catch (NSException* x) { why = x.reason.UTF8String; } // a system that does not know the language version may throw
    if (keep(d->native)) d->note += ", FP8 and MX types";
    else if (fp8 == "native") refuse("fp8=native: Metal 4.1's FP8 and MX types do not work here: " + why);
}

void compile(glint_device* d, const std::string& gemm, const std::string& fp8) {
    const auto library = [&](std::initializer_list<const char*> parts, int msl) -> std::pair<id<MTLLibrary>, std::string> {
        NSMutableString* src = [NSMutableString new];
        for (const char* p : parts) [src appendString:@(p)];
        MTLCompileOptions* o = [MTLCompileOptions new];
        if (msl) o.languageVersion = static_cast<MTLLanguageVersion>(msl); // major << 16 | minor
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = NO; // infinities are used, and results should not depend on reordering
#pragma clang diagnostic pop
        NSError* e = nil;
        id<MTLLibrary> lib = [d->mtl newLibraryWithSource:src options:o error:&e];
        return {lib, lib ? "" : e.localizedDescription.UTF8String};
    };
    std::string why;
    std::tie(d->stages, why) = library({SHADER_PARAMS, SHADER_COMMON, SHADER_STAGES, SHADER_ATTENTION, SHADER_GDN}, 0);
    if (!d->stages) refuse("the shaders do not compile here: " + why);
    if (gemm != "simd") {
        std::tie(d->tensor, why) = library({SHADER_PARAMS, SHADER_COMMON, SHADER_TENSOR}, 4 << 16);
        try {
            if (d->tensor && gemm_is_exact(d, 8) && gemm_is_exact(d, 4)) {
                d->note = "tensor operations";
                compile_floats(d, fp8, library);
                return;
            }
            if (d->tensor) why = "its sums are not exact";
        } catch (const std::exception& e) { why = e.what(); }
        if (gemm == "tensor") refuse("gemm=tensor: Metal 4 tensor operations do not work here: " + why);
        d->tensor = nil;
        d->pipelines.clear();
    }
    if (!gemm_is_exact(d, 8)) refuse("the integer product on simdgroup matrices is not exact on this GPU");
    d->note = "simdgroup matrices";
}

struct Temps {
    glint_device* dev;
    std::vector<id<MTLBuffer>> bufs;
    explicit Temps(glint_device* d) : dev(d) {}
    Temps(const Temps&) = delete;
    Temps& operator=(const Temps&) = delete;
    ~Temps() { for (id<MTLBuffer> b : bufs) give(dev, b); }
    id<MTLBuffer> get(uint64_t bytes) {
        bufs.push_back(take(dev, bytes));
        return bufs.back();
    }
};

bool is_float(uint32_t bits) { return bits == GLINT_CODES_E4M3 || bits == GLINT_CODES_NVFP4; }
uint padded(uint64_t cols) { return static_cast<uint>((cols + 63) / 64 * 64); } // a row of float codes

// sums or scaled floats of codes a and weight w; `out` holds int32 when raw
void gemm(glint_device* d, const glint_codes* a, const glint_weight* w, id<MTLBuffer> out, bool raw, bool wide) {
    const GemmP p{static_cast<uint>(a->rows), static_cast<uint>(w->rows), static_cast<uint>(w->cols)};
    if ((is_float(a->bits)) != !w->kind.empty()) refuse("glint_gemm: a float weight needs float codes, and an integer weight integer codes");
    if (a->bits == GLINT_CODES_NVFP4 && w->kind != "nvfp4") refuse("glint_gemm: NVFP4 codes multiply NVFP4 weights only");
    if (raw && is_float(a->bits)) refuse("glint_gemm_i32: float codes have no integer sums");
    if (!p.T || !p.O) return;
    if (is_float(a->bits)) {
        const uint K = padded(p.K);
        const bool native = d->native && w->kind != "nvfp4" && K == p.K; // its operand is the weight as it is, unpadded
        groups(d, {(native ? "ngemm_" : "fgemm_") + w->kind + (wide ? "_f" : "_h")}, {a->codes, Bind(w->codes, w->at), w->blocks, a->step, w->scale, out},
               FloatP{p.T, p.O, K, p.K, w->stride, w->per_row}, (p.O + 31) / 32, (p.T + 31) / 32, 1, {32 * 64 * 2});
        return;
    }
    const std::string bits = w->packed ? "gemm4" : "gemm8", end = raw ? "_i32" : wide ? "_f" : "_h";
    if (d->tensor) groups(d, {bits + end, 0, true}, {a->codes, Bind(w->codes, w->at), a->step, w->scale, out}, p, (p.O + 31) / 32, (p.T + 31) / 32);
    else // 4 simdgroups of 32 x 16 outputs
        launch(d, {"gemm_simd" + end, p.K % 4 == 0, false}, {a->codes, Bind(w->codes, w->at), a->step, w->scale, out}, p, MTLSizeMake((p.O + 63) / 64, (p.T + 31) / 32, 1), 128, false,
               {32 * 32 * 4, 4 * 16 * 32 * 4});
}

// A float weight as uploaded: codes and block scales as they are, but for a power of two that moves from a row's E8M0 bytes
// into its float32 scale, so that every product of a code and its block scale is a float16. Throws where none does that.
void upload_float(glint_device* d, const glint_float_format& f, const void* codes, const void* block_scales, uint64_t rows, uint64_t cols, const float* scale, glint_weight* w) {
    const struct { glint_float_format f; const char* name; } known[] = {{glf::FP8, "fp8"}, {glf::FP8_E5M2, "fp8e5m2"}, {glf::FP4, "fp4"}, {glf::MXFP8, "mxfp8"}, {glf::MXFP4, "mxfp4"}, {glf::NVFP4, "nvfp4"}};
    for (const auto& k : known)
        if (k.f.element == f.element && k.f.scale_type == f.scale_type && k.f.block == f.block) w->kind = k.name;
    std::vector<uint16_t> values;
    std::vector<float> moved;
    const std::string bad = glf::widen(f, codes, block_scales, rows, cols, scale, &values, &moved); // for its checks, and the shift of each row
    if (!bad.empty()) refuse("glint_weight_upload_float: " + bad);
    if (w->kind.empty()) refuse("glint_weight_upload_float: this pair of elements and block scales has no kernel here");
    w->rows = rows, w->cols = cols, w->bits = f.element == GLINT_ELEMENT_E2M1 ? 4 : 8;
    w->stride = static_cast<uint32_t>(w->bits == 4 ? (cols + 1) / 2 : cols);
    w->codes = adopt(d, codes, rows * w->stride, &w->at);
    w->scale = new_buffer(d, rows * 4);
    std::memcpy(w->scale.contents, scale, rows * 4);
    if (!f.block) return;
    w->per_row = static_cast<uint32_t>((cols + f.block - 1) / f.block);
    w->blocks = new_buffer(d, rows * w->per_row);
    std::memcpy(w->blocks.contents, block_scales, rows * w->per_row);
    if (f.scale_type != GLINT_SCALE_E8M0) return;
    std::memcpy(w->scale.contents, moved.data(), rows * 4);
    uint8_t* b = static_cast<uint8_t*>(w->blocks.contents);
    for (uint64_t r = 0; r < rows; r++) {
        const int shift = moved[r] == 0 ? 0 : std::ilogb(scale[r]) - std::ilogb(moved[r]);
        for (uint32_t k = 0; k < w->per_row; k++, b++) *b = static_cast<uint8_t>(std::min(std::max(static_cast<int>(*b) + shift, 1), 254)); // only a block of zeros reaches an end
    }
}

bool floats_are_right(glint_device* d) {
    const uint64_t T = 33, O = 35, K = 192;
    uint64_t s = 9;
    const auto next = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<uint8_t>(s >> 56); };
    for (const glint_float_format& f : {glf::FP8, glf::FP8_E5M2, glf::FP4, glf::MXFP8, glf::MXFP4, glf::NVFP4}) {
        std::vector<uint8_t> codes(O * K), blocks(O * K / 16);
        for (auto& c : codes) c = next();
        if (f.element == GLINT_ELEMENT_E4M3) for (auto& c : codes) if ((c & 0x7F) == 0x7F) c ^= 1;
        if (f.element == GLINT_ELEMENT_E5M2) for (auto& c : codes) if ((c & 0x7F) >= 0x7C) c &= 0x83;
        for (auto& b : blocks) b = static_cast<uint8_t>(f.scale_type == GLINT_SCALE_E4M3 ? 1 + next() % 126 : 122 + next() % 8);
        const std::vector<float> one(O, 0.75f);
        glint_weight w;
        upload_float(d, f, codes.data(), blocks.data(), O, K, one.data(), &w);
        std::vector<uint16_t> values;
        std::vector<float> scale;
        glf::widen(f, codes.data(), blocks.data(), O, K, one.data(), &values, &scale);
        Temps t(d);
        glint_codes a;
        a.rows = T, a.cols = K, a.bits = GLINT_CODES_E4M3, a.codes = t.get(T * K * 2), a.step = t.get(T * 4);
        for (uint64_t i = 0; i < T * K; i++) {
            const uint8_t c = next();
            glf::to_fp16(glf::e4m3_value((c & 0x7F) == 0x7F ? c ^ 1 : c), static_cast<uint16_t*>(a.codes.contents) + i);
        }
        for (uint64_t r = 0; r < T; r++) static_cast<float*>(a.step.contents)[r] = 0.5f;
        id<MTLBuffer> out = t.get(T * O * 4);
        gemm(d, &a, &w, out, false, true);
        wait(d);
        for (uint64_t r = 0; r < T; r++)
            for (uint64_t o = 0; o < O; o++) {
                double sum = 0, size = 0;
                for (uint64_t k = 0; k < K; k++) {
                    const double v = static_cast<double>(glf::fp16_value(static_cast<uint16_t*>(a.codes.contents)[r * K + k])) * glf::fp16_value(values[o * K + k]);
                    sum += v, size += std::fabs(v);
                }
                const double by = 0.5 * scale[o];
                if (!(std::fabs(static_cast<float*>(out.contents)[r * O + o] - sum * by) <= 1e-5 * size * by)) return false;
            }
    }
    return true;
}

bool gemm_is_exact(glint_device* d, uint32_t bits) {
    const uint64_t T = 37, O = 70, K = 1408;
    std::vector<int8_t> a(T * K), w(O * K);
    std::vector<uint8_t> packed(O * K / 2);
    uint64_t s = 5;
    const auto next = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<int8_t>(s >> 56); };
    for (auto& v : a) v = next();
    for (auto& v : w) v = bits == 4 ? next() >> 4 : next();
    for (uint64_t k = 0; k < K; k++) a[k] = -128, w[k] = bits == 4 ? -8 : -128, w[K + k] = bits == 4 ? 7 : 127;
    for (uint64_t i = 0; i < w.size(); i++) packed[i / 2] |= static_cast<uint8_t>((w[i] & 15) << (4 * (i & 1)));
    Temps t(d);
    glint_codes c;
    c.rows = T, c.cols = K, c.codes = t.get(a.size()), c.step = t.get(T * 4);
    std::memcpy(c.codes.contents, a.data(), a.size());
    glint_weight m;
    m.rows = O, m.cols = K, m.bits = bits, m.packed = bits == 4, m.codes = t.get(w.size()), m.scale = t.get(O * 4);
    std::memcpy(m.codes.contents, bits == 4 ? static_cast<const void*>(packed.data()) : w.data(), bits == 4 ? packed.size() : w.size());
    id<MTLBuffer> out = t.get(T * O * 4);
    gemm(d, &c, &m, out, true, false);
    wait(d);
    const int32_t* got = static_cast<const int32_t*>(out.contents);
    for (uint64_t r = 0; r < T; r++)
        for (uint64_t o = 0; o < O; o++) {
            int32_t sum = 0;
            for (uint64_t k = 0; k < K; k++) sum += a[r * K + k] * w[o * K + k];
            if (got[r * O + o] != sum) return false;
        }
    return true;
}

void linear(glint_device* d, const glint_buffer* x, const glint_tensor* w, const glint_tensor* bias, glint_buffer* out) {
    const LinearP p{static_cast<uint>(x->rows), static_cast<uint>(w->rows), static_cast<uint>(w->cols), bias != nullptr};
    const Bind b = bias ? as_f32(d, bias) : Bind(id<MTLBuffer>(nil));
    if (d->tensor) groups(d, {"linear_t" + std::to_string(w->dtype) + (x->wide ? "_f" : "_h"), 0, true}, {x, Bind(w->buf, w->at), b, out}, p, (p.O + 31) / 32, (p.T + 31) / 32);
    else groups(d, of("linear", x->wide, w->dtype), {x, Bind(w->buf, w->at), b, out}, p, p.O, p.T);
}

// Step 1 of every attention: see `prepare` in shaders/attention.metal.
struct Turn {
    std::vector<float> inv; // one frequency a pair
    uint dist = 0;
    std::vector<int32_t> pos;      // [lists, T]; empty: pos0 + row
    std::vector<uint32_t> axis_of; // the list each pair reads; empty: the first
    uint64_t pos0 = 0;
    float span = 0, beta = 0;
};
void prepare(glint_device* d, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* qn, const glint_tensor* kn, float eps, const Turn& t) {
    const uint64_t T = qkv->rows;
    PrepP p{};
    p.cols = qkv->cols, p.D = s->head_dim, p.H = s->heads, p.NH = s->heads + s->kv_heads;
    p.T = T, p.pairs = t.inv.size(), p.dist = t.dist;
    p.has_norm = (qn ? 1 : 0) | (kn ? 2 : 0), p.has_pos = !t.pos.empty();
    p.eps = eps, p.span = t.span, p.beta = t.beta, p.pos0 = t.pos0;
    const Bind none(id<MTLBuffer>(nil));
    if (!T) return;
    std::vector<uint32_t> axis_of = t.axis_of;
    axis_of.resize(t.inv.size());
    groups(d, of("prepare", qkv->wide),
           {qkv, qn ? as_f32(d, qn) : none, kn ? as_f32(d, kn) : none, t.inv.empty() ? none : host(d, t.inv.data(), t.inv.size() * 4),
            t.pos.empty() ? none : host(d, t.pos.data(), t.pos.size() * 4), axis_of.empty() ? none : host(d, axis_of.data(), axis_of.size() * 4)},
           p, p.NH, T);
}
// 1 / base^(2i / width), in float32 as the reference backend forms it
std::vector<float> frequencies(double base, uint64_t n, uint64_t width) {
    std::vector<float> inv(n);
    for (uint64_t i = 0; i < n; i++) inv[i] = 1.0f / std::pow(static_cast<float>(base), static_cast<float>(2 * i) / static_cast<float>(width));
    return inv;
}

// The row before each row along its own chain (-1: none); a NULL context, or one with no rows after the state, is one chain.
std::vector<int32_t> predecessors(const glint_run_context* ctx, uint64_t T) {
    std::vector<int32_t> pred(T);
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T;
    for (uint64_t t = 0; t < T; t++) {
        const bool first = t >= state && (t == state || ctx->group[t] != ctx->group[t - 1]);
        pred[t] = static_cast<int32_t>(first ? state : t) - 1;
    }
    return pred;
}
std::vector<int32_t> branch_positions(const glint_run_context* ctx, uint64_t T) {
    const std::vector<int32_t> pred = predecessors(ctx, T);
    std::vector<int32_t> pos(T);
    for (uint64_t t = 0; t < T; t++) pos[t] = pred[t] < 0 ? static_cast<int32_t>(ctx ? ctx->pos0 : 0) : pos[pred[t]] + 1;
    return pos;
}
// [n][K]: the rows under the K taps of rows [t0, t0 + n), the row itself last
std::vector<int32_t> taps_of(const std::vector<int32_t>& pred, uint64_t t0, uint64_t n, uint64_t K) {
    std::vector<int32_t> src(n * K);
    for (uint64_t r = 0; r < n; r++) {
        int32_t at = static_cast<int32_t>(t0 + r);
        for (uint64_t i = K; i-- > 0;) {
            src[r * K + i] = at;
            if (at >= 0) at = pred[at];
        }
    }
    return src;
}
} // namespace

extern "C" {

uint32_t glint_abi_version(void) { return GLINT_ABI_VERSION; }
const char* glint_backend_name(void) { return "metal"; }

int glint_open(const char* options, glint_device** out) {
    if (!out) return fail(nullptr, "glint_open: out is NULL");
    *out = nullptr;
    GUARD_BEGIN
    std::unique_ptr<glint_device> dev(new glint_device());
    std::string gemm = "auto", fp8 = "auto", opts = options ? options : "";
    long device = -1;
    for (size_t at = 0; at < opts.size();) {
        const size_t end = std::min(opts.find(';', at), opts.size());
        const std::string kv = opts.substr(at, end - at);
        at = end + 1;
        if (kv.empty()) continue;
        const size_t eq = kv.find('=');
        const std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
        const auto number = [&](long least) {
            char* stop = nullptr;
            const long n = std::strtol(val.c_str(), &stop, 10);
            if (val.empty() || *stop || n < least) refuse("metal backend: option " + key + " takes a number of at least " + std::to_string(least));
            return n;
        };
        const auto flag = [&] {
            if (val != "0" && val != "1") refuse("metal backend: option " + key + " is 0 or 1");
            return val == "1";
        };
        if (key == "device") device = number(0);
        else if (key == "float" && (val == "16" || val == "32")) dev->wide = val == "32";
        else if (key == "gemm" && (val == "auto" || val == "tensor" || val == "simd")) gemm = val;
        else if (key == "fp8" && (val == "auto" || val == "native" || val == "decode")) fp8 = val;
        else if (key == "a4") dev->a4 = flag();
        else if (key == "copy") dev->copy = flag();
        else if (key == "profile") dev->profile = flag();
        else if (key == "attn_mb") dev->attn_bytes = static_cast<uint64_t>(number(1)) << 20;
        else if (key == "pool_mb") dev->pool_bytes = static_cast<uint64_t>(number(0)) << 20;
        else if (key == "level" && (val == "stages" || val == "blocks" || val == "graph"))
            dev->level = val == "stages" ? GLINT_LEVEL_STAGES : val == "blocks" ? GLINT_LEVEL_BLOCKS : GLINT_LEVEL_GRAPH;
        else refuse("metal backend: unknown option '" + kv + "' (known: device=N, float=16|32, gemm=auto|tensor|simd, fp8=auto|native|decode, a4=0|1, attn_mb=N, pool_mb=N, copy=0|1, profile=0|1, level=stages|blocks|graph)");
    }
    if (device < 0) dev->mtl = MTLCreateSystemDefaultDevice();
    else {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (static_cast<NSUInteger>(device) >= all.count) refuse("metal backend: device=" + std::to_string(device) + ": this system has " + std::to_string(all.count));
        dev->mtl = all[device];
    }
    if (!dev->mtl) refuse("metal backend: this process sees no Metal device");
    if (![dev->mtl supportsFamily:MTLGPUFamilyApple7] || !dev->mtl.hasUnifiedMemory) refuse("metal backend: needs an Apple silicon GPU (M1 or later)");
    dev->queue = [dev->mtl newCommandQueue];
    if (!dev->queue) refuse("metal backend: no command queue");
    dev->none = new_buffer(dev.get(), 256);
    compile(dev.get(), gemm, fp8);
    if (fp8 != "auto" && !dev->small) refuse("fp8=" + fp8 + ": needs Metal 4 tensor operations");
    dev->times.clear();
    *out = dev.release();
    return 0;
    GUARD_END(nullptr)
}

void glint_close(glint_device* dev) {
    if (!dev) return;
    @autoreleasepool {
        try { wait(dev); } catch (...) {}
        if (dev->profile) {
            std::vector<std::pair<double, std::string>> rows;
            double all = 0;
            for (const auto& [name, t] : dev->times) rows.push_back({t.s, name}), all += t.s;
            std::sort(rows.rbegin(), rows.rend());
            for (const auto& [s, name] : rows)
                std::fprintf(stderr, "metal profile: %-14s %8llu launches %10.3f ms %5.1f%%\n", name.c_str(), static_cast<unsigned long long>(dev->times[name].n), s * 1e3, 100 * s / all);
        }
        delete dev;
    }
}

const char* glint_last_error(glint_device* dev) { return dev ? dev->err.c_str() : g_open_error.c_str(); }

int glint_get_caps(glint_device* dev, glint_caps* caps) {
    if (!dev || !caps) return fail(dev, "glint_get_caps: NULL argument");
    if (caps->struct_size != sizeof(glint_caps)) return fail(dev, "glint_get_caps: struct_size mismatch");
    GUARD_BEGIN
    std::memset(caps, 0, sizeof(*caps));
    caps->struct_size = sizeof(glint_caps);
    caps->abi_version = GLINT_ABI_VERSION;
    caps->flags = GLINT_CAP_ASYNC | GLINT_CAP_STAGES | GLINT_CAP_BLOCKS | GLINT_CAP_WHOLE_FORWARD;
    caps->preferred_level = dev->level;
    caps->float_bits = dev->wide ? 32 : 16;
    const auto list = [&](uint8_t w, uint8_t a) { caps->precisions[caps->n_precisions++] = {w, a, 0, 1.0f}; }; // one rate: README.md
    list(8, 8);
    if (dev->tensor) list(4, 8); // int4 is an operand type of the tensor operations
    if (dev->a4) {
        list(8, 4);
        list(4, 4);
        if (!dev->tensor) list(4, 8);
    }
    std::snprintf(caps->preferred_build, sizeof(caps->preferred_build), "w8a8");
    caps->memory_total = dev->mtl.recommendedMaxWorkingSetSize;
    const uint64_t used = dev->mtl.currentAllocatedSize;
    caps->memory_free = used < caps->memory_total ? caps->memory_total - used : 0;
    std::snprintf(caps->device_name, sizeof(caps->device_name), "%s, integer products on %s (checked at open)", dev->mtl.name.UTF8String, dev->note.c_str());
    return 0;
    GUARD_END(dev)
}

int glint_get_features(glint_device* dev, glint_features* f) {
    if (!dev || !f) return fail(dev, "glint_get_features: NULL argument");
    if (f->struct_size < 2 * sizeof(uint32_t)) return fail(dev, "glint_get_features: struct_size too small");
    glint_features mine{};
    mine.struct_size = std::min<uint32_t>(f->struct_size, sizeof(glint_features));
    mine.feature_level = GLINT_ABI_FEATURE_LEVEL_ENCODER;
    mine.ops = GLINT_OP_ADD | GLINT_OP_LINEAR_BIAS | GLINT_OP_ATTENTION_ROPE | GLINT_OP_GATE | GLINT_OP_GDN | GLINT_OP_POINTER_HEAD | GLINT_OP_MASK_BRANCH |
               GLINT_OP_GDN_BRANCH | GLINT_OP_SCATTER | GLINT_OP_LAYERNORM | GLINT_OP_GELU | GLINT_OP_MERGE_ROWS | GLINT_OP_CONV2D_GATE | GLINT_OP_ATTENTION_AXIAL |
               GLINT_OP_CONV_BRANCH | GLINT_OP_ATTENTION_TABLE | GLINT_OP_ACTIVATE | GLINT_OP_MASK_NEAR | GLINT_OP_ROPE_NO_NORM | GLINT_OP_CONV2D_DEPTHWISE | GLINT_OP_SILU |
               GLINT_OP_GELU_TANH | GLINT_OP_ATTENTION_AXES;
    for (uint32_t k : {GLINT_BLOCK_CONV, GLINT_BLOCK_ATTENTION, GLINT_BLOCK_FFN, GLINT_BLOCK_GDN, GLINT_BLOCK_GATED_ATTENTION, GLINT_BLOCK_CONV_BRANCH, GLINT_BLOCK_PLAIN_ATTENTION,
                       GLINT_BLOCK_ENCODER_ATTENTION, GLINT_BLOCK_ENCODER_FFN})
        mine.block_kinds |= 1ull << k;
    mine.flags = GLINT_FEATURE_PRENORM | GLINT_FEATURE_BRANCH | GLINT_FEATURE_GRAPH_POINTER | GLINT_FEATURE_GRAPH_FEATURES | GLINT_FEATURE_BUFFER_F32 | GLINT_FEATURE_FULL_ATTENTION |
                 GLINT_FEATURE_GRAPH_POINTER_LAYERNORM | GLINT_FEATURE_GRAPH_TAPS | GLINT_FEATURE_UNGATED | GLINT_FEATURE_GRAPH_SCORER | GLINT_FEATURE_CAUSAL_F32;
    if (dev->small) mine.flags |= GLINT_FEATURE_FLOAT_CODES;
    std::memcpy(f, &mine, mine.struct_size);
    return 0;
}

int glint_sync(glint_device* dev) {
    if (!dev) return fail(dev, "glint_sync: NULL argument");
    GUARD_BEGIN
    wait(dev);
    return 0;
    GUARD_END(dev)
}

/* ------------------------------------------------------------------ uploads */

int glint_tensor_upload(glint_device* dev, uint32_t dtype, const void* data, uint64_t rows, uint64_t cols, glint_tensor** out) {
    if (!dev || !data || !out) return fail(dev, "glint_tensor_upload: NULL argument");
    GUARD_BEGIN
    need(dtype == GLINT_DTYPE_F32 || dtype == GLINT_DTYPE_BF16 || dtype == GLINT_DTYPE_F16, "glint_tensor_upload: unknown dtype");
    need(rows * cols < (1ull << 32), "glint_tensor_upload: more than 2^32 values");
    std::unique_ptr<glint_tensor> t(new glint_tensor());
    t->rows = rows, t->cols = cols, t->dtype = dtype - 1;
    t->buf = adopt(dev, data, rows * cols * (dtype == GLINT_DTYPE_F32 ? 4 : 2), &t->at);
    *out = t.release();
    return 0;
    GUARD_END(dev)
}
void glint_tensor_free(glint_device*, glint_tensor* t) { @autoreleasepool { delete t; } }

int glint_weight_upload(glint_device* dev, uint32_t bits, const void* codes, uint64_t rows, uint64_t cols, const float* scale, glint_weight** out) {
    if (!dev || !codes || !scale || !out) return fail(dev, "glint_weight_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_weight_upload: bits must be 8 or 4");
    GUARD_BEGIN
    need(rows * cols < (1ull << 32), "glint_weight_upload: more than 2^32 values"); // the shaders index in 32 bits
    std::unique_ptr<glint_weight> w(new glint_weight());
    w->rows = rows, w->cols = cols, w->bits = bits;
    w->packed = bits == 4 && dev->tensor && cols % 2 == 0;
    if (bits == 8) w->codes = adopt(dev, codes, rows * cols, &w->at);
    else if (w->packed) w->codes = adopt(dev, codes, rows * cols / 2, &w->at);
    else { // no 4-bit operand here: a byte a code
        w->codes = new_buffer(dev, rows * cols);
        const uint8_t* p = static_cast<const uint8_t*>(codes);
        int8_t* o = static_cast<int8_t*>(w->codes.contents);
        for (uint64_t r = 0; r < rows; r++, p += (cols + 1) / 2)
            for (uint64_t c = 0; c < cols; c++) o[r * cols + c] = static_cast<int8_t>(static_cast<uint8_t>(p[c / 2] >> (4 * (c & 1))) << 4) >> 4;
    }
    w->scale = new_buffer(dev, rows * 4);
    std::memcpy(w->scale.contents, scale, rows * 4);
    *out = w.release();
    return 0;
    GUARD_END(dev)
}
int glint_weight_upload_float(glint_device* dev, const glint_float_format* format, const void* codes, const void* block_scales, uint64_t rows, uint64_t cols, const float* scale,
                              glint_weight** out) {
    if (!dev || !format || !codes || !scale || !out) return fail(dev, "glint_weight_upload_float: NULL argument");
    if (!dev->small) return fail(dev, "glint_weight_upload_float: this system has no small-float products (needs Metal 4 tensor operations)");
    GUARD_BEGIN
    need(rows && cols && rows * cols < (1ull << 32), "glint_weight_upload_float: rows and cols must not be 0, nor the weight have more than 2^32 values");
    std::unique_ptr<glint_weight> w(new glint_weight());
    upload_float(dev, *format, codes, block_scales, rows, cols, scale, w.get());
    *out = w.release();
    return 0;
    GUARD_END(dev)
}
int glint_get_float_formats(glint_device* dev, glint_float_support* list, uint32_t cap, uint32_t* n) {
    if (!dev || !n || (cap && !list)) return fail(dev, "glint_get_float_formats: NULL argument");
    GUARD_BEGIN
    std::vector<glint_float_support> mine;
    if (dev->small) {
        for (const glint_float_format& f : {glf::FP8, glf::FP8_E5M2, glf::MXFP8, glf::MXFP4, glf::NVFP4, glf::FP4}) mine.push_back({f, GLINT_CODES_E4M3, 16, 0, 0});
        mine.push_back({glf::NVFP4, GLINT_CODES_NVFP4, 16, 0, 0});
    }
    glf::list_formats(mine, list, cap, n);
    return 0;
    GUARD_END(dev)
}
void glint_weight_free(glint_device*, glint_weight* w) { @autoreleasepool { delete w; } }

int glint_quant_upload(glint_device* dev, const int8_t* signs, uint64_t cols, float alpha, uint32_t bits, glint_quant** out) {
    if (dev && out && is_float(bits)) {
        GUARD_BEGIN
        need(dev->small, "glint_quant_upload: this system has no small-float products");
        std::unique_ptr<glint_quant> q(new glint_quant());
        q->cols = cols, q->bits = bits;
        *out = q.release();
        return 0;
        GUARD_END(dev)
    }
    if (!dev || !signs || !out) return fail(dev, "glint_quant_upload: NULL argument");
    if (bits != 8 && bits != 4) return fail(dev, "glint_quant_upload: bits must be 8 or 4");
    if (cols % BLOCK) return fail(dev, "glint_quant_upload: width must be a multiple of 128");
    for (uint64_t i = 0; i < cols; i++)
        if (signs[i] != 1 && signs[i] != -1) return fail(dev, "glint_quant_upload: signs must be +1 or -1");
    GUARD_BEGIN
    std::unique_ptr<glint_quant> q(new glint_quant());
    q->cols = cols, q->bits = bits, q->alpha = alpha;
    q->signs = new_buffer(dev, cols);
    std::memcpy(q->signs.contents, signs, cols);
    *out = q.release();
    return 0;
    GUARD_END(dev)
}
void glint_quant_free(glint_device*, glint_quant* q) { @autoreleasepool { delete q; } }

/* ------------------------------------------------------------------ buffers */

static int alloc_buffer(glint_device* dev, uint64_t rows, uint64_t cols, bool wide, glint_buffer** out) {
    if (!dev || !out) return fail(dev, "glint_buffer_alloc: NULL argument");
    GUARD_BEGIN
    need(rows * cols < (1ull << 32), "glint_buffer_alloc: more than 2^32 values");
    std::unique_ptr<glint_buffer> b(new glint_buffer());
    b->rows = rows, b->cols = cols, b->wide = wide;
    b->buf = take(dev, rows * cols * (wide ? 4 : 2));
    *out = b.release();
    return 0;
    GUARD_END(dev)
}
int glint_buffer_alloc(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out) { return alloc_buffer(dev, rows, cols, dev && dev->wide, out); }
int glint_buffer_alloc_f32(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out) { return alloc_buffer(dev, rows, cols, true, out); }
void glint_buffer_free(glint_device* dev, glint_buffer* b) {
    if (!b) return;
    @autoreleasepool {
        give(dev, b->buf);
        delete b;
    }
}

int glint_codes_alloc(glint_device* dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes** out) {
    if (!dev || !out) return fail(dev, "glint_codes_alloc: NULL argument");
    if (bits != 8 && bits != 4 && !(is_float(bits) && dev->small)) return fail(dev, "glint_codes_alloc: bits must be 8 or 4, or a float code type this system multiplies");
    GUARD_BEGIN
    need(rows * cols < (1ull << 32), "glint_codes_alloc: more than 2^32 values");
    std::unique_ptr<glint_codes> c(new glint_codes());
    c->rows = rows, c->cols = cols, c->bits = bits;
    c->codes = take(dev, is_float(bits) ? rows * padded(cols) * 2 : rows * cols);
    if (bits == GLINT_CODES_NVFP4) c->scales = take(dev, rows * ((cols + 15) / 16));
    c->step = take(dev, rows * 4);
    *out = c.release();
    return 0;
    GUARD_END(dev)
}
void glint_codes_free(glint_device* dev, glint_codes* c) {
    if (!c) return;
    @autoreleasepool {
        give(dev, c->codes);
        give(dev, c->step);
        give(dev, c->scales);
        delete c;
    }
}

int glint_buffer_read(glint_device* dev, const glint_buffer* b, uint64_t row0, uint64_t nrows, float* out) {
    if (!dev || !b || !out) return fail(dev, "glint_buffer_read: NULL argument");
    if (row0 > b->rows || nrows > b->rows - row0) return fail(dev, "glint_buffer_read: rows out of range");
    GUARD_BEGIN
    wait(dev);
    const uint64_t n = nrows * b->cols, at = row0 * b->cols;
    if (b->wide) std::memcpy(out, static_cast<const float*>(b->buf.contents) + at, n * 4);
    else {
        const __fp16* p = static_cast<const __fp16*>(b->buf.contents) + at;
        for (uint64_t i = 0; i < n; i++) out[i] = p[i];
    }
    return 0;
    GUARD_END(dev)
}
int glint_buffer_write(glint_device* dev, glint_buffer* b, const float* data) {
    if (!dev || !b || !data) return fail(dev, "glint_buffer_write: NULL argument");
    GUARD_BEGIN
    wait(dev); // the memory may still belong to a request before
    const uint64_t n = b->rows * b->cols;
    if (b->wide) std::memcpy(b->buf.contents, data, n * 4);
    else {
        __fp16* p = static_cast<__fp16*>(b->buf.contents);
        for (uint64_t i = 0; i < n; i++) p[i] = static_cast<__fp16>(data[i]);
    }
    return 0;
    GUARD_END(dev)
}
int glint_codes_read(glint_device* dev, const glint_codes* c, int8_t* codes, float* step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_read: NULL argument");
    GUARD_BEGIN
    wait(dev);
    if (is_float(c->bits)) {
        const uint64_t K = padded(c->cols), nb = (c->cols + 15) / 16;
        const uint16_t* h = static_cast<const uint16_t*>(c->codes.contents);
        for (uint64_t r = 0; r < c->rows; r++, h += K) {
            if (c->bits == GLINT_CODES_NVFP4) glf::nvfp4_encode(h, static_cast<const uint8_t*>(c->scales.contents) + r * nb, c->cols, reinterpret_cast<uint8_t*>(codes) + r * (c->cols + nb));
            else for (uint64_t k = 0; k < c->cols; k++) codes[r * c->cols + k] = static_cast<int8_t>(glf::e4m3_of_fp16(h[k]));
        }
    } else std::memcpy(codes, c->codes.contents, c->rows * c->cols);
    std::memcpy(step, c->step.contents, c->rows * 4);
    return 0;
    GUARD_END(dev)
}
int glint_codes_write(glint_device* dev, glint_codes* c, const int8_t* codes, const float* step) {
    if (!dev || !c || !codes || !step) return fail(dev, "glint_codes_write: NULL argument");
    if (is_float(c->bits)) {
        GUARD_BEGIN
        const uint64_t K = padded(c->cols), nb = (c->cols + 15) / 16;
        std::vector<uint16_t> v(c->rows * K, 0);
        const uint8_t* in = reinterpret_cast<const uint8_t*>(codes);
        for (uint64_t r = 0; r < c->rows; r++) {
            if (c->bits == GLINT_CODES_NVFP4) need(glf::nvfp4_decode(in + r * (c->cols + nb), c->cols, &v[r * K]), "glint_codes_write: not an NVFP4 code or block scale");
            else for (uint64_t k = 0; k < c->cols; k++) {
                float x;
                need(glf::element_value(GLINT_ELEMENT_E4M3, in[r * c->cols + k], &x) && glf::to_fp16(x, &v[r * K + k]), "glint_codes_write: a code is a NaN");
            }
        }
        wait(dev);
        std::memcpy(c->codes.contents, v.data(), v.size() * 2);
        if (c->bits == GLINT_CODES_NVFP4)
            for (uint64_t r = 0; r < c->rows; r++) std::memcpy(static_cast<uint8_t*>(c->scales.contents) + r * nb, in + r * (c->cols + nb) + c->cols, nb);
        std::memcpy(c->step.contents, step, c->rows * 4);
        return 0;
        GUARD_END(dev)
    }
    const int lo = -(1 << (c->bits - 1)), hi = (1 << (c->bits - 1)) - 1;
    for (uint64_t i = 0; i < c->rows * c->cols; i++)
        if (codes[i] < lo || codes[i] > hi) return fail(dev, "glint_codes_write: code outside the buffer's width");
    GUARD_BEGIN
    wait(dev);
    std::memcpy(c->codes.contents, codes, c->rows * c->cols);
    std::memcpy(c->step.contents, step, c->rows * 4);
    return 0;
    GUARD_END(dev)
}

/* --------------------------------------------------------------- operations */

int glint_embed(glint_device* dev, const glint_tensor* table, const int32_t* ids, uint64_t n, glint_buffer* out) {
    if (!dev || !table || !ids || !out) return fail(dev, "glint_embed: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_embed", {out}, false);
    need(out->rows == n && out->cols == table->cols, "glint_embed: out must be [n, table.cols]");
    for (uint64_t r = 0; r < n; r++) need(ids[r] >= 0 && static_cast<uint64_t>(ids[r]) < table->rows, "glint_embed: token id out of range");
    if (n) threads(dev, of("embed", w, table->dtype), {Bind(table->buf, table->at), host(dev, ids, n * 4), out}, RowsP{static_cast<uint>(out->cols)}, out->cols, n);
    return 0;
    GUARD_END(dev)
}

int glint_rmsnorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight, float eps, const glint_buffer* residual, glint_buffer* out) {
    if (!dev || !x || !weight || !out) return fail(dev, "glint_rmsnorm: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_rmsnorm", {x, residual, out});
    need(holds(weight, x->cols), "glint_rmsnorm: weight width mismatch");
    need(out->rows == x->rows && out->cols == x->cols, "glint_rmsnorm: out shape mismatch");
    need(!residual || (residual->rows == x->rows && residual->cols == x->cols), "glint_rmsnorm: residual shape mismatch");
    groups(dev, of("rmsnorm", w), {x, as_f32(dev, weight), residual, out}, NormP{static_cast<uint>(x->cols), eps, residual != nullptr}, x->rows, 1);
    return 0;
    GUARD_END(dev)
}

int glint_quantize(glint_device* dev, const glint_buffer* x, const glint_quant* q, glint_codes* out) {
    if (!dev || !x || !q || !out) return fail(dev, "glint_quantize: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_quantize", {x}, false);
    need(q->cols == x->cols, "glint_quantize: quantizer width mismatch");
    need(out->rows == x->rows && out->cols == x->cols && out->bits == q->bits, "glint_quantize: out shape or width mismatch");
    if (is_float(q->bits)) {
        const uint n = static_cast<uint>(x->cols);
        const FloatP p{static_cast<uint>(x->rows), n, padded(n), n, 0, 0};
        if (q->bits == GLINT_CODES_NVFP4) groups(dev, of("quant_nvfp4", w), {x, out->step, out->codes, out->scales}, p, x->rows, 1);
        else groups(dev, of("quant_e4m3", w), {x, out->step, out->codes}, p, x->rows, 1);
        return 0;
    }
    const float hi = static_cast<float>(1 << (q->bits - 1));
    const QuantP p{static_cast<uint>(x->cols), q->alpha, -hi, hi - 1};
    groups(dev, of("rowstep", w), {x, out->step}, p, x->rows, 1);
    groups(dev, of("quant", w), {x, q->signs, out->step, out->codes}, p, x->cols / BLOCK, x->rows);
    return 0;
    GUARD_END(dev)
}

int glint_gemm(glint_device* dev, const glint_codes* a, const glint_weight* w, glint_buffer* out) {
    if (!dev || !a || !w || !out) return fail(dev, "glint_gemm: NULL argument");
    GUARD_BEGIN
    const bool wide = kind(dev, "glint_gemm", {out}, false);
    need(a->cols == w->cols, "glint_gemm: activation width does not match the weight");
    need(out->rows == a->rows && out->cols == w->rows, "glint_gemm: out must be [a.rows, w.rows]");
    gemm(dev, a, w, out->buf, false, wide);
    return 0;
    GUARD_END(dev)
}

int glint_gemm_i32(glint_device* dev, const glint_codes* a, const glint_weight* w, int32_t* out) {
    if (!dev || !a || !w || !out) return fail(dev, "glint_gemm_i32: NULL argument");
    GUARD_BEGIN
    need(a->cols == w->cols, "glint_gemm_i32: activation width does not match the weight");
    need(a->rows * w->rows < (1ull << 32), "glint_gemm_i32: more than 2^32 sums");
    Temps t(dev);
    id<MTLBuffer> sums = t.get(a->rows * w->rows * 4);
    gemm(dev, a, w, sums, true, false);
    wait(dev);
    std::memcpy(out, sums.contents, a->rows * w->rows * 4);
    return 0;
    GUARD_END(dev)
}

int glint_linear(glint_device* dev, const glint_buffer* x, const glint_tensor* w, glint_buffer* out) {
    if (!dev || !x || !w || !out) return fail(dev, "glint_linear: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_linear", {x, out});
    need(w->cols == x->cols, "glint_linear: weight width mismatch");
    need(out->rows == x->rows && out->cols == w->rows, "glint_linear: out must be [x.rows, w.rows]");
    linear(dev, x, w, nullptr, out);
    return 0;
    GUARD_END(dev)
}

int glint_linear_bias(glint_device* dev, const glint_buffer* x, const glint_tensor* w, const glint_tensor* bias, glint_buffer* out) {
    if (!dev || !x || !w || !bias || !out) return fail(dev, "glint_linear_bias: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_linear_bias", {x, out});
    need(w->cols == x->cols, "glint_linear_bias: weight width mismatch");
    need(holds(bias, w->rows), "glint_linear_bias: bias must be [1, w.rows]");
    need(out->rows == x->rows && out->cols == w->rows, "glint_linear_bias: out must be [x.rows, w.rows]");
    linear(dev, x, w, bias, out);
    return 0;
    GUARD_END(dev)
}

int glint_swiglu(glint_device* dev, const glint_buffer* ab, glint_buffer* out) {
    if (!dev || !ab || !out) return fail(dev, "glint_swiglu: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_swiglu", {ab, out});
    need(out->cols * 2 == ab->cols && out->rows == ab->rows, "glint_swiglu: out must be [T, ab.cols / 2]");
    threads(dev, of("swiglu", w), {ab, out}, RowsP{static_cast<uint>(out->cols)}, out->cols, out->rows);
    return 0;
    GUARD_END(dev)
}

static void conv_gate(glint_device* dev, const std::string& what, const glint_buffer* bcx, const glint_tensor* kernel, const glint_run_context* ctx, glint_buffer* out, bool takes_f32) {
    const bool w = kind(dev, what.c_str(), {bcx, out}, takes_f32);
    const uint64_t T = bcx->rows, C = out->cols, K = kernel->cols;
    if (bcx->cols != 3 * C || out->rows != T || kernel->rows != C || K < 1) refuse(what + ": shape mismatch");
    if (out == bcx) refuse(what + ": out must not alias bcx");
    const bool branched = ctx && ctx->state_len < T;
    if (branched && !ctx->group) refuse(what + ": a branched sequence needs group ids for the rows after the state");
    Bind src(id<MTLBuffer>(nil));
    if (branched) {
        const std::vector<int32_t> rows = taps_of(predecessors(ctx, T), 0, T, K);
        src = host(dev, rows.data(), rows.size() * 4);
    }
    threads(dev, of("conv_gate", w), {bcx, as_f32(dev, kernel), src, out}, ConvP{static_cast<uint>(C), static_cast<uint>(K), branched}, C, T);
}
int glint_conv_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate: NULL argument");
    GUARD_BEGIN
    conv_gate(dev, "glint_conv_gate", bcx, kernel, nullptr, out, true);
    return 0;
    GUARD_END(dev)
}
int glint_conv_gate_branch(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, const glint_run_context* ctx, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !out) return fail(dev, "glint_conv_gate_branch: NULL argument");
    GUARD_BEGIN
    conv_gate(dev, "glint_conv_gate_branch", bcx, kernel, ctx, out, false);
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps, double rope_theta,
                            uint32_t rope_angles, uint64_t pos0) {
    if (!dev || !qkv || !s || !q_norm || !k_norm) return fail(dev, "glint_attention_prepare: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_attention_prepare", {qkv});
    const uint64_t D = s->head_dim;
    need(D && D % 2 == 0 && qkv->cols == (s->heads + 2ull * s->kv_heads) * D, "glint_attention_prepare: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    need(holds(q_norm, D) && holds(k_norm, D), "glint_attention_prepare: norm width mismatch");
    need(rope_angles <= D / 2, "glint_attention_prepare: rope_angles exceeds head_dim / 2");
    Turn t;
    t.inv = frequencies(rope_theta, rope_angles, D);
    t.inv.resize(D / 2, 0.0f);
    t.dist = D / 2;
    t.pos0 = pos0;
    prepare(dev, qkv, s, q_norm, k_norm, eps, t);
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare_rope(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps, double rope_theta,
                                 uint32_t rope_dim, const int32_t* positions) {
    if (!dev || !qkv || !s) return fail(dev, "glint_attention_prepare_rope: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_attention_prepare_rope", {qkv}, false);
    const uint64_t D = s->head_dim;
    need(!q_norm == !k_norm, "glint_attention_prepare_rope: q_norm and k_norm are both given or both NULL");
    need(qkv->cols == (s->heads + 2ull * s->kv_heads) * D, "glint_attention_prepare_rope: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    need(!q_norm || (holds(q_norm, D) && holds(k_norm, D)), "glint_attention_prepare_rope: norm width mismatch");
    need(rope_dim % 2 == 0 && rope_dim <= D, "glint_attention_prepare_rope: rope_dim must be even and at most head_dim");
    Turn t;
    t.inv = frequencies(rope_theta, rope_dim / 2, rope_dim);
    t.dist = rope_dim / 2;
    if (positions) t.pos.assign(positions, positions + qkv->rows);
    prepare(dev, qkv, s, q_norm, k_norm, eps, t);
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare_table(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_rope_table* rope, const int32_t* positions) {
    if (!dev || !qkv || !s || !rope || !rope->inv_freq) return fail(dev, "glint_attention_prepare_table: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_attention_prepare_table", {qkv}, false);
    const uint64_t D = s->head_dim;
    need(qkv->cols == (s->heads + 2ull * s->kv_heads) * D, "glint_attention_prepare_table: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    need(D % 2 == 0 && rope->pairs == D / 2, "glint_attention_prepare_table: the table must hold head_dim / 2 frequencies");
    if (positions)
        for (uint64_t t = 0; t < qkv->rows; t++) need(positions[t] >= 0, "glint_attention_prepare_table: a position is negative");
    Turn t;
    t.inv.assign(rope->inv_freq, rope->inv_freq + rope->pairs);
    t.dist = D / 2;
    if (positions) t.pos.assign(positions, positions + qkv->rows);
    t.span = static_cast<float>(rope->scale_span);
    t.beta = static_cast<float>(rope->scale_beta);
    prepare(dev, qkv, s, nullptr, nullptr, 0.0f, t);
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare_axial(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps, double rope_theta,
                                  const int32_t* pos_y, const int32_t* pos_x) {
    if (!dev || !qkv || !s || !pos_y || !pos_x) return fail(dev, "glint_attention_prepare_axial: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_attention_prepare_axial", {qkv});
    const uint64_t D = s->head_dim;
    need(D && D % 4 == 0, "glint_attention_prepare_axial: head_dim must be a multiple of 4");
    need(qkv->cols == (s->heads + 2ull * s->kv_heads) * D, "glint_attention_prepare_axial: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    need((!q_norm || holds(q_norm, D)) && (!k_norm || holds(k_norm, D)), "glint_attention_prepare_axial: norm width mismatch");
    Turn t;
    t.inv = frequencies(rope_theta, D / 4, D / 2);
    t.inv.insert(t.inv.end(), t.inv.begin(), t.inv.begin() + D / 4);
    t.dist = D / 2;
    t.pos.assign(pos_y, pos_y + qkv->rows);
    t.pos.insert(t.pos.end(), pos_x, pos_x + qkv->rows);
    t.axis_of.assign(D / 2, 0);
    std::fill(t.axis_of.begin() + D / 4, t.axis_of.end(), 1);
    prepare(dev, qkv, s, q_norm, k_norm, eps, t);
    return 0;
    GUARD_END(dev)
}

int glint_attention_prepare_axes(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* s, const glint_tensor* q_norm, const glint_tensor* k_norm, float eps, double rope_theta,
                                 uint32_t rope_dim, uint32_t axes, const uint32_t* axis_of, const int32_t* positions) {
    if (!dev || !qkv || !s || !axis_of || !positions || !q_norm != !k_norm) return fail(dev, "glint_attention_prepare_axes: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_attention_prepare_axes", {qkv}, false);
    const uint64_t D = s->head_dim;
    need(qkv->cols == (s->heads + 2ull * s->kv_heads) * D, "glint_attention_prepare_axes: qkv must be [T, (heads + 2 kv_heads) * head_dim]");
    need(!q_norm || (holds(q_norm, D) && holds(k_norm, D)), "glint_attention_prepare_axes: norm width mismatch");
    need(rope_dim && rope_dim % 2 == 0 && rope_dim <= D, "glint_attention_prepare_axes: rope_dim must be even, above 0 and at most head_dim");
    for (uint32_t i = 0; i < rope_dim / 2; i++) need(axis_of[i] < axes, "glint_attention_prepare_axes: axis_of names an axis that is not there");
    Turn t;
    t.inv = frequencies(rope_theta, rope_dim / 2, rope_dim);
    t.dist = rope_dim / 2;
    t.pos.assign(positions, positions + axes * qkv->rows);
    t.axis_of.assign(axis_of, axis_of + rope_dim / 2);
    prepare(dev, qkv, s, q_norm, k_norm, eps, t);
    return 0;
    GUARD_END(dev)
}

int glint_attention(glint_device* dev, const glint_buffer* qkv, const glint_buffer* gate, const glint_attn_shape* s, const glint_mask* mask, uint64_t q0, uint64_t nq, glint_buffer* out) {
    if (!dev || !qkv || !s || !mask || !out) return fail(dev, "glint_attention: NULL argument");
    GUARD_BEGIN
    const uint64_t D = s->head_dim, H = s->heads, Hk = s->kv_heads, T = qkv->rows;
    // float32 buffers: the set and window masks, no gate
    const bool w = kind(dev, "glint_attention", {qkv, gate, out}, !gate && (mask->kind == GLINT_MASK_SET || mask->kind == GLINT_MASK_WINDOW));
    need(D && Hk && H % Hk == 0 && qkv->cols == (H + 2 * Hk) * D, "glint_attention: qkv shape mismatch");
    need(out->rows == T && out->cols == H * D, "glint_attention: out must be [T, heads * head_dim]");
    need(!gate || (gate->rows == T && gate->cols == H), "glint_attention: gate must be [T, heads]");
    need(q0 <= T && nq <= T - q0, "glint_attention: query rows out of range");
    AttnP p{};
    p.kind = mask->kind, p.window = mask->window;
    const int32_t* group = nullptr;
    if (mask->kind == GLINT_MASK_SET) {
        need(mask->group, "glint_attention: set mask needs group ids");
        group = mask->group;
        p.state_len = std::min(mask->state_len, T);
    } else if (mask->kind == GLINT_MASK_WINDOW) need(mask->window, "glint_attention: window must be at least 1");
    else if (mask->kind == GLINT_MASK_BRANCH) {
        need(mask->group || mask->state_len >= T, "glint_attention: branch mask needs group ids for the rows after the state");
        if (mask->state_len >= T) p.kind = GLINT_MASK_WINDOW, p.window = 0xffffffffu; // plain causal
        else group = mask->group, p.state_len = mask->state_len;
    } else if (mask->kind == GLINT_MASK_NEAR) group = mask->group;
    else refuse("glint_attention: unknown mask kind");
    if (!nq) return 0;
    p.has_group = group != nullptr, p.has_gate = gate != nullptr;
    p.cols = qkv->cols, p.D = D, p.H = H, p.Hk = Hk, p.rep = H / Hk;
    p.scale = 1.0f / std::sqrt(static_cast<float>(D));
    const Bind none(id<MTLBuffer>(nil)), groups_ = group ? host(dev, group, T * 4) : none;

    // the keys rows [i0, i1) can see between them
    const auto keys = [&](uint64_t i0, uint64_t i1) -> std::pair<uint64_t, uint64_t> {
        const uint64_t win = p.window;
        if (p.kind == GLINT_MASK_WINDOW) return {i0 + 1 > win ? i0 + 1 - win : 0, i1};
        if (p.kind == GLINT_MASK_BRANCH) return {0, i1};
        if (p.kind == GLINT_MASK_NEAR) {
            uint64_t lo = i0, hi = i1;
            while (lo > 0 && i0 - (lo - 1) <= win && (!group || group[lo - 1] == group[i0])) lo--;
            while (hi < T && hi - (i1 - 1) <= win && (!group || group[hi] == group[i1 - 1])) hi++;
            return {lo, hi};
        }
        return {0, T};
    };
    // ranges of query rows: as large as attn_mb allows, and under a narrow window not much larger than the window
    const bool narrow = (p.kind == GLINT_MASK_WINDOW || p.kind == GLINT_MASK_NEAR) && p.window < T;
    for (uint64_t i0 = q0, n; i0 < q0 + nq; i0 += n) {
        n = q0 + nq - i0;
        if (narrow) n = std::min<uint64_t>(n, std::max<uint64_t>(256, (p.window + 31ull) / 32 * 32));
        auto [j0, j1] = keys(i0, i0 + n);
        // at most 2^31 scores whatever attn_mb says: the shaders index them in 32 bits
        const uint64_t most = std::max<uint64_t>(1, std::min<uint64_t>(dev->attn_bytes, 8ull << 30) / (4 * H * (j1 - j0)));
        if (n > most) {
            n = most >= 32 ? most / 32 * 32 : most;
            std::tie(j0, j1) = keys(i0, i0 + n);
        }
        p.q0 = i0, p.nq = n, p.j0 = j0, p.span = j1 - j0;
        Temps t(dev);
        id<MTLBuffer> scores = t.get(4 * H * n * p.span);
        if (dev->tensor) {
            launch(dev, of("attn_qk_t", w, 0, true), {qkv, groups_, scores}, p, MTLSizeMake((p.span + 31) / 32, (n + 31) / 32, H), LANES, false);
            groups(dev, {"softmax", 0, false}, {scores}, p, n, H);
            launch(dev, of("attn_pv_t", w, 0, true), {qkv, gate, scores, out}, p, MTLSizeMake((D + 31) / 32, (n + 31) / 32, H), LANES, false);
        } else {
            groups(dev, of("attn_qk", w), {qkv, groups_, scores}, p, p.span, n, H);
            groups(dev, {"softmax", 0, false}, {scores}, p, n, H);
            groups(dev, of("attn_pv", w), {qkv, gate, scores, out}, p, D, n, H);
        }
    }
    return 0;
    GUARD_END(dev)
}

int glint_gather(glint_device* dev, const glint_buffer* x, const int32_t* rows, uint64_t n, glint_buffer* out) {
    if (!dev || !x || !rows || !out) return fail(dev, "glint_gather: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_gather", {x, out}, false);
    need(out->rows == n && out->cols == x->cols && out != x, "glint_gather: out must be [n, x.cols]");
    for (uint64_t r = 0; r < n; r++) need(rows[r] >= 0 && static_cast<uint64_t>(rows[r]) < x->rows, "glint_gather: row out of range");
    if (n) threads(dev, of("gather", w), {x, host(dev, rows, n * 4), out}, RowsP{static_cast<uint>(x->cols)}, x->cols, n);
    return 0;
    GUARD_END(dev)
}

int glint_head(glint_device* dev, const glint_buffer* x, const glint_tensor* table, const int32_t* token_ids, uint64_t n_tokens, float* out) {
    if (!dev || !x || !table || !token_ids || !out) return fail(dev, "glint_head: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_head", {x}, false);
    need(x->cols == table->cols, "glint_head: width mismatch");
    for (uint64_t j = 0; j < n_tokens; j++) need(token_ids[j] >= 0 && static_cast<uint64_t>(token_ids[j]) < table->rows, "glint_head: token id out of range");
    Temps t(dev);
    const uint64_t bytes = x->rows * n_tokens * 4;
    id<MTLBuffer> logits = t.get(bytes);
    if (bytes)
        groups(dev, of("head", w, table->dtype), {x, Bind(table->buf, table->at), host(dev, token_ids, n_tokens * 4), logits},
               LinearP{static_cast<uint>(x->rows), static_cast<uint>(n_tokens), static_cast<uint>(x->cols), 0}, n_tokens, x->rows);
    wait(dev);
    std::memcpy(out, logits.contents, bytes);
    return 0;
    GUARD_END(dev)
}

/* ------------------------------------------- feature level 2: stage operations */

static void each(glint_device* dev, uint op, const glint_buffer* x, const glint_buffer* y, glint_buffer* out) {
    threads(dev, of("elementwise", x->wide, op), {x, y, out}, RowsP{0}, x->rows * x->cols);
}
static bool same_shape(const glint_buffer* a, const glint_buffer* b) { return a->rows == b->rows && a->cols == b->cols; }

int glint_add(glint_device* dev, const glint_buffer* a, const glint_buffer* b, glint_buffer* out) {
    if (!dev || !a || !b || !out) return fail(dev, "glint_add: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_add", {a, b, out});
    need(same_shape(a, b) && same_shape(a, out), "glint_add: shape mismatch");
    each(dev, 0, a, b, out);
    return 0;
    GUARD_END(dev)
}
int glint_gate(glint_device* dev, const glint_buffer* x, const glint_buffer* gate, glint_buffer* out) {
    if (!dev || !x || !gate || !out) return fail(dev, "glint_gate: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_gate", {x, gate, out}, false);
    need(same_shape(x, gate) && same_shape(x, out), "glint_gate: shape mismatch");
    each(dev, 1, x, gate, out);
    return 0;
    GUARD_END(dev)
}
int glint_silu(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_silu: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_silu", {x, out});
    need(same_shape(x, out), "glint_silu: out must have x's shape");
    each(dev, 2, x, nullptr, out);
    return 0;
    GUARD_END(dev)
}
int glint_gelu(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_gelu", {x, out});
    need(same_shape(x, out), "glint_gelu: out must have x's shape");
    each(dev, 3, x, nullptr, out);
    return 0;
    GUARD_END(dev)
}
int glint_gelu_tanh(glint_device* dev, const glint_buffer* x, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_gelu_tanh: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_gelu_tanh", {x, out});
    need(same_shape(x, out), "glint_gelu_tanh: out must have x's shape");
    each(dev, 5, x, nullptr, out);
    return 0;
    GUARD_END(dev)
}
int glint_merge_rows(glint_device* dev, const glint_buffer* x, uint32_t n, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_merge_rows: NULL argument");
    GUARD_BEGIN
    kind(dev, "glint_merge_rows", {x, out});
    need(n && x->rows % n == 0, "glint_merge_rows: x.rows must be a multiple of n");
    need(out != x && out->rows == x->rows / n && out->cols == x->cols * n, "glint_merge_rows: out must be [x.rows / n, x.cols * n]");
    each(dev, 4, x, nullptr, out);
    return 0;
    GUARD_END(dev)
}

// The recurrence in batches of rows: each batch is convolved, stepped and normalised, so its float32 temporaries stay
// small whatever the length. The state's rows go one batch after another, the matrices S carried between them; then the
// branches, as many whole ones a batch as fit, every one from a copy of the state's S and all at the same time.
int glint_gdn(glint_device* dev, const glint_buffer* qkv, const glint_buffer* z, const glint_buffer* ab, const glint_gdn_shape* s, const glint_tensor* kernel, const glint_tensor* a_log,
              const glint_tensor* dt_bias, const glint_tensor* norm, float eps, const glint_run_context* ctx, glint_buffer* out) {
    if (!dev || !qkv || !z || !ab || !s || !kernel || !a_log || !dt_bias || !norm || !out) return fail(dev, "glint_gdn: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_gdn", {qkv, z, ab, out}, false);
    const uint64_t Hk = s->key_heads, Hv = s->value_heads, Dk = s->key_dim, Dv = s->value_dim, T = qkv->rows, K = kernel->cols;
    need(Hk && Hv && Hv % Hk == 0 && Dk && Dv, "glint_gdn: value_heads must be a multiple of key_heads");
    const uint64_t C = 2 * Hk * Dk + Hv * Dv;
    need(qkv->cols == C && kernel->rows == C && K >= 1, "glint_gdn: qkv and kernel must have 2 Hk Dk + Hv Dv channels");
    need(z->rows == T && z->cols == Hv * Dv && ab->rows == T && ab->cols == 2 * Hv, "glint_gdn: z must be [T, Hv Dv] and ab [T, 2 Hv]");
    need(holds(a_log, Hv) && holds(dt_bias, Hv) && holds(norm, Dv), "glint_gdn: a_log and dt_bias must hold Hv values, norm Dv");
    need(out->rows == T && out->cols == Hv * Dv, "glint_gdn: out must be [T, Hv Dv]");
    need(out != qkv && out != z && out != ab, "glint_gdn: out must not alias an input");
    need(!ctx || ctx->state_len >= T || ctx->group, "glint_gdn: a branched sequence needs group ids for the rows after the state");
    need(Dk <= 256, "glint_gdn: key_dim above 256 does not fit the threadgroup memory");
    if (!T) return 0;
    const std::vector<int32_t> pred = predecessors(ctx, T);
    const uint64_t state = (ctx && ctx->state_len < T) ? ctx->state_len : T, MOST = 512;
    const Bind kern = as_f32(dev, kernel), al = as_f32(dev, a_log), dt = as_f32(dev, dt_bias), nm = as_f32(dev, norm);
    Temps tmp(dev);
    const uint64_t batch = std::min(T, MOST);
    id<MTLBuffer> c = tmp.get(batch * C * 4), o = tmp.get(batch * Hv * Dv * 4), S = tmp.get(Hv * Dv * Dk * 4), S1 = nil;
    const auto run = [&](uint64_t t0, uint64_t n, const std::vector<GdnSeg>& segs, id<MTLBuffer> from, id<MTLBuffer> to) {
        const std::vector<int32_t> src = taps_of(pred, t0, n, K);
        groups(dev, of("gdn_conv", w), {qkv, kern, host(dev, src.data(), src.size() * 4), c},
               GdnConvP{static_cast<uint>(C), static_cast<uint>(K), static_cast<uint>(Hk), static_cast<uint>(Dk), static_cast<uint>(Dv)}, 2 * Hk + Hv, n);
        const GdnStepP p{static_cast<uint>(C), static_cast<uint>(Hk), static_cast<uint>(Hv), static_cast<uint>(Dk), static_cast<uint>(Dv), static_cast<uint>(t0), from != nil, to != nil};
        groups(dev, of("gdn_step", w, Dk % 4 == 0 && C % 4 == 0), {c, ab, al, dt, from, to, o, host(dev, segs.data(), segs.size() * sizeof(GdnSeg))}, p, (Dv + 31) / 32, Hv, segs.size(),
               {LANES * Dk * 4});
        groups(dev, of("gdn_norm", w), {o, z, nm, out}, GdnNormP{static_cast<uint>(Hv), static_cast<uint>(Dv), static_cast<uint>(t0), eps}, Hv, n);
    };
    for (uint64_t t0 = 0; t0 < state; t0 += MOST) {
        const uint64_t n = std::min(MOST, state - t0);
        run(t0, n, {{0, static_cast<uint>(n)}}, t0 ? S : nil, t0 + n < T ? S : nil);
    }
    for (uint64_t t0 = state; t0 < T;) {
        std::vector<GdnSeg> segs;
        uint64_t n = 0;
        while (t0 + n < T) { // whole branches while they fit
            uint64_t e = t0 + n + 1;
            while (e < T && ctx->group[e] == ctx->group[e - 1]) e++;
            const uint64_t len = e - (t0 + n);
            if (n + len > MOST) {
                if (n) break;
                // one longer than a batch: on its own, with its own S
                if (!S1) S1 = tmp.get(Hv * Dv * Dk * 4);
                for (uint64_t r = 0; r < len; r += MOST) {
                    const uint64_t m = std::min(MOST, len - r);
                    run(t0 + r, m, {{0, static_cast<uint>(m)}}, r ? S1 : state ? S : nil, r + m < len ? S1 : nil);
                }
                n = len;
                segs.clear();
                break;
            }
            segs.push_back({static_cast<uint>(n), static_cast<uint>(len)});
            n += len;
        }
        if (!segs.empty()) run(t0, n, segs, state ? S : nil, nil);
        t0 += n;
    }
    return 0;
    GUARD_END(dev)
}

int glint_pointer_head(glint_device* dev, const glint_buffer* x, const glint_pointer* head, const uint32_t* counts, uint64_t n_questions, float* out) {
    if (!dev || !x || !head || !counts || !out) return fail(dev, "glint_pointer_head: NULL argument");
    if (!head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, "glint_pointer_head: NULL tensor in the head");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_pointer_head", {x}, false);
    const uint64_t d = x->cols, p = head->wq->rows;
    need(head->wq->cols == d && head->wk->cols == d && head->wk->rows == p && holds(head->bq, p) && holds(head->bk, p), "glint_pointer_head: wq and wk must be [p, x.cols], bq and bk [1, p]");
    uint64_t n = 0;
    for (uint64_t i = 0; i < n_questions; i++) {
        need(counts[i] >= 1, "glint_pointer_head: a question has at least its decide row");
        n += counts[i];
    }
    need(n == x->rows, "glint_pointer_head: x must hold sum(counts) rows");
    if (!n) return 0;
    // both products for every row, in float32; the few dot products are formed here
    Temps t(dev);
    glint_buffer q, k;
    const auto side = [&](const glint_tensor* m, const glint_tensor* bias, glint_buffer& y) {
        y.rows = n, y.cols = p, y.wide = true, y.buf = t.get(n * p * 4);
        const LinearP lp{static_cast<uint>(n), static_cast<uint>(p), static_cast<uint>(d), 1};
        groups(dev, {std::string("pointer") + (w ? "_f" : "_h"), m->dtype, false}, {x, Bind(m->buf, m->at), as_f32(dev, bias), &y}, lp, p, n);
    };
    side(head->wq, head->bq, q);
    side(head->wk, head->bk, k);
    wait(dev);
    const float* qs = static_cast<const float*>(q.buf.contents);
    const float* ks = static_cast<const float*>(k.buf.contents);
    for (uint64_t i = 0, row = 0; i < n_questions; row += counts[i++])
        for (uint64_t j = 1; j < counts[i]; j++) {
            double sum = 0;
            for (uint64_t e = 0; e < p; e++) sum += static_cast<double>(ks[(row + j) * p + e]) * qs[row * p + e];
            *out++ = static_cast<float>(sum * static_cast<double>(head->scale));
        }
    return 0;
    GUARD_END(dev)
}

/* ------------------------------- the vision path, the encoder section, audio */

int glint_scatter(glint_device* dev, const glint_buffer* src, const int32_t* rows, uint64_t n, glint_buffer* dst) {
    if (!dev || !src || !dst || (!rows && n)) return fail(dev, "glint_scatter: NULL argument");
    GUARD_BEGIN
    need(src->wide || !dst->wide, "glint_scatter: float16 rows into a float32 buffer");
    need(src->rows == n && src->cols == dst->cols && src != dst, "glint_scatter: src must be [n, dst.cols]");
    for (uint64_t r = 0; r < n; r++) need(rows[r] >= 0 && static_cast<uint64_t>(rows[r]) < dst->rows, "glint_scatter: row out of range");
    if (n) threads(dev, {src->wide ? dst->wide ? "scatter_f" : "scatter_f_h" : "scatter_h", 0, false}, {src, host(dev, rows, n * 4), dst}, RowsP{static_cast<uint>(dst->cols)}, dst->cols, n);
    return 0;
    GUARD_END(dev)
}

int glint_layernorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight, const glint_tensor* bias, float eps, glint_buffer* out) {
    if (!dev || !x || !weight || !bias || !out) return fail(dev, "glint_layernorm: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_layernorm", {x, out});
    need(holds(weight, x->cols) && holds(bias, x->cols), "glint_layernorm: weight and bias must be [1, cols]");
    need(same_shape(x, out), "glint_layernorm: out must have x's shape");
    groups(dev, of("layernorm", w), {x, as_f32(dev, weight), as_f32(dev, bias), out}, NormP{static_cast<uint>(x->cols), eps, 0}, x->rows, 1);
    return 0;
    GUARD_END(dev)
}

static uint64_t odd_side(uint64_t taps) { // K of a K x K kernel, 0 when it is none
    uint64_t K = 1;
    while (K * K < taps) K += 2;
    return K * K == taps ? K : 0;
}

int glint_conv2d_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel, const glint_grid* grid, glint_buffer* out) {
    if (!dev || !bcx || !kernel || !grid || !out) return fail(dev, "glint_conv2d_gate: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_conv2d_gate", {bcx, out});
    const uint64_t H = grid->height, W = grid->width, m = grid->merge, T = bcx->rows, C = kernel->rows, K = odd_side(kernel->cols);
    need(m && H % m == 0 && W % m == 0 && H * W == T, "glint_conv2d_gate: the grid must be height x width == rows, both multiples of merge");
    need(bcx->cols == 3 * C, "glint_conv2d_gate: bcx must be [T, 3 * kernel.rows]");
    need(K, "glint_conv2d_gate: kernel must be [C, K * K] with K odd");
    need(out != bcx && out->rows == T && out->cols == C, "glint_conv2d_gate: out must be [T, C] and not bcx");
    threads(dev, of("conv2d_gate", w), {bcx, as_f32(dev, kernel), out}, Conv2dP{static_cast<uint>(H), static_cast<uint>(W), static_cast<uint>(m), static_cast<uint>(C), static_cast<uint>(K), 1, 0}, C, T);
    return 0;
    GUARD_END(dev)
}

int glint_conv2d_depthwise(glint_device* dev, const glint_buffer* x, const glint_tensor* kernel, const glint_tensor* bias, uint32_t height, uint32_t width, uint32_t stride, glint_buffer* out) {
    if (!dev || !x || !kernel || !bias || !out) return fail(dev, "glint_conv2d_depthwise: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_conv2d_depthwise", {x, out});
    const uint64_t H = height, W = width, S = stride, C = kernel->rows, K = odd_side(kernel->cols);
    need(H && W && S && x->rows == H * W && x->cols == C, "glint_conv2d_depthwise: x must be [height * width, kernel.rows]");
    need(K, "glint_conv2d_depthwise: kernel must be [C, K * K] with K odd");
    need(holds(bias, C), "glint_conv2d_depthwise: bias must be [1, C]");
    const uint64_t OH = (H + S - 1) / S, OW = (W + S - 1) / S;
    need(out != x && out->rows == OH * OW && out->cols == C, "glint_conv2d_depthwise: out must be [ceil(height / stride) * ceil(width / stride), C] and not x");
    threads(dev, of("conv2d_depthwise", w), {x, as_f32(dev, kernel), as_f32(dev, bias), out},
            Conv2dP{static_cast<uint>(H), static_cast<uint>(W), 1, static_cast<uint>(C), static_cast<uint>(K), static_cast<uint>(S), static_cast<uint>(OW)}, C, OH * OW);
    return 0;
    GUARD_END(dev)
}

int glint_activate(glint_device* dev, const glint_buffer* x, uint32_t activation, const glint_tensor* bias, glint_buffer* out) {
    if (!dev || !x || !out) return fail(dev, "glint_activate: NULL argument");
    GUARD_BEGIN
    const bool w = kind(dev, "glint_activate", {x, out}, false);
    need(activation <= GLINT_ACT_GEGLU, "glint_activate: unknown activation");
    const bool glu = activation == GLINT_ACT_GEGLU;
    const uint64_t d = x->cols, n = glu ? d / 2 : d;
    need(!bias || holds(bias, d), "glint_activate: bias must be [1, x.cols]");
    need(!(glu && (d % 2 || out == x)) && out->rows == x->rows && out->cols == n, "glint_activate: out must have x's shape, or for GEGLU be another buffer of [T, x.cols / 2]");
    threads(dev, of("activate", w, activation), {x, bias ? as_f32(dev, bias) : Bind(id<MTLBuffer>(nil)), out}, ActP{static_cast<uint>(d), static_cast<uint>(n), bias != nullptr}, n, x->rows);
    return 0;
    GUARD_END(dev)
}

/* ------------------------------------------------------- blocks and graph */
// The stage operations in the documented order, encoded back to back: an operation costs a few microseconds of host
// time and none of the GPU's, so there is little for a fused kernel to save. Nothing waits before the answer read.

namespace {
struct Scratch {
    glint_device* dev;
    std::vector<glint_buffer*> bufs;
    std::vector<glint_codes*> codes;
    ~Scratch() {
        for (auto* b : bufs) glint_buffer_free(dev, b);
        for (auto* c : codes) glint_codes_free(dev, c);
    }
    glint_buffer* buf(uint64_t rows, uint64_t cols) {
        glint_buffer* b = nullptr;
        if (glint_buffer_alloc(dev, rows, cols, &b)) throw std::runtime_error(dev->err);
        bufs.push_back(b);
        return b;
    }
    glint_codes* quantize(const glint_buffer* x, const glint_quant* q) {
        glint_codes* c = nullptr;
        if (glint_codes_alloc(dev, x->rows, q->cols, q->bits, &c)) throw std::runtime_error(dev->err);
        codes.push_back(c);
        if (glint_quantize(dev, x, q, c)) throw std::runtime_error(dev->err);
        return c;
    }
};
// One chain with one group id for every row: the only context a block with full attention takes.
bool one_chain(const glint_run_context* ctx, uint64_t T) {
    if (ctx->state_len != T || !ctx->group) return false;
    for (uint64_t t = 1; t < T; t++)
        if (ctx->group[t] != ctx->group[0]) return false;
    return true;
}
void must(glint_device* dev, int rc) {
    if (rc) throw std::runtime_error(dev->err);
}
} // namespace

#include "../glint_encoder.h"

struct glint_block {
    uint32_t kind;
    glint_conv_block conv;
    glint_attention_block attn;
    glint_ffn_block ffn;
    glint_gdn_block gdn;
    glint_gated_attention_block gattn;
    glint_plain_attention_block pattn;
    std::vector<float> inv_freq; // what pattn.rope points at
    glenc::Block enc;
};
struct glint_graph {
    std::vector<const glint_block*> blocks;
    const glint_tensor* embed;
    const glint_tensor* final_norm;
    float eps;
    bool pointer = false;
    glint_pointer head{};
    const glint_tensor* ln_weight = nullptr; // a layer norm in front of the pointer head, when the model has one
    const glint_tensor* ln_bias = nullptr;
    float ln_eps = 0;
    bool scorer = false;
    glenc::Scorer score;
};

int glint_block_create(glint_device* dev, uint32_t kind, const void* desc, glint_block** out) {
    if (!dev || !desc || !out) return fail(dev, "glint_block_create: NULL argument");
    GUARD_BEGIN
    if (glenc::is_block(kind)) {
        std::unique_ptr<glint_block> e(new glint_block());
        e->kind = kind;
        glenc::block_init(dev, kind, desc, &e->enc);
        *out = e.release();
        return 0;
    }
    auto* b = new glint_block();
    b->kind = kind;
    bool ok = true;
    if (kind == GLINT_BLOCK_CONV || kind == GLINT_BLOCK_CONV_BRANCH) {
        b->conv = *static_cast<const glint_conv_block*>(desc);
        const auto& c = b->conv;
        ok = c.norm_in && c.q_in && c.w_in && c.kernel && c.q_out && c.w_out;
    } else if (kind == GLINT_BLOCK_GDN) {
        b->gdn = *static_cast<const glint_gdn_block*>(desc);
        const auto& c = b->gdn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.w_z && c.ab && c.kernel && c.a_log && c.dt_bias && c.norm && c.q_out && c.w_out;
    } else if (kind == GLINT_BLOCK_GATED_ATTENTION) {
        b->gattn = *static_cast<const glint_gated_attention_block*>(desc);
        const auto& c = b->gattn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.q_norm && c.k_norm && c.q_out && c.w_o &&
             (c.mask_kind == GLINT_MASK_SET || c.mask_kind == GLINT_MASK_BRANCH || c.mask_kind == GLINT_MASK_WINDOW);
    } else if (kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        b->pattn = *static_cast<const glint_plain_attention_block*>(desc);
        auto& c = b->pattn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.q_out && c.w_o && c.rope.inv_freq;
        if (ok && (c.mask_kind != GLINT_MASK_SET || c.shape.head_dim % 2 || c.rope.pairs != c.shape.head_dim / 2)) {
            delete b;
            return fail(dev, "glint_block_create: a plain attention block takes GLINT_MASK_SET and head_dim / 2 rotary frequencies");
        }
        if (ok) {
            b->inv_freq.assign(c.rope.inv_freq, c.rope.inv_freq + c.rope.pairs);
            c.rope.inv_freq = b->inv_freq.data();
        }
    } else if (kind == GLINT_BLOCK_ATTENTION) {
        b->attn = *static_cast<const glint_attention_block*>(desc);
        const auto& c = b->attn;
        ok = c.norm_in && c.q_in && c.w_qkv && c.gate && c.q_norm && c.k_norm && c.q_out && c.w_o &&
             (c.mask_kind == GLINT_MASK_SET || c.mask_kind == GLINT_MASK_WINDOW);
    } else if (kind == GLINT_BLOCK_FFN) {
        b->ffn = *static_cast<const glint_ffn_block*>(desc);
        const auto& c = b->ffn;
        ok = c.norm_in && c.q_in && c.w_ab && c.q_mid && c.w_out;
    } else ok = false;
    if (!ok) {
        delete b;
        return fail(dev, "glint_block_create: unknown kind or a NULL handle in the description");
    }
    *out = b;
    return 0;
    GUARD_END(dev)
}
void glint_block_free(glint_device* dev, glint_block* b) {
    if (b) glenc::block_free(dev, &b->enc);
    delete b;
}

int glint_block_run(glint_device* dev, const glint_block* block, const glint_run_context* ctx, glint_buffer* h) {
    if (!dev || !block || !ctx || !h) return fail(dev, "glint_block_run: NULL argument");
    GUARD_BEGIN
    if (glenc::is_block(block->kind)) {
        glenc::block_run(dev, block->kind, block->enc, ctx, h);
        flush(dev);
        return 0;
    }
    Scratch s{dev, {}, {}};
    const uint64_t T = h->rows, d = h->cols;
    glint_buffer* n = s.buf(T, d);
    // the block's end: h + rmsnorm(F, norm_out), or h + F for a pre-norm block
    auto residual = [&](const glint_tensor* norm_out, float eps) {
        if (norm_out) must(dev, glint_rmsnorm(dev, n, norm_out, eps, h, h));
        else must(dev, glint_add(dev, h, n, h));
    };
    if (block->kind == GLINT_BLOCK_GDN) {
        const auto& c = block->gdn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_codes* codes = s.quantize(n, c.q_in);
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
        glint_buffer* z = s.buf(T, c.w_z->rows);
        must(dev, glint_gemm(dev, codes, c.w_z, z));
        glint_buffer* ab = s.buf(T, c.ab->rows);
        must(dev, glint_linear(dev, n, c.ab, ab));
        glint_buffer* y = s.buf(T, c.w_z->rows);
        must(dev, glint_gdn(dev, qkv, z, ab, &c.shape, c.kernel, c.a_log, c.dt_bias, c.norm, c.eps, ctx, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_out, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_GATED_ATTENTION) {
        const auto& c = block->gattn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_codes* codes = s.quantize(n, c.q_in);
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
        glint_buffer* gate = nullptr; // no w_gate: no output gate
        if (c.w_gate) {
            gate = s.buf(T, c.w_gate->rows);
            must(dev, glint_gemm(dev, codes, c.w_gate, gate));
        }
        const bool branch = c.mask_kind == GLINT_MASK_BRANCH;
        const bool full = c.mask_kind == GLINT_MASK_SET;
        if (full) { // full attention: one complete sequence; anything else is refused, never read as this case
            bool one = ctx->group && ctx->state_len == T;
            for (uint64_t i = 1; one && i < T; ++i) one = ctx->group[i] == ctx->group[0];
            if (!one) throw std::runtime_error("glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        }
        need(!branch || ctx->state_len >= T || ctx->group, "glint_block_run: a branched sequence needs group ids for the rows after the state");
        glint_run_context chain{ctx->pos0, T, nullptr};
        const std::vector<int32_t> pos = branch_positions(branch ? ctx : &chain, T);
        must(dev, glint_attention_prepare_rope(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_dim, pos.data()));
        glint_mask mask{c.mask_kind, c.window, full ? 0 : (branch ? ctx->state_len : 0), (full || branch) ? ctx->group : nullptr};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
        if (gate) must(dev, glint_gate(dev, y, gate, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_PLAIN_ATTENTION) {
        const auto& c = block->pattn;
        if (!one_chain(ctx, T)) return fail(dev, "glint_block_run: a full-attention block takes one chain (state_len == rows) with one group id for every row");
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_qkv, qkv));
        std::vector<int32_t> pos(T);
        for (uint64_t t = 0; t < T; t++) pos[t] = static_cast<int32_t>(ctx->pos0 + t);
        must(dev, glint_attention_prepare_table(dev, qkv, &c.shape, &c.rope, pos.data()));
        glint_mask mask{GLINT_MASK_SET, 0, T, ctx->group};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_CONV || block->kind == GLINT_BLOCK_CONV_BRANCH) {
        const auto& c = block->conv;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* bcx = s.buf(T, c.w_in->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_in, bcx));
        glint_buffer* y = s.buf(T, c.kernel->rows);
        if (block->kind == GLINT_BLOCK_CONV) must(dev, glint_conv_gate(dev, bcx, c.kernel, y));
        else must(dev, glint_conv_gate_branch(dev, bcx, c.kernel, ctx, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_out, n));
        residual(c.norm_out, c.eps);
    } else if (block->kind == GLINT_BLOCK_ATTENTION) {
        const auto& c = block->attn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_qkv, qkv));
        glint_buffer* gate = s.buf(T, c.gate->rows);
        must(dev, glint_linear(dev, n, c.gate, gate));
        must(dev, glint_attention_prepare(dev, qkv, &c.shape, c.q_norm, c.k_norm, c.eps, c.rope_theta, c.rope_angles, ctx->pos0));
        glint_mask mask{c.mask_kind, c.window, ctx->state_len, ctx->group};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, gate, &c.shape, &mask, 0, T, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        residual(c.norm_out, c.eps);
    } else {
        const auto& c = block->ffn;
        must(dev, glint_rmsnorm(dev, h, c.norm_in, c.eps, nullptr, n));
        glint_buffer* ab = s.buf(T, c.w_ab->rows);
        must(dev, glint_gemm(dev, s.quantize(n, c.q_in), c.w_ab, ab));
        glint_buffer* mid = s.buf(T, c.w_ab->rows / 2);
        must(dev, glint_swiglu(dev, ab, mid));
        must(dev, glint_gemm(dev, s.quantize(mid, c.q_mid), c.w_out, n));
        residual(c.norm_out, c.eps);
    }
    flush(dev); // the GPU starts on it while the next block is encoded
    return 0;
    GUARD_END(dev)
}

int glint_graph_create(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_tensor* embed,
                       const glint_tensor* final_norm, float eps, glint_graph** out) {
    if (!dev || !blocks || !embed || !final_norm || !out) return fail(dev, "glint_graph_create: NULL argument");
    GUARD_BEGIN
    auto* g = new glint_graph();
    g->blocks.assign(blocks, blocks + n_blocks);
    g->embed = embed;
    g->final_norm = final_norm;
    g->eps = eps;
    *out = g;
    return 0;
    GUARD_END(dev)
}
int glint_graph_create_pointer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_tensor* embed,
                               const glint_tensor* final_norm, float eps, const glint_pointer* head, glint_graph** out) {
    if (!head || !head->wq || !head->bq || !head->wk || !head->bk) return fail(dev, "glint_graph_create_pointer: NULL argument");
    if (glint_graph_create(dev, blocks, n_blocks, embed, final_norm, eps, out)) return -1;
    (*out)->pointer = true;
    (*out)->head = *head;
    return 0;
}
int glint_graph_create_pointer_layernorm(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_tensor* embed,
                                         const glint_tensor* final_norm, float eps, const glint_tensor* ln_weight, const glint_tensor* ln_bias,
                                         float ln_eps, const glint_pointer* head, glint_graph** out) {
    if (!dev || !embed || !ln_weight || !ln_bias) return fail(dev, "glint_graph_create_pointer_layernorm: NULL argument");
    if (ln_weight->rows * ln_weight->cols != embed->cols || ln_bias->rows * ln_bias->cols != embed->cols)
        return fail(dev, "glint_graph_create_pointer_layernorm: weight and bias must be [1, d]");
    if (glint_graph_create_pointer(dev, blocks, n_blocks, embed, final_norm, eps, head, out)) return -1;
    (*out)->ln_weight = ln_weight;
    (*out)->ln_bias = ln_bias;
    (*out)->ln_eps = ln_eps;
    return 0;
}
int glint_graph_load(glint_device* dev, const char*, glint_graph** out) {
    if (out) *out = nullptr;
    return fail(dev, "metal backend: no compiled-graph loader (it takes the model as blocks)");
}
void glint_graph_free(glint_device* dev, glint_graph* g) {
    if (g) glenc::scorer_free(dev, &g->score);
    delete g;
}

int glint_graph_run_taps(glint_device* dev, const glint_graph* g, const glint_forward_request* r, const glint_taps* taps, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->group || !r->slot_rows || !r->token_ids)
        return fail(dev, "glint_graph_run_taps: NULL argument");
    const uint64_t n_after = taps ? taps->n_after : 0;
    if (n_after && (!taps->after || !taps->rows || !taps->out)) return fail(dev, "glint_graph_run_taps: NULL argument in the taps");
    if (n_after && r->state_len < r->n_tokens) return fail(dev, "glint_graph_run_taps: taps are read from a single chain");
    if (g->pointer) return fail(dev, "glint_graph_run: this graph is read by a pointer head (glint_graph_run_pointer)");
    for (uint64_t i = 0; i < n_after; i++)
        if (taps->after[i] > g->blocks.size() || (i && taps->after[i] <= taps->after[i - 1]))
            return fail(dev, "glint_graph_run_taps: taps must ascend and lie within the graph");
    if (g->scorer) return fail(dev, "glint_graph_run: this graph is read by a scorer (glint_graph_run_scorer)");
    GUARD_BEGIN
    Scratch s{dev, {}, {}};
    const uint64_t d = g->embed->cols;
    glint_buffer* h = s.buf(r->n_tokens, d);
    must(dev, glint_embed(dev, g->embed, r->ids, r->n_tokens, h));
    glint_run_context ctx{0, r->state_len, r->group};
    std::vector<glint_buffer*> tapped; // read once the answer is there
    uint64_t next = 0;
    for (uint64_t b = 0; b <= g->blocks.size(); b++) { // b blocks have run
        if (next < n_after && taps->after[next] == b) {
            tapped.push_back(s.buf(taps->n_rows, d));
            must(dev, glint_gather(dev, h, taps->rows, taps->n_rows, tapped.back()));
            next++;
        }
        if (b < g->blocks.size()) must(dev, glint_block_run(dev, g->blocks[b], &ctx, h));
    }
    glint_buffer* x = s.buf(r->n_slots, d);
    must(dev, glint_gather(dev, h, r->slot_rows, r->n_slots, x));
    must(dev, glint_rmsnorm(dev, x, g->final_norm, g->eps, nullptr, x));
    must(dev, glint_head(dev, x, g->embed, r->token_ids, r->n_head_tokens, out));
    for (uint64_t i = 0; i < tapped.size(); i++) must(dev, glint_buffer_read(dev, tapped[i], 0, taps->n_rows, taps->out + i * taps->n_rows * d));
    return 0;
    GUARD_END(dev)
}

int glint_graph_run(glint_device* dev, const glint_graph* g, const glint_forward_request* r, float* out) {
    return glint_graph_run_taps(dev, g, r, nullptr, out);
}

int glint_graph_run_pointer(glint_device* dev, const glint_graph* g, const glint_pointer_request* r, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->rows || !r->counts) return fail(dev, "glint_graph_run_pointer: NULL argument");
    if (!g->pointer) return fail(dev, "glint_graph_run_pointer: this graph has no pointer head (glint_graph_run)");
    if (r->state_len < r->n_tokens && !r->group) return fail(dev, "glint_graph_run_pointer: a branched sequence needs group ids");
    GUARD_BEGIN
    Scratch s{dev, {}, {}};
    glint_buffer* h = s.buf(r->n_tokens, g->embed->cols);
    must(dev, glint_embed(dev, g->embed, r->ids, r->n_tokens, h));
    glint_run_context ctx{0, r->state_len, r->group};
    for (const glint_block* b : g->blocks) must(dev, glint_block_run(dev, b, &ctx, h));
    uint64_t n = 0;
    for (uint64_t i = 0; i < r->n_questions; i++) n += r->counts[i];
    glint_buffer* x = s.buf(n, g->embed->cols);
    must(dev, glint_gather(dev, h, r->rows, n, x));
    must(dev, glint_rmsnorm(dev, x, g->final_norm, g->eps, nullptr, x));
    if (g->ln_weight) must(dev, glint_layernorm(dev, x, g->ln_weight, g->ln_bias, g->ln_eps, x));
    must(dev, glint_pointer_head(dev, x, &g->head, r->counts, r->n_questions, out));
    return 0;
    GUARD_END(dev)
}

int glint_graph_run_features(glint_device* dev, const glint_graph* g, const glint_forward_request* r, const glint_buffer* features,
                             const int32_t* rows, uint64_t n_rows, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->group || !r->slot_rows || !r->token_ids || !features || !rows)
        return fail(dev, "glint_graph_run_features: NULL argument");
    if (g->pointer || g->scorer) return fail(dev, "glint_graph_run_features: this graph is not read by vocabulary logits");
    GUARD_BEGIN
    Scratch s{dev, {}, {}};
    glint_buffer* h = s.buf(r->n_tokens, g->embed->cols);
    must(dev, glint_embed(dev, g->embed, r->ids, r->n_tokens, h));
    must(dev, glint_scatter(dev, features, rows, n_rows, h));
    glint_run_context ctx{0, r->state_len, r->group};
    for (const glint_block* b : g->blocks) must(dev, glint_block_run(dev, b, &ctx, h));
    glint_buffer* x = s.buf(r->n_slots, g->embed->cols);
    must(dev, glint_gather(dev, h, r->slot_rows, r->n_slots, x));
    must(dev, glint_rmsnorm(dev, x, g->final_norm, g->eps, nullptr, x));
    must(dev, glint_head(dev, x, g->embed, r->token_ids, r->n_head_tokens, out));
    return 0;
    GUARD_END(dev)
}

int glint_graph_create_scorer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_scorer* head, glint_graph** out) {
    if (!dev || !blocks || !head || !out) return fail(dev, "glint_graph_create_scorer: NULL argument");
    GUARD_BEGIN
    std::unique_ptr<glint_graph> g(new glint_graph());
    g->scorer = true;
    glenc::scorer_init(dev, blocks, n_blocks, head, &g->score);
    *out = g.release();
    return 0;
    GUARD_END(dev)
}

int glint_graph_run_scorer(glint_device* dev, const glint_graph* g, const glint_scorer_request* r, float* out) {
    if (!dev || !g || !r || !out || !r->ids || !r->types || !r->rows) return fail(dev, "glint_graph_run_scorer: NULL argument");
    if (!g->scorer) return fail(dev, "glint_graph_run_scorer: this graph has no scorer");
    GUARD_BEGIN
    glenc::scorer_run(dev, g->score, r, out);
    return 0;
    GUARD_END(dev)
}

} // extern "C"
