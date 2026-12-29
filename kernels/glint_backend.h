/* glint_backend.h: the one C ABI between the Glint host (Rust, `gds`) and a
 * device backend.
 *
 * A backend is a shared library, `libglint_<name>.so` or .dylib (cpu, sycl, hip, cuda,
 * metal, rknn, ...), loaded at run time. The host holds no device or vendor
 * code: it reads the model file, builds the prompt, describes the model to the
 * backend and reads the answers. Everything a backend needs to know about its
 * device arrives through `glint_open`'s option string, which the host passes
 * through from the command line without reading it.
 *
 * ---------------------------------------------------------------------------
 * What, never how
 * ---------------------------------------------------------------------------
 * The backends are optimised separately because the hardware differs: Intel
 * XMX multiplies 32 or 64 products per channel on a power-limited card, AMD
 * WMMA works on 16x16 tiles, NVIDIA tensor cores have their own shapes, and
 * the memory hierarchies and kernel-launch costs are different on each. A
 * shared kernel structure would be the lowest common denominator of all of
 * them. So this header states only the arithmetic a call must produce:
 *
 *  - No tile size, packing layout, work-group shape, operand order or blocking
 *    appears here. Tensors are uploaded in the model file's neutral layout
 *    (one code per byte, or packed nibbles, row-major); each backend repacks
 *    them privately inside the upload call, once, however its kernels want.
 *  - Each backend owns its tuning parameters (through its option string) and
 *    its own benchmark. The only shared thing is the correctness oracle: the
 *    golden integer sums and the CPU reference backend.
 *  - A model file may be calibrated for one backend family (different
 *    hardware favours a different mix of bit widths). The capability report
 *    says which pairs a device multiplies natively and how fast each is; the
 *    host picks the file by that report and assumes nothing else.
 *
 * ---------------------------------------------------------------------------
 * Three levels of entry point; a backend takes the coarsest it wants
 * ---------------------------------------------------------------------------
 *  Level 3, whole forward (`glint_graph_*`). The host hands over the whole
 *    model as a list of blocks and then one call per request: token ids in,
 *    a few floats per answer slot out. Nothing crosses the ABI in between, so
 *    the backend may fuse, reorder, batch kernels and keep everything on the
 *    device as it sees fit. A graph-compiler target (an NPU with a vendor
 *    compiler, e.g. RKNN) lives here too: it loads its own compiled artefact
 *    with `glint_graph_load` instead of taking the blocks.
 *
 *  Level 2, blocks (`glint_block_*`). One call per half layer, each a unit a
 *    device wants to fuse: [normalise -> rotate + quantize -> integer GEMM ->
 *    scale epilogue -> activation -> ... -> normalise + residual]. Three
 *    kinds: gated convolution, gated attention (the whole of it, the backend
 *    chunking the queries itself), SwiGLU feed-forward. 48 calls per request
 *    for d1-2B; the hidden state stays on the device between them, and the
 *    host can stop a request between blocks when its caller has gone.
 *
 *  Level 1, stages (`glint_rmsnorm`, `glint_quantize`, `glint_gemm`, ...).
 *    One call per fused step, about 15 per layer. This is the fallback: what
 *    the CPU reference backend is written in, what `gds check` uses to compare
 *    intermediate values with the golden file, and the quickest way to bring
 *    up a new device before its fused kernels exist. A backend tuned for
 *    speed is not expected to serve through it.
 *
 * Why not stages only: ~370 calls per request, each a kernel launch the
 * backend cannot fuse with its neighbours (the quantizer with the GEMM that
 * reads it, the GEMM's scale epilogue with the activation after it), which is
 * exactly where a GPU loses time on the short inputs that dominate traffic.
 * Why not whole-forward only: every backend would re-implement the layer
 * order and nothing in between could be checked. With the three levels the
 * model is still described once, by the host, as data (the block structs
 * below say what each block computes); a backend chooses how much of it to
 * take in one call, and says so in its capability report
 * (`preferred_level`). The host uses the preferred level unless told
 * otherwise. Every level must give the same answers within the float
 * tolerance, and the same integer sums exactly.
 *
 * Rules that hold at every level:
 *  - Data stays on the device: operations take and return opaque handles.
 *    Host memory is touched only by uploads, token ids and small index
 *    arrays, the answer read (a few floats per slot), and the check functions.
 *  - Calls may be asynchronous: a backend may enqueue and return; order on a
 *    device is call order. Only functions marked SYNC wait. An error from
 *    enqueued work may surface at the next SYNC call.
 *  - Attention never needs memory proportional to T * T: a 12.5k-token input
 *    is attended in ranges of query rows (host-driven at level 1, the
 *    backend's own choice above it).
 *  - Every symbol in this header must be exported. A level a backend does not
 *    implement fails with -1; the capability flags say which levels work.
 *
 * Mandatory for every backend, whatever its level, because the acceptance
 * test runs through them: life cycle and capabilities, the uploads,
 * `glint_codes_alloc` / `glint_codes_write` and `glint_gemm_i32` (the golden
 * integer sums from given codes). A graph-compiler target that cannot run a
 * single GEMM is the one exception and is accepted on answers alone.
 *
 * ---------------------------------------------------------------------------
 * The d1q arithmetic every backend must reproduce
 * ---------------------------------------------------------------------------
 * For one weight GEMM with input row x (width d, a multiple of 128):
 *
 *   x'      = H128 (signs * x)     per block of 128; H the orthonormal
 *                                  Sylvester-Hadamard matrix (natural order,
 *                                  H[i][j] = (-1)^popcount(i & j) / sqrt(128))
 *   step    = alpha * max(sqrt(mean(x'^2)), 1e-12)            one per row
 *   a[k]    = clamp(round_half_even(x'[k] / step), -2^(b-1), 2^(b-1) - 1)
 *   acc[o]  = sum_k a[k] * q[o][k]            EXACT, int32 (never overflows:
 *                                             |acc| <= 7680 * 128 * 128)
 *   y[o]    = acc[o] * step * scale[o]
 *
 * `acc` is the acceptance test: from given codes it must match the CPU
 * reference bit for bit. Everything else is float (the backend's working
 * precision, reported in the capabilities) and is held to a tolerance.
 *
 * ---------------------------------------------------------------------------
 * Conventions
 * ---------------------------------------------------------------------------
 *  - Every function returning int: 0 = success, -1 = failure, detail from
 *    glint_last_error(). No function may throw or abort across the ABI.
 *  - One device handle is used by one thread at a time (the host serialises).
 *  - A float buffer is a row-major matrix [rows, cols]; rows are tokens.
 *  - Host float data crossing the ABI is always IEEE float32, whatever the
 *    backend's working precision.
 *  - Pointers passed in are valid only for the duration of the call; handles
 *    passed to a `create` call must outlive the object created from them.
 *  - `out` handles must already be allocated with the documented shape; an
 *    `out` may alias an input only where a function says so.
 */

#ifndef GLINT_BACKEND_H
#define GLINT_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLINT_ABI_VERSION 1u

typedef struct glint_device glint_device; /* one opened device */
typedef struct glint_tensor glint_tensor; /* float constant (weights of norms, conv kernels, embedding) */
typedef struct glint_weight glint_weight; /* integer GEMM weight: codes + one scale per output row */
typedef struct glint_quant  glint_quant;  /* one GEMM input's quantizer: signs, alpha, bits */
typedef struct glint_buffer glint_buffer; /* float matrix [rows, cols], working precision */
typedef struct glint_codes  glint_codes;  /* quantized rows [rows, cols] + one step per row */

/* ------------------------------------------------------------------------ */
/* Life cycle and capabilities                                              */
/* ------------------------------------------------------------------------ */

/* The ABI version this library was built against; the host refuses a mismatch. */
uint32_t glint_abi_version(void);

/* Short backend name: "cpu", "sycl", "hip", "cuda", "metal", "rknn". */
const char* glint_backend_name(void);

/* Open a device. `options` is a backend-defined "key=value;key=value" string
 * (may be NULL or empty), e.g. which device to use or how many threads; the
 * host does not interpret it. On failure *out is NULL and
 * glint_last_error(NULL) describes why. */
int glint_open(const char* options, glint_device** out);

/* Release the device and everything still allocated on it. */
void glint_close(glint_device* dev);

/* The last error on this device (or, with NULL, the last glint_open error on
 * this thread). Never NULL; valid until the next call on the device. */
const char* glint_last_error(glint_device* dev);

/* One weight-bits x activation-bits pair the device multiplies natively,
 * i.e. without unpacking the narrower operand to a wider one. */
typedef struct glint_precision {
    uint8_t weight_bits;     /* 8 or 4 (signed codes) */
    uint8_t activation_bits; /* 8 or 4 (signed codes) */
    uint16_t reserved;
    float relative_rate;     /* measured rate relative to the 8x8 pair; 0 = not measured */
} glint_precision;

#define GLINT_CAP_ASYNC         (1u << 0) /* operations may return before the work is done */
#define GLINT_CAP_WHOLE_FORWARD (1u << 1) /* level 3: glint_graph_create / glint_graph_run */
#define GLINT_CAP_STAGES        (1u << 2) /* level 1: the stage operations */
#define GLINT_CAP_REFERENCE     (1u << 3) /* a device-free oracle: accepts every pair by unpacking; not for serving speed */
#define GLINT_CAP_BLOCKS        (1u << 4) /* level 2: glint_block_create / glint_block_run */
#define GLINT_CAP_GRAPH_FILE    (1u << 5) /* level 3 from the backend's own compiled artefact: glint_graph_load */

#define GLINT_LEVEL_STAGES 1u
#define GLINT_LEVEL_BLOCKS 2u
#define GLINT_LEVEL_GRAPH  3u

#define GLINT_MAX_PRECISIONS 16

typedef struct glint_caps {
    uint32_t struct_size;      /* host sets to sizeof(glint_caps) before the call */
    uint32_t abi_version;
    uint32_t flags;            /* GLINT_CAP_* */
    uint32_t float_bits;       /* working float precision of buffers: 16 or 32 */
    uint32_t n_precisions;
    glint_precision precisions[GLINT_MAX_PRECISIONS]; /* fastest first: precisions[0] is the pair this device prefers */
    uint32_t preferred_level;  /* GLINT_LEVEL_*: how much of the graph the backend wants per call */
    uint32_t attention_query_rows; /* level 1 only: most query rows to give one glint_attention call (callers use ranges this large, not smaller); 0 = all rows in one call */
    uint32_t max_rows;         /* most token rows in one request (one call, at any level); 0 = unknown */
    uint32_t request_mb;       /* was reserved. The request memory, in MiB, that a pass should fit to run at the
                                  backend's speed: a backend that recycles request memory up to a limit and is slow
                                  beyond it says the limit here, and the host keeps a pass that several requests share
                                  within it (a request alone runs whatever its size). 0 = no such limit known */
    char preferred_build[32];  /* the model build (bit-width mix) fastest on this hardware, as a d1q file names
                                  itself in its manifest ("w8a8", "mixB", ...); "" = no preference beyond the
                                  precision list. A hint for choosing among files, never a requirement. */
    uint64_t memory_total;     /* bytes; 0 = unknown */
    uint64_t memory_free;      /* bytes at the time of the call; 0 = unknown */
    char device_name[128];     /* human-readable, NUL-terminated */
} glint_caps;

/* The host loads a model file only if every (weight bits, activation bits)
 * pair in it is listed here: a file the backend would have to unpack is
 * refused, not silently run at the wider rate. Given several files it picks
 * the one this report makes cheapest (multiply work / relative_rate), or the
 * one named by preferred_build. */
int glint_get_caps(glint_device* dev, glint_caps* caps);

/* SYNC. Wait for everything enqueued on the device; report any deferred error. */
int glint_sync(glint_device* dev);

/* ------------------------------------------------------------------------ */
/* Uploads (model load). Layouts are the d1q file's own; a backend repacks   */
/* privately (planar nibbles, tiles, fp16, ...) inside these calls.          */
/* ------------------------------------------------------------------------ */

#define GLINT_DTYPE_F32  1u
#define GLINT_DTYPE_BF16 2u
#define GLINT_DTYPE_F16  3u

/* A float constant, row-major [rows, cols] (a vector is [1, cols]). */
int glint_tensor_upload(glint_device* dev, uint32_t dtype, const void* data,
                        uint64_t rows, uint64_t cols, glint_tensor** out);
void glint_tensor_free(glint_device* dev, glint_tensor* t);

/* An integer GEMM weight [rows = outputs, cols = inputs] in the rotated basis.
 *   bits == 8: `codes` is int8, rows * cols bytes, row-major.
 *   bits == 4: `codes` is packed two's-complement nibbles, element 2i in the
 *              low nibble of byte i, every row padded to a whole byte:
 *              rows * ceil(cols / 2) bytes.
 * `scale` is one float32 per output row. No zero point. */
int glint_weight_upload(glint_device* dev, uint32_t bits, const void* codes,
                        uint64_t rows, uint64_t cols, const float* scale,
                        glint_weight** out);
void glint_weight_free(glint_device* dev, glint_weight* w);

/* One GEMM input's quantizer: `signs` is cols values of +1 / -1 (int8),
 * `alpha` the calibrated step factor, `bits` the activation width (8 or 4). */
int glint_quant_upload(glint_device* dev, const int8_t* signs, uint64_t cols,
                       float alpha, uint32_t bits, glint_quant** out);
void glint_quant_free(glint_device* dev, glint_quant* q);

/* ------------------------------------------------------------------------ */
/* Buffers (per request)                                                     */
/* ------------------------------------------------------------------------ */

int glint_buffer_alloc(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out);
void glint_buffer_free(glint_device* dev, glint_buffer* b);

/* Quantized rows: [rows, cols] signed `bits`-bit codes and one step per row. */
int glint_codes_alloc(glint_device* dev, uint64_t rows, uint64_t cols, uint32_t bits, glint_codes** out);
void glint_codes_free(glint_device* dev, glint_codes* c);

/* Debug and `gds check` only; not on the serving path.
 * SYNC. Copy `nrows` rows starting at `row0` to host float32 [nrows, cols]. */
int glint_buffer_read(glint_device* dev, const glint_buffer* b, uint64_t row0, uint64_t nrows, float* out);
/* Fill the whole buffer from host float32 [rows, cols]. */
int glint_buffer_write(glint_device* dev, glint_buffer* b, const float* data);
/* SYNC. Codes as int8 [rows, cols] (one code per byte, whatever the width) and steps [rows]. */
int glint_codes_read(glint_device* dev, const glint_codes* c, int8_t* codes, float* step);
int glint_codes_write(glint_device* dev, glint_codes* c, const int8_t* codes, const float* step);

/* ------------------------------------------------------------------------ */
/* Level 1: stage operations                                                 */
/* ------------------------------------------------------------------------ */

/* out[r] = table[ids[r]].   table [vocab, d]; out [n, d]. */
int glint_embed(glint_device* dev, const glint_tensor* table, const int32_t* ids,
                uint64_t n, glint_buffer* out);

/* RMS normalisation over each row, then an optional residual add:
 *   out[r] = weight * x[r] / sqrt(mean(x[r]^2) + eps)  (+ residual[r])
 * weight [1, cols]. residual may be NULL. out may alias x or residual. */
int glint_rmsnorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight,
                  float eps, const glint_buffer* residual, glint_buffer* out);

/* Rotate and quantize every row (the arithmetic at the top of this file).
 * out: codes [x.rows, x.cols] at q's width. */
int glint_quantize(glint_device* dev, const glint_buffer* x, const glint_quant* q, glint_codes* out);

/* Integer GEMM and scale to float:
 *   out[r][o] = (sum_k a[r][k] * w[o][k]) * a.step[r] * w.scale[o]
 * out [a.rows, w.rows]. The sum is exact int32. */
int glint_gemm(glint_device* dev, const glint_codes* a, const glint_weight* w, glint_buffer* out);

/* SYNC. The same integer sums, unscaled, to host int32 [a.rows, w.rows]:
 * what `gds check` compares bit for bit with the golden file. */
int glint_gemm_i32(glint_device* dev, const glint_codes* a, const glint_weight* w, int32_t* out);

/* Float linear without bias: out [x.rows, w.rows] = x @ w^T.  w [o, x.cols].
 * (The per-head attention gate, 16 x 2048, is the only one.) */
int glint_linear(glint_device* dev, const glint_buffer* x, const glint_tensor* w, glint_buffer* out);

/* SwiGLU gate: ab [T, 2n] holds a (first n columns) and b (last n).
 *   out [T, n] = silu(a) * b,   silu(v) = v * sigmoid(v) */
int glint_swiglu(glint_device* dev, const glint_buffer* ab, glint_buffer* out);

/* Gated causal depthwise convolution: bcx [T, 3C] holds B, C, X (C columns
 * each, in that order); kernel [C, K] (K = 7).
 *   h[t][c]   = B[t][c] * X[t][c]
 *   out[t][c] = C[t][c] * sum_{i<K} kernel[c][i] * h[t - (K-1) + i][c]   (h = 0 before row 0)
 * out [T, C]. */
int glint_conv_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel,
                    glint_buffer* out);

typedef struct glint_attn_shape {
    uint32_t heads;    /* query heads (16) */
    uint32_t kv_heads; /* key/value heads (4); query head h reads kv head h / (heads / kv_heads) */
    uint32_t head_dim; /* 128 */
    uint32_t reserved;
} glint_attn_shape;

/* Attention, step 1, in place on qkv [T, (heads + 2 * kv_heads) * head_dim],
 * columns laid out [Q: heads x head_dim][K: kv_heads x head_dim][V: ...]:
 *   every Q head vector and K head vector is RMS-normalised over head_dim
 *   with q_norm / k_norm ([1, head_dim]) and `eps`, then rotated (RoPE):
 *     angle[t][i] = (pos0 + t) * theta^(-2i / head_dim)   for i <  rope_angles
 *                 = 0                                      for i >= rope_angles
 *     v'[i]              = v[i] * cos - v[i + head_dim/2] * sin
 *     v'[i + head_dim/2] = v[i + head_dim/2] * cos + v[i] * sin     (i < head_dim/2)
 *   V is left as it is. */
int glint_attention_prepare(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* shape,
                            const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                            double rope_theta, uint32_t rope_angles, uint64_t pos0);

#define GLINT_MASK_SET    1u /* query i sees key j iff i < state_len or j < state_len or group[i] == group[j] */
#define GLINT_MASK_WINDOW 2u /* query i sees key j iff i - window < j <= i  (window >= T: plain causal) */

typedef struct glint_mask {
    uint32_t kind;        /* GLINT_MASK_* */
    uint32_t window;      /* GLINT_MASK_WINDOW */
    uint64_t state_len;   /* GLINT_MASK_SET */
    const int32_t* group; /* GLINT_MASK_SET: one id per row, T entries (any value below state_len) */
} glint_mask;

/* Attention, step 2, for query rows [q0, q0 + nq): softmax over the keys the
 * mask allows of (Q . K) / sqrt(head_dim), applied to V; then each head's
 * output is multiplied by sigmoid(gate[t][head]) when `gate` ([T, heads]
 * logits) is not NULL.
 * Writes rows [q0, q0 + nq) of out [T, heads * head_dim]; other rows are
 * untouched. qkv must have been through glint_attention_prepare. A backend
 * must not allocate memory proportional to T * T.
 *
 * For callers: a backend may do work per call that does not depend on nq
 * (the SYCL and CPU backends lay K and V out afresh on every call), so many
 * small query ranges per layer are costly. Use the largest range the caps
 * allow: attention_query_rows when it is not 0, else all rows at once.
 * For model files: backends have fast paths for the usual shapes (the SYCL
 * backend's: quantized widths that are multiples of 128, which the format
 * requires anyway, and head_dim a multiple of 16). Other shapes must still
 * be computed correctly; they may be slower. */
int glint_attention(glint_device* dev, const glint_buffer* qkv, const glint_buffer* gate,
                    const glint_attn_shape* shape, const glint_mask* mask,
                    uint64_t q0, uint64_t nq, glint_buffer* out);

/* out[r] = x[rows[r]].   out [n, x.cols]. */
int glint_gather(glint_device* dev, const glint_buffer* x, const int32_t* rows, uint64_t n,
                 glint_buffer* out);

/* SYNC. The answer read: logits of chosen vocabulary rows at each row of x.
 *   out[r * n_tokens + j] = dot(x[r], table[token_ids[j]])
 * x [n, d] (the normalised hidden states at the answer slots), table the
 * (tied) embedding [vocab, d]. out is host float32 [x.rows * n_tokens]. */
int glint_head(glint_device* dev, const glint_buffer* x, const glint_tensor* table,
               const int32_t* token_ids, uint64_t n_tokens, float* out);

/* ------------------------------------------------------------------------ */
/* Level 2: blocks                                                           */
/* ------------------------------------------------------------------------ */
/* A block is one residual half of a layer, created once at load from handles
 * already uploaded, and run in place on the hidden state h [T, d]:
 *
 *     h <- h + rmsnorm(F(rmsnorm(h, norm_in)), norm_out)
 *
 * The structs say what F computes, in terms of the stage operations above
 * (their documentation is the definition); how a backend fuses, tiles or
 * schedules it is its own business. Results must match the stage operations
 * run in the order written, within the float tolerance. */

typedef struct glint_block glint_block;

/* F(n) = gemm(quantize(conv_gate(gemm(quantize(n, q_in), w_in), kernel), q_out), w_out) */
typedef struct glint_conv_block {
    const glint_tensor* norm_in;
    const glint_quant*  q_in;
    const glint_weight* w_in;   /* [3C, d]: B, C, X stacked */
    const glint_tensor* kernel; /* [C, K] */
    const glint_quant*  q_out;
    const glint_weight* w_out;  /* [d, C] */
    const glint_tensor* norm_out;
    float eps;
} glint_conv_block;

/* F(n) = gemm(quantize(A, q_out), w_o), where
 *   qkv  = gemm(quantize(n, q_in), w_qkv), through glint_attention_prepare
 *   gate = glint_linear(n, gate)
 *   A    = glint_attention(qkv, gate, mask) over every query row.
 * mask_kind GLINT_MASK_SET takes state_len / group from the run context;
 * GLINT_MASK_WINDOW uses `window`. */
typedef struct glint_attention_block {
    const glint_tensor* norm_in;
    const glint_quant*  q_in;
    const glint_weight* w_qkv;  /* [(heads + 2 kv_heads) * head_dim, d]: Q, K, V stacked */
    const glint_tensor* gate;   /* [heads, d] */
    const glint_tensor* q_norm; /* [1, head_dim] */
    const glint_tensor* k_norm;
    const glint_quant*  q_out;
    const glint_weight* w_o;    /* [d, heads * head_dim] */
    const glint_tensor* norm_out;
    float eps;
    glint_attn_shape shape;
    double rope_theta;
    uint32_t rope_angles;
    uint32_t mask_kind;
    uint32_t window;
    uint32_t reserved;
} glint_attention_block;

/* F(n) = gemm(quantize(swiglu(gemm(quantize(n, q_in), w_ab)), q_mid), w_out) */
typedef struct glint_ffn_block {
    const glint_tensor* norm_in;
    const glint_quant*  q_in;
    const glint_weight* w_ab;   /* [2n, d]: the SiLU branch, then the gate branch */
    const glint_quant*  q_mid;
    const glint_weight* w_out;  /* [d, n] */
    const glint_tensor* norm_out;
    float eps;
} glint_ffn_block;

#define GLINT_BLOCK_CONV      1u
#define GLINT_BLOCK_ATTENTION 2u
#define GLINT_BLOCK_FFN       3u

/* `desc` points at the struct for `kind`. The handles it names must outlive the block. */
int glint_block_create(glint_device* dev, uint32_t kind, const void* desc, glint_block** out);
void glint_block_free(glint_device* dev, glint_block* b);

/* What a request adds to the model: where its tokens sit and who sees whom. */
typedef struct glint_run_context {
    uint64_t pos0;        /* position of row 0 (0 for a whole request) */
    uint64_t state_len;   /* GLINT_MASK_SET */
    const int32_t* group; /* GLINT_MASK_SET: [T] */
} glint_run_context;

/* Run a block in place on h [T, d]. */
int glint_block_run(glint_device* dev, const glint_block* block, const glint_run_context* ctx, glint_buffer* h);

/* ------------------------------------------------------------------------ */
/* Level 3: whole forward                                                    */
/* ------------------------------------------------------------------------ */

typedef struct glint_graph glint_graph;

/* The model as its blocks in execution order, with the token embedding (also
 * the answer head) and the final norm. One request then is:
 *   h = embed(ids); every block in order; x = rmsnorm(h[slot_rows], final_norm);
 *   out = glint_head(x, embed, token_ids)
 * The blocks and tensors must outlive the graph. */
int glint_graph_create(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks,
                       const glint_tensor* embed, const glint_tensor* final_norm, float eps,
                       glint_graph** out);

/* Graph-compiler targets (GLINT_CAP_GRAPH_FILE): the backend's own compiled
 * artefact of the same model, e.g. a vendor NPU file with fixed shapes. No
 * uploads are made; the integer-sum check does not apply. Declared so the ABI
 * need not change; no backend implements it yet. */
int glint_graph_load(glint_device* dev, const char* path, glint_graph** out);
void glint_graph_free(glint_device* dev, glint_graph* g);

typedef struct glint_forward_request {
    const int32_t* ids;        /* [n_tokens] */
    uint64_t n_tokens;
    uint64_t state_len;        /* GLINT_MASK_SET on the full-attention blocks */
    const int32_t* group;      /* [n_tokens] */
    const int32_t* slot_rows;  /* [n_slots] rows whose final hidden state is read */
    uint64_t n_slots;
    const int32_t* token_ids;  /* [n_head_tokens] vocabulary rows to score */
    uint64_t n_head_tokens;
} glint_forward_request;

/* SYNC. out is host float32 [n_slots * n_head_tokens], as glint_head. */
int glint_graph_run(glint_device* dev, const glint_graph* graph, const glint_forward_request* req, float* out);

/* ======================================================================== */
/* Feature level 2 (append-only; GLINT_ABI_VERSION stays 1)                  */
/* ======================================================================== */
/* Everything above this line is feature level 1 and is unchanged: no symbol,
 * struct layout or meaning differs. Level 2 adds what a second model family
 * needs (decider4b: a Qwen3.5 trunk of pre-norm layers, 24 of them
 * gated-delta-net recurrences and 8 gated causal attention, read by a pointer
 * head), as new functions, new enum values and new structs only.
 *
 * How a backend says what it has: `glint_get_features`. A library that does
 * not export that symbol is a level 1 backend and is used exactly as before;
 * the host never calls a level 2 function on it and never hands it a level 2
 * enum value. A library that does export it must export every symbol of this
 * section (one it does not implement fails with -1) and lists what works in
 * the report. The host loads a model only if the backend lists every
 * operation, block kind and flag the model's family needs at the level in
 * use, and says which one is missing otherwise.
 *
 * Summary of the additions:
 *   report    glint_features, glint_get_features
 *   stages    glint_add, glint_linear_bias, glint_attention_prepare_rope,
 *             glint_gate, glint_gdn, glint_pointer_head (SYNC)
 *   mask      GLINT_MASK_BRANCH (glint_attention, and the blocks)
 *   blocks    GLINT_BLOCK_GDN (glint_gdn_block),
 *             GLINT_BLOCK_GATED_ATTENTION (glint_gated_attention_block),
 *             and `norm_out == NULL` in any block: a pre-norm block
 *   graph     glint_graph_create_pointer, glint_graph_run_pointer (SYNC)
 */

#define GLINT_ABI_FEATURE_LEVEL 2u

/* Level 1 stage operations a level 2 backend adds (glint_features.ops). */
#define GLINT_OP_ADD            (1ull << 0) /* glint_add */
#define GLINT_OP_LINEAR_BIAS    (1ull << 1) /* glint_linear_bias */
#define GLINT_OP_ATTENTION_ROPE (1ull << 2) /* glint_attention_prepare_rope */
#define GLINT_OP_GATE           (1ull << 3) /* glint_gate */
#define GLINT_OP_GDN            (1ull << 4) /* glint_gdn on a single chain (ctx NULL, or no rows after the state) */
#define GLINT_OP_POINTER_HEAD   (1ull << 5) /* glint_pointer_head */
#define GLINT_OP_MASK_BRANCH    (1ull << 6) /* GLINT_MASK_BRANCH in glint_attention */
#define GLINT_OP_GDN_BRANCH     (1ull << 7) /* glint_gdn over a branched sequence */

/* glint_features.flags */
#define GLINT_FEATURE_PRENORM       (1ull << 0) /* every listed block kind accepts norm_out == NULL */
#define GLINT_FEATURE_BRANCH        (1ull << 1) /* the listed GDN and gated-attention blocks (and a pointer graph) take a branched run context */
#define GLINT_FEATURE_GRAPH_POINTER (1ull << 2) /* level 3: glint_graph_create_pointer / glint_graph_run_pointer */
#define GLINT_FEATURE_FULL_ATTENTION (1ull << 5) /* gated-attention blocks accept mask_kind GLINT_MASK_SET: full attention over one chain (run context: state_len == rows, one group id for every row; any other context is an error) */

typedef struct glint_features {
    uint32_t struct_size;   /* host sets to the sizeof(glint_features) it was built with; the backend
                               writes no more than that many bytes and sets it to what it wrote */
    uint32_t feature_level; /* the GLINT_ABI_FEATURE_LEVEL the backend was built against */
    uint64_t ops;           /* GLINT_OP_*: level 2 stage operations that work */
    uint64_t block_kinds;   /* bit (1ull << GLINT_BLOCK_*) for every block kind glint_block_create
                               takes, the level 1 kinds included */
    uint64_t flags;         /* GLINT_FEATURE_* */
} glint_features;

/* What this device implements beyond feature level 1. Later levels append
 * fields to the struct; `struct_size` says how much of it both sides know. */
int glint_get_features(glint_device* dev, glint_features* features);

/* ------------------------------------------------------------------------ */
/* Branched sequences                                                        */
/* ------------------------------------------------------------------------ */
/* A request to a causal model is one state followed by several questions,
 * each of which must be read as if it alone followed the state. Run one row
 * per question, the state is computed once per question; a causal model's
 * state rows do not depend on what follows them, so the same answers come
 * from ONE pass over [state][branch 1][branch 2]... in which every branch
 * continues from the end of the state. That is a branched sequence, described
 * by the fields glint_run_context already has:
 *
 *   rows [0, state_len)   the state (the trunk)
 *   rows >= state_len     branches: each a maximal run of rows with one
 *                         group[] value, in order; group[] is read only there
 *
 * and it means, for every operation that looks at other rows:
 *
 *   pred(t)  the row before t along its own chain:
 *              t - 1            if t < state_len, or t is not the first row of its branch
 *              state_len - 1    if t is the first row of a branch
 *              none             if t == 0
 *   pos(t)   the position of row t (rotary embedding):
 *              pos0 + t                                        if t < state_len
 *              pos0 + state_len + (t - first row of t's branch) otherwise
 *   sees(i, j), GLINT_MASK_BRANCH: query row i attends to key row j iff
 *              j <= i  and  (j < state_len  or  group[j] == group[i])
 *
 * A single chain is the special case with no rows after the state:
 * state_len == T (group is then not read and may be NULL); pred(t) = t - 1,
 * pos(t) = pos0 + t, and GLINT_MASK_BRANCH is plain causal attention.
 *
 * The host sends a branched context only to a backend that reports it
 * (GLINT_OP_MASK_BRANCH and GLINT_OP_GDN_BRANCH at level 1,
 * GLINT_FEATURE_BRANCH above); to others it sends one single chain per
 * question. How a backend runs a branch (a copy of the state's recurrence
 * state per branch, a key range per branch, all branches in one batch) is its
 * own business. Results must equal the single chains [state][branch k] run
 * one by one, within the float tolerance. */

#define GLINT_MASK_BRANCH 3u /* glint_mask.kind: sees(i, j) above; uses state_len and group, not window */

/* ------------------------------------------------------------------------ */
/* Level 1: stage operations added at feature level 2                        */
/* ------------------------------------------------------------------------ */

/* out[r][c] = a[r][c] + b[r][c].  All three [rows, cols]. out may alias a or b.
 * (The residual add of a pre-norm layer.) */
int glint_add(glint_device* dev, const glint_buffer* a, const glint_buffer* b, glint_buffer* out);

/* Float linear with bias: out [x.rows, w.rows] = x @ w^T + bias.
 * w [o, x.cols], bias [1, o]. */
int glint_linear_bias(glint_device* dev, const glint_buffer* x, const glint_tensor* w,
                      const glint_tensor* bias, glint_buffer* out);

/* Attention, step 1, with the rotary embedding on a leading part of each
 * head and explicit positions. In place on qkv, laid out as for
 * glint_attention_prepare: [Q: heads x head_dim][K: kv_heads x head_dim][V].
 *   every Q head vector and K head vector is RMS-normalised over head_dim
 *   with q_norm / k_norm ([1, head_dim]) and `eps`, as glint_attention_prepare
 *   does, then its first `rope_dim` elements are rotated in pairs
 *   (i, i + rope_dim / 2):
 *     angle[t][i]            = positions[t] * rope_theta^(-2i / rope_dim)     i < rope_dim / 2
 *     v'[i]                  = v[i] * cos - v[i + rope_dim/2] * sin
 *     v'[i + rope_dim/2]     = v[i + rope_dim/2] * cos + v[i] * sin
 *   elements rope_dim .. head_dim - 1 and all of V are left as they are.
 * rope_dim is even and <= head_dim. positions [T], or NULL for positions[t] = t.
 * (glint_attention_prepare is the case rope_dim == head_dim with only the
 * first rope_angles pairs turning, a different pairing when rope_angles <
 * head_dim / 2; neither function can stand in for the other.)
 * A model with "multi-axis" rotary embedding (MRoPE) whose input is text
 * only gives every axis the same position, which is exactly this function;
 * there is no separate MRoPE operation. */
int glint_attention_prepare_rope(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* shape,
                                 const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                                 double rope_theta, uint32_t rope_dim, const int32_t* positions);

/* Element-wise gate: out[r][c] = x[r][c] * sigmoid(gate[r][c]).
 * All three [rows, cols]. out may alias x. */
int glint_gate(glint_device* dev, const glint_buffer* x, const glint_buffer* gate, glint_buffer* out);

typedef struct glint_gdn_shape {
    uint32_t key_heads;   /* Hk (16) */
    uint32_t value_heads; /* Hv (32), a multiple of Hk; value head h reads key head h / (Hv / Hk) */
    uint32_t key_dim;     /* Dk (128) */
    uint32_t value_dim;   /* Dv (128) */
} glint_gdn_shape;

/* Gated delta net: the token mixer of a "linear attention" layer. A
 * recurrence along each chain of the (possibly branched) sequence: every
 * value head keeps a matrix S [Dk, Dv] that decays, is corrected by the
 * delta rule with the row's key and value, and is read with the row's query.
 *
 * Inputs, T rows each:
 *   qkv [T, C], C = 2 Hk Dk + Hv Dv   columns [Q: Hk x Dk][K: Hk x Dk][V: Hv x Dv]
 *   z   [T, Hv Dv]                    output gate logits
 *   ab  [T, 2 Hv]                     columns [a: Hv][b: Hv]: decay and write-strength logits
 * Constants: kernel [C, K] (K = 4), a_log [1, Hv], dt_bias [1, Hv], norm [1, Dv].
 * ctx: the branched sequence (pred above); NULL = one chain. pos0 is not read.
 *
 * For every row t, with x^(n) the n-th predecessor of t along pred (a missing
 * predecessor contributes 0 in step 1, and S = 0 before the first row):
 *
 *  1. short causal convolution over the chain, per channel, then SiLU
 *       c[t][ch] = silu( sum_{i<K} kernel[ch][i] * qkv[t^(K-1-i)][ch] )         silu(v) = v * sigmoid(v)
 *     (i = K-1 is row t itself, i = 0 its (K-1)-th predecessor)
 *  2. split c[t] as qkv is laid out; per key head g
 *       q[g] = Q[g] / sqrt(sum(Q[g]^2) + 1e-6) / sqrt(Dk)
 *       k[g] = K[g] / sqrt(sum(K[g]^2) + 1e-6)
 *  3. per value head h, with g = h / (Hv / Hk)
 *       beta  = sigmoid(b[t][h])
 *       decay = exp( -exp(a_log[h]) * softplus(a[t][h] + dt_bias[h]) )           softplus(v) = log(1 + exp(v))
 *       S     = decay * S(pred(t))                                              [Dk, Dv]
 *       u[j]  = V[h][j] - sum_i S[i][j] * k[g][i]
 *       S[i][j] += k[g][i] * (beta * u[j])                                      this is S(t)
 *       o[h][j]  = sum_i S[i][j] * q[g][i]
 *  4. gated RMS normalisation over each head's Dv values
 *       out[t][h][j] = norm[j] * o[h][j] / sqrt(mean_j(o[h]^2) + eps) * silu(z[t][h][j])
 *
 * out [T, Hv Dv], columns [value head][Dv]. out must not alias an input.
 *
 * Precision: steps 3 and 4 (S, u, o and the sums over them) are computed in
 * float32 or wider, whatever the backend's working precision; S accumulates
 * over the whole chain and half precision does not hold it. Nothing else of
 * a pre-norm model needs more than the working precision: the residual stream
 * in float16 was measured against float32 on the decider4b family's real
 * file (204 requests, three backends) and the answers are the same distance
 * from the float model either way.
 *
 * What this leaves to the backend: S(t) depends on S(pred(t)), so the plain
 * form is T steps in sequence per head, each a rank-one update of a 128 x 128
 * matrix (about 4 Dk Dv multiply-adds per head and row: 2% of the layer's
 * integer GEMM operations by count, but far more of its time, because they
 * are float operations in sequence and not integer matrix products: the SYCL
 * backend measured about 2 microseconds per row per layer on an Arc Pro B50
 * in the plain form). Heads are independent; branches are independent
 * given S at the end of the state. A device that cannot afford T sequential
 * steps may use any algebraically equal form: the reference model itself
 * evaluates this in chunks of 64 rows, solving each chunk's rows against each
 * other with a triangular system and touching S once per chunk. Steps 1, 2
 * and 4 are independent per row. Memory beyond the inputs is one S per head
 * and chain being advanced (32 x 128 x 128 floats), never T of them. */
int glint_gdn(glint_device* dev, const glint_buffer* qkv, const glint_buffer* z, const glint_buffer* ab,
              const glint_gdn_shape* shape, const glint_tensor* kernel, const glint_tensor* a_log,
              const glint_tensor* dt_bias, const glint_tensor* norm, float eps,
              const glint_run_context* ctx, glint_buffer* out);

/* A pointer head: scores a question's options by the hidden state at each
 * option's row against the hidden state at the question's decide row. */
typedef struct glint_pointer {
    const glint_tensor* wq; /* [p, d]  (p = 256) */
    const glint_tensor* bq; /* [1, p] */
    const glint_tensor* wk; /* [p, d] */
    const glint_tensor* bk; /* [1, p] */
    float scale;            /* 1 / sqrt(p) */
    uint32_t reserved;
} glint_pointer;

/* SYNC. The answer read of a pointer model (in place of glint_head).
 * x [n, d] holds, for each of `n_questions` questions in turn, the normalised
 * hidden state at its decide row and then at each of its option rows:
 * counts[i] = 1 + (options of question i), n = sum(counts).
 * For question i with rows r0 (decide), r1 .. rK:
 *     q      = glint_linear_bias(x[r0], wq, bq)                [p]
 *     k[j]   = glint_linear_bias(x[rj], wk, bk)                [p]
 *     out[.] = scale * dot(k[j], q)                            j = 1 .. K
 * out is host float32 [n - n_questions], the questions' options in order:
 * the logits the host turns into probabilities. */
int glint_pointer_head(glint_device* dev, const glint_buffer* x, const glint_pointer* head,
                       const uint32_t* counts, uint64_t n_questions, float* out);

/* ------------------------------------------------------------------------ */
/* Level 2: blocks added at feature level 2                                  */
/* ------------------------------------------------------------------------ */
/* Pre-norm blocks (GLINT_FEATURE_PRENORM). In ANY block description,
 * `norm_out == NULL` means the block has no output norm:
 *
 *     h <- h + F(rmsnorm(h, norm_in))
 *
 * (rmsnorm without residual, then glint_add). A non-NULL norm_out means what
 * it always did. A backend without the flag is never given a NULL.
 * The feed-forward block of a pre-norm model is GLINT_BLOCK_FFN with
 * norm_out == NULL, unchanged otherwise.
 *
 * A model whose RMSNorm computes (1 + weight) * x / rms(x) is uploaded with
 * 1 + weight as the weight; there is one RMSNorm arithmetic. */

/* F(n) = gemm(quantize(G, q_out), w_out), where
 *   c   = quantize(n, q_in)
 *   G   = glint_gdn(gemm(c, w_qkv), gemm(c, w_z), glint_linear(n, ab),
 *                   shape, kernel, a_log, dt_bias, norm, eps, run context)
 * The two GEMMs read the same codes; a backend may run them as one. */
typedef struct glint_gdn_block {
    const glint_tensor* norm_in;
    const glint_quant*  q_in;
    const glint_weight* w_qkv;   /* [2 Hk Dk + Hv Dv, d]: Q, K, V stacked */
    const glint_weight* w_z;     /* [Hv Dv, d] */
    const glint_tensor* ab;      /* [2 Hv, d] float: the a rows, then the b rows */
    const glint_tensor* kernel;  /* [2 Hk Dk + Hv Dv, K] */
    const glint_tensor* a_log;   /* [1, Hv] */
    const glint_tensor* dt_bias; /* [1, Hv] */
    const glint_tensor* norm;    /* [1, Dv] */
    const glint_quant*  q_out;
    const glint_weight* w_out;   /* [d, Hv Dv] */
    const glint_tensor* norm_out; /* NULL for a pre-norm block */
    float eps;
    glint_gdn_shape shape;
} glint_gdn_block;

/* Attention whose output gate is per element and comes from the same integer
 * GEMM input as Q, K and V.
 * F(n) = gemm(quantize(glint_gate(A, gemm(c, w_gate)), q_out), w_o), where
 *   c   = quantize(n, q_in)
 *   qkv = gemm(c, w_qkv), through glint_attention_prepare_rope with pos(t)
 *   A   = glint_attention(qkv, NULL, mask) over every query row
 * mask_kind GLINT_MASK_BRANCH takes state_len / group from the run context
 * and positions pos(t) of the branched sequence; GLINT_MASK_WINDOW uses
 * `window` and positions pos0 + t (window >= T: plain causal). */
typedef struct glint_gated_attention_block {
    const glint_tensor* norm_in;
    const glint_quant*  q_in;
    const glint_weight* w_qkv;  /* [(heads + 2 kv_heads) * head_dim, d]: Q, K, V stacked */
    const glint_weight* w_gate; /* [heads * head_dim, d] */
    const glint_tensor* q_norm; /* [1, head_dim] */
    const glint_tensor* k_norm;
    const glint_quant*  q_out;
    const glint_weight* w_o;    /* [d, heads * head_dim] */
    const glint_tensor* norm_out; /* NULL for a pre-norm block */
    float eps;
    glint_attn_shape shape;
    double rope_theta;
    uint32_t rope_dim;
    uint32_t mask_kind;
    uint32_t window;
    uint32_t reserved;
} glint_gated_attention_block;

#define GLINT_BLOCK_GDN             4u
#define GLINT_BLOCK_GATED_ATTENTION 5u

/* glint_block_create and glint_block_run take the new kinds as they take the
 * old. For them the run context describes a branched sequence (state_len ==
 * T, the row count of h, for a single chain). */

/* ------------------------------------------------------------------------ */
/* Level 3: a whole forward read by a pointer head                           */
/* ------------------------------------------------------------------------ */

/* As glint_graph_create, with the pointer head in place of the vocabulary
 * read. `head` is copied; the tensors it names must outlive the graph. */
int glint_graph_create_pointer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks,
                               const glint_tensor* embed, const glint_tensor* final_norm, float eps,
                               const glint_pointer* head, glint_graph** out);

typedef struct glint_pointer_request {
    const int32_t* ids;       /* [n_tokens] */
    uint64_t n_tokens;
    uint64_t state_len;       /* the branched sequence; n_tokens for a single chain */
    const int32_t* group;     /* [n_tokens]; may be NULL when state_len == n_tokens */
    const int32_t* rows;      /* [sum(counts)]: per question, its decide row, then its option rows */
    const uint32_t* counts;   /* [n_questions]: 1 + options */
    uint64_t n_questions;
} glint_pointer_request;

/* SYNC. One request:
 *   h = embed(ids); every block in order under the run context
 *   {pos0 = 0, state_len, group}; x = rmsnorm(h[rows], final_norm);
 *   out = glint_pointer_head(x, head, counts, n_questions)
 * out is host float32 [sum(counts) - n_questions]. */
int glint_graph_run_pointer(glint_device* dev, const glint_graph* graph, const glint_pointer_request* req, float* out);

/* ======================================================================== */
/* Feature level 3 (append-only; GLINT_ABI_VERSION stays 1)                  */
/* ======================================================================== */
/* Everything above this line is feature levels 1 and 2 and is unchanged.
 * Level 3 adds what a vision encoder needs, so that a request may carry
 * pictures and video frames: the d1 family's tower (LFM3-VL: gated depthwise
 * 2-D convolutions and all-to-all attention over one frame's patches, with a
 * rotary embedding per axis) and its projector into the language model's
 * embedding rows. Every operation here is float: nothing of the vision path
 * is quantized (docs/multimodal.md says why, and what would change that).
 *
 * How a backend says it has them: it exports `glint_scatter`. A library that
 * does not is a level 1 or 2 backend and is used exactly as before: it loads
 * and serves text, the host never calls a level 3 function on it, and a
 * request with media is refused on it with the name of what is missing. A
 * library that does export `glint_scatter` must export every symbol of this
 * section (one it does not implement fails with -1), reports
 * GLINT_ABI_FEATURE_LEVEL_3 as its feature_level, and lists what works in
 * glint_features.ops and .flags.
 *
 * GLINT_ABI_FEATURE_LEVEL above stays 2: backends that write that constant
 * into their report and are rebuilt against this header stay correct.
 *
 * What a vision path reuses from the levels below, unchanged: glint_rmsnorm,
 * glint_linear (Q, K and V stacked into one weight), glint_swiglu,
 * glint_attention with GLINT_MASK_SET and state_len == T (every row sees
 * every row) and gate == NULL, glint_add, glint_linear_bias,
 * glint_buffer_write (the pixel patches, host to device).
 *
 * Frames. The host runs a vision encoder one frame at a time: a picture is
 * one frame, a video one frame per time step. A frame is a grid of
 * height x width patches whose rows are in MERGE-BLOCK ORDER: with m = merge,
 * the patch at grid position (y, x) is row
 *
 *     ((y / m) * (width / m) + (x / m)) * m * m  +  (y % m) * m  +  (x % m)
 *
 * so the m x m patches that the projector merges into one language token are
 * consecutive rows. height and width are multiples of m.
 *
 * Summary of the additions:
 *   stages    glint_scatter, glint_layernorm, glint_gelu, glint_merge_rows,
 *             glint_conv2d_gate, glint_attention_prepare_axial
 *   graph     glint_graph_run_features (SYNC)
 *   buffers   glint_buffer_alloc_f32 (optional, looked up on its own; at the
 *             end of this section)
 */

#define GLINT_ABI_FEATURE_LEVEL_2 2u
#define GLINT_ABI_FEATURE_LEVEL_3 3u

/* Level 1 stage operations a level 3 backend adds (glint_features.ops). */
#define GLINT_OP_SCATTER         (1ull << 8)  /* glint_scatter */
#define GLINT_OP_LAYERNORM       (1ull << 9)  /* glint_layernorm */
#define GLINT_OP_GELU            (1ull << 10) /* glint_gelu */
#define GLINT_OP_MERGE_ROWS      (1ull << 11) /* glint_merge_rows */
#define GLINT_OP_CONV2D_GATE     (1ull << 12) /* glint_conv2d_gate */
#define GLINT_OP_ATTENTION_AXIAL (1ull << 13) /* glint_attention_prepare_axial */

/* glint_features.flags */
#define GLINT_FEATURE_GRAPH_FEATURES (1ull << 3) /* level 3: glint_graph_run_features */

/* dst[rows[r]] = src[r] for r < n.  src [n, cols], dst [T, cols]; `rows` are
 * distinct and < T. The other rows of dst are untouched.
 * (Vision features into the embedding rows of their placeholder tokens.) */
int glint_scatter(glint_device* dev, const glint_buffer* src, const int32_t* rows, uint64_t n,
                  glint_buffer* dst);

/* Layer normalisation over each row:
 *   mean = mean(x[r]);  var = mean((x[r] - mean)^2)
 *   out[r] = weight * (x[r] - mean) / sqrt(var + eps) + bias
 * weight, bias [1, cols]. out may alias x. */
int glint_layernorm(glint_device* dev, const glint_buffer* x, const glint_tensor* weight,
                    const glint_tensor* bias, float eps, glint_buffer* out);

/* out[r][c] = gelu(x[r][c]),  gelu(v) = v * 0.5 * (1 + erf(v / sqrt(2)))
 * (the exact form, not the tanh approximation). out may alias x. */
int glint_gelu(glint_device* dev, const glint_buffer* x, glint_buffer* out);

/* Every `n` consecutive rows as one: out [x.rows / n, x.cols * n], row r of
 * out being rows r*n .. r*n + n-1 of x back to back. x.rows is a multiple of
 * n. out must not alias x. */
int glint_merge_rows(glint_device* dev, const glint_buffer* x, uint32_t n, glint_buffer* out);

/* One frame's patch grid, rows in merge-block order (above). */
typedef struct glint_grid {
    uint32_t height; /* patches down */
    uint32_t width;  /* patches across */
    uint32_t merge;  /* m: side of a merge block; divides height and width */
    uint32_t reserved;
} glint_grid;

/* Gated depthwise 2-D convolution over one frame. bcx [T, 3C], T = height *
 * width, holds B, C, X (C columns each, in that order, as glint_conv_gate);
 * kernel [C, K * K], row-major over (i, j), K odd (3).
 *   g[y][x][c]   = B[y][x][c] * X[y][x][c]
 *   out[y][x][c] = C[y][x][c] * sum_{i<K, j<K} kernel[c][i * K + j] * g[y + i - K/2][x + j - K/2][c]
 * with g = 0 outside the grid (zero padding; a correlation, as deep-learning
 * frameworks define a convolution). [y][x] stands for that patch's row.
 * out [T, C]; out must not alias bcx. */
int glint_conv2d_gate(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel,
                      const glint_grid* grid, glint_buffer* out);

/* Attention, step 1, with a rotary embedding per image axis. In place on
 * qkv, laid out as for glint_attention_prepare:
 * [Q: heads x head_dim][K: kv_heads x head_dim][V].
 *   every Q head vector and K head vector is RMS-normalised over head_dim
 *   with q_norm / k_norm ([1, head_dim]) and `eps` as glint_attention_prepare
 *   does (a NULL norm: that side is not normalised), then rotated in pairs
 *   (i, i + head_dim / 2), the first half of the pairs by the row's position
 *   down the grid, the second half by its position across:
 *     q = head_dim / 4
 *     angle[t][i] = pos_y[t] * rope_theta^(-2i / (2q))          i <  q
 *                 = pos_x[t] * rope_theta^(-2(i - q) / (2q))    q <= i < 2q
 *     v'[i]                = v[i] * cos - v[i + head_dim/2] * sin
 *     v'[i + head_dim/2]   = v[i + head_dim/2] * cos + v[i] * sin
 *   V is left as it is.
 * head_dim is a multiple of 4. pos_y, pos_x [T]: each row's patch position
 * (for a frame in merge-block order, the (y, x) of the formula above). */
int glint_attention_prepare_axial(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* shape,
                                  const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                                  double rope_theta, const int32_t* pos_y, const int32_t* pos_x);

/* SYNC. glint_graph_run with some embedding rows replaced before the first
 * block:
 *   h = embed(ids); glint_scatter(features, rows, n_rows, h); every block in
 *   order; the read as glint_graph_run.
 * features [n_rows, d] (the vision features of the request, in placeholder
 * order), rows the placeholder tokens' positions in ids. For a vocabulary
 * graph (glint_graph_create). A backend without
 * GLINT_FEATURE_GRAPH_FEATURES is driven at the block level for requests
 * with media: embed, scatter, the blocks, gather, norm, head. */
int glint_graph_run_features(glint_device* dev, const glint_graph* graph, const glint_forward_request* req,
                             const glint_buffer* features, const int32_t* rows, uint64_t n_rows, float* out);

/* ------------------------------------------------------------------------ */
/* Float32 buffers (level 3, optional: GLINT_FEATURE_BUFFER_F32)            */
/* ------------------------------------------------------------------------ */
/* A buffer held in float32 whatever the device's working precision
 * (glint_caps.float_bits). It exists because a vision tower does not survive
 * float16 buffers: measured on d1's tower (docs/multimodal.md, section 9),
 * rounding any one group of its buffers to float16 puts the features 1e-3 to
 * 9e-3 from the float model, where float32 buffers are at 7e-6. Constants
 * (glint_tensor) stay as the backend holds them: bfloat16 weights are exact
 * in float16.
 *
 * `glint_buffer_alloc_f32` is looked up on its own: a level 3 library
 * without it runs the vision path in its working precision, as before. A
 * backend whose working precision already is float32 exports it as
 * glint_buffer_alloc. A backend that exports it sets
 * GLINT_FEATURE_BUFFER_F32 and takes float32 buffers in exactly these
 * operations, computing in float32 from input to output:
 *
 *   glint_buffer_free, glint_buffer_read, glint_buffer_write
 *   glint_linear, glint_linear_bias, glint_rmsnorm (and its residual),
 *   glint_add, glint_swiglu
 *   glint_attention with GLINT_MASK_SET and gate == NULL
 *   glint_layernorm, glint_gelu, glint_merge_rows, glint_conv2d_gate,
 *   glint_attention_prepare_axial
 *   glint_scatter: src float32 into a dst of either kind (the features into
 *     the language model's embedding rows, converted to its precision)
 *   glint_graph_run_features: `features` of either kind
 *
 * Every buffer of one call is of one kind, glint_scatter's dst excepted. A
 * mixed call, or a float32 buffer given to any other function, fails with -1
 * and an error text; it is never read as the other kind. */
#define GLINT_FEATURE_BUFFER_F32 (1ull << 4) /* level 3: glint_buffer_alloc_f32 and the operations listed above */

/* glint_buffer_alloc, the buffer held in float32. Contents undefined. */
int glint_buffer_alloc_f32(glint_device* dev, uint64_t rows, uint64_t cols, glint_buffer** out);

/* ------------------------------------------------------------------------ */
/* A pointer graph with a layer norm in front of its head                    */
/* (level 3, optional: GLINT_FEATURE_GRAPH_POINTER_LAYERNORM)                */
/* ------------------------------------------------------------------------ */
/* The strands family's pointer head normalises the rows it reads once more,
 * by a LayerNorm with weight and bias, before its two linears. At the stages
 * and blocks levels that is glint_layernorm between glint_rmsnorm and
 * glint_pointer_head (GLINT_OP_LAYERNORM and GLINT_OP_POINTER_HEAD). At the
 * graph level the graph has to hold it: */
#define GLINT_FEATURE_GRAPH_POINTER_LAYERNORM (1ull << 6) /* glint_graph_create_pointer_layernorm */

/* As glint_graph_create_pointer, for a graph whose glint_graph_run_pointer reads
 *   x = rmsnorm(h[rows], final_norm);  x = glint_layernorm(x, ln_weight, ln_bias, ln_eps)
 *   out = glint_pointer_head(x, head, counts, n_questions)
 * ln_weight, ln_bias [1, d]; they must outlive the graph. Looked up on its
 * own, as glint_buffer_alloc_f32: a library without it is driven at the block
 * level for such a model. The graph is run and freed as any pointer graph. */
int glint_graph_create_pointer_layernorm(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks,
                                         const glint_tensor* embed, const glint_tensor* final_norm, float eps,
                                         const glint_tensor* ln_weight, const glint_tensor* ln_bias, float ln_eps,
                                         const glint_pointer* head, glint_graph** out);

/* ------------------------------------------------------------------------ */
/* A whole forward that also returns hidden states from between the blocks   */
/* (level 3, optional: GLINT_FEATURE_GRAPH_TAPS)                             */
/* ------------------------------------------------------------------------ */
/* The h2o family's calibration head reads the residual stream at four depths
 * beside the logits. At the stages and blocks levels that is a glint_gather
 * between two layers; at the graph level the graph has to hand it out. */
#define GLINT_FEATURE_GRAPH_TAPS (1ull << 7) /* glint_graph_run_taps */

typedef struct glint_taps {
    const uint32_t* after; /* [n_after], ascending: tap i is h once the first after[i] blocks of the graph
                              have run (0: the embedded input; at most the number of blocks) */
    uint64_t n_after;
    const int32_t* rows;   /* [n_rows] the rows of h read at every tap */
    uint64_t n_rows;
    float* out;            /* [n_after, n_rows, d] float32 */
} glint_taps;

/* SYNC. glint_graph_run on one chain (req->state_len >= n_tokens), which also
 * writes rows of the hidden state as they are between the blocks: before the
 * final norm, in the backend's working precision widened to float32. `taps`
 * may be NULL or empty: then it is glint_graph_run. For a vocabulary graph
 * (glint_graph_create). Looked up on its own, as glint_buffer_alloc_f32: a
 * library without it is driven at the block level for such a model. */
int glint_graph_run_taps(glint_device* dev, const glint_graph* graph, const glint_forward_request* req,
                         const glint_taps* taps, float* out);

/* ======================================================================== */
/* Pre-norm causal convolution trunks (optional; append-only)                */
/* ======================================================================== */
/* What a trunk of causal short convolutions and ungated causal attention
 * (LFM2: the `lfm2` family) adds to feature level 2. Three independent
 * pieces, each reported on its own; a backend with none of them still runs
 * such a model at the stage level, one single chain per question.
 *
 * Nothing above changes meaning. In particular glint_conv_gate and
 * GLINT_BLOCK_CONV keep running straight down the rows whatever the run
 * context says: the d1 family packs questions one after another and was
 * trained with the convolution running across them. */

/* glint_conv_gate over a branched sequence. With pred(t) as defined under
 * "Branched sequences" and h[t] = B[t] * X[t]:
 *   out[t][c] = C[t][c] * sum_{n<K} kernel[c][K-1-n] * h[pred^n(t)][c]
 * a missing predecessor contributing 0. So the first rows of every branch
 * read the state's last rows, never another branch's. ctx NULL, or
 * state_len >= T: a single chain, which is glint_conv_gate exactly.
 * `out` must not alias `bcx`. Looked up on its own; reported by
 * GLINT_OP_CONV_BRANCH. */
#define GLINT_OP_CONV_BRANCH (1ull << 14) /* glint_features.ops: glint_conv_gate_branch */
int glint_conv_gate_branch(glint_device* dev, const glint_buffer* bcx, const glint_tensor* kernel,
                           const glint_run_context* ctx, glint_buffer* out);

/* The convolution block over a branched sequence: `desc` is a
 * glint_conv_block, F is the same with glint_conv_gate_branch under the run
 * context in place of glint_conv_gate. norm_out may be NULL
 * (GLINT_FEATURE_PRENORM). Reported by its bit in glint_features.block_kinds. */
#define GLINT_BLOCK_CONV_BRANCH 6u

/* glint_features.flags: GLINT_BLOCK_GATED_ATTENTION accepts w_gate == NULL,
 * an attention block without an output gate:
 *   F(n) = gemm(quantize(A, q_out), w_o)
 * and everything else as documented for the kind. */
#define GLINT_FEATURE_UNGATED (1ull << 8)

/* A graph made by glint_graph_create may hold these blocks and
 * GLINT_BLOCK_GATED_ATTENTION with GLINT_MASK_BRANCH: glint_graph_run gives
 * every block the run context {pos0 = 0, state_len, group} of its request. */

/* ======================================================================== */
/* Attention without Q/K norms, gate or a derived frequency (append-only,    */
/* optional: no feature level)                                               */
/* ======================================================================== */
/* What a Llama-shaped trunk whose rotary frequencies are not theta^(-2i/D)
 * needs (the nemotron family: Ministral-3 with YaRN and a query scale, read
 * two-way). One stage operation and one block kind; the rest is reused:
 * glint_attention with GLINT_MASK_SET, state_len == T and gate == NULL (every
 * row sees every row), GLINT_BLOCK_FFN with norm_out == NULL, glint_graph_run
 * and glint_head. A backend reports each of the two on its own. */

/* A rotary embedding given as its frequencies, and a query scale that grows
 * with the position. The host computes the table in the precision the
 * reference model does; a backend uses it as it is. */
typedef struct glint_rope_table {
    const float* inv_freq; /* host [pairs]; read during the call it is passed to (a block keeps a copy) */
    uint32_t pairs;        /* head_dim / 2: every pair rotates */
    uint32_t scale_span;   /* S; 0 = queries are not scaled */
    double scale_beta;     /* B */
} glint_rope_table;

#define GLINT_OP_ATTENTION_TABLE (1ull << 15) /* glint_features.ops: glint_attention_prepare_table */

/* Attention, step 1, for a trunk without Q/K norms. In place on qkv, laid
 * out as for glint_attention_prepare. With p = positions[t] (t when
 * positions is NULL), i < head_dim / 2 and every Q and K head vector v:
 *     angle              = (float)p * inv_freq[i]                    (float32)
 *     v'[i]              = v[i] * cos(angle) - v[i + head_dim/2] * sin(angle)
 *     v'[i + head_dim/2] = v[i + head_dim/2] * cos(angle) + v[i] * sin(angle)
 * and then every Q head vector, when scale_span > 0,
 *     q' = q' * (1 + scale_beta * ln(1 + floor(p / scale_span)))
 * V is left as it is. Nothing is normalised. The angle is formed and reduced
 * in float32 or wider (p reaches 131,071 in the nemotron family and a
 * half-precision angle holds none of it). Positions are >= 0. Looked up on
 * its own: a library without the symbol lacks the operation. */
int glint_attention_prepare_table(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* shape,
                                  const glint_rope_table* rope, const int32_t* positions);

/* Ungated attention block (glint_features.block_kinds bit 7).
 * F(n) = gemm(quantize(A, q_out), w_o), where
 *   qkv = gemm(quantize(n, q_in), w_qkv), through
 *         glint_attention_prepare_table with positions pos0 + t
 *   A   = glint_attention(qkv, NULL, mask) over every query row
 * mask_kind is GLINT_MASK_SET, full attention over one chain: the run context
 * has state_len == T and one group id for every row, and any other context is
 * an error (the rule of a gated-attention block that takes GLINT_MASK_SET).
 * Any other mask_kind fails at glint_block_create; the field is there for a
 * causal trunk to use later. */
typedef struct glint_plain_attention_block {
    const glint_tensor* norm_in;
    const glint_quant*  q_in;
    const glint_weight* w_qkv;    /* [(heads + 2 kv_heads) * head_dim, d]: Q, K, V stacked */
    const glint_quant*  q_out;
    const glint_weight* w_o;      /* [d, heads * head_dim] */
    const glint_tensor* norm_out; /* NULL for a pre-norm block */
    float eps;
    glint_attn_shape shape;
    glint_rope_table rope;        /* inv_freq is copied by glint_block_create */
    uint32_t mask_kind;
    uint32_t reserved;
} glint_plain_attention_block;

#define GLINT_BLOCK_PLAIN_ATTENTION 7u

/* ======================================================================== */
/* The encoder section (append-only; GLINT_ABI_VERSION stays 1)              */
/* ======================================================================== */
/* Everything above this line is unchanged. This section adds what a
 * bidirectional text encoder needs (the laya family: a ModernBERT trunk of
 * pre-norm layers, two of every three seeing only the rows near them, and two
 * standard transformer layers with biases and ReLU as the decision head).
 *
 * How a backend says it has it: it exports `glint_activate`. A library that
 * does not is used exactly as before and never sees a function, enum value or
 * NULL norm of this section. A library that does must export every symbol of
 * it (one it does not implement fails with -1) and lists what works in
 * glint_features. An operation of this section takes buffers of the working
 * precision, and float32 ones only where it says so.
 *
 * Summary of the additions:
 *   stages    glint_activate; NULL norms in glint_attention_prepare_rope
 *   mask      GLINT_MASK_NEAR (glint_attention)
 *   blocks    GLINT_BLOCK_ENCODER_ATTENTION, GLINT_BLOCK_ENCODER_FFN
 *   graph     glint_graph_create_scorer, glint_graph_run_scorer (SYNC)
 * What such a model reuses unchanged: glint_layernorm (a zero bias where the
 * model has none), glint_linear_bias, glint_add, glint_embed (also for a
 * table of question-type vectors), glint_head (the scorer's last row, as a
 * table of one entry).
 *
 * A feed-forward width that is not a multiple of 128 needs nothing here: the
 * file's writer adds output rows of zero codes to the matrix in front until
 * it is one (0 passes through every activation below as 0).
 *
 * Several sequences in one call. An encoder has no shared prefix: every row
 * of a sequence sees rows after it, so a state's hidden values depend on the
 * question beside it and cannot be computed once for several questions. Each
 * question is a sequence of its own. Independent sequences may still share
 * one call: rows with one group[] value, always a contiguous run, are one
 * sequence, which sees nothing outside itself and whose positions start at 0.
 * This is the branched sequence of level 2 with an empty state (state_len ==
 * 0). One sequence alone is state_len == T, group not read. The operations of
 * this section take these two forms only and fail with -1 on another
 * state_len.
 */

#define GLINT_ABI_FEATURE_LEVEL_ENCODER 4u

/* glint_features.ops */
#define GLINT_OP_ACTIVATE     (1ull << 16) /* glint_activate */
#define GLINT_OP_MASK_NEAR    (1ull << 17) /* GLINT_MASK_NEAR in glint_attention */
#define GLINT_OP_ROPE_NO_NORM (1ull << 18) /* glint_attention_prepare_rope with q_norm and k_norm both NULL */

/* glint_features.flags */
#define GLINT_FEATURE_GRAPH_SCORER (1ull << 9) /* level 3: glint_graph_create_scorer / glint_graph_run_scorer */

/* With GLINT_OP_ROPE_NO_NORM, q_norm and k_norm of
 * glint_attention_prepare_rope may both be NULL: Q and K are rotated without
 * being normalised, and eps is not read. */

/* glint_mask.kind: query i sees key j iff group[i] == group[j] and
 * |i - j| <= window (inclusive both ways; window >= T: the whole sequence).
 * group NULL: all rows are one sequence. state_len is not read. What a row
 * sees is one contiguous range of rows, so a backend need not touch, or
 * compute a score for, any key outside it. */
#define GLINT_MASK_NEAR 4u

/* Activations of glint_activate and the encoder feed-forward block, with the
 * exact gelu(v) = v * 0.5 * (1 + erf(v / sqrt(2))). */
#define GLINT_ACT_NONE  0u /* out[r][c] = v[r][c]                                              */
#define GLINT_ACT_RELU  1u /* out[r][c] = max(v[r][c], 0)                                      */
#define GLINT_ACT_GELU  2u /* out[r][c] = gelu(v[r][c])                                        */
#define GLINT_ACT_GEGLU 3u /* v [T, 2n], out [T, n]: out[r][c] = gelu(v[r][c]) * v[r][n + c]   */

/* v = x + bias (every row; bias [1, x.cols], or NULL for none), then the
 * activation. out may alias x except for GEGLU. (The bias of an integer GEMM
 * is added here: glint_gemm has none.) */
int glint_activate(glint_device* dev, const glint_buffer* x, uint32_t activation, const glint_tensor* bias, glint_buffer* out);

/* Pre-norm encoder attention:
 *   h <- h + activate(gemm(quantize(A, q_out), w_o), NONE, b_o), where
 *   n   = layernorm(h, norm, norm_bias, eps)       (norm NULL: n = h)
 *   qkv = activate(gemm(quantize(n, q_in), w_qkv), NONE, b_qkv), then, unless
 *         rope_dim == 0, glint_attention_prepare_rope without norms at each
 *         row's position in its sequence
 *   A   = glint_attention(qkv, NULL, NEAR(window)) over every query row.
 * Any bias may be NULL (zero). The run context is one of the two forms above. */
typedef struct glint_encoder_attention_block {
    const glint_tensor* norm;      /* [1, d] or NULL */
    const glint_tensor* norm_bias; /* [1, d] or NULL */
    const glint_quant*  q_in;
    const glint_weight* w_qkv;     /* [(heads + 2 kv_heads) * head_dim, d]: Q, K, V stacked */
    const glint_tensor* b_qkv;     /* [1, w_qkv.rows] or NULL */
    const glint_quant*  q_out;
    const glint_weight* w_o;       /* [d, heads * head_dim] */
    const glint_tensor* b_o;       /* [1, d] or NULL */
    glint_attn_shape shape;
    double rope_theta;
    uint32_t rope_dim;             /* 0: no rotary embedding */
    uint32_t window;               /* GLINT_MASK_NEAR's; 0xffffffff: the whole sequence */
    float eps;
    uint32_t reserved;
} glint_encoder_attention_block;

/* Pre-norm encoder feed-forward:
 *   h <- h + activate(gemm(quantize(m, q_mid), w_out), NONE, b_out), where
 *   m = activate(gemm(quantize(n, q_in), w_in), activation, b_in)
 * and n as above. w_in has 2 * w_out.cols rows for GEGLU, else w_out.cols. */
typedef struct glint_encoder_ffn_block {
    const glint_tensor* norm;      /* [1, d] or NULL */
    const glint_tensor* norm_bias; /* [1, d] or NULL */
    const glint_quant*  q_in;
    const glint_weight* w_in;
    const glint_tensor* b_in;      /* [1, w_in.rows] or NULL */
    const glint_quant*  q_mid;
    const glint_weight* w_out;
    const glint_tensor* b_out;     /* [1, d] or NULL */
    float eps;
    uint32_t activation;           /* GLINT_ACT_* */
} glint_encoder_ffn_block;

#define GLINT_BLOCK_ENCODER_ATTENTION 8u
#define GLINT_BLOCK_ENCODER_FFN       9u

/* What a scorer graph has around its blocks. Every LayerNorm uses `eps`; a
 * NULL bias of one is zero. The tensors must outlive the graph. */
typedef struct glint_scorer {
    const glint_tensor* embed;        /* [vocab, d] */
    const glint_tensor* embed_norm;   /* [1, d] */
    const glint_tensor* embed_bias;
    uint64_t trunk_blocks;            /* the final norm and the type vectors follow this many blocks */
    const glint_tensor* final_norm;   /* [1, d] */
    const glint_tensor* final_bias;
    const glint_tensor* types;        /* [n types, d] */
    const glint_tensor* score_norm;   /* [1, d] */
    const glint_tensor* score_bias;
    const glint_tensor* w1;           /* [p, d] */
    const glint_tensor* b1;           /* [1, p] */
    const glint_tensor* w2;           /* [1, p] */
    float b2;
    float eps;
} glint_scorer;

/* `head` is copied. */
int glint_graph_create_scorer(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_scorer* head,
                              glint_graph** out);

typedef struct glint_scorer_request {
    const int32_t* ids;       /* [n_tokens] */
    const int32_t* types;     /* [n_tokens]: each row's entry of the type table (its question's) */
    uint64_t n_tokens;
    uint64_t state_len;       /* 0 with groups, or n_tokens for one sequence */
    const int32_t* group;     /* [n_tokens]; may be NULL when state_len == n_tokens */
    const int32_t* rows;      /* [n_rows]: the options' rows, in order */
    uint64_t n_rows;
} glint_scorer_request;

/* SYNC. One call:
 *   h = layernorm(embed(ids), embed_norm); the trunk blocks;
 *   h = layernorm(h, final_norm) + types[type of each row]; the other blocks;
 *   x = layernorm(h[rows], score_norm);
 *   out[r] = dot(gelu(x[r] @ w1^T + b1), w2) + b2
 * out is host float32 [n_rows]: one logit per option. The last line is
 * computed in float32 or handed over in it: a temperature well below 1
 * multiplies its rounding. */
int glint_graph_run_scorer(glint_device* dev, const glint_graph* graph, const glint_scorer_request* req, float* out);

/* ======================================================================== */
/* Audio encoders (append-only, optional: no feature level)                  */
/* ======================================================================== */
/* What a speech encoder adds to the vision path (the omni checkpoints of the
 * d1 family: a log-mel picture through strided 2-D convolutions, then causal
 * gated convolutions and attention over a window). All float, nothing
 * quantized, and run in float32 buffers for the reason a vision tower is.
 *
 * Two operations and one flag. The two symbols are looked up together: a
 * library that exports glint_conv2d_depthwise exports glint_silu too, and
 * one without them is used as before (requests with audio are refused on it
 * with the name of what is missing). Each is reported by its own bit.
 *
 * What such an encoder reuses unchanged: glint_linear_bias (also for a
 * convolution over one input channel, whose taps the host lays out as rows),
 * glint_merge_rows, glint_rmsnorm, glint_linear, glint_swiglu, glint_add,
 * glint_layernorm, glint_gelu, glint_scatter. */

#define GLINT_OP_CONV2D_DEPTHWISE (1ull << 19) /* glint_features.ops: glint_conv2d_depthwise */
#define GLINT_OP_SILU             (1ull << 20) /* glint_features.ops: glint_silu */

/* A plain (ungated) depthwise K x K convolution with a stride and a bias.
 * x [height * width, C], rows in RASTER order: grid position (y, x) is row
 * y * width + x (not the merge-block order of glint_conv2d_gate).
 * kernel [C, K * K] with K odd, row-major [down][across]; bias [1, C].
 * With s = stride, h = K / 2 and out's grid ceil(height / s) x ceil(width / s):
 *   out[y][x][c] = bias[c] + sum_{i,j<K} kernel[c][i * K + j] * x[y * s + i - h][x * s + j - h][c]
 * positions outside the grid contribute 0. out must not alias x. Buffers of
 * either kind (GLINT_FEATURE_BUFFER_F32), both of one. */
int glint_conv2d_depthwise(glint_device* dev, const glint_buffer* x, const glint_tensor* kernel, const glint_tensor* bias,
                           uint32_t height, uint32_t width, uint32_t stride, glint_buffer* out);

/* out[r][c] = silu(x[r][c]),  silu(v) = v * sigmoid(v). out may alias x.
 * Buffers of either kind, both of one. */
int glint_silu(glint_device* dev, const glint_buffer* x, glint_buffer* out);

/* glint_features.flags: three operations above also take float32 buffers
 * (glint_buffer_alloc_f32), computing in float32 from input to output:
 *   glint_conv_gate
 *   glint_attention_prepare
 *   glint_attention with GLINT_MASK_WINDOW and gate == NULL
 * The rule for mixed calls is that of GLINT_FEATURE_BUFFER_F32. A backend
 * whose working precision is float32 sets it as well. */
#define GLINT_FEATURE_CAUSAL_F32 (1ull << 10)

/* ======================================================================== */
/* Vision-language trunks with multi-axis positions (append-only, optional:  */
/* no feature level)                                                         */
/* ======================================================================== */
/* What the Qwen3.5 models need for requests with pictures and video beyond
 * the vision path of level 3: the activation of their vision tower's
 * feed-forward, and the language model's rotary embedding when a row's
 * position differs from axis to axis (interleaved MRoPE). The two symbols are
 * looked up together: a library that exports glint_gelu_tanh exports
 * glint_attention_prepare_axes too, and one without them is used as before
 * (text requests; pictures are refused on it with the name of what is
 * missing). Each is reported by its own bit.
 *
 * The rest of such a request is reused unchanged: the tower runs on
 * glint_linear_bias, glint_add, glint_layernorm, glint_attention_prepare_axial
 * without norms, glint_attention with GLINT_MASK_SET, glint_merge_rows and
 * glint_gelu; the features enter with glint_scatter; the trunk's other layers
 * run as for text, at any level, because positions enter at the attention
 * layers only. */

#define GLINT_OP_GELU_TANH      (1ull << 21) /* glint_features.ops: glint_gelu_tanh */
#define GLINT_OP_ATTENTION_AXES (1ull << 22) /* glint_features.ops: glint_attention_prepare_axes */

/* The tanh form of the GELU, element by element:
 *   out[r][c] = v * 0.5 * (1 + tanh(sqrt(2 / pi) * (v + 0.044715 * v^3))),  v = x[r][c]
 * out may alias x. Buffers of either kind (GLINT_FEATURE_BUFFER_F32), both of one. */
int glint_gelu_tanh(glint_device* dev, const glint_buffer* x, glint_buffer* out);

/* glint_attention_prepare_rope with several positions a row, each pair of
 * elements turning by one of them:
 *     angle[t][i] = positions[axis_of[i] * T + t] * rope_theta^(-2i / rope_dim)     i < rope_dim / 2
 * and everything else as there: the norms (both given, or both NULL: not
 * normalised), the pairs (i, i + rope_dim / 2), V untouched. rope_dim is even,
 * above 0 and <= head_dim. axis_of [rope_dim / 2], each below `axes`;
 * positions [axes * T], one axis after another, not NULL. With every axis
 * alike it is glint_attention_prepare_rope. Buffers of the working precision. */
int glint_attention_prepare_axes(glint_device* dev, glint_buffer* qkv, const glint_attn_shape* shape,
                                 const glint_tensor* q_norm, const glint_tensor* k_norm, float eps,
                                 double rope_theta, uint32_t rope_dim, uint32_t axes, const uint32_t* axis_of,
                                 const int32_t* positions);

/* ======================================================================== */
/* Float codes (append-only, optional: no feature level)                     */
/* ======================================================================== */
/* GEMMs whose weights and activations are small floats instead of integers.
 * A float weight is
 *   W[o][k] = scale[o] * S[o][k / block] * v(code[o][k])
 * with two independent choices: the ELEMENT grid v, and the layout of the
 * BLOCK SCALES S (none, or one small number for every `block` neighbouring
 * inputs of a row). The usual names are pairs of the two:
 *   fp8    E4M3, no block scale          mxfp8  E4M3, E8M0 per 32
 *   mxfp4  E2M1, E8M0 per 32             nvfp4  E2M1, E4M3 per 16
 * scale[o] is a float32 per output row as for integer weights (equal in all
 * rows for a per-tensor scale; 1 for pure OCP MX).
 *
 * Activations are E4M3 codes with one float32 step per row, WITHOUT the
 * rotation and signs of the integer quantizer:
 *   step = max(max_k |x[k]|, 1e-12) / 448
 *   code[k] = the E4M3 value nearest to x[k] / step, ties to the even code,
 *             magnitudes limited to 448; zero is always the byte 0x00
 * and   glint_gemm: out[t][o] = step[t] * sum_k v(a[t][k]) * W[o][k]
 *
 * The sum is a float32 (or wider) sum in any order, so results are held to a
 * tolerance and not to the bit; glint_gemm_i32 refuses float codes.
 *
 * The activation's code type is passed where the integer functions take
 * `bits`: glint_quant_upload(dev, NULL, cols, 0, GLINT_CODES_E4M3, out) (no
 * signs, alpha unused) and glint_codes_alloc(dev, rows, cols,
 * GLINT_CODES_E4M3, out). glint_codes_read and glint_codes_write then carry
 * the E4M3 bytes. Every operation, block and graph that takes a quantizer
 * and a weight takes float ones, as long as both are float: an integer
 * weight with float codes, or the reverse, is an error.
 *
 * NVFP4 activations (GLINT_CODES_NVFP4) are the second code type: E2M1 codes
 * with an E4M3 scale for every 16 neighbouring inputs and a step per row,
 *   step = max(max_k |x[k]|, 1e-12) / 2688                       (448 * 6)
 *   S[b] = the E4M3 value nearest to max |x[k in b]| / step / 6, at least 2^-9
 *   code[k] = the E2M1 value nearest to x[k] / (step * S[b]), ties to the even
 *             code, magnitudes limited to 6; zero is always the nibble 0
 * and   glint_gemm: out[t][o] = step[t] * sum_k S[t][k / 16] v(a[t][k]) * W[o][k]
 * A row of them in glint_codes_read / glint_codes_write is
 * cols + ceil(cols / 16) bytes: one code a byte (low nibble), then the block
 * scales. With an nvfp4 weight this is NVIDIA's NVFP4 product, the one a
 * Blackwell tensor core has in hardware. Which weight formats a backend
 * multiplies with which activation is what glint_get_float_formats lists: an
 * entry is a pair, and a pair that is not listed is an error in glint_gemm.
 *
 * Reported by GLINT_FEATURE_FLOAT_CODES; the two symbols below are looked up
 * together, and a library without them is used as before. */

#define GLINT_FEATURE_FLOAT_CODES (1ull << 11) /* glint_features.flags */

#define GLINT_CODES_E4M3  0x108u /* in place of `bits` for activation codes */
#define GLINT_CODES_NVFP4 0x204u /* the same: E2M1 with an E4M3 scale per 16 */

/* Element grids. E4M3 and E5M2 are one byte per code (OCP 8-bit floats;
 * NaN and infinity codes are refused). E2M1 is a nibble (sign, 2 exponent
 * bits, 1 fraction bit: 0 .5 1 1.5 2 3 4 6), packed like 4-bit integers:
 * element 2i in the low nibble, rows padded to a whole byte. */
#define GLINT_ELEMENT_E4M3 1u
#define GLINT_ELEMENT_E5M2 2u
#define GLINT_ELEMENT_E2M1 3u

/* Block scale types: one byte per block. E8M0 is 2^(byte - 127), 0xFF
 * refused; E4M3 as above, not negative. */
#define GLINT_SCALE_NONE 0u
#define GLINT_SCALE_E8M0 1u
#define GLINT_SCALE_E4M3 2u

typedef struct glint_float_format {
    uint32_t element;    /* GLINT_ELEMENT_* */
    uint32_t scale_type; /* GLINT_SCALE_* */
    uint32_t block;      /* inputs per block scale; 0 with GLINT_SCALE_NONE */
    uint32_t reserved;   /* 0 */
} glint_float_format;

/* `block_scales` is [rows, ceil(cols / block)] bytes, or NULL with
 * GLINT_SCALE_NONE. A backend may hold the weight in a wider type its
 * hardware multiplies (glint_float8.h), but only one that holds every value
 * exactly; it refuses a weight for which it has none. */
int glint_weight_upload_float(glint_device* dev, const glint_float_format* format, const void* codes,
                              const void* block_scales, uint64_t rows, uint64_t cols, const float* scale,
                              glint_weight** out);

typedef struct glint_float_support {
    glint_float_format format;
    uint32_t activation;   /* the code type it multiplies with: GLINT_CODES_* */
    uint32_t weight_bits;  /* device memory per weight, as held */
    uint32_t native;       /* 1: a matrix instruction takes these codes (or, E4M3 x E4M3, their exact E4M3 form); 0: a wider float */
    float relative_rate;   /* as glint_precision.relative_rate, on the same scale; 0 if not measured */
} glint_float_support;

/* The weight formats this backend loads, up to `cap` of them into `list`
 * (may be NULL with cap 0); *n is the full count. */
int glint_get_float_formats(glint_device* dev, glint_float_support* list, uint32_t cap, uint32_t* n);

#ifdef __cplusplus
}
#endif

#endif /* GLINT_BACKEND_H */
