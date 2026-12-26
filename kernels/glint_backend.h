/* glint_backend.h: the one C ABI between the Glint host (Rust, `gds`) and a
 * device backend.
 *
 * A backend is a shared library, `libglint_<name>.so` (cpu, sycl, hip, cuda,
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
    uint32_t reserved;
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

#ifdef __cplusplus
}
#endif

#endif /* GLINT_BACKEND_H */
