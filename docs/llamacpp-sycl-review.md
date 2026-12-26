# d1-2B on Intel Arc Pro B50 (llama.cpp SYCL) — source review findings

Read-only review. Nothing was started, stopped or loaded. Sources:

- Checkout: `/tmp/claude-1000/s/768659983884/scratchpad/sycl-review/llama.cpp` at the exact commit `6a72ead8115d` (tag `b13559`). All `file:line` below are in this checkout unless a container path is given.
- Running container `b50-d1-2b`: `--version`, `--list-devices`, `strings` on `/app/libggml-sycl.so`, `ldd`, `dpkg -l`, oneAPI headers, `docker logs` (1.0M lines since the last start, copied to `sycl-review/d1.log`), one `GET /slots`.
- GGUF metadata read with the checkout's `gguf-py` (`sycl-review/ggufdump.py`).

Anything marked **UNVERIFIED** is inference, not something read or measured.

---

## 0. The five things that change what to try

1. **A d1 request cannot be chunked, cached, or batched with another request.** The model runs a non-causal graph with no memory object. `-b/-ub` smaller than a prompt is an error, not a chunking knob; there is no setting that lets a short request interleave inside a long one.
2. **The server serves the lowest-numbered busy slot first, always.** With 8 slots and sustained load, slots 0-1 get everything and slots 2-7 starve: measured from the live log, median launch-to-release is ~100 ms on slots 0/1 and **3.9-4.8 s on slots 2-7** (max 122 s). This is why "only slots 0 and 1 show up". `-np 1` turns this into FIFO.
3. **For any prompt over 80 tokens, every Q8_0 weight matrix is dequantized to F16 on every request and multiplied with a float (F16) oneDNN GEMM.** No integer matmul. An int8 DPAS kernel exists in this build but is gated to 2..80 columns by an env var (`GGML_SYCL_XMX_MAX_COLS`, default 80) that can be raised without a rebuild.
4. **About 22 ms of every request is fixed cost** (log fit: 350 tok 74 ms, 500 tok 98 ms, 660 tok 120 ms, 1000 tok 162 ms → ~0.148 ms/token + ~22 ms; a 50-token health check takes 27 ms). The R9700 figure (52 req/s = 19 ms/request) is below this fixed cost alone, so GEMM speed is not the whole gap.
5. **4-bit weights do not make the matrix engine faster unless activations are also 4-bit.** DPAS packs operands by the wider of the two operand widths (oneAPI header, see §6). W4A8 runs at the int8 rate.

---

## 1. Model (GGUF metadata, `d1-2B-Q8_0.gguf`)

File: `/storage/hf_cache/hub/models--LiquidAI--d1-2B-GGUF/snapshots/929bede74eacc1f46df9785207e979717818c639/d1-2B-Q8_0.gguf` (also present there: `d1-2B-Q4_0.gguf`, `d1-2B-Q4_K_M.gguf`, `mmproj-d1-2B-Q8_0.gguf`; no F16/BF16 file locally).

| Key | Value |
|---|---|
| `general.architecture` | `lfm3` (base model LFM3-VL-2B), `lfm3.decision.type = lfm3-d1` |
| layers | 24 |
| hidden | 2048, FFN 7680 (SwiGLU: gate/up/down) |
| layer mix | 13 short-conv layers (`head_count_kv == 0`: layers 0,1,3,5,...,23) and 11 attention layers (2,4,...,22) |
| attention | 16 heads x 128, grouped-query with 4 KV heads (K/V proj 2048→512), per-head sigmoid gate (`attn_gate` 2048→16), q/k RMS norm, RoPE |
| sliding window | layers 4, 8, 12, 16, 20 use a 256-token window (stay causal); the other 6 attention layers are full and **bidirectional** |
| `lfm3.attention.causal` | **False** |
| short conv | `l_cache = 7` (kernel F32 [7, 2048]) |
| context | 128000 |

Tensor types: 154 tensors **Q8_0** (1751 MiB), 133 tensors **F32** (1.5 MiB).

- Q8_0: `token_embd` (128000x2048, also used as the output head), every `ffn_gate/ffn_up/ffn_down`, `shortconv.in_proj` (2048→6144) and `out_proj`, `attn_q/k/v/output/gate`.
- F32: all norms, `shortconv.conv` kernels, `rope_freqs`.
- Nothing is F16.

Graph: `src/models/lfm3.cpp:100-217` (decision variant `graph<true>`), short conv `src/models/lfm-base.cpp:69-93`, FFN `lfm-base.cpp:95-105`.

## 2. Ops and SYCL coverage

Ops in the decision graph: GET_ROWS (Q8_0 embedding; output-row select), RMS_NORM, MUL_MAT, VIEW/RESHAPE/TRANSPOSE/CONT, MUL, ADD, PAD, SSM_CONV, ROPE, FLASH_ATTN_EXT, UNARY (sigmoid, silu).

All have cases in `do_ggml_backend_sycl_device_supports_op` (`ggml/src/ggml-sycl/ggml-sycl.cpp:7763-8256`): MUL_MAT 7857-7898, GET_ROWS incl. Q8_0 ~7906-7935, PAD 8205, SSM_CONV 8221 (F32 only — satisfied), FLASH_ATTN_EXT 8248-8250. I found no op that must fall back to CPU. **UNVERIFIED at runtime** — confirm on a test instance with `GGML_SCHED_DEBUG=2` (`ggml/src/ggml-backend.cpp:2548`), which prints the backend each node was assigned.

The attention mask is built **on the host** every request: two F16 tensors of `pad256(n) x n` (dense + sliding-window), filled by a scalar double loop and uploaded (`src/llama-graph.cpp:3460-3481`, `678-745`). At 8,000 tokens that is 2 x 131 MB; at 13,000 tokens 2 x 340 MB. This is part of why long requests grow faster than linearly (log: 1000 tok 162 ms, 2000 tok 322 ms, 4000 tok 748 ms, 6000 tok 1377 ms). Its share is **UNVERIFIED**.

### MUL_MAT dispatch for Q8_0 (`ggml_sycl_mul_mat`, `ggml-sycl.cpp:5416-5519`)

`N` = number of token columns in the call (= prompt tokens for in-layer matrices; = number of output rows for the last layer's FFN and the output head, because of the `get_rows` at `lfm3.cpp:186-189`).

| N | Path | Integer? | Evidence |
|---|---|---|---|
| 1 | dequantize-mul-mat-vec (ESIMD) | float | 5452-5481, 5503-5505 |
| 2..8 | MMVQ, activations quantized to q8_1, weights reordered | **int8** (dp4a / DPAS) | 5506-5513; `MMVQ_MAX_BATCH_SIZE 8` `common.hpp:269` |
| 2..80, weights reordered | XMX multi-column kernel: **int8 DPAS**, weights int8 x activations q8_1 int8 → int32, scaled per 32-block | **int8** | `esimd.hpp:595-605`, Q8_0 traits `esimd.hpp:980-1024`, `xmx_term` `esimd.hpp:1040-1051`; gate `mmvq.cpp:2127-2160`, `ggml-sycl.cpp:5383-5400`; limit `GGML_SYCL_XMX_MAX_COLS_DEFAULT 80` `common.hpp:280` |
| > 80 (every real request) | `ggml_sycl_op_mul_mat_sycl`: **whole weight matrix dequantized Q8_0→F16 into a pool buffer, activations F32→F16, then oneDNN `matmul` f16** (oneMKL gemm if oneDNN declines) | **float F16** | 3442-3446 (fused dequant-GEMM declines: Q8_0 is not `fg_plain_ok`, `fused-gemm.cpp:935-939`, and N must be ≤ 64, `fused-gemm.hpp:28,74-79`); 3450-3498; converter `convert.cpp:878-879`; oneDNN wrapper `gemm.hpp:38-90` |

Consequences:

- On the >80 path the dequantized F16 copy is **not cached**: 153 in-layer matrices (~1.49e9 weights) are rewritten as ~3 GB of F16 on every request, and a oneDNN primitive descriptor + primitive is constructed per MUL_MAT call (`gemm.hpp:63-89`).
- Reorder: weights are reordered lazily the first time a MUL_MAT with ≤ 8 columns touches them (`should_reorder_tensor`, `ggml-sycl.cpp:5276-5283`). The default server warm-up decodes 2 tokens (`common/common.cpp:1976-2010`), which reorders every weight at startup. With `--no-warmup` the in-layer weights would never be reordered and the 2..80-column int8 path would never engage. Reorder is supported for Q8_0 on all three algorithms (4518-4569; layout `[qs bytes][d halves]`, `reorder_qw_q8_0` 4769-4777).
- MMQ (the batched integer kernel in `mmq.cpp`) is compiled but disabled: `ggml_sycl_supports_mmq` returns false with "TODO: accuracy issues in MMQ" (4512-4516).

### Which quant type is fastest on this card?

For this workload (N > 80) **all quantized types take the same route**: dequantize to F16, F16 GEMM. Q4_0 and Q4_K only change the dequantize kernel (`convert.cpp:870-871`, 746). That matches the earlier measurement that Q4 was no faster. The types that skip the per-request dequantize are **F16** (weights used in place, `ggml-sycl.cpp:3450, 3476-3478`) and **BF16** (dedicated oneDNN bf16 path, 3408-3431).

For N ≤ 80 the XMX int8 kernel covers Q8_0 and Q2_K..Q6_K only (`common.hpp:285-297`); Q4_0 is not in that list.

## 3. Build options and runtime knobs

### What the stock image was built with

`.devops/intel.Dockerfile`: `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON`, icx/icpx 2026.2, oneDNN 2026.1, no `GGML_SYCL_DEVICE_ARCH` (JIT, not AOT).

Confirmed from strings in `/app/libggml-sycl.so` (only the taken `#if` branch leaves its string): `GGML_SYCL_DNNL: yes`, `GGML_SYCL_F16: yes`, `GGML_SYCL_GRAPH: yes`, `GGML_SYCL_SUPPORT_XMX: yes`, `GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes`, `GGML_SYCL_SUPPORT_VMM: yes`, `GGML_SYCL_FORCE_MMQ: no`, `GGML_SYCL_XMX_EMULATION: no`. No `spir64_gen` string → JIT. Linked: `libdnnl.so.3` (2026.1), `libmkl_sycl_blas.so.6`, `libsycl.so.9`, `libze_loader.so.1`. Runtime: compute-runtime 26.40.40196.8, IGC 2.42.6, libze1 1.32.0, host kernel 7.0.0-44.

The server log at default verbosity does not print the SYCL "Build with Macros / Running with Environment Variables" block (`ggml-sycl.cpp:524-670`), so the live values of the env knobs below are the defaults by absence: the container env sets only `UR_LOADER_USE_LEVEL_ZERO_V2=0`.

`--list-devices`: `SYCL0: Intel(R) Arc(TM) Pro B50 Graphics (16303 MiB, 3811 MiB free)` — about 12.3 GiB in use.

### Env knobs (the names in this commit differ from older docs)

There is **no** `GGML_SYCL_DISABLE_OPT` or `GGML_SYCL_DISABLE_GRAPH` at this commit. All are read once in `ggml_check_sycl`, `ggml-sycl.cpp:445-520`.

| Env | Default | Effect here |
|---|---|---|
| `GGML_SYCL_XMX_MAX_COLS` | 80 | Widest batch routed to the int8 DPAS kernel (468; used 5387, `mmvq.cpp:2143`). **The one relaunch-only switch between F16 GEMM and int8 DPAS for prompt-sized batches.** |
| `GGML_SYCL_ENABLE_OPT` | 1 | Weight reorder. 0 disables the int8 XMX path entirely. Leave on. |
| `GGML_SYCL_ENABLE_GRAPH` | **0** | SYCL command-graph record/replay. Records only after 8 consecutive calls with identical shapes (7533-7548; threshold 473). Every d1 request has a different token count, so it would never replay. No gain expected. |
| `GGML_SYCL_ENABLE_DNN` | 1 | 0 sends the F16 GEMM to oneMKL instead of oneDNN (3481-3498). A/B only. |
| `GGML_SYCL_FA_ONEDNN`, `GGML_SYCL_ENABLE_MKL_FA`, `GGML_SYCL_FA_DPAS` | 1, 1, 1 | Flash-attention kernel choice (`fattn.cpp:128-203`). A/B for long prompts only. `GGML_SYCL_MKL_FA_DIAG=1` logs which kernel each call took (`fattn.cpp:406`). |
| `GGML_SYCL_ENABLE_FLASH_ATTN` | 1 | 0 removes FLASH_ATTN_EXT support; attention falls to explicit matmul+softmax with an F32 n x n mask. Expect slower. |
| `GGML_SYCL_PRIORITIZE_DMMV` | 0 | Only affects single-column calls. Irrelevant. |
| `GGML_SYCL_DYNAMIC_PRECISION` | F16 (F16 build) | F32 would turn the F16 route off (`common.hpp:158-162`). Slower. |
| `GGML_SYCL_ENABLE_FUSION` | 1 | Fuses gate+up+GLU only for ≤ 16 columns (`common.hpp:283`). Irrelevant at prompt sizes. |
| `GGML_OP_OFFLOAD_MIN_BATCH` | 32 | Offload threshold (8747). Irrelevant with `-ngl 99`. |
| `GGML_SYCL_DEBUG=1` | 0 | Per-op trace incl. "converting src0 to fp16" lines (3468-3469) — proves which MUL_MAT path ran. Very verbose; test instance only. |
| `SYCL_CACHE_PERSISTENT`, AOT `GGML_SYCL_DEVICE_ARCH=bmg` | off | JIT cost is paid once per kernel per process start. No steady-state effect. |
| `ZES_ENABLE_SYSMAN` | — | Memory query only. No speed effect. |
| `UR_LOADER_USE_LEVEL_ZERO_V2=0` | set | Keep. (Reason is from this machine's notes — the v2 adapter segfaults — not re-tested here.) |

### Server flags

| Flag | Effect for d1 |
|---|---|
| `-b` / `-ub` | Must be ≥ the largest prompt; a larger prompt is rejected (`server-context.cpp:4396-4406`). The log has 15 such rejections since start (prompts of 19,906-27,129 tokens vs 16,384). Does not chunk, does not change speed; sets the worst-case compute buffer (most of the 12.3 GiB). |
| `-c`, `-kvu`, KV type, `--no-kv-offload` | No effect: the decision graph has no memory object at all (`lfm3.cpp:91-98`). |
| `-np` | Number of slots. See §4 — more slots = more starvation, no batching gain. |
| `--cache-ram`, `--cache-reuse`, `--slot-prompt-similarity` | No effect on compute (§5). `-sps 0` only skips an LCP scan. |
| `-fa` | Auto, resolved by a probe (`src/llama-context.cpp:760-772`). Leave. |
| `--threads`, `--threads-batch`, `--poll`, `--prio` | GPU graph is fully offloaded; CPU does tokenization (HTTP threads), graph build and the single-threaded mask fill. No expected gain. Log shows a 32-thread pool. |
| `--no-warmup` | Do **not** use: warm-up is what installs the weight reorder. |
| `--no-mmproj` | The vision projector `mmproj-d1-2B-Q8_0.gguf` is auto-loaded (log line `loaded multimodal model`). Dropping it frees VRAM if no client sends images; no speed effect. |

## 4. Scheduling

`POST /v1/systemone` (`tools/server/server-context.cpp:6956-7060`): the questions of a request become `SERVER_TASK_TYPE_DECISION` tasks. For lfm3-d1, up to **16 questions about the same state are packed into one prompt** and read in one forward pass (`split_sets`, `tools/server/server-decision.cpp:2111-2157`; `COMMON_DECISION_LFM3_D1_SET_SIZE 16`, `common/common.h:1038`; request field `set_size`). A task goes through the normal slot loop (`update_slots`) as a prompt-only job: no sampling, outputs read from the logits of that one batch (`send_decision`, 2779-2866).

Three hard properties:

- **One batch, never split.** `can_split()` returns false for a decision over a non-causal context (`server-context.cpp:555-560`).
- **Never batched with another slot.** `no_batching` is set for every lfm3-d1 task (`server-decision.cpp:1812-1813`: "the short convs of lfm3 d1 have no memory to separate the sequences of a batch"); `can_batch_with` then refuses (`server-context.cpp:604-608`, with a TODO to batch along the sequence dimension). So each `llama_decode` carries exactly one request.
- **No preemption.** A 12k-token request is one decode call; nothing else runs on the card until it returns. That is the 4.4 s short-behind-long result. No flag changes it.

Why 8 concurrent gives 13.0 vs 10.3 req/s: not batching — just that the server always has the next request ready (no client round-trip gap).

**Why only slots 0 and 1 appear / fairness.** Each loop iteration walks the slots in index order (`iterate`, 3704-3720) and the first busy slot claims the batch (4298-4310, 4923-4925); all others are skipped. A freed slot 0 is refilled by the next incoming request and wins again. From the live log (last 400k lines):

| slot | requests | median launch→release | p90 | max |
|---|---|---|---|---|
| 0 | 70,002 | 101 ms | 140 ms | 5.9 s |
| 1 | 38,270 | 103 ms | 461 ms | 9.3 s |
| 2 | 3,391 | 3,935 ms | 9,029 ms | 13.5 s |
| 3 | 3,319 | 3,994 ms | 9,041 ms | 13.2 s |
| 4 | 3,197 | 4,132 ms | 9,216 ms | 122.7 s |
| 5 | 3,173 | 4,352 ms | 9,440 ms | 13.2 s |
| 6 | 3,129 | 4,589 ms | 9,460 ms | 13.2 s |
| 7 | 3,080 | 4,818 ms | 9,498 ms | 13.1 s |

(`sycl-review/slotlat.py`.) All 8 slots were busy at the time of the `/slots` read, with slot 6 holding a task ~130 task-ids older than slot 0's.

With `-np 1` there is one slot; waiting requests sit in the server's task queue and are taken in arrival order.

## 5. Why an exact repeat is not faster

- The decision model has **no memory object**: `create_memory` returns `nullptr` when `causal_attn` is false ("the non-causal decision graph reads the whole prompt in one batch, nothing is kept", `src/models/lfm3.cpp:91-98`).
- In the server, the non-splittable branch has **no prefix-reuse code at all**; `n_past` stays 0 (`server-context.cpp:4375, 4396-4417`; reuse exists only in the `else` at 4442-4454).
- It could not be otherwise: 6 of the 11 attention layers are bidirectional and the short convs are centred, so every hidden state depends on later tokens. A cached prefix would be wrong.
- The prompt cache is additionally off by default for decision models (`server-context.cpp:1771-1776`, and the log line `decision model: prompt cache disabled by default`), and enabling it would store nothing reusable.

Only a result cache in the client (keyed on state + questions) makes repeats free.

## 6. Integer matmul: what exists, what the hardware allows, what a native kernel would take

**Does ggml-sycl ever run an integer matmul?** Yes, but not for this workload.

- Activations **are** quantized (to q8_1, int8 + per-32 scale) on the MMVQ / XMX routes: `quantize_row_q8_1_sycl` at `ggml-sycl.cpp:3955-3968`, reorder variant chosen at 5508-5512.
- **Q8_0**: int8 weights go to DPAS unchanged ("the int8 weights feed DPAS as they are", `esimd.hpp:980-981`); `xmx::dpas<8, RC, int>(B, A)` on `simd<int8_t>` operands, int32 result, then float x scale per 32-block (`esimd.hpp:1040-1051`). Used for 2..80 columns on reordered weights.
- **Q4_K**: same kernel; nibbles are unpacked to bytes in registers and fed to DPAS **as int8** (`esimd.hpp:844-850`, and the Q2_K note at 1087-1089 "the scaled weights go to DPAS as int8"). There is no 4-bit DPAS operand anywhere: the backend's DPAS wrapper only accepts half, bf16, int8, uint8 (`xmx-compat.hpp:106-109`).
- **Q4_0**: not in the XMX type list (`common.hpp:285-297`). Integer only via the ≤ 8-column dp4a mat-vec; otherwise float.
- **Above 80 columns, every type**: dequantize to F16 + float GEMM (§2). So the owner's suspicion is correct for all real d1 traffic, and for the earlier Q4 tests.
- OpenVINO int4 (tested earlier per the compose notes): not examined here. **UNVERIFIED**: its compressed-weight matmul normally goes through oneDNN weight decompression, which computes in float.

**What the hardware instruction allows** (oneAPI header in the container, `/opt/intel/oneapi/compiler/2026.2/include/sycl/ext/intel/esimd/xmx/dpas.hpp`):

- Operand precisions include `s8/u8`, `s4/u4`, `s2/u2`, fp16, bf16 (lines 45-90).
- Elements per 32-bit channel = `32 / max(A bits, B bits)`, capped at 8 (lines 131-135). So int8 x int8 → 4 products per channel; **int4 x int8 → still 4**; int4 x int4 → 8.
- This is the "320 vs 170 TOPS" doubling: it needs **4-bit activations as well as 4-bit weights**. 4-bit weights with 8-bit activations save memory traffic and the in-register nibble unpack, not DPAS count.

**Where an integer GPU matmul could be plugged in:**

1. *Already there — widen the gate.* `GGML_SYCL_XMX_MAX_COLS` (env, no rebuild) lets the existing int8 DPAS kernel take prompt-sized batches. It runs wide batches as repeated ≤ 64-column launches (`XMX_CHUNK 64`, `esimd.hpp:602`). Preconditions already met by this model: weights reordered by warm-up, row length a multiple of 256 (2048 and 7680 both are; `xmx_supported`, `esimd.hpp:610-613`), 64-byte-aligned bases (checked at `mmvq.cpp:2145-2160`; if a check fails the code falls into a per-column loop at `mmvq.cpp:2238` — correct but very slow, so watch for a collapse rather than a gain).
2. *oneDNN.* `DnnlGemmWrapper::gemm` (`gemm.hpp:38-90`) takes arbitrary data types, and the installed oneDNN has `dnnl_s8/u8/s4/u4` and `set_fpmath_mode(mode, apply_to_int)` (container `dnnl_common_types.h:88-104`, `dnnl.hpp:4248`). But a plain s8 x s8 → s32 matmul cannot express GGUF scales: Q8_0/Q4_0 carry one scale per 32 weights **along the reduction dimension**, so the scale must be applied inside the sum (what `xmx_term` does per group). oneDNN's grouped-scale weight decompression would fit the layout but is a float computation. **UNVERIFIED** beyond the header check.
3. *A new wide int8 GEMM kernel.* The pieces exist: reordered planar layout (`reorder_qw_q8_0`, `ggml-sycl.cpp:4769`), the q8_1 activation quantizer, the DPAS tile + per-group scale epilogue (`xmx_group`, `esimd.hpp:1053+`), the dispatch (`ggml_sycl_mul_mat_vec_q_xmx_type`). A proper GEMM variant mostly means tiling over columns inside one launch instead of re-launching per 64 columns. Estimated a few hundred lines in `esimd.hpp`/`mmvq.cpp`; rebuild with icpx 2026.2.
4. *Native int4 weights (W4A8).* Add a Q4_0 traits struct (reorder layout already exists: `reorder_qw_q4_0`, 4759-4767, `[nibbles][d halves]`), extend `ggml_sycl_xmx_supports_type` (`common.hpp:285`), pass explicit `dpas_argument_type::u4` for B through the wrapper (`xmx-compat.hpp:106-150`, which today deduces precision from the C++ type), and handle Q4_0's −8 offset with a second activation-sum DPAS as the `min` scale kind already does for Q4_K (`esimd.hpp:640-645`). Similar size to (3). Gain over the int8 kernel: half the weight bytes read; **no extra DPAS throughput**.
5. *W4A4 (the 2x engine rate).* Needs all of (4) plus a 4-bit activation quantizer and a model whose activations survive 4 bits. That is a quantization/calibration project, not a kernel change, and no ggml type or calibration tooling here supports it.

---

## 7. Ranked list of things to try

Effect columns: (a) short-request latency, (b) long-request time, (c) short-behind-long blocking. Expected effects are estimates unless a measurement is cited.

### Relaunch only

**1. `-np 1` (try `-np 2` as well).**
- Change: `-np 8` → `-np 1` in the compose command.
- Mechanism: slots are served in index order, lowest busy slot first (`server-context.cpp:3704-3720, 4298-4310, 4923-4925`); lfm3-d1 never batches across slots (`server-decision.cpp:1813`, `server-context.cpp:604-608`). One slot = arrival-order queue.
- (a) Median unchanged; tail for requests that today land in slots 2-7 drops from ~4-5 s median toward queue-depth x service time. (b) Unchanged. (c) Not fixed, but a short request waits for at most the requests ahead of it instead of being overtaken indefinitely.
- Check: throughput at 8 concurrent clients should stay ~13 req/s (**UNVERIFIED** — the 13.0 vs 10.3 gain is from queueing, which `-np 1` keeps).

**2. `GGML_SYCL_XMX_MAX_COLS` sweep: 80 (now) → 512 → 2048 → 16384.**
- Change: env on the container.
- Mechanism: moves prompt-sized MUL_MATs from "dequantize all weights to F16 + oneDNN F16 GEMM" (`ggml-sycl.cpp:3450-3498`) to the int8 DPAS kernel with q8_1 activations (`ggml-sycl.cpp:468, 5383-5400`; `mmvq.cpp:2127-2165`; `esimd.hpp:595-1051`).
- (a)/(b): unknown sign. Removes the per-request dequantize and oneDNN primitive setup and uses int8 DPAS; but re-launches per 64 columns. The default of 80 is someone's measured crossover on some card. Measure 350-, 660-, 2000-, 8000-token requests at each value. (c) none.
- **Answers change**: activations become int8. Re-run the 600-question agreement check against the reference before trusting any speed-up.
- This is the direct test of "use the int8 engine instead of unpacking".

**3. Raise `-b`/`-ub` to cover real prompt sizes, or cap them in the client.**
- Change: e.g. `-b 32768 -ub 32768` (I did not check for an upper limit on `n_ubatch` — confirm the server starts), or have nkb truncate/split.
- Mechanism: prompts above `n_ubatch` are rejected (`server-context.cpp:4396-4406`); 15 rejections in the current log (19.9k-27.1k tokens).
- (a) none. (b) those requests succeed instead of erroring (each would take several seconds). (c) worse while they run. VRAM grows with `-ub`; only 3.8 GiB is free now, so this may need `--no-mmproj` or may not fit — measure.

**4. A/B the attention kernel for long prompts.**
- Change: `GGML_SYCL_MKL_FA_DIAG=1` first to log which kernel runs; then `GGML_SYCL_FA_ONEDNN=0`, then `GGML_SYCL_ENABLE_MKL_FA=0`.
- Mechanism: `ggml_sycl_get_best_fattn_kernel`, `fattn.cpp:128-203` (oneDNN SDPA → MKL → tile).
- (a) none expected. (b) could move 4k-13k-token requests either way. (c) proportional to (b).

**5. A/B `GGML_SYCL_ENABLE_DNN=0`** (oneMKL F16 gemm instead of oneDNN, `ggml-sycl.cpp:3481-3498`). Cheap to try; no expectation.

**Not worth trying** (reason in §3): `GGML_SYCL_ENABLE_GRAPH=1`, `--cache-ram`, `--cache-reuse`, `-sps`, `--threads*`, `--poll`, `--prio`, `-fa on/off`, KV flags, smaller `-b/-ub` for interleaving, `SYCL_CACHE_PERSISTENT`, AOT build, `--no-warmup` (harmful).

### Client / deployment changes (no llama.cpp change)

**6. Send all questions about one state in one request.**
- Mechanism: up to 16 questions share one forward pass (`server-decision.cpp:2111-2157`).
- (a) K questions cost one state pass plus K short question tails instead of K full passes. The live log alternates ~350- and ~660-token tasks with only 10-20 % common prefix, so nkb may already be doing one question per state — check the client. (b)/(c) none.

**7. Two server instances on the card: one for short prompts (small `-ub`), one for long.**
- Mechanism: one process cannot preempt a decode; two processes are time-sliced by the GPU driver.
- (a) slightly worse when both are busy. (b) worse when both are busy. (c) the only route to interleaving without code changes: a short request would no longer wait the full 2-4 s. **UNVERIFIED**: depends on xe time-slicing granularity and on both compute buffers fitting in 16 GB (a small-`-ub` instance needs far less than the current 12.3 GiB). Needs the client to route by size.

**8. Result cache in the client** for exact repeats (§5). Only helps if repeats actually occur.

### Different model file

**9. BF16 (or F16) GGUF instead of Q8_0.**
- Change: convert `/storage/hf_cache/hub/models--LiquidAI--d1-2B` with the checkout's `convert_hf_to_gguf.py --outtype bf16` (check the HF repo for an official F16/BF16 file first — none is in the local snapshot).
- Mechanism: BF16 weights go straight into a oneDNN bf16 GEMM (`ggml-sycl.cpp:3408-3431`); F16 weights are used in place (3450, 3476-3478). No per-request dequantize of 1.49e9 weights, no 3 GB of F16 scratch writes.
- (a) removes whatever share of the ~22 ms fixed cost is the dequantize pass (**UNVERIFIED**, upper bound ~20 ms of a 74 ms request). (b) small relative gain. (c) none.
- Weights are unrounded, so answers move toward the reference, not away. ~3.5 GB of weights; fits.

**10. Q4_0 / Q4_K_M** — already on disk, already measured no faster; §2 explains why (same F16 GEMM). Would only become interesting under item 2 for Q4_K (int8 DPAS after nibble unpack), with rounding error on top. Low priority.

### llama.cpp rebuild

**11. Rotate the slot iteration start** (`iterate`, `server-context.cpp:3704-3720`) — a few lines; fixes the starvation while keeping 8 slots. `-np 1` gets the same effect today.

**12. Wide int8 GEMM kernel** (§6 item 3) — only if item 2 shows the int8 kernel is competitive per column but loses on re-launch overhead.

**13. Batch several short d1 requests in one decode** — the TODO at `server-context.cpp:605`. Needs per-sequence handling in the short conv (`lfm-base.cpp:69-93` pads one flat sequence) and in the mask. The largest potential throughput gain for short requests (amortizes the ~22 ms fixed cost across requests), and the largest change.

**14. Native int4 weight operand (W4A8)** (§6 item 4) — halves weight memory traffic, no extra engine throughput. **W4A4** (§6 item 5) is the only way to the higher int4 rate and is a model-calibration project.

**15. Build the attention mask on the device / stop uploading two dense n x n masks** (`llama-graph.cpp:678-745, 3460-3481`). Targets long requests only; share of time unmeasured.

---

## 8. Things I could not verify

- Which flash-attention kernel actually runs for D=128, 16 heads, GQA 4 (item 4 logs it).
- That no op is assigned to CPU at runtime (`GGML_SCHED_DEBUG=2` on a test instance).
- What the ~22 ms fixed cost consists of (dequantize vs ~700 kernel submissions vs oneDNN primitive creation vs host work). A 50-token request, which takes the int8 path with no dequantize, still costs 27 ms, so dequantize is not all of it.
- B50 peak F16/int8 GEMM throughput. Back-of-envelope from the log slope: ~3 GFLOP/token ÷ 0.148 ms ≈ 20 TFLOP/s effective in the F16 path.
- Whether `-np 1` keeps 13 req/s; whether two instances time-slice usefully; VRAM at other `-ub` values.
- oneDNN/OpenVINO int4 internals.
- Accuracy under any raised `GGML_SYCL_XMX_MAX_COLS`.
