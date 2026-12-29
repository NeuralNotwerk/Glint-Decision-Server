# Glint CUDA backend (NVIDIA, compute capability 8.0 to 8.9)

`libglint_cuda.so` implements `../glint_backend.h` at all three levels (stages, blocks, whole
forward), feature level 2 included (gated delta net, gated attention, pre-norm blocks, pointer
head, branched sequences). Written for and measured on an RTX 4090 (Ada, sm_89). It refuses to
open a device below compute capability 8.0 (`cp.async`), and never lists the 4-bit x 4-bit pair
outside 8.x: the integer 4-bit tensor-core form is documented as removed from 9.0.

| File | What |
|---|---|
| `gck_gemm.cuh` | s8 x s8 (`mma.sync m16n8k32`) and s4 x s4 (`m16n8k64`) products: one kernel over bytes, whole-K int32 sums, scale and fp16 conversion at the store |
| `gck_attn.cuh` | attention fused on tensor cores: fp16 operands, fp32 scores, online softmax, values product; set, window and branch masks; heads 32 to 256 wide |
| `gck_gdn.cuh` | gated delta net: state in registers (four lanes a column), convolution, unit vectors, gated norm |
| `gck_nvfp4.cuh` | NVFP4 x NVFP4: the block-scaled `mma.sync` of sm_120 and sm_121 (never run), or decoded to fp16; its quantizer |
| `gck_ops.cuh` | quantizer (sign flip, Hadamard-128 inside a warp, rms, round half even, clamp), RMSNorm, SwiGLU, gated conv, RoPE, softmax for the cuBLAS path, heads |
| `glint_cuda.cu` | the C ABI: uploads, request memory, stages, blocks, graphs |
| `tests/test_gemm.cu` | the product kernel alone: random shapes, a d1q file's golden vectors, any file's weights on random codes, rates beside cuBLAS fp16 |
| `tests/test_nvfp4.cu` | both NVFP4 paths against float64, the quantizer against the host's, rates; needs no model |
| `tests/bench_ops.cu` | through the ABI: attention and gated-delta-net times; 256-wide attention against the cuBLAS path; gated delta net against double arithmetic |

## Design (for this hardware only)

- **Product.** A warp computes 16 tokens x 8 outputs per `mma`, 32 bytes of K a step for both
  widths: 4-bit codes stay packed two a byte everywhere and `m16n8k64` reads the same bytes, so
  the s4 kernel is the s8 kernel with one instruction changed and half the bytes per
  multiply-accumulate. Both operands stream from global memory through shared memory with 16-byte
  `cp.async` copies, two stages in flight, 128-byte swizzle, read by `ldmatrix`. (Ada has no TMA.)
  Tiles: 128 tokens x 256 outputs (8 warps), 64 x 128 and 32 x 128 for short requests, chosen by
  how many tiles the request gives the 128 multiprocessors. int32 accumulators run across the
  whole K; `float(sum) * step * scale` and the fp16 rounding happen once, at the store.
- **Attention.** Nothing of size T x T is stored. A warp keeps 16 queries in registers; keys and
  values stream through shared memory; per 16 keys the scores come out of `m16n8k16` in fp32
  registers, the softmax runs online (running maximum and sum per row), and the accumulator
  registers of the score product are the A operand of the product with the values. Exponentials
  are rounded to fp16 before they are summed, so the normaliser is the sum of what was multiplied.
  (A first version through cuBLAS with fp16 scores cost both accuracy and 5x the time; it remains
  as `attn=blas` for head widths the fused kernel does not take.)
- **Gated delta net.** One block a value head; a column of the 128 x 128 state lives in the
  registers of four neighbouring lanes, in fp32. The rank-one update of a row is folded into the
  read of the next, so a row is one pass over the column and two shuffles, with no barrier. State
  enters and leaves through memory: long chains run in ranges of rows, and every branch starts
  from the end of the state.
- **Quantizer.** One row a block, a warp per 128-value Hadamard block (four values a lane,
  butterflies inside the lane then by shuffle), two passes (rms, then round and pack).
- **Memory.** Request memory is recycled by size class. `tables=host` keeps the token embedding in
  host memory and uploads only a request's rows. The feed-forward block runs in ranges of rows.

## Build and run

Everything builds and runs in a CUDA toolkit container (`nvidia/cuda:13.2.0-devel-ubuntu24.04`):

    kernels/cuda/build.sh lib                 # build/libglint_cuda.so
    kernels/cuda/build.sh test_gemm bench_ops
    kernels/cuda/conf.sh "<backend options>"  # backend_conformance in the container
    kernels/cuda/run.sh <tag> <seconds> <program> [args]   # logs temperature and power beside the output
    kernels/cuda/serve.sh <tag> [gds serve options]

Backend options (`--backend-opt "k=v;k=v"`): `device=<n>`, `tables=host`, `w4a4=0` (do not list
the 4 x 4 pair), `w4a4=decode` (it as two 8-bit products, which is all Blackwell can do), `w4a8=packed|wide` (4-bit weights under 8-bit
activations stay packed on the card, the default, or are widened to bytes at upload), `fp8=native|half` (E4M3 codes on their own
instruction, or decoded to float16), `tile=auto|big|mid|small`, `group=<n>`, `attn=fused|blas`, `attn_mb=<n>`,
`nvfp4=auto|decode` (`decode`: not the native NVFP4 instruction even where there is one), `ffn_rows=<n>`, `gdn_rows=<n>`, `pool_mb=<n>`, `profile=1` (time by stage on stderr per request).

## Measured (RTX 4090 at a 150 W power cap, 2026-12-26)

Product rate at the feed-forward shape (7,680 outputs x 2,048 inputs), x10^12 multiply-accumulates
a second; the bare instruction issues 178 (s8) and 357 (s4) at this cap:

| Tokens | s8 x s8 | s4 x s4 | cuBLAS fp16 GEMM |
|---|---|---|---|
| 128 | 47 (mid tile 52) | 87 (mid tile 95) | 41 |
| 1,024 | 89 | 161 | 41 |
| 4,096 | 77 | 134 | 39 |
| 12,500 | 80 | 134 | 45 |

So the integer kernel is at 45 to 50% of the instruction ceiling (s8) and about 2x cuBLAS fp16 at
equal power; s4 is 1.7 to 1.8x s8.

d1-2B served by `gds serve`, client wall time in ms, least of 3 rounds, other users of the card
idle (the same requests as the SYCL table; llama.cpp is Q8_0 on the Arc Pro B50):

| Tokens | CUDA 8-bit | CUDA mixB | SYCL, B50 | llama.cpp, B50 |
|---|---|---|---|---|
| 109 | 8.2 | 7.7 | 31.8 | 54.3 |
| 367 | 14.3 | 12.4 | 45.5 | 79.2 |
| 888 | 34.8 | 29.2 | 93.2 | 162.3 |
| 2,346 | 80.3 | 74.2 | 265.9 | 466.0 |
| 8,021 | 329 | 323 | 1,455 | 2,525 |
| 9,288 | 419 | 407 | 1,807 | 2,774 |

Device time by stage (8-bit build, `profile=1`, which waits after every stage):

| Tokens | Total ms | Integer product | Attention | Quantizer | Embedding upload | Rest |
|---|---|---|---|---|---|---|
| 109 | 8.6 | 56% | 5% | 14% | 2% | 23% |
| 888 | 30.8 | 61% | 13% | 8% | 5% | 12% |
| 2,346 | 69.5 | 63% | 12% | 9% | 4% | 12% |
| 9,288 | 277 | 45% | 26% | 7% | 14% | 9% |

At 9,288 tokens the client sees 419 ms for 277 ms on the device: the rest is the host (prompt,
tokens, the 76 MB of embedding rows picked on the CPU under `tables=host`).

Whole evaluation set (639 requests, 894,837 tokens, 3,333 answers) through `gds check --requests`
against the Python simulation of the same file: 40 s of device time (22,000 tokens a second).

| Build | Mean | 99th percentile | Largest | Decisions changed | Holds |
|---|---|---|---|---|---|
| 8-bit | 0.0055 | 0.032 | 0.085 | 18 (0.54%) | PASS |
| mixB | 0.0092 | 0.047 | 0.115 | 27 (0.81%) | PASS |
| mixA (328-answer sample) | 0.0190 | 0.100 | 0.134 | 4 (1.22%) | over the holds |
| fully 4-bit (328-answer sample) | 0.0327 | 0.160 | 0.438 | 3 (0.91%) | over the holds |

mixA and the fully 4-bit build miss the holds on every backend that has run them; the 4 x 4
products themselves are exact.

Feature level 2 at Decider-4B's shapes, on random data, other users of the card active: gated delta
net (16 key / 32 value heads x 128) 16 ms a layer at 9,288 rows (1.7 us a row), within 3e-4 of
double arithmetic over 300 rows, one chain and branched; attention with heads 256 wide 12 ms a
layer at 9,288 rows, causal and branch mask, equal to the cuBLAS path within fp16 rounding.

## Decider-4B (calibrated 8-bit build, 32 layers; other users of the card active)

- `gds check --golden` at the stage, block and graph levels: 208 of 208 products bit-exact;
  quantizer codes differ on at most 0.400% of an input, by one step, steps within 3.8e-4. PASS.
- 204 real requests (853 answers, 178,326 tokens) against the float32 CPU backend's answers, the
  same at all three levels: mean 0.0247, 99th percentile 0.097, largest 0.140, 24 decisions
  changed (2.8%). That is over d1's holds and inside the family's own (0.045 / 0.18 / 0.30 / 7%), set since. Device time
  24 s at the block level, 22 s as a graph, 34 s by stages.
- `gds serve` answers noul, choice and score questions. Client wall time, made-up states with
  three questions, least of 3 rounds (rounds within 10% of each other):

| Tokens | CUDA, RTX 4090 | SYCL, Arc Pro B50 |
|---|---|---|
| 150 | 25 ms | 176 ms |
| 410 | 45 ms | 268 ms |
| 920 | 90 ms | 263 ms |
| 2,230 | 213 ms | 687 ms |
| 7,780 | 868 ms | 4.6 s |

  The model takes 5.4 GiB of the card at rest and 5.8 GiB at the longest request. By stage at
  7,780 tokens (`profile=1`): gated delta net 415 ms, integer product 219, attention 51,
  quantizer 22 of 739; at 150 tokens product 11 and gated delta net 9 of 25.

### The equalised build (`w8a8e`), 2026-12-26

Same card, the embedding server running beside the checks, so the times are not clean.

- `gds check --golden` at the stage, block and graph levels: 208 of 208 products bit-exact;
  quantizer codes differ on at most 0.567% of an input, by one step, steps within 2.8e-4. PASS
  at each. Load 7.4 to 8.0 s.
- 204 real requests (853 answers, 178,326 tokens), block level, 20.0 s of device time:

| Against | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|
| Python integer simulation of the same file | 0.0142 | 0.062 | 0.129 | 20 (2.3%) |
| float32 model | 0.0129 | 0.059 | 0.137 | 16 (1.9%) |

  `gds check` PASS under the family's holds (mean 0.045 / p99 0.18 / max 0.3 / 7% of
  decisions). The plain build's answers from this backend are 0.0216 / 0.090 / 0.157 / 25
  from the float32 model, so equalisation takes the mean drift from 0.022 to 0.013 here too.
  The largest difference is one answer; the Python simulation is 0.087 at its
  largest from the float32 model, and this backend and the Vulkan backend on the same card
  are 0.0135 / 0.117 from each other.
- The card held 5.6 GiB more at the peak of the request run.

## Requests in one pass (2026-12-28)

Several requests' chains share a pass as branches of an empty state (`docs/serving.md`). What this backend does for them:

- **Delta net.** The recurrence was one launch set a chain, a block a value head. Consecutive chains of at most
  `gdn_chain_rows` rows together (default 8192) now take one launch set, a block a head and chain. Same arithmetic in the same
  order: 256 of 256 answers identical to the chain-after-chain path.
- **Attention.** With no state before the chains, a block of query rows is cut at chain ends and reads its own chain's keys
  only, from the chain's first row. Before, it read every key from row 0 and masked the others: a pass of 4,000 rows cost as
  the square of that. `attn_chains=0` gives the old walk.
- **Float products of at most 256 outputs** (the gates' projections) are cuBLAS's, as before. cuBLAS chooses its method by
  the shape, so a row's values move with the number of rows in the call, and a shared pass differs from the request alone
  by float noise (Intern 0.8B, 48 invented requests: mean 0.004, largest 0.039, 1 decision). `linear=rows` runs them in a
  kernel of ours, fp32 sums in an order that depends on the width alone: then Intern 0.8B answers 256 of 256 numbers bit for
  bit as alone. It is not the default because it moves the answers of a request alone, and against float32 on held-out
  real requests it was no better: mean / p99 / max / decisions changed, cuBLAS then `linear=rows`: Intern 0.8B 0.0115 /
  0.039 / 0.042 / 5 of 264 and 0.0110 / 0.037 / 0.047 / 11; decider-0.8b 0.0145 / 0.079 / 0.104 / 2 of 251 and 0.0138 /
  0.083 / 0.128 / 2; Strands 2B 0.0051 / 0.022 / 0.027 / 5 of 699 and 0.0051 / 0.022 / 0.033 / 7. `gds check --golden`
  passes at stages, blocks and graph either way.

A pass whose request memory does not fit the pool (`pool_mb`, default 512) is slow: every block handed back beyond it is
freed and allocated again (2,500 rows of a 2B trunk in 256 MiB: 169 ms where 111 ms with 700 MiB). So `glint_get_caps`
reports the pool as `request_mb`, and the host cuts a pass that several requests share to what fits it (the same batch in
256 MiB: 115 ms). A request alone runs whatever its size, as before. Intern 0.8B `w8a8`, RTX 4090 beside two other
servers, invented requests of about 250 tokens, default options: 85 requests a second one at a time, 139 with 8 callers; a
batch of 8 (1,997 tokens) 41 ms, was 94; a batch of 32 (8,151 tokens, two passes) 216 ms, was 382. One request alone is 430 kernel launches
at 200 tokens; `profile=1` prints the count.

**Layer norm, a block a row (2026-12-28).** The layer norm kernel shared with the HIP backend runs a thread a row, three
walks over the row's width in one thread; it was 9.5 of the 15.8 ms profiled for a 36-token laya request. This backend now
has a block a row: four threads keep the four running sums of the shared kernel, in its order, and the whole block writes
the outputs. The same bits: `tests/test_layernorm.cu`, 144 cases (float16 and float32 buffers, widths 1 to 1,536 with and
without a remainder of four, 1 to 5,000 rows, in place and not) against `layernorm=thread`, all identical; 1,024 rows 1,024
wide 0.008 ms, was 0.56. laya-typed-decisions `w8a8` on the RTX 4090, invented requests, answers identical (256 of 256
numbers): one request at a time 207 a second, was 45 (4.7 ms, was 21); 8 callers 541, was 144; 32 callers 605, was 229; a
batch of 32 39 ms, was 64.

**CUDA graphs: measured, not built.** 430 kernels that do almost nothing take 1.4 to 1.6 ms launched one by one and 0.37 ms
replayed as a captured graph (capture and instantiation 2.6 to 5.1 ms). So replay could save about 1.1 ms of the 11.4 ms a
200-token request takes, once per exact length, and nothing more in a shared pass, where requests already share the launches.
The fixed 4 ms of a short request is mostly not launching.

## Proofs

- `test_gemm random`: 1,040 cases (both widths, shapes off every tile size, four tile choices):
  int32 sums exact, fused fp16 store equal to the reference, nothing written past a row.
- `test_gemm golden`: 142 of 142 products of the d1 golden request bit-exact under four tile shapes.
- `test_gemm codes`: every product of the w4a4, mixA and mixB files exact on random codes.
- `backend_conformance`: 13 of 13, also with `attn=blas;attn_mb=1;gdn_rows=7;tile=small`.
- `qwen35_graph`: stages, blocks and graph, each branched and as single chains.
- `gds check --golden` (d1, 8-bit): PASS; quantizer codes differ on at most 0.56% of an input, by one step.
- `gds check` on a four-layer random Decider-4B-shaped fixture (calibrated 8-bit), identical at the
  stage, block and graph levels: 26 of 26 products bit-exact; quantizer codes differ on at most
  0.67% of an input, by one step (golden gate PASS). Its 215 answers against the Python simulation:
  mean 0.0154, 99th percentile 0.077, largest 0.093, 3 decisions changed, which is over the answer
  holds (0.012 / 0.07) where the float32 CPU backend gets 0.0045. Inside the pass the share of
  differing codes grows from 0.5% at the first input to 13% after the first gated delta net and
  36% on average, the same growth this float16 backend shows on d1 (0.5% to 57% on average) where
  the answers hold; on a random model there is no trained margin to absorb it.

## Strands Decider 2B and decider-2b (`strands`, `decider`, calibrated 8-bit builds, 2026-12-27)

The golden request of each is bit-exact on 156 of 156 products at the stage, block and whole-forward levels. Held-out requests, one at a time, against
each release's float32 model (`decider` at its calibrated yes/no temperature of 3.185); another service was loaded on the card.

| Model | Card | Tokens | Device time | Tokens a second | Median under 1,500 tokens | Mean difference | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|---|---|---|---|
| `strands` | RTX 4090, 150 W | 219,907 | 11.7 s | 18,789 | 40 ms | 0.0050 | 0.022 | 0.027 | 5 (0.7%) |
| `decider` | RTX 4090, 150 W | 219,829 | 11.7 s | 18,827 | 35 ms | 0.0060 | 0.037 | 0.061 | 1 (0.4%) |

## SenseNova-Decision-4B (`sensenova`, calibrated 8-bit build, 2026-12-26)

Full attention (`GLINT_FEATURE_FULL_ATTENTION`): a gated-attention block created with the set mask
attends over the whole chain, and is refused for any run context but one chain with one group.
On an RTX 4090 (150 W cap, an embedding server on the same card): `backend_conformance` 16 of 16 (the full-attention block held to its stages, told
apart from causal attention at this backend's own precision, and its three refusals),
`qwen35_graph` passes, and the real golden request is bit-exact on 208 of 208 products at
the stage, block and whole-forward levels. The 106 held-out requests (399 answers, 219,395 tokens, one request at a time) took
27.3 s of device time, 8,030 tokens a second, median 132 ms for a request under 1,500 tokens;
against the release's float32 model the answers are at mean 0.0108, 99th percentile 0.058, largest 0.113, 4 decisions changed. `docs/sensenova.md` has every backend's row and why two correct runs differ by as much.
d1 (142 of 142) and Decider-4B (208 of 208) still pass their golden checks here.

## Whole forward: pointer head behind a layer norm, hidden-state taps

`glint_graph_create_pointer_layernorm` (feature bit 6, `strands`) and `glint_graph_run_taps` (bit 7, `h2o`). On an RTX 4090,
2026-12-26: `backend_conformance` 17 of 17, `qwen35_graph` 6 of 6 at all three levels.
## Attention without Q/K norms (op bit 15, block kind 7)

`glint_attention_prepare_table` and `GLINT_BLOCK_PLAIN_ATTENTION`, for the `nemotron` family
(`docs/nemotron.md`): one warp a head vector (`attn_prepare_table_kernel` in `gck_ops.cuh`). Stages, blocks
and the whole forward.
Run on an RTX 4090, 2026-12-26: `backend_conformance` 21 of 21, `plain_attention` 3 of 3,
`nemotron_graph` at stages, blocks and whole forward, and the small calibrated 8-bit nemotron model bit-exact on 21 of 21
products. No file of the real model exists yet, so its accuracy and speed here are unknown.

## 4-bit weights under 8-bit activations, and 4 x 4 without its instruction

No card multiplies s4 by s8. The weight's nibbles are re-paired once, in place, so that one mask or shift moves 32 codes to the
upper halves of 32 bytes; the 8-bit instruction then sums 16 times the value, and the last step divides by 16, exactly.
The 4 x 4 product on Blackwell, whose `s4` instruction is gone, does the same on both sides: two 8-bit products and a shift by 8.
RTX 4090 at 150 W, 7,680 x 2,048, x10^12 multiply-accumulates a second, 2026-12-27:

| Tokens | w8a8 | w4a8 packed | w4a8 wide | w4a4 | w4a4 as 8-bit |
|---|---|---|---|---|---|
| 128 | 48.8 | 56.8 | 49.0 | 89.1 | 71.8 |
| 1,024 | 85.5 | 100.4 | 84.7 | 159.3 | 118.5 |
| 4,096 | 69.5 | 80.9 | 69.2 | 123.3 | 100.2 |

Packed is faster than wide and takes half the memory, so it is the default.

## Float codes (fp8, mxfp8, mxfp4)

`GLINT_FEATURE_FLOAT_CODES`. From compute capability 8.9 `mma.sync.aligned.m16n8k32` with
`f32.e4m3.e4m3.f32` in the int8 kernel's tiling (`gck_gemm.cuh`). mxfp4 and fp4 weights become E4M3 bytes at upload, exactly
(`../glint_float8.h`); mxfp8 too where a row's blocks fit E4M3 together, and otherwise with a power of two for every 32 inputs that the kernel applies in
registers (`E4M3B`, `E4M3HB`). The float16 form, the default, ran on an RTX 4090 on 2026-12-28: the conformance sums, and all 28 products of a tiny laya file whose block scales lie up to 20 octaves apart. `E4M3B` (`fp8=native`) has not run. NVFP4 weights against E4M3 codes are not offered: an E2M1 value times an E4M3
scale has more digits than an E4M3 code, and no NVIDIA card multiplies that pair as it is. ptxas refuses E2M1 operands below Blackwell, and E4M3 against float16.
On compute capability 8 by default (`fp8=half`) the bytes are decoded to float16 in registers and multiplied there; `fp8=native` takes the instruction from 8.9 on.

**The instruction must not carry the sum.** An RTX 40 aligns what it adds to the largest number in the group, the accumulator
included, and drops the rest (`docs/builds-matrix.md`). `tests/probe_fp8_mma.cu` on the card, chains of 64 instructions over codes of one
size: error up to 0.71 of the largest term with the sum carried by the instruction, none with the sum added in registers. Over codes of
many sizes what one instruction itself drops remains: up to 0.9% of the largest term, 0.1% in the square mean.
So the kernel starts every instruction from zero and adds with `fadd`. That is not enough for a real model: laya's fp8 build still has 4 of its 148 products, and its
mxfp4 build 3, outside our tolerance of 2e-3 (the worst 6.1e-3; one was 3% off before the change). With `fp8=half` all 148 of both are
within 4.6e-4, so that is the default. It costs a tenth of laya's time: 9.4 s against 8.5 s for 219,979 tokens.

Rates, x10^12 multiply-accumulates a second (int8 beside it: 48.8, 85.5, 69.5), 2026-12-27:

| Tokens | fp8 | mxfp4 | fp8, `fp8=half` | nvfp4 x nvfp4 (float16) |
|---|---|---|---|---|
| 128 | 40.9 | 41.2 | 24.2 | 18.2 |
| 1,024 | 58.9 | 58.0 | 37.4 | 19.3 |
| 4,096 | 50.4 | 55.9 | 34.1 | 19.8 |

Again on 2026-12-28, every kind in one run, `fp8=half` (the default):

| Tokens | w8a8 | w4a8 | w4a4 | fp8 | mxfp8 | mxfp4 | nvfp4 x nvfp4 |
|---|---|---|---|---|---|---|---|
| 128 | 47.2 | 56.5 | 88.6 | 24.6 | 24.5 | 25.6 | 17.9 |
| 1,024 | 81.8 | 97.8 | 148.3 | 36.7 | 36.9 | 36.8 | 19.4 |
| 4,096 | 68.5 | 79.6 | 118.7 | 34.7 | 35.4 | 39.0 | 19.7 |

## NVFP4 on both sides: the native path never run

`GLINT_CODES_NVFP4` with an nvfp4 weight, `gck_nvfp4.cuh`. Rows stay packed: two codes a byte, then a scale byte per 16 codes.
The tiling is the 4-bit integer kernel's, with one more 16-byte copy a row for the scales.

- **Native**, on sm_120a and sm_121a only: `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`.
  **Written from the documentation, compiles with toolkit 13.2, NEVER RUN: needs a Blackwell tester**
  (`docs/testing-nvfp4-blackwell.md`). What was checked without a card: the instruction is in the sm_120a and sm_121a code of the library, and
  a model of the documented register layout gives every operand its intended place.
- **Decoded**, everywhere else from sm_80: a code times its scale is a fp16 number exactly, multiplied with `m16n8k16`. Run on an RTX 4090,
  2026-12-27: `backend_conformance` and `test_nvfp4 check` pass, and laya's 148 products agree with the CPU reference. Under a quarter of the int8 rate.

**MXFP4 weights** on sm_120a and sm_121a have a native path too, `MXF4` in `gck_gemm.cuh`: `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`,
E4M3 activations against E2M1 weights with an E8M0 scale per 32. The weights stay packed. **Written from the documentation, NEVER RUN.**
Checked without a card: the compiled sm_120a code holds the instruction (`QMMA ... E4M3.E2M1.E8`).
Option `mxfp4=wide` turns it off. Every other card widens MXFP4 to E4M3 bytes at upload.

`GDS_ARCH=blackwell kernels/cuda/build.sh lib` builds for sm_100f, sm_120a and sm_121a; `GDS_ARCH="sm_89 blackwell"` for those and the
RTX 40. The default stays sm_89. Data-centre Blackwell (sm_100, sm_103)
has the product in `tcgen05.mma` only: `gck_nvfp4_sm100.cuh`, written from the documentation and never run.

## Pictures and video (ABI feature level 3)

`../glint_vision_gpu.h` (shared with the HIP backend): the six vision operations and float32
buffers (`glint_buffer_alloc_f32`), in which the host runs d1's vision tower; float16 buffers do
not hold it to the float model (`docs/multimodal.md` section 9.1). `glint_linear`,
`glint_linear_bias`, `glint_rmsnorm`, `glint_add`, `glint_swiglu` and set-mask `glint_attention`
take float32 buffers; every other function refuses one. The float32 product is a tiled kernel
(float16 weights widened as they are loaded, so nothing of the tower is stored twice); attention
is that product twice a head around a softmax kernel, its scores in request memory (at most
256 MiB at a time).

On the RTX 4090 at its 150 W cap, d1-2b w8a8, 44 requests with media (14,587 feature rows, 27,433
tokens):

| | |
|---|---|
| features against the float model (held to 1e-3 relative) | mean 8.6e-6, worst 1.8e-5 |
| answers against the float model, 352 | mean 0.0045, 99th percentile 0.024, largest 0.054, 1 decision changed |
| time in the tower | 5.2 s (CPU backend, 10 threads: 369 s) |
| the whole set | 7.0 s of device time (CPU: 558 s) |
| card memory of the process | 3.64 GiB at peak over the set; 2.83 GiB over the text sample; 2.30 GiB for the golden request, 2.72 GiB with the vision weights loaded |

Text is where it was: the golden check is bit-exact on 142 of 142 products at every level and
with the vision weights loaded.

## Not done

- `glint_graph_run_features`: requests with media are driven at the block level.
- Tuning left on the table: the product kernel sits at half the instruction ceiling; the gated
  delta net is the largest stage of Decider-4B, ahead of the product (its surrounding kernels,
  a convolution over 8,192 channels in fp32, take most of that);
  the host-side embedding pick dominates the client time of long requests under `tables=host`.
- Other NVIDIA generations are unprobed. sm_90 and later need the 8-bit build (no 4-bit form) and
  would want TMA in place of `cp.async`.

## Audio encoder (operation bits 19 and 20, flag bit 10)

What d1-Omni-2B's audio encoder needs (`docs/d1-omni.md`): the kernels of `../glint_vision_gpu.h`, shared with HIP and described in its
README. Run on an RTX 4090 with the real encoder: `docs/d1-omni.md`.

## Towers of the other families (operation bits 21 and 22)

`glint_gelu_tanh` and `glint_attention_prepare_axes`, shared with HIP. Run on an RTX 4090, 2026-12-27: `backend_conformance` 30 of 30, eight
families' towers within 2e-4 of the float model, and the picture answers in `docs/multimodal.md`.

## Encoder section (feature level 4)

What the `laya` family needs (`docs/laya.md`): `glint_activate` (`../glint_vision_gpu.h`), the near mask (a window each way inside a
row's own sequence) and `glint_attention_prepare_rope` without norms, plus the encoder block kinds and the scorer graph from
`../glint_encoder.h`, which is the code the CPU backend runs and its tests cover.

Run on an RTX 4090, 2026-12-26: `backend_conformance` 21 of 21, `laya_graph` 2 of 2 at stages, blocks and whole forward, one question at a
time and packed. Golden sums: 28 of 28 on the small 8-bit model, and 148 of 148 on a smoke build of the real one (six short
calibration requests: a proof of the shapes, not of the accuracy). The small full 4-bit build is bit-exact too (28 of 28). The attention and rotary kernels
were edited for this: the older families' golden checks still pass, and their small models' answers are bit for bit what they
were before.
