# Glint HIP backend (AMD RDNA4: Radeon RX 9000 series, Radeon AI PRO R9700)

`libglint_hip.so` implements `../glint_backend.h` at the stage and block levels, feature level 2 included (gated delta
net, gated attention, pre-norm blocks, pointer head, branched sequences), for gfx12 cards
(wave32, 128-bit WMMA operands). It refuses to open any other architecture: RDNA3 has neither the
`16x16x32_iu4` form nor this fragment layout.

| File | What |
|---|---|
| `ghk_gemm.h` | s8 x s8 (`v_wmma_i32_16x16x16_iu8`) and s4 x s4 (`v_wmma_i32_16x16x32_iu4`) products: one kernel over bytes, whole-K int32 sums, fp16 scale on store |
| `ghk_float.h` | quantizer (sign flip, Hadamard-128 inside a wave, rms, round half even, clamp), RMSNorm, SwiGLU, gated conv, RoPE, attention (two fp16 WMMA products with the softmax streamed in registers), head |
| `ghk_gdn.h` | gated delta net with a column of the state per lane in registers; pointer head; add, gate |
| `glint_hip.hip` | the C ABI: uploads, memory, stages, blocks |
| `tests/test_hip.cpp` | through the ABI only: random shapes, a d1q file on the golden vectors, product rate, attention against the CPU backend |
| `tests/bench_f16.hip` | rocBLAS fp16 GEMM at the same shape, for comparison |

## Design (for this hardware only)

- A wave computes a 16 x 16 tile; a lane owns one token and eight consecutive outputs of it. The
  weight is the A operand, stored at load in **fragment order** (a 16-output x 64-byte unit is one
  contiguous KiB, 32 bytes a lane) and read from global memory straight into registers one K tile
  ahead. The activation is the B operand, row-major as the quantizer writes it, staged through LDS
  64 bytes of K at a time, double buffered, one LDS-only barrier a tile, row pitch 72 bytes.
- A block is 128 outputs x 128 tokens: 8 waves as 4 x 2, each 2 output tiles x 4 token tiles. The
  grid is walked in groups of 8 token bands.
- 4-bit codes stay packed two a byte everywhere. `16x16x32_iu4` reads the same 8 bytes a lane as
  the 8-bit form and issues at the same rate, so the s4 kernel is the s8 kernel with one builtin
  changed and moves half the bytes per multiply-accumulate.
- int32 accumulators run across the whole K (d1q has one scale per output row and one step per
  token); `float(sum) * (scale * step)` and the fp16 conversion happen once, at the 16-byte store.
- Attention: scores are K Q^T so the accumulator of the first product is already the A operand of
  the second (P V); K and V are laid out as WMMA operands once per call; the softmax keeps a running
  maximum per query and rescales only in the rare block where a maximum rises.

- Gated delta net: the columns of a head's state matrix never mix, so one lane owns one column and
  keeps its 128 numbers in registers; a wave reads the row's key and query once into its own corner
  of LDS; the previous row's rank-one write is folded into the next row's pass, so a row is one walk
  over the registers with no barrier and no lane exchange. float32 throughout. The rows before
  (convolution along the chain, SiLU, unit keys) and after (gated RMS norm) run a block a row.
  Other key widths, or value widths that are not a multiple of 32, take a plain kernel with the
  state in memory. Limits: 128 key heads, 256 value heads, 8 convolution taps.

The product kernel's structure follows Radiance's int8 prefill tile (`libr4d/r4d_gemm_8a8_prefill.h`,
Apache-2.0, Copyright 2026 Deadcode and the radiance contributors): fragment-order weights, the
4 x 2 wave block, the padded LDS pitch, the LDS-only barrier and the band grouping are its findings.
What differs is the arithmetic: no scale varies along K here, so nothing is folded inside the loop.

## Build and run (in a ROCm container; no host toolchain)

    ./build.sh                                   # build/libglint_hip.so, build/test_hip, build/bench_f16
    GDS_PCI=<pci address> ./run.sh t1 120 build/test_hip build/libglint_hip.so random
    GDS_PCI=... GDS_DATA=<dir> ./run.sh t2 300 build/test_hip build/libglint_hip.so golden <model> <golden>
    GDS_PCI=... ./run.sh t3 120 build/test_hip build/libglint_hip.so bench
    GDS_PCI=... GDS_GDS=<gds> GDS_MODEL=<model> GDS_RELEASE=<release dir> GDS_PORT=<port> ./serve.sh d1

`run.sh` passes only `/dev/kfd` and the one card's render node, logs clock, power and temperatures
(read-only) and stops the run if the junction passes `GDS_TMAX` (85 C).

Backend options (`--backend-opt "k=v;k=v"`): `device=<n>`, `pci=<text>`, `w4a4=0` (do not list the
4 x 4 pair), `inputs=codes|float16` (see Float codes), `pool_mb=<n>` (idle request memory kept for reuse, default 4096), `profile=1`
(per-stage times on stderr, one line per request; every stage then waits for the device).

**`TMPDIR` must be writable.** With one that is not, the runtime fails the first copy with
"tensor_upload: copy to device: invalid argument", which points nowhere near the cause (2026-12-27: the
same file loads and passes the golden check with `TMPDIR=/tmp` and fails with a read-only folder).

## Measured on a Radeon AI PRO R9700 (210 W cap, card otherwise idle), 2026-12-25

Product rate, 7,680 outputs x K 2,048, x10^12 multiply-accumulates per second, fp16 store included.
"Sustained" is the mean over 1.5 s of back-to-back products (the card settles at the power cap,
about 1.8 GHz); "burst" is the best 50 ms batch before the cap bites, which is what a single
request sees.

| rows | s8 x s8 sustained | s8 burst | s4 x s4 sustained | s4 burst | rocBLAS fp16 sustained |
|---|---|---|---|---|---|
| 128 | 67.4 | 74.1 | 102.6 | 108.5 | 37.1 |
| 1,024 | 76.6 | 95.3 | 136.7 | 170.7 | 18.6 |
| 4,096 | 76.3 | 98.3 | 138.3 | 185.3 | 47.4 |
| 12,500 | 76.3 | 100.5 | 137.6 | 184.3 | 41.8 |

Against the bare-instruction ceilings measured on this card model at the same cap
(`../probe/hip/iprobe.hip`: 140.6 for s8, 281.6 for s4): 54% and 49% sustained. Radiance records
80 (160 TFLOP/s) for its int8 prefill tile at a 300 W cap. s4 x s4 is 1.8x s8 x s8 in the full
kernel; the 8-bit integer product is 1.6 to 4x rocBLAS fp16.

Whole requests, d1-2B w8a8, `gds serve`, client wall time, minimum of 3 rounds, the same eight
evaluation requests sent alternately to this backend and to the live Glint SYCL server on an Arc Pro
B50 (a shared card); llama.cpp Q8_0 on the B50 from `../sycl/README.md`:

| input tokens | Glint HIP, R9700 | Glint SYCL, B50 | llama.cpp Q8_0, B50 |
|---|---|---|---|
| 109 | 10 ms | 28 ms | 53 ms |
| 367 | 18 ms | 46 ms | 80 ms |
| 601 | 25 ms | 70 ms | |
| 888 | 33 ms | 88 ms | |
| 1,248 | 44 ms | 137 ms | |
| 2,346 | 75 ms | 266 ms | 466 ms |
| 8,021 | 285 ms | 1,495 ms | |
| 9,288 | 330 ms | 1,882 ms | 2,774 ms |

The whole evaluation set (639 requests, 894,837 tokens) takes 33.5 s of device time with the
8-bit build, 31.4 s with mixB, 26.1 s with the fully 4-bit build.

Where a request's time goes (`profile=1`, so each stage is waited for; ms):

| input tokens | total | integer products | attention | attention prepare | quantizer | RMSNorm | SwiGLU | conv | other |
|---|---|---|---|---|---|---|---|---|---|
| 109 | 24 | 9.6 | 0.8 | 0.6 | 5.1 | 4.4 | 1.7 | 0.8 | 1.0 |
| 2,346 | 80 | 37.9 | 5.3 | 1.8 | 14.8 | 9.5 | 6.3 | 2.7 | 1.9 |
| 9,288 | 323 | 137.6 | 57.6 | 6.0 | 53.3 | 28.9 | 24.9 | 11.1 | 3.2 |

The products are 40 to 47% of a request. At long inputs the stages around them are bound by memory
traffic (each is a separate pass over buffers larger than the cache), so the next gains are fusing
the quantizer into the stage that feeds it and SwiGLU into the product's store, then attention.
At short inputs the floor is about 700 kernel launches a request.

## Proven

- Integer sums: 142 of 142 products of the golden vectors bit-exact (60,963,840 sums), random
  shapes off the tile sizes exact at both widths, and every product of the w4a4, mixA and mixB
  files exact against a CPU sum on the device's own codes.
- `backend_conformance`: 8 of 8. `gds check --golden`: PASS (sums 142 of 142; quantizer at most
  0.56% of an input's codes differ from the golden codes, none by more than one step).
- `gds check --requests` on all 639 evaluation requests (3,333 answers) against the Python
  simulation of the same file:

  | build | mean | p99 | max | decisions changed | verdict |
  |---|---|---|---|---|---|
  | w8a8 | 0.0054 | 0.030 | 0.081 | 11 (0.33%) | PASS |
  | mixB | 0.0091 | 0.049 | 0.117 | 33 (0.99%) | PASS |
  | mixA | 0.0187 | 0.101 | 0.242 | 57 (1.71%) | over the holds |
  | w4a4 | 0.0323 | 0.178 | 0.426 | 114 (3.42%) | over the holds |

  The CPU backend's figures for w8a8 are 0.0052 / 0.029 / 0.069.

Feature level 2 (no model file; 2026-12-25 on the same card):

- `backend_conformance`: 13 of 13, branched sequences included. `qwen35_graph` (a synthetic
  four-layer container through the family's graph): stages and blocks, branched, pass.
- `../sycl/tests/test_level2.cpp` (ABI only) against the CPU backend: all 18 cases pass, error about
  5e-4 of the reference rms (the fp16 inputs and outputs). Gated delta net at 16 key / 32 value
  heads of 128 x 128, whole call: 0.5 ms at 128 rows, 1.6 ms at 512, 6.6 ms at 2,048 (6.9 ms with a
  quarter of the rows in branches). Attention with 256-wide heads and a branch mask: 0.5 ms at
  1,000 rows.
- `gds check` on a four-layer random Decider-4B-shaped fixture (calibrated 8-bit), identical at
  the stage and block levels (2026-12-26): 26 of 26 products bit-exact; quantizer codes differ on at
  most 0.67% of an input, by one step, steps within 1.9e-4 (golden gate PASS). Inside the pass the
  share of differing codes grows from 0.49% at the first input to 12.6% after the first gated delta
  net and 35.0% on average over the 16 inputs (the float32 CPU backend: none differ). Its 215
  answers against the Python simulation: mean 0.0147, 99th percentile 0.085, largest 0.098, 6
  decisions changed, over the answer holds (0.012 / 0.07 / 2%) where the CPU backend gets 0.0045 /
  0.038 / 0.055. The float16 CUDA backend shows the same growth and the same answer distance on
  this fixture: a random model has no trained margin to absorb half-precision rounding. 70
  requests, 18,215 tokens, 0.5 s of device time.

Decider-4B itself (calibrated 8-bit build, 32 layers), 2026-12-26 on the same card, identical at
the stage and block levels:

- `gds check --golden`: PASS. 208 of 208 products bit-exact; quantizer codes differ on at most
  0.400% of an input, by one step, steps within 3.8e-4 (the float32 CPU backend: the same three
  figures). Load 9 s.
- `gds check --requests`, 204 real requests (178,326 tokens, 853 answers) against the float32 CPU
  backend's own answers: mean 0.0256, 99th percentile 0.112, largest 0.167, 27 decisions changed
  (3.2%). Over d1's holds (0.012 / 0.07 / 0.2 / 2%), inside the
  family's own (0.045 / 0.18 / 0.30 / 7%), set since.
  25.5 s of device time.
- `gds serve` at the block level answered noul, choice and score questions. Made-up states with
  three questions, client wall time, minimum of 3 rounds (Glint SYCL on an Arc Pro B50 from
  `../sycl/README.md`, measured there on a shared card):

  | input tokens | Glint HIP, R9700 | Glint SYCL, B50 |
  |---|---|---|
  | 161 | 35 ms | 176 ms |
  | 426 | 67 ms | 268 ms |
  | 946 | 129 ms | 263 ms |
  | 2,326 | 329 ms | 687 ms |
  | 7,966 | 1,160 ms | 4.6 s |

  Card memory at peak: 7.0 GiB (model about 5 GiB, plus request memory kept for reuse).

The equalised 8-bit build `decider-4b-w8a8e` (2026-12-26, same card model, block level, card
otherwise idle):

- `gds check --golden`: PASS. 208 of 208 products bit-exact; quantizer codes differ on at most
  0.567% of an input, by one step, steps within 2.8e-4; the golden answer 0.0070 away. Load 8.8 s.
- `gds check --requests`, the same 204 requests (853 answers):

  | against | mean | p99 | max | decisions changed | verdict |
  |---|---|---|---|---|---|
  | the Python integer simulation of the same file | 0.0135 | 0.062 | 0.096 | 18 (2.1%) | PASS on the family's holds (0.045 / 0.18 / 0.3 / 7%) |
  | the float32 model | 0.0131 | 0.056 | 0.081 | 16 (1.9%) | within the same holds |

  178,326 tokens in 24.5 s of device time (the plain build: 25.5 s).

## Strands Decider 2B and decider-2b (`strands`, `decider`, calibrated 8-bit builds, 2026-12-27)

The golden request of each is bit-exact on 156 of 156 products at the stage and block levels. Held-out requests, one at a time, against
each release's float32 model (`decider` at its calibrated yes/no temperature of 3.185); another service was loaded on the card.

| Model | Card | Tokens | Device time | Tokens a second | Median under 1,500 tokens | Mean difference | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|---|---|---|---|
| `strands` | Radeon AI PRO R9700, 210 W | 219,907 | 16.8 s | 13,076 | 55 ms | 0.0048 | 0.021 | 0.033 | 3 (0.4%) |
| `decider` | Radeon AI PRO R9700, 210 W | 219,829 | 17.4 s | 12,663 | 49 ms | 0.0057 | 0.031 | 0.041 | 1 (0.4%) |

## SenseNova-Decision-4B (`sensenova`, calibrated 8-bit build, 2026-12-26)

Full attention (`GLINT_FEATURE_FULL_ATTENTION`): a gated-attention block created with the set mask
attends over the whole chain, and is refused for any run context but one chain with one group.
On a Radeon AI PRO R9700 (210 W cap, card otherwise idle): `backend_conformance` 16 of 16 (the full-attention block held to its stages, told
apart from causal attention at this backend's own precision, and its three refusals),
`qwen35_graph` passes, and the real golden request is bit-exact on 208 of 208 products at
the stage and block levels. The 106 held-out requests (399 answers, 219,395 tokens, one request at a time) took
32.4 s of device time, 6,760 tokens a second, median 142 ms for a request under 1,500 tokens;
against the release's float32 model the answers are at mean 0.0105, 99th percentile 0.071, largest 0.092, 10 decisions changed. The whole-forward level is not implemented on this backend. `docs/sensenova.md` has every backend's row and why two correct runs differ by as much.
d1 (142 of 142) and Decider-4B (208 of 208) still pass their golden checks here.

## The shared Qwen3.5 trunk

On a Radeon AI PRO R9700, 2026-12-26: `backend_conformance` 17 of 17 and `qwen35_graph` 6 of 6, at stages and blocks. This backend
has no whole forward, so it lists neither `GLINT_FEATURE_GRAPH_POINTER_LAYERNORM` nor `GLINT_FEATURE_GRAPH_TAPS`; `strands` and `h2o`
run at the block level.

## Attention without Q/K norms (op bit 15, block kind 7)

`glint_attention_prepare_table` and `GLINT_BLOCK_PLAIN_ATTENTION`, for the `nemotron` family
(`docs/nemotron.md`): one block a row computes the row's angles once for all its heads
(`attn_prepare_table_kernel` in `ghk_float.h`; head_dim at most 512). Stages and blocks, as for
every family here.
Run on a Radeon AI PRO R9700, 2026-12-26: `backend_conformance` 21 of 21, `plain_attention` 3 of 3,
`nemotron_graph` at stages and blocks, and the small calibrated 8-bit nemotron model bit-exact on 21 of 21
products. No file of the real model exists yet, so its accuracy and speed here are unknown.

## 4-bit weights under 8-bit activations

RDNA4 has no s4 x s8 instruction. The weight stays packed (`relay_kernel` re-pairs its nibbles once, in place), a mask or a shift in
the kernel moves the codes to the upper halves of bytes, the iu8 instruction sums 16 times the value and the end divides by 16.
`w4a8=wide` widens at upload instead. R9700 at 210 W, 7,680 x 2,048, x10^12 multiply-accumulates a second, 2026-12-27:

| Tokens | w8a8 | w4a8 packed | w4a8 wide | w4a4 | fp8 | mxfp4 |
|---|---|---|---|---|---|---|
| 128 | 65.7 | 53.9 | 63.9 | 93.9 | 65.5 | 64.2 |
| 1,024 | 81.5 | 87.9 | 81.7 | 139.3 | 79.7 | 83.3 |
| 4,096 | 83.8 | 89.8 | 84.4 | 147.4 | 81.5 | 85.5 |

Packed is the default: half the memory, and faster except on short inputs.

## Float codes (fp8, mxfp8, mxfp4, nvfp4)

`GLINT_FEATURE_FLOAT_CODES`. E4M3 bytes on both sides through `v_wmma_f32_16x16x16_fp8_fp8`, float32 accumulators, in the int8
kernel's tiling (`Op::e4m3`, `ghk_gemm.h`). mxfp4 and fp4 weights become E4M3 bytes at upload, exactly (`../glint_float8.h`);
gfx1201 has no 4-bit float instruction and no block-scale one (the assembler refuses both). mxfp8 does too where a row's
blocks fit E4M3 together; otherwise the kernel applies a power of two for every 32 inputs in registers (`Op::e4m3b`). That ran on an R9700 on
2026-12-28: the conformance sums, and all 28 products of a tiny laya file whose block scales lie up to 20 octaves apart. An E2M1 value times an E4M3 scale has more digits than an E4M3 code, so nvfp4, weights and activations,
is held as float16 and multiplied with `v_wmma_f32_16x16x16_f16` (`Op::f16`). The
vLLM plugin for this card (vllm_r9700_mod, Apache-2.0) was read for the approach; no code was copied.
Run on an R9700, 2026-12-27: every format's products agree with an exact sum, to float32's precision (`backend_conformance`), and
laya's fp8, mxfp4 and nvfp4 builds agree with the CPU reference in all 148 products (`docs/results/laya.json`).

**`inputs=float16`** (an option, off by default) leaves the inputs of a float build unrounded: `x / step` stays float16 instead of becoming
FP8 or NVFP4 codes. The files are the same. `glint_codes_read` and `glint_codes_write` then refuse, so golden checks need the default.
Every product is then the float16 one and the weights are held as float16, so the native FP8 product is not used. One R9700, 2026-12-28, about
220,000 tokens, two runs each, as shipped / with `inputs=float16`:

| Model and build | Device time | Card memory at peak | Answers changed against float32 |
|---|---|---|---|
| Intern-Decision-0.8B fp8 | 14.1 / 14.9 s | 2,656 / 3,358 MiB | 17 / 4 of 264 |
| Intern-Decision-0.8B nvfp4 | 14.2 / 14.9 s | 2,870 / 3,358 MiB | 17 / 4 of 264 |
| Strands Decider 2B fp8 | 16.7 / 19.2 s | 3,104 / 4,643 MiB | 8 / 2 of 699 |
| Strands Decider 2B nvfp4 | 17.4 / 19.3 s | 3,651 / 4,643 MiB | 11 / 2 of 699 |

## Pictures and video (ABI feature level 3)

`../glint_vision_gpu.h` (shared with the CUDA backend): the six vision operations and float32
buffers (`glint_buffer_alloc_f32`), in which the host runs d1's vision tower; float16 buffers do
not hold it to the float model (`docs/multimodal.md` section 9.1). `glint_linear`,
`glint_linear_bias`, `glint_rmsnorm`, `glint_add`, `glint_swiglu` and set-mask `glint_attention`
take float32 buffers; every other function refuses one. The float32 product is a tiled kernel;
attention is that product twice a head around a softmax kernel, its scores in request memory
(at most 256 MiB at a time). `profile=1` prints the stages run after the last head when the device
closes, so a tower alone is profiled too.

On the R9700, d1-2b w8a8, 44 requests with media (14,587 feature rows, 27,433 tokens):

| | |
|---|---|
| features against the float model (held to 1e-3 relative) | mean 8.3e-6, worst 1.9e-5 |
| answers against the float model, 352 | mean 0.0040, 99th percentile 0.024, largest 0.035, 1 decision changed |
| time in the tower | 10.2 s (CPU backend, 10 threads: 369 s) |
| the whole set | 12.0 s of device time (CPU: 558 s) |
| card memory of the process | 3.47 GiB at peak over the set; the text sample with its long prompts peaks higher, at 4.88 GiB |

Text is where it was: the golden check is bit-exact on 142 of 142 products with the vision weights
loaded.

Not written: the whole forward, with or without features. The scaled fp16 store differs from `fp16(float(sum) * (scale * step))` by one
fp16 step on 0.006% of values (never more).

## Audio encoder (operation bits 19 and 20, flag bit 10)

What d1-Omni-2B's audio encoder needs (`docs/d1-omni.md`), in `../glint_vision_gpu.h`, shared with CUDA:
`glint_conv2d_depthwise`, `glint_silu`, and `glint_conv_gate`, `glint_attention_prepare` and window-mask `glint_attention` on float32
buffers. One thread a value, or a head vector; the attention streams its softmax over the window's keys in registers (heads of at
most 256 values), which is meant for a window of 32 and not for a long one.

Run on an R9700 with the real encoder: `docs/d1-omni.md`.

## Towers of the other families (operation bits 21 and 22)

`glint_gelu_tanh` and `glint_attention_prepare_axes` (`../glint_vision_gpu.h`), for the vision towers and picture positions of the
Qwen3.5, Qwen3-VL and SigLIP2 models. Run on an R9700, 2026-12-27: `backend_conformance` 29 of 29, eight families' towers within 2e-4 of the
float model, and the picture answers in `docs/multimodal.md`.

## Encoder section (feature level 4)

What the `laya` family needs (`docs/laya.md`): `glint_activate` (`../glint_vision_gpu.h`), the near mask (a window each way inside a
row's own sequence) and `glint_attention_prepare_rope` without norms, plus the encoder block kinds from
`../glint_encoder.h`, which is the code the CPU backend runs and its tests cover. The scorer graph returns -1 here.

Run on a Radeon AI PRO R9700, 2026-12-26: `backend_conformance` 21 of 21, `laya_graph` 2 of 2 at stages and blocks, one question at a
time and packed. Golden sums: 28 of 28 on the small 8-bit model, and 148 of 148 on a smoke build of the real one (six short
calibration requests: a proof of the shapes, not of the accuracy). The small full 4-bit build is bit-exact too (28 of 28). The attention and rotary kernels
were edited for this: the older families' golden checks still pass, and their small models' answers are bit for bit what they
were before.
