# Glint Vulkan backend

`libglint_vulkan.so`: the Glint backend ABI (`../glint_backend.h`, ABI 1, feature level 4) on
Vulkan compute shaders. One library runs on Intel, AMD and NVIDIA cards; which kernels it uses
is decided from what the driver reports, never from the vendor's name.

It runs the calibrated integer builds (d1q, int8 x int8 with exact int32 sums) at the stages,
blocks and whole-forward levels, keeps every tensor of a request on the card, and reuses its
buffers from one request to the next. It also takes the small-float formats: their products
are right on test data on three cards, and no model has run in them ("Float codes").

Nothing here is specific to a model: shapes and layer kinds arrive through the ABI.

## What the drivers expose (probe: `../probe/vulkan/`)

Measured in the `gds-vulkan-dev` container (Mesa 26.2.4 for Intel and AMD, NVIDIA 610.57).

| | Intel Arc Pro B50 (ANV) | AMD Radeon AI PRO R9700 (RADV) | NVIDIA RTX 4090 |
|---|---|---|---|
| `shaderInt8`, `shaderFloat16`, 8/16-bit storage | yes | yes | yes |
| `VK_KHR_shader_integer_dot_product` | yes; 4x8 packed "accelerated", 8-bit vector form not | yes; both "accelerated" | yes; 4x8 packed "accelerated", vector form not |
| `VK_KHR_cooperative_matrix` s8 x s8 -> s32 | 8 x 16, K 32 | 16 x 16, K 16 | 16 x 16 and 16 x 8, K 32 |
| ... f16 x f16 -> f32 | 8 x 16, K 16 | 16 x 16, K 16 | 16 x 16, 16 x 8 (K 16), 16 x 8 (K 8) |
| `VK_EXT_shader_float8` (E4M3 / E5M2 types) | **not exposed** | yes, also as cooperative matrices (f8 x f8 -> f32, 16 x 16 x 16) | yes, also as cooperative matrices (f8 x f8 -> f16 / f32, 16 x 16 x 32) |
| `VK_KHR_shader_bfloat16` | yes | yes | yes |
| subgroup sizes | 16 to 32 | 32 to 64 | 32 |

Vulkan does have 8-bit float types: `VK_EXT_shader_float8` (Vulkan headers 1.4.341; GLSL
`GL_EXT_float_e4m3` / `GL_EXT_float_e5m2`) adds `float8` E4M3 and E5M2 scalars, vectors and
cooperative-matrix components. Whether a card has them is the driver's choice: on this machine
AMD's and NVIDIA's drivers do, Intel's does not. Where they exist as cooperative matrices, both
operands must be 8-bit floats; none of the three drivers lists an f8 x f16 product.

Every integer route was checked against a CPU reference on random int8 data, all sums compared
(the probe prints `exact (n of n sums)`), and timed. Rates in 10^12 multiply-accumulates per
second (the Arc Pro B50 shared with another server; shape 1,024 x 7,680 x 2,048 for the
best routes, 256 x 1,920 x 2,048 for the others):

| route | B50 | R9700 | RTX 4090 |
|---|---|---|---|
| plain int8 arithmetic, 4 x 2 outputs per invocation | 0.55 | 0.69 | 1.8 |
| `OpSDot` on 8-bit vectors | 0.86 | 2.4 | 1.9 |
| `OpSDot` 4x8 packed, 4 x 4 block | 3.2 to 3.6 | 3.5 | 7.6 |
| `OpSDotAccSat` 4x8 packed (exact here: no sum saturates) | 3.0 | 2.5 | 3.7 |
| cooperative matrix, operands bound as bytes, 4 x 2 tiles | 3.7 to 4.0 | 25 | 16.8 |
| cooperative matrix, operands bound as 32-bit words, 4 x 2 tiles | **11.1 to 11.9** | not measured | 16.8 |
| cooperative matrix, 4 x 4 tiles (bytes) | not measured | **44** | **18.3** |
| float16 x float16 -> float32 cooperative matrix, 4 x 2 tiles | 3.3 (bit-equal to the reference) | not measured | 13.1 (bit-equal) |
| E4M3 bytes through a lookup, float32 products, plain | 0.58 (5e-6 of the result rms) | 2.4 | 2.0 |

For comparison on the B50: the SYCL backend's hand-written `dpas` kernel does 28 to 35 x10^12.

Found while probing:

- **Intel's driver loads a cooperative matrix one byte at a time** when the buffer is declared
  `int8_t[]` (48 load messages per `dpas`, seen in the generated code with `INTEL_DEBUG=cs`).
  Declaring the same bytes as `uint[]` and giving offsets and strides in words makes it fetch
  whole words: 3 times the rate. The stride of `coopMatLoad` counts elements of the declared
  array type, which is what makes this legal. All three drivers accept it.
- A work group is one subgroup; four row tiles by two output tiles per group is best on Intel's
  8 x 16 tile (the registers run out beyond that), four by four on 16 x 16 tiles.
- The accumulator tiles are stored to shared memory and scaled there, so the int32 sums never
  touch a buffer.

## How a request runs

| stage | kernel |
|---|---|
| quantizer | `rmsnorm.comp -DROWSTEP` (step = alpha x rms), `quant.comp` (sign flips, Hadamard per 128, round half to even, clamp; 16 codes per invocation) |
| integer product | `gemm_cm.comp` (cooperative matrix; tiles and block from the driver's list), else `gemm_dot.comp` (4x8 packed dot product), else the same file `-DPLAIN`; the epilogue multiplies by step x scale and stores float16 |
| norms, SwiGLU, convolution, small linears | one shader each, float32 arithmetic on float16 storage |
| attention | head norm + rotary (`headnorm.comp`, `rope.comp` / `rope2.comp`), scores and values as float16 cooperative-matrix products with float32 sums (`attn_qk_cm.comp`, `attn_pv_cm.comp`) around `softmax.comp`; plain forms where there is no float16 cooperative matrix |
| gated delta net (level 2) | `gdn_conv.comp`, `gdn_step.comp` (the recurrence in float32: one invocation per state column, rows in order, state carried between launches), `gdn_norm.comp` |
| answer read | `linear.comp -DHEAD`, or the pointer head (two biased linears on the card, the dot products on the host) |

Float storage is float16 (`float=32` for float32); sums, norms, softmax and the delta-net
state are float32. Uploads are copied into a staging buffer first (never mapped from the
caller's memory); ids and group lists go through a small host-visible arena.

Feature level 2 is implemented in full: `glint_get_features` reports every stage operation,
both new block kinds, pre-norm blocks, the pointer graph and branched sequences (the delta net
runs the state's rows, keeps its state matrix, and starts every branch from a copy of it;
`branch=0` reports single chains only). The delta-net recurrence takes 6.6 microseconds a row
on the B50 at 16 / 32 heads of 128 x 128 (7.6 on the R9700, 5.1 on the RTX 4090;
`test/gdn_time.cpp`, checked against the plain recurrence on the CPU).

## Attention without Q/K norms (op bit 15, block kind 7)

`glint_attention_prepare_table` and `GLINT_BLOCK_PLAIN_ATTENTION`, for the `nemotron` family
(`docs/nemotron.md`): `rope3.comp` reads a host-made table of cos, sin and the query factor by position.
Stages, blocks and the whole forward.
Run on an Arc Pro B70, a Radeon AI PRO R9700 and an RTX 4090, 2026-12-26: `backend_conformance` 21 of 21, `plain_attention` 3 of 3,
`nemotron_graph` at stages, blocks and whole forward, and the small calibrated 8-bit nemotron model bit-exact on 21 of 21
products. No file of the real model exists yet, so its accuracy and speed here are unknown.

## Pictures and video (ABI feature level 3)

The six vision operations and float32 buffers (`glint_buffer_alloc_f32`), in which the host runs
d1's vision tower; float16 buffers do not hold it to the float model (`docs/multimodal.md`
section 9.1).

| stage | kernel |
|---|---|
| linear, linear with bias over float32 buffers | `gemm32.comp -DWH`: a work group of 256 owns 64 rows by 64 outputs, K through shared memory 32 at a time; the weights stay float16 and are widened as they are loaded |
| attention over float32 buffers (set mask, no gate) | a head at a time: `gemm32.comp` (scores of a range of query rows against every key, at most `attn_mb` of them), `softmax32.comp` in place, `gemm32.comp` again (the weighted sum of the values) |
| RMSNorm, add, SwiGLU over float32 buffers | the float32 builds of `rmsnorm.comp`, `ew.comp`, `swiglu.comp` |
| the six level-3 stages | `scatter.comp` (also float32 rows into float16 ones), `layernorm.comp`, `gelu.comp`, `conv2d.comp`, `axial.comp`; a merge of rows is a buffer copy |

On a float16 device a tensor of up to 131,072 values (norm weights, biases, kernels) is also kept
in float32: the stages over float32 buffers read that copy. Every other function refuses a float32
buffer. No whole forward with features: requests with media are driven at the block level.

`d1-2b-w8a8`, 44 requests with media (14,587 feature rows, 27,433 tokens), against the float
model's features and answers; the CPU backend takes 369 s in the tower and 558 s for the set:

| | Arc Pro B70 | R9700 | RTX 4090 |
|---|---|---|---|
| `backend_conformance` (16 tests, level 3 and float32 buffers included) | pass, also with `float=32` | pass, also with `float=32` | pass, also with `float=32` |
| features (held to 1e-3 relative) | mean 8.7e-6, worst 1.8e-5 | mean 8.6e-6, worst 1.8e-5 | mean 9.2e-6, worst 1.7e-5 |
| answers, 352 | mean 0.0045, p99 0.022, max 0.043; 2 changed | mean 0.0047, p99 0.023, max 0.035; 3 changed | mean 0.0046, p99 0.021, max 0.045; 1 changed |
| time in the tower | 10.9 s | 11.8 s | 6.3 s |
| the whole set, device time | 14.4 s | 14.8 s | 9.6 s |
| card memory of the process, peak | 2.99 GiB (text sample: 2.26 GiB) | 2.95 GiB (2.99 GiB) | 3.01 GiB (3.05 GiB) |
| golden (a) with the vision weights loaded | 142 of 142 bit-exact | 142 of 142 bit-exact | 142 of 142 bit-exact |

## Proofs

`d1-2b-w8a8` on each card. "golden" is `gds check --golden`: part (a) all 142 GEMMs compared
bit for bit with the CPU simulation's integer sums. "answers" is `gds check --requests` against
the CPU simulation's answers, largest probability difference per question.

| | Arc Pro B50 | R9700 | RTX 4090 |
|---|---|---|---|
| `backend_conformance` (13 tests, level 2 included) | pass, also with `float=32`, `gemm=dot;attention=plain`, `gemm=plain` | pass (same modes) | pass (same modes) |
| `qwen35_graph` (stages, blocks, graph) | pass, branched and single chains | pass, single chains (the branched form was written after this card's window) | pass, branched |
| golden (a) | 142 of 142 bit-exact | 142 of 142 bit-exact | 142 of 142 bit-exact |
| golden (b) quantizer | 0.56% of codes differ by 1 step at most (float16 input) | same | same |
| answers, 639 requests / 3,333 answers | mean 0.0056, p99 0.029, max 0.083; 16 decisions changed (0.48%): PASS | mean 0.0056, p99 0.031, max 0.112; 13 changed (0.39%): PASS | mean 0.0056, p99 0.032, max 0.078; 12 changed (0.36%): PASS |
| `gds serve` | 42 requests x 3 rounds answered | 42 requests x 3 rounds answered | 42 requests x 3 rounds answered |

For scale: the SYCL backend on the same 42-request sample is at mean 0.0044 / max 0.032 from
the same reference, the Vulkan backend at 0.0044 / 0.029 (served, B50); the reference itself is
0.0040 / 0.026 from the float32 model. HIP's full run: mean 0.0054, 11 changed of 3,333.

### Decider-4B (feature level 2)

The calibrated 8-bit build `decider-4b-w8a8` (32 layers, 208 GEMMs, 4.9 GB), `gds check` and
`gds serve`:

| | Arc Pro B50 | R9700 | RTX 4090 |
|---|---|---|---|
| golden (a), at stages, blocks and graph | 208 of 208 bit-exact | 208 of 208 bit-exact | 208 of 208 bit-exact |
| golden (b) quantizer | at most 0.40% of an input's codes differ, by 1 step; steps within 3.8e-4 | same | same |
| answers, 204 requests / 853 answers, against the float32 CPU backend | mean 0.0250, p99 0.103, max 0.160; 32 decisions changed (3.8%) | mean 0.0251, p99 0.101, max 0.147; 27 changed (3.2%) | mean 0.0249, p99 0.097, max 0.145; 27 changed (3.2%) |
| `gds serve` | answers noul, choice and score | same | same |

The answer figures are over the holds set for d1, and that is the model, not the backend: on
the R9700 the same run with `float=32` is at mean 0.0242 / max 0.134 from the CPU, the float16
and float32 runs of this backend are 0.0253 / 0.131 from each other, and the B50 and R9700
runs 0.0246 / 0.132 from each other. Any two correct runs of this model at 8 bits differ by
about that much, and the family's own holds, set since (0.045 / 0.18 / 0.30 / 7%), allow for it.

The equalised build `decider-4b-w8a8e` on the RTX 4090 (2026-12-26; the other cards are in
their own rows when run). The embedding server was running on the card beside the checks, so
the times are not clean.

| | RTX 4090, `w8a8e` |
|---|---|
| golden (a), at stages, blocks and graph | 208 of 208 bit-exact |
| golden (b) quantizer | at most 0.567% of an input's codes differ, by 1 step; steps within 2.8e-4; PASS at each level |
| answers, 204 requests / 853 answers, against the Python integer simulation of the same file | mean 0.0134, p99 0.055, max 0.073; 18 decisions changed (2.1%) |
| the same answers against the float32 model | mean 0.0133, p99 0.061, max 0.105; 18 changed (2.1%) |
| `gds check` verdict under the family's holds (mean 0.045 / p99 0.18 / max 0.3 / 7%) | PASS |
| device time, graph level, 178,326 tokens | 55.1 s (the plain build: 74.7 s); load 5.8 to 6.7 s |

The equalised build `decider-4b-w8a8e` on the R9700 (2026-12-26, block level, card otherwise
idle):

| | R9700, `w8a8e` |
|---|---|
| golden (a) | 208 of 208 bit-exact |
| golden (b) quantizer | at most 0.567% of an input's codes differ, by 1 step; steps within 2.8e-4; PASS (the golden answer 0.0140 away) |
| answers, 204 requests / 853 answers, against the Python integer simulation of the same file | mean 0.0133, p99 0.055, max 0.062; 19 decisions changed (2.2%): PASS on the family's holds (0.045 / 0.18 / 0.3 / 7%) |
| the same answers against the float32 model | mean 0.0141, p99 0.061, max 0.082; 23 changed (2.7%) |
| time | load 5.9 s; 178,326 tokens in 63.6 s of device time (HIP on the same card, same hour: 24.5 s) |

The equalised 8-bit build `decider-4b-w8a8e` on an Arc Pro B70 (2026-12-26; this model's first
run on that card, block level, another server on the card throughout, so the times are
not clean):

| | Arc Pro B70 |
|---|---|
| golden (a) | 208 of 208 bit-exact |
| golden (b) quantizer | at most 0.567% of an input's codes differ, by 1 step; steps within 2.8e-4; PASS (the golden answer 0.0036 away) |
| answers, 204 requests / 853 answers, against the build's Python integer simulation | mean 0.0133, p99 0.056, max 0.085; 18 decisions changed (2.1%): PASS on the family's holds (0.045 / 0.18 / 0.3 / 7%) |
| the same answers against the float32 model | mean 0.0134, p99 0.058, max 0.111; 14 decisions changed (1.6%) |
| time | load 5.5-6.0 s; 178,326 tokens in 60.7 s of device time (SYCL on the same card, same hour: 34.6 s) |
| card memory of the process | 5.0 GiB at peak |

Made-up states with three questions (noul, choice, score), client wall time, minimum of 3
rounds; the B50 with another server on it:

| tokens | Vulkan, B50 | SYCL, B50 | Vulkan, R9700 | Vulkan, RTX 4090 | CUDA, RTX 4090 |
|---|---|---|---|---|---|
| 150 | 132 ms | 176 | 64 | 71 | 25 |
| 410 | 264 | 268 | 153 | 134 | 45 |
| 920 | 541 | 263 | 322 | 267 | 90 |
| 2,230 | 1,318 | 687 | 764 | 667 | 213 |
| 7,780 | 5,177 | 4,600 | 2,737 | 2,634 | 868 |

(The SYCL and CUDA columns are those backends' own measurements at about the same sizes.)
Where the time goes at 2,230 tokens: on the B50 44% integer products, 28% delta net, the rest
norms, quantizers and the float products; on the R9700 54% delta net, 34% integer products.
The delta-net recurrence runs row by row and is the first thing to rewrite (in chunks, as
matrix products) for this family.

Before the model there was a 4-layer random-weight fixture in the release's layout. `gds check` on it, at the stages, blocks and graph levels with
the same result at each:

| | Arc Pro B50 | R9700 | RTX 4090 |
|---|---|---|---|
| golden (a) | 26 of 26 bit-exact | 26 of 26 bit-exact | 26 of 26 bit-exact |
| golden (b) quantizer | at most 0.68% of an input's codes differ, by 1 step | same | same |
| answers (70 requests / 215 answers), float16 buffers | mean 0.0141, max 0.118, 4 changed: over the hold | mean 0.0147, max 0.112, 3 changed: over the hold | mean 0.0142, max 0.132, 6 changed: over the hold |
| answers, `float=32` | mean 0.0040, max 0.053, 1 changed: PASS | mean 0.0037, max 0.053, 0 changed: PASS | mean 0.0036, max 0.034, 1 changed: PASS |

The float16 miss is the fixture, not a defect: the HIP and CUDA backends miss it by the same
amount, and with float32 buffers this backend meets the CPU's own figure (0.0045 / 0.055).
No single buffer is responsible. With float32 buffers and one class rounded to float16 in
place (`round16=`), the residual stream alone gives mean 0.0121, the block-input norm alone
0.0147, the integer-product outputs alone 0.0131, the block output alone 0.0115, all four
0.0133; keeping only the residual stream in float32 (`residual=32`) gives 0.0131. A random
model spreads any 1e-3 perturbation the same way, wherever it enters.

## Speed

Client wall time per request, minimum of 3 rounds, the same 42 evaluation requests in token
order. On the B50 the requests alternate between this backend's server and a Glint SYCL server
(same card, same model file) that had other work, so both columns carry that noise.

| tokens | Vulkan, B50 | SYCL, B50 | llama.cpp Q8_0, B50 (from the SYCL README) | Vulkan, R9700 | HIP, R9700 | Vulkan, RTX 4090 |
|---|---|---|---|---|---|---|
| 109 | 33 ms | 31 | 53 | 16 | 10 | 29 (23 at 119) |
| 367 | 65 | 46 | 80 | 29 | | 36 |
| 601 | 101 | 73 | 111 | 45 | | 50 |
| 888 | 155 | 92 | 158 | 61 | | 72 |
| 1,248 | 216 | 138 | 228 | 84 | | 108 |
| 2,346 | 432 | 267 | 466 | 158 | 75 | 210 |
| 8,021 | 1,918 | 1,447 | 2,525 | 674 | | 958 |
| 9,288 | 2,375 | 1,823 | 2,774 | 818 | 330 | 1,286 |
| sum of the 42 | 8.4 s | 6.0 s | | 3.2 s | | 4.3 s |

On the B50 the Vulkan backend is 0.6 to 1.1 times the SYCL backend's speed and ahead of
llama.cpp's Q8_0 at every size. The gap to SYCL is the integer product: 11 to 17 x10^12
multiply-accumulates per second through the driver's cooperative matrix against 28 to 35 from
the hand-written kernel. Card memory for the longest request: about 2.7 GiB.

The R9700 and RTX 4090 columns are this backend as it stands, tuned on neither card beyond the
choice of tile block: HIP's own kernel is 1.5 to 2.5 times faster on the R9700, and the RTX
4090 is held back by this driver's cooperative-matrix rate (18 x10^12 against 44 on the R9700).
With less than about 3 GiB free on a card, requests of several thousand tokens fail with a
clean out-of-memory error and the server keeps serving (seen on the RTX 4090 at 2.2 GiB free).

## Whole forward: pointer head behind a layer norm, hidden-state taps

`glint_graph_create_pointer_layernorm` (feature bit 6, `strands`) and `glint_graph_run_taps` (bit 7, `h2o`). On an Arc Pro B70, a
Radeon AI PRO R9700 and an RTX 4090, 2026-12-26: `backend_conformance` 17 of 17, `qwen35_graph` 6 of 6 at all three levels.

## Strands Decider 2B and decider-2b (`strands`, `decider`, calibrated 8-bit builds, 2026-12-27)

The golden request of each is bit-exact on 156 of 156 products at the stage, block and whole-forward levels on each card. Held-out requests, one at a time, against
each release's float32 model (`decider` at its calibrated yes/no temperature of 3.185); another service was loaded on the card.

| Model | Card | Tokens | Device time | Tokens a second | Median under 1,500 tokens | Mean difference | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|---|---|---|---|
| `strands` | Arc Pro B70 | 219,907 | 37.2 s | 5,917 | 118 ms | 0.0048 | 0.022 | 0.032 | 3 (0.4%) |
| `strands` | Radeon AI PRO R9700, 210 W | 219,907 | 41.8 s | 5,267 | 132 ms | 0.0048 | 0.021 | 0.032 | 6 (0.9%) |
| `strands` | RTX 4090, 150 W | 219,907 | 33.7 s | 6,534 | 108 ms | 0.0051 | 0.021 | 0.035 | 9 (1.3%) |
| `decider` | Arc Pro B70 | 219,829 | 39.3 s | 5,590 | 108 ms | 0.0058 | 0.026 | 0.041 | 3 (1.2%) |
| `decider` | Radeon AI PRO R9700, 210 W | 219,829 | 42.0 s | 5,233 | 119 ms | 0.0056 | 0.028 | 0.056 | 0 (0.0%) |
| `decider` | RTX 4090, 150 W | 219,829 | 35.0 s | 6,275 | 96 ms | 0.0056 | 0.027 | 0.043 | 1 (0.4%) |

## SenseNova-Decision-4B (`sensenova`, calibrated 8-bit build, 2026-12-26)

Full attention (`GLINT_FEATURE_FULL_ATTENTION`): a gated-attention block created with the set mask
attends over the whole chain, and is refused for any run context but one chain with one group.
On an Arc Pro B70, a Radeon AI PRO R9700 and an RTX 4090: `backend_conformance` 16 of 16 (the full-attention block held to its stages, told
apart from causal attention at this backend's own precision, and its three refusals),
`qwen35_graph` passes, and the real golden request is bit-exact on 208 of 208 products at
the stage, block and whole-forward levels on each. The 106 held-out requests (399 answers, 219,395 tokens, one request at a time) took
76.6, 80.0 and 71.6 s of device time, 2,860, 2,740 and 3,070 tokens a second, median 336, 357 and 331 ms for a request under 1,500 tokens;
against the release's float32 model the answers are at mean 0.0099 / 0.0101 / 0.0104, 99th percentile 0.062 / 0.075 / 0.063, largest 0.082 / 0.100 / 0.080, with 6 / 6 / 8 decisions changed. `docs/sensenova.md` has every backend's row and why two correct runs differ by as much.
d1 (142 of 142) and Decider-4B (208 of 208) still pass their golden checks here.

## Float codes (fp8, mxfp8, mxfp4, nvfp4)

`GLINT_FEATURE_FLOAT_CODES`: E4M3 activation codes (`shaders/quant_e4m3.comp`: the row's largest magnitude to 448, no
rotation) times a float weight, float32 sums. The weight is widened once, at upload, to the narrowest type that holds every
value exactly (`../glint_float8.h`); a weight that no type holds is refused. Three routes, `fp8=auto|native|half|plain`:

| Route | Where | Operands | Weight formats |
|---|---|---|---|
| `native` | a driver that lists E4M3 x E4M3 -> float32 cooperative matrices (`VK_EXT_shader_float8`: AMD's; NVIDIA's on request, its instruction being less exact) | bytes on both sides, `gemm_cm.comp -DE4M3` | fp8, mxfp8, mxfp4, fp4; a weight that does not fit E4M3 (mxfp8 blocks far apart, E5M2) is held as float16 and the activations widened for it (`e4m3_half.comp`; run on a software device only) |
| `half` | float16 cooperative matrices (Intel, NVIDIA) | float16 on both sides, `gemm_cm.comp -DHALF` | all six, nvfp4 and E5M2 too |
| `plain` | any device | float16 storage, float32 arithmetic, `gemm_dot.comp -DHALF` | all six |

**State.** Run on the B70 (`half`), the R9700 and the RTX 4090 (`native`), 2026-12-27: every format's products agree with an exact sum, on the
4090 as closely as its instruction allows (`docs/builds-matrix.md`). On all three cards the tiny models' float goldens pass too. No float build of a real model has run on Vulkan. On Mesa's software
device (llvmpipe) `backend_conformance` passes on `half`, on `plain` and with `float=32`.

mxfp8 files whose block scales lie too far apart for one E4M3 row (a tiny laya file, up to 20 octaves) gave all 28 products right on an
R9700 and an RTX 4090 on 2026-12-28; on Xe2 that has not run.

An earlier form multiplied E4M3 weights by *float16 activations*, decoding the bytes in the shader. Its rates, x10^12
multiply-accumulates a second at 1,024 x 7,680 x 2,048: 2.0 on the B50, 15.4 on the R9700, 3.0 on the RTX 4090 (int8: 11 to
17, 44, 18). On d1-2B's 639 requests it was slightly behind int8 in accuracy too (mean 0.0055 / 99th percentile 0.033 /
largest 0.081 against 0.0049 / 0.029 / 0.059). It is gone: both operands as 8-bit floats is what the hardware multiplies.

## Options

`key=value;key=value` in `--backend-opt`:

| option | meaning |
|---|---|
| `pci=dddd:bb:dd.f`, `device=N` | which card (PCI address, or index in the driver's list) |
| `cpu=1` | allow a software device (llvmpipe), for tests |
| `float=16\|32` | buffer storage |
| `gemm=auto\|coop\|dot\|plain` | integer product route |
| `attention=auto\|coop\|plain` | attention products |
| `tiles=auto\|4x4\|4x2`, `subgroup=N` | cooperative-matrix tiles per work group, subgroup size |
| `fp8=auto\|native\|half\|plain` | the route of the product of float codes |
| `branch=0` | report single chains only |
| `residual=32` | whole-forward level with float16 buffers: residual stream in float32 |
| `round16=MASK` | diagnostic, with `float=32`: round to float16 in place the residual stream (1), block-input norm (2), integer-product outputs (4), block output (8) |
| `split=N` | outputs per launch of a product (default 7680) |
| `attn_mb=N`, `gdn_rows=N` | attention score scratch per pass; rows per launch of the delta-net recurrence |
| `pool_mb=N`, `stage_mb=N` | idle request memory kept; staging buffer |
| `profile=1` | per-stage times on stderr (waits after every stage: slower) |

## Build and run

Everything runs in the `gds-vulkan-dev` image (`Dockerfile`; nothing is installed on the host).

    docker build -t gds-vulkan-dev .
    ./build.sh                                   # build/libglint_vulkan.so, build/gdn_time
    GDS_PCI=... GDS_GDS=.../gds GDS_MODEL=... GDS_RELEASE=... GDS_PORT=... ./serve.sh name

An NVIDIA card is passed through the NVIDIA container runtime instead of DRM nodes: set
`GDS_NVIDIA=<index>`; `nvidia_icd.json` points the Vulkan loader at the driver's headless
library (`libEGL_nvidia.so.0`; `libGLX_nvidia.so.0` does not load without an X server).

## Taken from elsewhere

- llama.cpp's Vulkan backend: that an int8 cooperative-matrix product exists at all
  (`mul_mmq.comp`, enabled there for AMD only), the `coopmat` declaration syntax, and the
  existence of `GL_EXT_float_e4m3`. No code was copied.
- The SYCL backend: the measuring method, and the arithmetic every backend must reproduce
  (`../cpu/glint_cpu.cpp` is the reference).
- Nothing from Oktin.

## Audio encoder (operation bits 19 and 20, flag bit 10)

What d1-Omni-2B's audio encoder needs (`docs/d1-omni.md`): `conv2d_depthwise.comp`, `silu.comp`, `attn_window32.comp` (a softmax
streamed over the window's keys, heads of at most 256 values), the float32 build of `conv.comp`, and `axial.comp -DROW0` for the text
rotation in float32 buffers. Run on the three cards with the real encoder: `docs/d1-omni.md`. On Mesa's llvmpipe, a software device (option `cpu=1`): `backend_conformance` 24 of
24, also with `float=32`; the real encoder on 41 requests within 6.2e-6 of the release.

## Towers of the other families (operation bits 21 and 22)

`glint_gelu_tanh` and `glint_attention_prepare_axes`. Run on a B70, an R9700 and an RTX 4090, 2026-12-27: `backend_conformance` passes, also
with `float=32`; eight families' towers within 2e-4 of the float model, and the picture answers in `docs/multimodal.md`.

## Encoder section (feature level 4)

What the `laya` family needs (`docs/laya.md`): `glint_activate` (`activate.comp`), the near mask (a window each way inside a
row's own sequence) and `glint_attention_prepare_rope` without norms, plus the encoder block kinds and the scorer graph from
`../glint_encoder.h`, which is the code the CPU backend runs and its tests cover.

Run on an Arc Pro B70, a Radeon AI PRO R9700 and an RTX 4090, 2026-12-26: `backend_conformance` 21 of 21, `laya_graph` 2 of 2 at stages, blocks and whole forward, one question at a
time and packed. Golden sums: 28 of 28 on the small 8-bit model, and 148 of 148 on a smoke build of the real one (six short
calibration requests: a proof of the shapes, not of the accuracy). The attention and rotary kernels
were edited for this: the older families' golden checks still pass, and their small models' answers are bit for bit what they
were before.
