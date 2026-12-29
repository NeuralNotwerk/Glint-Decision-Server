# Glint SYCL backend (Intel Xe2: Arc B-series, Arc Pro B50 / B60 / B70)

`libglint_sycl.so` implements `../glint_backend.h` at the stage and block levels with ESIMD
kernels for the Xe matrix engine (`dpas`).

| File | What |
|---|---|
| `gsk_gemm.hpp` | s8 x s8 and s4 x s4 products, whole-K int32 sums, fp16 scale on store; fp16 dpas comparison kernel |
| `gsk_quant.hpp` | sign flip, Hadamard-128, per-row rms, round half even, clamp, packed straight into dpas operands |
| `gsk_float.hpp`, `gsk_stage.hpp` | RMSNorm, SwiGLU, gated conv, RoPE, attention (two fp16 dpas products, streaming softmax), head |
| `gsk_level2.hpp` | ABI feature level 2: add, gate, linear with bias, partial RoPE by position, pointer head, gated delta net |
| `glint_sycl.cpp` | the C ABI: uploads, memory, stages, blocks |
| `tests/` | kernel tests against scalar references and golden vectors, stage tests against the CPU backend, benchmarks |

Build and run inside a oneAPI container (no host toolchain needed):

    ./build.sh lib test_stages                      # -> build/libglint_sycl.so, build/test_stages
    GDS_PCI=<pci address> ./run.sh t1 60 build/test_stages build/libglint_sycl.so <libglint_cpu.so>
    GDS_PCI=... GDS_GDS=<gds> GDS_MODEL=<model> GDS_RELEASE=<release dir> GDS_PORT=<port> ./serve.sh poc

Backend options (`--backend-opt "k=v;k=v"`): `device=<n>`, `w4a4=0` (hide the 4 x 4 pair) or `w4a4=1` (list it first; the default lists it after 8 x 8),
`w4a8=packed|wide` (4-bit weights under 8-bit activations multiplied as they are, the default, or widened to bytes at upload),
`inputs=codes|float16` (below), `gemm_cols=<n>`, `pool_mb=<n>`, `profile=1` (per-stage times on stderr, one line per request).

## Measured on an Arc Pro B50 (shared with another server during every run)

Product rate, 7,680 outputs x K 2,048, x10^9 multiply-accumulates per second:

| rows | oneDNN fp16 | oneDNN s8 | Glint s8 x s8 | Glint s4 x s4 |
|---|---|---|---|---|
| 128 | 18.1 | 37.3 | 35.8 | 82.6 |
| 1,024 | 27.0 | 36.6 | 30.6 | 63.8 |
| 4,096 | 27.6 | 35.7 | 29.4 | 58.1 |
| 12,500 | 26.0 | 35.6 | 28.4 | 56.9 |

Whole requests, d1-2B w8a8, against llama.cpp Q8_0 on the same card, same requests, alternating:

| input tokens | Glint SYCL | llama.cpp Q8_0 |
|---|---|---|
| 109 | 33 ms | 53 ms |
| 367 | 46 ms | 80 ms |
| 2,346 | 266 ms | 466 ms |
| 9,288 | 1,807 ms | 2,774 ms |

## Feature level 2 (gated delta net, gated attention, pre-norm, pointer head, branches)

Listed by `glint_get_features`: all six stage operations, `GLINT_MASK_BRANCH`, branched recurrences,
block kinds `GLINT_BLOCK_GDN` and `GLINT_BLOCK_GATED_ATTENTION`, `norm_out == NULL` in every block
kind, branched run contexts. Not implemented: the pointer graph (level 3 returns -1).

The gated delta net runs as the plain recurrence, not the chunked form. Each column of S is its own
recurrence over Dk floats, so one hardware thread owns 16 columns of one value head and keeps that
16 x Dk piece of S (float32) in 128 of the 256 registers for the whole sequence: one register per
key element, the columns across its lanes, five register operations per key element and row. The
state touches memory only at a branch point (written once after the state's last row, reloaded at
each branch's first row), so a branched sequence is one launch. The chunked form exists to make a
memory-resident S affordable; here it would add a triangular solve and save nothing. Key widths up
to 256 (8 columns per thread above 128); other widths are zero-padded to the next register layout.

Measured on the same B50, still shared, 16 key x 32 value heads of 128 x 128, one call
of `glint_gdn` (`tests/test_level2`, best of 3):

| rows | whole call | of which the recurrence |
|---|---|---|
| 128 | 0.3-0.4 ms | 0.2 ms |
| 512 | 1.0 ms | 0.8 ms |
| 2,048 | 4.1 ms | 3.4 ms |

About 2 us per row and layer, linear in the rows, the same for a branched sequence. Next: the
compiler emits five operations per key element where three suffice (decay kept as a running
factor), and the per-row loads could be shared by rows.

Proven for level 2: `backend_conformance` 13 of 13 (also with `w4a4=1`), `qwen35_graph` (stages
and blocks, branched), `test_level2` against the CPU backend at the shapes above and at every
register layout.

`gds check` on a four-layer random Decider-4B-shaped fixture (calibrated 8-bit), identical at the
stage and block levels (2026-12-26): 26 of 26 products bit-exact; quantizer codes differ on at most
0.670% of an input, by one step, steps within 1.9e-4 (golden gate PASS). Inside the pass the share
of differing codes grows from 0.49% at the first input to 12.7% after the first gated delta net,
66.7% at the worst input and 34.9% on average over the 16 (the float32 CPU backend: none differ;
the float16 HIP and CUDA backends: 12.6-13% and 35-36%, the same growth). Its 215 answers against
the Python simulation: mean 0.0145, 99th percentile 0.112, largest 0.113, 7 decisions changed,
over the answer holds (0.012 / 0.07 / 2%) where the CPU backend gets 0.0045 / 0.038 / 0.055: a
random model has no trained margin to absorb half-precision rounding. 70 requests, 18,215 tokens,
0.3 s of device time.

The real calibrated Decider-4B (8-bit, 32 layers), `gds check --golden` at the stage and block
levels, identical (2026-12-26): 208 of 208 products bit-exact; quantizer codes differ on at most
0.400% of an input, by one step, steps within 3.8e-4; golden PASS (the float32 CPU backend: the
same three figures). Load 9 s.

Its answers at the block level on 204 real requests (853 answers, 178,326 tokens, 90.9 s of device
time) against the float32 CPU backend's answers: mean 0.0240, 99th percentile 0.096, largest 0.136,
30 decisions changed (3.5%). That is over the holds made for d1 (0.012 / 0.07 / 2%) and inside the
band every backend lands in on this model (mean 0.0247-0.0256, 99th percentile about 0.10, largest
0.14-0.17, 24-32 changed), which is also the distance between two float32 runs: the model's own
spread at 8 bits, not this backend's.

Served with `gds serve` at the block level (noul, choice and score questions answered), made-up
states with three questions, client wall time, best of 6 over two runs, another server on the
same card throughout (times of one size varied by up to 2x between runs):

| input tokens | time |
|---|---|
| 161 | 176 ms |
| 426 | 268 ms |
| 946 | 263 ms |
| 2,326 | 687 ms |
| 7,966 | 4.6 s |

Card memory of the process: 6.1-6.4 GiB at peak (the 7,966-token request). Where a 2,326-token
request spends its time, every stage waited for (so the sum is above the served time): integer
products 287 ms, the delta-net recurrence 104 of 133 for the whole operation, attention 104
(8 layers, 256-wide heads), the float a/b projection 90 (since moved to a 128-wide kernel, about a
third of that), quantizer 53, SwiGLU 24, residual adds 12.

    GDS_NAME_PREFIX=<prefix> GDS_ENV="-e GLINT_TEST_BACKEND=/w/build/libglint_sycl.so" GDS_PCI=... \
        ./run.sh conf 120 build/backend_conformance --test-threads=1     # the cargo test binary, copied to build/

## The 4-bit x 4-bit pair on a whole model (measured on an Arc Pro B70, 2026-12-26)

These runs are on a different card from the tables above: an Arc Pro B70, otherwise idle. They are
not B50 numbers. On the B70, first: `gds check --golden` on the d1 8-bit build, 142 of 142
products bit-exact and the quantizer as on the B50 (0.560% of codes, one step); `backend_conformance`
13 of 13 with either pair first.

| d1 build | products vs a CPU sum | answers vs the build's Python simulation | check |
|---|---|---|---|
| mixB (layers 16-23: feed-forward and convolution products 4-bit, 32 of 142; rest 8-bit) | 142 of 142 exact | all 639 requests, 3,333 answers: mean 0.0091, 99th percentile 0.046, largest 0.119, 28 decisions changed (0.84%) | PASS |
| mixA | 142 of 142 exact | 50 requests, 232 answers: mean 0.0225, 99th percentile 0.136, largest 0.170, 4 changed | FAIL |
| w4a4 (every layer 4-bit) | 142 of 142 exact | 50 requests, 232 answers: mean 0.0303, 99th percentile 0.238, largest 0.286, 4 changed | FAIL |

The kernel is exact in all three; mixA and w4a4 fail on the float16 path as they do on the other
float16 backends. With mixB through, both pairs are listed by default, 8 x 8 first and `w8a8` the
preferred build.

Product rate on the B70, 7,680 outputs x K 2,048, fp16 scale on store, x10^9 multiply-accumulates
per second: 8-bit 76.4 / 90.4 / 74.3 / 63.8 and 4-bit 211 / 148 / 120 / 106 at 128 / 1,024 / 4,096 /
12,500 rows (4-bit 1.6 to 2.8 times the 8-bit rate).

Served (`gds serve`, block level) on the B70, the same 42 requests as the B50 table, client wall
time, best of 3 rounds, each build served twice:

| input tokens | w8a8 | mixB |
|---|---|---|
| 109 | 18 ms | 18 ms |
| 367 | 27 ms | 26 ms |
| 601 | 33 ms | 33 ms |
| 888 | 43 ms | 40 ms |
| 1,248 | 61 ms | 61 ms |
| 2,346 | 124 ms | 117 ms |
| 8,021 | 611 ms | 591 ms |
| 9,288 | 1,124 ms | 1,093 ms |
| sum over the 42 | 3,129 ms | 3,007 ms |

The mixed build is 4% faster over the set: 32 of its 142 products are 4-bit, and on this card
the products are no longer most of a request. All 639 requests (894,837 tokens) took 76.3 s of device time on
mixB. Card memory of the serving process: 2.4 GiB (w8a8), 2.0 GiB (mixB).

### Decider-4B, equalised 8-bit build (`w8a8e`), on the Arc Pro B70 (2026-12-26)

The first Decider-4B run on the B70; the Decider-4B figures further up are B50 figures. The card
was shared with a live decision server throughout (its image generator stopped), so the times are
not clean.

| check (block level) | result on the B70 |
|---|---|
| `gds check --golden` | PASS: 208 of 208 products bit-exact; quantizer codes differ on at most 0.567% of an input, by one step, steps within 2.8e-4; the golden answer 0.0035 away |
| 204 requests / 853 answers against the build's Python integer simulation | mean 0.0139, 99th percentile 0.062, largest 0.093, 20 decisions changed (2.3%): PASS on the family's holds (0.045 / 0.18 / 0.3 / 7%) |
| the same answers against the float32 model | mean 0.0134, 99th percentile 0.059, largest 0.085, 26 decisions changed (3.0%) |
| time | load 7.5-8.6 s; 178,326 tokens in 34.6 s of device time (the plain build took 90.9 s on the B50) |
| card memory of the process | 5.6 GiB at peak |

## Strands Decider 2B and decider-2b (`strands`, `decider`, calibrated 8-bit builds, 2026-12-27)

The golden request of each is bit-exact on 156 of 156 products at the stage and block levels. Held-out requests, one at a time, against
each release's float32 model (`decider` at its calibrated yes/no temperature of 3.185); another service was loaded on the card.

| Model | Card | Tokens | Device time | Tokens a second | Median under 1,500 tokens | Mean difference | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|---|---|---|---|
| `strands` | Arc Pro B70 | 219,907 | 18.5 s | 11,892 | 49 ms | 0.0049 | 0.023 | 0.033 | 5 (0.7%) |
| `decider` | Arc Pro B70 | 219,829 | 19.5 s | 11,262 | 46 ms | 0.0057 | 0.028 | 0.039 | 2 (0.8%) |

## SenseNova-Decision-4B (`sensenova`, calibrated 8-bit build, 2026-12-26)

Full attention (`GLINT_FEATURE_FULL_ATTENTION`): a gated-attention block created with the set mask
attends over the whole chain, and is refused for any run context but one chain with one group.
On an Arc Pro B70 (another decision server on the same card): `backend_conformance` 16 of 16 (the full-attention block held to its stages, told
apart from causal attention at this backend's own precision, and its three refusals),
`qwen35_graph` passes, and the real golden request is bit-exact on 208 of 208 products at
the stage and block levels. The 106 held-out requests (399 answers, 219,395 tokens, one request at a time) took
39.0 s of device time, 5,620 tokens a second, median 176 ms for a request under 1,500 tokens;
against the release's float32 model the answers are at mean 0.0106, 99th percentile 0.065, largest 0.112, 5 decisions changed. The whole-forward level is not implemented on this backend. `docs/sensenova.md` has every backend's row and why two correct runs differ by as much.
d1 (142 of 142) and Decider-4B (208 of 208) still pass their golden checks here.

## Requests in one pass (2026-12-28)

Several requests' chains share a pass as branches of an empty state (`docs/serving.md`). The delta net's scan walked the
rows in order, a thread a head and column group; with several chains and no state it now has a thread a chain as well
(`gdn_chains=0`: as before). Attention already read a chain's own key blocks only. Intern 0.8B answers 256 of 256 numbers
bit for bit as alone, before and after the change to the scan.

Arc Pro B50 beside another server, `w8a8`, invented requests of about 250 tokens: Intern 0.8B 41 requests a second one at a
time, 62 with 8 callers; a batch of 8 (1,997 tokens) 114 ms, was 192 (146 ms before the scan change); a batch of 32 474 ms,
was 786. Strands 2B: 31 requests a second one at a time, 47 with 8 callers.

**Command graphs (`sycl_ext_oneapi_graph`): they work here; not built.** oneAPI 2026.2 defines `SYCL_EXT_ONEAPI_GRAPH` 2,
the B50 reports the aspect, and a recorded graph of 400 small kernels replays correctly with the Level Zero v1 adapter
(`UR_LOADER_USE_LEVEL_ZERO_V2=0`): 0.40 ms against 2.7 ms submitted one by one (v2 adapter: 0.26 against 2.1 ms). A request
is about 450 submissions, so replay could save about 2.3 ms of the 21 ms a 190-token request takes, for one exact length a
graph, and little in a shared pass.

## The shared Qwen3.5 trunk

On an Arc Pro B70, 2026-12-26: `backend_conformance` 17 of 17 and `qwen35_graph` 6 of 6, at stages and blocks. This backend has no
whole forward, so it lists neither `GLINT_FEATURE_GRAPH_POINTER_LAYERNORM` nor `GLINT_FEATURE_GRAPH_TAPS`; `strands` and `h2o` run at
the block level.

## Attention without Q/K norms (op bit 15, block kind 7)

`glint_attention_prepare_table` and `GLINT_BLOCK_PLAIN_ATTENTION`, for the `nemotron` family
(`docs/nemotron.md`): cos, sin and the query factor of every row are computed on the host and kept while
the layers of a request ask for the same table (`attn_prepare_table_f` in `gsk_level2.hpp`).
Run on an Arc Pro B70, 2026-12-26: `backend_conformance` 21 of 21, `plain_attention` 3 of 3,
`nemotron_graph` at stages and blocks, and the small calibrated 8-bit nemotron model bit-exact on 21 of 21
products. No file of the real model exists yet, so its accuracy and speed here are unknown.

## 4-bit weights under 8-bit activations

Xe2's `dpas` takes an s4 operand beside an s8 one, at the s8 x s8 shape. The weight stays as uploaded, in the 4 x 4 product's
layout: the card reads the same dword of 8 codes a column in both (`tests/probe_s4s8.cpp` asks it nibble by nibble).

## Float codes (fp8, mxfp8, mxfp4, nvfp4)

`GLINT_FEATURE_FLOAT_CODES`. Xe2's `dpas` takes no 8-bit or 4-bit float, so both operands are held as float16, where every value
of every format is exact: the weight is widened once at upload (`../glint_float8.h`), the activations by the E4M3 quantizer
(`quantize_e4m3`, `gsk_quant.hpp`). The product is the integer kernel's tiling with `PT::fp16` and float32 sums. It loads all six
formats, at 16 bits a weight on the card. Arc Pro B70, 7,680 x 2,048, x10^12 multiply-accumulates a second, 2026-12-27:

| Tokens | w8a8 | w4a4 | fp8 | mxfp4 | nvfp4 x nvfp4 |
|---|---|---|---|---|---|
| 128 | 89.9 | 121.7 | 19.8 | 23.1 | 23.8 |
| 1,024 | 68.4 | 142.3 | 32.0 | 33.9 | 32.9 |
| 4,096 | 72.7 | 130.1 | 32.5 | 34.9 | 33.2 |

Compiled just in
time as shipped, and ahead of time for bmg-g21 as a check: the float product compiles without spilling registers.
Run on an Arc Pro B70, 2026-12-27: every format's products agree with an exact sum (`backend_conformance`). No float build of a
model has run, and the rate is not measured. The width must be a multiple of 128, as the header says of every quantized one.

**`inputs=float16`** (an option, off by default) leaves the inputs of a float build unrounded: `x / step` stays float16 instead of becoming
FP8 or NVFP4 codes. The files are the same. `glint_codes_read` and `glint_codes_write` then refuse, so golden checks need the default.
The product multiplies float16 either way, so it costs nothing measurable here. Arc Pro B70, 2026-12-28, answers changed against float32,
as shipped / with `inputs=float16`:

| Build | Intern-Decision-0.8B, of 264 | Strands Decider 2B, of 699 |
|---|---|---|
| fp8 | 16 / 4 | 10 / 2 |
| nvfp4 | 19 / 4 | 12 / 2 |
| mxfp4 | 17 / 5 | 11 / 4 |
| nvfp4-ffn | 51 / 13 | 26 / 7 |
| mxfp4-ffn | 15 / 12 | 22 / 18 |

## Pictures and video (ABI feature level 3)

`gsk_vision.hpp`: the six vision operations and float32 buffers (`glint_buffer_alloc_f32`), in
which the host runs d1's vision tower; float16 buffers do not hold it to the float model
(`docs/multimodal.md` section 9.1). `glint_linear`, `glint_linear_bias`, `glint_rmsnorm`,
`glint_add`, `glint_swiglu` and set-mask `glint_attention` take float32 buffers; every other
function refuses one. The float32 product is an explicit-register kernel (option `vision=plain`
runs it one work item a value: the reference, 16 times slower). No whole forward with features.

On the Arc Pro B70, d1-2b w8a8, 44 requests with media (14,587 feature rows, 27,433 tokens):

| | |
|---|---|
| features against the float model (held to 1e-3 relative) | mean 5.0e-6, worst 1.8e-5 |
| answers against the float model, 352 | mean 0.0045, 99th percentile 0.022, largest 0.027, 2 decisions changed |
| time in the tower | 9.9 s (CPU backend, 10 threads: 369 s) |
| the whole set | 10.9 s of device time (CPU: 558 s) |
| card memory of the process | 3.23 GiB at peak with pictures of 6,400 patches; 2.18 GiB loaded; 1.93 GiB for text alone |

Text is where it was: the golden check is bit-exact on 142 of 142 products with the vision weights
loaded.

## Open

- The whole-graph level is not written.
- `gds check --golden` on d1-2B reports the single golden answer 0.012 away where it holds 0.01; all 142 products are bit-exact, as
  are those of the 4 x 4 and mixed builds against a CPU reference.

## Audio encoder (operation bits 19 and 20, flag bit 10)

What d1-Omni-2B's audio encoder needs (`docs/d1-omni.md`), in `gsk_vision.hpp`: `glint_conv2d_depthwise`, `glint_silu`, and
`glint_conv_gate`, `glint_attention_prepare` and window-mask `glint_attention` on float32 buffers. One work item a value, or a query and
head; the attention streams its softmax over the window's keys (heads of at most 256 values), meant for a window of 32.
Run on an Arc Pro B70 with the real encoder: `docs/d1-omni.md`.

## Towers of the other families (operation bits 21 and 22)

`glint_gelu_tanh` and `glint_attention_prepare_axes`, for the vision towers and picture positions of the Qwen3.5, Qwen3-VL and SigLIP2
models (`docs/multimodal.md`). Float32 attention takes heads of 16, 32, 64, 72 or 128 values; 72 is SigLIP2's (d1-3B), whose last
half vector is loaded apart. Run on an Arc Pro B70, 2026-12-27: `backend_conformance` 30 of 30, eight families' towers within 1e-4 of the
float model, and the picture answers in `docs/multimodal.md`.

## Encoder section (feature level 4)

What the `laya` family needs (`docs/laya.md`): `glint_activate` (`gsk_vision.hpp`), the near mask (a window each way inside a
row's own sequence) and `glint_attention_prepare_rope` without norms, plus the encoder block kinds from
`../glint_encoder.h`, which is the code the CPU backend runs and its tests cover. The scorer graph returns -1 here.

Run on an Arc Pro B70, 2026-12-26: `backend_conformance` 21 of 21, `laya_graph` 2 of 2 at stages and blocks, one question at a
time and packed. Golden sums: 28 of 28 on the small 8-bit model, and 148 of 148 on a smoke build of the real one (six short
calibration requests: a proof of the shapes, not of the accuracy). The small full 4-bit build is bit-exact too (28 of 28). The attention and rotary kernels
were edited for this: the older families' golden checks still pass, and their small models' answers are bit for bit what they
were before.
