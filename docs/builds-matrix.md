# Builds: which number format runs where

Three things are kept apart here:

- **has the hardware**: the card has an instruction that multiplies the format itself;
- **can be made to run**: the answer is right, but the format is first turned into a wider one, which costs speed or memory;
- **runs cleanly**: correct, proven on that card, and at a speed worth serving. Only a measurement earns this.

The tables at the end are written by `scripts/builds_matrix.py` from `docs/results/<model>.json`. Do not edit them by hand.

## A format is a grid and a scale layout

A quantized weight matrix is `W[o][k] = row[o] * S[o][k / B] * v(code[o][k])`.

- **Element grid**: the values `v` one code can take.
- **Scale layout**: the multipliers set at calibration: one float per tensor or output row (`row`), and optionally one small
  scale `S` for each block of `B` neighbouring inputs.

| Name | Element grid | Block scale | Row scale |
|---|---|---|---|
| int8, int4 | integers -128..127, -8..7 | none | one float32 per output row |
| **fp8** (Glint) | E4M3: sign, 4 exponent bits, 3 fraction bits; largest 448 | none | one float32 per output row |
| fp8 (usual elsewhere) | E4M3 or E5M2 | none | one per tensor, sometimes per row |
| **mxfp8** (OCP MX) | E4M3 or E5M2 | per 32, E8M0 (a power of two) | none in the standard |
| fp4 | E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives | none | one per tensor or row |
| **mxfp4** (OCP MX) | E2M1 | per 32, E8M0 | none in the standard; Glint keeps its float32 per row as well |
| **nvfp4** (NVIDIA) | E2M1 | per 16, E4M3 | one float32 per tensor (kept per row in the file, all equal) |

Glint has one path for all of these: `weight_kind` in the manifest and `glint_float_format` in the ABI hold the grid, the
block size and the block scale's type. A name is only a preset. One row scale for every row gives the "per tensor" case; a
row scale of 1 gives pure OCP MX.

Two consequences:

- An E8M0 scale is a power of two. On E4M3 elements it moves the range and adds no precision, and E4M3 already spans 15
  octaves of full precision. So mxfp8 can differ from fp8 with a row scale only in rows with extreme spread.
- On E2M1 elements the block scale matters: the grid spans under 4 octaves. NVFP4's scale also has 3 fraction bits, so it
  fits a block more closely than a power of two can.

## What each card has

"Yes" means the instruction takes the format. "To X" names the wider format it has to become first.

| | int8 | int4 | fp8 elements | fp4 elements | block scales (mxfp8, mxfp4, nvfp4) |
|---|---|---|---|---|---|
| AMD R9700 (gfx1201, RDNA4) | yes | yes | **yes**: `v_wmma_f32_16x16x16_fp8_fp8`, both sides FP8 | **no**: to fp8 | **no**: applied in software |
| NVIDIA RTX 4090 (sm_89, Ada) | yes | yes | **yes**: `mma ... e4m3.e4m3`, both sides FP8 | **no**: to fp8 | **no**: applied in software |
| Intel Arc B50, B70 (Xe2) | yes | yes | **no**: to fp16 | **no**: to fp16 | **no** |
| CPU (x86-64, arm64) | yes | as int8 | no: to float32 | no: to float32 | no |
| Not here: AMD MI350 (gfx950, CDNA4) | yes | - | yes | yes | mxfp8, mxfp6, mxfp4 |
| Not here: NVIDIA Blackwell (sm_100, sm_120) | yes | - | yes | yes | mxfp8, mxfp6, mxfp4 and nvfp4 |
| Not here: Intel Xe3p | yes | - | yes | yes on Xe3p-XPC only | not established |
| Apple M4 (Metal 4) | no matrix unit: shader arithmetic, exact (measured) | the same, as weights only | **no**: decoded to fp16 | **no**: decoded to fp16 | **no**: applied in the shader |

**NVFP4 is a native hardware type on NVIDIA Blackwell only**, and every Blackwell card has it. On every card here (RTX 4090,
which is Ada, R9700, Arc B50, B60 and B70, Apple M4) it is decoded into a wider type or not offered. It is never native there.

### NVFP4 in Glint

An `nvfp4` build has the format on **both** sides: weights and activations. That follows from the hardware. NVIDIA's instruction
manual (PTX ISA, "mma" and "Block Scaling for mma.sync") has one form with E4M3 block scales, `mxf4nvf4`, and it takes E2M1 on both
sides. The form that mixes 4-bit weights with 8-bit activations, `mxf8f6f4`, takes power-of-two scales only. So NVFP4 weights with
FP8 activations are native nowhere; that pair of operands runs decoded on the CPU, Intel and the Vulkan float16 routes, and has no row here.
(An `nvfp4` file is something else: some matrices in NVFP4 on both sides, the critical ones in FP8 on both sides.)

| Part | Definition | Same as |
|---|---|---|
| Weights | E2M1 codes, an E4M3 scale per 16 inputs, one scale for the tensor; codes and scales solved with GPTQ | Model Optimizer `qtensor/nvfp4_tensor.py`: tensor scale = max / (6 x 448) |
| Activations | E2M1 codes, an E4M3 scale per 16 inputs, chosen from each token row at run time | compressed-tensors `NVFP4`: dynamic per 16, but with a fixed tensor scale from calibration; Glint takes the row's own maximum |

| Card | How it runs | State |
|---|---|---|
| GeForce RTX 50 (sm_120), DGX Spark (sm_121) | `mma.sync ... mxf4nvf4.block_scale` | **written from the documentation, compiles with toolkit 13.2, NEVER RUN: needs a Blackwell tester** (`docs/testing-nvfp4-blackwell.md`) |
| Data-centre Blackwell (sm_100, sm_103) | `tcgen05.mma ... mxf4nvf4.block_scale`, another kind of kernel (`kernels/cuda/gck_nvfp4_sm100.cuh`) | **the same: from the documentation, compiles, NEVER RUN** |
| RTX 4090 and older, from sm_80 | decoded in registers to float16, exactly | runs: laya's 148 products right on an RTX 4090 |
| CPU | decoded to float32; the reference | runs |

cuBLASLt of toolkit 13.2 has no NVFP4 product in its header, so the instruction is the way in. The backend asks the code that
runs on the card whether it holds the native kernel; `nvfp4=decode` forces the other path, so that a tester can compare them.

### Which matrices go to a 4-bit float

`calib/every_format.py` solves two builds each for NVFP4 and MXFP4, for every model. The integer builds follow the same rule: `int4` keeps its critical
sections at 8-bit x 8-bit, `int4-all` does not. A file is published under the 10% rule of the README.

| Build | 4-bit float | FP8 |
|---|---|---|
| `nvfp4`, `mxfp4` | the feed-forward matrices, less what the ablation (`calib/widths.py`) shows a model cannot lose | attention and the other critical sections |
| `nvfp4-all`, `mxfp4-all` | every matrix | - |

The plain name is the build to use, and `-all` is the test of how far a model can go. A file's manifest (`widths`) lists which matrices are at which width. The reasons:

- **NVIDIA does it.** Its recipe guide recommends NVFP4 on the feed-forward matrices only for dense models, with attention left at BF16,
  or in FP8 where its weights have to shrink too. It gives the scheme with every matrix the "highest risk of accuracy loss"
  ([Model Optimizer, `ptq.md`](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt_recipes/ptq.md)). The same guide
  names the recipe of the published [Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4): feed-forward NVFP4, attention FP8.
- **Small models lose more.** NVIDIA's paper on distillation for NVFP4 says that calibration alone "often struggles with small models"
  ([arXiv 2601.20088](https://arxiv.org/abs/2601.20088)). Its near-equal results by calibration alone are on models of hundreds of billions of
  parameters, such as [DeepSeek-R1](https://huggingface.co/nvidia/DeepSeek-R1-NVFP4). Glint's models have 0.4 to 9 billion.
- **Most of the loss is in the activations.** On laya, 114 answers of the calibration side, mean distance from float32: weights alone in
  NVFP4 0.036, activations alone 0.059, both 0.075, NVFP4 weights with FP8 activations 0.041. For each product, NVFP4 activation codes carry
  13 times the output error of FP8's (0.0058 against 0.00045, mean of 120 matrices). Better weights cannot remove that.

Tried on laya, and what each gave:

| Change | Result |
|---|---|
| Weight block scales searched over all E4M3 values from about 0.4 to 1.6 times the maximum's, instead of nine from 0.5 to 1.08 | 11 to 12% less output error in two matrices; now the solver's rule |
| The same idea for MXFP4 | no change: powers of two leave nothing between, and the row scale already covers the octave |
| Activation block scales by least squares instead of the block's maximum | 12% less error a product; mean 0.066 instead of 0.075, too small a step to be sure of on 114 answers. Not used: every backend would pay for the search at run time |
| Exact activation block scales (not a real format; a bound) | 0.071 |
| Hadamard rotation before the codes | 10% more error a product. Not used |

laya magnifies small changes: moving its FP8 inputs by a millionth moves its answers by 0.019 in the mean, almost as much as FP8 itself (0.022).
Differences of about 0.01 between two builds mean nothing there.

### Is there an "NVFP8"?

No: NVIDIA defines no format of that name that we could find. The 8-bit floats Blackwell multiplies natively are FP8 and MXFP8, and the critical
sections of our `nvfp4` builds use FP8, whose float32 scale per row is at least as fine as a power of two per block. NVIDIA's documents have two 8-bit block-scaled forms, and both use powers of two on Blackwell:

- **MXFP8**: E4M3 elements, an E8M0 scale per 32. This is what the hardware takes: the instruction manual lists the scale type
  UE8M0, and no other, for 8-bit elements (PTX ISA, tables 68 and 69; UE4M3 scales go with E2M1 elements only).
- **FP8 blockwise scaling** in Transformer Engine: E4M3 elements with a float32 scale per 128. On Blackwell those scales can
  only be powers of two, and the recipe is "emulated with MXFP8" (Transformer Engine, "FP8 Blockwise Scaling").

So Glint's `mxfp8` is the 8-bit format to give a Blackwell card, beside plain `fp8`. Glint's CUDA kernel folds the MXFP8 and MXFP4
scales into E4M3 bytes, or applies them in registers where they are too far apart, and multiplies those; the block-scaled 8-bit instruction is not used for `mxfp8`.

That instruction, `mxf8f6f4`, also takes 4-bit weights against 8-bit activations, with power-of-two scales: MXFP4 weights as they are
stored. The CUDA backend has a path for it on compute capability 12 (`MXF4` in `kernels/cuda/gck_gemm.cuh`; option `mxfp4=wide` turns it off).
**Written from the documentation, NEVER RUN: needs a Blackwell tester.** Data-centre Blackwell has the form in `tcgen05.mma` only, and
widens MXFP4 to FP8 bytes here.

### Does the R9700 have MXFP4 hardware?

Not an MXFP4 instruction, but it runs MXFP4 on its FP8 matrix hardware without losing anything.

- The assembler in our build image accepts `v_wmma_f32_16x16x16_fp8_fp8` for gfx1201. It answers "instruction not supported on
  this GPU (gfx1201)" to `v_wmma_f32_32x16x128_f4` and to the scaled `v_wmma_scale_f32_16x16x128_f8f6f4`, which exist for
  gfx1250.
- This project's vLLM plugin (vllm_r9700_mod, Apache-2.0) lists the same and does what follows from it. It turns each E2M1
  code into the E4M3 byte of the same value in registers, multiplies with the FP8 instruction, and applies the block's scale
  to the partial sum in float32. Every E2M1 value is an E4M3 value, so nothing is rounded.
- So mxfp4 gets the **FP8 rate**, which is twice the fp16 rate, and half of FP8's weight memory. It does not get a further
  doubling for being 4-bit. Integer 4-bit does: the card has a 4-bit integer matrix instruction.

The usual saying that MXFP4 "is supported on HIP" is right about the software and, for the MI350 series, about the hardware.

### How each backend runs each layout

The upload turns the weights into the narrowest type below that holds every value exactly, and refuses the file if none
does. Nothing is approximated at load.

| Layout | As E4M3 bytes with a row scale | As fp16 with a row scale |
|---|---|---|
| fp8 per row | as it is | exact |
| fp4 per row | exact | exact |
| mxfp4 | exact while a row's block exponents span 15 octaves or fewer (the solver keeps to that) | exact while they span 24 |
| mxfp8 | exact only if no element leaves E4M3's range; otherwise HIP and CUDA keep the bytes and apply each block's scale in the kernel, Vulkan takes fp16 | exact over 23 octaves of block exponent |
| nvfp4 | no: an E2M1 value times an E4M3 scale needs 6 significant bits | always exact |

- **E4M3 bytes** are the fast path of the R9700 and the 4090 (fp8 x fp8, float32 sums).
- **fp16** is the fast path of the Intel cards, which have nothing narrower in floating point.
- The price of folding block scales in at upload: mxfp4 takes one byte per weight on the card (two on Intel). The file stays
  4-bit. Decoding packed 4-bit codes inside the kernel, as the plugin does, would save card memory and is not written.

### Apple Silicon: what Metal offers, and what the backend has

The Metal backend (`kernels/metal`) runs 8-bit weights, and 4-bit weights with 8-bit activations. It has been tested on one M4 with
tiny random models only; no real model has run on it. Its small-float products are written and have never run on a Mac. What follows
is from documents and other people's measurements, except the decode rates in `kernels/metal/README.md`, measured on that M4 in Low Power Mode.

- **The M4 GPU has no matrix unit.** Apple's "neural accelerators" in the GPU came with the A19 and M5. On an M4 Max, Metal's
  `matmul2d` runs as ordinary shader arithmetic, and the 8-bit float version reaches 0.94 of the fp16 rate. So on an M4 every
  small float is decoded to fp16 in the shader: a smaller file and less memory traffic, not faster products.
- **The 8-bit and 4-bit float tensor types need macOS 27** and Metal 4.1. A library built for them refuses to load on 26.5. On
  macOS 26 a backend has to decode the bytes itself, which is a few shader instructions.
- **What "MXFP4" means in MLX.** `mx.quantize` has the modes `mxfp4` (E2M1, E8M0 per 32), `mxfp8` (E4M3, E8M0 per 32) and
  `nvfp4` (E2M1, E4M3 per 16): the same grids and layouts as above, without a row scale. Its Metal kernels decode each weight and
  multiply it with *unquantized* float activations. The conversion takes the nearest value, with no calibration.
  Community files made with it are therefore rounded files, and not what Glint publishes.
- **Measured on the M4** (macOS 26.6.2; `kernels/metal/README.md` has the conditions). The system's compiler and `MTLTensor`
  refuse the FP8, FP4 and E8M0 types, and a Metal 4.1 library is refused at load. Metal 4.1 has the MX block scales only, no
  NVFP4. In 10^12 products a second, with float16 activations and the weights decoded in the shader: float16 1.79, MXFP4 1.27,
  NVFP4 1.27, FP8 1.22; `matmul2d` on int8 1.54. MPSGraph, decoding to float16: MXFP4 1.35, FP8 1.44. All of the small floats
  are below float16 and below int8, so they save memory on an M4 and cost speed.
- **M5** is said to accelerate `matmul2d`. For which of these types is not established here.

| Build | What the Metal backend has on an M4 |
|---|---|
| w8a8, w8a8e | Exact int32 sums, checked when the device opens. No real model run yet. |
| w4a8 | Packed 4-bit weights as an operand: the 8-bit rate, half the memory. |
| mixed int4/int8, w4a4 | 4-bit activations have no product of their own and are widened to bytes. |
| fp8, mxfp8, mxfp4, nvfp4 | Never run. Weights stay packed, are decoded to fp16 in the kernel, float32 sums; on macOS 27 the FP8 and MX types themselves. |

Memory bandwidth will limit such a machine before the products do, so the smaller files are the ones to try first. That is an
expectation, not a measurement.

## Is a float build worth having?

| Against `w8a8` (calibrated int8) | R9700 | RTX 4090 | Intel Xe2 | CPU |
|---|---|---|---|---|
| fp8 raw product rate | about the same: 330 against 334 TFLOP/s at 300 W | same instruction shape; not measured | about 1/1.8 of int8 (fp16 path, measured) | several times slower |
| fp8 weight memory on the card | same | same | twice | four times |
| Benefit | no rotation before each product; rows with outliers keep their small values | the same | none in speed or memory | none; it is the reference |

- E4M3 has 3 fraction bits. A value is off by up to 1/16 of itself, whatever its size. The rotated int8 codes are finer than
  that for almost every value. So fp8 should not be expected to beat `w8a8` on accuracy, and the first measurement agreed:
  d1-2B with fp8 weights and *float* activations had a mean difference of 0.0055, against 0.0049 for `w8a8`.
- FP8 activations add noise on top of that. The builds here have them, because the R9700 and the 4090 multiply FP8 only by
  FP8 (ptxas refuses `e4m3.f16`). On one matrix of d1-2B they add 13 times the error of the fp8 weights.
- **Measured on laya**, whole evaluation set on the CPU, mean difference from float32 and decisions changed of 545: `w8a8` 0.0093
  and 11, `fp8` 0.0222 and 25, `mxfp4` 0.0524 and 55. The PyTorch simulation says the same, so it is the format
  (`docs/laya.md`). laya is the only real model tried so far.
- `mxfp4` has fewer steps than int8 and runs at the fp8 rate. Its gain is a smaller file. For speed at 4 bits these cards
  want integer codes.

### The RTX 4090 adds FP8 products with less than float32's precision

Asked of the card itself: beside two products of 448 x 448 that cancel, a third one vanishes when it is about 2^-15 of them or
less and shares their group of 16 inputs. CUDA's `mma.sync` and Vulkan's cooperative matrices lose exactly the same, so it is the
card's adder. The R9700 and the B70 (float16) keep such terms. Over random codes a sum is off by up to 4e-4 of the sum of its
terms' magnitudes, where E4M3 itself rounds each value by up to 6e-2 of it. So the sums of an FP8, MXFP8 or MXFP4 build on an RTX 40
are not those of the other cards to the last bits on the native path. The conformance test asks each
device and allows it only where it is so (`float_adder_loss`). Integer builds and the decoded NVFP4 path are not affected.

**The running sum counts as one of the numbers added.** Carried by the instruction it grows, and what is dropped beside it grows too: over 64
instructions the probe (`kernels/cuda/tests/probe_fp8_mma.cu`) lost up to 0.71 of the largest term, and one matrix of laya's fp8 build was off by
3% of its size. Added in registers, outside the instruction, the same chains lose no more than one instruction does (up to 0.9% of its
largest term over codes of every size, 0.1% in the square mean). The CUDA and Vulkan kernels do that on NVIDIA cards since 2026-12-27; on
laya 4 of 148 products of the fp8 build and 3 of the mxfp4 build are still outside 2e-3 (the worst 6.1e-3). Its answers are as far from float32
either way (fp8: mean 0.0222 on both; mxfp4: 0.0544 native, 0.0541 decoded). Decoded to float16 (`fp8=half`) every product is within 4.6e-4, at two
thirds of the product rate and a tenth more time for the whole model. **So float16 is the default on an RTX 40, and native an option.**

## What a card session must run

State on 2026-12-27: steps 1 to 4 have been done with laya's float builds on SYCL (Arc Pro B70), HIP (R9700) and CUDA (RTX 4090), and with
tiny random models of every trunk on Vulkan (all three cards). Which build ran where, and how close it is, is in the tables below. Before a
format counts as running somewhere, in this order, per backend and card:

1. `GLINT_TEST_BACKEND=<lib> GLINT_TEST_BACKEND_OPT="<card>" cargo test --release --test backend_conformance -- --test-threads=1`.
   The tests with `float` in their names hold the quantizer to the nearest value, the products to an exact sum in every reported format, and
   every refusal. Then the graph tests of the families (`lfm2_graph`, `laya_graph`, `nemotron_graph`, `plain_attention`, `qwen35_graph`).
   On Vulkan: each route the card has (`fp8=native`, `fp8=half`, `fp8=plain`).
2. The integer path once more, because its kernels were touched: the golden checks of d1-2B (142 of 142), Decider-4B and sensenova (208 of 208).
3. `gds check --golden` of a float build at `stages`, `blocks` and, where there is one, `graph`: outputs within 2e-3, quantizer codes within 2%.
   For `nvfp4` on the RTX 4090 also `test_nvfp4 check` and `test_nvfp4 bench` (`kernels/cuda/tests`): the decoded path against a float64
   reference. The native path cannot run there.
4. `gds check --requests` on the evaluation set against float32 and on the sample against the simulation. That gives the accuracy cell.
5. The product's rate beside int8's at 1,024 x 7,680 x 2,048 and the time of a served request at about 100, 2,300 and 9,000 tokens. Put the
   ratio to int8 into `relative_rate` of `glint_get_float_formats`. Until then `gds` counts an unmeasured format as slow, and prefers an integer build.
6. Each run into `docs/results/<model>.json`, then `scripts/builds_matrix.py`.

## The listing

Each model in its own table: a row for each build, a column for each backend and card vendor. "Runs cleanly" has figures behind it; every other cell says what is missing.

<!-- builds:all -->
### d1-2B

Evaluated on 639 held-out real requests, 3,333 answers. Differences of a cell are against the Python integer simulation (its own distance from the float32 release is the build's): mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8**<br>simulation against float32: 0.0049 / 0.029 / 0.059, 11 changed, gates 1 of 449 | **correct, slow** (EPYC 7532, 16 threads); 0.0052 / 0.029 / 0.069; 253 tokens/s | **runs cleanly** (Arc Pro B50 and B70); 0.0044 / - / 0.032; B50 33 / 266 / 1,800 ms, B70 18 / 124 / 1,100 ms at 109 / 2,346 / 9,288 tokens; 42 requests<br>**runs cleanly** (Arc Pro B60); 0.0050 / 0.026 / 0.092, 17 changed | **runs cleanly** (Radeon AI PRO R9700); 0.0054 / 0.030 / 0.081, 11 changed; 10 / 75 / 330 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (RTX 4090); 0.0055 / 0.032 / 0.085, 18 changed; 8 / 80 / 419 ms at 109 / 2,346 / 9,288 tokens | native, untested by us | **runs cleanly** (Arc Pro B50); 0.0056 / 0.029 / 0.083, 16 changed; 33 / 432 / 2,400 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (Radeon AI PRO R9700); 0.0056 / 0.031 / 0.112, 13 changed; 16 / 158 / 818 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (RTX 4090); 0.0056 / 0.032 / 0.078, 12 changed; 29 / 210 / 1,286 ms at 109 / 2,346 / 9,288 tokens | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 214 tokens/s (134 tokens, over HTTP) |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8**<br>simulation against float32: 0.0239 / 0.137 / 0.322, 91 changed, gates 9 of 449 | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); 142 of 142 products of a golden request exact | **outside limits** (Arc Pro B60); 0.0238 / 0.138 / 0.364, 101 changed; 142 of 142 products of a golden request bit-exact | runs, accuracy not judged (R9700); 142 of 142 products of a golden request exact, stage by stage and in whole blocks; 5 of 168 answers of 60 short requests changed | runs, accuracy not judged (RTX 4090); 142 of 142 products of a golden request exact, stage by stage and in whole blocks; 4 of 168 answers of 60 short requests changed | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8**<br>layers 0-7 and every attention projection at 8 x 8, the rest at 4 x 4; `mixA` until 2026-12-28<br>simulation against float32: 0.0258 / 0.142 / 0.275, 78 changed, gates 18 of 449 | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); 142 of 142 products of a golden request exact | **outside limits** (Arc Pro B60); 0.0261 / 0.146 / 0.269, 73 changed; 142 of 142 products of a golden request bit-exact | **outside limits** (Radeon AI PRO R9700); 0.0187 / 0.101 / 0.242, 57 changed | **outside limits** (RTX 4090); 0.0190 / 0.100 / 0.134, 4 changed; 328 answers | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 223 tokens/s (134 tokens, over HTTP) |
| **int4 in the last layers only**<br>layers 16-23 (convolution and feed-forward) at 4 x 4; `mixB` until 2026-12-28<br>simulation against float32: 0.0117 / 0.055 / 0.118, 26 changed, gates 6 of 449 | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); 142 of 142 products of a golden request exact | **runs cleanly** (Arc Pro B60); 0.0118 / 0.061 / 0.117, 32 changed; B70 18 / 117 / 1,093 ms at 109 / 2,346 / 9,288 tokens; 142 of 142 products of a golden request bit-exact | **runs cleanly** (Radeon AI PRO R9700); 0.0091 / 0.049 / 0.117, 33 changed; 31.4 s for the 639 requests (w8a8: 33.5 s) | **runs cleanly** (RTX 4090); 0.0092 / 0.047 / 0.115, 27 changed; 7.7 / 74 / 407 ms at 109 / 2,346 / 9,288 tokens | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all**<br>simulation against float32: 0.0771 / 0.579 / 0.928, 266 changed, gates 50 of 449 | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); 142 of 142 products of a golden request exact | **outside limits** (Arc Pro B60); 0.0783 / 0.601 / 0.929, 259 changed; 142 of 142 products of a golden request bit-exact | **outside limits** (Radeon AI PRO R9700); 0.0323 / 0.178 / 0.426, 114 changed; 26.1 s for the 639 requests | **outside limits** (RTX 4090); 0.0327 / 0.160 / 0.438, 3 changed; 328 answers | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 166 answers of the 58 shortest requests against float32: 0.0167 mean, 0.091 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0169 mean, 0.079 largest, 2 changed; CPU against card: 0.0242 mean, 0.109 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0118 / 0.061 / 0.125, 47 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 166 answers of the 58 shortest requests against float32: 0.0164 mean, 0.093 largest, 1 changed (the Arc Pro B60 on the same answers: 0.0188 mean, 0.075 largest, 1 changed; CPU against card: 0.0209 mean, 0.094 largest, 2 changed) | **outside limits** (Arc Pro B60); 0.0131 / 0.070 / 0.127, 50 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 166 answers of the 58 shortest requests against float32: 0.0297 mean, 0.116 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0280 mean, 0.108 largest, 4 changed; CPU against card: 0.0208 mean, 0.077 largest, 6 changed) | **outside limits** (Arc Pro B60); 0.0209 / 0.115 / 0.209, 71 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 166 answers of the 58 shortest requests against float32: 0.0187 mean, 0.081 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0183 mean, 0.072 largest, 4 changed; CPU against card: 0.0244 mean, 0.119 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0125 / 0.065 / 0.148, 47 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 166 answers of the 58 shortest requests against float32: 0.0391 mean, 0.168 largest, 8 changed (the Arc Pro B60 on the same answers: 0.0359 mean, 0.154 largest, 10 changed; CPU against card: 0.0491 mean, 0.188 largest, 14 changed) | **outside limits** (Arc Pro B60); 0.0288 / 0.145 / 0.308, 87 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### d1-3B

Evaluated on 85 held-out real requests, 259 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0062 / 0.040 / 0.073, 2 changed; 126 tokens/s | **runs cleanly** (Arc Pro B70); 0.0068 / 0.059 / 0.068, 5 changed; 13,320 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0068 / 0.032 / 0.067, 3 changed; 20,163 tokens/s | **runs cleanly** (RTX 4090); 0.0064 / 0.044 / 0.063, 2 changed; 16,776 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0059 / 0.037 / 0.057, 3 changed; 5,738 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0066 / 0.044 / 0.060, 2 changed; 8,687 tokens/s | **runs cleanly** (RTX 4090); 0.0059 / 0.033 / 0.036, 5 changed; 6,071 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 166 of 166 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0301 / 0.222 / 0.291, 10 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 166 of 166 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0296 / 0.142 / 0.190, 5 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 166 of 166 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0796 / 0.413 / 0.419, 29 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0143 mean, 0.071 largest, 0 changed (the Arc Pro B70 on the same answers: 0.0147 mean, 0.074 largest, 3 changed; CPU against card: 0.0150 mean, 0.090 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0193 / 0.130 / 0.143, 8 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0147 mean, 0.061 largest, 2 changed (the Arc Pro B60 on the same answers: 0.0146 mean, 0.088 largest, 2 changed; CPU against card: 0.0161 mean, 0.091 largest, 0 changed) | **outside limits** (Arc Pro B60); 0.0191 / 0.117 / 0.152, 9 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0285 mean, 0.149 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0233 mean, 0.159 largest, 2 changed; CPU against card: 0.0200 mean, 0.164 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0300 / 0.169 / 0.219, 10 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0176 mean, 0.100 largest, 1 changed (the Arc Pro B60 on the same answers: 0.0163 mean, 0.065 largest, 2 changed; CPU against card: 0.0205 mean, 0.112 largest, 3 changed) | **outside limits** (Arc Pro B60); 0.0194 / 0.111 / 0.127, 7 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0322 mean, 0.215 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0284 mean, 0.178 largest, 3 changed; CPU against card: 0.0361 mean, 0.325 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0424 / 0.329 / 0.387, 18 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### d1-Omni-2B

Evaluated on 86 held-out real requests, 262 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0065 / 0.036 / 0.041, 2 changed; 145 tokens/s | **runs cleanly** (Arc Pro B70); 0.0059 / 0.033 / 0.045, 1 changed; 12,709 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0056 / 0.028 / 0.035, 2 changed; 29,316 tokens/s | **runs cleanly** (RTX 4090); 0.0058 / 0.029 / 0.041, 1 changed; 24,985 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0060 / 0.042 / 0.045, 3 changed; 8,656 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0062 / 0.044 / 0.054, 6 changed; 12,709 tokens/s | **runs cleanly** (RTX 4090); 0.0057 / 0.032 / 0.034, 5 changed; 8,902 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 142 of 142 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0098 / 0.046 / 0.068, 4 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 142 of 142 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0786 / 0.514 / 0.615, 20 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0153 mean, 0.162 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0193 mean, 0.096 largest, 4 changed; CPU against card: 0.0231 mean, 0.105 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0160 / 0.087 / 0.102, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0180 mean, 0.207 largest, 6 changed (the Arc Pro B60 on the same answers: 0.0184 mean, 0.110 largest, 2 changed; CPU against card: 0.0219 mean, 0.194 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0171 / 0.103 / 0.173, 5 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0253 mean, 0.126 largest, 6 changed (the Arc Pro B60 on the same answers: 0.0260 mean, 0.141 largest, 6 changed; CPU against card: 0.0201 mean, 0.108 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0244 / 0.137 / 0.149, 8 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0168 mean, 0.181 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0205 mean, 0.094 largest, 4 changed; CPU against card: 0.0234 mean, 0.121 largest, 2 changed) | **outside limits** (Arc Pro B60); 0.0175 / 0.086 / 0.094, 4 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0351 mean, 0.134 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0427 mean, 0.230 largest, 8 changed; CPU against card: 0.0468 mean, 0.333 largest, 8 changed) | **outside limits** (Arc Pro B60); 0.0377 / 0.230 / 0.422, 15 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### d3-edge

Evaluated on 60 held-out real requests, 180 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 12 threads); 0.0111 / 0.058 / 0.078, 1 changed; 670 tokens/s; a sample of 131 answers | **runs cleanly** (Arc Pro B70); 0.0106 / 0.048 / 0.056, 2 changed; 24,138 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0103 / 0.053 / 0.054, 1 changed; 36,609 tokens/s | **runs cleanly** (RTX 4090); 0.0096 / 0.049 / 0.050, 1 changed; 53,574 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0092 / 0.047 / 0.049, 2 changed; 18,304 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0110 / 0.091 / 0.105, 2 changed; 16,271 tokens/s | **runs cleanly** (RTX 4090); 0.0110 / 0.058 / 0.062, 2 changed; 19,969 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 84 of 84 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.0431 / 0.239 / 0.313, 6 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 84 of 84 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.0365 / 0.201 / 0.273, 3 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 84 of 84 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.1845 / 0.792 / 0.812, 37 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 99 answers of the 28 shortest requests against float32: 0.0162 mean, 0.118 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0148 mean, 0.113 largest, 0 changed; CPU against card: 0.0175 mean, 0.123 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0198 / 0.125 / 0.258, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 99 answers of the 28 shortest requests against float32: 0.0165 mean, 0.104 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0147 mean, 0.112 largest, 2 changed; CPU against card: 0.0171 mean, 0.093 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0184 / 0.112 / 0.143, 2 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 99 answers of the 28 shortest requests against float32: 0.0198 mean, 0.117 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0174 mean, 0.086 largest, 1 changed; CPU against card: 0.0158 mean, 0.090 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0236 / 0.203 / 0.206, 1 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0334 / 0.178 / 0.209, 2 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 99 answers of the 28 shortest requests against float32: 0.0172 mean, 0.124 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0149 mean, 0.118 largest, 0 changed; CPU against card: 0.0188 mean, 0.131 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0192 / 0.122 / 0.262, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0427 / 0.299 / 0.304, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### d3-lite

Evaluated on 60 held-out real requests, 180 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 12 threads); 0.0087 / 0.046 / 0.075, 1 changed; 341 tokens/s; a sample of 131 answers | **outside limits** (Arc Pro B70); 0.0123 / 0.056 / 0.056, 4 changed; 14,644 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0099 / 0.065 / 0.078, 1 changed; 15,469 tokens/s | **runs cleanly** (RTX 4090); 0.0110 / 0.049 / 0.055, 1 changed; 23,619 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0095 / 0.059 / 0.061, 2 changed; 7,522 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0103 / 0.055 / 0.069, 1 changed; 6,367 tokens/s | **outside limits** (RTX 4090); 0.0114 / 0.103 / 0.108, 3 changed; 8,416 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0544 / 0.261 / 0.315, 12 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0135 / 0.062 / 0.062, 3 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1615 / 0.714 / 0.744, 38 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### d3-mini

Evaluated on 60 held-out real requests, 180 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0054 / 0.035 / 0.037, 2 changed; 60 tokens/s | **runs cleanly** (Arc Pro B70); 0.0060 / 0.032 / 0.077, 0 changed; 5,397 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0048 / 0.032 / 0.032, 2 changed; 7,178 tokens/s | **runs cleanly** (RTX 4090); 0.0055 / 0.034 / 0.035, 3 changed; 8,751 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0055 / 0.037 / 0.067, 1 changed; 2,856 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0044 / 0.035 / 0.040, 0 changed; 2,805 tokens/s | **runs cleanly** (RTX 4090); 0.0050 / 0.035 / 0.063, 1 changed; 3,170 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### d3-nano

Evaluated on 60 held-out real requests, 180 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0076 / 0.061 / 0.061, 0 changed; 194 tokens/s; a sample of 58 answers | **runs cleanly** (Arc Pro B70); 0.0083 / 0.056 / 0.080, 3 changed; 11,561 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0069 / 0.049 / 0.066, 2 changed; 12,410 tokens/s | **runs cleanly** (RTX 4090); 0.0080 / 0.062 / 0.083, 3 changed; 18,774 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0077 / 0.054 / 0.066, 1 changed; 5,780 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0067 / 0.045 / 0.047, 1 changed; 5,267 tokens/s | **outside limits** (RTX 4090); 0.0081 / 0.082 / 0.083, 2 changed; 6,423 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### decider

Evaluated on 251 answers of held-out real requests, at the calibrated temperature 3.185; decisions changed at either temperature. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 20 threads); 0.0059 / 0.036 / 0.042, 4 changed; 229 tokens/s | **runs cleanly** (Arc Pro B70); 0.0057 / 0.028 / 0.039, 2 changed; 11,262 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0057 / 0.031 / 0.041, 1 changed; 12,663 tokens/s | **runs cleanly** (RTX 4090); 0.0060 / 0.037 / 0.061, 1 changed; 18,827 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0058 / 0.026 / 0.041, 3 changed; 5,590 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0056 / 0.028 / 0.056, 0 changed; 5,233 tokens/s | **runs cleanly** (RTX 4090); 0.0056 / 0.027 / 0.043, 1 changed; 6,275 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### decider-0.8b

Evaluated on 82 held-out real requests, 251 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0139 / 0.070 / 0.082, 4 changed; 15,167 tokens/s; outside on mean, 99th percentile, decisions changed | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0129 / 0.059 / 0.092, 5 changed; 6,229 tokens/s; outside on mean, decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0111 / 0.076 / 0.123, 5 changed; 15,132 tokens/s; outside on mean, 99th percentile, decisions changed | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0116 / 0.064 / 0.066, 3 changed; 6,230 tokens/s; outside on mean, 99th percentile | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0546 / 0.326 / 0.473, 17 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0295 / 0.161 / 0.193, 9 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1891 / 0.721 / 0.828, 54 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0345 mean, 0.138 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0296 mean, 0.133 largest, 9 changed; CPU against card: 0.0327 mean, 0.143 largest, 6 changed) | **runs cleanly** (Arc Pro B70); 0.0257 / 0.132 / 0.168, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0258 mean, 0.098 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0297 mean, 0.132 largest, 4 changed; CPU against card: 0.0297 mean, 0.127 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0262 / 0.132 / 0.160, 9 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0368 mean, 0.156 largest, 10 changed (the Arc Pro B70 on the same answers: 0.0367 mean, 0.151 largest, 8 changed; CPU against card: 0.0327 mean, 0.133 largest, 8 changed) | **outside limits** (Arc Pro B70); 0.0330 / 0.173 / 0.288, 13 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0402 / 0.181 / 0.284, 16 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0380 mean, 0.137 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0346 mean, 0.151 largest, 8 changed; CPU against card: 0.0404 mean, 0.129 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0293 / 0.151 / 0.198, 14 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0604 / 0.298 / 0.369, 22 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### Decider-4B

Evaluated on 853 answers of held-out real requests. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8**<br>simulation against float32: 0.0211 / 0.091 / 0.131, 28 changed | **correct, slow** (EPYC 7532, 16 threads); 0.0207 / 0.083 / 0.099, 19 changed | built, not run here | runs, accuracy not judged (Radeon AI PRO R9700); 35 / 329 / 1,160 ms at 161 / 2,326 / 7,966 tokens; golden bit-exact; answers compared only with another float run | runs, accuracy not judged (RTX 4090); 25 / 213 / 868 ms at 150 / 2,230 / 7,780 tokens; golden bit-exact; answers compared only with another float run | native, untested by us | runs, accuracy not judged (Arc Pro B50); 1.3 s at 2,230 tokens; golden bit-exact; answers compared only with another float run | runs, accuracy not judged (Radeon AI PRO R9700); 0.76 s at 2,230 tokens; golden bit-exact; answers compared only with another float run | runs, accuracy not judged (RTX 4090); 0.67 s at 2,230 tokens; golden bit-exact; answers compared only with another float run | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)**<br>simulation against float32: 0.0131 / 0.056 / 0.087, 18 changed | **correct, slow** (EPYC 7532, 16 threads); 0.0137 / 0.055 / 0.086, 25 changed | **runs cleanly** (Arc Pro B70); 0.0134 / 0.059 / 0.085, 26 changed | **runs cleanly** (Radeon AI PRO R9700); 0.0131 / 0.056 / 0.081, 16 changed | **runs cleanly** (RTX 4090); 0.0129 / 0.059 / 0.137, 16 changed; 20.0 s for the 204 requests (178,326 tokens) | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0133 / 0.058 / 0.111, 14 changed | **runs cleanly** (Radeon AI PRO R9700); 0.0141 / 0.061 / 0.082, 23 changed | **runs cleanly** (RTX 4090); 0.0133 / 0.061 / 0.105, 18 changed | built; no real model has run on Metal yet | built, not run here |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### gavel-1-flash

Evaluated on 62 held-out real requests, 185 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0062 / 0.039 / 0.039, 1 changed; 81 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0045 / 0.039 / 0.041, 0 changed; 5,295 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0042 / 0.031 / 0.031, 0 changed; 7,205 tokens/s | **runs cleanly** (RTX 4090); 0.0049 / 0.044 / 0.045, 1 changed; 8,861 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0048 / 0.036 / 0.110, 0 changed; 2,854 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0045 / 0.034 / 0.066, 0 changed; 2,799 tokens/s | **runs cleanly** (RTX 4090); 0.0045 / 0.029 / 0.037, 0 changed; 3,162 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### gavel-1-nano

Evaluated on 60 held-out real requests, 180 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0074 / 0.069 / 0.069, 0 changed; 189 tokens/s; a sample of 58 answers | **outside limits** (Arc Pro B70); 0.0077 / 0.066 / 0.067, 4 changed; 11,561 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0070 / 0.045 / 0.047, 1 changed; 12,480 tokens/s | **runs cleanly** (RTX 4090); 0.0085 / 0.059 / 0.069, 3 changed; 18,774 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0088 / 0.061 / 0.072, 3 changed; 5,765 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0082 / 0.052 / 0.062, 1 changed; 5,242 tokens/s | **runs cleanly** (RTX 4090); 0.0073 / 0.049 / 0.069, 3 changed; 6,460 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### H2O-Lightning-4B

Evaluated on 78 held-out real requests, 292 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0066 / 0.039 / 0.602, 1 changed; 1,772 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0051 / 0.026 / 0.602, 2 changed; 1,805 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### Intern-Decision-4B

Evaluated on 87 held-out real requests, 264 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 20 threads); 0.0143 / 0.061 / 0.085, 8 changed; 84 tokens/s; outside on mean, 99th percentile, decisions changed | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0138 / 0.067 / 0.078, 7 changed; 7,163 tokens/s; outside on mean, 99th percentile, decisions changed | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0128 / 0.057 / 0.073, 6 changed; 2,831 tokens/s; outside on mean, decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 20 threads); 0.0104 / 0.047 / 0.062, 3 changed; 84 tokens/s; outside on mean | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0104 / 0.040 / 0.050, 3 changed; 7,174 tokens/s; outside on mean | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0102 / 0.044 / 0.045, 4 changed; 2,830 tokens/s; outside on mean, decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### Intern-Decision-0.8B

Evaluated on 87 held-out real requests, 264 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0113 / 0.040 / 0.044, 6 changed; 15,350 tokens/s; outside on mean, decisions changed | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0110 / 0.038 / 0.064, 5 changed; 6,336 tokens/s; outside on mean, decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0096 / 0.030 / 0.031, 8 changed; 15,346 tokens/s; outside on decisions changed | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0094 / 0.034 / 0.042, 4 changed; 6,331 tokens/s; outside on decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0431 / 0.135 / 0.204, 20 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0155 / 0.048 / 0.063, 7 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1190 / 0.320 / 0.360, 83 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0217 mean, 0.100 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0226 mean, 0.068 largest, 7 changed; CPU against card: 0.0293 mean, 0.086 largest, 5 changed) | **outside limits** (Arc Pro B70); 0.0218 / 0.079 / 0.094, 16 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0234 mean, 0.098 largest, 9 changed (the Arc Pro B70 on the same answers: 0.0194 mean, 0.078 largest, 9 changed; CPU against card: 0.0267 mean, 0.083 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0199 / 0.066 / 0.078, 14 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0279 mean, 0.132 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0297 mean, 0.101 largest, 5 changed; CPU against card: 0.0241 mean, 0.087 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0267 / 0.084 / 0.101, 17 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0300 / 0.092 / 0.113, 15 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0214 mean, 0.110 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0231 mean, 0.074 largest, 7 changed; CPU against card: 0.0304 mean, 0.106 largest, 11 changed) | **outside limits** (Arc Pro B70); 0.0231 / 0.079 / 0.088, 19 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0548 / 0.148 / 0.165, 51 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### Intern-Decision-2B

Evaluated on 87 held-out real requests, 264 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0098 / 0.040 / 0.052, 9 changed; 12,825 tokens/s; outside on decisions changed | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0077 / 0.034 / 0.043, 4 changed; 12,820 tokens/s; outside on decisions changed | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### kev

Evaluated on 86 held-out real requests, 261 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 20 threads); 0.0120 / 0.057 / 0.082, 4 changed; 86 tokens/s; outside on mean, decisions changed | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0117 / 0.073 / 0.115, 5 changed; 7,036 tokens/s; outside on mean, 99th percentile, decisions changed | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | built, not run here | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0102 / 0.085 / 0.127, 4 changed; 7,054 tokens/s; outside on mean, 99th percentile, decisions changed | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### kev-0.8b

Evaluated on 86 held-out real requests, 261 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | built, not run here | built, not run here | **runs cleanly** (Radeon AI PRO R9700); 0.0086 / 0.034 / 0.035, 3 changed; 15,052 tokens/s | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0095 / 0.036 / 0.047, 7 changed; 6,245 tokens/s; outside on decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | built, not run here | built, not run here | **runs cleanly** (Radeon AI PRO R9700); 0.0069 / 0.030 / 0.035, 1 changed; 14,979 tokens/s | built, not run here | native, untested by us | built, not run here | **outside limits** (Radeon AI PRO R9700); 0.0077 / 0.028 / 0.029, 4 changed; 6,237 tokens/s; outside on decisions changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0326 / 0.127 / 0.177, 21 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0232 / 0.074 / 0.090, 13 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1133 / 0.336 / 0.376, 62 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0146 mean, 0.052 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0163 mean, 0.094 largest, 5 changed; CPU against card: 0.0170 mean, 0.057 largest, 6 changed) | **runs cleanly** (Arc Pro B70); 0.0160 / 0.058 / 0.094, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0137 mean, 0.045 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0148 mean, 0.080 largest, 1 changed; CPU against card: 0.0183 mean, 0.122 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0164 / 0.066 / 0.080, 6 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0189 mean, 0.128 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0178 mean, 0.099 largest, 6 changed; CPU against card: 0.0176 mean, 0.091 largest, 5 changed) | **runs cleanly** (Arc Pro B70); 0.0196 / 0.088 / 0.099, 11 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0263 / 0.100 / 0.146, 19 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0171 mean, 0.083 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0173 mean, 0.070 largest, 4 changed; CPU against card: 0.0209 mean, 0.082 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0185 / 0.067 / 0.071, 6 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **runs cleanly** (Arc Pro B70); 0.0397 / 0.157 / 0.191, 15 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### laya

Evaluated on 175 held-out real requests, 545 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0093 / 0.051 / 0.138, 11 changed; 317 tokens/s | **runs cleanly** (Arc Pro B70); 0.0087 / 0.041 / 0.086, 14 changed; 22,914 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0090 / 0.046 / 0.095, 11 changed; 37,285 tokens/s | **runs cleanly** (RTX 4090); 0.0090 / 0.051 / 0.106, 16 changed; 26,827 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0087 / 0.044 / 0.072, 16 changed; 22,914 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0084 / 0.044 / 0.127, 12 changed; 26,188 tokens/s | **runs cleanly** (RTX 4090); 0.0088 / 0.045 / 0.067, 13 changed; 24,174 tokens/s | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 492 tokens/s (139 tokens, over HTTP); 30 synthetic answers identical to the CPU backend with fast=off, mean 0.0092 with the NEON attention |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0413 / 0.196 / 0.272, 49 changed | **outside limits** (Arc Pro B70); 0.0412 / 0.190 / 0.240, 43 changed | **outside limits** (R9700); 0.0415 / 0.200 / 0.278, 46 changed | **outside limits** (RTX 4090); 0.0408 / 0.197 / 0.282, 43 changed | widened to int8, untested by us | **outside limits** (Arc Pro B60); 0.0410 / 0.201 / 0.253, 46 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 541 tokens/s (139 tokens, over HTTP) |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0143 / 0.057 / 0.111, 17 changed | **runs cleanly** (R9700); 0.0144 / 0.056 / 0.100, 17 changed | **runs cleanly** (RTX 4090); 0.0142 / 0.070 / 0.147, 20 changed | no instruction: two int8 products, untested by us | **runs cleanly** (Arc Pro B60); 0.0135 / 0.053 / 0.112, 21 changed | **runs cleanly** (R9700); 0.0138 / 0.065 / 0.172, 19 changed | **outside limits** (RTX 4090); 0.0142 / 0.054 / 0.074, 24 changed | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0925 / 0.437 / 0.670, 112 changed | **outside limits** (Arc Pro B70); 0.0916 / 0.417 / 0.509, 98 changed | **outside limits** (R9700); 0.0966 / 0.491 / 0.535, 97 changed | **outside limits** (RTX 4090); 0.0919 / 0.384 / 0.527, 96 changed | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0222 / 0.104 / 0.210, 25 changed; 140 tokens/s | **outside limits** (Arc Pro B70); 0.0228 / 0.117 / 0.349, 28 changed; 18,332 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0222 / 0.110 / 0.144, 31 changed; 36,062 tokens/s | **outside limits** (RTX 4090); 0.0222 / 0.114 / 0.145, 22 changed; 23,402 tokens/s; through float16, the default<br>**outside limits** (RTX 4090); 0.0222 / 0.119 / 0.182, 32 changed; 25,880 tokens/s; option fp8=native: 4 of 148 products over tolerance | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 420 tokens/s (139 tokens, over HTTP) |
| **mxfp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0233 / 0.158 / 0.322, 24 changed | **outside limits** (Arc Pro B70); 0.0220 / 0.111 / 0.184, 31 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0225 / 0.110 / 0.209, 24 changed | **outside limits** (Arc Pro B70); 0.0229 / 0.112 / 0.349, 28 changed | built, not run here | **outside limits** (RTX 4090); 0.0219 / 0.111 / 0.148, 24 changed | native; ours goes to native FP8, untested by us | **outside limits** (Arc Pro B60); 0.0215 / 0.100 / 0.149, 22 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0432 / 0.218 / 0.904, 55 changed | **outside limits** (Arc Pro B60); 0.0413 / 0.209 / 0.755, 47 changed | **outside limits** (R9700); 0.0395 / 0.188 / 0.634, 46 changed | **outside limits** (RTX 4090); 0.0399 / 0.212 / 0.802, 41 changed | native; ours goes to native FP8, untested by us | **outside limits** (Arc Pro B60); 0.0406 / 0.211 / 0.798, 47 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4-all** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0524 / 0.268 / 0.868, 55 changed; 124 tokens/s | **outside limits** (Arc Pro B70); 0.0529 / 0.265 / 0.883, 54 changed; 18,802 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0536 / 0.251 / 0.843, 50 changed; 35,480 tokens/s | **outside limits** (RTX 4090); 0.0541 / 0.265 / 0.891, 55 changed; 22,914 tokens/s; through float16, the default<br>**outside limits** (RTX 4090); 0.0544 / 0.272 / 0.837, 62 changed; 25,285 tokens/s; option fp8=native: 3 of 148 products over tolerance | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 415 tokens/s (139 tokens, over HTTP) |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0244 / 0.101 / 0.139, 23 changed | **outside limits** (Arc Pro B70); 0.0239 / 0.100 / 0.157, 24 changed | **outside limits** (R9700); 0.0247 / 0.104 / 0.161, 26 changed | **outside limits** (RTX 4090); 0.0253 / 0.122 / 0.197, 27 changed | native, untested by us | **outside limits** (Arc Pro B60); 0.0251 / 0.129 / 0.217, 28 changed | **outside limits** (R9700); 0.0255 / 0.112 / 0.159, 33 changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0499 / 0.273 / 0.349, 58 changed | **outside limits** (Arc Pro B70); 0.0508 / 0.252 / 0.771, 54 changed | **outside limits** (R9700); 0.0488 / 0.229 / 0.400, 50 changed | **outside limits** (RTX 4090); 0.0472 / 0.224 / 0.251, 48 changed | native, untested by us | **outside limits** (Arc Pro B60); 0.0474 / 0.212 / 0.310, 62 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4-all, weights and activations (native on NVIDIA Blackwell only)** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0655 / 0.301 / 0.468, 74 changed; 95 tokens/s | **outside limits** (Arc Pro B70); 0.0601 / 0.286 / 0.397, 69 changed | **outside limits** (Radeon AI PRO R9700); 0.0679 / 0.294 / 0.423, 71 changed; 33,330 tokens/s | **outside limits** (RTX 4090); 0.0616 / 0.258 / 0.506, 76 changed; 20,182 tokens/s | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |

### laya-multilingual

Evaluated on 102 held-out real requests, 314 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 12 threads); 0.0124 / 0.069 / 0.112, 4 changed; 933 tokens/s | **outside limits** (Arc Pro B70); 0.0132 / 0.083 / 0.148, 7 changed; 47,790 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0117 / 0.065 / 0.095, 7 changed; 78,512 tokens/s | **runs cleanly** (RTX 4090); 0.0136 / 0.068 / 0.089, 7 changed; 70,914 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0122 / 0.077 / 0.151, 4 changed; 42,276 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0124 / 0.064 / 0.100, 7 changed; 53,618 tokens/s | **runs cleanly** (RTX 4090); 0.0128 / 0.073 / 0.088, 5 changed; 44,864 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 118 of 118 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0601 / 0.321 / 0.395, 28 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 118 of 118 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.0161 / 0.099 / 0.148, 7 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 118 of 118 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1114 / 0.605 / 0.735, 40 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0322 mean, 0.255 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0315 mean, 0.270 largest, 4 changed; CPU against card: 0.0330 mean, 0.313 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0297 / 0.184 / 0.270, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0288 mean, 0.219 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0292 mean, 0.282 largest, 4 changed; CPU against card: 0.0294 mean, 0.123 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0296 / 0.135 / 0.282, 15 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0329 mean, 0.253 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0316 mean, 0.297 largest, 5 changed; CPU against card: 0.0335 mean, 0.333 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0299 / 0.172 / 0.297, 12 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0643 / 0.362 / 0.496, 31 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0331 mean, 0.269 largest, 5 changed (the Arc Pro B70 on the same answers: 0.0355 mean, 0.228 largest, 4 changed; CPU against card: 0.0309 mean, 0.214 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0342 / 0.183 / 0.270, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0768 / 0.356 / 0.575, 36 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### laya-typed-decisions

Evaluated on 103 held-out real requests, 317 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 12 threads); 0.0036 / 0.015 / 0.020, 2 changed; 369 tokens/s | **runs cleanly** (Arc Pro B70); 0.0034 / 0.019 / 0.032, 2 changed; 26,482 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0036 / 0.017 / 0.046, 2 changed; 45,791 tokens/s | **runs cleanly** (RTX 4090); 0.0036 / 0.019 / 0.025, 2 changed; 42,269 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0034 / 0.019 / 0.050, 1 changed; 23,137 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0034 / 0.014 / 0.041, 1 changed; 29,702 tokens/s | **runs cleanly** (RTX 4090); 0.0036 / 0.019 / 0.026, 2 changed; 25,264 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0187 / 0.089 / 0.208, 10 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0195 / 0.084 / 0.293, 11 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0448 / 0.260 / 0.388, 31 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0114 mean, 0.042 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0127 mean, 0.078 largest, 8 changed; CPU against card: 0.0136 mean, 0.084 largest, 10 changed) | **runs cleanly** (Arc Pro B70); 0.0101 / 0.047 / 0.078, 8 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0123 mean, 0.044 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0115 mean, 0.057 largest, 4 changed; CPU against card: 0.0128 mean, 0.055 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0091 / 0.044 / 0.057, 5 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0119 mean, 0.059 largest, 5 changed (the Arc Pro B70 on the same answers: 0.0134 mean, 0.074 largest, 9 changed; CPU against card: 0.0136 mean, 0.079 largest, 10 changed) | **runs cleanly** (Arc Pro B70); 0.0105 / 0.053 / 0.074, 9 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0196 / 0.070 / 0.136, 17 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0154 mean, 0.059 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0167 mean, 0.097 largest, 4 changed; CPU against card: 0.0174 mean, 0.108 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0133 / 0.058 / 0.097, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0226 / 0.098 / 0.125, 16 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### lemondecider

Evaluated on 90 held-out real requests, 272 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0092 / 0.135 / 0.135, 0 changed; 57 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0077 / 0.047 / 0.052, 4 changed; 4,222 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0074 / 0.042 / 0.077, 1 changed; 6,748 tokens/s | **runs cleanly** (RTX 4090); 0.0072 / 0.044 / 0.051, 2 changed; 8,660 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0073 / 0.057 / 0.064, 3 changed; 2,638 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0072 / 0.043 / 0.070, 3 changed; 2,719 tokens/s | **runs cleanly** (RTX 4090); 0.0083 / 0.051 / 0.113, 4 changed; 2,953 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### Nemotron-3.5-Decision-8B

Evaluated on 58 held-out real requests, 172 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0068 / 0.084 / 0.084, 0 changed; 46 tokens/s; a sample of 61 answers | **outside limits** (Arc Pro B70); 0.0048 / 0.097 / 0.098, 0 changed; 3,938 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0045 / 0.051 / 0.089, 0 changed; 7,649 tokens/s | **outside limits** (RTX 4090); 0.0054 / 0.077 / 0.094, 0 changed; 6,056 tokens/s | native, untested by us | **outside limits** (Arc Pro B70); 0.0058 / 0.076 / 0.123, 0 changed; 2,034 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0044 / 0.071 / 0.079, 0 changed; 2,386 tokens/s | **runs cleanly** (RTX 4090); 0.0045 / 0.056 / 0.111, 0 changed; 2,230 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### pplx-v1.2

Evaluated on 79 held-out real requests, 236 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0073 / 0.054 / 0.054, 0 changed; 59 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0085 / 0.067 / 0.074, 2 changed; 3,804 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0070 / 0.037 / 0.051, 0 changed; 6,602 tokens/s | **runs cleanly** (RTX 4090); 0.0080 / 0.051 / 0.074, 1 changed; 8,266 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0079 / 0.044 / 0.061, 2 changed; 2,516 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0077 / 0.046 / 0.059, 1 changed; 2,636 tokens/s | **runs cleanly** (RTX 4090); 0.0079 / 0.045 / 0.072, 0 changed; 2,790 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### pplx-decider-flash-v1.3

Evaluated on 62 held-out real requests, 185 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0073 / 0.049 / 0.049, 0 changed; 74 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0045 / 0.039 / 0.046, 0 changed; 5,347 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0044 / 0.032 / 0.040, 0 changed; 7,158 tokens/s | **runs cleanly** (RTX 4090); 0.0043 / 0.030 / 0.042, 0 changed; 9,006 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0043 / 0.032 / 0.040, 0 changed; 2,843 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0041 / 0.041 / 0.054, 0 changed; 2,799 tokens/s | **runs cleanly** (RTX 4090); 0.0044 / 0.039 / 0.052, 1 changed; 3,185 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### SenseNova-Decision-4B

Evaluated on 106 held-out real requests, 399 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0101 / 0.061 / 0.092, 3 changed | **runs cleanly** (Arc Pro B70); 0.0106 / 0.065 / 0.112, 5 changed; 39.0 s for the 106 requests (219,395 tokens) | **runs cleanly** (Radeon AI PRO R9700); 0.0105 / 0.071 / 0.092, 10 changed; 32.4 s for the 106 requests (219,395 tokens) | **runs cleanly** (RTX 4090); 0.0108 / 0.058 / 0.113, 4 changed; 27.3 s for the 106 requests (219,395 tokens) | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0099 / 0.062 / 0.082, 6 changed; 76.6 s for the 106 requests (219,395 tokens) | **runs cleanly** (Radeon AI PRO R9700); 0.0101 / 0.075 / 0.100, 6 changed; 80.0 s for the 106 requests (219,395 tokens) | **runs cleanly** (RTX 4090); 0.0104 / 0.063 / 0.080, 8 changed; 71.6 s for the 106 requests (219,395 tokens) | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### strands

Evaluated on 699 answers of held-out real requests. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 20 threads); 0.0050 / 0.020 / 0.032, 4 changed; 176 tokens/s | **runs cleanly** (Arc Pro B70); 0.0049 / 0.023 / 0.033, 5 changed; 11,892 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0048 / 0.021 / 0.033, 3 changed; 13,076 tokens/s | **runs cleanly** (RTX 4090); 0.0050 / 0.022 / 0.027, 5 changed; 18,789 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0048 / 0.022 / 0.032, 3 changed; 5,917 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0048 / 0.021 / 0.032, 6 changed; 5,267 tokens/s | **runs cleanly** (RTX 4090); 0.0051 / 0.021 / 0.035, 9 changed; 6,534 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.0165 / 0.072 / 0.118, 15 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0157 / 0.055 / 0.107, 7 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0660 / 0.253 / 0.308, 79 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0148 mean, 0.047 largest, 7 changed (the Arc Pro B60 on the same answers: 0.0128 mean, 0.046 largest, 3 changed; CPU against card: 0.0144 mean, 0.049 largest, 6 changed) | **runs cleanly** (Arc Pro B60); 0.0096 / 0.044 / 0.059, 10 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0153 mean, 0.042 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0135 mean, 0.055 largest, 4 changed; CPU against card: 0.0146 mean, 0.049 largest, 6 changed) | **runs cleanly** (Arc Pro B70); 0.0099 / 0.042 / 0.060, 11 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0200 mean, 0.071 largest, 10 changed (the Arc Pro B60 on the same answers: 0.0211 mean, 0.085 largest, 9 changed; CPU against card: 0.0145 mean, 0.043 largest, 7 changed) | **outside limits** (Arc Pro B60); 0.0152 / 0.074 / 0.105, 22 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0194 mean, 0.077 largest, 5 changed (the Arc Pro B60 on the same answers: 0.0168 mean, 0.064 largest, 5 changed; CPU against card: 0.0210 mean, 0.069 largest, 8 changed) | **outside limits** (Arc Pro B60); 0.0132 / 0.057 / 0.072, 12 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0290 mean, 0.091 largest, 10 changed (the Arc Pro B60 on the same answers: 0.0307 mean, 0.111 largest, 13 changed; CPU against card: 0.0376 mean, 0.159 largest, 13 changed) | **outside limits** (Arc Pro B60); 0.0236 / 0.102 / 0.121, 26 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

### thx-02

Evaluated on 79 held-out real requests, 236 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0087 / 0.049 / 0.049, 0 changed; 58 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0072 / 0.048 / 0.066, 1 changed; 3,804 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0067 / 0.045 / 0.061, 1 changed; 6,563 tokens/s | **runs cleanly** (RTX 4090); 0.0077 / 0.052 / 0.075, 0 changed; 8,173 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0075 / 0.050 / 0.071, 1 changed; 2,516 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0073 / 0.057 / 0.066, 3 changed; 2,633 tokens/s | **runs cleanly** (RTX 4090); 0.0084 / 0.093 / 0.116, 4 changed; 2,794 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| w4a8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| int4, critical sections int8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| int4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4, critical sections fp8 | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |

No build yet, their real models are not calibrated: decider-4b.
<!-- /builds:all -->

## Sources

- Compiler probes, 2026-12-27, no card used: the LLVM 24 assembler of the ROCm build image for gfx1201 and gfx1250; `ptxas`
  13.2 for sm_86 (refuses FP8), sm_89 (takes E4M3 x E4M3, refuses E2M1) and sm_90a (refuses E2M1).
- oneDNN data types: Xe2-HPG has no native f8 or f4, Xe3p-LPG has f8, Xe3p-XPC has f8 and f4.
  <https://uxlfoundation.github.io/oneDNN/dev_guide_data_types.html>
- CUTLASS on Blackwell: `mx_float8/6/4_t` with `ue8m0` scales per 32, `nv_float4_t` with `ue4m3` scales per 16, SM100 and SM120.
  <https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/blackwell_functionality.html>
- AMD MI350: matrix cores with MXFP8, MXFP6 and MXFP4. <https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html>,
  <https://rocm.blogs.amd.com/software-tools-optimization/matrix-cores-cdna/README.html>
- The plugin's instruction table and kernels: <https://github.com/NeuralNotwerk/vllm_r9700_mod>
- Apple: FP8 products on an M4 Max, and the macOS 27 requirement: <https://arxiv.org/abs/2606.12765>; the tensor types and
  the scale plane: <https://developer.apple.com/videos/play/wwdc2026/330/>; M5 and `matmul2d`:
  <https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf>
- MLX: <https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html> and its kernels,
  <https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/fp_quantized.h>
- Rates at 300 W: [prior-art-kernels.md](prior-art-kernels.md). Our own rates: the backends' READMEs.
