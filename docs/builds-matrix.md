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
| **nvfp4** (NVIDIA) | E2M1 | per 16, E4M3 | one float32 per tensor; Glint's per row covers it |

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
| Apple M4 (Metal 4): not built, not tested | no matrix unit: shader arithmetic | the same | **no**: to fp16 | **no**: to fp16 | **no**: applied in the shader |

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
| mxfp8 | exact only if no element leaves E4M3's range | exact over 23 octaves of block exponent |
| nvfp4 | no: an E2M1 value times an E4M3 scale needs 6 significant bits | always exact |

- **E4M3 bytes** are the fast path of the R9700 and the 4090 (fp8 x fp8, float32 sums).
- **fp16** is the fast path of the Intel cards, which have nothing narrower in floating point.
- The price of folding block scales in at upload: mxfp4 takes one byte per weight on the card (two on Intel). The file stays
  4-bit. Decoding packed 4-bit codes inside the kernel, as the plugin does, would save card memory and is not written.

### Apple Silicon: what Metal offers, and what a Glint backend would need

Nothing here is built or tested. This is from documents and other people's measurements.

- **The M4 GPU has no matrix unit.** Apple's "neural accelerators" in the GPU came with the A19 and M5. On an M4 Max, Metal's
  `matmul2d` runs as ordinary shader arithmetic, and the 8-bit float version reaches 0.94 of the fp16 rate. So on an M4 every
  small float is decoded to fp16 in the shader: a smaller file and less memory traffic, not faster products.
- **The 8-bit and 4-bit float tensor types need macOS 27** and Metal 4.1. A library built for them refuses to load on 26.5. On
  macOS 26 a backend has to decode the bytes itself, which is a few shader instructions.
- **What "MXFP4" means in MLX.** `mx.quantize` has the modes `mxfp4` (E2M1, E8M0 per 32), `mxfp8` (E4M3, E8M0 per 32) and
  `nvfp4` (E2M1, E4M3 per 16): the same grids and layouts as above, without a row scale. Its Metal kernels decode each weight and
  multiply it with *unquantized* float activations. The conversion takes the nearest value, with no calibration.
  Community files made with it are therefore rounded files, and not what Glint publishes.
- **M5** is said to accelerate `matmul2d`. For which of these types is not established here.

| Build | What a Metal backend would need on an M4 |
|---|---|
| w8a8, w8a8e | An int8 product in shader arithmetic with exact int32 sums. The rotation and quantizer are ordinary shaders. |
| mixed int4/int8, w4a4 | The same kernel with codes unpacked. No speed gain expected, only memory. |
| fp8 | Bytes held as they are, decoded to fp16 in the kernel, float32 sums. |
| mxfp4, mxfp4+fp8 | The fp8 kernel: this format folds into E4M3 bytes at upload. Or packed codes decoded in the kernel, for memory. |
| mxfp8, nvfp4 | fp16 weights from the upload, exact, at twice the memory of fp8. |

Memory bandwidth will limit such a machine before the products do, so the smaller files are the ones to try first. That is an
expectation, not a measurement.

## Is a float build worth having?

| Against `w8a8` (calibrated int8) | R9700 | RTX 4090 | Intel Xe2 | CPU |
|---|---|---|---|---|
| fp8 raw product rate | about the same: 330 against 334 TFLOP/s at 300 W | same instruction shape; not measured | about 1/1.8 of int8 (fp16 path, measured) | several times slower |
| fp8 weight memory on the card | same | same | twice | four times |
| Benefit | no rotation before each product; rows with outliers keep their small values | the same | none in speed or memory | none; it is the reference |

- E4M3 has 3 fraction bits. A value is off by up to 1/16 of itself, whatever its size. The rotated int8 codes are finer than
  that for almost every value. So fp8 should not be expected to beat `w8a8` on accuracy, and the one measurement agrees:
  d1-2B with fp8 weights and *float* activations had a mean difference of 0.0055, against 0.0049 for `w8a8`.
- FP8 activations add noise on top of that. The builds here have them, because the R9700 and the 4090 multiply FP8 only by
  FP8 (ptxas refuses `e4m3.f16`). How much they cost has not been measured on a real model.
- `mxfp4` has fewer steps than int8 and runs at the fp8 rate. Its gain is a smaller file. For speed at 4 bits these cards
  want integer codes.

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
