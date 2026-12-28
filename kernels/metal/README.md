# Glint Metal backend (Apple silicon GPUs)

`libglint_metal.dylib` implements `../glint_backend.h` on the GPU of a Mac with Apple silicon: the stage, block and
whole-forward levels, every operation and feature flag the CPU backend reports. Small-float builds (`fp8`, `mxfp8`, `mxfp4`,
`nvfp4`) are written and **have never run on a Mac**: see "Small floats". `glint_graph_load`, which no backend has, returns an error. Written and tested on one M4, with tiny random models only: **no real model has run on it**. It is meant to
open on M1 and later (never tried) and refuses other GPUs.

| File | What |
|---|---|
| `glint_metal.mm` | the C ABI: devices, memory, uploads, command buffers, stages, blocks, graph (Objective-C++) |
| `shaders/params.h` | the constants of every kernel, read by both the shaders and the host |
| `shaders/common.metal` | masks, activations, reading constants of any float type |
| `shaders/stages.metal` | quantizer (sign flip, Hadamard-128 inside a simdgroup, rms, round half even, clamp), the integer product on simdgroup matrices, norms, gates, convolutions, linears, head |
| `shaders/attention.metal` | rotary embedding and query/key norms, softmax, attention without tensor operations |
| `shaders/gdn.metal` | gated delta net |
| `shaders/tensor.metal` | what runs on Metal 4 tensor operations: the integer products, attention's two products, the linears |
| `shaders/float8.metal` | small-float products decoded in the shader, and the quantizers of small-float rows |
| `shaders/float8_native.metal` | the same products on Metal 4.1's FP8 and MX operand types (macOS 27) |
| `tests/bench_stack.cpp` | times whole forwards of random models at real widths, through the ABI, on any backend |
| `../probe/metal/` | the measurements behind the choices below: integer products, float weight formats |

## Design

- **The integer product.** Metal has no integer matrix instruction as such; Metal Performance Primitives has
  `tensor_ops::matmul2d`, whose documented operand types include int8 x int8 and int8 x int4 with an int32 result (Metal 4,
  macOS 26; int4 needs 26.4). A simdgroup computes a 32 x 32 tile into a cooperative tensor (registers) over the whole K,
  scales it once and writes float16. The weight is read as uploaded, 4-bit codes packed two a byte.
- **Without tensor operations** (older systems, or `gemm=simd`) the product runs on `simdgroup_float8x8`: the codes are
  widened to float32, at most 1,024 products are summed before the sum moves to int32, so every float is an exact
  integer (1,024 * 2^14 = 2^24).
- **Exactness is checked, not assumed.** When a device is opened, the product in use is compared with plain arithmetic
  on random and extreme codes; tensor operations that fail are not used, and a device that fails both is not opened.
- **Command buffers.** An operation encodes and returns. A block ends its command buffer so that the GPU works while the
  next is encoded; only calls documented as synchronous wait. Errors on the GPU are reported by the next of those.
- **Memory** is shared by the CPU and the GPU. An upload of 256 KiB or more is not copied: its pages get a second,
  copy-on-write mapping that the Metal buffer owns, so the caller may free or change its own afterwards, as the ABI
  allows. Request buffers are pooled by size.
- **Precision.** Buffers are float16 (`float=32`: float32; and those of `glint_buffer_alloc_f32`); all arithmetic is
  float32 except attention's and the linears' products, whose float16 operands are summed in float32.
- **Attention** takes query rows in ranges that keep the scores under `attn_mb`, and under a window only the keys the
  range can see.
- **Gated delta net.** The columns of a head's state never mix, so a thread owns one column, in threadgroup memory. Rows run
  in batches of 512, the state carried in a buffer; branches run side by side from a copy of the state's.

## Build and run

    kernels/metal/build.sh                  # target/backends/libglint_metal.dylib; "build.sh bench": also build/bench_stack
    gds backend --backend metal --backend-dir target/backends
    GLINT_TEST_BACKEND=$PWD/target/backends/libglint_metal.dylib cargo test --release

Apple's command-line tools are enough: the shaders are inside the library as text and the system compiles them when a
device is opened (1.5 s the first time, 0.15 s from its cache). It works over ssh. If a C++ build cannot find `<cstdio>`, the
tools have a stale `usr/include/c++`; `build.sh` names the SDK's own headers, and for other builds set
`CPLUS_INCLUDE_PATH=$(xcrun --show-sdk-path)/usr/include/c++/v1`.

Options (`--backend-opt "k=v;k=v"`): `device=N`, `float=16|32`, `gemm=auto|tensor|simd`, `fp8=auto|native|decode`, `a4=0` (do not list 4-bit
activations, see below), `attn_mb=N` (256), `pool_mb=N` (2048), `copy=1` (copy uploads), `profile=1` (time of every kernel,
on stderr at close; every kernel then waits), `level=stages|blocks|graph`.

**Precisions listed:** 8 x 8; 4-bit weights x 8-bit activations, packed, where tensor operations run; and 4-bit activations
with either. There is no int4 x int4 product (`matmul2d` takes 4-bit integers on the weight side only), so 4-bit activations
are widened to a byte: exact, and no faster. A 4-bit weight saves memory and bandwidth, not arithmetic: its measured rate is the same within
noise, so both are listed at rate 1.

## Proven so far (M4, macOS 26.6.2, 2026-12-27)

- `cargo test --release` with this backend: conformance 25 of 25 and every graph test (2 laya, 1 lfm2, 1 nemotron, 3 plain
  attention, 8 on the Qwen3.5 trunk, all there were), with the default options, `float=32`, `gemm=simd`, both, `a4=1`, `a4=1;gemm=simd`,
  and `copy=1;attn_mb=1;pool_mb=0`. Clean under Metal's API and shader validation.
- **Golden checks** on a tiny random model of each of 13 releases (`calib/*/tiny.py`, synthetic requests, calibrated): d1,
  d1-Omni, lfm2, laya, decider, decider4b, d3, intern, h2o, pplx, sensenova, strands, nemotron; `w8a8` and `w4a8`; stages, blocks
  and graph: all 78 pass, every integer sum bit for bit the simulation's, quantizer codes at most 0.65% apart by one step.
  Also at the graph level with `gemm=simd;a4=1` (26 of 26).
- **Pictures and sound**: features of tiny d1 and d1-Omni models against the release's float model, 18 synthetic pictures
  and clips: relative error at worst 4.1e-5 (held to 1e-3), the same as the CPU backend's.
- **Answers** of the tiny models, 24 synthetic requests each, against the CPU backend (float32): with `float=32` mean 0.0005 to
  0.006 for all but strands; with float16 0.002 to 0.024. Strands' random model is the most sensitive: float16 0.026 (`w8a8`) and
  0.047 (`w4a8`). The control explains it: the Python simulation with its products' inputs and outputs rounded to float16
  sits 0.023 and 0.039 from the CPU backend, and in float32 0.010 and 0.016 (this backend with `float=32`: 0.006 and 0.011).
  Some of these miss the holds set for real models; a random model cannot be judged by them.

## Measured (the same M4, 10 GPU cores)

### Low Power Mode off

The speed to expect of this chip (2026-12-27, AC power). Whole forwards of random stacks at real widths (`tests/bench_stack`, one
chain), tokens a second:

| Stack | 128 tokens | 512 | 2,048 | 8,192 |
|---|---|---|---|---|
| 2B class, Qwen3.5 trunk (24 layers of 2,048), `w8a8` | 821 | 856 | 823 | 789 |
| the same, 4-bit weights | 830 | 867 | 847 | |
| the same, `gemm=simd` | 670 | 637 | 440 | |
| 2B class, d1 trunk (24 layers of 2,048), `w8a8` | 900 | 948 | 924 | 747 |
| 4B class, Qwen3.5 trunk (32 layers of 2,560), `w8a8` | 339 | 349 | 339 | 315 |
| the same, 4-bit weights | 337 | 342 | 340 | |
| CPU backend, 6 threads: 2B Qwen3.5 / 2B d1 / 4B | 185 / 190 / 75 | 185 / 171 / 68 | 167 / 147 / 57 | |

Products, x10^12 a second: int8 x int8 1.54, int8 x int4 1.55, simdgroup matrices 1.41; float16 rows against float16 or bfloat16
weights 1.79, int4 1.62, FP8 decoded 1.23, MXFP4 1.27, NVFP4 1.27. Ten minutes without a pause (2B class, 512 tokens): 852 tokens a
second falling to about 775, some 9% below the first minute; macOS recorded no thermal warning.

### Low Power Mode on

The first measurements, with macOS Low Power Mode on and the laptop in use. The product rate of the probe moved between 0.4 and
1.6 x10^12 a second from run to run; a long run sat near the lower half. Whole forwards are 1.1 to 2.5 times faster with the mode off.

| Product, 768 x 6,144 x 2,048 | x10^12 products/s, full clock | lower clock |
|---|---|---|
| `matmul2d` int8 x int8, the one used | 1.54 | 0.7 |
| `matmul2d` int8 x int4, the one used | 1.56 | 0.5 to 1.05 |
| simdgroup matrices, the fallback | 0.97 | 0.43 to 0.84 |
| float32 dot products, plain | 0.45 | |
| int8 through MPSMatrixMultiplication | 0.41 | 0.28 |
| plain int32 arithmetic | 0.31 | |

Whole forwards of random stacks at real widths (`tests/bench_stack`, one chain, best of three or more):

| Stack | 128 tokens | 512 | 2,048 | CPU backend, 6 threads, 512 |
|---|---|---|---|---|
| 2B class, Qwen3.5 trunk (24 layers of 2,048), `w8a8` | 257 ms | 1.15 to 1.30 s | 4.9 to 6.3 s (415 to 323 tok/s) | 5.7 s (90 tok/s) |
| the same, `w4a8` | | 1.16 s | 4.9 s | |
| the same, `gemm=simd` | | 1.61 s | | |
| 2B class, d1 trunk (24 layers of 2,048) | 161 ms | 1.16 s | 5.3 s (386 tok/s) | 6.0 s (85 tok/s) |
| 4B class, Qwen3.5 trunk (32 layers of 2,560), `w8a8` | 816 ms | 3.18 s | 13.8 s (149 tok/s) | 14.2 s (36 tok/s) |

78% of the time is the integer product, 13% the gated delta net, 3% attention. 32,768 tokens run through a 4-layer stack in 19 s
without trouble. **Five minutes without a pause** (2B class, 512 tokens): 402 tok/s in the first ten seconds, 348 to 396
after, 413 at the end; macOS recorded no thermal warning. So no throttling was seen beyond the noise, at Low Power Mode's clocks.

Tiny models through `gds serve` on the same machine, 12 synthetic requests, best of four each: d1 11 ms at 395 tokens and 50 ms
at 3,183 (CPU backend 34 and 439); decider 4 ms at 504 and 17 at 2,022 (33 and 104); laya 15 ms at 466 and 359 at 8,611 (51 and 921).

## Small floats

**State: written on Linux, type-checked against stand-in declarations of Apple's headers, NEVER RUN on a Mac.** The shaders have
not met Apple's compiler. If one does not compile, or fails the check below, only the small-float formats go away.

- Listed in `glint_get_float_formats`: fp8, fp8 with E5M2 elements, mxfp8, mxfp4, nvfp4 and fp4 weights with E4M3 activations,
  and nvfp4 with nvfp4 activations. They need Metal 4 tensor operations (macOS 26).
- **Decoded** (`shaders/float8.metal`): the weight stays on the GPU as uploaded, one byte or half a byte a code. A simdgroup
  decodes its 32 rows, 64 columns at a time, to float16 in threadgroup memory and `matmul2d` multiplies there. Rows of
  activations are held as float16 values of their codes. Every value is exact; the sums are float32.
- **Native types** (`shaders/float8_native.metal`): from macOS 27 the weight can be the operand itself, with E8M0 scales as the
  tensor's second plane. Used when it compiles and passes the check. NVFP4 stays decoded: Metal has no E4M3 scales.
- `fp8=decode` keeps to the first, `fp8=native` refuses to open without the second; `auto` prefers the native types. On an M4
  they may be no faster ("Whether the hardware computes in them", below): time both before trusting `auto`.
- **Checked at open**: a small random product in each format against float64 arithmetic, to 1e-5 of its size.

To test on a Mac, in this order:

    kernels/metal/build.sh && gds backend --backend metal --backend-dir target/backends      # lists the formats, or says why not
    export GLINT_TEST_BACKEND=$PWD/target/backends/libglint_metal.dylib
    cargo test --release --test backend_conformance
    GLINT_TEST_BACKEND_OPT=fp8=decode cargo test --release --test backend_conformance
    GLINT_TEST_BACKEND_OPT=fp8=native cargo test --release --test backend_conformance       # macOS 27
    cargo test --release --test backend_conformance -- --ignored --nocapture product_rates  # and with each option

## Float weight formats

What the system and the chip offer. "The formats": FP8 (E4M3) with a scale a row; MXFP8 and MXFP4 (E4M3 and
E2M1 values, one power-of-two E8M0 scale for every 32); NVFP4 (E2M1, one E4M3 scale for every 16).

**What Metal has as operand types**

| Type | Metal 4.0 (macOS 26) | Metal 4.1 (macOS 27) |
|---|---|---|
| float16, bfloat16, float32 | yes | yes |
| int8, uint8 | yes | yes |
| int4, uint4 | yes, from SDK 26.4 | yes |
| int2, uint2 | no | yes |
| FP8 E4M3, E5M2 | no | yes |
| FP4 E2M1 | no | yes |
| E8M0 block scales, one for every 32 values | no | yes, as a second plane of the tensor |

The second column is the Metal Shading Language Specification 4.1 [1] (section 2.21, table 2.14) and Apple's feature tables [2]
("Tensor limits by data type": FP8, FP4 and the integer types "support block scaling"; tensors from family Apple7 on);
Apple's WWDC26 session 330 [3] shows MXFP8 written this way. So **MXFP8 and MXFP4 are Metal formats from macOS 27 on**. NVFP4
is not one: no E4M3 scale and no block of 16 is described there; its E2M1 values are, and the scales would be the kernel's work.
The first column was also asked of the compiler on this M4 with macOS 26.6.2 (`../probe/metal/probe_float.mm`): it knows
none of the FP names and refuses Metal 4.1.

**Whether the hardware computes in them** is a different question, and Apple's documents do not answer it for the M4. The
session credits acceleration to the "neural accelerator" in each core of the M5. One third-party measurement found FP8
`matmul2d` on an M4 Max emulated on the shader cores, at 0.94 times float16 [4]. An M4 here could not be asked: that needs
macOS 27.

**Measured on this M4 (macOS 26.6.2)**, `probe_float`: 768 rows of float16 against 6,144 x 2,048 weights, x10^12 products/s:

| Weights | Rate | |
|---|---|---|
| float16 | 1.79 | native operand |
| bfloat16 (rows too) | 1.79 | native operand |
| int4 | 1.64 | native operand |
| FP8 E4M3 | 1.23 | decoded to float16 in the shader, 64 columns at a time |
| MXFP4 | 1.28 | the same, block scale applied |
| NVFP4 | 1.28 | the same |

The best of five, twice (the second time FP8 0.80, MXFP4 1.16, NVFP4 1.18: the clock moves); the int8 x int8 product measured 1.54 in a session at a similar clock. So
on this chip every format ends in the same float arithmetic: a small format saves memory and costs about 30% of the product
rate to decode. These figures are for float16 activations; activations in FP8 or FP4 would be decoded as well.

**What MLX's formats are.** `mlx.core.quantize` [5] has four modes. `affine`, the default and what "4-bit" MLX models
normally are, is **integer**: unsigned codes with a scale and a bias for each group of 64, no floating-point format. `mxfp4`
and `mxfp8` are the OCP formats above (E2M1 / E4M3, E8M0 scale a 32); `nvfp4` is E2M1 with an E4M3 scale a 16. Its Metal
kernels [6] decode them in the shader and multiply in float or half: supported in software, not run natively. A file
labelled MXFP4 therefore runs on an M4 in MLX, at the cost of a decode.

Sources: [1] https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (4.1, 2026-06-04).
[2] https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf (2026-10-23).
[3] https://developer.apple.com/videos/play/wwdc2026/330/.
[4] https://arxiv.org/abs/2606.12765, as cited in `docs/prior-art-kernels.md`.
[5] https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html.
[6] https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/fp_quantized.h.

## Not yet done

- No real model has run: tiny random models and random stacks only, so no answers over an evaluation set.
- Only an M4 with macOS 26.6 was used. M1 to M3 (simdgroup path likely), M5 (its neural accelerators) and macOS 27 are untested.
- 4-bit activations have no product of their own (above). Small-float products are written and have not run.
- The tanh GELU and the multi-axis rotary embedding (pictures on the Qwen3.5 trunks) pass their conformance case; no picture
  request of those families has run here.
- Blocks and the graph run the stages in order, encoded together; there is no fused kernel.
- The product tile (32 x 32, one simdgroup) was chosen on one shape on one chip.

Open from a review on Linux, by reading (2026-12-27):

- **Rebuild and repeat the tests above first.** The review changed `glint_metal.mm` without a Mac: a failed command encoder no
  longer leaves an empty command buffer behind, threadgroups are held to what a pipeline allows, sizes past the shaders'
  32-bit indices and a missing group list are refused, `glint_sync(NULL)` fails cleanly. Only type-checked, against stand-in
  declarations of Apple's headers. The results above are from the code before these changes.
- Uploads that are not copied (`adopt`) are mapped copy-on-write. Pages of a mapped model file that nobody has touched may still
  be read from the file later, so rewriting the file in place under a running server could change the weights, which the ABI
  does not allow for. Try it on the Mac; `copy=1` is safe. The mapping has also never held a file of several GB, nor a model
  near `recommendedMaxWorkingSetSize`.
- The check at open covers one shape (37 rows, 70 outputs, 1,408 wide). `gemm=simd` with a width that is not a multiple of 4 runs
  another path, which the check does not see (quantized widths are multiples of 128, so no model file reaches it).
- If the 4-bit product fails its check or does not compile (macOS 26.0 to 26.3 have no int4 operand), the 8-bit tensor product
  is dropped with it and everything runs on simdgroup matrices: exact, but slower than need be, and only `device_name` says so.
- On systems before macOS 26 the request for Metal 4 shaders is expected to return an error; if it raises an exception instead,
  the device does not open unless `gemm=simd` is given.
- Freed request buffers up to `pool_mb`, and all memory for host arrays, are kept until the device is closed.
