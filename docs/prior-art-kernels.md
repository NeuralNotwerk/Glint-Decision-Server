# Prior art for integer matrix kernels: llama.cpp, vLLM, Radiance, Basalt, DwarfStar 4

Survey written 2026-12-25 (9:30 PM EST) to prepare Glint's ROCm/HIP and CUDA backends and inform
the SYCL one. Read-only source review plus two on-card probes of a few seconds each (section 7).
No engine code was copied into this repository.

What Glint needs from a backend: `y[T x O] int32 = A[T x K] x W[O x K]^T`, signed symmetric codes,
no zero point, at s8 x s8 and s4 x s4, one scale per weight row applied after; T up to ~13,000,
K and O in {512, 2048, 6144, 7680}; fp16 glue. The model is non-causal, so only GEMM and dense
attention paths matter.

## 1. Summary

| Finding | Evidence |
|---|---|
| **4-bit x 4-bit doubles the multiply rate on all three vendors**, not only Intel. | RDNA4: `v_wmma_i32_16x16x32_iu4` issues at the rate of `v_wmma_i32_16x16x16_iu8` (measured 281.6 vs 140.6 x10^12 MAC/s, 2.00x). Ada: `mma m16n8k64 s4` vs `m16n8k32 s8` measured 357.3 vs 178.1 x10^12 MAC/s, 2.01x. Section 7. |
| 4-bit weights with 8-bit activations gain little speed (5 to 17%, from memory traffic) and half the weight memory. | No mixed-width matrix instruction exists on RDNA4, and the sm_89 assembler rejects one; every engine widens the nibbles to bytes and uses the 8-bit instruction; Glint does it in registers since 2026-12-27, R9700 90 against 84 and RTX 4090 100 against 86 x10^12 MAC/s (Radiance `pf_dq8`, llama.cpp `load_tiles_q4_0`, Basalt `nvfp4_frag_s8`). |
| No surveyed engine has Glint's exact kernel (whole-K int32, s4 x s4, per-row scale) at production quality. | Closest: Basalt `i8_gemm.cu` (s8 x s8, whole-K int32, token scale x row scale; Blackwell-only build), Radiance `r4d_gemm_i8a8` (s8 x s8, int32 per 128/256 of K), and this box's own `vllm_r9700_mod/csrc/w4a4_int.hip` (the only s4 x s4 kernel found, unblocked and slow). |
| Every engine tunes per vendor, and they chose differently. | Section 8.3. |
| Basalt identified with confidence. "Darkstar4" not found under that name; the nearest match is DwarfStar 4 (`ds4`), surveyed as a candidate only. | Section 5, 6. |

Licences: all five can be reused in an Apache-2.0 project with notices (Radiance, vLLM,
vllm_r9700_mod: Apache-2.0; llama.cpp, Basalt, ds4: MIT; Basalt's `i8_gemm.cu` carries an
Apache-2.0 notice from NInfer). The exception is tcclaviger's prebuilt `.so` kernels in the vLLM
images, which ship without a licence: ideas only.

## 2. llama.cpp (ggml-cuda, its HIP build, Vulkan, Metal, OpenCL)

Checkout `/tmp/claude-1000/s/768659983884/scratchpad/sycl-review/llama.cpp`, commit `6a72ead8`
(2026-12-20). MIT. Paths relative to `ggml/src/`. The SYCL backend is covered in
`llamacpp-sycl-review.md` and is not repeated.

- **Backends.** CUDA; HIP is the same sources (`ggml-hip/CMakeLists.txt:62-73` globs
  `../ggml-cuda/*.cu`; `ggml-cuda/vendors/hip.h:186-231` derives `RDNA3`/`RDNA4`/`CDNA*` macros).
  Vulkan, Metal, OpenCL separately.
- **Integer primitives exist at 8-bit, on every tensor-core vendor** (`ggml-cuda/mma.cuh`):

  | Target | Instruction | Lines |
  |---|---|---|
  | NVIDIA Ampere+ | PTX `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` and `...m16n8k32...` | 1073-1101 |
  | NVIDIA Turing | 2 or 4 x `m8n8k16` s8 | 1082-1113 |
  | RDNA4 | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, flag)`, two calls for K=32 | 1477-1478, 1595 |
  | RDNA3 | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` | 1483-1484, 1600 |
  | CDNA | `__builtin_amdgcn_mfma_i32_16x16x32_i8`, `mfma_i32_32x32x16_i8` (CDNA3/4); `16x16x16i8`, `32x32x8i8` (CDNA1/2) | 1465-1501, 1584 |

  Scalar fallback `ggml_cuda_dp4a` (`common-math.cuh:32-70`): `__dp4a` on NVIDIA,
  `__builtin_amdgcn_sudot4(true, a, true, b, c, false)` on RDNA3/4, `sdot4` on older AMD.
- **Not a whole-K integer GEMM.** MMQ (`mmq.cuh`, `mmq-vec-dot.cuh:143-283`) quantizes float
  activations on the GPU per call to Q8_1 (`quantize.cu:596-690`: amax per 32 values, 127/amax,
  round). Both weight and activation scales vary along K, so each `mma` covers 32 values into a
  zeroed int32 tile and is converted at once: `sum += C.x[l]*dA*dB` with a float `sum`.
- **4-bit: no.** Q4_0 nibbles are unpacked to bytes in shared memory
  (`mmq-load-tiles.cuh:266-267`, `__vsub4((qs0 >> 0) & 0x0F0F0F0F, 0x08080808)`). No `iu4`, no
  PTX `.s4`/`.u4` anywhere (repo-wide grep). The only 4-bit tensor-core op is Blackwell FP4
  (`kind::mxf4nvf4 ... m16n8k64 ... e2m1.e2m1`, `mma.cuh:1279-1301`): float operands, f32
  accumulator, not available on a 4090 or on AMD.
- **Blocking.** `MMQ_ITER_K 256`, `MMQ_NWARPS 8`, `MMQ_TILE_NE_K 32` (`mmq-config.cuh:9-29`);
  weights and activations both staged in shared memory; stream-K with a fixup kernel
  (`mmq.cuh:745-885`). Needs 48 KiB shared memory a block.
- **Per-vendor tuning.** Separate tile tables: Ampere+ 256 threads, 128 weight rows x 8..128
  activation columns, stream-K on (`mmq-config-ampere.cuh:70-153`); RDNA4 128 threads / 64 rows
  for <= 64 columns and 256 threads / 128 rows above, occupancy 2, stream-K off
  (`mmq-config-rdna4.cuh:27-90`).
- **Dispatch at thousands of rows.** RTX 4090: MMQ with s8 `mma.sync` at any batch
  (`mmq.cu:470-472`). RDNA4: MMQ always, comment "For RDNA4 MMQ is consistently faster than
  dequantization + hipBLAS" (`mmq.cu:529-531`). RDNA3 and CDNA fall back to float above
  128/256 columns for some types (`mmq.cu:488-527`).
- **Flash attention.** Float only (`fattn-mma-f16.cuh`, half in, float out); the quantized-KV
  variant is scalar `dp4a` with float scaling per block (`fattn-vec-quant.cuh:122-279`).
- **Vulkan.** Integer multiply exists at 8-bit: `mul_mmq.comp` (`dotPacked4x8EXT`) and
  `mul_mmq_cm1.comp` (`GL_KHR_cooperative_matrix`, `coopmat<int8_t>` x `coopmat<int8_t>` into
  `coopmat<int32_t>`, lines 317-337), enabled only for RDNA3/RDNA4 (`ggml-vulkan.cpp:2612-2613`).
  Float accumulate per 32-value block; Q4_0 unpacked to bytes.
- **Metal.** No integer matmul. `mul_mm.metal` dequantizes to half/float and uses
  `simdgroup_float8x8`; `mul_mm_tensor.metal` dequantizes and calls `mpp::tensor_ops::matmul2d`
  with a float destination.
- **OpenCL.** `gemm_noshuffle_q8_0_q8_1_dp4a.cl` and about 30 siblings: scalar
  `dot_acc_sat_4x8packed_ss_int` per 32-value block, float accumulate (Adreno-oriented).
- **Speed.** None recorded in the tree. `docs/build.md:338-339`: kernels "tuned primarily for
  RTX 3000/4000".
- **Useful to Glint.** The `tile<>` types, the int `mma()` overloads and `load_ldmatrix` layouts
  in `mma.cuh` (all vendors in one file), and the stream-K skeleton. The epilogue must change to
  keep the int32 tile across the whole K.

## 3. vLLM as deployed on this box

Apache-2.0 (vLLM, `vllm_r9700_mod`, `vllm-xpu-kernels`). Sources read on disk; tcclaviger's
kernels are binaries only and were disassembled in a GPU-less container.

| Platform | Scheme | What multiplies | Integer? |
|---|---|---|---|
| R9700 | MXFP4 W4A8 / W4A4 dense (`vllm_r9700_mod`) | Triton GEMM, FP8 x FP8 `tl.dot` per 32-wide block; nibbles widened E2M1 -> E4M3 in registers | No, float |
| R9700 | **INT4 W4A4 dense** (`vllm_r9700_mod/csrc/w4a4_int.hip`) | `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` (line 100), int32 per scale group, then f32 with both scales (105-117) | **Yes, s4 x s4** |
| R9700 | FP8 W8A8 (fp8dense seats, upstream) | `torch._scaled_mm` | No |
| R9700 | tcclaviger MXFP4 / FP8 / W4A16 | libr4d and `libfp8hip_gemm.so`: `v_wmma_f32_16x16x16_fp8_fp8` or `_f16` | No |
| RTX 4090 | FP8 W8A8 | CUTLASS `cutlass_scaled_mm`, sm89 tensor op (the embed server's log confirms the selection) | No |
| RTX 4090 | INT8 W8A8 | `CutlassInt8ScaledMMLinearKernel`: `ElementAcc = int32_t`, instruction shape 16x8x32, tiles 32x64x128 to 256x128x64, 5 stages (`csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c2x.cuh:49-50,85`, `scaled_mm_c2x_sm89_int8_dispatch.cuh:19-22`) | **Yes, s8 x s8**; nothing here serves with it |
| RTX 4090 | W4A16 (AWQ/GPTQ/AutoRound) | Marlin | No (4-bit weights, fp16 activations) |
| RTX 4090 | CUTLASS W4A8, Machete | refuse below sm90 | n/a |
| Intel XPU | INT4 / FP8 / MXFP4 | `torch.ops._xpu_C.*` (oneDNN matmul primitives, statically linked) | W4A16 float; W4A8 has int8 activations, accumulator unknown |

- **The s4 x s4 kernel already on this box** (`w4a4_int.hip`, Apache-2.0, our own repository):
  activations `[M, K/2]` bytes, two signed nibbles a byte, weights the same; each lane loads 8
  contiguous bytes at `k/2 + (lane/16)*8` from global memory, no LDS; block = 4 waves x 4
  N-subtiles (16 token rows x 256 weight rows). It is correct but not blocked: the README's
  figures for 4096 x 2048 at M = 4096 are 1,781 us against BF16's 605 us, which is about
  19 x10^12 MAC/s, 7% of the instruction's measured ceiling. It proves the builtin and the
  packing, not the speed.
- No `__dp4a`, `sdot4`, cuBLAS int8 or TensorRT path is used anywhere in these stacks.
- Upstream vLLM on gfx1201 silently downgrades integer-activation configs (W4A8 MXFP4 to W4A4
  emulation, INT4 W4A4 to W4A16), per the plugin README; not re-verified.
- Speed recorded: Qwen4-35B W4A8 on two R9700s, 86 tok/s at one stream, 684 at 16, prefill
  5.0-5.3k tok/s (`qwen4-bench/LEDGER.md`).
- Not verified: that Triton's FP8 `tl.dot` lowers to the fp8 WMMA; oneDNN internals on XPU.

## 4. Radiance (the gfx1201 engine serving this box)

Checkout `/storage/inference_servers/third_party/radiance`, branch `pp-dual`, commit `03f337b`
(2026-12-15). Apache-2.0 with a NOTICE listing contributors; code can be reused with the notice.
The most relevant prior art for the HIP backend.

- **Backends.** HIP only, one kernel library per AMD family (`docs/KERNELS.md`): `libr4d`
  (RDNA4), `libhalo` (RDNA 3.5), `libr3d` (RDNA3), `libr2d` (RDNA2, no matrix cores, uses
  `v_dot4_i32_i8` through `__builtin_amdgcn_sdot4`, `libr2d/r2d_codecs.h:9`), `libv20`,
  `libcdna` (MFMA), plus AVX host kernels. No CUDA, SYCL or Metal.
- **Activations are integer.** The `i8a8h` trunk: norm and gate kernels write Hadamard-128
  rotated int8 codes (`libgeneric/gen_had_quant_act_i8.hip`, `gen_rmsnorm_had_quant_i8.hip`,
  `gen_fwht.h`), the GEMM reads them. This is the same structure as d1q (rotation, int8 codes,
  GPTQ), with one difference: Radiance scales vary along K, one bf16 per (row, 128 of K) or one
  u8 per (row, 256) (`docs/IQR.md:3-7, 27-39`). d1q's single scale per row needs no fold in the
  K loop.
- **True int8 x int8, never 4-bit x 4-bit.** `mma_i8` =
  `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false)`
  (`libr4d/r4d_fp8_wmma.h:56-60`). Narrower weights (IQ2R..IQ7R, W4A8, MXFP4) are decoded to
  int8 or fp8 where the weight is read; "a narrower code changes the bytes read, not the values
  multiplied" (`docs/IQR.md`). `r4d_gemm_w4a8_prefill.hip:5-7` states why: "There is no wider
  iu8 form ... and iu4 needs both operands 4-bit". The nibble unpack costs three instructions
  per two dwords (`pf_dq8`, lines 38-45).
- **How it reaches WMMA.** Compiler builtins in HIP C++ (`-x hip --offload-arch=gfx1201`), not
  inline assembly and not rocWMMA. Always the `_gfx12`-suffixed builtin: the unsuffixed RDNA3
  form has operands twice as wide.
- **Fragment layout (found on the part, undocumented by AMD; `r4d_fp8_wmma.h:4-27`).** Lane `l`,
  `c = l % 16`, `h = l / 16`: A holds `A[c][h*8 + j]`, B holds `B[h*8 + j][c]`, the accumulator
  slot `j` is `D[h*8 + j][c]`. The K order inside a lane only has to match between A and B.
  RDNA 3.5 differs: each lane holds the whole 16-wide K run and `D[2e + (l>>4)][l & 15]`
  (`kernelcommon/rad_gpu_wmma_gfx11.h:7-27`).
- **Weight packing: fragment order** (`kernelcommon/rad_gpu_fp8_frag.h:10-17`). A unit is
  (16 rows, 64 k) = 1,024 bytes as 32 lanes x 32 bytes; a lane's 32 bytes are its four fragments.
  A wave's weight load is one contiguous KiB straight into registers; the weight never touches
  LDS. A single-fragment unit (256 B a wave) loses even to LDS staging.
- **Prefill tile** (`libr4d/r4d_gemm_8a8_prefill.h:13-63`): block = 128 weight rows x 128
  activation rows, 8 waves as 4 (weight) x 2 (activation), each wave 2 weight tiles x 4
  activation tiles; K staged 64 at a time; activation through LDS, double-buffered, one LDS-only
  barrier a staged tile; weight one K-tile ahead in registers. The grid is walked in groups of 8
  activation bands so activations stay in the 64 MB cache while the weight is read once per group
  (lines 132-145).
- **What limits it** (`libr4d/isa/README.md`, measured on gfx1201):
  - `v_wmma_i32_16x16x16_iu8` and the fp8 form take 8 clocks a SIMD; bf16/f16 take 16. Sustained
    at the 300 W limit: iu8 334 TFLOP/s at 2,561 MHz, fp8 330, bf16 170.
  - WMMA does not co-issue with ordinary vector instructions; each costs 1.05-1.4 clocks, serial.
  - LDS serves 64 bytes a clock per CU: 256 bytes of LDS per 8-bit WMMA at the WMMA rate. Staging
    both operands caps a loop at ~73%. This is why the weight bypasses LDS.
  - At the power limit every GEMM shape is power-bound (2.1-2.3 GHz), so speed tracks bytes moved.
  - Recorded tile rates: the int8 prefill tile 160 TFLOP/s at `gate_up` (about half the bare
    instruction rate); the fp8 prefill tile 205 TFLOP/s on random codes.
  - Rejected and recorded: 2x4 waves, 12 or 16 waves, weight two tiles ahead (spills, 25-38%
    slower), CU mode (10% slower), raw buffer loads with 32-bit offsets (20% slower).
- **Int32 trick worth keeping** (`r4d_gemm_w4a8_prefill.hip:204-206`): seeding the accumulator
  with `0x4B400000` makes the int32 bits readable as the float `12582912 + sum`, removing the
  int-to-float convert from the fold. Glint needs no fold inside K, so only the epilogue matters.
- **Dense non-causal attention exists**, bf16: `attn_dense` (bidirectional within segments,
  optional window) and `attn_cross` (`abi/rad_op_schemas.h:707-708`); the d1 port uses
  `gather_rows` + `attn_cross` for d1's set mask.
- **d1-2B on Radiance, measured** (`/storage/inference_servers/D1-RADIANCE.md`; 120 requests,
  serial, one R9700): IQ8R 3.25 s (p50 26 ms), bf16 4.18 s (p50 32 ms), HF transformers 9.52 s.
  On 2,284 real claim checks: 39.6 s, p50 17 ms. Both published containers were rounded, which
  is why they are not in use.
- The skill `radiance-decision-port` describes that port. Its limits for Glint's purpose:
  Radiance has no 4-bit activation path and no whole-K integer accumulate, and a calibrated d1
  build there needs calibration taps that `arch/d1set` lacks.

## 5. Basalt

Identified with confidence: `github.com/jesdga95/basalt`, "a local inference engine for large
language models", commit `5c7a168` (2026-12-26 UTC). Nothing by this name exists on this box.
MIT; `THIRD_PARTY_LICENSES` lists NInfer and Infernix (Apache-2.0) and ggml, Strata, ExLlamaV3,
sushi (MIT). Reusable with notices.

- **Backends.** CUDA only, and the build accepts only compute capability 12.0 / 12.1
  (Blackwell). "Peer" flags compile a subset (the llama.cpp-derived MMQ and decode kernels) for
  sm_89 / sm_86 / sm_80; the int8 GEMM is not in that subset.
- **`src/prefill/i8_gemm.cu` is almost Glint's 8-bit kernel.** s8 activations x s8 weights with
  `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (lines 118-121), **int32 registers kept
  across the whole K**, `(float)sum * s_token * s_row` once in the epilogue (line 69). Adapted
  from NInfer (Apache-2.0).
  - Storage: plain row-major int8 with fp32 row scales appended; no fragment pre-permutation.
  - Operands: TMA bulk copies with the 128-byte swizzle into an mbarrier ring, then
    `ldmatrix.sync.aligned.m8n8.x4`. TMA needs sm_90+, so an Ada port replaces it with
    `cp.async`.
  - Tiles (tokens x rows x K stage): 128 x 256 x 128 with 2 x 4 warps, down to 32 x 128; shared
    memory up to 99 KiB.
  - Raster "tokens fastest" or groups of 4 token tiles, chosen by L2 size at a 64 MB threshold.
  - Split-K, stream-K (`atomicAdd` of int32) and persistent blocks, all bit-identical because the
    sums are integers.
- **4-bit integer: none.** No PTX `.s4`/`.u4`. Its 4-bit path is Blackwell FP4
  (`kind::mxf4nvf4 ... e2m1.e2m1`, `src/prefill/fp4_dense.cu:114`), or nibbles expanded to s8
  with `__byte_perm` (`src/kernels/cuda/nvfp4_grouped_mma.cuh:15-22`).
- **int8 attention exists but is causal** (`src/kernels/cuda/gqa_prompt_i8.cuh`: QK^T int32 per
  64-dim group, probabilities rounded to u8 against s8 V). Non-causal kernels are fp16.
- **Speed recorded.** Q8_0 dense on int8 tensor cores, RTX 5090, 32,768-token prompt: 15.6k to
  17.9k tok/s (`docs/changelog/0.7.2.md:22`). int8 attention 85-99 TFLOP/s on a 5070 Ti. No rate
  for `i8_gemm.cu` itself, and nothing for Ada.

## 6. "Darkstar4": not found; DwarfStar 4 (ds4) is the nearest match

No inference engine or kernel library named Darkstar4 turned up, locally (no file, image,
compose file or note under `/storage` or the home directory) or on the web. The web search's
closest hit is **DwarfStar 4** (`github.com/antirez/ds4`), which matches the "4" and the
abbreviation but never calls itself Darkstar. **Whether this is the project meant needs
confirming.** Surveyed as a candidate, commit `c2337bd` (2026-12-25), MIT (with ggml copyright
lines).

- **Backends.** Metal (primary), CUDA, ROCm (tuned for gfx1151 / Strix Halo; nothing for
  gfx1201).
- **CUDA.** Vendored llama.cpp MMQ (`cuda/mmq`, pinned to llama.cpp `5c0e9468`, modified) plus
  its own s8 kernels (`ds4_cuda.cu:6756-6900`, `m16n8k32 s32.s8.s8.s32`, tile 64 rows x 16
  tokens). All are per-32-value int32 then float. Fallback is dequantize + cuBLAS fp16.
- **ROCm.** Dense Q8_0 at large batch is dequantized in-kernel to f16 and multiplied with
  `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` (`rocm/ds4_rocm_q8.cuh:616-711`): the authors
  chose float WMMA over iu8 for dense layers on RDNA 3.5, and kept int8 MMQ only for 2-bit MoE
  weights.
- **Metal.** No integer matmul. `metal/dense.metal:3679-3798` dequantizes to `half` in
  threadgroup memory and calls Metal Performance Primitives `matmul2d` with a float destination;
  the older path uses `simdgroup_half8x8`.
- **4-bit integer: none** on any backend.
- **Speed recorded.** MMQ gave 2.8x prefill on an RTX PRO 6000 Blackwell; gfx1151 prefill 187 to
  293 tok/s after tuning; M5 Max 573-790 tok/s prefill. Nothing for sm_89 or gfx1201.

## 7. Hardware facts

### 7.1 AMD RDNA4 (Radeon AI PRO R9700, gfx1201)

| Fact | Source | Status |
|---|---|---|
| Integer WMMA forms on gfx12: `v_wmma_i32_16x16x16_iu8` (operands 2 dwords a lane), `v_wmma_i32_16x16x16_iu4` (1 dword), **`v_wmma_i32_16x16x32_iu4`** (2 dwords). No `16x16x32_iu8`. Sparse forms `v_swmmac_i32_16x16x32_iu8`, `_16x16x32_iu4`, `_16x16x64_iu4`. | `llvm-mc -mcpu=gfx1201` from ROCm's LLVM 24 accepted and encoded each and rejected `16x16x32_iu8`; clang builtins in https://github.com/llvm/llvm-project/blob/main/clang/include/clang/Basic/BuiltinsAMDGPU.td | Confirmed |
| Signedness is a per-operand immediate (`true` = signed) on every integer form. | Same builtins file: `(_Constant bool, a, _Constant bool, b, acc, _Constant bool)` | Confirmed |
| HIP reaches them through clang builtins `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`, `..._16x16x16_iu4_w32_gfx12` (operands plain `int`), `..._16x16x32_iu4_w32_gfx12` (operands 2-int vectors); feature `wmma-128b-insts,wavefrontsize32`. | Same file; compiled and run here | Confirmed |
| RDNA3 (gfx11) has only the 16x16x16 integer forms, with operands twice as wide, and no `16x16x32_iu4`. | `llvm-mc -mcpu=gfx1100` rejects it ("instruction not supported on this GPU"); builtins need `wmma-256b-insts` | Confirmed by assembler; rate on RDNA3 not measured |
| Scalar dot products on gfx11/12: `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`), `v_dot8_i32_iu4` (`sudot8`); `sdot4` is not available on gfx1201 ("needs target feature dot1-insts"). | Compiled here; builtins file | Confirmed |
| On the card: all three integer forms exact against a CPU reference with the fragment map of section 4; **`16x16x32_iu4` issues at the `16x16x16_iu8` rate**: 34.4 vs 34.3 x10^9 instructions/s, so 281.6 vs 140.6 x10^12 MAC/s. `16x16x16_iu4` gains nothing (151.1). | Probe, section 7.4 | Measured at the 210 W cap, 2.16 GHz |
| AMD's own figures: INT8 matrix 383 TOPS, INT4 matrix 766 TOPS dense (64 CUs, 128 AI accelerators). | https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html | Vendor claim; consistent with 8 clocks an instruction a SIMD at ~2.9 GHz |
| Lane-to-element layout of a WMMA fragment. | Not documented by AMD (Radiance cites ROCm issue #6025); established by probe | Confirmed on the card for all three integer forms |
| No instruction multiplies 8-bit by 4-bit. | Form list above | Confirmed |

### 7.2 NVIDIA Ada (RTX 4090, sm_89)

| Fact | Source | Status |
|---|---|---|
| Tensor cores take integer operands directly through PTX `mma.sync.aligned.<shape>.row.col.s32.<a>.<b>.s32`. On sm_89 these assemble and are exact: `m16n8k16` and `m16n8k32` with `.s8.s8`; `m16n8k32` and `m16n8k64` with `.s4.s4`. | Probe built with CUDA 13.2 `-arch=sm_89` and run on the card; PTX ISA manual, "Matrix multiply-accumulate operation using mma instruction", https://docs.nvidia.com/cuda/parallel-thread-execution/index.html | Confirmed on the card |
| 4-bit x 4-bit doubles the rate: `m16n8k64 s4` 357.3 vs `m16n8k32 s8` 178.1 x10^12 MAC/s (same instruction rate, twice the elements). The shorter forms issue 1.7x as often and deliver 13-15% fewer MAC/s. | Probe, section 7.4 | Measured at the 150 W cap |
| `nvcuda::wmma` exposes `signed char`/`unsigned char` at 16x16x16, 32x8x16, 8x32x16 with `int` accumulators, and sub-byte `experimental::precision::s4`/`u4` only at 8x8x32 (a "preview feature"). | CUDA Programming Guide, C/C++ Language Extensions, Warp Matrix Functions, https://docs.nvidia.com/cuda/archive/13.2.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html | Confirmed from the document |
| Sub-byte support is "deprecated and will be removed in sm_90". | Same document, sub-byte note | Confirmed as documented; not tested on Hopper or Blackwell. Consistent with llama.cpp and Basalt using FP4 (`e2m1`) on Blackwell and never integer 4-bit. |
| The A operand's registers for the two-register-per-row forms are interleaved: register `2r` is row `groupID`, `2r+1` is row `groupID + 8`. | Probe: the other ordering mismatched on every element | Found on the card; read the PTX fragment tables before relying on it |
| cuBLAS / cuDNN / TensorRT: no surveyed engine uses them for an integer GEMM. Whether `cublasGemmEx` accepts int8 was not checked. | Greps in sections 2-6 | Unconfirmed |
| CUTLASS has an s8 x s8 -> s32 GEMM usable on sm_80/sm_89 (vLLM ships it). Sub-byte types exist in CUTLASS headers behind `CUTLASS_SUBBYTE_INTEGER_MATRIX_MULTIPLY_ENABLED`. | vLLM `scaled_mm_c2x.cuh`; CUTLASS `wmma.h` (seen through a mirror) | First confirmed; second unconfirmed |

### 7.3 Apple GPUs through Metal

| Fact | Source | Status |
|---|---|---|
| Metal tensor operations (Metal Performance Primitives `matmul2d`) "natively support quantized data types"; "support for 4- and 8-bit integer types in an update to macOS and iOS 26"; macOS/iOS 27 add 4- and 8-bit float and 2-bit integer types and block-wise scale planes. | Apple, WWDC26 session 330 "Optimize custom machine learning operations with Metal tensors", https://developer.apple.com/videos/play/wwdc2026/330/ | Confirmed as stated by Apple |
| Hardware acceleration: "takes full advantage of the neural accelerator in the M5 chip family", a block "located directly in each shader core". | Same session | Vendor claim |
| Whether an integer `matmul2d` accumulates exactly in int32, whether its result can be read as integers, and its rate against fp16. | Not stated in the session. Measured since on an M4 (`kernels/probe/metal`): int8 x int8 and int8 x int4 into int32, every sum exact, at 1.5 to 1.6 x10^12 products a second against 1.8 for float16 | Confirmed on an M4 |
| On M4 Max, fp8 `matmul2d` is emulated (0.94x fp16) and runs on the shader cores with no matrix datapath. Says nothing about integer types. | Third-party, https://arxiv.org/abs/2606.12765 | Third-party measurement |
| No engine surveyed uses an integer path on Metal (llama.cpp and ds4 both dequantize to half). | Sections 2, 6 | Confirmed |

### 7.4 The probes

Each checks one instruction per form against a CPU reference on random asymmetric signed data,
then issues eight independent accumulator chains a wave for 1.2 s per form, random operands. Each
used a few hundred kB of card memory and ran about 5 s in a container that was removed after; no
service was stopped. Sources (scratchpad, may be cleared):
`/tmp/claude-1000/s/768659983884/scratchpad/amdprobe/iprobe.hip` and
`/tmp/claude-1000/s/768659983884/scratchpad/nvprobe/nprobe.cu`.

R9700 `d4:00.0`, built with ROCm clang 24 in `radiance-build:latest`, 210 W cap:

| Form | Check | 10^9 instr/s | 10^12 MAC/s | sclk | Power |
|---|---|---|---|---|---|
| iu8 16x16x16 (s8 x s8) | exact | 34.32 | 140.6 | 2,157 MHz | 210 W |
| iu4 16x16x16 (s4 x s4) | exact | 36.90 | 151.1 | 2,315 MHz | 209 W |
| iu4 16x16x32 (s4 x s4) | exact | 34.38 | 281.6 | 2,158 MHz | 209 W |

RTX 4090, built with CUDA 13.2 for sm_89, 150 W cap (clock reported 1.1-1.4 GHz):

| Form | Check | 10^9 instr/s | 10^12 MAC/s |
|---|---|---|---|
| m16n8k16 s8 x s8 | exact | 75.82 | 155.3 |
| m16n8k32 s8 x s8 | exact | 43.47 | 178.1 |
| m16n8k32 s4 x s4 | exact | 74.64 | 305.7 |
| m16n8k64 s4 x s4 | exact | 43.62 | 357.3 |

These are bare-instruction ceilings with operands in registers. They say nothing about a full
GEMM, where memory traffic decides (Radiance's int8 prefill tile reaches about half its ceiling).
Both cards were power-capped during the run; uncapped figures would be higher. For scale, the
Arc Pro B50's memory-bound GEMM test gave 9.9 (s8) and 23.2 (s4) x10^12 MAC/s.

## 8. What Glint's HIP and CUDA backends should do

The hardware differs enough that the two backends should share the ABI and the d1q file layout
only, not a kernel design. Each design below is derived from what the engines above chose on that
vendor and from the measurements in section 7.

### 8.1 AMD RDNA4 (HIP, gfx1201)

| Item | Design |
|---|---|
| Native tile | 16 x 16 outputs a wave (wave32); a lane owns one column and 8 rows of the accumulator. |
| Elements an instruction | s8 x s8: K = 16 (4,096 MAC). **s4 x s4: K = 32 (8,192 MAC) at the same issue rate, 2.0x.** Do not use `16x16x16_iu4`. |
| Mixed widths | None in hardware. 4-bit weights under 8-bit activations must be widened to bytes: the int8 rate less three instructions per two dwords. Only a memory saving. |
| Weight packing | Fragment order, fixed at load: a (16 row, 64 k) unit of 1,024 bytes for s8, a (16 row, 128 k) unit of 1,024 bytes for s4, 32 bytes a lane. All of d1's K values are multiples of 128. The weight is the A operand and goes from global memory straight into registers, one K-tile ahead. |
| Activation packing | Row-major, as the quantizer writes it (s4: two nibbles a byte). A lane's fragment is 8 contiguous bytes of one row, so no permutation is needed; stage through LDS, double-buffered, one LDS-only barrier a staged K tile. |
| Blocking | Block = 128 weight rows x 128 token rows, 8 waves as 4 x 2, each wave 2 weight tiles x 4 token tiles (8 accumulator tiles is the register cap). Walk the grid in groups of 8 token bands: at T = 13,000 and K = 7,680 the int8 activations are 100 MB, more than the 64 MB cache. |
| The binding limit | LDS bandwidth (64 bytes a clock per CU, 256 bytes per WMMA) and power, not instruction issue. `16x16x32_iu4` moves the same bytes per instruction as iu8, so bytes per MAC halve: 4-bit should keep close to its 2x in a full kernel. To be measured. |
| Accumulate | int32 across the whole K with no fold inside the loop (127^2 x 7,680 = 1.2 x10^8). This removes the largest non-matrix cost Radiance has. One epilogue: convert, multiply by `step[t] * scale[o]`, store 16 bytes a lane. |
| Launch | 256 threads, `__launch_bounds__`, non-CU mode, one accumulator chain of a single opcode (feeding D back as C avoids the hazard instruction). Keep the summation order fixed; integer sums make any split bit-identical. |
| Fastest bit-width mix | s4 x s4 wherever calibration allows; s8 x s8 elsewhere; W4A8 for memory. |
| RDNA3 | No `16x16x32_iu4`, operands twice as wide, different fragment map. Treat as an 8-bit-only device until probed. |

### 8.2 NVIDIA Ada (CUDA, sm_80 to sm_89)

| Item | Design |
|---|---|
| Native tile | 16 x 8 outputs a warp (`m16n8`); four accumulator registers a thread. |
| Elements an instruction | Use the long forms: s8 x s8 `m16n8k32` (4,096 MAC), **s4 x s4 `m16n8k64` (8,192 MAC), 2.0x**. The short forms cost 13-15% of the rate. |
| Mixed widths | None in PTX: `ptxas` for sm_89 rejects `m16n8k32 ... .s8.s4` ("Unexpected instruction types specified for 'mma'"; one mixed form tried). Same conclusion as AMD. |
| Packing | Plain row-major for both operands (Basalt, llama.cpp and CUTLASS all do this): fragments come from shared memory through `ldmatrix`, so no load-time permutation. For s4 the `ldmatrix` element mapping onto the `k64` fragment is not yet verified. |
| Blocking | Both operands through shared memory with a multi-stage `cp.async` pipeline (sm_89 has no TMA; CUTLASS's sm89 int8 kernel uses 5 stages). Start from 128 tokens x 256 rows x 128 of K with 8 warps (Basalt's large tile, up to 99 KiB shared memory) and CUTLASS's 32x64x128 to 256x128x64 range. Raster by L2 size (72 MB on the 4090; Basalt switches at 64 MB). |
| The binding limit | Not established for Ada. On this card the 150 W cap halves the clock, so power is likely to bind first. |
| Accumulate | int32 across the whole K, epilogue as on AMD. Split-K or stream-K with int32 `atomicAdd` is exact and helps the short-T case. |
| Launch | One block a tile; persistent blocks and stream-K are options Basalt records as bit-identical. |
| Fastest bit-width mix | s4 x s4 wherever calibration allows on sm_80 to sm_89. |
| Other generations | sm_75: `m8n8k16` s8 and `m8n8k32` s4 only. **sm_90 and later: the integer 4-bit forms are documented as removed**; Blackwell has FP4 float instead. The backend must report its native widths by compute capability, and a 4-bit d1q file will not gain on Hopper or Blackwell without a different (float-code) format. |
| Baseline to beat | vLLM's CUTLASS int8 `scaled_mm` (s8 x s8 -> int32) is a ready reference for the 8-bit width. |

### 8.3 Where the engines already tune per vendor

| Choice | NVIDIA | AMD RDNA4 | AMD RDNA 3.5 | Apple |
|---|---|---|---|---|
| Weight layout | Row-major, `ldmatrix` (llama.cpp, Basalt, CUTLASS) | Pre-permuted fragment order, bypasses LDS (Radiance, tcclaviger) | Natural or swizzled, chosen at load (Radiance libhalo) | Dequantized to half |
| Operand staging | Both through shared memory; TMA on Blackwell | Only activations through LDS | f16 WMMA for dense (ds4) | Threadgroup half tile |
| Tile | 128 rows x up to 128 tokens, stream-K on (llama.cpp); 128x256 (Basalt) | 64 or 128 rows, stream-K off (llama.cpp); 128x128, 8 waves (Radiance) | 64x64 MMQ cap (ds4) | 128-token tiles (ds4) |
| Dense quantized layers | int8 tensor core | int8 or fp8 WMMA | float WMMA (ds4), int8 only for 2-bit MoE | float |

### 8.4 Which calibrated build each card favours

| Card | Matmul hardware favours | Recommendation |
|---|---|---|
| Intel Arc (Xe2) | 4 x 4 at 2.0x int8 (measured earlier) | Unchanged: 8-bit first, then mixed. |
| AMD RDNA4 | 4 x 4 at 2.0x int8 (measured) | The same mixed build as Intel benefits; W4A8 hardly (memory, not speed). One d1q calibration can serve Intel and RDNA4, since both execute s8 x s8 and s4 x s4 with no zero point. |
| NVIDIA Ampere / Ada | 4 x 4 at 2.0x int8 (measured on Ada) | Same file family as above. |
| NVIDIA Hopper / Blackwell | No integer 4-bit (documented); FP4 float instead | 8-bit d1q only, or a separate FP4 calibration. A separate backend family for calibration. |
| AMD RDNA3 | 8-bit only until probed | 8-bit d1q. |
| Apple | Unknown | 8-bit or float until probed. |

A caution on the size of the gain. d1-2B costs about 1,466 M MAC a token. At even half the
bare-instruction ceilings the R9700 and the 4090 would multiply 8-bit codes at roughly 48k and
60k tokens/s, about seven to nine times the B50's estimated 6.8k. On these two cards the fp16
attention and glue are therefore likely to dominate before the GEMM does, and the mixed build's
accuracy cost (6 of 449 decisions changed, against 1 for 8-bit) buys less than it does on the
B50. Serve the 8-bit file first on both and take the mixed file only if a profile shows the GEMM
still dominating. These token rates are arithmetic from the probes, not measurements.

### 8.5 Recommended first probes

The instruction-level probe (does the form exist, is it exact, what does it issue at) is done for
both cards (section 7.4). The next probe on each is the one `kernels/probe/probe.cpp` ran last on
Intel: a memory-bound GEMM at Glint's shapes.

**HIP.** One program, T = 13,000, (K, O) = (2048, 7680) and (7680, 2048), int32 across K, against
a CPU reference on a sampled set of outputs, comparing three variants at s8 and s4:
(a) both operands loaded from global memory per lane, as `w4a4_int.hip` does;
(b) fragment-order weight in registers, activations through LDS, the 128 x 128 tile;
(c) (b) with the grid walked in groups of 8 token bands.
Report MAC/s against the ceilings 140.6 and 281.6, clock and power. It needs about 250 MB and
tens of seconds of sustained load, so it should run on an R9700 whose seat has been stopped for
the purpose, not beside production. Every R9700 currently holds 31.7 of 32.6 GiB.

**CUDA.** First confirm the `ldmatrix` to `m16n8k64` s4 mapping against a CPU reference (the
register interleave found here suggests the PTX tables must be followed exactly). Then the same
shapes with a `cp.async` + `ldmatrix` pipeline at `m16n8k32` s8 and `m16n8k64` s4, with vLLM's
CUTLASS int8 kernel as the 8-bit baseline. The 4090 has about 2.7 GiB free beside the embedding
and rerank services, which is enough, but the run will slow them while it lasts.

**Metal.** On an M5 and on an older chip: does `matmul2d` on 8-bit and 4-bit integer tensors
return exact integer sums, and at what rate against half.

## 9. Corrections the README needs

1. **ROCm / HIP row.** Replace "WMMA matrix instructions with 8-bit and 4-bit integer forms. To
   be probed." with: RDNA4, 8-bit (`16x16x16`) and 4-bit x 4-bit (`16x16x32`) at twice the rate,
   instruction rate measured; RDNA3 has only 16-deep forms and is unprobed.
2. **CUDA row.** Replace "sub-byte support varies by generation" with: integer 8-bit on sm_75 and
   later; integer 4-bit x 4-bit on sm_75 to sm_89 at twice the rate (measured on Ada);
   documented as removed from sm_90, where Blackwell offers FP4 float instead.
3. **Metal row.** "No integer matrix instruction known to be reachable from Metal" is out of
   date: Apple states that Metal tensor operations support 8-bit and 4-bit integer types since a
   macOS / iOS 26 update, accelerated on M5. Exactness and rate are unconfirmed, so "to be
   probed" stands.
4. **"Why" list.** "No existing library emits the int4 x int4 form" is true for Intel. On AMD,
   `vllm_r9700_mod` (this box's own plugin) already emits `v_wmma_i32_16x16x32_iu4`. Scope the
   sentence to Intel.

## 10. SYCL on Intel Xe2: what the Glint backend took, tried and found

Added 2026-12-25 (10:50 PM EST) by the SYCL backend's author, from building and measuring
`kernels/sycl/` on an Arc Pro B50 (BMG-G21, 128 EUs x 8 threads) that a production llama.cpp
server was using at the same time. Rates are x10^9 MAC/s on the feed-forward shape (7,680 outputs,
K = 2,048) and noisy by several percent for that reason.

### 10.1 Taken from the engines above

| Idea | Source | In Glint |
|---|---|---|
| int32 accumulation across the whole K, one scale at the store | Basalt `i8_gemm.cu`; Radiance does it per 2,048 | `gsk_gemm.hpp`: 8 accumulator tiles stay in registers for all of K; `step[t] x scale[o]` and the fp16 conversion happen on the store at no measurable cost (29.4 against 29.1 at 4,096 rows). |
| 2 weight tiles x 4 activation tiles a thread | Radiance `r4d_gemm_8a8_prefill.h` | The same block won here: 4 activation x 2 weight, activation operands live, 6 loads for 8 dpas a K-step. |
| Operands laid out at load in the order the instruction reads them | Radiance (fragment order), llama.cpp `fused-gemm-esimd.cpp` | Weights are repacked once into 512-byte dpas operands; the quantizer writes activations straight into 256-byte operands, so no pass re-lays them out. |
| "Unroll the epilogue" | llama.cpp `fused-gemm-esimd.cpp` comment (spills 1.6x slower) | Worse here: any run-time-indexed loop over the accumulators put them on the stack and cost 4.7x (6.4 against 31). Every loop over accumulator tiles is `#pragma unroll`. |
| Attention as matrix products | all GPU engines | `gsk_stage.hpp`: scores and the value product are fp16 dpas (8 queries x 16 keys), softmax streamed in registers; 6x faster than a thread per (query, head) at 2,346 tokens. |

### 10.2 Tried on this card and dropped

| Idea | Source | Result |
|---|---|---|
| Prefetch one K tile ahead | Radiance (+1% on RDNA4) | 25.8 against 31 (two ahead 24.2, four 23.5). An LSC prefetch past the end of a buffer also page-faults and the xe driver resets the context's engine. |
| Banded dispatch of activation blocks | Radiance | 25.7-28.5 against 29-31 for bands of 4 to 32. |
| 256 registers a thread and larger blocks (4x4, 6x3, 6x4, 8x3) | llama.cpp `fused-gemm-esimd.cpp` (32 x 32, 256 GRF) | 29-30.5: no gain over 4x2 at 128 registers. `IGC_TotalGRFNum` is ignored; the kernel property `grf_size<256>` works. |
| Explicit work-group shapes | llama.cpp | 25-29: the runtime's own choice is best. A work group cannot exceed 64 items for these kernels. |
| K split through shared local memory, a float fold per 32 | llama.cpp XMX int8 path (forced by per-32 scales) | Not needed: d1q has one scale per row, so the sum stays integer for the whole K. |

### 10.3 Found here

1. **oneDNN is a serious comparator on this card.** Its fp16 matmul runs at 26-27.6 (above the
   23.4 "register-only" fp16 figure of the earlier probe, which under-measured), and its
   s8 x s8 -> s32 matmul at 35.6-37.3, about 20% above this backend's 8-bit kernel at 1,024 rows
   and more. So 8-bit integer is worth 1.05-1.3x over fp16 at the kernel, not 2x; s4 x s4
   (57-85) is the 2.2-2.3x step. oneDNN's kernels are generated with 256 registers and prefetch
   and take plain row-major inputs.
2. **One launch must not span too many outputs.** A single launch over 15,360 outputs (two stacked
   7,680-output layers) ran at 9.7-10.2 against 31-38 for the same work as two launches. The
   backend splits a product into ranges of 7,680 outputs.
3. **Allocation count and lifetime matter more than kernels for short requests.** Allocating and
   freeing device memory per buffer put a 100 ms floor under a 109-token request; recycling
   request memory by size brought it to 37 ms, and the floor is now about 28 ms.
4. **Never hand the runtime a pointer into a file mapping.** `queue::memcpy` from an mmap'd
   safetensors file faulted the copy engine (device lost for that context). Copy to heap first.
5. **fp16 buffers leave the answers as close to the references as an fp32 pass is.** Mean absolute
   probability difference against the Python w8a8 answers on 42 requests: 0.0044 with fp16 buffers
   on the card, 0.0043 from the fp32 CPU backend, 0.0044 from llama.cpp Q8_0 on the same card. The
   d1q pass is sensitive to rounding at code boundaries (half the codes differ by a step between
   any two implementations by the last layers), so single-request answer tolerances of 0.01 are
   at the noise level.

## 11. Vulkan on three vendors' drivers: what the Glint backend took and found

Added 2026-12-26 by the Vulkan backend's author, from building and measuring `kernels/vulkan/`
on an Arc Pro B50 (ANV, Mesa 26.2.4), a Radeon AI PRO R9700 (RADV, Mesa 26.2.4) and an RTX 4090
(NVIDIA 610.57). Rates are x10^12 multiply-accumulates a second (the "x10^9" of section 10 is
the same unit mislabelled: its 29 to 37 are 29 to 37 x10^12). Full tables: `kernels/vulkan/README.md`.

### 11.1 Taken from the engines above

| Idea | Source | In Glint |
|---|---|---|
| int8 cooperative matrix into int32 | llama.cpp `mul_mmq_cm1.comp` (enabled there for AMD only, float fold per 32) | `gemm_cm.comp`, on every driver that lists s8 x s8 -> s32 (all three here), int32 for the whole K, one scale at the store |
| 4 activation tiles x 2 weight tiles a thread | Radiance, the SYCL backend | Best on Intel's 8 x 16 tile; 4 x 4 on the 16 x 16 tiles of AMD and NVIDIA |
| Attention as matrix products | all GPU engines | float16 cooperative matrices with float32 sums for scores and values; the values are transposed once so a tile's keys are contiguous |

### 11.2 Found here

1. **`VK_EXT_shader_float8` exists** (E4M3 and E5M2 scalars and cooperative-matrix components),
   so "Vulkan has no 8-bit float type" is wrong as a statement about the API. RADV and NVIDIA
   expose it, with f8 x f8 -> f32 cooperative matrices; ANV does not. No driver lists a product of
   an 8-bit float operand with a float16 one, so a build with float16 activations cannot use them.
2. **ANV loads a cooperative matrix a byte at a time from an `int8_t[]` buffer** (48 load messages
   a `dpas`). The same bytes declared `uint[]`, with offsets and strides in words, load as words:
   3.7 -> 11.9. That is still a third of the SYCL backend's hand-written kernel (28 to 35), which
   is the whole of the speed gap between the two backends on that card.
3. **The driver's "accelerated" flags do not predict the best route.** All three report the 4x8
   packed dot product as accelerated; the cooperative matrix is 3 to 12 times faster on each.
4. **A cooperative matrix can be loaded from shared memory**, which is how the 8-bit float weight
   product decodes E4M3 bytes into float16 tiles inside the shader on all three drivers.
5. **NVIDIA in a container** needs the Vulkan loader pointed at `libEGL_nvidia.so.0`; the
   `libGLX_nvidia.so.0` the stock manifest names fails without an X server.
6. On the Arc Pro B50, with the card shared: the cooperative-matrix int8 product 11 to 17, RADV on
   the R9700 44 at a small shape (HIP's own kernel: 76).
