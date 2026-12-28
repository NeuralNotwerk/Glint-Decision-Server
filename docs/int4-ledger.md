# d1-2B integer builds: the first calibration

Written 2026-12-25, before Glint had a device backend, and kept as the record of how the first builds were made and
measured. Everything here ran on a CPU. The builds now run on every backend: [d1.md](d1.md) has the present state, and a
backend's README its speed. The requests used are private; they, the statistics and the raw answers are not in the
repository and were not uploaded.

## 1. Which software reaches the card's 4-bit matrix ops (source/doc evidence, nothing run on the card)

Taken as given: the Xe matrix engine's `dpas` supports 8/4/2-bit operands. The DPAS packs `32 / max(A bits, B bits)`
products per channel (oneAPI `sycl/ext/intel/esimd/xmx/dpas.hpp:131-135`; vISA `DPAS.md`: 4 per channel at 8-bit, 8 below 8-bit).
So **8x8 and 8x4 run at the same rate; only 4x4 doubles it.** Intel's only official B50 figure is "GPU Peak TOPS (Int8) 170"
(datasheet; = 128 XMX engines x 512 int8 ops/clock x 2.6 GHz by our arithmetic). No official int4 figure exists; ~340 is the
2x that 4x4 implies.

| Stack | What it emits | Evidence |
|---|---|---|
| llama.cpp SYCL (b13559) | Above 80 columns every type is dequantized to F16 + float GEMM. The int8 DPAS kernel (q8_1 activations) is gated to 2..80 columns (`GGML_SYCL_XMX_MAX_COLS`). Q4_K nibbles are unpacked to bytes and fed as int8. No 4-bit DPAS operand anywhere; wrapper accepts half/bf16/int8/uint8 only. One s8 x s4 dpas exists, in flash attention over a q4_0 KV cache (`fattn-dpas.cpp`), not in weight GEMMs. | [llamacpp-sycl-review.md](llamacpp-sycl-review.md), section 6 |
| oneDNN GPU JIT (v3.14 pinned by OpenVINO 2026.5.1; same on main) | ngen can encode s4/u4/s2/u2 dpas. GEMM keeps an **s8 x s4** pair on pre-Xe3p when the 4-bit weights have no zero point (`gemm/jit/pd.cpp`: "Mixed s8/s4 DPAS support ... only when s4 matrix doesn't have zero points"). Activations must be u8/s8 (`dy_quant_enabled`). **No s4 x s4 GEMM.** Conv has no 4-bit type. | oneDNN `src/gpu/intel/gemm/jit/pd.cpp`, `third_party/ngen/ngen_core.hpp` |
| OpenVINO GPU plugin 2026.5.1 | "INT4" = 4-bit weights only. Activations fp16, or int8 via dynamic quantization (on by default on XMX GPUs, off for <= 64 rows). FC accepts activations f16/bf16/f32/i8/u8, weights u8/i8/u4/i4/u3/u2. Static QDQ: conv / FC / two-input MatMul take u8/i8; SDPA does not. Inference precisions documented: f32, f16, u8, i8, u1. **No 4-bit activations.** Hand-written kernels use `i8_i4` and `i8_i2` matrix_mad once each, never `i4_i4`. | `fully_connected_onednn.hpp`, `execution_config.cpp`, `transformations_pipeline.cpp`, GPU device docs |
| NNCF 3.5 | `compress_weights` INT4_SYM/ASYM = weights only (data-aware options exist: scale estimation, GPTQ, AWQ, LoRA correction). `nncf.quantize` can emit 16-level FakeQuantize, but nothing on the GPU executes it as 4-bit; its 8-bit weights are range-rounded, not data-aware. | NNCF docs |
| On-card probe (`kernels/probe`) | SYCL ESIMD `xmx::dpas` with s4 x s4 is correct on this B50 and runs at 2.0x the s8 x s8 rate; s4 x s8 runs at the int8 rate; int8 is 1.7-1.9x fp16. Memory-bound GEMM test: s8 9.9, s4 23.2, f16 5.1 x10^12 MAC/s . | measured on the B50 |
| **OpenCL C built-ins (IGC)** | `intel_sub_group_i4_i4_matrix_mad_k64` and every i8/u8/i4/u4/i2/u2 combination are defined (`IGC/BiFModule/Languages/OpenCL/IBiF_dpas.cl`, comment "Double througput (k64)"); the Khronos extension `cl_intel_subgroup_matrix_multiply_accumulate` specifies 4-bit x 4-bit with K = 64. | IGC source, Khronos OpenCL-Docs |
| SYCL ESIMD | `xmx::dpas` accepts u4/s4/u2/s2 operand precisions. `joint_matrix` has no 4-bit type. | `esimd/xmx/dpas.hpp` |
| Inline vISA | Works in OpenCL C and SYCL kernels on Xe2 (llama.cpp and libxsmm/TernOCL both ship `__asm__` dpas blocks). | llama.cpp `fattn-dpas.cpp`, TernOCL |

**Conclusion.** No shipping stack executes W4A4. The 4x4 op is reachable from hand-written kernels (OpenCL C built-in,
SYCL ESIMD `xmx::dpas` with `s4` arguments, or inline vISA). Nobody has published a 4x4 kernel or a 4x4-vs-8x8 timing; the
2x is the instruction's packing in their documents; the probe above measured it on the card.

Glint took the first way, a runner of its own on ESIMD `xmx::dpas` (`kernels/sycl`). The other way was llama.cpp's SYCL
backend with a 4-bit operand type added; GGUF's scales, one per 32 weights along the reduction dimension, would have needed
a new tensor type in any case.

## 2. Model (LiquidAI/d1-2B, rev 8d1a2371d746; ONNX rev 2fd61486; GGUF rev 929bede7)

- LFM3-VL backbone post-trained as a typed-decision classifier. Language model: 24 layers = 13 gated short-conv
  (depthwise conv1d k=7) + 6 full-attention ("set" mask: state and each question see each other, questions do not see each
  other) + 5 sliding-attention (window 256); hidden 2048, FFN 7680 (SwiGLU: w1, w3, w2), 16 heads / 4 KV heads, sandwich RMSNorm.
- Weight GEMMs (all bias-free): 142 linears, 1,466 M parameters: FFN w1/w3 (7680x2048) x24, w2 (2048x7680) x24, conv
  in_proj (6144x2048) x13, conv out_proj (2048x2048) x13, q/o (2048x2048) x11, k/v (512x2048) x11. Plus gate_proj (16x2048) x11.
- Readout: final RMSNorm at the answer slots -> tied token embedding (128000 x 2048) -> log-softmax over option codes
  (noul / choice / score), temperature from `calibration.json`. Pointer reads use the hidden states. No tokens are generated.
- Total 1,918 M parameters with the vision tower (not part of these builds).
- Licence: LFM Open License v1.0. Derivative works (a quantized build is one) and redistribution are allowed with the licence,
  a change notice and the original notices; commercial use is excluded for entities with >= $10M annual revenue.

## 3. Calibration and evaluation sets

Real requests to a running decision service, recorded with the answers a llama.cpp Q8_0 build gave them. The two sets share
no source document: requests are grouped by the document they are about, and a group is on one side only.

- Calibration: 504 requests, 108 groups.
- Evaluation: 639 requests, 3,333 answers (2,960 `noul`, 373 `choice`), 113 groups. State characters: under 300: 157
  requests; under 1,000: 262; under 3,000: 85; under 8,000: 80; under 20,000: 5; under 40,000: 50.
- A set of 36 calibration-side requests for the sensitivity sweep.
- Gaps: no `score` question; the longest state is 33,800 characters; few states between 8,000 and 20,000.

## 4. Reference and metrics

- Reference: the release's own code under HF transformers on the CPU in fp32, which holds the bf16 weights exactly. The
  recorded Q8_0 answers are compared against it as a baseline.
- Mean, 99th percentile and maximum of |dp| per answer; `noul` answers that cross 0.5; `choice` picks that change.
- **Gate flips**: of the 449 decisions the calling program acts on, each a threshold on one or several answers, how many
  come out differently. The thresholds lie between 0.1 and 0.97.
- AUC: how well one of those scores, over 250 pairs of requests, ranks the verdicts of a larger model.

## 5. Format and recipe ("d1q": what a 4-bit dpas GEMM can execute as is)

Per weight GEMM, in `calib/d1q.py`:

    x (one token row, width 2048 or 7680)
      -> x' = H128 (s * x)            sign flips + orthonormal Hadamard per block of 128 (fused into the weights)
      -> a  = clamp(round(x' / step), -2^(b-1), 2^(b-1)-1),  step = alpha * rms(x)   alpha calibrated per GEMM input
    w' = (w * s) H128 per block -> signed b-bit codes q, ONE scale per output row, no zero point
    y[o] = step * scale[o] * sum_k a[k] q[o,k]      <- plain s4 x s4 (or s8 x s4, s8 x s8) integer GEMM, int32 accumulate

Scales never vary along the reduction dimension (unlike GGUF's per-32 blocks) and there is no zero point (oneDNN's condition
for s8 x s4). Float (fp16 on the card): embeddings and the tied head, all RMSNorms, SiLU and gates, depthwise conv, RoPE, the
attention products QK^T and AV, gate_proj. The CPU evaluation multiplies the integer codes in fp32, which is exact for these ranges.

Calibration (`calib/calibrate.py`, one pass of the calibration set through the fp32 model): per GEMM input (96 of them), the Hessian
of the rotated activations from the last 192 rows of every request (questions and answer slots) plus 128 random earlier rows, and
12 sample rows per request for the alpha search. Build (`calib/build.py`): alpha by MSE search; the activation noise it leaves
(measured) enters the weight solve as `W_t = W H (H+N)^-1`, then GPTQ against `H+N` (damp 0.01, block 128), per-row scale by a
Hessian-weighted clip search. Every code comes out of the GPTQ loop; no rounded file exists at any width, 8-bit included.

Why not NNCF for the candidates: `nncf.quantize` assigns 8-bit weights by range rounding (not allowed here), and neither NNCF
nor the OpenVINO GPU plugin has a 4-bit activation path, so an NNCF "W4A4" IR would not be what any kernel executes.

## 6. Results (CPU, 639 real evaluation requests, 3,333 answers; reference = fp32 HF transformers)

Calibration: 504 requests, 526,951 tokens, 157,204 Hessian rows and 6,048 sample rows per GEMM input.
Activation noise left by the calibrated step (relative MSE per GEMM input): 8-bit 0.0001-0.0005; 4-bit 0.012-0.054 (theoretical
floor for 16 uniform levels on Gaussian data is 0.0115). Weight error after GPTQ (relative output error): 8-bit ~1e-5; 4-bit 0.7e-3 - 4e-3
(3-8x below the starting grid). So at 4 bits the activations, not the weights, are the larger noise source.

| build | 4x4 share of GEMM MACs | file | mean abs dp | p99 | max | noul crossings of 0.5 | choice argmax changes | **gate flips** | AUC against the larger model | accepted (of 250) |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 reference | - | - | 0 | 0 | 0 | - | - | - | 0.9372 (see note) | 138 (see note) |
| llama.cpp Q8_0 (recorded answers) | 0 | 1.85 GB gguf | 0.0026 | 0.0175 | 0.056 | 13 / 2960 | 1 / 373 | **2 / 449** | 0.9372 | 138 |
| **w8a8** (s8 x s8 everywhere) | 0 | 1.99 GB | 0.0049 | 0.0286 | 0.059 | 10 / 2960 | 1 / 373 | **1 / 449** | 0.9374 | 136 |
| mixB (8/8; conv+FFN of layers 16-23 at 4/4) | 30% | 1.77 GB | 0.0117 | 0.0550 | 0.118 | 19 / 2960 | 7 / 373 | **6 / 449** | 0.9368 | 140 |
| mixA (4/4; layers 0-7 and all attention projections at 8/8) | 61% | 1.55 GB | 0.0258 | 0.1420 | 0.275 | 70 / 2960 | 8 / 373 | **18 / 449** | 0.9293 | 137 |
| w4a8 (s8 x s4 everywhere; int8 rate) | 0 | 1.26 GB | 0.0239 | 0.1368 | 0.322 | 77 / 2960 | 14 / 373 | **9 / 449** | 0.9302 | 137 |
| **w4a4** (s4 x s4 everywhere) | 100% | 1.26 GB | 0.0771 | 0.5789 | 0.928 | 233 / 2960 | 33 / 373 | **50 / 449** | 0.9074 | 127 |

Note: the AUC and accepted columns for the reference row were not computed separately; they repeat the Q8_0 row.
CPU time per build: 2.6 to 3.1 h.

Reading:
- **w8a8 matches Q8_0** (1 vs 2 gate flips, same AUC) while being a true integer x integer GEMM, calibrated, no rounding.
- **w4a4 everywhere does not give similar answers** with post-training calibration: 11% of the gates flip.
- 4-bit weights alone (w4a8) already cost 9 gate flips and bring no speed on this card (s8 x s4 runs at the int8 rate).
- The mixes trade speed for drift roughly linearly. GEMM time relative to all-int8, from the probe's 2.0x: mixB 0.85 (1.18x), mixA 0.70 (1.43x), w4a4 0.50 (2.0x).

Sensitivity (36 calibration-side requests, 136 answers; mean abs dp): w8a8 0.0046, w4a8 0.0194, w4a4 0.0514.
- 4-bit activations on one input kind only (rest w4a8): conv_in 0.0257, attn_in 0.0257, ffn_in 0.0270, conv_out 0.0273, ffn_mid 0.0317, attn_out 0.0317.
- 4-bit activations by depth (rest w4a8): layers 0-7 0.0430, 8-15 0.0332, 16-23 0.0228. Early layers are the sensitive ones.
- Restoring 8/8 on one part of w4a4: FFN (77% of MACs) 0.0465, conv 0.0445, attention projections (8% of MACs) 0.0363, layers 0-7 0.0301,
  8-15 0.0431, 16-23 0.0478. The damage is spread per GEMM input, not per MAC, so no small set of protected layers rescues w4a4.
- mixA 0.0232, mixB 0.0124 on the same set.
Kept float in every build (not measured at lower precision): token embedding and tied head, RMSNorms, gate_proj, depthwise conv, attention products.


Glint's own CPU backend, 2026-12-27: `w4a4`, `w4a8`, `mixA` and `mixB` reproduce every integer sum of a golden request (142 of 142 at stages, blocks and
graph). On the 60 shortest requests (168 answers), from float32: `w4a4` 0.107 / 0.318 / 0.343 with 27 decisions changed, `w4a8` 0.027 / 0.107 / 0.151
with 4, `mixA` 0.034 / 0.140 / 0.164 with 7. `mixA` ran on the B70, the R9700 and the RTX 4090 (`docs/d1.md`).

On cards, 2026-12-28, under the new names: `int4`, `int4-late`, `int4-all` and `w4a8` reproduce all 142 integer sums of a golden request on an
Arc Pro B60 (SYCL) and a Radeon R9700 (HIP), stage by stage and in whole blocks. The whole evaluation set on the B60, from float32 (mean / 99th
percentile / largest, answers changed of 3,333; then the 1,228 answers of every second request, the half that later choices are tested on):

| Build | All | Second half |
|---|---|---|
| `w8a8` | 0.0050 / 0.026 / 0.092, 17 (0.5%) | 6 (0.5%) |
| `int4-late` | 0.0117 / 0.061 / 0.117, 32 (1.0%) | 12 (1.0%) |
| `int4` | 0.0261 / 0.146 / 0.269, 73 (2.2%) | 23 (1.9%) |
| `w4a8` | 0.0238 / 0.138 / 0.364, 101 (3.0%) | 32 (2.6%) |
| `int4-all` | 0.0783 / 0.601 / 0.929, 259 (7.8%) | 121 (9.9%) |

## 7. What became of it

- **Names.** This ledger uses the old ones. Since 2026-12-28 the files are `int4` (was `mixA`), `int4-late` (was `mixB`) and `int4-all` (was `w4a4`).
- The scripts are in `calib/`; `calib/d1q.py` defines the file format.
- `w8a8` and `mixB` are published. `w4a4`, `mixA` and `w4a8` are calibrated and outside the limits; the rule since then is
  that such a build is published too, with these figures (`docs/builds-matrix.md` has the state).
- To make 4 x 4 bits accurate: calibration after training is at the noise floor of 4-bit activations here, so what remains is
  training with the quantizers in the loop, the fp32 model as teacher, or block-wise reconstruction. Not started.
