# d1-2B integer builds for the Arc Pro B50: ledger

Started 2026-12-25. Phase 1 = CPU only (no GPU touched, no container stopped or changed). Everything is in
`/storage/inference_servers/d1-b50/calib/`. Private text (real requests) stays there; nothing was uploaded or published.

Status 2026-12-25 8:56 PM EST: phase 1 complete. Five calibrated containers built and scored on CPU. No GPU runner exists yet (section 8).

## 1. Which software reaches the card's 4-bit matrix ops (source/doc evidence, nothing run on the card)

Taken as given: the Xe matrix engine's `dpas` supports 8/4/2-bit operands. The DPAS packs `32 / max(A bits, B bits)`
products per channel (oneAPI `sycl/ext/intel/esimd/xmx/dpas.hpp:131-135`; vISA `DPAS.md`: 4 per channel at 8-bit, 8 below 8-bit).
So **8x8 and 8x4 run at the same rate; only 4x4 doubles it.** Intel's only official B50 figure is "GPU Peak TOPS (Int8) 170"
(datasheet; = 128 XMX engines x 512 int8 ops/clock x 2.6 GHz by our arithmetic). No official int4 figure exists; ~340 is the
2x that 4x4 implies.

| Stack | What it emits | Evidence |
|---|---|---|
| llama.cpp SYCL (prod, b13559) | Above 80 columns every type is dequantized to F16 + float GEMM. The int8 DPAS kernel (q8_1 activations) is gated to 2..80 columns (`GGML_SYCL_XMX_MAX_COLS`). Q4_K nibbles are unpacked to bytes and fed as int8. No 4-bit DPAS operand anywhere; wrapper accepts half/bf16/int8/uint8 only. One s8 x s4 dpas exists, in flash attention over a q4_0 KV cache (`fattn-dpas.cpp`), not in weight GEMMs. | `/tmp/claude-1000/s/768659983884/scratchpad/sycl-review/FINDINGS.md` section 6 (other agent's source review; copy it if it must outlive the scratchpad) |
| oneDNN GPU JIT (v3.14 pinned by OpenVINO 2026.5.1; same on main) | ngen can encode s4/u4/s2/u2 dpas. GEMM keeps an **s8 x s4** pair on pre-Xe3p when the 4-bit weights have no zero point (`gemm/jit/pd.cpp`: "Mixed s8/s4 DPAS support ... only when s4 matrix doesn't have zero points"). Activations must be u8/s8 (`dy_quant_enabled`). **No s4 x s4 GEMM.** Conv has no 4-bit type. | oneDNN `src/gpu/intel/gemm/jit/pd.cpp`, `third_party/ngen/ngen_core.hpp` |
| OpenVINO GPU plugin 2026.5.1 | "INT4" = 4-bit weights only. Activations fp16, or int8 via dynamic quantization (on by default on XMX GPUs, off for <= 64 rows). FC accepts activations f16/bf16/f32/i8/u8, weights u8/i8/u4/i4/u3/u2. Static QDQ: conv / FC / two-input MatMul take u8/i8; SDPA does not. Inference precisions documented: f32, f16, u8, i8, u1. **No 4-bit activations.** Hand-written kernels use `i8_i4` and `i8_i2` matrix_mad once each, never `i4_i4`. | `fully_connected_onednn.hpp`, `execution_config.cpp`, `transformations_pipeline.cpp`, GPU device docs |
| NNCF 3.5 | `compress_weights` INT4_SYM/ASYM = weights only (data-aware options exist: scale estimation, GPTQ, AWQ, LoRA correction). `nncf.quantize` can emit 16-level FakeQuantize, but nothing on the GPU executes it as 4-bit; its 8-bit weights are range-rounded, not data-aware. | NNCF docs |
| On-card probe (other agent, `int4-probe/`) | SYCL ESIMD `xmx::dpas` with s4 x s4 is correct on this B50 and runs at 2.0x the s8 x s8 rate; s4 x s8 runs at the int8 rate; int8 is 1.7-1.9x fp16. Memory-bound GEMM test: s8 9.9, s4 23.2, f16 5.1 x10^12 MAC/s (`out_gemm4.txt`). | `int4-probe/out_*.txt` |
| **OpenCL C built-ins (IGC)** | `intel_sub_group_i4_i4_matrix_mad_k64` and every i8/u8/i4/u4/i2/u2 combination are defined (`IGC/BiFModule/Languages/OpenCL/IBiF_dpas.cl`, comment "Double througput (k64)"); the Khronos extension `cl_intel_subgroup_matrix_multiply_accumulate` specifies 4-bit x 4-bit with K = 64. | IGC source, Khronos OpenCL-Docs |
| SYCL ESIMD | `xmx::dpas` accepts u4/s4/u2/s2 operand precisions. `joint_matrix` has no 4-bit type. | `esimd/xmx/dpas.hpp` |
| Inline vISA | Works in OpenCL C and SYCL kernels on Xe2 (llama.cpp and libxsmm/TernOCL both ship `__asm__` dpas blocks). | llama.cpp `fattn-dpas.cpp`, TernOCL |

**Conclusion.** No shipping stack executes W4A4. The 4x4 op is reachable from hand-written kernels (OpenCL C built-in,
SYCL ESIMD `xmx::dpas` with `s4` arguments, or inline vISA). Nobody has published a 4x4 kernel or a 4x4-vs-8x8 timing; the
2x is the instruction's packing, not a measurement. Two ways to get one:

1. **Purpose-built runner** (recommended): OpenCL C / Level Zero, GEMM tiles with `intel_sub_group_i4_i4_matrix_mad_k64`
   (and `i8_i4_..._k32` for the layers kept at 8-bit activations), fp16 glue (RMSNorm, SiLU, depthwise conv, RoPE,
   attention), the release's Python host code for prompts/readouts (as `scripts/ov_d1.py` already does for OpenVINO).
   OpenVINO's in-tree `docs/ocl_perf_guide/01-dpas-and-tiling.md` documents the tiling.
2. **llama.cpp SYCL**: pass `dpas_argument_type::s4` through `xmx-compat.hpp`, add a planar 4-bit traits struct, replace the
   on-the-fly q8_1 activation quantizer with the calibrated 4-bit one, widen the 80-column gate. GGUF's per-32-block scales
   vary along the reduction dimension, so the d1q layout below (one scale per output row) needs a new tensor type anyway.

Unverified: that the i4 x i4 built-in compiles and runs on the B50's installed compute runtime (pre-release header); the real
4x4 speed; `FakeQuantize(levels=16)` handling in OpenVINO.

## 2. Model (LiquidAI/d1-2B, rev 8d1a2371d746; ONNX rev 2fd61486; GGUF rev 929bede7)

- LFM3-VL backbone post-trained as a typed-decision classifier. Language model: 24 layers = 13 gated short-conv
  (depthwise conv1d k=7) + 6 full-attention ("set" mask: state and each question see each other, questions do not see each
  other) + 5 sliding-attention (window 256); hidden 2048, FFN 7680 (SwiGLU: w1, w3, w2), 16 heads / 4 KV heads, sandwich RMSNorm.
- Weight GEMMs (all bias-free): 142 linears, 1,466 M parameters: FFN w1/w3 (7680x2048) x24, w2 (2048x7680) x24, conv
  in_proj (6144x2048) x13, conv out_proj (2048x2048) x13, q/o (2048x2048) x11, k/v (512x2048) x11. Plus gate_proj (16x2048) x11.
- Readout: final RMSNorm at the answer slots -> tied token embedding (128000 x 2048) -> log-softmax over option codes
  (noul / choice / score), temperature from `calibration.json`. Pointer reads use the hidden states. No tokens are generated.
- Total 1,918 M parameters with the vision tower (unused by all production traffic: no request carries media).
- Licence: LFM Open License v1.0. Derivative works (a quantized build is one) and redistribution are allowed with the licence,
  a change notice and the original notices; commercial use is excluded for entities with >= $10M annual revenue.

## 3. Calibration and evaluation sets (real traffic)

Source: nkb's obs ring (`GET /obs/stream`, read-only): 41,076 `llm_decide` events from 2026-12-25 08:28-11:01 AM EST,
each the exact `/v1/systemone` request plus the live Q8_0 answer; 40,154 unique requests. `scripts/fetch_obs.py`,
`scripts/build_sets.py`. The three jsonl logs named in the brief do not hold the state text; they supply document identity
and the main model's verdict (`claim_verdicts.jsonl`: claim -> doc_id, supported).

- Split by source document: claims map to doc_id through `claim_verdicts.jsonl`, then title / URL through the kb's `documents`
  table; community, soft-fail and title requests join by title, URL and text prefix; union-find, one side per group. Asserted disjoint.
- `calib.jsonl`: 504 requests (400 claim_verify = 200 claims x 2 requests, 20 community, 50 soft_fail, 3 title, 31 bot), 108 groups.
- `eval.jsonl`: 639 requests, 3,333 answers (2,960 noul, 373 choice), 113 groups: 500 claim_verify (250 claims, all with a main-model
  verdict), 60 community (4.9k-33.5k chars), 60 soft_fail, 12 title, 7 bot. State chars: <300: 157, <1k: 262, <3k: 85, <8k: 80, <20k: 5, <40k: 50.
- `dev.jsonl`: 36 calibration-side requests for the sensitivity sweep.
- Gaps: no `score`-type question exists in production traffic or in the bot's gate builders (noul and choice only); no
  ontology_confirm request in the window; the longest real state is 33.8k chars (nkb caps the community text at 30,000);
  8k-20k is thin because real traffic is thin there; only 15 title_check requests existed.

## 4. Reference and metrics

- Reference = the release's own code under HF transformers on CPU in fp32 (holds the bf16 weights exactly), `scripts/ref.py`.
  The live Q8_0 answers logged with each request are compared against it as the production baseline (no extra load on :8748).
- `scripts/metrics.py`: mean / p99 / max |dp| per answer; flips at production thresholds: claim_verify format-2 `score_v2`
  over both requests of a claim, accept >= 0.97 (`claim_verify_v2.json`; nkb.toml selects that asset); soft_fail P(error) >= 0.5 and
  clear < 0.1; title `is_title*(1-noise)*complete` >= 0.30; community `p_member >= 0.6 and min req >= 0.1 and max miss <= 0.9`;
  bot gates noul >= 0.5 / argmax. Also AUC of the claim score against the main model's verdicts.

## 5. Format and recipe ("d1q": what a 4-bit dpas GEMM can execute as is)

Per weight GEMM, in `scripts/d1q.py`:

    x (one token row, width 2048 or 7680)
      -> x' = H128 (s * x)            sign flips + orthonormal Hadamard per block of 128 (fused into the weights)
      -> a  = clamp(round(x' / step), -2^(b-1), 2^(b-1)-1),  step = alpha * rms(x)   alpha calibrated per GEMM input
    w' = (w * s) H128 per block -> signed b-bit codes q, ONE scale per output row, no zero point
    y[o] = step * scale[o] * sum_k a[k] q[o,k]      <- plain s4 x s4 (or s8 x s4, s8 x s8) integer GEMM, int32 accumulate

Scales never vary along the reduction dimension (unlike GGUF's per-32 blocks) and there is no zero point (oneDNN's condition
for s8 x s4). Float (fp16 on the card): embeddings and the tied head, all RMSNorms, SiLU and gates, depthwise conv, RoPE, the
attention products QK^T and AV, gate_proj. The CPU evaluation multiplies the integer codes in fp32, which is exact for these ranges.

Calibration (`scripts/calibrate.py`, one pass of calib.jsonl through the fp32 model): per GEMM input (96 of them), the Hessian
of the rotated activations from the last 192 rows of every request (questions and answer slots) plus 128 random earlier rows, and
12 sample rows per request for the alpha search. Build (`scripts/build.py`): alpha by MSE search; the activation noise it leaves
(measured) enters the weight solve as `W_t = W H (H+N)^-1`, then GPTQ against `H+N` (damp 0.01, block 128), per-row scale by a
Hessian-weighted clip search. Every code comes out of the GPTQ loop; no rounded file exists at any width, 8-bit included.

Why not NNCF for the candidates: `nncf.quantize` assigns 8-bit weights by range rounding (not allowed here), and neither NNCF
nor the OpenVINO GPU plugin has a 4-bit activation path, so an NNCF "W4A4" IR would not be what any kernel executes.

## 6. Results (CPU, 639 real evaluation requests, 3,333 answers; reference = fp32 HF transformers)

Calibration: 504 requests, 526,951 tokens, 157,204 Hessian rows and 6,048 sample rows per GEMM input (`stats/meta.json`).
Activation noise left by the calibrated step (relative MSE per GEMM input): 8-bit 0.0001-0.0005; 4-bit 0.012-0.054 (theoretical
floor for 16 uniform levels on Gaussian data is 0.0115). Weight error after GPTQ (relative output error): 8-bit ~1e-5; 4-bit 0.7e-3 - 4e-3
(3-8x below the starting grid). So at 4 bits the activations, not the weights, are the larger noise source.

| build | 4x4 share of GEMM MACs | file | mean abs dp | p99 | max | noul crossings of 0.5 | choice argmax changes | **gate flips** | claim-score AUC vs main model | claims accepted (of 250) |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 reference | - | - | 0 | 0 | 0 | - | - | - | 0.9372 (see note) | 138 (see note) |
| production Q8_0 (logged live answers) | 0 | 1.85 GB gguf | 0.0026 | 0.0175 | 0.056 | 13 / 2960 | 1 / 373 | **2 / 449** | 0.9372 | 138 |
| **w8a8** (s8 x s8 everywhere) | 0 | 1.99 GB | 0.0049 | 0.0286 | 0.059 | 10 / 2960 | 1 / 373 | **1 / 449** | 0.9374 | 136 |
| mixB (8/8; conv+FFN of layers 16-23 at 4/4) | 30% | 1.77 GB | 0.0117 | 0.0550 | 0.118 | 19 / 2960 | 7 / 373 | **6 / 449** | 0.9368 | 140 |
| mixA (4/4; layers 0-7 and all attention projections at 8/8) | 61% | 1.55 GB | 0.0258 | 0.1420 | 0.275 | 70 / 2960 | 8 / 373 | **18 / 449** | 0.9293 | 137 |
| w4a8 (s8 x s4 everywhere; int8 rate) | 0 | 1.26 GB | 0.0239 | 0.1368 | 0.322 | 77 / 2960 | 14 / 373 | **9 / 449** | 0.9302 | 137 |
| **w4a4** (s4 x s4 everywhere) | 100% | 1.26 GB | 0.0771 | 0.5789 | 0.928 | 233 / 2960 | 33 / 373 | **50 / 449** | 0.9074 | 127 |

Note: the AUC and accepted columns for the reference row were not computed separately; the Q8_0 row is the production value.
Gate flips by gate (claim accept >= 0.97 of 250 / community member of 60 / title >= 0.30 of 12 / soft-fail clear < 0.1 of 60; soft-fail >= 0.5 and the 7 bot gates: 0 everywhere):
Q8_0 1/1/0/0, w8a8 1/0/0/0, mixB 3/3/0/0, mixA 6/9/2/1, w4a8 4/5/0/0, w4a4 22/25/2/1.
Mean abs dp by request type (claim / community / soft-fail / title): w8a8 .0051/.0045/.0036/.0039; mixB .0128/.0089/.0105/.0064;
mixA .0251/.0292/.0165/.0256; w4a8 .0231/.0279/.0126/.0259; w4a4 .0642/.1265/.0175/.0482.
Raw answers: `calib/out/eval.<build>.jsonl`; all metrics: `calib/out/metrics.eval.json`. CPU time per build: 2.6-3.1 h.

Reading:
- **w8a8 matches production Q8_0** (1 vs 2 gate flips, same AUC) while being a true integer x integer GEMM, calibrated, no rounding.
- **w4a4 everywhere does not give similar answers** with post-training calibration: 11% of gates flip, 42% of community-member decisions.
- 4-bit weights alone (w4a8) already cost 9 gate flips and bring no speed on this card (s8 x s4 runs at the int8 rate).
- The mixes trade speed for drift roughly linearly. GEMM time relative to all-int8, from the probe's 2.0x: mixB 0.85 (1.18x), mixA 0.70 (1.43x), w4a4 0.50 (2.0x).

Sensitivity (36 calibration-side requests, 136 answers, `dev.jsonl`; mean abs dp): w8a8 0.0046, w4a8 0.0194, w4a4 0.0514.
- 4-bit activations on one input kind only (rest w4a8): conv_in 0.0257, attn_in 0.0257, ffn_in 0.0270, conv_out 0.0273, ffn_mid 0.0317, attn_out 0.0317.
- 4-bit activations by depth (rest w4a8): layers 0-7 0.0430, 8-15 0.0332, 16-23 0.0228. Early layers are the sensitive ones.
- Restoring 8/8 on one part of w4a4: FFN (77% of MACs) 0.0465, conv 0.0445, attention projections (8% of MACs) 0.0363, layers 0-7 0.0301,
  8-15 0.0431, 16-23 0.0478. The damage is spread per GEMM input, not per MAC, so no small set of protected layers rescues w4a4.
- mixA 0.0232, mixB 0.0124 on the same set.
Kept float in every build (not measured at lower precision): token embedding and tied head, RMSNorms, gate_proj, depthwise conv, attention products.

Run-to-run noise of the CPU simulation itself (same build, 10 vs 5 threads, and exact-integer vs fp32 arithmetic): see section 9.

## 7. Files (all under `calib/`, 22 GB)

| what | where |
|---|---|
| containers (codes packed, verified against the calibrated cache on read-back) | `builds/d1-2b-{w8a8,w4a8,w4a4,mixA,mixB}.d1q.safetensors` + `.json` manifest (sha256, per-layer bits, alpha, errors) |
| golden vectors for a runner: one real 105-token request through w8a8: per GEMM the input (fp16), int8 codes, steps, exact int32 sums | `builds/golden.w8a8.safetensors` (answer in its metadata) |
| per-linear calibrated codes for (w8,a8), (w4,a8), (w4,a4) | `builds/cache/` |
| Hessians + sample rows per GEMM input | `stats/` |
| sets | `calib.jsonl`, `eval.jsonl`, `dev.jsonl`, `sets_summary.json`, `raw/decide_events.jsonl` (private) |
| scripts | `scripts/`: fetch_obs, build_sets, d1q (format + GPTQ), calibrate, build, evalq, metrics, summ, pack, golden, ref |
| configs | `configs_final.json` (the five builds), `configs_dev*.json` (sweeps) |
| image / launcher | `Dockerfile.calib` -> `d1-b50-ov:calib`; `run.sh NAME CPUS cmd...` (no GPU device, no network, 40 GiB cap) |

Commands, in order: `python3 -I scripts/fetch_obs.py http://127.0.0.1:8080 raw/decide_events.jsonl`; `python3 -I scripts/build_sets.py`;
`./run.sh ref 16 python3 /work/scripts/ref.py 16 /work/eval.jsonl /work/out/eval.fp32.jsonl`;
`./run.sh calib 14 python3 /work/scripts/calibrate.py 14 /work/calib.longfirst.jsonl`;
`./run.sh build 10 python3 /work/scripts/build.py 10 {8 8|4 8|4 4}`;
`./run.sh ev 10 python3 /work/scripts/evalq.py 10 /work/eval.jsonl /work/configs_final.json NAME`;
`python3 -I scripts/summ.py eval`; `./run.sh pack 6 python3 /work/scripts/pack.py /work/configs_final.json NAME`.

Incidents: (1) the first calibration run was killed at request 420 by its own 40 GiB container cap (host never short): my input
cache held every rotated tensor until the end of a request, ~33 GiB on a 12k-token request. Fixed (released after the last
reader), rerun from scratch with long requests first. (2) the rerun's final save raised outside inference mode; requests 251-504
were recomputed from the 250-request checkpoint. Neither affects the statistics used.

## 8. Phase 2 (GPU): what exists, what has to be written

Nothing in phase 1 ran on the card. **No runner for these containers exists.** llama.cpp cannot load them (GGUF scales vary along
the reduction dimension; its int8 kernel is slower beyond 80 columns per the bench ledger), and OpenVINO has no 4-bit activation path.

Runner design (same for every build; the width is a per-layer argument, so mixA/mixB/w4a4 need no rewrite):
1. Host: the release's own Python (prompt, set packing, slots, readouts, calibration), exactly as `scripts/ov_d1.py` does for OpenVINO:
   subclass the engine, implement `_slot_logits` on the new backend, serve `POST /v1/systemone` with `usage` and HTTP 400 on over-long input.
2. Device graph per layer: RMSNorm (fp16) -> [sign flip + Hadamard-128 + rms + round/clamp to int8 or packed s4] -> DPAS GEMM
   (`xmx::dpas<...s8,s8>` K=32 or `<...s4,s4>` K=64, int32 accumulate, cache-blocked tiles from `int4-probe/probe.cpp`) -> scale by
   `step[t] * scale[o]` to fp16 -> SiLU / gate / depthwise conv k=7 / RoPE / attention (fp16; full layers under the set mask, sliding layers window 256).
   Rounding must be round-half-to-even to match the CPU numbers.
3. Checks, in this order: (a) every GEMM reproduces `golden.w8a8.safetensors` `acc` bit for bit from `codes`; (b) the quantizer reproduces
   `codes` from `x` (allow the rare half-way tie); (c) end-to-end answers on `eval.jsonl` against `out/eval.w8a8.jsonl` (tolerance: section 9) and
   gate flips against `out/eval.fp32.jsonl` with `scripts/metrics.py`.
4. Memory: weights 2.0 GB (w8a8) or 1.3 GB (w4a4) incl. 0.52 GB bf16 embeddings; activations at 12.5k tokens ~0.4 GB; attention must be
   computed in query chunks (a dense [16, S, S] fp16 matrix is 5 GB at 12.5k tokens). Estimate under 3.5 GiB; measure.
5. Expected GEMM-only speed from the probe's memory-bound numbers (1,466 M MACs per token): fp16 ~3.5k tokens/s, s8 x s8 ~6.8k, s4 x s4 ~15.8k.
   Estimates, not measurements; attention and glue are extra and do not speed up.

Benchmark (comparable with `BENCH_LEDGER.md`, same harness `harness.py` / `drive.py`), container `d1q-test-<build>` on 127.0.0.1:8759,
B50 render+card nodes by-path, `UR_LOADER_USE_LEVEL_ZERO_V2=0`, check free card memory before each launch:
short p50/p90 (40 serial, 1,500-2,500 chars); one 8k-char and one 32k-char request; ~370 / ~5k / ~10k-token inputs; short-behind-long
(5 shorts 0.3 s apart after a long one); req/s at 1 / 4 / 8 clients for 20 s; VRAM idle/peak; card power, clock and throttle share;
max abs difference vs the CPU answers; production measured on the same requests in the same session.

Swap and rollback (after the numbers hold): start the runner as its own compose service on a new port, point nkb's
`decider_urls` at it and restart nkb (pools are built at start-up); rollback = point it back at :8748, which stays running throughout.
nkb's claim router and community combiner were fitted on Q8_0-like answers; w8a8 is within Q8_0's own distance of fp32, so no refit is expected.

To make w4a4 usable: post-training calibration is at the 4-bit activation noise floor, so the remaining lever is training with the
quantizers in the loop (the fp32 model as teacher on real traffic, d1q format, learnable steps), or block-wise reconstruction. Not started.
