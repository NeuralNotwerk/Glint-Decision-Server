# The `lfm2` family: LiquidAI/d1-3B

d1-3B is LiquidAI's decision model on the LFM2.5 trunk (base
`LiquidAI/LFM2.5-VL-3B`). It answers the same questions as d1-2B (`noul`,
`choice`, `score`) with the same words in the prompt, but its trunk is a
generation older than the LFM3 one the `d1` family runs, and it reads a
request differently. Pictures are read when the server has the vision file
(`--vision`, `docs/multimodal.md`).

## Licence

"LFM Open License v1.0" (the model card says `license: other`,
`license_name: lfm1.0`), the same text as d1-2B's. What it says about a
converted file:

- section 2 allows derivative works and their distribution, so quantizing and
  redistributing are allowed;
- section 4 asks that recipients get a copy of the licence, that changed files
  say prominently that they were changed, and that copyright, patent,
  trademark and attribution notices are kept (the release has no `NOTICE`
  file; some tunes do, and it must then be passed on);
- section 5: commercial use is licensed only to a legal entity whose annual
  revenue is below 10 million US dollars; qualified non-profits are exempt
  from that threshold for non-commercial and research use;
- section 7 gives no trademark rights beyond naming the origin.

The revenue limit goes with the weights: anyone who serves or publishes a
converted file has to pass it on. `calib/lfm2/pack.py` writes the licence and
the statement of changes into the container's manifest.

## Request to tokens

    <|startoftext|><|im_start|>user
    the state


    QUESTION:
    Is the sky blue?

    Reply with yes or no only.<|im_end|>
    <|im_start|>assistant

Without a state the question's text follows `user` directly. The text of a
question is d1's, and the code is shared (`d1::prompt::Prompt`). What differs from d1:

- **Packing.** d1 packs all questions behind the state and lets a set mask
  keep them apart. Here the state is one token sequence and every question is
  tokenized by itself and continues from the state's end: a branched sequence
  (`kernels/glint_backend.h`). A request with one question is tokenized as one
  string, which can merge tokens across the joint, as the release does.
- **Nothing before the answer.** d1 puts `<think></think>` there.
- **Special tokens in the caller's text are not escaped**, because the release
  does not (the token check has such requests). A state that contains `<|im_end|>` is read as that token, so a
  caller's text can end the turn. d1 and decider4b prevent this; a service
  that passes on untrusted text should strip `<|...|>` first.
- **No calibration.** The temperature is 1. A `calibration.json` in the
  release folder is read if a tune has one in d1's format.

`gds tokens --family lfm2 --expect` holds the Rust prompt to the release's own
runner (`calib/lfm2/tokens_ref.py`).

Pictures head the user turn (`src/family/lfm2/picture.rs`): one of up to 524,288
pixels as 64 to 256 tokens, a larger one as 2 to 10 tiles of 256 tokens, each
after a token naming its row and column, and the whole once more.
`calib/lfm2/media_ref.py` holds tokens and pixels to the release's runner. A
picture so long that one piece is over 1,024 patches is refused, as the
release's processor fails on it.

Deliberate differences from the release: a `score` answers the median level,
as for every family (the release returns the expected level; the
probabilities are the same); a logit that is not finite is an error (the
release returns NaN); a packed request is limited by `--max-tokens` (the
release has no limit).

## The trunk, and what is shared with `d1`

Width 2048, 30 layers (22 convolution, 8 attention), vocabulary 128,000, the
output table tied to the embedding.

    h += mixer(rmsnorm(h))
    h += w2(silu(w1 n) * (w3 n)),   n = rmsnorm(h)

| Part | d1 (LFM3) | lfm2 (LFM2.5) | Backend operation |
|---|---|---|---|
| Gated causal depthwise convolution | 7 taps, straight down all rows | 3 taps, restarts from the state's end for every question | same arithmetic; `glint_conv_gate_branch` for the branches (new) |
| Feed-forward (SwiGLU) | 7680 wide | 10752 wide | same |
| RMSNorm, norm of each query and key head | yes | yes | same |
| Norm after each half ("sandwich") | yes | no | pre-norm blocks (`norm_out == NULL`), as decider4b |
| Attention heads | 16 of 128, 4 key/value | 32 of 64, 8 key/value | same |
| Gate per attention head | yes | none | gated-attention block with `w_gate == NULL` (new) |
| Mask | set mask, some layers windowed | full causal along the branch | the branch mask, as decider4b |
| Rotary embedding | half of each head | the whole head, base 10^6 | `glint_attention_prepare_rope` |
| Read-out | vocabulary logits of the option tokens | the same | same |

## ABI

One operation (bit 14), one block kind (6) and one flag (bit 8) were added
(section "Pre-norm causal convolution trunks" of the header):

- `glint_conv_gate_branch`, `GLINT_OP_CONV_BRANCH`: the gated convolution
  whose taps follow the row's own chain;
- `GLINT_BLOCK_CONV_BRANCH`: the convolution block that uses it;
- `GLINT_FEATURE_UNGATED`: the gated-attention block accepts no gate.

None is needed to run the model: a backend without them is driven from its
stage operations, one row per question. `GLINT_LFM2_ROWS=1` forces that.

## Integer and float

Integer (`d1q`), 166 matrices over 120 GEMM inputs: every weight matrix of
every layer.

| GEMM input | Matrices |
|---|---|
| `L{i}.conv_in` | `conv.in_proj` (6144 x 2048) |
| `L{i}.conv_out` | `conv.out_proj` (2048 x 2048) |
| `L{i}.attn_in` | `q_proj` (2048 x 2048), `k_proj`, `v_proj` (512 x 2048) |
| `L{i}.attn_out` | `out_proj` (2048 x 2048) |
| `L{i}.ffn_in` | `w1`, `w3` (10752 x 2048) |
| `L{i}.ffn_mid` | `w2` (2048 x 10752) |

Float: the embedding, the RMSNorms, the convolution taps, the attention
products.

## Conversion

`calib/lfm2/`, on CPU, with the release's own model code. `LQ_BUNDLE` is the
release's snapshot folder, `LQ_WORK` the folder for everything written.

    selftest.py 6 REQUESTS.jsonl 0 2             # before any long run
    calibrate.py 6 CALIB.jsonl '^L([0-9]|1[0-4])\.'   # in parts: see its header
    calibrate.py 6 CALIB.jsonl '^L(1[5-9]|2[0-9])\.'
    build.py 6 8 8                                # GPTQ; no weight is rounded
    pack.py CONFIGS.json w8a8
    golden.py CONFIGS.json w8a8 EVAL.jsonl ID
    evalq.py 6 EVAL.jsonl CONFIGS.json w8a8       # the integer model's answers
    ref.py 6 EVAL.jsonl OUT.jsonl                 # the float model's answers

`tiny.py` writes a small random model in the release's layout for trying the
whole chain. Its answers are chaotic: moving the embeddings by one part in
10^7 changes them as much as going from the Python simulation to `gds` does,
so judge a fixture by its integer sums and by the first layers, not by
answers.

## The calibrated 8-bit build

Made 2026-12-27 from revision `05b80faf`: 249 real requests, 720 questions,
320,597 tokens; 166 matrices solved by GPTQ, none rounded; 2.96 GB. On 16
threads of a busy EPYC 7532 the pass took 81 minutes and the solve 23. "Changed"
is a `noul` that crosses 0.5 or another option or level picked.

| CPU backend | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests against float32 | 259 | 0.0062 | 0.040 | 0.073 | 2 (0.8%) |
| of them `noul` | 202 | 0.0064 | 0.040 | 0.073 | 2 (1.0%) |
| of them `choice` | 57 | 0.0053 | 0.022 | 0.022 | 0 |
| `score`, 40 invented requests | 120 | 0.0069 | 0.042 | 0.048 | 1 (0.8%) |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0061 | 0.029 | 0.029 | 2 (3.3%) |
| the exact simulation against float32, a sample | 131 | 0.0063 | 0.034 | 0.050 | 2 (1.5%) |
| the CPU backend against the simulation, the same sample | 131 | 0.0072 | 0.048 | 0.061 | 1 (0.8%) |

- Golden: 166 of 166 products bit-exact at the stages, blocks and graph levels.
- The backend is as far from the simulation as either is from float32: the
  distance is the model's own response to 8-bit activations. The build is
  accepted.
- Both changed held-out decisions, and both among many options, had a margin
  under 0.1 in float32.
- Speed on the CPU backend: 126 tokens a second (219,772 tokens in 1,748 s).
- The family keeps d1's `answer_holds`: every figure on real requests is inside.

### On the cards

2026-12-27, one request at a time, float16 between the integer products. Golden:
166 of 166 products bit-exact on every backend and card at the stages and blocks
levels, and at the graph level on CUDA and Vulkan (SYCL and HIP have none).

| Run, held-out requests (259 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0068 | 0.059 | 0.068 | 5 (1.9%) | 13,320 |
| Arc Pro B70, Vulkan | 0.0059 | 0.037 | 0.057 | 3 (1.2%) | 5,738 |
| Radeon R9700, HIP | 0.0068 | 0.032 | 0.067 | 3 (1.2%) | 20,163 |
| Radeon R9700, Vulkan | 0.0066 | 0.044 | 0.060 | 2 (0.8%) | 8,687 |
| RTX 4090, CUDA | 0.0064 | 0.044 | 0.063 | 2 (0.8%) | 16,776 |
| RTX 4090, Vulkan | 0.0059 | 0.033 | 0.036 | 5 (1.9%) | 6,071 |

| Over the six runs | Mean | Largest | Decisions changed |
|---|---|---|---|
| `score`, 40 invented requests, 120 answers | 0.0060 to 0.0075 | 0.032 to 0.049 | 0 to 2 |
| `choice` of 11 to 23 options, 60 answers | 0.0060 to 0.0080 | 0.025 to 0.040 | 1 to 2 |
| the held-out answers against the CPU backend's | 0.0069 to 0.0078 | 0.060 to 0.068 | 2 to 3 |

## Earlier results

- Tokens: identical to the release's runner on 1,143 real requests
  (1,401,462 tokens) and 29 synthetic corner cases.
- Small random models (five layers, all 8-bit, all 4-bit and mixed): 27 of 27
  matrix products bit-exact on the CPU backend; the answers of 94 requests
  are bit-identical at the stage, block and whole-forward levels, with
  branches and with one row per question.
- The same fixtures against the Python simulation, mean and largest
  difference of 314 answers: 8-bit 0.0085 / 0.048, mixed 0.0057 / 0.034, 4-bit
  0.039 / 0.45. The 4-bit one is over `gds check`'s limits. The simulation
  against itself with the 10^-7 change above (114 answers): 8-bit 0.0076 /
  0.038, 4-bit 0.030 / 0.48.
- The real model in float32 on 12 short requests: the release's one pass for
  all questions equals one pass per question within 2.2e-6, and the rotated
  float products equal the plain ones within 4.1e-7. The release asks for
  transformers 5.14 or later; these runs used 5.7.0 (torch 2.11.0, tokenizers
  0.22.2), which its code accepts. The tokens of the corner cases, combining
  marks included, are the same under 5.7.0, 5.17.0 and 5.23.0.
- The real model as an 8-bit file calibrated on only those 12 requests (1,056
  tokens; a test of the path, not a build to use): 166 of 166 matrix products
  bit-exact on the CPU backend, answers bit-identical at every level with
  branches and without. Its 44 answers are at mean 0.0047, largest 0.011,
  from the float32 model, but on the very requests it was calibrated on, so
  this says nothing about accuracy.
- Conversion cost at 6 threads: 19.2 GB of memory at most in parts of six
  layers, 30 to 75 seconds of GPTQ a layer.

## Tunes that use this family

By file hashes and configuration on Hugging Face on 2026-12-26; none was
downloaded or run. Same shapes, same `prompt.py`, bfloat16 weights:

- `yannelli/d1-3b-cli-command-risk`, its `-v1.5`, and
  `yannelli/d1-3b-code-review-decisions`: the same tokenizer file too;
- `heath0xFF/touch-grass-v0`, `WasamiKirua/liquid-d1-3b-memory-gate`: another
  `tokenizer.json`, so run the token check; both have a `NOTICE`.

Needs work: `OceanLabs/Coral-2-3B` (its own model class and configuration
name), `OceanLabs/Coral-2-3B-fast` (its own prompt and runner). LoRA adapters
have to be merged first. `LiquidAI/d1-2B` and `d1-Omni-2B` are LFM3 (`d1`);
`d1-omni-600M` is an encoder with a centred convolution and fits neither.
Every tune needs its own calibration.

## On the cards

2026-12-26: Arc Pro B70 with SYCL, R9700 with HIP, RTX 4090 with CUDA, and all
three with Vulkan; the whole forward with CUDA and Vulkan only.
`backend_conformance` 21 of 21 and `lfm2_graph` on each. Golden sums: 27 of 27
on the small `w8a8` model, 27 of 27 on `w4a4` (Vulkan's came a
day later), and 166 of 166 on a smoke build of the real model (12 short calibration
requests, not a file to serve). 4-bit weights with 8-bit activations came
a day later: 27 of 27 on the small model, on every card. Answers of
the small models against the simulation, beside the simulation disturbed by
float16 rounding (3e-4) at every norm:

| Build | Device runs (six; three at 4 bits), mean | Largest | Control: mean / largest |
|---|---|---|---|
| `w8a8` | 0.0151 to 0.0159 | 0.107 | 0.0159 / 0.082 |
| `w4a4` | 0.2093 to 0.2121 | 0.857 | 0.264 / 0.790 |

## Not yet done

- No equalised 8-bit build script for this family; the plain build did not need one.
- No 4-bit or mixed build of the real model.
- As for d1, `gds` refuses a question whose `instructions` are not text and a
  description of an option that is neither text nor null; the release writes
  them as JSON.

## Builds: d1-3B

Written by `scripts/builds_matrix.py` from `docs/results/d1-3b.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:d1-3b -->
Evaluated on 85 held-out real requests, 259 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0062 / 0.040 / 0.073, 2 changed; 126 tokens/s | **runs cleanly** (Arc Pro B70); 0.0068 / 0.059 / 0.068, 5 changed; 13,320 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0068 / 0.032 / 0.067, 3 changed; 20,163 tokens/s | **runs cleanly** (RTX 4090); 0.0064 / 0.044 / 0.063, 2 changed; 16,776 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0059 / 0.037 / 0.057, 3 changed; 5,738 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0066 / 0.044 / 0.060, 2 changed; 8,687 tokens/s | **runs cleanly** (RTX 4090); 0.0059 / 0.033 / 0.036, 5 changed; 6,071 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 166 of 166 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0301 / 0.222 / 0.291, 10 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 166 of 166 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0296 / 0.142 / 0.190, 5 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 166 of 166 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0796 / 0.413 / 0.419, 29 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0143 mean, 0.071 largest, 0 changed (the Arc Pro B70 on the same answers: 0.0147 mean, 0.074 largest, 3 changed; CPU against card: 0.0150 mean, 0.090 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0193 / 0.130 / 0.143, 8 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0138 mean, 0.069 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0154 mean, 0.085 largest, 1 changed; CPU against card: 0.0177 mean, 0.091 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0196 / 0.137 / 0.187, 4 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0147 mean, 0.061 largest, 2 changed (the Arc Pro B60 on the same answers: 0.0146 mean, 0.088 largest, 2 changed; CPU against card: 0.0161 mean, 0.091 largest, 0 changed) | **outside limits** (Arc Pro B60); 0.0191 / 0.117 / 0.152, 9 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0285 mean, 0.149 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0233 mean, 0.159 largest, 2 changed; CPU against card: 0.0200 mean, 0.164 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0300 / 0.169 / 0.219, 10 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0176 mean, 0.100 largest, 1 changed (the Arc Pro B60 on the same answers: 0.0163 mean, 0.065 largest, 2 changed; CPU against card: 0.0205 mean, 0.112 largest, 3 changed) | **outside limits** (Arc Pro B60); 0.0194 / 0.111 / 0.127, 7 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0322 mean, 0.215 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0284 mean, 0.178 largest, 3 changed; CPU against card: 0.0361 mean, 0.325 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0424 / 0.329 / 0.387, 18 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:d1-3b -->
