# The `strands` family: Strands Decider on Qwen3.5

First model: StrandsAgents/strands-decider-2B-hobson-v21. The release is a
rank-16 LoRA adapter and a pointer head on Qwen/Qwen3.5-2B-Base, all
Apache-2.0 (the release's `LICENSE.md`, which also lists its training data;
the base model's Hub licence; the code at strands-labs/strands-decider).
Quantizing and redistributing are allowed with the notices kept. The calibrated
8-bit file is published at
[NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q).

It has no trunk of its own here. The trunk, the branches and the pointer head
are shared with the other families on this trunk (`src/family/qwen35`,
`docs/decider4b.md`), driven by this release's configuration. What is this
family's: the prompt, the layer norm in front of the head, the temperatures,
and the scripts that load the release.

| | decider4b | hobson-v21 |
|---|---|---|
| Width, layers, feed-forward | 2560, 32, 9216 | 2048, 24, 6144 |
| Attention heads / key-value heads x width | 16 / 4 x 256 | 8 / 2 x 256 |
| Gated delta net key / value heads x width | 16 / 32 x 128 | 16 / 16 x 128 |
| Pointer head | two linears to 256 | a LayerNorm (weight and bias, eps 1e-5), then two linears to 256 |
| GEMMs | 208 | 156 |

## Request to tokens

Plain text, no chat template and no delimiter tokens. The state and each
question are tokenized on their own (no special tokens are added):

    <state>
    {state}
    </state>
    <question type="choice">
    Select exactly one option.
    {instructions}
    <options>
    1. {name} — {description}
    2. {name}
    </options>
    </question>
    <answer>

- State and instructions are text (stripped), or an object or list written as
  `json.dumps(indent=2, ensure_ascii=False)`. The state is required and may be
  empty; null, numbers and booleans are refused.
- Header lines: noul "Decide whether the statement is true of the state.",
  choice "Select exactly one option.", score "Rate the state against the
  ordered levels below (lowest first).".
- Options: a noul is `false` then `true`, with the release's default
  descriptions unless `criteria` replaces them; a choice has 2 to 255 named
  options; a score has 2 to 10 levels of text, named `0`, `1`, ... A
  description is put on one line; an empty one is left out.
- The answer is read at the question's last token against, per option, the
  last token wholly inside the option's line. Where the tokenizer joins the
  end of a line to the newline (`?` + newline is one token), that token does
  not count and the one before it is read.
- A question without `"type"` is the first of noul, choice, score that its
  `criteria` fit. Unknown fields are ignored. Both as the release does.
- The state and the longest question together may take `max_length` tokens
  (4,096). There is no limit on the number of questions; when they do not all
  fit `--max-tokens` behind the state, `gds` makes several passes.
- **Nothing is escaped.** As in the release, a state that contains
  `</state>` or a special token's text reads as that. Callers who pass text
  they do not control should know it.

- The tokenizer is the release's own `tokenizer.json`, not the base model's.
  They differ: the release's split pattern lacks `\p{M}`, so text with
  combining marks (Hindi, Thai, vowelled Arabic) becomes other tokens than
  under Qwen3.5-2B-Base's file. The release's code loads its own file, and
  every transformers 5 tried uses it as written (`docs/qwen35.md`); that is what
  `gds` matches.

`gds tokens --family strands --expect` holds `src/family/strands/prompt.rs` to
the release's own package (`calib/strands/tokens_ref.py`): token ids, option
rows and refusals.

Differences from the release's server that are deliberate, because `gds`
serves one contract for every family: a refusal is HTTP 400 (the release: 422);
a `score` answer is the median level and `confidence` the largest probability
(the release: the expected level, and a formula with its `ordinal_smoothing`);
answers are not rounded to four digits; `usage.input_tokens` counts what `gds`
processes. Pictures (`images` or `media`, at most four) are read when the server
has the vision file (`--vision`, `docs/multimodal.md`), as by the release's
vision engine; the tower is the base model's, which the release does not carry. Two are not deliberate: JSON that
escapes half a surrogate pair is refused here and read by Python, and `NaN` or
`Infinity` as a bare word is not JSON here and is to Python.

## The read-out

With `h` the final-normed hidden state and `n = LayerNorm(h)`:

    logit[j] = (W_k n[option j] + b_k) . (W_q n[answer] + b_q) / sqrt(pointer_dim)

and a softmax over the options, over the temperature fitted for the question's
type (`temperature_by_kind`; hobson-v21: 0.818 noul and choice, 1.192 score).

## Model file

Layout of `decider4b`'s, plus `float.pointer.norm.weight` and `.bias`; the
family refuses a file without them. The adapter is merged into the base in
float32 before anything else happens; there is no adapter at run time. It
touches the gated delta nets' two gate matrices, which stay float, so
`in_proj_ab` is float32 here. Float tensors the adapter does not touch keep the
base's bfloat16. The manifest's `arch` is the base's text configuration;
`arch.strands` holds `max_length`, the temperatures, `head_type`,
`pointer_dim` and `ordinal_smoothing`. Only `tokenizer.json` is read from the
release folder.

## ABI

On top of what `decider4b` needs:

| Level | Needs |
|---|---|
| stages, blocks | `GLINT_OP_LAYERNORM` (existing) |
| graph | `GLINT_FEATURE_GRAPH_POINTER_LAYERNORM`: `glint_graph_create_pointer_layernorm`, a pointer graph with the layer norm in front of its head |

The function is looked up on its own: a library without it runs the family at
the block level. The CPU, CUDA and Vulkan backends implement it; HIP and SYCL
have no whole-forward level and refuse it.

`GLINT_STRANDS_ROWS=1` runs one causal row per question instead of one
branched pass.

## Sibling releases

Read from their files, not run: `strands-decider-2B-hobson-v19`
(`hobson_config.json`) and `strands-decider-2B-qwen3.5-v1-2610` (pointer
dimension 768, LoRA rank 48) are the same base and head, and differ in values
this family reads from the release. The Gemma 4 releases (E2B to 31B) have
another trunk, and from v2 another head: not served, and refused.

## Calibration

`calib/strands/`, on CPU, with the release's package, its base model and PEFT
(`strands-decider` 0.5.0 asks for transformers 5.15 or later and peft 0.21 or
later). `dq.py` reuses `calib/decider4b/dq.py` whole.

| Script | Does |
|---|---|
| `tricky.py`, `tokens_ref.py` | corner-case requests; the release's token ids for a request file |
| `selftest.py` | merged model against the adapter at run time; state-once against row per question |
| `ref.py` | the release's own engine in float32: the reference answers, with library versions |
| `calibrate.py` | one pass of the calibration requests: Hessians and sample rows; resumable |
| `build.py` | activation steps and GPTQ; solves are tied to the calibration pass |
| `pack.py` | the `d1q` container, read back and compared |
| `run.py` | `eq`, `evalq`, `golden`, `ablate`, `gptq_check` of `calib/decider4b`, on this family |
| `tiny.py` | a small random release (base, adapter, head) for all of the above and `gds` |

## Results

The calibrated 8-bit build (`w8a8`, 2.40 GB), 2026-12-26: 416 real requests
(1,594 questions, 329,059 tokens, none longer than 2,457) for the statistics,
150 matrices solved, none rounded. The rule that chose the requests is
`calib/qwen35_sets.md`. Held out from them: 199 real requests, 699 answers
(567 `noul`, 132 `choice`), 219,907 tokens. Real traffic has no `score`
question, so that row is the 40 invented requests of `calib/score_requests.py`.

| Run | Against | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|---|
| CPU backend | the release in float32 | 699 | 0.0050 | 0.020 | 0.032 | 4 (0.6%) |
| Exact integer simulation, 38 of the requests | the release in float32 | 131 | 0.0054 | 0.021 | 0.022 | 0 |
| CPU backend | the simulation | 131 | 0.0059 | 0.025 | 0.031 | 0 |
| CPU backend, invented `score` requests | the release in float32 | 120 | 0.0045 | 0.013 | 0.013 | 0 |

The golden request's 156 products are bit-exact on every backend and card, at
every level each has. The 699 held-out answers against float32:

| Run | Mean | 99th percentile | Largest | Decisions changed |
| --- | --- | --- | --- | --- |
| CPU | 0.0050 | 0.020 | 0.032 | 4 (0.6%) |
| SYCL (Arc Pro B70) | 0.0049 | 0.023 | 0.033 | 5 (0.7%) |
| HIP (Radeon AI PRO R9700) | 0.0048 | 0.021 | 0.033 | 3 (0.4%) |
| CUDA (RTX 4090) | 0.0050 | 0.022 | 0.027 | 5 (0.7%) |
| Vulkan (B70) | 0.0048 | 0.022 | 0.032 | 3 (0.4%) |
| Vulkan (R9700) | 0.0048 | 0.021 | 0.032 | 6 (0.9%) |
| Vulkan (RTX 4090) | 0.0051 | 0.021 | 0.035 | 9 (1.3%) |

Any two of these seven runs are as far from each other as from float32: mean
0.0050 to 0.0056, 99th percentile 0.021 to 0.026, largest 0.028 to 0.053, 0.4
to 1.4% of decisions. `Family::answer_holds` is twice the largest of each. The
120 invented `score` answers are at mean 0.0041 to 0.0051 from float32 on every
run, with at most one level changed.

| Run | 199 requests, one at a time | Tokens a second | Median request under 1,500 tokens | Longest request (2,322 tokens) |
| --- | --- | --- | --- | --- |
| CPU | 1,252.9 s | 176 | 3,644 ms | 11,628 ms |
| SYCL (Arc Pro B70) | 18.5 s | 11,892 | 49 ms | 175 ms |
| HIP (Radeon AI PRO R9700) | 16.8 s | 13,076 | 55 ms | 175 ms |
| CUDA (RTX 4090) | 11.7 s | 18,789 | 40 ms | 128 ms |
| Vulkan (B70) | 37.2 s | 5,917 | 118 ms | 388 ms |
| Vulkan (R9700) | 41.8 s | 5,267 | 132 ms | 433 ms |
| Vulkan (RTX 4090) | 33.7 s | 6,534 | 108 ms | 340 ms |

Device time. Each card had another service loaded beside the test (the B70 a decision server, the RTX 4090
an embedding server); the R9700 is capped at 210 W and the RTX 4090 at 150 W. The CPU is 20 threads of a busy host.

Of the CPU run's four changed decisions, all are among the 81 answers where the float model's
two best options are within 0.1 of each other. This is half the distance of
the 4B models on this trunk (0.010 to 0.013), so no equalised build was made.

Earlier checks, on the CPU backend; `docs/qwen35.md` has the cards.

| What | Result |
|---|---|
| Tokens, option rows and refusals against the release's package | 1,347 real requests (1.13M tokens; 74 refused by both), 78 synthetic corner cases (35 refused) and the 19 edge requests, all identical |
| Merged model against the release with its adapter at run time | largest probability difference 1.8e-7 (one request) |
| Smoke build of the real weights: integer sums | 156 of 156 GEMMs bit-exact at the stage, block and graph levels |
| The same build's answers, by level | bit for bit equal |
| The same against the release's float32 answers, 8 short synthetic requests | 20 answers, mean 0.0048, largest 0.0122; one near-tie (0.390 against 0.382) picked the other way |
| Tiny random models, attention last and attention first; 8-bit, 4-bit and mixed | integer sums exact, the three levels bit for bit equal |
| 300 questions in one request, 255 options, a request of two passes | the levels and row-per-question runs bit for bit equal |

The smoke build (12 short synthetic requests) only showed that the chain works.
The calibrated build above replaces it.

A tiny random model's answers cannot be compared across implementations:
moving its GEMM inputs by 1e-7 of their value moves its answers by up to 0.2.
On the cards, which work in float16, its 4-bit builds moved by 0.055 and 0.165 on
average (largest 0.99) with every integer sum exact. The control is the Python
simulation with its GEMM inputs and outputs rounded to float16: 0.031 and 0.114
on average, largest 0.997. So this is the random model's sensitivity, and the
integer sums and the graph test are what judge a backend here.

## Not yet done

- MXFP8, and the builds with every feed-forward matrix in MXFP4 or NVFP4, as finished files. The others are built (`docs/builds-matrix.md`).
- The release's published evaluation, on the float model or on the build.
- States near the 4,096-token limit: the longest real request has 2,457.
- Served over HTTP from a card: the cards have run it through `gds check`. On the CPU the finished `nvfp4`, `mxfp4` and `int4` files were
  served over HTTP on 2026-12-28: ten requests each, every number equal to `gds check` on the same backend.
- The sibling releases: read, not converted or run.
- The number of questions in a request has no limit of its own, only the
  server's limit on the body.

## Builds: strands

Written by `scripts/builds_matrix.py` from `docs/results/strands.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:strands -->
Evaluated on 699 answers of held-out real requests. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 20 threads); 0.0050 / 0.020 / 0.032, 4 changed; 176 tokens/s | **runs cleanly** (Arc Pro B70); 0.0049 / 0.023 / 0.033, 5 changed; 11,892 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0048 / 0.021 / 0.033, 3 changed; 13,076 tokens/s | **runs cleanly** (RTX 4090); 0.0050 / 0.022 / 0.027, 5 changed; 18,789 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0048 / 0.022 / 0.032, 3 changed; 5,917 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0048 / 0.021 / 0.032, 6 changed; 5,267 tokens/s | **runs cleanly** (RTX 4090); 0.0051 / 0.021 / 0.035, 9 changed; 6,534 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.0165 / 0.072 / 0.118, 15 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0157 / 0.055 / 0.107, 7 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0660 / 0.253 / 0.308, 79 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0148 mean, 0.047 largest, 7 changed (the Arc Pro B60 on the same answers: 0.0128 mean, 0.046 largest, 3 changed; CPU against card: 0.0144 mean, 0.049 largest, 6 changed) | **runs cleanly** (Arc Pro B60); 0.0096 / 0.044 / 0.059, 10 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0128 mean, 0.054 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0136 mean, 0.047 largest, 4 changed; CPU against card: 0.0158 mean, 0.059 largest, 7 changed) | **runs cleanly** (Arc Pro B70); 0.0101 / 0.042 / 0.063, 8 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0153 mean, 0.042 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0135 mean, 0.055 largest, 4 changed; CPU against card: 0.0146 mean, 0.049 largest, 6 changed) | **runs cleanly** (Arc Pro B70); 0.0099 / 0.042 / 0.060, 11 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0200 mean, 0.071 largest, 10 changed (the Arc Pro B60 on the same answers: 0.0211 mean, 0.085 largest, 9 changed; CPU against card: 0.0145 mean, 0.043 largest, 7 changed) | **outside limits** (Arc Pro B60); 0.0152 / 0.074 / 0.105, 22 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0194 mean, 0.077 largest, 5 changed (the Arc Pro B60 on the same answers: 0.0168 mean, 0.064 largest, 5 changed; CPU against card: 0.0210 mean, 0.069 largest, 8 changed) | **outside limits** (Arc Pro B60); 0.0132 / 0.057 / 0.072, 12 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0290 mean, 0.091 largest, 10 changed (the Arc Pro B60 on the same answers: 0.0307 mean, 0.111 largest, 13 changed; CPU against card: 0.0376 mean, 0.159 largest, 13 changed) | **outside limits** (Arc Pro B60); 0.0236 / 0.102 / 0.121, 26 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:strands -->
