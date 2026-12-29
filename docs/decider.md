# The `decider` family: Mapika/decider-2b, decider-4b, decider-0.8b

Decision models on the Qwen3.5 text trunk, read from the vocabulary logits
of the option letters. Weights and the release's code (`decider-ai` on PyPI,
1.10.0 was used) are Apache-2.0, as is the base (Qwen/Qwen3.5-2B-Base):
quantizing and redistributing are allowed with the notices kept. The model
card names training sets whose own terms are non-commercial or unstated
(IconQA, ScienceQA, TQA, RACE, RAVEN, VAST, ACOS, Hateful Memes); anybody
publishing a converted file should repeat that. The calibrated 8-bit file of
the 2B, whose card does, is published at
[NeuralNotwerk/decider-2b-Glint-d1q](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q).

**The trunk is not this family's.** It is the shared one in
`src/family/qwen35/` (`docs/qwen35.md`), which reads every size from the model's configuration. What is here is the prompt
(`src/family/decider/prompt.rs`), the read-out and its temperatures
(`mod.rs`), and in `calib/decider/` the request code and the container's
names.

| | 0.8B | 2B | 4B |
|---|---|---|---|
| Width, layers, feed-forward | 1024, 24, 3584 | 2048, 24, 6144 | 2560, 32, 9216 |
| Attention heads / key-value heads (256 each) | 8 / 2 | 8 / 2 | 16 / 4 |
| Gated delta net key / value heads (128 each) | 16 / 16 | 16 / 16 | 16 / 32 |
| Temperature: choice, noul, score | 1.03 for all | 2.465, 0.05, 2.833 | 2.098, 0.05, 3.152 |

Only the 2B has been run. The other two are read from their configurations.

## Request to tokens

Plain text, no chat template, no delimiter tokens:

    Context:
    <state>

    Question: <instructions>
    Options:
    (A) <option>
    (B) <option>
    Answer: (

- Every question is a row of its own: context, then question. The labels are
  A to Z, then the 229 two-letter strings that are one token (255 in all).
  Up to ten options the question is tokenized as one string; from eleven on
  it is assembled from tokens, one label token an option.
- A `score` is judged level by level (`isolated_levels`): one yes/no row a
  level, which shows neither the level's number nor the other levels.
- A context over 32,768 tokens is cut there without notice, as in the
  release. Its other limits (1,024 rows, 36,864 tokens a row, 1,048,576 over
  the rows) refuse. `gds --max-tokens` is 32,768 by default and refuses
  earlier, so a full-length context needs a larger value.

Pictures (`assets` named in the state, `images` or `media`; at most four) are
read when the server has the vision file (`--vision`, `docs/multimodal.md`).

Deliberate differences from the release's server:

- a refusal is HTTP 400 with an `error` object (there 422, 413 or 500);
- refused here and served there: `independent: false`, an empty `questions`, options that are lists or
  objects inside a list, `NaN` as a level key or JSON literal;
- a `score` answer is the median level (there the expected value); numbers
  are not rounded to four decimals; `confidence` is the largest probability
  (there it is rescaled, and `certainty`, `level_fit` and `fit_mass` are
  added);
- only `/v1/systemone`: no `/decide` route. A release whose configuration
  asks for the chat layout, `schema_first` or `temperature_by_options` is
  refused at load.

## The read-out

With `h` the final-normed hidden state at the row's last token and `E` the
token embedding (the release ties its head to it):

    logit[j] = h . E[label j],   p = softmax(logit / T)

`T` depends on the answer's type. A score's distribution is P(yes) of each
level's row, normalised.

The release's 0.05 for `noul` was picked for a benchmark's band rule, not
fitted: it multiplies the logit difference by 20, so nearly every yes/no
answer is 0 or 1 and says nothing of the model's certainty. The release's
own note gives 3.185 as the calibrated value. `gds` serves what
`decider_config.json` says. It also means that any small change near a tie,
quantization included, moves a `noul` answer far; compare builds at the
calibrated temperature, or on logits, as well as on the served answers.

## One pass per request

As decider4b: a branched sequence, the context once and every row continuing
from its end, or one causal row each on a backend without branches
(`GLINT_DECIDER_ROWS=1` forces that). On the CPU backend the two are
bit-identical.

## ABI

No function, operation or feature bit was added, and no kernel changed. The
family needs what decider4b needs (feature level 2) without the pointer head,
plus `glint_head` or `glint_graph_create` / `glint_graph_run` of level 1.
One thing the header leaves unsaid: `glint_graph_run` is here given level 2
blocks and `(state_len, group)` of a branched causal sequence. The CPU backend,
CUDA and Vulkan do this (tested on the cards). SYCL and HIP have no whole-forward level and serve at blocks.

The 2B and 0.8B have one value head per key head in the gated delta net,
where decider4b has two. `tests/backend_conformance.rs` has that shape too
(`gated_delta_net_with_one_value_head_per_key_head`), and it passes on the CPU
backend and every card.

## Conversion

`calib/decider/`, CPU, the release's own request code around HF transformers.
`dq.py` loads decider4b's and replaces the request and the read-out; `run.py`
runs decider4b's `build`, `eq`, `golden`, `evalq`, `ablate` and `selftest` on
this model; `calibrate.py`, `pack.py`, `ref.py`, `tokens_ref.py`, `tricky.py`
and `tiny.py` are this family's. `ref.py --release` also compares with the
release's own `system_one`.

    DQ_BUNDLE=<snapshot> DQ_WORK=<work folder> python calib/decider/calibrate.py THREADS requests.jsonl
    ... run.py build THREADS 8 8 ; pack.py configs.json w8a8 ; run.py golden configs.json w8a8 requests.jsonl ID

Then `run.py eq` and `DQ_EQ=<work folder>/builds/eq.pt` for the equalised
build. The 2B has 156 integer matrices over 96 GEMM inputs.

Tokenizer: the 2B's `tokenizer.json` has the split pattern without `\p{M}`, so
every transformers 5 loads it alike (`docs/qwen35.md`). `gds` sets that pattern
whatever the file says, for a sibling whose file differs.

## Checked so far

On the CPU backend; `docs/qwen35.md` has the cards. The request files are not in the repository.

- Tokens: identical to the release's on 126 synthetic corner cases (47 of
  them refused by both), 14 generic edge cases and 708 real requests
  (725,989 tokens).
- The float reference against the release's own `system_one`: 36 answers of
  the real 2B, largest difference 4.7e-5 (the release rounds to 1e-4).
- The trunk read from the vocabulary, synthetic container
  (`tests/qwen35_graph.rs`): stages, blocks and whole forward, branched
  and one row a question, bit for bit.
- A smoke build of the real 2B (`w8a8`, GPTQ on only 12 short invented
  requests, so **not a file to serve or judge**): 156 of 156 integer sums
  exact at each of the three levels; 36 answers on those same 12 requests at
  mean 0.0023, largest 0.016 from the float model, no decision changed.

## Results: the calibrated 8-bit build

`w8a8` of the 2B, 2.39 GB, 2026-12-27: 248 real requests (711 questions,
321,350 tokens) for the statistics, 150 matrices solved, none rounded. Held
out: 82 real requests, 251 answers (197 `noul`, 54 `choice`), 219,829 tokens.
`calib/qwen35_sets.md` has the rule that chose them. The golden request's 156
products are bit-exact at the three levels.

**At the calibrated yes/no temperature, 3.185**, against the float32 model on
the CPU backend:

| | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| all | 251 | 0.0059 | 0.036 | 0.042 | 4 (1.6%) |
| `noul` | 197 | 0.0058 | 0.037 | 0.042 | 2 |
| `choice` | 54 | 0.0062 | 0.035 | 0.035 | 2 |
| `score`, 40 invented requests | 120 | 0.0046 | 0.013 | 0.013 | 1 |

All four are among the 25 answers where the float model's two best options are
within 0.1. This is as close as `strands`, whose trunk has the same size, and
closer than the 4B models, so no equalised build was made.

**On logits** (yes minus no, before any temperature): the 197 `noul` answers
move by 0.099 on average, 0.47 at the 99th percentile, 0.56 at most. The
float model's own logit difference has a median size of 3.4; 2 of the 197 are
within 0.1 of a tie and 5 within 0.25.

**At the shipped yes/no temperature, 0.05**, which is what the file serves:

| | Answers | Mean | Median | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|---|
| CPU backend against float32 | 251 | 0.0062 | 0.0000 | 0.12 | 0.52 | 4 (1.6%) |
| exact simulation against float32, 39 requests | 130 | 0.0123 | 0.0000 | 0.40 | 0.55 | 2 (1.5%) |
| CPU backend against the simulation | 130 | 0.0136 | 0.0000 | 0.41 | 0.57 | 3 (2.3%) |

The same decisions change at either temperature, because a temperature does not
move the tie. What differs is the look of a near-tie: a logit moved by 0.1 is
0.4 of probability at 0.05 and 0.008 at 3.185. So one `noul` answer near a tie
may read 0.1 from one correct run and 0.6 from another.

The file carries the release's 0.05: it is the release's choice, and `gds`
serves a release as it is. A caller who wants yes/no answers that say how
certain the model is needs 3.185: `calib/decider/retemper.py` writes a copy of
the packed file with that one number changed.

**On the cards.** The golden request's 156 products are bit-exact on every
backend and card, at every level each has. The 251 held-out answers against
float32, at 3.185 and at the served 0.05:

| Run | Mean at 3.185 | 99th percentile | Largest | Mean at 0.05 | 99th percentile | Largest | Decisions changed (at either) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | 0.0059 | 0.036 | 0.042 | 0.0062 | 0.121 | 0.519 | 4 (1.6%) |
| SYCL (Arc Pro B70) | 0.0057 | 0.028 | 0.039 | 0.0082 | 0.373 | 0.767 | 2 (0.8%) |
| HIP (Radeon AI PRO R9700) | 0.0057 | 0.031 | 0.041 | 0.0062 | 0.278 | 0.336 | 1 (0.4%) |
| CUDA (RTX 4090) | 0.0060 | 0.037 | 0.061 | 0.0062 | 0.117 | 0.645 | 1 (0.4%) |
| Vulkan (B70) | 0.0058 | 0.026 | 0.041 | 0.0100 | 0.486 | 0.739 | 3 (1.2%) |
| Vulkan (R9700) | 0.0056 | 0.028 | 0.056 | 0.0052 | 0.142 | 0.424 | 0 (0.0%) |
| Vulkan (RTX 4090) | 0.0056 | 0.027 | 0.043 | 0.0049 | 0.112 | 0.504 | 1 (0.4%) |

Any two of the seven runs are, at 3.185, a mean of 0.0053 to 0.0073 apart (99th
percentile up to 0.057, largest up to 0.10); at 0.05, 0.007 to 0.013 (up to 0.66,
up to 0.93); 0.4 to 2.4% of decisions either way. The 120 invented `score`
answers are at mean 0.0046 to 0.0060 from float32, one to three levels changed.

| Run | 82 requests, one at a time | Tokens a second | Median request under 1,500 tokens | Longest request (9,802 tokens) |
| --- | --- | --- | --- | --- |
| CPU | 960.2 s | 229 | 2,095 ms | 38,791 ms |
| SYCL (Arc Pro B70) | 19.5 s | 11,262 | 46 ms | 1,012 ms |
| HIP (Radeon AI PRO R9700) | 17.4 s | 12,663 | 49 ms | 789 ms |
| CUDA (RTX 4090) | 11.7 s | 18,827 | 35 ms | 502 ms |
| Vulkan (B70) | 39.3 s | 5,590 | 108 ms | 1,815 ms |
| Vulkan (R9700) | 42.0 s | 5,233 | 119 ms | 1,898 ms |
| Vulkan (RTX 4090) | 35.0 s | 6,275 | 96 ms | 1,635 ms |

Device time. Each card had another service loaded beside the test (the B70 a decision server, the RTX 4090
an embedding server); the R9700 is capped at 210 W and the RTX 4090 at 150 W. The CPU is 20 threads of a busy host.

`Family::answer_holds` is twice the distance between correct runs, at
0.05: mean 0.03, 5% of decisions. The 99th percentile and the largest
difference cannot judge a backend at that temperature (both held at 1.0); compare
at 3.185 for that.

**The exact simulation of the 2B at 3.185** (39 requests, 130 answers): mean 0.0063 from float32, 99th percentile 0.025, largest
0.027, 2 changed; from the CPU run 0.0069, 0.028, 0.052, 3 changed.

## Results: the 4B and the 0.8B

Both have `w8a8` and the equalised `w8a8e`, calibrated and solved on two Radeon AI PRO R9700. The golden request is bit-exact for all
four files on the CPU at three levels, SYCL and HIP at both of theirs, CUDA and Vulkan (three cards) at three. Tables: below.
Recipes: `docs/calibration/decider-4b-mapika.md`, `decider-0.8b.md`.

The 4B ships the same yes/no temperature of 0.05 and gives 2.795 as the calibrated one. The same 251 held-out answers against float32:

| Run | `w8a8` at 2.795: mean, 99th percentile, largest, changed | `w8a8e` at 2.795 | `w8a8` at 0.05: mean, 99th, largest | `w8a8e` at 0.05 |
|---|---|---|---|---|
| CPU | 0.0103, 0.094, 0.124, 4 (1.6%) | 0.0069, 0.045, 0.060, 2 (0.8%) | not run | not run |
| SYCL (Arc Pro B70) | 0.0086, 0.067, 0.079, 3 (1.2%) | 0.0071, 0.055, 0.065, 5 (2.0%) | 0.0101, 0.079, 0.995 | 0.0127, 0.711, 0.995 |
| HIP (Radeon AI PRO R9700) | 0.0091, 0.055, 0.066, 1 (0.4%) | 0.0071, 0.055, 0.079, 2 (0.8%) | 0.0056, 0.234, 0.288 | 0.0065, 0.079, 0.995 |
| CUDA (RTX 4090) | 0.0084, 0.063, 0.081, 3 (1.2%) | 0.0071, 0.042, 0.049, 4 (1.6%) | 0.0105, 0.081, 0.988 | 0.0089, 0.080, 0.991 |
| Vulkan (B70) | 0.0095, 0.076, 0.093, 3 (1.2%) | 0.0069, 0.053, 0.084, 3 (1.2%) | 0.0135, 0.360, 0.995 | 0.0060, 0.037, 0.994 |
| Vulkan (R9700) | 0.0084, 0.069, 0.097, 2 (0.8%) | 0.0065, 0.050, 0.081, 2 (0.8%) | 0.0097, 0.073, 0.995 | 0.0069, 0.050, 0.995 |
| Vulkan (RTX 4090) | 0.0086, 0.073, 0.106, 5 (2.0%) | 0.0072, 0.044, 0.063, 3 (1.2%) | 0.0150, 0.982, 0.995 | 0.0064, 0.053, 0.984 |

What the 2B's section says of near ties holds here too: the 0.995 is one question that the float model puts at 0.476 at 2.795
and correct runs at 0.50 to 0.56. The decisions are the same at either temperature. At 2.795 `w8a8e` is inside the default limits on the CPU, HIP and
Vulkan and over the 1.5% of decisions on SYCL and CUDA; `w8a8` is inside on HIP only. Prefer `w8a8e`. The family's holds, measured
on the 2B, fit both sizes: the worst two runs of one 4B file are a mean of 0.0138 and 1.6% of decisions apart at 0.05, of one 0.8B file
0.0178 and 3.8%.

## Not done yet

- `w8a8e` of the 2B: only the 0.8B has one.
- Served over HTTP from a card: the cards have run it through `gds check`.
- The token comparison above was run on the 2B only.
- `independent: false`, the chat and schema-first layouts.

## Builds: decider

Written by `scripts/builds_matrix.py` from `docs/results/decider.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:decider -->
Evaluated on 251 answers of held-out real requests, at the calibrated temperature 3.185; decisions changed at either temperature. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 20 threads); 0.0059 / 0.036 / 0.042, 4 changed; 229 tokens/s | **runs cleanly** (Arc Pro B70); 0.0057 / 0.028 / 0.039, 2 changed; 11,262 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0057 / 0.031 / 0.041, 1 changed; 12,663 tokens/s | **runs cleanly** (RTX 4090); 0.0060 / 0.037 / 0.061, 1 changed; 18,827 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0058 / 0.026 / 0.041, 3 changed; 5,590 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0056 / 0.028 / 0.056, 0 changed; 5,233 tokens/s | **runs cleanly** (RTX 4090); 0.0056 / 0.027 / 0.043, 1 changed; 6,275 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0251 / 0.151 / 0.258, 7 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0282 / 0.170 / 0.255, 9 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0597 / 0.272 / 0.320, 20 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0121 mean, 0.053 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0120 mean, 0.062 largest, 3 changed; CPU against card: 0.0151 mean, 0.066 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0125 / 0.064 / 0.078, 6 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0128 mean, 0.092 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0136 mean, 0.061 largest, 3 changed; CPU against card: 0.0186 mean, 0.153 largest, 5 changed) | **runs cleanly** (Arc Pro B70); 0.0136 / 0.058 / 0.095, 4 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0129 mean, 0.052 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0126 mean, 0.053 largest, 4 changed; CPU against card: 0.0147 mean, 0.067 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0133 / 0.065 / 0.083, 6 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **runs cleanly** (Arc Pro B70); 0.0217 / 0.117 / 0.143, 7 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0141 mean, 0.080 largest, 5 changed (the Arc Pro B70 on the same answers: 0.0137 mean, 0.065 largest, 4 changed; CPU against card: 0.0166 mean, 0.088 largest, 5 changed) | **runs cleanly** (Arc Pro B70); 0.0148 / 0.065 / 0.066, 6 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0333 / 0.181 / 0.272, 15 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:decider -->

### decider-4b: which builds run where

<!-- builds:decider-4b-mapika -->
Evaluated on 82 held-out real requests, 251 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 16 threads); 0.0103 / 0.094 / 0.124, 4 changed; 70 tokens/s; outside on mean, 99th percentile, decisions changed; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **outside limits** (Arc Pro B70); 0.0086 / 0.067 / 0.079, 3 changed; 4,984 tokens/s; outside on 99th percentile; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **runs cleanly** (Radeon AI PRO R9700); 0.0091 / 0.055 / 0.066, 1 changed; 7,097 tokens/s; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **outside limits** (RTX 4090); 0.0084 / 0.063 / 0.081, 3 changed; 8,670 tokens/s; outside on 99th percentile; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | native, untested by us | **outside limits** (Arc Pro B70); 0.0095 / 0.076 / 0.093, 3 changed; 2,734 tokens/s; outside on 99th percentile; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **outside limits** (Radeon AI PRO R9700); 0.0084 / 0.069 / 0.097, 2 changed; 2,783 tokens/s; outside on 99th percentile; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **outside limits** (RTX 4090); 0.0086 / 0.073 / 0.106, 5 changed; 3,008 tokens/s; outside on 99th percentile, decisions changed; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **correct, slow** (EPYC 7532, 16 threads); 0.0069 / 0.045 / 0.060, 2 changed; 71 tokens/s; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **outside limits** (Arc Pro B70); 0.0071 / 0.055 / 0.065, 5 changed; 4,972 tokens/s; outside on decisions changed; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **runs cleanly** (Radeon AI PRO R9700); 0.0071 / 0.055 / 0.079, 2 changed; 7,061 tokens/s; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **outside limits** (RTX 4090); 0.0071 / 0.042 / 0.049, 4 changed; 8,666 tokens/s; outside on decisions changed; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0069 / 0.053 / 0.084, 3 changed; 2,727 tokens/s; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **runs cleanly** (Radeon AI PRO R9700); 0.0065 / 0.050 / 0.081, 2 changed; 2,772 tokens/s; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | **runs cleanly** (RTX 4090); 0.0072 / 0.044 / 0.063, 3 changed; 3,007 tokens/s; yes/no at the calibrated temperature 2.795, not the shipped 0.05 | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0324 / 0.203 / 0.313, 15 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0104 / 0.053 / 0.081, 2 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1047 / 0.603 / 0.728, 40 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0156 mean, 0.123 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0142 mean, 0.079 largest, 2 changed; CPU against card: 0.0184 mean, 0.121 largest, 1 changed) | **outside limits** (Arc Pro B70); 0.0136 / 0.077 / 0.087, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0149 mean, 0.104 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0153 mean, 0.129 largest, 0 changed; CPU against card: 0.0139 mean, 0.105 largest, 1 changed) | **outside limits** (Arc Pro B70); 0.0133 / 0.110 / 0.129, 2 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0165 mean, 0.094 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0150 mean, 0.076 largest, 2 changed; CPU against card: 0.0177 mean, 0.101 largest, 1 changed) | **outside limits** (Arc Pro B70); 0.0140 / 0.076 / 0.086, 6 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0227 / 0.144 / 0.167, 6 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0169 mean, 0.134 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0159 mean, 0.098 largest, 2 changed; CPU against card: 0.0206 mean, 0.132 largest, 1 changed) | **outside limits** (Arc Pro B70); 0.0147 / 0.080 / 0.117, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0304 / 0.195 / 0.300, 12 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:decider-4b-mapika -->

### decider-0.8b: which builds run where

<!-- builds:decider-0.8b -->
Evaluated on 82 held-out real requests, 251 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 16 threads); 0.0131 / 0.066 / 0.079, 2 changed; 337 tokens/s; outside on mean, 99th percentile | **outside limits** (Arc Pro B70); 0.0140 / 0.078 / 0.093, 3 changed; 14,128 tokens/s; outside on mean, 99th percentile | **outside limits** (Radeon AI PRO R9700); 0.0139 / 0.070 / 0.082, 4 changed; 15,167 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (RTX 4090); 0.0145 / 0.079 / 0.104, 2 changed; 23,544 tokens/s; outside on mean, 99th percentile | native, untested by us | **outside limits** (Arc Pro B70); 0.0141 / 0.080 / 0.090, 3 changed; 7,297 tokens/s; outside on mean, 99th percentile | **outside limits** (Radeon AI PRO R9700); 0.0129 / 0.059 / 0.092, 5 changed; 6,229 tokens/s; outside on mean, decisions changed | **outside limits** (RTX 4090); 0.0131 / 0.054 / 0.059, 4 changed; 8,027 tokens/s; outside on mean, decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 16 threads); 0.0113 / 0.064 / 0.074, 2 changed; 298 tokens/s; outside on mean, 99th percentile | **outside limits** (Arc Pro B70); 0.0113 / 0.059 / 0.068, 4 changed; 14,075 tokens/s; outside on mean, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0111 / 0.076 / 0.123, 5 changed; 15,132 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (RTX 4090); 0.0121 / 0.062 / 0.095, 5 changed; 23,384 tokens/s; outside on mean, 99th percentile, decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0108 / 0.054 / 0.072, 4 changed; 7,308 tokens/s; outside on mean, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0116 / 0.064 / 0.066, 3 changed; 6,230 tokens/s; outside on mean, 99th percentile | **outside limits** (RTX 4090); 0.0116 / 0.058 / 0.076, 5 changed; 8,049 tokens/s; outside on mean, decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0546 / 0.326 / 0.473, 17 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0164 / 0.088 / 0.112, 1 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1891 / 0.721 / 0.828, 54 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0345 mean, 0.138 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0296 mean, 0.133 largest, 9 changed; CPU against card: 0.0327 mean, 0.143 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0257 / 0.132 / 0.168, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0258 mean, 0.098 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0297 mean, 0.132 largest, 4 changed; CPU against card: 0.0297 mean, 0.127 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0262 / 0.132 / 0.160, 9 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0368 mean, 0.156 largest, 10 changed (the Arc Pro B70 on the same answers: 0.0367 mean, 0.151 largest, 8 changed; CPU against card: 0.0327 mean, 0.133 largest, 8 changed) | **outside limits** (Arc Pro B70); 0.0330 / 0.173 / 0.288, 13 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0402 / 0.181 / 0.284, 16 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0380 mean, 0.137 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0346 mean, 0.151 largest, 8 changed; CPU against card: 0.0404 mean, 0.129 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0293 / 0.151 / 0.198, 14 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0604 / 0.298 / 0.369, 22 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:decider-0.8b -->
