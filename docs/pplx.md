# The `pplx` family: perplexity-ai/pplx-decider-flash-v1.3 and its relatives

pplx-decider-flash-v1.3 answers typed questions (`noul`, `choice`, `score`)
about a state. It is a fine-tune of Qwen3.5-4B whose full attention looks both
ways, with a 255-row linear read-out. The model and its code are Apache-2.0,
as is the base model; `LICENSE` and `NOTICE` must stay with a quantized or
redistributed copy. Pictures are read when the server has the vision file
(`--vision`, `docs/multimodal.md`); the releases take no video.

The family has been written and tested on the CPU backend with a small random
model and with the first four layers of the real one. **The real model has not
been converted**: there is no build, and no accuracy or speed figure, yet.

## The releases that load

| Release | Prompt | Limit | Differs in |
|---|---|---|---|
| perplexity-ai/pplx-decider-flash-v1.3 | version 4 | 32,768 a sequence | |
| grafanalabs/gavel-1-flash | version 4 | 32,768 | weights only |
| perplexity-ai/pplx-decider-flash-v1.2 | version 3 | 262,144 | prompt, temperature |
| HAL-X-AI/THX-02 | version 3 | 262,144 | v1.2's prompt; the backbone's config is nested, one weight file |
| inclusionAI/LemonDecider | version 3 | 8,192 | stricter request checks; the read-out is inside the main weight file |

All five have the same trunk shape, the same 255 answer codes and one
temperature. The prompt version, limit, temperature and codes come from the
model file's `arch` (`decision`), or from the release folder in any of these
layouts. Another version, marker, pooling or attention mode is refused.

LemonDecider's answers carry no `confidence` in its own code; `gds` sends one.
Its weights load through the release's own `DecisionModel` in `calib/pplx/dq.py`.

**Licences and checksums**, read 2026-12-26. v1.3, v1.2, THX-02 and gavel are
Apache-2.0. **LemonDecider's licence is unclear**: its model card names none.
Its `LICENSE` is the Apache-2.0 text and its `NOTICE` gives the backbone
(Apache-2.0) and parts of the protocol code (MIT, `LICENSE.code`), but nothing
says under which terms its own trained weights are offered. Ask its authors
before publishing a converted copy. We converted and measured one (below); the file is not published. In v1.3, `release-manifest.json` has
SHA-256 values that do not match the published `NOTICE`, `README.md` and
`tokenizer.json`, and lists three `locate-span/` files that are not in the
repository; both weight files, the read-out and the source match.

## Request to tokens

`src/family/pplx/prompt.rs` ports `pplx_decider/protocol.py`.

**Version 4** (`joint-chunked-readout-v1`) tokenizes the context (the system
line and the state, closed by `<|fim_middle|>`) and each question (closed by
`<|fim_suffix|>`) on their own and joins the ids. The release evaluates it with
one sequence per question, repeating the context, and so does `gds`. The
release's optional "isolated" mode (all questions in one sequence, each seeing
the state and itself, under a custom mask) is not served.

**Version 3** (`joint-question-inline-readout-v1`) is one text: the state, then
every question numbered from 0, each followed by its `<|fim_suffix|>`, in a
closed chat template. Every question sees the others, so an answer depends on
which questions are asked together, as in the release. A request over the limit
has its questions halved until each part fits, numbered from 0 in each part.

In both, a value that is not text is written by `json.dumps(ensure_ascii=False)`
with Python's spaces (`src/pyjson.rs`, `dumps`), Python's falsy values count as
absent where the release tests for truth, and a `noul`'s options are false,
then true. The answer is read at `<|fim_suffix|>`.

**Text that looks like a delimiter.** The releases rewrite the tokenizer's
nine `all_special_tokens` and their own markers with full-width brackets. They
do not rewrite the other added tokens: `<|im_start|>`, `<think>` and the like
in a caller's text become the special tokens themselves, and version 3 leaves
`<|fim_middle|>`. `gds` does the same, because the model is asked what the
release would ask it. A caller with hostile text should know it.

**The tokenizer file is not the whole tokenizer.** transformers 5.17.0, which
the releases pin, replaces the splitting pattern in `tokenizer.json` by its
own. The files of v1.2, v1.3 and gavel keep combining marks with their letters
(`\p{M}`); the replacement does not, so Hindi, Thai and Arabic text gives other
tokens than the file alone. `Tokenizer::split_as_qwen2` (`src/family/qwen35`)
applies the replacement. The files of THX-02 and LemonDecider already have it.

**Refused**: requests the release refuses, a sequence over the limit, `locate`
questions and any request with video.

## Trunk and read-out

The trunk is the shared one, `src/family/qwen35` ([qwen35.md](qwen35.md)). This
family's `Use` of it is `sensenova`'s: a separate head of 255 rows, full
attention, no branches; version 3 reads several rows of one sequence. It adds no operation to the backend interface and no feature bit; a block or
whole-graph backend needs `GLINT_FEATURE_FULL_ATTENTION`.

The gated delta net stays causal. The read-out is a 255 x 2560 matrix without
bias, uploaded below the embedding in one table (class `i` is row `vocab + i`)
in float. Logits are divided by the temperature; a softmax runs over the
question's own options. `confidence` follows the release: for a choice, the
best probability above an even share; for a score, one minus the mean distance
from the best level over that of an even spread.

## Conversion

`calib/pplx/` holds only what differs from `calib/sensenova/`, whose scripts it
runs:

| Script | Does |
|---|---|
| `dq.py` | loads the release's own `Decider` in float32, its sequences and the manifest's `arch` |
| `run.py calibrate`, `build`, `pack`, `golden`, `evalq`, `ref` | `calib/sensenova`'s scripts on that adapter |
| `tokens_ref.py`, `tricky.py` | the release's token ids; synthetic corner cases |
| `selftest.py` | the adapter against the release's `decide()`, before a long run |
| `tiny.py`, `first_layers.py` | a small random model in the release's layout; the first layers of a real one |

    export DQ_BUNDLE=<release folder> DQ_WORK=<work folder> DQ_NAME=<model name>
    python calib/pplx/run.py calibrate THREADS CALIBRATION.jsonl
    python calib/pplx/run.py build THREADS 8 8
    python calib/pplx/run.py pack CONFIGS.json w8a8

What is integer and what is float is as in [sensenova.md](sensenova.md): every
large matrix of the trunk is integer, solved by GPTQ and never rounded.

## Results so far

**Tokens.** `gds tokens --expect` against each release's own code, under the
pinned transformers 5.17.0:

| Requests | v1.3 | v1.2 | THX-02 | LemonDecider | gavel-1-flash |
|---|---|---|---|---|---|
| 72 synthetic corner cases | identical | identical | identical | identical | identical |
| 1,143 real requests | identical (9.7M tokens) | identical (1.5M tokens) | not run | not run | not run |

The corner cases include combining marks in eight scripts, forged delimiters,
Python's numbers and falsy values, 255 and 256 options, each limit at and one
past its edge, halved questions, and what each release refuses. `gds` has a
limit of its own, 32,768 tokens unless `--max-tokens` says otherwise; version
3 releases take more. A request with several questions costs a version 4
release more: six to seven times the tokens of version 3 on our requests.

**Graph.** CPU backend, 8-bit builds (`w8a8`) of two small random models (one
of each protocol) and of the real model's first four layers: every integer sum
of the golden request bit-exact (26 of 26) at the stages, blocks and graph
levels, and no decision different from the exact Python simulation on 39
answers of each.

| Model | Mean difference | Largest |
|---|---|---|
| random, version 4 | 0.0023 | 0.0094 |
| random, version 3 | 0.0014 | 0.0061 |
| first four real layers | 0.0050 | 0.0128 |

`tests/qwen35_graph.rs` holds it at every level on a synthetic container,
several questions in one sequence included.

**Answers.** Shaped as the release's `protocol.answer` shapes them (78
answers, equal to the last digits).

**Float reference.** The real v1.3 in float32 under the release's own code
answered 8 synthetic requests (15 questions, one state each in Hindi and Thai) with
sensible answers. The comparison with `gds` is under "The calibrated 8-bit builds".

## The calibrated 8-bit builds

<!-- measured:pplx-v1.3 -->
### pplx-decider-flash-v1.3 in 8 bits

Made 2026-12-27 from revision `3df8d577`: 172 real requests, 329,414 tokens in this layout, chosen by the rule in the build's RECIPE.md; 200 matrices solved by GPTQ, none rounded. 6.13 GB. The pass took 9 min and the solve 12 min, on an RTX 4090.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests, a sample | 60 | 0.0073 | 0.049 | 0.049 | 0 (0.0%) |
| the exact simulation, a sample of the held-out ones | 60 | 0.0064 | 0.036 | 0.036 | 0 (0.0%) |
| the CPU backend against the simulation, the same sample | 60 | 0.0079 | 0.045 | 0.045 | 0 (0.0%) |

Golden: 208 of 208 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.012, 99th percentile 0.07, largest 0.20, 2% of decisions on the cards; mean 0.01, 99th percentile 0.06, largest 0.15, 1.5% of decisions on the CPU. Inside them: held-out real requests (6 runs), the 23 requests with pictures (6 runs). **Outside our limits on the 40 invented `score` requests in 4 of 6 runs**: the worst figure of each kind: 4 of 120 decisions changed, 3.3% (limit 2%). Too few answers to judge against the limits (we ask for 100): the CPU sample of the held-out requests (60 answers; largest difference 0.049, at most 0 changed); the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.080, at most 1 changed). The CPU backend answered a sample of the held-out requests; the cards answered all. The worst run of all changed 4 of 120 answers (3.3%: `score`, SYCL on the Arc B70). CPU speed: 74 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (185 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0045 | 0.039 | 0.046 | 0 (0.0%) | 5,347 |
| Arc Pro B70, Vulkan | 0.0043 | 0.032 | 0.040 | 0 (0.0%) | 2,843 |
| Radeon R9700, HIP | 0.0044 | 0.032 | 0.040 | 0 (0.0%) | 7,158 |
| Radeon R9700, Vulkan | 0.0041 | 0.041 | 0.054 | 0 (0.0%) | 2,799 |
| RTX 4090, CUDA | 0.0043 | 0.030 | 0.042 | 0 (0.0%) | 9,006 |
| RTX 4090, Vulkan | 0.0044 | 0.039 | 0.052 | 1 (0.5%) | 3,185 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0090 to 0.0105 | 0.040 to 0.047 | 2 to 4 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0082 to 0.0101 | 0.045 to 0.080 | 0 to 1 |
| 23 requests with pictures | 117 | 0.0040 to 0.0048 | 0.024 to 0.048 | 0 to 2 |
| the held-out answers against the CPU backend's | 60 | 0.0084 to 0.0096 | 0.045 to 0.062 | 0 to 0 |
<!-- /measured:pplx-v1.3 -->

<!-- measured:gavel-1-flash -->
### gavel-1-flash in 8 bits

Made 2026-12-28 from revision `7efaaf8a`: 172 real requests, 329,414 tokens in this layout, chosen by the rule in the build's RECIPE.md; 200 matrices solved by GPTQ, none rounded. 6.13 GB. The pass took 7 min and the solve 10 min, on an RTX 4090.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests, a sample | 60 | 0.0062 | 0.039 | 0.039 | 1 (1.7%) |
| the exact simulation, a sample of the held-out ones | 60 | 0.0050 | 0.040 | 0.040 | 1 (1.7%) |
| the CPU backend against the simulation, the same sample | 60 | 0.0071 | 0.042 | 0.042 | 0 (0.0%) |

Golden: 208 of 208 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.012, 99th percentile 0.07, largest 0.20, 2% of decisions on the cards; mean 0.01, 99th percentile 0.06, largest 0.15, 1.5% of decisions on the CPU. Inside them: held-out real requests (6 runs), the 40 invented `score` requests (6 runs), the 23 requests with pictures (6 runs).  Too few answers to judge against the limits (we ask for 100): the CPU sample of the held-out requests (60 answers; largest difference 0.039, at most 1 changed); the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.069, at most 0 changed). The CPU backend answered a sample of the held-out requests; the cards answered all. The worst run of all changed 1 of 60 answers (1.7%: held-out requests, the CPU backend). CPU speed: 81 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (185 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0045 | 0.039 | 0.041 | 0 (0.0%) | 5,295 |
| Arc Pro B70, Vulkan | 0.0048 | 0.036 | 0.110 | 0 (0.0%) | 2,854 |
| Radeon R9700, HIP | 0.0042 | 0.031 | 0.031 | 0 (0.0%) | 7,205 |
| Radeon R9700, Vulkan | 0.0045 | 0.034 | 0.066 | 0 (0.0%) | 2,799 |
| RTX 4090, CUDA | 0.0049 | 0.044 | 0.045 | 1 (0.5%) | 8,861 |
| RTX 4090, Vulkan | 0.0045 | 0.029 | 0.037 | 0 (0.0%) | 3,162 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0087 to 0.0104 | 0.040 to 0.059 | 0 to 1 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0067 to 0.0096 | 0.037 to 0.069 | 0 to 0 |
| 23 requests with pictures | 117 | 0.0037 to 0.0042 | 0.028 to 0.053 | 0 to 1 |
| the held-out answers against the CPU backend's | 60 | 0.0071 to 0.0093 | 0.038 to 0.054 | 1 to 2 |
<!-- /measured:gavel-1-flash -->

<!-- measured:pplx-v1.2 -->
### pplx-decider-flash-v1.2 in 8 bits

Made 2026-12-28 from revision `281b36bf`: 245 real requests, 321,170 tokens in this layout, chosen by the rule in the build's RECIPE.md; 200 matrices solved by GPTQ, none rounded. 6.13 GB. The pass took 6 min and the solve 7 min, on an RTX 4090.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests, a sample | 60 | 0.0073 | 0.054 | 0.054 | 0 (0.0%) |
| the exact simulation, a sample of the held-out ones | 60 | 0.0090 | 0.062 | 0.062 | 3 (5.0%) |
| the CPU backend against the simulation, the same sample | 60 | 0.0079 | 0.058 | 0.058 | 3 (5.0%) |

Golden: 208 of 208 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.012, 99th percentile 0.07, largest 0.20, 2% of decisions on the cards; mean 0.01, 99th percentile 0.06, largest 0.15, 1.5% of decisions on the CPU. Inside them: held-out real requests (6 runs), the 23 requests with pictures (6 runs). **Outside our limits on the 40 invented `score` requests in 2 of 6 runs**: Vulkan on the Arc B70, 3 of 120 decisions changed, 2.5% (limit 2%); HIP on the R9700, 3 of 120 decisions changed, 2.5% (limit 2%). Too few answers to judge against the limits (we ask for 100): the CPU sample of the held-out requests (60 answers; largest difference 0.054, at most 0 changed); the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.177, at most 2 changed). The CPU backend answered a sample of the held-out requests; the cards answered all. The worst run of all changed 2 of 60 answers (3.3%: `choice` of 11 to 23 options, HIP on the R9700). CPU speed: 59 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (236 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0085 | 0.067 | 0.074 | 2 (0.8%) | 3,804 |
| Arc Pro B70, Vulkan | 0.0079 | 0.044 | 0.061 | 2 (0.8%) | 2,516 |
| Radeon R9700, HIP | 0.0070 | 0.037 | 0.051 | 0 (0.0%) | 6,602 |
| Radeon R9700, Vulkan | 0.0077 | 0.046 | 0.059 | 1 (0.4%) | 2,636 |
| RTX 4090, CUDA | 0.0080 | 0.051 | 0.074 | 1 (0.4%) | 8,266 |
| RTX 4090, Vulkan | 0.0079 | 0.045 | 0.072 | 0 (0.0%) | 2,790 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0093 to 0.0110 | 0.035 to 0.077 | 1 to 3 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0117 to 0.0156 | 0.040 to 0.177 | 0 to 2 |
| 23 requests with pictures | 117 | 0.0046 to 0.0055 | 0.023 to 0.050 | 0 to 0 |
| the held-out answers against the CPU backend's | 60 | 0.0072 to 0.0095 | 0.054 to 0.067 | 0 to 2 |
<!-- /measured:pplx-v1.2 -->

<!-- measured:thx-02 -->
### THX-02 in 8 bits

Made 2026-12-28 from revision `9d140f41`: 245 real requests, 321,170 tokens in this layout, chosen by the rule in the build's RECIPE.md; 200 matrices solved by GPTQ, none rounded. 6.13 GB. The pass took 7 min and the solve 7 min, on an RTX 4090.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests, a sample | 60 | 0.0087 | 0.049 | 0.049 | 0 (0.0%) |
| the exact simulation, a sample of the held-out ones | 60 | 0.0061 | 0.038 | 0.038 | 0 (0.0%) |
| the CPU backend against the simulation, the same sample | 60 | 0.0067 | 0.057 | 0.057 | 0 (0.0%) |

Golden: 208 of 208 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.012, 99th percentile 0.07, largest 0.20, 2% of decisions on the cards; mean 0.01, 99th percentile 0.06, largest 0.15, 1.5% of decisions on the CPU. Inside them: the 23 requests with pictures (6 runs). **Outside our limits on held-out real requests in 1 of 6 runs**: Vulkan on the RTX 4090, 99th percentile 0.093 (limit 0.07). **Outside our limits on the 40 invented `score` requests in 2 of 6 runs**: HIP on the R9700, 4 of 120 decisions changed, 3.3% (limit 2%); Vulkan on the R9700, 3 of 120 decisions changed, 2.5% (limit 2%). Too few answers to judge against the limits (we ask for 100): the CPU sample of the held-out requests (60 answers; largest difference 0.049, at most 0 changed); the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.106, at most 2 changed). The CPU backend answered a sample of the held-out requests; the cards answered all. The worst run of all changed 4 of 120 answers (3.3%: `score`, HIP on the R9700). CPU speed: 58 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (236 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0072 | 0.048 | 0.066 | 1 (0.4%) | 3,804 |
| Arc Pro B70, Vulkan | 0.0075 | 0.050 | 0.071 | 1 (0.4%) | 2,516 |
| Radeon R9700, HIP | 0.0067 | 0.045 | 0.061 | 1 (0.4%) | 6,563 |
| Radeon R9700, Vulkan | 0.0073 | 0.057 | 0.066 | 3 (1.3%) | 2,633 |
| RTX 4090, CUDA | 0.0077 | 0.052 | 0.075 | 0 (0.0%) | 8,173 |
| RTX 4090, Vulkan | 0.0084 | 0.093 | 0.116 | 4 (1.7%) | 2,794 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0081 to 0.0096 | 0.035 to 0.045 | 1 to 4 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0118 to 0.0160 | 0.058 to 0.106 | 0 to 2 |
| 23 requests with pictures | 117 | 0.0044 to 0.0053 | 0.025 to 0.045 | 0 to 0 |
| the held-out answers against the CPU backend's | 60 | 0.0063 to 0.0096 | 0.046 to 0.157 | 0 to 1 |
<!-- /measured:thx-02 -->

<!-- measured:lemondecider -->
### LemonDecider in 8 bits

Made 2026-12-28 from revision `4193a122`: 229 real requests, 231,503 tokens in this layout, chosen by the rule in the build's RECIPE.md; 200 matrices solved by GPTQ, none rounded. 6.13 GB. The pass took 5 min and the solve 7 min, on an RTX 4090.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests, a sample | 60 | 0.0092 | 0.135 | 0.135 | 0 (0.0%) |
| the exact simulation, a sample of the held-out ones | 60 | 0.0066 | 0.052 | 0.052 | 0 (0.0%) |
| the CPU backend against the simulation, the same sample | 60 | 0.0082 | 0.083 | 0.083 | 0 (0.0%) |

Golden: 208 of 208 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.012, 99th percentile 0.07, largest 0.20, 2% of decisions on the cards; mean 0.01, 99th percentile 0.06, largest 0.15, 1.5% of decisions on the CPU. Inside them: held-out real requests (6 runs), the 23 requests with pictures (6 runs). **Outside our limits on the 40 invented `score` requests in 3 of 6 runs**: the worst figure of each kind: 4 of 120 decisions changed, 3.3% (limit 2%). Too few answers to judge against the limits (we ask for 100): the CPU sample of the held-out requests (60 answers; largest difference 0.135, at most 0 changed); the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.070, at most 1 changed). The CPU backend answered a sample of the held-out requests; the cards answered all. The worst run of all changed 4 of 120 answers (3.3%: `score`, HIP on the R9700). CPU speed: 57 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (272 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0077 | 0.047 | 0.052 | 4 (1.5%) | 4,222 |
| Arc Pro B70, Vulkan | 0.0073 | 0.057 | 0.064 | 3 (1.1%) | 2,638 |
| Radeon R9700, HIP | 0.0074 | 0.042 | 0.077 | 1 (0.4%) | 6,748 |
| Radeon R9700, Vulkan | 0.0072 | 0.043 | 0.070 | 3 (1.1%) | 2,719 |
| RTX 4090, CUDA | 0.0072 | 0.044 | 0.051 | 2 (0.7%) | 8,660 |
| RTX 4090, Vulkan | 0.0083 | 0.051 | 0.113 | 4 (1.5%) | 2,953 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0101 to 0.0116 | 0.051 to 0.087 | 1 to 4 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0097 to 0.0123 | 0.043 to 0.070 | 0 to 1 |
| 23 requests with pictures | 117 | 0.0058 to 0.0071 | 0.035 to 0.069 | 0 to 0 |
| the held-out answers against the CPU backend's | 60 | 0.0083 to 0.0116 | 0.061 to 0.171 | 0 to 0 |
<!-- /measured:lemondecider -->

### pplx-decider-flash-v1.2: NVFP4 from the equalised model (2026-12-30)

The first `nvfp4` file changes 1 of 236 answers, `fp8` none, so we tried again from the model equalised by `run.py eq`. The
equalised float model gives the original's answers (largest difference 1.5e-6 on 14 answers), and its GEMM inputs are the
original's times the chosen scales (relative error 2e-6 at five inputs of layers 10 and 11). The result is worse: FP8 of the
equalised model changes 5 answers (4 of the 121 held out), and NVFP4 changes 3 (2) at 9% of the work, 5 (4) at 32% and 12 (8) at
64%. The first file stays. No calibration we have tried brings `nvfp4` level with `fp8` for this model.

## Not yet done

- **`Family::answer_holds`** is d1's default. It holds v1.3's held-out requests on all six backend and card pairs.
- **No 4-bit integer file**, and the calibration used text requests only.
- **torch and torchvision** were 2.11.0 and 0.26.0, not the pinned 2.14.0 and
  0.29.0. transformers was the pinned 5.17.0.
- `locate`, and version 4's isolated mode. A list in the state
  that looks like picture parts is JSON text, as in the release; only
  `images` holds pictures there.

## Builds: pplx-decider-flash-v1.3

Written by `scripts/builds_matrix.py` from `docs/results/pplx-v1.3.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:pplx-v1.3 -->
Evaluated on 62 held-out real requests, 185 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0073 / 0.049 / 0.049, 0 changed; 74 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0045 / 0.039 / 0.046, 0 changed; 5,347 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0044 / 0.032 / 0.040, 0 changed; 7,158 tokens/s | **runs cleanly** (RTX 4090); 0.0043 / 0.030 / 0.042, 0 changed; 9,006 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0043 / 0.032 / 0.040, 0 changed; 2,843 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0041 / 0.041 / 0.054, 0 changed; 2,799 tokens/s | **runs cleanly** (RTX 4090); 0.0044 / 0.039 / 0.052, 1 changed; 3,185 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0170 / 0.260 / 0.307, 3 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0251 / 0.198 / 0.224, 1 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0809 / 0.497 / 0.522, 12 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0093 mean, 0.055 largest, 0 changed (the Arc Pro B70 on the same answers: 0.0087 mean, 0.068 largest, 0 changed; CPU against card: 0.0109 mean, 0.052 largest, 0 changed) | **runs cleanly** (Arc Pro B70); 0.0060 / 0.049 / 0.068, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0084 mean, 0.070 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0090 mean, 0.066 largest, 1 changed; CPU against card: 0.0105 mean, 0.060 largest, 0 changed) | **runs cleanly** (Arc Pro B70); 0.0063 / 0.054 / 0.066, 1 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0118 mean, 0.073 largest, 0 changed (the Arc Pro B60 on the same answers: 0.0113 mean, 0.065 largest, 0 changed; CPU against card: 0.0110 mean, 0.104 largest, 0 changed) | **runs cleanly** (Arc Pro B60); 0.0089 / 0.062 / 0.065, 0 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0119 / 0.106 / 0.141, 1 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0111 mean, 0.088 largest, 0 changed (the Arc Pro B70 on the same answers: 0.0108 mean, 0.067 largest, 0 changed; CPU against card: 0.0144 mean, 0.082 largest, 0 changed) | **runs cleanly** (Arc Pro B70); 0.0074 / 0.061 / 0.067, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0162 / 0.132 / 0.160, 1 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:pplx-v1.3 -->

## Builds: gavel-1-flash

Written by `scripts/builds_matrix.py` from `docs/results/gavel-1-flash.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:gavel-1-flash -->
Evaluated on 62 held-out real requests, 185 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0062 / 0.039 / 0.039, 1 changed; 81 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0045 / 0.039 / 0.041, 0 changed; 5,295 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0042 / 0.031 / 0.031, 0 changed; 7,205 tokens/s | **runs cleanly** (RTX 4090); 0.0049 / 0.044 / 0.045, 1 changed; 8,861 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0048 / 0.036 / 0.110, 0 changed; 2,854 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0045 / 0.034 / 0.066, 0 changed; 2,799 tokens/s | **runs cleanly** (RTX 4090); 0.0045 / 0.029 / 0.037, 0 changed; 3,162 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0137 / 0.134 / 0.147, 1 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0211 / 0.137 / 0.181, 1 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0770 / 0.680 / 0.789, 11 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0104 mean, 0.064 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0087 mean, 0.087 largest, 1 changed; CPU against card: 0.0116 mean, 0.081 largest, 0 changed) | **runs cleanly** (Arc Pro B70); 0.0067 / 0.053 / 0.087, 1 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0091 mean, 0.062 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0101 mean, 0.045 largest, 0 changed; CPU against card: 0.0086 mean, 0.056 largest, 1 changed) | **runs cleanly** (Arc Pro B70); 0.0074 / 0.045 / 0.060, 0 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0109 mean, 0.098 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0112 mean, 0.093 largest, 2 changed; CPU against card: 0.0118 mean, 0.066 largest, 1 changed) | **outside limits** (Arc Pro B70); 0.0089 / 0.074 / 0.093, 2 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0113 / 0.078 / 0.129, 1 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 102 answers of the 29 shortest requests against float32: 0.0113 mean, 0.103 largest, 1 changed (the Arc Pro B70 on the same answers: 0.0105 mean, 0.120 largest, 1 changed; CPU against card: 0.0123 mean, 0.089 largest, 0 changed) | **outside limits** (Arc Pro B70); 0.0076 / 0.079 / 0.120, 1 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0176 / 0.160 / 0.302, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:gavel-1-flash -->

## Builds: pplx-v1.2

Written by `scripts/builds_matrix.py` from `docs/results/pplx-v1.2.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:pplx-v1.2 -->
Evaluated on 79 held-out real requests, 236 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0073 / 0.054 / 0.054, 0 changed; 59 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0085 / 0.067 / 0.074, 2 changed; 3,804 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0070 / 0.037 / 0.051, 0 changed; 6,602 tokens/s | **runs cleanly** (RTX 4090); 0.0080 / 0.051 / 0.074, 1 changed; 8,266 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0079 / 0.044 / 0.061, 2 changed; 2,516 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0077 / 0.046 / 0.059, 1 changed; 2,636 tokens/s | **runs cleanly** (RTX 4090); 0.0079 / 0.045 / 0.072, 0 changed; 2,790 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0205 / 0.121 / 0.163, 7 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0120 / 0.079 / 0.102, 2 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1237 / 0.544 / 0.548, 32 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0136 mean, 0.088 largest, 3 changed (the Arc Pro B60 on the same answers: 0.0132 mean, 0.058 largest, 0 changed; CPU against card: 0.0150 mean, 0.073 largest, 3 changed) | **runs cleanly** (Arc Pro B60); 0.0104 / 0.058 / 0.062, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0143 mean, 0.168 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0150 mean, 0.105 largest, 3 changed; CPU against card: 0.0197 mean, 0.165 largest, 7 changed) | **runs cleanly** (Arc Pro B70); 0.0113 / 0.065 / 0.105, 4 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0143 mean, 0.113 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0154 mean, 0.069 largest, 1 changed; CPU against card: 0.0157 mean, 0.072 largest, 1 changed) | **runs cleanly** (Arc Pro B70); 0.0114 / 0.061 / 0.075, 1 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0188 / 0.101 / 0.132, 3 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0137 mean, 0.105 largest, 2 changed (the Arc Pro B60 on the same answers: 0.0139 mean, 0.058 largest, 1 changed; CPU against card: 0.0153 mean, 0.086 largest, 3 changed) | **runs cleanly** (Arc Pro B60); 0.0108 / 0.051 / 0.064, 1 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0297 / 0.152 / 0.200, 7 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:pplx-v1.2 -->

## Builds: thx-02

Written by `scripts/builds_matrix.py` from `docs/results/thx-02.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:thx-02 -->
Evaluated on 79 held-out real requests, 236 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0087 / 0.049 / 0.049, 0 changed; 58 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0072 / 0.048 / 0.066, 1 changed; 3,804 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0067 / 0.045 / 0.061, 1 changed; 6,563 tokens/s | **runs cleanly** (RTX 4090); 0.0077 / 0.052 / 0.075, 0 changed; 8,173 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0075 / 0.050 / 0.071, 1 changed; 2,516 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0073 / 0.057 / 0.066, 3 changed; 2,633 tokens/s | **outside limits** (RTX 4090); 0.0084 / 0.093 / 0.116, 4 changed; 2,794 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0210 / 0.125 / 0.174, 6 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0103 / 0.049 / 0.075, 2 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1044 / 0.490 / 0.542, 28 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0132 mean, 0.083 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0125 mean, 0.070 largest, 0 changed; CPU against card: 0.0152 mean, 0.079 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0102 / 0.048 / 0.070, 2 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0141 mean, 0.058 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0115 mean, 0.061 largest, 0 changed; CPU against card: 0.0159 mean, 0.077 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0104 / 0.061 / 0.093, 3 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0131 mean, 0.072 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0120 mean, 0.068 largest, 0 changed; CPU against card: 0.0148 mean, 0.082 largest, 2 changed) | **runs cleanly** (Arc Pro B70); 0.0105 / 0.060 / 0.068, 2 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0168 / 0.094 / 0.186, 3 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 111 answers of the 31 shortest requests against float32: 0.0178 mean, 0.064 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0165 mean, 0.121 largest, 0 changed; CPU against card: 0.0189 mean, 0.087 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0132 / 0.069 / 0.121, 1 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0259 / 0.159 / 0.202, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:thx-02 -->

## Builds: lemondecider

Written by `scripts/builds_matrix.py` from `docs/results/lemondecider.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:lemondecider -->
Evaluated on 90 held-out real requests, 272 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0092 / 0.135 / 0.135, 0 changed; 57 tokens/s; a sample of 60 answers | **runs cleanly** (Arc Pro B70); 0.0077 / 0.047 / 0.052, 4 changed; 4,222 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0074 / 0.042 / 0.077, 1 changed; 6,748 tokens/s | **runs cleanly** (RTX 4090); 0.0072 / 0.044 / 0.051, 2 changed; 8,660 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0073 / 0.057 / 0.064, 3 changed; 2,638 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0072 / 0.043 / 0.070, 3 changed; 2,719 tokens/s | **runs cleanly** (RTX 4090); 0.0083 / 0.051 / 0.113, 4 changed; 2,953 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0284 / 0.191 / 0.233, 11 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0096 / 0.050 / 0.058, 3 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1250 / 0.491 / 0.646, 38 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0117 mean, 0.057 largest, 0 changed (the Arc Pro B60 on the same answers: 0.0122 mean, 0.056 largest, 1 changed; CPU against card: 0.0145 mean, 0.081 largest, 1 changed) | **runs cleanly** (Arc Pro B60); 0.0114 / 0.059 / 0.071, 4 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0141 mean, 0.078 largest, 1 changed (the Arc Pro B60 on the same answers: 0.0135 mean, 0.098 largest, 1 changed; CPU against card: 0.0154 mean, 0.067 largest, 0 changed) | **outside limits** (Arc Pro B60); 0.0122 / 0.067 / 0.098, 2 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0137 mean, 0.092 largest, 0 changed (the Arc Pro B60 on the same answers: 0.0155 mean, 0.070 largest, 0 changed; CPU against card: 0.0151 mean, 0.105 largest, 0 changed) | **outside limits** (Arc Pro B60); 0.0149 / 0.070 / 0.119, 4 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0179 / 0.090 / 0.097, 6 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0234 mean, 0.120 largest, 2 changed (the Arc Pro B60 on the same answers: 0.0216 mean, 0.109 largest, 1 changed; CPU against card: 0.0223 mean, 0.117 largest, 1 changed) | **outside limits** (Arc Pro B60); 0.0219 / 0.121 / 0.155, 7 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0278 / 0.161 / 0.210, 8 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:lemondecider -->
