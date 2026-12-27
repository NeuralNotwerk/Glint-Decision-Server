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
Its weights are not read by the conversion scripts (its tokens are checked).

**Licences and checksums**, read 2026-12-26. v1.3, v1.2, THX-02 and gavel are
Apache-2.0. **LemonDecider's licence is unclear**: its model card names none.
Its `LICENSE` is the Apache-2.0 text and its `NOTICE` gives the backbone
(Apache-2.0) and parts of the protocol code (MIT, `LICENSE.code`), but nothing
says under which terms its own trained weights are offered. Ask its authors
before publishing a converted copy. In v1.3, `release-manifest.json` has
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
sensible answers. There is nothing of `gds` to compare them with until the
model is converted.

## Not yet done

- **The conversion of the real model**, and with it every figure of accuracy,
  speed and memory. The first four layers went through every step. The
  calibration pass of `sensenova`, the same shapes, peaked at 50.7 GiB, more
  than this port was allowed.
- **A card run of the real model.** Two small random ones (both prompt
  versions) ran on every backend on 2026-12-26: 26 of 26 products exact each,
  answers mean 0.0052 to 0.0077 from the simulation.
- **`Family::answer_holds`** is `sensenova`'s, not measured here.
- **The relatives' weights.** Their prompts and configurations load; none of
  their weights was run. LemonDecider needs its own loader in `dq.py`.
- **torch and torchvision** were 2.11.0 and 0.26.0, not the pinned 2.14.0 and
  0.29.0. transformers was the pinned 5.17.0.
- `locate`, and version 4's isolated mode. A list in the state
  that looks like picture parts is JSON text, as in the release; only
  `images` holds pictures there.

## Builds: pplx-decider-flash-v1.3

Written by `scripts/builds_matrix.py` from `docs/results/pplx-v1.3.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:pplx-v1.3 -->
No build yet: its real model is not calibrated yet.
<!-- /builds:pplx-v1.3 -->
