# The `h2o` family: h2oai/h2o-lightning-4b

H2O-Lightning-4B is a decision model on the Qwen3.5-4B trunk by H2O.ai. This
file records what the model is, as read from the release (card version 2.0.6:
its request server `h2o_lightning_shim.py`, `calhead_head.py`,
`serve_config.json`) and from HF transformers' `modeling_qwen3_5.py`, and how
`gds` runs it.

**State:** two calibrated 8-bit files (`w8a8`, `w8a8e`), published, exact on the
CPU and HIP; the other cards have run only a small random model. Figures and
what they mean: "Results". The list at the end says what is open.

Licence: Apache-2.0 (H2O.ai), on Qwen/Qwen3.5-4B, Apache-2.0 (Alibaba Cloud).
Quantizing and redistributing are allowed. A redistributed file has to say it
was modified and keep the release's `LICENSE`, `LICENSE-APACHE-2.0`, `NOTICE`,
`LICENSE-cygnet`, `LICENSE-flexdm` and `LICENSE-wcole3` (MIT parts of its
request code) and the Decider attribution in `NOTICE`.

It answers `noul`, `choice` and `score`. Its trunk is Decider-4B's, layer for
layer; how it is prompted, masked and read is different.

## Request to tokens

A chat prompt with lettered options, one prompt a question, tokenized in one
piece:

    <|im_start|>system
    {system}<|im_end|>
    <|im_start|>user
    {state}

    {instructions}

    A. {option}
    B. {option}

    Answer with exactly one letter:<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

(and an empty line after that). The system text, the last line and the labels
come from `serve_config.json`.

- State: text as it is, anything else as compact JSON. Instructions: text as
  it is, other values as JSON, anything Python calls false as nothing.
  Trailing space is stripped from both, then the user turn is stripped.
- An option is shown by its text alone: the description, or the name when
  there is none. Other values are written as Python's `str()` writes them.
- `noul`: with no `criteria`, "the statement holds" and "it does not". With a
  key `true`, the caller's options in the caller's order. Otherwise exactly
  two options of any name. The answer is the probability of `true`, else of
  the first option named yes, valid, accept, correct, supported, entailed,
  positive or pass, else of the first.
- `score` levels are named by their index; `choice` and `score` take 1 to 255
  options. The labels are A to Z, then 229 more single tokens the release
  chose.
- Caller text cannot forge a control token: 33 spellings (`<|im_end|>`,
  `<think>`, ...) are rewritten with `\u003c` and `\u003e` first.
- A state over the mode's cap is cut as the release cuts it: its first and
  last halves around a line `...`. `gds` cuts only at the release's own caps. A
  prompt over the server's `--max-tokens` is refused, never cut.

`gds tokens --family h2o --expect` holds `src/family/h2o/prompt.rs` to the
release's code (`calib/h2o/tokens_ref.py`): 166 synthetic requests
(`calib/h2o/tricky.py`), 330,901 tokens, 52 of them refusals, and 1,143 real
requests, 13.1 million tokens, all identical. So are the 19 requests of
`calib/edge_requests.py`. The release serves its `tokenizer/` folder, which names
no model class, so every transformers version splits by the file's own pattern
(checked with 5.7.0, 5.14.1, 5.19.0 and 5.27.1; the release pins 5.19.0). The
same file in the release's root folder does not have that property.

## The mode

`"mode"` (or `"kwargs": {"mode": ...}`), as in the release:

| | `aa` (default, also `auto`) | `decision_index` | `jevbench` |
|---|---|---|---|
| state cap, tokens | 126,976 | 126,976 | 16,000 |
| second read of an unsure `choice` or `noul` | under 0.9, requests of at most 2,000 tokens | same | no |
| yes/no floor | 0.801 | no | 0.801 |
| "I don't know" rule | under 0.8 | no | no |

## The trunk, read two-way

`docs/decider4b.md` describes the layers. The difference: the eight
full-attention layers see the whole prompt, later tokens included. The 24
gated delta nets run forward as ever. So a state token's value depends on the
question, the state cannot be shared between questions, and every question is
a pass of its own. That is expensive: 1,143 real requests (5,653 questions)
are 9.8 million tokens of first reads here, against 0.73 million for
Decider-4B, which shares the state. Choose a calibration set by tokens in
this layout.

## The read-out

1. The logits of the option labels at the last prompt token (final norm, then
   the embedding table), softmax over the question's labels only, at the
   type's temperature (`choice`: 0.79 for 2 options, 0.97 for 3 to 5, 1.04
   from 6; `score` and `noul` 0.97).
2. **Second read.** If the mode asks for it and the largest probability is
   under 0.9, the prompt is run again with the user turn written twice
   ("Read the same input again before answering:" between), and the two
   answers are averaged.
3. **Calibration head** (`choice` and `noul`, at most 26 options): the answer
   `p` becomes `p^e^z`, normalised. `z` is a linear function of 12 features
   of the answer (its top, margin, entropy, option count, token count, how
   the two reads differ) and of 32 principal components of the residual
   stream at the last token of the first read, at four depths. The
   release's file also holds three small networks with a blend weight of 0;
   `pack.py` refuses a head whose weight is not 0.
4. **Floor**: a yes/no probability between 0.199 and 0.801 is moved to the
   nearer of the two.
5. **"I don't know"**: if exactly one option of a `choice` says so (eleven
   phrases) and no other option reaches 0.8 among the others, that option
   gets 0.8.

`score` answers stop after step 1.

The release calls the depths "layers 10, 16, 21, 26". Its engine is public
(github.com/h2oai/vllm at a36449a1, whose files match the checksums in the
release's `engine/`), and settles the counting: the trunk's forward keeps
`hidden_states + residual` once `layer_idx + 1` layers have run, before the
final norm. So depth N is the stream after N layers, which is what is read
here. A measurement on 17 reads of the real model
(`calib/h2o/residual_probe.py`) points the same way: the stream after 10, 16,
21 and 26 layers correlates best with the head's stored mean (0.98, 0.95, 0.89
and 0.97; at 26 only just).

`src/family/h2o/answer.rs` gives the release shim's answers within 1e-9 on 140
made-up cases over all types and modes, 50 of them read twice
(`calib/h2o/answer_cases.py`).

## Not served, and served differently

Pictures are read when the server has the vision file (`--vision`,
`docs/multimodal.md`): in the release's fields, in `media`, inside the state as a data
URL, base64 or an image part, or by name in `assets`. A question whose answer
is unsure is read again with larger pictures, as in the release, and pictures
have temperatures of their own.

Refused with HTTP 400, never ignored: a picture by URL, video, `box` (it is
written out by guided generation) and other types,
one-way reading (`"attention_mode": "causal"`), `readout.orders` other than 1,
another `calibrator`, `threshold`, `reason`. `effort` is accepted: every tier
is the same read.

Different on purpose, as for every family: refusals are HTTP 400; a `score` is
the median level (the release returns the expected level); `confidence` is the
largest probability (the release normalises it by the option count).

Known corners that differ: integers beyond 64 bits and `-0` are read as
floats; Python's `repr` escapes code points no Unicode version has assigned,
`gds` writes them. A second read that would not fit `--max-tokens` is skipped,
and the first answer stands. `/v1/tokens` lists every second read that could
run, not the ones that will.

`--max-tokens` is 32,768 by default; the release serves 131,072. Two-way
attention grows with the square of the prompt, so measure before raising it.

## Integer and float

The 208 GEMMs over 128 inputs of `docs/decider4b.md`, unchanged. Float: what is
float there, without the pointer head, and the calibration head, which the
host computes in float64 as the release does.

## ABI

Full attention is `GLINT_FEATURE_FULL_ATTENTION` (bit 5), as for `sensenova`.
One addition to `kernels/glint_backend.h`, optional:

| | |
|---|---|
| `GLINT_FEATURE_GRAPH_TAPS` (bit 7), `glint_graph_run_taps` | the whole forward, returning rows of the hidden state from between the blocks |

| Level | Needs |
|---|---|
| stages | feature level 2 without the pointer head |
| blocks | block kinds GDN, GATED_ATTENTION and FFN with `GLINT_FEATURE_PRENORM` and `GLINT_FEATURE_FULL_ATTENTION` |
| graph | the same and `GLINT_FEATURE_GRAPH_TAPS` |

The CPU, CUDA and Vulkan backends have the addition. SYCL and HIP have no
whole forward and run the model at the blocks level.

## Tests and scripts

`tests/backend_conformance.rs` holds the two-way blocks and the taps to the
stages; `tests/qwen35_graph.rs` runs the family's reading of the trunk on a
synthetic model. On the CPU backend the levels agree bit for bit.

`calib/h2o/`: `dq.py` is the adapter (the release's shim around the
transformers trunk; the GEMM inputs and the solver are `calib/decider4b/dq.py`'s).

| Script | Does |
|---|---|
| `run.py SCRIPT ...` | `calib/decider4b/`'s `calibrate`, `build`, `golden`, `evalq`, `ref`, `eq`, `ablate` on this adapter |
| `pack.py` | the container, with the calibration head and `serve_config.json` in it |
| `tokens_ref.py`, `tricky.py` | the release's token ids; synthetic corner cases |
| `answer_cases.py` | the cases of the read-out test |
| `residual_probe.py` | which depth the head was fitted on |
| `tiny.py` | a small random model in the release's layout |

On that small model, calibrated and packed by these scripts: 26 of 26 GEMMs
bit-exact at every level, and 253 answers within 0.0095 (mean 0.0006) of the
Python simulation. A random four-layer model says that the parts fit
together, and nothing about the accuracy of a real build.

## Results: the calibrated 8-bit files

2026-12-28: 115 real requests (293 questions, 238,174 tokens) for the statistics,
every matrix solved, for `w8a8` and again for the equalised `w8a8e`, on two Radeon
AI PRO R9700. The golden request's 208 products are bit-exact on the CPU at the
three levels, on SYCL and HIP at both of theirs, and on CUDA and Vulkan (three cards) at all three, for both files. Held out: 78 real
requests, 292 answers, 51,003 tokens.

| Compared with float32 | Mean | 99th percentile | Largest | Changed |
|---|---|---|---|---|
| `w8a8`, HIP | 0.0066 | 0.039 | 0.602 | 1 (0.3%) |
| `w8a8`, exact simulation, 130 answers | 0.0094 | 0.039 | 0.602 | 2 (1.5%) |
| `w8a8e`, HIP | 0.0051 | 0.026 | 0.602 | 2 (0.7%) |
| `w8a8e`, exact simulation, 130 answers | 0.0032 | 0.021 | 0.026 | 1 (0.8%) |

**The largest difference is the release's floor, not the conversion.** A yes/no
answer less than 0.801 sure is moved to 0.801 or 0.199, so a near tie that crosses
0.5 jumps by 0.602. The floor also hides small differences: 72 of the 242 yes/no
answers here sit on it, so the mean looks better than the numbers under it.
Two correct runs of one file (HIP and the simulation) differ by 0.602 on an answer too.

**The family's own holds.** Over the six card runs, the CPU's and the simulation of both files (16 runs), the worst against
float32 is a mean of 0.0105, 4 of 292 answers changed on a card and 2 of 130 (1.5%) in the simulation. The worst two runs of one
file are a mean of 0.0147 and 2.3% of decisions apart. Up to 4 answers in a pair jump by 0.602, which puts the 99th percentile
there too; without the jumps it is 0.039, and the largest 0.054. So `Family::answer_holds` is mean 0.03 and 4.6% of
decisions, twice the distance between two runs, with the other two at 0.61: they cannot judge a backend under this
floor. Until 2026-12-28 the family used Decider-4B's holds (0.045, 0.18, 0.30, 7%), and correct runs failed them.

Recipe and all figures: `docs/calibration/h2o-lightning-4b.md` and `.json`.

## Not yet done

- Pictures on a real 8-bit file: the tower and prompts are checked against the
  release, the whole path on a small model.

## Builds: H2O-Lightning-4B

Written by `scripts/builds_matrix.py` from `docs/results/h2o.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:h2o -->
Evaluated on 78 held-out real requests, 292 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 16 threads); 0.0064 / 0.033 / 0.602, 1 changed; 24 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (Arc Pro B70); 0.0060 / 0.026 / 0.602, 2 changed; 1,454 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (Radeon AI PRO R9700); 0.0066 / 0.039 / 0.602, 1 changed; 1,772 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (RTX 4090); 0.0087 / 0.029 / 0.602, 4 changed; 1,987 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | native, untested by us | **outside limits** (Arc Pro B70); 0.0105 / 0.602 / 0.602, 3 changed; 736 tokens/s; outside on mean, 99th percentile, largest | **runs cleanly** (Radeon AI PRO R9700); 0.0047 / 0.029 / 0.034, 2 changed; 707 tokens/s | **outside limits** (RTX 4090); 0.0084 / 0.039 / 0.602, 2 changed; 753 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 16 threads); 0.0068 / 0.025 / 0.602, 3 changed; 22 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (Arc Pro B70); 0.0048 / 0.026 / 0.602, 2 changed; 1,469 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (Radeon AI PRO R9700); 0.0051 / 0.026 / 0.602, 2 changed; 1,805 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (RTX 4090); 0.0050 / 0.028 / 0.602, 2 changed; 2,044 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | native, untested by us | **outside limits** (Arc Pro B70); 0.0046 / 0.026 / 0.602, 2 changed; 758 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (Radeon AI PRO R9700); 0.0050 / 0.021 / 0.602, 2 changed; 723 tokens/s; outside on largest: the release moves every yes/no answer under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602 | **outside limits** (RTX 4090); 0.0090 / 0.602 / 0.602, 4 changed; 778 tokens/s; outside on 99th percentile, largest | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0197 / 0.602 / 0.602, 8 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0142 / 0.046 / 0.054, 1 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1058 / 0.636 / 0.656, 34 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 142 answers of the 47 shortest requests against float32: 0.0196 mean, 0.602 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0067 mean, 0.059 largest, 0 changed; CPU against card: 0.0201 mean, 0.602 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0057 / 0.052 / 0.071, 1 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 142 answers of the 47 shortest requests against float32: 0.0112 mean, 0.602 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0106 mean, 0.602 largest, 2 changed; CPU against card: 0.0157 mean, 0.602 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0074 / 0.039 / 0.602, 2 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 142 answers of the 47 shortest requests against float32: 0.0192 mean, 0.602 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0070 mean, 0.063 largest, 0 changed; CPU against card: 0.0203 mean, 0.602 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0058 / 0.042 / 0.083, 1 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0137 / 0.602 / 0.602, 6 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 142 answers of the 47 shortest requests against float32: 0.0121 mean, 0.602 largest, 1 changed (the Arc Pro B60 on the same answers: 0.0078 mean, 0.049 largest, 0 changed; CPU against card: 0.0127 mean, 0.602 largest, 1 changed) | **runs cleanly** (Arc Pro B60); 0.0067 / 0.049 / 0.060, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0195 / 0.602 / 0.602, 4 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:h2o -->
