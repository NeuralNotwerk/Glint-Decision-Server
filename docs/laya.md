# The `laya` family: convaiinnovations/laya

Laya is a 0.42B decision model: a ModernBERT-large encoder with a two-layer
transformer head and one linear scorer, released under Apache-2.0 according
to its model card (the repository has no separate licence file); its base,
answerdotai/ModernBERT-large, is Apache-2.0 as well. Quantizing and
redistributing are allowed with the notices kept.

It answers `noul`, `choice` and `score` questions. It is the first family
here whose trunk is an encoder. State of the work: the prompt, the graph, the
CPU backend and the conversion scripts are done and tested, and the root
checkpoint has a calibrated 8-bit build ("The calibrated 8-bit build"),
published as
[NeuralNotwerk/laya-Glint-d1q](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q)
and run on a card by every backend.

## Request to tokens

One sequence per question, the question first:

    [CLS] "<type> question: <instructions>" [SEP] ([MASK] option)* [SEP] state [SEP]

- An option is cut to 48 tokens, the whole sequence to the model's limit (512
  tokens for the root checkpoint, 1,024 for the siblings) by cutting the
  instructions and the state as the release does, without telling the caller.
  Options that cannot fit are refused.
- The state is text as given, or one-line JSON as Python's `json.dumps`
  writes it.
- `[MASK]` inside caller text is replaced by a space. `[CLS]` and `[SEP]` are
  not: caller text can forge them, as in the release.
- Every token also has a type vector (question / option / state part), added
  after the trunk.

`gds tokens --family laya --expect` holds `src/family/laya/prompt.rs` to the
release's own code (`calib/laya/tokens_ref.py`): 112 of 112 synthetic corner
cases identical, refusals included, with each of the three checkpoints'
tokenizers; 22 of 22 of the shared corner cases (integers beyond 64 bits,
infinities, combining marks); and 1,143 of 1,143 real requests (1,738,757
tokens), with the root checkpoint's tokenizer.

Deliberate differences from the release, because `gds` serves one contract: a
`score` takes 2 to 10 levels and answers the median level (the release
returns the expected value); descriptions are text only; media is refused;
the release's second output, `act_probability`, is not served.

## The trunk and the head

`ModernBertModel`: width 1024, 28 layers, 16 heads of 64, feed-forward width
2,624. Pre-norm residual halves with LayerNorm (weight only):

    h += Wo attention(Wqkv layernorm(h))         the first layer reads h without a norm
    h += Wo (gelu(a) * b),  [a | b] = Wi layernorm(h)

Queries and keys are rotated, not normalised. Every third layer attends to
the whole sequence (theta 160,000); the others to 64 rows each way (theta
10,000). No causality anywhere.

The head is two `torch.nn.TransformerEncoderLayer`s (pre-norm, biases
everywhere, ReLU, no rotation, whole sequence) over the final-normed trunk
plus the type vectors. The score of an option is read at its `[MASK]`:

    logit = w2 . gelu(W1 layernorm(h) + b1) + b2

divided by a temperature the release sets per question type and number of
options. For a `choice` of 11 or more options that temperature is 0.10: it
multiplies the logits, and any error in them, by ten. The logits must
therefore reach the host in float32.

## No shared prefix, and what that costs

Glint's other families put the state first and make every state row
independent of the questions, so the state is computed once per request.
**That cannot be done here.** The question comes first, and every token
attends to every other, so the state's rows are different for every question.
Caching the state across questions or requests would change the answers.

- The work of a request is the sum over its questions of the full sequence:
  `n_questions x (question + state)`. Ten questions over a 400-token state
  cost ten times one question; for d1 or decider4b they cost little more than
  one.
- The sequences are short (at most 512 or 1,024 tokens), which bounds the cost
  of one question and also what the model can read: a longer state is cut.
- What `gds` does share is the pass. Questions are packed into one run as
  separate groups (`state_len = 0`, one group id per question, positions
  restarting), up to 8,192 rows a run. That is a batch, not a saving of
  arithmetic. On the CPU backend it is bit-identical to one run per question;
  `GLINT_LAYA_ROWS=1` forces the latter, and a backend that lists no branches
  gets it by itself.

A caller with many questions over one state is better served by the other
families; one with a single question over a short state is what this model is
for.

## What is integer and what is float

Integer GEMMs in the `d1q` format: the four matrices of every trunk and head
layer.

| GEMM input | Matrices |
|---|---|
| `L{i}.attn_in`, `H{i}.attn_in` | `Wqkv` (3072 x 1024) |
| `L{i}.attn_out`, `H{i}.attn_out` | `Wo` (1024 x 1024) |
| `L{i}.ffn_in` | `Wi` as its two halves (2688 x 1024 each); `H{i}.ffn_in`: `linear1` |
| `L{i}.ffn_mid` | `Wo` (1024 x 2688); `H{i}.ffn_mid`: `linear2` |

The format's rotation works on blocks of 128 columns and 2,624 is not a
multiple. No backend change is needed: `pack.py` widens that one dimension to
2,688 with zero rows in `Wi`, whose outputs are zero, and solves the padded
`Wo` against the padded, rotated input. The cost is 2.4% more multiplications
in those matrices.

Float, on the device: the embedding, every LayerNorm, biases, activations,
the attention products, the type vectors, the scorer.

## ABI

The "encoder section" of `kernels/glint_backend.h` (feature level 4),
appended without changing an existing symbol. Three functions:

| Addition | Why it was not there already |
|---|---|
| `glint_activate` (`GLINT_OP_ACTIVATE`) | bias add, ReLU, GELU and GELU-gated in one element-wise operation. `glint_gelu` has neither the gate nor the bias, `glint_swiglu` the wrong function. Biased projections are a GEMM followed by it. |
| `glint_graph_create_scorer`, `glint_graph_run_scorer` (`GLINT_FEATURE_GRAPH_SCORER`) | the whole forward with this read-out |

and options on existing ones:

| Addition | On |
|---|---|
| `GLINT_MASK_NEAR` (`GLINT_OP_MASK_NEAR`) | `glint_attention`: same group and at most `window` rows apart, both ways |
| both norms NULL (`GLINT_OP_ROPE_NO_NORM`) | `glint_attention_prepare_rope`: rotate only |
| `GLINT_BLOCK_ENCODER_ATTENTION`, `GLINT_BLOCK_ENCODER_FFN` | `glint_block_create` |

LayerNorm, GELU, linear with bias, add, embed and gather are used as they
were. The blocks and the scorer graph are written once, in
`kernels/glint_encoder.h`, as calls of the ABI's own functions, and every
backend includes it.

| Level | Needs |
|---|---|
| stages | `GLINT_OP_ACTIVATE`, `_MASK_NEAR`, `_ROPE_NO_NORM`, `_LAYERNORM`, `_GELU`, `_ADD`, `_LINEAR_BIAS` |
| blocks | the two block kinds, and the stages of the embedding and the scorer |
| graph | the two block kinds, `GLINT_FEATURE_GRAPH_SCORER` |
| questions packed in one run (optional) | `GLINT_FEATURE_BRANCH` |

Tests without a model file: `tests/backend_conformance.rs` (the section
against plain arithmetic) and `tests/laya_graph.rs` (a synthetic container;
stages, blocks and graph bit for bit, packed and one question at a time).

Changed outside the family's own files: the header, `src/backend.rs` (the new
symbols), `src/pyjson.rs` (`dumps`), `src/family/mod.rs` (the registry), the
backends.

## Calibration

`calib/laya/`, on CPU, with HF transformers' ModernBERT and the release's own
request code in float32 as the reference:

| Script | Does |
|---|---|
| `tokens_ref.py`, `tricky.py` | the release's token ids; synthetic corner cases |
| `selftest.py` | one question at a time against the release's padded batch, the integer path switched off and in float, GPTQ against rounding error |
| `calibrate.py` | Hessians and sample rows per GEMM input |
| `build.py` | activation steps and GPTQ codes, `WBITS ABITS` |
| `pack.py` | the `d1q` container, read back and compared |
| `golden.py`, `evalq.py`, `ref.py` | exact sums of one request; answers of the integer simulation; answers of the float model (writes library versions) |
| `tiny.py` | a small random model in the release's layout |

`LQ_BUNDLE` is the release folder, `LQ_WORK` the work folder, `LQ_NAME` the
output's name. Written against transformers 5.7.0 and torch 2.11.0; the
release was saved with transformers 5.0.0.

## The calibrated 8-bit build

Made 2026-12-26 from revision `ed6524f5`: 273 real requests, 1,065 questions,
311,585 tokens in this layout, chosen by the rule in the build's RECIPE.md;
120 matrices solved by GPTQ, none rounded; 586 MB. On 16 threads of a busy
EPYC 7532 the pass took 28 minutes and the solve 8.

| CPU backend | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests against float32 | 545 | 0.0093 | 0.051 | 0.138 | 11 (2.0%) |
| of them `noul` | 411 | 0.0080 | 0.046 | 0.069 | 7 (1.7%) |
| of them `choice` | 134 | 0.0135 | 0.061 | 0.138 | 4 (3.0%) |
| `score`, 40 invented requests | 120 | 0.0115 | 0.044 | 0.047 | 3 (2.5%) |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0094 | 0.199 | 0.199 | 0 |
| the exact simulation against float32, a sample | 132 | 0.0077 | 0.025 | 0.031 | 2 (1.5%) |
| the CPU backend against the simulation, the same sample | 132 | 0.0088 | 0.038 | 0.044 | 2 (1.5%) |

- Golden: 148 of 148 products bit-exact at the stages, blocks and graph levels.
- The backend is as far from the simulation as either is from float32, so
  there is no error left to look for in the backend or the solve: this is the
  model's sensitivity to 8-bit activations. The build is accepted.
- All 11 changed decisions were ones float32 gave with a margin under 0.1
  (103 of the 545 answers have one).
- **11 options or more.** At temperature 0.10 the logits' errors count ten
  times. In 57 of the 60 answers nothing moved by more than 0.05 because the
  model is nearly certain; two of the three it was unsure of (confidence 0.71
  and 0.47) moved by 0.2. No pick changed, but such an answer's
  probability is worth little more than its pick.
- **Cut states.** 326 of the 545 sequences fill the 512 tokens, so most held-out
  states were cut, by the release and by `gds` alike. The figures compare the
  same cut text; they say nothing about what the cut costs.
- Speed on the CPU backend: 317 tokens a second.
- `answer_holds`: mean 0.018, 99th percentile 0.08, largest 0.28, 4% changed.

### On the cards

2026-12-27, one request at a time, float16 between the integer products. Golden:
148 of 148 products bit-exact on every backend and card at the stages and blocks
levels, and at the graph level on CUDA and Vulkan (SYCL and HIP have none).

| Run, held-out requests (545 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0087 | 0.041 | 0.086 | 14 (2.6%) | 22,914 |
| Arc Pro B70, Vulkan | 0.0087 | 0.044 | 0.072 | 16 (2.9%) | 22,914 |
| Radeon R9700, HIP | 0.0090 | 0.046 | 0.095 | 11 (2.0%) | 37,285 |
| Radeon R9700, Vulkan | 0.0084 | 0.044 | 0.127 | 12 (2.2%) | 26,188 |
| RTX 4090, CUDA | 0.0090 | 0.051 | 0.106 | 16 (2.9%) | 26,827 |
| RTX 4090, Vulkan | 0.0088 | 0.045 | 0.067 | 13 (2.4%) | 24,174 |

| Over the six runs | Mean | Largest | Decisions changed |
|---|---|---|---|
| `score`, 40 invented requests, 120 answers | 0.0107 to 0.0115 | 0.046 to 0.073 | 1 to 7 |
| `choice` of 11 to 23 options, 60 answers | 0.0072 to 0.0111 | 0.137 to 0.274 | 0 to 1 |
| the held-out answers against the CPU backend's | 0.0099 to 0.0105 | 0.069 to 0.114 | 9 to 14 |

- The cards are as close to float32 as the CPU is. float16 does not hurt the
  scores multiplied by ten more than 8-bit activations already do.
- **An unsure answer among 11 or more options is not repeatable**: between two
  correct runs (CUDA and the CPU) one moved by 0.45. Its pick changed in one of
  360 card answers. Use the pick, not its probability.
- `score` changed 1 to 7 of 120 levels (up to 5.8%, over the family's 4% hold on
  two pairs); all ten questions concerned were within 0.03 of the boundary
  between two levels in float32. The hold was not raised for them.

## The small-float builds

2026-12-27, CPU backend. `fp8` and `mxfp4` were solved from the same kept
statistics as `w8a8` (every code from GPTQ, none rounded), with FP8 E4M3
activations. In both, 148 of 148 products are right at every level, within
2.2e-6 of the exact sum. **Neither is accurate enough to serve.**

| Held-out requests (545 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | File |
|---|---|---|---|---|---|
| `w8a8` | 0.0093 | 0.051 | 0.138 | 11 (2.0%) | 586 MB |
| `fp8` | 0.0222 | 0.104 | 0.210 | 25 (4.6%) | 586 MB |
| `mxfp4` | 0.0524 | 0.268 | 0.868 | 55 (10.1%) | 411 MB |

- The loss is the format's, not the kernels'. The PyTorch simulation, on the
  sample of 132 answers, is as far from float32: `w8a8` 0.0077, `fp8` 0.0184,
  `mxfp4` 0.0533.
- `fp8` repeats less well too. Its simulation against itself, with every product
  input moved by a millionth, differs by 0.0195. `gds` against the simulation
  is 0.0181 (`w8a8`: 0.0088), so inside that noise.
- No mix of the two helps. On 114 answers from the calibration side, with one
  kind of input in `mxfp4` and the rest in `fp8`: outputs of attention 0.0299,
  inputs of the feed-forward 0.0358, its middle 0.0391, inputs of attention
  0.0401. All of it in `fp8` is 0.0280, all in `mxfp4` 0.0571, `w8a8` 0.0088.

## Earlier results

All on CPU, with synthetic requests. These show that the pieces fit together;
none of them measures the model's accuracy.

**The real model, a smoke only.** The root checkpoint was taken through the
whole conversion at `w8a8` with six short synthetic requests (1,488 tokens) as
its calibration, against several hundred thousand for a real one. The file must not be used.

| Check | Result |
|---|---|
| container | 586 MB, 148 matrices read back and compared |
| `gds check --golden` | 148 of 148 GEMMs bit-exact, quantizer within its holds |
| `gds` against the integer simulation, 24 answers | mean 0.004 to 0.007, largest 0.021, no decision changed |
| `gds` against the float model, 18 answers it was calibrated on | mean 0.0099, largest 0.074, 1 decision changed |
| the same, 6 answers it was not | mean 0.0053, largest 0.011, none changed |

Both samples are too small to judge, and `gds check` says so.

**The Python path in float** (`selftest.py`, real model, 14 questions): one
question at a time differs from the release's padded batch by at most 3.3e-6
in a logit; the rotated and padded path by 1.1e-5.

**A tiny random model** in the release's layout, 566 answers:

| Build | `gds` against the simulation: mean / 99th pct / largest | Decisions changed | Within d1's holds |
|---|---|---|---|
| `w8a8` | 0.0021 / 0.022 / 0.049 | 8 | yes |
| `w4a8` | 0.0021 / 0.025 / 0.084 | 22 | no (decisions) |
| `w4a4` | 0.0106 / 0.269 / 0.488 | 32 | no |

Integer sums are 28 of 28 bit-exact in the golden checks (all three builds),
and the stage, block and graph levels, packed or not, give the same bytes.
The two failures were followed up with a control at each width: the
simulation against itself, the embedding and every norm disturbed by 1e-7 of
their value, on the same 566 answers:

| Build | Mean / 99th pct / largest | Decisions changed |
|---|---|---|
| `w8a8` | 0.0018 / 0.024 / 0.072 | 2 |
| `w4a8` | 0.0019 / 0.020 / 0.085 | 14 |
| `w4a4` | 0.0077 / 0.189 / 0.523 | 37 |

So the control fails the holds at the same two widths. On the golden request
the 4-bit build's codes are equal to the simulation's at every GEMM input of
every layer (`GLINT_CHECK_VERBOSE=1`), so nothing between the layers is wrong
either. A random model answers close to 0.5 everywhere, so decisions flip on
nothing. This says that the
comparison cannot judge a random model, not that 4-bit builds are fine: that
is for the real model to show.

**On the cards** (2026-12-26: Arc Pro B70 with SYCL, R9700 with HIP, RTX 4090
with CUDA, and all three with Vulkan; stages and blocks everywhere, the whole
forward with CUDA and Vulkan). `backend_conformance` 21 of 21 and
`laya_graph` 2 of 2. Golden sums 28 of 28 on the small `w8a8` model, 28 of 28
on `w4a4` (Vulkan's came a day later), 148 of 148 on the smoke
build of the real model. `w4a8` came a day later and is exact
on the small model on every one of them, and on Metal. A backend's levels give identical bytes.

The device backends hold activations in float16, so their distance from the
simulation is compared with the simulation disturbed by float16 rounding (3e-4)
at every norm:

| Build | Device runs (six; three at 4 bits), mean | Largest | Control: mean / largest |
|---|---|---|---|
| `w8a8` | 0.0037 to 0.0041 | 0.122 | 0.0037 / 0.082 |
| `w4a4` | 0.0349 to 0.0354 | 0.631 | 0.0394 / 0.736 |

Neither says anything about the accuracy of a calibrated model.

## Other checkpoints

| Repository | Loads as is? | Differs in |
|---|---|---|
| convaiinnovations/laya-typed-decisions | yes: converted, run on every backend (below) | limit 1,024 tokens, 256 for question and options, its own temperatures. The copy bundled in the root repository differs from the root checkpoint in some tensor's type, shape or name; not looked into. |
| convaiinnovations/laya-multilingual | yes: converted, run on every backend (below) | mmBERT-base: width 768, 12 heads, 22 layers, feed-forward 1,152 (no padding needed), vocabulary 256,000, theta 160,000 in every layer, temperatures 1.0, limit 1,024 |
| SupersonicLabs/Julia-1, doofz/THX-01 | not checked | encoder decision models with their own request code |

## The calibrated 8-bit builds

<!-- measured:laya-multilingual -->
### Laya Multilingual in 8 bits

Made 2026-12-27 from revision `d271d562`: 237 real requests, 329,542 tokens in this layout, chosen by the rule in the build's RECIPE.md; 96 matrices solved by GPTQ, none rounded. 0.91 GB. The pass took 13 min and the solve 88 s, on 12 threads.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests | 314 | 0.0124 | 0.069 | 0.112 | 4 (1.3%) |
| `score`, 40 invented requests | 120 | 0.0106 | 0.037 | 0.045 | 1 (0.8%) |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0159 | 0.087 | 0.087 | 0 (0.0%) |
| the exact simulation, a sample of the held-out ones | 131 | 0.0145 | 0.054 | 0.060 | 5 (3.8%) |
| the CPU backend against the simulation, the same sample | 131 | 0.0169 | 0.070 | 0.073 | 4 (3.1%) |

Golden: 118 of 118 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.018, 99th percentile 0.08, largest 0.28, 4% of decisions. Inside them: the 40 invented `score` requests (7 runs). **Outside our limits on held-out real requests in 1 of 7 runs**: SYCL on the Arc B70, 99th percentile 0.083 (limit 0.08). Too few answers to judge against the limits (we ask for 100): the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.214, at most 3 changed). The worst run of all changed 3 of 60 answers (5.0%: `choice` of 11 to 23 options, Vulkan on the R9700). CPU speed: 933 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (314 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0132 | 0.083 | 0.148 | 7 (2.2%) | 47,790 |
| Arc Pro B70, Vulkan | 0.0122 | 0.077 | 0.151 | 4 (1.3%) | 42,276 |
| Radeon R9700, HIP | 0.0117 | 0.065 | 0.095 | 7 (2.2%) | 78,512 |
| Radeon R9700, Vulkan | 0.0124 | 0.064 | 0.100 | 7 (2.2%) | 53,618 |
| RTX 4090, CUDA | 0.0136 | 0.068 | 0.089 | 7 (2.2%) | 70,914 |
| RTX 4090, Vulkan | 0.0128 | 0.073 | 0.088 | 5 (1.6%) | 44,864 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0100 to 0.0115 | 0.032 to 0.056 | 1 to 2 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0172 to 0.0203 | 0.109 to 0.214 | 1 to 3 |
| the held-out answers against the CPU backend's | 314 | 0.0135 to 0.0158 | 0.099 to 0.135 | 5 to 7 |
<!-- /measured:laya-multilingual -->

<!-- measured:laya-typed-decisions -->
### Laya Typed Decisions in 8 bits

Made 2026-12-27 from revision `4d97aac5`: 237 real requests, 329,554 tokens in this layout, chosen by the rule in the build's RECIPE.md; 120 matrices solved by GPTQ, none rounded. 0.59 GB. The pass took 26 min and the solve 5 min, on 12 threads.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests | 317 | 0.0036 | 0.015 | 0.020 | 2 (0.6%) |
| `score`, 40 invented requests | 120 | 0.0065 | 0.026 | 0.031 | 1 (0.8%) |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0196 | 0.253 | 0.253 | 1 (1.7%) |
| the exact simulation, a sample of the held-out ones | 131 | 0.0046 | 0.018 | 0.019 | 2 (1.5%) |
| the CPU backend against the simulation, the same sample | 131 | 0.0050 | 0.018 | 0.032 | 2 (1.5%) |

Golden: 148 of 148 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.018, 99th percentile 0.08, largest 0.28, 4% of decisions. Inside them: held-out real requests (7 runs), the 40 invented `score` requests (7 runs).  Too few answers to judge against the limits (we ask for 100): the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.286, at most 1 changed). The worst run of all changed 1 of 60 answers (1.7%: `choice` of 11 to 23 options, Vulkan on the Arc B70). CPU speed: 369 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (317 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0034 | 0.019 | 0.032 | 2 (0.6%) | 26,482 |
| Arc Pro B70, Vulkan | 0.0034 | 0.019 | 0.050 | 1 (0.3%) | 23,137 |
| Radeon R9700, HIP | 0.0036 | 0.017 | 0.046 | 2 (0.6%) | 45,791 |
| Radeon R9700, Vulkan | 0.0034 | 0.014 | 0.041 | 1 (0.3%) | 29,702 |
| RTX 4090, CUDA | 0.0036 | 0.019 | 0.025 | 2 (0.6%) | 42,269 |
| RTX 4090, Vulkan | 0.0036 | 0.019 | 0.026 | 2 (0.6%) | 25,264 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0056 to 0.0063 | 0.024 to 0.029 | 0 to 2 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0141 to 0.0209 | 0.169 to 0.286 | 0 to 1 |
| the held-out answers against the CPU backend's | 317 | 0.0038 to 0.0043 | 0.025 to 0.053 | 3 to 4 |
<!-- /measured:laya-typed-decisions -->

## Not yet done

- No equalised build, and none in 4-bit integers. The small-float builds have not run on a card (the products alone have: `docs/builds-matrix.md`).
- SYCL and HIP have no whole-forward level.
- `answer_holds` was set from the CPU and six card runs of one set of 545 answers of laya itself. laya-multilingual sits near it: SYCL's 99th percentile is over (0.083 against 0.08).
- A `choice` of 11 or more options is answered at a low temperature in both siblings, which multiplies small errors: largest differences of 0.21 and 0.29, few picks changed.
- Real requests with `score` questions or more than ten options: our traffic
  has none.

## Builds: laya

Written by `scripts/builds_matrix.py` from `docs/results/laya.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:laya -->
Evaluated on 175 held-out real requests, 545 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0093 / 0.051 / 0.138, 11 changed; 317 tokens/s | **runs cleanly** (Arc Pro B70); 0.0087 / 0.041 / 0.086, 14 changed; 22,914 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0090 / 0.046 / 0.095, 11 changed; 37,285 tokens/s | **runs cleanly** (RTX 4090); 0.0090 / 0.051 / 0.106, 16 changed; 26,827 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0087 / 0.044 / 0.072, 16 changed; 22,914 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0084 / 0.044 / 0.127, 12 changed; 26,188 tokens/s | **runs cleanly** (RTX 4090); 0.0088 / 0.045 / 0.067, 13 changed; 24,174 tokens/s | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 492 tokens/s (139 tokens, over HTTP); 30 synthetic answers identical to the CPU backend with fast=off, mean 0.0092 with the NEON attention |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0413 / 0.196 / 0.272, 49 changed | **outside limits** (Arc Pro B70); 0.0412 / 0.190 / 0.240, 43 changed | **outside limits** (R9700); 0.0415 / 0.200 / 0.278, 46 changed | **outside limits** (RTX 4090); 0.0408 / 0.197 / 0.282, 43 changed | widened to int8, untested by us | **outside limits** (Arc Pro B60); 0.0410 / 0.201 / 0.253, 46 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 541 tokens/s (139 tokens, over HTTP) |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0143 / 0.057 / 0.111, 17 changed | **runs cleanly** (R9700); 0.0144 / 0.056 / 0.100, 17 changed | **runs cleanly** (RTX 4090); 0.0142 / 0.070 / 0.147, 20 changed | no instruction: two int8 products, untested by us | **runs cleanly** (Arc Pro B60); 0.0135 / 0.053 / 0.112, 21 changed | **runs cleanly** (R9700); 0.0138 / 0.065 / 0.172, 19 changed | **outside limits** (RTX 4090); 0.0142 / 0.054 / 0.074, 24 changed | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0925 / 0.437 / 0.670, 112 changed | **outside limits** (Arc Pro B70); 0.0916 / 0.417 / 0.509, 98 changed | **outside limits** (R9700); 0.0966 / 0.491 / 0.535, 97 changed | **outside limits** (RTX 4090); 0.0919 / 0.384 / 0.527, 96 changed | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0222 / 0.104 / 0.210, 25 changed; 140 tokens/s | **outside limits** (Arc Pro B70); 0.0228 / 0.117 / 0.349, 28 changed; 18,332 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0222 / 0.110 / 0.144, 31 changed; 36,062 tokens/s | **outside limits** (RTX 4090); 0.0222 / 0.114 / 0.145, 22 changed; 23,402 tokens/s; through float16, the default<br>**outside limits** (RTX 4090); 0.0222 / 0.119 / 0.182, 32 changed; 25,880 tokens/s; option fp8=native: 4 of 148 products over tolerance | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 420 tokens/s (139 tokens, over HTTP) |
| **mxfp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0233 / 0.158 / 0.322, 24 changed | **outside limits** (Arc Pro B70); 0.0220 / 0.111 / 0.184, 31 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0225 / 0.110 / 0.209, 24 changed | **outside limits** (Arc Pro B70); 0.0229 / 0.112 / 0.349, 28 changed | built, not run here | **outside limits** (RTX 4090); 0.0219 / 0.111 / 0.148, 24 changed | native; ours goes to native FP8, untested by us | **outside limits** (Arc Pro B60); 0.0215 / 0.100 / 0.149, 22 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0432 / 0.218 / 0.904, 55 changed | **outside limits** (Arc Pro B60); 0.0413 / 0.209 / 0.755, 47 changed | **outside limits** (R9700); 0.0395 / 0.188 / 0.634, 46 changed | **outside limits** (RTX 4090); 0.0399 / 0.212 / 0.802, 41 changed | native; ours goes to native FP8, untested by us | **outside limits** (Arc Pro B60); 0.0406 / 0.211 / 0.798, 47 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4-all** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0524 / 0.268 / 0.868, 55 changed; 124 tokens/s | **outside limits** (Arc Pro B70); 0.0529 / 0.265 / 0.883, 54 changed; 18,802 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0536 / 0.251 / 0.843, 50 changed; 35,480 tokens/s | **outside limits** (RTX 4090); 0.0541 / 0.265 / 0.891, 55 changed; 22,914 tokens/s; through float16, the default<br>**outside limits** (RTX 4090); 0.0544 / 0.272 / 0.837, 62 changed; 25,285 tokens/s; option fp8=native: 3 of 148 products over tolerance | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | runs, accuracy not judged (RK3588S board, NPU and 4 A76 threads); 415 tokens/s (139 tokens, over HTTP) |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0244 / 0.101 / 0.139, 23 changed | **outside limits** (Arc Pro B70); 0.0239 / 0.100 / 0.157, 24 changed | **outside limits** (R9700); 0.0247 / 0.104 / 0.161, 26 changed | **outside limits** (RTX 4090); 0.0253 / 0.122 / 0.197, 27 changed | native, untested by us | **outside limits** (Arc Pro B60); 0.0251 / 0.129 / 0.217, 28 changed | **outside limits** (R9700); 0.0255 / 0.112 / 0.159, 33 changed | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0499 / 0.273 / 0.349, 58 changed | **outside limits** (Arc Pro B70); 0.0508 / 0.252 / 0.771, 54 changed | **outside limits** (R9700); 0.0488 / 0.229 / 0.400, 50 changed | **outside limits** (RTX 4090); 0.0472 / 0.224 / 0.251, 48 changed | native, untested by us | **outside limits** (Arc Pro B60); 0.0474 / 0.212 / 0.310, 62 changed | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4-all, weights and activations (native on NVIDIA Blackwell only)** | **outside limits** (EPYC 7532, 8 threads of a busy host); 0.0655 / 0.301 / 0.468, 74 changed; 95 tokens/s | **outside limits** (Arc Pro B70); 0.0601 / 0.286 / 0.397, 69 changed | **outside limits** (Radeon AI PRO R9700); 0.0679 / 0.294 / 0.423, 71 changed; 33,330 tokens/s | **outside limits** (RTX 4090); 0.0616 / 0.258 / 0.506, 76 changed; 20,182 tokens/s | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
<!-- /builds:laya -->

## Builds: laya-multilingual

Written by `scripts/builds_matrix.py` from `docs/results/laya-multilingual.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:laya-multilingual -->
Evaluated on 102 held-out real requests, 314 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 12 threads); 0.0124 / 0.069 / 0.112, 4 changed; 933 tokens/s | **outside limits** (Arc Pro B70); 0.0132 / 0.083 / 0.148, 7 changed; 47,790 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0117 / 0.065 / 0.095, 7 changed; 78,512 tokens/s | **runs cleanly** (RTX 4090); 0.0136 / 0.068 / 0.089, 7 changed; 70,914 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0122 / 0.077 / 0.151, 4 changed; 42,276 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0124 / 0.064 / 0.100, 7 changed; 53,618 tokens/s | **runs cleanly** (RTX 4090); 0.0128 / 0.073 / 0.088, 5 changed; 44,864 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 118 of 118 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0601 / 0.321 / 0.395, 28 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 118 of 118 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B60); 0.0161 / 0.099 / 0.148, 7 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 118 of 118 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1114 / 0.605 / 0.735, 40 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0322 mean, 0.255 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0315 mean, 0.270 largest, 4 changed; CPU against card: 0.0330 mean, 0.313 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0297 / 0.184 / 0.270, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0288 mean, 0.219 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0292 mean, 0.282 largest, 4 changed; CPU against card: 0.0294 mean, 0.123 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0296 / 0.135 / 0.282, 15 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0329 mean, 0.253 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0316 mean, 0.297 largest, 5 changed; CPU against card: 0.0335 mean, 0.333 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0299 / 0.172 / 0.297, 12 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0643 / 0.362 / 0.496, 31 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 136 answers of the 35 shortest requests against float32: 0.0331 mean, 0.269 largest, 5 changed (the Arc Pro B70 on the same answers: 0.0355 mean, 0.228 largest, 4 changed; CPU against card: 0.0309 mean, 0.214 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0342 / 0.183 / 0.270, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0768 / 0.356 / 0.575, 36 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:laya-multilingual -->

## Builds: laya-typed-decisions

Written by `scripts/builds_matrix.py` from `docs/results/laya-typed-decisions.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:laya-typed-decisions -->
Evaluated on 103 held-out real requests, 317 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 12 threads); 0.0036 / 0.015 / 0.020, 2 changed; 369 tokens/s | **runs cleanly** (Arc Pro B70); 0.0034 / 0.019 / 0.032, 2 changed; 26,482 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0036 / 0.017 / 0.046, 2 changed; 45,791 tokens/s | **runs cleanly** (RTX 4090); 0.0036 / 0.019 / 0.025, 2 changed; 42,269 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0034 / 0.019 / 0.050, 1 changed; 23,137 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0034 / 0.014 / 0.041, 1 changed; 29,702 tokens/s | **runs cleanly** (RTX 4090); 0.0036 / 0.019 / 0.026, 2 changed; 25,264 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0187 / 0.089 / 0.208, 10 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0195 / 0.084 / 0.293, 11 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 148 of 148 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0448 / 0.260 / 0.388, 31 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0114 mean, 0.042 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0127 mean, 0.078 largest, 8 changed; CPU against card: 0.0136 mean, 0.084 largest, 10 changed) | **runs cleanly** (Arc Pro B70); 0.0101 / 0.047 / 0.078, 8 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0123 mean, 0.044 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0115 mean, 0.057 largest, 4 changed; CPU against card: 0.0128 mean, 0.055 largest, 3 changed) | **runs cleanly** (Arc Pro B70); 0.0091 / 0.044 / 0.057, 5 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0119 mean, 0.059 largest, 5 changed (the Arc Pro B70 on the same answers: 0.0134 mean, 0.074 largest, 9 changed; CPU against card: 0.0136 mean, 0.079 largest, 10 changed) | **runs cleanly** (Arc Pro B70); 0.0105 / 0.053 / 0.074, 9 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0196 / 0.070 / 0.136, 17 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 139 answers of the 36 shortest requests against float32: 0.0154 mean, 0.059 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0167 mean, 0.097 largest, 4 changed; CPU against card: 0.0174 mean, 0.108 largest, 4 changed) | **runs cleanly** (Arc Pro B70); 0.0133 / 0.058 / 0.097, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0226 / 0.098 / 0.125, 16 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:laya-typed-decisions -->
