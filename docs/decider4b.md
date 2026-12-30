# The `decider4b` family: roudone/Decider-4B

Decider-4B is a decision model on the Qwen3.5-4B text trunk, released under
Apache-2.0 (its `LICENSE` and `NOTICE.md`: derived from
TokenRhythm/NeoHorse-Jev-4B, Apache-2.0, on Qwen/Qwen3.5-4B, Apache-2.0; the
request code is vendored from jaredpalmer/kev). Quantizing and redistributing
are allowed with the notices kept.

It answers the same `/v1/systemone` questions as d1 (`noul`, `choice`,
`score`) and is built differently in every part: prompt, trunk and read-out.
This file records what the model is, as read from the release and from HF
transformers' `modeling_qwen3_5.py`, and how `gds` runs it.

## Request to tokens

There is no chat template. Five rarely used Qwen special tokens are the
delimiters:

    <|fim_prefix|> state
    <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>      per question

- State, instructions and option descriptions may be any JSON. They are
  flattened to text by the release's `render`: `key: value` lines, `- ` list
  items, two spaces of indentation per level, Python's `str()` of numbers and
  booleans (`True`, `1.0`, `1e+16`), nothing for `null`.
- Options: a `noul` is the two options `no` and `yes` (with `: description`
  when `criteria` gives one), and its answer is the probability of `yes`; a
  `choice` lists `name` or `name: description`; a `score` lists its levels.
- Caller text cannot forge a delimiter: `<|name|>` is rewritten to
  `<¦name¦>` before tokenizing.
- Limits, from the release's server: the state at most 8,192 tokens with its
  delimiter, the state plus one question at most 12,288, the sum over
  questions of state plus question at most 32,768, 1 to 16 questions, at most
  255 options. Unknown request or question fields are refused.

A number too large for a 64-bit float (`1e400`) is refused, as the release's
`json.dumps(allow_nan=False)` does; kev's rules write it as `inf`, as kev does.

`gds tokens --family decider4b --expect` holds `src/family/decider4b/prompt.rs`
to the release's own code (`calib/decider4b/tokens_ref.py`), refusals
included.

Differences from the release's server that are deliberate, because `gds`
serves one contract for every family: a refusal is HTTP 400 with an `error`
object (the release answers 422); `usage.input_tokens` counts the tokens `gds`
processes (the state once); `"model"` is not checked; a `score` answer is the
median level, as for d1 (the release returns the expected level); answers are
not rounded to two decimals; `"media": null` is accepted.

## The trunk

`Qwen3_5TextModel`: width 2560, 32 layers, vocabulary 248,320, feed-forward
width 9216. Every layer is two pre-norm residual halves:

    h += mixer(rmsnorm(h))
    h += down(silu(gate(n)) * up(n)),   n = rmsnorm(h)

`rmsnorm(x) = x / sqrt(mean(x^2) + 1e-6) * (1 + w)`: the stored weight is an
offset from one. The final norm is applied after the last layer.

Three layers of every four mix tokens with a **gated delta net**, the fourth
with **causal attention**.

Gated delta net (`linear_attention`), on the normed row `n`:

1. `[q | k | v] = W_qkv n` (16 x 128, 16 x 128, 32 x 128 values),
   `z = W_z n` (32 x 128), `a = W_a n`, `b = W_b n` (32 each).
2. A causal depthwise convolution of 4 taps over the 8192 `q|k|v` channels,
   then SiLU.
3. Each query and key head is scaled to unit length (`x / sqrt(sum x^2 +
   1e-6)`); queries are further divided by `sqrt(128)`. Key head `j` serves
   value heads `2j` and `2j + 1`.
4. Per value head, a 128 x 128 state `S`, zero before the first token:

       S <- S * exp(-exp(A_log) * softplus(a + dt_bias))
       u  = (v - S^T k) * sigmoid(b)
       S <- S + k u^T
       o  = S^T q

5. `o` is RMS-normed over its 128 values (plain weight), times `silu(z)`,
   and goes through `W_out` (2560 x 4096).

HF transformers evaluates step 4 in chunks of 64 tokens; the result is the
same recurrence.

Attention (`full_attention`): 16 heads of 256, 4 key/value heads. The query
projection has 8192 outputs: per head, 256 query values then 256 gate values.
Queries and keys are RMS-normed per head (weight `1 + w`). Rotary position
embedding turns only the first 64 values of each head, in pairs `(i, i + 32)`,
with base 10^7; the configuration's three-axis "MRoPE" gives every axis the
same position for text, so it is plain one-dimensional RoPE. The attention
output is multiplied element by element by `sigmoid(gate)` before the output
projection.

## The read-out

A pointer head, not vocabulary logits. With `h` the final-normed hidden state:

    logit[j] = (W_k h[option j's closing token] + b_k) . (W_q h[decide token] + b_q) / sqrt(256)

and the probabilities are a softmax over a question's options (temperature
1.0 in the release).

## One pass per request

The release runs one causal row per question, state + question, so the state
is processed once per question. Because every layer is causal, the state's
hidden values do not depend on the question. `gds` therefore runs one
**branched sequence**: the state once, then every question continuing from
the state's end (positions, attention mask, convolution history and
recurrence state all restart there). `kernels/glint_backend.h` defines this
under "Branched sequences". A backend that does not take branches is given
one row per question; `GLINT_DECIDER4B_ROWS=1` forces that. On the CPU
backend the two give bit-identical answers.

## What is integer and what is float

Integer GEMMs (the `d1q` format: Hadamard-rotated 8-bit activations, signed
weight codes solved by GPTQ, one scale per weight row), 208 matrices over 128
GEMM inputs:

| GEMM input | Matrices |
|---|---|
| `L{i}.gdn_in` | `in_proj_qkv` (8192 x 2560), `in_proj_z` (4096 x 2560) |
| `L{i}.gdn_out` | `out_proj` (2560 x 4096) |
| `L{i}.attn_in` | `q_proj` (the 4096 query rows), `q_gate` (the 4096 gate rows), `k_proj`, `v_proj` (1024 x 2560 each) |
| `L{i}.attn_out` | `o_proj` (2560 x 4096) |
| `L{i}.ffn_in` | `gate_proj`, `up_proj` (9216 x 2560 each) |
| `L{i}.ffn_mid` | `down_proj` (2560 x 9216) |

In the container the release's interleaved `q_proj` is two linears with its
rows regrouped: `q_proj` (queries) and `q_gate` (gates).

Float, on the device: the token embedding; every RMSNorm (weights stored as
`1 + w`); the gated delta net's two gate projections `in_proj_a` and
`in_proj_b` (32 x 2560 each, stored stacked as `in_proj_ab`; 0.15% of a
layer's multiply work, and `a` sits inside two exponentials), its
convolution, recurrence and output norm; the attention products; the pointer
head (two 256 x 2560 linears with bias, on at most 256 rows a request).

## ABI

Everything this family needs beyond d1 is "feature level 2" of
`kernels/glint_backend.h`, appended without changing an existing symbol:
`glint_get_features`, the stages `glint_add`, `glint_linear_bias`,
`glint_attention_prepare_rope`, `glint_gate`, `glint_gdn`,
`glint_pointer_head`, the mask `GLINT_MASK_BRANCH`, the blocks
`GLINT_BLOCK_GDN` and `GLINT_BLOCK_GATED_ATTENTION`, pre-norm blocks
(`norm_out == NULL`), and `glint_graph_create_pointer` /
`glint_graph_run_pointer`. `gds` refuses to load the family on a backend
that does not list what the chosen level needs, naming the missing piece.

What a backend must implement to serve it:

| Level | Needs |
|---|---|
| stages | `GLINT_OP_ADD`, `_ATTENTION_ROPE`, `_GATE`, `_GDN`, `_POINTER_HEAD` (and the level 1 stages) |
| blocks | block kinds GDN, GATED_ATTENTION and FFN with `GLINT_FEATURE_PRENORM`; `GLINT_OP_POINTER_HEAD` |
| graph | the same block kinds, `GLINT_FEATURE_PRENORM`, `GLINT_FEATURE_GRAPH_POINTER` |
| one pass per request (optional) | stages: `GLINT_OP_MASK_BRANCH` and `GLINT_OP_GDN_BRANCH`; blocks and graph: `GLINT_FEATURE_BRANCH` |

Tests that need no model file: `tests/backend_conformance.rs` (each operation
against plain arithmetic) and `tests/qwen35_graph.rs` (the family's graph
on a synthetic four-layer container, every level against the stages level).

## Calibration

`calib/decider4b/`, all on CPU, with the release's own request code and its
backbone under HF transformers in float32 as the reference:

| Script | Does |
|---|---|
| `tokens_ref.py` | the release's token ids for a request file |
| `selftest.py` | the state-once evaluation against the release's row per question |
| `calibrate.py` | one pass of the calibration requests: per GEMM input, the Hessian of the rotated activations and sample rows |
| `eq.py` | the channel equalisation of every GEMM input (below), chosen on the calibration rows |
| `build.py` | per GEMM input the activation step (`alpha`), per matrix GPTQ against the Hessian plus the input's quantization noise; with `DQ_EQ` set, of the equalised model |
| `pack.py` | the `d1q` container, read back and compared with the solved codes |
| `golden.py` | one request through the integer build: inputs, codes, exact int32 sums |
| `evalq.py`, `ref.py` | answers of the integer build (exact simulation) and of the float32 model |
| `ablate.py` | a measurement: the integer build with chosen inputs' activations or weights left float |
| `tiny.py` | a small random model in the release's layout, to run all of the above and `gds` in a minute |

### Channel equalisation (the `w8a8e` build)

The quantizer has one step per token row: `alpha * rms(row)`. This trunk's
GEMM inputs are uneven across channels (the residual-stream inputs hold 35 to
63% of their energy in one block of 128 channels), so a row is a mixture of
scales, the best `alpha` is 1.5 to 3 times the Gaussian optimum, and the
small channels get few levels. Measured on the plain `w8a8` build, the
quantizer noise that reaches a matrix's output is 30 to 40 dB below the
output; 128 such quantizers over 32 layers add up to a mean answer drift of
0.021 from the float model, four times d1's.

Scaling channel `j` of a GEMM input by `d[j]` and column `j` of every matrix
that reads it by `1 / d[j]` leaves the float model unchanged. `d` is folded
into tensors the file already has, so the format, the ABI and the backends
are untouched:

| Input | `d` goes into | Freedom |
|---|---|---|
| `gdn_in`, `attn_in`, `ffn_in` | the RMSNorm weight in front (stored as `1 + w`) | one factor per channel |
| `ffn_mid` | the rows of `up_proj` (`silu(gate) * up` is linear in `up`) | one per channel |
| `attn_out` | the rows of `v_proj` | one per key/value-head channel, shared by the four heads it serves |
| `gdn_out` | the gated norm's weight | one per value channel, shared by all 32 heads |

`eq.py` tries `d[j] = (w[j] / e[j])^(p/2)` for `p` in 0 to 1 (`e` the
channel's mean square, `w` the squared norm of the columns that read it),
quantizes the equalised calibration rows and keeps the `p` with the least
error at the matrices' outputs. The calibration statistics of the equalised
input follow exactly from the stored ones (`x' -> H128 diag(d) H128 x'` per
block), so no second calibration pass is needed; every matrix is solved again
by GPTQ. Nothing is rounded. The equalised float model gives the same answers
as the release in float32 (checked on the small model: largest difference
0.0000 over 215 answers).

Output-referred signal to noise of the 8-bit quantizer, mean over the layers,
before and after: residual inputs 36-39 dB to 42-45 dB, `ffn_mid` 34.1 to
39.4, `attn_out` 35.4 to 36.9, `gdn_out` 34.4 to 35.1. The gated delta net's
output projection is what remains: its input is uneven per head, and the only
free factor there is per value channel.

Tried and not adopted: a gated norm weight per value head (`[Hv, Dv]` in
place of `[1, Dv]`), which gives that input one factor per channel. In the
Python simulation only (`EQ_PER_HEAD=1 eq.py`, the 24 `out_proj` matrices
solved again), the noise at those inputs fell as intended, 35.1 to 38.3 dB,
and the answers barely moved: mean 0.0126 against 0.0131, 99th percentile
0.051 against 0.056, 19 decisions changed against 18 (same 204 requests,
against the float model). That is no clear gain, so the ABI was left alone.
A per-matrix signal-to-noise figure says where the quantizer is coarse, not
how much that matters at the read-out.

Where the remaining drift comes from (`ablate.py` on `w8a8e`, Python
simulation, 71 of the evaluation requests, 268 answers, against the float
model):

| Activations left float at | Mean | 99th pct | Largest | Decisions changed |
|---|---|---|---|---|
| nowhere (`w8a8e` as built) | 0.0103 | 0.047 | 0.066 | 8 |
| the gated delta nets' outputs (24 inputs) | 0.0104 | 0.046 | 0.055 | 7 |
| the attention outputs (8) | 0.0103 | 0.046 | 0.071 | 5 |
| the feed-forward middles (32) | 0.0106 | 0.058 | 0.077 | 3 |
| the residual inputs (64) | 0.0093 | 0.041 | 0.057 | 6 |
| everywhere (integer weights only) | 0.0046 | 0.028 | 0.034 | 2 |

The 8-bit weights alone leave the model as close to its float form as d1's
whole 8-bit build is to its own (0.005). The rest is the activation
quantizers, and it does not belong to any one kind of them: taking the noise
away from a quarter or half of the inputs changes nothing measurable, taking
it away from all of them halves the drift. Once any quantizer is in the
pass, a value near a rounding boundary lands on the other side, that is a
whole step, and the layers after it carry the difference on; fewer or finer
quantizers at some inputs do not stop it. So no change that keeps 8-bit
activations (another equalisation, a float input here or there) is expected
to move the figures; what would is activations wider than 8 bits at every
input (two-term codes, twice the integer work and an ABI addition), or
training with the quantizers in the loop. Neither is done.

## The kev releases (jaredpalmer/kev-4b, kev-0.8b)

Decider-4B's request code is taken from [jaredpalmer/kev](https://github.com/jaredpalmer/kev), and kev's own
models on the Qwen3.5 bases are the same model shape: the same trunk, the same five delimiters, the same pointer
head. They are served by this family, not by one of their own. Licence: Apache-2.0 for the adapter, the head and
the code, Apache-2.0 for the base; quantizing and redistributing are allowed with the licence and the attribution
to both kept.

**An adapter is merged before anything else.** A kev release is a rank-16 LoRA on all twelve matrices of a layer
(the two float gate projections included), a head and settings in `head.pt`, on `Qwen/Qwen3.5-4B-Base` at a pinned
revision. `calib/decider4b/kev_release.py` loads the base in float32 and adds `(alpha / r) B A` to each matrix in
memory. The statistics, the solves, the container and the float reference all come from that merged model; `gds`
has no notion of an adapter. The merge is held to the release's own loader (peft's `merge_and_unload` in float32),
tensor by tensor, by `kev_ref.py`. Merged weights are no longer bf16 values, so the packer keeps `in_proj_ab` and
the gated norm in float32 for these files, and refuses to write any tensor to bf16 that bf16 does not hold exactly.

**What the file carries.** `arch.decider` in the manifest: `"request_rules": "kev"`, the temperature (2.406 for
kev-4b, fitted by its author), the head width and the limits. A field that is absent means kev has no such limit.
A file without `request_rules` follows Decider-4B's rules, as before; a name this `gds` does not know is refused.

| | Decider-4B | kev |
|---|---|---|
| A text item in a list | loses its leading whitespace | keeps it |
| Unknown request, question or noul `criteria` fields | refused | ignored |
| `instructions` | required (may be `null`) | may be left out |
| Levels of a `score` | 2 to 255 | 1 to 255 |
| Questions in a request | 1 to 16 | 1 or more |
| Nesting of a state, instructions or criterion | no limit | 32 levels |
| State, state + question, sum over questions | 8,192, 12,288, 32,768 tokens | 65,536, 73,728, none |

kev changed the list rule on 2026-11-24, after these models were trained; `gds` follows the code kev serves them
with today. The deliberate differences listed above for Decider-4B hold here too, and three more: a picture is
refused where kev ignores the field, the bare words `NaN` and `Infinity` are refused as JSON, and kev's opt-in
switches (`KEV_DATE_FACTS`, `KEV_TRUNCATE_STATES`) and its `permute` endpoint are not offered. `gds` takes
32,768 tokens a request unless told otherwise: `--max-tokens 73728` admits kev's longest single-question request.

**The tokenizer depends on the library version.** The base's `tokenizer.json` keeps combining marks inside a word
(`[\p{L}\p{M}]+`); transformers 5.17.0, which kev's lock file pins, builds its own splitter without them
(`\p{L}+`), and 5.27.1 follows the file. Hindi, Thai, Tamil, Bengali and vocalised Arabic come out as different
tokens (a Hindi sentence: 29 against 19). `gds` matches the pinned version. The copy of the tokenizer in kev's
adapter repositories has that splitter, so it is the one to use, never the base's file. Decider-4B's own file has it
as well.

`kev_release.py OUT_DIR` writes the folder `--release` wants (the tokenizer and a `config.json`): kev's `head.pt`
is a pickle, which `gds` does not read.

    export DQ_BUNDLE=<kev-4b snapshot> DQ_BASE=<base snapshot> DQ_RELEASE_CODE=<kev checkout> DQ_WORK=<work folder> DQ_NAME=kev-4b
    python3 calib/decider4b/kev_release.py <gds release folder>
    python3 calib/decider4b/tricky.py tricky.jsonl kev && python3 calib/decider4b/tokens_ref.py tricky.jsonl tricky.ref.jsonl
    gds tokens --family decider4b --max-tokens 1000000 --release <gds release folder> --requests tricky.jsonl --expect tricky.ref.jsonl
    python3 calib/decider4b/kev_ref.py 6 requests.jsonl answers.jsonl          # the release's own loader and scoring
    python3 calib/decider4b/kev_ref.py --weights answers.jsonl.weights.json    # its merge against this one

and then `calibrate.py`, `build.py`, `eq.py`, `pack.py`, `golden.py`, `evalq.py` as for Decider-4B.

Checked so far, on CPU: tokens identical to the release's code on 1,143 real requests (1.37M tokens, none refused;
Decider-4B refuses 95 of them) and 86 synthetic corner cases, 21 of them refused by both; the small random fixture
through calibration, both 8-bit builds and `gds check --golden` (26 of 26 sums bit-exact at every level, all levels
and both ways of running a request identical). On the real kev-4b in float32, the merge is
bit-identical to the release's loader (426 tensors) and the answers agree to 6e-7 (24 short synthetic requests).

**Results.** kev-4b and kev-0.8b each have two calibrated 8-bit files, `w8a8` and the equalised `w8a8e`, published. The golden
request is bit-exact for all four, on the CPU at the three levels and on every card: SYCL (B70), HIP (R9700), CUDA (RTX 4090), Vulkan on the three. Held out:
86 real requests, 261 answers. kev-4b on HIP: `w8a8` mean 0.0117, 5 changed; `w8a8e` mean 0.0102, 4 changed, with the worse
tail (largest 0.127 against 0.115). kev-0.8b on HIP: 0.0086 with 3 and 0.0069 with 1. All are inside Decider-4B's `answer_holds`;
Over all cards and the CPU the worst runs against float32 are
kev-4b 0.0128 / 0.116 / 0.127 with 6 changed (2.3%) and kev-0.8b 0.0098 / 0.040 / 0.051 with 7 (2.7%); the worst two runs of one file are
0.0138 / 0.106 / 0.154 and 4.5% apart, so Decider-4B's holds (0.045 / 0.18 / 0.30 / 7%) suit kev and stay. kev-4b is outside the default limits. Tables: below. Recipes: `docs/calibration/kev-4b.md`, `kev-0.8b.md`.

Not yet done: states longer than Decider-4B's 8,192 tokens on a real model. TokenRhythm/NeoHorse-Jev-4B, Decider-4B's parent, uses Decider-4B's rendering with its own
limits (2,048, 8,192, 32,768 tokens, 16 questions) and a package laid out differently: `dq.py` would need its
loader pointed there; it also takes pictures, which this family does not. kev-0.5b, kev-0.6b and kev-8b have other
trunks (Qwen2.5, Qwen3), and full-weight kev checkpoints are refused by `kev_release.py`.

## Results

Real requests, CPU. Calibration: 485 requests, 326,368 tokens (19 more were
refused by the release's own limits). Evaluation: 204 requests the
calibration did not see, 178,326 tokens, 853
answers. Reference: the release's code and backbone in float32. Per answer
the largest probability difference; a decision is a yes/no answer's side of
0.5 or a choice / score pick.

| Build, run | Mean | 99th pct | Largest | Decisions changed |
|---|---|---|---|---|
| `w8a8`, Python integer simulation | 0.0211 | 0.091 | 0.131 | 28 (3.3%) |
| `w8a8`, `gds` CPU backend | 0.0207 | 0.083 | 0.099 | 19 (2.2%) |
| `w8a8e`, Python integer simulation | 0.0131 | 0.056 | 0.087 | 18 (2.1%) |
| `w8a8e`, `gds` CPU backend | 0.0137 | 0.055 | 0.086 | 25 (2.9%) |
| d1-2B `w8a8`, for scale (its own 639 requests) | 0.0049 | 0.029 | 0.059 | 0.3% |

Of 174 decisions a caller acts on in these requests, with thresholds fitted for
d1's answers and used here only as a yardstick, these change: `w8a8` 7
(simulation) and 6 (CPU backend), `w8a8e` 4 and 7.

Two things to read from it. The 8-bit file of this model sits further from
its float model than d1's does, equalised or not: 128 eight-bit quantizers in
a 32-layer trunk. And decisions change more than the drift alone suggests,
because on these requests the float model itself is undecided often: 78 of
its 735 yes/no answers lie within 0.05 of 0.5, 32 within 0.02. Counts between
19 and 32 are sampling noise of one another.

Two correct runs of one file do not agree answer for answer either. Inside a
pass the integer codes drift away from another run's quickly (on the golden
request: 0.0000% of codes differ at the first GEMM input, 0.45% by layer 1,
17% by layer 3, about half on average), each by one step, and the answers
then differ by about as much as either run differs from the float model
(`w8a8`: mean 0.025 between any two of the CPU backend, the Python simulation
and the GPU backends, in float16 or float32 alike; `w8a8e`: CPU backend
against the Python simulation mean 0.0127, 99th percentile 0.056, largest
0.094, 17 decisions). So:

 - the per-input code comparison of `gds check --golden` (part c) means
   nothing past the first layers for this family; the gates are the exact
   integer sums, the quantizer, and answer statistics over a sample;
 - a float32 residual stream is not required of a backend: float16 and
   float32 backends are the same distance from the float model;
 - `gds check --requests --expect` holds this family to its own figures
   (`Family::answer_holds`).

## Builds: Decider-4B

Written by `scripts/builds_matrix.py` from `docs/results/decider-4b.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:decider-4b -->
Evaluated on 853 answers of held-out real requests. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8**<br>simulation against float32: 0.0211 / 0.091 / 0.131, 28 changed | **correct, slow** (EPYC 7532, 16 threads); 0.0207 / 0.083 / 0.099, 19 changed | built, not run here | runs, accuracy not judged (Radeon AI PRO R9700); 35 / 329 / 1,160 ms at 161 / 2,326 / 7,966 tokens; golden bit-exact; answers compared only with another float run | runs, accuracy not judged (RTX 4090); 25 / 213 / 868 ms at 150 / 2,230 / 7,780 tokens; golden bit-exact; answers compared only with another float run | native, untested by us | runs, accuracy not judged (Arc Pro B50); 1.3 s at 2,230 tokens; golden bit-exact; answers compared only with another float run | runs, accuracy not judged (Radeon AI PRO R9700); 0.76 s at 2,230 tokens; golden bit-exact; answers compared only with another float run | runs, accuracy not judged (RTX 4090); 0.67 s at 2,230 tokens; golden bit-exact; answers compared only with another float run | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)**<br>simulation against float32: 0.0131 / 0.056 / 0.087, 18 changed | **correct, slow** (EPYC 7532, 16 threads); 0.0137 / 0.055 / 0.086, 25 changed | **runs cleanly** (Arc Pro B70); 0.0134 / 0.059 / 0.085, 26 changed | **runs cleanly** (Radeon AI PRO R9700); 0.0131 / 0.056 / 0.081, 16 changed | **runs cleanly** (RTX 4090); 0.0129 / 0.059 / 0.137, 16 changed; 20.0 s for the 204 requests (178,326 tokens) | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0133 / 0.058 / 0.111, 14 changed | **runs cleanly** (Radeon AI PRO R9700); 0.0141 / 0.061 / 0.082, 23 changed | **runs cleanly** (RTX 4090); 0.0133 / 0.061 / 0.105, 18 changed | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0585 / 0.269 / 0.601, 86 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0229 / 0.086 / 0.131, 36 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1362 / 0.551 / 0.705, 152 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0318 mean, 0.222 largest, 9 changed (the Arc Pro B70 on the same answers: 0.0307 mean, 0.140 largest, 9 changed; CPU against card: 0.0373 mean, 0.282 largest, 11 changed) | **outside limits** (Arc Pro B70); 0.0272 / 0.123 / 0.351, 41 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0323 mean, 0.148 largest, 9 changed (the Arc Pro B70 on the same answers: 0.0301 mean, 0.134 largest, 7 changed; CPU against card: 0.0424 mean, 0.178 largest, 9 changed) | **runs cleanly** (Arc Pro B70); 0.0273 / 0.133 / 0.232, 37 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0330 mean, 0.203 largest, 12 changed (the Arc Pro B70 on the same answers: 0.0291 mean, 0.108 largest, 5 changed; CPU against card: 0.0376 mean, 0.203 largest, 9 changed) | **outside limits** (Arc Pro B70); 0.0268 / 0.112 / 0.331, 44 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0412 / 0.186 / 0.268, 59 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 144 answers of the 52 shortest requests against float32: 0.0403 mean, 0.167 largest, 8 changed (the Arc Pro B70 on the same answers: 0.0370 mean, 0.159 largest, 11 changed; CPU against card: 0.0475 mean, 0.182 largest, 9 changed) | **runs cleanly** (Arc Pro B70); 0.0312 / 0.129 / 0.237, 41 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0657 / 0.252 / 0.446, 81 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:decider-4b -->

## Builds: kev

Written by `scripts/builds_matrix.py` from `docs/results/kev.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:kev -->
Evaluated on 86 held-out real requests, 261 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 20 threads); 0.0120 / 0.057 / 0.082, 4 changed; 86 tokens/s; outside on mean, decisions changed | **outside limits** (Arc Pro B70); 0.0128 / 0.067 / 0.085, 6 changed; 5,055 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0117 / 0.073 / 0.115, 5 changed; 7,036 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (RTX 4090); 0.0125 / 0.116 / 0.121, 4 changed; 8,641 tokens/s; outside on mean, 99th percentile, decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0125 / 0.074 / 0.115, 5 changed; 2,739 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0117 / 0.064 / 0.070, 6 changed; 2,784 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (RTX 4090); 0.0116 / 0.048 / 0.064, 6 changed; 3,031 tokens/s; outside on mean, decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 16 threads); 0.0103 / 0.089 / 0.117, 4 changed; 75 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (Arc Pro B70); 0.0091 / 0.040 / 0.063, 5 changed; 5,023 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0102 / 0.085 / 0.127, 4 changed; 7,054 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (RTX 4090); 0.0100 / 0.046 / 0.064, 5 changed; 8,735 tokens/s; outside on decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0094 / 0.048 / 0.078, 4 changed; 2,744 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0092 / 0.076 / 0.121, 3 changed; 2,772 tokens/s; outside on 99th percentile | **runs cleanly** (RTX 4090); 0.0090 / 0.043 / 0.065, 2 changed; 3,003 tokens/s | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0320 / 0.164 / 0.180, 10 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0170 / 0.078 / 0.104, 3 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1220 / 0.425 / 0.548, 42 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0147 mean, 0.072 largest, 1 changed (the Arc Pro B60 on the same answers: 0.0143 mean, 0.166 largest, 2 changed; CPU against card: 0.0210 mean, 0.136 largest, 3 changed) | **outside limits** (Arc Pro B60); 0.0170 / 0.102 / 0.166, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0133 mean, 0.076 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0143 mean, 0.082 largest, 4 changed; CPU against card: 0.0166 mean, 0.075 largest, 2 changed) | **outside limits** (Arc Pro B60); 0.0156 / 0.079 / 0.103, 8 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0145 mean, 0.074 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0142 mean, 0.144 largest, 1 changed; CPU against card: 0.0195 mean, 0.109 largest, 5 changed) | **outside limits** (Arc Pro B60); 0.0174 / 0.105 / 0.144, 4 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0296 / 0.127 / 0.171, 4 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0184 mean, 0.120 largest, 3 changed (the Arc Pro B60 on the same answers: 0.0188 mean, 0.194 largest, 1 changed; CPU against card: 0.0231 mean, 0.125 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0204 / 0.098 / 0.194, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0399 / 0.168 / 0.232, 10 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:kev -->

### kev-0.8b: which builds run where

<!-- builds:kev-0.8b -->
Evaluated on 86 held-out real requests, 261 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0089 / 0.034 / 0.051, 3 changed; 358 tokens/s | **outside limits** (Arc Pro B70); 0.0098 / 0.035 / 0.044, 6 changed; 14,155 tokens/s; outside on decisions changed | **runs cleanly** (Radeon AI PRO R9700); 0.0086 / 0.034 / 0.035, 3 changed; 15,052 tokens/s | **outside limits** (RTX 4090); 0.0090 / 0.037 / 0.051, 5 changed; 23,133 tokens/s; outside on decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0098 / 0.040 / 0.041, 4 changed; 7,281 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0095 / 0.036 / 0.047, 7 changed; 6,245 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0092 / 0.028 / 0.040, 7 changed; 8,053 tokens/s; outside on decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **correct, slow** (EPYC 7532, 16 threads); 0.0074 / 0.031 / 0.046, 1 changed; 306 tokens/s | **outside limits** (Arc Pro B70); 0.0081 / 0.033 / 0.043, 4 changed; 14,168 tokens/s; outside on decisions changed | **runs cleanly** (Radeon AI PRO R9700); 0.0069 / 0.030 / 0.035, 1 changed; 14,979 tokens/s | **runs cleanly** (RTX 4090); 0.0076 / 0.028 / 0.046, 2 changed; 22,684 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0075 / 0.024 / 0.035, 2 changed; 7,255 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0077 / 0.028 / 0.029, 4 changed; 6,237 tokens/s; outside on decisions changed | **runs cleanly** (RTX 4090); 0.0078 / 0.040 / 0.051, 3 changed; 8,016 tokens/s | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0326 / 0.127 / 0.177, 21 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0122 / 0.039 / 0.053, 5 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1133 / 0.336 / 0.376, 62 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0146 mean, 0.052 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0163 mean, 0.094 largest, 5 changed; CPU against card: 0.0170 mean, 0.057 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0160 / 0.058 / 0.094, 11 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0137 mean, 0.045 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0148 mean, 0.080 largest, 1 changed; CPU against card: 0.0183 mean, 0.122 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0164 / 0.066 / 0.080, 6 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0189 mean, 0.128 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0178 mean, 0.099 largest, 6 changed; CPU against card: 0.0176 mean, 0.091 largest, 5 changed) | **outside limits** (Arc Pro B70); 0.0196 / 0.088 / 0.099, 11 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0263 / 0.100 / 0.146, 19 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0171 mean, 0.083 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0173 mean, 0.070 largest, 4 changed; CPU against card: 0.0209 mean, 0.082 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0185 / 0.067 / 0.071, 6 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0397 / 0.157 / 0.191, 15 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:kev-0.8b -->
