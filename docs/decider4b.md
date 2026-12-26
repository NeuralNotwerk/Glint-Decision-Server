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
against plain arithmetic) and `tests/decider4b_graph.rs` (the family's graph
on a synthetic four-layer container, every level against the stages level).

## Calibration

`calib/decider4b/`, all on CPU, with the release's own request code and its
backbone under HF transformers in float32 as the reference:

| Script | Does |
|---|---|
| `tokens_ref.py` | the release's token ids for a request file |
| `selftest.py` | the state-once evaluation against the release's row per question |
| `calibrate.py` | one pass of the calibration requests: per GEMM input, the Hessian of the rotated activations and sample rows |
| `build.py` | per GEMM input the activation step (`alpha`), per matrix GPTQ against the Hessian plus the input's quantization noise |
| `pack.py` | the `d1q` container, read back and compared with the solved codes |
| `golden.py` | one request through the integer build: inputs, codes, exact int32 sums |
| `evalq.py`, `ref.py` | answers of the integer build (exact simulation) and of the float32 model |
| `tiny.py` | a small random model in the release's layout, to run all of the above and `gds` in a minute |
