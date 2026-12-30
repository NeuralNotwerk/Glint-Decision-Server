# The `nemotron` family: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16

Nemotron-3.5-Decision-8B is a decision model of 8.49 billion parameters on a
Ministral-3 text trunk whose attention looks both ways. This file records what
the model is, as read from the release (revision `cb83b363`) and from HF
transformers 5.23.0 (`modeling_ministral3.py`), how `gds` runs it, and what
has not been done yet.

**State: code, no build.** The code passes on the CPU backend and on every card
with a small random model of the release's layout. No calibrated file of the
real model exists yet.

## Licence

OpenMDW-1.1: use, modification and redistribution without restriction,
provided the agreement and all copyright and origin notices go with the
material. A quantized file may be published with the release's `LICENSE` and
`NOTICE`. The `NOTICE` names two sources: nvidia/Nemotron-Labs-Diffusion-8B
(NVIDIA Nemotron Open Model License) and
mistralai/Ministral-3-8B-Instruct-2512-BF16 (Apache-2.0). The first of these
licences was read at the address the `NOTICE` gives (page dated December 15,
2025): it allows derivative works and their distribution, commercial use
included, on three conditions: a copy of that licence goes to every recipient,
notices are kept, and, where the work came with a `NOTICE` file, the
derivative carries one with the line "Licensed by NVIDIA Corporation under
the NVIDIA Nemotron Model License." It gives no right to NVIDIA's names beyond
saying where the work comes from, and patent or copyright litigation over the
work ends it. So a quantized file may be published; whether the origin model's
licence binds a derivative of this OpenMDW release was not decided, and
shipping both licence texts, the release's `NOTICE` and that line meets both.
This is a reading, not legal advice.

## Request to tokens

Every question is one sequence, with the whole state in front of it:

    <|im_start|>system\n(fixed instruction)<|im_end|>\n<|im_start|>user\n
    {"state": STATE<SPECIAL_101>, "question": INSTRUCTIONS, "options": [{"code": "A", "label": ..., "meaning": ...}, ...]}<|im_end|>\n
    <|im_start|>assistant\n<think></think><SPECIAL_100>

- One JSON object as Python's `json.dumps` writes it, cut by the token that
  ends the state. The two halves are tokenized apart.
- Options are coded `A`, `B`, ... (256 codes, each one token); a `noul` has
  the two options `false`, `true`, in that order.
- Caller text cannot write a control token. Wherever one of the tokenizer's
  1,000 added tokens is spelled out in it, those characters are tokenized by
  themselves as ordinary text, as transformers' sanitizer does it.
- Limits: 131,072 tokens a sequence, 512 questions, 256 options.

`gds tokens --family nemotron --expect` holds `src/family/nemotron/prompt.rs`
to the release's own code (`calib/nemotron/tokens_ref.py`), refusals included:
1,143 of 1,143 real requests (10,081,100 tokens), 92 of 92 requests of
`calib/nemotron/tricky.py` (29 of them refused by both) and 29 of 29 other
corner cases (3 refused by both).

Deliberate differences from the release, because `gds` serves one contract for
every family: a `score` answer is the median level and its confidence the
largest probability, as for d1 (the release returns the expected level and
confidence formulas of its own); an extra `model` field and an empty `media`
are accepted (the release refuses them).

The release has two more attention layouts, `state_sees_no_questions` and
`state_sees_all_questions`, which put every question of a request into one
pass. They change the answers. A file whose `decision.json` asks for one is
refused.

## The trunk

`Ministral3Model`: width 4096, 34 layers, vocabulary 131,072, feed-forward
width 14,336, 32 heads of 128 with 8 key/value heads, no biases. A layer is

    h += o(attention(q(n), k(n), v(n))),   n = rmsnorm(h)
    h += down(silu(gate(n)) * up(n)),      n = rmsnorm(h)

with `rmsnorm(x) = w * x / sqrt(mean(x^2) + 1e-5)` (the weight itself, not an
offset from one). What sets it apart from the other trunks:

- **every token sees every token** (`is_causal` is false in the release);
- Q and K are not normalised, and the attention has no gate;
- the 64 rotary frequencies are YaRN's (base 5,000,000, factor 16, original
  length 16,384). The file carries the release's own float32 table, and
  loading fails if it is not the one `rope_parameters` describes;
- after the rotation Q is multiplied by `1 + 0.1 ln(1 + floor(p / 16384))`,
  `p` the token's position: exactly 1 up to token 16,383;
- the head is a matrix of its own, not the embedding.

Answers are read from the head's logits of the options' codes at the last
token, through a softmax (temperature 1.0 in the release).

## What is integer and what is float

Integer GEMMs, seven matrices a layer, 238 in all: `q`, `k`, `v` (one product),
`o`, `gate` and `up` (one product), `down`. Float: the embedding, the head,
every RMSNorm, the rotary embedding and the query scale, attention itself.

A model file holds the head's rows for the 256 option codes only, appended to
the embedding's rows in one table (`float.tokens.weight`;
`arch.decision.head_tokens` names them in order). The other 130,816 rows are
never read, which saves 1.07 GB, and the whole forward (`glint_graph_run`),
which embeds from and reads with one table, serves the model as it is.

Sizes to expect, computed and not measured: 8-bit weights 7.4 GB, the
embedding 1.08 GB.

## What a backend needs

Two additions to `glint_backend.h`, both optional and listed by
`glint_get_features`:

| | |
|---|---|
| `glint_attention_prepare_table`, op bit 15 | rotation by a table of frequencies, and the query scale; no norms |
| `GLINT_BLOCK_PLAIN_ATTENTION`, block kind 7 | the attention half of a layer |

The rest was there: `glint_attention` with the set mask, `state_len` equal to
the rows and no gate is two-way attention, and the feed-forward half is
`GLINT_BLOCK_FFN` without an output norm. The block refuses any run context
but one chain with one group id. `gds` refuses the family, naming the missing
operation, on a backend without them.

| backend | state |
|---|---|
| CPU | stages, blocks, whole forward: proven, below |
| SYCL (Arc Pro B70), HIP (R9700) | stages and blocks: run 2026-12-26 with the small model, 21 of 21 products exact, answers mean 0.0067 to 0.0072 from the simulation |
| CUDA (RTX 4090), Vulkan (all three cards) | stages, blocks, whole forward: the same |

`tests/plain_attention.rs` (the operation and the block against plain
arithmetic) and `tests/nemotron_graph.rs` (the family's graph on a synthetic
container) take any backend through `GLINT_TEST_BACKEND`.

### Float16

`calib/nemotron/ranges.py` on eight short sequences (at most 188 tokens) of the
float32 model: the hidden state reaches 2,557, `silu(gate) * up` 1,707, Q and K
22, unscaled attention scores 355. Float16 ends at 65,504, so nothing is near
overflow on these. The hidden state's peak appears at layer 3 and stays to the
end; float16 steps are 2 at that size, and what this costs in accuracy is not
measured. Long inputs, where the query scale adds up to 21%, are not measured
either.

## Calibration and conversion

`calib/nemotron/`, all on CPU, with the release's own request code and
transformers' own layers:

| script | |
|---|---|
| `dq.py` | shared: the release's prompt code, the model a layer at a time, the integer simulation |
| `tokens_ref.py`, `tricky.py` | the release's token ids; corner cases |
| `ref.py` | float32 answers, streamed; `--release`: the release's own class in bfloat16 |
| `ranges.py` | how large the values get |
| `calibrate.py`, `build.py` | activation statistics; GPTQ-solved weights (never rounded) |
| `pack.py`, `golden.py`, `evalq.py` | the container; golden vectors; the integer build's answers |
| `tiny.py` | a small random model in the release's layout |

`DQ_BUNDLE` is the release's folder and `DQ_WORK` the work folder. The release
needs transformers 5.23.0 or newer. For the real model expect 36 GB of
statistics and hidden states of 16 KB a token held in memory; `build.py --drop`
removes statistics as they are used.

## Results

Real model, float only: see "Reference" below.

Small random model (`tiny.py`: 3 layers of width 256, query scale from token
16), CPU backend. These figures say that the parts fit together; they say
nothing about the real model's accuracy:

| | w8a8 | w4a8 |
|---|---|---|
| integer sums, at stages, blocks and graph | 21 of 21 bit-exact | 21 of 21 bit-exact |
| 147 answers against the Python simulation | mean 0.0034, max 0.0118, 0 decisions changed | mean 0.0035, max 0.0182, 0 changed |
| stages = blocks = graph, every probability | bit for bit | bit for bit |

The simulation moves by a mean of 0.0031 when its embedding is changed by one
part in 10^7, so the distance in the second row is the model's own sensitivity
at quantization boundaries, not an error of either side.

### Reference

`ref.py`, Python 3.12.3, torch 2.11.0, transformers 5.23.0, tokenizers 0.23.3.
Five short requests, 8 answers, 1,208 tokens: the streamed float32 path against
the release's own class in bfloat16, mean 0.00006, largest 0.0003, no decision
changed. That is too few to say anything about accuracy; it says that the
streamed path runs the release's model. On the small random model, both in
float32, 147 answers are equal to the last digit.

Peak resident memory was 16.4 GB for the streamed path (the mapped weight files
count in it) and 16.6 GB for the release's class.

## The calibrated 8-bit builds

<!-- measured:nemotron -->
### Nemotron-3.5-Decision-8B in 8 bits

Made 2026-12-27 from revision `cb83b363`: 157 real requests, 381,891 tokens in this layout, chosen by the rule in the build's RECIPE.md; 238 matrices solved by GPTQ, none rounded. 8.50 GB. The pass took 23 min and the solve 29 min, on an RTX 4090.

| CPU backend against float32 | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| held-out real requests, a sample | 61 | 0.0068 | 0.084 | 0.084 | 0 (0.0%) |
| the exact simulation, a sample of the held-out ones | 61 | 0.0059 | 0.054 | 0.054 | 0 (0.0%) |
| the CPU backend against the simulation, the same sample | 61 | 0.0061 | 0.124 | 0.124 | 0 (0.0%) |

Golden: 238 of 238 products bit-exact at the stages, blocks and graph levels. The limits we hold these builds to: mean 0.012, 99th percentile 0.07, largest 0.20, 2% of decisions on the cards; mean 0.01, 99th percentile 0.06, largest 0.15, 1.5% of decisions on the CPU. **Outside our limits on held-out real requests in 4 of 6 runs**: the worst figure of each kind: 99th percentile 0.097 (limit 0.07). **Outside our limits on the 40 invented `score` requests in 1 of 6 runs**: Vulkan on the Arc B70, 99th percentile 0.071 (limit 0.07). Too few answers to judge against the limits (we ask for 100): the CPU sample of the held-out requests (61 answers; largest difference 0.084, at most 0 changed); the 30 invented `choice` requests of 11 to 23 options (60 answers; largest difference 0.105, at most 0 changed); the 5 joined requests past 16,384 tokens (5 answers; largest difference 0.022, at most 0 changed). The CPU backend answered a sample of the held-out requests; the cards answered all. The worst run of all changed 2 of 120 answers (1.7%: `score`, Vulkan on the RTX 4090). CPU speed: 46 tokens a second.

On the cards, 2026-12-28, one request at a time, float16 between the integer products; the same golden request bit-exact on each,
at every level the backend has:

| Held-out requests (172 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0048 | 0.097 | 0.098 | 0 (0.0%) | 3,938 |
| Arc Pro B70, Vulkan | 0.0058 | 0.076 | 0.123 | 0 (0.0%) | 2,034 |
| Radeon R9700, HIP | 0.0045 | 0.051 | 0.089 | 0 (0.0%) | 7,649 |
| Radeon R9700, Vulkan | 0.0044 | 0.071 | 0.079 | 0 (0.0%) | 2,386 |
| RTX 4090, CUDA | 0.0054 | 0.077 | 0.094 | 0 (0.0%) | 6,056 |
| RTX 4090, Vulkan | 0.0045 | 0.056 | 0.111 | 0 (0.0%) | 2,230 |

| Over the six runs | Answers | Mean | Largest | Decisions changed |
|---|---|---|---|---|
| `score`, 40 invented requests | 120 | 0.0097 to 0.0107 | 0.075 to 0.149 | 0 to 2 |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0085 to 0.0110 | 0.070 to 0.105 | 0 to 0 |
| 5 joined requests of 20,540 to 29,186 tokens | 5 | 0.0022 to 0.0051 | 0.007 to 0.022 | 0 to 0 |
| the held-out answers against the CPU backend's | 61 | 0.0053 to 0.0089 | 0.047 to 0.115 | 0 to 0 |
<!-- /measured:nemotron -->

## Not done yet

- No 4-bit integer file.
- No self-test script (`calib/decider4b/selftest.py` has no counterpart here).
- `Family::answer_holds` has no value measured for this model; d1's apply, and the 99th percentile is over them on most cards.
- No channel equalisation (`calib/decider4b/eq.py` has no counterpart here).
- Attention costs the square of the length, and the state is run once per
  question: a two-way trunk cannot share it between questions. Long states with
  many questions will be slow.
- The release's two one-pass layouts are refused.
- Inputs beyond 16,384 tokens, where the query scale starts, were judged on 5 joined requests only, up to 29,186 tokens.

## Builds: Nemotron-3.5-Decision-8B

Written by `scripts/builds_matrix.py` from `docs/results/nemotron.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:nemotron -->
Evaluated on 58 held-out real requests, 172 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | runs, accuracy not judged (EPYC 7532, 12 threads); 0.0068 / 0.084 / 0.084, 0 changed; 46 tokens/s; a sample of 61 answers | **outside limits** (Arc Pro B70); 0.0048 / 0.097 / 0.098, 0 changed; 3,938 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0045 / 0.051 / 0.089, 0 changed; 7,649 tokens/s | **outside limits** (RTX 4090); 0.0054 / 0.077 / 0.094, 0 changed; 6,056 tokens/s | native, untested by us | **outside limits** (Arc Pro B70); 0.0058 / 0.076 / 0.123, 0 changed; 2,034 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0044 / 0.071 / 0.079, 0 changed; 2,386 tokens/s | **runs cleanly** (RTX 4090); 0.0045 / 0.056 / 0.111, 0 changed; 2,230 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 238 of 238 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0083 / 0.097 / 0.135, 0 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 238 of 238 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0141 / 0.220 / 0.255, 1 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 238 of 238 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0647 / 0.756 / 0.834, 10 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 104 answers of the 30 shortest requests against float32: 0.0067 mean, 0.060 largest, 0 changed (the Arc Pro B70 on the same answers: 0.0060 mean, 0.064 largest, 0 changed; CPU against card: 0.0066 mean, 0.089 largest, 0 changed) | **runs cleanly** (Arc Pro B70); 0.0047 / 0.052 / 0.064, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 104 answers of the 30 shortest requests against float32: 0.0072 mean, 0.085 largest, 0 changed (the Arc Pro B70 on the same answers: 0.0068 mean, 0.135 largest, 0 changed; CPU against card: 0.0070 mean, 0.124 largest, 0 changed) | **runs cleanly** (Arc Pro B70); 0.0051 / 0.054 / 0.135, 0 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 104 answers of the 30 shortest requests against float32: 0.0067 mean, 0.083 largest, 0 changed (the Arc Pro B60 on the same answers: 0.0071 mean, 0.088 largest, 0 changed; CPU against card: 0.0063 mean, 0.077 largest, 0 changed) | **runs cleanly** (Arc Pro B60); 0.0057 / 0.065 / 0.088, 0 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0086 / 0.136 / 0.178, 0 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 104 answers of the 30 shortest requests against float32: 0.0069 mean, 0.100 largest, 0 changed (the Arc Pro B60 on the same answers: 0.0092 mean, 0.088 largest, 0 changed; CPU against card: 0.0088 mean, 0.092 largest, 0 changed) | **outside limits** (Arc Pro B60); 0.0070 / 0.084 / 0.088, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B60); 0.0113 / 0.133 / 0.186, 0 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:nemotron -->
