# The `sensenova` family: sensenova/SenseNova-Decision-4B

SenseNova-Decision-4B is a decision model released under Apache-2.0. The release
takes text, pictures and video and answers typed questions: `noul`, `choice`,
`score`, boxes and time spans. `gds` serves all of them; what needs a picture
or a video needs the vision file too (`--vision`; "Pictures and video"). Its `LICENSE`, `NOTICE`, `licenses/Qwen-Apache-2.0.txt` and
`licenses/FLA-MIT.txt` must be retained with a quantized or redistributed
model. The base text model is Qwen3.5-4B, also Apache-2.0. The release's
`model.safetensors` SHA-256 was checked against its recorded value before
calibration.

This is a new family, not another build of `decider4b`: its structured prompt,
independent non-causal question sequences and separate classification head
differ from the existing families. This document records the release behavior,
the implementation and the measurements of the calibrated 8-bit build on the
CPU backend and on every device backend. That build is published as
[NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q).

## Request to tokens

The release's `sensenova_decision/processing.py` and `structured.py` normalize
a structured JSON request, render one prompt per question, and tokenize it with
the native tokenizer. There is no chat-template expansion in this path. The
prompt is:

    <|im_start|>system
    SYSTEM<|im_end|>
    <|im_start|>user
    State:
    STATE

    Question 0:
    Task type: KIND
    INSTRUCTIONS
    Options:
    A: OPTION_KEY: DESCRIPTION
    B: OPTION_KEY: DESCRIPTION
    ...
    <|im_end|>
    <|im_start|>assistant
    <think>

    </think>

    <|fim_suffix|>

`SYSTEM`, `ASSISTANT` and `READOUT` are the exact strings in
`src/family/sensenova/prompt.rs`. Each question is a complete sequence; the
state is repeated in every sequence. The final `<|fim_suffix|>` token is the
read-out position.

Structured values use compact JSON with `ensure_ascii=False` and separators
`(',', ':')`, preserving caller key order. Strings are used directly. Literal
`<image>` text becomes full-width `＜image＞`; object keys containing it are
protected as well. Special-token-looking caller text is defused by replacing
the matched `<|...|>` and `<think>`/`</think>` delimiters with full-width angle
brackets. The implementation retains the `|` characters inside a defused token,
matching the release's regular-expression replacement.

The release's structured normalizer supplies defaults for omitted `noul`
criteria: `true: Yes`, `false: No`. A partial `noul` criteria object receives
only its missing default. The prompt iterates the caller's insertion order;
the answer selects the `true` entry by key, not by position. Null option
descriptions render as the option key. An empty instruction uses the release's
default question; whitespace-only instructions remain unchanged.

The optional `decisive` output profile is refused.

### Pictures and video

Two request forms, as the release has them:

- **structured**: `assets` maps names to pictures, a question names its own,
  and `box` asks for one box. `media` heads every question instead;
- **native**: `image` / `images`, `media`, `videos`, `<image:N>` in the text or
  an option's own picture, with `bbox` and `temporal_grounding`.

Pictures are 65,536 to 1,638,400 pixels after the release's resize (structured:
the longer side at most 1,568 first). One video a request, as its frames with
`timestamps` and `duration`, or with `fps`: 64 frames up to 180 seconds, twice
as many each time the length doubles, 131,072 pixels a frame.

A box and a time span are read from the hidden states by four small float heads
that are in the vision file with the tower; they run on the host.
`calib/media_adapters/sensenova.py` holds tokens and pixels to the release's
processor: 28 requests of these forms, 9 of them refused by both.

The release's text limit is 262,144 tokens per question (`text_max_tokens` and
`max_position_embeddings`). The release codebook has 255 entries. `choice`
accepts 1 to 255 options, `score` accepts 1 to 10 ordered levels, and structured
content is limited to 64 nesting levels. The release's `source_choice_ids`
validate the tokenizer codebook; the classification head is indexed by option
position, not by tokenizer ID.

`gds tokens --family sensenova --release <folder> --requests <file> --expect
<tokens_ref dump>` compares ids, sequence layout, read-out positions and
refusals with the release's own processor. The real 204-request gate passed
204/204 requests (598,039 tokens), and the synthetic edge gate passed 14/14
requests (17,190 tokens, two matching refusals).

Numbers are written as the release's Python writes them: an integer of any
size keeps its digits, `-0` is `0`, `1E2` is `100.0`. A float that reads as
infinity (`1e400`) is refused, as the release refuses it. The host parses JSON
numbers with their digits kept (`serde_json`'s `arbitrary_precision`) for this;
`src/pyjson.rs` has the cases, each checked against CPython.

The release's `tokenizer.json` keeps combining marks inside a word, and the
transformers version it pins (5.13.1) ignores that, so its tokens for Hindi or
Thai text are not the file's. The first version of this family followed the
file and gave other tokens there; `gds` now follows the pinned version
(`docs/qwen35.md`), and 19 of 19 edge requests, one Hindi and one Thai among
them, and the 204 real ones match the release's processor under 5.13.1.

## The trunk

The release constructs `Qwen3_5Model` with `is_causal=False` and
`use_cache=False` on the text backbone. Full attention therefore sees the whole
sequence. The gated delta net remains causal. Each question is run independently;
there is no shared-state branch optimization.

The text configuration is 32 layers, hidden size 2560, intermediate size 9216,
16 attention heads, 4 KV heads, head dimension 256, vocabulary 248320, and
maximum context 262144. Layers 0-2, 4-6, ... are gated delta net; every fourth
layer is full attention. GDN has 16 key heads and 32 value heads of dimension
128. RoPE uses theta 10,000,000 and partial rotary factor 0.25.

The layer structure is pre-norm residual:

    h += mixer(rmsnorm(h))
    h += down(silu(gate(n)) * up(n)),   n = rmsnorm(h)

The final norm is applied before the read-out. The release protects the final
norm and classification head in float32; the checkpoint backbone tensors are
BF16 values represented exactly in FP32 when loaded into the reference model.

## The read-out

The release reads the final hidden state at the last token of each independent
question and applies a separate 255-row `lm_head` in float32. It slices the
logits to the question's options before softmax. The head is not the token
embedding and not a pointer head.

The raw answer behavior implemented by gds is:

- `noul`: probability of the `true` option.
- `choice`: the modal option, normalized confidence
  `max(0, (n * p_best - 1) / (n - 1))`, and the option probabilities.
- `score`: expected numeric level and concentration around the modal level,
  matching the release's `rating_stats`.

The release checks that classification logits are finite. The Python reference
path reproduces that check and was compared with the release's
`DecisionModel.forward` on a real smoke request; the answers matched exactly.

## What is integer and what is float

The `d1q` format uses Hadamard-rotated integer activations, signed weight codes
solved by GPTQ, one scale per weight row, and per-GEMM-input activation steps.
No weight is rounded.

The trunk GEMM inputs are grouped as in `calib/sensenova/dq.py`:

| GEMM input | Matrices |
|---|---|
| `L{i}.gdn_in` | `in_proj_qkv`, `in_proj_z` |
| `L{i}.gdn_out` | `out_proj` |
| `L{i}.attn_in` | `q_proj` (split into query and gate rows), `k_proj`, `v_proj` |
| `L{i}.attn_out` | `o_proj` |
| `L{i}.ffn_in` | `gate_proj`, `up_proj` |
| `L{i}.ffn_mid` | `down_proj` |

Float tensors include the token embedding, the separate `lm_head`, RMSNorm
weights (stored as `1 + w`), the GDN convolution, decay and write gates,
`A_log`, `dt_bias`, output norm, and attention q/k norms. The container stores
the embedding and `lm_head` in FP32. Device backends with a default FP16 float
path may narrow float tables; that is a backend result to measure, not a
property guaranteed by the file format.

## ABI

The family uses the existing stage and block operations for addition, RoPE,
gating, GDN, FFN and the vocabulary/head read. Full attention is expressed with
the existing set mask: an empty state and one group make every query see every
key. GDN continues to receive a causal chain. Blocks and whole-graph runs use
`state_len = t`, the ABI single-chain sentinel for GDN, while full-attention
blocks still receive group IDs.

`GLINT_FEATURE_FULL_ATTENTION` (`1 << 5`) was appended without changing an
existing symbol or bit (`tests/abi_constants.rs` holds every flag to its own
bit and the host's constants to the header's). A gated-attention block created
with `mask_kind == GLINT_MASK_SET` is full attention over one complete chain:
its run context must have `state_len == rows` and one group id for every row,
and every backend refuses any other context instead of reading it as this
case. The family does not need `GLINT_FEATURE_BRANCH`: every question is its
own chain, and it loads on a backend that reports single chains only (tested
with the CPU backend's `report=chains`). A backend without the flag refuses
the family at the block and graph levels, naming the flag.

All six backends implement it. `tests/backend_conformance.rs` holds the block
to its stages, tells it apart from causal attention at the backend's own first
precision, and checks the three refusals; it passes on the CPU backend and on
SYCL (Arc Pro B70), HIP (Radeon AI PRO R9700), CUDA (RTX 4090) and Vulkan (all
three cards).

The separate embedding and classification head are uploaded as one table. Head
row `i` is addressed as `vocab + i`, allowing the existing graph read to select
the classification rows without changing its meaning.

## Calibration and conversion

`calib/sensenova/` contains the release processor/model loader, independent
question execution, raw answer formatting, GEMM grouping, GPTQ, activation-step
search, calibration, packing, golden vectors, exact integer evaluation, float32
reference answers, release token dumps, and a tiny release fixture.

One sequence per question makes this family's token cost a multiple of the
other families' on the same requests: our 504 calibration requests (2,320
questions) are 3,345,859 tokens here, about 29 hours of one float32 pass on
16 CPU threads. The calibration set was therefore bounded by a rule:

- a request over 20,000 tokens keeps its first three questions;
- start with the shortest request of every purpose and the two longest
  requests;
- then add requests shortest first, at most 100 of the most common purpose and
  20 of any other, while the total stays within 360,000 tokens.

That gave 161 requests, 401 questions, 345,467 tokens (7 purposes). The pass
took 6,516 s on 16 threads with a peak of 50.7 GiB; each GEMM input kept a
Hessian over 102,446 token rows (up to 256 rows drawn from every sequence).
All 200 matrices were then solved by GPTQ in 887 s (no weight was rounded) and
packed into a 6.13 GB container: 208 integer linears (the query projection is
stored as query rows and gate rows), with the embedding, the classification
head and the norm weights in float32 and the remaining float tensors in
bfloat16.

A solve records the calibration pass it was made from (the request file's hash
and the pass's final checkpoint). `build.py` solves again, and `pack.py`
refuses, when that differs from the statistics on disk; a new pass marks the
old one incomplete before it starts.

The reference model is the release's own `DecisionModel` in float32 (the
checkpoint's bfloat16 values are exact in float32), run with transformers 5.7.0
and torch 2.11.0; the release pins transformers 5.13.1, whose modeling code was
not used for it. The release's token ids were compared under both versions.

The evaluation requests share no request and no state with the calibration
file. The same token cost applies, so the held-out set was also selected by a
rule, from 639 held-out requests: a state over 4,000 characters keeps its
first three questions; purposes take turns, each offering its requests in the
order of the SHA-256 of their ids; a short part takes requests of at most
2,500 tokens up to 110,000 tokens, a long part requests of 2,501 to 15,000
tokens up to another 110,000. That is 106 requests, 399 answers (333 `noul`,
66 `choice`), 219,395 tokens. The real requests have no `score` question,
so none is in either set; `score` is covered by the token checks, by the
synthetic requests below and by a served request, not by this evaluation.

## Results

Measured on 2026-12-26 with the calibrated 8-bit build (`w8a8`, 6.13 GB). The
cards serve other things: the Arc Pro B70 had a second decision server on it,
the RTX 4090 an embedding server; the Radeon cards are capped at 210 W. The
host was busy with other CPU work, so CPU times are upper bounds.

**Tokens.** Identical to the release's own processor on 204 real requests
(598,039 tokens), 14 synthetic corner cases (two refused by both), 4 requests
with integers beyond 64 bits, `-0` and a float that reads as infinity (refused
by both), and 12 synthetic `score` requests.

**Integer sums.** A golden request (541 tokens): 208 of 208 products bit for
bit the Python simulation's, and at most 0.38% of a quantizer's codes one step
away, at every level each backend has:

| Backend | Card | Levels |
|---|---|---|
| CPU | | stages, blocks, graph |
| SYCL | Arc Pro B70 | stages, blocks |
| HIP | Radeon AI PRO R9700 | stages, blocks |
| CUDA | RTX 4090 | stages, blocks, graph |
| Vulkan | B70, R9700, RTX 4090 | stages, blocks, graph |

The golden check feeds each product the golden file's input, so it does not
see the attention mask; that is the conformance test's job (above) and shows
in the answers (below). d1 (142 of 142) and decider4b (208 of 208) pass the
same check on every backend and card after the change.

**Answers.** 106 held-out requests, 399 answers, against the release's model
in float32:

| Run | Mean difference | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|
| CPU | 0.0101 | 0.061 | 0.092 | 3 (0.8%) |
| SYCL, Arc Pro B70 | 0.0106 | 0.065 | 0.112 | 5 (1.3%) |
| HIP, R9700 | 0.0105 | 0.071 | 0.092 | 10 (2.5%) |
| CUDA, RTX 4090 | 0.0108 | 0.058 | 0.113 | 4 (1.0%) |
| Vulkan, B70 | 0.0099 | 0.062 | 0.082 | 6 (1.5%) |
| Vulkan, R9700 | 0.0101 | 0.075 | 0.100 | 6 (1.5%) |
| Vulkan, RTX 4090 | 0.0104 | 0.063 | 0.080 | 8 (2.0%) |

Any two of these runs are further from each other than either is from
float32: mean 0.012 to 0.014, 99th percentile up to 0.096, largest 0.16, 1.0
to 3.0% of decisions. So the distance from float32 is not an error of one
backend or of the weight solve. It is what 128 eight-bit activation quantizers
in a 32-layer trunk do to a float difference in the last bit: after about
twenty layers most codes of two correct runs differ, and the answers land
within about 0.01 of the float model on either side. Decider-4B, the same
trunk, shows the same (`docs/decider4b.md`); this build is closer to its float
model than that one (0.010 against 0.013 with equalisation), so no equalised
build was made. At a 0.5 threshold 1 to 3% of decisions change; 9 of the float
model's 333 yes/no answers here are within 0.05 of 0.5. Use thresholds away
from 0.5 where a decision is costly.

The exact Python simulation of the integer build was run on 10 of the short
requests only (19 answers; it is slow): mean 0.0080 from the CPU backend,
0.0051 from float32, no decision changed.

`Family::answer_holds` is twice the largest distance between two runs: mean
0.03, 99th percentile 0.19, largest 0.32, 7% of decisions. Every run above
is inside those holds against float32; `gds check --requests --expect` was run
for the CPU backend and passes, the card rows were compared from their saved
answers.

`score`: the real requests have none, so 12 synthetic requests (24 `score` and 12
`choice` questions, 8,488 tokens) were answered on the CPU backend: mean 0.0088
from float32, largest 0.060. One of the 24 scores changed its most probable
level (levels 0 and 1, less than 0.03 apart in both runs); no choice changed.
This page said before that no level had. The 12 requests were not run on the
cards; the read-out arithmetic there is the same
host code.

**Speed.** Device time for the 106 requests (219,395 tokens), one request at a
time; a request's questions run one after another:

| | CUDA, RTX 4090 | HIP, R9700 | SYCL, B70 | Vulkan, 4090 / B70 / R9700 | CPU |
|---|---|---|---|---|---|
| 106 requests | 27.3 s | 32.4 s | 39.0 s | 71.6 / 76.6 / 80.0 s | 5,017 s (10 threads, busy host) |
| Tokens a second | 8,030 | 6,760 | 5,620 | 3,070 / 2,860 / 2,740 | 44 |
| Median request under 1,500 tokens | 132 ms | 142 ms | 176 ms | 331 / 336 / 357 ms | 17.9 s |

The float32 model in PyTorch on 20 CPU threads took 5,823 s for the same
requests. Load time is 10 to 15 s; the CPU backend peaks at 12.1 GiB of
memory. Card memory was not recorded.

**Served.** `gds serve` on the CPU backend answered one request holding a
`noul`, a `choice` and a `score` question, and refused a state holding `1e400`
with HTTP 400. No card has served this model over HTTP yet, and it is not
deployed anywhere.

## Not served, not done

- **Video files** (`docs/multimodal.md`): frames only. A video that makes a
  request longer than 262,144 tokens is refused, where the release samples it
  again more coarsely.
- **The `decisive` profile** and the release's other answer profiles. `gds`
  serves the release's default (`raw`).
- **The release's pinned transformers (5.13.1)** gave the reference tokens; the
  reference answers ran on 5.7.0.
- **The full evaluation set.** The 106 requests are a rule-selected part of
  639 held-out requests. The Python simulation covered 10 requests.
- **`score` on real requests and on cards**, as said above.
- **Other builds.** Only the calibrated 8-bit build was made: no 4-bit, mixed,
  equalised or 8-bit float build.
- **Shared-state runs.** Each question repeats the state. The model's full
  attention sees the whole sequence, so a shared state cannot be reused
  across questions as the other families do.

## Builds: SenseNova-Decision-4B

Written by `scripts/builds_matrix.py` from `docs/results/sensenova.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:sensenova -->
Evaluated on 106 held-out real requests, 399 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0101 / 0.061 / 0.092, 3 changed | **runs cleanly** (Arc Pro B70); 0.0106 / 0.065 / 0.112, 5 changed; 39.0 s for the 106 requests (219,395 tokens) | **runs cleanly** (Radeon AI PRO R9700); 0.0105 / 0.071 / 0.092, 10 changed; 32.4 s for the 106 requests (219,395 tokens) | **runs cleanly** (RTX 4090); 0.0108 / 0.058 / 0.113, 4 changed; 27.3 s for the 106 requests (219,395 tokens) | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0099 / 0.062 / 0.082, 6 changed; 76.6 s for the 106 requests (219,395 tokens) | **runs cleanly** (Radeon AI PRO R9700); 0.0101 / 0.075 / 0.100, 6 changed; 80.0 s for the 106 requests (219,395 tokens) | **runs cleanly** (RTX 4090); 0.0104 / 0.063 / 0.080, 8 changed; 71.6 s for the 106 requests (219,395 tokens) | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0319 / 0.198 / 0.646, 18 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0473 / 0.288 / 0.333, 23 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1119 / 0.557 / 0.624, 48 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 141 answers of the 51 shortest requests against float32: 0.0200 mean, 0.158 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0217 mean, 0.119 largest, 5 changed; CPU against card: 0.0239 mean, 0.169 largest, 7 changed) | **runs cleanly** (Arc Pro B70); 0.0163 / 0.103 / 0.119, 10 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 141 answers of the 51 shortest requests against float32: 0.0213 mean, 0.127 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0200 mean, 0.101 largest, 2 changed; CPU against card: 0.0264 mean, 0.176 largest, 5 changed) | **runs cleanly** (Arc Pro B70); 0.0139 / 0.101 / 0.111, 6 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 141 answers of the 51 shortest requests against float32: 0.0311 mean, 0.142 largest, 7 changed (the Arc Pro B70 on the same answers: 0.0260 mean, 0.158 largest, 2 changed; CPU against card: 0.0260 mean, 0.150 largest, 7 changed) | **runs cleanly** (Arc Pro B70); 0.0186 / 0.127 / 0.176, 3 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0265 / 0.209 / 0.296, 14 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 141 answers of the 51 shortest requests against float32: 0.0401 mean, 0.260 largest, 10 changed (the Arc Pro B70 on the same answers: 0.0337 mean, 0.158 largest, 2 changed; CPU against card: 0.0452 mean, 0.220 largest, 12 changed) | **runs cleanly** (Arc Pro B70); 0.0246 / 0.158 / 0.176, 9 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0368 / 0.281 / 0.381, 13 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:sensenova -->
