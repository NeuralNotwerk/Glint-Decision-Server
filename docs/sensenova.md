# The `sensenova` family: sensenova/SenseNova-Decision-4B

SenseNova-Decision-4B is a structured, text-only decision model released under
Apache-2.0. Its `LICENSE`, `NOTICE`, `licenses/Qwen-Apache-2.0.txt` and
`licenses/FLA-MIT.txt` must be retained with a quantized or redistributed
model. The base text model is Qwen3.5-4B, also Apache-2.0. The release's
`model.safetensors` SHA-256 was checked against its recorded value before
calibration.

This is a new family, not another build of `decider4b`: its structured prompt,
independent non-causal question sequences and separate classification head
differ from the existing families. This document records the release behavior
and the implementation. Real-model measurements are still in progress; the
private raw runs are in the work ledger, not in this repository.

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

The family deliberately serves only structured text-only `noul`, `choice` and
`score` requests. Media, native requests, `box`/`bbox`, `temporal_grounding`,
and the optional `decisive` output profile are refused. The release also has
image and video paths and localization heads; gds does not half-implement
those here. The release accepts some null or empty media fields, while gds
refuses every media field for this family; that is a deliberate contract
difference, not a tokenization difference.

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
requests (17,190 tokens, two matching refusals). Those gates are recorded in
the private ledger.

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

`GLINT_FEATURE_FULL_ATTENTION` (`1 << 4`) was appended without changing an
existing symbol or bit. `main` owns bit 3 for its vision feature; the branch's
first checkpoint used bit 3 before the merge, and the merge moved SenseNova's
flag to the next free bit. A backend that does not implement it must not be asked
to load this family at the corresponding block/graph level. The CPU backend
implements the operation first and has a plain-arithmetic conformance case.
SYCL, HIP, CUDA and Vulkan changes are present but their device results are not
yet measured.

The separate embedding and classification head are uploaded as one table. Head
row `i` is addressed as `vocab + i`, allowing the existing graph read to select
the classification rows without changing its meaning.

## Calibration and conversion

`calib/sensenova/` contains the release processor/model loader, independent
question execution, raw answer formatting, GEMM grouping, GPTQ, activation-step
search, calibration, packing, golden vectors, exact integer evaluation, float32
reference answers, release token dumps, and a tiny release fixture.

The full real calibration set is 504 requests / 2,320 questions / 3,345,859
tokens in this family's one-sequence-per-question layout. A bounded calibration
set of 161 requests / 401 questions / 345,467 tokens was selected from that set
only, with every production purpose and long states capped to three questions.
The evaluation sets are separate and private. The bounded real calibration pass
is running; its statistics, GPTQ codes, packed file, golden vectors and
evaluation answers are not yet complete.

The tiny end-to-end pipeline passed: calibration, GPTQ, pack read-back, golden
checks at stages/blocks/graph, and evaluation. Those tiny results are fixture
checks, not real-model accuracy results.

## Results and verification status

Completed:

- Release licence and notices read; model checksum matched.
- Real and synthetic token gates passed as recorded above.
- Synthetic SenseNova graph test passes on CPU at stages, blocks and graph.
- The merged tree passes `cargo build --release` and `cargo test --release`:
  59 library tests, 15 backend-conformance tests, and both family graph tests.
- Existing-family CPU golden checks pass at stages, blocks and graph: d1 142/142
  GEMMs and decider4b 208/208. The SenseNova tiny fixture passes 26/26 at all
  three levels.
- Tiny end-to-end pipeline passed on CPU, including exact-integer evaluation and
  pack read-back. Those tiny results are fixture checks, not real-model accuracy
  results.

Not yet completed:

- Bounded real calibration, GPTQ build, pack read-back, real golden check and
  real evaluation.
- Real float32 reference answers and family-specific answer holds.
- Real model load and served `noul`, `choice` and `score` requests.
- Device-backend conformance, graph, golden, evaluation and timing matrix.
- Final documentation updates and commit.

No device result is claimed until its run is recorded.
