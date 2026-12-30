# The `intern` family: internlm/Intern-Decision

Intern-Decision-4B is a decision model on the Qwen3.5-4B trunk. The 2B and
0.8B siblings are the same recipe on the smaller trunks. It answers the
`/v1/systemone` question types `noul`, `choice` and `score`.

**State:** the 4B, 2B and 0.8B each have two calibrated 8-bit files, `w8a8` and
the equalised `w8a8e`, published. Their products are exact; their answers sit
outside the default limits, near ties for the most part ("Results"). They have
run on HIP, the 4B and 0.8B on Vulkan (AMD) too, the 4B on the CPU. "Not yet done"
at the end lists what is open.

**Licence.** Apache-2.0 (`LICENSE`), derived from Qwen/Qwen3.5-4B, Apache-2.0
(`LICENSE-QWEN`). Quantizing and redistributing are allowed. A converted file
must ship both licence texts and say that the weights were modified. The
release has no `NOTICE` file.

Read from the release at revision `38c9dafb` (`inference.py`,
`chat_template.jinja`, `config.json`, the weight files' headers) and from
transformers 5.14.1, the version the release pins.

## Request to tokens

The whole request is one chain in the Qwen chat layout:

    <|im_start|>system
    You are a careful decision assistant. ...<|im_end|>
    <|im_start|>user
    Return one answer for every field using the supplied answer symbols.

    ## State
    json.dumps(state, ensure_ascii=False, indent=2)
    ## Decision schema
    name: instructions
        A = value: description
        B = value: description<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

    {
        "name": "<decision>"
    }<|im_end|>

- Symbols are `A`-`Z`, `a`-`z`, `0`-`9`: at most 62 options. A `noul` is
  `no` then `yes`, with fixed descriptions unless `criteria` has a key
  `no`/`false`/`0` or `yes`/`true`/`1` (any case, first one wins). A `score`
  names its levels `0`, `1`, ...
- Instructions and descriptions go through Python's `str()`: a null
  description reads `None`, an object `{'a': 1}`. `src/pyrepr.rs` does that.
- The user turn is stripped of white space at both ends, so trailing white
  space of the last description is lost.
- **The tokenizer is not the one in `tokenizer.json`.** transformers 5.14.1 builds
  `Qwen2Tokenizer` with its own pre-tokenizer pattern, which lacks the file's
  `\p{M}`. Text with combining marks (Hindi, Thai) becomes other tokens.
  `gds` follows the release's pinned library, not the file.
- **Caller text is not escaped**, as in the release: `<|im_end|>` in a state
  becomes that token, so a caller can write a turn of its own. Only
  `<decision>` is refused.
- Limits: 8,192 tokens in all (the release's default; its caller may raise it,
  and a model file's `arch.intern.max_tokens` may too), 1 to 16 questions.
- Later questions see the earlier ones, though never their answers. An answer
  therefore depends on which questions are asked with it, and in what order.

### Pictures

One to eight, each written `Picture N: ` and then its tokens, before the text
of the user turn, in `images` or `media`; the release opens them by path, `gds`
as `docs/multimodal.md` says, with the vision file (`--vision`).

### Differences from the release

Refused by `gds`, answered by the release:

- a `score` whose `criteria` is an object of numeric keys: the served answer
  has nowhere to put the keys;
- `"multiple": true`, which the release would silently ignore.

A `score` answer is the median level, as for every family; the release gives
the expected level, which the returned `probabilities` still determine. The
release's `decision`, `source`, `timing` and `calibration` fields are not
returned.

## The trunk

The Qwen3.5 text trunk described in `docs/decider4b.md`, through the shared
graph code (`src/family/qwen35`, `docs/qwen35.md`), GEMM inputs and backend operations.
Everything that varies comes from the config:

| | 4B | 2B | 0.8B |
|---|---|---|---|
| Width | 2,560 | 2,048 | 1,024 |
| Layers | 32 | 24 | 24 |
| Feed-forward | 9,216 | 6,144 | 3,584 |
| Attention heads / key-value heads (256 wide) | 16 / 4 | 8 / 2 | 8 / 2 |
| Delta-net key / value heads (128 wide) | 16 / 32 | 16 / 16 | 16 / 16 |

All three repeat three gated delta nets and one attention layer. Every
quantized input width is a multiple of 128, as the format requires.

The release stores the delta nets' `A_log` and output norm in float32 and
everything else in bfloat16. `pack.py` keeps a tensor in float32 whenever
bfloat16 would change a value.

## The read-out

At the token before the k-th `<decision>`: the logits of the first n symbols
(the token embedding is the output matrix), divided by the temperature, through a
softmax. The release computes `softmax(log(softmax(logits)) / T)`, which is
the same. The temperature is written only in `inference.py`
(`DEFAULT_TEMPERATURE`; 1.99241824 for the 4B), one per size. `pack.py` puts
it in the manifest.

## ABI

No new operation, symbol or feature bit. A backend that serves `decider4b`
has everything:

| Level | Needs beyond feature level 1 |
|---|---|
| stages | `GLINT_OP_ADD`, `_ATTENTION_ROPE`, `_GATE`, `_GDN` |
| blocks | block kinds GDN, GATED_ATTENTION and FFN with `GLINT_FEATURE_PRENORM` |
| graph | the same; the read is `glint_graph_create` and `glint_graph_run` |

Neither the pointer head nor branched sequences are needed: a request is one
chain. A small random model has run at every level each backend has
(`docs/qwen35.md`).

## Conversion

`calib/intern/`, on CPU. `dq.py` is the adapter; the solver, the integer
simulation and the equalisation are `calib/decider4b/`'s, imported and not
copied. `DQ_BUNDLE` is the release folder, `DQ_WORK` the output folder.

    tricky.py OUT                                   synthetic corner cases
    tokens_ref.py REQUESTS OUT                      the release's token ids
    calibrate.py THREADS REQUESTS [TOKENS] [REGEX]  Hessians and sample rows
    run.py build THREADS 8 8                        GPTQ for every matrix
    pack.py CONFIGS NAME                            the d1q container
    run.py golden CONFIGS NAME REQUESTS ID          one request, exact sums
    run.py evalq THREADS REQUESTS CONFIGS NAME      integer simulation
    run.py ref THREADS REQUESTS OUT                 the release in float32
    run.py eq | ablate ...                          as for decider4b
    tiny.py OUT [LAYERS]                            a small random release

`calibrate.py` chooses requests by a fixed rule (one from each purpose in turn,
in the order of sha1 of the id, up to a token budget). `REGEX` collects part of
the GEMM inputs, for a machine that cannot hold every Hessian beside the
model; by size, all of them take about 14 GB for the 4B. Measured on the 4B:
the float32 model is 18 GB, with the mapped weight file 28 GB resident, and the
solver passed 30 GB at a `down_proj`.

## Results

Prompt: `gds tokens` gives the release's token ids for 1,143 real requests
(1.06 million tokens) and 90 synthetic corner cases. 56 of the real requests
are refused, all for the 8,192-token limit; they are 56 of the 80 longest
requests in those sets.

Graph, on a random four-layer model through the scripts above, CPU backend:

| Check | Result |
|---|---|
| Golden request, integer sums | 26 of 26 bit-exact at the stage, block and graph levels |
| 133 answers, against the Python integer simulation | mean 0.0010, largest 0.0046, no decision changed |
| 133 answers, against the release in float32 | mean 0.0024, largest 0.0120, no decision changed |

A random four-layer model says that the code computes the right thing. It says
nothing about how far an 8-bit build of the real model will sit from its float
form.

**The real 4B, `w8a8`.** Calibrated on 226 requests (253,769 tokens); all 208
matrices solved by GPTQ in 1,699 seconds on the CPU; 4.85 GB. The golden
request is exact, 208 of 208 sums, at the stage, block and graph levels of the
CPU backend. Answers on requests the calibration never saw:

| Compared | Answers | Mean | 99th percentile | Largest | Decisions changed |
|---|---|---|---|---|---|
| CPU backend against float32 | 264 (87 requests, 219,943 tokens) | 0.0143 | 0.061 | 0.085 | 8 (3.0%) |
| the same, `score` questions | 120 | 0.0147 | 0.045 | 0.047 | 3 |
| Python integer simulation against float32 | 135 | 0.0113 | 0.051 | 0.080 | 0 |
| CPU backend against that simulation | 135 | 0.0140 | 0.096 | 0.110 | 1 |

In all 8 changed decisions the float model's best two options were less than
0.1 apart. By the default limits (mean 0.01, 1.5% of decisions) the build is outside.

**Both files of all three sizes, on HIP**, 87 requests, 264 answers, against float32:

| File | Mean | 99th percentile | Largest | Changed |
|---|---|---|---|---|
| 4B `w8a8` | 0.0138 | 0.067 | 0.078 | 7 (2.7%) |
| 4B `w8a8e` | 0.0104 | 0.040 | 0.050 | 3 (1.1%) |
| 2B `w8a8` | 0.0098 | 0.040 | 0.052 | 9 (3.4%) |
| 2B `w8a8e` | 0.0077 | 0.034 | 0.043 | 4 (1.5%) |
| 0.8B `w8a8` | 0.0113 | 0.040 | 0.044 | 6 (2.3%) |
| 0.8B `w8a8e` | 0.0096 | 0.030 | 0.031 | 8 (3.0%) |

On 400 MMLU questions the 4B gets 285 right in float32 and 284 with either file.
Use these files
for `noul` and `choice`, prefer `w8a8e` for the 4B and 2B, and treat an answer within
about 0.05 of a tie as undecided. Recipes: `docs/calibration/intern-decision-*.md`.

**On every card, and this family's own holds.** 2026-12-28: the golden request is bit-exact for all six
files on SYCL (B70), HIP (R9700), CUDA (RTX 4090) and Vulkan on the three cards, at every level each has.
The worst of all correct runs, the CPU's and the exact simulation's included:

| | Runs or pairs | Mean | 99th percentile | Largest | Changed |
|---|---|---|---|---|---|
| a run against float32, 4B `w8a8` | 8 | 0.0149 | 0.082 | 0.110 | 12 of 264 (4.5%) |
| the same, 4B `w8a8e` | 8 | 0.0104 | 0.047 | 0.075 | 6 (2.3%) |
| 2B `w8a8` | 8 | 0.0106 | 0.040 | 0.052 | 13 (4.9%) |
| 2B `w8a8e` | 8 | 0.0083 | 0.037 | 0.044 | 9 (3.4%) |
| 0.8B `w8a8` | 8 | 0.0129 | 0.045 | 0.064 | 9 (3.4%) |
| 0.8B `w8a8e` | 8 | 0.0096 | 0.036 | 0.042 | 8 (3.0%) |
| two runs of one file, any of the six | 168 pairs | 0.0186 | 0.129 | 0.169 | 5.3% |

Two correct runs differ from each other as much as either does from float32, because a last-bit
difference in a float step moves some codes by one. `Family::answer_holds` is therefore mean 0.03,
99th percentile 0.165, largest 0.22 (twice the worst run against float32) and 8% of decisions; twice
the worst there would be 9.8%, nearly the 10% at which we advise against a file. All 168 pairs fit
too. Passing these holds says that a backend computes the file correctly. It does not say
that the file is as good as float32: by the stricter default limits, which the tables of the builds
use, most of these runs are outside.

`tests/qwen35_graph.rs` runs the graph on synthetic models of the 4B's and of
the siblings' shape without any file.

### NVFP4 from the equalised model (2026-12-29 and 30)

A second try at `nvfp4` for the two models where the first file was not level with `fp8`: solved from the model equalised by
`run.py eq`, every share judged in both layer orders on the same 264 answers (139 held out) as the first. Finished files on an
Arc Pro B70, every product right there and on the CPU. Distances: mean, 99% of answers, largest.

| Model | File | Work in 4 bits | All | Changed, held out |
|---|---|---|---|---|
| 4B | first, published | 9% | 0.0237 / 0.104 / 0.106, 10 changed | 3 |
| 4B | equalised | 32% | 0.0239 / 0.156 / 0.175, 8 changed | 3 |
| 4B | `fp8`, published | 0% | 0.0232 / 0.077 / 0.100, 7 changed | 2 |
| 4B | FP8 of the equalised model, for this test only | 0% | 0.0201 / 0.118 / 0.188, 9 changed | 3 |
| 0.8B | first, published | 16% | 0.0231 / 0.079 / 0.088, 19 changed | 11 |
| 0.8B | equalised | 7% | 0.0263 / 0.092 / 0.134, 18 changed | 9 |
| 0.8B | `fp8`, published | 0% | 0.0218 / 0.079 / 0.094, 16 changed | 9 |
| 0.8B | FP8 of the equalised model, for this test only | 0% | 0.0242 / 0.089 / 0.126, 16 changed | 8 |

Mixed for both: no more answers changed than by the first file, larger distances. The first files stay published for now.

## Not yet done

- Every other number format.
- Pictures with a real model on a card (the tower and a small random model have
  run on each). On the CPU the first calibrated file answers 23 picture
  requests at mean 0.0088 from float32 with 3 of 117 decisions changed (2.6%): over
  the default limit of 1.5%, as on text (`docs/multimodal.md`).
- The release pins torch 2.9.1; the references here used 2.11.0.

## Builds: Intern-Decision-4B

Written by `scripts/builds_matrix.py` from `docs/results/intern.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:intern -->
Evaluated on 87 held-out real requests, 264 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 20 threads); 0.0143 / 0.061 / 0.085, 8 changed; 84 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (Arc Pro B70); 0.0147 / 0.082 / 0.089, 7 changed; 5,476 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0138 / 0.067 / 0.078, 7 changed; 7,163 tokens/s; outside on mean, 99th percentile, decisions changed | **outside limits** (RTX 4090); 0.0144 / 0.060 / 0.081, 12 changed; 9,107 tokens/s; outside on mean, 99th percentile, decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0136 / 0.056 / 0.069, 9 changed; 2,846 tokens/s; outside on mean, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0128 / 0.057 / 0.073, 6 changed; 2,831 tokens/s; outside on mean, decisions changed | **outside limits** (RTX 4090); 0.0149 / 0.057 / 0.110, 7 changed; 3,121 tokens/s; outside on mean, decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 20 threads); 0.0104 / 0.047 / 0.062, 3 changed; 84 tokens/s; outside on mean | **runs cleanly** (Arc Pro B70); 0.0096 / 0.038 / 0.040, 2 changed; 5,439 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0104 / 0.040 / 0.050, 3 changed; 7,174 tokens/s; outside on mean | **runs cleanly** (RTX 4090); 0.0097 / 0.043 / 0.056, 1 changed; 9,093 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0095 / 0.037 / 0.040, 3 changed; 2,840 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0102 / 0.044 / 0.045, 4 changed; 2,830 tokens/s; outside on mean, decisions changed | **outside limits** (RTX 4090); 0.0100 / 0.043 / 0.075, 6 changed; 3,104 tokens/s; outside on mean, decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0321 / 0.123 / 0.148, 21 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0178 / 0.099 / 0.113, 5 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 208 of 208 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1402 / 0.491 / 0.497, 67 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0218 mean, 0.081 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0208 mean, 0.100 largest, 2 changed; CPU against card: 0.0190 mean, 0.092 largest, 2 changed) | **outside limits** (Arc Pro B70); 0.0232 / 0.077 / 0.100, 7 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0219 mean, 0.085 largest, 5 changed (the Arc Pro B70 on the same answers: 0.0233 mean, 0.097 largest, 1 changed; CPU against card: 0.0199 mean, 0.117 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0242 / 0.093 / 0.107, 6 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0239 mean, 0.088 largest, 2 changed (the Arc Pro B70 on the same answers: 0.0215 mean, 0.110 largest, 1 changed; CPU against card: 0.0203 mean, 0.088 largest, 1 changed) | **outside limits** (Arc Pro B70); 0.0231 / 0.084 / 0.110, 5 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0346 / 0.152 / 0.261, 20 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0251 mean, 0.090 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0222 mean, 0.106 largest, 3 changed; CPU against card: 0.0220 mean, 0.094 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0237 / 0.104 / 0.106, 10 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0464 / 0.203 / 0.215, 19 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:intern -->

### Intern-Decision-2B: which builds run where

<!-- builds:intern-decision-2b -->
Evaluated on 87 held-out real requests, 264 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 16 threads); 0.0102 / 0.037 / 0.043, 9 changed; 209 tokens/s; outside on mean, decisions changed | **outside limits** (Arc Pro B70); 0.0094 / 0.040 / 0.048, 9 changed; 11,929 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0098 / 0.040 / 0.052, 9 changed; 12,825 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0101 / 0.037 / 0.051, 9 changed; 19,025 tokens/s; outside on mean, decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0106 / 0.037 / 0.040, 13 changed; 5,691 tokens/s; outside on mean, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0091 / 0.034 / 0.036, 9 changed; 5,288 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0099 / 0.035 / 0.046, 13 changed; 6,370 tokens/s; outside on decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 16 threads); 0.0081 / 0.030 / 0.037, 9 changed; 174 tokens/s; outside on decisions changed | **outside limits** (Arc Pro B70); 0.0081 / 0.027 / 0.035, 7 changed; 11,852 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0077 / 0.034 / 0.043, 4 changed; 12,820 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0081 / 0.030 / 0.038, 6 changed; 19,051 tokens/s; outside on decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0083 / 0.035 / 0.038, 7 changed; 5,707 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0081 / 0.033 / 0.043, 6 changed; 5,280 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0081 / 0.037 / 0.044, 6 changed; 6,414 tokens/s; outside on decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0382 / 0.146 / 0.174, 29 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0111 / 0.042 / 0.062, 10 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0939 / 0.275 / 0.396, 55 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0221 mean, 0.084 largest, 8 changed (the Arc Pro B70 on the same answers: 0.0242 mean, 0.111 largest, 4 changed; CPU against card: 0.0263 mean, 0.139 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0228 / 0.086 / 0.111, 13 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0209 mean, 0.109 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0222 mean, 0.105 largest, 3 changed; CPU against card: 0.0249 mean, 0.103 largest, 7 changed) | **outside limits** (Arc Pro B70); 0.0232 / 0.090 / 0.105, 16 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0221 mean, 0.091 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0245 mean, 0.098 largest, 5 changed; CPU against card: 0.0238 mean, 0.150 largest, 7 changed) | **outside limits** (Arc Pro B70); 0.0240 / 0.089 / 0.099, 16 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0314 / 0.129 / 0.196, 24 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0209 mean, 0.073 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0210 mean, 0.086 largest, 3 changed; CPU against card: 0.0258 mean, 0.099 largest, 7 changed) | **outside limits** (Arc Pro B70); 0.0216 / 0.082 / 0.087, 13 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0514 / 0.180 / 0.216, 37 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:intern-decision-2b -->

### Intern-Decision-0.8B: which builds run where

<!-- builds:intern-decision-0.8b -->
Evaluated on 87 held-out real requests, 264 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **outside limits** (EPYC 7532, 16 threads); 0.0129 / 0.043 / 0.054, 9 changed; 352 tokens/s; outside on mean, decisions changed | **outside limits** (Arc Pro B70); 0.0120 / 0.039 / 0.039, 6 changed; 15,295 tokens/s; outside on mean, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0113 / 0.040 / 0.044, 6 changed; 15,350 tokens/s; outside on mean, decisions changed | **outside limits** (RTX 4090); 0.0115 / 0.039 / 0.042, 5 changed; 23,373 tokens/s; outside on mean, decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0118 / 0.045 / 0.050, 7 changed; 7,614 tokens/s; outside on mean, decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0110 / 0.038 / 0.064, 5 changed; 6,336 tokens/s; outside on mean, decisions changed | **outside limits** (RTX 4090); 0.0125 / 0.044 / 0.051, 8 changed; 8,341 tokens/s; outside on mean, decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w8a8e (equalised)** | **outside limits** (EPYC 7532, 16 threads); 0.0086 / 0.033 / 0.038, 8 changed; 265 tokens/s; outside on decisions changed | **outside limits** (Arc Pro B70); 0.0096 / 0.036 / 0.040, 8 changed; 15,292 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0096 / 0.030 / 0.031, 8 changed; 15,346 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0082 / 0.031 / 0.042, 5 changed; 23,737 tokens/s; outside on decisions changed | native, untested by us | **outside limits** (Arc Pro B70); 0.0081 / 0.033 / 0.040, 6 changed; 7,580 tokens/s; outside on decisions changed | **outside limits** (Radeon AI PRO R9700); 0.0094 / 0.034 / 0.042, 4 changed; 6,331 tokens/s; outside on decisions changed | **outside limits** (RTX 4090); 0.0093 / 0.032 / 0.037, 5 changed; 8,345 tokens/s; outside on decisions changed | built; no real model has run on Metal yet | built, not run here |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0431 / 0.135 / 0.204, 20 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0155 / 0.048 / 0.063, 7 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 156 of 156 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.1190 / 0.320 / 0.360, 83 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0217 mean, 0.100 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0226 mean, 0.068 largest, 7 changed; CPU against card: 0.0293 mean, 0.086 largest, 5 changed) | **outside limits** (Arc Pro B70); 0.0218 / 0.079 / 0.094, 16 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0234 mean, 0.098 largest, 9 changed (the Arc Pro B70 on the same answers: 0.0194 mean, 0.078 largest, 9 changed; CPU against card: 0.0267 mean, 0.083 largest, 6 changed) | **outside limits** (Arc Pro B70); 0.0199 / 0.066 / 0.078, 14 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0279 mean, 0.132 largest, 3 changed (the Arc Pro B70 on the same answers: 0.0297 mean, 0.101 largest, 5 changed; CPU against card: 0.0241 mean, 0.087 largest, 4 changed) | **outside limits** (Arc Pro B70); 0.0267 / 0.084 / 0.101, 17 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0300 / 0.092 / 0.113, 15 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 121 answers of the 32 shortest requests against float32: 0.0214 mean, 0.110 largest, 6 changed (the Arc Pro B70 on the same answers: 0.0231 mean, 0.074 largest, 7 changed; CPU against card: 0.0304 mean, 0.106 largest, 11 changed) | **outside limits** (Arc Pro B70); 0.0231 / 0.079 / 0.088, 19 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right, stage by stage, in whole blocks and as a graph; the answers were judged on the card | **outside limits** (Arc Pro B70); 0.0548 / 0.148 / 0.165, 51 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:intern-decision-0.8b -->
