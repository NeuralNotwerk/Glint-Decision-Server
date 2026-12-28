# Test procedure

Run the tests in this order. Each one is cheaper than the next and catches a different mistake.
Do not skip ahead: a failure found late costs a card window.

| # | Test | Needs | Catches |
|---|---|---|---|
| 1 | `cargo test --release` | nothing | host logic, the CPU backend's operations, the family's graph on a synthetic container |
| 2 | `gds tokens --expect` | the release | any prompt difference from the release's own code |
| 3 | `backend_conformance` on the device | a card | a wrong operation in a backend |
| 4 | the family's graph test on the device | a card | a block or graph level that disagrees with the stages |
| 5 | `gds check --golden`, tiny fixture | a card, the tiny files | wiring, at every level, in a minute |
| 6 | `gds check --golden`, real file | a card, the model | any integer sum or quantizer difference on the real shapes |
| 7 | `gds check --requests --expect` | a card, the evaluation set | answer drift: float precision, order, a subtle float bug |
| 8 | served timing | a card | speed, memory, behaviour as a server |

## 1. Model-free tests

    cargo build --release
    make -C kernels/cpu
    cargo test --release

`tests/backend_conformance.rs` holds every ABI operation to plain arithmetic on small synthetic
tensors. `tests/<family>_graph.rs` runs the family's graph on a synthetic container, every level
against the stages level.

## 2. Tokens

    gds tokens --family <family> --release <folder> --requests <requests.jsonl> \
               --expect <dump from calib/<family>/tokens_ref.py>

Real requests plus the synthetic corner cases. Ids, state length, question groups, answer
positions and refusals must all match.

**Control tokens in caller text.** Include requests that spell out every added token of the release
in every field a caller fills, JSON keys included (`calib/d3/control.py` writes such a set), and
near misses. Then:

- Count the ids, do not only compare: a token's id may appear as often as the template puts it
  there and no more. Matching the release proves equality, not safety.
- "Special" is not "added". `encode_special_tokens` of the tokenizers library, and
  `all_special_tokens` in transformers, leave out tokens that are not marked special (`<think>`).
  `Tokenizer::encode_as_text` (`src/family/qwen35/tokenizer.rs`) matches none of them.
- Look for a newer server of the same publisher. If its prompt code can be imported without
  weights, use it as a second reference (`calib/d3/tokens_server.py`); if not, derive the rule by
  reading and say so. A change of rule must leave requests without such strings identical.

## 3 and 4. A device backend against plain arithmetic

Inside the backend's container (CUDA has `conf.sh` for this):

    GLINT_TEST_BACKEND=<path to libglint_x.so> [GLINT_TEST_BACKEND_OPT="k=v;k=v"] \
        cargo test --release --test backend_conformance
    GLINT_TEST_BACKEND=<...> cargo test --release --test <family>_graph

Run conformance again with the 4-bit pair listed first (`w4a4=1`) on a backend that has it.

## 5 and 6. The golden check (the hard gate)

    gds check --backend <name> --backend-dir <dir> [--backend-opt "..."] \
              --model <file> --release <folder> --golden <golden file> [--level stages|blocks|graph]

Passing means every integer sum of the golden request is bit for bit the simulation's, and the
quantizer's codes differ only at ties (a fraction of a percent, by one step). Anything else is a
bug; there is no tolerance to adjust. Run it at each level the backend has.

**Float products** (`fp8`, `mxfp4`, ...) have no integer sum. Their golden file holds the exact output (summed in float64), and a
backend is held to 1e-5 of each output's size where it writes float32 and 2e-3 where it writes float16. The CPU reference
measures under 3e-7. The quantizer's codes are held as the integer ones are: at most 2% differ, by one neighbouring value.

The integer sums are the gate. The check also compares each GEMM input's codes between the run
and the golden file; in a deep model that comparison is only meaningful for the first few layers,
because float differences between two correct runs decorrelate the codes after that. Do not read
a late-layer code difference as a failure when the sums pass.

**What the golden check does not see.** It feeds each product the golden file's own input, so it
proves the integer products and the quantizer, and nothing between them: a wrong attention mask,
recurrence or norm passes it. Those are proven by the conformance test of the operation (section
3) and show in the answers (section 7). A new mask or operation therefore needs a conformance
case that tells it apart from its nearest neighbour (full attention from causal, say), with data
scaled so the difference is visible at the backend's own first precision and float width: a
backend that lists 4-bit first, or keeps float16 buffers, gets different test tensors, and an
absolute threshold tuned on the CPU backend fails there for no fault of the backend.

**Look between the layers.** "N of N bit-exact" says nothing about the float path from one product
to the next, so look at it on its own:

    GLINT_CHECK_VERBOSE=1 gds check ... --golden <golden file> --level stages

prints, for every GEMM input in the order of the pass, the share of codes the run itself produced
that differ from the golden pass. Read that column from the top: at the first input it must be zero or a handful
of ties, and it must grow slowly with depth. A jump at one input names the layer, and which half of
it, where the fault is (rotary embedding, mask, norm, gate, residual); a wrong path shows tens of
percent there from the first layer that uses it. Do this on the CPU backend before any card: later
layers decorrelate even between two correct runs.

`tests/model_file.rs` does the same at every level from `cargo test` when given a model:

    GLINT_TEST_MODEL=<file> GLINT_TEST_RELEASE=<folder> ... cargo test --release --test model_file -- --ignored

A tiny random model is a test of sums, levels and code paths, not of answers. At 4 bits its answers
can move by 0.9 on a card that works in float16 with every integer sum exact. Before calling that a
kernel fault, run the control: the Python simulation with its GEMM inputs and outputs rounded to
float16 moves them as far.

**The noise floor by perturbation.** The other control needs no second backend: run the Python
simulation against itself with a relative disturbance of 1e-7 (about one float32 step) on the
output of the embedding, and again on the output of every norm. That is the distance two correct
float32 implementations may show on this file.

- `GLINT_NOISE=1e-7 evalq.py ...` disturbs every GEMM input by that relative amount, for integer and float builds alike. Use it
  where the disturbance need not be at the norms.
- Run it for **each width separately**: 8-bit passing says nothing about 4-bit. Print the same
  figures as `gds check` (mean, 99th percentile, largest, decisions changed) on the same requests.
- `gds` at the control's distance: the fixture cannot judge the answers; say so and rely on the
  sums, the conformance cases and the per-layer view. `gds` clearly above it: repeat at 1e-6. If
  `gds` lies between the two, it is float noise entering at many places; above both, look for a
  fault.
- Seen so far on small random models, mean of `gds` / control at every norm at 1e-7 / at 1e-6:
  lfm2 4-bit 0.038 / 0.029 / 0.057, d1-Omni 4-bit 0.0111 / 0.0080 / 0.0158, laya w4a8 0.0021 /
  0.0019 / not run.
- **A half-precision backend (SYCL, HIP, CUDA) has a floor of its own.** Disturb by 3e-4 (fp16
  rounding) at every norm and compare the card with that. Seen on SYCL, mean of card / control:
  lfm2 w8a8 0.0154 / 0.0159, w4a4 0.209 / 0.264, laya w8a8 0.0038 / 0.0037, w4a4 0.035 / 0.039.
- Float builds have the same floor: laya's fixture in `mxfp4`, 565 answers, `gds` against the simulation mean 0.0055, 7.3% of decisions
  changed; the simulation against itself with `GLINT_NOISE=1e-7` 0.0051 and 6.7%, with 1e-6 0.0077 and 8.5%. The products were within 1e-7.
- A calibrated model has margins a random one lacks. The control explains a fixture; it never
  excuses a real build that misses its holds.

**An encoder is judged on identical input.** When a media encoder (`gds vision`) misses its hold,
separate it from its feature extractor before looking for a fault: write what `gds` fed it
(`gds vision --out`) and run the release's encoder on exactly that. For d1-Omni's audio the pure tones
missed 1e-3 by a factor of eleven end to end and were within 5e-6 on the same frames: a logarithm shows the
reference's own float32 noise in empty bands. Redo the reference's extractor in float64 to say so
with a number, and judge the extractor only where its reference means something.

**A device kernel without its card.** A Vulkan library runs on Mesa's llvmpipe, a software device,
in a container with no card attached (`VK_ICD_FILENAMES=.../lvp_icd.json`, `--backend-opt cpu=1`): the
conformance cases and even a real encoder. Plain CUDA-dialect kernels (one thread a value, no shared
memory) run as C++ with `blockIdx`, `blockDim` and `threadIdx` as variables. Neither replaces the card: dispatch,
half precision, limits and speed are proven there only.

## 7. Answers over the evaluation set

    gds check --backend <name> ... --model <file> --release <folder> \
              --requests <evaluation requests.jsonl> --expect <answers.jsonl> --out <answers.jsonl>

- Run the whole set, not a sample, before claiming a backend. `--sample N` is for a quick look.
- `--expect` the build's own integer simulation (the backend should match it closely), then
  again the float32 answers (how far the build is from the model). `--out` keeps the answers, so
  the second comparison reuses them and needs no card. Each answer carries its model file's hash: a file with
  another build's answers is refused, so give every build its own, and remove it when you make the build again.
- It reports mean, 99th percentile and largest difference, and decisions changed, against the
  family's holds. Read the largest differences by hand once: a single answer far out is a bug
  until explained.
- Compare backends with each other too. Two backends on one card that disagree more than either
  does with the simulation point at one of them.
- With a yes/no temperature far below 1, read the comparison at the calibrated temperature or on
  logits too (`calib/decider/retemper.py` writes a copy of the file with only that number
  changed). Near-ties fill the tail otherwise.
- If real traffic lacks a question type, check it with invented requests
  (`calib/score_requests.py`), and report them on a row of their own.
- The distance between two correct backends on the same file is the build's noise floor. If the
  build is no further from float32 than two backends are from each other, there is no backend or
  solve error left to chase in it; say so, and say what it means at a 0.5 threshold.
- A family that runs one whole sequence per question pays for the state once per question. Count
  the evaluation set in tokens, not requests; if the CPU cannot run all of it in the time you
  have, select a held-out subset by a written rule (kept with the ledger), run the CPU and every
  card on that same subset, and say how large it was.

## 8. As a server

    <backend>/serve.sh ...          # or gds serve --model ... --release ... --listen <addr:port>

- One request of each question type; an over-long request (HTTP 400 with an `error` object); a
  request whose caller disconnects.
- Timing over a fixed set of real requests from the shortest to the longest inputs, the minimum
  of several rounds, as the client sees it. Compare builds by serving each twice, alternating.
  No short synthetic prompts.
- Card memory at rest and at the longest request.
- Write down what else was using the card. A timing taken beside another service is not clean.

## The matrix to fill in

Per build whose products are right on the CPU, per backend, per card. A build outside the accuracy limits is run on
every backend like any other (`SKILL.md`, "Acceptance"):

| | golden | answers vs simulation | answers vs float32 | timing |
|---|---|---|---|---|
| CPU | | | | |
| SYCL, each Intel card | | | | |
| HIP, each AMD card | | | | |
| CUDA, each NVIDIA card | | | | |
| Vulkan, one card of each vendor | | | | |
| Metal | | | | |

A cell is either a result or a stated reason it is empty.

## When a set misses its hold by one or two answers

A small set (under 200 answers) cannot tell 1.5% changed from 3%. List the changed decisions of every
run with the float model's distance from its boundary (0.5 of a yes/no, 0.5 of the cumulative
probability of a score, the lead of a choice). The same few near ties on every backend is the model's
own indecision: report it as that, with the number over the hold, and leave the hold alone. A clear
float answer that changes is a fault to find. `calib/wide_requests.py` and `calib/score_requests.py`
make questions of 11 or more options and scores for traffic that has none; write a choice's options as
`{name: null}`, since some releases refuse a list.

## Working on cards that serve production

- Prepare everything first: binaries built, command lines dry, files in place.
- One job on a card at a time. Hold a card for minutes.
- Stop only what the owner agreed to, restart it yourself, and confirm it serves again.
- Leave power, fan and clock settings alone. Never reset, unbind or hot-remove a device.
- Watch the kernel log for device errors during and after a run; stop on the first one.
- Remove test containers when done.
- A test container mounts the repository read-only. The family graph tests write a small model
  under `target/test-models`: mount that one folder writable, or the test fails before it reaches
  the backend.
- Rerun the conformance test on every card after its last edit. An assertion added while the
  cards were being visited has only been run on the cards visited after it.

## When something fails

| Symptom | Look at |
|---|---|
| Golden fails at stages | the operation itself: run conformance, then compare that stage's output with the CPU backend's |
| Golden passes at stages, fails at blocks or graph | the fused path: scratch reuse, the order of norm and residual, a mask restart |
| Golden passes, answers drift evenly | float precision; try the backend's float32 option where it has one |
| Golden passes, a few answers far out | long inputs or many options: an overflow, a buffer limit, a branch restart |
| Everything passes on CPU and fails on every device the same way | the build or the expected answers, not the kernels |
| A build is outside the limits on every backend including CPU | the build. Record its figures; it is published with them |
| HIP: `tensor_upload: copy to device: invalid argument` on the first tensor | `TMPDIR` is not writable in the container |
| A comparison of your own says every `score` answer changed | some families (d3) return the expected level, a fraction, as `score`: compare the most probable level, as `gds check` does |
| "no device visible" in a container that has the card | an empty `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` from a sourced environment file |

## Edge cases the token and graph checks must include

- Integers beyond 64 bits and `-0` in a JSON state or criteria: the release's Python prints them
  exactly; a host that turns them into floats gives different tokens.
- Text with combining marks (Hindi, Thai, vocalised Arabic): transformers versions differ in whether they follow
  the split pattern in `tokenizer.json` or build their own. Dump the reference under the version the release pins.
- Non-finite logits: if the release raises an error, the family refuses the request too.
- A single-chain family (every question its own sequence) must not require the branching feature:
  run its checks once with the CPU backend's `report=chains` option, which hides it.
- A mask the family never sends (a non-empty state, more than one group) is refused by its graph
  code, not silently treated as the case it does send.
