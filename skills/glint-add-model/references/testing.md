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

`tests/model_file.rs` does the same at every level from `cargo test` when given a model:

    GLINT_TEST_MODEL=<file> GLINT_TEST_RELEASE=<folder> ... cargo test --release --test model_file -- --ignored

A tiny random model is a test of sums, levels and code paths, not of answers. At 4 bits its answers
can move by 0.9 on a card that works in float16 with every integer sum exact. Before calling that a
kernel fault, run the control: the Python simulation with its GEMM inputs and outputs rounded to
float16 moves them as far.

## 7. Answers over the evaluation set

    gds check --backend <name> ... --model <file> --release <folder> \
              --requests <evaluation requests.jsonl> --expect <answers.jsonl> --out <answers.jsonl>

- Run the whole set, not a sample, before claiming a backend. `--sample N` is for a quick look.
- `--expect` the build's own integer simulation (the backend should match it closely), then
  again the float32 answers (how far the build is from the model). `--out` keeps the answers, so
  the second comparison reuses them and needs no card.
- It reports mean, 99th percentile and largest difference, and decisions changed, against the
  family's holds. Read the largest differences by hand once: a single answer far out is a bug
  until explained.
- Compare backends with each other too. Two backends on one card that disagree more than either
  does with the simulation point at one of them.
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

Per build that passed on CPU, per backend, per card:

| | golden | answers vs simulation | answers vs float32 | timing |
|---|---|---|---|---|
| CPU | | | | |
| SYCL, each Intel card | | | | |
| HIP, each AMD card | | | | |
| CUDA, each NVIDIA card | | | | |
| Vulkan, one card of each vendor | | | | |

A cell is either a result or a stated reason it is empty.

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
| A build fails accuracy on every backend including CPU | the build. Record it as failed |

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

