---
name: glint-add-model
description: >
  Add support for a new decision model to the Glint Decision Server (gds): a Hugging Face release
  that answers typed questions (noul / choice / score) over a state instead of generating text.
  Covers the whole job in order: read the release and its licence, decide whether it fits an
  existing model family or needs a new one, port the prompt token for token, build the layer graph
  on the backend ABI (extending the ABI append-only when the model needs an operation no backend
  has), develop each new operation on every supported architecture (CPU, Intel SYCL, AMD HIP,
  NVIDIA CUDA, Vulkan, Metal), convert the weights to every number format (8-bit and 4-bit integer,
  FP8, MXFP8, MXFP4, NVFP4; each calibrated, never rounded), and run the test procedure that proves
  each build on each backend and card. A model is accepted only when every format is supported on
  every hardware backend. Use when asked to "add a model to glint", "support <model> in
  gds", "port <decision model> to glint", "add a model family", to convert a model to another build
  type, to bring a family up on another backend, or to test a build across the backends.
---

# Adding a model to Glint

Glint serves decision models through one contract (`POST /v1/systemone`). The server core knows
nothing about any one model. Everything a model decides for itself sits behind the `Family` trait
in `src/family/mod.rs`: how a request becomes tokens, what graph runs on the device, how answers
are read. Device backends are shared libraries behind one C ABI, `kernels/glint_backend.h`.

The table lists the families that differ in shape; read the closest one before writing anything
(`src/family/mod.rs` lists them all):

| Family | Model | Shape | Read |
|---|---|---|---|
| `d1` | LiquidAI d1 / LFM3 | non-causal convolution + set-attention trunk, answers from vocabulary logits | `src/family/d1/`, `calib/*.py` |
| `decider4b` | roudone/Decider-4B | causal Qwen3.5 trunk (gated delta net + gated attention), pointer-head read-out | `src/family/decider4b/`, `calib/decider4b/`, `docs/decider4b.md` |
| `sensenova`, `pplx` | sensenova/SenseNova-Decision-4B, perplexity-ai/pplx-decider-flash-v1.3 | the same trunk with two-way attention, read by a separate class head | `src/family/qwen35/`, `src/family/pplx/`, `docs/qwen35.md` |
| `lfm2` | LiquidAI/d1-3B | causal LFM2.5 convolutions and attention, d1's question text, a request as one branched sequence | `src/family/lfm2/`, `calib/lfm2/`, `docs/lfm2.md` |
| `nemotron` | nvidia/NVIDIA-Nemotron-3.5-Decision-8B | Ministral-3 trunk read two ways, one sequence a question | `src/family/nemotron/`, `calib/nemotron/`, `docs/nemotron.md` |
| `laya` | convaiinnovations/laya | ModernBERT encoder, a biased transformer head, scorer at each option's mask; nothing shared between questions | `src/family/laya/`, `calib/laya/`, `docs/laya.md` |

`docs/decider4b.md` is the record of the second family being added and is the template for the
document this job ends with.

Three reference files hold the detail. Read each before the step that uses it:

| File | Read before |
|---|---|
| `references/backends.md` | step 4 (an operation no backend has) and step 8: what each architecture is, how to build, run and extend it |
| `references/builds.md` | step 5: every build type, how to convert to it, which backend can run it |
| `references/testing.md` | steps 6 to 8: every test, its command, what passing means, and the order to run them |

## Acceptance: all hardware, all number formats

**A model is not accepted into Glint until it is supported on every hardware backend in every
number format.** Until then it is "in progress": it may sit on a branch or on `main` marked so, but
it is not listed as supported, not announced, and its repository on Hugging Face is not presented
as complete.

- **Every backend:** CPU, Intel SYCL, AMD HIP, NVIDIA CUDA, Vulkan (on each vendor) and Metal.
- **Every format:** 8-bit integer; 4-bit integer (the 4 x 4 mix, and 4-bit weights under 8-bit
  activations); FP8; MXFP8; MXFP4; NVFP4.
- **Every format is calibrated.** Each has its own solve from the kept calibration statistics:
  codes and scale multipliers together. Never round, and never convert one format's result into
  another.
- **Supported means:** a calibrated build of that format, served by that backend, bit-exact where
  the format has an exact check, run on the card, and compared with float32 over the whole
  evaluation set with the figures recorded.
- **A 4-bit build keeps its critical sections at 8 bits. That is what the name means.** A file
  called `nvfp4` has attention and the other critical sections in FP8 and the rest in NVFP4; an
  `mxfp4` file likewise, with FP8 (or MXFP8) critical sections; a 4-bit integer file (`int4`) has
  8-bit integer critical sections and 4-bit elsewhere. This is the default 4-bit build of every
  model, and the one the matrix and the card mean by the plain name. The critical sections are
  attention first (NVIDIA's own guidance for dense models), then whatever the per-matrix ablation
  shows the model cannot lose at 4 bits: the read-out head, the first and last layers, the
  matrices next to normalisation. The file's manifest and its card row list exactly which
  matrices are at which width. The same file with every matrix at 4 bits is a separate build with
  `-all` in its name (`nvfp4-all`, `mxfp4-all`, `int4-all`); it is still solved and judged, and
  published under the 10% line.
- **The CPU backend runs every format, with no exception.** It is the reference every device
  kernel is judged against, so it needs a kernel for each format however slow: NVFP4 included,
  weights and activations. A format is not added to any device backend before the CPU has it. On
  the CPU a missing cell is never a hardware limit; it is unfinished work.
- **The only cells that may be anything else** are the ones `docs/builds-matrix.md` records as
  impossible or untestable for the hardware itself, not for the model: a format the hardware has no
  way to run even decoded, and hardware nobody here has (NVFP4's native path needs an NVIDIA
  Blackwell card: there the kernel must compile, and `docs/testing-nvfp4-blackwell.md` must cover
  the model so that a tester can prove it). Where hardware lacks a native type, the decoded path
  counts and must be proven.
- **A calibrated build that scores poorly is still built, served and published.** Full 4-bit is
  the usual case. Accuracy is reported, not used as a gate on existence: the file goes into the
  model's repository with its measured distance from float32 and the share of decisions changed
  stated plainly in the card table and in the matrix ("outside limits: mean ..., ... % changed"),
  never hidden and never described as passing. Do not loosen a limit to make it read better.
  Before settling for a poor figure, do the work: keep the sensitive layers at a wider format and
  publish that mix as well, equalise, change the activation format or the scale layout; record
  every attempt. What is never published is a file that was not calibrated, or one the backend
  computes wrongly (an exact check that fails is a bug, not a quality level).
- **The publishing line is 10% of answers changed.** A calibrated build that changes fewer than
  10% of the evaluation set's answers against float32 is published, whatever its other figures.
  One at 10% or more is not published as it stands: do the rescue work above to bring a mix of it
  under the line, and if nothing does, record the best figure in the card table as "not included:
  ... % changed" and ask the owner. Count answers changed over the whole evaluation set, and state
  the count and the set size beside the percentage. **A build that rides the line is published:**
  if any run of it (CPU, the simulation, or any backend and card) is under 10%, it goes up, and its
  card reports the worst figure seen on any run, not the best.
- **Media is part of the model.** If the release takes pictures, video or audio, the towers are
  served and proven on every backend too.
- **Publishing:** one Hugging Face repository per model, one `.safetensors` file per format, a
  card table generated from the same results as the README matrix. Every calibrated format goes
  up, each with its accuracy, whether inside the limits or not.

Plan for this from step 1: keep the per-layer calibration statistics (every other format is solved
from them), and budget card time for every format, not only the first.

## Rules that hold throughout

- **Never round a weight.** Every integer code comes out of the GPTQ solve against measured
  activation statistics. No rounded file for any purpose, including a quick test.
- **The CPU backend is the oracle.** A new operation is written there first, in plain arithmetic.
  Device backends are judged against it. Nothing is tested on a device before it passes on CPU.
- **The ABI only grows.** New symbols, new bits, a higher feature level. Never change an existing
  symbol or the meaning of an existing bit. A library without the new pieces must still load and
  serve the families it already served; `gds` refuses a family on a backend that lacks what it
  needs, naming the missing piece.
- **Each backend is optimised for its own hardware.** Do not port one backend's kernel to another
  line for line.
- **Model files, calibration data, evaluation requests and answers stay out of the repository.**
  They are derived from real traffic and from model weights. The repository holds code, formats
  and results only. No host names, addresses, ports or machine paths in committed files.
- **Record every measurement** with its configuration where it will be found again (the backend's
  README for results, a ledger outside the repository for raw runs).

## Map the code before you change it

Before the first edit, and again before touching any file outside your own family's folder, read
the call graphs in `docs/codemap/` (listed in `AGENTS.md` at the repository root). They are made by
[cgg](https://github.com/NeuralNotwerk/cgg), a call-graph generator, and the pre-commit hook keeps
them current. A map is faster and more reliable than reading files top to bottom, and it shows who
else calls what you are about to change. For a narrower question, run cgg yourself:

    cgg src -t mermaid --filter 'family::decider4b' -n 1     # one family and its neighbours
    cgg src -t mermaid --filter 'contract|readout' -n 1      # shared code and everything that calls it
    cgg src -t mermaid --filter 'engine::' -n 1              # how a request reaches a family and a device

- Use the mermaid output and a narrow `--filter` with `-n 1` (one hop of neighbours). A graph of
  the whole repository is too large to be useful.
- Map the existing family closest to the new model first: it is the path your code will follow.
- Before changing a shared function, map it and read the callers the graph shows. Every one of
  them belongs to a family that must keep passing its tests.
- cgg resolves static calls. Calls through the `Family`, `Text` and `Loaded` traits and across the
  C ABI into a backend library appear as trait methods or not at all; follow those by name.

## Working habits that this job punishes you for skipping

- **Read before you write.** Read the release's own code for a part (renderer, model, read-out)
  to the end before drafting that part. A draft written from the model card gets rewritten.
- **Keep the paperwork current.** `docs/<family>.md`, `tokens_ref.py` and `ref.py` are written in
  steps 1 and 2, before any Rust. They are what the Rust is checked against.
- **Long jobs run detached, with a log and checkpoints.** A calibration pass, a GPTQ solve or an
  evaluation takes from minutes to hours. Start it so it survives your own command limits
  (`setsid nohup <command> > <log> 2>&1 &`), make it write a checkpoint it can resume from, and
  say in the ledger when it should finish.
- **Estimate before you start a long job.** Count what it will process and time a small piece
  first: tokens in the calibration set in THIS model's layout (a model that runs each question as
  its own full sequence multiplies the state by the number of questions), then tokens per second on
  three short requests. Write the estimate in the ledger. If it is more than about three hours,
  shrink the job before starting it, never after: calibration needs coverage, not volume. The
  second family was calibrated on about 330k tokens; choose a subset of the calibration set to a
  token budget of that order (shortest requests first, then a spread of lengths and question
  types, at most a few questions for each long state), and say which requests were used. Time the
  piece on requests like the bulk of the set: short requests with many questions ran at 72 tokens
  per second where long ones had given 120, so an estimate from long requests is too low.
- **Checkpoints must be cheap.** Rewriting many gigabytes of statistics every few requests costs
  more than the work. Checkpoint on a time interval (every 10 to 15 minutes), and never start the
  solve from a partial pass. Keep the finished statistics if there is disk for them: the 4-bit
  and equalised builds are solved from the same pass.
- **Host memory is shared.** Know the peak of the job before it starts, and wait until the free
  memory covers that peak plus what the host must keep. After a shortage, ask for two readings ten
  minutes apart; one good reading is often a neighbour restarting. Run a small guard beside a
  long pass that stops your own process (matched by its full script path, nothing wider) when
  memory runs short, never while a checkpoint is being written, and resume from the checkpoint.
- **Lower the peak instead of waiting for it.** `DQ_STREAM=1` with `calibrate_layers` (the
  Qwen3.5 families, `calib/sensenova/calibrate_layers.py`) takes every sequence through one layer
  before the next, from the mapped bfloat16 release and with the hidden states in a mapped file:
  about 2 to 4 GB of private memory where the whole pass took 29 to 45, the same time, exact continuation
  after any layer. `DQ_STREAM=1` serves `build`, `golden`, `evalq` and `ref` too, bit for bit. Nemotron goes by
  layer anyway; there it maps the hidden states and forms the feed-forward product in place.
  `gds` itself takes its model file's size plus about 0.5 GB of private memory, in any mode.
  Judge a job by its private memory (`Anonymous` in `/proc/PID/smaps_rollup`): resident memory
  counts the mapped files, which the host can take back.
- **Calibrate on a GPU when one is free.** `DQ_DEVICE=cuda` with `DQ_STREAM=1` runs the float pass, the solver, the
  reference and the exact simulation on a CUDA card (Qwen3.5 families and Nemotron; integer builds only, the float
  solver refuses). On d3-mini (4.5B, RTX 4090) the pass took 8 minutes against 3 h 36 min on 16 CPU threads, the
  solve 11 against 33, the reference 4 against 115 and the simulation 14 against 110. The statistics are not equal
  bit for bit: Hessians differ by at most 2e-6 (relative), 0.4% of the codes by a few steps, and the two builds judge
  alike. So golden data must come from the very container it proves, and RECIPE.md names the card, driver and PyTorch.
  This pass does not resume: a stopped one starts over.
- **Or run the unchanged scripts through `calib/gpu.py`** (the Qwen3.5 families, ROCm or CUDA; it needs the whole
  float32 model in GPU memory, so one 32 GB card up to 4.5B). On an R9700 the pass of a 2B went from 4,566 to
  913 seconds, its solve from 1,100 to 237; all steps of a 4.5B take about 50 minutes, a 0.8B's about 15. The first time a family runs
  there, compare its float32 answers with the CPU's on the same requests: they differed by at most 2e-4 and no decision
  changed. A new container, driver or PyTorch is a new first time.
- **Without a container, a ROCm process attaches to every AMD card of the host**, the busy ones too. Give it only its
  own cards: a sandbox with just their device nodes, and check what it opened (`/proc/PID/maps`, `/proc/PID/fd`).
- **Drive a layer-by-layer pass through the release's own entry point**, and hold its last hidden
  states to the whole forward's, bit for bit. Calling the backbone directly skipped one release's
  own encoder and ran it causally; the statistics would have looked normal.
- **Never edit a script a job is running.** The shell reads it as it goes. Write a new file and
  rename it over the old one, and wrap long scripts in a function that ends in `exit`.
  This holds for the small wrapper scripts too: editing one while a step ran turned a finished step into a failed one.
- **A refused command is final.** If a command is denied, or a tool or library is missing, write
  down what is missing and carry on with what you have. Never reach the same end another way (a
  different installer, a download, a wrapper). If the release pins a library version that is not
  installed, compare against the installed one and record the difference.
- **Test the first checkpoint, the resume and every folder on the tiny model.** A pass that never
  made its statistics folder died at its first checkpoint after minutes of work. Kill a tiny run
  once, continue it, and compare the statistics.
- **Commit after every step that passes, and always before a long job.** Reviewed fixes that sit
  uncommitted for hours are lost with the session.
- **Review once, early, and small.** If you want a review of your code, ask for one before the
  long calibration, while its findings can still change the code: one reviewer, a fixed list of
  files, read-only, no builds, no reviewers of its own.
- **Use the waiting time.** While calibration runs: float32 reference answers for a few requests,
  serving the tiny fixture, and the binaries and commands for the device steps.
- **Say where a long job is.** Its progress lines print tokens done, the total and the time left;
  request counts mislead when the long requests come last. When a new pass starts, the old pass's
  "complete" marker is removed first, and a solve refuses statistics from a different pass.
- **Keep the lists of what is not done current** in the family document and the ledger, at every
  step. Record every command exactly as it was run, and how the calibration requests were chosen
  as a rule someone else could apply: both go into the model card and the recipe later.
- **Wait properly.** While a long job runs, do other work that does not depend on it. When there
  is none, check once every few minutes with a single command that sleeps and then reads the end
  of the log (`sleep 280; tail -n 5 <log>`). Do not poll in a tight loop.
- **Shared code is other families' code.** A change to the request contract, the read-out or a
  backend library must leave every existing family's tests and golden checks passing. Run them
  before going on, and say in the family document what you changed outside your own folder.
- **Calibration and evaluation never share a request.** The tiny fixture may use anything; the
  real build is calibrated on the calibration set only.

## Keep up with `main`

Other work lands on `main` while a family is being added: new operations in the ABI, new question
types in the contract, other families. Merge it in; never rebase, never force.

    git add <your paths> && git commit            # your work first, so nothing is lost
    git merge --no-ff main                        # at the start of every working session, and
                                                  # before each device backend step

Resolving conflicts:

- **`main` is published; your branch is not.** Where both sides took the same number (an ABI
  feature bit, an operation bit, a feature level, an enum value), `main` keeps it and yours moves
  to the next free one, in the header, in `src/backend.rs` and in every backend library. Git
  reports a conflict only where both sides edited the same lines: two flags appended in different
  places of the header merge without one and share a bit. `cargo test --test abi_constants`
  fails on that; add every new flag to its list.
- **Keep both sides' additions.** A conflict in a list (feature flags, registry entries, enum
  variants, match arms) almost always wants both entries.
- **A type you changed in shared code may have new users on `main`.** After the merge compiles,
  search for every use of what you changed (`docs/codemap/server-core.mmd`, then `cargo build`)
  and bring the new users along. Prefer the change that leaves `main`'s types alone: put what only
  your family needs in your family's own types.
- **After undoing a change to shared code, search your own family for what used it** and fix
  that; restoring a shared file can break your scripts.
- Merge again just before card work: `main` moves during a long job.
- After every merge, before anything else: `cargo build --release`, `cargo test --release`, the
  golden check of each existing family on CPU, and your own tiny fixture. A merge that passes
  these is committed as its own commit.

**Before any change under `kernels/` reaches `main`, compile every backend**, whichever one you changed:

    scripts/build-all-backends.sh                 # one PASS, FAIL or SKIP line per backend; an error if any failed

The reason: a shared header compiled on three compilers and broke the fourth, and `main` had no CUDA backend
until someone tried to build it. The script compiles the CPU, Rockchip (ARM), CUDA (RTX 40 and Blackwell), HIP, SYCL
and Vulkan backends and needs no card. A FAIL stops the merge, also when only a container is missing. Metal compiles
only on a Mac: run the same script there when one is at hand, and otherwise say in the merge message that Metal was
not compiled. PASS means "compiled": the tests and golden checks above are still needed.

## Step 0: is it a new family or a new build?

A new **build** of an existing family (other bit widths, equalisation, a fine-tune with the same
architecture) needs no Rust: go to step 5 with the family's `calib/` scripts, then steps 6 to 9.

A new **family** is needed when any of these differ from every existing family: the prompt layout,
a layer type, or how answers are read. A fine-tune that changes only weights, temperature or
limits is not a new family; those travel in the model file's manifest (`arch`).

## Step 1: read the release

Work from the release's own code, not its model card.

1. **Licence.** Confirm it allows quantizing and redistributing, and note every notice that must
   be kept (base models included). Stop and report if it does not.
2. **Request to tokens.** Find the code that turns a request into token ids: chat template or
   delimiter tokens, how state, instructions and options are rendered (JSON flattening, number
   formatting), how several questions share a state, what is escaped so caller text cannot forge
   a delimiter, every limit and every refusal.
3. **The trunk.** Layer by layer from the model's config and the reference implementation: norm
   placement (pre or post, any offset on the stored weight), every mixer type, positions (rotary:
   which dimensions), masks (causal or not), activation, final norm.
4. **The read-out.** Where an answer is read (which positions) and how (vocabulary logits of
   chosen tokens, a pointer head, something else), the temperature, how a `score` or `noul`
   becomes a number.
5. **Limits against real traffic.** Run the release's own limits (state length, questions,
   options) over the real requests of each job the model is meant for, and count the refusals. A
   model that refuses most of a job's requests cannot take that job, whatever its accuracy.
6. **Question types.** Which of `noul`, `choice`, `score` it serves, and what else it offers
   that gds does not serve yet (say so in the document; do not half-implement).

Write the findings into `docs/<family>.md` as you go, using `docs/decider4b.md`'s headings.

## Step 2: the float32 reference and the private data

All on CPU, outside the repository:

- The release under its reference implementation in float32 is the truth. Write `ref.py`
  (answers for a request file) and `tokens_ref.py` (the release's own token ids for a request
  file, refusals included) under `calib/<family>/`.
- Gather real requests in the `/v1/systemone` shape: a calibration set (several hundred, covering
  every purpose and the long inputs) and a separate evaluation set that calibration never sees.
  Both are private.
- Write `tiny.py`: a small random model in the release's exact layout. It lets every later step,
  and `gds` itself, run in a minute, and it is what makes model-free tests possible.

## Step 3: the prompt

`src/family/<family>/prompt.rs`, implementing `Text` (`prepare`, `max_tokens`, `limit_tokens`).

- Token for token the release's. The gate is
  `gds tokens --family <family> --release <folder> --requests <file> --expect <tokens_ref dump>`
  on real requests plus synthetic corner cases (`calib/edge_requests.py`): empty state, unicode,
  nested JSON, numbers, delimiter look-alikes, every limit at and one past its edge.
- Two things differ between releases that look alike, so test each against its own code in the
  library versions it pins, never by analogy with another family. Combining marks (Hindi, Thai): what
  transformers does with the tokenizer file depends on its version and on whether the folder names a
  model class. Numbers beyond a 64-bit float (`1e400`): some releases refuse them, others write
  `inf` or `Infinity`. `calib/edge_requests.py` has requests for both.
- Spell out **every** added token of the tokenizer, not only `<|im_end|>`, in every caller field, and
  see which ids come out. A release that neutralises its special tokens often lets the others
  through (`<think>`, `<tool_call>`), and the publisher's server may differ from its package:
  look at both, say in the document which one gds follows. `references/testing.md`, section 2.
- Decide how a request maps to forward passes (`Prepared::sequences`). A non-causal model packs
  questions after the state in sets; a causal one can run the state once and branch every
  question from its end. Keep a way to force the release's own layout, for comparison.
- Refusals are HTTP 400 with an `error` object, as for every family, whatever the release's own
  server does. List deliberate differences from the release in the document.

## Step 4: the graph, and the ABI if it must grow

**On the Qwen3.5 trunk there is no graph to write.** `src/family/qwen35/` runs it for every family;
a family states one `Use` (attention, branches, read-out, taps). See `docs/qwen35.md`. If a layer
really computes something new, add a field to `Use`; five ports that each copied or edited the trunk
cost a day of merging. The same holds for the tokenizer, softmax, Python's `json.dumps` and `repr`
(`src/pyjson.rs`) and the container writer (`calib/qwen35_pack.py`): look for the shared one first.

Otherwise: `src/family/<family>/graph.rs`, implementing `Loaded`, and `mod.rs` implementing `Family`
(`name`, `architectures`, `text`, `load`, `answer_holds`). Register it in `FAMILIES` in
`src/family/mod.rs` and add the manifest cases to the test there.

1. **Split integer from float.** Integer GEMMs carry the weight of the multiply work: the big
   projections. Keep float what is small or sensitive: embeddings, norms, anything inside an
   exponential, recurrences, the read-out. List each GEMM input and its matrices in the document.
2. **Map every operation to the ABI.** For each one, name the existing stage and block that does
   it. Whatever has no match is an ABI addition.
3. **Extending the ABI** (only if needed), in this order:
   - Specify the operation in `kernels/glint_backend.h` under a new feature level: exact
     arithmetic, shapes, what is integer, what is float, masks. Add an op bit, a block kind or a
     feature flag so a backend can say whether it has it.
   - Implement it in `kernels/cpu/glint_cpu.cpp`.
   - Add a case to `tests/backend_conformance.rs` holding it to plain arithmetic on small
     synthetic tensors. This is what every device backend will be held to.
   - Then each device backend, each written for its own hardware, following that backend's
     section of `references/backends.md`. Until a backend has it, `gds` must refuse the family
     there with the missing piece named.
4. **Three levels.** Drive the backend at stages first. Blocks and the whole graph are faster and
   optional per backend; each must give the stages' answers. Add `tests/<family>_graph.rs` on the
   tiny fixture, every level against the stages level, as `tests/qwen35_graph.rs` does.

## Step 5: convert the weights

The 8-bit integer build comes first and must be judged before any other type is attempted. Every other
format is then required, not optional (see "Acceptance"). Keep the calibration statistics: each
format is solved from them.
`references/builds.md` has every build type, its conversion commands and where it can run.

`calib/<family>/`, following `calib/decider4b/` (`calibrate.py`, `build.py`, `pack.py`,
`golden.py`, `evalq.py`). Most of those scripts are generic. The model-specific unit of work is the
adapter they all import (`dq.py` there): loading the release, naming each GEMM input and its
matrices, and the integer forward pass. Write and test that one file first, on the tiny fixture;
the other scripts then need only their paths and names changed. On CPU. Check free memory first and bound the thread count: Hessians
for wide inputs are large.

1. `calibrate.py`: one pass of the calibration requests; per GEMM input the Hessian of the
   rotated activations and sample rows.
2. `build.py`: per input the activation step (MSE search), per matrix GPTQ against the Hessian
   plus the input's quantization noise.
3. `pack.py`: the `d1q` container, with `family` and `arch` in the manifest (architecture,
   temperature, limits), read back and compared with the solved codes.
4. `golden.py`: one request through the integer build, saving inputs, codes and exact int32 sums.
5. `evalq.py`: the integer build's answers over the evaluation set by exact simulation. This is
   the expected-answers file for every backend. The simulation is slow. Where it cannot run the
   whole set, simulate a sample chosen by a written rule and, once golden is exact on the CPU
   backend, judge the whole set with `gds check` against the float32 answers.
   It runs at a few tokens a second on a CPU (131 answers of a 4.5B model: 1 h 50 min on 16 threads). For a model of 2B or
   more, about 60 answers from the shorter requests are enough.

Judge the build against float32 on the evaluation set: mean, 99th percentile and largest
difference, decisions changed, and decisions changed among the answers production acts on.

If the drift is too large, find out where it comes from before changing anything: leave chosen
inputs' activations or weights float and measure (`ablate.py`). Rank causes by what they do to
the **answers**, never by a per-matrix noise figure: on the second family the input with the
worst signal-to-noise was fixed (3 dB better) and the answers did not move, because the drift
came from all the activation quantizers together. The ablation to run first is the cheapest and
most telling one: integer weights with every activation left float. If that alone is close to
float32, the weights are fine and no change to one group of inputs will help; only wider
activations or training with the quantizers in the loop will. Run the ablation before any
rebuild, and before proposing an ABI change to improve accuracy. Weights are rarely the cause at
8 bits; accumulated activation noise over a deep trunk usually is. Channel equalisation folded
into the existing tensors and re-solved (`eq.py`, the `w8a8e` build) cuts it without an ABI
change. Also measure how often the float32 model itself sits near the decision threshold: a model
that is undecided on many prompts will change decisions under any 8-bit build, and no arithmetic
fixes that.

The other types (equalised 8-bit, mixed 4-bit, full 4-bit, 4-bit weights under 8-bit activations, the
small floats) come after the 8-bit build has been judged, each calibrated, each judged on the whole
evaluation set. A build outside the limits is published with its figures, as "Acceptance" says. Never
published: an uncalibrated file, and one whose products a backend gets wrong.

## Step 6: prove it on the CPU backend

    cargo build --release && make -C kernels/cpu && cargo test --release
    gds check --backend cpu --model <file> --release <folder> --golden <golden>
    gds check --backend cpu --model <file> --release <folder> \
              --requests <evaluation set> --expect <evalq answers> --out <answers>

- `--golden` is the hard gate: every integer sum bit for bit, and the quantizer. Run it at each
  level (`--level stages|blocks|graph`).
- If the family has a second request layout (branched and one row per question), the two must
  give identical answers on CPU.
- Serve it and send one request of each question type.

## Step 7: the answer holds

Two correct runs of the same file differ (float order, float16 against float32). Measure that
distance for this family: CPU against the Python simulation. Set `Family::answer_holds` to about
twice it. Do not inherit another family's holds, and do not loosen holds to make a backend pass.
Once the cards have run, check the figure against the distances between backends on the same
requests: if two correct backends sit further apart than the CPU and the simulation do, the
family's distance is the larger one, and the holds follow it.

Look for rules in the release that jump. `h2o` moves every yes/no answer less than 0.801 sure to 0.801 or 0.199: a
near tie that crosses 0.5 shows as a difference of 0.602 between two correct runs, and all the smaller differences
under the rule vanish from the mean. Say so beside the figures, and count how many answers sit on the rule.

Look at the release's temperatures before reading these figures. A very cold one (`decider` ships
0.05 for yes/no) turns any near-tie into 0 or 1, so the 99th percentile and the largest difference
say nothing of the build; the decisions do not depend on it. Compare such a family on its logits
or at its calibrated temperature as well, and set the holds on the mean and the decisions.

## Step 8: every device backend

`references/testing.md` has the full procedure and the matrix to fill in. Per backend, per card,
one job on a card at a time:

1. `backend_conformance` and the family's graph test (no model needed).
2. `gds check --golden` with the tiny fixture, then with the real file.
3. `gds check --requests --expect` over the whole evaluation set, against the Python answers and
   against float32.
4. Timings as a served build over a fixed request set spanning short to the longest inputs.
   Say what else was running on the card.

Each backend's `run.sh` runs one program on one card in that backend's container; its README
shows the invocations. A model file's manifest names its family; a file packed before that needs
`--family`.

Dry-run **every item** of the card script first, in the same container with the same mounts and
`--backend cpu`: a variable overwritten by a sourced file, a hidden card or a missing `--family`
otherwise costs a second production window. On HIP, `TMPDIR` must be writable.

On a machine whose cards serve production: prepare everything first, hold a card for minutes, not
hours, restart what was stopped and confirm it serves again, and never reset, unbind or
hot-remove a device. Take a production service down only with the owner's agreement.

## Step 9: document and commit

- `docs/<family>.md`: the model, request to tokens, the trunk, the read-out, integer and float
  parts, ABI needs per level, calibration, results, and what is not served.
- `README.md`: the family's row in "Model families", its file in "Converted models". The support matrix comes
  from `docs/results/<model>.json` through `scripts/builds_matrix.py`; never edit it by hand.
- `scripts/codemap.sh` and `AGENTS.md`: a map of the family.
- Each backend's README: its results for this family on each card.
- The module comment in `src/family/mod.rs`.
- Commit by explicit path. Never add model files, calibration or evaluation data, or anything
  derived from real requests.

## Done means

- [ ] Licence read; notices recorded.
- [ ] `gds tokens --expect` passes on real and corner-case requests.
- [ ] `scripts/build-all-backends.sh` has no FAIL, on the tree that goes to `main`; Metal built on a Mac or named as not built.
- [ ] `cargo test --release` passes, including the new conformance cases and the graph test.
- [ ] Every code solved by GPTQ; pack read-back matches.
- [ ] Every new operation implemented and proven on CPU, SYCL, HIP, CUDA, Vulkan and Metal.
- [ ] Every number format (8-bit integer, both 4-bit integer forms, FP8, MXFP8, MXFP4, NVFP4) has
      a calibrated build that runs correctly on every backend, native or decoded, with its accuracy
      against float32 recorded, inside the limits or not. The only other cells are the hardware
      limits recorded in `docs/builds-matrix.md`.
- [ ] Every build attempted is recorded with its verdict, passed or failed, in
      `docs/results/<model>.json`; the README matrix is regenerated and shows no gap for this model.
- [ ] Pictures, video and audio, where the release takes them, proven on every backend.
- [ ] Calibration statistics kept.
- [ ] One staged folder for the model: one file per format, card table, recipe.
- [ ] `gds check --golden` passes on CPU at every level, and on every backend and card claimed.
- [ ] Whole evaluation set judged against float32 and against the Python simulation on each.
- [ ] Family holds set from this family's own measured distance.
- [ ] Served one request of each question type.
- [ ] Results, including failed builds and what is not served, written down.
