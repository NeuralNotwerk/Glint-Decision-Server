# Glint Decision Server

`gds` serves decision models: models that answer typed questions (yes/no,
choice, score) about a piece of text with probabilities and generate no text.
One request is one pass over the input.

Glint runs that pass on the GPU's integer matrix instructions from calibrated
integer weights and activations. The first target is LiquidAI d1-2B on Intel
Arc (Xe2 / Battlemage) through the XMX `dpas` instruction.

**Status (2026-12-26).** `gds` serves `POST /v1/systemone` on the CPU
reference backend, and `gds check` passes the golden integer sums bit for bit.
No GPU backend is wired in yet: the Intel SYCL kernels are being written and
do not yet implement the backend ABI. The CPU backend is both the oracle and
a supported way to serve. See [State of each part](#state-of-each-part).

## Why

Measured on an Arc Pro B50 (70 W, shared with other services):

- llama.cpp's SYCL backend converts the Q8_0 weights to 16-bit float on every
  request and multiplies in float. Its int8 `dpas` kernel is off for inputs
  wider than 80 tokens and is slower when widened.
- A decision request cannot be split, batched or prefix-cached: the model
  reads its input in both directions.
- `dpas` at the instruction limit: int8 x int8 runs at about 1.7-1.9x the
  float16 rate, and int4 x int4 at 2.0x int8. 4-bit weights with 8-bit
  activations run at the int8 rate.
- No existing library emits the int4 x int4 form on Intel.

## What is here

| Path | Contents |
|---|---|
| `src/` | The host (Rust). A generic core: the HTTP server, the `/v1/systemone` contract, backend loading, `gds check`. Model families under `src/family/` supply the prompt, the layer graph and the answer read; `d1` (LiquidAI d1 / LFM3) is the first. No device or vendor code. |
| `kernels/glint_backend.h` | The one C ABI between the host and a device backend, with the reasoning for its shape. |
| `kernels/cpu/` | CPU backend (`libglint_cpu.so`): plain C++, exact integer sums, float32 around them. The device-free oracle, and a supported way to serve: the integer GEMM picks an exact SIMD kernel at run time (AVX2 tested; AVX-512, VNNI and NEON kernels written but never run on such hardware, so each is checked against the scalar kernel when the device opens). |
| `kernels/sycl/` | Intel SYCL kernels. In progress; not yet behind the ABI. |
| `kernels/probe/` | SYCL ESIMD program that checks `dpas` at every precision against a CPU reference and measures its rate. |
| `calib/` | The `d1q` integer format and its calibration: GPTQ-solved codes, one scale per weight row, no zero point, Hadamard-rotated activations. No weight is ever rounded. Also `tokens_ref.py` (the release's own token ids, for `gds tokens --expect`) and `edge_requests.py` (synthetic prompt corner cases). |
| `tests/` | `backend_conformance.rs`: every ABI operation against plain arithmetic on small synthetic tensors, for any backend library. `model_file.rs`: the golden check at every level (ignored unless given a model). |
| `docs/` | Working notes: the calibration ledger, the launch-setting benchmarks and the llama.cpp SYCL review. Not yet tidied for readers outside the original machine. |

## Build and run

    cargo build --release                 # the gds command
    make -C kernels/cpu                   # target/backends/libglint_cpu.so
    cargo test --release                  # needs no model file

    gds backend --backend cpu --backend-dir target/backends
    gds serve --model <file.d1q.safetensors> --release <release folder> \
              --listen <addr:port> --backend cpu --backend-dir target/backends
    gds check --model <file> --release <folder> --golden <golden file>
    gds check --model <file> --release <folder> --requests <requests.jsonl> \
              --expect <answers.jsonl> --out <answers.jsonl>
    gds tokens --release <folder> --requests <requests.jsonl> --expect <reference dump>

`--release` is the model release's folder (`tokenizer.json`, `config.json`,
`tokenizer_config.json`, `calibration.json`). `--backend` is a name
(`libglint_<name>.so` in `--backend-dir`, `$GLINT_BACKEND_DIR`, or beside the
executable) or a path. `--backend-opt "key=value;..."` goes to the backend
unread (the CPU backend takes `threads=N`). `--model` may be given several
times: builds differ by hardware, and the one that suits the device is served.

The API is the one the llama.cpp server gives for this model: the same request
and response JSON with `usage`, HTTP 400 with an `error` object for a bad
request or an over-long input (`--max-tokens`), `GET /health`. Question types
served: `noul`, `choice`, `score`. Not served: multiple choice, the typed
reads (`text`, `number`, `date`, `box`, `boxes`) and media.

## State of each part

| Part | State |
|---|---|
| Prompt and tokens | Token for token the release's on 1,179 real requests (1.45 M tokens) and 14 synthetic corner cases: ids, state length, question groups, answer positions, answer tokens. |
| Integer sums | 142 of 142 GEMMs of the golden request bit-exact on the CPU backend. |
| Answers, CPU backend, 8-bit build | Golden request: answer within 0.003 of the Python run. The 639-request comparison is being run. |
| HTTP server | Serves on the CPU backend; a request whose caller has gone is dropped before or between device calls. |
| SYCL / HIP / CUDA / Metal backends | Not started behind the ABI. Each is to be tuned on its own; only the oracle is shared. |
| Block and whole-forward levels of the ABI | Implemented in the host and in the CPU backend (as the stage operations in order), so a fused backend has a reference at each level. |

## Backends

Glint is meant to run on several kinds of hardware. One model file format
(`d1q`) and one server; each backend is a shared library behind one C ABI
(`kernels/glint_backend.h`) and is optimised on its own, because the hardware
differs. The ABI says what to compute and never how: no tile sizes, packing
or work-group shapes; a backend repacks the weights privately at load.

A backend takes the model at the level it wants: the whole forward pass in
one call, one call per half layer (normalise, quantize, integer multiply,
scale, activation, residual as one unit; attention as one unit), or the
fine-grained stage operations, which are the fallback the CPU reference uses
and the level at which intermediate values are checked. It reports which
weight x activation widths it multiplies natively and how fast, the level and
the build it prefers, and the longest input it takes. The server refuses a
file the backend would have to unpack and, given several files, serves the
one that suits the device. What is shared between backends is only the
correctness oracle: the golden integer sums and the CPU reference.

| Backend | Hardware | Integer matrix path | State |
|---|---|---|---|
| SYCL | Intel Arc (Xe2) | XMX `dpas`: 8-bit, and 4-bit x 4-bit at twice the rate. Measured. | In progress (first backend) |
| ROCm / HIP | AMD Radeon (RDNA 4; RDNA 3 unprobed) | WMMA: 8-bit (`16x16x16`), and 4-bit x 4-bit (`16x16x32`) at twice the rate. Instruction rate measured on an R9700; no kernel yet. | Planned |
| CUDA | NVIDIA | Tensor cores (`mma.sync`): 8-bit on sm_75 and later; 4-bit x 4-bit at twice the rate on sm_75 to sm_89 (measured on an RTX 4090), documented as removed from sm_90. No kernel yet. | Planned |
| Metal | Apple silicon | Apple states Metal tensor operations support 8-bit and 4-bit integers on recent systems. Exactness and rate to be probed. | Planned |
| Rockchip NPU | RK35xx (RKNN) | 8-bit, through the vendor's graph compiler, not custom kernels. | Later |

Each backend is optimised on its own. The hardware differs in tile shape,
operand packing, memory hierarchy and power limits, so the shared interface
says what to compute and never how: tiling, packing, fusion of steps and
tuning belong to the backend, and a model may be calibrated to a different
mix of bit widths for each hardware family. Only the correctness oracle is
shared.

Every "to be probed" entry gets the same treatment the SYCL backend had: a
small program that checks each precision against a CPU reference and measures
its rate on the real device, before any kernel is written.

## Plan

1. Rust server speaking `POST /v1/systemone` (the decision API), with the
   SYCL kernels behind a small C ABI.
2. 8-bit weights and activations first: it matches the float model's answers.
3. Mixed 8-bit / 4-bit by layer. Fully 4-bit post-training calibration lost
   too much accuracy on real traffic (50 of 449 production decisions changed);
   it needs training with the quantizers in the loop.

## Results so far (639 real requests, against the 32-bit float model)

| Build | Mean answer shift | Decisions changed (of 449) |
|---|---|---|
| llama.cpp Q8_0 | 0.003 | 2 |
| d1q 8-bit weights, 8-bit activations | 0.005 | 1 |
| d1q mixed: 8-bit, with layers 16-23 conv and feed-forward at 4-bit x 4-bit (30% of the multiply work) | 0.012 | 6 |
| d1q 4-bit weights, 8-bit activations | 0.024 | 9 |
| d1q mixed: 4-bit x 4-bit, with layers 0-7 and the attention projections at 8-bit (61% at 4-bit x 4-bit) | 0.026 | 18 |
| d1q 4-bit weights, 4-bit activations | 0.077 | 50 |

These were computed on CPU from the integer codes (the Python simulation).
Nothing has run on the card yet.

## Data

Calibration and evaluation sets are built from real traffic and are not part
of this repository.

## Licence

Apache-2.0. Model weights keep their own licences.
