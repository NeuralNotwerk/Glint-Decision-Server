# Why Glint is built the way it is

## Why a dedicated server

Decision inference has a different shape from text generation, and general LLM servers are built for generation.

- **One pass, no decoding.** There is no token loop, so sampling, key-value caches and speculative decoding do nothing. The
  whole cost is one forward pass, and most of that is matrix products.
- **No prefix cache.** Many decision models read their input in both directions, so a saved prefix is never valid and a request
  cannot be split or resumed.
- **Short and long requests mix badly.** A request cannot be interrupted, so a 10,000-token read blocks a 50-token gate behind
  it. Glint, too, runs one request at a time; scheduling short ones against long ones is not written.
- **The answer is a probability, so accuracy has a precise meaning.** A quantized build can be judged by how far each
  probability moves and how many real decisions flip at the thresholds in use.

What we measured with a general server on an Intel Arc Pro B50 (`llamacpp-sycl-review.md`, `bench-ledger.md`):

- llama.cpp's SYCL backend converts the 8-bit weights to 16-bit float on every request and multiplies in float. Its integer
  kernel is off for inputs wider than 80 tokens and is slower when widened.
- The card's integer matrix instruction runs 8-bit x 8-bit at about 1.7 to 1.9 times the float16 rate, and 4-bit x 4-bit at twice
  that. The same 2x for 4-bit x 4-bit was measured at the instruction level on an AMD R9700 and an NVIDIA RTX 4090.
- We found no library that emits the 4-bit x 4-bit form on Intel.

## Goals

1. **Run the forward pass on the device's matrix hardware, in the format of the file.** For the integer builds, weights *and*
   activations are integers, multiplied by the native integer matrix instruction with exact 32-bit sums. For the small-float builds
   both sides are small floats, multiplied natively where the hardware has the format.
2. **Calibrated, never rounded.** Every quantized weight is solved against measured activations (GPTQ), in every format,
   8-bit included. A build is judged on held-out real requests: how far probabilities move, and how many decisions flip.
3. **Every backend, each tuned on its own.** Intel (SYCL), AMD (HIP), NVIDIA (CUDA), Vulkan, Apple (Metal) and CPUs, later Rockchip
   NPUs. The hardware differs, so nothing about tiling or packing is shared.
4. **Many models.** Nothing in the server is specific to one model. A model family supplies its prompt format, layer graph and
   answer read; the model file's manifest names the family.
5. **One exact oracle.** A plain CPU implementation defines the right answer for every operation. Every backend must reproduce
   its integer sums bit for bit before its speed is worth measuring.
6. **Serve like a gate.** Refuse input that is too long with HTTP 400, never truncate it silently.

Not goals: text generation, training, or being a general tensor runtime.

## The parts

- **Host (Rust, `src/`).** The HTTP server, the `/v1/systemone` contract, model loading, backend loading and the checks. It
  holds no device or vendor code.
- **Model families (`src/family/`).** Prompt building, the layer graph and the answer read for one kind of model.
- **Backends (`kernels/`).** Each is a shared library behind one C ABI, `kernels/glint_backend.h`. The ABI says what to compute
  and never how: no tile sizes, packing or work-group shapes. A backend repacks the weights privately at load and reports which
  weight x activation formats it multiplies, and at what relative rate. The server refuses a file the backend cannot run and,
  given several files, serves the one that suits the device.
- **Model files (`d1q`).** A safetensors file with a manifest. For integer builds: signed codes with one scale per weight row and no zero point,
  activations rotated (Hadamard) before quantizing, bit width set per layer. For small floats: codes with optional block scales
  (`builds-matrix.md`). The layout is neutral; a model may be calibrated to a different mix of widths for each kind of hardware.

## The three levels of the interface

A backend takes the model at the level it wants. `gds --level` picks another one, which is how the levels are checked
against each other.

| Level | What one call does | Who has it |
|---|---|---|
| stages | one operation | every backend |
| blocks | one half layer | every backend |
| graph | the whole forward pass | CPU (as the stages in order, a reference for the others), CUDA, Vulkan, Metal; not SYCL or HIP |

The ABI is version 1 and only grows. *Feature levels* are a separate count of appended sections: 2 is the gated delta net, gated attention,
branches and the pointer head; 3 is what vision towers need; 4 is encoder models. A few later functions belong to no level and
are looked up one by one. `codemap/interface.md` lists every function with where each backend defines it.
