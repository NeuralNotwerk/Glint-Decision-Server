# Glint Decision Server

Glint (`gds`) is an inference server for **decision models**: models that answer typed questions about a text or a picture with
calibrated probabilities, and generate no text. You ask "does this passage support this claim?", "which of these four categories
fits?" or "how relevant is this, from 0 to 4?", and get numbers you can threshold, combine and audit.

    POST /v1/systemone
    {
      "state": "The sky is blue on a clear day.",
      "questions": {
        "mentions_color": {
          "type": "noul",
          "instructions": "Does the text mention a color?",
          "criteria": {"false": "No color is mentioned.", "true": "A color is mentioned."}
        }
      }
    }

    {"model": "...", "answers": {"mentions_color": {"type": "noul", "noul": 0.998}},
     "usage": {"input_tokens": 50, "output_tokens": 0}}

The question types are `noul` (yes/no), `choice` (one of several named options) and `score` (an ordinal scale). Several questions
about the same text go in one request. Models that see take pictures in the same request.

Such models work as gates in front of, or in place of, a large language model: routing, verification, filtering, relevance. A gate
has to be much cheaper than the model it guards. So Glint runs the forward pass on the integer or small-float matrix hardware of the
card, from weights that are **calibrated, never rounded**. [Why it is built this way](docs/design.md).

## Status (2026-12-27)

- **Eight models are converted and published** as calibrated 8-bit builds. Each is proven on the CPU and on Intel (SYCL), AMD (HIP),
  NVIDIA (CUDA) and Vulkan cards: every integer product exact, and the answers to held-out real requests compared with the float model's.
- **No model is complete yet.** Our rule is that a model is accepted only when every number format runs on every
  backend ([the rule](#when-a-model-counts-as-supported)). Today that is missing for all of them: most have an 8-bit build only.
- Twelve model families load. Five of them have no published file.
- Nine families read pictures, on the CPU and on every card; one model hears sound.
- The CPU backend is the reference: always right, and slow. The Metal backend has run small random models only.

## Quick start

You need Rust and a C++ compiler. Nothing here needs a model or a graphics card:

    cargo build --release                 # target/release/gds
    make -C kernels/cpu                   # target/backends/libglint_cpu.so (.dylib on macOS; `brew install libomp` for threads)
    cargo test --release
    target/release/gds --help
    target/release/gds backend --backend cpu --backend-dir target/backends      # what this machine can run

To serve a model, download one of the [converted models](#converted-models) and run:

    hf download NeuralNotwerk/d1-2B-Glint-d1q --local-dir d1-2b
    target/release/gds serve --model d1-2b/d1-2b-w8a8.d1q.safetensors --release d1-2b/release \
        --vision d1-2b/d1-2b.vision.safetensors \
        --backend cpu --backend-dir target/backends --listen <addr:port>

For a card, build its backend from `kernels/<name>/` (each has a README) and name it with `--backend`. All commands, options, endpoints,
pictures, video and sound: [docs/serving.md](docs/serving.md).

## Backends

One shared library each, behind one C interface. Speeds and proofs are in each README.

| Backend | Hardware | State |
|---|---|---|
| [SYCL](kernels/sycl/README.md) | Intel Arc (Xe2); run on Arc Pro B50 and B70 | Every published model proven. 4-bit and 8-bit integers natively in every pairing; small floats as float16. |
| [HIP](kernels/hip/README.md) | AMD RDNA 4; run on a Radeon AI PRO R9700. Other generations are refused. | The same. 4-bit weights under 8-bit activations stay packed on the card; FP8 natively, MXFP8 and MXFP4 on the FP8 hardware, NVFP4 as float16. |
| [CUDA](kernels/cuda/README.md) | NVIDIA, compute capability 8.0 to 8.9; run on an RTX 4090 only. Blackwell is compiled for and has never run | The same as HIP, and the whole forward pass in one call. |
| [Vulkan](kernels/vulkan/README.md) | Any card whose driver has Vulkan 1.3 and 8-bit integers; run on the three cards above | Every published model proven in 8 bits; every other format on small models. Mostly 1.4 to 3 times slower than the vendor's own backend. |
| [Metal](kernels/metal/README.md) | Apple silicon; run on one M4 | **Small random models only; no real model yet.** 8-bit, and 4-bit weights under 8-bit activations. Random stacks of a 2B model's size run at about 850 tokens a second. |
| CPU (`kernels/cpu`) | x86-64 and ARM64, Linux and macOS | The reference. Runs every number format. AVX2 and NEON kernels are tested; AVX-512 and VNNI ones have never run on such hardware and are checked against plain code when the device opens. About 250 tokens a second on 16 threads of an EPYC 7532. |
| [Rockchip](kernels/rockchip/README.md) | RK3588 and RK3588S, through the mainline kernel's `rocket` driver; run on one RK3588S board | Matrix products on the NPU, the rest on the CPU in NEON. Every number format; the small floats as float16. Real files run: laya at about 500 tokens a second and d1-2B at about 230, 5 to 7 times what two of its CPU cores do alone in 8 bits. [What the chip can do](docs/rockchip.md). |

## Number formats

Every weight in every format is solved against calibration data (GPTQ). [docs/builds-matrix.md](docs/builds-matrix.md) defines the formats, what each card has
in hardware, and every result.

| Format | Where it runs | State |
|---|---|---|
| int8 (`w8a8`, equalised `w8a8e`) | natively on every backend | **Proven** with eight models; the build to use. |
| int4 x int4 (`int4`: critical sections at int8; `int4-all`: every matrix) | natively on Xe2, RDNA 4 and Ada; as 8-bit products on Blackwell, in Vulkan and on the CPU | **Proven**: a mixed d1-2B is published. All-4-bit d1-2B is far from its float model. |
| int4 weights x int8 (`w4a8`) | natively on Xe2; elsewhere widened in registers | Every sum exact on every card, on small models. The weights stay packed, at half the memory of int8. d1-2B was judged in simulation: outside our limits. |
| FP8, MXFP8 | FP8 natively on RDNA 4 and Ada; elsewhere widened | laya's FP8 build has run on the CPU, SYCL, HIP and CUDA: right products, answers outside our limits. Not run on Metal. |
| MXFP4 | nowhere natively here. RDNA 4 and Ada run it exactly on their FP8 hardware; elsewhere widened | The same; laya's MXFP4 build is further outside. |
| NVFP4 | natively on NVIDIA Blackwell only | **The native kernel is written and compiled, and has never run: we have no Blackwell card** ([can you test it?](docs/testing-nvfp4-blackwell.md)). Decoded everywhere else but on a Mac, where it is written and has not run. laya's NVFP4 build is outside our limits. |

One limit of the hardware to know about: the RTX 4090's FP8 instruction adds with less precision than float32. On laya a few products came out up
to 0.6% off, so Glint multiplies FP8 as float16 there by default, for about a tenth more time
([details](docs/builds-matrix.md#the-rtx-4090-adds-fp8-products-with-less-than-float32s-precision)). Integer builds are not affected.

## When a model counts as supported

The same rule for every model, old or new ([in full](skills/glint-add-model/SKILL.md)):

- A model is accepted only when **every number format is supported on every backend**. A limit of the hardware is the only gap allowed; a kernel
  nobody has written is not one. The CPU backend runs every format, however slowly.
- **Every format is calibrated**, from the same calibration statistics. No weight is rounded, not even at 8 bits.
- A calibrated build that answers poorly is **published all the same, with its figures**, so that you can decide.
- One Hugging Face repository for a model, one safetensors file for each format.

By this rule **no model here is accepted yet**. In this document "proven" speaks of one build on one card, not of a whole model.

## Support matrix

Generated from `docs/results/`. First what each kind of hardware does with a format and how far our kernel is; then, one table to open for
each, every model. What the words mean is below.

<!-- builds:support -->
| Hardware | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| CPU (x86-64, arm64) | native<br>*proven* | widened to int8<br>*proven* | widened to int8<br>*proven* | to float32<br>*proven* | to float32<br>*proven* | to float32<br>*proven* | to float32<br>*proven* |
| AMD RDNA4 (R9700), HIP | native<br>*proven* | widened to int8<br>*proven* | native<br>*proven* | native<br>*proven* | native FP8, scales in software<br>*proven* | to native FP8<br>*proven* | to float16<br>*proven* |
| Intel Xe2 (Arc Pro B50, B70), SYCL | native<br>*proven* | native<br>*proven* | native<br>*proven* | to float16<br>*proven* | to float16<br>*proven* | to float16<br>*proven* | to float16<br>*proven* |
| NVIDIA Ada (RTX 4090), CUDA | native<br>*proven* | widened to int8<br>*proven* | native<br>*proven* | to float16; native as an option, less exact<br>*proven* | to float16, scales in software<br>*proven* | to float16; native FP8 as an option<br>*proven* | to float16<br>*proven* |
| NVIDIA Blackwell (RTX 50), CUDA | native<br>*untested by us* | widened to int8<br>*untested by us* | no instruction: two int8 products<br>*untested by us* | native<br>*untested by us* | native; ours folds the scales into FP8<br>*untested by us* | native; ours goes to native FP8<br>*untested by us* | **native**<br>***native, untested by us*** |
| Vulkan (Xe2, RDNA4, Ada) | native<br>*proven* | widened to int8<br>*proven* | no driver has it: as int8<br>*proven* | native on RDNA4; Xe2 and Ada: to float16<br>*proven* | native FP8 on RDNA4, or to float16<br>*proven* | native FP8 on RDNA4, or to float16<br>*proven* | to float16<br>*proven* |
| Apple M4, Metal | shader arithmetic<br>*proven on tiny models* | shader arithmetic<br>*proven on tiny models* | widened to int8<br>*written, never run on a Mac* | to float16; FP8 and MX types from macOS 27<br>*written, never run on a Mac* | to float16; FP8 and MX types from macOS 27<br>*written, never run on a Mac* | to float16; FP8 and MX types from macOS 27<br>*written, never run on a Mac* | to float16<br>*written, never run on a Mac* |
| Rockchip RK3588, NPU and CPU | native<br>*proven* | widened to int8; to int4 as an option, slower<br>*proven* | widened to int8; native as an option<br>*proven* | to float16<br>*proven* | to float16<br>*proven* | to float16<br>*proven* | to float16<br>*proven* |

<details><summary><b>CPU (x86-64, arm64)</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged | int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged; int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged; int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged | runs, not judged | not built | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: runs, not judged |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), proven | runs, not judged | int4: runs, not judged; int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); runs here | runs, not judged | not built | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: runs, not judged |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | runs, not judged | runs, not judged | not built | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: runs, not judged |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), outside limits (mean 0.011, 0.8% changed) | runs, not judged | int4: runs, not judged; int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); runs here | runs, not judged | runs, not judged | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: runs, not judged |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), proven | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); runs here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), not run here; outside limits (mean 0.011, 2.0% changed) | runs, not judged | int4: runs, not judged; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); runs here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), not run here; outside limits (mean 0.010, 3.0% changed) | runs, not judged | int4: runs, not judged; int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); runs here | runs, not judged | runs, not judged | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); runs here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.041, 9.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), runs, not judged; int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); runs here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.022, 4.6% changed) | outside limits (mean 0.023, 4.4% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.022, 4.4% changed); mxfp4-ffn: outside limits (mean 0.043, 10.1% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.052, 10.1% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.024, 4.2% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.050, 10.6% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); runs here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), proven | runs, not judged | int4: runs, not judged; int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); runs here | runs, not judged | runs, not judged | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); runs here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), proven | runs, not judged | int4: runs, not judged; int4-all: runs, not judged | runs, not judged | runs, not judged | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: runs, not judged |
| LemonDecider (4.54B) | runs, not judged | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | runs, not judged | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); runs here | runs, not judged | not built | mxfp4: runs, not judged; mxfp4-ffn: runs, not judged | nvfp4: runs, not judged; nvfp4-ffn: runs, not judged |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), runs, not judged | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>AMD RDNA4 (R9700), HIP</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged | int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven; int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.026, 2.3% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.077, 8.0% changed) | not run here | not built | mxfp4: not run here; outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.021, 2.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: not run here; outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), proven | not run here; outside limits (mean 0.030, 3.9% changed) | int4: not run here; outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); not run here | not run here; outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: not run here; outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.030, 3.9% changed) | nvfp4: not run here; outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not run here; outside limits (mean 0.079, 7.6% changed) | not run here; outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: not run here; outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: not run here; outside limits (mean 0.024, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: not run here; outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), proven | not run here; outside limits (mean 0.043, 3.3% changed) | int4: not run here; outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); not run here | not run here; outside limits (mean 0.020, 0.0% changed) | not run here; outside limits (mean 0.018, 1.1% changed) | mxfp4: not run here; outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: not run here; outside limits (mean 0.033, 1.1% changed) | nvfp4: not run here; outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: not run here; outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), proven | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); not run here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), outside limits (mean 0.011, 2.0% changed) | not run here; outside limits (mean 0.055, 6.8% changed) | int4: not run here; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); not run here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), outside limits (mean 0.010, 3.0% changed) | not run here; outside limits (mean 0.043, 7.6% changed) | int4: not run here; outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); not run here | not run here; outside limits (mean 0.022, 6.1% changed) | not run here; outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); not run here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.042, 8.4% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven; int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); runs here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.022, 5.7% changed) | not run here; outside limits (mean 0.023, 4.4% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.023, 5.1% changed); mxfp4-ffn: outside limits (mean 0.040, 8.4% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.054, 9.2% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.025, 4.8% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.049, 9.2% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); runs here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), proven | not run here; outside limits (mean 0.060, 8.9% changed) | int4: not run here; outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); not run here | not run here; outside limits (mean 0.030, 3.5% changed) | not run here; outside limits (mean 0.030, 4.8% changed) | mxfp4: not run here; outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: not run here; outside limits (mean 0.064, 9.9% changed) | nvfp4: not run here; outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); not run here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), proven | not run here; outside limits (mean 0.019, 3.2% changed) | int4: not run here; outside limits (mean 0.019, 3.5% changed); int4-all: not run here; outside limits (mean 0.045, 9.8% changed) | not run here | not run here | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.020, 5.4% changed) | nvfp4: not run here; nvfp4-ffn: not run here; outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | proven | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not run here; outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); not run here | not run here | not built | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.015, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Intel Xe2 (Arc Pro B50, B70), SYCL</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.024, 3.0% changed) | int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven; int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.026, 2.2% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.078, 7.8% changed) | proven | not built | mxfp4: outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: outside limits (mean 0.021, 2.1% changed) | nvfp4: outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), proven | outside limits (mean 0.030, 3.9% changed) | int4: outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); runs here | outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: outside limits (mean 0.030, 3.9% changed) | nvfp4: outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | outside limits (mean 0.079, 7.6% changed) | outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: outside limits (mean 0.024, 3.1% changed) | nvfp4: outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), proven | outside limits (mean 0.043, 3.3% changed) | int4: outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); runs here | outside limits (mean 0.020, 0.0% changed) | outside limits (mean 0.018, 1.1% changed) | mxfp4: outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: outside limits (mean 0.033, 1.1% changed) | nvfp4: outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), outside limits (mean 0.012, 2.2% changed) | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); runs here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), not run here; outside limits (mean 0.011, 2.0% changed) | outside limits (mean 0.055, 6.8% changed) | int4: proven; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); runs here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), outside limits (mean 0.008, 2.2% changed) | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), not run here; outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), not run here; outside limits (mean 0.010, 3.0% changed) | outside limits (mean 0.043, 7.6% changed) | int4: outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); runs here | outside limits (mean 0.022, 6.1% changed) | outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); runs here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.041, 7.9% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven; int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); runs here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.023, 5.1% changed) | outside limits (mean 0.022, 5.7% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.023, 5.1% changed); mxfp4-ffn: outside limits (mean 0.041, 8.6% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.053, 9.9% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.024, 4.4% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.051, 9.9% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); runs here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), outside limits (mean 0.013, 2.2% changed) | outside limits (mean 0.060, 8.9% changed) | int4: outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); runs here | outside limits (mean 0.030, 3.5% changed) | outside limits (mean 0.030, 4.8% changed) | mxfp4: outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: outside limits (mean 0.064, 9.9% changed) | nvfp4: outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); runs here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), proven | outside limits (mean 0.019, 3.2% changed) | int4: outside limits (mean 0.019, 3.5% changed); int4-all: outside limits (mean 0.045, 9.8% changed) | proven | proven | mxfp4: proven; mxfp4-ffn: outside limits (mean 0.020, 5.4% changed) | nvfp4: proven; nvfp4-ffn: outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | proven | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), outside limits (mean 0.005, 0.0% changed) | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); runs here | proven | not built | mxfp4: proven; mxfp4-ffn: outside limits (mean 0.015, 3.1% changed) | nvfp4: outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>NVIDIA Ada (RTX 4090), CUDA</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged | int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven; int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.026, 2.3% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), outside limits (mean 0.077, 8.0% changed) | not run here | not built | mxfp4: not run here; outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.021, 2.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: not run here; outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), proven | not run here; outside limits (mean 0.030, 3.9% changed) | int4: not run here; outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); not run here | not run here; outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: not run here; outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.030, 3.9% changed) | nvfp4: not run here; outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not run here; outside limits (mean 0.079, 7.6% changed) | not run here; outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: not run here; outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: not run here; outside limits (mean 0.024, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: not run here; outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), proven | not run here; outside limits (mean 0.043, 3.3% changed) | int4: not run here; outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); not run here | not run here; outside limits (mean 0.020, 0.0% changed) | not run here; outside limits (mean 0.018, 1.1% changed) | mxfp4: not run here; outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: not run here; outside limits (mean 0.033, 1.1% changed) | nvfp4: not run here; outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: not run here; outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), proven | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); not run here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), not run here; outside limits (mean 0.011, 2.0% changed) | not run here; outside limits (mean 0.055, 6.8% changed) | int4: not run here; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); not run here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), not run here; outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), not run here; outside limits (mean 0.010, 3.0% changed) | not run here; outside limits (mean 0.043, 7.6% changed) | int4: not run here; outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); not run here | not run here; outside limits (mean 0.022, 6.1% changed) | not run here; outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); not run here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.041, 7.9% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven; int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); runs here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.022, 4.0% changed) | not run here; outside limits (mean 0.023, 4.4% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.022, 4.4% changed); mxfp4-ffn: outside limits (mean 0.040, 7.5% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.054, 11.4% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.025, 5.0% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.047, 8.8% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); runs here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), proven | not run here; outside limits (mean 0.060, 8.9% changed) | int4: not run here; outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); not run here | not run here; outside limits (mean 0.030, 3.5% changed) | not run here; outside limits (mean 0.030, 4.8% changed) | mxfp4: not run here; outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: not run here; outside limits (mean 0.064, 9.9% changed) | nvfp4: not run here; outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); not run here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), proven | not run here; outside limits (mean 0.019, 3.2% changed) | int4: not run here; outside limits (mean 0.019, 3.5% changed); int4-all: not run here; outside limits (mean 0.045, 9.8% changed) | not run here | not run here | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.020, 5.4% changed) | nvfp4: not run here; nvfp4-ffn: not run here; outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | proven | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), outside limits (mean 0.005, 0.0% changed) | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not run here; outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); not run here | not run here | not built | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.015, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>NVIDIA Blackwell (RTX 50), CUDA</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.024, 3.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.019, 1.7% changed); int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.012, 0.8% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.032, 3.4% changed) | not run here | not built | mxfp4: not run here; outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.021, 2.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: not run here; outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), not run here | not run here; outside limits (mean 0.030, 3.9% changed) | int4: not run here; outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); not run here | not run here; outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: not run here; outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.030, 3.9% changed) | nvfp4: not run here; outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), not run here | not built | not run here; outside limits (mean 0.079, 7.6% changed) | not run here; outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: not run here; outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: not run here; outside limits (mean 0.024, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: not run here; outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), not run here | not run here; outside limits (mean 0.043, 3.3% changed) | int4: not run here; outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); not run here | not run here; outside limits (mean 0.020, 0.0% changed) | not run here; outside limits (mean 0.018, 1.1% changed) | mxfp4: not run here; outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: not run here; outside limits (mean 0.033, 1.1% changed) | nvfp4: not run here; outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: not run here; outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), not run here | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); not run here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), not run here; outside limits (mean 0.011, 2.0% changed) | not run here; outside limits (mean 0.055, 6.8% changed) | int4: not run here; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); not run here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), not run here; outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), not run here; outside limits (mean 0.010, 3.0% changed) | not run here; outside limits (mean 0.043, 7.6% changed) | int4: not run here; outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); not run here | not run here; outside limits (mean 0.022, 6.1% changed) | not run here; outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); not run here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.041, 9.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.014, 4.4% changed); int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); not run here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.022, 4.6% changed) | not run here; outside limits (mean 0.023, 4.4% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.023, 5.1% changed); mxfp4-ffn: not run here; outside limits (mean 0.043, 10.1% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.052, 10.1% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.024, 4.2% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.050, 10.6% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); not run here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), not run here | not run here; outside limits (mean 0.060, 8.9% changed) | int4: not run here; outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); not run here | not run here; outside limits (mean 0.030, 3.5% changed) | not run here; outside limits (mean 0.030, 4.8% changed) | mxfp4: not run here; outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: not run here; outside limits (mean 0.064, 9.9% changed) | nvfp4: not run here; outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); not run here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), not run here | not run here; outside limits (mean 0.019, 3.2% changed) | int4: not run here; outside limits (mean 0.019, 3.5% changed); int4-all: not run here; outside limits (mean 0.045, 9.8% changed) | not run here | not run here | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.020, 5.4% changed) | nvfp4: not run here; nvfp4-ffn: not run here; outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | not run here | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), not run here | not run here; outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); not run here | not run here | not built | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.015, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Vulkan (Xe2, RDNA4, Ada)</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.024, 3.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.019, 1.7% changed); int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.012, 0.8% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.032, 3.4% changed) | not run here | not built | mxfp4: not run here; outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.021, 2.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: not run here; outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), proven | not run here; outside limits (mean 0.030, 3.9% changed) | int4: not run here; outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); not run here | not run here; outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: not run here; outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.030, 3.9% changed) | nvfp4: not run here; outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not run here; outside limits (mean 0.079, 7.6% changed) | not run here; outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: not run here; outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: not run here; outside limits (mean 0.024, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: not run here; outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), outside limits (mean 0.011, 1.1% changed) | not run here; outside limits (mean 0.043, 3.3% changed) | int4: not run here; outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); not run here | not run here; outside limits (mean 0.020, 0.0% changed) | not run here; outside limits (mean 0.018, 1.1% changed) | mxfp4: not run here; outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: not run here; outside limits (mean 0.033, 1.1% changed) | nvfp4: not run here; outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: not run here; outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), outside limits (mean 0.011, 1.7% changed) | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); not run here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), outside limits (mean 0.008, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), outside limits (mean 0.012, 1.2% changed) | not run here; outside limits (mean 0.055, 6.8% changed) | int4: not run here; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); not run here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), outside limits (mean 0.009, 1.5% changed) | not run here; outside limits (mean 0.043, 7.6% changed) | int4: not run here; outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); not run here | not run here; outside limits (mean 0.022, 6.1% changed) | not run here; outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); not run here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.041, 8.4% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.014, 4.4% changed); int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); not run here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.022, 4.6% changed) | not run here; outside limits (mean 0.023, 4.4% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.021, 4.0% changed); mxfp4-ffn: outside limits (mean 0.041, 8.6% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.052, 10.1% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.025, 6.1% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), outside limits (mean 0.047, 11.4% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); not run here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), proven | not run here; outside limits (mean 0.060, 8.9% changed) | int4: not run here; outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); not run here | not run here; outside limits (mean 0.030, 3.5% changed) | not run here; outside limits (mean 0.030, 4.8% changed) | mxfp4: not run here; outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: not run here; outside limits (mean 0.064, 9.9% changed) | nvfp4: not run here; outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); not run here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), proven | not run here; outside limits (mean 0.019, 3.2% changed) | int4: not run here; outside limits (mean 0.019, 3.5% changed); int4-all: not run here; outside limits (mean 0.045, 9.8% changed) | not run here | not run here | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.020, 5.4% changed) | nvfp4: not run here; nvfp4-ffn: not run here; outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | proven | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), outside limits (mean 0.006, 0.0% changed) | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not run here; outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); not run here | not run here | not built | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.015, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Apple M4, Metal</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.024, 3.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.019, 1.7% changed); int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.012, 0.8% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.032, 3.4% changed) | not run here | not built | mxfp4: not run here; outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.021, 2.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: not run here; outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), not run here | not run here; outside limits (mean 0.030, 3.9% changed) | int4: not run here; outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); not run here | not run here; outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: not run here; outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.030, 3.9% changed) | nvfp4: not run here; outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), not run here | not built | not run here; outside limits (mean 0.079, 7.6% changed) | not run here; outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: not run here; outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: not run here; outside limits (mean 0.024, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: not run here; outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), not run here | not run here; outside limits (mean 0.043, 3.3% changed) | int4: not run here; outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); not run here | not run here; outside limits (mean 0.020, 0.0% changed) | not run here; outside limits (mean 0.018, 1.1% changed) | mxfp4: not run here; outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: not run here; outside limits (mean 0.033, 1.1% changed) | nvfp4: not run here; outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: not run here; outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), not run here | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); not run here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), not run here; outside limits (mean 0.011, 2.0% changed) | not run here; outside limits (mean 0.055, 6.8% changed) | int4: not run here; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); not run here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), not run here; outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), not run here; outside limits (mean 0.010, 3.0% changed) | not run here; outside limits (mean 0.043, 7.6% changed) | int4: not run here; outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); not run here | not run here; outside limits (mean 0.022, 6.1% changed) | not run here; outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); not run here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.041, 9.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.014, 4.4% changed); int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); not run here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.022, 4.6% changed) | not run here; outside limits (mean 0.023, 4.4% changed) | mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.023, 5.1% changed); mxfp4-ffn: not run here; outside limits (mean 0.043, 10.1% changed); mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.052, 10.1% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.024, 4.2% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.050, 10.6% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); not run here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), not run here | not run here; outside limits (mean 0.060, 8.9% changed) | int4: not run here; outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); not run here | not run here; outside limits (mean 0.030, 3.5% changed) | not run here; outside limits (mean 0.030, 4.8% changed) | mxfp4: not run here; outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: not run here; outside limits (mean 0.064, 9.9% changed) | nvfp4: not run here; outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); not run here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), not run here | not run here; outside limits (mean 0.019, 3.2% changed) | int4: not run here; outside limits (mean 0.019, 3.5% changed); int4-all: not run here; outside limits (mean 0.045, 9.8% changed) | not run here | not run here | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.020, 5.4% changed) | nvfp4: not run here; nvfp4-ffn: not run here; outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | not run here | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), not run here | not run here; outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); not run here | not run here | not built | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.015, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Rockchip RK3588, NPU and CPU</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.024, 3.0% changed) | int4: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), runs, not judged; int4-late: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.012, 0.8% changed); int4-all: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; outside limits (mean 0.032, 3.4% changed) | not run here | not built | mxfp4: not run here; outside limits (mean 0.013, 1.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.021, 2.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.4% changed); nvfp4-ffn: not run here; outside limits (mean 0.029, 2.6% changed) |
| d1-3B (3.12B) | [published](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q), not run here | not run here; outside limits (mean 0.030, 3.9% changed) | int4: not run here; outside limits (mean 0.030, 1.9% changed); int4-all: not included: 29 of 259 changed on the worst run (11.2%, mean 0.080); not run here | not run here; outside limits (mean 0.019, 3.1% changed) | not built | mxfp4: not run here; outside limits (mean 0.019, 3.5% changed); mxfp4-ffn: not run here; outside limits (mean 0.030, 3.9% changed) | nvfp4: not run here; outside limits (mean 0.019, 2.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.042, 6.9% changed) |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), not run here | not built | not run here; outside limits (mean 0.079, 7.6% changed) | not run here; outside limits (mean 0.016, 1.9% changed) | not built | mxfp4: not run here; outside limits (mean 0.017, 1.9% changed); mxfp4-ffn: not run here; outside limits (mean 0.024, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.018, 1.5% changed); nvfp4-ffn: not run here; outside limits (mean 0.038, 5.7% changed) |
| d3-edge (0.59B) | [published](https://huggingface.co/NeuralNotwerk/d3-edge-Glint-d1q), not run here | not run here; outside limits (mean 0.043, 3.3% changed) | int4: not run here; outside limits (mean 0.036, 1.7% changed); int4-all: not included: 37 of 180 changed on the worst run (20.6%, mean 0.184); not run here | not run here; outside limits (mean 0.020, 0.0% changed) | not run here; outside limits (mean 0.018, 1.1% changed) | mxfp4: not run here; outside limits (mean 0.024, 0.6% changed); mxfp4-ffn: not run here; outside limits (mean 0.033, 1.1% changed) | nvfp4: not run here; outside limits (mean 0.019, 0.0% changed); nvfp4-ffn: not run here; outside limits (mean 0.043, 2.8% changed) |
| d3-lite (0.85B) | [published](https://huggingface.co/NeuralNotwerk/d3-lite-Glint-d1q), not run here | not built | not included: 38 of 180 changed on the worst run (21.1%, mean 0.162); not run here | not built | not built | not built | not built |
| d3-mini (4.54B) | [published](https://huggingface.co/NeuralNotwerk/d3-mini-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/d3-nano-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | [published](https://huggingface.co/NeuralNotwerk/decider-0.8b-Glint-d1q), not run here; outside limits (mean 0.011, 2.0% changed) | not run here; outside limits (mean 0.055, 6.8% changed) | int4: not run here; int4-all: not included: 54 of 251 changed on the worst run (21.5%, mean 0.189); not run here | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-flash-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | [published](https://huggingface.co/NeuralNotwerk/gavel-1-nano-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | [published](https://huggingface.co/NeuralNotwerk/h2o-lightning-4b-Glint-d1q), not run here; outside limits (mean 0.005, 0.7% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-4B-Glint-d1q), not run here; outside limits (mean 0.010, 1.1% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-0.8B-Glint-d1q), not run here; outside limits (mean 0.010, 3.0% changed) | not run here; outside limits (mean 0.043, 7.6% changed) | int4: not run here; outside limits (mean 0.015, 2.7% changed); int4-all: not included: 83 of 264 changed on the worst run (31.4%, mean 0.119); not run here | not run here; outside limits (mean 0.022, 6.1% changed) | not run here; outside limits (mean 0.020, 5.3% changed) | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.030, 5.7% changed) | nvfp4: not run here; nvfp4-ffn: not included: 51 of 264 changed on the worst run (19.3%, mean 0.055); not run here |
| Intern-Decision-2B (2.21B) | [published](https://huggingface.co/NeuralNotwerk/Intern-Decision-2B-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | [published](https://huggingface.co/NeuralNotwerk/kev-4b-Glint-d1q), not run here; outside limits (mean 0.010, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | [published](https://huggingface.co/NeuralNotwerk/kev-0.8b-Glint-d1q), not run here; outside limits (mean 0.008, 1.5% changed) | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), runs, not judged | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), runs, not judged | int4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.014, 4.4% changed); int4-all: not included: 112 of 545 changed on the worst run (20.6%, mean 0.097); not run here | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), runs, not judged | not run here; outside limits (mean 0.023, 4.4% changed) | mxfp4-all: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), runs, not judged; mxfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.023, 5.1% changed); mxfp4-ffn: not run here; outside limits (mean 0.043, 10.1% changed) | nvfp4: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.024, 4.2% changed); nvfp4-ffn: [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here; outside limits (mean 0.050, 10.6% changed); nvfp4-all: not included: 76 of 545 changed on the worst run (13.9%, mean 0.068); not run here |
| laya-multilingual (0.32B) | [published](https://huggingface.co/NeuralNotwerk/laya-multilingual-Glint-d1q), not run here | not run here; outside limits (mean 0.060, 8.9% changed) | int4: not run here; outside limits (mean 0.016, 2.2% changed); int4-all: not included: 40 of 314 changed on the worst run (12.7%, mean 0.111); not run here | not run here; outside limits (mean 0.030, 3.5% changed) | not run here; outside limits (mean 0.030, 4.8% changed) | mxfp4: not run here; outside limits (mean 0.030, 3.8% changed); mxfp4-ffn: not run here; outside limits (mean 0.064, 9.9% changed) | nvfp4: not run here; outside limits (mean 0.034, 3.5% changed); nvfp4-ffn: not included: 36 of 314 changed on the worst run (11.5%, mean 0.077); not run here |
| laya-typed-decisions (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-typed-decisions-Glint-d1q), not run here | not run here; outside limits (mean 0.019, 3.2% changed) | int4: not run here; outside limits (mean 0.019, 3.5% changed); int4-all: not run here; outside limits (mean 0.045, 9.8% changed) | not run here | not run here | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.020, 5.4% changed) | nvfp4: not run here; nvfp4-ffn: not run here; outside limits (mean 0.023, 5.0% changed) |
| LemonDecider (4.54B) | not run here | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | [published](https://huggingface.co/NeuralNotwerk/nemotron-3.5-decision-8b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.2-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | [published](https://huggingface.co/NeuralNotwerk/pplx-decider-flash-v1.3-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), not run here | not run here; outside limits (mean 0.017, 2.1% changed) | not included: 79 of 699 changed on the worst run (11.3%, mean 0.066); not run here | not run here | not built | mxfp4: not run here; mxfp4-ffn: not run here; outside limits (mean 0.015, 3.1% changed) | nvfp4: not run here; outside limits (mean 0.013, 1.7% changed); nvfp4-ffn: not run here; outside limits (mean 0.024, 3.7% changed) |
| THX-02 (4.54B) | [published](https://huggingface.co/NeuralNotwerk/THX-02-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>
<!-- /builds:support -->

**The hardware's math**

- *native*: a matrix instruction takes this format as it is. NVFP4 is native on NVIDIA Blackwell only.
- *to ...*, *widened*: turned into a wider type first, exactly. The file is smaller; the product is no faster than the wider type's.
- On the M4, Metal's `matmul2d` takes 8-bit integers, and 4-bit ones as weights, but the GPU has no matrix unit behind it.

**The state of our build**

- *published*: the calibrated file is on Hugging Face (the link). *not published (licence)*: the model's licence does not let us.
- *proven*: it ran on this hardware, and the answers to held-out real requests stay within the limits, against the float32
  model or its exact simulation. Integer products are bit-exact.
- *outside limits*: calibrated, and its products are right, but its answers are further from float32 than our limits allow: the
  mean difference in probability, and the share of decisions that change. It is offered for whoever accepts that.
- *not run here*: calibrated, not run on this hardware. *runs, not judged*: right products, answers not compared.
- *not built*: no calibrated build of this model in this format. *no kernel yet*: the backend cannot run it.

"int4 x int8" is 4-bit weights under 8-bit activations. "int4 x int4" has 4-bit activations too.
A plain 4-bit name (`int4`, `mxfp4`, `nvfp4`) keeps attention and whatever else the model cannot lose at 8 bits; `-all` is 4-bit in every
matrix. Each file's manifest lists which matrices are at which width.
Parameters are counted from the release's files, vision and audio parts included (kev and strands: base plus adapter).
Speeds, accuracy figures and sources: [docs/builds-matrix.md](docs/builds-matrix.md).

## Converted models

Calibrated `d1q` files, with the small release files `gds` reads beside them and each model's own licence (names under `NeuralNotwerk/`):

| Model | Repository | Builds | Also in it |
|---|---|---|---|
| LiquidAI/d1-2B | [d1-2B-Glint-d1q](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q) | 8-bit (`w8a8`), mixed 4-bit (`int4-late`) | vision |
| LiquidAI/d1-3B | [d1-3B-Glint-d1q](https://huggingface.co/NeuralNotwerk/d1-3B-Glint-d1q) | 8-bit (`w8a8`) | vision |
| LiquidAI/d1-Omni-2B | [d1-Omni-2B-Glint-d1q](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q) | 8-bit (`w8a8`) | vision, audio. Sound changes more decisions than our limit ([docs](docs/d1-omni.md)) |
| Mapika/decider-2b | [decider-2b-Glint-d1q](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q) | 8-bit (`w8a8`) | vision. Yes/no temperature 0.05 as in the release ([docs](docs/decider.md)) |
| roudone/Decider-4B | [Decider-4B-Glint-d1q](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q) | equalised 8-bit (`w8a8e`) | |
| convaiinnovations/laya | [laya-Glint-d1q](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q) | 8-bit (`w8a8`) | Reads 512 tokens a question, as the release does ([docs](docs/laya.md)) |
| sensenova/SenseNova-Decision-4B | [SenseNova-Decision-4B-Glint-d1q](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q) | 8-bit (`w8a8`) | vision |
| StrandsAgents/strands-decider-2B-hobson-v21 | [strands-decider-2B-hobson-v21-Glint-d1q](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q) | 8-bit (`w8a8`) | vision |

The three LiquidAI models are under the LFM Open License: commercial use only below US$10 million of annual revenue.
Golden-vector files are not published: they hold a real request. `calib/golden.py` makes one from your own.

## Model families

A file names its family in its manifest, and one `gds` binary serves any of them. "No file" means the code is proven with small random models, on
the CPU and on every card, and the real model is not calibrated yet.

| Family | Models | Reads pictures | Calibrated file |
|---|---|---|---|
| [`d1`](docs/d1.md) | LiquidAI/d1-2B; [d1-Omni-2B](docs/d1-omni.md), which also takes sound | yes, and video | published |
| [`lfm2`](docs/lfm2.md) | LiquidAI/d1-3B | yes | published |
| [`decider4b`](docs/decider4b.md) | roudone/Decider-4B; jaredpalmer/kev-4b and -0.8b | no | published; kev: no file |
| [`sensenova`](docs/sensenova.md) | sensenova/SenseNova-Decision-4B | yes, and video | published |
| [`decider`](docs/decider.md) | Mapika/decider-2b, -4b, -0.8b | yes | published (2b) |
| [`strands`](docs/strands.md) | StrandsAgents/strands-decider-2B | yes | published |
| [`laya`](docs/laya.md) | convaiinnovations/laya and two relatives, a 0.42B encoder | no | published (laya) |
| [`intern`](docs/intern.md) | internlm/Intern-Decision-4B, -2B, -0.8B | yes | 4B calibrated, outside our limits (3.0% of decisions change), not published yet |
| [`h2o`](docs/h2o.md) | h2oai/h2o-lightning-4b | yes | no file |
| [`pplx`](docs/pplx.md) | perplexity-ai/pplx-decider-flash-v1.3 and four relatives | yes | no file |
| [`d3`](docs/d3.md) | vllm-sr/d3-mini, -nano, -lite, -edge; grafanalabs/gavel-1-nano | yes, and video | no file |
| [`nemotron`](docs/nemotron.md) | nvidia/NVIDIA-Nemotron-3.5-Decision-8B | no | no file |

All but `d1`, `lfm2`, `nemotron` and `laya` share one [Qwen3.5 trunk](docs/qwen35.md).

## Open work

1. Every number format for every model on every backend: the acceptance rule above. The kernels exist; what is missing is
   the calibrated files, and runs: Metal's small floats and 4-bit x 4-bit have never run on a Mac, and nothing has run on Blackwell.
2. Calibrated files for `kev`, `h2o`, `pplx`, `d3` and `nemotron`, and a better one for `intern`.
3. Float builds closer to their float models: layers kept wider, other activation formats.
4. Real models on Metal; the AVX-512 and VNNI kernels on such CPUs; a Blackwell tester.
5. Scheduling short requests against long ones. The whole forward pass in one call on SYCL and HIP.
6. The reads from the state (`text`, `date`, open `number`), and accuracy on real speech and real photographs.
7. A fully 4-bit build, integer or NVFP4, that stays close to its float model. That needs training against the float model with the
   quantizers in the loop (NVIDIA calls it QAD). It needs a GPU training script, and it changes the weights, so the card must say so. Not started.
   Neither is collecting each layer's statistics on the outputs of the quantized layers before it.
8. On Rockchip: the NPU's clock stays low while serving, and reading its sums back is 30% of the CPU's work ([docs/rockchip.md](docs/rockchip.md)).
9. Quantized vision and audio towers. They stay float for now; what is missing is calibration material:
   [docs/backlog-tower-quantization.md](docs/backlog-tower-quantization.md).

## What is in the repository

| Path | Contents |
|---|---|
| `src/` | The host, in Rust: HTTP server, request contract, backend loading, checks. `src/family/` has the model families, `src/media/` pictures, video and sound. No device or vendor code. |
| `kernels/` | `glint_backend.h`, the C interface, and a folder for each backend. `kernels/probe/`: small programs that check a device's matrix instructions against a CPU reference and time them, for SYCL, CUDA, HIP, Vulkan and Metal. |
| `calib/` | The `d1q` format and its calibration, reference runs of each release, and small random models that take every step in minutes. One folder for each family; d1's scripts are at the top. |
| `tests/` | `backend_conformance.rs` holds every operation of any backend library to plain arithmetic. The `*_graph.rs` tests hold each family's layers at every level to the stages. |
| `skills/glint-add-model/` | The whole procedure for adding a model, as an agent skill. |
| `AGENTS.md`, `docs/codemap/` | Guidance for coding agents, and call graphs made by [cgg](https://github.com/NeuralNotwerk/cgg) on every commit. |

Documentation:

| Page | |
|---|---|
| [serving.md](docs/serving.md) | Commands, options, endpoints, pictures, video, sound. |
| [design.md](docs/design.md) | Why a dedicated server, the goals, the parts, the three levels of the interface. |
| [builds-matrix.md](docs/builds-matrix.md) | The number formats, what each card has in hardware, every build with its figures. |
| [multimodal.md](docs/multimodal.md) | Pictures and video in depth: each family's limits, how it is proven, results on every card. |
| Families | [d1](docs/d1.md), [d1-omni](docs/d1-omni.md), [lfm2](docs/lfm2.md), [qwen35](docs/qwen35.md) (the shared trunk), [decider4b](docs/decider4b.md), [sensenova](docs/sensenova.md), [decider](docs/decider.md), [strands](docs/strands.md), [intern](docs/intern.md), [h2o](docs/h2o.md), [pplx](docs/pplx.md), [d3](docs/d3.md), [nemotron](docs/nemotron.md), [laya](docs/laya.md) |
| [testing-nvfp4-blackwell.md](docs/testing-nvfp4-blackwell.md) | For somebody with an RTX 50, a DGX Spark or a data-centre Blackwell card. |
| Ledgers | [int4-ledger.md](docs/int4-ledger.md) (d1-2B's calibration), [bench-ledger.md](docs/bench-ledger.md) (launch settings and speeds), [prior-art-kernels.md](docs/prior-art-kernels.md) (how other engines do it), [llamacpp-sycl-review.md](docs/llamacpp-sycl-review.md) |

## Data

Calibration and evaluation sets are built from real traffic and are not part of this repository.

## Licence

Apache-2.0. Model weights keep their own licences.
