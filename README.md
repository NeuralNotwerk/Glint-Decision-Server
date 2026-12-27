# Glint Decision Server

Glint (`gds`) is an inference server for **decision models**: models that
answer typed questions about a piece of text with calibrated probabilities,
and generate no text.

**Status (2026-12-27).** `gds` serves `POST /v1/systemone`. Eight models have a
calibrated 8-bit build that is proven on Intel (SYCL), AMD (HIP), NVIDIA (CUDA)
and Vulkan, with every integer product exact and the answers held to the float
model's. The CPU backend is the slow reference. The Metal backend has run tiny
models only. See [Support matrix](#support-matrix) and
[State of each part](#state-of-each-part).

d1 is a vision-language model, and `gds` now serves it
as one: pictures and video in a request, the `box` and `boxes` questions,
with the vision tower in float beside the integer language model. See
[Pictures and video](#pictures-and-video).

## Support matrix

What each kind of hardware does with a number format, and in italics how far Glint's kernel for it is. Open a line below the table
for every model on that hardware. Every weight in every format is calibrated; none is rounded.

<!-- builds:support -->
| Hardware | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| CPU (x86-64, arm64) | native<br>*proven* | widened to int8<br>*proven* | widened to int8<br>*proven* | to float32<br>*proven* | to float32<br>*proven* | to float32<br>*proven* | to float32<br>*proven* |
| AMD RDNA4 (R9700), HIP | native<br>*proven* | widened to int8<br>*written, never run on a card* | native<br>*proven* | native<br>*proven* | native FP8, scales folded in<br>*proven* | to native FP8<br>*proven* | to float16<br>*written, never run on a card* |
| Intel Xe2 (Arc Pro B50, B70), SYCL | native<br>*proven* | native<br>*written, never run on a card* | native<br>*proven* | to float16<br>*proven* | to float16<br>*proven* | to float16<br>*proven* | to float16<br>*written, never run on a card* |
| NVIDIA Ada (RTX 4090), CUDA | native<br>*proven* | widened to int8<br>*written, never run on a card* | native<br>*proven* | native<br>*runs; products outside our tolerance, open* | native FP8, scales folded in<br>*runs; products outside our tolerance, open* | to native FP8<br>*runs; products outside our tolerance, open* | to float16<br>*proven* |
| NVIDIA Blackwell (RTX 50), CUDA | native<br>*untested by us* | widened to int8<br>*untested by us* | no instruction: two int8 products<br>*untested by us* | native<br>*untested by us* | native; ours folds the scales into FP8<br>*untested by us* | native; ours goes to native FP8<br>*untested by us* | **native**<br>***native, untested by us*** |
| Vulkan (Xe2, RDNA4, Ada) | native<br>*proven* | widened to int8<br>*written, never run on a card* | no driver has it: as int8<br>*written, never run on a card* | native on RDNA4 and Ada; Xe2: to float16<br>*written, never run on a card* | native FP8, or to float16<br>*written, never run on a card* | native FP8, or to float16<br>*written, never run on a card* | to float16<br>*written, never run on a card* |
| Apple M4, Metal | shader arithmetic<br>*proven on tiny models* | shader arithmetic<br>*proven on tiny models* | widened to int8<br>*written, never run on a Mac* | to float16; FP8 and MX types from macOS 27<br>*written, never run on a Mac* | to float16; FP8 and MX types from macOS 27<br>*written, never run on a Mac* | to float16; FP8 and MX types from macOS 27<br>*written, never run on a Mac* | to float16<br>*written, never run on a Mac* |

<details><summary><b>CPU (x86-64, arm64)</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; w4a4: not run here; outside limits (mean 0.030, 0.1% changed) | not built | not built | not built | not built |
| d1-3B (3.12B) | proven | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | not built | not built | outside limits (mean 0.022, 4.6% changed) | not built | outside limits (mean 0.052, 10.1% changed) | outside limits (mean 0.066, 13.6% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>AMD RDNA4 (R9700), HIP</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven; w4a4: runs, not judged | not built | not built | not built | not built |
| d1-3B (3.12B) | proven | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | not run here; outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | not built | not built | outside limits (mean 0.022, 5.7% changed) | not built | outside limits (mean 0.054, 9.2% changed) | not run here; outside limits (mean 0.062, 13.9% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Intel Xe2 (Arc Pro B50, B70), SYCL</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven; w4a4: outside limits (mean 0.030, 0.1% changed) | not built | not built | not built | not built |
| d1-3B (3.12B) | proven | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | not run here; outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | not built | not built | outside limits (mean 0.023, 5.1% changed) | not built | outside limits (mean 0.053, 9.9% changed) | not run here; outside limits (mean 0.062, 13.9% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>NVIDIA Ada (RTX 4090), CUDA</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven; w4a4: not run here; outside limits (mean 0.030, 0.1% changed) | not built | not built | not built | not built |
| d1-3B (3.12B) | proven | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | not run here; outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | not built | not built | outside limits (mean 0.022, 4.6% changed); products outside our tolerance | not built | outside limits (mean 0.053, 9.5% changed); products outside our tolerance | outside limits (mean 0.062, 13.9% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>NVIDIA Blackwell (RTX 50), CUDA</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; w4a4: not run here; outside limits (mean 0.030, 0.1% changed) | not built | not built | not built | not built |
| d1-3B (3.12B) | not run here | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | not run here; outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here | not built | not built | not run here; outside limits (mean 0.022, 4.6% changed) | not built | not run here; outside limits (mean 0.052, 10.1% changed) | not run here; outside limits (mean 0.062, 13.9% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Vulkan (Xe2, RDNA4, Ada)</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), proven | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; w4a4: not run here; outside limits (mean 0.030, 0.1% changed) | not built | not built | not built | not built |
| d1-3B (3.12B) | proven | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | not run here; outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), proven | not built | not built | not run here; outside limits (mean 0.022, 4.6% changed) | not built | not run here; outside limits (mean 0.052, 10.1% changed) | not run here; outside limits (mean 0.062, 13.9% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), proven | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

</details>

<details><summary><b>Apple M4, Metal</b></summary>

| Model (parameters) | int8 | int4 x int8 | int4 x int4 | FP8 | MXFP8 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|
| d1-2B (1.92B) | [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here | not built | w8a4-mix: [published](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q), not run here; w4a4: not run here; outside limits (mean 0.030, 0.1% changed) | not built | not built | not built | not built |
| d1-3B (3.12B) | not run here | not built | not built | not built | not built | not built | not built |
| d1-Omni-2B (2.17B) | [published](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-2b (2.21B) | [published](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| decider-4b (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| decider-0.8b (0.75B) | not built | not built | not built | not built | not built | not built | not built |
| Decider-4B (4.21B) | [published](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| Intern-Decision-4B (4.54B) | not run here; outside limits (mean 0.009, 2.6% changed) | not built | not built | not built | not built | not built | not built |
| Intern-Decision-2B (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| Intern-Decision-0.8B (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| laya (0.42B) | [published](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q), not run here | not built | not built | not run here; outside limits (mean 0.022, 4.6% changed) | not built | not run here; outside limits (mean 0.052, 10.1% changed) | not run here; outside limits (mean 0.062, 13.9% changed) |
| laya-typed-decisions (0.42B) | not built | not built | not built | not built | not built | not built | not built |
| laya-multilingual (0.32B) | not built | not built | not built | not built | not built | not built | not built |
| SenseNova-Decision-4B (4.55B) | [published](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| strands-decider-2B (2.29B) | [published](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q), not run here | not built | not built | not built | not built | not built | not built |
| d3-mini (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| d3-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| d3-lite (0.85B) | not built | not built | not built | not built | not built | not built | not built |
| d3-edge (0.59B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-nano (2.21B) | not built | not built | not built | not built | not built | not built | not built |
| h2o-lightning-4b (4.66B) | not built | not built | not built | not built | not built | not built | not built |
| kev-4b (4.69B) | not built | not built | not built | not built | not built | not built | not built |
| kev-0.8b (0.88B) | not built | not built | not built | not built | not built | not built | not built |
| Nemotron-3.5-Decision-8B (8.49B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.3 (4.67B) | not built | not built | not built | not built | not built | not built | not built |
| pplx-decider-flash-v1.2 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| gavel-1-flash (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| THX-02 (4.54B) | not built | not built | not built | not built | not built | not built | not built |
| LemonDecider (4.54B) | not built | not built | not built | not built | not built | not built | not built |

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

"int4 x int8" is 4-bit weights under 8-bit activations. "int4 x int4" has 4-bit activations too: a build named `mixed` in some layers
with int8 in the others, `w4a4` in all of them. MXFP4 cells name `mxfp4-fp8` where some layers are FP8. Rockchip NPUs are planned.
Parameters are counted from the release's files, vision and audio parts included (kev and strands: base plus adapter).
Speeds, accuracy figures and sources: `docs/builds-matrix.md`.

## What a decision model is

A generative model writes an answer one token at a time. A decision model
reads the text and the questions once and returns a probability for each
answer. You ask it things like "does this passage support this claim?", "which
of these four categories fits?" or "how relevant is this, from 0 to 4?", and
it replies with numbers you can threshold, combine and audit.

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

Question types are `noul` (yes/no), `choice` (one of several named options)
and `score` (an ordinal scale). Several questions about the same text share
one pass. A model that reads pictures takes them in the same request, and
answers where something is (`box`, `boxes`) the same way: as distributions
read in one pass, with a confidence.

These models are used as gates in front of, or in place of, a large language
model: routing, verification, filtering, relevance, "is this worth an
expensive call". A gate is only useful if it is much cheaper and faster than
the model it guards, and it is called far more often.

## Why a dedicated server

Decision inference has a different shape from text generation, and general
LLM servers are built for generation.

- **One pass, no decoding.** There is no token loop, so sampling, key-value
  caches and speculative decoding do nothing. The whole cost is one forward
  pass, and nearly all of that is matrix products.
- **No prefix cache.** Many decision models read their input in both
  directions, so a saved prefix is never valid and a request cannot be split
  or resumed.
- **Short and long requests mix badly.** A request cannot be interrupted, so
  a 10,000-token read blocks a 50-token gate behind it unless the server
  schedules for that.
- **The answer is a probability, so accuracy has a precise meaning.** A
  quantized build can be judged by how far each probability moves and how
  many real decisions flip at the thresholds in use.

What we measured with a general server on an Intel Arc Pro B50:

- llama.cpp's SYCL backend converts the 8-bit weights to 16-bit float on
  every request and multiplies in float. Its integer kernel is off for
  inputs wider than 80 tokens and is slower when widened.
- The card's integer matrix instruction runs 8-bit x 8-bit at about 1.7-1.9x
  the float16 rate, and 4-bit x 4-bit at twice that. 4-bit weights under
  8-bit activations gain nothing. The same 2x for 4-bit x 4-bit was measured
  at the instruction level on an AMD R9700 and an NVIDIA RTX 4090.
- No existing library emits the 4-bit x 4-bit form on Intel.

## Goals

1. **Run the forward pass on integer matrix hardware.** Weights *and*
   activations are integers, multiplied by the device's native integer
   matrix instruction with exact 32-bit sums. Nothing is unpacked to float
   for the multiply.
2. **Calibrated, never rounded.** Every integer weight is solved against
   measured activations (GPTQ), at every width including 8-bit. A build is
   accepted on real requests: probability shift and decisions flipped against
   the full-precision model.
3. **Many backends, each tuned on its own.** Intel (SYCL), AMD (ROCm/HIP),
   NVIDIA (CUDA), Apple (Metal), CPUs in general, and later Rockchip NPUs.
   The hardware differs, so nothing about tiling or packing is shared.
4. **Many models.** Nothing in the server is specific to one model. A model
   family supplies its prompt format, layer graph and answer read; the model
   file's manifest names the family.
5. **One exact oracle.** A plain CPU implementation defines the right answer
   for every operation. Every backend must reproduce its integer sums bit for
   bit before its speed is worth measuring.
6. **Serve like a gate.** Predictable latency for short requests while long
   ones are in flight, and honest refusal (HTTP 400) of input that is too
   long, never silent truncation.

Not goals: text generation, training, or being a general tensor runtime.

## How it is built

- **Host (Rust, `src/`).** The HTTP server, the `/v1/systemone` contract,
  model loading, backend loading and the checks. It holds no device or vendor
  code.
- **Model families (`src/family/`).** Prompt building, the layer graph and
  the answer read for one kind of model. `d1` (LiquidAI d1 / LFM3) is the
  first.
- **Backends (`kernels/`).** Each is a shared library behind one C ABI,
  `kernels/glint_backend.h`. The ABI says what to compute and never how: no
  tile sizes, packing or work-group shapes. A backend takes the model at the
  level it wants (the whole forward pass, one call per half layer, or
  individual operations), repacks the weights privately at load, and reports
  which weight x activation widths it multiplies natively. The server refuses
  a file the device would have to unpack and, given several files, serves the
  one that suits the device.
- **Model files (`d1q`).** Signed integer codes with one scale per weight
  row and no zero point, activations rotated (Hadamard) before quantizing,
  bit width set per layer. The layout is neutral; a model may be calibrated
  to a different mix of widths for each hardware family.

## Backends

| Backend | Hardware | Integer matrix path | State |
|---|---|---|---|
| SYCL | Intel Arc (Xe2) | XMX `dpas`: 8-bit, and 4-bit x 4-bit at twice the rate. Measured. | Serving the 8-bit build at the stage and block levels: 33 ms at 109 tokens, 266 ms at 2,346, 1.8 s at 9,288 on an Arc Pro B50 (llama.cpp Q8_0 on the same card: 53 ms, 466 ms, 2.8 s). Integer sums bit-exact. On an Arc Pro B70: 18 ms, 124 ms, 1.1 s. 4-bit x 4-bit listed after 8-bit: the mixed build mixB passes on all 639 requests (mean 0.0091) and is 4% faster as served; whole-forward level not implemented. |
| CPU | x86-64, ARM64 | Exact int8 kernels chosen at run time: AVX2, NEON and NEON dot product (tested); AVX-512, AVX-VNNI, AVX512-VNNI (written, never run on such hardware, self-checked when the device opens). Builds on Linux and macOS. | Serving; the correctness oracle for the others. About 250 tokens a second on 16 threads of an EPYC 7532. |
| ROCm / HIP | AMD Radeon RDNA 4 (gfx12; RDNA 3 unprobed and refused) | WMMA: 8-bit (`16x16x16`), and 4-bit x 4-bit (`16x16x32`) at 1.8x the rate in the full kernel. Measured on an R9700 at a 210 W cap: 76 and 138 x10^12 multiply-accumulates a second (54% and 49% of the bare instruction). | Serving the 8-bit build at the stage and block levels: 10 ms at 109 tokens, 75 ms at 2,346, 330 ms at 9,288 on a Radeon AI PRO R9700. Integer sums bit-exact; all 639 evaluation requests pass `gds check` for the 8-bit and mixB builds. The 4 x 4 pair is listed. Feature level 2 (gated delta net, gated attention, pre-norm, pointer head, branches) passes `backend_conformance` and `qwen35_graph` on the card; Decider-4B (8-bit) passes `gds check --golden` (208 of 208 products bit-exact) and is served at 35 ms for 161 tokens, 329 ms for 2,326, 1.16 s for 7,966. Whole-forward level not implemented. See `kernels/hip/README.md`. |
| CUDA | NVIDIA, compute capability 8.0 to 8.9 (measured on an RTX 4090; other generations unprobed) | Tensor cores (`mma.sync`): 8-bit (`m16n8k32`), and 4-bit x 4-bit (`m16n8k64`) at 1.7 to 1.8x the rate in the full kernel; the 4-bit form is documented as removed from sm_90. Measured on an RTX 4090 at a 150 W cap: 80 to 89 and 134 to 161 x10^12 multiply-accumulates a second (45 to 50% of the bare instruction; cuBLAS fp16 GEMM at the same shape: 41). | Serving the 8-bit build at all three levels: 8 ms at 109 tokens, 80 ms at 2,346, 419 ms at 9,288 on an RTX 4090. Integer sums bit-exact; all 639 evaluation requests pass `gds check` for the 8-bit and mixB builds. The 4 x 4 pair is listed. Feature level 2 (gated delta net, gated attention, pre-norm, pointer head, branches) passes `backend_conformance` and `qwen35_graph` on the card. Decider-4B (8-bit): golden gate passes at all three levels (208 of 208 products bit-exact); served at 25 ms at 150 tokens, 213 ms at 2,230, 868 ms at 7,780; 853 answers mean 0.025 from the float32 CPU backend's (over d1's holds, no scale set for this model yet). See `kernels/cuda/README.md`. |
| Vulkan | Any card with a Vulkan 1.3 driver that has 8-bit integers (one library for Intel, AMD and NVIDIA) | 8-bit: `VK_KHR_cooperative_matrix` s8 x s8 -> s32 where the driver lists it (all three here), else the 4x8 packed integer dot product, else plain int8. Measured exact on each: 11 to 17 x10^12 multiply-accumulates a second on an Arc Pro B50, 44 on an R9700, 18 on an RTX 4090. 8-bit float types exist in Vulkan (`VK_EXT_shader_float8`; AMD's and NVIDIA's drivers have them, Intel's does not). | Serving the 8-bit build at the stage, block and whole-forward levels on all three cards. On each: integer sums bit-exact (142 of 142) and all 639 evaluation requests pass `gds check` (mean 0.0056; 16, 13 and 12 decisions changed of 3,333 on the B50, R9700 and RTX 4090). Arc Pro B50: 33 ms at 109 tokens, 432 ms at 2,346, 2.4 s at 9,288 (0.6 to 1.1 times the SYCL backend, ahead of llama.cpp Q8_0); R9700: 16 / 158 / 818 ms; RTX 4090: 29 / 210 / 1,286 ms. Feature level 2 in full (branched sequences included) passes `backend_conformance` and `qwen35_graph`; the calibrated Decider-4B build passes the golden gate (208 of 208 bit-exact) at every level on all three cards and is served on each (2,230 tokens with three questions: 1.3 s on the B50, 0.76 s on the R9700, 0.67 s on the RTX 4090); its answers are 0.025 mean from the float32 CPU backend, the same distance two float32 runs are from each other. Small-float builds (`fp8`, `mxfp4` and relatives) are behind the ABI on every backend; their kernels have not run on a card yet. See `kernels/vulkan/README.md`. |
| Metal | Apple silicon Macs (run on one M4 only; others unprobed) | `matmul2d` of Metal 4's tensor operations (macOS 26): 8-bit, and 4-bit weights x 8-bit activations at the same rate, exact to int32. Older systems: `simdgroup_float8x8` on integers small enough to be exact. On that M4, a laptop in use with macOS Low Power Mode on: 1.5 and 1.0 x10^12 multiply-accumulates a second at best, about half that when the clock drops. | All three levels, every feature flag of the CPU backend but the small-float builds (`fp8`, `mxfp4` and relatives), which it does not load. Passes `backend_conformance` and the graph tests; the golden sums of a tiny random model of every family are bit-exact at every level. **Tested on tiny random models only; no real model has run on it**, so there are no answers over the evaluation requests and no serving speeds. See `kernels/metal/README.md`, which also has what the platform offers for FP8, MXFP4 and NVFP4 weights. |
| Rockchip NPU | RK35xx (RKNN) | 8-bit, through the vendor's graph compiler, not custom kernels. | Later |


A backend marked "measured" or "to be probed" gets the same treatment before
any kernel is written: a small program that checks each precision against a
CPU reference and measures its rate on the real device (`kernels/probe/`).

## State of each part

| Part | State |
|---|---|
| Prompt and tokens | Token for token the release's on 1,179 real requests (1.45 M tokens) and 14 synthetic corner cases: ids, state length, question groups, answer positions, answer tokens. |
| Integer sums | 142 of 142 GEMMs of the golden request bit-exact on the CPU backend and on the SYCL backend. |
| Answers, CPU backend, 8-bit build | All 639 evaluation requests (3,333 answers). Against the float model: mean shift 0.0049, 2 of 449 production decisions changed (the Python simulation of the same file: 0.0049 and 1). Against the Python simulation itself: mean 0.0052, 99th percentile 0.029, largest 0.069. Two exact runs differ by that much because float rounding around the exact sums moves values across quantization boundaries; `gds check` therefore judges answers by sample statistics, not one answer. |
| Answers, HIP backend | All 639 evaluation requests (3,333 answers) against the Python simulation of the same file: 8-bit build mean 0.0054, 99th percentile 0.030, largest 0.081, 11 decisions changed; mixB 0.0091 / 0.049 / 0.117, 33 changed. Both within the holds. mixA (0.019, 57 changed) and the fully 4-bit build (0.032, 114 changed) are over them. |
| Answers, CUDA backend | All 639 evaluation requests (3,333 answers) against the Python simulation of the same file: 8-bit build mean 0.0055, 99th percentile 0.032, largest 0.085, 18 decisions changed; mixB 0.0092 / 0.047 / 0.115, 27 changed. Both within the holds. mixA and the fully 4-bit build are over them (328-answer sample: mean 0.019 and 0.033). |
| Answers, SYCL backend, 8-bit build | 42 evaluation requests: mean 0.0044, largest 0.032 from the Python simulation. Not yet run on the full set. |
| Pictures and video (`d1`) | Served: PNG and JPEG pictures, video as frames or (with `--ffmpeg`) as a file; `box`, `boxes`, multiple choice and ranged `number` questions. The processor is the release's token for token and pixel for pixel (45 requests, 90 M pixel values, largest difference 0). The vision tower runs in float from the release's own weights: features within 2.7e-5 of the float model's, answers at mean 0.0041 from it on 352 answers (text: 0.0049), 1 decision changed. On the cards the tower runs in float32 buffers (float16 ones do not hold it to the float model): SYCL on an Arc Pro B70 does the 44 media requests in 10.9 s against 558 s on CPU, features within 1.8e-5, answers at mean 0.0045; HIP on a Radeon R9700 in 12.0 s, CUDA on an RTX 4090 in 7.0 s, Vulkan in 9.6 to 14.8 s on the three cards. `docs/multimodal.md` section 9 has each backend's figures. |
| HTTP server | Serves on both backends; a request whose caller has gone is dropped before or between device calls. One request runs at a time; no scheduling of short against long requests yet. |
| Model families | `d1` (LiquidAI d1 / LFM3; also d1-Omni-2B, which takes audio too: `docs/d1-omni.md`), `decider4b` (roudone/Decider-4B: a Qwen3.5-4B trunk of gated-delta-net and gated attention layers with a pointer head; it also takes jaredpalmer/kev's adapter releases, kev-4b and kev-0.8b, merged into their base before calibration: proven on a small fixture only, no calibrated file yet), `sensenova` (SenseNova-Decision-4B: structured text requests, non-causal full attention and a separate classification head), `decider` (Mapika/decider-2b and its sizes: a plain-text prompt, read from the logits of the option letters), `intern` (internlm/Intern-Decision-4B and its sizes: every question in one causal pass, read from the logits of the answer symbols) and `strands` (StrandsAgents/strands-decider-2B: a LoRA release merged into its base, a pointer head behind a layer norm). `h2o` (h2oai/h2o-lightning-4b: full attention, the option letters' logits, a second read of unsure questions and a calibration head that also reads the hidden state). `pplx` (perplexity-ai/pplx-decider-flash-v1.3 and four relatives: the same trunk use as `sensenova`, in either of the releases' two prompt protocols). `lfm2` (LiquidAI/d1-3B on the LFM2.5 trunk: causal convolutions and causal attention, text only), `nemotron` (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16: a Ministral-3 trunk read two-way, one sequence a question), `laya` (convaiinnovations/laya: a 0.42B ModernBERT encoder with a scorer at each option) and `d3` (vllm-sr/d3-mini, -nano, -lite, -edge and grafanalabs/gavel-1-nano: a chat prompt with option codes, the same trunk use as `sensenova`, a 255-row code matrix, text requests). `decider`, `strands`, `lfm2`, `laya` and d1-Omni-2B have a calibrated 8-bit build; `intern`, `h2o`, `pplx`, `d3` and `nemotron` are code only so far. All but `d1`, `lfm2`, `nemotron` and `laya` run on one implementation of the Qwen3.5 trunk (`src/family/qwen35`, `docs/qwen35.md`). The core holds nothing family-specific; a file names its family in its manifest and is refused if this build lacks it. One `gds` binary serves any of them; one process holds one model, so two models are two processes. |
| `sensenova`: prompt and tokens | Token for token the release's own processor on 204 real requests (598k tokens, one whole sequence per question) and 30 synthetic corner cases, including integers beyond 64 bits and the requests both refuse. Its pictures, video frames, boxes and time spans: `docs/multimodal.md`. |
| `sensenova`: integer sums | 208 of 208 GEMMs of the golden request bit-exact with the calibrated 8-bit build on the CPU backend and on SYCL (Arc Pro B70), HIP (R9700), CUDA (RTX 4090) and Vulkan (all three cards), at every level each backend has. Full attention is ABI feature bit 5, implemented by all five backends and held to the conformance test on each card. |
| `sensenova`: answers | 106 held-out requests (399 answers, 219k tokens) against the release's float32 model: mean 0.010 to 0.011, 99th percentile 0.058 to 0.075, largest 0.08 to 0.11, 0.8 to 2.5% of decisions changed, on the CPU backend and all six backend and card pairs. Two correct runs differ from each other by slightly more (mean 0.012 to 0.014), as with `decider4b`. `docs/sensenova.md` has the table and what was not run. |
| `sensenova`: speed | The 106 requests, one at a time: CUDA on an RTX 4090 27.3 s (8,030 tokens/s), HIP on an R9700 32.4 s, SYCL on an Arc Pro B70 39.0 s, Vulkan 72 to 80 s on the three cards. Not deployed; no card has served it over HTTP yet. |
| `decider4b`: prompt and tokens | Token for token the release's own code on 1,143 real requests (727k tokens) and 48 synthetic corner cases, including the 95 requests both refuse for the release's size limits. |
| `decider4b`: integer sums | 208 of 208 GEMMs of the golden request bit-exact on the CPU backend at the stage, block and whole-forward levels, for both 8-bit builds. The coordinator's card runs of the plain build report the same on SYCL (Arc Pro B50), HIP (R9700), CUDA (RTX 4090) and Vulkan (all three). |
| `decider4b`: answers | An 8-bit file of this model sits further from its float model than d1's: mean 0.014 for the equalised build, 0.021 for the plain one (d1: 0.005). See the results below; `docs/decider4b.md` has the cause and what is left. It needs ABI feature level 2, which a backend lists through `glint_get_features`; `gds` refuses the family, naming the missing operation, on a backend without it. |
| `laya`, `lfm2`, d1-Omni-2B: calibrated 8-bit builds | Every product of a real golden request bit-exact on the CPU backend and on SYCL, HIP, CUDA and Vulkan (six backend and card pairs), at each level they have. Held-out real requests of 220k tokens against float32, over the seven runs: laya (545 answers) mean 0.0084 to 0.0093, 2.0 to 2.9% of decisions changed; d1-3B (259) 0.0059 to 0.0068, 0.8 to 1.9%; d1-Omni-2B (262) 0.0056 to 0.0065, 0.4 to 2.3%, and on audio 0.0084 to 0.0095 with 2 to 5 of 144 to 165 changed, all near ties. Tokens a second on an R9700 with HIP: 37,000, 20,000 and 29,000. `docs/laya.md`, `docs/lfm2.md`, `docs/d1-omni.md`. |
| `nemotron` | Prompt token for token the release's on 1,143 real requests (10.1M tokens) and 121 corner cases. The graph is proven on the CPU backend with a small random model at all three levels. **No calibrated file of the real model exists yet**; on the cards only the small model has run, bit-exact on every backend. `docs/nemotron.md`. |
| CPU backend speed | About 250 tokens a second at 16 threads on an EPYC 7532 (AVX2) while other jobs loaded the host: 0.3 requests a second on 800-token requests, and about 130 tokens a second on 10,000-token requests, where attention dominates. llama.cpp on the same CPU was measured earlier at about 1 request a second, so this backend is correct but not yet fast. Only the AVX2 kernel has run on real hardware. |
| HIP / CUDA / Vulkan backends | Behind the ABI and proven on d1 (integer sums bit-exact, answers within the holds): see the Backends table and `kernels/hip/README.md`, `kernels/cuda/README.md`, `kernels/vulkan/README.md`. Each is tuned on its own; only the oracle is shared. |
| Metal backend | All levels and operations written, but for the small-float builds; tested on one M4 with tiny random models only. No real model has run on it, and its speeds were taken in Low Power Mode on a laptop in use (`kernels/metal/README.md`). |
| Block and whole-forward levels of the ABI | Blocks: every backend. Whole forward: CPU (as the stage operations in order, so a fused backend has a reference at each level), CUDA and Vulkan; not SYCL or HIP. |
| `strands`, `decider`: the real 8-bit builds | Calibrated on 329k and 321k tokens of real requests. Integer sums exact on every backend and card (156 of 156). Held-out answers against the releases' float32 models, on the CPU and every card: `strands` mean 0.0048 to 0.0051 over 699 answers, 0.4 to 1.3% of decisions changed; `decider` mean 0.0056 to 0.0060 over 251 answers at the calibrated yes/no temperature, 0 to 1.6% changed (its shipped temperature of 0.05 makes near-ties look far worse: `docs/decider.md`) |
| `strands`, `decider`: speed | 220k tokens of held-out requests, one at a time, for both models: CUDA on an RTX 4090 11.7 s (18,800 tokens/s), HIP on an R9700 17 s, SYCL on an Arc Pro B70 19 s, Vulkan 34 to 42 s on the three cards. Median request under 1,500 tokens 34 to 55 ms, by Vulkan 96 to 132 ms |
| `intern`, `h2o`, kev on the cards | Small calibrated random models only: 26 of 26 integer sums exact on every backend and card at every level it has (`docs/qwen35.md`). No calibrated file of a real model yet. |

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
`gds` on its CPU backend gives 0.005 and 2 for the 8-bit build.


### Decider-4B (204 real requests, 853 answers, against its 32-bit float model)

| Build, run | Mean answer shift | 99th percentile | Largest | Decisions changed (of 853) | Production gates changed (of 174) |
|---|---|---|---|---|---|
| d1q 8-bit, Python simulation | 0.021 | 0.091 | 0.131 | 28 | 7 |
| d1q 8-bit, `gds` CPU backend | 0.021 | 0.083 | 0.099 | 19 | 6 |
| d1q 8-bit with channel equalisation (`w8a8e`), Python simulation | 0.013 | 0.056 | 0.087 | 18 | 4 |
| d1q 8-bit with channel equalisation (`w8a8e`), `gds` CPU backend | 0.014 | 0.055 | 0.086 | 25 | 7 |
| `w8a8e`, `gds` HIP backend, Radeon AI PRO R9700 (float16) | 0.013 | 0.056 | 0.081 | 16 | not counted |
| `w8a8e`, `gds` Vulkan backend, Radeon AI PRO R9700 (float16) | 0.014 | 0.061 | 0.082 | 23 | not counted |
| `w8a8e`, `gds` SYCL backend, Arc Pro B70 (float16) | 0.013 | 0.059 | 0.085 | 26 | not counted |
| `w8a8e`, `gds` Vulkan backend, Arc Pro B70 (float16) | 0.013 | 0.058 | 0.111 | 14 | not counted |
| d1q 8-bit with channel equalisation (`w8a8e`), `gds` CUDA backend, RTX 4090 | 0.013 | 0.059 | 0.137 | 16 | not counted |
| d1q 8-bit with channel equalisation (`w8a8e`), `gds` Vulkan backend, RTX 4090 | 0.013 | 0.061 | 0.105 | 18 | not counted |

Calibrated on 485 other real requests (326k tokens); every integer matrix
(208, about 3.6 billion multiply-adds a token) solved by GPTQ, none rounded.
The evaluation is a sample, not the whole set: 204 requests covering every
purpose in the traffic, because the Python simulation of this model runs at
about 85 tokens a second. The production gates were fitted for d1's answers
and are applied here unchanged, as a yardstick only.

This family's 8-bit file is three to four times further from its float model
than d1's. The cause is not one layer: 128 eight-bit activation quantizers in
a 32-layer trunk, each 35 to 45 dB below its matrix's output. Channel
equalisation (an exact re-scaling folded into the float tensors, then every
matrix solved again) removes a third of the drift. Decisions change in 2 to
3% of answers with either build because this model is undecided often on
these requests: a tenth of its yes/no answers lie within 0.05 of 0.5. Two
correct runs of the same file differ from each other by as much as each
differs from the float model, on every backend and in float16 or float32
alike, so `gds check` holds this family to its own statistics.

The fully 4-bit build is the only one that doubles the multiply rate
everywhere, and post-training calibration does not make it accurate enough on
this model. Closing that gap needs training with the quantizers in the loop.
The mixed builds trade speed for drift roughly in proportion.

## Build and run

    cargo build --release                 # the gds command
    make -C kernels/cpu                   # target/backends/libglint_cpu.so (.dylib on macOS; `brew install libomp` for threads)
    cargo test --release                  # needs no model file

    gds backend --backend cpu --backend-dir target/backends
    gds serve --model <file.d1q.safetensors> --release <release folder> \
              --listen <addr:port> --backend cpu --backend-dir target/backends
    gds check --model <file> --release <folder> --golden <golden file>
    gds check --model <file> --release <folder> --requests <requests.jsonl> \
              --expect <answers.jsonl> --out <answers.jsonl>
    gds tokens --release <folder> --requests <requests.jsonl> --expect <reference dump>

`--release` is the model release's folder (d1: `tokenizer.json`,
`config.json`, `tokenizer_config.json`, `calibration.json`; decider4b: the
release's snapshot, of which `tokenizer/tokenizer.json` is read, the rest
coming from the model file's manifest; lfm2: `tokenizer.json`,
`tokenizer_config.json`). `--backend` is a name
(`libglint_<name>.so`, on macOS `.dylib`, in `--backend-dir`, `$GLINT_BACKEND_DIR`, or beside the
executable) or a path. `--backend-opt "key=value;..."` goes to the backend
unread (the CPU backend takes `threads=N` and `kernel=...`). `--model` may be
given several times: builds differ by hardware, and the one that suits the
device is served. A model file names its family in its manifest; for a file
packed before that, add `--family d1` (or stamp it with `calib/stamp.py`).

`gds check --golden` is the hard gate: integer sums bit for bit, and the
quantizer. `gds check --requests --expect` judges answers over a sample
(mean, 99th percentile, largest difference, decisions changed), with holds
that depend on the backend's float precision; `--tolerance` overrides them.

The API is the one the llama.cpp server gives for this model: the same request
and response JSON with `usage`, HTTP 400 with an `error` object for a bad
request or an over-long input (`--max-tokens`), `GET /health`. Question types
served: `noul`, `choice`, `score` (both families); for `d1` also multiple
choice, a `number` estimated on a `range`, and, with a picture, `box` and
`boxes`. Not served: the reads from the state (`text`, `number` without a
range, `date`), audio.

### Endpoints

| Endpoint | |
|---|---|
| `POST /v1/systemone` | One request: a `state`, its `media` if any, named `questions`. The route the llama.cpp server gives; unchanged for requests without media. |
| `POST /v1/systemone/batch` | `{"requests": [<a systemone body>, ...]}`, 64 at most, answered in order: `{"model", "responses": [...], "usage"}`. A refused request has its `error` object in its place; the others still run. |
| `POST /v1/tokens` | A systemone body in; its token count (media included), forward passes and media sizes out, without running the model. Validates exactly as `/v1/systemone` does. |
| `GET /v1/capabilities` | What this server takes: the model, family and backend, the question types, whether media is served (and if not, why), the limits, the endpoints. |
| `GET /v1/models`, `GET /health`, `GET /healthz` | The model's name; liveness. |

### Pictures and video

Every model here whose release has a vision tower reads pictures: `d1`, `lfm2`,
`d3`, `pplx`, `intern`, `h2o`, `sensenova`, `decider` and `strands`; `d1`, `d3`
and `sensenova` read video too. `docs/multimodal.md` has each one's limits and
checks. Their towers run on every backend and card here. Pictures were compared
with float32 there for `d1`, `lfm2`, `decider`, `strands` and `sensenova`;
`intern`, `h2o` and `pplx` have no calibrated file that passes, or none at all.
The model needs its vision file:

    python3 calib/vision_pack.py <release folder> d1-2b.vision.safetensors
    gds serve --model <file.d1q.safetensors> --vision d1-2b.vision.safetensors \
              --release <release folder> --listen <addr:port> --backend cpu \
              [--media-dir <folder>] [--ffmpeg <path to ffmpeg>]

    POST /v1/systemone
    {
      "state": "A shelf in the store room.",
      "media": [
        "data:image/png;base64,iVBORw0...",
        {"type": "image", "path": "shelf/cam3.png"},
        {"type": "video", "fps": 30, "frames": ["data:image/png;base64,...", "..."]},
        {"type": "video", "data": "data:video/mp4;base64,AAAAIGZ0eXA..."}
      ],
      "questions": {
        "damaged": {"type": "noul", "instructions": "Is any box damaged?"},
        "red_one": {"type": "box", "instructions": "The red box."},
        "all": {"type": "boxes", "instructions": "Every box.", "max": 4}
      }
    }

    "red_one": {"type": "box", "box": {"top": 0.212, "bottom": 0.538, "left": 0.1, "right": 0.42},
                "found": 0.97, "confidence": 0.81}

- The vision weights are the release's own, copied byte for byte by
  `calib/vision_pack.py` into a file every build of the model shares
  (`--vision`), or into a copy of a model file (`--into`). Nothing in them is
  quantized. A server without them serves text and refuses media.
- Pictures are PNG or JPEG, inline as a `data:` URL or base64. **gds never
  fetches a URL**: any other scheme is HTTP 400. `{"path": ...}` is taken
  only with `--media-dir`, and only for files under that folder.
- A video is its frames with their `fps`, or, with `--ffmpeg`, a file
  (MP4 / MOV, WebM / Matroska; H.264, HEVC, VP8, VP9, AV1, MPEG-4). gds
  links no video decoder: it runs the FFmpeg you name as a separate,
  short-lived process that may open that one file and nothing else, and has
  only the frames the model samples decoded.
- Limits (HTTP 400 beyond them): `--max-media` 8 items, `--max-frames` 64,
  `--max-media-bytes` 16 MiB a picture, `--max-image-pixels` 40 M,
  `--max-video-bytes` 32 MiB, `--max-video-seconds` 300, `--video-timeout`
  60 s, and `--max-tokens` for the whole sequence, picture tokens included.
- Audio, for d1-Omni-2B only: `{"type": "audio", "data": ...}` in `media`, or
  as a question's `instructions` (a question asked aloud). WAV, or with
  `--ffmpeg` MP3, FLAC, Ogg, AAC, M4A and WebM; at most `--max-audio-seconds`
  300 and `--max-audio-bytes` 32 MiB. The weights are a file of their own
  (`calib/audio_pack.py`, `--audio`). It runs on the CPU backend; the code for
  the cards has not been run on one. `docs/d1-omni.md`.
- `gds media` holds the processor to the release's (tokens, pixels, mel
  frames); `gds vision` holds the encoders' output to the float model's.

`docs/multimodal.md` has the contract in full, the design, every gate's
figures, what a device backend must implement, and what is not done.


## Converted models

Calibrated `d1q` files, with the small release files `gds` reads beside them and each model's
own licence:

| Model | Repository | Builds |
|---|---|---|
| LiquidAI d1-2B | [NeuralNotwerk/d1-2B-Glint-d1q](https://huggingface.co/NeuralNotwerk/d1-2B-Glint-d1q) | 8-bit (`w8a8`), mixed 4-bit (`mixB`) |
| roudone/Decider-4B | [NeuralNotwerk/Decider-4B-Glint-d1q](https://huggingface.co/NeuralNotwerk/Decider-4B-Glint-d1q) | equalised 8-bit (`w8a8e`) |
| sensenova/SenseNova-Decision-4B | [NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q](https://huggingface.co/NeuralNotwerk/SenseNova-Decision-4B-Glint-d1q) | 8-bit (`w8a8`) |
| StrandsAgents/strands-decider-2B-hobson-v21 | [NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q](https://huggingface.co/NeuralNotwerk/strands-decider-2B-hobson-v21-Glint-d1q) | 8-bit (`w8a8`) |
| Mapika/decider-2b | [NeuralNotwerk/decider-2b-Glint-d1q](https://huggingface.co/NeuralNotwerk/decider-2b-Glint-d1q) | 8-bit (`w8a8`); yes/no temperature 0.05 as in the release (`docs/decider.md`) |
| convaiinnovations/laya | [NeuralNotwerk/laya-Glint-d1q](https://huggingface.co/NeuralNotwerk/laya-Glint-d1q) | 8-bit (`w8a8`); reads 512 tokens a question, as the release does (`docs/laya.md`) |
| LiquidAI/d1-Omni-2B | [NeuralNotwerk/d1-Omni-2B-Glint-d1q](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q) | 8-bit (`w8a8`), with the vision and audio files; audio changes more decisions than our limit (`docs/d1-omni.md`) |

Golden-vector files are not published: they hold a real request. `calib/golden.py` makes one from your own.

## Which build runs where

The [support matrix](#support-matrix) has every model. `docs/builds-matrix.md` has every build with its figures, what each
card has in hardware, and what the names mean.

d1-2B in full:

<!-- builds:d1-2b -->
Evaluated on 639 held-out real requests, 3,333 answers. Differences of a cell are against the Python integer simulation (its own distance from the float32 release is the build's): mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) |
|---|---|---|---|---|---|---|---|---|---|
| **w8a8**<br>simulation against float32: 0.0049 / 0.029 / 0.059, 11 changed, gates 1 of 449 | **correct, slow** (EPYC 7532, 16 threads); 0.0052 / 0.029 / 0.069; 253 tokens/s | **runs cleanly** (Arc Pro B50 and B70); 0.0044 / - / 0.032; B50 33 / 266 / 1,800 ms, B70 18 / 124 / 1,100 ms at 109 / 2,346 / 9,288 tokens; 42 requests | **runs cleanly** (Radeon AI PRO R9700); 0.0054 / 0.030 / 0.081, 11 changed; 10 / 75 / 330 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (RTX 4090); 0.0055 / 0.032 / 0.085, 18 changed; 8 / 80 / 419 ms at 109 / 2,346 / 9,288 tokens | native, untested by us | **runs cleanly** (Arc Pro B50); 0.0056 / 0.029 / 0.083, 16 changed; 33 / 432 / 2,400 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (Radeon AI PRO R9700); 0.0056 / 0.031 / 0.112, 13 changed; 16 / 158 / 818 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (RTX 4090); 0.0056 / 0.032 / 0.078, 12 changed; 29 / 210 / 1,286 ms at 109 / 2,346 / 9,288 tokens | built; no real model has run on Metal yet |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) |
| w4a8 | not built | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel untested by us) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel proven on tiny models) |
| **mixed int4 / int8**<br>mixB: layers 16-23 (convolution and feed-forward) at 4 x 4<br>simulation against float32: 0.0117 / 0.055 / 0.118, 26 changed, gates 6 of 449 | built, not run here | **runs cleanly** (Arc Pro B70); 0.0091 / 0.046 / 0.119, 28 changed; 18 / 117 / 1,093 ms at 109 / 2,346 / 9,288 tokens | **runs cleanly** (Radeon AI PRO R9700); 0.0091 / 0.049 / 0.117, 33 changed; 31.4 s for the 639 requests (w8a8: 33.5 s) | **runs cleanly** (RTX 4090); 0.0092 / 0.047 / 0.115, 27 changed; 7.7 / 74 / 407 ms at 109 / 2,346 / 9,288 tokens | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet |
| **w4a4**<br>simulation against float32: 0.0771 / 0.579 / 0.928, 266 changed, gates 50 of 449 | built, not run here | **outside limits** (Arc Pro B70); 0.0303 / 0.238 / 0.286, 4 changed; 50 requests, 232 answers | runs, accuracy not judged (Radeon AI PRO R9700); 26.1 s for the 639 requests; the build itself fails accuracy | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet |
| fp8 | not built | not built | not built | not built (kernel runs; products outside our tolerance, open) | not built (kernel untested by us) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a Mac) |
| mxfp8 | not built | not built | not built | not built (kernel runs; products outside our tolerance, open) | not built (kernel untested by us) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a Mac) |
| mxfp4 | not built | not built | not built | not built (kernel runs; products outside our tolerance, open) | not built (kernel untested by us) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a Mac) |
| mxfp4 + fp8 | not built | not built | not built | not built (kernel runs; products outside our tolerance, open) | not built (kernel untested by us) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a Mac) |
| nvfp4, weights and activations (native on NVIDIA Blackwell only) | not built | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built | not built (kernel native, untested by us) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a card) | not built (kernel written, never run on a Mac) |
<!-- /builds:d1-2b -->

## What is here

| Path | Contents |
|---|---|
| `src/` | The host (Rust). A generic core: the HTTP server, the `/v1/systemone` contract, backend loading, `gds check`. Model families under `src/family/` supply the prompt, the layer graph and the answer read; `d1` (LiquidAI d1 / LFM3), `decider4b` (roudone/Decider-4B), `sensenova` (SenseNova-Decision-4B), `decider` (Mapika/decider-2b), `intern` (internlm/Intern-Decision-4B), `strands` (StrandsAgents/strands-decider-2B) `h2o` (h2oai/h2o-lightning-4b), `pplx` (perplexity-ai/pplx-decider-flash-v1.3 and its relatives), `lfm2` (LiquidAI/d1-3B), `nemotron` (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16), `laya` (convaiinnovations/laya) and `d3` (vllm-sr/d3-mini and its relatives); all but `d1`, `lfm2`, `nemotron` and `laya` share the Qwen3.5 trunk in `src/family/qwen35/`. No device or vendor code. |
| `src/media/` | Media in a request, for every family: sources and limits (inline only, or files under a named folder; nothing is fetched), PNG and JPEG decoding, the two resamplers the releases use, WAV files and the audio resampler, and video and compressed audio through FFmpeg as a separate process. `src/family/vision.rs` is the picture and video processor most releases share, `src/family/qwen35/tower.rs`, `lfm2/tower.rs` and `d1/tower.rs` the three vision towers; in `src/family/d1/` `mel.rs` and `audio.rs` are d1-Omni's audio features and encoder. |
| `kernels/glint_backend.h` | The one C ABI between the host and a device backend, with the reasoning for its shape. |
| `kernels/cpu/` | CPU backend (`libglint_cpu.so`): plain C++, exact integer sums, float32 around them. The device-free oracle, and a supported way to serve: the integer GEMM picks an exact SIMD kernel at run time (AVX2 tested; AVX-512, VNNI and NEON kernels written but never run on such hardware, so each is checked against the scalar kernel when the device opens). |
| `kernels/metal/` | Apple Metal backend (`libglint_metal.dylib`): every level and operation; tested on one M4 with tiny random models, no real model yet. |
| `kernels/sycl/` | Intel SYCL backend (`libglint_sycl.so`): stage and block levels, ABI feature levels 2, 3 and 4. See its README for build, options and measurements. |
| `kernels/hip/`, `kernels/cuda/`, `kernels/vulkan/` | The AMD, NVIDIA and Vulkan backends, each with its own README (build, options, measurements). |
| `kernels/probe/` | SYCL ESIMD program that checks `dpas` at every precision against a CPU reference and measures its rate. |
| `calib/` | The `d1q` integer format and its calibration: GPTQ-solved codes, one scale per weight row, no zero point, Hadamard-rotated activations. No weight is ever rounded. Also `vision_pack.py` and `audio_pack.py` (the vision and audio weights, copied), `audio_requests.py` (synthetic clips and requests), `audio_encoder_ref.py` (the release's audio encoder on `gds`'s own frames), `media_ref.py` and `vision_ref.py` (the release's own tokens, pixels, features and answers for requests with media), `tiny.py` and `tiny_requests.py` (a small random d1 release and its request sets, to run every step in minutes), `tokens_ref.py` (the release's own token ids, for `gds tokens --expect`) and `edge_requests.py` (synthetic prompt corner cases). `calib/decider4b/` is the same for Decider-4B, with its channel equalisation; `calib/sensenova/`, `calib/decider/`, `calib/intern/`, `calib/strands/`, `calib/h2o/`, `calib/pplx/`, `calib/lfm2/`, `calib/nemotron/`, `calib/laya/` and `calib/d3/` are the same for those families. |
| `skills/` | `glint-add-model`: an agent skill (a `SKILL.md`) with the whole procedure for adding a model or a new family, from reading the release to proving it on every backend. |
| `AGENTS.md`, `docs/codemap/` | Guidance for coding agents, and call graphs of the project made by [cgg](https://github.com/NeuralNotwerk/cgg) on every commit (`scripts/codemap.sh`, `.githooks/pre-commit`) |
| `tests/` | `backend_conformance.rs`: every ABI operation against plain arithmetic on small synthetic tensors, for any backend library. `qwen35_graph.rs`: the Qwen3.5 trunk as each family uses it, on synthetic containers, every level against the stages; `lfm2_graph.rs`, `nemotron_graph.rs` and `laya_graph.rs`: the same for those families. `plain_attention.rs`: the rotary table and the attention block without norms. `model_file.rs`: the golden check at every level (ignored unless given a model). |
| `docs/d1-omni.md` | LiquidAI/d1-Omni-2B: its differences from d1-2B, audio input, conversion, results, what is not done. |
| `docs/multimodal.md` | Pictures and video: what the multimodal releases take, the request contract, the design, every gate's figures, what a device backend must implement, what is not done. |
| `docs/` | `qwen35.md`: the shared Qwen3.5 trunk and what each family does with it. `decider4b.md`, `sensenova.md`, `decider.md`, `intern.md`, `strands.md`, `h2o.md`, `pplx.md` and `d3.md`: the families on it (model, integer and float parts, ABI needs, calibration, results). `lfm2.md`: LiquidAI/d1-3B. `nemotron.md`: NVIDIA-Nemotron-3.5-Decision-8B. `laya.md`: convaiinnovations/laya. Working notes: the calibration ledger, the launch-setting benchmarks and the llama.cpp SYCL review. Not yet tidied for readers outside the original machine. |


## Roadmap

1. 8-bit weights and activations on Intel Arc, serving real requests.
2. Speed and tail-latency measurements against the general server it
   replaces, on the same requests.
3. Mixed 8-bit / 4-bit builds, then quantizer-in-the-loop training for full
   4-bit.
4. AMD and NVIDIA backends, each from its own probe and its own design
   (`docs/prior-art-kernels.md`).
5. A second model family: done on the CPU backend (`decider4b`, 8-bit). Open:
   its answers on each card over the request sample, and the remaining
   distance from the float model (wider activations, or a per-head factor in
   the gated delta net's output norm; both are ABI additions).
6. Metal with real models, ARM CPUs and Rockchip NPUs.
7. Pictures and video: done for `d1` on the CPU backend and on the cards
   (`docs/multimodal.md` section 9), and for `lfm2`, `decider`, `strands` and
   `sensenova`. Open: the reads from the state (`text`, `number`, `date`);
   pictures with real `intern`, `h2o` and `pplx` models on the cards.
8. `sensenova`: served runs on the cards, the whole-forward level on SYCL
   and HIP, and builds other than the calibrated 8-bit one.

## Data

Calibration and evaluation sets are built from real traffic and are not part
of this repository.

## Licence

Apache-2.0. Model weights keep their own licences.
