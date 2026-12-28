# Glint on Rockchip (RK3588)

What the chip's three processors can do for a decision model, measured on one board with an RK3588S in December 2026, and
what the backend is because of it. The code: `kernels/rockchip/` (its README has how to build and run it).

**In short.** The NPU multiplies int8 matrices and returns the exact int32 sums, through the driver in the mainline kernel, with no
vendor software and no root. So the backend puts the matrix products there and computes the rest on the CPU, in NEON. laya runs at 500 tokens a
second and a 2B model at 230, 5 to 7 times what two of the CPU's cores do alone in 8 bits. The Mali GPU works
with our Vulkan backend as it is, and is slower than two of the CPU's cores.

## The three routes, side by side

One int8 product, 128 rows x 1024 inputs, exact sums; the CPU and the GPU on the outputs that suit them.

| | x10^9 products a second | Exact | Needs |
|---|---|---|---|
| CPU, one Cortex-A76, `sdot` | 28 | yes | nothing |
| CPU, two Cortex-A76 | 53 | yes | nothing |
| CPU, four Cortex-A55 | 13 | yes | nothing |
| Mali-G610 MC4, Vulkan, 4x8 packed dot product | 43 | yes | Mesa's PanVK |
| **NPU, three cores**, bare products back to back | **722** | yes | the `rocket` driver and access to its node |
| NPU, fp16 x fp16 -> float32 (64 rows) | 294 | within 2e-6 | the same |

Four A76 cores are not in the table: the board measured passes 70 C within seconds under four busy cores. Two are held for about a
minute; kept busy for several, they reach 75 C as well, and our guard paused them there again and again. So the CPU alone is no way to serve
steady load on this board. With the NPU taking the products, two threads can: see [below](#heat).

## What the NPU is

A convolution engine in the manner of NVIDIA's NVDLA: a unit that reads rows and kernels into a 384 KiB buffer, a multiplier array, and
a post-processing unit that normally adds, scales and rounds to int8. A matrix product is a convolution with a 1x1 kernel.

- **It returns raw sums.** With every post-processing stage bypassed and the output precision set to int32 or float32, the sums come
  out as they are. The usual use of the chip, and the open TensorFlow Lite path (Mesa's Teflon), return rounded int8, which Glint cannot use.
- **They are exact.** 175 combinations of shape and pattern in int8, among them -128 x -128 everywhere, up to 9728 inputs and 512 outputs, 70 in
  int4, and the same again with kernels, and with rows, kept in the buffer between tasks: every sum equal to the CPU's, no byte written outside the output.
- **They cannot wrap.** An int32 sum of int8 products needs 131072 inputs to wrap. The buffer holds a group of 32 kernels only up to 11264
  inputs. So nothing has to be cut along the inputs; whether the hardware would saturate or wrap cannot be asked of it in one task.
- **fp16 products** come back as float32 within 2e-6 of the products' root sum of squares, on every E4M3 code and with subnormal weights. The
  CPU's own float32 loop is within 0.5e-6.
- **int4 x int4 comes back as int16**, exact (precision code 6, which no public source names; found on the first try, with a hardware watchdog armed). An int16 sum
  can wrap, so the backend cuts a weight along its inputs until 8 x the sum of absolute codes of every kernel stays under 32000.
- **It cannot do more of a layer for us.** Glint scales each sum by a float32 factor of its row and one of its output and rounds once. Every
  multiplier behind the sums takes 16 bits (`BS_MUL_OPERAND`, `BN_MUL_OPERAND`, `EW_OP_CVT_SCALE`, `OUT_CVT_SCALE` in Mesa's description), and its activations come
  from a table. Neither can give the same bits, so nothing of it is used. This is read from the registers, not tried.
- **A row takes whole 64-byte entries of the buffer.** A tile planned from the bare size of its rows runs into the kernels, and the sums are wrong without
  any error. Our first version did that for int8 widths that are odd multiples of 32. No model file has one.
- **Shapes.** Inputs in multiples of 32, outputs in multiples of 32 (int8), 64 (int4) or 16 (fp16). Another count of outputs stalls the core until the
  driver resets it after half a second. The backend pads, and refuses anything else.
- **Three cores, one job each.** The driver gives a job to one core and runs the jobs of one open file one after another, and a buffer
  belongs to the file it was made with. So the backend opens the node three times and gives each core a third of the outputs. The
  rows are laid out three times for that, which is cheap; the weights are held once.
- **Memory is what limits it.** A core reads the whole weight for every product. The tiles are walked so that each step keeps the kernels or the rows of the one before (`DATA_REUSE`), which took 14% off the waiting at 165 tokens. At 1 row the NPU does 19 x10^9 a second, at 4 rows 70, at 16
  rows 261, at 64 rows 636. Below 12 rows two A76 cores are faster, and the backend uses them.

### The driver

`rocket` has four calls: make a buffer, submit a job, wait for a buffer, hand a buffer back. A job is a list of tasks, a task a list of
register writes. The driver does not look into them, so any program of the unit can be submitted, not only Mesa's. An
IOMMU keeps the NPU inside the buffers of the file that submitted the job.

A core that stalls is reset after 500 ms and **its job is reported as finished without an error**. The backend sees it by a mark it leaves in
the output. In four such resets, caused by early trials with counts of kernels that break the rule above, later jobs were right and nothing else on the board was affected.

### The clock

On the kernel measured, the NPU's clock follows its load between 200 MHz and 1 GHz, and goes up only when the NPU is busy nearly all the
time. A model's forward pass alternates between NPU and CPU, so **the NPU stays at 200 MHz for 98% of the time while serving**. All figures below were
measured that way. With the clock held at 1 GHz by a load on one of its cores, the waiting for products fell from 779 to 437 ms (four requests of
165 tokens), and 499 tokens ran at 463 instead of 390 a second. Root can hold the clock up (`min_freq` of the NPU's devfreq node); we did not, and the
backend does not try.

## What a model gains

The published files, served over HTTP on the board, one request at a time. Tokens a second, best of six; medians are 1 to 30% lower, most with four threads;
the board had its other services running. The CPU column is the CPU backend on two A76, best of three or more (d1: one request each, the first one cold).

| model, build | tokens | CPU, 2 threads | NPU, 2 threads | NPU, 4 threads |
|---|---|---|---|---|
| laya w8a8 (0.42B) | 54 | 99 | 368 | 576 |
| | 139 | 92 | 355 | 492 |
| | 271 | 87 | 319 | 505 |
| | 499 | 78 | 308 | 397 |
| laya w4a8 | 54 | 99 | 335 | 583 |
| | 139 | 89 | 352 | 541 |
| | 271 | | 322 | 499 |
| | 499 | | 307 | 396 |
| laya fp8 | 54 | 26 | 291 | 414 |
| | 139 | 25 | 314 | 420 |
| | 499 | | 267 | 380 |
| laya mxfp4 (all 4-bit) | 54 | 26 | 304 | 394 |
| | 139 | 25 | 319 | 415 |
| | 499 | | 261 | 378 |
| d1-2B w8a8 | 49 | 32 | 196 | 208 |
| | 134 | 35 | 189 | 214 |
| | 494 | | 186 | 233 |
| d1-2B int4 (critical sections int8) | 49 | 32 | 200 | 195 |
| | 134 | 33 | 190 | 223 |
| | 494 | | 185 | 233 |

**Against the CPU backend.** The products are the CPU's to the last bit in the integer formats: with `fast=off` all 30 synthetic answers of laya's `w8a8` are identical, and
so they are with every product as int4 or int8 on the NPU. With the NEON attention and activation they differ by 0.0092 on average (largest 0.037, 1 decision of
30): against float64 the NEON attention is within 8.3e-7 of the result's size and the plain loops within 3.7e-7, the activation as close as theirs, and laya multiplies what is
left. `fp8` differs by 0.020 with `fast=off`, as much as two other correct runs do (x86 against arm64: 0.021), and by 0.031 without, because of one answer: a probability of 0.94
became 0.54. Either NEON operation alone leaves it at 0.94. On the plain x86 backend, inputs moved by a ten-millionth put the same answer anywhere from
0.11 to 0.95 (16 trials), so it is the file that is unstable there; laya's `fp8` is not accurate enough to serve anyway ([laya.md](laya.md)).
`fast=off` gives the CPU backend's integer answers where that matters. Accuracy against the
float model was not measured here: our evaluation data does not go to the board.

**Where the time goes** (laya `w8a8`, 165 tokens, 4 threads): products 67%, more than half of it waiting for the NPU and a quarter reading the sums back; attention 14%, activation 7%,
quantizer 6%.

**Requests together.** Requests that wait for the device run as one pass where a family's questions are independent (laya), and so does the batch route. Eight callers at
once gained 8% (51 tokens each); one batch of 48 gained nothing: the products get faster, but passes of thousands of rows leave the CPU's caches.

### Heat

laya `w8a8`, 277-token requests without a pause:

| threads | tokens a second | temperature |
|---|---|---|
| 2 | 302 to 305 in every one of nine minutes | 66 C after one minute, 67 to 69 C after that |
| 4 | 446 in the first minute | 75 C after 68 seconds, where our guard paused it, and again within ten seconds of each resume |

So two threads for steady load, four for short bursts. In one earlier run a fault in the guard left four threads running past 75 C; they
reached 79 C a minute later, where it stopped them.

## The number formats

| Format | On the NPU | Kind of limit |
|---|---|---|
| int8 x int8 | native, exact | |
| int4 x int8 | widened to int8, exact; with `int4=on` as int4 x int4, exact | **not known**: the vendor's list has int8 x int4 -> int32 and does not say for which chips; we did not look for its register values. An 8-bit code is cut in two 4-bit ones, 16 h + l + 8, a row each |
| int4 x int4 | widened to int8, exact; native with `int4=on` | |
| FP8, MXFP8, MXFP4, NVFP4 | decoded to fp16, exactly; float32 sums | **hardware**: the vendor's list has no 8- or 4-bit float |
| bfloat16 weights | not used | the vendor lists bfloat16 as an output only |

`int4=on` halves what the 4-bit weights take in memory, and is not faster with 8-bit activations: there are twice the sums to read back. laya `w4a8` ran at
410 / 427 / 441 / 407 tokens a second against 592 / 578 / 507 / 394 without it (4 threads), and level with 2 threads. So it is off by default. No public
file has 4-bit activations throughout, where it should help; not measured.

## The other ways in

**Vendor library** (`librknnrt`, `rknn_matmul_api.h`). It has the same products, int4 included, with a matmul interface close to what Glint
needs. It works only with Rockchip's own kernel driver, `rknpu`, which the mainline kernel does not have: the board would need Rockchip's
kernel or that driver built for its kernel, either of them in place of `rocket`. The library is a closed binary under Rockchip's own licence. Not tried.

**Mali-G610** (Vulkan, `kernels/vulkan` unchanged, Mesa 27.0's PanVK). Conformance and the graph tests pass, with float16 and with float32.
The driver has 8-bit integers, float16 and an accelerated 4x8 dot product, and no cooperative matrix, so there is no matrix unit to reach. At
43 x10^9 products a second it is behind two A76 cores, and laya's `w8a8` runs at 80, 62 and 64 tokens a second at 54, 139 and 271
tokens where the CPU does 99, 92 and 87. It would only help if the CPU has to be kept free.

**CPU alone.** Always there: `sdot` on the A76 and the A55. This chip has neither `i8mm` nor SVE. The kernel uses about a third of what an A76
could do; packing the weights in tiles could come close to doubling it.

## What is open

- The clock: a way to keep the NPU busy enough with real work, or the owner's setting.
- Reading the sums back: 30% of the CPU's work now.
- Attention's products on the NPU: not done. At 64 inputs the NPU does 76 to 80 x10^9 fp16 products a second, because the sums are as large as the inputs; by estimate the whole
  would take what the NEON version takes, with fp16 inputs instead of float32.
- Other chips. The RK3576 has a similar NPU that the driver does not support yet; the RK356x has other shape rules.
- Real files of other families: only laya and d1-2B ran, and small random models of all twelve.

## Sources

- Linux, `drivers/accel/rocket` and `include/uapi/drm/rocket_accel.h`: the calls, the jobs, the reset.
- Mesa, `src/gallium/drivers/rocket`: `registers.xml` (names and fields of every register we write), `rkt_regcmd.c` (their order),
  `rkt_task.c` (keeping kernels in the buffer). MIT.
- Rockchip, `rknn_matmul_api.h` in `airockchip/rknn-toolkit2`: the list of products and their shape rules.
- [mtx512/rk3588-npu](https://github.com/mtx512/rk3588-npu) (GPL-3): an earlier matrix product on this NPU, through the vendor's kernel driver. Read, not copied.
- Our own measurements: `kernels/probe/rocket/npu_matmul.c`, `kernels/probe/vulkan`.
