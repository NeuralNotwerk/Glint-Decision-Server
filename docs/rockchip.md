# Glint on Rockchip (RK3588)

What the chip's three processors can do for a decision model, measured on one board with an RK3588S in December 2026, and
what the backend is because of it. The code: `kernels/rockchip/` (its README has how to build and run it).

**In short.** The NPU multiplies int8 matrices and returns the exact int32 sums, through the driver in the mainline kernel, with no
vendor software and no root. So the backend puts the matrix products there and leaves the rest to the CPU. The Mali GPU works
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
steady load on this board. With the NPU taking the products, the longest runs (under a minute) peaked at 67 C. How it behaves under steady load for
many minutes has not been measured. The CPU's clock stayed at its full 2.4 GHz in every timed run.

## What the NPU is

A convolution engine in the manner of NVIDIA's NVDLA: a unit that reads rows and kernels into a 384 KiB buffer, a multiplier array, and
a post-processing unit that normally adds, scales and rounds to int8. A matrix product is a convolution with a 1x1 kernel.

- **It returns raw sums.** With every post-processing stage bypassed and the output precision set to int32 or float32, the sums come
  out as they are. The usual use of the chip, and the open TensorFlow Lite path (Mesa's Teflon), return rounded int8, which Glint cannot use.
- **They are exact.** 135 combinations of shape and pattern, among them -128 x -128 everywhere, up to 9728 inputs and 512 outputs, and
  the same again with kernels kept in the buffer between tasks: every sum equal to the CPU's, no byte written outside the output.
- **They cannot wrap.** An int32 sum of int8 products needs 131072 inputs to wrap. The buffer holds a group of 32 kernels only up to 11264
  inputs. So nothing has to be cut along the inputs; whether the hardware would saturate or wrap cannot be asked of it in one task.
- **fp16 products** come back as float32 within 2e-6 of the products' root sum of squares, on every E4M3 code and with subnormal weights. The
  CPU's own float32 loop is within 0.5e-6.
- **Shapes.** Inputs in multiples of 32, outputs in multiples of 32 (int8) or 16 (fp16). Another count of outputs stalls the core until the
  driver resets it after half a second. The backend pads, and refuses anything else.
- **Three cores, one job each.** The driver gives a job to one core and runs the jobs of one open file one after another, and a buffer
  belongs to the file it was made with. So the backend opens the node three times and gives each core a third of the outputs. The
  rows are laid out three times for that, which is cheap; the weights are held once.
- **Memory is what limits it.** A core reads the whole weight for every product. At 1 row the NPU does 19 x10^9 a second, at 4 rows 70, at 16
  rows 261, at 64 rows 636. Below 12 rows two A76 cores are faster, and the backend uses them.

### The driver

`rocket` has four calls: make a buffer, submit a job, wait for a buffer, hand a buffer back. A job is a list of tasks, a task a list of
register writes. The driver does not look into them, so any program of the unit can be submitted, not only Mesa's. An
IOMMU keeps the NPU inside the buffers of the file that submitted the job.

A core that stalls is reset after 500 ms and **its job is reported as finished without an error**. The backend sees it by a mark it leaves in
the output. In four such resets, caused by early trials with counts of kernels that break the rule above, later jobs were right and nothing else on the board was affected.

### The clock

On the kernel measured, the NPU's clock follows its load between 200 MHz and 1 GHz, and goes up only when the NPU is busy nearly all the
time. A model's forward pass alternates between NPU and CPU, so **the NPU stays at 200 MHz while serving**. The figures below were
measured that way. With the clock held up by a second load, laya was 5 to 8% faster: the CPU's part is what remains.

## What a model gains

laya (0.42B parameters, 512 tokens at most), the published files, served over HTTP on the board, one request at a time, two A76 threads
in both columns. Tokens a second, best of three or more.

| build | tokens | CPU | CPU + NPU |
|---|---|---|---|
| w8a8 | 54 | 99 | 202 |
| | 139 | 92 | 189 |
| | 271 | 87 | 165 |
| | 499 | 78 | 133 |
| w4a8 | 54 | 99 | 203 |
| | 139 | 89 | 189 |
| fp8 | 54 | 26 | 196 |
| | 139 | 25 | 175 |
| mxfp4 (all 4-bit) | 54 | 26 | 192 |
| | 139 | 25 | 176 |

The integer builds' answers are the CPU backend's to the last digit. laya's `fp8` answers differ from the CPU's by 0.020 on average
(30 synthetic answers, largest 0.096). That is this file's own noise and not the NPU's error: its answers move by 0.0195 when every input is
changed by a millionth ([laya.md](laya.md)).

At 165 tokens the products took 67% of the CPU backend's time and take 36% now. The rest is the CPU's: attention (float32) 37%, the
quantizer 15%, the activation 9%. That is where the next gain is.

## The number formats

| Format | On the NPU | Kind of limit |
|---|---|---|
| int8 x int8 | native, exact | |
| int4 x int8 | widened to int8, exact | **software**: the vendor's library lists int8 x int4 -> int32, but which register values ask for it is not published |
| int4 x int4 | widened to int8, exact | **software**, and doubtful: the vendor lists int4 x int4 -> int16 only, whose sum can wrap from 512 inputs on (64 x 512 = 2^15), so it would have to be cut |
| FP8, MXFP8, MXFP4, NVFP4 | decoded to fp16, exactly; float32 sums | **hardware**: the vendor's list has no 8- or 4-bit float |
| bfloat16 weights | not used | the vendor lists bfloat16 as an output only |

A native int4 weight would halve what is read from memory, which is what limits the NPU. It needs either documentation or trials of
unknown register values, each of which may stall a core. We did not make such trials on a board that does other work.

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

- The CPU's part: attention, the quantizer and the activation in NEON; or attention's products as fp16 on the NPU.
- int4 on the NPU, on a board that may stall.
- Memory: the CPU keeps its copy of every weight, for products of few rows. A 2B model at 8 bits needs about 4 GB for the two copies.
- Other chips. The RK3576 has a similar NPU that the driver does not support yet; the RK356x has other shape rules.
- Larger models have not been run on the board: only laya, and small random models of all families.

## Sources

- Linux, `drivers/accel/rocket` and `include/uapi/drm/rocket_accel.h`: the calls, the jobs, the reset.
- Mesa, `src/gallium/drivers/rocket`: `registers.xml` (names and fields of every register we write), `rkt_regcmd.c` (their order),
  `rkt_task.c` (keeping kernels in the buffer). MIT.
- Rockchip, `rknn_matmul_api.h` in `airockchip/rknn-toolkit2`: the list of products and their shape rules.
- [mtx512/rk3588-npu](https://github.com/mtx512/rk3588-npu) (GPL-3): an earlier matrix product on this NPU, through the vendor's kernel driver. Read, not copied.
- Our own measurements: `kernels/probe/rocket/npu_matmul.c`, `kernels/probe/vulkan`.
