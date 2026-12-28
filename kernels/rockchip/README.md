# Glint Rockchip backend

`libglint_rockchip.so`: the CPU backend with its matrix products on the NPU of the RK3588 and RK3588S, and its attention,
quantizers and activations in NEON. It needs no vendor library and no root: the NPU is reached through `rocket`, the driver in the mainline kernel, by register programs of our own.

    make -C kernels/rockchip                                              on the board
    make -C kernels/rockchip CXX=aarch64-linux-gnu-g++ OUT=<dir>          on another machine
    gds serve --backend rockchip --backend-opt threads=2 ...

| File | |
|---|---|
| `rocket_matmul.h` | One product as a register program; the ioctls. The sources of every register are named there (Mesa and the kernel's header, both MIT). |
| `rocket_npu.hpp` | Cutting a product to the NPU's memory and over its three cores; layouts, jobs, checks. |
| `offload.hpp` | The seam: what `../cpu/glint_cpu.cpp` asks of an offload unit. What is not here runs there, unchanged. |
| `neon_ops.hpp` | Attention, the quantizers, GELU, GEGLU and SwiGLU in NEON. The quantizers give the CPU backend's codes bit for bit; the others differ in the last digits. |
| `../probe/rocket/npu_matmul.c` | The probe: exactness by shape and pattern, and rates. It runs the same register program. |

## Needs

- Linux with `rocket` (`/dev/accel/accel0`; mainline from 6.18) and read-write access to that node, which is usually the group `render`.
- An RK3588 or RK3588S. Other Rockchip chips have other register programs and are refused by name.
- Memory: a weight lies in the NPU's memory only. Those that products of few rows need are read back for the CPU, up to `twice=MiB` (256).

## Options

`threads=N` and `kernel=NAME` as in the CPU backend. On a chip with fast and slow cores, pin the process to the fast ones (`taskset`).
`npu=off` runs every product on the CPU, `fast=off` the rest in the CPU backend's plain loops (to compare). `npu-rows=N` sends products of N rows and more to the NPU, 1 sends all of them. The default is the
measured crossover: 12 rows for integers, 2 for the float formats. `int4=on` holds 4-bit weights as int4: half the memory, not faster
(see `../../docs/rockchip.md`). Options are separated by `;`.

## What runs how

| Format | On the NPU | Sums |
|---|---|---|
| int8 x int8 | as it is | int32, exact |
| int4 x int8, int4 x int4 | widened to int8; with `int4=on` as int4 x int4, an 8-bit activation as two rows | exact |
| FP8, MXFP8, MXFP4, NVFP4 | decoded to fp16, which holds every one of them exactly | float32, within 2e-6 of the products' root sum of squares |


## What a product costs

Measured with two A76 threads; times of one `glint_gemm`, activations and sums converted, the NPU starting from its idle clock.

| rows x K x outputs | CPU | NPU |
|---|---|---|
| 1 x 1024 x 3072 | 364 us | 562 us |
| 12 x 1024 x 3072 | 648 us | 570 us |
| 32 x 1024 x 3072 | 1709 us | 311 us |
| 128 x 1024 x 3072 | 7916 us | 1099 us |
| 128 x 4096 x 1024 | 8724 us | 3731 us |
| 32 x 1024 x 3072, FP8 | 10124 us | 618 us |

The whole weight is read from memory for every product, so few rows are slow and many are fast.

## Safety

- When the device opens, each core computes a known product in int8, in fp16 and in int4. A wrong sum refuses the device.
- The last word each program writes is set beforehand to a value no product can give. The driver resets a stalled core and reports its job
  as finished; the mark still being there is how that is seen. The product is then computed on the CPU, a line goes to stderr, and the NPU is
  not used again by that process.
- A count of kernels that is no multiple of 32 (int8), 64 (int4) or 16 (fp16) stalls a core. `program()` refuses it; weights are padded.
