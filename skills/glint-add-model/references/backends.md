# Developing on each architecture

One C ABI, `kernels/glint_backend.h`, sits between the host and every backend. A backend is a
shared library `libglint_<name>.so` (`.dylib` on macOS). It reports what it has through `glint_get_features` (feature
level, operation bits, block kinds, flags) and which (weight bits, activation bits) pairs it runs.
`gds backend --backend <name> --backend-dir <dir>` prints that report.

A backend can be driven at three levels. Each higher level must reproduce the stages' answers.

| Level | One backend call is | Why |
|---|---|---|
| stages | one operation (a GEMM, a norm, an attention product) | simplest to get right; the reference for the other two |
| blocks | one layer half (mixer or feed-forward) | removes per-stage host round trips |
| graph | the whole forward pass | lets a backend fuse and keep everything on the device |

## The order for a new operation

1. Specify it in `kernels/glint_backend.h` (exact arithmetic, shapes, integer and float parts,
   masks) as an appended section, with a bit a backend sets when it has it. A whole class of models gets a
   new feature level; a single operation is optional and looked up by name.
2. Implement it on **CPU**. Add its case to `tests/backend_conformance.rs`.
3. Implement the **stage** on each device backend. Run conformance there.
4. Add it to each backend's **blocks**, then **graph**, where that backend has those levels.
5. Only then tune. Profile first (`profile=1` where the backend has it): on the second family
   the recurrence was 2% of the operations by count and the largest share of the time.

Before writing a kernel for a precision or an instruction a backend has not used, probe it:
`kernels/probe/` holds a small program per backend that checks the instruction against a CPU sum
and measures its rate on the real card. A kernel is written only for what the probe showed exact.

## What each backend is

| | CPU | SYCL | HIP | CUDA | Vulkan | Metal |
|---|---|---|---|---|---|---|
| Folder | `kernels/cpu/` | `kernels/sycl/` | `kernels/hip/` | `kernels/cuda/` | `kernels/vulkan/` | `kernels/metal/` |
| Hardware | x86-64, ARM64 | Intel Arc (Xe2) | AMD RDNA 4 | NVIDIA, capability 8.0 to 8.9 | any Vulkan 1.3 driver with 8-bit integers | Apple silicon (run on one M4) |
| Integer matrix path | exact int8 SIMD kernels chosen at run time | XMX `dpas` | WMMA | tensor cores (`mma.sync`) | `VK_KHR_cooperative_matrix`, else packed dot product, else plain int8 | `matmul2d` (macOS 26), else `simdgroup_float8x8` on exact integers |
| 8-bit x 8-bit | yes | yes | yes | yes | yes | yes |
| 4-bit x 4-bit | yes (exact, slow) | yes, about 2x the 8-bit rate | yes, about 1.8x | yes, about 1.7x | not written: the drivers list only 8-bit, so it would be widened | widened, for tests (`a4=1`) |
| Working float | float32 | float16 | float16 | float16 | float16 (`float=32` option) | float16 (`float=32` option) |
| Levels | stages, blocks, graph | stages, blocks | stages, blocks | stages, blocks, graph | stages, blocks, graph | stages, blocks, graph |
| Branched sequences | yes | yes | yes | yes | yes | yes |
| Builds in | host compiler | oneAPI container | ROCm container | CUDA toolkit container | its own image (`Dockerfile`) | Apple's command-line tools |

Each backend's README is the authority for its options, measurements and what is not done. Update
it when you change the backend.

### CPU (the oracle)

    make -C kernels/cpu                    # target/backends/libglint_cpu.so
    make -C kernels/cpu ARCH=x86-64-v2     # an older baseline
    make -C kernels/cpu CXX=aarch64-linux-gnu-g++ ARCH=armv8-a OUT=<dir>

- Plain C++. Integer sums are exact; float32 around them; `-ffp-contract=off` so results do not
  depend on fused multiply-adds.
- A new operation is written here as the arithmetic of the header, with no cleverness. Speed
  comes later and only inside the integer kernels (`int8_kernels.hpp`), each of which is checked
  against the scalar kernel when the device opens.
- Options: `threads=N`, `kernel=...`.

### SYCL (Intel)

    kernels/sycl/build.sh
    GDS_PCI=<pci address> [GDS_DATA=<dir>] kernels/sycl/run.sh <tag> <seconds> <program> [args]
    kernels/sycl/serve.sh ...

- Kernels are ESIMD around `dpas`. `gsk_gemm.hpp` (integer GEMM), `gsk_float.hpp`,
  `gsk_stage.hpp`, `gsk_level2.hpp` (the Qwen3.5 trunk's operations), `gsk_quant.hpp`, `gsk_vision.hpp` (the towers').
- `run.sh` sets `UR_LOADER_USE_LEVEL_ZERO_V2=0`: the newer adapter crashes on this stack. Keep it.
- No whole-graph level yet. A new block goes into the block dispatcher and its stage form both.
- Kernel programs are cached on disk (`SYCL_CACHE_PERSISTENT`); the first load after a rebuild is
  slow and is not a regression.

### HIP (AMD)

    kernels/hip/build.sh
    GDS_PCI=<pci address> [GDS_DATA=<dir>] kernels/hip/run.sh <tag> <seconds> <program> [args]
    kernels/hip/serve.sh ...

- `ghk_gemm.h` (WMMA integer GEMM, both precisions), `ghk_float.h`, `ghk_gdn.h`, `glint_hip.hip`.
- `run.sh` passes only `/dev/kfd` and the one card's render node, logs clock, power and
  temperatures read-only, and stops the run at a junction temperature (`GDS_TMAX`).
- Options: `device=`, `pci=`, `w4a4=0`, `pool_mb=`, `profile=1`.
- No whole-graph level yet.

### CUDA (NVIDIA)

    kernels/cuda/build.sh lib
    kernels/cuda/build.sh test_gemm bench_ops
    kernels/cuda/conf.sh "<backend options>"      # backend_conformance inside the container
    kernels/cuda/run.sh <tag> <seconds> <program> [args]
    kernels/cuda/serve.sh <tag> [gds serve options]

- `gck_gemm.cuh` (tensor-core integer GEMM), `gck_nvfp4.cuh`, `gck_attn.cuh`, `gck_gdn.cuh`, `gck_ops.cuh`,
  `glint_cuda.cu`.
- The 4-bit tensor-core form is documented as removed from the next compute capability. Guard it
  by capability and list the pair only where the probe passed.
- Options: `device=`, `tile=`, `group=`, `attn=fused|blas`, `attn_mb=`, `ffn_rows=`, `gdn_rows=`,
  `pool_mb=`, `w4a4=0`, `profile=1`.

### Vulkan (all three vendors, one library)

    docker build -t gds-vulkan-dev kernels/vulkan
    kernels/vulkan/build.sh
    GDS_PCI=<pci address> kernels/vulkan/run.sh <tag> <seconds> <command> [args]
    GDS_NVIDIA=<index> GDS_PCI=<pci address> kernels/vulkan/run.sh ...    # an NVIDIA card

- Compute shaders compiled to SPIR-V. One library must pass on every vendor's driver: test a
  change on an Intel, an AMD and an NVIDIA card before calling it done.
- It picks its integer path from what the driver lists. Do not assume cooperative matrices.
- 1.4 to 3 times slower than the vendor's own backend on the same card. It exists for reach, and
  as an independent implementation to compare against.
- Mesa's software device runs conformance with no card (`GLINT_TEST_BACKEND_OPT="cpu=1"` in the build image). It has
  float16 cooperative matrices, so it exercises that route too; it has no E4M3 ones.

### Float codes on each backend

One interface (`glint_weight_upload_float`, `GLINT_CODES_E4M3`, `_MXFP8`, `_MXFP4`, `_NVFP4`), one widening step (`kernels/glint_float8.h`),
a product per backend: E4M3 x E4M3 on AMD RDNA4 and NVIDIA from Ada on, float16 on Intel, float32 on the CPU. NVFP4 is native on
Blackwell only and decoded elsewhere. Metal's are written and have not run on a Mac. `docs/builds-matrix.md` says which format loads where.
A new backend picks the narrowest type its matrix instruction takes and refuses what does not fit it.

### 4-bit weights under 8-bit activations (`w4a8`)

SYCL, HIP, CUDA and Vulkan keep the weights packed on the card and widen them in the kernel (`w4a8=packed`, the default); `w4a8=wide`
widens them at upload, at twice the memory. Measure both on a new card before choosing its default.

### Metal (Apple silicon, `kernels/metal`)

- Shaders are text inside the library, compiled when a device opens: a mistake in one shows at run time, not in the build.
  Run the conformance test with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` too.
- `gemm=simd` is what systems before macOS 26 get: run every check with it as well.
- Laptops lower the GPU's clock under Low Power Mode and heat: read `pmset -g` before quoting a speed.

### Not started

Rockchip NPUs. Begin with a probe, as above. A new backend implements the level 1 stages first and passes `backend_conformance` before anything else.

## Checklist for one operation on one backend

- [ ] Stage implemented; its feature bit set.
- [ ] `backend_conformance` passes on the device, including the branched cases if it lists them.
- [ ] Block and graph forms implemented where the backend has those levels; the family's graph
      test passes with every level against the stages.
- [ ] `gds check --golden` passes with the tiny fixture at each level.
- [ ] No regression: the first family's golden check still passes on this backend.
- [ ] README updated: what is implemented, options, what is missing.
