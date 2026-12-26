# Glint SYCL backend (Intel Xe2: Arc B-series, Arc Pro B50 / B60 / B70)

`libglint_sycl.so` implements `../glint_backend.h` at the stage and block levels with ESIMD
kernels for the Xe matrix engine (`dpas`).

| File | What |
|---|---|
| `gsk_gemm.hpp` | s8 x s8 and s4 x s4 products, whole-K int32 sums, fp16 scale on store; fp16 dpas comparison kernel |
| `gsk_quant.hpp` | sign flip, Hadamard-128, per-row rms, round half even, clamp, packed straight into dpas operands |
| `gsk_float.hpp`, `gsk_stage.hpp` | RMSNorm, SwiGLU, gated conv, RoPE, attention (two fp16 dpas products, streaming softmax), head |
| `glint_sycl.cpp` | the C ABI: uploads, memory, stages, blocks |
| `tests/` | kernel tests against scalar references and golden vectors, stage tests against the CPU backend, benchmarks |

Build and run inside a oneAPI container (no host toolchain needed):

    ./build.sh lib test_stages                      # -> build/libglint_sycl.so, build/test_stages
    GDS_PCI=<pci address> ./run.sh t1 60 build/test_stages build/libglint_sycl.so <libglint_cpu.so>
    GDS_PCI=... GDS_GDS=<gds> GDS_MODEL=<model> GDS_RELEASE=<release dir> GDS_PORT=<port> ./serve.sh poc

Backend options (`--backend-opt "k=v;k=v"`): `device=<n>`, `w4a4=1` (list the 4 x 4 pair),
`gemm_cols=<n>`, `pool_mb=<n>`, `profile=1` (per-stage times on stderr, one line per request).

## Measured on an Arc Pro B50 (shared with a production server during every run)

Product rate, 7,680 outputs x K 2,048, x10^9 multiply-accumulates per second:

| rows | oneDNN fp16 | oneDNN s8 | Glint s8 x s8 | Glint s4 x s4 |
|---|---|---|---|---|
| 128 | 18.1 | 37.3 | 35.8 | 82.6 |
| 1,024 | 27.0 | 36.6 | 30.6 | 63.8 |
| 4,096 | 27.6 | 35.7 | 29.4 | 58.1 |
| 12,500 | 26.0 | 35.6 | 28.4 | 56.9 |

Whole requests, d1-2B w8a8, against llama.cpp Q8_0 on the same card, same requests, alternating:

| input tokens | Glint SYCL | llama.cpp Q8_0 |
|---|---|---|
| 109 | 33 ms | 53 ms |
| 367 | 46 ms | 80 ms |
| 2,346 | 266 ms | 466 ms |
| 9,288 | 1,807 ms | 2,774 ms |

Proven: the integer sums are bit-exact on all 142 products of the golden vectors (and for the
4 x 4 and mixed builds against a CPU reference); the host's conformance tests pass. Not yet: the
4 x 4 pair is not listed by default (no whole-model check yet), level 3 is not implemented, and
`gds check --golden` reports the single golden answer 0.012 away where it holds 0.01.
