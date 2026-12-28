# Testing NVFP4 on a Blackwell card

**The two native NVFP4 kernels of the CUDA backend were written from NVIDIA's documentation. They compile with CUDA toolkit 13.2. They have
never run: this project has no Blackwell card.** This page is for somebody who has one. The first two steps need no model and
answer the main question. Nothing here needs private data.

| Card | Compute capability | What runs |
|---|---|---|
| GeForce RTX 50, RTX PRO Blackwell | 12.0 | the native instruction (`mma.sync ... mxf4nvf4.block_scale`) |
| DGX Spark | 12.1 | the same |
| B100, B200, B300, GB200, GB300 | 10.x | another native kernel (`tcgen05.mma`, `kernels/cuda/gck_nvfp4_sm100.cuh`), just as untested |

You need Linux, an NVIDIA driver that runs CUDA 13.2 containers, Docker with the NVIDIA container toolkit, and Rust. The build
itself runs in `nvidia/cuda:13.2.0-devel-ubuntu24.04` and attaches no card. Set `GDS_GPU` to the card's index if it is not 0.

    git clone https://github.com/NeuralNotwerk/Glint-Decision-Server glint && cd glint
    export GDS_ARCH=blackwell

## 1. The product alone (minutes)

    kernels/cuda/build.sh lib test_nvfp4 test_gemm
    kernels/cuda/run.sh nvfp4-check 600 /w/build/test_nvfp4 check
    cat kernels/cuda/build/out_nvfp4-check.txt

The second line must say `native NVFP4 kernel in the code running here: yes (mma.sync)` on compute capability 12.x and
`yes (tcgen05.mma)` on 10.x. Then `check, NATIVE path`
and `check, decoded path` must each have 0 failing, and the last line must be `PASS`. If the native path fails and the decoded one
passes, the operands or their scales are in the wrong place: that is the result we want to hear about. Send the output as it is.
On 10.x a wrong descriptor can also stop the program or hang the kernel; `run.sh` ends it after its time limit (600 s here). Tell us
which. `nvfp4=decode` keeps the backend usable in either case.

    kernels/cuda/run.sh nvfp4-bench 300 /w/build/test_nvfp4 bench
    kernels/cuda/run.sh int8-bench 300 /w/build/test_gemm bench

The first prints the native and the decoded rate. The second prints the 8-bit integer and cuBLAS float16 rates of the same shape.
Its `s4` figures mean nothing on Blackwell, which has no 4-bit integer product.

## 2. The backend (minutes)

    kernels/cuda/conf.sh                  # native
    cp kernels/cuda/build/out_conf.txt conf-native.txt
    kernels/cuda/conf.sh "nvfp4=decode"   # the same tests on the decoded path
    cp kernels/cuda/build/out_conf.txt conf-decode.txt

Every test must pass both times. The line `nvfp4 x nvfp4: ...` says `native 1` in the first and `native 0` in the second.

If the tests stop with a message about `GLIBC`, the host's system is newer than the container's. Run them on the host instead:

    GLINT_TEST_BACKEND=$PWD/kernels/cuda/build/libglint_cuda.so cargo test --release --test backend_conformance -- --test-threads=1 --nocapture

The MXFP4 weights take a native path of their own on compute capability 12.x (`mma.sync ... mxf8f6f4.block_scale`), also never run. The
line `mxfp4 x e4m3: ...` then says `native 1`. The same tests with that path turned off:

    kernels/cuda/conf.sh "mxfp4=wide"
    cp kernels/cuda/build/out_conf.txt conf-mxfp4-wide.txt

If only the first run fails on `mxfp4`, that path is wrong, and `mxfp4=wide` keeps the backend usable.

## 3. A small model from request to answer (about 15 minutes, mostly CPU)

This makes a small random model with the shapes of a real one, calibrates it on synthetic requests, and writes what the card has to
reproduce. It takes the tokenizer and request code of `convaiinnovations/laya` from Hugging Face, and none of its weights.

    python3 -m venv .venv && .venv/bin/pip install torch transformers safetensors huggingface_hub
    R=$(.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('convaiinnovations/laya'))")
    PYTHON=.venv/bin/python calib/laya/fixture.sh "$R" fixture nvfp4 mxfp4 fp8 w8a8
    cargo build --release

    for b in nvfp4 mxfp4 fp8 w8a8; do for l in stages blocks graph; do
      target/release/gds check --family laya --release fixture/release --backend cuda --backend-dir kernels/cuda/build --level $l \
        --model fixture/builds/tiny-$b.d1q.safetensors --golden fixture/builds/golden.$b.safetensors \
        --requests fixture/requests.jsonl --expect fixture/out/requests.$b.jsonl
    done; done > model-native.txt 2>&1

This needs the CUDA 13 runtime (`libcublas.so.13`) on the host. Repeat with `--backend-opt "nvfp4=decode"` into `model-decode.txt`.

- `golden (a)` is the check of the products and must say 28 of 28 right, for every build and level.
- `golden (b)` is the quantizer: at most 2% of the codes may differ, by one step.
- The last line judges the answers. A random model has near ties everywhere, so a build can miss a limit here with every product
  right. Send the line either way; what counts is that native and decoded are alike.
- Several requests are refused on purpose.

## 4. A real model

There is no public NVFP4 build yet. One is published only after it passes the comparison with the float32 model on the decoded
path, and its card will say that the native path is untested. The commands will be added here then.

## What to send back

Open an issue in the repository with:

- the card's name, the driver version and the operating system (`nvidia-smi --query-gpu=name,driver_version --format=csv`);
- the commit (`git rev-parse HEAD`);
- `out_nvfp4-check.txt`, `out_nvfp4-bench.txt` and `out_int8-bench.txt` from `kernels/cuda/build`;
- `conf-native.txt`, `conf-decode.txt`, `conf-mxfp4-wide.txt`, `model-native.txt` and `model-decode.txt`, as far as you got.

The outputs hold no names, addresses or request texts of yours. The `sensors_*.log` files beside them (temperature, power, clock) help
in reading the rates.

## Sources of the native path

- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), "mma" and "Block Scaling for mma.sync".
- For data-centre cards, the same manual's "Tensorcore 5th Generation Instructions": tables 49, 53 and 69 and the figures of the scale layouts.
- [CUTLASS](https://github.com/NVIDIA/cutlass) (BSD-3-Clause), `include/cute/arch/mma_sm120.hpp` and
  `include/cute/atom/mma_traits_sm120.hpp`: operand order and register layouts, read for facts; no code was taken.
- [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer), `modelopt/torch/quantization/qtensor/nvfp4_tensor.py`, and
  [compressed-tensors](https://github.com/vllm-project/compressed-tensors), `quant_scheme.py`: the definition of the format.
