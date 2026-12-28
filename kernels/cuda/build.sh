#!/bin/bash
# Build the CUDA backend and its test programs with nvcc from a container (no host toolchain; no
# GPU is attached for the build).
#   ./build.sh [target...]     targets: "lib" (build/libglint_cuda.so) or a file stem under tests/
#                              (default: lib and every test)
#   GDS_IMAGE     container image with the CUDA toolkit (default: nvidia/cuda:13.2.0-devel-ubuntu24.04)
#   GDS_ARCH      the cards to build for, one or more of sm_80 .. (default sm_89, an RTX 40; the integer 4-bit forms
#                 exist on sm_75 .. sm_89 only). "blackwell" is "sm_100f sm_120a sm_121a": data centre, GeForce RTX 50 and
#                 DGX Spark. The native NVFP4 product needs these "a" and "f" targets (gck_nvfp4.cuh); each adds its compile time.
#   GDS_NVCCFLAGS extra compiler flags
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GDS_IMAGE:-nvidia/cuda:13.2.0-devel-ubuntu24.04}
ARCH=${GDS_ARCH:-sm_89}
ARCH=${ARCH/blackwell/sm_100f sm_120a sm_121a}
GEN=""
for a in $ARCH; do GEN="$GEN -gencode arch=compute_${a#sm_},code=$a"; done
mkdir -p "$HERE/build"
if [ $# -eq 0 ]; then set -- lib $(cd "$HERE/tests" && ls *.cu | sed 's/\.cu$//'); fi
FLAGS="$GEN -O3 -std=c++17 -Xcompiler -fopenmp,-mavx2,-mf16c,-fPIC,-ffp-contract=off ${GDS_NVCCFLAGS:-}"
CMDS=""
for t in "$@"; do
  if [ "$t" = lib ]; then
    CMDS="$CMDS nvcc $FLAGS -shared glint_cuda.cu -o build/libglint_cuda.so -lcublas && echo built libglint_cuda.so &&"
  else
    EXTRA="-lcublas"
    grep -q "glint_backend.h" "$HERE/tests/$t.cu" && EXTRA="-Lbuild -Xlinker -rpath,\\\$ORIGIN -lglint_cuda"
    grep -q "dlopen" "$HERE/tests/$t.cu" && EXTRA="$EXTRA -ldl"
    CMDS="$CMDS nvcc $FLAGS tests/$t.cu -o build/$t $EXTRA && echo built $t &&"
  fi
done
docker run --rm --name gds-cuda-build-$$ --network bridge -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/..":/k -w /k/"$(basename "$HERE")" \
  --entrypoint bash "$IMAGE" -c "$CMDS true"
