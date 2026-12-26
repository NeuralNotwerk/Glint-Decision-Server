#!/bin/bash
# Build the SYCL kernels' test and benchmark programs with the oneAPI compiler from a container
# (no host toolchain). No GPU is attached for the build.
#   ./build.sh [target...]        targets = file stems under tests/, or "lib" for build/libglint_sycl.so
#                                 (default: lib and every test)
#   GDS_IMAGE   container image with icpx (default: ghcr.io/ggml-org/llama.cpp:server-intel)
#   GDS_CXXFLAGS  extra compiler flags
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GDS_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-intel}
mkdir -p "$HERE/build"
if [ $# -eq 0 ]; then set -- lib $(cd "$HERE/tests" && ls *.cpp | sed 's/\.cpp$//'); fi
FLAGS="-fsycl -O2 -std=c++17 -qopenmp -mavx2 -mf16c -fp-model=precise -ffp-contract=off -Wno-deprecated-declarations ${GDS_CXXFLAGS:-}"
CMDS=""
for t in "$@"; do
  if [ "$t" = lib ]; then
    CMDS="$CMDS icpx $FLAGS -fPIC -shared glint_sycl.cpp -o build/libglint_sycl.so -lze_loader && echo built libglint_sycl.so &&"
    continue
  fi
  EXTRA=""
  grep -q "dlopen" "$HERE/tests/$t.cpp" && EXTRA="-ldl"
  grep -q "glint_backend.h" "$HERE/tests/$t.cpp" && ! grep -q "dlopen" "$HERE/tests/$t.cpp" && EXTRA="-Lbuild -Wl,-rpath,\\\$ORIGIN -lglint_sycl"
  grep -q "dnnl" "$HERE/tests/$t.cpp" && EXTRA="-I\${DNNLROOT:-/opt/intel/oneapi/dnnl/latest}/include -L\${DNNLROOT:-/opt/intel/oneapi/dnnl/latest}/lib -Wl,-rpath,\${DNNLROOT:-/opt/intel/oneapi/dnnl/latest}/lib -ldnnl"
  CMDS="$CMDS icpx $FLAGS tests/$t.cpp -o build/$t -lze_loader $EXTRA && echo built $t &&"
done
docker run --rm --name gds-sycl-build-$$ -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/..":/k -w /k/"$(basename "$HERE")" \
  --entrypoint bash "$IMAGE" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; $CMDS true"
