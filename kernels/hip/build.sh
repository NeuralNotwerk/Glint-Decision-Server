#!/bin/bash
# Build the HIP backend and its test programs with the ROCm compiler from a container (no host
# toolchain, no GPU attached).
#   ./build.sh [target...]     targets: lib (build/libglint_hip.so), test_hip, bench_f16   (default: all)
#   GDS_IMAGE     container image with hipcc and the ROCm libraries
#   GDS_ARCH      offload target (default gfx1201)
#   GDS_CXXFLAGS  extra compiler flags
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GDS_IMAGE:-radiance-build:latest}
ARCH=${GDS_ARCH:-gfx1201}
mkdir -p "$HERE/build"
[ $# -eq 0 ] && set -- lib test_hip bench_f16
HIPFLAGS="-x hip --offload-arch=$ARCH -O3 -std=c++17 -ffp-contract=off -fopenmp -mf16c -Wall -Wno-unused-function -Wno-unused-value ${GDS_CXXFLAGS:-}"
CMDS=""
for t in "$@"; do
  case "$t" in
    lib) CMDS="$CMDS \$CXX $HIPFLAGS -fPIC -shared glint_hip.hip -o build/libglint_hip.so -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib:/opt/rocm/lib/llvm/lib && echo built libglint_hip.so &&" ;;
    test_hip) CMDS="$CMDS \$CXX -x c++ -O2 -std=c++17 -fopenmp -mf16c tests/test_hip.cpp -o build/test_hip -ldl -Wl,-rpath,/opt/rocm/lib/llvm/lib && echo built test_hip &&" ;;
    bench_f16) CMDS="$CMDS \$CXX $HIPFLAGS tests/bench_f16.hip -o build/bench_f16 -L/opt/rocm/lib -lamdhip64 -lrocblas -Wl,-rpath,/opt/rocm/lib:/opt/rocm/lib/llvm/lib && echo built bench_f16 &&" ;;
    *) echo "unknown target $t" >&2; exit 2 ;;
  esac
done
docker run --rm --name gds-hip-build-$$ --network bridge -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/..":/k -w /k/"$(basename "$HERE")" \
  --entrypoint bash "$IMAGE" -c "CXX=/opt/rocm/lib/llvm/bin/clang++; [ -x \$CXX ] || CXX=/opt/rocm/bin/amdclang++; $CMDS true"
