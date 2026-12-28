#!/bin/bash
# Compile every backend this machine can compile, from the working tree; one PASS, FAIL or SKIP line each, and an error if any failed.
#   scripts/build-all-backends.sh [cpu rockchip cuda-blackwell cuda hip sycl vulkan metal]       (default: all)
# Run it before any change under kernels/ reaches main: the backends share headers, and each has a compiler of its own.
# PASS means "compiled", not "right". No card is used: the CUDA, HIP, SYCL and Vulkan builds run in containers (kernels/<name>/build.sh).
# A missing container or compiler is a FAIL; SKIP is only for a backend that this kind of machine cannot compile.
set -u
cd "$(dirname "$0")/.."
# Blackwell first: both CUDA builds write one file, and the ordinary one is to be left behind
ALL="cpu rockchip cuda-blackwell cuda hip sycl vulkan metal"
LOG=$(mktemp -d)
failed=0
library() { # name file command...: passes if the command succeeds and wrote the file in this run
    local name=$1 file=$2 start=$LOG/$1.start
    shift 2
    touch "$start"
    if "$@" > "$LOG/$name.log" 2>&1 && [ "$file" -nt "$start" ]; then
        echo "PASS $name"
    else
        failed=1
        echo "FAIL $name ($LOG/$name.log)"
        grep -E -m 5 -A 2 '(error|Error)' "$LOG/$name.log" || tail -n 5 "$LOG/$name.log"
    fi
}
[ $# -gt 0 ] || set -- $ALL
for b in "$@"; do
    case $b in
    cpu) library cpu "$LOG/cpu/$([ "$(uname)" = Darwin ] && echo libglint_cpu.dylib || echo libglint_cpu.so)" make -B -C kernels/cpu OUT="$LOG/cpu" ;;
    cuda) library cuda kernels/cuda/build/libglint_cuda.so kernels/cuda/build.sh lib ;;
    # the native NVFP4 and MXFP4 products, which the ordinary target leaves out
    cuda-blackwell) library cuda-blackwell kernels/cuda/build/libglint_cuda.so env GDS_ARCH=blackwell kernels/cuda/build.sh lib ;;
    # the CPU backend for ARM with the NPU's products: also the check of the NEON code
    rockchip) library rockchip "$LOG/rockchip/libglint_rockchip.so" make -B -C kernels/rockchip CXX="$([ "$(uname -m)" = aarch64 ] && echo g++ || echo aarch64-linux-gnu-g++)" OUT="$LOG/rockchip" ;;
    hip) library hip kernels/hip/build/libglint_hip.so kernels/hip/build.sh lib ;;
    sycl) library sycl kernels/sycl/build/libglint_sycl.so kernels/sycl/build.sh lib ;;
    vulkan) library vulkan kernels/vulkan/build/libglint_vulkan.so kernels/vulkan/build.sh ;;
    metal)
        if [ "$(uname)" = Darwin ]; then
            library metal "$LOG/metal/libglint_metal.dylib" env OUT="$LOG/metal" kernels/metal/build.sh
        else
            echo "SKIP metal: needs macOS; NOT compiled here, run this on a Mac"
        fi ;;
    *) echo "unknown backend $b (one of: $ALL)" >&2; exit 2 ;;
    esac
done
exit $failed
