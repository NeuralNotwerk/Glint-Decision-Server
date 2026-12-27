#!/bin/bash
# Build and run the Metal probe on this Mac: which ways of forming exact int8 x int8 -> int32 sums
# the GPU offers, and how fast each is. Needs Apple's command-line tools only (shaders are compiled
# from source at run time). probe_float: the same question for floating-point weights.
#   kernels/probe/metal/build.sh && kernels/probe/metal/build/probe [rounds]
set -e
cd "$(dirname "$0")"
mkdir -p build
SDK=$(xcrun --show-sdk-path)
for p in probe probe_float; do
    c++ -std=c++17 -O3 -fobjc-arc -Wall -nostdinc++ -isystem "$SDK/usr/include/c++/v1" $p.mm -o build/$p \
        -framework Metal -framework Foundation -framework MetalPerformanceShaders
done
