#!/bin/bash
# Build and run the Metal probe on this Mac: which ways of forming exact int8 x int8 -> int32 sums
# the GPU offers, and how fast each is. Needs Apple's command-line tools only (shaders are compiled
# from source at run time).
#   kernels/probe/metal/build.sh && kernels/probe/metal/build/probe [rounds]
set -e
cd "$(dirname "$0")"
mkdir -p build
SDK=$(xcrun --show-sdk-path)
c++ -std=c++17 -O3 -fobjc-arc -Wall -nostdinc++ -isystem "$SDK/usr/include/c++/v1" probe.mm -o build/probe \
    -framework Metal -framework Foundation -framework MetalPerformanceShaders
