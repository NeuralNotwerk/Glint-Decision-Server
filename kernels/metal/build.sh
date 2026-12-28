#!/bin/bash
# Build the Metal backend: target/backends/libglint_metal.dylib (or OUT=<dir>).
#   kernels/metal/build.sh [bench]        bench: also build/bench_stack, the timing program
# Needs macOS on Apple silicon and Apple's command-line tools; no Xcode. The shaders go into the library as
# text and are compiled by the system when a device is opened.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-../../target/backends}
mkdir -p build "$OUT"
{
    for f in params.h common.metal stages.metal attention.metal gdn.metal tensor.metal float8.metal float8_native.metal; do
        name=$(echo "${f%.*}" | tr a-z A-Z)
        printf 'static const char* const SHADER_%s = R"MSL(' "$name"
        cat "shaders/$f"
        printf ')MSL";\n'
    done
} > build/shaders.inc
# The C++ library headers of the SDK itself: some command-line tools installations carry a stale, incomplete copy
# in front of them.
CXXINC="$(xcrun --show-sdk-path)/usr/include/c++/v1"
FLAGS=(-std=c++17 -O2 -fobjc-arc -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-return-type-c-linkage -nostdinc++ -isystem "$CXXINC" -mmacosx-version-min=14.0)
c++ "${FLAGS[@]}" -dynamiclib -install_name @rpath/libglint_metal.dylib glint_metal.mm -o "$OUT/libglint_metal.dylib" -framework Metal -framework Foundation
if [ "${1:-}" = bench ]; then
    c++ -std=c++17 -O2 -Wall -Wextra -nostdinc++ -isystem "$CXXINC" tests/bench_stack.cpp -o build/bench_stack
fi
