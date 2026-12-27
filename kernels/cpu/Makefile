# CPU reference backend: libglint_cpu.so
#
#   make                 build for this machine (-march=native)
#   make ARCH=x86-64-v2  build for an older baseline (the integer kernels are
#                        still chosen at run time from what the processor has)
#   make CXX=aarch64-linux-gnu-g++ ARCH=armv8-a OUT=<dir>   cross-build for ARM
#   make OUT=<dir>       where the library goes (default: ../../target/backends)
#
# -ffp-contract=off keeps the float results independent of whether the
# compiler fuses multiply-adds; the integer sums are exact either way.

CXX      ?= g++
ARCH     ?= native
OUT      ?= ../../target/backends
CXXFLAGS ?= -O3 -march=$(ARCH) -fopenmp -ffp-contract=off -fno-math-errno -fPIC -Wall -Wextra -std=c++17

$(OUT)/libglint_cpu.so: glint_cpu.cpp int8_kernels.hpp ../glint_backend.h ../glint_encoder.h ../glint_float8.h
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -shared -o $@ glint_cpu.cpp

clean:
	rm -f $(OUT)/libglint_cpu.so

.PHONY: clean
