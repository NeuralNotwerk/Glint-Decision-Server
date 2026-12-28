# Rockchip RK3588 backend: libglint_rockchip.so, the CPU backend with its matrix products on the NPU.
#
#   make                                                    on the board
#   make CXX=aarch64-linux-gnu-g++ OUT=<dir>                from another machine
#
# Needs no vendor library: the NPU is reached through the mainline kernel driver `rocket`. Flags as in ../cpu/Makefile.

ARCH     ?= armv8-a
OUT      ?= ../../target/backends
CXX      ?= g++
CXXFLAGS ?= -O3 -march=$(ARCH) -fopenmp -ffp-contract=off -fno-math-errno -fPIC -Wall -Wextra -std=c++17
LIB      := $(OUT)/libglint_rockchip.so

$(LIB): offload.hpp neon_ops.hpp rocket_npu.hpp rocket_matmul.h ../cpu/glint_cpu.cpp ../cpu/int8_kernels.hpp ../glint_backend.h ../glint_encoder.h ../glint_float8.h
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -shared '-DGLINT_OFFLOAD="../rockchip/offload.hpp"' -o $@ ../cpu/glint_cpu.cpp

clean:
	rm -f $(LIB)

.PHONY: clean
