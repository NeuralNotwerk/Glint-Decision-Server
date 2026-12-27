# CPU reference backend: libglint_cpu.so (libglint_cpu.dylib on macOS)
#
#   make                 build for this machine (-march=native)
#   make ARCH=x86-64-v2  build for an older baseline (the integer kernels are
#                        still chosen at run time from what the processor has)
#   make CXX=aarch64-linux-gnu-g++ ARCH=armv8-a OUT=<dir>   cross-build for ARM
#   make OUT=<dir>       where the library goes (default: ../../target/backends)
#
# -ffp-contract=off keeps the float results independent of whether the
# compiler fuses multiply-adds; the integer sums are exact either way.
#
# macOS: Apple's clang has the OpenMP front end but no driver flag, header or
# runtime for it. The runtime is taken from OMP=<dir> (Homebrew's libomp, or
# its llvm, when OMP is not given); without one the library is built for a
# single thread, and make says so.

ARCH     ?= native
OUT      ?= ../../target/backends
# set here, so that variables of these names in the environment do not reach the command line
WARN     :=
OMP_LIB  :=

ifeq ($(shell uname -s),Darwin)
EXT      := dylib
OMP      ?= $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp /opt/homebrew/opt/llvm /usr/local/opt/llvm))
OMP_H    := $(firstword $(wildcard $(OMP)/include/omp.h $(OMP)/lib/clang/*/include/omp.h))
ifneq ($(OMP_H),)
# -idirafter: the header's folder may be another compiler's own, whose other headers must not be found first
OPENMP   := -Xpreprocessor -fopenmp -idirafter $(dir $(OMP_H))
OMP_LIB  := -L$(OMP)/lib -Wl,-rpath,$(OMP)/lib -lomp
else
$(warning no OpenMP runtime found (brew install libomp, or OMP=<dir>): building a single-threaded CPU backend)
OPENMP   := -Wno-unknown-pragmas
endif
WARN     := -Wno-return-type-c-linkage
SHARED   := -dynamiclib -install_name @rpath/libglint_cpu.dylib
else
EXT      := so
OPENMP   := -fopenmp
SHARED   := -shared
endif

CXX      ?= g++
CXXFLAGS ?= -O3 -march=$(ARCH) $(OPENMP) -ffp-contract=off -fno-math-errno -fPIC -Wall -Wextra $(WARN) -std=c++17
LIB      := $(OUT)/libglint_cpu.$(EXT)

$(LIB): glint_cpu.cpp int8_kernels.hpp ../glint_backend.h ../glint_encoder.h ../glint_float8.h
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) $(SHARED) -o $@ glint_cpu.cpp $(OMP_LIB)

clean:
	rm -f $(LIB)

.PHONY: clean
