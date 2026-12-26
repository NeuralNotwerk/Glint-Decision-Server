#!/bin/bash
# Build the Vulkan probe inside the gds-vulkan-dev image (see ../../vulkan/Dockerfile).
#   ./build.sh            -> build/vkprobe
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GDS_IMAGE:-gds-vulkan-dev}
mkdir -p "$HERE/build"
docker run --rm --name gds-vulkan-probe-build-$$ -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/../..":/k -w /k/probe/vulkan "$IMAGE" bash -euc '
G="glslang -V --target-env vulkan1.3 --quiet"
: > build/shaders.inc
dot() { # name kind bt bo defines...
  n=$1; k=$2; bt=$3; bo=$4; shift 4
  $G -DBT=$bt -DBO=$bo "$@" --vn spv_$n probe_dot.comp -o build/$n.h
  echo "#include \"$n.h\"" >> build/shaders.inc
  echo "DOT($n, $k, $bt, $bo)" >> build/table.inc.tmp
}
coop() { # name kind bm bn AT CT
  n=$1; k=$2; bm=$3; bn=$4
  $G -DBM=$bm -DBN=$bn -DAT=$5 -DCT=$6 ${7:-} --vn spv_$n probe_coop.comp -o build/$n.h
  echo "#include \"$n.h\"" >> build/shaders.inc
  echo "COOP($n, $k, $bm, $bn)" >> build/table.inc.tmp
}
: > build/table.inc.tmp
dot plain_1x1  K_S8BYTES 1 1 -DV_PLAIN
dot plain_4x2  K_S8BYTES 4 2 -DV_PLAIN
dot vec_1x1    K_S8BYTES 1 1 -DV_VEC
dot vec_4x2    K_S8BYTES 4 2 -DV_VEC
dot packed_1x1 K_S8WORDS 1 1 -DV_PACKED
dot packed_2x2 K_S8WORDS 2 2 -DV_PACKED
dot packed_4x2 K_S8WORDS 4 2 -DV_PACKED
dot packed_4x4 K_S8WORDS 4 4 -DV_PACKED
dot accsat_1x1 K_S8WORDS 1 1 -DV_ACCSAT
dot accsat_4x2 K_S8WORDS 4 2 -DV_ACCSAT
dot f16_1x1    K_F16 1 1 -DV_F16
dot f16_4x2    K_F16 4 2 -DV_F16
dot f8_4x2     K_F8 4 2 -DV_F8
dot f8half_4x2 K_F8 4 2 -DV_F8 -DF8_HALF
coop cm_s8_1x1 K_CM_S8 1 1 int8_t int32_t
coop cm_s8_2x2 K_CM_S8 2 2 int8_t int32_t
coop cm_s8_4x2 K_CM_S8 4 2 int8_t int32_t
coop cm_s8_4x4 K_CM_S8 4 4 int8_t int32_t
for blk in 1x1 4x2 2x4 1x8 2x5 3x3; do
  coop cmw_s8_$blk K_CM_S8 ${blk%x*} ${blk#*x} int8_t int32_t -DWORDS=4
done
coop cm_f16_1x1 K_CM_F16 1 1 float16_t float16_t
coop cm_f16_4x2 K_CM_F16 4 2 float16_t float16_t
coop cm_f16f32_1x1 K_CM_F16F32 1 1 float16_t float
coop cm_f16f32_4x2 K_CM_F16F32 4 2 float16_t float
mv build/table.inc.tmp build/table.inc
g++ -O2 -std=c++17 -fopenmp -Wall -Ibuild probe.cpp -o build/vkprobe -lvulkan
echo built vkprobe'
