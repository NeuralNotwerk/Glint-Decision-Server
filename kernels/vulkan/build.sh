#!/bin/bash
# Build libglint_vulkan.so inside the gds-vulkan-dev image (see Dockerfile): shaders to SPIR-V
# with glslc, embedded in the library. No GPU is attached for the build.
#   ./build.sh             -> build/libglint_vulkan.so
#   GDS_IMAGE   image with glslc, the Vulkan headers and g++ (default gds-vulkan-dev)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GDS_IMAGE:-gds-vulkan-dev}
mkdir -p "$HERE/build/spv"
docker run --rm --name gds-vulkan-build-$$ -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/..":/k -w /k/vulkan "$IMAGE" bash -euc '
: > build/spv/shaders.inc
one() { # array-name source defines...
  local n src
  n=$1; src=$2; shift 2
  glslc -fshader-stage=compute --target-env=vulkan1.3 -O -Ishaders "$@" -mfmt=c -o build/spv/$n.inc shaders/$src
  echo "static const uint32_t spv_$n[] =" >> build/spv/shaders.inc
  echo "#include \"$n.inc\"" >> build/spv/shaders.inc
  echo ";" >> build/spv/shaders.inc
}
both() { local n=$1 src=$2; shift 2; one ${n}_f16 $src -DF16 "$@"; one ${n}_f32 $src "$@"; }
both rows rows.comp
both rmsnorm rmsnorm.comp
both rowstep rmsnorm.comp -DROWSTEP
# the residual stream kept in float32 beside float16 buffers (option residual=32)
one rows_ow rows.comp -DF16 -DOW
one rmsnorm_xw rmsnorm.comp -DF16 -DXW
one rmsnorm_ow rmsnorm.comp -DF16 -DOW
one ew_aw ew.comp -DF16 -DAW
one round16 round16.comp
both quant quant.comp
both rowmax rmsnorm.comp -DROWSTEP -DROWMAX
both quant_e4m3 quant_e4m3.comp
both quant_half quant_e4m3.comp -DHALF
both quant_nvfp4 quant_nvfp4.comp
one e4m3_half e4m3_half.comp
both linear linear.comp
both head linear.comp -DHEAD
both swiglu swiglu.comp
both conv conv.comp
both conv_branch conv.comp -DBRANCH
both headnorm headnorm.comp
both rope rope.comp
both softmax softmax.comp
both vt vt.comp
both ew ew.comp
both linear_bias linear.comp -DBIAS
both rope2 rope2.comp
both rope3 rope3.comp
# feature level 3 (the vision path): the six stages, and the products of float32 request buffers (the
# other stages take such buffers through their _f32 forms and the float32 copies of small tensors)
both scatter scatter.comp
one scatter_sw scatter.comp -DF16 -DSW
both layernorm layernorm.comp
both gelu gelu.comp
both gelu_tanh gelu_tanh.comp
both activate activate.comp
both conv2d conv2d.comp
both axial axial.comp
both conv2d_depthwise conv2d_depthwise.comp
both silu silu.comp
one axial_row axial.comp -DROW0
one attn_window32 attn_window32.comp
one gemm32_w gemm32.comp -DF16 -DWH
one gemm32_f gemm32.comp
one softmax32 softmax32.comp
both gdn_conv gdn_conv.comp
both gdn_step gdn_step.comp
both gdn_norm gdn_norm.comp
both attn_qk attn_qk.comp
both attn_pv attn_pv.comp
both gemm_cm gemm_cm.comp
one gemm_cm_i32 gemm_cm.comp -DI32
both gemm_cm44 gemm_cm.comp -DBM=4 -DBN=4
one gemm_cm44_i32 gemm_cm.comp -DI32 -DBM=4 -DBN=4
both gemm_dot gemm_dot.comp
one gemm_dot_i32 gemm_dot.comp -DI32
both gemm_plain gemm_dot.comp -DPLAIN
one gemm_plain_i32 gemm_dot.comp -DPLAIN -DI32
# packed 4-bit weights
both gemm_cm_w4 gemm_cm.comp -DW4
one gemm_cm_w4_i32 gemm_cm.comp -DW4 -DI32
both gemm_cm44_w4 gemm_cm.comp -DW4 -DBM=4 -DBN=4
one gemm_cm44_w4_i32 gemm_cm.comp -DW4 -DI32 -DBM=4 -DBN=4
both gemm_dot_w4 gemm_dot.comp -DW4
one gemm_dot_w4_i32 gemm_dot.comp -DW4 -DI32
both gemm_plain_w4 gemm_dot.comp -DPLAIN -DW4
one gemm_plain_w4_i32 gemm_dot.comp -DPLAIN -DW4 -DI32
both gemm_half gemm_dot.comp -DHALF
both gemm_cm_half gemm_cm.comp -DHALF
both gemm_cm44_half gemm_cm.comp -DHALF -DBM=4 -DBN=4
both gemm_cm_e4m3 gemm_cm.comp -DE4M3
both gemm_cm44_e4m3 gemm_cm.comp -DE4M3 -DBM=4 -DBN=4
one attn_qk_cm_f16 attn_qk_cm.comp -DF16
one attn_pv_cm_f16 attn_pv_cm.comp -DF16
one attn_qk_cm44_f16 attn_qk_cm.comp -DF16 -DBM=4 -DBN=4
one attn_pv_cm44_f16 attn_pv_cm.comp -DF16 -DBM=4 -DBN=4
g++ -O2 -std=c++17 -fopenmp -fPIC -shared -Wall -Wno-unknown-pragmas -fvisibility=default -Ibuild/spv glint_vulkan.cpp -o build/libglint_vulkan.so -lvulkan
g++ -O2 -std=c++17 -fopenmp -Wall -I.. test/gdn_time.cpp -o build/gdn_time -ldl
echo built libglint_vulkan.so'
