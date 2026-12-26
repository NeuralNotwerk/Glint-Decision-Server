# Build and run image for the Glint Vulkan backend: Vulkan loader and headers, Mesa drivers
# (ANV for Intel Xe2 needs Mesa 25 or later; this base carries 26), glslang, a C++ compiler.
#   docker build -t gds-vulkan-dev .
ARG BASE=ghcr.io/ggml-org/llama.cpp:full-vulkan
FROM ${BASE}
USER root
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      g++ make libvulkan-dev glslang-tools glslc spirv-tools vulkan-tools mesa-vulkan-drivers \
 && rm -rf /var/lib/apt/lists/*
ENTRYPOINT []
