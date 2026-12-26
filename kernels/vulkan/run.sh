#!/bin/bash
# Run one command on a card inside the gds-vulkan-dev image.
#   GDS_PCI=dddd:bb:dd.f ./run.sh <tag> <timeout_s> <command> [args...]
#   GDS_MOUNTS  optional extra "-v host:container[:ro] ..." (model files, test binaries)
#   GDS_ENV     optional extra "-e NAME=VALUE ..."
#   GDS_NVIDIA  set to the card's index or UUID for an NVIDIA card: the container then gets it through the
#               NVIDIA runtime and the driver's Vulkan library (nvidia_icd.json) instead of DRM nodes
# This directory is mounted read-only at /w (the library is /w/build/libglint_vulkan.so).
# The container is named gds-vulkan-<tag> (GDS_NAME_PREFIX replaces the prefix) and removed on exit.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}"
IMAGE=${GDS_IMAGE:-gds-vulkan-dev}
TAG=$1; TMO=$2; shift 2
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
C=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-card)
DEV="--device $R --device $C"
if [ -n "${GDS_NVIDIA:-}" ]; then DEV="--gpus device=$GDS_NVIDIA -e NVIDIA_DRIVER_CAPABILITIES=all -e VK_ICD_FILENAMES=/w/nvidia_icd.json"; fi
exec docker run --rm --name ${GDS_NAME_PREFIX:-gds-vulkan}-$TAG --network bridge $DEV -u "$(id -u):$(id -g)" --group-add "$(stat -c %g "$R")" \
  -e HOME=/tmp ${GDS_ENV:-} ${GDS_MOUNTS:-} -v "$HERE":/w:ro -w /w "$IMAGE" timeout "$TMO" "$@"
