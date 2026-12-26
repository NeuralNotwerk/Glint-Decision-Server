#!/bin/bash
# Serve POST /v1/systemone from the Vulkan backend inside the container (detached, removed on stop).
#   GDS_PCI=0000:bb:dd.f GDS_GDS=/path/to/gds GDS_MODEL=/path/model.d1q.safetensors GDS_RELEASE=/path/release \
#   GDS_PORT=<port> ./serve.sh <tag> [gds serve options...]
#   GDS_RELEASE_ROOT  optional: a parent of GDS_RELEASE to mount instead (for releases that are symlinks into
#                     a cache, as Hugging Face snapshots are)
#   GDS_BIND          host address to publish on (default 127.0.0.1)
#   GDS_BACKEND_OPT   backend options after the card's (for example "float=32")
#   GDS_NVIDIA        set to the card's index or UUID for an NVIDIA card (see run.sh)
# The container is named gds-vulkan-<tag>; stop it with `docker stop gds-vulkan-<tag>`.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}" "${GDS_GDS:?path of the gds executable}" "${GDS_MODEL:?model file}" "${GDS_RELEASE:?release folder}" "${GDS_PORT:?port}"
IMAGE=${GDS_IMAGE:-gds-vulkan-dev}
TAG=$1; shift
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
C=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-card)
ROOT=${GDS_RELEASE_ROOT:-$GDS_RELEASE}
DEV="--device $R --device $C"
if [ -n "${GDS_NVIDIA:-}" ]; then DEV="--gpus device=$GDS_NVIDIA -e NVIDIA_DRIVER_CAPABILITIES=all -e VK_ICD_FILENAMES=/w/nvidia_icd.json"; fi
OPT="pci=$GDS_PCI${GDS_BACKEND_OPT:+;$GDS_BACKEND_OPT}"
docker run -d --rm --name gds-vulkan-$TAG --network bridge $DEV \
  -u "$(id -u):$(id -g)" --group-add "$(stat -c %g $R)" -e HOME=/tmp \
  -v "$HERE":/w:ro -w /tmp -v "$GDS_GDS":/gds:ro -v "$GDS_MODEL":/model/$(basename "$GDS_MODEL"):ro -v "$ROOT":"$ROOT":ro \
  -p "${GDS_BIND:-127.0.0.1}:$GDS_PORT:$GDS_PORT" \
  --entrypoint /gds "$IMAGE" serve --model /model/$(basename "$GDS_MODEL") --release "$GDS_RELEASE" --backend vulkan --backend-dir /w/build \
  --backend-opt "$OPT" --listen 0.0.0.0:$GDS_PORT "$@"
