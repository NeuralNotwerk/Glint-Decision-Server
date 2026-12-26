#!/bin/bash
# Serve POST /v1/systemone from the SYCL backend inside the oneAPI container (detached, removed on stop).
#   GDS_PCI=0000:bb:dd.f GDS_GDS=/path/to/gds GDS_MODEL=/path/model.d1q.safetensors GDS_RELEASE=/path/release \
#   GDS_PORT=<port> ./serve.sh <tag> [gds serve options...]
#   GDS_RELEASE_ROOT  optional: a parent of GDS_RELEASE to mount instead (for releases that are symlinks into
#                     a cache, as Hugging Face snapshots are)
#   GDS_BIND          host address to publish on (default 127.0.0.1)
# The container is named gds-sycl-<tag>; stop it with `docker stop gds-sycl-<tag>`.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}" "${GDS_GDS:?path of the gds executable}" "${GDS_MODEL:?model file}" "${GDS_RELEASE:?release folder}" "${GDS_PORT:?port}"
IMAGE=${GDS_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-intel}
TAG=$1; shift
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
C=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-card)
ROOT=${GDS_RELEASE_ROOT:-$GDS_RELEASE}
docker run -d --rm --name ${GDS_NAME_PREFIX:-gds-sycl}-$TAG --network bridge --device $R --device $C -e UR_LOADER_USE_LEVEL_ZERO_V2=0 \
  -e SYCL_CACHE_PERSISTENT=1 -e SYCL_CACHE_DIR=/w/build/cache \
  -u "$(id -u):$(id -g)" --group-add "$(stat -c %g $R)" -e HOME=/tmp \
  -v "$HERE":/w -w /w -v "$GDS_GDS":/gds:ro -v "$GDS_MODEL":/model/$(basename "$GDS_MODEL"):ro -v "$ROOT":"$ROOT":ro \
  -p "${GDS_BIND:-127.0.0.1}:$GDS_PORT:$GDS_PORT" \
  --entrypoint bash "$IMAGE" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /gds serve --model /model/$(basename "$GDS_MODEL") --release '$GDS_RELEASE' --backend sycl --backend-dir /w/build --listen 0.0.0.0:$GDS_PORT \"\$@\"" -- "$@"
