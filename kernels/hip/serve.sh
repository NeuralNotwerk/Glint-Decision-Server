#!/bin/bash
# Serve POST /v1/systemone from the HIP backend inside the ROCm container (detached, removed on stop).
#   GDS_PCI=0000:bb:dd.f GDS_GDS=/path/to/gds GDS_MODEL=/path/model.d1q.safetensors GDS_RELEASE=/path/release \
#   GDS_PORT=<port> ./serve.sh <tag> [gds serve options...]
#   GDS_RELEASE_ROOT  optional: a parent of GDS_RELEASE to mount instead (for releases that are symlinks into
#                     a cache, as Hugging Face snapshots are)
#   GDS_BIND          host address to publish on (default 127.0.0.1)
# The container is named gds-hip-<tag>; stop it with `docker stop gds-hip-<tag>`.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}" "${GDS_GDS:?path of the gds executable}" "${GDS_MODEL:?model file}" "${GDS_RELEASE:?release folder}" "${GDS_PORT:?port}"
IMAGE=${GDS_IMAGE:-radiance-build:latest}
TAG=$1; shift
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
ROOT=${GDS_RELEASE_ROOT:-$GDS_RELEASE}
docker run -d --rm --name gds-hip-$TAG --network bridge --device /dev/kfd --device $R \
  -u "$(id -u):$(id -g)" --group-add "$(stat -c %g $R)" --group-add "$(stat -c %g /dev/kfd)" -e HOME=/tmp \
  -v "$HERE":/w:ro -w /w -v "$GDS_GDS":/gds:ro -v "$GDS_MODEL":/model/$(basename "$GDS_MODEL"):ro -v "$ROOT":"$ROOT":ro \
  -p "${GDS_BIND:-127.0.0.1}:$GDS_PORT:$GDS_PORT" \
  --entrypoint /gds "$IMAGE" serve --model /model/$(basename "$GDS_MODEL") --release "$GDS_RELEASE" --backend hip --backend-dir /w/build \
  --listen 0.0.0.0:$GDS_PORT "$@"
