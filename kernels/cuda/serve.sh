#!/bin/bash
# Serve POST /v1/systemone from the CUDA backend inside the CUDA container (detached, removed on stop).
#   GDS_GDS=/path/to/gds GDS_MODEL=/path/model.d1q.safetensors GDS_RELEASE=/path/release GDS_PORT=<port> \
#   ./serve.sh <tag> [gds serve options...]
#   GDS_GPU           the card, as docker's --gpus device= takes it (index or GPU-<uuid>; default 0)
#   GDS_RELEASE_ROOT  optional: a parent of GDS_RELEASE to mount instead (for releases that are symlinks
#                     into a cache, as Hugging Face snapshots are)
#   GDS_BIND          host address to publish on (default 127.0.0.1)
# The container is named gds-cuda-<tag>; stop it with `docker stop gds-cuda-<tag>`.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_GDS:?path of the gds executable}" "${GDS_MODEL:?model file}" "${GDS_RELEASE:?release folder}" "${GDS_PORT:?port}"
IMAGE=${GDS_IMAGE:-nvidia/cuda:13.2.0-devel-ubuntu24.04}
TAG=$1; shift
ROOT=${GDS_RELEASE_ROOT:-$GDS_RELEASE}
docker run -d --rm --name gds-cuda-$TAG --network bridge --gpus "device=${GDS_GPU:-0}" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$HERE":/w:ro -w /w -v "$GDS_GDS":/gds:ro -v "$GDS_MODEL":/model/$(basename "$GDS_MODEL"):ro -v "$ROOT":"$ROOT":ro \
  -p "${GDS_BIND:-127.0.0.1}:$GDS_PORT:$GDS_PORT" \
  --entrypoint /gds "$IMAGE" serve --model /model/$(basename "$GDS_MODEL") --release "$GDS_RELEASE" --backend cuda --backend-dir /w/build \
  --listen 0.0.0.0:$GDS_PORT "$@"
