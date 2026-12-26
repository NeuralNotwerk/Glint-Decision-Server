#!/bin/bash
# One GPU run of a built program inside the CUDA container, with a sensor log beside its output.
#   ./run.sh <tag> <timeout_s> <program> [args...]
#   GDS_GPU    the card, as docker's --gpus device= takes it (index or GPU-<uuid>; default 0)
#   GDS_DATA   optional directory mounted read-only at /data (model files, golden vectors)
#   GDS_MOUNTS optional extra "-v host:container[:ro] ..." for the container
#   GDS_ENV    optional extra "-e NAME=VALUE ..." for the container
#   GDS_NAME_PREFIX  container name prefix (default gds-cuda); the container is <prefix>-<tag>
# Output: build/out_<tag>.txt, build/sensors_<tag>.log (time, temperature C, power W, clock MHz,
# utilisation %, memory used MiB; read with nvidia-smi, nothing is written to the card's settings).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GDS_IMAGE:-nvidia/cuda:13.2.0-devel-ubuntu24.04}
GPU=${GDS_GPU:-0}
TAG=$1; TMO=$2; shift 2
mkdir -p "$HERE/build"
nvidia-smi -i "$GPU" --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,utilization.gpu,memory.used --format=csv,noheader -lms 250 > "$HERE/build/sensors_$TAG.log" 2>/dev/null &
SP=$!
DATA=""; [ -n "${GDS_DATA:-}" ] && DATA="-v $GDS_DATA:/data:ro"
docker run --rm --name ${GDS_NAME_PREFIX:-gds-cuda}-$TAG --network bridge --gpus "device=$GPU" ${GDS_ENV:-} ${GDS_MOUNTS:-} \
  -u "$(id -u):$(id -g)" -e HOME=/tmp $DATA -v "$HERE":/w -w /w \
  --entrypoint timeout "$IMAGE" "$TMO" "$@" > "$HERE/build/out_$TAG.txt" 2>&1
RC=$?
kill $SP 2>/dev/null
echo "rc=$RC peak $(sort -t, -k2 -n "$HERE/build/sensors_$TAG.log" | tail -1 | cut -d, -f2,3)"
exit $RC
