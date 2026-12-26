#!/bin/bash
# One GPU run of a built program inside the oneAPI container, with a read-only sensor log.
#   GDS_PCI=0000:bb:dd.f ./run.sh <tag> <timeout_s> <program> [args...]
#   GDS_PCI    PCI address of the card (its DRM nodes are looked up by path on every run)
#   GDS_DATA   optional directory mounted read-only at /data (model files, golden vectors)
#   GDS_NAME_PREFIX  container name prefix (default gds-sycl); the container is <prefix>-<tag>
#   GDS_ENV    optional extra "-e NAME=VALUE ..." for the container
# Output: build/out_<tag>.txt, build/sensors_<tag>.log (time, clock MHz, card energy uJ, throttle flags).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}"
IMAGE=${GDS_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-intel}
TAG=$1; TMO=$2; shift 2
D=/sys/bus/pci/devices/$GDS_PCI
H=$(ls -d $D/hwmon/hwmon* 2>/dev/null | head -1)
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
C=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-card)
F=$D/tile0/gt0/freq0
( while :; do echo "$(date +%s.%N) $(cat $F/act_freq) $(cat $F/cur_freq) $(cat $H/energy1_input) $(cat $H/energy2_input) $(cat $F/throttle/status) $(cat $F/throttle/reason_pl1) $(cat $F/throttle/reason_pl2) $(cat $F/throttle/reason_thermal) $(cat $H/temp2_input)"; sleep 0.1; done ) > "$HERE/build/sensors_$TAG.log" 2>/dev/null &
SP=$!
sleep 0.5
DATA=""; [ -n "${GDS_DATA:-}" ] && DATA="-v $GDS_DATA:/data:ro"
docker run --rm --name ${GDS_NAME_PREFIX:-gds-sycl}-$TAG --network bridge --device $R --device $C -e UR_LOADER_USE_LEVEL_ZERO_V2=0 ${GDS_ENV:-} \
  -u "$(id -u):$(id -g)" --group-add "$(stat -c %g $R)" -e HOME=/tmp $DATA -v "$HERE":/w -w /w \
  --entrypoint bash "$IMAGE" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec timeout $TMO \"\$@\"" -- "$@" > "$HERE/build/out_$TAG.txt" 2>&1
RC=$?
sleep 0.5
kill $SP 2>/dev/null
echo "rc=$RC nodes $R $C"
exit $RC
