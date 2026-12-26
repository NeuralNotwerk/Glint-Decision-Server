#!/bin/bash
# One GPU run of a built program inside the ROCm container, with a read-only sensor log.
#   GDS_PCI=0000:bb:dd.f ./run.sh <tag> <timeout_s> <program> [args...]
#   GDS_PCI    PCI address of the card; only /dev/kfd and that card's render node are passed in
#   GDS_DATA   optional directory mounted read-only at the same path (model files, golden vectors)
#   GDS_MOUNT  optional extra directory mounted read-only at the same path (e.g. a build tree)
#   GDS_RW     optional directory mounted read-write at the same path (answers written by gds check)
#   GDS_ENV    optional extra "-e NAME=VALUE ..." for the container
#   GDS_NAME_PREFIX  container name prefix (default gds-hip); the container is <prefix>-<tag>
#   GDS_TMAX   junction temperature (C) at which the run is stopped (default 85)
# Output: build/out_<tag>.txt, build/sensors_<tag>.log (time, sclk MHz, W, edge / junction / memory C).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}"
IMAGE=${GDS_IMAGE:-radiance-build:latest}
TAG=$1; TMO=$2; shift 2
H=$(ls -d /sys/bus/pci/devices/$GDS_PCI/hwmon/hwmon* 2>/dev/null | head -1)
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
NAME=${GDS_NAME_PREFIX:-gds-hip}-$TAG
mkdir -p "$HERE/build"
( while :; do
    J=$(( $(cat $H/temp2_input) / 1000 ))
    echo "$(date +%s.%N) $(( $(cat $H/freq1_input) / 1000000 )) $(( $(cat $H/power1_average) / 1000000 )) $(( $(cat $H/temp1_input) / 1000 )) $J $(( $(cat $H/temp3_input) / 1000 ))"
    if [ "$J" -ge "${GDS_TMAX:-85}" ]; then echo "junction $J C: stopping $NAME" >&2; docker stop -t 1 $NAME >/dev/null 2>&1; fi
    sleep 0.2
  done ) > "$HERE/build/sensors_$TAG.log" &
SP=$!
MNT=""
[ -n "${GDS_DATA:-}" ] && MNT="$MNT -v $GDS_DATA:$GDS_DATA:ro"
[ -n "${GDS_MOUNT:-}" ] && MNT="$MNT -v $GDS_MOUNT:$GDS_MOUNT:ro"
[ -n "${GDS_RW:-}" ] && MNT="$MNT -v $GDS_RW:$GDS_RW"
docker run --rm --name $NAME --network bridge --device /dev/kfd --device $R ${GDS_ENV:-} \
  -u "$(id -u):$(id -g)" --group-add "$(stat -c %g $R)" --group-add "$(stat -c %g /dev/kfd)" -e HOME=/tmp $MNT -v "$HERE":/w -w /w \
  --entrypoint timeout "$IMAGE" "$TMO" "$@" > "$HERE/build/out_$TAG.txt" 2>&1
RC=$?
kill $SP 2>/dev/null
awk '{ if ($2 > f) f = $2; if ($3 > p) p = $3; if ($5 > j) j = $5; if ($6 > m) m = $6 } END { printf "rc='$RC' node '$R' peak: sclk %d MHz, %d W, junction %d C, memory %d C\n", f, p, j, m }' "$HERE/build/sensors_$TAG.log"
exit $RC
