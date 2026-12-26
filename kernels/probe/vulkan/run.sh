#!/bin/bash
# Run the Vulkan probe on one card from inside the gds-vulkan-dev image.
#   GDS_PCI=dddd:bb:dd.f ./run.sh [vkprobe arguments...]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GDS_PCI:?set GDS_PCI to the PCI address of the card}"
IMAGE=${GDS_IMAGE:-gds-vulkan-dev}
R=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-render)
C=$(readlink -f /dev/dri/by-path/pci-$GDS_PCI-card)
exec docker run --rm --name gds-vulkan-probe --device "$R" --device "$C" -u "$(id -u):$(id -g)" --group-add "$(stat -c %g "$R")" \
  -e HOME=/tmp -v "$HERE":/w:ro -w /w "$IMAGE" timeout "${GDS_TIMEOUT:-300}" build/vkprobe pci="$GDS_PCI" "$@"
