#!/bin/bash
# The host's conformance tests against this backend, on the card, inside the CUDA container.
#   ./conf.sh [backend options]      (builds the test program with the host's cargo first)
#   GDS_CONF_BIN  a test program built earlier, to run instead of building one
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=${GDS_CONF_BIN:-}
if [ -z "$BIN" ]; then
  BIN=$(cd "$ROOT" && cargo test --release --test backend_conformance --no-run 2>&1 | sed -n 's/.*Executable.*(\(.*\))/\1/p')
  [ -n "$BIN" ] || { echo "could not build the conformance test" >&2; exit 2; }
  BIN=$ROOT/$BIN
fi
GDS_MOUNTS="-v $(dirname "$BIN"):$(dirname "$BIN"):ro" GDS_ENV="-e GLINT_TEST_BACKEND=/w/build/libglint_cuda.so -e GLINT_TEST_BACKEND_OPT=${1:-}" \
  "$HERE/run.sh" conf 300 "$BIN" --test-threads=1 --nocapture
