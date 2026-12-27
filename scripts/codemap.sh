#!/bin/sh
# Regenerates the call-graph maps in docs/codemap/ with cgg (https://github.com/NeuralNotwerk/cgg).
#   scripts/codemap.sh [SOURCE_ROOT]      SOURCE_ROOT defaults to the repository root
# Mermaid only: it is the format written for a reader's context window. The pre-commit hook
# (.githooks/pre-commit) runs this on the staged tree, so the maps always describe the commit they are in.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
ROOT=${1:-$REPO}
OUT=$REPO/docs/codemap
command -v cgg >/dev/null 2>&1 || { echo "codemap: cgg is not installed (https://github.com/NeuralNotwerk/cgg); maps not regenerated" >&2; exit 3; }
mkdir -p "$OUT"
cd "$ROOT"
map() {  # map <name> <cgg arguments...>
  name=$1; shift
  cgg "$@" -t mermaid -o "$OUT/$name.mmd" 2>/dev/null || { echo "codemap: cgg failed on $name" >&2; exit 1; }
  rm -f "$OUT/$name.mmd.audit.json"   # cgg's run log: it holds times and paths, so it is not kept
}
map project          src kernels calib tests --rollup 100k   # everything, coarsened to fit a budget
map server           src                                     # the host: HTTP, contract, engine, families
map server-core      src --exclude-partial family:: --exclude-partial media::
map family-d1        src --filter 'family::d1' -n 1
map family-qwen35    src --filter 'family::qwen35' -n 1      # the trunk most families share
map family-decider4b src --filter 'family::decider4b' -n 1
map family-sensenova src --filter 'family::sensenova' -n 1
map family-d3        src --filter 'family::d3' -n 1
map family-decider   src --filter 'family::decider::' -n 1
map family-intern    src --filter 'family::intern' -n 1
map family-strands   src --filter 'family::strands' -n 1
map family-h2o       src --filter 'family::h2o' -n 1
map family-pplx      src --filter 'family::pplx' -n 1
map family-lfm2      src --filter 'family::lfm2' -n 1
map family-nemotron  src --filter 'family::nemotron' -n 1
map family-laya      src --filter 'family::laya' -n 1
map media            src --filter 'media::' -n 1
map gpu              kernels/sycl kernels/hip kernels/cuda kernels/vulkan kernels/metal --rollup 100k
map backend-cpu      kernels/cpu
map backend-sycl     kernels/sycl
map backend-hip      kernels/hip
map backend-cuda     kernels/cuda
map backend-vulkan   kernels/vulkan
map backend-metal    kernels/metal                           # the host side: cgg does not read the shaders
map calib            calib
map tests            tests
# The one boundary a call graph cannot show: the host looks backend functions up by name at run time.
python3 -I "$REPO/scripts/interface_map.py" "$ROOT" "$OUT/interface.md" || { echo "codemap: interface_map.py failed" >&2; exit 1; }
