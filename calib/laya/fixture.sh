#!/bin/bash
# A small random laya in any set of number formats, with golden vectors and the simulation's answers: what
# `gds check` needs to prove a backend on a card, made from public files and synthetic requests only.
#
#   fixture.sh RELEASE OUT FORMAT...      FORMAT: w8a8, fp8, mxfp4, mxfp8, nvfp4
#
# RELEASE is a snapshot of convaiinnovations/laya (its tokenizer, configuration and request code; the weights are not
# used). Needs Python with torch, transformers and safetensors ($PYTHON, default python3) and a few minutes on a CPU.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; N=${THREADS:-8}
[ $# -ge 3 ] || { sed -n 2,9p "$0"; exit 2; }
RELEASE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); shift 2
export LQ_WORK=$OUT LQ_NAME=tiny LQ_REPO=tiny OMP_NUM_THREADS=$N CUDA_VISIBLE_DEVICES=
mkdir -p "$OUT/release" "$OUT/builds" "$OUT/out"
if [ ! -f "$OUT/release/model.safetensors" ]; then LQ_BUNDLE=$RELEASE $PY "$HERE/tiny.py" "$OUT/release"; fi
export LQ_BUNDLE=$OUT/release
$PY "$HERE/tricky.py" "$OUT/requests.jsonl"
grep -q '"complete": true' "$OUT/stats/meta.json" 2>/dev/null || $PY "$HERE/calibrate.py" "$N" "$OUT/requests.jsonl"
cat > "$OUT/configs.json" <<'X'
{"w8a8": {"default": [8, 8]}, "fp8": {"default": ["fp8", "e4m3"]}, "mxfp4": {"default": ["mxfp4", "e4m3"]},
 "mxfp8": {"default": ["mxfp8", "e4m3"]}, "nvfp4": {"default": ["nvfp4", "nvfp4"]}}
X
for f in "$@"; do
  case $f in w8a8) p="8 8";; nvfp4) p="nvfp4 nvfp4";; *) p="$f e4m3";; esac
  $PY "$HERE/build.py" "$N" $p
  $PY "$HERE/pack.py" "$OUT/configs.json" "$f"
  $PY "$HERE/golden.py" "$OUT/configs.json" "$f" "$OUT/requests.jsonl" budget_edge
  rm -f "$OUT/out/requests.$f.jsonl"
  $PY "$HERE/evalq.py" "$N" "$OUT/requests.jsonl" "$OUT/configs.json" "$f"
done
echo "fixture: $OUT"
