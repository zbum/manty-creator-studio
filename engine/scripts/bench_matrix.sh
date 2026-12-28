#!/usr/bin/env bash
# Phase 1 benchmark matrix (model size x precision x device) on one video.
#
# usage: scripts/bench_matrix.sh VIDEO [OUT_JSONL]
#   env FRAME=N BOX=x0,y0,x1,y1   prompt in displayed source pixels (default: largest face
#                                 found by Apple Vision, see `mantyblur-poc suggest`)
#   env BENCH_FRAMES=300          frames tracked per run, starting at FRAME (bounds run time)
#   env QUICK=1                   fp16 models only (skip fp32/bf16/CPU)
# Work files go to ~/.cache/mantyblur/work/<video name>; nothing leaves this machine.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  sed -n '2,10p' "$0"; exit 2
fi
VIDEO=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NAME=$(basename "${VIDEO%.*}")
HOST=$(sysctl -n machdep.cpu.brand_string | tr ' ' '-' | tr '[:upper:]' '[:lower:]')
cd "$(dirname "$0")/.."
OUT=${2:-../docs/benchmarks/phase1-track-${NAME}-${HOST}.jsonl}
WORK=~/.cache/mantyblur/work/$NAME
POC=.venv/bin/mantyblur-poc
export TQDM_DISABLE=1

if [[ ! -f $WORK/work.json ]]; then
  echo "== preparing analysis frames -> $WORK" >&2
  $POC prepare --video "$VIDEO" --work "$WORK" > /dev/null
fi
if [[ -z ${BOX:-} ]]; then
  echo "== finding a face (Apple Vision)" >&2
  S=$($POC suggest --work "$WORK")
  FRAME=${FRAME:-$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['frame'])" "$S")}
  BOX=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['box'])" "$S")
fi
FRAME=${FRAME:-0}
NFR=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['num_frames'])" "$WORK/work.json")
LAST=$(( FRAME + ${BENCH_FRAMES:-300} - 1 )); (( LAST > NFR - 1 )) && LAST=$(( NFR - 1 ))
echo "== prompt frame $FRAME box $BOX, frames $FRAME..$LAST -> $OUT" >&2

: > "$OUT"
run() {  # label, extra args...
  local label=$1; shift
  local tmp; tmp=$(mktemp)
  if $POC track --work "$WORK" --masks "bench_$label" --frame "$FRAME" --obj 1 --box "$BOX" \
       --range "$FRAME,$LAST" "$@" > "$tmp" 2>"$tmp.err"; then
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['label']=sys.argv[2]; d.pop('chunks'); print(json.dumps(d))" "$tmp" "$label" >> "$OUT"
  else
    echo "{\"label\": \"$label\", \"error\": $(tail -1 "$tmp.err" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read().strip()))')}" >> "$OUT"
  fi
  rm -f "$tmp" "$tmp.err"
  python3 -c "import json,sys;d=json.loads(sys.argv[1]);print(f\"{d['label']:24s} fps={d.get('track_fps')} rss={d.get('peak_rss_mb')}MB lost={d.get('lost_ranges')} err={d.get('error','')}\")" "$(tail -1 "$OUT")"
}
for m in tiny small base_plus large; do run "${m}_fp16" --model $m --precision fp16; done
if [[ -z ${QUICK:-} ]]; then
  for m in small large; do run "${m}_bf16" --model $m --precision bf16; done
  run small_fp32 --model small --precision fp32
  run small_cpu_fp32_60 --model small --precision fp32 --device cpu --range "$FRAME,$(( FRAME + 59 < LAST ? FRAME + 59 : LAST ))"
fi
$POC sheet --work "$WORK" --masks bench_small_fp16 --out "$WORK/sheet_small_fp16.jpg" \
  --frames "$(.venv/bin/python -c "import numpy as n,sys;print(','.join(str(int(x)) for x in n.linspace(int(sys.argv[1]),int(sys.argv[2]),12)))" "$FRAME" "$LAST")" > /dev/null
echo "== done: $OUT ; check tracking visually: $WORK/sheet_small_fp16.jpg" >&2
