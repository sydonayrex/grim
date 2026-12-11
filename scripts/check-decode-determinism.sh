#!/bin/bash
# Decode determinism gate: the SAME greedy command must emit the same text on
# every run. Fails on the first mismatch. This is the gate for the atomic
# MoE-combine class (see grim_moe_rows_reduce_w).
# Usage: scripts/check-decode-determinism.sh [model.grim] [reps]
set -u
BIN=${GRIM_CLI:-/drive/bigfast/grim/target/release/grim-cli}
MODEL=${1:-/drive/bigfast/grim/models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim}
REPS=${2:-3}
PROMPT="The capital of France is"
ref=""
for r in $(seq 1 "$REPS"); do
  out=$(env ${GATE_ENV:-} timeout 300 "$BIN" run "$MODEL" "$PROMPT" --temperature 0 --max-tokens 16 --seed 0 --raw 2>&1 \
    | sed -n '/\[Response\]/,/\[grim\] Done/p')
  if [ -z "$out" ]; then echo "GATE FAIL: run $r produced no response"; exit 1; fi
  h=$(printf '%s' "$out" | md5sum | cut -d' ' -f1)
  echo "run $r: $h"
  if [ -z "$ref" ]; then
    ref=$h; ref_out=$out
  elif [ "$h" != "$ref" ]; then
    echo "GATE FAIL: run $r differs from run 1"
    diff <(printf '%s\n' "$ref_out") <(printf '%s\n' "$out") | head -n 10
    exit 1
  fi
done
echo "GATE PASS: $REPS/$REPS identical"
