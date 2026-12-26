#!/usr/bin/env bash
set -euo pipefail
# Simple DFlash2 soak/hash gate (one GPU test at a time).
# Usage: scripts/dflash2_soak.sh [runs]
RUNS=${1:-3}
MODEL=${MODEL:-models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim}
DRAFT=${DRAFT:-models/Inkling2mini/dflash2.safetensors}
PROMPT=${PROMPT:-"Write a concise explanation of Rust's ownership model and how borrowing prevents data races."}
OUTDIR=${OUTDIR:-scratch/dflash2_soak_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUTDIR"
amd-smi process | tail -20
for i in $(seq 1 "$RUNS"); do
  echo "== run $i/$RUNS =="
  amd-smi process | tail -5
  flock /tmp/grim-gpu.lock env GRIM_DFLASH2_NO_SUFFIX=1 GRIM_SPEC_MIN_DEPTH=2 timeout 300 \
    ./target/release/grim-cli run "$MODEL" "$PROMPT" \
    --draft-model "$DRAFT" --device rocm:0 --temperature 0 --seed 42 --max-tokens 64 \
    > "$OUTDIR/run_$i.log" 2>&1
  rg "TTFT|ms/token|tok/step|Accept|decode-graph|Done|Response" "$OUTDIR/run_$i.log" | tail -8 || true
done
echo "== hashes =="
for i in $(seq 1 "$RUNS"); do
  awk '/\[Response\]/{p=1;next} /\[grim\] Done/{p=0} p{print}' "$OUTDIR/run_$i.log" | sha256sum | tee "$OUTDIR/run_$i.hash"
done
echo "== summary =="
rg "ms/token|tok/step|Accept" "$OUTDIR"/*.log || true
