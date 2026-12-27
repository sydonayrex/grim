#!/usr/bin/env bash
set -euo pipefail
arm="$1"; shift
MODEL="${QWEN4_MODEL:-models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PROMPT="Write a concise explanation of Rust's ownership model and how borrowing prevents data races."
OUT="scratch/qwen4_${arm}.log"
mkdir -p scratch
flock /tmp/grim-gpu.lock env "$@" timeout 300 ./target/release/grim-cli run "$MODEL" "$PROMPT" \
  --device rocm:0 --temperature 0 --seed 42 --max-tokens 64 --raw > "$OUT" 2>&1
rg -q 'decode-graph: active' "$OUT" || { echo "$arm: decode graph not active"; exit 1; }
rg '\[grim\] Decode:' "$OUT"
awk '/\[Response\]/{p=1;next} /\[grim\] Done/{p=0} p{print}' "$OUT" > "scratch/qwen4_${arm}.response"
hash=$(sha256sum "scratch/qwen4_${arm}.response" | cut -d' ' -f1)
line=$(rg '\[grim\] Decode:' "$OUT" | tail -1)
printf '%s %s %s\n' "$arm" "$hash" "$line" >> scratch/qwen4_ledger.txt
echo "arm=$arm hash=$hash"
