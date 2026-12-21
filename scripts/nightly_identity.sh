#!/usr/bin/env bash
# Nightly identity soak wrapper (E1). Records JSON report under scratch/ and docs/benchmarks/.
set -euo pipefail

MODEL="${1:-/drive/bigfast/grim/models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
BIN="${GRIM_CLI:-/drive/bigfast/grim/target/release/grim-cli}"
STAMP="$(date -u +%Y-%m-%d)"
OUT="scratch/nightly_identity_${STAMP}.json"

mkdir -p scratch
python3 scripts/check_identity --bin "$BIN" --model "$MODEL" --out "$OUT" --spec-on-env "GRIM_FLASH_MTP=1 GRIM_MTP=on GRIM_MTP_DEPTH=1" --spec-off-env "GRIM_MTP=off"
