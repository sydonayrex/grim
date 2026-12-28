#!/usr/bin/env bash
# Per-op profile of one Qwen4 plain (M=1) vs MTP verify (M=3) decode run.
#
# OPERATOR CONTRACT: run `amd-smi process` as its own command and read the
# output BEFORE invoking this script. Abort if another owner is present.
# This script never calls amd-smi; it only serializes each GPU command under
# `flock /tmp/grim-gpu.lock`.
set -euo pipefail

arm="${1:?usage: qwen4_verify_profile.sh plain|mtp}"
model="${QWEN4_MODEL:-models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
prompt="Write a concise explanation of Rust's ownership model and how borrowing prevents data races."
out="scratch/qwen4_profile_${arm}"
mkdir -p "$out"

case "$arm" in
  plain) mtp_env=(GRIM_MTP=off) ;;
  mtp)   mtp_env=(GRIM_MTP=on GRIM_MTP_DEPTH=2) ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac

# 1. Clean timing run with wall-clock phase trace, per-stage decode ledger,
#    and MTP debug. No rocprofv3 overhead in this measurement.
flock /tmp/grim-gpu.lock env "${mtp_env[@]}" \
  GRIM_PHASE_TRACE=1 GRIM_DECODE_LEDGER=1 GRIM_MTP_DEBUG=1 \
  timeout 300 ./target/release/grim-cli run "$model" "$prompt" \
  --device rocm:0 --temperature 0 --seed 42 --max-tokens 64 --raw \
  > "$out/run.log" 2>&1

# 2. rocprofv3 kernel + graph + D2H/H2D copy trace for per-op attribution
#    and GPU-busy vs wall-clock idle-gap analysis.
flock /tmp/grim-gpu.lock env "${mtp_env[@]}" \
  timeout 600 /opt/rocm/bin/rocprofv3 \
  --kernel-trace --hip-graph-trace --memory-copy-trace \
  --output-format csv --output-directory "$out/rocprof" -- \
  ./target/release/grim-cli run "$model" "$prompt" \
  --device rocm:0 --temperature 0 --seed 42 --max-tokens 64 --raw \
  > "$out/rocprof_run.log" 2>&1

echo "[$arm] clean: $(rg '\[grim\] Decode:' "$out/run.log" | tail -1)"
echo "[$arm] rocprof csv: $(find "$out/rocprof" -name '*.csv' | tr '\n' ' ')"
