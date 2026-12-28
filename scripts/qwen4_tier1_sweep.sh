#!/usr/bin/env bash
# Tier 1 env-only sweep for Qwen4 MoE MTP performance.
# Each candidate is paired with a fresh plain (MTP off) control to cancel
# warm-up/VRAM drift; all runs share scripts/qwen4_gate.sh's lock, tuple,
# timeout, and greedy hash gate.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scratch/qwen4_tier1

arms=(
  "minconf09|GRIM_MTP=on GRIM_MTP_MIN_CONF=0.9"
  "depth1|GRIM_MTP=on GRIM_MTP_DEPTH=1"
  "router4|GRIM_MTP=on GRIM_QWEN4_ROUTER_PER_ROW=0"
  "fusednorm|GRIM_MTP=on GRIM_QWEN4_FUSED_NORM=1"
  "subvocab|GRIM_MTP=on GRIM_MTP_DRAFT_VOCAB=65536"
  "verifygraph|GRIM_MTP=on GRIM_MTP_VERIFY_GRAPH=1"
  "specwidth|GRIM_MTP=on GRIM_SPEC_WIDTH=1"
  "kvf32_plain|GRIM_MTP=off GRIM_KV_ARENA=f32"
  "ple_spill_plain|GRIM_MTP=off GRIM_PLE_SPILL_F32=scratch/qwen4_tier1/ple_f32.bin"
  "combo|GRIM_MTP=on GRIM_MTP_MIN_CONF=0.9 GRIM_QWEN4_ROUTER_PER_ROW=0 GRIM_QWEN4_FUSED_NORM=1 GRIM_MTP_DRAFT_VOCAB=65536 GRIM_MTP_VERIFY_GRAPH=1"
)

printf 'arm\thash\ttok_s\tms_step\ttok_per_step\n' > scratch/qwen4_tier1/summary.tsv
for spec in "${arms[@]}"; do
  name="${spec%%|*}"
  envs="${spec#*|}"
  ctrl="ctrl_${name}"
  # shellcheck disable=SC2086
  bash scripts/qwen4_gate.sh "$ctrl" GRIM_MTP=off >/dev/null || { echo "CONTROL FAILED: $ctrl"; continue; }
  # shellcheck disable=SC2086
  if ! bash scripts/qwen4_gate.sh "t1_${name}" $envs >/dev/null; then
    echo "ARM FAILED: t1_${name} ($envs)"
    continue
  fi
  for tag in "$ctrl" "t1_${name}"; do
    # parse from the ledger row written by the gate script
    row=$(grep "^${tag} " scratch/qwen4_ledger.txt | tail -1)
    h=$(echo "$row" | awk '{print $2}')
    tok=$(echo "$row" | grep -oE '[0-9.]+ tokens/sec' | awk '{print $1}')
    ms=$(echo "$row" | grep -oE '[0-9.]+ ms/step' | awk '{print $1}')
    tps=$(echo "$row" | grep -oE '[0-9.]+ tok/step' | awk '{print $1}')
    printf '%s\t%s\t%s\t%s\t%s\n' "$tag" "$h" "$tok" "$ms" "$tps" >> scratch/qwen4_tier1/summary.tsv
  done
  echo "=== $name ($envs) ==="
  tail -2 scratch/qwen4_tier1/summary.tsv
done
