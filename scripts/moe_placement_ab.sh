#!/usr/bin/env bash
# Paired alternating A/B of MoE placement / peer-path knobs on one model.
#
# Each pair runs both arms back to back; the order flips every pair
# (A B, B A, A B, ...) so slow drift hits both arms equally. All GPU work is
# serialized with flock /tmp/grim-gpu.lock.
#
# Default arms (M1 placement A/B):
#   A = "2card": default placement (secondary GPU auto-enrolled).
#   B = "1card": GRIM_MOE_SECONDARY_GPU=off (every expert on GPU 0).
#
# Exact-skip A/B (I1a):
#   ARM_A_NAME=skip ARM_A_ENVS="" ARM_B_NAME=legacy ARM_B_ENVS="GRIM_INKLING2_PEER_SKIP=0" \
#     scripts/moe_placement_ab.sh 6
#
# Usage:
#   scripts/moe_placement_ab.sh [pairs]
# Env overrides: MODEL, PROMPT, TOKENS, OUT, BIN, GPU_LOCK,
#                ARM_A_NAME, ARM_A_ENVS, ARM_B_NAME, ARM_B_ENVS
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIRS="${1:-6}"
MODEL="${MODEL:-/drive/bigfast/grim/models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim}"
PROMPT="${PROMPT:-The capital of France is}"
TOKENS="${TOKENS:-64}"
OUT="${OUT:-/tmp/lane-d-ab}"
BIN="${BIN:-/drive/bigfast/grim/target/release/grim-cli}"
GPU_LOCK="${GPU_LOCK:-/tmp/grim-gpu.lock}"
ARM_A_NAME="${ARM_A_NAME:-2card}"
ARM_A_ENVS="${ARM_A_ENVS:-}"
ARM_B_NAME="${ARM_B_NAME:-1card}"
ARM_B_ENVS="${ARM_B_ENVS:-GRIM_MOE_SECONDARY_GPU=off}"

mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "missing binary: $BIN" >&2; exit 1; }

{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "binary: $BIN sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
  echo "commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown) ($(git -C "$ROOT" branch --show-current 2>/dev/null || echo detached))"
  echo "model: $MODEL"
  echo "prompt: $PROMPT"
  echo "tokens: $TOKENS pairs: $PAIRS"
  echo "arm A: $ARM_A_NAME [$ARM_A_ENVS]"
  echo "arm B: $ARM_B_NAME [$ARM_B_ENVS]"
  echo "rocm: $(cat /opt/rocm/.info/version 2>/dev/null || echo unknown)"
  echo "gpu:"
  amd-smi monitor 2>/dev/null | sed 's/^/  /' || echo "  amd-smi unavailable"
} > "$OUT/provenance.txt"
cat "$OUT/provenance.txt"

run_arm() { # run_arm <arm-name> <arm-envs> <pair>
  local arm="$1"
  local arm_envs="$2"
  local pair="$3"
  local tag="$arm-$pair"
  local -a envs=(GRIM_MTP=off)
  local -a extra=()
  if [ -n "$arm_envs" ]; then
    read -r -a extra <<< "$arm_envs"
    envs+=("${extra[@]}")
  fi
  echo "[ab] pair $pair arm $arm"
  flock "$GPU_LOCK" env "${envs[@]}" "$BIN" bench --mode decode \
    --model "$MODEL" --tokens "$TOKENS" --prompt "$PROMPT" \
    --output "$OUT/bench-$tag.json" > "$OUT/bench-$tag.log" 2>&1 \
    || { echo "[ab] arm $tag FAILED, see $OUT/bench-$tag.log" >&2; return 1; }
}

for pair in $(seq 1 "$PAIRS"); do
  if [ $((pair % 2)) -eq 1 ]; then
    run_arm "$ARM_A_NAME" "$ARM_A_ENVS" "$pair"
    run_arm "$ARM_B_NAME" "$ARM_B_ENVS" "$pair"
  else
    run_arm "$ARM_B_NAME" "$ARM_B_ENVS" "$pair"
    run_arm "$ARM_A_NAME" "$ARM_A_ENVS" "$pair"
  fi
done

python3 - "$OUT" "$PAIRS" "$ARM_A_NAME" "$ARM_B_NAME" <<'PY'
import json, statistics, sys, os
out, pairs, name_a, name_b = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
arms = [name_a, name_b]
data = {a: [] for a in arms}
for a in arms:
    for p in range(1, pairs + 1):
        f = os.path.join(out, f"bench-{a}-{p}.json")
        if os.path.exists(f):
            r = json.load(open(f))
            data[a].append(r[0] if isinstance(r, list) else r)
def med(xs): return statistics.median(xs) if xs else float("nan")
print("\narm     n  tok/s median (min-max)      step p50 ms median (min-max)   ttft ms median  sha")
for a in arms:
    rs = data[a]
    ts = [r["decode_tok_s"] for r in rs]
    p50 = [r["step_ms_p50"] for r in rs]
    tt = [r["ttft_ms"] for r in rs]
    shas = {r["output_sha256"] for r in rs}
    print(f"{a:6s} {len(rs):2d}  {med(ts):8.3f} ({min(ts):.3f}-{max(ts):.3f})  "
          f"{med(p50):8.3f} ({min(p50):.3f}-{max(p50):.3f})  {med(tt):8.1f}  {','.join(sorted(shas))}")
ta = [r["decode_tok_s"] for r in data[name_a]]
tb = [r["decode_tok_s"] for r in data[name_b]]
pa = [r["step_ms_p50"] for r in data[name_a]]
pb = [r["step_ms_p50"] for r in data[name_b]]
if ta and tb:
    print(f"\ntok/s delta ({name_b} vs {name_a}): {100*(med(tb)-med(ta))/med(ta):+.1f}%")
    print(f"step p50 delta ({name_b} vs {name_a}): {100*(med(pb)-med(pa))/med(pa):+.1f}%")
    print("paired per-pair tok/s ratios: " + ", ".join(f"{b/a:.3f}" for a, b in zip(ta, tb)))
    print("paired per-pair p50 ratios:   " + ", ".join(f"{b/a:.3f}" for a, b in zip(pa, pb)))
PY
