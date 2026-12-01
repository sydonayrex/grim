#!/usr/bin/env bash
# Per-op rowwise ablation for the WI-2 M=2 verify path, driven by the
# d_m2_teacher_forced test (per-position M=1 vs M=2 logits).
#
# run_27b_probe.sh is hardcoded to `grim-cli run` and cannot wrap the test,
# so this driver mirrors its hygiene exactly:
#   - single-run guard (refuses if grim-cli is already running)
#   - ulimit -c 0  (a crash cannot write another multi-GB GPU core)
#   - per run: git hash, FULL GRIM_* env, VRAM before/after, exit code
#   - one run at a time, no rebuild between runs of the series
#
# Criteria (pre-declared, unchanged):
#   - ZERO flips where the M=1 top-2 gap > 0.5   (hard gate)
#   - flip rate < 5% where the gap < 0.1          (budget)
#   - max / mean / median |Δlogit| reported per row, flips split by gap bucket
#
# Usage: scripts/run_d_m2_ablation.sh <outdir>
set -euo pipefail
ulimit -c 0

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTDIR="${1:?usage: $0 <outdir>}"
mkdir -p "$OUTDIR"
BIN="$REPO/target/release/deps/d_m2_teacher_forced-db238f3a19ee2fa3"
[ -x "$BIN" ] || { echo "missing test binary: $BIN (build it first)" >&2; exit 2; }

if pgrep -x grim-cli >/dev/null 2>&1; then
  echo "REFUSING: another grim-cli is already running (single-run rule)." >&2
  pgrep -ax grim-cli >&2 || true
  exit 3
fi

OPS=(alpha out_proj attn_out attn_qkv conv scan)

# run <label> <ENV=VAL...>
run() {
  local label="$1"; shift
  local log="$OUTDIR/$label.log"
  {
    echo "=== $label $(date -Is) ==="
    echo "commit: $(git -C "$REPO" rev-parse HEAD)  branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
    echo "flags: $*"
    echo "--- ambient GRIM_* ---"; env | grep '^GRIM_' | sort || echo "(none)"
    echo "--- vram before ---"; rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\[|Used' || echo "(rocm-smi n/a)"
  } > "$log"
  env "$@" timeout 600 "$BIN" --ignored --nocapture >>"$log" 2>&1
  local rc=$?
  {
    echo "--- exit=$rc ---"
    echo "--- vram after ---"; rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\[|Used' || echo "(rocm-smi n/a)"
  } >> "$log"
  echo "[$label] rc=$rc  $(grep -E '\[d_m2\] ROW[01] ' "$log" | tr '\n' ' ')"
}

# --- controls -------------------------------------------------------------
run control_master_on   GRIM_KDA_STEP_WINDOW=1
run control_all_off     GRIM_KDA_STEP_WINDOW=0

# --- leave-one-out: master on, one op off --------------------------------
for op in "${OPS[@]}"; do
  run "loo_${op}" GRIM_KDA_STEP_WINDOW=1 "GRIM_KDA_ROWWISE_${op^^}=0"
done

# --- add-one-in: all off, one op on --------------------------------------
for op in "${OPS[@]}"; do
  run "aoi_${op}" GRIM_KDA_STEP_WINDOW=0 "GRIM_KDA_ROWWISE_${op^^}=1"
done

echo "=== done; logs in $OUTDIR ==="