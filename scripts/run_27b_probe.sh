#!/usr/bin/env bash
# One-at-a-time 27B MTP probe run.
#
# Guards against the 2026-11-30 OOM (two 27B models on two cards because a
# foreground run overlapped a background batch) and makes contamination
# visible: every run records the git build, the GRIM_* flags, free VRAM and
# live grim PIDs BEFORE, so a later reader can tell whether the numbers were
# taken under pressure or from a different binary.
#
# Usage: scripts/run_27b_probe.sh <out.log> [ENV=VAL ...] -- <grim-cli run args...>
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLI="$REPO/target/release/grim-cli"

OUT="${1:?usage: $0 <out.log> [ENV=VAL ...] -- <args>}"
shift

ENVS=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift

# --- single-run guard -----------------------------------------------------
# `pgrep -x grim-cli` matches only processes whose executable name is exactly
# grim-cli, so the wrapper (bash) and this pgrep never match themselves.
if pgrep -x grim-cli >/dev/null 2>&1; then
  echo "REFUSING: another grim-cli is already running (single-run rule)." >&2
  pgrep -ax grim-cli >&2 || true
  exit 3
fi

{
  echo "=== run_27b_probe $(date -Is) ==="
  echo "--- build ---"
  echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
  echo "commit: $(git -C "$REPO" rev-parse HEAD)"
  echo "dirty:  $(git -C "$REPO" status --porcelain | head -5 | tr '\n' ';')"
  echo "--- run env args ---"; printf '%s\n' "${ENVS[@]}"
  echo "--- ambient GRIM_* ---"; env | grep '^GRIM_' | sort || echo "(none)"
  echo "--- vram before ---"
  rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\[|Used' || echo "(rocm-smi unavailable)"
  echo "--- grim pids before ---"; pgrep -ax grim-cli || echo "(none)"
} | tee "$OUT"

# --- the single run -------------------------------------------------------
env GRIM_KV_CACHE_LEN=32768 "${ENVS[@]}" timeout 480 "$CLI" run \
  "$REPO/models/qwen38-27b/Qwen3.8-27B-Q4_K_M.gguf" "Explain how a transistor works." \
  --raw --temperature 0 --repeat-penalty 1.0 "$@" >>"$OUT" 2>&1
RC=$?

# --- post-run contamination record ---------------------------------------
{
  echo "--- run exit=$RC ---"
  echo "--- vram after ---"
  rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\[|Used' || echo "(rocm-smi unavailable)"
  echo "--- placement ---"
  grep -hE 'split plan|capacity-aware placement|placement reserve' "$OUT" || echo "(no placement line)"
  echo "--- decode ---"
  grep -h 'Decode:' "$OUT" || true
} | tee -a "$OUT"
exit "$RC"
