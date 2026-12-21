#!/usr/bin/env bash
# CI lint (T1): flag silent graph / fast-path disable sites lacking a reason note.
# Usage: scripts/check-fastpath-reasons.sh [path...]
set -euo pipefail

TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
  TARGETS=(crates/grim-engine/src crates/grim-models/transformer/src crates/grim-backend-rocm/src)
fi

violations=0
# Look for explicit fast-path disable assignments or fallbacks without a nearby
# telemetry/reason marker (emit_fallback, record_off, eprintln!, log::, tracing::, // reason).
while IFS= read -r hit; do
  file="${hit%%:*}"
  rest="${hit#*:}"
  line="${rest%%:*}"
  start=$(( line > 4 ? line - 4 : 1 ))
  end=$(( line + 4 ))
  ctx=$(sed -n "${start},${end}p" "$file")
  if ! printf '%s\n' "$ctx" | grep -qE "emit_fallback|record_off|record_partial|eprintln!|log::|tracing::|reason:|note:"; then
    echo "SILENT-DISABLE $hit"
    violations=$((violations + 1))
  fi
done < <(grep -rnE "disable_decode_graph|graph_capture_enabled\s*=\s*false|allow_fastpath\s*=\s*false|GRIM_STRICT_FASTPATH" "${TARGETS[@]}" 2>/dev/null | grep -v "fn " | grep -v "test" | grep -vE ":[0-9]+:\s*//" || true)

if [ "$violations" -gt 0 ]; then
  echo "FAIL: $violations silent fast-path disable site(s) without reason note"
  exit 1
fi
echo "PASS: check-fastpath-reasons.sh (0 silent disables)"
