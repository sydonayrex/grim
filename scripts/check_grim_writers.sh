#!/usr/bin/env bash
# Guard: every .grim container writer must be allow-listed with a test that
# proves its output keeps sidecars/attachments. Catches new writers the plan
# does not name.
set -euo pipefail
cd "$(dirname "$0")/.."
allow="scripts/grim_writers.allowlist"

# Writer files: any non-test source that serializes a grim container, either
# by calling a writer or by defining one.
mapfile -t writers < <(grep -rIln --include='*.rs' \
  -E 'GrimFile(::|V2::)write|write_attachments\(|fn write<W: Write' crates/*/src \
  | sort -u)

fail=0
for f in "${writers[@]}"; do
  line=$(grep -F "$f:" "$allow" || true)
  if [[ -z "$line" ]]; then
    echo "UNGUARDED WRITER: $f - add '$f:<preservation test>' to $allow"
    fail=1
    continue
  fi
  test_name=${line#*:}
  if ! grep -rIq --include='*.rs' "fn $test_name" crates; then
    echo "MISSING TEST: $f names '$test_name' but no such test exists"
    fail=1
  fi
done

# Fail on stale allowlist entries too.
while IFS=: read -r f _t; do
  [[ -z "${f:-}" || "$f" == \#* ]] && continue
  printf '%s\n' "${writers[@]}" | grep -qxF "$f" || {
    echo "STALE: $f is allow-listed but no longer writes a container"
    fail=1
  }
done < <(grep -v '^#' "$allow" | grep -v '^$')

if [[ $fail -ne 0 ]]; then
  exit 1
fi
echo "grim writer guard: ${#writers[@]} writers, all guarded"
