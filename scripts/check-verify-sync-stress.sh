#!/usr/bin/env bash
# WI-2b gate (PLAN-qwen35-decode-ttft): stress the verify-window buffer
# lifetime.
#
# The sync at `qwen35.rs` ("make sure they completed before the retained
# buffers are dropped") exists because the verify window pushes five
# per-token `narrow_rows` buffers plus their handles onto two Vecs and only
# frees them at the end of the window, with a device-wide `synchronize()`
# in between. The documented failure it was added for is an INTERMITTENT GPU
# page fault on dev1, caught once by the semantic gate — so a single green
# run proves nothing. This gate is the repetition: `GRIM_STRESS_RUNS`
# consecutive executions (default 20) of both KDA parity gates with
# `GRIM_RESIDENCY_CHECK=1`, failing on the FIRST fault.
#
# Why these two tests: `qwen35_kda_d2d_parity` drives the device KDA path
# (the code that owns the retained buffers) and `qwen35_m_row_parity` drives
# the M=2 verify window — the exact shape (seq_len=2) the step loop runs for.
#
# Usage:
#   GRIM_GPU_TEST=1 scripts/check-verify-sync-stress.sh
#   GRIM_GPU_TEST=1 GRIM_STRESS_RUNS=50 scripts/check-verify-sync-stress.sh
#
# Reads/writes no model files. Refuses to run without GRIM_GPU_TEST=1 so a
# GPU-less box cannot report this gate green with zero assertions run.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

if [ "${GRIM_GPU_TEST:-}" != "1" ]; then
    echo "REFUSING: set GRIM_GPU_TEST=1 (a --ignored GPU test silently no-ops without it," >&2
    echo "          which would report this gate green with nothing run)." >&2
    exit 2
fi

RUNS="${GRIM_STRESS_RUNS:-20}"
PKG=grim-models-transformer
TESTS=(qwen35_kda_d2d_parity qwen35_m_row_parity)

echo "[stress] building test binaries"
cargo test -p "$PKG" --no-run --test "${TESTS[0]}" --test "${TESTS[1]}" 2>&1 | tail -2 || exit 1

# Resolve the built executables once, then invoke them directly: 20 x cargo
# would pay the workspace check on every iteration and blur the timing.
BINS=()
for t in "${TESTS[@]}"; do
    bin=$(cargo test -p "$PKG" --no-run --test "$t" --message-format=json 2>/dev/null \
        | python3 -I -c '
import json,sys
for line in sys.stdin:
    try:
        m = json.loads(line)
    except Exception:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("executable"):
        print(m["executable"])
' | tail -1)
    if [ -z "$bin" ] || [ ! -x "$bin" ]; then
        echo "FAIL: could not resolve the test binary for $t" >&2
        exit 1
    fi
    BINS+=("$bin")
done

fail=0
for i in $(seq 1 "$RUNS"); do
    for idx in "${!TESTS[@]}"; do
        t="${TESTS[$idx]}"
        out=$(GRIM_RESIDENCY_CHECK=1 "${BINS[$idx]}" --ignored --test-threads=1 2>&1)
        rc=$?
        if [ $rc -ne 0 ]; then
            echo "[stress] run $i/$RUNS $t: FAILED (rc=$rc)" >&2
            echo "$out" | tail -40 >&2
            fail=1
            break 2
        fi
        # A fault can also surface as a kernel-log line with rc=0 on this stack;
        # treat any residency/page-fault text as failure rather than trusting rc.
        if echo "$out" | grep -qiE "residency:|page fault|hipError|GPU hang"; then
            echo "[stress] run $i/$RUNS $t: suspicious output" >&2
            echo "$out" | grep -iE "residency:|page fault|hipError|GPU hang" | head -5 >&2
            fail=1
            break 2
        fi
    done
    printf '[stress] run %d/%d ok\n' "$i" "$RUNS"
done

if [ "$fail" -ne 0 ]; then
    echo "[stress] RESULT: FAIL — intermittent fault reproduced. Do not remove the sync." >&2
    exit 1
fi
echo "[stress] RESULT: PASS — $RUNS runs of ${TESTS[*]} with GRIM_RESIDENCY_CHECK=1, zero faults."
