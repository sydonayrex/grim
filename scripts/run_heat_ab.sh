#!/usr/bin/env bash
# Heat-routing campaign harness: record routing heat, then A/B the usage-weighted
# expert tier plan against the default placement on one model.
#
# Modes:
#   heat            Record routing heat on the 1-card and 2-card placements
#                   (GRIM_INKLING2_ROUTE_HIST=1 + bench --save-heat), convert the
#                   recorded route histogram to a HeatProfile v1 JSON when the
#                   bench-written profile has zero picks, then report skew and
#                   top-k coverage.
#   ab [pairs]      Paired alternating A/B of two arms (default 6 pairs). Each
#                   pair runs both arms back to back; the order flips every pair
#                   (A B, B A, ...) so slow drift hits both arms equally. All GPU
#                   work is serialized with flock /tmp/grim-gpu.lock.
#   analyze <dir>   Summarize an ab run directory: per-arm medians and spread,
#                   MAD noise floor, paired deltas and a GO/NO-GO verdict.
#
# 1-card placement: GRIM_MOE_SECONDARY_GPU=off. 2-card: default (GPU 1 enrolled).
#
# H2 (tier plan vs default), 2-card:
#   OUT=/tmp/h2-2card ARM_A_NAME=default ARM_A_ENVS="" \
#     ARM_B_NAME=tierplan \
#     ARM_B_ENVS="GRIM_MOE_TIER_PLAN=1 GRIM_MOE_HEAT_PROFILE=/tmp/heat_2card.hist_profile.json" \
#     scripts/run_heat_ab.sh ab 6
#
# Env overrides: MODEL, PROMPT, TOKENS, OUT, BIN, GPU_LOCK, TOP_K,
#                ARM_A_NAME, ARM_A_ENVS, ARM_B_NAME, ARM_B_ENVS
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-ab}"
PAIRS="${2:-6}"
MODEL="${MODEL:-/drive/bigfast/grim/models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim}"
PROMPT="${PROMPT:-The capital of France is}"
TOKENS="${TOKENS:-64}"
OUT="${OUT:-/tmp/lane-H-ab}"
BIN="${BIN:-/drive/bigfast/grim/target/release/grim-cli}"
GPU_LOCK="${GPU_LOCK:-/tmp/grim-gpu.lock}"
TOP_K="${TOP_K:-8}"
ARM_A_NAME="${ARM_A_NAME:-default}"
ARM_A_ENVS="${ARM_A_ENVS:-}"
ARM_B_NAME="${ARM_B_NAME:-tierplan}"
ARM_B_ENVS="${ARM_B_ENVS:-}"

mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "missing binary: $BIN" >&2; exit 1; }

provenance() {
  {
    echo "date: $(date -Is)"
    echo "host: $(hostname)"
    echo "binary: $BIN sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
    echo "commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown) ($(git -C "$ROOT" branch --show-current 2>/dev/null || echo detached))"
    echo "model: $MODEL"
    echo "prompt: $PROMPT"
    echo "tokens: $TOKENS"
    echo "rocm: $(cat /opt/rocm/.info/version 2>/dev/null || echo unknown)"
    echo "gpu:"
    amd-smi monitor 2>/dev/null | sed 's/^/  /' || echo "  amd-smi unavailable"
  } > "$OUT/provenance.txt"
  cat "$OUT/provenance.txt"
}

# Convert a routing-histogram text file (first line "layers experts", then
# layers*experts u64 counts) to a HeatProfile v1 JSON: the documented v1 schema
# is {version, provenance{source,model_id,top_k,layers,experts,total_picks},
# counts[layers][experts], order[layers][experts]} with order most-used-first.
convert_hist() { # convert_hist <hist.txt> <out.json> <top_k>
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
hist, out, top_k = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = [l for l in open(hist).read().splitlines() if l.strip()]
layers, experts = map(int, lines[0].split())
counts = [[int(x) for x in l.split()] for l in lines[1:]]
assert len(counts) == layers and all(len(r) == experts for r in counts), \
    f"histogram shape mismatch: header {layers}x{experts}"
order = [sorted(range(experts), key=lambda e: (-row[e], e)) for row in counts]
prof = {
    "version": 1,
    "provenance": {
        "source": "route_hist",
        "model_id": "inkling2-mini",
        "top_k": top_k,
        "layers": layers,
        "experts": experts,
        "total_picks": sum(sum(r) for r in counts),
    },
    "counts": counts,
    "order": order,
}
open(out, "w").write(json.dumps(prof))
print(f"wrote {out}: {layers}x{experts} top_k={top_k} "
      f"total_picks={prof['provenance']['total_picks']}")
PY
}

heat_run() { # heat_run <arm-name> <arm-envs>
  local arm="$1" arm_envs="$2"
  local -a envs=(GRIM_MTP=off GRIM_INKLING2_ROUTE_HIST=1)
  local -a extra=()
  if [ -n "$arm_envs" ]; then
    read -r -a extra <<< "$arm_envs"
    envs+=("${extra[@]}")
  fi
  echo "[heat] arm $arm [$arm_envs]"
  flock "$GPU_LOCK" env "${envs[@]}" "$BIN" bench --mode decode \
    --model "$MODEL" --tokens "$TOKENS" --prompt "$PROMPT" \
    --output "$OUT/bench-heat-$arm.json" --save-heat "$OUT/heat_$arm.json" \
    > "$OUT/heat-$arm.log" 2>&1 \
    || { echo "[heat] arm $arm FAILED, see $OUT/heat-$arm.log" >&2; return 1; }
  grep -E "heat profile v1|routing histogram" "$OUT/heat-$arm.log" || true
}

mode_heat() {
  provenance
  heat_run 1card "GRIM_MOE_SECONDARY_GPU=off"
  heat_run 2card ""
  for arm in 1card 2card; do
    echo "=== $arm: heat-report on the bench-written v1 profile ==="
    "$BIN" heat-report "$OUT/heat_$arm.json" | tail -2 || true
    # The v1 profile can read picks=0 (no route trace): the recorded histogram
    # is the real signal, so write the profile from it in the documented format.
    if [ -f "$OUT/heat_$arm.hist.txt" ]; then
      convert_hist "$OUT/heat_$arm.hist.txt" "$OUT/heat_$arm.hist_profile.json" "$TOP_K"
      echo "=== $arm: heat-report on the histogram-derived v1 profile ==="
      "$BIN" heat-report "$OUT/heat_$arm.hist_profile.json" | tail -2
      echo "=== $arm: coverage (top-k $TOP_K) ==="
      "$BIN" heat-coverage "$OUT/heat_$arm.hist.txt" --top-k "$TOP_K" | tail -"$TOP_K"
    fi
  done
}

run_arm() { # run_arm <arm-name> <arm-envs> <pair>
  local arm="$1" arm_envs="$2" pair="$3" tag="$1-$3"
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

mode_ab() {
  provenance
  {
    echo "pairs: $PAIRS"
    echo "arm A: $ARM_A_NAME [$ARM_A_ENVS]"
    echo "arm B: $ARM_B_NAME [$ARM_B_ENVS]"
  } | tee -a "$OUT/provenance.txt"
  for pair in $(seq 1 "$PAIRS"); do
    if [ $((pair % 2)) -eq 1 ]; then
      run_arm "$ARM_A_NAME" "$ARM_A_ENVS" "$pair"
      run_arm "$ARM_B_NAME" "$ARM_B_ENVS" "$pair"
    else
      run_arm "$ARM_B_NAME" "$ARM_B_ENVS" "$pair"
      run_arm "$ARM_A_NAME" "$ARM_A_ENVS" "$pair"
    fi
  done
  analyze_dir "$OUT"
}

analyze_dir() { # analyze_dir <dir>
  python3 - "$1" "$ARM_A_NAME" "$ARM_B_NAME" <<'PY'
import json, os, statistics, sys
out, name_a, name_b = sys.argv[1], sys.argv[2], sys.argv[3]
def load(a):
    rs = []
    p = 1
    while os.path.exists(os.path.join(out, f"bench-{a}-{p}.json")):
        r = json.load(open(os.path.join(out, f"bench-{a}-{p}.json")))
        rs.append(r[0] if isinstance(r, list) else r)
        p += 1
    return rs
def med(xs): return statistics.median(xs) if xs else float("nan")
def mad(xs):
    m = med(xs)
    return statistics.median([abs(x - m) for x in xs]) if xs else float("nan")
data = {a: load(a) for a in (name_a, name_b)}
print("\narm       n  tok/s median (min-max)       step p50 ms median (min-max)     ttft ms med  sha")
for a, rs in data.items():
    ts = [r["decode_tok_s"] for r in rs]
    p50 = [r["step_ms_p50"] for r in rs]
    tt = [r["ttft_ms"] for r in rs]
    shas = {r["output_sha256"][:16] for r in rs}
    print(f"{a:9s} {len(rs):2d}  {med(ts):8.3f} ({min(ts):.3f}-{max(ts):.3f})  "
          f"{med(p50):10.3f} ({min(p50):.3f}-{max(p50):.3f})  {med(tt):8.1f}  {','.join(sorted(shas))}")
ra, rb = data[name_a], data[name_b]
if ra and rb:
    pa = [r["step_ms_p50"] for r in ra]
    pb = [r["step_ms_p50"] for r in rb]
    ta = [r["decode_tok_s"] for r in ra]
    tb = [r["decode_tok_s"] for r in rb]
    d_p50 = 100.0 * (med(pb) - med(pa)) / med(pa)
    d_ts = 100.0 * (med(tb) - med(ta)) / med(ta)
    # Noise floor: keep an arm only if the delta exceeds max(1%, 3x MAD of the control).
    floor_p50 = max(1.0, 300.0 * mad(pa) / med(pa))
    floor_ts = max(1.0, 300.0 * mad(ta) / med(ta))
    print(f"\n{name_b} vs {name_a}: tok/s {d_ts:+.2f}%  step p50 {d_p50:+.2f}%")
    print(f"noise floor: p50 max(1%, 3xMAD)={floor_p50:.2f}%  tok/s={floor_ts:.2f}%")
    # The GO rule is folded into the verdict: GO needs a >=2% p50 improvement
    # that also clears the noise floor; anything between the floor and 2% is
    # IMPROVED but NO-GO, and a regression beyond the floor is REGRESSED.
    go_floor = max(2.0, floor_p50)
    if d_p50 <= -go_floor:
        verdict = "GO"
    elif d_p50 <= -floor_p50:
        verdict = "IMPROVED but NO-GO (<2%)"
    elif d_p50 >= floor_p50:
        verdict = "REGRESSED"
    else:
        verdict = "FLAT / NO-GO"
    print(f"p50 verdict: {verdict}  (GO rule: p50 improvement >= max(2%, noise floor) = {go_floor:.2f}%)")
    print("paired per-pair tok/s ratios: " + ", ".join(f"{b/a:.4f}" for a, b in zip(ta, tb)))
    print("paired per-pair p50 ratios:   " + ", ".join(f"{b/a:.4f}" for a, b in zip(pa, pb)))
PY
}

case "$MODE" in
  heat) mode_heat ;;
  ab) mode_ab ;;
  analyze) analyze_dir "$OUT" ;;
  *) echo "usage: $0 {heat|ab|analyze} [pairs]" >&2; exit 2 ;;
esac
