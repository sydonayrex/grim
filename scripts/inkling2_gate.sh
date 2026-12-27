#!/usr/bin/env bash
# Inkling-2-Mini TTP outcome gate.
#
# Measurement (one run on the pinned baseline tuple, serialized on the GPU lock):
#   scripts/inkling2_gate.sh <arm> [KEY=VAL ...] \
#       [--expect-hash <sha256> | --expect-response-log <log>]
#
# Adoption verdict over paired A/B/B/A repeats (6 pairs = 12 runs per arm):
#   scripts/inkling2_gate.sh --verdict <baseline_arm> <candidate_arm> [--min-pairs 6]
#
# DRAFT_MODEL=... in the env args appends `--draft-model <path>` to grim-cli run;
# without it the arm is eager (no --draft-model). GRIM_DFLASH2_PATH is ignored by
# run.rs (bench.rs only), so do not pass it here.
#
# Enforces decode-graph: active and optional response-hash parity, writes
# scratch/gate_<arm>.{log,response,jsonl} and scratch/gate_ledger.txt, and prints
# tok/s, ms/step, divergences, noise_floor.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p scratch

PROMPT="Write a concise explanation of Rust's ownership model and how borrowing prevents data races."
MODEL=models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim
COMMON="--device rocm:0 --temperature 0 --seed 42 --max-tokens 64"
GRIM_CLI=${GRIM_CLI:-./target/release/grim-cli}

usage() {
  echo "usage: $0 <arm> [KEY=VAL ...] [--expect-hash SHA | --expect-response-log LOG]" >&2
  echo "       $0 --verdict <baseline_arm> <candidate_arm> [--min-pairs 6]" >&2
  exit 2
}

verdict() {
  local base="$1" cand="$2" min_pairs="${3:-6}"
  python3 - "$base" "$cand" "$min_pairs" <<'PY'
import json, statistics, sys

base, cand, min_pairs = sys.argv[1], sys.argv[2], int(sys.argv[3])
need = 2 * min_pairs  # A/B/B/A = 2 runs per arm per pair

def load(arm):
    path = f"scratch/gate_{arm}.jsonl"
    try:
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()]
    except FileNotFoundError:
        sys.exit(f"missing {path}")

def median_mad(vals):
    med = statistics.median(vals)
    return med, statistics.median([abs(v - med) for v in vals])

b_rows, c_rows = load(base), load(cand)
if len(b_rows) < need or len(c_rows) < need:
    sys.exit(f"need >= {need} runs per arm ({min_pairs} A/B/B/A pairs): "
             f"{base}={len(b_rows)} {cand}={len(c_rows)}")

def stats(rows, key):
    return median_mad([float(r[key]) for r in rows])

b_tok, b_mad = stats(b_rows, "tok_s")
c_tok, c_mad = stats(c_rows, "tok_s")
b_step, _ = stats(b_rows, "ms_per_step")
c_step, _ = stats(c_rows, "ms_per_step")
noise = max(0.01, 3.0 * b_mad / b_tok if b_tok > 0 else 0.0,
            3.0 * c_mad / c_tok if c_tok > 0 else 0.0)
delta = (c_tok - b_tok) / b_tok if b_tok > 0 else 0.0
divergences = sum(int(r.get("divergences", 0)) for r in b_rows + c_rows)
if divergences != 0:
    verdict = "REJECT"
elif delta > noise and c_step < b_step:
    verdict = "ADOPT"
else:
    verdict = "INCONCLUSIVE"

print(f"arm={cand} tok/s={c_tok:.2f} ms/step={c_step:.2f} "
      f"divergences={divergences} noise_floor={noise * 100:.2f}% "
      f"delta={delta * 100:+.2f}% baseline_tok/s={b_tok:.2f} "
      f"baseline_ms/step={b_step:.2f} n={len(b_rows)}/{len(c_rows)} verdict={verdict}")
sys.exit(0 if verdict == "ADOPT" else 1)
PY
}

if [[ "${1:-}" == "--verdict" ]]; then
  shift
  [[ $# -ge 2 ]] || usage
  base="$1"; cand="$2"; shift 2
  min_pairs=6
  if [[ "${1:-}" == "--min-pairs" ]]; then
    min_pairs="${2:?}" ; shift 2
  fi
  [[ $# -eq 0 ]] || usage
  verdict "$base" "$cand" "$min_pairs"
  exit 0
fi

[[ $# -ge 1 ]] || usage
arm="$1"; shift
[[ "$arm" =~ ^[A-Za-z0-9._-]+$ ]] || usage

envs=()
draft_model=""
expect_hash=""
expect_log=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --expect-hash)
      expect_hash="${2:?}"; shift 2 ;;
    --expect-response-log)
      expect_log="${2:?}"; shift 2 ;;
    *=*)
      if [[ "$1" == DRAFT_MODEL=* ]]; then
        draft_model="${1#DRAFT_MODEL=}"
      else
        envs+=("$1")
      fi
      shift ;;
    *)
      usage ;;
  esac
done
if [[ -z "$draft_model" && -n "${DRAFT_MODEL:-}" ]]; then
  draft_model="$DRAFT_MODEL"
fi
if [[ -n "$expect_log" ]]; then
  [[ -z "$expect_hash" ]] || usage
  expect_hash="$(awk '/\[Response\]/{p=1;next} /\[grim\] Done/{p=0} p{print}' "$expect_log" \
    | sha256sum | cut -d' ' -f1)"
fi

draft_args=()
if [[ -n "$draft_model" ]]; then
  draft_args=(--draft-model "$draft_model")
fi

out="scratch/gate_${arm}.log"
resp="scratch/gate_${arm}.response"
jsonl="scratch/gate_${arm}.jsonl"

flock /tmp/grim-gpu.lock env ${envs[@]+"${envs[@]}"} timeout 300 \
  "$GRIM_CLI" run "$MODEL" "$PROMPT" $COMMON ${draft_args[@]+"${draft_args[@]}"} > "$out" 2>&1

rg -q 'decode-graph: active' "$out" || {
  echo "gate failure: decode-graph: active missing in $out" >&2
  exit 1
}
decode_line="$(rg '\[grim\] Decode:' "$out" | tail -1 || true)"
[[ -n "$decode_line" ]] || {
  echo "gate failure: [grim] Decode: missing in $out" >&2
  exit 1
}

awk '/\[Response\]/{p=1;next} /\[grim\] Done/{p=0} p{print}' "$out" > "$resp"
got_hash="$(sha256sum "$resp" | cut -d' ' -f1)"
echo "$arm $got_hash" >> scratch/gate_ledger.txt

python3 - "$jsonl" "$arm" "$decode_line" "$got_hash" "$expect_hash" "${envs[@]}" <<'PY'
import json, re, statistics, sys

path, arm, line, got_hash, expect_hash, *env_pairs = sys.argv[1:]
m = re.search(
    r"\[grim\] Decode: ([0-9.]+) ms/token avg \((\d+) tokens, (\d+) steps, "
    r"([0-9.]+) tok/step, ([0-9.]+) ms/step, ([0-9.]+) tokens/sec", line)
if not m:
    sys.exit(f"cannot parse decode line: {line}")
ms_per_token, n_tokens, n_steps, tok_per_step, ms_per_step, tok_s = (
    float(m.group(1)), int(m.group(2)), int(m.group(3)),
    float(m.group(4)), float(m.group(5)), float(m.group(6)))
env = dict(p.split("=", 1) for p in env_pairs if "=" in p)
row = {
    "arm": arm, "tok_s": tok_s, "ms_per_step": ms_per_step,
    "tok_per_step": tok_per_step, "ms_per_token": ms_per_token,
    "tokens": n_tokens, "steps": n_steps,
    "response_sha256": got_hash, "expected_sha256": expect_hash or None,
    "decode_graph_active": True, "env": env,
}
try:
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
except FileNotFoundError:
    rows = []

ref = expect_hash or (rows[0]["response_sha256"] if rows else got_hash)
row["divergences"] = int(got_hash != ref)
rows.append(row)
with open(path, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

vals = [r["tok_s"] for r in rows]
med = statistics.median(vals)
mad = statistics.median([abs(v - med) for v in vals])
noise = max(0.01, 3.0 * mad / med if med > 0 else 0.0)
divergences = sum(
    int(r["response_sha256"] != (r.get("expected_sha256") or ref)) for r in rows)
print(f"arm={arm} tok/s={tok_s:.1f} ms/step={ms_per_step:.2f} "
      f"tok/step={tok_per_step:.2f} divergences={divergences} "
      f"noise_floor={noise * 100:.2f}% n={len(rows)} sha256={got_hash}")
sys.exit(1 if row["divergences"] else 0)
PY
