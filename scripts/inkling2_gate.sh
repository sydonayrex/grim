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
# Enforces decode-graph: active and pinned response-hash parity (a single gold
# hash shared by both arms is required to ADOPT), writes
# scratch/gate_<arm>.{log,response,jsonl} and scratch/gate_ledger.txt, and prints
# tok/s, ms/step, divergences, noise_floor.
set -euo pipefail

caller_cwd="$PWD"
# Resolve caller-supplied relative GRIM_CLI against caller cwd before cd.
if [[ -n "${GRIM_CLI:-}" && "$GRIM_CLI" != /* ]]; then
  if [[ "$GRIM_CLI" == */* || -f "$GRIM_CLI" ]]; then
    GRIM_CLI="$caller_cwd/$GRIM_CLI"
  fi
fi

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

# Extract the [Response]..[grim] Done block; fail if markers or body are absent.
extract_response() {
  awk '
    /\[Response\]/ { p=1; started=1; next }
    /\[grim\] Done/ { if (p) ended=1; p=0; next }
    p { print; n++ }
    END { if (!started || !ended || n == 0) exit 1 }
  ' "$1"
}

verdict() {
  local base="$1" cand="$2" min_pairs="${3:-6}"
  python3 - "$base" "$cand" "$min_pairs" <<'PY'
import json, re, statistics, sys, time

base, cand, min_pairs = sys.argv[1], sys.argv[2], int(sys.argv[3])
need = 2 * min_pairs  # A/B/B/A = 2 runs per arm per pair
MAX_ROW_AGE_S = 3600
MAX_GAP_S = 600
HEX64 = re.compile(r"^[0-9a-f]{64}$")

def load(arm):
    path = f"scratch/gate_{arm}.jsonl"
    try:
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()]
    except FileNotFoundError:
        sys.exit(f"missing {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"corrupt {path}: {e}")

def fail(reason, **extra):
    parts = ["arm=" + cand, "verdict=REJECT", "reason=" + reason]
    parts += [f"{k}={v}" for k, v in extra.items()]
    print(" ".join(parts))
    sys.exit(1)

b_rows, c_rows = load(base), load(cand)
if len(b_rows) < need or len(c_rows) < need:
    fail("insufficient_runs", need=f">={need}/arm", n=f"{len(b_rows)}/{len(c_rows)}")

now = time.time()

def validate(rows, arm):
    for r in rows:
        if r.get("arm") != arm:
            fail("arm_mismatch")
        for k in ("tok_s", "ms_per_step", "tok_per_step", "ms_per_token"):
            if not isinstance(r.get(k), (int, float)) or r[k] <= 0:
                fail("invalid_metric", field=k)
        for k in ("ts", "tuple_sig", "env_sig", "cli", "response_sha256", "expected_sha256"):
            if not r.get(k):
                fail("unpinned_or_stale_row", missing=k)
        if not isinstance(r["ts"], (int, float)):
            fail("invalid_timestamp")
        age = now - r["ts"]
        if age > MAX_ROW_AGE_S or age < -60:
            fail("stale_row", age_s=f"{age:.0f}")
        if not HEX64.match(str(r["response_sha256"])) or not HEX64.match(str(r["expected_sha256"])):
            fail("unpinned_reference")
        if r.get("decode_graph_active") is not True:
            fail("decode_graph_inactive")
        expected_div = int(r["response_sha256"] != r["expected_sha256"])
        if int(r.get("divergences", 0)) != expected_div:
            fail("divergence_field_mismatch")

validate(b_rows, base)
validate(c_rows, cand)

# Equal pinned tuples across both arms; identical env config within each arm.
b_tuple = {r["tuple_sig"] for r in b_rows}
c_tuple = {r["tuple_sig"] for r in c_rows}
if len(b_tuple) != 1 or len(c_tuple) != 1 or b_tuple != c_tuple:
    fail("tuple_mismatch")
if len({r["env_sig"] for r in b_rows}) != 1 or len({r["env_sig"] for r in c_rows}) != 1:
    fail("env_mismatch")
if len({r["cli"] for r in b_rows + c_rows}) != 1:
    fail("cli_mismatch")

# Latest 4*min_pairs rows must form >= min_pairs complete A/B/B/A sequences.
timeline = sorted(
    (r["ts"], i, arm, r)
    for arm, rows in ((base, b_rows), (cand, c_rows))
    for i, r in enumerate(rows)
)
window = timeline[-4 * min_pairs:]
seq = [t[2] for t in window]
unit = [base, cand, cand, base]
if not any(seq == (unit[rot:] + unit[:rot]) * min_pairs for rot in range(4)):
    fail("abba_pairing_invalid", seq="".join("A" if a == base else "B" for a in seq))
for i in range(1, len(window)):
    if window[i][0] - window[i - 1][0] > MAX_GAP_S:
        fail("session_gap")

paired_b = [t[3] for t in window if t[2] == base]
paired_c = [t[3] for t in window if t[2] == cand]
gold = {r["expected_sha256"] for r in paired_b + paired_c}
if len(gold) != 1:
    fail("cross_arm_gold_mismatch", gold_hashes=len(gold))
divergences = sum(int(r["response_sha256"] != r["expected_sha256"]) for r in paired_b + paired_c)

def median_mad(vals):
    med = statistics.median(vals)
    return med, statistics.median([abs(v - med) for v in vals])

b_tok, b_mad = median_mad([float(r["tok_s"]) for r in paired_b])
c_tok, c_mad = median_mad([float(r["tok_s"]) for r in paired_c])
b_step, _ = median_mad([float(r["ms_per_step"]) for r in paired_b])
c_step, _ = median_mad([float(r["ms_per_step"]) for r in paired_c])
noise = max(0.01, 3.0 * b_mad / b_tok, 3.0 * c_mad / c_tok)
delta = (c_tok - b_tok) / b_tok

# Never gate on ms/step: speculative M>1 raises ms/step even when tok/s improves.
if divergences != 0:
    verdict = "REJECT"
elif delta > noise:
    verdict = "ADOPT"
else:
    verdict = "INCONCLUSIVE"

print(f"arm={cand} tok/s={c_tok:.2f} ms/step={c_step:.2f} "
      f"divergences={divergences} noise_floor={noise * 100:.2f}% "
      f"delta={delta * 100:+.2f}% baseline_tok/s={b_tok:.2f} "
      f"baseline_ms/step={b_step:.2f} n={len(paired_b)}/{len(paired_c)} "
      f"pairs={min_pairs} verdict={verdict}")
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
  if [[ "$expect_log" != /* ]]; then
    expect_log="$caller_cwd/$expect_log"
  fi
  [[ -f "$expect_log" ]] || {
    echo "gate failure: reference log not found: $expect_log" >&2
    exit 1
  }
  if ! expect_hash="$(extract_response "$expect_log" | sha256sum | cut -d' ' -f1)"; then
    echo "gate failure: no [Response]..[grim] Done block in $expect_log" >&2
    exit 1
  fi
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
if ! extract_response "$out" > "$resp"; then
  echo "gate failure: no [Response]..[grim] Done block in $out" >&2
  exit 1
fi
got_hash="$(sha256sum "$resp" | cut -d' ' -f1)"
echo "$arm $got_hash" >> scratch/gate_ledger.txt

python3 - "$jsonl" "$arm" "$decode_line" "$got_hash" "$expect_hash" \
  "$MODEL" "$PROMPT" "$COMMON" "$GRIM_CLI" "${envs[@]}" "$draft_model" <<'PY'
import hashlib, json, re, statistics, sys, time

(path, arm, line, got_hash, expect_hash, model, prompt, common, cli, *rest) = sys.argv[1:]
draft_model = rest[-1]
env_pairs = rest[:-1]
m = re.search(
    r"\[grim\] Decode: ([0-9.]+) ms/token avg \((\d+) tokens, (\d+) steps, "
    r"([0-9.]+) tok/step, ([0-9.]+) ms/step, ([0-9.]+) tokens/sec", line)
if not m:
    sys.exit(f"cannot parse decode line: {line}")
ms_per_token, n_tokens, n_steps, tok_per_step, ms_per_step, tok_s = (
    float(m.group(1)), int(m.group(2)), int(m.group(3)),
    float(m.group(4)), float(m.group(5)), float(m.group(6)))

def sig(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

tuple_sig = sig({"model": model, "prompt": prompt, "common": common})
env = dict(p.split("=", 1) for p in env_pairs if "=" in p)
env_sig = sig({"env": env, "draft_model": draft_model})
now = time.time()
hex64 = re.compile(r"^[0-9a-f]{64}$")

row = {
    "arm": arm, "ts": now, "tuple_sig": tuple_sig, "env_sig": env_sig, "cli": cli,
    "tok_s": tok_s, "ms_per_step": ms_per_step,
    "tok_per_step": tok_per_step, "ms_per_token": ms_per_token,
    "tokens": n_tokens, "steps": n_steps,
    "response_sha256": got_hash, "expected_sha256": expect_hash or None,
    "decode_graph_active": True, "env": env,
    "divergences": int(bool(expect_hash) and got_hash != expect_hash),
}
try:
    with open(path) as f:
        old = [json.loads(l) for l in f if l.strip()]
except (FileNotFoundError, json.JSONDecodeError):
    old = []

def valid_old(r):
    if not isinstance(r, dict) or r.get("arm") != arm:
        return False
    if r.get("tuple_sig") != tuple_sig or r.get("env_sig") != env_sig or r.get("cli") != cli:
        return False
    if r.get("decode_graph_active") is not True or not isinstance(r.get("ts"), (int, float)):
        return False
    age = now - r["ts"]
    if age < -60 or age > 600:
        return False
    if not isinstance(r.get("response_sha256"), str) or not hex64.match(r["response_sha256"]):
        return False
    exp = r.get("expected_sha256")
    if exp is not None and not hex64.match(str(exp)):
        return False
    return int(r.get("divergences", 0)) == int(bool(exp) and r["response_sha256"] != exp)

rows = [r for r in old if valid_old(r)]
dropped = len(old) - len(rows)
rows.append(row)
with open(path, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
if dropped:
    print(f"gate: dropped {dropped} stale/contaminated rows from {path}", file=sys.stderr)

vals = [r["tok_s"] for r in rows]
med = statistics.median(vals)
mad = statistics.median([abs(v - med) for v in vals])
noise = max(0.01, 3.0 * mad / med if med > 0 else 0.0)
divergences = sum(int(r["divergences"]) for r in rows)
print(f"arm={arm} tok/s={tok_s:.1f} ms/step={ms_per_step:.2f} "
      f"tok/step={tok_per_step:.2f} divergences={divergences} "
      f"noise_floor={noise * 100:.2f}% n={len(rows)} sha256={got_hash}")
sys.exit(1 if divergences else 0)
PY
