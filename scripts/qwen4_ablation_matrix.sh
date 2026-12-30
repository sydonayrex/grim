#!/usr/bin/env bash
# Paired A/B/B/A ablation harness for Qwen 4 MoE (`Qwen38FlashNext` + `Qwen4MtpProvider`).
# Uses strict single-GPU-owner locking (`flock /tmp/grim-gpu.lock`) and writes all logs/ledgers
# under `scratch/qwen4_ablation/`.

set -euo pipefail

MODEL="${MODEL:-models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
BIN="${BIN:-target/release/grim-cli}"
PROMPT="${PROMPT:-def binary_search(arr, target):}"
TOKENS="${TOKENS:-64}"
PAIRS="${PAIRS:-6}"
OUT_DIR="${OUT_DIR:-scratch/qwen4_ablation}"
ARM_A_NAME="${ARM_A_NAME:-A0-plain}"
ARM_B_NAME="${ARM_B_NAME:-A0-mtp}"
ARM_A_ENV="${ARM_A_ENV:-GRIM_MTP=off}"
ARM_B_ENV="${ARM_B_ENV:-GRIM_FLASH_MTP=1 GRIM_MTP=on GRIM_MTP_DEPTH=2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --tokens) TOKENS="$2"; shift 2 ;;
    --pairs) PAIRS="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --arm-a-name) ARM_A_NAME="$2"; shift 2 ;;
    --arm-b-name) ARM_B_NAME="$2"; shift 2 ;;
    --arm-a-env) ARM_A_ENV="$2"; shift 2 ;;
    --arm-b-env) ARM_B_ENV="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--model PATH] [--tokens N] [--pairs N] [--out DIR] [--arm-a-name N --arm-a-env 'K=V'] [--arm-b-name N --arm-b-env 'K=V']"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LEDGER="$OUT_DIR/${STAMP}_${ARM_A_NAME}_vs_${ARM_B_NAME}_ledger.tsv"

printf "pair\torder\tarm\ttok_s\tms_tok\tms_step\ttok_step\tgb_s\tttft_ms\tsha256\tlog\n" > "$LEDGER"

echo "[ablation] model=$MODEL tokens=$TOKENS pairs=$PAIRS out=$OUT_DIR"
echo "[ablation] armA=$ARM_A_NAME ($ARM_A_ENV)"
echo "[ablation] armB=$ARM_B_NAME ($ARM_B_ENV)"
if command -v amd-smi >/dev/null 2>&1; then
  echo "[ablation] pre-check (amd-smi list):"
  amd-smi list 2>/dev/null | head -n 20 || true
fi

run_one() {
  local pair="$1"
  local order="$2"
  local name="$3"
  local env_str="$4"
  local log="$OUT_DIR/${STAMP}_p${pair}_${order}_${name}.log"
  local txt="$OUT_DIR/${STAMP}_p${pair}_${order}_${name}.out"

  # shellcheck disable=SC2086
  flock /tmp/grim-gpu.lock env $env_str \
    "$BIN" run "$MODEL" "$PROMPT" \
    --raw --max-tokens "$TOKENS" --temperature 0 --repeat-penalty 1.0 --seed 42 \
    > "$txt" 2> "$log"

  local parsed
  parsed="$(python3 - "$txt" "$log" <<'PY'
import hashlib, re, sys

txt_path, log_path = sys.argv[1], sys.argv[2]
with open(txt_path, "rb") as f:
    raw = f.read().decode("utf-8", errors="replace")
m_resp = re.search(r"\[Response\]\n(.*?)\n\[grim\] Done\.", raw, re.S)
resp = m_resp.group(1) if m_resp else raw
sha = hashlib.sha256(resp.encode("utf-8")).hexdigest()

with open(log_path, "r", errors="replace") as f:
    log = f.read()

def pick(pat, default="NA"):
    ms = re.findall(pat, log)
    return ms[-1] if ms else default

tok_s = pick(r"([0-9]+(?:\.[0-9]+)?)\s+tokens/sec")
ms_tok = pick(r"Decode:\s+([0-9]+(?:\.[0-9]+)?)\s+ms/token")
ms_step = pick(r"([0-9]+(?:\.[0-9]+)?)\s+ms/step")
tok_step = pick(r"([0-9]+(?:\.[0-9]+)?)\s+tok/step")
gb_s = pick(r"([0-9]+(?:\.[0-9]+)?)\s+GB/s")
ttft_ms = pick(r"TTFT\):\s+([0-9]+(?:\.[0-9]+)?)\s+ms")
print(f"{tok_s}\t{ms_tok}\t{ms_step}\t{tok_step}\t{gb_s}\t{ttft_ms}\t{sha}")
PY
)"
  local tok_s ms_tok ms_step tok_step gb_s ttft_ms sha
  IFS=$'\t' read -r tok_s ms_tok ms_step tok_step gb_s ttft_ms sha <<< "$parsed"

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$pair" "$order" "$name" "$tok_s" "$ms_tok" "$ms_step" "$tok_step" "$gb_s" "$ttft_ms" "$sha" "$log" >> "$LEDGER"
  printf "  p%s %s %-14s tok/s=%-6s ms/tok=%-6s ms/step=%-6s tok/step=%-5s gb/s=%-6s ttft=%-6s sha=%s\n" \
    "$pair" "$order" "$name" "$tok_s" "$ms_tok" "$ms_step" "$tok_step" "$gb_s" "$ttft_ms" "${sha:0:12}"
}

for p in $(seq 1 "$PAIRS"); do
  run_one "$p" "1" "$ARM_A_NAME" "$ARM_A_ENV"
  run_one "$p" "2" "$ARM_B_NAME" "$ARM_B_ENV"
  run_one "$p" "3" "$ARM_B_NAME" "$ARM_B_ENV"
  run_one "$p" "4" "$ARM_A_NAME" "$ARM_A_ENV"
done

python3 - "$LEDGER" "$ARM_A_NAME" "$ARM_B_NAME" <<'PY'
import sys, statistics

ledger, a_name, b_name = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
with open(ledger) as f:
    header = f.readline()
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 11:
            rows.append(parts)

def vals(name, idx):
    out = []
    for r in rows:
        if r[2] == name:
            try:
                out.append(float(r[idx]))
            except ValueError:
                pass
    return out

def hashes(name):
    return sorted({r[9] for r in rows if r[2] == name})

a_ts, b_ts = vals(a_name, 3), vals(b_name, 3)
a_mt, b_mt = vals(a_name, 4), vals(b_name, 4)
a_ms, b_ms = vals(a_name, 5), vals(b_name, 5)
a_tk, b_tk = vals(a_name, 6), vals(b_name, 6)
a_h, b_h = hashes(a_name), hashes(b_name)

print("\n[summary]")
for nm, ts, mt, ms, tk, hs in [
    (a_name, a_ts, a_mt, a_ms, a_tk, a_h),
    (b_name, b_ts, b_mt, b_ms, b_tk, b_h),
]:
    ts_m = f"{statistics.median(ts):.2f}" if ts else "NA"
    mt_m = f"{statistics.median(mt):.2f}" if mt else "NA"
    ms_m = f"{statistics.median(ms):.2f}" if ms else "NA"
    tk_m = f"{statistics.median(tk):.2f}" if tk else "NA"
    print(f"  {nm}: n={len(ts)} tok/s={ts_m} ms/tok={mt_m} ms/step={ms_m} tok/step={tk_m} unique_hashes={len(hs)}")

if a_mt and b_mt:
    a_med = statistics.median(a_mt)
    b_med = statistics.median(b_mt)
    mad = statistics.median([abs(x - a_med) for x in a_mt])
    floor_pct = max(1.0, (3.0 * mad / a_med * 100.0) if a_med > 0 else 1.0)
    delta_pct = (b_med - a_med) / a_med * 100.0 if a_med > 0 else 0.0
    sig = "SIGNAL" if abs(delta_pct) > floor_pct else "NOISE"
    print(f"  ms/tok delta={delta_pct:+.2f}%  MAD={mad:.3f} ms  noise_floor={floor_pct:.2f}%  [{sig}]")
if a_h and b_h:
    print(f"  parity: {'PASS (exact [Response] SHA-256 match)' if a_h == b_h else f'FAIL (SHA-256 mismatch: {a_h} vs {b_h})'}")
PY
