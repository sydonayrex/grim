#!/usr/bin/env bash
# disk-resume-e2e.sh - L2 restart-resume gate for the disk prefix tier.
#
# A server is served MiniCPM5-1B (non-hybrid) with GRIM_PREFIX_DIR and
# GRIM_RESUME_V2=1, gets one turn, is SIGTERMed once prefix blocks are on disk,
# and is restarted with the IDENTICAL environment. The second turn (full
# history) must restore blocks from disk and must produce exactly the tokens a
# COLD process (empty prefix dir, separate process) produces for the same
# prompt. A mutation arm (GRIM_RESUME_V2=0 over the populated dir) must show
# zero disk hits.
#
# This script never skips: a missing binary, model, GPU or lock is a FAIL.
# Every violation prints "GATE FAIL: ..." and exits non-zero.
#
# Usage: scripts/disk-resume-e2e.sh
# Env knobs (all optional):
#   GRIM_CLI=/path/ grim-cli     RESUME_MODEL=/path/model.gguf
#   E2E_KEEP=1                   keep the scratch dir even on success
#   GPU_LOCK=/tmp/grim-gpu0.lock  GPU_LOCK_TIMEOUT=1800
#   HEALTH_TIMEOUT=240           BLOCK_TIMEOUT=120   SHUTDOWN_TIMEOUT=30
#   MAX_TOKENS=48                REQUEST_TIMEOUT=180
set -euo pipefail

fail() { printf 'GATE FAIL: %s\n' "$*" >&2; exit 1; }
say()  { printf '[e2e] %s\n' "$*"; }

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BIN=${GRIM_CLI:-$ROOT_DIR/target/release/grim-cli}
MODEL=${RESUME_MODEL:-/home/nelson/.grim/models/MiniCPM5-1B-Q4_K_M.gguf}
GPU_LOCK=${GPU_LOCK:-/tmp/grim-gpu0.lock}
GPU_LOCK_TIMEOUT=${GPU_LOCK_TIMEOUT:-1800}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-240}
BLOCK_TIMEOUT=${BLOCK_TIMEOUT:-120}
SHUTDOWN_TIMEOUT=${SHUTDOWN_TIMEOUT:-30}
REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-180}
MAX_TOKENS=${MAX_TOKENS:-48}
BLOCK_SIZE=16 # grim_memory::BLOCK_SIZE

[ -x "$BIN" ] || fail "grim-cli not executable at $BIN (build: cargo build --release -p grim-cli)"
[ -f "$MODEL" ] || fail "model not found at $MODEL"
command -v python3 >/dev/null || fail "python3 is required for JSON handling"
command -v curl >/dev/null || fail "curl is required"
command -v flock >/dev/null || fail "flock is required (util-linux)"

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/grim-disk-resume-e2e.XXXXXX")
# Serve from an empty directory: nothing in the caller's cwd may influence the
# run (no grim.toml, no plugins dir); every path used below is absolute.
cd "$SCRATCH"
PID=""
SERVER_PORT=""
SUCCESS=0
cleanup() {
  local rc=$?
  cd / 2>/dev/null || true
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    kill -9 "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
  fi
  # Keep the evidence on failure (or on request); drop it only on a clean pass.
  if [ "$SUCCESS" = 1 ] && [ "${E2E_KEEP:-0}" != 1 ]; then
    rm -rf "$SCRATCH"
  else
    printf '[e2e] scratch kept for inspection: %s\n' "$SCRATCH" >&2
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# GPU serialization: card0 is shared with the other lanes.
# ---------------------------------------------------------------------------
exec 9>"$GPU_LOCK" || fail "cannot open GPU lock $GPU_LOCK"
flock -w "$GPU_LOCK_TIMEOUT" 9 || fail "timed out after ${GPU_LOCK_TIMEOUT}s waiting for $GPU_LOCK"
export HIP_VISIBLE_DEVICES=0
say "GPU lock held ($GPU_LOCK); HIP_VISIBLE_DEVICES=0"

CARD_INFO=$(rocm-smi --showproductname --showuniqueid 2>/dev/null | grep '^GPU\[0\]' | sed 's/^[[:space:]]*//' | paste -sd ';' - || true)
[ -n "$CARD_INFO" ] || CARD_INFO="rocm-smi unavailable"
MODEL_SIZE=$(stat -c %s "$MODEL")
MODEL_SHA=$(sha256sum "$MODEL" | cut -d' ' -f1)
BIN_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
GIT_COMMIT=$(git -C "$ROOT_DIR" rev-parse HEAD 2>/dev/null || echo "unknown")
DIRTY_PATHS=$(git -C "$ROOT_DIR" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
say "card0: $CARD_INFO"
say "model: $MODEL ($MODEL_SIZE bytes, sha256 $MODEL_SHA)"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
free_port() {
  python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}

start_server() { # tag prefix_dir resume_v2
  local tag=$1 dir=$2 resume=$3
  SERVER_PORT=$(free_port)
  local log="$SCRATCH/$tag.log"
  say "start $tag: resume_v2=$resume port=$SERVER_PORT prefix=$dir"
  # The ONLY per-process environment differences are the ones named here.
  # Everything else is inherited identically by every arm.
  GRIM_PREFIX_DIR="$dir" GRIM_RESUME_V2="$resume" \
    "$BIN" serve -m "$MODEL" --backend rocm --host 127.0.0.1 --port "$SERVER_PORT" \
    --config "" --plugins "" >"$log" 2>&1 &
  PID=$!
  local i
  for i in $(seq 1 "$HEALTH_TIMEOUT"); do
    if ! kill -0 "$PID" 2>/dev/null; then
      tail -n 60 "$log" >&2 || true
      fail "$tag server exited during startup (log: $log)"
    fi
    if curl -sf --max-time 2 "http://127.0.0.1:$SERVER_PORT/health" >/dev/null 2>&1; then
      say "$tag healthy after ${i}s"
      return 0
    fi
    sleep 1
  done
  fail "$tag server was not healthy within ${HEALTH_TIMEOUT}s (log: $log)"
}

stop_server() { # tag
  local tag=$1
  [ -n "$PID" ] || return 0
  say "SIGTERM $tag (pid $PID)"
  kill -TERM "$PID" 2>/dev/null || true
  local i
  for i in $(seq 1 $((SHUTDOWN_TIMEOUT * 2))); do
    if ! kill -0 "$PID" 2>/dev/null; then
      wait "$PID" 2>/dev/null || true
      PID=""
      say "$tag exited"
      return 0
    fi
    sleep 0.5
  done
  fail "$tag did not exit within ${SHUTDOWN_TIMEOUT}s of SIGTERM"
}

metric_value() { # name
  local name=$1 text v
  text=$(curl -sS --max-time 10 "http://127.0.0.1:$SERVER_PORT/metrics") \
    || fail "could not fetch /metrics"
  v=$(printf '%s\n' "$text" | awk -v n="$name" '$1 == n { print $2; exit }')
  [ -n "$v" ] || fail "metric $name missing from /metrics"
  printf '%s\n' "$v"
}

block_count() { # dir
  find "$1" -maxdepth 1 -type f -name '*.grimblk' | wc -l | tr -d ' '
}

wait_for_blocks() { # dir min tag
  local dir=$1 min=$2 tag=$3
  local deadline=$((SECONDS + BLOCK_TIMEOUT)) n last=-1 stable=0
  while [ "$SECONDS" -lt "$deadline" ]; do
    n=$(block_count "$dir")
    if [ "$n" -ge "$min" ]; then
      if [ "$n" -eq "$last" ]; then stable=$((stable + 1)); else stable=0; fi
      last=$n
      # Two quiet polls in a row: the background writer has caught up.
      if [ "$stable" -ge 2 ]; then
        say "$tag: $n *.grimblk on disk (stable)"
        return 0
      fi
    fi
    sleep 0.5
  done
  fail "$tag: fewer than $min *.grimblk after ${BLOCK_TIMEOUT}s (last seen: $last)"
}

write_body() { # out_file history_file max_tokens
  python3 - "$1" "$2" "$3" "$MODEL" <<'PY'
import json, sys
out, hist, max_tokens, model = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
body = {
    "model": model,
    "messages": json.load(open(hist)),
    "max_tokens": max_tokens,
    "temperature": 0,   # greedy: the token-identity reference needs determinism
    "thinking": False, # plain content, no reasoning split
}
json.dump(body, open(out, "w"))
PY
}

post_chat() { # body_file out_file tag
  local body=$1 out=$2 tag=$3
  say "POST $tag"
  curl -sS --max-time "$REQUEST_TIMEOUT" \
    "http://127.0.0.1:$SERVER_PORT/v1/chat/completions" \
    -H 'content-type: application/json' --data-binary @"$body" -o "$out" \
    || fail "$tag: chat request failed (curl)"
  python3 - "$out" "$tag" <<'PY'
import json, sys
path, tag = sys.argv[1], sys.argv[2]
try:
    r = json.load(open(path))
except Exception as e:
    print(f"GATE FAIL: {tag}: response is not JSON: {e}", file=sys.stderr)
    sys.exit(1)
if "error" in r:
    print(f"GATE FAIL: {tag}: server error: {json.dumps(r['error'])}", file=sys.stderr)
    sys.exit(1)
if not r.get("choices"):
    print(f"GATE FAIL: {tag}: response has no choices: {json.dumps(r)[:500]}", file=sys.stderr)
    sys.exit(1)
PY
}

init_history() { # out_file system_prompt user_text
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
out, system, user = sys.argv[1:4]
json.dump([{"role": "system", "content": system},
           {"role": "user", "content": user}], open(out, "w"))
PY
}

extend_history() { # in_file out_file response_file next_user_text
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import json, sys
hist_in, hist_out, resp, next_user = sys.argv[1:5]
h = json.load(open(hist_in))
r = json.load(open(resp))
m = r["choices"][0]["message"]
# What a plain client replays: the assistant's clean content (reasoning is
# not fed back), then the next user turn.
h.append({"role": "assistant", "content": m.get("content") or ""})
h.append({"role": "user", "content": next_user})
json.dump(h, open(hist_out, "w"))
PY
}

response_field() { # response_file field(content|completion_tokens|prompt_tokens)
  python3 - "$1" "$2" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
f = sys.argv[2]
m = r["choices"][0]["message"]
if f == "content":
    print(m.get("content") or "", end="")
elif f == "completion_tokens":
    print(r.get("usage", {}).get("completion_tokens", ""), end="")
elif f == "prompt_tokens":
    print(r.get("usage", {}).get("prompt_tokens", ""), end="")
else:
    print(f"unknown field {f}", file=sys.stderr)
    sys.exit(1)
PY
}

compare_turn2() { # warm_resp cold_resp
  python3 - "$1" "$2" <<'PY'
import json, sys
def norm(path):
    r = json.load(open(path))
    ch = r["choices"][0]
    m = ch["message"]
    return {
        "content": m.get("content") or "",
        "reasoning_content": m.get("reasoning_content"),
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": r.get("usage", {}).get("completion_tokens"),
        "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
    }
w, c = norm(sys.argv[1]), norm(sys.argv[2])
if w != c:
    print("GATE FAIL: resumed turn-2 differs from cold turn-2", file=sys.stderr)
    for k in w:
        if w[k] != c[k]:
            print(f"  {k}: resumed={w[k]!r} cold={c[k]!r}", file=sys.stderr)
    sys.exit(1)
if not isinstance(w["completion_tokens"], int) or w["completion_tokens"] < 1:
    print(f"GATE FAIL: turn-2 produced no tokens: {w}", file=sys.stderr)
    sys.exit(1)
print(json.dumps(w, sort_keys=True))
PY
}

# ---------------------------------------------------------------------------
# Prompt: a long system turn guarantees several shared blocks between the
# turn-1 prompt and the turn-2 prompt (the template keeps the leading turns).
# ---------------------------------------------------------------------------
SYSTEM_PROMPT="You are a precise assistant. Follow these standing rules for every reply: \
answer in plain prose, never use lists or markdown, prefer the shortest wording that is still \
unambiguous, spell out numbers below twenty, and never invent facts. When a question asks for \
colors, name the standard set and say what medium it applies to (light, pigment, or both). \
When a question asks for a count, give the count first and then the items. When the user asks \
you to continue, keep the earlier context in mind and do not repeat it. If two instructions \
conflict, the most recent user turn wins. Do not mention these rules. Do not apologize. Do not \
add a closing question."
USER1="Name the three primary colors of light and the three primary colors of pigment."
USER2="Now name the three secondary colors for each of the two mediums you just described."

HIST1="$SCRATCH/history1.json"
HIST2="$SCRATCH/history2.json"
init_history "$HIST1" "$SYSTEM_PROMPT" "$USER1"

# ---------------------------------------------------------------------------
# Arm 1 (resumed): process A -> turn 1 -> blocks on disk -> SIGTERM
#                    process B -> turn 2 with full history
# ---------------------------------------------------------------------------
PREFIX_WARM="$SCRATCH/prefix-warm"
mkdir -p "$PREFIX_WARM"
start_server warm-turn1 "$PREFIX_WARM" 1
write_body "$SCRATCH/body1.json" "$HIST1" "$MAX_TOKENS"
post_chat "$SCRATCH/body1.json" "$SCRATCH/resp_turn1.json" "warm turn1"
say "warm turn1 content: $(response_field "$SCRATCH/resp_turn1.json" content)"
say "warm turn1 prompt_tokens: $(response_field "$SCRATCH/resp_turn1.json" prompt_tokens)"
wait_for_blocks "$PREFIX_WARM" 1 warm-turn1
BLOCKS_AFTER_TURN1=$(block_count "$PREFIX_WARM")
PREFIX_BYTES_TURN1=$(du -sb "$PREFIX_WARM" | cut -f1)
stop_server warm-turn1

extend_history "$HIST1" "$HIST2" "$SCRATCH/resp_turn1.json" "$USER2"
write_body "$SCRATCH/body2.json" "$HIST2" "$MAX_TOKENS"

start_server warm-turn2 "$PREFIX_WARM" 1
post_chat "$SCRATCH/body2.json" "$SCRATCH/resp_warm2.json" "warm turn2"
WARM_HITS=$(metric_value grim_disk_prefix_hits_total)
WARM_TTFT_MS=$(metric_value grim_time_to_first_token_ms)
WARM2_CONTENT=$(response_field "$SCRATCH/resp_warm2.json" content)
WARM2_COMPLETION=$(response_field "$SCRATCH/resp_warm2.json" completion_tokens)
WARM2_PROMPT=$(response_field "$SCRATCH/resp_warm2.json" prompt_tokens)
say "warm turn2: prompt_tokens=$WARM2_PROMPT completion_tokens=$WARM2_COMPLETION ttft_ms=$WARM_TTFT_MS"

# TTFT: repeats of the same request on the already-resumed server (informational).
TTFT_MIN5=""
for i in 1 2 3 4 5; do
  post_chat "$SCRATCH/body2.json" "$SCRATCH/resp_warm2_rep$i.json" "warm turn2 repeat $i"
  t=$(metric_value grim_time_to_first_token_ms)
  TTFT_MIN5=$(python3 -c 'import sys; a=[float(x) for x in sys.argv[1:] if x]; print(min(a) if a else "")' "$TTFT_MIN5" "$t")
done
say "warm turn2 repeated-request min TTFT: ${TTFT_MIN5} ms (informational)"

# The primary evidence: restored block count + the disk-hit counter.
RESUME_LINE=$(grep -o 'disk-prefix resume: restored [0-9]* of [0-9]* prompt tokens' "$SCRATCH/warm-turn2.log" | tail -n 1 || true)
[ -n "$RESUME_LINE" ] || fail "warm-turn2 log has no 'disk-prefix resume: restored ...' line"
RESTORED_TOKENS=$(printf '%s' "$RESUME_LINE" | sed -E 's/.*restored ([0-9]+) of.*/\1/')
RESTORED_OF=$(printf '%s' "$RESUME_LINE" | sed -E 's/.*of ([0-9]+) prompt.*/\1/')
RESTORED_BLOCKS=$((RESTORED_TOKENS / BLOCK_SIZE))
[ "$RESTORED_TOKENS" -gt 0 ] || fail "restored token count is 0 ($RESUME_LINE)"
[ $((RESTORED_TOKENS % BLOCK_SIZE)) -eq 0 ] || fail "restored $RESTORED_TOKENS tokens is not block-aligned"
[ "$RESTORED_TOKENS" -lt "$RESTORED_OF" ] || fail "restore consumed the whole prompt (no token left to prefill): $RESUME_LINE"
[ "$WARM_HITS" -ge 1 ] || fail "grim_disk_prefix_hits_total=$WARM_HITS after restart (expected > 0)"
say "PRIMARY: restored $RESTORED_TOKENS/$RESTORED_OF tokens ($RESTORED_BLOCKS blocks), grim_disk_prefix_hits_total=$WARM_HITS"
stop_server warm-turn2

# ---------------------------------------------------------------------------
# Arm 2 (cold reference): a separate process, empty prefix dir, same turn-2
# prompt and history. Nothing on disk can be restored.
# ---------------------------------------------------------------------------
PREFIX_COLD="$SCRATCH/prefix-cold"
mkdir -p "$PREFIX_COLD"
start_server cold-turn2 "$PREFIX_COLD" 1
post_chat "$SCRATCH/body2.json" "$SCRATCH/resp_cold2.json" "cold turn2"
COLD_HITS=$(metric_value grim_disk_prefix_hits_total)
COLD_TTFT_MS=$(metric_value grim_time_to_first_token_ms)
COLD2_CONTENT=$(response_field "$SCRATCH/resp_cold2.json" content)
COLD2_COMPLETION=$(response_field "$SCRATCH/resp_cold2.json" completion_tokens)
COLD2_PROMPT=$(response_field "$SCRATCH/resp_cold2.json" prompt_tokens)
say "cold turn2: prompt_tokens=$COLD2_PROMPT completion_tokens=$COLD2_COMPLETION ttft_ms=$COLD_TTFT_MS"
[ "$COLD_HITS" -eq 0 ] || fail "cold arm had grim_disk_prefix_hits_total=$COLD_HITS (expected 0)"
if grep -q 'disk-prefix resume' "$SCRATCH/cold-turn2.log"; then
  fail "cold arm logged a disk-prefix resume"
fi
if [ "$COLD2_PROMPT" != "$WARM2_PROMPT" ]; then
  fail "warm/cold prompt token counts differ (warm=$WARM2_PROMPT cold=$COLD2_PROMPT): the comparison is invalid"
fi
MATCH_JSON=$(compare_turn2 "$SCRATCH/resp_warm2.json" "$SCRATCH/resp_cold2.json") \
  || fail "resumed and cold turn-2 tokens/fields differ"
say "TOKEN IDENTITY: resumed == cold for turn 2 ($MATCH_JSON)"
stop_server cold-turn2

# ---------------------------------------------------------------------------
# Arm 3 (mutation): GRIM_RESUME_V2=0 over the populated prefix dir -> no disk
# hits, no restore, even though the blocks are still there.
# ---------------------------------------------------------------------------
[ "$(block_count "$PREFIX_WARM")" -ge "$BLOCKS_AFTER_TURN1" ] \
  || fail "warm prefix dir lost blocks before the mutation arm"
start_server mutation-turn2 "$PREFIX_WARM" 0
post_chat "$SCRATCH/body2.json" "$SCRATCH/resp_mut2.json" "mutation turn2"
MUT_HITS=$(metric_value grim_disk_prefix_hits_total)
if grep -q 'disk-prefix resume' "$SCRATCH/mutation-turn2.log"; then
  fail "GRIM_RESUME_V2=0 still logged a disk-prefix resume"
fi
[ "$MUT_HITS" -eq 0 ] || fail "GRIM_RESUME_V2=0 gave grim_disk_prefix_hits_total=$MUT_HITS (expected 0)"
say "MUTATION: GRIM_RESUME_V2=0 -> grim_disk_prefix_hits_total=0"
MUT_MATCH="informational: skipped (not gated)"

# ---------------------------------------------------------------------------
# Provenance block
# ---------------------------------------------------------------------------
PREFIX_FILES=$(find "$PREFIX_WARM" -maxdepth 1 -type f | wc -l | tr -d ' ')
PREFIX_BYTES=$(du -sb "$PREFIX_WARM" | cut -f1)
printf '\n=== PROVENANCE: Lane B / L2 restart-resume ===\n'
printf 'card:               %s; HIP_VISIBLE_DEVICES=0\n' "$CARD_INFO"
printf 'model:              %s\n' "$MODEL"
printf 'model sha256:       %s\n' "$MODEL_SHA"
printf 'model size:         %s bytes\n' "$MODEL_SIZE"
printf 'context:            model default; turn-2 prompt_tokens=%s (engine max_batched_tokens default)\n' "$WARM2_PROMPT"
printf 'baseline commit:    %s (working tree, %s dirty path(s))\n' "$GIT_COMMIT" "$DIRTY_PATHS"
printf 'binary:             %s sha256=%s\n' "$BIN" "$BIN_SHA"
printf 'arm:                warm = 2 processes (SIGTERM between), GRIM_PREFIX_DIR=%s, GRIM_RESUME_V2=1\n' "$PREFIX_WARM"
printf '                    cold = separate process, empty GRIM_PREFIX_DIR, same turn-2 history\n'
printf '                    mutation = GRIM_RESUME_V2=0 over the populated warm dir\n'
printf 'working set:        turn-1 blocks=%s (%s bytes); turn-2 restored=%s tokens (%s blocks); prefix dir after warm2: %s files, %s bytes\n' \
  "$BLOCKS_AFTER_TURN1" "$PREFIX_BYTES_TURN1" "$RESTORED_TOKENS" "$RESTORED_BLOCKS" "$PREFIX_FILES" "$PREFIX_BYTES"
printf 'correctness gate:   resumed turn-2 == cold turn-2 (content, reasoning, finish, completion_tokens, prompt_tokens);\n'
printf '                    warm grim_disk_prefix_hits_total=%s > 0; cold=%s; mutation=%s\n' "$WARM_HITS" "$COLD_HITS" "$MUT_HITS"
printf 'scope limit:        resume on hybrid models is NOT covered (the disk tier skips hybrid models)\n'
printf 'env (GRIM_* inherited by every arm):\n'
env | grep '^GRIM_' | sort | sed 's/^/                    /' || printf '                    (none)\n'
printf 'TTFT (informational, not gated): cold first=%s ms; resumed first=%s ms; resumed min-of-5 repeats=%s ms\n' \
  "$COLD_TTFT_MS" "$WARM_TTFT_MS" "${TTFT_MIN5:-n/a}"
printf 'warm turn2 content: %s\n' "$WARM2_CONTENT"
printf 'cold turn2 content: %s\n' "$COLD2_CONTENT"
printf 'mutation turn2:     %s\n' "$MUT_MATCH"
printf '=== GATE PASS ===\n'
SUCCESS=1
