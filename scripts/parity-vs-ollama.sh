#!/usr/bin/env bash
# Parity harness — run concurrent serving load against grim and Ollama,
# comparing throughput (tokens/sec), request latency, and ITL percentiles,
# and gating on identical greedy output for the same prompt (T7.1).
#
# Usage:
#   scripts/parity-vs-ollama.sh [model] [concurrency] [duration_secs] [grim_port] [ollama_port]
#
# Examples:
#   scripts/parity-vs-ollama.sh qwen3.8:latest 4 30 11435 11434
#   scripts/parity-vs-ollama.sh gemma4:latest 2 20
#
# Defaults:
#   MODEL:       qwen3.8:latest
#   CONCURRENCY: 4
#   DURATION:    30s
#   GRIM_PORT:   11435
#   OLLAMA_PORT: 11434
#
# Correctness gate (T7.1): the same fixed prompt is sent to both engines with
# temperature 0, a fixed seed and a fixed max_tokens; the exact generated text
# must match or the script exits nonzero. Both engines must serve the SAME
# weights for the comparison to mean anything. Overrides:
#   PARITY_PROMPT      prompt sent to both engines
#   PARITY_MAX_TOKENS  generated tokens compared          (default 64)
#   PARITY_SEED        sampler seed sent to both          (default 42)
#   PARITY_TIMEOUT     per-request curl timeout, seconds  (default 300)
#   GRIM_MODEL_NAME    "model" field for grim            (default "default")
#   OLLAMA_MODEL_NAME  "model" field for Ollama           (default "$MODEL")
# The gate parses JSON with python3 (stdlib) when present, else jq.

set -euo pipefail

MODEL="${1:-qwen3.8:latest}"
CONC="${2:-4}"
DUR="${3:-30}"
GRIM_PORT="${4:-11435}"
OLLAMA_PORT="${5:-11434}"

GATE_PROMPT="${PARITY_PROMPT:-Explain in one sentence why the sky is blue.}"
GATE_MAX_TOKENS="${PARITY_MAX_TOKENS:-64}"
GATE_SEED="${PARITY_SEED:-42}"
GATE_TIMEOUT="${PARITY_TIMEOUT:-300}"
GRIM_MODEL_NAME="${GRIM_MODEL_NAME:-default}"
OLLAMA_MODEL_NAME="${OLLAMA_MODEL_NAME:-$MODEL}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GRIM_BIN="$REPO_ROOT/target/release/grim-cli"

if [ ! -f "$GRIM_BIN" ]; then
    GRIM_BIN="$REPO_ROOT/target/debug/grim-cli"
fi

# --- T7.1 correctness-gate helpers ---------------------------------------

GATE_TMP=""
GATE_LABEL="SKIP"

cleanup_gate_tmp() {
    if [ -n "${GATE_TMP:-}" ]; then
        rm -rf "$GATE_TMP"
    fi
}
trap cleanup_gate_tmp EXIT

json_tool() {
    if command -v python3 >/dev/null 2>&1; then
        echo python3
    elif command -v jq >/dev/null 2>&1; then
        echo jq
    else
        echo ""
    fi
}
JSON_TOOL="$(json_tool)"

# Emit a deterministic chat-completions request body. $1 = "model" field.
request_body() {
    if [ "$JSON_TOOL" = python3 ]; then
        python3 - "$1" "$GATE_PROMPT" "$GATE_MAX_TOKENS" "$GATE_SEED" <<'PY'
import json, sys
model, prompt, max_tokens, seed = sys.argv[1:5]
print(json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0,
    "seed": int(seed),
    "max_tokens": int(max_tokens),
    "stream": False,
}))
PY
    else
        jq -nc --arg model "$1" --arg prompt "$GATE_PROMPT" \
            --argjson max_tokens "$GATE_MAX_TOKENS" --argjson seed "$GATE_SEED" \
            '{model: $model, messages: [{role: "user", content: $prompt}],
              temperature: 0, seed: $seed, max_tokens: $max_tokens, stream: false}'
    fi
}

# Extract the generated text from a chat-completions response. $1 = path.
response_text() {
    if [ "$JSON_TOOL" = python3 ]; then
        python3 - "$1" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
choice = (d.get("choices") or [{}])[0]
message = choice.get("message") or {}
text = message.get("content")
if text is None:
    text = choice.get("text", "")
sys.stdout.write(text if isinstance(text, str) else json.dumps(text))
PY
    else
        jq -r '(.choices[0].message.content // .choices[0].text) // ""' "$1"
    fi
}

# POST the deterministic request to one engine.
# $1 = label, $2 = port, $3 = model, $4 = request path, $5 = response path.
fetch_completion() {
    local label="$1" port="$2" model="$3" req="$4" resp="$5" code
    request_body "$model" > "$req"
    code="$(curl -sS -m "$GATE_TIMEOUT" -o "$resp" -w '%{http_code}' \
        -H 'Content-Type: application/json' --data @"$req" \
        "http://127.0.0.1:$port/v1/chat/completions" 2>/dev/null || true)"
    if [ "$code" != "200" ]; then
        echo "  FAIL: $label returned HTTP ${code:-<no response>} on port $port"
        if [ -s "$resp" ]; then
            head -c 400 "$resp"
            echo
        fi
        return 1
    fi
    echo "  $label: HTTP 200"
}

# Compare the exact greedy output of grim and Ollama on the same prompt.
# Returns 0 on pass or skip, 1 on mismatch / request failure.
run_correctness_gate() {
    echo "=== [1/3] Correctness gate (greedy, temperature 0, seed $GATE_SEED) ==="
    echo "  Prompt:     $GATE_PROMPT"
    echo "  Max tokens: $GATE_MAX_TOKENS"

    local grim_up=0 ollama_up=0
    if curl -sf -m 3 "http://127.0.0.1:$GRIM_PORT/health" >/dev/null 2>&1; then
        grim_up=1
    fi
    if curl -sf -m 3 "http://127.0.0.1:$OLLAMA_PORT/api/tags" >/dev/null 2>&1; then
        ollama_up=1
    fi
    if [ "$grim_up" -eq 0 ] || [ "$ollama_up" -eq 0 ]; then
        echo "  SKIP: gate needs both engines (grim:$GRIM_PORT up=$grim_up, ollama:$OLLAMA_PORT up=$ollama_up)."
        GATE_LABEL="SKIP"
        return 0
    fi

    if [ -z "$JSON_TOOL" ]; then
        echo "  FAIL: the gate needs python3 or jq to parse JSON responses."
        GATE_LABEL="FAIL"
        return 1
    fi

    GATE_TMP="$(mktemp -d)"

    if ! fetch_completion "grim  " "$GRIM_PORT" "$GRIM_MODEL_NAME" \
        "$GATE_TMP/grim-request.json" "$GATE_TMP/grim-response.json"; then
        GATE_LABEL="FAIL"
        return 1
    fi
    if ! fetch_completion "ollama" "$OLLAMA_PORT" "$OLLAMA_MODEL_NAME" \
        "$GATE_TMP/ollama-request.json" "$GATE_TMP/ollama-response.json"; then
        GATE_LABEL="FAIL"
        return 1
    fi

    response_text "$GATE_TMP/grim-response.json" > "$GATE_TMP/grim.txt"
    response_text "$GATE_TMP/ollama-response.json" > "$GATE_TMP/ollama.txt"

    if [ ! -s "$GATE_TMP/grim.txt" ]; then
        echo "  FAIL: grim generated no text; there is nothing to compare."
        GATE_LABEL="FAIL"
        return 1
    fi

    if cmp -s "$GATE_TMP/grim.txt" "$GATE_TMP/ollama.txt"; then
        echo "  PASS: identical text ($(wc -c < "$GATE_TMP/grim.txt") bytes)."
        GATE_LABEL="PASS"
        return 0
    fi

    echo "  FAIL: output text differs."
    echo "--- grim ---"
    sed -n '1,20p' "$GATE_TMP/grim.txt"
    echo
    echo "--- ollama ---"
    sed -n '1,20p' "$GATE_TMP/ollama.txt"
    echo
    echo "--- diff (grim vs ollama) ---"
    diff -u --label grim --label ollama "$GATE_TMP/grim.txt" "$GATE_TMP/ollama.txt" || true
    GATE_LABEL="FAIL"
    return 1
}

echo "=========================================================="
echo " Serving Benchmark: Grim vs Ollama Parity"
echo " Model:       $MODEL"
echo " Concurrency: $CONC"
echo " Duration:    ${DUR}s"
echo " Grim Port:   $GRIM_PORT"
echo " Ollama Port: $OLLAMA_PORT"
echo "=========================================================="
echo

GATE_STATUS=0
if ! run_correctness_gate; then
    GATE_STATUS=1
fi

echo
echo "=== [2/3] Grim (127.0.0.1:$GRIM_PORT) ==="
if curl -sf -m 3 "http://127.0.0.1:$GRIM_PORT/health" >/dev/null 2>&1; then
    if [ -x "$GRIM_BIN" ]; then
        "$GRIM_BIN" bench --mode serve --port "$GRIM_PORT" --concurrency "$CONC" --duration "$DUR"
    else
        echo "grim-cli binary not built. Build with 'cargo build --release -p grim-cli'."
    fi
else
    echo "SKIP: No Grim server detected on port $GRIM_PORT."
    echo "      Start Grim with: cargo run --release -p grim-cli -- serve --port $GRIM_PORT --model <path_or_model>"
fi

echo
echo "=== [3/3] Ollama (127.0.0.1:$OLLAMA_PORT) ==="
if curl -sf -m 3 "http://127.0.0.1:$OLLAMA_PORT/api/tags" >/dev/null 2>&1; then
    if [ -x "$GRIM_BIN" ]; then
        # Ollama exposes OpenAI-compatible /v1/chat/completions natively on its HTTP port.
        # grim bench --mode serve connects to /v1/chat/completions, providing an apples-to-apples load generator.
        "$GRIM_BIN" bench --mode serve --port "$OLLAMA_PORT" --concurrency "$CONC" --duration "$DUR"
    else
        echo "grim-cli binary not built. Build with 'cargo build --release -p grim-cli'."
    fi
else
    echo "SKIP: No Ollama server detected on port $OLLAMA_PORT."
    echo "      Start Ollama with: 'ollama serve'"
fi

echo
echo "=========================================================="
echo " Parity run complete (correctness gate: $GATE_LABEL)."
echo "=========================================================="

if [ "$GATE_STATUS" -ne 0 ]; then
    exit 1
fi
exit 0
