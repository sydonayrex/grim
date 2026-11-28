#!/usr/bin/env bash
# Run structured-UI generation evals against a running grim-server
# OpenAI-compatible endpoint.
#
# Usage:
#   scripts/eval_structured_ui.sh [--url http://127.0.0.1:11434/v1] [--model <model-id>] [--eval-dir <path>] [-- <extra main.py args>]
#
# Prerequisites:
#   - grim-server running (e.g., `./target/release/grim-cli serve`)
#   - `uv` installed and eval datasets decrypted in the target eval directory

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EVAL_DIR="${STRUCTURED_UI_EVAL_DIR:-${REPO_ROOT}/old/repo/a2ui/eval}"

BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:11434/v1}"
MODEL="${GRIM_EVAL_MODEL:-openai/local}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url)
      BASE_URL="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --eval-dir)
      EVAL_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ! -d "${EVAL_DIR}" ]]; then
  echo "Error: eval directory not found at ${EVAL_DIR}" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is required to run structured-UI evals (https://docs.astral.sh/uv/)." >&2
  exit 1
fi

export OPENAI_BASE_URL="${BASE_URL}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-grim-local}"

echo "Running structured-UI evals against ${OPENAI_BASE_URL} (model=${MODEL})..."
cd "${EVAL_DIR}"
exec uv run main.py --model "${MODEL}" "${EXTRA_ARGS[@]}"
