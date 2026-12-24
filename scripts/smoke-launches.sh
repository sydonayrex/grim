#!/usr/bin/env bash
# One measurement arm -> one launch-report JSON block.
#
# Runs `grim run` once with the launch report enabled, sends the model's text
# output to stderr, and prints only the JSON object on stdout. Repeats are the
# caller's loop: append to a JSONL with GRIM_LAUNCH_REPORT_JSONL, then score
# with `python3 scripts/gate.py <file>.jsonl`.
#
# Needs a real model and a GPU host. --dry-run prints the command without
# loading anything (the only mode that runs during a code phase).
#
# Usage:
#   scripts/smoke-launches.sh <model> [options]
# Options:
#   --prompt TEXT        prompt text (default: the first 23-set prompt)
#   --prompt-file PATH   read the prompt from a file
#   --max-tokens N       decode tokens (default 64)
#   --arm LABEL          report arm label (default: smoke)
#   --dry-run            print the resolved command, run nothing
#
# Env: GRIM_BIN overrides the binary (default: target/debug/grim-cli, then
# `grim-cli` on PATH).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bin="${GRIM_BIN:-}"
if [[ -z "$bin" ]]; then
    if [[ -x "$repo_root/target/debug/grim-cli" ]]; then
        bin="$repo_root/target/debug/grim-cli"
    else
        bin="$(command -v grim-cli || true)"
    fi
fi
if [[ -z "$bin" || ! -x "$bin" ]]; then
    echo "smoke-launches: no grim-cli binary (set GRIM_BIN or build the debug bin)" >&2
    exit 1
fi

model=""
prompt=""
prompt_file=""
max_tokens=64
arm="smoke"
dry_run=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prompt) prompt="$2"; shift 2 ;;
        --prompt-file) prompt_file="$2"; shift 2 ;;
        --max-tokens) max_tokens="$2"; shift 2 ;;
        --arm) arm="$2"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
        -*) echo "smoke-launches: unknown option $1" >&2; exit 2 ;;
        *) model="$1"; shift ;;
    esac
done

if [[ -z "$model" ]]; then
    echo "smoke-launches: need a model path or name" >&2
    exit 2
fi
if [[ -n "$prompt" && -n "$prompt_file" ]]; then
    echo "smoke-launches: --prompt and --prompt-file are mutually exclusive" >&2
    exit 2
fi
if [[ -z "$prompt" && -z "$prompt_file" ]]; then
    # First prompt of the frozen 23-prompt identity set, as a stable default.
    prompt="The capital of France is"
fi

report="$(mktemp "${TMPDIR:-/tmp}/grim-smoke-report.XXXXXX.json")"
trap 'rm -f "$report"' EXIT

cmd=("$bin" run "$model" --max-tokens "$max_tokens")
if [[ -n "$prompt_file" ]]; then
    cmd+=(--prompt-file "$prompt_file")
else
    cmd+=(--prompt "$prompt")
fi

if [[ "$dry_run" -eq 1 ]]; then
    printf 'GRIM_REPORT_ARM=%q GRIM_LAUNCH_REPORT=%q' "$arm" "$report"
    printf ' %q' "${cmd[@]}"
    printf '\n'
    exit 0
fi

GRIM_REPORT_ARM="$arm" GRIM_LAUNCH_REPORT="$report" "${cmd[@]}" 1>&2
if [[ ! -s "$report" ]]; then
    echo "smoke-launches: no launch report was written ($report)" >&2
    exit 1
fi
cat "$report"
