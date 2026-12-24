# Purpose

`scripts/` holds grim's non-Cargo automation in Bash, Python 3, and POSIX utilities
(`scripts/README.md`): release packaging, correctness/regression gates, GPU-placement
A/B harnesses, and model/probe tooling. Scripts are not built by Cargo.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../TLDR.md`).

- Baseline (always) - Source: `verification-before-completion`, `honesty`,
  `requirements-clarity`; Trigger: every task.
- Gates / mutation tests - Source: `rust-testing`; Trigger: editing `check-*` gates or
  `grim_writers.allowlist`.
- A/B harnesses - Source: `benchmarking`; Trigger: changing or citing
  `moe_placement_ab.sh`, `run_heat_ab.sh`, `parity-vs-ollama.sh`.
- GPU runs - Source: `rocm-profiling-perf`; Trigger: GPU gates/probes on ROCm.

# Local Contracts

- **Shell discipline.** Bash scripts use `set -euo pipefail`; gates that must run
  every check use `set -uo pipefail` (`check-citycrow-gate.sh`, `check-norm-gate.sh`,
  `check-verify-sync-stress.sh`), and `check-decode-determinism.sh` uses `set -u`.
  Gates print `GATE FAIL` / `FAIL` and exit non-zero.
- **Location-independent.** Scripts derive the repository root from their own path
  and `cd` there, so they run from any directory.
- **Mutation gates restore sources.** They keep a pristine copy, inject defects, run
  the targeted suite, and restore afterwards (`check-citycrow-gate.sh` and
  `check-norm-gate.sh` via `trap`; the Qwen3-VL mutation scripts in-loop, asserting
  restoration at exit). `check-gate-restore.sh` exists because the norm gate once left
  residue behind; it exercises a copy of the gate on temp-dir copies with `cargo`
  stubbed, never touching the working tree.
- **One GPU consumer at a time.** A/B harnesses serialize with `flock
  /tmp/grim-gpu.lock` (`moe_placement_ab.sh`, `run_heat_ab.sh`); `disk-resume-e2e.sh`
  takes `GPU_LOCK=/tmp/grim-gpu0.lock`; `run_27b_probe.sh` and `run_d_m2_ablation.sh`
  refuse to start while another `grim-cli` runs, and the latter also sets
  `ulimit -c 0`; `check-verify-sync-stress.sh` refuses without `GRIM_GPU_TEST=1` so a
  GPU-less box cannot report it green with nothing run.
- **Scratch space is disposable and overridable.** Gates use `mktemp` dirs with EXIT
  traps; harness output and binary/model inputs are env-overridable (`OUT`,
  `GPU_LOCK`, `BIN`/`GRIM_CLI`, `MODEL`, `PROMPT`, `TOKENS`, `RESUME_MODEL`) with
  defaults in each header; `tui-smoke.exp` keeps artifacts in-repo under `.tui-smoke`
  because `/tmp` may be full.
- **Python dependencies.** Most Python scripts are stdlib-only
  (`gguf-tensor-dump.py`, `gen_needle_prompt.py`, `extract_probe_model.py`,
  `qwen3vl_geometry.py`); `qwen4_tiny_oracle.py` requires `torch` and `transformers`.
  `__pycache__/` is generated output, not source.
- **Writer allowlist.** `grim_writers.allowlist` is data for `check_grim_writers.sh`
  in the form `<source file>:<preservation test>`; an unlisted `.grim` writer, a
  missing named test, or a stale entry all fail the guard.

# Work Guidance

- Build what the harnesses expect: `cargo build --release -p grim-cli -p grim-server`.
- Release packaging: `scripts/build-release.sh [version]` writes a reproducible
  `dist/grim-<version>-linux-x86_64-rocm.tar.gz` plus `.sha256`.
- Correctness gates (repo root): `check-hip-guards.sh <base-sha>` (HIP device-guard
  audit), `check_grim_writers.sh` (writer preservation tests),
  `check-decode-determinism.sh [model.grim] [reps]`, `check-norm-gate.sh`,
  `check-gate-restore.sh`, `check-mtp-semantic-gate.sh [model_gguf]`,
  `check-peer-attribution.sh` (self-test of the classifier separating our compile
  errors from a peer's uncommitted work),
  `GRIM_GPU_TEST=1 check-verify-sync-stress.sh`, `check-citycrow-gate.sh`,
  `check-262k-synthesis.sh [TOKENS]`, `disk-resume-e2e.sh`,
  `check-vulkan-gpu-gate.sh` (fails if a Vulkan test reads GPU-test env vars
  directly instead of using `grim_backend_vulkan::gpu_test_skip`),
  `python3 check_eval_regression.py <baseline.json> <candidate.json>`,
  `python3 check-qwen3vl-clip-mutations.py`,
  `python3 check-qwen3vl-mrope-mutations.py` (both run `cargo test -p
  grim-models-vision` per mutant and restore the files) (all `.sh` are under
  `scripts/`).
- A/B, parity and load: `moe_placement_ab.sh [pairs]`;
  `run_heat_ab.sh heat|ab [pairs]|analyze <dir>`;
  `parity-vs-ollama.sh [model] [concurrency] [duration] [grim_port] [ollama_port]`;
  `soak_test.sh [secs] [model]`; single-run guarded probes
  `run_27b_probe.sh <out.log> [ENV=VAL ...] -- <grim-cli run args>` and
  `run_d_m2_ablation.sh <outdir>`.
- Probe and inspection tools (`python3` for `.py`): `gguf-tensor-dump.py <file.gguf>
  [--tensors]`; `gen_needle_prompt.py needle|synth --tokens N --out <file>` (run with
  `python3 -I`); `extract_probe_model.py <src.gguf> <dst.gguf> [keep_blocks]`;
  `qwen3vl_geometry.py [mmproj.gguf]`; `qwen3vl-oracle.sh <out-dir>` (builds
  llama.cpp out-of-tree from an external read-only reference checkout and emits
  reference embeddings plus
  the deterministic `probe.png` from `qwen3vl-test-image.py`); `qwen4_tiny_oracle.py >
  <out.json>`; `inkling2_dump_diff.py <multi_dir> <chain_dir>`.
- Serving helpers: `grim-serve-sandbox.sh --socket-dir ... --ro-bind ... --rw-bind ...
  --gpu all -- <serve command>`; `expect -f tui-smoke.exp [grim-cli]`;
  `eval_structured_ui.sh [--url ...] [--model ...]`.
- Measurement: `python3 gate.py <repeats.jsonl> [--baseline ARM --candidate ARM]`
  scores O-gates from launch-report repeats with the median/MAD noise floor
  `max(1%, 3x MAD)` (stdlib only; `--self-test` needs no data);
  `smoke-launches.sh <model> [--arm LABEL]` runs one arm and prints the launch
  report JSON block (`--dry-run` prints the command without touching a model).

# Verification

- Syntax check (ran 2026-12-20): `bash -n scripts/*.sh` exits 0 for every shell
  script. `tui-smoke.exp` (expect) and the Python scripts are not covered by it.
- Each gate is its own verification: run it and cite its `GATE PASS` / `KILL` output;
  the HIP guard gate is wired to CI via `.github/workflows/hip-guard.yml` (root TLDR).
- No gate in this directory was executed while writing this TLDR; never claim one
  green without a run whose output exists (see `verify/`).

# Child TLDR Index

No child TLDRs.
