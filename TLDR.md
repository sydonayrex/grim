# Purpose

Grim is a pure-Rust neural network inference and fine-tuning engine. It runs autoregressive
language models, state-space models, vision encoders, audio encoders, and diffusion
architectures on CPU, AMD ROCm/HIP (primary GPU target), NVIDIA CUDA, Vulkan, and Apple
Metal. It also serves OpenAI/Ollama-compatible HTTP APIs, does continuous batching,
paged KV caching, speculative decoding (including native MTP), quantization, adapter
fine-tuning (LoRA/QLoRA), and WASM plugin loading.

The repository is a Cargo workspace: `crates/` holds every library and binary crate; the
workspace manifest is the root `Cargo.toml`.

This TLDR is the root of the TLDR hierarchy. Every other TLDR in the repository derives
its authority from this document.

# Ownership

- Repository: `sydonayrex/grim` (origin: `https://github.com/sydonayrex/grim.git`),
  default branch `main`; work lands via pull requests.
- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- A subtree's owning TLDR is the nearest `TLDR.md` above the file; ownership details that
  differ from this default are stated there.

# Architecture

Five functional layers, bottom-up (the detailed crate map is in `crates/TLDR.md`):

- **Foundation** - `grim-tensor` (tensor/dtype/shape/device abstractions), `grim-graph`
  (graph representation and passes), `grim-quant` (quantization schemes and kernels),
  `grim-format` (GGUF/safetensors/`.grim`/AWQ I/O).
- **Backends** - `grim-backend-cpu` (reference implementation), `grim-backend-rocm`
  (primary GPU target; HIP kernels live here), `grim-backend-cuda`,
  `grim-backend-vulkan`, `grim-backend-metal`, plus `grim-cl-hip` (HIP runtime fork),
  `grim-hip-sys` (FFI bindings), `grim-backend-tests` (cross-backend conformance).
- **Models** - `grim-nn` (layers, weight loading) and `grim-models/{transformer,mamba,
  vision,audio,diffusion}`.
- **Runtime** - `grim-core` (Model/Session/KV/sampler traits), `grim-engine`
  (orchestrator), `grim-scheduler`, `grim-memory`, `grim-kvquant`, `grim-kvtransport`,
  `grim-speculative`, `grim-autograd`, `grim-constrain`, `grim-loops`, `grim-compress`.
- **Services** - `grim-server`, `grim-cli`, `grim-agent`, `grim-garage`,
  `grim-disagg`, `grim-plugin`.

Data flow for serving: `grim-cli`/`grim-server` -> `grim-engine` -> `grim-scheduler` +
`grim-memory` + a model from `grim-models/*` -> backend selected at runtime ->
`grim-tensor` abstractions -> hardware.

# Skills

Resolve skills through the environment's skill registry at task start; the installed set
varies by machine and over time, so discover rather than assume.

- Baseline (always, every task)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Coding / review / audit defaults (ponytail family, when installed)
  - Source: `ponytail` (coding), `ponytail-review` (code review), `ponytail-audit`
    (audits), `ponytail-debt` / `ponytail-gain` (technical-debt / ROI work)
  - Trigger: any source change, review, or audit in this repository.
- GPU kernel work
  - Source: `grim-kernel`, `rocm-hip`, `rocm-kernels`, `rocm-profiling-perf`,
    `benchmarking`
  - Trigger: HIP/ROCm kernels, quantization formats, kernel dispatch, performance claims.
- Rust systems work
  - Source: `rust`, `rust-errors`, `rust-testing`, `rust-unsafe`
  - Trigger: any Rust change; always for `unsafe` code.
- Speculative decoding / MTP
  - Source: `grim-mtp`, `mtp-tuning`
  - Trigger: `grim-speculative`, MTP heads, draft/verify paths.
- GDQA / linear attention
  - Source: `gdl-grave-linear-attention`
  - Trigger: GDN/GQA/linear-attention kernels or math.
- Shortcut: when the user names a skill explicitly (e.g.
  `[$verification-before-completion](...)`), invoke that skill.

# Local Contracts

These bind every subtree; children may add detail but may not weaken them.

- **Toolchain.** Rust edition 2024, MSRV 1.86.0, `rust-toolchain.toml` channel
  `stable` with `rustfmt` and `clippy`. CI installs `stable`; record the actual rustc
  version with any claim (this Linux box has run 1.98.0, the macOS Metal host 1.100.1).
- **Warnings are errors.** `[workspace.lints]` denies `warnings`, `unsafe_op_in_unsafe_fn`,
  `unused_*`, `dead_code`, `unexpected_cfgs`, and naming lints. Do not paper over a
  warning with `#[allow]` unless the allow is justified and local.
- **No vendor lock-in.** The project's reason to exist is execution without C/C++
  runtime dependencies or vendor frameworks; keep additions pure-Rust where the backend
  does not require a vendor runtime.
- **Backend gating.** Every backend crate must compile on every platform; real hardware
  behavior is `cfg`-gated and missing devices return clear errors, never UB or panics.
- **Kernels are plain functions.** Grim HIP kernels are written as plain functions - no
  C++ templates (an owner rule; also illegal in the `extern "C"` aggregate TU).
- **Quantization formats are shared.** Format constants and codecs live in `grim-quant` /
  `grim-format`; backends must not fork them.
- **Config surface.** Runtime defaults come from `grim.toml` (template in
  `grim.toml.example`), overridden by `GRIM_*` environment variables. Document new knobs
  in `docs/configuration.md` / `docs/environment-variables.md`; debug-only knobs in
  `docs/debug-vars.md`.
- **Numbers before claims.** Performance and parity claims need a measured same-session
  on/off comparison with commit, arm, prompt, context, and KV cap recorded. Never compare
  absolute tok/s across sessions.
- **Documentation is a contract.** A meaningful change requires a TLDR review; update
  the nearest owning TLDR when purpose, scope, ownership, contracts, structure,
  workflows, constraints, verification, skills, or the TLDR tree change. Remove stale
  text instead of preserving contradictions.

# Work Guidance

1. Read the TLDR chain from this file down to the target's directory.
2. Classify the task and resolve skills (see Skills).
3. Build/test the affected crates before and after the change.
4. Update the owning TLDR if a contract changed; refresh its Child TLDR Index.
5. Commit style: Conventional Commits. One PR per issue; agent-authored work carries
   the attribution line in the PR body.

Common commands (workspace root):

- `cargo build --release` / `cargo test --workspace`
- `cargo build -p <crate>` / `cargo test -p <crate> --no-fail-fast`
- `cargo fmt --all -- --check` / `cargo clippy ... -- -D warnings`
- Run the binary: `cargo run -p grim-cli -- serve` (or `target/release/grim-cli`).

Only run the targets a change touches; autotune only kernels that are new or affected.

# Verification

- Pre-release CPU CI (`.github/workflows/ci.yml`, manual dispatch): `cargo fmt --all --
  --check`; clippy on the CPU-safe crates (`grim-core`, `grim-tensor`, `grim-format`,
  `grim-quant`, `grim-scheduler`, `grim-backend-cpu`, `grim-server`, `grim-engine`) with
  `--lib --no-default-features -- -D warnings`; `cargo test` on those crates minus
  `grim-engine`; `cargo deny check licenses advisories`.
- HIP guard gate (`.github/workflows/hip-guard.yml`, manual dispatch):
  `scripts/check-hip-guards.sh <base-sha>`.
- GPU work is verified locally on this box's ROCm devices (two RDNA4 cards) - run the
  affected kernel/model tests and record the evidence; there is no GPU CI runner.
- `verify/` is the verification ledger (`history.tsv`, `ledger.tsv`, `red/`) for pinned
  invariants; a TLDR claim about a gate should cite evidence that exists.

# Child TLDR Index

crates/
    Purpose: Every workspace crate (foundation, backends, models, runtime, services)
    TLDR: crates/TLDR.md

docs/
    Purpose: Architecture, configuration, howtos, benchmarks, design notes
    TLDR: docs/TLDR.md

scripts/
    Purpose: Build, gate, benchmark, and model-checking scripts
    TLDR: scripts/TLDR.md

plugins/
    Purpose: Example plugin packages (manifests + WAT grammar) for the plugin ABI
    TLDR: plugins/TLDR.md

dist/
    Purpose: Installer payload (binary, config, systemd unit) and grim-config helper
    TLDR: dist/TLDR.md

data/
    Purpose: Dataset manifests for eval corpora
    TLDR: data/TLDR.md

Not part of the TLDR graph (no durable contract): `old/` (external reference
checkouts), `models/` (local weights), `plans/` (working plan archive - consult, do not
treat as contract), `scratch/`, `verify/` (evidence ledger, covered here), `.worktrees/`,
`target/`, caches, and other gitignored artifacts. `.github/` is covered by Verification.
