# Purpose

`grim-cli` is grim's primary executable: the `grim-cli` binary (installed as `grim`) plus a
library target that re-exports the reusable command modules (`train`, `config`, `eval`,
`template_registry`, `echo`, `tui`, `acp`, `doctor`, `tune`, ...). It parses the clap
command surface, wires configuration and backend selection, and dispatches to the engine,
server, training, conversion, and agent frontends. It does not implement forward/backward
passes, GPU drivers, or tensor storage itself (see `README.md` Boundaries).

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer /
Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- CLI surface changes
  - Source: `rust-cli`
  - Trigger: adding or changing clap subcommands, flags, defaults, or exit codes.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change; tests for the affected module.

# Local Contracts

- **Binary identity.** Package and binary are `grim-cli`; the documented install name is
  `grim`. `src/main.rs` holds the clap `Cli`/`Commands` derive tree and is the single
  source of the command surface; `docs/cli.md` is generated from it. `src/lib.rs`
  re-exports only the modules meant for reuse (it does not include every main module).
- **No separate quantize command.** Quantization is part of conversion
  (`grim convert --target-bpw`, `grim oxidizer ...`); `docs/cli.md` states there is no
  `grim quantize`.
- **Config precedence.** Explicit CLI flags > `GRIM_*` environment > `grim.toml` >
  internal defaults (`docs/configuration.md`). `RuntimeEnv` reads the file first, then
  lets env override per key; the file is found via `GRIM_CONFIG`, else `./grim.toml`,
  else `~/.grim/grim.toml`. `--config` exports `GRIM_CONFIG_PATH` for the process.
- **Serve bind precedence.** `--address` > `--host`/`--port` > `GRIM_HOST`/`GRIM_PORT` >
  `127.0.0.1:11434`. Binding a wildcard address (`0.0.0.0`, `::`) is refused unless
  `--allow-public` is passed.
- **Exit codes.** `0` success; `1` command failure (a subcommand's explicit
  `std::process::exit(1)` or an `Err` returned from `main`); `2` usage/bind/tensor-parallel
  launcher errors; `3` a tensor-parallel peer process died. `grim agent` turn codes:
  `0` success, `2` tool denied, `3` iteration cap, `1` error (`src/agent_cmd.rs`).
- **Tensor parallel (Design A).** `--tp-size N` runs one OS process per rank; rank 0
  spawns ranks `1..N` with `GRIM_TP_SIZE`/`GRIM_TP_RANK` and `port + rank`, is
  incompatible with `--address`, and exits `3` if a peer dies (children are killed on exit).
- **Feature gating.** `default = ["rocm"]`; `cuda`, `metal`, `vulkan` are optional
  backend features, `parity-tests` reaches the ROCm parity config, `wasm-sandbox`
  enables WASM plugins. The crate must build on hosts without the optional vendor SDKs.
- **Agent stdout.** For `grim agent --json`, machine-readable output owns stdout and
  logs are routed to stderr.
- **Frontend boundaries.** Inference stays in `grim-engine`/`grim-server`; the CLI parses,
  configures, and dispatches.

# Work Guidance

- Build: `cargo build -p grim-cli` (ROCm default); add `--features cuda|metal|vulkan`
  for other backends.
- Help surface: `cargo run -p grim-cli -- --help`; serve:
  `cargo run -p grim-cli -- serve`.
- Tests: `cargo test -p grim-cli --no-fail-fast`.
- ACP end-to-end: `cargo test --release -p grim-cli --test acp_e2e`; the model-loading
  prompt test is `#[ignore]`d: `GRIM_RUN_ACP_E2E=1 cargo test --release -p grim-cli
  --test acp_e2e -- --ignored`.
- Warnings are errors via `[workspace.lints]`; fix them instead of adding `#[allow]`.
- Commit style: Conventional Commits; one PR per issue.

# Verification

- Manifest/target sanity: `cargo metadata --no-deps --format-version 1` (confirms the
  `grim-cli` bin, `grim_cli` lib, 9 auto-discovered `src/bin/*` binaries, and the
  integration tests).
- `cargo build -p grim-cli`, `cargo test -p grim-cli --no-fail-fast`,
  `cargo fmt --all -- --check`.
- Evidence status: no build or test run was performed for this TLDR revision; the
  commands above are the gates to run. Do not claim them green without a recorded run.

# Child TLDR Index

src/acp/
    Purpose: Headless ACP v2 agent frontend over stdio (JSON-RPC framing, wire types, session server)
    TLDR: src/acp/TLDR.md
src/bin/
    Purpose: Auto-discovered benchmark and diagnostic helper binaries
    TLDR: src/bin/TLDR.md
src/tui/
    Purpose: Ratatui chat TUI frontend driving the grim-agent harness
    TLDR: src/tui/TLDR.md

The remaining `src/` modules (`adapter`, `agent_cmd`, `bench`, `bench_decode`,
`calibrate_channels`, `catalog`, `client`, `config`, `cp`, `distill`, `distill_fm`,
`doctor`, `echo`, `eval`, `multimodal`, `oxidizer`, `parity_soak`, `plugin`, `progress`,
`provenance`, `reap`, `recipe`, `rm`, `run`, `scheduler`, `server`, `service`, `show`,
`spec`, `start`, `stop`, `template_registry`, `train`, `tune`, `verify`, `arch_plugin`,
`baseline`) have no child TLDR and are covered here.
