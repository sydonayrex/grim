# Purpose

Deterministic, I/O-free projection of `DisplayState` into the structs and display strings
the UI renders. `ViewModel` is the single snapshot served at `GET /api/view-model`; the
submodules shape each panel: hyperparameters (`HyperparamFormV1`, `LoraRank`), job cards
(`JobCardV1`), app-shell layout (`AppShellLayout`), ROCm toggles (`RocmTogglesV1`), and
the training-mode panel (`TrainingPanelV1`).

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer/Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain; the baseline (`verification-before-completion`, `honesty`,
`requirements-clarity`) always applies.

- Rust library work
  - Source: `rust`
  - Trigger: any change to the projection types or their validation.
- Test work
  - Source: `rust-testing`
  - Trigger: new or fixed view-model tests.

# Local Contracts

- **Pure projection.** `ViewModel::from(&DisplayState)` snapshots state and builds
  everything synchronously - no I/O, no async, cheap to clone. Renderers read this layer,
  not `DisplayState`.
- **Camel-case wire form.** `HyperparamFormV1` uses `#[serde(rename_all = "camelCase")]`
  (`learningRate`, `loraRank`, ...) because the frontend consumes those keys.
- **LoRA rank is validated, not trusted.** `LoraRank::new` rejects 0 and snaps to
  `VALID_LORA_RANKS = [8, 16, 32, 64]`; `from_valid` is strict (no snapping);
  `validate_for_mode` enforces `QLORA_MAX_RANK = 32` under QLoRA.
  `HyperparamFormV1::normalized()` must never yield 0.
- **Training panel is exhaustive.** The dropdown is exactly `LoRA, QLoRA, Bf16-Full,
  GRPO, DPO, ORPO`; the quant-format picker shows only for LoRA/QLoRA (`Q4_K`, `Q5_K`,
  `Q8_0`); an unknown mode renders an `unknown (...)` title with no BF16 fallback.
- **ROCm toggles are data.** Four toggles (`rmsnorm_matmul`, `qkv_attention`,
  `auto_wavefront`, `xnack`), all disabled when no device is present; `device_summary`
  reuses each probe's `detail` string.
- **Layout fractions sum to 1.0.** Sidebar 0.28 + main 0.72; columns
  `rocm`/`hyperparams`/`jobs` at 0.33/0.33/0.34.
- **Job badge.** `JobCardV1::badge_label` maps running/completed/failed/cancelled/pending
  to bullets and unknown statuses to `? <status>`.

# Work Guidance

- Integration tests: `cargo test -p grim-garage --test view_model`.
- Unit tests: `cargo test -p grim-garage view_model`.
- Add a test for every new panel field; these types are the UI's wire contract.

# Verification

- `cargo test -p grim-garage --test view_model`
- `cargo test -p grim-garage view_model`
- Evidence status (2026-12-20, rustc/cargo 1.98.0): the crate-wide
  `cargo test -p grim-garage --no-fail-fast` exited 0, including `tests/view_model.rs`
  (12 passed).

# Child TLDR Index

No child TLDRs.
