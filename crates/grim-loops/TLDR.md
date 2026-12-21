# Purpose

`grim-loops` retrofits recurrent-depth looping onto non-looped dense and MoE
transformers: Prelude -> Core (x T) -> LoopCD-Hidden -> Coda execution with zero base-weight
duplication, pass-conditioned LoRA and CrossPassMixer state, multi-schema adapter loading,
and runtime guards (thinking-span gating, outlier-channel masking, Riccati damping,
EchoLock halting). `LoopRunner` drives any `LoopableBackbone`; model crates implement that
trait.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems / numerics
  - Source: `rust`, `rust-testing`
  - Trigger: any change to loop math, loader, or runner.
- Numerical parity claims
  - Source: `benchmarking`
  - Trigger: claiming quality or speed changes from looping.

# Local Contracts

- **Execution shape.** `LoopRunner::run_trunk` runs Prelude `0..core_start` once, Core
  `core_start..core_end` for `t_eff = effective_passes()` passes, LoopCD-Hidden
  extrapolation, then Coda `core_end..`. Each physical layer is the same weight tensor
  every pass; isolation comes from virtual cache slots, not weight copies. `T == 1`
  (or `control_t1`) is a bit-exact stock-identity fast path to Coda.
- **Config validation.** `LoopConfig::validate` rejects (`Error::Config`):
  `num_passes < 1`; not `0 < core_start < core_end < num_physical_layers`;
  `core_start`/`core_end` not multiples of `macro_block_stride`; non-finite
  `loop_cd_omega`; mixer layers outside the core range.
- **Backbone contract.** `LoopableBackbone` exposes the stream layout, per-layer device,
  `ensure_virtual_cache_slots(session, slot_to_physical)`, and
  `run_layer(phys_layer, cache_slot, h, positions, session, pass_loras)`.
  `macro_block_stride` is 1 for standard transformers and 4 for hybrid
  `3xGDN + 1xFullAttn` blocks.
- **Stream layouts.** `hc_count = 1` (single-stream dense) or `hc_count = 4`
  (HyperConnection MoE); `StreamLayout` carries `hc_count` and `hidden_size`, and all
  loop math handles both.
- **Schemas.** `LoopSchema` normalizes `loopedqwen` dense `v1..v4.1`, `alesha_v3` MoE,
  and `looped-qwen4-exp-v1` into one `LoadedLoopAdapter`: 1.0-centered
  `GroupedRmsNorm` weights and pre-folded, GPU-pre-transposed per-pass LoRA slices.
- **Mixer sources.** `MixerSource::CoreExit` (previous pass exit) or `LayerTap`
  (same-layer tap from the previous pass); `LoopCdRef::Prev` / `First` picks the
  extrapolation reference.
- **Guards.** `ThinkingSpanTracker` produces a per-token mask so LoopCD-Hidden zeros
  `omega` outside ` thinking...</think>` spans; `detect_outlier_mask_f32` protects
  massive-outlier channels (`|h_i| > thresh * rms(h)`); `riccati_damp_step` is
  contractive with `RICCATI_RHO_MAX = 0.618034`; `EchoLockHaltState` is adaptive early
  halting.
- **No env knobs.** Nothing in `src/` reads the environment; behavior is driven by
  `LoopConfig` and the adapter sidecar.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-loops`.
- Test: `cargo test -p grim-loops --no-fail-fast` (`loop_invariants` covers the math and
  config contracts; `loop_sidecar` covers the adapter sidecar).
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-loops -- -D warnings`.
- Dense and `hc_count = 4` paths must both stay correct: any math change needs a test in
  each stream layout.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-loops --offline --no-fail-fast` is green -
lib target 0 tests; `loop_invariants` 5 passed; `loop_sidecar` 1 passed; doc-tests 0;
0 failures. `cargo fmt` and clippy were not run for this document.

# Child TLDR Index

No child TLDRs.
