# Purpose

`grim-models-diffusion` implements grim's diffusion architectures - a small 2D UNet,
Flux 2 MM-DiT, the Flux 2 AutoencoderKL VAE, diffusion LoRA adapters, and DDIM / Euler /
FlowMatch-Euler noise schedulers - so the engine can run iterative denoising through
`DiffusionModel` and `NoiseScheduler` from `grim-core`.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- No narrower owner is declared in this subtree.

# Skills

Inherit the root chain (`../../../TLDR.md`); keep the baseline.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any Rust change in this crate.
- ML architecture work
  - Source: `rust-ml-llm-architecture`
  - Trigger: changing denoiser blocks, schedulers, or latent packing.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix.

# Local Contracts

- Dependencies: `grim-tensor`, `grim-core`, `grim-nn`, `grim-backend-cpu`,
  `grim-format`, `half` 2.0, `thiserror`, `serde` (derive), `serde_json`.
  `default = []`.
- Public surface (`lib.rs`): `FlowMatchEulerConfig`/`FlowMatchEulerScheduler`,
  `Flux2Config`/`Flux2Transformer2D`, `DiffusionLoraAdapter`/`LoraModule`,
  `DdimScheduler`/`EulerScheduler`, `Unet2D`/`UnetConfig`, `Flux2VAE`/`Flux2VaeConfig`.
- Model/config pairs implement `Model`, `ModelConfig`, and `DiffusionModel` (UNet and
  Flux 2); schedulers implement `NoiseScheduler`. `UnetConfig` reports
  `ModalityHint::Diffusion`.
- DDIM is deterministic in v1 (`eta = 0`); `DdimScheduler::new` asserts that the
  timestep and alpha-cumprod tables have equal length.
- Flux 2 VAE packs `[b, 32, 2H, 2W]` latents into `[b, H*W, 128]` 2x2 patches and unpacks
  them; the test suite asserts the round trip is bijective.
- LoRA supports Kohya and Diffusers key formats, normalizes keys to canonical linear
  names, merges at load with `W += (scale * alpha / rank) * (B @ A)`, and can also
  dispatch at runtime; merged and dispatched paths are tested for parity.
- `half` decodes f16/bf16 LoRA safetensors payloads.
- `lib.rs` allows `clippy::too_many_arguments`, `clippy::type_complexity`, and
  `clippy::needless_range_loop`.
- The CPU backend (`grim-backend-cpu`) is the reference path.

# Work Guidance

- Build: `cargo build -p grim-models-diffusion`.
- Test: `cargo test -p grim-models-diffusion --no-fail-fast`.
- Targeted: `cargo test -p grim-models-diffusion --test flux2_test` and
  `--test diffusion_lora_test`.

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `cargo test -p grim-models-diffusion
  --no-fail-fast` is green - 16 passed, 0 failed (10 lib, 2 `diffusion_lora_test`,
  4 `flux2_test`).

# Child TLDR Index

No child TLDRs.
