# Purpose

`src/pipelines/` holds end-to-end multimodal execution shells that compose a complete
user-facing task from the model crates:

- `audio.rs` - `AudioPipeline`: Kokoro text-to-mel synthesis followed by the Vocos
  vocoder, producing raw waveform samples.
- `diffusion.rs` - `DiffusionPipeline`: Flux.2 MM-DiT transformer denoised by the
  FlowMatch Euler scheduler and decoded through the Flux2 VAE.
- `moe_prefill_pipeline.rs` - `MoePrefillPipeline`: double-buffered expert-weight
  transfer overlapped with MoE prefill compute.

`mod.rs` re-exports the pipeline types and configs.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the parent crate Skill chain (`../TLDR.md`). Narrow it here to:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any change in this subtree.

# Local Contracts

- **Compose, do not reimplement.** A pipeline owns model instances and a config and
  calls `grim-models-*` implementations; no layer math lives here.
- **`AudioPipeline`** exposes `generate(token_ids, style_embed) -> Vec<f32>` (text
  encoding -> mel -> waveform) and `decode_mel(mel) -> Vec<f32>` (vocoder only).
  `AudioPipelineConfig` defaults to 24 kHz, 100 mel bins, hop 256.
- **`DiffusionPipeline`** exposes `generate(prompt_embeds, seed) -> Tensor`, running
  `num_inference_steps` denoising steps with `FlowMatchEulerScheduler` and decoding
  through `Flux2VAE`. `DiffusionPipelineConfig` defaults to 512x512, 28 steps,
  guidance 3.5.
- **`MoePrefillPipeline` is a state machine** over two buffers
  (`BufferRole::{ComputeActive, TransferActive, Ready}`): `prime()` then
  `step_and_swap()` (or `execute_pipelined(compute_fn, dma_fn)`) keeps layer l+1 DMA
  overlapped with layer l compute. Never mark a buffer `Ready` while a transfer or
  compute on it is in flight, and keep the two roles alternating.
- **Errors** are `grim_core::Result`; a pipeline must surface model/IO failure, never
  panic.
- **Determinism.** Where randomness is involved (`DiffusionPipeline::generate`) the
  seed is an explicit argument; do not rely on ambient RNG.

# Work Guidance

- Run the pipeline tests on CPU:
  `cargo test -p grim-engine --no-default-features --test audio_pipeline_tests --test
  diffusion_pipeline_tests`.
- `moe_prefill_pipeline` has inline unit tests (`#[cfg(test)]` in the file), so they
  run as part of `cargo test -p grim-engine --lib --no-default-features`.
- GPU-specific behavior belongs to the model/backend crates' tests, not here; keep
  these pipelines device-agnostic and thin.

# Verification

- Ran 2026-12-20 in this session (CPU, `--no-default-features`):
  `audio_pipeline_tests` 1 passed (~4 s); `diffusion_pipeline_tests` 1 passed (~32 s).
- The MoE prefill pipeline's inline tests passed as part of the grim-engine lib run
  (164 passed, 3 ignored) recorded in `../TLDR.md`.
- No GPU-device run of these pipelines is recorded here.

# Child TLDR Index

No child TLDRs.
