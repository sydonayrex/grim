# Purpose

`grim-models/` is a container (no `Cargo.toml` of its own) for the five model-family
crates that implement grim's neural architectures on top of `grim-core` and `grim-nn`:
`transformer`, `mamba`, `vision`, `audio`, and `diffusion`. This document is the parent
contract for those crates.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`. Each model crate may declare a narrower
owner in its own TLDR.

# Skills

Inherit the root chain (`../../TLDR.md`). Model work should add, when installed:
`llm-training`/`ai-llm` for architecture work, `rust` for any source change, and the
`ponytail` family for coding, review, and audits. Never drop the baseline
(`verification-before-completion`, `honesty`, `requirements-clarity`).

# Local Contracts

- **One architecture family per crate.** A model crate implements the `grim-core` Model
  trait family for its architectures; cross-family logic belongs in `grim-nn` or
  `grim-core`, not copy-pasted between siblings.
- **Shared building blocks come from `grim-nn`.** Layers, RoPE, norms, embeddings and
  weight loading are not re-implemented locally.
- **Weights only through the loader.** Model code reads weights via
  `grim_nn::WeightSource`; no direct container parsing (that is `grim-format`).
- **Backend-agnostic.** Models call the `grim-tensor` abstractions; architecture code
  must not reach into a specific backend's internals.
- **Recurrent state is declared truthfully.** A model that keeps SSM/conv state must
  report it through the `grim-core` trait surface so the scheduler and KV memory
  account for it.
- **Add a model = add a crate-local module + registration.** Register the architecture
  in the crate's `lib.rs` export list (and its architecture table if one exists), then
  wire the engine-side loader in `grim-engine`.

# Work Guidance

- Per crate: `cargo test -p <package-name> --no-fail-fast`
  (`grim-models-transformer`, `grim-models-mamba`, `grim-models-vision`,
  `grim-models-audio`, `grim-models-diffusion`).
- GPU tests in the transformer crate are env-gated (`GRIM_GPU_TEST=1`) and need a ROCm
  device; a missing device must be reported as a skip, never a pass.
- Keep the crate's `README.md` for humans and `TLDR.md` for agents in sync with the
  code; fix the TLDR when a contract changes.

# Verification

- `cargo test -p grim-models-transformer -p grim-models-mamba -p grim-models-vision -p grim-models-audio -p grim-models-diffusion --no-fail-fast`
- `cargo metadata --no-deps --format-version 1` (all five crates resolve as workspace
  members)
- Evidence status: per-crate TLDRs record their own latest evidence; this container has
  none of its own. Do not claim a suite green without a recorded run.

# Child TLDR Index

transformer/
    Purpose: Dense transformer family and concrete LLM architectures (~128k lines)
    TLDR: transformer/TLDR.md
mamba/
    Purpose: Mamba/SSM family - selective scan and hybrid SSM+attention
    TLDR: mamba/TLDR.md
vision/
    Purpose: ViT/CLIP-style vision encoders
    TLDR: vision/TLDR.md
audio/
    Purpose: Whisper-style audio encoder-decoder
    TLDR: audio/TLDR.md
diffusion/
    Purpose: UNet + DDIM/Euler diffusion schedulers
    TLDR: diffusion/TLDR.md
