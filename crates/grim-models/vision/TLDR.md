# Purpose

`grim-models-vision` (workspace member `crates/grim-models/vision`) holds grim's vision and
text-encoder architectures: ViT (`Vit`), BERT-style bidirectional encoder (`Bert`),
Muse-Glimmer temporal-patch ViT (`GlimmerVision`), the Qwen3-VL clip/`mmproj` tower
(`qwen3vl_clip`), and Qwen4 image geometry helpers (`qwen4_preprocess`). It turns images
(or text, for BERT) into sequence embeddings for downstream multimodal models.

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
  - Trigger: changing encoder math, tensor layouts, or model configs.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix; pin it with a test first.
- Numerical parity work
  - Source: `rust-ml-llm-debugging`
  - Trigger: the Qwen3-VL / llama.cpp parity or real-checkpoint tests.

# Local Contracts

- Dependencies: `grim-tensor`, `grim-nn`, `grim-core`, `grim-backend-cpu`, `grim-format`,
  `thiserror`, `serde_json`, and `image` (PNG/JPEG only); dev-dep `miniz_oxide`.
  `default = []` - there are no crate features.
- `Bert`, `GlimmerVision`, and `Vit` implement `grim_core::model::Encoder` (plus `Model` /
  `ModelConfig`); architecture-specific behavior stays in this crate, not in `grim-core`
  or `grim-nn`.
- `qwen3vl_clip` is a self-contained Qwen3-VL `mmproj` tower, not an `Encoder`: geometry
  comes from the checkpoint's GGUF metadata, never literals; only the `qwen3vl_merger`
  projector is served; `spatial_merge_size` must be 2; DeepStack checkpoints are refused
  by `ensure_supported`.
- Vision M-RoPE uses freq base 10000, four sections (t, h, w, e), half-split pairing, and
  a theta reset per section - not the text tower's 10,000,000.
- The clip forward adds the patch bias after the spatial merge, and runs the learned
  position table through the same merge chain as the patch input.
- `qwen4_preprocess::smart_resize` rounds both image sides to `patch_size * merge_size`
  multiples inside a pixel budget; the chat template reserves one token per merged 2x2
  block.
- Weights load through `TensorProvider` / `WeightSource`; the clip loader addresses tensor
  names verbatim (their embedded dots break `WeightSource::full_name`) and rejects
  degenerate payloads with `assert_non_degenerate`.

# Work Guidance

- Build: `cargo build -p grim-models-vision`.
- Test: `cargo test -p grim-models-vision --no-fail-fast`; narrow with
  `--test qwen3vl_clip_forward`, `--test qwen3vl_clip_load`, `--test qwen3vl_mrope`.
- Real checkpoint (927 MB `models/qwen38-27b/mmproj-F16.gguf`, minutes-slow CPU forward):
  `cargo test -p grim-models-vision --release --test qwen3vl_clip_real_forward -- --ignored --nocapture`.
- llama.cpp parity (needs an oracle dump and a probe image):
  `GRIM_QWEN3VL_ORACLE=<oracle.bin> GRIM_QWEN3VL_IMAGE=<probe.png> cargo test -p grim-models-vision --test qwen3vl_parity -- --ignored --nocapture`.
- Checkpoint- and oracle-dependent tests panic when their input is absent; they never
  pass by skipping.

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `cargo test -p grim-models-vision --no-fail-fast`
  is green - 86 passed, 0 failed, 5 ignored. The ignored tests are all
  checkpoint/oracle-gated: 1 in `qwen3vl_clip_load`, 2 in `qwen3vl_clip_real_forward`,
  2 in `qwen3vl_parity`.
- Those 5 ignored tests were not run in this session; they require
  `models/qwen38-27b/mmproj-F16.gguf` and a llama.cpp oracle dump respectively.

# Child TLDR Index

src/qwen3vl_clip/
    Purpose: Qwen3-VL mmproj clip tower - metadata config, weight loading, vision M-RoPE, CPU reference forward
    TLDR: src/qwen3vl_clip/TLDR.md
