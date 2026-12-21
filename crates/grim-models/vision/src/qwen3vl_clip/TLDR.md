# Purpose

`qwen3vl_clip` implements the Qwen3-VL vision tower that ships as a separate `mmproj` GGUF
beside the text model: geometry parsed from checkpoint metadata (`config`), weight loading
with a degeneracy gate (`weights`), vision M-RoPE (`mrope`), and a scalar-f32 CPU reference
forward (`forward`). It is the parity oracle for the device path and for differential
tests against llama.cpp; the spec is
`old/repo/llama.cpp-master/tools/mtmd/models/qwen3vl.cpp`, and each module cites the lines
it implements.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- No narrower owner is declared in this subtree.

# Skills

Inherit the vision chain (`../TLDR.md`) and the root; keep the baseline.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any change under this module.
- Model architecture work
  - Source: `rust-ml-llm-architecture`
  - Trigger: changing the forward op order, rope, merge, or merger math.
- Numerical debugging
  - Source: `rust-ml-llm-debugging`
  - Trigger: chasing a shape or parity mismatch.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix.

# Local Contracts

- Public surface (`mod.rs`): `Qwen3VlClipConfig`, `ROPE_FREQ_BASE`, `MropeCache`,
  `MropeParams`, `assert_non_degenerate`, `Qwen3VlBlock`, `Qwen3VlClip`. The `config`,
  `forward`, `mrope`, and `weights` modules are private.
- Config provenance: `from_provider` requires `general.architecture=clip`,
  `general.type=mmproj`, and `clip.projector_type=qwen3vl_merger`; `from_metadata` takes a
  key-lookup closure (testable without the 927 MB file); `from_hf` parses a HF
  `vision_config`. Missing or malformed keys are errors naming the key - never defaults.
- Config refusals: zero `spatial_merge_size` or `patch_size`,
  `embedding_length % num_heads != 0`, `image_size % patch_size != 0`, normalisation that
  is not 3 channels or has a zero `image_std`, a non-bool DeepStack flag, and
  `spatial_merge_size != 2`. `ensure_supported` refuses DeepStack checkpoints because
  they widen the projector output to `projection_dim * (1 + n_deepstack)`.
- Geometry is derived, not stored: `patches_per_side`, `n_patches`, `head_dim`,
  `merger_in`, `merged_tokens`.
- Loading: `load` is `load_on(..., Device::Cpu)`; `ensure_supported` runs before any
  tensor is read. Tensor names come from the file and are used verbatim (their dots break
  `WeightSource::full_name`), decoded through the shared `WeightSource` materialiser.
  `v.patch_embd.weight` and `.weight.1` are summed into one kernel; there is no `mm.1`
  (the merger is `mm.0` then `mm.2`).
- Every loaded weight passes `assert_non_degenerate`: empty or variance <= 1e-12 is an
  error, because shape agreement is not evidence the bytes arrived.
- Forward (`forward_cpu`): `pixels` is `[in_channels, h, w]` row-major and `h`/`w` must be
  whole multiples of `patch_size * spatial_merge_size`; output is
  `[merged_tokens, projection_dim]`. Op order: conv patch-embed, spatial merge, patch
  bias, merged position embedding, pre-norm blocks with bidirectional attention (no
  causal mask), post LayerNorm, merger. It is LayerNorm (not RMSNorm) and tanh-GELU (not
  SwiGLU). Weights are `[in, out]`, so `linear` uses the transposed convention.
- M-RoPE: half-split (NeoX) pairing over the full head, four sections t/h/w/e with theta
  reset at each section boundary, one `[t,h,w,e]` id per pre-merge patch row
  (`MropeParams::is_valid` requires `head_dim >= 2 * num_sections`). Position ids are
  `[y, x, y, x]`, so t == w and h == e.
- `ROPE_FREQ_BASE` is 10000.0 - not the text tower's 10,000,000.
- The `spatial_merge` doc comment states the permutation is not yet verified against
  llama.cpp; the ignored `qwen3vl_parity` differential test is the intended gate.

# Work Guidance

- Module tests: `cargo test -p grim-models-vision --test qwen3vl_clip_forward`,
  `--test qwen3vl_clip_load`, `--test qwen3vl_mrope`; `config`/`forward` unit tests run
  under `cargo test -p grim-models-vision --lib`.
- Real tower (requires `models/qwen38-27b/mmproj-F16.gguf`; release build,
  `--test-threads=1`, minutes):
  `cargo test -p grim-models-vision --release --test qwen3vl_clip_real_forward -- --ignored --nocapture`.
- Differential parity (requires `GRIM_QWEN3VL_ORACLE` and `GRIM_QWEN3VL_IMAGE`):
  `cargo test -p grim-models-vision --test qwen3vl_parity -- --ignored --nocapture`.
- When a shape is wrong, check the geometry helpers first: the config derives every
  dimension from metadata.

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `qwen3vl_clip_forward` 7 passed,
  `qwen3vl_clip_load` 10 passed + 1 ignored, `qwen3vl_mrope` 14 passed; config and forward
  unit tests are part of the crate's 42 passing lib tests.
- `qwen3vl_clip_real_forward` (2 tests) and `qwen3vl_parity` (2 tests) are ignored by
  default and were not run in this session. Real-checkpoint and oracle parity remain
  unverified here.

# Child TLDR Index

No child TLDRs.
