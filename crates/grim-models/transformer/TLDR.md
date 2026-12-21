# Purpose

`grim-models-transformer` (directory `crates/grim-models/transformer`) is grim's transformer
model family: the baseline dense Llama/Mistral-style `CausalLm` plus shared block, attention,
MoE, MLA, linear-attention, multimodal and MTP machinery for over 130 concrete architecture
modules. It exists so `grim-engine` can load and run transformer checkpoints through one
`grim-core` trait family while architecture quirks stay here. `grim-engine`, `grim-cli` and
`grim-server` depend on it (and `grim-engine` is a dev-dependency here: the M2 oracle loads
real checkpoints through the engine's GGUF loader). Scale: ~128k lines of Rust in a flat
`src/` (160 `.rs` files, no subdirectories), ~43k lines of tests.

Architecture inventory (representative; `src/lib.rs` is the authoritative export list and
132 files contain `impl CausalLm for`):

- Dense/Llama-shaped: `Llama` (`model.rs`) on `LlamaBlock` (`block.rs`), Gemma/2/3n/4,
  Qwen/Qwen3, GPT-2/J/NeoX, Falcon, Bloom, OLMo/2, Phi2, MPT, CommandR, DBRX, Granite, MiniCPM,
  Exaone, and more consolidated through `llama_shaped.rs`.
- MoE: DeepSeek/2/32/4/2ocr, Kimi K3, GLM4-MoE family, Qwen2-MoE/3-MoE/3.5-MoE/3.8-Flash-Next,
  Dots1/Dots3-Note, Granite-MoE, Hunyuan-MoE, Bailing-MoE/2/3, MiniMax M2/M3, Llama4,
  Solar-Open2, Xing40, AfMoe.
- Hybrid/linear attention: LFM2 (ShortConv + GDL/GRAVE), Qwen3.5 (SSM + GQA), Qwen3.8-Flash-
  Next (GDN + QSA + PLE), Falcon-H1, Granite-MoE-Hybrid, Nemotron-H-MoE, Kimi Linear,
  DeltaNetBase, Solar-Open2 (GQA/KDA). Attention forms span GQA/MHA, MLA (`mla_common.rs`),
  sliding-window, sparse QSA and paged/quantized KV.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev` currently
  acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via pull
  requests.

# Skills

Inherit the root chain (`../../../TLDR.md`); this crate narrows it by task:

- Model architecture work - Source: `rust`, `rust-patterns`, `rust-testing`; Trigger: model, block, config or loader changes.
- GPU / device paths - Source: `rust-gpu`, `grim-kernel`, `rocm-hip`, `rocm-kernels`, `benchmarking`; Trigger: decode graph, fused kernels, perf claims.
- Speculative decoding / MTP - Source: `grim-mtp`, `mtp-tuning`; Trigger: nextn heads, draft/verify.
- GDN / linear attention - Source: `gdl-grave-linear-attention`; Trigger: GDL/GDN/KDA math.
- Baseline (always) - Source: `verification-before-completion`, `honesty`, `requirements-clarity`; Trigger: every task.

# Local Contracts

- **Trait family is `grim-core`'s.** Each architecture implements `Model` + `ModelConfig` and
  `CausalLm` (`new_session` creates the session; `forward` returns logits). Capability traits
  only when real: `MultimodalCausalLm` (MuseGlimmer), `EncoderDecoderLm` (T5),
  `MtpDepthProvider` (`native_mtp`). Do not invent a parallel trait for something
  `grim-core` covers.
- **Weights come through `WeightSource`.** Loaders take `&grim_nn::WeightSource<'_>` (a
  `grim_tensor::TensorProvider` view); raw GGUF/safetensors containers are `grim-format`'s
  job - no loader parses file bytes itself.
- **Respect the surrounding layers.** No KV page or prefix-tree allocation (`grim-memory`),
  no sampling or scheduling (`grim-core`, `grim-scheduler`). Hybrid/recurrent models (GDN,
  SSM, short-conv) must report `has_recurrent_state()` truthfully so radix reuse is blocked
  unless recurrent checkpoints are restored.
- **Every `src/*.rs` is declared.** `tests/model_module_structure.rs` fails on orphans. Known
  uncompiled modules sit in `KNOWN_ORPHANS` with a reason and the superseding loader path; a
  module forwarding to an inner `Llama` must be in `ALLOWED_PASSTHROUGHS` with a llama.cpp
  citation and the features it drops.
- **Llama-shaped architectures are table entries.** If the reference has exactly Llama's
  tensor set, no router, no sliding window and only RMS norm, add it to `LLAMA_SHAPED`
  (`llama_shaped.rs`); `tests/llama_shaped_table.rs` checks both directions.
- **MTP depth ceiling.** `native_mtp::MTP_MAX_DRAFT_DEPTH = 4` is hard - no checkpoint, env
  var or config may raise it; `predict_mtp_tokens_after_forward` must not run a second trunk
  forward.
- **GDL eligibility is per architecture.** `gdl_eligibility()` admits only LFM2-native layers
  and DeltaNet-shaped KDA legs (`solar_open2`, `delta-net-base`); SSM and MLA/sparse
  architectures are ineligible, everything else is ineligible-softmax. Softmax weights, MLA
  latents or SSM state must never route into a GDL recurrence.
- **Decode-graph gate.** `decode_graph_active(device)` is ROCm-only, opt-out via
  `GRIM_DECODE_GRAPH=0/false/off`; the ShortConv step keeps a separate opt-in gate
  (default-on regressed gfx1201 greedy decode, bisected 2026-09-16).
- **Shared and workspace rules.** Quant formats/codecs come from `grim-quant`/`grim-format`,
  never forked. Edition 2024, MSRV 1.86.0, `[lints] workspace = true` - warnings are errors.

# Work Guidance

- Check/build: `cargo check -p grim-models-transformer --lib`; `cargo build -p grim-models-transformer`.
- Suite: `cargo test -p grim-models-transformer --no-fail-fast`; narrow with `--test <target>` or `--lib <name>`.
- GPU tests are opt-in: `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --release
  --test <target> -- --nocapture` (`GRIM_RUN_GPU_TESTS`/`GRIM_RUN_GPU_TEST` also accepted).
- Structural gates: `cargo test -p grim-models-transformer --test model_module_structure
  --test llama_shaped_table --test roundtrip_lint`.

Adding a model:

1. Confirm the arch string (GGUF `general.architecture` / HF `model_type`) and add or reuse
   the `ModelArchitecture` variant in `crates/grim-core/src/architecture.rs`.
2. Implement `src/<arch>.rs`: a `ModelConfig` config type, the model struct, `WeightSource`
   loaders, and `Model` + `CausalLm`. Reuse `block.rs`, `moe_block.rs`, `shared_attention.rs`,
   `shared_moe.rs` or `mla_common.rs` instead of copying a forward.
3. Declare `pub mod <arch>;` and re-export public types in `src/lib.rs`.
4. Add the loader arm in `crates/grim-engine/src/model_loader.rs` (it matches on
   `ModelArchitecture`) and classify the support tier there if experimental.
5. Add parity/structural tests under `tests/`, and update this TLDR if a contract changed.

Debugging:

- Localize arithmetic bugs with a per-layer reference built from the block's own weights and llama.cpp line citations (pattern: `tests/qwen35_layer_reference.rs`); whole-model "gibberish" runs cannot say which layer is wrong.
- Escape hatches: `GRIM_DECODE_GRAPH=0`, `GRIM_FUSED_QKV=0`, `GRIM_FUSED_ADD_NORM=0`, `GRIM_FUSED_ATTN_O=0`, `GRIM_MOE_CHARON=0`. `GRIM_D2D_TRACE=1` traces why a D2D decode path declined; `GRIM_FLASH_PROFILE=1` enables the Qwen3.8-Flash-Next stage/D2H probe.
- `README.md` documents only the Qwen3.8-Flash-Next API; `src/lib.rs` is the real export index.

# Verification

Evidence from this session (2026-12-20, workspace checkout):

- `cargo metadata --no-deps --format-version 1` exits 0 (35 packages; `grim-models-transformer`
  is a member); `cargo check -p grim-models-transformer --lib` succeeds.
- `cargo test -p grim-models-transformer --test model_module_structure`: 4/4 pass.
- `cargo test -p grim-models-transformer --test llama_shaped_table`: 6/7 pass; `no_undeclared_file_outside_the_three_lists` currently fails because `mtp_pos_log_tests` is in `src/` but not recognized as declared (declared only as `#[cfg(test)] mod`).
- `cargo test -p grim-models-transformer --test roundtrip_lint`: currently fails `roundtrip_budget_not_exceeded` for `qwen4exp_flash_next`, `qwen4exp_moe_device`, `shared_moe`, `qwen35`, `decode_graph`, `inkling2_loop` (counts above recorded baselines).

Not run here: the full crate suite and GPU parity tests (need a ROCm device and
`GRIM_GPU_TEST=1`). Do not claim them green without a fresh run and recorded output.

# Child TLDR Index

No child TLDRs.
