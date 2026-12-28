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

- Maintained by the grim development team.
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
- **Nextn chain scalars ride pinned cells (D2D-first, 2026-12-23).** `NextnDecodeGraph`
  owns `pinned_pos`/`pinned_tot`/`pinned_tok` pinned cells; per-step scalars are
  written host-side and async-copied same-stream BEFORE the graph replay (never
  blocking `hipMemcpy` from stack locals; never freed before the Drop device sync).
  The draft token argmax runs INSIDE the captured graph tail
  (`grim_argmax_f32_u32_single_block`) — no per-step D2D clone or eager argmax.
- **Prefill fused gate/up is rows-parameterized.** `launch_fused_gate_up_q4k_rows`
  serves rows > 1 (opt-in `GRIM_Q4K_FUSED_GATEUP`); rows == 1 decode is unchanged and
  must stay byte-identical. The M>1 arm has no A/B record yet.
- **Decode-graph gate.** `decode_graph_active(device)` is ROCm-only, opt-out via
  `GRIM_DECODE_GRAPH=0/false/off`; the ShortConv step keeps a separate opt-in gate
  (default-on regressed gfx1201 greedy decode, bisected 2026-09-16). The graph switches
  themselves are resolved by `grim_core::graph_policy`: `decode_graph_m2_enabled` latches
  `GraphEnv::from_env().m2`, the Qwen4 GDN fast-decode arm reads `.flash`, and Inkling2
  capture placement is the `GRIM_INKLING2_CAPTURE_PLACEMENT` policy bit (off by default).
- **Qwen4 whole-step driver graph.** `DecodeGraphModel for Qwen38FlashNext` (in
  `decode_graph.rs`) is the driver arm: `get_or_create_decode_graph` refuses before
  pinning VRAM (`qwen4_step_refusal` -> `WholeStepRefusal`: no-rocm-device,
  host-qsa-selection, host-ple-injection, warmup-state-advance) and otherwise calls
  `FullDecodeGraph::new_qwen4` with a `Qwen4GraphGeometry` built purely by
  `qwen4_graph_geometry` (layers, hidden, heads, conv widths, PLE layers, max_ctx, rows
  clamped to `MAX_ROWS`; the base pool supplies driver I/O and the Qwen4 arm owns the
  KV/GDN/PLE state). Capture body: `forward_into_decode_graph` / `replay_into_decode_graph`.
  While the driver captures, inner block/tail/GDN graphs stand down (nested-graph rule,
  `block_graph_allowed`). The eager KV seeding hook is still empty - the arenas stay in
  the session - so an eager fallback always has intact state.
- **Qwen4 device-first QSA contract (2026-12-27).** `qsa_device_gather_enabled()`,
  `qsa_device_select_enabled()` and `qsa_device_pool_enabled()` are default ON;
  `0` / `false` / `off` / `no` (trimmed, case-insensitive) are the explicit
  opt-outs. The T8 `QsaIndexerPool` keeps raw indexer keys on device, device
  top-k select and `launch_ghost_raven_qsa_gather_attend_k8v4_devidx` keep
  selected K/V on device, and persistent scratch is pre-grown to the full K8V4
  arena capacity so graph replay does no host sync or device allocation. Host
  paths (`GRIM_QSA_HOST_FALLBACK=1|true|on`, `GRIM_QSA_DEVICE_GATHER=0`,
  `GRIM_QSA_DEVICE_SELECT=0`, `GRIM_QSA_DEVICE_POOL=0`,
  `GRIM_QSA_BOUNDS_CHECK=set`) remain A/B/debug switches; `qwen4_step_refusal`
  (`WholeStepRefusal`) and the Qwen4 MTP fixed-shape verify graph fail closed on
  those triggers (no silent host substitution inside a captured graph).
- **QSA 2048 graph cliff removed.** Host QSA selection's blocking readback
  forced `qsa_graph_len_ok` to refuse capture at `indexer_top_k` (2048).
  With device selection default-on, `qsa_graph_len_ok` requires only
  `len + max(seq_len, 1) < cap`; the `indexer_top_k` limit returns when
  `GRIM_QSA_DEVICE_SELECT=0`. Arena capacity still bounds capture because the
  captured kernels index a fixed-capacity K8V4 arena.
- **Qwen4 MTP default-on and verify capture.** `GRIM_FLASH_MTP` is the
  default-on kill switch for `Qwen4MtpProvider` (`0` / `false` / `off` disables);
  depth is decided at load (`GRIM_MTP_DEPTH` / `GRIM_MTP_DRAFT_ITERS`, default
  2, clamped to `MTP_MAX_DRAFT_DEPTH = 4`) and `GRIM_MTP_MIN_CONF` (default
  `0.65`) always emits the first draft row. The fixed-shape `M=2` / `M=3` MTP
  verify graph with device rollback is opt-in via
  `GRIM_MTP_VERIFY_GRAPH=1|true|on` (default off; `GraphEnv::mtp_verify` itself
  is opt-out for the generic M2 graph) and fails closed on host-QSA or
  verify-seed errors. The older `native_mtp::flash_mtp_enabled()` head-load
  probe keeps its `1|true` (or `GRIM_MTP=1|true|on`) polarity.
- **Qwen4 expert formats and heat residency.** `grim convert` /
  `grim oxidizer convert --qwen4-expert-format {q3k|iq4nl}` pins
  `blk.<0..=40>.ffn_{gate,up,down}_exps.weight` to `Q3_K` / `IQ4_NL`, the
  formats served by `GRIM_QWEN4_GHOST_RAVEN` (default on; `0|false|off` falls
  back to the dot4 mirror arm) and `GRIM_QWEN4_PAIR=1` (GhostCrow fused
  gate+up). `GRIM_QWEN4_HEAT` (default on; `0|false|off|no` opts out) records
  decaying route heat for hot-expert promotion
  (`GRIM_QWEN4_HEAT_PROMOTE_EVERY=32`, `GRIM_MOE_CACHE_CAP=8`);
  `GRIM_QWEN4_FUSED_NORM=1` opts into `grim_ghost_raven_rmsnorm_q8_1` on
  `rows <= 8` windows.
- **Rowwise arms are an ablation knob.** `GRIM_KDA_ROWWISE_ATTN=1|on|true` (opt-in,
  batch >= 2 only) runs per-row M=1 GEMV paths for FFN, fused QKV and the attention
  q/k/v arms instead of the batched M-row GEMMs; the batched kernels sum in a
  different order, which is the residual M-row variance the soak sees. It is a
  diagnostic ablation, not a production default; `[rowwise-graph]` lines trace each arm.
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
- Escape hatches: `GRIM_DECODE_GRAPH=0`, `GRIM_FUSED_QKV=0`, `GRIM_FUSED_ADD_NORM=0`, `GRIM_FUSED_ATTN_O=0`, `GRIM_MOE_CHARON=0`; Qwen4 defaults: `GRIM_FLASH_MTP=0`, `GRIM_QSA_DEVICE_GATHER=0`, `GRIM_QSA_DEVICE_SELECT=0`, `GRIM_QSA_DEVICE_POOL=0`, `GRIM_QWEN4_GHOST_RAVEN=0`, `GRIM_QWEN4_HEAT=0`. `GRIM_MTP_VERIFY_GRAPH=1` arms the fixed-shape MTP verify graph. `GRIM_D2D_TRACE=1` traces why a D2D decode path declined; `GRIM_FLASH_PROFILE=1` enables the Qwen3.8-Flash-Next stage/D2H probe.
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
