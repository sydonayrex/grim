# Purpose

`grim-core` is the shared abstraction layer of the grim runtime. It defines the
model-facing trait family (`Model`, `CausalLm`, `Encoder`, `DiffusionModel`, ...), the
per-request `Session`, the `KvCache` and `Sampler` contracts, the single error type, the
architecture/hyperparameter metadata tables, memory-certificate and admission math,
small-M dispatch policy, the resolved graph-capture policy, object-safe ownership
transfer, model catalog/download helpers, canonical path resolution and `RuntimeEnv`
configuration. It is a library only; concrete models, backends, the scheduler and the
engine all build on it.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root Skill chain (`../../TLDR.md`). Narrow it here to:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any change to this crate.
- Public trait / shared type design
  - Source: `rust-api-design`
  - Trigger: adding or changing a trait, method signature, or shared type that every
    model, backend or service must implement.
- Test authoring
  - Source: `rust-testing`
  - Trigger: adding unit or integration tests for trait contracts.

# Local Contracts

- **Toolchain.** Inherits the root contract: edition 2024, MSRV 1.86.0, and
  `[workspace.lints]` denies warnings (`unsafe_op_in_unsafe_fn`, `unused_*`,
  `dead_code`, naming). Fix warnings; an `#[allow]` must be local and justified.
- **Trait home, not implementation.** `src/model.rs` defines the trait family;
  concrete architectures and configs live in `grim-models/*`. `config.rs` ships only
  `GenericModelConfig` / `InlineConfig` helpers - do not add built-in model configs here.
- **Capability traits are authoritative.** `ModalityHint` is only a serving-layer
  routing hint; never gate behavior on it when a capability trait (`CausalLm`,
  `Encoder`, ...) answers the question.
- **`SessionT` stays object-safe and model-agnostic.** Models get `&mut dyn SessionT`;
  per-model state goes through the `Any` slots (`model_state`, `spec_state`) and
  `RecurrentHooks`, never a model-specific session type. New trait methods need default
  implementations so existing implementors stay source-compatible.
- **Ownership transfer is typed.** `any::IntoAny` (a supertrait of `Model`) moves a
  `Box<dyn Trait>` into `Box<dyn Any>` so the concrete type is recovered with
  `into_any().downcast::<T>()`; never round-trip through `Box::into_raw`/`Box::from_raw`.
- **Graph policy is one resolved decision.** `graph_policy::GraphPolicy::resolve` is a
  pure table over `ModelGraphCapability` (what the model can capture: driver/verify/block)
  and `GraphEnv` (the five legacy switches, polarity-normalized plus the placement bit).
  The legacy switches are parsed only in `GraphEnv::read`, which warns once per explicitly
  set switch; `GRIM_FLASH_DECODE_GRAPH` is an inner GDN arm, not a policy class.
  `status_line()` is the `[graph] status=... reason=...` diagnostic; `require` (via
  `with_require`) makes an unavailable graph an error instead of an eager fallback.
  `driver_graph_supported(arch)` is deliberately narrow: it answers only for the Qwen4
  family (`ModelArchitecture::Qwen38FlashNext`), so `false` means "keep the existing
  per-model resolution", never "disable the driver graph". Capture placement is off by
  default (`GRIM_INKLING2_CAPTURE_PLACEMENT`, opt-in this phase).
- **`KvCache` is a contract here, an implementation elsewhere.** `grim-memory` owns the
  paged store; this crate ships only the trait plus `MockKvCache` for tests. Speculative
  contract: `tentative_append(n)` makes slots visible, `commit(accepted_len)` folds the
  accepted prefix, `rollback_to(len)` discards the tail. Paged extensions
  (`append_kv_layer`, `block_table`, `paged_kv_handles`, `block_table_gpu_handle`,
  `hydrate_seeded_prefix`) default to no-op/`None` so non-paged caches remain valid.
- **Greedy is `temperature == 0.0`.** `SamplingParams` is the canonical request-level
  sampling config; `Sampler::sample(logits, history)` is history-aware. Speculative
  verification must see the same params and token history as the sampler (mirrored on
  the session), or MTP-on and MTP-off outputs diverge.
- **One error type.** `Error` (thiserror) + `Result` alias; `TensorError` re-exports
  `grim_tensor::Error`. Add a variant for a new failure class instead of stringly typing.
- **Metadata tables are shared.** `ModelArchitecture` + `TensorNamingRegistry` (GGUF
  names) and `ArchHyperparameters` + `HyperparameterExtractor` over `MetadataLookup`
  are the single source of truth; model crates must not fork name/geometry tables.
- **Config precedence.** `grim.toml` (`GRIM_CONFIG`, then `./grim.toml`, then
  `~/.grim/grim.toml`) is read first, `GRIM_*` env overrides second, defaults last;
  `RuntimeEnv` records the source per key. `resolve_bind` defaults to `127.0.0.1:11434`.
- **small-M layering.** `resolve_layered`: family seed < `grim.toml [small_m]` <
  the on-disk autotune sidecar (`*.small_m.json`) < `GRIM_*` env.
- **Admission math is a contract.** `MemoryCertificate::certify` with `BoundaryVector`
  is what the engine's admission gate calls. Host allowance is the minimum of cgroup
  v2 hard room (when limited) and `/proc/meminfo` `MemAvailable`, and the authority
  grade records what was measured: `HardEnforced` for cgroup, `PhysicalCapacity` for
  meminfo only, `SampledAudit` when neither is available.
- **Paths are canonical.** `grim_models_dir()` and friends honor `GRIM_*_DIR`, then
  system paths, then `~/.grim`; every crate must agree on them.
- **Does not belong here:** backend ops (`grim-backend-*`), layers (`grim-nn`),
  architectures (`grim-models/*`), queue policy (`grim-scheduler`), orchestration
  (`grim-engine`), HTTP serving (`grim-server`).

# Work Guidance

- Build: `cargo build -p grim-core`; test: `cargo test -p grim-core --no-fail-fast`.
- CI-style lint: `cargo clippy -p grim-core --lib --no-default-features -- -D warnings`.
- A trait change is a workspace-wide change: find implementors
  (`rg "impl CausalLm for|impl KvCache for|impl SessionT for" crates`) and build the
  dependents (`cargo build -p grim-scheduler -p grim-engine`) before claiming success.
- Unit tests live inline per module; `tests/` holds integration tests for config
  overlay, norm naming/kind, metadata key prefixes and Qwen3.5 KDA geometry from GGUF.
- Env-mutating tests serialize on a mutex; follow that pattern rather than assuming
  single-threaded test execution.

# Verification

- Ran 2026-12-20 in this session (rustc 1.98.0, CPU):
  `cargo test -p grim-core --no-default-features --tests` - lib 103 passed;
  `gen_config_overlay` 4, `layer_out_norm` 3, `metadata_key_prefixes` 3,
  `norm_bias_names` 4, `norm_kind_by_architecture` 3,
  `qwen35_kda_geometry_from_gguf` 2 - all passed, 0 failed.
- CI (`.github/workflows/ci.yml`) runs the clippy command above and
  `cargo test -p grim-core`.
- Not covered by the CPU run: behavior on real ROCm/CUDA/Metal devices.

# Child TLDR Index

No child TLDRs.
