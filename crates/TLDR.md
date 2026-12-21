# Purpose

`crates/` holds every Cargo package of the grim workspace. Each direct child with a
`Cargo.toml` is a workspace member listed in the root `Cargo.toml`; `grim-models/` is a
container for five model-family crates. This document is the workspace index and the
parent contract for every crate TLDR below it.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`. Each crate TLDR names any narrower owner.

# Skills

Inherit the root Skill chain (`../../TLDR.md`). Crate TLDRs narrow it further; they may
add skills but may not drop the baseline (`verification-before-completion`, `honesty`,
`requirements-clarity`) or a mandatory category trigger.

# Local Contracts

- **Membership is explicit.** A crate directory is only part of the build if it is in
  `[workspace].members` in the root `Cargo.toml`. Shared third-party versions belong in
  `[workspace.dependencies]`; internal path dependencies are declared there too and
  referenced as `{ workspace = true }`.
- **One crate, one concern.** A crate's `README.md` states its scope; its `TLDR.md` states
  its binding contracts. Keep both current - README for humans, TLDR for agents.
- **Layering is a dependency graph, not a suggestion.** Foundation crates must not depend
  on backends or services; backends depend on foundation; models on foundation +
  backends; runtime on all of it; services on runtime. A new dependency that points
  "upward" in the layer stack needs an explicit justification in the crate TLDR.
- **Backend crates implement shared traits.** Every backend implements the `grim-tensor`
  trait family for its device; a backend must not invent a parallel public API for an op
  that the trait already covers.
- **Model crates implement shared traits.** `grim-models/*` implement the `grim-core`
  Model trait family; architecture-specific behavior stays in the model crate, not in
  `grim-core` or `grim-nn`.
- **Tests live with their crate.** Unit tests in `src` (or `src/<module>_tests`), integration
  tests in `tests/`, benchmarks in `benches/`. Cross-backend conformance belongs in
  `grim-backend-tests`.

# Work Guidance

- Find a crate: `ls crates` then read the crate's `TLDR.md` (and `README.md` for prose).
- Add a crate: create `crates/<name>/` with `Cargo.toml`, register it in the root
  `[workspace].members` and (if shared) `[workspace.dependencies]`, add `src/lib.rs` or
  `src/main.rs`, a `README.md`, and a `TLDR.md` following the standard structure.
- Change one crate: read `TLDR.md` (root) -> this file -> `crates/<name>/TLDR.md` ->
  any `src/` subtree TLDR, then build/test that crate.
- Cross-crate change: list the affected crates first, then run
  `cargo build -p <each>` and the affected test targets; a workspace-wide
  `cargo test --workspace` is the final gate, not the first step.

# Verification

- Manifest sanity: `cargo metadata --no-deps --format-version 1` (fails on a broken
  member list or duplicate package names).
- Per crate: `cargo build -p <crate>` and `cargo test -p <crate> --no-fail-fast`.
- Workspace: `cargo test --workspace` and `cargo fmt --all -- --check`.
- TLDR self-check: every crate directory listed below has a `TLDR.md`; every entry in a
  Child TLDR Index resolves to an existing file.

# Child TLDR Index

Foundation layer:

grim-tensor/
    Purpose: Tensor, DType, Shape, Device abstractions
    TLDR: grim-tensor/TLDR.md
grim-graph/
    Purpose: Computation graph representation and optimization passes
    TLDR: grim-graph/TLDR.md
grim-quant/
    Purpose: Quantization schemes, codecs and kernels
    TLDR: grim-quant/TLDR.md
grim-format/
    Purpose: GGUF / safetensors / .grim / AWQ container I/O
    TLDR: grim-format/TLDR.md

Backend layer:

grim-backend-cpu/
    Purpose: Reference CPU backend (SIMD + scalar fallback)
    TLDR: grim-backend-cpu/TLDR.md
grim-backend-rocm/
    Purpose: Primary GPU backend - ROCm/HIP kernels and device
    TLDR: grim-backend-rocm/TLDR.md
grim-backend-cuda/
    Purpose: CUDA compatibility backend
    TLDR: grim-backend-cuda/TLDR.md
grim-backend-vulkan/
    Purpose: Vulkan compute backend (SPIR-V pipelines)
    TLDR: grim-backend-vulkan/TLDR.md
grim-backend-metal/
    Purpose: Apple Metal compatibility backend (MSL)
    TLDR: grim-backend-metal/TLDR.md
grim-backend-tests/
    Purpose: Cross-backend conformance test suite
    TLDR: grim-backend-tests/TLDR.md
grim-cl-hip/
    Purpose: Grim fork of the cubecl-hip HIP runtime
    TLDR: grim-cl-hip/TLDR.md
grim-hip-sys/
    Purpose: Vendored HIP FFI bindings
    TLDR: grim-hip-sys/TLDR.md

Model layer:

grim-nn/
    Purpose: NN modules, VarBuilder-style weight loading, expert banks
    TLDR: grim-nn/TLDR.md
grim-models/
    Purpose: Container for the five model-family crates
    TLDR: grim-models/TLDR.md
grim-models/transformer/
    Purpose: Dense transformer family and concrete LLM architectures
    TLDR: grim-models/transformer/TLDR.md
grim-models/mamba/
    Purpose: Mamba/SSM model family
    TLDR: grim-models/mamba/TLDR.md
grim-models/vision/
    Purpose: ViT/CLIP vision encoders
    TLDR: grim-models/vision/TLDR.md
grim-models/audio/
    Purpose: Whisper-style audio encoder-decoder
    TLDR: grim-models/audio/TLDR.md
grim-models/diffusion/
    Purpose: UNet + diffusion schedulers
    TLDR: grim-models/diffusion/TLDR.md

Runtime layer:

grim-core/
    Purpose: Model/Session/KV/sampler traits and error types
    TLDR: grim-core/TLDR.md
grim-engine/
    Purpose: Inference orchestrator wiring scheduler, memory, models
    TLDR: grim-engine/TLDR.md
grim-scheduler/
    Purpose: Continuous-batching scheduler with admission control
    TLDR: grim-scheduler/TLDR.md
grim-memory/
    Purpose: Paged KV cache, prefix cache, SSM state pool
    TLDR: grim-memory/TLDR.md
grim-kvquant/
    Purpose: Runtime KV cache compression/quantization
    TLDR: grim-kvquant/TLDR.md
grim-kvtransport/
    Purpose: Tiered KV transport GPU -> RAM -> NVMe
    TLDR: grim-kvtransport/TLDR.md
grim-speculative/
    Purpose: Speculative decoding and MTP
    TLDR: grim-speculative/TLDR.md
grim-autograd/
    Purpose: Adapter-only reverse-mode autograd (LoRA/QLoRA)
    TLDR: grim-autograd/TLDR.md
grim-constrain/
    Purpose: Grammar / JSON-schema constrained decoding
    TLDR: grim-constrain/TLDR.md
grim-loops/
    Purpose: Recurrent-depth looping retrofit for transformers
    TLDR: grim-loops/TLDR.md
grim-compress/
    Purpose: Prompt compression (TextRank/TF-IDF/novelty)
    TLDR: grim-compress/TLDR.md

Service layer:

grim-server/
    Purpose: HTTP API - OpenAI/Ollama compatible endpoints
    TLDR: grim-server/TLDR.md
grim-cli/
    Purpose: CLI binary - serve, run, bench, convert, train, oxidizer, TUI, ACP, agent
    TLDR: grim-cli/TLDR.md
grim-agent/
    Purpose: Agent harness - runtime loop, tools, MCP, permissions
    TLDR: grim-agent/TLDR.md
grim-garage/
    Purpose: Training dashboard web app
    TLDR: grim-garage/TLDR.md
grim-disagg/
    Purpose: Prefill/decode disaggregation layer
    TLDR: grim-disagg/TLDR.md
grim-plugin/
    Purpose: WASM / dynamic-library plugin runtime
    TLDR: grim-plugin/TLDR.md
