# Purpose

`src/routes/` holds grim-server's per-area axum handler modules. `src/lib.rs` owns the
route table (`build_router_with_auth`) and the shared `AppState`; each module here
implements the handlers and the request/response types for one endpoint family.
`mod.rs` declares exactly: `adapters`, `audio`, `catalog`, `completions`, `control`,
`embeddings`, `health`, `models`, `tokens`.

# Ownership

- Same as the crate (`../../TLDR.md`): grim development team (Multica squad `Dev Team`;
  `Senior Dev` reviewer / Git maintainer) in `sydonayrex/grim`.
- No narrower owner is declared for this subtree.

# Skills

Inherit the crate chain (`../../TLDR.md`); this subtree narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust service code
  - Source: `rust`, `rust-testing`
  - Trigger: any handler change.
- HTTP API contracts
  - Source: `api-design`
  - Trigger: changing a route's request/response shape or status codes.

# Local Contracts

- **Router wiring stays in `src/lib.rs`.** A module exposes handlers (mostly
  `*_route` functions) and types; adding an endpoint means adding the handler here and
  the path in `build_router_with_auth`.
- **Shared state.** Handlers take `State<Arc<AppState>>` (plus typed `Json`/`Path`
  extractors) and reach the engine through `AppState::lock_engine()` /
  `lock_tokenizer()`; these are poisoned-lock-tolerant mutex guards.
- **Module map.**
  - `adapters` - list/unload/load LoRA adapters (`LoadAdapterRequest`).
  - `audio` - speech, transcription, translation (`SpeechRequest`,
    `TranscriptionRequest`), backed by the `AUDIO_MODELS` registry.
  - `catalog` - `/api/tags`, get/delete a local model.
  - `completions` - crate-visible `text_completions_route` for `/v1/completions`.
  - `control` - pause/resume/cancel and the SSE stream state for
    `/v1/requests/:id/*`; stream state reports scheduler states
    `waiting`/`running`/`paused`/`swapped`.
  - `embeddings` - embeddings, score/rerank, prefix-cache reset
    (`EmbeddingRequest`, `ScoreRequest`).
  - `health` - `/health` and `/healthz` return `"OK"`; `/readyz` returns 503
    `not_ready` when no model is loaded, else 200 with the loaded model list.
  - `models` - register/load/unload, `/api/pull`, `/api/upload` (`LoadModelRequest`,
    `UnloadModelRequest`, `RegisterModelRequest`).
  - `tokens` - tokenize/detokenize (`TokenizeRequest`, `DetokenizeRequest`).
- **Error shape.** Handlers return the crate's `ErrorCode`-based
  `invalid_request_error` JSON bodies or `(StatusCode, Json<Value>)` error tuples;
  keep the wire shape stable for SDK compatibility.
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings.

# Work Guidance

- Build: `cargo build -p grim-server`
- Test: `cargo test -p grim-server --no-fail-fast`; `tests/l4_api_compat.rs` pins the
  wire shapes, `tests/server_e2e_integration.rs` exercises the server end to end.
- Change one area: edit the module, confirm its path in `src/lib.rs`, then run the
  affected integration test target.

# Verification

- `cargo build -p grim-server` - no build result is recorded in this document; run it.
- `cargo test -p grim-server --no-fail-fast` - no test result is recorded here; run it
  and report actual output.
- `cargo fmt --all -- --check` and clippy with `-D warnings` (root TLDR).

# Child TLDR Index

No child TLDRs.
