# Purpose

`grim-server` is grim's axum-based HTTP serving layer. It translates network payloads
into `grim-engine` requests and engine outcomes into JSON/SSE responses: OpenAI-compatible
chat, completions, embeddings, audio, and image endpoints; native grim REST shims under
`/api/*`; request control (pause/resume/cancel/stream state); model catalog,
load/unload/register; adapter management; tokenize/detokenize; prefix-cache reset;
score/rerank; health, readiness, and metrics; a gRPC placeholder route; and the built-in
dashboard. It also hosts the process-wide audio and diffusion model registries and the
tool-call parser. It executes no tensor logic itself.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim`. Default branch `main`; all work lands via pull requests.
- No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); this crate narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust service code
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate; API compatibility tests.
- HTTP API contracts
  - Source: `api-design`
  - Trigger: route, JSON schema, status code, or SSE changes.
- Request-input security
  - Source: `security-api-input-review`
  - Trigger: request parsing, auth, or body handling changes.

# Local Contracts

- **Route table.** `build_router` delegates to `build_router_with_auth` in `src/lib.rs`;
  that function is the single route table. Main paths: `GET /health`, `/healthz`,
  `/readyz`, `/status`, `/v1/status`, `/metrics`, `/v1/models`, `/v1/models/:model`,
  `/v1/requests/:id/stream`; `POST /v1/chat/completions`, `/v1/completions`,
  `/v1/models/load`, `/v1/models/register`, `/v1/models/unload`, `/v1/adapters/load`,
  `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/transcriptions`,
  `/v1/audio/translations`, `/v1/images/generations`, `/tokenize`, `/v1/tokenize`,
  `/detokenize`, `/v1/detokenize`, `/reset_prefix_cache`, `/v1/cache/clear`, `/v1/score`,
  `/v1/rerank`, `/v1/requests/:id/pause|resume|cancel`; `GET/POST /v1/adapters` and
  `GET /adapters`; `DELETE /v1/adapters/:name` and `/v1/models/:model`; `GET /grpc`;
  `POST /api/chat|generate|pull|upload` and `GET /api/tags`; `GET /`, `/logo.png`,
  `/api/stats`, `/scheduler`, `/api/scheduler`.
- **Auth.** When `GRIM_API_KEY` and/or comma-separated `GRIM_API_KEYS` provide keys,
  every path except `AUTH_EXEMPT_PATHS` (`/health`, `/healthz`, `/readyz`, `/metrics`)
  requires `Authorization: Bearer <key>`. Failures return 401 with
  `WWW-Authenticate: Bearer realm="grim"` and an `invalid_request_error` body with code
  `invalid_api_key`. An empty key list installs no auth layer.
- **Body limit.** Requests are capped at 10 MiB via `DefaultBodyLimit`.
- **Device sampling is view-tolerant (D2D-first, 2026-12-23).** `sample_on_device`
  extracts `(device_ptr, bytes)` via `storage_device_span` and calls
  `sample_logits_on_device_storage_at/_penalty_at` — it accepts plain `RocmStorage`
  AND the per-row `RocmStorageView`s the engine's batched graph lane emits. Do not
  route it through `as_rocm`: its strict downcast would silently degrade every
  view-backed token to the CPU sampler. The CPU fallback gates (constraints, min_p,
  `GRIM_CPU_SAMPLER`, non-ROCm) are unchanged.
- **Lifecycle.** `RequestCleanupGuard` lives inside the SSE stream state: on drop it calls
  `Engine::finish_request` exactly once and removes the request's cancel token, sampler
  params, host override, and history/session/turn-boundary entries. `LIVE_CLEANUP_GUARDS`
  counts live guards so tests can assert exactly-once cleanup.
- **Admission.** `AdmissionTicket` caps in-flight requests at `GRIM_MAX_QUEUE` (default
  64) and rejects with 503 `queue_full` (or `server_shutting_down`); non-streaming timeout
  is `GRIM_REQUEST_TIMEOUT_SECS` (default 300).
- **Cancellation.** `register_cancel_token` / `take_cancel_token` back
  `POST /v1/requests/:id/cancel`.
- **Error taxonomy.** `ErrorCode` is the stable, machine-actionable enum carried in
  `invalid_request_error` JSON bodies; do not renumber or repurpose codes.
- **Strict parsing.** `/v1/chat/completions` rejects unknown JSON keys with 400 instead of
  ignoring them.
- **Model resolution.** An installed local catalog match wins over a remote provider
  prefix; `is_local_catalog_model` / `is_remote_provider_model` decide routing.
- **Registries.** `AUDIO_MODELS` and `DIFFUSION_MODELS` are process-wide
  `LazyLock<Mutex<HashMap<String, Arc<dyn Model>>>>` with register/unregister helpers.
- **Features.** `default = []`; `constrained-gen` (grim-constrain), `prompt-compress`
  (grim-compress), `cuda`, `metal`, `vulkan`, `wasm-sandbox` (grim-plugin/wasm-sandbox).
  Without `wasm-sandbox` the WASM loader returns `Unimplemented`.
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings.

# Work Guidance

- Build: `cargo build -p grim-server`
- Test: `cargo test -p grim-server --no-fail-fast`
- Integration tests in `tests/`: `all_wired_integration`, `l4_api_compat`,
  `p1_1_model_register_e2e`, `server_e2e_integration`, `ws1_spec_adapt_e2e`,
  `ws3_agent_resume_e2e`.
- Run the server through the CLI: `cargo run -p grim-cli -- serve` (root TLDR).
- Adding an endpoint: write the handler (usually in `src/routes/`), wire the path in
  `build_router_with_auth`, and extend an API compatibility test.

# Verification

- `cargo build -p grim-server` - no build result is recorded in this document; run it.
- `cargo test -p grim-server --no-fail-fast` - no test result is recorded here; run it
  and report actual output.
- `grim-server` is in the CPU-safe crate list of the pre-release CI: `cargo fmt --all --
  --check` and clippy with `--lib --no-default-features -- -D warnings` (root TLDR).

# Child TLDR Index

src/routes/
    Purpose: Per-area axum handler modules wired by src/lib.rs
    TLDR: src/routes/TLDR.md
