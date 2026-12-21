# Purpose

`grim-garage` ("Grim's Garage") is grim's local-first training dashboard and web
application: an axum HTTP server plus browser UI that discovers local models/datasets,
launches and monitors fine-tuning jobs, streams training metrics over SSE, and serves
chat, diffusion, audio, and diagnostics endpoints. It is the orchestration/UI layer -
tensor computation is delegated to `grim-engine`, `grim-autograd`, `grim-nn`, and the
backends. The binary is `grim-garage` (`src/main.rs`), default bind `127.0.0.1:8741`.

# Ownership

Default: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer/Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../../TLDR.md`); the baseline always stays:
`verification-before-completion`, `honesty`, `requirements-clarity`.

- Rust web service work
  - Source: `rust`, `rust-axum`
  - Trigger: router/handler, job registry, backend-selection, or UI-state changes.
- Test work
  - Source: `rust-testing`
  - Trigger: adding or fixing tests in `tests/` or `#[cfg(test)]` modules.
- Route or path-input changes
  - Source: `security-review`
  - Trigger: new endpoints, or anything that turns request strings into filesystem paths.

# Local Contracts

- **Loopback by default.** `--bind` / `GRIM_GARAGE_BIND_ADDR` default to `127.0.0.1:8741`
  (clap attribute in `src/main.rs`, pinned by unit tests). A non-loopback bind logs a
  warning because the training-control write endpoints are unauthenticated. Keep the
  default loopback; never expose them silently.
- **Path containment.** User-supplied model/dataset/resume/adapter paths go through
  `discovery::resolve_under` against discovery roots (or `validate_job_path` /
  `prevent_path_traversal` for ids) before any file access. Do not read arbitrary paths.
- **Bounded request bodies.** The router applies
  `DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES)` (64 MiB).
- **Route surface.** `/api/*` JSON, `/sse/metrics/{id}` SSE, `/healthz`, `/`, and a static
  catch-all. Unknown `api/...` paths return 404 - they never fall back to `index.html`.
- **Job registry limits.** `JobRegistry::new` reads `GRIM_MAX_CONCURRENT_JOBS`
  (default 4) and `GRIM_MAX_RETAINED_JOBS` (default 100); metrics fan out on a 1024-deep
  broadcast channel. `/api/train/start` returns 429 past the concurrency cap.
- **Read/write split.** `ui_state::DisplayState` is the read-side store; the `Poller`
  refreshes it every 5 s; `view_model::ViewModel` is the pure projection served at
  `GET /api/view-model`.
- **Backend selection.** Chain is ROCm -> CUDA -> Vulkan -> Metal -> CPU
  (`backend::select_backend`). An explicit `preferred_backend` is honored when live,
  otherwise the chain continues; CPU is the terminal fallback.
- **Embedded UI.** `routes::WebAssets` is `rust_embed` over the crate-root `web/` folder;
  MIME type is chosen by extension, and unknown non-API paths fall back to `index.html`.
- **Inherited gates.** Edition 2024, MSRV 1.86.0, workspace lints deny warnings.

# Work Guidance

- Build: `cargo build -p grim-garage`.
- Run: `cargo run -p grim-garage --bin grim-garage -- --bind 127.0.0.1:8741`.
- Backend selection arms: add `--features gpu-selection` (CUDA/Vulkan/Metal).
- Test: `cargo test -p grim-garage --no-fail-fast`; narrow with `--test backend_selection`,
  `--test integration`, `--test poller`, `--test view_model`, or
  `--test web_routes_integration`.
- When touching `routes.rs`, preserve the loopback default and the path-containment gates.

# Verification

- `cargo build -p grim-garage`
- `cargo test -p grim-garage --no-fail-fast`
- `cargo fmt --all -- --check`; clippy is run with `-D warnings` per workspace policy.
- Evidence status (2026-12-20, rustc/cargo 1.98.0):
  `cargo test -p grim-garage --no-fail-fast` exited 0 - integration 45 passed
  (1 ignored), poller 6, view_model 12, web_routes_integration 10, doc-tests 0.

# Child TLDR Index

src/ui_state/
    Purpose: Read-side display state, HTTP client, and the 5 s poller
    TLDR: src/ui_state/TLDR.md

src/view_model/
    Purpose: Deterministic DisplayState -> UI projection (ViewModel, forms, panels)
    TLDR: src/view_model/TLDR.md

src/web/
    Purpose: Browser dashboard assets, docs pages, vendored KaTeX
    TLDR: src/web/TLDR.md
