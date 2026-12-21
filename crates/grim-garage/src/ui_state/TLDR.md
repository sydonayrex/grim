# Purpose

Read-side UI state plus the machinery that keeps it current: `UiAppState` (serializable
snapshot of models, datasets, devices, jobs, training config, selections, live metrics),
`DisplayState` (mutex-guarded store the web UI reads), `GarageClient` (HTTP fetcher over
tokio TCP), and `Poller` (the 5 s background refresh task).

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer/Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain; the baseline (`verification-before-completion`, `honesty`,
`requirements-clarity`) always applies.

- Rust library work
  - Source: `rust`
  - Trigger: any change to state, client, or poller code.
- Test work
  - Source: `rust-testing`
  - Trigger: new or fixed unit/integration tests for this module.

# Local Contracts

- **Single writer, `&mut` API.** `DisplayState` mutators take `&mut self`; readers use
  `snapshot()` (a clone of `UiAppState`) or the `&` accessors. The host holds it behind
  `Arc<tokio::sync::Mutex<_>>`.
- **Wholesale job replace.** `set_jobs` replaces the job map and prunes `live_metrics` for
  ids no longer present; `upsert_job` inserts or replaces one entry.
- **Best-effort polling.** `poll_fetch` fetches models, datasets, devices, and jobs
  sequentially with no lock held across awaits. `merge_fetch` applies each successful
  endpoint independently and returns `PollError::AllFailed(labels)` if every endpoint
  failed, `Partial(labels)` if some did, `Ok(())` otherwise. Endpoint labels are
  `["models", "datasets", "devices", "jobs"]` (`POLL_ENDPOINT_COUNT = 4`).
- **Poller loop.** Default interval 5 s, per-round fetch timeout 800 ms, immediate initial
  refresh; a timeout becomes `PollFetch::new_failures()`. `abort()` is idempotent and
  `Drop` aborts the background task.
- **Wire normalization.** `normalize_wire_status` lowercases status at this seam;
  `JobSummaryDto -> UiJob` is the single wire-to-UI mapping (training-mode display names
  such as `"LoRA"`, `"QLoRA"`, `"SOUL EATER"`).
- **No HTTP crate.** `GarageClient` speaks HTTP/1.1 over `tokio::net::TcpStream` and
  parses JSON envelopes itself; keep it dependency-light.

# Work Guidance

- Unit tests: `cargo test -p grim-garage ui_state`.
- Integration tests: `cargo test -p grim-garage --test poller`.
- `Poller::with_interval` / `with_fetch_timeout` exist for tests - keep the production
  defaults at 5 s / 800 ms.

# Verification

- `cargo test -p grim-garage --test poller`
- `cargo test -p grim-garage ui_state`
- Evidence status (2026-12-20, rustc/cargo 1.98.0): the crate-wide
  `cargo test -p grim-garage --no-fail-fast` exited 0, including `tests/poller.rs`
  (6 passed) and the module unit tests.

# Child TLDR Index

No child TLDRs.
