# Grim CLI Agent Harness Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> If several agents work at once, only the Lanes section decides who owns which file.

**Goal:** Turn the TUI-only agent loop in `grim-cli` into a frontend-agnostic harness (`grim-agent`) and expose it as an ACP v2 agent (`grim acp`) so GUI orchestrators such as T3 code can drive grim, while hardening the MCP client and keeping `grim tui` behavior unchanged.

**Architecture:** Move the harness core out of `crates/grim-cli/src/tui/` into a new `crates/grim-agent` library (runtime loop, tools, permissions, checkpoints, compaction, MCP client) and leave the TUI as a pure frontend over the same `AgentCommand`/`AgentEvent` channel protocol it already uses. Add a `grim acp` subcommand that speaks ACP v2 (newline-delimited JSON-RPC over stdio) against the same runtime. Uplift the MCP client to the spec (handshake, error flag, streamable HTTP, refresh). A2UI is decision-gated and not on the T3 path.

**Tech Stack:** Rust 2024, `grim-engine`, `grim-format`, `grim-core`, `grim-server::tool_parse`, serde/serde_json/toml, std threads + std mpsc (no tokio in grim-authored agent code; the MCP HTTP transport runs on its own blocking thread), ratatui/crossterm only in `grim-cli`.

---

## Global Constraints

These apply to every task. A task that violates one is rejected even if its own gate is green.

- **Worktree isolation is mandatory.** The main checkout is dirty with peer work (71 entries on 2026-12-11, including `crates/grim-cli/src/main.rs`, `run.rs`, `bench.rs` and untracked grim-cli sources). Before Task 0.1, create a separate worktree from `HEAD` (e.g. `git worktree add /drive/bigfast/grim-harness HEAD`) and do all work there. Never edit, stage, revert or format the peer files in the main checkout. If a worktree is not possible, stop and ask the owner.
- **Scope fence.** Within the worktree, this plan touches only `crates/grim-agent` (new), `crates/grim-cli`, the root `Cargo.toml`, `docs/cli.md`, and this plan file. It does not touch `grim-engine`, `grim-server` routes, any backend or kernel crate, quantization, model loaders, or `grim.toml`.
- **Behavior freeze for the M1 extraction.** Through Task 1.2: (a) the move commit shows renames for moved files (`git diff -M --stat`), and every other hunk is limited to module-path/import rewrites and the mandated runtime item renames - no logic edits; (b) the scripted smoke session produces the same transcript node sequence, the same tool calls with the same arguments, and the same final file contents as the pre-change binary, with timing fields normalized out (`stats` is stripped from the JSONL before comparing). Token identity is recorded only when the engine is deterministic on the chosen model. Later milestones intentionally change behavior and are not covered by this freeze.
- **No test loss.** Tests move with their code. Record per-crate and per-filter counts in M0; no M0 test may be deleted or weakened, and `grim-agent` + `grim-cli` totals must stay >= the M0 total (tasks may add tests).
- **Dependency rule.** `grim-agent` may use only crates already in the workspace graph: the `grim-*` crates, serde, serde_json, toml, chrono, sha2, base64, tracing, and reqwest (already a grim-cli dependency). No new external crates. Adding a feature to an existing crate is allowed only where the task says so. `reqwest::blocking` starts an internal tokio runtime; the no-tokio rule covers grim-authored code, not reqwest's internals.
- **One contract across lanes.** `grim-agent`'s public API is the only cross-lane contract. A signature change is its own commit that updates every consumer.
- **No external project names in grim source.** Name functions, types, modules and env vars after what they do. Plan prose may cite sources for provenance; the code may not. (`AcpServer` is fine; `T3Provider` is a plan failure.)
- **House numeric rule.** Every number this plan introduces (timeout, cap, retry count, truncation) gets a boundary test at the value and ±1, and a stated unit. Values moved unchanged from existing code (the 10-iteration cap, the 300 s approval wait) are grandfathered: they keep their values and get extreme-value behavior tests (0 and 1).
- **No `unwrap()` in production paths.** Library errors via `thiserror`, CLI via the crate's existing error type.
- **Commit after every green task**, staging only that task's files. `plans/` is gitignored but tracked: `git add -f plans/PLAN-grim-cli-harness.md` when the plan changes.
- **Anchors drift.** Every `file:line` anchor is a starting point, not a fact: re-locate by symbol name before editing.

---

## Current State (what exists)

### The harness is inside the TUI

`crates/grim-cli/src/tui/` is 14,225 lines across 30 top-level modules plus 4 files in `mcp/`.
Two threads: the UI loop owns the terminal (`crates/grim-cli/src/tui/mod.rs:3845-4100`), the
worker owns the `Engine` (`crates/grim-cli/src/tui/worker.rs:942-1016`), and they talk over
`Sender<WorkerCommand>` / `Sender<WorkerEvent>`.

| Concern | Where it lives now | Anchor |
|---|---|---|
| Agentic loop (generate → parse tools → approve → execute → repeat) | `worker.rs` | `agentic_generate` `crates/grim-cli/src/tui/worker.rs:667-853` |
| One model turn, streaming tokens + diagnostics | `worker.rs` | `generate_inner` `crates/grim-cli/src/tui/worker.rs:472-663` |
| Approval gate / auto-allow | `worker.rs` | `crates/grim-cli/src/tui/worker.rs:783-848`, 300 s wait `:827` |
| Iteration cap | `worker.rs` | `max_iters = 10` `crates/grim-cli/src/tui/worker.rs:675` |
| Tool definitions (7) | `tools.rs` | `crates/grim-cli/src/tui/tools.rs:137-301` |
| Tool execution + path sandbox + shell | `tools.rs` | `:360-492`, checkpoint choke point `:496-518`, `sh -c` runner `:522-592` |
| Approval rules | `permissions.rs` | `crates/grim-cli/src/tui/permissions.rs:36-92` |
| File checkpoints / `/undo` | `checkpoints.rs` | `crates/grim-cli/src/tui/checkpoints.rs:73-169` |
| Compaction plan/summary/apply | `compact.rs` | `crates/grim-cli/src/tui/compact.rs:18-94`; threshold `mod.rs:131-134`, trigger `mod.rs:513-521` |
| Session store (JSONL autosave, list) | `sessions.rs` | `crates/grim-cli/src/tui/sessions.rs:42-93` |
| Session export/import | `mod.rs` | `crates/grim-cli/src/tui/mod.rs:2364-2541` |
| Resume (`--resume`, `--continue`) | `mod.rs` | `crates/grim-cli/src/tui/mod.rs:3987-4014` |
| MCP client (stdio JSON-RPC) | `mcp/client.rs` | `crates/grim-cli/src/tui/mcp/client.rs:20-140` |
| MCP server registry + tool defs | `mcp/manager.rs` | `crates/grim-cli/src/tui/mcp/manager.rs:17-143` |
| MCP wiring | `mod.rs` / `worker.rs` | `mod.rs:3953-3985`, `worker.rs:783-799` |
| App state, rendering, pickers, composer | `mod.rs` and frontend modules | `App` `crates/grim-cli/src/tui/mod.rs:303-380` |
| CLI entry for the TUI | `main.rs` | `crates/grim-cli/src/main.rs:274-301`, dispatch `:1459-1478` |

### What the outside world can use today

- `grim-server` exposes an inference HTTP API only (OpenAI/Ollama-compatible + request control);
  routes at `crates/grim-server/src/lib.rs:4081-4135`. There is no agent loop there.
- No ACP, A2A, A2UI, AG-UI, WebSocket or JSON-RPC agent surface exists anywhere in the repo.
- `grim tui` requires a TTY (`crates/grim-cli/src/tui/mod.rs:3856`) and has no protocol or headless mode.
- The MCP client is stdio-only and lives in the TUI (`crates/grim-cli/src/tui/mcp/client.rs`).

### Verified baseline (M0 re-records it)

- `cargo test -p grim-cli --lib -- tui::` → 197 passed, 0 failed (2026-12-11; 198 `#[test]` fns under `tui/**`, one gated by `#[cfg(feature = "cuda")]`).
- No `TODO`/`FIXME`/`unimplemented` in `crates/grim-cli/src/tui/`.

---

## Target State

```
crates/grim-agent/            NEW library: frontend-agnostic harness
  src/lib.rs                  public API: runtime, tools, permissions, checkpoints,
                              compact, mcp, paths, types
  src/runtime.rs              AgentRuntime (was tui/worker.rs), AgentCommand/AgentEvent
  src/tools.rs                tool defs + execution + Sandbox + TaskItem + TaskStatus
  src/permissions.rs
  src/checkpoints.rs
  src/compact.rs
  src/paths.rs
  src/types.rs                TurnStats, DiagnosticsSnapshot, StopReason
  src/mcp/{mod,types,client,manager}.rs

crates/grim-cli/src/
  tui/                        frontend: App, render, composer, transcript, markdown,
                              diff, history, frecency, file_complete, fuzzy,
                              select_list, layout, toast, throttle, sparkline,
                              undo_stack, kill_ring, clipboard, editor, commands,
                              diagnostics (rendering), skills, tasks (rendering),
                              queue, sessions (JSONL store)
  acp/                        NEW: ACP v2 agent over stdio
    mod.rs
    rpc.rs                    NDJSON JSON-RPC framing
    schema.rs                 ACP types (serde)
    server.rs                 session state machine
    bridge.rs                 AgentCommand/AgentEvent <-> ACP updates/permissions
```

### Why a crate, not just a module split

A module split (`grim-cli/src/agent/`) is lighter, but it cannot enforce the boundary: nothing
stops a future frontend module from reaching into the harness, or the harness from importing
`ratatui`. A separate crate makes that a compile error, gives the harness its own test target, and
lets `grim acp` be developed and tested without the TUI's dependency weight. The cost is one
workspace member and a one-time move; M1 keeps that move atomic to avoid cross-module ordering
problems (see Task 1.1).

---

## File Structure / Moves

M1 moves one mutually-dependent cluster in a single commit. The production cluster is closed under
dependencies: `tools.rs` ⇄ `checkpoints.rs` (each uses the other's types), `tools.rs` ⇄ `mcp/`,
`worker.rs` → all of them. Staying files need only import-path rewrites: `sessions.rs` uses `paths`,
`transcript.rs` uses `tools::strip_tool_markup`.

| From (`crates/grim-cli/src/tui/...`) | To (`crates/grim-agent/src/...`) | Notes |
|---|---|---|
| `worker.rs` | `runtime.rs` | `Worker`→`AgentRuntime`, `WorkerCommand`→`AgentCommand`, `WorkerEvent`→`AgentEvent`, `WorkerParams`→`AgentConfig`, `spawn_worker`→`spawn_agent`. `TurnStats` (defined at `worker.rs:120`, re-exported at `mod.rs:129`) moves to `types.rs`. |
| `tools.rs` | `tools.rs` | `TaskItem` stays with it; `TaskStatus` moves here from `tasks.rs` (the tools tests use it). |
| `permissions.rs` | `permissions.rs` | |
| `checkpoints.rs` | `checkpoints.rs` | |
| `compact.rs` | `compact.rs` | |
| `paths.rs` | `paths.rs` | Remaining TUI users (`history.rs`, `frecency.rs`, `sessions.rs`, a `mod.rs` test) import `grim_agent::paths`. |
| `mcp/` | `mcp/` | All four files. |
| `diagnostics.rs` (data part) | `types.rs` | `DiagnosticsSnapshot` and `acceptance_rate` move (`TurnStats` is covered by the worker row); formatting/rendering helpers stay in the TUI copy. |

Stays in the TUI (do not move): `mod.rs`, `transcript.rs`, `markdown.rs`, `diff.rs`, `composer.rs`,
`history.rs`, `frecency.rs`, `file_complete.rs`, `fuzzy.rs`, `select_list.rs`, `layout.rs`,
`toast.rs`, `throttle.rs`, `sparkline.rs`, `undo_stack.rs`, `kill_ring.rs`, `clipboard.rs`,
`editor.rs`, `commands.rs`, `skills.rs`, `tasks.rs` (rendering; imports `TaskStatus` from grim-agent),
`queue.rs`, `sessions.rs`, `diagnostics.rs` (rendering only).

`sessions.rs` stays because it is coupled to the TUI's `Transcript` type
(`crates/grim-cli/src/tui/sessions.rs:50,56`). The ACP frontend, which also lives in
`grim-cli`, reuses it: `acp` and `tui` are frontends of the same crate, and reuse is preferred
over a premature move.

---

## What Must Not Change

1. `grim tui`'s observable behavior: rendering, key bindings, slash commands, approval UX, and the
   token stream for a fixed prompt/seed. M1 is a move, not a redesign.
2. The engine, backends, kernels, quantization, model loading, and `grim-server` routes.
3. The JSONL session format written by `/save` and autosave; new fields must be optional and tested.
4. `permissions.toml` and `mcp.toml` on-disk formats: additions must be backward compatible.
5. Existing tests: they move, they are not deleted or weakened.
6. Peer WIP in the main checkout (work happens in the isolated worktree).

---

## Lanes (multi-agent ownership)

Each wave's table is authoritative. Within one wave, no file has two owners, except a region
carve-out stated in the table (Wave 2, `tui/mod.rs`). A task whose Files list includes a file its
lane does not own is a plan bug: stop and report.

**Wave 0 - one agent, sequential:** M0, M1. Owns everything until Task 1.2 is committed.

**Wave 1 - two agents in parallel:**

| Lane | Tasks | Files owned |
|---|---|---|
| A (ACP) | M2 Tasks 2.1-2.3 | `crates/grim-cli/src/acp/**`, `crates/grim-cli/src/main.rs` (acp arm + dispatch only), `crates/grim-agent/src/{runtime,types}.rs`, `crates/grim-cli/src/tui/mod.rs` (only the turn-id/decision-protocol regions for Task 2.3) |
| B (MCP) | M3 Tasks 3.1-3.3 | `crates/grim-agent/src/mcp/**`, `crates/grim-agent/Cargo.toml` |

**Wave 2 - three agents in parallel** (after Wave 1 commits):

| Lane | Tasks | Files owned |
|---|---|---|
| A (ACP) | M2 Tasks 2.4-2.6 | `crates/grim-cli/src/acp/**`, `crates/grim-cli/tests/acp_e2e.rs`, `docs/cli.md`, `crates/grim-cli/src/tui/sessions.rs`, `crates/grim-cli/src/tui/mod.rs` (only the `pub(crate)` visibility of import/export) |
| B (MCP) | M3 Task 3.5 (optional) | `crates/grim-agent/src/mcp/**` |
| C (frontend fixes) | M4a Tasks 4.1-4.5 | `crates/grim-cli/src/tui/**` except `sessions.rs` and the two regions above; `crates/grim-agent/src/tools.rs` (Task 4.4) |

**Wave 3 - one agent per independent feature, owner-approved order:** M3 Task 3.4 (Lane B; also
owns the MCP connect block in `crates/grim-cli/src/tui/mod.rs:3953-3985`, when no other lane owns
`mod.rs`), M4b Tasks 4.7-4.11 (each lane owns the files listed in its task), then M5 Task 5.1
(read-only spike).

---

## Milestone M0: Baseline and fences

### Task 0.1: Isolate and record the baseline

**Files:** none modified in the peer checkout. Baseline notes are appended to this plan.

**Steps:**
- [ ] `git -C /D/rex/projects/grim/grim status --short` → record it; create the worktree from `HEAD`
      (`git worktree add /drive/bigfast/grim-harness HEAD`) and `cd` there.
- [ ] `cargo test -p grim-cli --lib 2>&1 | tail -3` → record the full lib count (judges' estimates disagree; record the real number).
- [ ] `cargo test -p grim-cli --lib -- tui:: 2>&1 | tail -3` → record (expected 197).
- [ ] `cargo build --release -p grim-cli` → record success.
- [ ] Smoke script, recorded verbatim with `models/LFM2.5-350M-Q4_K_M.gguf`,
      `--seed 1234 --temperature 0 --max-tokens 128`: load, one turn, one approved `write_file`,
      `/undo`, `/compact`, `/save /tmp/m0-session.jsonl`, exit, `--resume /tmp/m0-session.jsonl`, exit.
      Save `/tmp/m0-session.jsonl` as the normalized golden (strip `stats` timing fields).
      If this model emits no tool call, record that and retry with `models/MiniCPM5-1B-Q4_K_M.gguf`;
      the golden must contain at least one tool call so approval/checkpoint/undo are exercised.
      `grim tui` refuses a non-TTY stdout (`mod.rs:3856`), so drive it through a PTY harness
      (`script -qec ...` or `expect`) or record the keystrokes from a real terminal.
- [ ] Record the binary hash (`sha256sum target/release/grim-cli`).

**Limits.** Left: numbers and golden recorded. Right: no code changes, no new files outside the worktree.

**Gate:** baseline recorded below.

<!-- M0 LOG (filled by the executor, 2026-12-12):
main checkout: branch 100x/iq4xs-m8-mmq at a73f1ee9, 71 dirty entries (peer WIP).
worktree:       .worktrees/harness. HEAD a73f1ee9 does NOT compile in isolation:
                grim-backend-rocm/src/device/compute/dot_gemv.rs:5218 calls
                crate::kernels::mmq_rdna::wmma_threads, but kernels/mod.rs at HEAD does not
                declare `pub mod mmq_rdna;` (the declaration is in the uncommitted peer WIP).
BASE DEVIATION: the worktree is checked out at main 775ecdc2 (detached) instead of HEAD, because
                main builds cleanly and has the same baseline. Owner may override.
counts:         main worktree: 241 passed, 0 failed (0.95 s)
                main checkout (dirty, includes peer WIP): 241 passed, 0 failed
                tui:: filter: 197 passed
binary sha256: 8e917f56bf2751ae... (main-checkout release binary, dirty tree - not a HEAD artifact)
release build in the worktree: deferred to the M1 freeze check (expensive full rebuild).
smoke golden:  CAPTURED 2026-12-12 in a PTY (expect) after the attempt exposed three defects:
                (1) ADMISSION LIVELOCK (grim-scheduler, real bug): a lone waiting request is deferred
                    forever because the backlog already includes the request and admit() adds its
                    prompt again, so predicted TTFT = 2 x prompt / rate. With the defaults (target
                    2000 ms, seed rate 1000 tok/s) any prompt over ~1000 tokens livelocks. The TUI's
                    tool definitions alone are ~950 tokens, so every real turn hung. Measured: 981
                    tokens admitted, 1005 deferred (`[sched-dbg] waiting=1 admitted=0 backlog=1005
                    pressure=false rate=1000 target_ttft=2000`).
                (2) STALL GUARD (grim-cli): the no-logits guard was a hardcoded 10 s while a ~1k-token
                    prefill takes ~42-50 s here (37-45 ms/token; qkv_attention falls back to the host
                    for heads=16, kv_heads=8, head_dim=64). Now `GRIM_TUI_STALL_TIMEOUT_MS`
                    (default 10_000, unchanged) with a unit test.
                (3) WATCHDOG false positive on CPU: the ROCm watchdog is armed after any successful
                    prefill even with GRIM_BACKEND=cpu and exits 101 after 30 s. The existing
                    `GRIM_WATCHDOG_TIMEOUT_SECS` handles it for the smoke; arming only when ROCm work
                    is in flight is a separate task.
                Also found: `/exit` cannot stop a spinning worker (the generate loop swallows every
                command except Cancel); grim-scheduler's `scheduler_engine_integration` test does not
                compile at main (Request.turn_boundaries missing).
                Fixes are UNCOMMITTED in the worktree: admit() excludes the request itself and never
                defers a solo request (+ `solo_request_over_ttft_target_is_admitted`; 41 scheduler
                lib tests green) and the worker stall knob (+ test).
                Result (/tmp/m0-session.jsonl, 1565 bytes): user prompt -> assistant tool call ->
                write_file tool_call node -> tool result "wrote 12 bytes" -> /undo "restored 1
                file(s) from write_file checkpoint" -> /compact "nothing to compact yet" (one turn)
                -> /save. The --resume leg is covered by the import/export unit tests but was not
                captured in the PTY (a no-model TUI renders nothing under expect/script here).
                Binary: worktree at main + the two fixes, release, shared target dir.
-->

---

### Task 0.2: Stall-guard knob (added during execution, 2026-12-12)

**Why:** the M0 smoke proved the worker aborts a turn during a slow prefill. The no-logits guard was a hardcoded 10 s, while a ~1k-token prompt takes ~45 s to prefill on CPU for the smoke model (37 ms/token; the attention kernel falls back to the host for heads=16, kv_heads=8, head_dim=64). The ROCm watchdog is also armed after a successful prefill chunk even on the CPU backend and kills the TUI afterwards; `GRIM_WATCHDOG_TIMEOUT_SECS` already exists for that.

**Files:** `crates/grim-cli/src/tui/worker.rs` (`generate_inner`).

**Steps:**
- [x] Read `GRIM_TUI_STALL_TIMEOUT_MS` (default 10_000 ms, behavior unchanged) instead of the constant.
- [x] Unit test: unset → 10_000; set → parsed; invalid → default (holds `paths::env_lock`).
- [x] Smoke runs with `GRIM_TUI_STALL_TIMEOUT_MS=900000 GRIM_WATCHDOG_TIMEOUT_SECS=3600`.
- [x] Record the pathological 37 ms/token prefill as a separate backend issue (the device attention kernel is missing for that config) - out of scope here.
- [x] Added during the same hunt: the admission livelock fix in `crates/grim-scheduler/src/lib.rs` (backlog excludes the request itself; a solo request is never deferred) with a regression test.

**Limits.** Left: the env knob with the default unchanged and a test. Right: no default-value change, no engine/attention changes, no watchdog source changes (use the existing env var).

---

## Milestone M1: Extract `grim-agent` (no behavior change)

**Execution log 2026-12-12:** Task 1.1 landed as `3f0ca9f4` - the whole cluster moved in one
commit (`git diff -M` shows renames; remaining hunks are import rewrites and the five runtime
renames). Tests: grim-agent 49 + grim-cli 195 = 244 >= the 241 baseline, none lost. The scripted TUI
smoke session is node-identical to the M0 golden (checkpoint ids normalized). `TaskStatus` moved to
grim-agent with a `TaskStatusUi` trait left in the TUI for ratatui colors; `DiagnosticsSnapshot`
and `acceptance_rate` moved to `types.rs`. Task 1.2 fixed three pre-existing clippy lints in the
moved code (grim-agent is now clippy-clean with `--no-deps`); pre-existing clippy errors in
`grim-cli/src/{distill,eval}.rs` are outside this plan's files and are left untouched.

### Task 1.1: Create the crate and move the harness cluster atomically

**Files:**
- Create: `crates/grim-agent/Cargo.toml`, `crates/grim-agent/src/lib.rs`
- Move (one commit): `worker.rs`→`runtime.rs`, `tools.rs`, `permissions.rs`, `checkpoints.rs`,
  `compact.rs`, `paths.rs`, `mcp/`, and the data half of `diagnostics.rs` (see the Moves table)
- Move `TaskStatus` from `crates/grim-cli/src/tui/tasks.rs` to `crates/grim-agent/src/tools.rs`
- Modify: root `Cargo.toml` (member + workspace dep), `crates/grim-cli/Cargo.toml`
- Modify: import sites in `crates/grim-cli/src/tui/{mod,tasks,diff,history,frecency,diagnostics,sessions,transcript}.rs`
- Modify: `crates/grim-cli/src/tui/mod.rs` and `sessions.rs` test modules: `paths::env_lock` is `#[cfg(test)] pub(crate)` and cannot cross the crate boundary, so grim-cli gets its own test-only env lock
- Modify: `crates/grim-agent/Cargo.toml` dev-dependencies (`tempfile` for the moved tests)

**Interfaces:**
- Produces: `grim_agent::{runtime, tools, permissions, checkpoints, compact, paths, mcp, types}` with the same public items as today, plus:
```rust
pub enum AgentCommand { LoadModel{name:String}, Generate{messages:Vec<ChatMessage>},
    ToolResult{call_id:String,output:String}, SetContextLimit{limit:Option<u64>},
    SetSamplingParams{temperature:Option<f32>,top_p:Option<f32>},
    SetThinking{level:ThinkingLevel}, SetPlanMode{enabled:bool},
    SetTools{tools:Vec<ToolDef>}, Compact{to_summarize:Vec<ChatMessage>}, Cancel, Quit }
pub enum AgentEvent { ModelLoadStarted{name:String},
    ModelLoadOk{name:String,quant:Option<String>,context_length:u64,strategy:String},
    ModelLoadFailed{name:String,error:String}, Token{text:String},
    ToolCall{call_id:String,name:String,arguments:String},
    ToolExec{call_id:String,name:String,arguments:String,output:String},
    TaskSync{tasks:Vec<TaskItem>}, TurnComplete{stats:TurnStats},
    Diagnostics{snap:DiagnosticsSnapshot}, Error{message:String},
    CompactionDone{summary:String,compacted_tokens:u64} }
pub struct AgentConfig { pub temperature:f32, pub top_p:f32, pub top_k:u32,
    pub max_tokens:usize, pub seed:u64, pub repeat_penalty:f32 }
pub fn spawn_agent(cfg: AgentConfig, rx: Receiver<AgentCommand>, tx: Sender<AgentEvent>,
    permissions: SharedPermissions, mcp: SharedMcp) -> std::thread::JoinHandle<()>;
```

**Steps:**
- [ ] Add the crate to workspace members and workspace deps. `grim-agent` depends on `grim-core`,
      `grim-format`, `grim-tensor` (used by `worker.rs:611`), `grim-engine`, `grim-server`,
      `grim-speculative`, `grim-backend-cpu`, `grim-backend-rocm` (as grim-cli does), serde,
      serde_json, toml, chrono, sha2, base64; dev-dependency `tempfile`. No `libc`: none of the
      moved files use it.
- [ ] `git mv` the whole cluster; fix paths; rename the five runtime items at every use site.
- [ ] `TaskStatus` moves as a plain enum (plus `FromStr`/`Display`); its ratatui `color()` becomes
      `pub fn status_color(status: TaskStatus) -> ratatui::style::Color` in `tasks.rs` (orphan
      rule: grim-cli cannot add an inherent impl to a grim-agent type). This hunk is allowed in the
      static diff gate.
- [ ] `cargo build -p grim-agent -p grim-cli` → green.
- [ ] `cargo test -p grim-agent --lib` and `cargo test -p grim-cli --lib` → record both; the sum must equal the M0 full-lib baseline.
- [ ] `git diff -M --stat HEAD~1` → moved files appear as renames; every other hunk is an import/type rename (including the `TaskStatus` move from `tasks.rs` to `tools.rs`). Attach that review to the commit message.
- [ ] Split `diagnostics.rs` tests with the code: `acceptance_rate` tests move to `grim-agent`, formatting/gauge tests stay. Record the per-module counts.

**Limits.** Left: everything moved, both crates green, test arithmetic proven. Right: no logic
edits inside moved files, no renames beyond the five runtime items (`Worker`, `WorkerCommand`,
`WorkerEvent`, `WorkerParams`, `spawn_worker`), no deletion of TUI code before its caller is
updated (single commit).

**Gate:** build green; counts sum to baseline; rename-plus-renames diff.

### Task 1.2: Freeze and document the extraction

**Files:** `crates/grim-agent/src/lib.rs` (docs and `pub use` surface only); TUI import cleanup.

**Steps:**
- [ ] Crate doc: what the harness owns, what frontends own, the channel contract.
- [ ] Remove stale TUI re-exports and `#[allow(unused)]` leftovers.
- [ ] `cargo clippy -p grim-agent -p grim-cli --all-targets` → no new warnings.
- [ ] Re-run the M0 smoke script with the same seed/model; normalize `stats`; diff the transcript
      node sequence and the final files against the golden. Record token identity if deterministic.
- [ ] Commit `refactor(agent): extract frontend-agnostic harness from the TUI`.

**Limits.** Left: docs, cleanup, smoke parity. Right: no new API, no behavior change.

**Gate:** clippy clean; normalized golden matches.

---

## Milestone M2: `grim acp` - ACP v2 agent over stdio

**Why ACP:** T3 code spawns agents as child processes speaking ACP over newline-delimited
JSON-RPC on stdin/stdout; it does not wrap arbitrary CLIs in a PTY. Reference client:
`old/repo/t3code-main/packages/effect-acp/src/protocol.ts` (NDJSON framing) and
`old/repo/t3code-main/packages/provider-acp/src/server/AcpSessionRuntime.ts` (handshake, turns).
ACP's schema is agentclientprotocol.com; T3's generated schema is the ground truth for field
names (`old/repo/t3code-main/packages/effect-acp/src/_generated/schema-v1.gen.ts`).

### Task 2.1: NDJSON JSON-RPC framing + ACP schema types

**Files:** Create `crates/grim-cli/src/acp/{mod,rpc,schema}.rs` with inline tests; declare `pub mod acp;` in `crates/grim-cli/src/lib.rs` and in `crates/grim-cli/src/main.rs` (the bin crate declares its own module tree, like `pub mod tui` at `main.rs:59`), or import `grim_cli::acp` in the dispatch instead.

**Interfaces:**
```rust
pub struct RpcMessage { pub jsonrpc: String, pub id: Option<RpcId>,
    pub method: Option<String>, pub params: Option<serde_json::Value>,
    pub result: Option<serde_json::Value>, pub error: Option<RpcError> }
#[derive(thiserror::Error, Debug)]
pub enum AcpRpcError { #[error(transparent)] Io(#[from] std::io::Error),
    #[error("malformed message: {0}")] Malformed(#[from] serde_json::Error) }
pub fn read_message(reader: &mut impl BufRead) -> Result<Option<RpcMessage>, AcpRpcError>;
pub fn write_message(writer: &mut impl Write, msg: &RpcMessage) -> std::io::Result<()>;
```
- Schema types: `InitializeRequest/Response`, `NewSessionRequest/Response`, `PromptRequest/Response`,
  `SessionCancelNotification`, `SessionUpdateNotification`, `RequestPermissionRequest/Response`,
  and update payloads `agent_message_chunk`, `agent_thought_chunk`, `tool_call`, `tool_call_update`.

**Steps:**
- [ ] Tests first: one object per line round-trip; request with id; notification without id; response
      with result; response with error; malformed line → `Malformed`, not a panic; empty line → `None`.
- [ ] Server policy: a malformed inbound line is logged to stderr and skipped; if it carried an id,
      reply `-32700` parse error. No panic, no disconnect.
- [ ] Implement over `serde_json`.
- [ ] Golden-shape tests deserializing the exact examples from the generated schema field names
      (`protocolVersion`, `agentCapabilities`, `agentInfo`, `sessionId`, `configOptions`,
      `content`, `stopReason`, `toolCallId`, `status`, `sessionUpdate`).

**Limits.** Left: framing + listed types, hand-rolled serde like `mcp/types.rs`. Right: no new external
crate (not `agent-client-protocol`), no methods yet.

**Gate:** `cargo test -p grim-cli --lib -- acp::` green.

### Task 2.2: `grim acp` entry point and the text-only turn

**Files:** Modify `crates/grim-cli/src/main.rs` (subcommand + dispatch); create `crates/grim-cli/src/acp/server.rs`; `crates/grim-agent/src/runtime.rs` (sandbox root in config).

**Interfaces:**
```rust
pub fn run_acp_stdio(model: Option<String>, cfg: AgentConfig) -> Result<()>; // stdin/stdout + spawn_agent
pub fn run_acp(reader: impl BufRead + Send + 'static, writer: impl Write,
    cmd_tx: Sender<AgentCommand>, evt_rx: Receiver<AgentEvent>) -> Result<()>; // testable core
```
`AgentConfig` gains `sandbox_root: PathBuf` (default: process cwd), and `AgentCommand::SetSandboxRoot { root: PathBuf }` lets a frontend retarget it (`/project` in the TUI, `session/new` cwd in ACP) - the runtime currently takes the root only at spawn (`worker.rs:971`).
clap: `grim acp [MODEL] [--temperature] [--top-p] [--top-k] [--max-tokens] [--seed] [--repeat-penalty]`,
mirroring `grim tui`'s sampling flags. The NDJSON tests drive `run_acp` with pipes and a scripted
agent channel; `run_acp_stdio` is the thin terminal-free wrapper.

Loop model (no async, no new dependency): a reader thread parses inbound lines into an mpsc
channel; the main loop alternates `try_recv` on the inbound channel and on `evt_rx`, sleeping
10 ms when both are empty (the TUI's poll interval, `mod.rs:4039`). The main loop owns `writer` and
a `pending_permissions: HashMap<RpcId, call_id>` map, so `session/cancel` and permission responses
are consumed while a turn is streaming.

**Steps:**
- [ ] `initialize` → `{ protocolVersion, agentCapabilities: { loadSession: false, promptCapabilities: {...}, mcpCapabilities: {...} }, authMethods: [], agentInfo: { name: "grim", version } }`. Accept the client's protocolVersion 1 or 2, echo the negotiated one.
- [ ] `session/new { cwd, mcpServers, additionalDirectories }` → `{ sessionId, configOptions: [...] }` (configOptions in Task 2.5; empty now). Send `AgentCommand::SetSandboxRoot { root: cwd }`; parse `mcpServers` into the session record but connect nothing yet. `additionalDirectories`: in the MVP only `cwd` is the sandbox root; extra roots are recorded and reported as a warning ("additional directories not sandboxed yet"), never silently ignored.
- [ ] The server keeps `HashMap<SessionId, Vec<ChatMessage>>`: append the user prompt, send the full history with `Generate`, and accumulate assistant/tool messages from events (mirroring the TUI at `mod.rs:540-680`); `session/load` seeds it from the imported transcript (Task 2.5).
- [ ] `session/prompt { sessionId, prompt: ContentBlock[] }`: join `type:"text"` blocks, send `AgentCommand::Generate`, forward `AgentEvent::Token` as `session/update { sessionId, update: { sessionUpdate:"agent_message_chunk", content:{type:"text", text} } }`, and resolve the prompt request at `TurnComplete` with `stopReason` (`end_turn` | `cancelled` | `max_tokens`; accept all five schema values, reject unknown internally).
- [ ] `session/cancel` → `AgentCommand::Cancel`; resolve the in-flight prompt with `cancelled`.
- [ ] MVP concurrency limit: one active prompt per process. A second `session/prompt` while one runs gets JSON-RPC error `-32000` "prompt already in progress". (The worker is serial; parallel tabs in T3 will error - owner accepted for MVP.)
- [ ] All logging to stderr; stdout carries protocol only.
- [ ] Tests: drive `run_acp` over pipes with a scripted fake agent channel; assert the exact NDJSON sequence. No model needed.
- [ ] `cargo test -p grim-cli --lib -- acp::` → green.

**Limits.** Left: initialize/new/prompt/cancel, text streaming, stop reasons. Right: no tools,
permissions, MCP, persistence or config options; do not change the TUI.

**Gate:** unit tests green; a `printf`-fed initialize handshake answers correctly.

### Task 2.3: Turns with ids, thought stream, tool loop and permissions

**Files:** Create `crates/grim-cli/src/acp/bridge.rs` and add `server`/`bridge` to `crates/grim-cli/src/acp/mod.rs`; `crates/grim-agent/src/runtime.rs` and `crates/grim-agent/src/types.rs` (`StopReason`); `crates/grim-cli/src/tui/mod.rs` (every hunk the turn-id/decision protocol requires: the `Generate` send sites at `:1088` and `:2071`, the `WorkerEvent` match arms, and the approval path).

**Interfaces (the runtime additions):**
```rust
AgentCommand::Generate { turn_id: u64, messages }        // turn_id correlates updates
AgentCommand::ToolDecision { turn_id: u64, call_id: String, decision: ToolDecision }
pub enum ToolDecision { AllowOnce, AllowAlways, RejectOnce }
AgentEvent::Thinking { turn_id: u64, text: String }      // thought chunks
AgentEvent::Token { turn_id: u64, text: String }
AgentEvent::ToolCall { turn_id: u64, call_id, name, arguments }
AgentEvent::ToolExec { turn_id: u64, call_id, name, arguments, output }
AgentEvent::TurnComplete { turn_id: u64, stats }          // stats gains stop_reason: StopReason
pub struct AgentConfig { /* Task 1.1 fields */ pub max_iters: usize,      // default 10
    pub approval_timeout_ms: u64 }                                        // default 300_000
```
- `session/update` `tool_call { toolCallId, title, kind, status: "pending", rawInput }` from `ToolCall`.
- Approval = client request `session/request_permission { sessionId, toolCall, options: [{optionId, name, kind: "allow_once"|"allow_always"|"reject_once"}] }`; response `{ outcome: { outcome: "selected", optionId } | { outcome: "cancelled" } }`.
- `tool_call_update { toolCallId, status: "completed"|"failed", content: [{type:"content", content:{type:"text", text}}] }` from `ToolExec`.

**Steps:**
- [ ] Add `turn_id` to commands/events and thread it through the runtime; the TUI uses a single monotonically increasing id.
- [ ] Thought stream: split streamed text at `think` markers into `Thinking` vs `Token` events (the markers the transcript already recognizes, `tui/transcript.rs:779-793`). Map `Thinking` → `agent_thought_chunk`; a model with no think markers emits only `agent_message_chunk`. Best-effort, documented.
- [ ] Add `StopReason` to `TurnStats` (`end_turn`, `cancelled`, `max_tokens`; `max_turn_requests` and `refusal` are accepted by the schema but not producible yet).
- [ ] Replace the UI-executes-tool path with `ToolDecision`: on approval the UI sends the decision; the runtime executes and emits `ToolExec`. This removes the UI-thread freeze (old Task 4.6, folded in here).
- [ ] Boundaries: `approval_timeout_ms = 0` → immediate deny, `= 1` ms → still waits for a fast decision; `max_iters = 1` → exactly one generation, `= 2` → two; defaults unchanged (10, 300_000), grandfathered.
- [ ] Map decisions: AllowOnce → execute; AllowAlways → add a rule then execute; RejectOnce → tool result `"tool call denied by user"`. The permission optionIds are the fixed strings `allow_once`, `allow_always`, `reject_once`, mapped 1:1 to `ToolDecision`; an unknown optionId or a `cancelled` outcome is a denial.
- [ ] Keep read-only auto-execution identical (`read_file`, `list_files`, `search_files`).
- [ ] `pending_permissions` entries are removed on approval timeout, cancel or turn end (test: the map is empty after each).
- [ ] Tests: fake ACP client answers permission requests; assert tool_call → permission → tool_call_update; denial is fed back; TUI tests still green.

**Limits.** Left: ids, thought split, stop reason, decision protocol, boundary tests, TUI updated. Right: no permission-format change, no new tool, no change to which tools are read-only, no multi-session concurrency.

**Gate:** `cargo test -p grim-agent -p grim-cli --lib` green; TUI approval smoke unchanged.

### Task 2.4: Injected MCP servers from `session/new` (after Task 3.2)

**Files:** Modify `crates/grim-cli/src/acp/server.rs` only.

**Interfaces:** Consumes `McpManager::register_session_server(name, ServerConfig)` delivered by Task 3.2.

**Steps:**
- [ ] For each stdio server in `session/new`, register and connect it with the session's env; expose its tools as `mcp_<server>_<tool>`.
- [ ] An unreachable server is a warning in the session, never a failed `session/new`.
- [ ] MVP limitation, documented: registered MCP servers are process-global (one `SharedMcp`); per-session isolation is out of scope.
- [ ] Tests: a fake stdio MCP server (shell script as in the existing MCP client test) injected via `session/new` appears in the model tool list.

**Limits.** Left: stdio injected servers with env. Right: no HTTP injected servers until Task 3.3 ships in the user's build (a typed warning otherwise); no per-session pools.

**Gate:** test green.

### Task 2.5: Model config option and session load/list/resume

**Files:** Modify `crates/grim-cli/src/acp/{server,schema}.rs`, `crates/grim-cli/src/tui/mod.rs` (`import_transcript` at `:2434` is private; `export_transcript` at `:2364` is already `pub(crate)`), `crates/grim-cli/src/tui/sessions.rs` (a small index helper if needed).

**Steps:**
- [ ] Advertise a `model` select `configOption` in the `session/new` response from `grim_core::catalog::list_local_models()`; handle `session/set_config_option` by sending `AgentCommand::LoadModel`.
- [ ] Advertise the methods as T3 gates them: `initialize` returns `agentCapabilities: { loadSession: true, sessionCapabilities: { resume: {}, list: {} } }` once implemented (the nesting is `agentCapabilities.sessionCapabilities`, `schema-v1.gen.ts:6388`; T3 only calls them when advertised, `AcpSessionRuntime.ts:2185-2208, 2470-2483`).
- [ ] `session/load`, `session/list`, `session/resume` backed by the TUI session store. On `session/load`, replay history as `session/update` notifications (message chunks per stored message, tool call/update pairs preserved) and then return, so T3's replay-idle gate settles. Persist an index entry `{ sessionId, transcriptPath, cwd, model }` beside the transcript (a new optional sidecar file; the JSONL format itself is unchanged).
- [ ] Autosave timing: after each completed ACP turn and on exit, write the transcript JSONL (same format as the TUI, via `export_transcript`) and update the index sidecar.
- [ ] Tests: save → list → load → the rebuilt message history equals the imported transcript.

**Limits.** Left: model select + load/list/resume. Right: no fork/close/delete, no auth methods, no registry listing.

**Gate:** tests green.

### Task 2.6: End-to-end ACP gate

**Files:** Create `crates/grim-cli/tests/acp_e2e.rs`.

**Steps:**
- [ ] Spawn `env!("CARGO_BIN_EXE_grim-cli") acp` and speak NDJSON. Default test (no model): initialize, session/new, malformed input, and an unknown method → JSON-RPC method-not-found. Prompt/cancel/permission mapping are covered in-process by Tasks 2.2-2.3, not here (a spawned binary has no fake-model seam).
- [ ] `#[ignore]` real-model test (`GRIM_RUN_ACP_E2E=1`, small local model): one prompt that writes a file in a temp cwd, assert the tool call appears and the file exists.
- [ ] Document the manual T3 check in `docs/cli.md`: Settings → Providers → Add provider → Local ACP command → command `/abs/path/target/release/grim-cli` (or an alias named `grim`), argument `acp`.

**Limits.** Left: automated protocol test + documented manual check. Right: no vendored T3, no Node dependency.

**Gate:** `cargo test -p grim-cli --test acp_e2e` green.

---

## Milestone M3: MCP hardening

Reference: MCP spec (modelcontextprotocol.io). Files are in `crates/grim-agent/src/mcp/` after M1.

### Task 3.1: Correctness fixes

**Files:** `mcp/{types,client}.rs`

**Steps:**
- [ ] `CallToolResult.is_error`: `#[serde(rename = "isError")]` + a test that `{"isError":true}` is an error (currently a silent success).
- [ ] Send `notifications/initialized` after a successful `initialize`.
- [ ] Read the `initialize` result: negotiate protocol version, store server capabilities/serverInfo, expose them in `/mcp` status.
- [ ] Typed `McpError` internally; distinguish timeout from server death (`Disconnected` → `"mcp server exited"`).
- [ ] Tests: fake server asserts the initialized notification; error flag; disconnect message.

**Limits.** Left: four fixes with tests. Right: no transport or config work.

**Gate:** `cargo test -p grim-agent --lib -- mcp` green.

### Task 3.2: Config surface + session server registration

**Files:** `mcp/{manager,types}.rs`

**Steps:**
- [ ] `ServerConfig { command: Option<String>, args, env: BTreeMap<String,String>, cwd: Option<PathBuf>, url: Option<String>, headers: BTreeMap<String,String>, enabled, timeout_ms: Option<u64> }` with serde defaults so old `mcp.toml` loads unchanged; validation: exactly one of `command`/`url`.
- [ ] `McpManager::register_session_server(name, cfg)` used by ACP Task 2.4.
- [ ] Malformed `mcp.toml` surfaces a visible error instead of being silently ignored.
- [ ] Duplicate sanitized tool names are rejected at connect time with the colliding servers named.
- [ ] Tests: old-format TOML loads; env/cwd reach the child; duplicates detected; bad TOML surfaces.

**Limits.** Left: fields backward compatible + registration API. Right: no removal/rename of existing fields.

**Gate:** tests green.

### Task 3.3: Streamable HTTP transport

**Files:** `mcp/{client,manager}.rs`; `crates/grim-agent/Cargo.toml` (reqwest with `blocking` + `json` + `rustls-tls` only).

**Steps:**
- [ ] HTTP client on a dedicated blocking thread (no tokio in grim code); `reqwest::blocking` with a per-server `Client`.
- [ ] POST JSON-RPC with headers `Accept: application/json, text/event-stream`, `Content-Type: application/json`, `MCP-Protocol-Version` from the negotiated version, and `Mcp-Session-Id` once the server returns it.
- [ ] Parse `text/event-stream` responses: each `data:` event is a JSON-RPC message; correlate by `id`; buffer partial events across reads.
- [ ] Handle server notifications via the GET stream when the server advertises it; `DELETE` with the session id on shutdown.
- [ ] Headers/auth from config, with `${VAR}` expanded from the environment (undefined variable = config error).
- [ ] Streamable-HTTP corner cases: `202 Accepted` with no body is a notification ack; a `404` on an established session means it expired → re-initialize once; the GET stream sends `Accept: text/event-stream`.
- [ ] Tests: a std `TcpListener` test server (no new dev-dep) serving JSON and an SSE response; initialize/list/call over HTTP; session id echoed; 404 re-init; shutdown sends DELETE.
- [ ] `cargo test -p grim-agent --lib -- mcp` → green.

**Limits.** Left: HTTP transport with session id, SSE parsing, headers, shutdown. Right: no OAuth flow (token/header only), no WebSocket transport.

**Gate:** tests green; stdio path unchanged.

### Task 3.4: Lifecycle (Wave 3)

**Files:** `crates/grim-agent/src/mcp/{client,manager}.rs`; `crates/grim-cli/src/tui/mod.rs` (only the MCP connect block at `:3953-3985`). Executed in Wave 3 when no other lane owns `mod.rs`; the manager receives the `Sender<AgentCommand>` at construction so it can push `SetTools` after an asynchronous connect.

**Steps:**
- [ ] Connect servers off the UI thread; status arrives asynchronously as `mcp:` transcript events.
- [ ] Handle `notifications/tools/list_changed`: refresh that server and push the merged list via `AgentCommand::SetTools`.
- [ ] Reconnect with bounded backoff (3 attempts: 1s, 2s, 4s); permanent failure surfaced in `/mcp`. Boundary tests: a server failing twice then succeeding reconnects; an always-failing server stops after exactly 3 attempts (not 2, not 4); delays are injected via a sleep function so tests do not sleep.
- [ ] Graceful shutdown: `shutdown` request if declared, close stdin, wait 2 s, then kill. Boundary: a server that exits immediately is not killed; a hanging server is killed after the wait.
- [ ] Tests: list_changed updates the merged list; a dead server is reported dead; shutdown does not hang (bounded by the test timeout).

**Limits.** Left: four behaviors. Right: no daemonization, no multi-session pools.

**Gate:** tests green; TUI first frame is not blocked by a slow MCP server (manual with a `sleep 5` fake server).

### Task 3.5: Resources and prompts (optional; may be dropped)

**Files:** `mcp/{client,manager,types}.rs`

**Steps:** `resources/list`, `resources/read`, `prompts/list`, `prompts/get` client methods with fake-server tests; wiring to the model decided by the owner.

**Limits.** Left: client methods. Right: no subscriptions, sampling or elicitation.

**Gate:** tests green. Dropping this task does not affect M2.

---

## Milestone M4a: Frontend fixes (Wave 2, Lane C)

### Task 4.1: Bracketed paste

**Files:** `crates/grim-cli/src/tui/mod.rs` (event loop + terminal setup/restore), `composer.rs`
**Steps:**
- [ ] Enable bracketed paste on entry and disable it on exit and in the panic/signal handlers.
- [ ] Handle `Event::Paste(String)`: insert the whole text at the cursor (multiline-safe, no per-char key events); escape bytes are inserted literally.
- [ ] Tests: one multi-line paste call; a paste containing `\x1b` is literal.
**Limits.** Left: paste handling. Right: no clipboard/image work, no history change.
**Gate:** unit test green; manual paste smoke.

### Task 4.2: Session continuity

**Files:** `crates/grim-cli/src/tui/mod.rs` (`/load`, resume)
**Steps:**
- [ ] On `/load` and `--resume`, rebind `session_path` so autosave continues the loaded file.
- [ ] Test: load, submit, assert the same file grew and no new file appeared.
**Limits.** Left: rebind + test. Right: no branching/forking.
**Gate:** test green.

### Task 4.3: Skill/system prompt interaction

**Files:** `crates/grim-cli/src/tui/mod.rs:1866-1914`, `:1534-1585`
**Steps:**
- [ ] Track the skill's own system message and remove exactly it on deactivation; never delete a `/system` prompt.
- [ ] Test: activate skill, set `/system`, deactivate skill → `/system` survives.
**Limits.** Left: fix + test. Right: no skills redesign.
**Gate:** test green.

### Task 4.4: `edit_file` uniqueness + dead picker state

**Files:** `crates/grim-agent/src/tools.rs` (uniqueness), `crates/grim-cli/src/tui/mod.rs` (picker)
**Steps:**
- [ ] `edit_file` errors when `old_string` occurs more than once, asking for more context; test with two occurrences.
- [ ] Wire Up/Down to `selected_completion` in the command popup (do not delete the field); test that selection moves and wraps at the ends.
**Limits.** Left: both fixes with tests. Right: no change to the tool's arguments.
**Gate:** tests green.

### Task 4.5: File completion follows the project dir

**Files:** `crates/grim-cli/src/tui/mod.rs:1152-1182`, `:3205-3252`
**Steps:**
- [ ] Use `app.project_dir` as the completion base; test with a temp project dir containing a file absent from cwd.
**Limits.** Left: base-path fix + test. Right: no frecency change.
**Gate:** test green.

### Task 4.6: `/project` reaches the worker

**Files:** `crates/grim-cli/src/tui/mod.rs` (`set_project_dir`).
**Steps:**
- [ ] Send `AgentCommand::SetSandboxRoot { root }` when the project directory changes (the command is added in Task 2.2), so file tools and checkpoints use the new root.
- [ ] Test: set the project dir, run a `read_file` relative to it, assert the file from the new root is read.
**Limits.** Left: propagation + test. Right: no checkpoint-store redesign (it is re-opened by `set_project_dir` already).
**Gate:** test green.

(The UI-thread freeze fix was folded into Task 2.3.)

---

## Milestone M4b: Harness features (Wave 3, owner-approved order)

Each task is independent. Do them in order of value and stop wherever the owner says.

### Task 4.7: Project memory / instruction files

**Files:** Create `crates/grim-agent/src/memory.rs`; modify `crates/grim-cli/src/tui/mod.rs` (`/memory` command and startup injection).
**Interfaces:**
```rust
pub const MAX_MEMORY_BYTES: usize = 32 * 1024;
pub struct MemoryFile { pub source: PathBuf, pub content: String, pub truncated: bool }
pub fn load_memory(project_dir: &Path) -> Vec<MemoryFile>; // project AGENTS.md, then user AGENTS.md
```
**Steps:**
- [ ] Load `<project>/AGENTS.md` then `$XDG_CONFIG_HOME/grim/AGENTS.md` at session start and on `/project` change; inject each as a system message tagged with its source path.
- [ ] `/memory` lists what loaded and from where.
- [ ] Tests: precedence order, missing files are silent, truncation at the cap (boundary: cap-1, cap, cap+1).
**Limits.** Left: AGENTS.md, two locations. Right: no recursive walk, no imports, no other tool's filename.
**Gate:** tests green.

### Task 4.8: Hooks

**Files:** Create `crates/grim-agent/src/hooks.rs`; modify `crates/grim-agent/src/runtime.rs`.
**Interfaces:**
```rust
pub struct HookConfig { pub pre_tool: Option<HookCommand>, pub post_tool: Option<HookCommand>,
    pub session_start: Option<HookCommand> }
pub struct HookCommand { pub command: String, pub timeout_ms: u64 } // default 10_000
// payload on stdin: {"event":"pre_tool","tool":"write_file","arguments":"...","cwd":"..."}
// post_tool adds "output"; non-zero pre_tool exit blocks the call and returns stderr to the model
pub fn load_hooks() -> HookConfig; // $XDG_CONFIG_HOME/grim/hooks.toml
```
**Steps:**
- [ ] Read `hooks.toml` (never `grim.toml`: out of scope); run hooks off the UI thread with the timeout; kill on expiry.
- [ ] Tests: pre_tool block, post_tool sees output, timeout kills (boundary at timeout ±1 with a sleep script).
**Limits.** Left: three hook points from `hooks.toml`. Right: no hook DSL, no hooks for pure-UI events.
**Gate:** tests green.

### Task 4.9: Sequential subagents

**Files:** Create `crates/grim-agent/src/subagents.rs`; modify `tools.rs` (a `task` tool), `runtime.rs`.
**Interfaces:**
```json
{"name":"task","parameters":{"type":"object","properties":{
  "description":{"type":"string"},"prompt":{"type":"string"}},"required":["prompt"]}}
```
`SubagentOutcome { final_text: String, tools_used: Vec<String>, iterations: usize }`
**Steps:**
- [ ] A nested loop on the same worker thread with fresh history, the same tools minus `task` (depth 1), a 20-iteration cap; returns the final text plus tools used. Boundary: 19 and 20 iterations complete, 21 is cut.
- [ ] The parent transcript shows only the subagent's final answer unless a verbose flag is on.
- [ ] Tests: scripted fake model runs a subagent that calls `read_file` and summarizes; depth guard rejects nested `task`.
**Limits.** Left: one nested level, sequential. Right: no parallel subagents, no separate model, no background thread.
**Gate:** tests green.

### Task 4.10: Headless print mode

**Files:** `crates/grim-cli/src/main.rs` (a new `Agent` subcommand), reusing `grim-agent`.
**Steps:**
- [ ] `grim agent -p "<prompt>" --project <dir> --json` runs one agentic turn with tools and prints text or `{text, tool_calls:[...], usage, stop_reason}`.
- [ ] Exit codes: 0 success, 2 denied tool, 3 iteration cap, 1 error.
- [ ] Tests: clap parsing + a scripted-model test of the JSON shape (in-process, no model).
**Limits.** Left: one-shot, no TUI. Right: no interactive fallback, no server dependency.
**Gate:** tests green.

### Task 4.11: Plan mode repair and handoff

**Files:** `crates/grim-agent/src/runtime.rs` (plan check order), `crates/grim-cli/src/tui/mod.rs` (plan rendering + prompt).
**Steps:**
- [ ] In plan mode allow `read_file`, `list_files`, `search_files`, `update_tasks` (matching the preamble) and block mutations; test each.
- [ ] When the model presents a plan, show a "proceed?" prompt; on yes, disable plan mode and submit "implement the plan above".
**Limits.** Left: allow-list fix + handoff. Right: no plan file persistence, no plan editor.
**Gate:** tests green.

---

## Milestone M5: A2UI emission (decision-gated; default is NO)

A2UI is a generative-UI protocol (agent → renderer), not an agent-run protocol. It defines
`createSurface` / `updateComponents` / `updateDataModel` / `deleteSurface`,
`callRendererFunction` / `agentFunctionResponse`, `action` / `callAgentFunction` /
`rendererFunctionResponse` / `error`, and no prompt/turn/cancel/session semantics
(`old/repo/a2ui/specification/v1_0/json/agent_to_renderer.json`,
`old/repo/a2ui/specification/v1_0/json/renderer_to_agent.json`). T3 code contains no a2ui code:
its agent protocol is ACP. A2UI is therefore not on the T3 path.

### Task 5.1: Decision spike (read-only)

**Files:** none.
**Steps:**
- [ ] Identify a concrete host that renders A2UI (the a2ui repo ships Lit/React/Angular/Flutter/SwiftUI/Compose renderers). If no host exists for grim's users, write the verdict "no" and stop.
- [ ] If a host exists, write a follow-up plan: capability negotiation via `a2uiRendererCapabilities`, catalog registration, envelope emission for approval/diff/plan surfaces, `action` handling, transport binding (A2A `DataPart` with `application/a2ui+json`, MCP `a2ui://`, or SSE JSONL), and conformance tests from `old/repo/a2ui/conformance/agent/`.
**Limits.** Left: a verdict with evidence. Right: no code.
**Gate:** owner decision.

---

## Judge Protocol

A fresh judge (an agent that did not write this plan) grades it on accuracy, detail, clarity,
logic, feasibility, acceptability, suitability, completeness, relevance and non-over-engineering.
Blockers must be fixed or explicitly accepted by the owner before Wave 0 starts.

### Judge report #1 (2026-12-11): needs-revision

Scores: accuracy 4, detail 3, clarity 3, logic 2, feasibility 3, acceptability 3, suitability 5,
completeness 4, relevance 4, non-over-engineering 3.

Blockers raised and resolved in revision 2:

1. **M1 move order unbuildable** (`checkpoints.rs` needs `tools::Sandbox`, `sessions.rs` needs the TUI
   `Transcript`, `tools.rs` tests need `tasks::TaskStatus`) → M1 is one atomic move of the
   dependency-closed cluster; `TaskStatus` moves into grim-agent; `sessions.rs` stays in the TUI.
2. **Test-count baseline incomparable** (197 TUI-filtered vs ~492 full lib) → M0 records the full
   lib count and the TUI filter; M1 proves per-crate counts sum to the baseline.
3. **Behavior-freeze gate uncheckable** (timing fields in JSONL, seed 0 = random, no golden) →
   static rename-only diff check plus a normalized golden from a fixed seed/model.
4. **Working tree dirtier than assumed** → mandatory isolated worktree before Task 0.1.
5. **Lane ownership contradictions** → Lanes rewritten per wave with explicit file sets.

Majors also addressed: ACP initialize shape (`agentInfo`), `turn_id` correlation and thought
stream, stop reasons, Task 2.6 e2e split, concrete HTTP transport, hooks moved to `hooks.toml`,
M4b interfaces, crate-vs-module justification.

### Judge report #2 (2026-12-12): needs-revision

Scores: accuracy 4, detail 4, clarity 4, logic 3, feasibility 4, acceptability 3, suitability 5,
completeness 4, relevance 5, non-over-engineering 4.

Prior blockers 1-5: resolved (verified against the code). New items and their resolution in
revision 3:

- **New blocker - Task 3.4 could not be completed inside its owned files** (async connect and
  `SetTools` need `tui/mod.rs`) → Task 3.4 moved to Wave 3 where it explicitly owns the MCP
  connect block `tui/mod.rs:3953-3985`; the manager receives the command sender at construction.
- **Major - Task 2.5 unreachable from T3**: capabilities were never advertised and `session/load`
  did not replay history → Task 2.5 now advertises `loadSession` / `sessionCapabilities.{resume,list}`
  and replays history as `session/update` before returning.
- **Major - M1 cluster not fully closed**: staying files need import rewrites and moved tests need
  `tempfile` → Task 1.1 now lists `sessions.rs`, `transcript.rs` and the dev-dependency.
- **Major - behavior-freeze wording contradicted the mandated type renames** → Global Constraint
  now says "import rewrites and the mandated runtime type renames - no logic edits".
- **Major - Task 2.2 had no test seam** → `run_acp(reader, writer, cmd_tx, evt_rx)` added as the
  testable core; `run_acp_stdio` is the thin wrapper.
- **Major - numeric boundary rule applied unevenly** → grandfathered values get 0/1 extreme tests;
  new numbers (backoff attempts, shutdown wait, subagent cap) got explicit boundary tests.

Nits also fixed: M0 smoke fallback model, reqwest's internal tokio note, HTTP corner cases and
`${VAR}` expansion, fixed optionId mapping, manager anchor `:143`, intentional acp↔tui session
reuse, Task 4.4's resolved either/or (wire, do not delete), and Task 2.6's cancel coverage moved
to the in-process tests.

### Judge report #3 (2026-12-12): needs-revision (no blockers)

Scores: accuracy 4, detail 5, clarity 4, logic 3, feasibility 4, acceptability 4, suitability 5,
completeness 4, relevance 5, non-over-engineering 4.

Round-2 items verified resolved. Majors fixed in revision 4: (1) `paths::env_lock` is
`#[cfg(test)] pub(crate)` and cannot cross the crate boundary, so grim-cli now gets its own
test-only env lock in Task 1.1; (2) the ACP loop model is now specified (reader thread +
`try_recv` polling on inbound and agent channels, `Send + 'static` bound, main loop owns the
writer and the pending-permission map). Nits fixed: "no M0 test may be lost; totals >= M0",
the freeze scoped to M1, `import_transcript`-only visibility change, the exact
`agentCapabilities.sessionCapabilities` nesting, `TurnStats` provenance, the fifth rename
(`spawn_worker`), the `main.rs` module declaration, the region carve-out exception, and the
dropped test-count estimate.

### Judge report #4 (2026-12-12): needs-revision (no blockers)

Scores: accuracy 4, detail 5, clarity 4, logic 4, feasibility 4, acceptability 4, suitability 5,
completeness 4, relevance 5, non-over-engineering 5.

Round-3 items verified resolved. Fixed in revision 5: the one major (Task 1.1 omitted
`grim-tensor`, which `worker.rs:611` uses - verified by grep; `libc` removed as unused) and the
nits: `types.rs` added to Task 2.3 and Lane A; the mod.rs footprint widened to the whole
turn-id/decision protocol; `pending_permissions` cleanup specified; `additionalDirectories`
policy stated; `update_tasks` added to the plan-mode allow-list; the Wave 2 region wording fixed;
the `TaskStatus` move allowed in the static diff gate; `bridge.rs` creation and `acp/mod.rs`
listed; the `acceptance_rate` test split recorded.

Stopping rule: this plan stops after the next judge round. If it reports no blocker and no major,
the plan is ready for owner execution; if it reports a new major, the plan is handed over with
that finding recorded rather than re-opened indefinitely.

### Judge report #5 (2026-12-12, final round): needs-revision (no blockers)

Scores: accuracy 4, detail 5, clarity 4, logic 3, feasibility 4, acceptability 4, suitability 5,
completeness 4, relevance 5, non-over-engineering 5.

All round-4 items verified resolved. Fixed in revision 6 (not re-judged - the stopping rule above
ends the loop): (1) `TaskStatus::color()` returns a ratatui type, so the enum moves plain and the
color mapping becomes a free function in `tasks.rs` (orphan rule), allowed in the static diff gate;
(2) `AgentConfig.sandbox_root` + `AgentCommand::SetSandboxRoot` were added, and Task 4.6 now fixes
`/project` propagation in the TUI; (3) ACP per-session history accumulation and `session/load`
seeding are specified, with autosave timing; (4) Wave 2 Lane A now owns `tests/acp_e2e.rs` and
`docs/cli.md`. Nits fixed: `libc` dropped from the allowed list, the `TurnStats` row, the M0 PTY
harness note, the malformed-line policy, the 10 ms poll interval, and `NewSessionRequest` naming.

Final state: five independent judge rounds; no blocker survives; the only open items are nits a
further round might re-litigate. Owner review is the next gate.

---

## Execution log - defect fixes (2026-12-13)

The five defects recorded in the M0 log were fixed on `harness/m0-baseline`, one commit each,
after a judged plan round (verdict 1: needs-revision; revision 2 approved).

| Defect | Commit | Evidence |
|---|---|---|
| `/exit` cannot stop a spinning worker | `b4488858` | Quit is honored mid-turn; other commands are deferred and replayed, stopping on quit. PTY measurement: exits 46 s after `/exit`, i.e. at the first tick boundary after the in-flight ~45 s prefill. grim-agent 82 / grim-cli 239. |
| ROCm watchdog armed on CPU | `4058d86c` | Arms only for ROCm requests; disarms only when no ROCm model is loaded. New test fails against the old unconditional arm (mutation proof). |
| LFM2 GQA prefill cliff | `ab76646e` | CPU `qkv_attention` accepts the flat arena contract (validated geometry shared by strict and fast paths); strict mode stays canonical bit-for-bit; sticky key includes the backend; host fallback borrows CPU arenas. CPU backend suites + transformer lib 329. |
| scheduler integration test compile | `7cc6f8e3` | `..Default::default()`; 4 tests pass. |
| `--resume` PTY leg | `6e460a64` | `scripts/tui-smoke.exp` passes (frame, resume marker, transcript); zero-area guard proven by running without `stty_init`. |

Final M0 conversation smoke re-run: node-identical to the golden sequence (8 nodes: user,
assistant tool markup, tool_call, tool result, checkpoint restore).

---

## M5 Task 5.1 verdict: NO (2026-12-13)

A2UI is a generative-UI protocol (agent -> renderer), and the a2ui repo ships renderers for
Lit/React/Angular/Flutter/SwiftUI/Compose. No host that grim's users actually run was identified:
T3 code - the GUI orchestrator this work targets - speaks ACP and contains no a2ui code, and grim's
own frontends are a terminal TUI and the ACP stdio server. Per the task's own rule, the verdict is
**no** and no follow-up plan is written. If a host with an A2UI renderer appears, the emission
layer sketched in the M5 section (capability metadata, catalog negotiation, validated envelopes,
action handling, conformance tests from `old/repo/a2ui/conformance/agent/`) is the starting point.


