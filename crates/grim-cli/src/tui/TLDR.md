# Purpose

`src/tui/` is the ratatui chat interface behind `grim tui` (documented as the diagnostics
TUI). Two threads: the UI thread owns the terminal, input composer, and ratatui render
loop; the worker owns the `Engine`, tokenizer, and sampler through the `grim-agent`
runtime. The harness itself lives in `grim-agent`; this subtree is the frontend -
rendering, input, sessions, and widgets - and talks to the harness over
`AgentCommand` in / `AgentEvent` out.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer /
Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this subtree.

# Skills

Inherit the parent chain (`../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- TUI structure and interaction
  - Source: `rust-ui-architecture`, `accessibility`
  - Trigger: changing layout, key handling, focus, or terminal output.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change; tests for the affected module.

# Local Contracts

- **Interactive terminal required.** `cmd_tui` returns a config error when stdout is not
  a terminal.
- **Terminal safety.** While running, stderr is redirected to a log file
  (`GRIM_TUI_LOG`, default `/tmp/grim-tui.log`) so backend debug output cannot corrupt
  the raw-mode display. A panic hook and fatal-signal handlers restore the terminal
  (mouse capture, bracketed paste, keyboard flags, ratatui state) before the process dies.
- **Input modes.** Bracketed paste is always enabled; the kitty keyboard protocol is
  pushed best-effort; mouse capture is opt-in with `GRIM_MOUSE=1` (it disables the
  terminal's native selection/copy).
- **Module layout** (`mod.rs`): `commands`, `clipboard`, `composer`, `diagnostics`,
  `editor`, `fuzzy`, `file_complete`, `kill_ring`, `frecency`, `history`, `markdown`,
  `diff`, `queue`, `skills`, `sparkline`, `transcript`, `tasks`, `sessions`, `select_list`,
  `layout`, `toast`, `throttle`, `undo_stack`.
- **Slash commands** are parsed by `parse_slash_command` into `SlashCommand`
  (`/model`, `/temp`, `/top-p`, `/ctx`, `/system`, `/load`, `/save`, `/edit`,
  `/show-editor`, `/skill`, `/skills`, `/project-dir`, `/pwd`, `/thinking`, `/plan`,
  `/compact`, `/undo`, `/mcp`, `/memory`, `/backend`, `/clear`, `/help`, `/exit`), with
  metadata in `commands::CommandRegistry`.
- **Project directory** is both the tool sandbox root and the cwd for `@file` completion
  (`/project-dir`).
- **Compaction.** `COMPACT_THRESHOLD = 0.85` of the context window triggers auto
  compaction; `COMPACT_KEEP_TURNS = 2` recent turns stay verbatim.
- **Sessions.** Transcripts autosave as JSONL under `$XDG_DATA_HOME/grim/sessions/`,
  titled from the first user prompt (`sessions.rs`). `--resume PATH` resumes a saved
  transcript and `-c`/`--continue` continues the newest one.
- **Skills.** Discovered from `~/.agents/skills/<name>/SKILL.md` (HOME, else
  `/home/<USER>`).
- **Approvals.** Tool calls awaiting approval round-trip as `ToolDecision`
  (allow once / always / reject); plan mode restricts the model to read-only tools.

# Work Guidance

- Run: `cargo run -p grim-cli -- tui [MODEL]` from a real terminal.
- Tests: `cargo test -p grim-cli tui` (inline `#[cfg(test)]` modules per file).
- Render-throttle constant `MIN_FRAME_INTERVAL` lives in `throttle.rs`; do not busy-render.
- Keep terminal state changes paired with their restore path, including error returns.
- Warnings are errors via `[workspace.lints]`.

# Verification

- Build: `cargo build -p grim-cli`.
- Tests: `cargo test -p grim-cli tui` (unit tests only; there is no automated terminal
  UI test).
- Manual smoke: run `grim tui` in a terminal, send one prompt, `/save`, `/exit`, then
  resume with `--resume`.
- Evidence status: no test run was recorded while writing this TLDR; verify before
  claiming green.

# Child TLDR Index

No child TLDRs.
