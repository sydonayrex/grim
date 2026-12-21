# Purpose

`grim-agent` is grim's frontend-agnostic agent harness. It owns everything between a
frontend and the inference engine: the agentic turn loop, the tool set and its sandbox,
approval rules, file checkpoints, context compaction, hooks, sub-agents, memory files, and
the MCP client. Frontends (`grim tui`, `grim acp`, future GUIs) own rendering, input, and
transport, and talk to the harness over one channel protocol: `runtime::AgentCommand` in,
`runtime::AgentEvent` out.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer /
Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Harness and agent-loop changes
  - Source: `agent-harness-construction`
  - Trigger: changing the turn loop, channel protocol, tools, approvals, or compaction.
- MCP changes
  - Source: `mcp-builder`
  - Trigger: touching `src/mcp/` or MCP tool exposure.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change; tests for the affected module.

# Local Contracts

- **Channel protocol.** `runtime::spawn_agent(config, cmd_rx, evt_tx, permissions, mcp)`
  starts the worker thread; frontends never touch the `Engine` directly. `AgentConfig`
  carries sampling parameters, the sandbox root, `max_iters`, and
  `approval_timeout_ms`.
- **Tool sandbox.** `tools::Sandbox::resolve` joins a model-supplied path against the
  sandbox root (default: process cwd), canonicalizes it, and rejects any path that
  escapes the root. Tools are exposed as grim `ToolDef`s: `read_file`, `write_file`,
  `edit_file`, `run_command`, `list_files`, `search_files`, `update_tasks`, `task`.
- **Hard output limits** (`tools.rs`): read 400 lines / 32 KiB, command output 30 KiB,
  command timeout default 120 s (ceiling 600 s), 1000 list entries, 200 search matches.
- **Approvals.** Mutating tool calls need an always-allow rule or a user approval
  (`ToolDecision`); "always allow" persists to
  `$XDG_CONFIG_HOME/grim/permissions.toml` (a `run_command` rule pins the first word).
  Plan mode allows only `read_file`, `list_files`, `search_files` (`plan_mode_allows`).
- **Checkpoints.** Before a mutating tool touches a file, prior bytes are snapshotted
  under `$XDG_DATA_HOME/grim/checkpoints/<hash-of-project>/` (1 MB per file cap);
  persisted only when the call succeeds, and works in non-git directories.
- **Compaction.** `compact.rs` is pure planning: older turns are summarized by the same
  engine on the worker thread while the last `keep_turns` turns stay verbatim.
- **Hooks.** `$XDG_CONFIG_HOME/grim/hooks.toml` defines `pre_tool`, `post_tool`, and
  `session_start` shell commands (`sh -c`), each with a JSON payload on stdin and a
  default 10 s timeout; a failing `pre_tool` blocks the call and feeds stderr to the model.
- **Sub-agents.** `task` runs sequentially on the same worker thread with fresh history,
  the same tools minus `task` (depth 1), and at most `MAX_SUBAGENT_ITERS = 20`
  iterations; intermediate steps never enter the parent transcript.
- **Memory.** `AGENTS.md` is loaded from the project directory first, then
  `$XDG_CONFIG_HOME/grim/` (32 KiB cap each).
- **MCP output is untrusted.** All server output is parsed defensively and truncated.
- **Stall bound.** A turn with no logits is abandoned after 10 s by default;
  `GRIM_TUI_STALL_TIMEOUT_MS` overrides it.
- **XDG paths are resolved manually** in `paths.rs` (`XDG_DATA_HOME`/`XDG_CONFIG_HOME`,
  falling back to `~/.local/share` / `~/.config`); no `dirs` crate.

# Work Guidance

- Build: `cargo build -p grim-agent` (default `rocm` feature).
- Tests: `cargo test -p grim-agent --no-fail-fast` (inline `#[cfg(test)]` tests in the
  modules; there is no `tests/` directory).
- Consumers: `cargo build -p grim-cli` exercises the TUI and ACP frontends together.
- Warnings are errors via `[workspace.lints]`.
- Commit style: Conventional Commits; one PR per issue.

# Verification

- `cargo build -p grim-agent`, `cargo test -p grim-agent --no-fail-fast`,
  `cargo fmt --all -- --check`.
- The `paths.rs` tests serialize env mutation with a process-wide lock; keep that
  pattern for any new test that sets `GRIM_*`/XDG variables.
- Evidence status: no build or test run was recorded while writing this TLDR; do not
  claim the suite green without a recorded run.

# Child TLDR Index

src/mcp/
    Purpose: MCP client (stdio + streamable HTTP), server registry, and wire types
    TLDR: src/mcp/TLDR.md
