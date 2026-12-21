# Purpose

`src/mcp/` is the harness's Model Context Protocol client. It connects grim's agent to
external MCP servers so their tools become model-callable tools. `client.rs` is the
stdio transport plus the `McpConnection` enum, `http.rs` the streamable HTTP transport,
`manager.rs` the server registry that loads `mcp.toml` and exposes tools under
`mcp_<server>_<tool>` names, and `types.rs` the JSON-RPC wire types (a subset:
initialize, `tools/list`, `tools/call`, resources, prompts).

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer /
Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this subtree.

# Skills

Inherit the parent chain (`../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- MCP protocol and transport changes
  - Source: `mcp-builder`
  - Trigger: touching transports, tool listing/calling, or wire types.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change; tests for the affected module.

# Local Contracts

- **Configuration.** `$XDG_CONFIG_HOME/grim/mcp.toml`, `[servers.<name>]` with exactly
  one of `command` (stdio) or `url` (streamable HTTP), plus `args`, `env`, `cwd`,
  `headers`, `timeout_ms`, and `enabled` (default `true`). A missing file is an empty
  registry; an unreadable or invalid file surfaces as a status line, never a crash.
- **Tool naming.** Model-facing names are `mcp_<server>_<tool>`, sanitized to
  `[A-Za-z0-9_]`; descriptions are prefixed `(mcp:<server>)`.
- **All MCP output is untrusted.** Non-JSON lines are dropped, results are parsed
  defensively, and tool output is truncated at `MAX_TOOL_OUTPUT_CHARS = 20_000` chars
  with a `[truncated by grim]` marker.
- **Protocol.** Version `"2024-11-05"` is offered unless the server negotiates another;
  requests time out after 30 s by default (`REQUEST_TIMEOUT`, overridable per server);
  errors are typed as `Transport`, `Timeout`, `Disconnected`, `Rpc`, or `Protocol`.
- **stdio transport.** One child process per server, JSON-RPC lines on stdin/stdout, a
  reader thread feeding a timeout-guarded channel. Extra env vars and a working
  directory can be set per server; `${NAME}` in configured values expands from the
  environment (an undefined variable is an error).
- **HTTP transport.** One POST per request to the endpoint; the server may answer with
  a JSON body or a `text/event-stream` of JSON-RPC messages; `Mcp-Session-Id` is echoed
  on later requests and released with DELETE. It runs blocking on the caller's thread -
  no tokio in grim-authored code.
- **Connection lifecycle.** `connect_all` is synchronous; `connect_all_async` runs each
  server on a background thread with 1 s / 2 s / 4 s retries
  (`RETRY_DELAYS = [1s, 2s, 4s]`), pushing `McpStatus` events and `SetTools` updates.
  Connection failures are reported, never fatal.
- **No model context leaks.** MCP resources/prompts are read through the client API;
  only tools are exposed to the model via `merged_tools()`.

# Work Guidance

- Build: `cargo build -p grim-agent`.
- Tests (inline, in `manager.rs` and `client.rs`; several use a temp `XDG_CONFIG_HOME`):
  `cargo test -p grim-agent mcp`.
- Configure servers in `$XDG_CONFIG_HOME/grim/mcp.toml`; the TUI `/mcp` command lists
  servers and status.
- When adding a wire type, extend `types.rs` and the relevant `McpConnection` method
  together so stdio and HTTP stay at parity.
- Warnings are errors via `[workspace.lints]`.

# Verification

- `cargo build -p grim-agent` and `cargo test -p grim-agent mcp`.
- Manual smoke: configure one stdio server in `mcp.toml`, start `grim tui`, run `/mcp`,
  and confirm its tools appear as `mcp_<server>_<tool>`.
- Evidence status: no build or test run was recorded while writing this TLDR; do not
  claim the suite green without a recorded run.

# Child TLDR Index

No child TLDRs.
