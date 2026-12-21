# Purpose

`src/acp/` implements the Agent Client Protocol frontend behind `grim acp`: a headless
agent over stdio for GUI orchestrators (e.g. T3 code), which launch `grim-cli acp` as a
child process. It is not a terminal UI. `mod.rs` documents the layout: `rpc.rs` is the
JSON-RPC framing, `schema.rs` the ACP v2 wire types, `server.rs` the session server that
joins the protocol to the `grim-agent` runtime.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer /
Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this subtree.

# Skills

Inherit the parent chain (`../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Protocol and wire-type changes
  - Source: `api-design`, `agents-mcp`
  - Trigger: changing JSON-RPC methods, ACP schema types, capability negotiation, or
    error codes.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change; tests for the affected module.

# Local Contracts

- **Transport.** Newline-delimited JSON-RPC 2.0 over stdio: one JSON object per line, no
  batch support (`rpc.rs`). Protocol output goes to stdout; logs go to stderr.
- **Malformed input is not fatal.** A line that is not a valid message becomes a typed
  error, is logged, and is skipped; the stream ends only on EOF or a transport (`Io`)
  error.
- **Protocol version.** `PROTOCOL_VERSION = 2`. `initialize` negotiates
  `min(client version, 2)` and advertises `loadSession`, prompt capabilities, MCP
  capabilities, and session `list`/`resume` support.
- **Methods.** Inbound: `initialize`, `session/new`, `session/prompt`, `session/cancel`,
  `session/load`, `session/resume`, `session/list`, `session/set_config_option`.
  Outbound: `session/update` notifications and `session/request_permission` requests
  whose responses are matched by JSON-RPC id.
- **Error codes.** `-32601` method not found, `-32602` invalid params, `-32700` parse
  error, `-32000` application errors (e.g. a prompt already in progress).
- **Forward compatibility.** Unknown fields are ignored on read so newer clients can
  send extra data; only the subset grim speaks is modelled in `schema.rs`.
- **Sessions.** Created as `acp-<timestamp>-<n>`; the transcript is a JSONL file under
  `$XDG_DATA_HOME/grim/sessions/` (falling back to the temp dir). The session `cwd`
  becomes the tool sandbox root; `additional_directories` are currently only warned
  about, not sandboxed.
- **Permissions.** Tool approvals are forwarded to the client as
  `session/request_permission`; a cancel marks the turn cancelled and maps to an ACP
  stop reason.
- **Testable core.** `run_acp` takes reader/writer and agent channels; `run_acp_stdio`
  only wires it to process stdin/stdout and a freshly spawned runtime.

# Work Guidance

- Build: `cargo build -p grim-cli`.
- Run: `cargo run -p grim-cli -- acp [MODEL]` (speaks ACP on stdin/stdout).
- Tests: `cargo test -p grim-cli acp`; end-to-end:
  `cargo test --release -p grim-cli --test acp_e2e` (the prompt test is `#[ignore]`d and
  needs `GRIM_RUN_ACP_E2E=1`).
- When changing a method, update `schema.rs`, `server.rs`, and the e2e test together.

# Verification

- `cargo test -p grim-cli --test acp_e2e` (handshake/requests over a real spawned binary;
  no model needed for the default test).
- `cargo test -p grim-cli acp` for the unit tests in `server.rs`.
- Evidence status: no test run was recorded while writing this TLDR; verify before
  claiming the suite green.

# Child TLDR Index

No child TLDRs.
