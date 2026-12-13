//! Frontend-agnostic agent harness for grim.
//!
//! The harness owns everything between a frontend and the inference engine: the
//! agentic turn loop, the tool set and its sandbox, approval rules, file
//! checkpoints, context compaction and the MCP client. Frontends (the `grim tui`
//! terminal UI, the `grim acp` protocol server, future GUIs) own rendering,
//! input and transport, and talk to the harness over one channel protocol:
//! [`runtime::AgentCommand`] in, [`runtime::AgentEvent`] out.

pub mod checkpoints;
pub mod compact;
pub mod hooks;
pub mod mcp;
pub mod memory;
pub mod paths;
pub mod permissions;
pub mod runtime;
pub mod subagents;
pub mod tools;
pub mod types;
