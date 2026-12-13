//! ACP (Agent Client Protocol) frontend: a headless agent over stdio.
//!
//! `grim acp` is not a terminal UI: it reads newline-delimited JSON-RPC on
//! stdin, drives the `grim-agent` harness and writes protocol messages on
//! stdout. Logs go to stderr. GUI orchestrators (e.g. T3 code) launch it as a
//! child process and speak ACP to it.
//!
//! Layout: [`rpc`] is the JSON-RPC framing, [`schema`] the ACP v2 wire types.

pub mod rpc;
pub mod schema;
pub mod server;
