//! End-to-end ACP: spawn the real `grim-cli acp` binary and speak NDJSON to it.
//!
//! The default test needs no model. The prompt test is `#[ignore]`d because it
//! loads one; run it with `GRIM_RUN_ACP_E2E=1 cargo test --release -p grim-cli
//! --test acp_e2e -- --ignored`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::json;

struct AcpChild {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl AcpChild {
    fn spawn(args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_grim-cli"))
            .args(args)
            .env("GRIM_TUI_STALL_TIMEOUT_MS", "600000")
            .env("GRIM_WATCHDOG_TIMEOUT_SECS", "3600")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn grim-cli acp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn send(&mut self, v: serde_json::Value) {
        writeln!(self.stdin, "{v}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn send_raw(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn read(&mut self) -> serde_json::Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("bad line {line:?}: {e}"))
    }

    fn finish(self) -> std::process::ExitStatus {
        let Self {
            mut child,
            stdin,
            stdout: _,
        } = self;
        drop(stdin); // EOF ends the server loop
        child.wait().unwrap()
    }
}

#[test]
fn acp_handshake_and_requests_over_stdio() {
    let mut c = AcpChild::spawn(&["acp"]);

    c.send(json!({"jsonrpc":"2.0","id":1,"method":"initialize",
        "params":{"protocolVersion":2}}));
    let v = c.read();
    assert_eq!(v["id"], 1);
    assert_eq!(v["result"]["agentInfo"]["name"], "grim");
    assert_eq!(v["result"]["protocolVersion"], 2);

    // A malformed line is skipped, not fatal.
    c.send_raw("this is not json");
    c.send(json!({"jsonrpc":"2.0","id":2,"method":"nope"}));
    let v = c.read();
    assert_eq!(v["error"]["code"], -32601);

    c.send(json!({"jsonrpc":"2.0","id":3,"method":"session/new",
        "params":{"cwd":"/tmp","mcpServers":[]}}));
    let v = c.read();
    assert_eq!(v["id"], 3);
    assert!(v["result"]["sessionId"].is_string());

    assert!(c.finish().success());
}

#[test]
#[ignore = "loads a local model; set GRIM_RUN_ACP_E2E=1 to run"]
fn acp_prompt_runs_a_tool() {
    if std::env::var("GRIM_RUN_ACP_E2E").as_deref() != Ok("1") {
        return;
    }
    let model = std::env::var("GRIM_ACP_E2E_MODEL").unwrap_or_else(|_| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/LFM2.5-350M-Q4_K_M.gguf");
        p.to_string_lossy().into_owned()
    });
    let work = tempfile::tempdir().unwrap();
    let mut c = AcpChild::spawn(&[
        "acp",
        &model,
        "--max-tokens",
        "64",
        "--temperature",
        "0",
    ]);

    c.send(json!({"jsonrpc":"2.0","id":1,"method":"initialize",
        "params":{"protocolVersion":2}}));
    let _ = c.read();
    c.send(json!({"jsonrpc":"2.0","id":2,"method":"session/new",
        "params":{"cwd": work.path(), "mcpServers":[]}}));
    let session = c.read()["result"]["sessionId"].as_str().unwrap().to_string();
    c.send(json!({"jsonrpc":"2.0","id":3,"method":"session/prompt",
        "params":{"sessionId": session, "prompt":[{"type":"text",
            "text":"Create a file named hello-acp.txt containing hi. Use the write_file tool."}]}}));

    // Answer permission requests until the prompt resolves.
    let mut saw_tool = false;
    loop {
        let v = c.read();
        match v["method"].as_str() {
            Some("session/request_permission") => {
                saw_tool = true;
                c.send(json!({"jsonrpc":"2.0","id": v["id"],
                    "result":{"outcome":{"outcome":"selected","optionId":"allow_once"}}}));
            }
            Some("session/update") => {
                if v["params"]["update"]["sessionUpdate"] == "tool_call" {
                    saw_tool = true;
                }
            }
            _ if v["id"] == 3 => {
                assert!(v["result"]["stopReason"].is_string(), "{v}");
                break;
            }
            _ => {}
        }
    }
    assert!(saw_tool, "expected a tool call in the turn");
    assert!(work.path().join("hello-acp.txt").exists());
    assert!(c.finish().success());
}
