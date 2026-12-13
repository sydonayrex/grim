//! `grim agent`: one headless agent turn with tools.
//!
//! Prints the assistant text (or one JSON object with `--json`) and exits with
//! a code that says how the turn ended: 0 success, 2 a tool was denied, 3 the
//! iteration cap was hit, 1 an error.

use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::time::Duration;

use grim_agent::runtime::{
    AgentCommand, AgentConfig, AgentEvent, ToolDecision, TurnStats,
};
use grim_agent::types::StopReason;
use grim_format::ChatMessage;

/// How long to wait for any agent event before giving up.
const EVENT_TIMEOUT: Duration = Duration::from_secs(3_600);

/// One tool call made during the turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolRecord {
    /// Tool name.
    pub name: String,
    /// Raw JSON arguments.
    pub arguments: String,
    /// Result text, when the tool ran.
    pub output: Option<String>,
}

/// Exit code for a finished turn.
pub fn exit_code(stop: StopReason, denied: bool) -> i32 {
    if stop == StopReason::MaxTurnRequests {
        3
    } else if denied {
        2
    } else {
        0
    }
}

/// The `--json` report.
pub fn report(text: &str, calls: &[ToolRecord], stats: &TurnStats) -> serde_json::Value {
    serde_json::json!({
        "text": text,
        "tool_calls": calls.iter().map(|c| serde_json::json!({
            "name": c.name,
            "arguments": c.arguments,
            "output": c.output,
        })).collect::<Vec<_>>(),
        "usage": {
            "prompt_tokens": stats.prompt_tokens,
            "tokens_generated": stats.tokens_generated,
            "decode_tps": stats.decode_tps,
        },
        "stop_reason": stats.stop_reason.as_str(),
    })
}

/// Run one headless turn. Returns the process exit code.
pub fn run_agent(
    prompt: &str,
    project: Option<&str>,
    json: bool,
    model: Option<&str>,
    cfg: AgentConfig,
) -> grim_core::error::Result<i32> {
    use grim_agent::{mcp, permissions};

    let (cmd_tx, cmd_rx) = channel();
    let (evt_tx, evt_rx) = channel();
    let perms = permissions::shared(permissions::PermissionRules::load());
    let mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp::manager::McpManager::load()));
    let sandbox = project
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let cfg = AgentConfig {
        sandbox_root: Some(sandbox),
        ..cfg
    };
    let handle = grim_agent::runtime::spawn_agent(cfg, cmd_rx, evt_tx, perms, mcp);
    if let Some(name) = model {
        let _ = cmd_tx.send(AgentCommand::LoadModel { name: name.into() });
    }
    let _ = cmd_tx.send(AgentCommand::Generate {
        turn_id: 1,
        messages: vec![ChatMessage {
            role: "user".into(),
            content: prompt.to_string(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }],
    });

    let mut text = String::new();
    let mut calls: Vec<ToolRecord> = Vec::new();
    let mut denied = false;
    let mut stats = TurnStats {
        encode_ms: 0.0,
        prompt_tokens: 0,
        prefill_ms: None,
        decode_tps: None,
        tokens_generated: 0,
        accepted_per_step: None,
        cancelled: false,
        context_used: 0,
        stop_reason: StopReason::EndTurn,
    };
    let mut failure: Option<String> = None;
    loop {
        match evt_rx.recv_timeout(EVENT_TIMEOUT) {
            Ok(AgentEvent::Token { text: t, .. }) => {
                text.push_str(&t);
                if !json {
                    use std::io::Write;
                    print!("{t}");
                    let _ = std::io::stdout().flush();
                }
            }
            Ok(AgentEvent::Thinking { .. }) => {}
            Ok(AgentEvent::ToolCall {
                call_id,
                name,
                arguments,
                ..
            }) => {
                // Headless runs have no user to approve mutations.
                denied = true;
                calls.push(ToolRecord {
                    name,
                    arguments,
                    output: Some("denied: no interactive approval in headless mode".into()),
                });
                let _ = cmd_tx.send(AgentCommand::ToolDecision {
                    turn_id: 1,
                    call_id,
                    decision: ToolDecision::RejectOnce,
                });
            }
            Ok(AgentEvent::ToolExec {
                name,
                arguments,
                output,
                ..
            }) => calls.push(ToolRecord {
                name,
                arguments,
                output: Some(output),
            }),
            Ok(AgentEvent::TurnComplete { stats: s, .. }) => {
                stats = s;
                break;
            }
            Ok(AgentEvent::Error { message }) => {
                failure = Some(message);
                break;
            }
            Ok(_) => {}
            Err(e) => {
                failure = Some(format!("agent did not finish: {e}"));
                break;
            }
        }
    }
    let _ = cmd_tx.send(AgentCommand::Quit);
    let _ = handle.join();

    if let Some(message) = failure {
        eprintln!("error: {message}");
        return Ok(1);
    }
    if json {
        println!("{}", report(&text, &calls, &stats));
    } else if !text.ends_with('\n') {
        println!();
    }
    Ok(exit_code(stats.stop_reason, denied))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(stop: StopReason) -> TurnStats {
        TurnStats {
            encode_ms: 1.0,
            prompt_tokens: 10,
            prefill_ms: Some(5.0),
            decode_tps: Some(20.0),
            tokens_generated: 4,
            accepted_per_step: None,
            cancelled: false,
            context_used: 14,
            stop_reason: stop,
        }
    }

    #[test]
    fn exit_codes_follow_the_contract() {
        assert_eq!(exit_code(StopReason::EndTurn, false), 0);
        assert_eq!(exit_code(StopReason::EndTurn, true), 2);
        assert_eq!(exit_code(StopReason::MaxTurnRequests, false), 3);
        assert_eq!(exit_code(StopReason::MaxTokens, false), 0);
        assert_eq!(exit_code(StopReason::Cancelled, false), 0);
        // The iteration cap wins over a denial.
        assert_eq!(exit_code(StopReason::MaxTurnRequests, true), 3);
    }

    #[test]
    fn json_report_has_the_contract_shape() {
        let calls = vec![ToolRecord {
            name: "read_file".into(),
            arguments: "{\"path\":\"a\"}".into(),
            output: Some("data".into()),
        }];
        let v = report("answer", &calls, &stats(StopReason::EndTurn));
        assert_eq!(v["text"], "answer");
        assert_eq!(v["tool_calls"][0]["name"], "read_file");
        assert_eq!(v["tool_calls"][0]["output"], "data");
        assert_eq!(v["usage"]["prompt_tokens"], 10);
        assert_eq!(v["stop_reason"], "end_turn");
        let parsed: serde_json::Value = serde_json::from_str(&v.to_string()).unwrap();
        assert_eq!(parsed, v);
    }

    #[test]
    fn stop_reason_names_are_stable() {
        assert_eq!(StopReason::EndTurn.as_str(), "end_turn");
        assert_eq!(StopReason::MaxTurnRequests.as_str(), "max_turn_requests");
    }
}
