//! ACP session server: JSON-RPC over stdio on one side, the grim-agent
//! runtime on the other.
//!
//! [`run_acp`] is the testable core - it owns a reader (spawned on its own
//! thread), a writer and the agent channels. [`run_acp_stdio`] wires it to the
//! real process stdin/stdout and to a freshly spawned runtime.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use grim_agent::runtime::{AgentCommand, AgentConfig, AgentEvent};
use grim_format::ChatMessage;

use crate::acp::rpc::{self, AcpRpcError, RpcId, RpcMessage};
use crate::acp::schema as acp;

/// Start the runtime and serve ACP on stdin/stdout until the client closes.
pub fn run_acp_stdio(model: Option<String>, cfg: AgentConfig) -> grim_core::error::Result<()> {
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
    let (evt_tx, evt_rx) = std::sync::mpsc::channel();
    let permissions = grim_agent::permissions::shared(
        grim_agent::permissions::PermissionRules::load(),
    );
    let mcp = std::sync::Arc::new(std::sync::Mutex::new(
        grim_agent::mcp::manager::McpManager::load(),
    ));
    let handle = grim_agent::runtime::spawn_agent(cfg, cmd_rx, evt_tx, permissions, mcp);
    if let Some(name) = model {
        let _ = cmd_tx.send(AgentCommand::LoadModel { name });
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let result = run_acp(stdin, stdout.lock(), cmd_tx.clone(), evt_rx);
    let _ = cmd_tx.send(AgentCommand::Quit);
    let _ = handle.join();
    result.map_err(|e| grim_core::error::Error::Config(e.to_string()))
}

/// Serve ACP over `reader`/`writer`, driving the agent through `cmd_tx` and
/// consuming its events from `evt_rx`. Returns when the reader reaches EOF.
pub fn run_acp(
    reader: impl Read + Send + 'static,
    mut writer: impl Write,
    cmd_tx: Sender<AgentCommand>,
    evt_rx: Receiver<AgentEvent>,
) -> Result<(), AcpRpcError> {
    let (in_tx, in_rx) = std::sync::mpsc::channel::<Option<RpcMessage>>();
    std::thread::spawn(move || {
        let mut reader = std::io::BufReader::new(reader);
        loop {
            match rpc::read_message(&mut reader) {
                Ok(Some(msg)) => {
                    if in_tx.send(Some(msg)).is_err() {
                        break;
                    }
                }
                Ok(None) => {
                    let _ = in_tx.send(None);
                    break;
                }
                Err(e) => {
                    eprintln!("[acp] {e}");
                    let _ = in_tx.send(None);
                    break;
                }
            }
        }
    });

    let mut server = Server::new(cmd_tx);
    let mut inbound_closed = false;
    loop {
        let mut did_work = false;
        if !inbound_closed {
            while let Ok(msg) = in_rx.try_recv() {
                did_work = true;
                match msg {
                    Some(msg) => server.handle_inbound(msg, &mut writer)?,
                    None => {
                        inbound_closed = true;
                        break;
                    }
                }
            }
        }
        while let Ok(evt) = evt_rx.try_recv() {
            did_work = true;
            server.handle_event(evt, &mut writer)?;
        }
        // stdin closed: finish the in-flight turn before exiting so its
        // response is still written, then stop.
        if inbound_closed && server.active.is_none() {
            return Ok(());
        }
        if !did_work {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// One ACP conversation.
struct Session {
    /// Conversation so far, in model-message form.
    history: Vec<ChatMessage>,
}

/// The prompt currently being generated.
struct ActivePrompt {
    /// JSON-RPC id of the `session/prompt` request.
    request_id: RpcId,
    /// Owning session.
    session_id: String,
    /// Assistant text accumulated so far.
    text: String,
    /// A `session/cancel` arrived.
    cancelled: bool,
}

/// Protocol state machine.
struct Server {
    cmd_tx: Sender<AgentCommand>,
    next_session: u64,
    sessions: HashMap<String, Session>,
    active: Option<ActivePrompt>,
}

impl Server {
    fn new(cmd_tx: Sender<AgentCommand>) -> Self {
        Self {
            cmd_tx,
            next_session: 1,
            sessions: HashMap::new(),
            active: None,
        }
    }

    /// Dispatch one inbound JSON-RPC message.
    fn handle_inbound(
        &mut self,
        msg: RpcMessage,
        writer: &mut impl Write,
    ) -> Result<(), AcpRpcError> {
        if msg.method.is_none() {
            // A response to one of our client-directed requests. Permission
            // responses are wired in M2 Task 2.3; others are ignored.
            return Ok(());
        }
        let method = msg.method.clone().unwrap_or_default();
        let id = msg.id.clone();
        let params = msg.params.clone().unwrap_or(serde_json::Value::Null);
        // `Ok(None)` means the response is deferred (a prompt turn resolves
        // later, at turn end).
        let result: Result<Option<serde_json::Value>, (i64, String)> = match method.as_str() {
            "initialize" => self.initialize(params).map(Some),
            "session/new" => self.new_session(params).map(Some),
            "session/prompt" => self.prompt(id.clone(), params),
            "session/cancel" => self.cancel(params).map(Some),
            other => Err((
                acp::error_codes::METHOD_NOT_FOUND,
                format!("method not found: {other}"),
            )),
        };
        match (id, result) {
            // Requests get a response unless the handler deferred it.
            (Some(id), Ok(Some(value))) => {
                rpc::write_message(writer, &RpcMessage::response(id, value))?;
            }
            (Some(_), Ok(None)) => {}
            (Some(id), Err((code, message))) => {
                rpc::write_message(writer, &RpcMessage::error_response(Some(id), code, message))?;
            }
            // Notifications never get a response; errors are logged.
            (None, Ok(_)) => {}
            (None, Err((code, message))) => eprintln!("[acp] notification error {code}: {message}"),
        }
        Ok(())
    }

    fn initialize(&mut self, params: serde_json::Value) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::InitializeRequest = serde_json::from_value(params).map_err(invalid_params)?;
        // Speak the client's version when it is older than ours.
        let version = req.protocol_version.min(acp::PROTOCOL_VERSION);
        let resp = acp::InitializeResponse {
            protocol_version: version,
            agent_capabilities: Some(acp::AgentCapabilities {
                load_session: Some(false),
                prompt_capabilities: Some(acp::PromptCapabilities::default()),
                mcp_capabilities: Some(acp::McpCapabilities::default()),
                session_capabilities: None,
            }),
            auth_methods: Vec::new(),
            agent_info: Some(acp::Implementation {
                name: "grim".into(),
                title: Some("Grim".into()),
                version: env!("CARGO_PKG_VERSION").into(),
            }),
        };
        serde_json::to_value(resp).map_err(internal)
    }

    fn new_session(&mut self, params: serde_json::Value) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::NewSessionRequest =
            serde_json::from_value(params).map_err(invalid_params)?;
        let id = format!("session-{}", self.next_session);
        self.next_session += 1;
        if !req.additional_directories.is_empty() {
            eprintln!("[acp] additional directories are not sandboxed yet: {:?}", req.additional_directories);
        }
        let _ = self.cmd_tx.send(AgentCommand::SetSandboxRoot {
            root: PathBuf::from(&req.cwd),
        });
        self.sessions
            .insert(id.clone(), Session { history: Vec::new() });
        let resp = acp::NewSessionResponse {
            session_id: id,
            config_options: None,
        };
        serde_json::to_value(resp).map_err(internal)
    }

    fn prompt(
        &mut self,
        id: Option<RpcId>,
        params: serde_json::Value,
    ) -> Result<Option<serde_json::Value>, (i64, String)> {
        let Some(id) = id else {
            return Err((acp::error_codes::INVALID_PARAMS, "session/prompt needs an id".into()));
        };
        if self.active.is_some() {
            return Err((
                acp::error_codes::SERVER_ERROR,
                "prompt already in progress".into(),
            ));
        }
        let req: acp::PromptRequest = serde_json::from_value(params).map_err(invalid_params)?;
        let Some(session) = self.sessions.get_mut(&req.session_id) else {
            return Err((
                acp::error_codes::INVALID_PARAMS,
                format!("unknown session: {}", req.session_id),
            ));
        };
        let text = req
            .prompt
            .iter()
            .filter_map(|b| match b {
                acp::ContentBlock::Text { text } => Some(text.as_str()),
                acp::ContentBlock::Unsupported => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        if text.trim().is_empty() {
            return Err((acp::error_codes::INVALID_PARAMS, "empty prompt".into()));
        }
        session.history.push(ChatMessage {
            role: "user".into(),
            content: text,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
        let _ = self.cmd_tx.send(AgentCommand::Generate {
            messages: session.history.clone(),
        });
        self.active = Some(ActivePrompt {
            request_id: id,
            session_id: req.session_id,
            text: String::new(),
            cancelled: false,
        });
        // The response is sent when the turn completes.
        Ok(None)
    }

    fn cancel(&mut self, params: serde_json::Value) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::CancelNotification =
            serde_json::from_value(params).map_err(invalid_params)?;
        if let Some(active) = &mut self.active {
            if active.session_id == req.session_id {
                active.cancelled = true;
                let _ = self.cmd_tx.send(AgentCommand::Cancel);
            }
        }
        Ok(serde_json::Value::Null)
    }

    /// Apply one agent event.
    fn handle_event(
        &mut self,
        evt: AgentEvent,
        writer: &mut impl Write,
    ) -> Result<(), AcpRpcError> {
        match evt {
            AgentEvent::Token { text } => {
                if let Some(active) = &mut self.active {
                    active.text.push_str(&text);
                    let note = acp::SessionNotification {
                        session_id: active.session_id.clone(),
                        update: acp::SessionUpdate::AgentMessageChunk {
                            content: acp::ContentBlock::Text { text },
                        },
                    };
                    self.notify(writer, note)?;
                }
            }
            AgentEvent::TurnComplete { stats } => {
                if let Some(active) = self.active.take() {
                    if let Some(session) = self.sessions.get_mut(&active.session_id) {
                        session.history.push(ChatMessage {
                            role: "assistant".into(),
                            content: active.text,
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                        });
                    }
                    let stop_reason = if active.cancelled || stats.cancelled {
                        acp::StopReason::Cancelled
                    } else {
                        acp::StopReason::EndTurn
                    };
                    let resp = acp::PromptResponse {
                        stop_reason,
                        usage: None,
                    };
                    let value = serde_json::to_value(resp).unwrap_or(serde_json::Value::Null);
                    rpc::write_message(
                        writer,
                        &RpcMessage::response(active.request_id, value),
                    )?;
                }
            }
            AgentEvent::ToolCall { call_id, name, arguments } => {
                // Tools are not exposed over ACP yet (M2 Task 2.3): tell the
                // model the call was refused so the turn cannot block.
                if let Some(active) = &self.active {
                    let note = acp::SessionNotification {
                        session_id: active.session_id.clone(),
                        update: acp::SessionUpdate::ToolCall {
                            tool_call_id: call_id.clone(),
                            title: name.clone(),
                            kind: None,
                            status: Some(acp::ToolCallStatus::Failed),
                            raw_input: serde_json::from_str(&arguments).ok(),
                            content: Some(vec![acp::ToolCallContent::Content {
                                content: acp::ContentBlock::Text {
                                    text: "tools are not available in this session".into(),
                                },
                            }]),
                        },
                    };
                    self.notify(writer, note)?;
                }
                let _ = self.cmd_tx.send(AgentCommand::ToolResult {
                    call_id,
                    output: "error: tools are not available in this session".into(),
                });
            }
            AgentEvent::Error { message } => {
                if let Some(active) = self.active.take() {
                    rpc::write_message(
                        writer,
                        &RpcMessage::error_response(
                            Some(active.request_id),
                            acp::error_codes::SERVER_ERROR,
                            message,
                        ),
                    )?;
                } else {
                    eprintln!("[acp] agent error: {message}");
                }
            }
            // Streamed tool execution, task sync, model-load and diagnostics
            // events are handled in later tasks or ignored.
            _ => {}
        }
        Ok(())
    }

    fn notify(
        &self,
        writer: &mut impl Write,
        note: acp::SessionNotification,
    ) -> Result<(), AcpRpcError> {
        let params = serde_json::to_value(note).unwrap_or(serde_json::Value::Null);
        rpc::write_message(writer, &RpcMessage::notification("session/update", params))?;
        Ok(())
    }
}

fn invalid_params(e: serde_json::Error) -> (i64, String) {
    (acp::error_codes::INVALID_PARAMS, format!("invalid params: {e}"))
}

fn internal(e: serde_json::Error) -> (i64, String) {
    (acp::error_codes::SERVER_ERROR, format!("internal error: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_agent::runtime::TurnStats;
    use std::sync::{Arc, Mutex};

    /// Collects everything written by the server.
    #[derive(Clone)]
    struct SharedWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn stats() -> TurnStats {
        TurnStats {
            encode_ms: 0.0,
            prompt_tokens: 1,
            prefill_ms: None,
            decode_tps: None,
            tokens_generated: 1,
            accepted_per_step: None,
            cancelled: false,
            context_used: 2,
        }
    }

    /// Feed `input` (NDJSON) to a server, sending `scripted` events right after
    /// each `Generate` command. Returns the server's NDJSON output and every
    /// command it sent to the runtime.
    fn drive(input: &str, mut scripted: Vec<AgentEvent>) -> (Vec<RpcMessage>, Vec<AgentCommand>) {
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let (evt_tx, evt_rx) = std::sync::mpsc::channel();
        let out = Arc::new(Mutex::new(Vec::new()));
        let writer = SharedWriter(out.clone());
        let reader = std::io::Cursor::new(input.as_bytes().to_vec());
        let handle = std::thread::spawn(move || run_acp(reader, writer, cmd_tx, evt_rx));

        let mut cmds = Vec::new();
        for cmd in cmd_rx.iter() {
            let is_generate = matches!(cmd, AgentCommand::Generate { .. });
            cmds.push(cmd);
            if is_generate {
                for evt in scripted.drain(..) {
                    let _ = evt_tx.send(evt);
                }
            }
        }
        handle.join().unwrap().unwrap();

        let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        let msgs = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        (msgs, cmds)
    }

    fn line(v: serde_json::Value) -> String {
        format!("{v}\n")
    }

    #[test]
    fn initialize_negotiates_version_and_reports_capabilities() {
        let input = line(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": 2, "clientCapabilities": {}}
        }));
        let (out, cmds) = drive(&input, vec![]);
        assert!(cmds.is_empty());
        let resp = &out[0];
        assert_eq!(resp.id, Some(RpcId::Num(1)));
        let result = resp.result.as_ref().unwrap();
        assert_eq!(result["protocolVersion"], 2);
        assert_eq!(result["agentInfo"]["name"], "grim");
        assert_eq!(result["agentCapabilities"]["loadSession"], false);
    }

    #[test]
    fn new_session_returns_an_id() {
        let input = line(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "session/new",
            "params": {"cwd": "/tmp", "mcpServers": []}
        }));
        let (out, _) = drive(&input, vec![]);
        assert_eq!(out[0].result.as_ref().unwrap()["sessionId"], "session-1");
    }

    #[test]
    fn prompt_streams_text_and_resolves_at_turn_end() {
        let input = [
            line(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
                "params":{"cwd":"/tmp","mcpServers":[]}})),
            line(serde_json::json!({"jsonrpc":"2.0","id":2,"method":"session/prompt",
                "params":{"sessionId":"session-1","prompt":[{"type":"text","text":"hi"}]}})),
        ]
        .concat();
        let events = vec![
            AgentEvent::Token { text: "hel".into() },
            AgentEvent::Token { text: "lo".into() },
            AgentEvent::TurnComplete { stats: stats() },
        ];
        let (out, cmds) = drive(&input, events);
        assert!(cmds.iter().any(|c| matches!(c, AgentCommand::Generate { .. })));
        let updates: Vec<_> = out
            .iter()
            .filter(|m| m.method.as_deref() == Some("session/update"))
            .collect();
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].params.as_ref().unwrap()["update"]["sessionUpdate"], "agent_message_chunk");
        assert_eq!(updates[0].params.as_ref().unwrap()["update"]["content"]["text"], "hel");
        let resp = out.iter().find(|m| m.id == Some(RpcId::Num(2))).unwrap();
        assert!(resp.result.is_some(), "unexpected response: {resp:?}");
        assert_eq!(resp.result.as_ref().unwrap()["stopReason"], "end_turn");
    }

    #[test]
    fn second_prompt_while_active_is_rejected() {
        let input = [
            line(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
                "params":{"cwd":"/tmp","mcpServers":[]}})),
            line(serde_json::json!({"jsonrpc":"2.0","id":2,"method":"session/prompt",
                "params":{"sessionId":"session-1","prompt":[{"type":"text","text":"one"}]}})),
            line(serde_json::json!({"jsonrpc":"2.0","id":3,"method":"session/prompt",
                "params":{"sessionId":"session-1","prompt":[{"type":"text","text":"two"}]}})),
        ]
        .concat();
        let (out, _) = drive(&input, vec![AgentEvent::TurnComplete { stats: stats() }]);
        let second = out.iter().find(|m| m.id == Some(RpcId::Num(3))).unwrap();
        assert_eq!(second.error.as_ref().unwrap().code, acp::error_codes::SERVER_ERROR);
        assert!(second.error.as_ref().unwrap().message.contains("in progress"));
    }

    #[test]
    fn cancel_notification_forwards_to_the_runtime() {
        let input = [
            line(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
                "params":{"cwd":"/tmp","mcpServers":[]}})),
            line(serde_json::json!({"jsonrpc":"2.0","id":2,"method":"session/prompt",
                "params":{"sessionId":"session-1","prompt":[{"type":"text","text":"go"}]}})),
            line(serde_json::json!({"jsonrpc":"2.0","method":"session/cancel",
                "params":{"sessionId":"session-1"}})),
        ]
        .concat();
        let (out, cmds) = drive(&input, vec![AgentEvent::TurnComplete { stats: stats() }]);
        assert!(cmds.iter().any(|c| matches!(c, AgentCommand::Cancel)));
        let resp = out.iter().find(|m| m.id == Some(RpcId::Num(2))).unwrap();
        assert_eq!(resp.result.as_ref().unwrap()["stopReason"], "cancelled");
    }

    #[test]
    fn unknown_method_is_method_not_found() {
        let input = line(serde_json::json!({"jsonrpc":"2.0","id":9,"method":"nope"}));
        let (out, _) = drive(&input, vec![]);
        assert_eq!(out[0].error.as_ref().unwrap().code, acp::error_codes::METHOD_NOT_FOUND);
    }

    #[test]
    fn pending_tool_call_is_refused_so_the_turn_cannot_block() {
        let input = [
            line(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
                "params":{"cwd":"/tmp","mcpServers":[]}})),
            line(serde_json::json!({"jsonrpc":"2.0","id":2,"method":"session/prompt",
                "params":{"sessionId":"session-1","prompt":[{"type":"text","text":"write"}]}})),
        ]
        .concat();
        let events = vec![
            AgentEvent::ToolCall {
                call_id: "c1".into(),
                name: "write_file".into(),
                arguments: "{}".into(),
            },
            AgentEvent::TurnComplete { stats: stats() },
        ];
        let (out, cmds) = drive(&input, events);
        assert!(cmds.iter().any(|c| matches!(c, AgentCommand::ToolResult { call_id, .. } if call_id == "c1")));
        let tool_update = out
            .iter()
            .find(|m| {
                m.method.as_deref() == Some("session/update")
                    && m.params.as_ref().unwrap()["update"]["sessionUpdate"] == "tool_call"
            })
            .expect("tool_call update");
        assert_eq!(tool_update.params.as_ref().unwrap()["update"]["status"], "failed");
    }
}
