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

use crate::tui::sessions;
use grim_agent::runtime::{AgentCommand, AgentConfig, AgentEvent, ToolDecision};
use grim_agent::types::StopReason;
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
    {
        let mut mgr = mcp.lock().unwrap_or_else(|e| e.into_inner());
        mgr.set_lifecycle_senders(cmd_tx.clone(), evt_tx.clone());
    }
    let handle =
        grim_agent::runtime::spawn_agent(cfg, cmd_rx, evt_tx, permissions, mcp.clone());
    if let Some(name) = model {
        let _ = cmd_tx.send(AgentCommand::LoadModel { name });
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let result = run_acp(stdin, stdout.lock(), cmd_tx.clone(), evt_rx, mcp);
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
    mcp: grim_agent::mcp::manager::SharedMcp,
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
                    // Skip the malformed line and keep serving; the stream
                    // ends only on EOF or a transport error.
                    eprintln!("[acp] {e}");
                    if matches!(e, AcpRpcError::Io(_)) {
                        let _ = in_tx.send(None);
                        break;
                    }
                }
            }
        }
    });

    let mut server = Server::new(cmd_tx, mcp);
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
    /// Where the transcript is persisted.
    transcript_path: PathBuf,
    /// Working directory recorded for the session.
    cwd: String,
    /// Model selected through the config option, if any.
    model: Option<String>,
}

/// The prompt currently being generated.
struct ActivePrompt {
    /// The runtime turn this prompt drives.
    turn_id: u64,
    /// JSON-RPC id of the `session/prompt` request.
    request_id: RpcId,
    /// Owning session.
    session_id: String,
    /// Assistant text accumulated so far.
    text: String,
    /// A `session/cancel` arrived.
    cancelled: bool,
}

/// A `session/request_permission` request we sent and its tool call.
struct PendingPermission {
    turn_id: u64,
    call_id: String,
}

/// Protocol state machine.
struct Server {
    cmd_tx: Sender<AgentCommand>,
    mcp: grim_agent::mcp::manager::SharedMcp,
    next_session: u64,
    next_turn: u64,
    next_client_request: u64,
    sessions: HashMap<String, Session>,
    active: Option<ActivePrompt>,
    pending_permissions: HashMap<RpcId, PendingPermission>,
}

impl Server {
    fn new(cmd_tx: Sender<AgentCommand>, mcp: grim_agent::mcp::manager::SharedMcp) -> Self {
        Self {
            cmd_tx,
            mcp,
            next_session: 1,
            next_turn: 1,
            next_client_request: 1,
            sessions: HashMap::new(),
            active: None,
            pending_permissions: HashMap::new(),
        }
    }

    /// Dispatch one inbound JSON-RPC message.
    fn handle_inbound(
        &mut self,
        msg: RpcMessage,
        writer: &mut impl Write,
    ) -> Result<(), AcpRpcError> {
        if msg.method.is_none() {
            // A response to one of our client-directed requests.
            return self.handle_client_response(msg);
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
            "session/load" => self.load_session(params, writer).map(Some),
            "session/resume" => self.resume_session(params).map(Some),
            "session/list" => self.list_sessions(params).map(Some),
            "session/set_config_option" => self.set_config_option(params).map(Some),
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
                load_session: Some(true),
                prompt_capabilities: Some(acp::PromptCapabilities::default()),
                mcp_capabilities: Some(acp::McpCapabilities::default()),
                session_capabilities: Some(acp::SessionCapabilities {
                    list: Some(acp::EmptyCapability {}),
                    resume: Some(acp::EmptyCapability {}),
                    ..Default::default()
                }),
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
        let id = format!(
            "acp-{}-{}",
            chrono::Local::now().format("%Y%m%d-%H%M%S"),
            self.next_session
        );
        self.next_session += 1;
        if !req.additional_directories.is_empty() {
            eprintln!("[acp] additional directories are not sandboxed yet: {:?}", req.additional_directories);
        }
        let _ = self.cmd_tx.send(AgentCommand::SetSandboxRoot {
            root: PathBuf::from(&req.cwd),
        });
        self.connect_injected_servers(&req.mcp_servers);
        let transcript_path = sessions::sessions_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(format!("{id}.jsonl"));
        self.sessions.insert(
            id.clone(),
            Session {
                history: Vec::new(),
                transcript_path,
                cwd: req.cwd,
                model: None,
            },
        );
        let resp = acp::NewSessionResponse {
            session_id: id,
            config_options: Some(config_options(None)),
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
        let turn_id = self.next_turn;
        self.next_turn += 1;
        let _ = self.cmd_tx.send(AgentCommand::Generate {
            turn_id,
            messages: session.history.clone(),
        });
        self.active = Some(ActivePrompt {
            turn_id,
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
            AgentEvent::Token { text, .. } => {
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
            AgentEvent::Thinking { text, .. } => {
                if let Some(active) = &self.active {
                    let note = acp::SessionNotification {
                        session_id: active.session_id.clone(),
                        update: acp::SessionUpdate::AgentThoughtChunk {
                            content: acp::ContentBlock::Text { text },
                        },
                    };
                    self.notify(writer, note)?;
                }
            }
            AgentEvent::TurnComplete { stats, .. } => {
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
                    // Persist the conversation so it can be listed and resumed.
                    if let Some(session) = self.sessions.get(&active.session_id) {
                        if let Err(e) = save_history(
                            &session.transcript_path,
                            &session.history,
                            &session.cwd,
                            session.model.as_deref(),
                        ) {
                            eprintln!("[acp] autosave failed: {e}");
                        }
                    }
                    // Permission requests of a finished turn can no longer be answered.
                    self.pending_permissions
                        .retain(|_, pending| pending.turn_id != active.turn_id);
                    let stop_reason = map_stop_reason(stats.stop_reason, active.cancelled || stats.cancelled);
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
            AgentEvent::ToolCall {
                turn_id,
                call_id,
                name,
                arguments,
            } => {
                let Some(session_id) = self.active.as_ref().map(|a| a.session_id.clone()) else {
                    // No turn is listening; refuse so the runtime cannot block.
                    let _ = self.cmd_tx.send(AgentCommand::ToolDecision {
                        turn_id,
                        call_id,
                        decision: ToolDecision::RejectOnce,
                    });
                    return Ok(());
                };
                let raw_input = serde_json::from_str(&arguments).ok();
                let kind = tool_kind(&name);
                let note = acp::SessionNotification {
                    session_id: session_id.clone(),
                    update: acp::SessionUpdate::ToolCall {
                        tool_call_id: call_id.clone(),
                        title: name.clone(),
                        kind: Some(kind),
                        status: Some(acp::ToolCallStatus::Pending),
                        raw_input: raw_input.clone(),
                        content: None,
                    },
                };
                self.notify(writer, note)?;
                let request_id = RpcId::Num(self.next_client_request as i64);
                self.next_client_request += 1;
                self.pending_permissions.insert(
                    request_id.clone(),
                    PendingPermission {
                        turn_id,
                        call_id: call_id.clone(),
                    },
                );
                let req = acp::RequestPermissionRequest {
                    session_id,
                    tool_call: acp::ToolCallUpdate {
                        tool_call_id: call_id,
                        kind: Some(kind),
                        status: Some(acp::ToolCallStatus::Pending),
                        title: Some(name),
                        raw_input,
                    },
                    options: vec![
                        acp::PermissionOption {
                            option_id: "allow_once".into(),
                            name: "Allow once".into(),
                            kind: acp::PermissionOptionKind::AllowOnce,
                        },
                        acp::PermissionOption {
                            option_id: "allow_always".into(),
                            name: "Always allow".into(),
                            kind: acp::PermissionOptionKind::AllowAlways,
                        },
                        acp::PermissionOption {
                            option_id: "reject_once".into(),
                            name: "Reject".into(),
                            kind: acp::PermissionOptionKind::RejectOnce,
                        },
                    ],
                };
                let params = serde_json::to_value(req).unwrap_or(serde_json::Value::Null);
                rpc::write_message(
                    writer,
                    &RpcMessage::request(request_id, "session/request_permission", params),
                )?;
            }
            AgentEvent::ToolExec {
                call_id, output, ..
            } => {
                if let Some(active) = &self.active {
                    let failed = output.starts_with("error:");
                    let note = acp::SessionNotification {
                        session_id: active.session_id.clone(),
                        update: acp::SessionUpdate::ToolCallUpdate {
                            tool_call_id: call_id,
                            status: Some(if failed {
                                acp::ToolCallStatus::Failed
                            } else {
                                acp::ToolCallStatus::Completed
                            }),
                            title: None,
                            content: Some(vec![acp::ToolCallContent::Content {
                                content: acp::ContentBlock::Text { text: output.clone() },
                            }]),
                            raw_output: None,
                        },
                    };
                    self.notify(writer, note)?;
                }
            }
            AgentEvent::McpStatus { line } => eprintln!("[mcp] {line}"),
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

    /// Connect the MCP servers the client injected for this session and hand
    /// the merged tool list to the runtime. Registered servers are
    /// process-global in the MVP; per-session pools are out of scope.
    fn connect_injected_servers(&mut self, servers: &[acp::McpServer]) {
        if servers.is_empty() {
            return;
        }
        let mut connected = false;
        if let Ok(mut mgr) = self.mcp.lock() {
            for server in servers {
                match server {
                    acp::McpServer::Stdio { name, command, args, env } => {
                        let cfg = grim_agent::mcp::manager::ServerConfig {
                            command: Some(command.clone()),
                            args: args.clone(),
                            env: env
                                .iter()
                                .map(|e| (e.name.clone(), e.value.clone()))
                                .collect(),
                            ..Default::default()
                        };
                        mgr.register_session_server(name, cfg);
                        connected = true;
                    }
                    acp::McpServer::Http { name, .. } => {
                        eprintln!("[acp] mcp server '{name}': http transport is not implemented yet");
                    }
                }
            }
            if connected {
                let mut tools = grim_agent::tools::coding_tools();
                tools.extend(mgr.tool_defs());
                let _ = self.cmd_tx.send(AgentCommand::SetTools { tools });
            }
        }
    }

    /// Find a stored transcript by its session id (the file stem).
    fn find_session(&self, id: &str) -> Result<PathBuf, (i64, String)> {
        sessions::list_sessions()
            .into_iter()
            .find(|m| m.path.file_stem().and_then(|s| s.to_str()) == Some(id))
            .map(|m| m.path)
            .ok_or_else(|| {
                (
                    acp::error_codes::INVALID_PARAMS,
                    format!("unknown session: {id}"),
                )
            })
    }

    /// `session/list`: stored transcripts, newest first, optionally filtered by cwd.
    fn list_sessions(&mut self, params: serde_json::Value) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::ListSessionsRequest =
            serde_json::from_value(params).map_err(invalid_params)?;
        let mut out = Vec::new();
        for meta in sessions::list_sessions() {
            let Some(stem) = meta.path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let side = read_session_meta(&meta.path);
            let cwd = side.as_ref().map(|m| m.cwd.clone()).unwrap_or_else(|| {
                std::env::current_dir()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
            if let Some(filter) = &req.cwd {
                if &cwd != filter {
                    continue;
                }
            }
            out.push(acp::SessionInfo {
                session_id: stem.to_string(),
                cwd,
                title: Some(meta.title.clone()),
                updated_at: chrono::DateTime::from_timestamp(meta.modified as i64, 0)
                    .map(|d| d.to_rfc3339()),
            });
        }
        serde_json::to_value(acp::ListSessionsResponse {
            sessions: out,
            next_cursor: None,
        })
        .map_err(internal)
    }

    /// `session/load`: restore a stored session and replay it to the client.
    fn load_session(
        &mut self,
        params: serde_json::Value,
        writer: &mut impl Write,
    ) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::LoadSessionRequest = serde_json::from_value(params).map_err(invalid_params)?;
        let path = self.find_session(&req.session_id)?;
        let (_nodes, messages) = crate::tui::import_transcript(&path.to_string_lossy())
            .map_err(|e| (acp::error_codes::INVALID_PARAMS, format!("cannot load session: {e}")))?;
        let _ = self.cmd_tx.send(AgentCommand::SetSandboxRoot {
            root: PathBuf::from(&req.cwd),
        });
        for msg in &messages {
            replay_message(msg, &req.session_id, writer).map_err(|e| {
                (acp::error_codes::SERVER_ERROR, format!("replay failed: {e}"))
            })?;
        }
        let model = read_session_meta(&path).and_then(|m| m.model);
        self.sessions.insert(
            req.session_id,
            Session {
                history: messages,
                transcript_path: path,
                cwd: req.cwd,
                model: model.clone(),
            },
        );
        serde_json::to_value(acp::LoadSessionResponse {
            config_options: Some(config_options(model.as_deref())),
        })
        .map_err(internal)
    }

    /// `session/resume`: restore a stored session without replaying it.
    fn resume_session(&mut self, params: serde_json::Value) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::ResumeSessionRequest =
            serde_json::from_value(params).map_err(invalid_params)?;
        let path = self.find_session(&req.session_id)?;
        let (_nodes, messages) = crate::tui::import_transcript(&path.to_string_lossy())
            .map_err(|e| (acp::error_codes::INVALID_PARAMS, format!("cannot resume session: {e}")))?;
        let _ = self.cmd_tx.send(AgentCommand::SetSandboxRoot {
            root: PathBuf::from(&req.cwd),
        });
        let model = read_session_meta(&path).and_then(|m| m.model);
        self.sessions.insert(
            req.session_id,
            Session {
                history: messages,
                transcript_path: path,
                cwd: req.cwd,
                model: model.clone(),
            },
        );
        serde_json::to_value(acp::ResumeSessionResponse {
            config_options: Some(config_options(model.as_deref())),
        })
        .map_err(internal)
    }

    /// `session/set_config_option`: select the model for a session.
    fn set_config_option(&mut self, params: serde_json::Value) -> Result<serde_json::Value, (i64, String)> {
        let req: acp::SetSessionConfigOptionRequest =
            serde_json::from_value(params).map_err(invalid_params)?;
        let Some(session) = self.sessions.get_mut(&req.session_id) else {
            return Err((
                acp::error_codes::INVALID_PARAMS,
                format!("unknown session: {}", req.session_id),
            ));
        };
        if req.config_id != "model" {
            return Err((
                acp::error_codes::INVALID_PARAMS,
                format!("unknown config option: {}", req.config_id),
            ));
        }
        session.model = Some(req.value.clone());
        let model = req.value;
        let _ = self.cmd_tx.send(AgentCommand::LoadModel {
            name: model.clone(),
        });
        serde_json::to_value(acp::SetSessionConfigOptionResponse {
            config_options: config_options(Some(&model)),
        })
        .map_err(internal)
    }

    /// Handle a response from the client (permission outcomes).
    fn handle_client_response(&mut self, msg: RpcMessage) -> Result<(), AcpRpcError> {
        let Some(id) = msg.id else { return Ok(()) };
        let Some(pending) = self.pending_permissions.remove(&id) else {
            return Ok(());
        };
        let decision = if msg.error.is_some() {
            ToolDecision::RejectOnce
        } else {
            let outcome = msg
                .result
                .and_then(|v| serde_json::from_value::<acp::RequestPermissionResponse>(v).ok())
                .map(|r| r.outcome);
            match outcome {
                Some(acp::PermissionOutcome::Selected { option_id }) => match option_id.as_str() {
                    "allow_once" => ToolDecision::AllowOnce,
                    "allow_always" => ToolDecision::AllowAlways,
                    _ => ToolDecision::RejectOnce,
                },
                _ => ToolDecision::RejectOnce,
            }
        };
        let _ = self.cmd_tx.send(AgentCommand::ToolDecision {
            turn_id: pending.turn_id,
            call_id: pending.call_id,
            decision,
        });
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

/// Sidecar metadata written next to a stored transcript.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct SessionMetaFile {
    cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
}

fn read_session_meta(transcript: &std::path::Path) -> Option<SessionMetaFile> {
    let text = std::fs::read_to_string(transcript.with_extension("meta.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// Persist a conversation as JSONL (the format `import_transcript` reads) and
/// write its metadata sidecar.
fn save_history(
    path: &std::path::Path,
    history: &[ChatMessage],
    cwd: &str,
    model: Option<&str>,
) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut out = String::new();
    for m in history {
        match m.role.as_str() {
            "assistant" => {
                if !m.content.is_empty() {
                    out.push_str(&serde_json::json!({"role":"assistant","content":m.content}).to_string());
                    out.push('\n');
                }
                for c in m.tool_calls.iter().flatten() {
                    out.push_str(&serde_json::json!({
                        "role":"tool_call","content":"",
                        "tool_name":c.name,"tool_arguments":c.arguments,"tool_call_id":c.id
                    }).to_string());
                    out.push('\n');
                }
            }
            "tool" => {
                out.push_str(&serde_json::json!({
                    "role":"tool_result","content":m.content,
                    "tool_name":m.name,"tool_call_id":m.tool_call_id
                }).to_string());
                out.push('\n');
            }
            role => {
                out.push_str(&serde_json::json!({"role":role,"content":m.content}).to_string());
                out.push('\n');
            }
        }
    }
    std::fs::write(path, out)?;
    let meta = SessionMetaFile {
        cwd: cwd.to_string(),
        model: model.map(str::to_string),
    };
    std::fs::write(
        path.with_extension("meta.json"),
        serde_json::to_vec_pretty(&meta).unwrap_or_default(),
    )
}

/// The model select offered to clients.
fn config_options(current: Option<&str>) -> Vec<acp::SessionConfigOption> {
    let models = grim_core::catalog::list_local_models();
    if models.is_empty() {
        return Vec::new();
    }
    let current_value = current
        .map(str::to_string)
        .unwrap_or_else(|| models[0].name.clone());
    vec![acp::SessionConfigOption::Select {
        id: "model".into(),
        name: "Model".into(),
        description: Some("Local model used for this session".into()),
        current_value,
        options: models
            .iter()
            .map(|m| acp::SessionConfigSelectOption {
                value: m.name.clone(),
                name: m.name.clone(),
                description: None,
            })
            .collect(),
    }]
}

/// Replay one stored message as `session/update` notifications.
fn replay_message(
    m: &ChatMessage,
    session_id: &str,
    writer: &mut impl Write,
) -> Result<(), AcpRpcError> {
    fn send(
        writer: &mut impl Write,
        session_id: &str,
        update: acp::SessionUpdate,
    ) -> Result<(), AcpRpcError> {
        let note = acp::SessionNotification {
            session_id: session_id.to_string(),
            update,
        };
        let params = serde_json::to_value(note).unwrap_or(serde_json::Value::Null);
        rpc::write_message(writer, &RpcMessage::notification("session/update", params))?;
        Ok(())
    }
    match m.role.as_str() {
        "user" => send(
            writer,
            session_id,
            acp::SessionUpdate::UserMessageChunk {
                content: acp::ContentBlock::Text { text: m.content.clone() },
            },
        ),
        "assistant" => {
            if !m.content.is_empty() {
                send(
                    writer,
                    session_id,
                    acp::SessionUpdate::AgentMessageChunk {
                        content: acp::ContentBlock::Text { text: m.content.clone() },
                    },
                )?;
            }
            for c in m.tool_calls.iter().flatten() {
                send(
                    writer,
                    session_id,
                    acp::SessionUpdate::ToolCall {
                        tool_call_id: c.id.clone(),
                        title: c.name.clone(),
                        kind: Some(tool_kind(&c.name)),
                        status: Some(acp::ToolCallStatus::Completed),
                        raw_input: serde_json::from_str(&c.arguments).ok(),
                        content: None,
                    },
                )?;
            }
            Ok(())
        }
        "tool" => send(
            writer,
            session_id,
            acp::SessionUpdate::ToolCallUpdate {
                tool_call_id: m.tool_call_id.clone().unwrap_or_default(),
                status: Some(acp::ToolCallStatus::Completed),
                title: None,
                content: Some(vec![acp::ToolCallContent::Content {
                    content: acp::ContentBlock::Text { text: m.content.clone() },
                }]),
                raw_output: None,
            },
        ),
        // System preamble is not replayed.
        _ => Ok(()),
    }
}

/// Map the runtime's stop reason onto the ACP schema.
fn map_stop_reason(reason: StopReason, cancelled: bool) -> acp::StopReason {
    if cancelled {
        return acp::StopReason::Cancelled;
    }
    match reason {
        StopReason::EndTurn => acp::StopReason::EndTurn,
        StopReason::MaxTokens => acp::StopReason::MaxTokens,
        StopReason::MaxTurnRequests => acp::StopReason::MaxTurnRequests,
        StopReason::Refusal => acp::StopReason::Refusal,
        StopReason::Cancelled => acp::StopReason::Cancelled,
    }
}

/// ACP category for a grim tool name.
fn tool_kind(name: &str) -> acp::ToolKind {
    match name {
        "read_file" | "list_files" => acp::ToolKind::Read,
        "search_files" => acp::ToolKind::Search,
        "write_file" | "edit_file" => acp::ToolKind::Edit,
        "run_command" => acp::ToolKind::Execute,
        "update_tasks" => acp::ToolKind::Think,
        _ => acp::ToolKind::Other,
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
    use std::time::{Duration, Instant};

    /// Collects everything the server writes.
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

    /// Reader backed by a channel so a test can inject lines while the
    /// server runs (closing the channel is EOF).
    struct ChannelReader(Receiver<Vec<u8>>, Vec<u8>);

    impl Read for ChannelReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.1.is_empty() {
                match self.0.recv() {
                    Ok(chunk) => self.1 = chunk,
                    Err(_) => return Ok(0),
                }
            }
            let n = self.1.len().min(buf.len());
            buf[..n].copy_from_slice(&self.1[..n]);
            self.1.drain(..n);
            Ok(n)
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
            stop_reason: StopReason::EndTurn,
        }
    }

    /// A live `run_acp` instance a test can talk to from both ends.
    ///
    /// Lives serialize on the process-wide env lock and point
    /// `XDG_DATA_HOME` at an isolated directory for their lifetime, so
    /// parallel tests cannot collide on session ids or the session store.
    struct Live {
        in_tx: Sender<Vec<u8>>,
        out: Arc<Mutex<Vec<u8>>>,
        cmd_rx: Receiver<AgentCommand>,
        evt_tx: Sender<AgentEvent>,
        handle: std::thread::JoinHandle<Result<(), AcpRpcError>>,
        env_guard: Option<std::sync::MutexGuard<'static, ()>>,
    }

    impl Live {
        fn start() -> Self {
            Self::start_in(None)
        }

        /// Start with `XDG_DATA_HOME` set to `dir` (or a fresh temp dir when
        /// `None`). The directory lives until `close`.
        fn start_in(dir: Option<&std::path::Path>) -> Self {
            let env_guard = crate::tui::env_lock();
            match dir {
                Some(dir) => unsafe { std::env::set_var("XDG_DATA_HOME", dir) },
                None => {
                    let tmp = tempfile::tempdir().unwrap();
                    unsafe { std::env::set_var("XDG_DATA_HOME", tmp.path()) };
                    std::mem::forget(tmp); // cleaned up by the OS temp dir policy
                }
            }
            let (in_tx, in_rx) = std::sync::mpsc::channel();
            let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
            let (evt_tx, evt_rx) = std::sync::mpsc::channel();
            let out = Arc::new(Mutex::new(Vec::new()));
            let writer = SharedWriter(out.clone());
            let mcp = Arc::new(Mutex::new(grim_agent::mcp::manager::McpManager::load()));
            let handle = std::thread::spawn(move || {
                run_acp(ChannelReader(in_rx, Vec::new()), writer, cmd_tx, evt_rx, mcp)
            });
            Self { in_tx, out, cmd_rx, evt_tx, handle, env_guard: Some(env_guard) }
        }

        fn send(&self, v: serde_json::Value) {
            self.in_tx.send(format!("{v}\n").into_bytes()).unwrap();
        }

        fn msgs(&self) -> Vec<RpcMessage> {
            let text = String::from_utf8(self.out.lock().unwrap().clone()).unwrap();
            text.lines()
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect()
        }

        fn wait<F: Fn(&RpcMessage) -> bool>(&self, pred: F) -> RpcMessage {
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                if let Some(m) = self.msgs().into_iter().find(&pred) {
                    return m;
                }
                assert!(Instant::now() < deadline, "timed out waiting for a message");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        fn wait_update(&self, kind: &str) -> RpcMessage {
            self.wait(|m| {
                m.method.as_deref() == Some("session/update")
                    && m.params.as_ref().unwrap()["update"]["sessionUpdate"] == kind
            })
        }

        fn cmd(&self) -> AgentCommand {
            self.cmd_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("expected a command for the runtime")
        }

        /// Close stdin and return everything written plus the leftover commands.
        fn close(self) -> (Vec<RpcMessage>, Vec<AgentCommand>) {
            let Self { in_tx, out, cmd_rx, evt_tx: _, handle, env_guard } = self;
            drop(in_tx);
            handle.join().unwrap().unwrap();
            unsafe { std::env::remove_var("XDG_DATA_HOME") };
            drop(env_guard);
            let msgs = {
                let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
                text.lines()
                    .filter_map(|l| serde_json::from_str(l).ok())
                    .collect()
            };
            (msgs, cmd_rx.try_iter().collect())
        }
    }

    /// Send `session/new` and return the new session id.
    fn open_session(live: &Live) -> String {
        live.send(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
            "params":{"cwd":"/tmp","mcpServers":[]}}));
        let id = live
            .wait(|m| m.id == Some(RpcId::Num(1)))
            .result
            .unwrap()["sessionId"]
            .as_str()
            .unwrap()
            .to_string();
        // session/new retargets the sandbox before the caller does anything else.
        assert!(matches!(live.cmd(), AgentCommand::SetSandboxRoot { .. }));
        id
    }

    fn prompt(live: &Live, id: u64, session: &str, text: &str) {
        live.send(serde_json::json!({"jsonrpc":"2.0","id":id,"method":"session/prompt",
            "params":{"sessionId":session,"prompt":[{"type":"text","text":text}]}}));
    }

    #[test]
    fn initialize_negotiates_version_and_reports_capabilities() {
        let live = Live::start();
        live.send(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize",
            "params":{"protocolVersion":2,"clientCapabilities":{}}}));
        let resp = live.wait(|m| m.id == Some(RpcId::Num(1)));
        let r = resp.result.unwrap();
        assert_eq!(r["protocolVersion"], 2);
        assert_eq!(r["agentInfo"]["name"], "grim");
        assert_eq!(r["agentCapabilities"]["loadSession"], true);
        assert!(r["agentCapabilities"]["sessionCapabilities"]["list"].is_object());
        assert!(r["agentCapabilities"]["sessionCapabilities"]["resume"].is_object());
        let (_, cmds) = live.close();
        assert!(cmds.is_empty());
    }

    #[test]
    fn new_session_returns_an_id_and_config_options() {
        let live = Live::start();
        live.send(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
            "params":{"cwd":"/tmp","mcpServers":[]}}));
        let r = live.wait(|m| m.id == Some(RpcId::Num(1))).result.unwrap();
        assert!(r["sessionId"].as_str().unwrap().starts_with("acp-"));
        assert!(r["configOptions"].is_array());
        assert!(matches!(live.cmd(), AgentCommand::SetSandboxRoot { .. }));
        live.close();
    }

    #[test]
    fn prompt_streams_text_and_resolves_at_turn_end() {
        let live = Live::start();
        let session = open_session(&live);
        prompt(&live, 2, &session, "hi");
        assert!(matches!(live.cmd(), AgentCommand::Generate { .. }));
        live.evt_tx.send(AgentEvent::Token { turn_id: 1, text: "hel".into() }).unwrap();
        live.evt_tx.send(AgentEvent::Token { turn_id: 1, text: "lo".into() }).unwrap();
        live.evt_tx.send(AgentEvent::TurnComplete { turn_id: 1, stats: stats() }).unwrap();
        let resp = live.wait(|m| m.id == Some(RpcId::Num(2)));
        assert_eq!(resp.result.unwrap()["stopReason"], "end_turn");
        let upd = live.wait_update("agent_message_chunk");
        assert_eq!(upd.params.unwrap()["update"]["content"]["text"], "hel");
        live.close();
    }

    #[test]
    fn thought_chunks_map_to_agent_thought_chunk() {
        let live = Live::start();
        let session = open_session(&live);
        prompt(&live, 2, &session, "hi");
        let _ = live.cmd();
        live.evt_tx.send(AgentEvent::Thinking { turn_id: 1, text: "why".into() }).unwrap();
        let upd = live.wait_update("agent_thought_chunk");
        assert_eq!(upd.params.unwrap()["update"]["content"]["text"], "why");
        live.evt_tx.send(AgentEvent::TurnComplete { turn_id: 1, stats: stats() }).unwrap();
        live.wait(|m| m.id == Some(RpcId::Num(2)));
        live.close();
    }

    #[test]
    fn second_prompt_while_active_is_rejected() {
        let live = Live::start();
        let session = open_session(&live);
        prompt(&live, 2, &session, "one");
        let _ = live.cmd();
        prompt(&live, 3, &session, "two");
        let second = live.wait(|m| m.id == Some(RpcId::Num(3)));
        let err = second.error.unwrap();
        assert_eq!(err.code, acp::error_codes::SERVER_ERROR);
        assert!(err.message.contains("in progress"));
        live.evt_tx.send(AgentEvent::TurnComplete { turn_id: 1, stats: stats() }).unwrap();
        live.wait(|m| m.id == Some(RpcId::Num(2)));
        live.close();
    }

    #[test]
    fn cancel_notification_forwards_to_the_runtime() {
        let live = Live::start();
        let session = open_session(&live);
        prompt(&live, 2, &session, "go");
        let _ = live.cmd();
        live.send(serde_json::json!({"jsonrpc":"2.0","method":"session/cancel",
            "params":{"sessionId": session}}));
        assert!(matches!(live.cmd(), AgentCommand::Cancel));
        live.evt_tx.send(AgentEvent::TurnComplete { turn_id: 1, stats: stats() }).unwrap();
        let resp = live.wait(|m| m.id == Some(RpcId::Num(2)));
        assert_eq!(resp.result.unwrap()["stopReason"], "cancelled");
        live.close();
    }

    #[test]
    fn unknown_method_is_method_not_found() {
        let live = Live::start();
        live.send(serde_json::json!({"jsonrpc":"2.0","id":9,"method":"nope"}));
        let resp = live.wait(|m| m.id == Some(RpcId::Num(9)));
        assert_eq!(resp.error.unwrap().code, acp::error_codes::METHOD_NOT_FOUND);
        live.close();
    }

    #[test]
    fn tool_call_asks_for_permission_and_the_answer_becomes_a_decision() {
        let live = Live::start();
        let session = open_session(&live);
        prompt(&live, 2, &session, "write");
        let _ = live.cmd();
        live.evt_tx
            .send(AgentEvent::ToolCall {
                turn_id: 1,
                call_id: "c1".into(),
                name: "write_file".into(),
                arguments: "{}".into(),
            })
            .unwrap();
        let tool_update = live.wait_update("tool_call");
        assert_eq!(tool_update.params.unwrap()["update"]["status"], "pending");
        let perm = live.wait(|m| m.method.as_deref() == Some("session/request_permission"));
        assert_eq!(perm.params.as_ref().unwrap()["options"].as_array().unwrap().len(), 3);
        live.send(serde_json::json!({"jsonrpc":"2.0","id":perm.id,
            "result":{"outcome":{"outcome":"selected","optionId":"allow_always"}}}));
        match live.cmd() {
            AgentCommand::ToolDecision { call_id, decision, .. } => {
                assert_eq!(call_id, "c1");
                assert_eq!(decision, ToolDecision::AllowAlways);
            }
            other => panic!("expected ToolDecision, got {other:?}"),
        }
        live.evt_tx.send(AgentEvent::TurnComplete { turn_id: 1, stats: stats() }).unwrap();
        live.wait(|m| m.id == Some(RpcId::Num(2)));
        live.close();
    }

    #[test]
    fn injected_mcp_server_tools_reach_the_runtime() {
        let work = tempfile::tempdir().unwrap();
        let script = work.path().join("srv.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
read _init
printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"fake","version":"9"}}}'
read _notif
read _list
printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"t","description":"d","inputSchema":{"type":"object"}}]}}'
read _hold
"#,
        )
        .unwrap();
        let live = Live::start();
        live.send(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/new",
            "params":{"cwd":"/tmp","mcpServers":[{"type":"stdio","name":"inj","command":"sh",
                "args":[script.to_string_lossy()]}]}}));
        live.wait(|m| m.id == Some(RpcId::Num(1)));
        assert!(matches!(live.cmd(), AgentCommand::SetSandboxRoot { .. }));
        match live.cmd() {
            AgentCommand::SetTools { tools } => assert!(
                tools.iter().any(|t| t.function.name == "mcp_inj_t"),
                "injected tool missing: {:?}",
                tools.iter().map(|t| &t.function.name).collect::<Vec<_>>()
            ),
            other => panic!("expected SetTools, got {other:?}"),
        }
        live.close();
    }

    #[test]
    fn session_save_list_and_load_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let live = Live::start_in(Some(dir.path()));
        let session = open_session(&live);
        prompt(&live, 2, &session, "remember me");
        let _ = live.cmd();
        live.evt_tx.send(AgentEvent::Token { turn_id: 1, text: "saved answer".into() }).unwrap();
        live.evt_tx.send(AgentEvent::TurnComplete { turn_id: 1, stats: stats() }).unwrap();
        live.wait(|m| m.id == Some(RpcId::Num(2)));
        live.close();

        let live = Live::start_in(Some(dir.path()));
        live.send(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"session/list","params":{}}));
        let listed = live.wait(|m| m.id == Some(RpcId::Num(1))).result.unwrap();
        let entries = listed["sessions"].as_array().unwrap();
        assert!(entries.iter().any(|e| e["sessionId"] == session.as_str()),
            "saved session must be listed: {entries:?}");

        live.send(serde_json::json!({"jsonrpc":"2.0","id":2,"method":"session/load",
            "params":{"sessionId":session,"cwd":"/tmp","mcpServers":[]}}));
        let loaded = live.wait(|m| m.id == Some(RpcId::Num(2))).result.unwrap();
        assert!(loaded["configOptions"].is_array());
        let replay = live.wait_update("agent_message_chunk");
        assert_eq!(replay.params.unwrap()["update"]["content"]["text"], "saved answer");
        live.close();
    }

    #[test]
    fn set_config_option_loads_the_model() {
        let live = Live::start();
        let session = open_session(&live);
        live.send(serde_json::json!({"jsonrpc":"2.0","id":2,"method":"session/set_config_option",
            "params":{"sessionId":session,"configId":"model","value":"some-model"}}));
        let resp = live.wait(|m| m.id == Some(RpcId::Num(2))).result.unwrap();
        assert!(resp["configOptions"].is_array());
        match live.cmd() {
            AgentCommand::LoadModel { name } => assert_eq!(name, "some-model"),
            other => panic!("expected LoadModel, got {other:?}"),
        }
        live.close();
    }
}
