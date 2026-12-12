//! ACP (Agent Client Protocol) wire types, v2.
//!
//! Only the subset grim speaks is modelled. Field names follow the protocol
//! schema exactly (`protocolVersion`, `sessionId`, `toolCallId`, `stopReason`,
//! `sessionUpdate`, ...). Unknown fields are ignored on read, so a newer
//! client can send extra data without breaking grim.

use serde::{Deserialize, Serialize};

/// ACP protocol version grim implements (the client sends its own; the lower
/// common version is negotiated by the server).
pub const PROTOCOL_VERSION: u16 = 2;

/// JSON-RPC error codes used by the ACP frontend.
pub mod error_codes {
    /// Method not found.
    pub const METHOD_NOT_FOUND: i64 = -32601;
    /// Invalid params.
    pub const INVALID_PARAMS: i64 = -32602;
    /// Parse error (malformed JSON).
    pub const PARSE_ERROR: i64 = -32700;
    /// Application error range (e.g. a prompt already in progress).
    pub const SERVER_ERROR: i64 = -32000;
}

/// A marker capability that serializes as `{}` (presence means supported).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmptyCapability {}

// ---------------------------------------------------------------------------
// initialize
// ---------------------------------------------------------------------------

/// `initialize` request from the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitializeRequest {
    /// The client's protocol version.
    #[serde(rename = "protocolVersion")]
    pub protocol_version: u16,
    /// Client capabilities (not inspected yet).
    #[serde(rename = "clientCapabilities", default)]
    pub client_capabilities: Option<serde_json::Value>,
}

/// `initialize` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitializeResponse {
    /// The negotiated protocol version.
    #[serde(rename = "protocolVersion")]
    pub protocol_version: u16,
    /// What the agent supports.
    #[serde(rename = "agentCapabilities", default, skip_serializing_if = "Option::is_none")]
    pub agent_capabilities: Option<AgentCapabilities>,
    /// Authentication methods (empty: local agent, no auth).
    #[serde(rename = "authMethods", default, skip_serializing_if = "Vec::is_empty")]
    pub auth_methods: Vec<serde_json::Value>,
    /// Agent name and version.
    #[serde(rename = "agentInfo", default, skip_serializing_if = "Option::is_none")]
    pub agent_info: Option<Implementation>,
}

/// Agent capabilities advertised during `initialize`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCapabilities {
    /// Whether `session/load` is supported.
    #[serde(rename = "loadSession", default, skip_serializing_if = "Option::is_none")]
    pub load_session: Option<bool>,
    /// Modalities accepted in prompts.
    #[serde(rename = "promptCapabilities", default, skip_serializing_if = "Option::is_none")]
    pub prompt_capabilities: Option<PromptCapabilities>,
    /// MCP transports the agent can consume.
    #[serde(rename = "mcpCapabilities", default, skip_serializing_if = "Option::is_none")]
    pub mcp_capabilities: Option<McpCapabilities>,
    /// Session-management capabilities (`list`, `resume`, `fork`, ...).
    #[serde(rename = "sessionCapabilities", default, skip_serializing_if = "Option::is_none")]
    pub session_capabilities: Option<SessionCapabilities>,
}

/// Prompt modalities.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCapabilities {
    /// Image content blocks.
    #[serde(default)]
    pub image: bool,
    /// Audio content blocks.
    #[serde(default)]
    pub audio: bool,
    /// Embedded resource context.
    #[serde(rename = "embeddedContext", default)]
    pub embedded_context: bool,
}

/// MCP transports the agent can consume.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpCapabilities {
    /// Streamable HTTP.
    #[serde(default)]
    pub http: bool,
    /// Server-sent events.
    #[serde(default)]
    pub sse: bool,
    /// MCP-over-ACP.
    #[serde(default)]
    pub acp: bool,
}

/// Session-management capabilities; presence of a field means supported.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCapabilities {
    /// `session/list`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list: Option<EmptyCapability>,
    /// `session/resume`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<EmptyCapability>,
    /// `session/fork`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<EmptyCapability>,
    /// `session/close`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub close: Option<EmptyCapability>,
}

/// Agent (or client) name and version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Implementation {
    /// Machine name, e.g. `grim`.
    pub name: String,
    /// Human title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Version string.
    pub version: String,
}

// ---------------------------------------------------------------------------
// session/new
// ---------------------------------------------------------------------------

/// `session/new` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewSessionRequest {
    /// Working directory; becomes the tool sandbox root.
    pub cwd: String,
    /// Extra roots (recorded; only `cwd` is sandboxed in the MVP).
    #[serde(rename = "additionalDirectories", default)]
    pub additional_directories: Vec<String>,
    /// MCP servers the client wants the agent to use.
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: Vec<McpServer>,
}

/// An MCP server handed to the agent at session creation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpServer {
    /// Child process over stdio.
    Stdio {
        /// Server name (used in tool prefixes).
        name: String,
        /// Executable.
        command: String,
        /// Arguments.
        #[serde(default)]
        args: Vec<String>,
        /// Environment variables.
        #[serde(default)]
        env: Vec<EnvVariable>,
    },
    /// Streamable HTTP endpoint.
    Http {
        /// Server name.
        name: String,
        /// Endpoint URL.
        url: String,
        /// Request headers.
        #[serde(default)]
        headers: Vec<HttpHeader>,
    },
}

/// One environment variable for a stdio MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvVariable {
    /// Variable name.
    pub name: String,
    /// Variable value.
    pub value: String,
}

/// One HTTP header for an HTTP MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpHeader {
    /// Header name.
    pub name: String,
    /// Header value.
    pub value: String,
}

/// `session/new` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewSessionResponse {
    /// Opaque session id.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// Selectable configuration (model, mode, ...).
    #[serde(rename = "configOptions", default, skip_serializing_if = "Option::is_none")]
    pub config_options: Option<Vec<SessionConfigOption>>,
}

/// One configuration option offered to the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionConfigOption {
    /// A single-choice option.
    Select {
        /// Stable id, e.g. `model`.
        id: String,
        /// Display name.
        name: String,
        /// Optional description.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// Currently selected value.
        #[serde(rename = "currentValue")]
        current_value: String,
        /// Available values.
        options: Vec<SessionConfigSelectOption>,
    },
}

/// One choice of a select config option.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionConfigSelectOption {
    /// Value sent back in `session/set_config_option`.
    pub value: String,
    /// Display name.
    pub name: String,
    /// Optional description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// `session/load` request: replay a stored session into the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadSessionRequest {
    /// MCP servers to use for the resumed session.
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: Vec<McpServer>,
    /// Working directory.
    pub cwd: String,
    /// Extra roots.
    #[serde(rename = "additionalDirectories", default)]
    pub additional_directories: Vec<String>,
    /// The stored session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
}

/// `session/load` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadSessionResponse {
    /// Selectable configuration.
    #[serde(rename = "configOptions", default, skip_serializing_if = "Option::is_none")]
    pub config_options: Option<Vec<SessionConfigOption>>,
}

/// `session/resume` request: continue a stored session without replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumeSessionRequest {
    /// The stored session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// Working directory.
    pub cwd: String,
    /// Extra roots.
    #[serde(rename = "additionalDirectories", default)]
    pub additional_directories: Vec<String>,
    /// MCP servers.
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: Vec<McpServer>,
}

/// `session/resume` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumeSessionResponse {
    /// Selectable configuration.
    #[serde(rename = "configOptions", default, skip_serializing_if = "Option::is_none")]
    pub config_options: Option<Vec<SessionConfigOption>>,
}

/// `session/list` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListSessionsRequest {
    /// Filter by working directory.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Pagination cursor (not used yet).
    #[serde(default)]
    pub cursor: Option<String>,
}

/// One stored session in a list response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionInfo {
    /// Stable session id (the stored transcript's stem).
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// Working directory recorded when the session was saved.
    pub cwd: String,
    /// Display title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Last update, RFC 3339.
    #[serde(rename = "updatedAt", default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

/// `session/list` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListSessionsResponse {
    /// Matching sessions, newest first.
    pub sessions: Vec<SessionInfo>,
    /// Pagination cursor (not used yet).
    #[serde(rename = "nextCursor", default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// `session/set_config_option` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetSessionConfigOptionResponse {
    /// The full option list with the new selection.
    #[serde(rename = "configOptions")]
    pub config_options: Vec<SessionConfigOption>,
}

/// `session/set_config_option` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetSessionConfigOptionRequest {
    /// Target session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// Option id.
    #[serde(rename = "configId")]
    pub config_id: String,
    /// New value.
    pub value: String,
}

// ---------------------------------------------------------------------------
// session/prompt
// ---------------------------------------------------------------------------

/// `session/prompt` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptRequest {
    /// Target session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// The user turn.
    pub prompt: Vec<ContentBlock>,
}

/// One block of prompt or tool content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Plain text.
    Text {
        /// The text.
        text: String,
    },
    /// A block grim does not handle yet (image, audio, resource, ...).
    #[serde(other)]
    Unsupported,
}

/// `session/prompt` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptResponse {
    /// Why the turn ended.
    #[serde(rename = "stopReason")]
    pub stop_reason: StopReason,
    /// Token usage, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<serde_json::Value>,
}

/// Why a prompt turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The turn ended successfully.
    EndTurn,
    /// The agent hit its token limit.
    MaxTokens,
    /// The agent hit its request limit for the turn.
    MaxTurnRequests,
    /// The agent refused to continue.
    Refusal,
    /// The client sent `session/cancel`.
    Cancelled,
}

/// `session/cancel` notification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CancelNotification {
    /// Target session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
}

// ---------------------------------------------------------------------------
// session/update
// ---------------------------------------------------------------------------

/// `session/update` notification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionNotification {
    /// Target session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// The update payload.
    pub update: SessionUpdate,
}

/// One update in a prompt turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "sessionUpdate", rename_all = "snake_case")]
pub enum SessionUpdate {
    /// A chunk of user text (used when replaying a stored session).
    UserMessageChunk {
        /// The chunk.
        content: ContentBlock,
    },
    /// A chunk of assistant-visible text.
    AgentMessageChunk {
        /// The chunk.
        content: ContentBlock,
    },
    /// A chunk of assistant reasoning.
    AgentThoughtChunk {
        /// The chunk.
        content: ContentBlock,
    },
    /// A tool call has been created.
    ToolCall {
        /// Correlates with the tool result and permission requests.
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        /// Human-readable summary.
        title: String,
        /// Category.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kind: Option<ToolKind>,
        /// Execution status.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ToolCallStatus>,
        /// The arguments the agent passed.
        #[serde(rename = "rawInput", default, skip_serializing_if = "Option::is_none")]
        raw_input: Option<serde_json::Value>,
        /// Content produced so far.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<Vec<ToolCallContent>>,
    },
    /// A tool call changed (progress, completion, failure).
    ToolCallUpdate {
        /// The call this updates.
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        /// New status.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ToolCallStatus>,
        /// Updated title.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        /// Output content.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<Vec<ToolCallContent>>,
        /// Structured output.
        #[serde(rename = "rawOutput", default, skip_serializing_if = "Option::is_none")]
        raw_output: Option<serde_json::Value>,
    },
    /// An update grim does not handle yet.
    #[serde(other)]
    Unknown,
}

/// Category of a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// Reading files or data.
    Read,
    /// Modifying files or content.
    Edit,
    /// Removing files or data.
    Delete,
    /// Moving or renaming.
    Move,
    /// Searching for information.
    Search,
    /// Running commands or code.
    Execute,
    /// Internal reasoning or planning.
    Think,
    /// Retrieving external data.
    Fetch,
    /// Switching the session mode.
    SwitchMode,
    /// Anything else.
    #[serde(other)]
    Other,
}

/// Execution status of a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallStatus {
    /// Not started (streaming input or awaiting approval).
    Pending,
    /// Running.
    InProgress,
    /// Finished successfully.
    Completed,
    /// Failed with an error.
    Failed,
}

/// Content attached to a tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolCallContent {
    /// Structured content (usually text).
    Content {
        /// The block.
        content: ContentBlock,
    },
    /// A file diff.
    Diff {
        /// File path.
        path: String,
        /// Old text (`None` for a new file).
        #[serde(rename = "oldText", default, skip_serializing_if = "Option::is_none")]
        old_text: Option<String>,
        /// New text.
        #[serde(rename = "newText")]
        new_text: String,
    },
    /// Anything else (e.g. a terminal reference).
    #[serde(other)]
    Unknown,
}

// ---------------------------------------------------------------------------
// session/request_permission (client request)
// ---------------------------------------------------------------------------

/// `session/request_permission` request, sent by the agent to the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestPermissionRequest {
    /// Target session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// The pending call.
    #[serde(rename = "toolCall")]
    pub tool_call: ToolCallUpdate,
    /// Choices for the user.
    pub options: Vec<PermissionOption>,
}

/// A pending tool call shown in a permission request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallUpdate {
    /// The call id.
    #[serde(rename = "toolCallId")]
    pub tool_call_id: String,
    /// Category.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ToolKind>,
    /// Status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ToolCallStatus>,
    /// Human-readable summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The arguments.
    #[serde(rename = "rawInput", default, skip_serializing_if = "Option::is_none")]
    pub raw_input: Option<serde_json::Value>,
}

/// One choice in a permission request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionOption {
    /// Id returned in the response.
    #[serde(rename = "optionId")]
    pub option_id: String,
    /// Display name.
    pub name: String,
    /// Semantics of the choice.
    pub kind: PermissionOptionKind,
}

/// Semantics of a permission choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionOptionKind {
    /// Allow this one call.
    AllowOnce,
    /// Allow and remember.
    AllowAlways,
    /// Reject this one call.
    RejectOnce,
    /// Reject and remember.
    RejectAlways,
}

/// `session/request_permission` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestPermissionResponse {
    /// What the user chose.
    pub outcome: PermissionOutcome,
}

/// Outcome of a permission request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum PermissionOutcome {
    /// A choice was made.
    Selected {
        /// The chosen option id.
        #[serde(rename = "optionId")]
        option_id: String,
    },
    /// The prompt was dismissed.
    Cancelled,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn de<T: serde::de::DeserializeOwned>(v: serde_json::Value) -> Result<T, serde_json::Error> {
        serde_json::from_value(v)
    }

    #[test]
    fn initialize_response_shape() {
        let v = json!({
            "protocolVersion": 2,
            "agentCapabilities": {"loadSession": true},
            "authMethods": [],
            "agentInfo": {"name": "grim", "version": "0.1.0"}
        });
        let r: InitializeResponse = de(v).unwrap();
        assert_eq!(r.protocol_version, 2);
        assert!(r.agent_capabilities.unwrap().load_session.unwrap());
        assert_eq!(r.agent_info.unwrap().name, "grim");
    }

    #[test]
    fn initialize_request_requires_protocol_version() {
        let v = json!({"clientCapabilities": {}});
        assert!(de::<InitializeRequest>(v).is_err());
    }

    #[test]
    fn new_session_request_parses_stdio_and_http_servers() {
        let v = json!({
            "cwd": "/tmp/proj",
            "mcpServers": [
                {"type": "stdio", "name": "fs", "command": "mcp-fs", "args": ["/tmp"],
                 "env": [{"name": "A", "value": "1"}]},
                {"type": "http", "name": "web", "url": "http://127.0.0.1:8931/mcp",
                 "headers": [{"name": "Authorization", "value": "Bearer x"}]}
            ]
        });
        let r: NewSessionRequest = de(v).unwrap();
        assert_eq!(r.cwd, "/tmp/proj");
        assert_eq!(r.additional_directories, Vec::<String>::new());
        match &r.mcp_servers[0] {
            McpServer::Stdio { name, command, env, .. } => {
                assert_eq!(name, "fs");
                assert_eq!(command, "mcp-fs");
                assert_eq!(env[0].name, "A");
            }
            other => panic!("expected stdio, got {other:?}"),
        }
        match &r.mcp_servers[1] {
            McpServer::Http { url, headers, .. } => {
                assert!(url.ends_with("/mcp"));
                assert_eq!(headers[0].name, "Authorization");
            }
            other => panic!("expected http, got {other:?}"),
        }
    }

    #[test]
    fn new_session_response_serializes_camel_case() {
        let r = NewSessionResponse {
            session_id: "s1".into(),
            config_options: Some(vec![SessionConfigOption::Select {
                id: "model".into(),
                name: "Model".into(),
                description: None,
                current_value: "small".into(),
                options: vec![SessionConfigSelectOption {
                    value: "small".into(),
                    name: "Small".into(),
                    description: None,
                }],
            }]),
        };
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["sessionId"], "s1");
        assert_eq!(v["configOptions"][0]["type"], "select");
        assert_eq!(v["configOptions"][0]["currentValue"], "small");
    }

    #[test]
    fn prompt_request_collects_text_and_tolerates_unknown_blocks() {
        let v = json!({"sessionId": "s", "prompt": [
            {"type": "text", "text": "hello"},
            {"type": "image", "data": "..."}
        ]});
        let r: PromptRequest = de(v).unwrap();
        assert_eq!(r.session_id, "s");
        assert_eq!(r.prompt[0], ContentBlock::Text { text: "hello".into() });
        assert_eq!(r.prompt[1], ContentBlock::Unsupported);
    }

    #[test]
    fn stop_reasons_cover_the_schema() {
        for (s, want) in [
            ("end_turn", StopReason::EndTurn),
            ("max_tokens", StopReason::MaxTokens),
            ("max_turn_requests", StopReason::MaxTurnRequests),
            ("refusal", StopReason::Refusal),
            ("cancelled", StopReason::Cancelled),
        ] {
            let v = json!({"stopReason": s});
            let r: PromptResponse = de(v).unwrap();
            assert_eq!(r.stop_reason, want);
        }
    }

    #[test]
    fn session_update_tool_call_and_update_shapes() {
        let call = json!({"sessionId": "s", "update": {
            "sessionUpdate": "tool_call", "toolCallId": "c1", "title": "write_file",
            "kind": "edit", "status": "pending", "rawInput": {"path": "a.txt"}}});
        match de::<SessionNotification>(call).unwrap().update {
            SessionUpdate::ToolCall { tool_call_id, title, kind, status, raw_input, .. } => {
                assert_eq!(tool_call_id, "c1");
                assert_eq!(title, "write_file");
                assert_eq!(kind, Some(ToolKind::Edit));
                assert_eq!(status, Some(ToolCallStatus::Pending));
                assert_eq!(raw_input, Some(json!({"path": "a.txt"})));
            }
            other => panic!("expected tool_call, got {other:?}"),
        }
        let upd = json!({"sessionId": "s", "update": {
            "sessionUpdate": "tool_call_update", "toolCallId": "c1",
            "status": "completed", "content": [
                {"type": "content", "content": {"type": "text", "text": "wrote 3 bytes"}}]}});
        match de::<SessionNotification>(upd).unwrap().update {
            SessionUpdate::ToolCallUpdate { tool_call_id, status, content, .. } => {
                assert_eq!(tool_call_id, "c1");
                assert_eq!(status, Some(ToolCallStatus::Completed));
                assert_eq!(
                    content.unwrap()[0],
                    ToolCallContent::Content {
                        content: ContentBlock::Text { text: "wrote 3 bytes".into() }
                    }
                );
            }
            other => panic!("expected tool_call_update, got {other:?}"),
        }
    }

    #[test]
    fn unknown_session_update_is_tolerated() {
        let v = json!({"sessionId": "s", "update": {"sessionUpdate": "plan", "entries": []}});
        assert_eq!(de::<SessionNotification>(v).unwrap().update, SessionUpdate::Unknown);
    }

    #[test]
    fn permission_request_and_response() {
        let req = json!({"sessionId": "s",
            "toolCall": {"toolCallId": "c1", "title": "run_command", "rawInput": {"command": "ls"}},
            "options": [
                {"optionId": "allow_once", "name": "Allow", "kind": "allow_once"},
                {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"}]});
        let r: RequestPermissionRequest = de(req).unwrap();
        assert_eq!(r.options[0].kind, PermissionOptionKind::AllowOnce);

        let selected: RequestPermissionResponse =
            de(json!({"outcome": {"outcome": "selected", "optionId": "allow_once"}})).unwrap();
        assert_eq!(
            selected.outcome,
            PermissionOutcome::Selected { option_id: "allow_once".into() }
        );
        let cancelled: RequestPermissionResponse =
            de(json!({"outcome": {"outcome": "cancelled"}})).unwrap();
        assert_eq!(cancelled.outcome, PermissionOutcome::Cancelled);
    }

    #[test]
    fn session_management_shapes() {
        let load: LoadSessionRequest = de(json!({
            "mcpServers": [], "cwd": "/p", "sessionId": "20261212-x"
        }))
        .unwrap();
        assert_eq!(load.session_id, "20261212-x");
        assert!(load.additional_directories.is_empty());

        let list: ListSessionsResponse = de(json!({"sessions": [
            {"sessionId": "a", "cwd": "/p", "title": "A", "updatedAt": "2026-12-12T00:00:00Z"}
        ]})).unwrap();
        assert_eq!(list.sessions[0].session_id, "a");

        let cfg: SetSessionConfigOptionRequest = de(json!({
            "sessionId": "a", "configId": "model", "value": "LFM2.5-350M"
        })).unwrap();
        assert_eq!(cfg.config_id, "model");
    }

    #[test]
    fn initialize_response_round_trips() {
        let r = InitializeResponse {
            protocol_version: PROTOCOL_VERSION,
            agent_capabilities: Some(AgentCapabilities::default()),
            auth_methods: Vec::new(),
            agent_info: Some(Implementation {
                name: "grim".into(),
                title: None,
                version: "0.1.0".into(),
            }),
        };
        let text = serde_json::to_string(&r).unwrap();
        let back: InitializeResponse = serde_json::from_str(&text).unwrap();
        assert_eq!(back, r);
        assert!(!text.contains("authMethods"));
    }
}
