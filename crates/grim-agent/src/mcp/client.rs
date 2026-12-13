//! Minimal MCP client over stdio: one child process per server, JSON-RPC lines on stdin/stdout, reader thread feeding a timeout-guarded channel.
//! Everything a server writes is untrusted input: non-JSON lines are dropped, results are parsed defensively.

use crate::mcp::types;
use std::io::{BufRead, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;

const PROTOCOL_VERSION: &str = "2024-11-05";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Why an MCP operation failed.
#[derive(Debug)]
pub enum McpError {
    /// The transport failed (spawn, write, read).
    Transport(String),
    /// The server did not answer within the request timeout.
    Timeout,
    /// The server process exited while a request was in flight.
    Disconnected,
    /// The server answered with a JSON-RPC error.
    Rpc(String),
    /// The server's answer could not be understood.
    Protocol(String),
}

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpError::Transport(e) => write!(f, "mcp transport: {e}"),
            McpError::Timeout => write!(f, "mcp timeout waiting for response"),
            McpError::Disconnected => write!(f, "mcp server exited"),
            McpError::Rpc(e) => write!(f, "mcp error: {e}"),
            McpError::Protocol(e) => write!(f, "mcp protocol: {e}"),
        }
    }
}

impl std::error::Error for McpError {}

/// What the server reported during `initialize`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ServerInfo {
    /// Negotiated protocol version.
    pub protocol_version: String,
    /// Server capabilities (opaque JSON).
    pub capabilities: serde_json::Value,
    /// Server name.
    pub name: String,
    /// Server version.
    pub version: String,
}

pub struct McpClient {
    child: Child,
    stdin: ChildStdin,
    responses: std::sync::mpsc::Receiver<serde_json::Value>,
    next_id: u64,
    server_info: Option<ServerInfo>,
    tools_changed: bool,
}

impl McpClient {
    pub fn spawn(command: &str, args: &[String]) -> Result<Self, McpError> {
        Self::spawn_with(command, args, &std::collections::BTreeMap::new(), None)
    }

    /// Spawn with extra environment variables and an optional working directory.
    pub fn spawn_with(
        command: &str,
        args: &[String],
        env: &std::collections::BTreeMap<String, String>,
        cwd: Option<&std::path::Path>,
    ) -> Result<Self, McpError> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| McpError::Transport(format!("spawn {command}: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| McpError::Transport("child stdin missing".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpError::Transport("child stdout missing".into()))?;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let reader = std::io::BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<serde_json::Value>(&line) {
                    Ok(v) => {
                        if tx.send(v).is_err() {
                            break;
                        }
                    }
                    Err(_) => continue, // untrusted output: drop non-JSON lines
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            responses: rx,
            next_id: 1,
            server_info: None,
            tools_changed: false,
        })
    }

    /// Write one JSON-RPC message line.
    fn write_line(&mut self, msg: &serde_json::Value) -> Result<(), McpError> {
        let mut line = serde_json::to_string(msg).map_err(|e| McpError::Protocol(e.to_string()))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .map_err(|e| McpError::Transport(format!("write: {e}")))?;
        self.stdin
            .flush()
            .map_err(|e| McpError::Transport(format!("flush: {e}")))
    }

    /// Send a JSON-RPC notification (no id, no response).
    fn notification(&mut self, method: &str) -> Result<(), McpError> {
        self.write_line(&serde_json::json!({"jsonrpc": "2.0", "method": method}))
    }

    fn request(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, McpError> {
        let id = self.next_id;
        self.next_id += 1;
        self.write_line(
            &serde_json::json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
        )?;
        loop {
            let v = match self.responses.recv_timeout(REQUEST_TIMEOUT) {
                Ok(v) => v,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return Err(McpError::Timeout),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(McpError::Disconnected)
                }
            };
            if v.get("id").and_then(|i| i.as_u64()) == Some(id) {
                if let Some(err) = v.get("error") {
                    return Err(McpError::Rpc(err.to_string()));
                }
                return Ok(v.get("result").cloned().unwrap_or(serde_json::Value::Null));
            }
            // Notifications are not responses: note tool-list changes and
            // keep waiting.
            if v.get("method").and_then(|m| m.as_str())
                == Some("notifications/tools/list_changed")
            {
                self.tools_changed = true;
            }
        }
    }

    /// True once the server announced a tool-list change; clears the flag.
    pub fn take_tools_changed(&mut self) -> bool {
        std::mem::take(&mut self.tools_changed)
    }

    /// Perform the MCP handshake and return what the server reported.
    pub fn initialize(&mut self) -> Result<ServerInfo, McpError> {
        let result = self.request(
            "initialize",
            serde_json::json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "grim", "version": env!("CARGO_PKG_VERSION")}
            }),
        )?;
        let info = ServerInfo {
            protocol_version: result
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or(PROTOCOL_VERSION)
                .to_string(),
            capabilities: result
                .get("capabilities")
                .cloned()
                .unwrap_or(serde_json::Value::Null),
            name: result
                .get("serverInfo")
                .and_then(|i| i.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("mcp")
                .to_string(),
            version: result
                .get("serverInfo")
                .and_then(|i| i.get("version"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        };
        // Required by the spec before any other request.
        self.notification("notifications/initialized")?;
        self.server_info = Some(info.clone());
        Ok(info)
    }

    /// What `initialize` reported, if the handshake ran.
    pub fn server_info(&self) -> Option<&ServerInfo> {
        self.server_info.as_ref()
    }

    pub fn list_tools(&mut self) -> Result<Vec<types::McpTool>, McpError> {
        let result = self.request("tools/list", serde_json::json!({}))?;
        serde_json::from_value::<types::ToolsListResult>(result)
            .map(|r| r.tools)
            .map_err(|e| McpError::Protocol(e.to_string()))
    }

    pub fn call_tool(
        &mut self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<String, McpError> {
        let result = self.request(
            "tools/call",
            serde_json::json!({"name": name, "arguments": arguments}),
        )?;
        let parsed: types::CallToolResult =
            serde_json::from_value(result).map_err(|e| McpError::Protocol(e.to_string()))?;
        let text: String = parsed
            .content
            .iter()
            .filter(|c| c.kind == "text" || c.kind.is_empty())
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if parsed.is_error {
            Err(McpError::Rpc(if text.is_empty() {
                "tool error".into()
            } else {
                text
            }))
        } else {
            Ok(text)
        }
    }
    /// `resources/list`.
    pub fn list_resources(&mut self) -> Result<Vec<types::McpResource>, McpError> {
        let result = self.request("resources/list", serde_json::json!({}))?;
        serde_json::from_value::<types::ResourcesListResult>(result)
            .map(|r| r.resources)
            .map_err(|e| McpError::Protocol(e.to_string()))
    }

    /// `resources/read`, text contents joined by newlines.
    pub fn read_resource(&mut self, uri: &str) -> Result<String, McpError> {
        let result = self.request("resources/read", serde_json::json!({"uri": uri}))?;
        let parsed: types::ResourceReadResult =
            serde_json::from_value(result).map_err(|e| McpError::Protocol(e.to_string()))?;
        Ok(parsed
            .contents
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n"))
    }

    /// `prompts/list`.
    pub fn list_prompts(&mut self) -> Result<Vec<types::McpPrompt>, McpError> {
        let result = self.request("prompts/list", serde_json::json!({}))?;
        serde_json::from_value::<types::PromptsListResult>(result)
            .map(|r| r.prompts)
            .map_err(|e| McpError::Protocol(e.to_string()))
    }

    /// `prompts/get`, returning `(role, text)` messages.
    pub fn get_prompt(
        &mut self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<Vec<(String, String)>, McpError> {
        let result =
            self.request("prompts/get", serde_json::json!({"name": name, "arguments": arguments}))?;
        let parsed: types::PromptGetResult =
            serde_json::from_value(result).map_err(|e| McpError::Protocol(e.to_string()))?;
        Ok(parsed
            .messages
            .into_iter()
            .map(|m| (m.role, m.content.text))
            .collect())
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Canned JSON-RPC server: answers initialize, tools/list, tools/call in
    /// order, logging every line it reads, then blocks on a final read so
    /// stdin stays open.
    fn fake_server_script(dir: &std::path::Path) -> String {
        let script = dir.join("fake_mcp.sh");
        let log = dir.join("received.log");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 read line; printf '%s\\n' \"$line\" >> {log}\n\
                 printf '%s\\n' '{{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"fake\",\"version\":\"0\"}}}}}}'\n\
                 read line; printf '%s\\n' \"$line\" >> {log}\n\
                 read line; printf '%s\\n' \"$line\" >> {log}\n\
                 printf '%s\\n' '{{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"Echo back\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}'\n\
                 read line; printf '%s\\n' \"$line\" >> {log}\n\
                 printf '%s\\n' '{{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"hello from mcp\"}}]}}}}'\n\
                 read _hold_open\n",
                log = log.to_string_lossy()
            ),
        )
        .unwrap();
        script.to_string_lossy().to_string()
    }

    #[test]
    fn initialize_list_and_call_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let script = fake_server_script(dir.path());
        let mut c = McpClient::spawn("sh", &[script]).unwrap();
        let info = c.initialize().unwrap();
        assert_eq!(info.name, "fake");
        assert_eq!(info.protocol_version, "2024-11-05");
        assert_eq!(c.server_info().unwrap(), &info);
        let tools = c.list_tools().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");
        let out = c.call_tool("echo", serde_json::json!({})).unwrap();
        assert_eq!(out, "hello from mcp");

        // The second line the server received must be the initialized
        // notification, before any tools/list.
        let received = std::fs::read_to_string(dir.path().join("received.log")).unwrap();
        let lines: Vec<&str> = received.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].contains("\"method\":\"initialize\""));
        assert!(lines[1].contains("notifications/initialized"));
        assert!(lines[2].contains("tools/list"));
        assert!(lines[3].contains("tools/call"));
    }

    #[test]
    fn server_reported_tool_error_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("err_mcp.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\n\
             read _init\n\
             printf '%s\\n' '{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"serverInfo\":{\"name\":\"e\",\"version\":\"0\"}}}'\n\
             read _notif\n\
             read _call\n\
             printf '%s\\n' '{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"boom\"}],\"isError\":true}}'\n\
             read _hold\n",
        )
        .unwrap();
        let mut c = McpClient::spawn("sh", &[script.to_string_lossy().to_string()]).unwrap();
        c.initialize().unwrap();
        match c.call_tool("x", serde_json::json!({})) {
            Err(McpError::Rpc(msg)) => assert!(msg.contains("boom")),
            other => panic!("expected an Rpc error, got {other:?}"),
        }
    }

    #[test]
    fn resources_and_prompts_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("rp_mcp.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
read _init
printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"rp","version":"1"}}}'
read _notif
read _rl
printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"resources":[{"uri":"res://a","name":"A"}]}}'
read _rr
printf '%s\n' '{"jsonrpc":"2.0","id":3,"result":{"contents":[{"uri":"res://a","text":"body-a"}]}}'
read _pl
printf '%s\n' '{"jsonrpc":"2.0","id":4,"result":{"prompts":[{"name":"p1","arguments":[{"name":"x","required":true}]}]}}'
read _pg
printf '%s\n' '{"jsonrpc":"2.0","id":5,"result":{"messages":[{"role":"user","content":{"type":"text","text":"rendered"}}]}}'
read _hold
"#,
        )
        .unwrap();
        let mut c = McpClient::spawn("sh", &[script.to_string_lossy().to_string()]).unwrap();
        c.initialize().unwrap();
        assert_eq!(c.list_resources().unwrap()[0].uri, "res://a");
        assert_eq!(c.read_resource("res://a").unwrap(), "body-a");
        assert_eq!(c.list_prompts().unwrap()[0].name, "p1");
        assert_eq!(
            c.get_prompt("p1", serde_json::json!({"x": "1"})).unwrap(),
            vec![("user".to_string(), "rendered".to_string())]
        );
    }

    #[test]
    fn server_exit_is_reported_as_disconnected() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("dead_mcp.sh");
        std::fs::write(&script, "#!/bin/sh\nread _x\nexit 0\n").unwrap();
        let mut c = McpClient::spawn("sh", &[script.to_string_lossy().to_string()]).unwrap();
        match c.initialize() {
            Err(McpError::Disconnected) => {}
            Err(McpError::Transport(_)) => {} // write raced the exit
            other => panic!("expected Disconnected, got {other:?}"),
        }
    }

    #[test]
    fn spawn_failure_is_reported() {
        assert!(McpClient::spawn("/nonexistent/grim-fake-cmd-9x", &[]).is_err());
    }

}

/// A connected MCP server, over stdio or streamable HTTP.
pub enum McpConnection {
    /// Child process over stdio.
    Stdio(McpClient),
    /// Streamable HTTP endpoint.
    Http(crate::mcp::http::HttpClient),
}

impl McpConnection {
    /// Perform the handshake.
    pub fn initialize(&mut self) -> Result<ServerInfo, McpError> {
        match self {
            McpConnection::Stdio(c) => c.initialize(),
            McpConnection::Http(c) => c.initialize(),
        }
    }

    /// What `initialize` reported.
    pub fn server_info(&self) -> Option<&ServerInfo> {
        match self {
            McpConnection::Stdio(c) => c.server_info(),
            McpConnection::Http(c) => c.server_info(),
        }
    }

    /// List the server's tools.
    pub fn list_tools(&mut self) -> Result<Vec<types::McpTool>, McpError> {
        match self {
            McpConnection::Stdio(c) => c.list_tools(),
            McpConnection::Http(c) => c.list_tools(),
        }
    }

    /// Call one tool.
    pub fn call_tool(
        &mut self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<String, McpError> {
        match self {
            McpConnection::Stdio(c) => c.call_tool(name, arguments),
            McpConnection::Http(c) => c.call_tool(name, arguments),
        }
    }

    /// List resources.
    pub fn list_resources(&mut self) -> Result<Vec<types::McpResource>, McpError> {
        match self {
            McpConnection::Stdio(c) => c.list_resources(),
            McpConnection::Http(c) => c.list_resources(),
        }
    }

    /// Read one resource.
    pub fn read_resource(&mut self, uri: &str) -> Result<String, McpError> {
        match self {
            McpConnection::Stdio(c) => c.read_resource(uri),
            McpConnection::Http(c) => c.read_resource(uri),
        }
    }

    /// List prompts.
    pub fn list_prompts(&mut self) -> Result<Vec<types::McpPrompt>, McpError> {
        match self {
            McpConnection::Stdio(c) => c.list_prompts(),
            McpConnection::Http(c) => c.list_prompts(),
        }
    }

    /// Render a prompt.
    pub fn get_prompt(
        &mut self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<Vec<(String, String)>, McpError> {
        match self {
            McpConnection::Stdio(c) => c.get_prompt(name, arguments),
            McpConnection::Http(c) => c.get_prompt(name, arguments),
        }
    }
}

