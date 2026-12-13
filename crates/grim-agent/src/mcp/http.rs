//! MCP streamable HTTP transport.
//!
//! One request per POST to the server's endpoint. The server may answer with a
//! single JSON body or a `text/event-stream` carrying JSON-RPC messages; the
//! session id it assigns in `Mcp-Session-Id` is echoed on later requests and
//! released with DELETE. Runs on the caller's (blocking) thread - no tokio in
//! grim-authored code.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::mcp::client::{McpError, ServerInfo};
use crate::mcp::types;

/// Protocol version grim speaks when the server does not negotiate another.
const PROTOCOL_VERSION: &str = "2024-11-05";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// A streamable-HTTP MCP connection.
pub struct HttpClient {
    client: reqwest::blocking::Client,
    url: String,
    headers: BTreeMap<String, String>,
    next_id: u64,
    session_id: Option<String>,
    protocol_version: String,
    server_info: Option<ServerInfo>,
}

impl HttpClient {
    /// Create a connection to `url`. No request is made yet.
    pub fn new(
        url: &str,
        headers: &BTreeMap<String, String>,
        timeout_ms: Option<u64>,
    ) -> Result<Self, McpError> {
        let timeout = timeout_ms
            .map(Duration::from_millis)
            .unwrap_or(REQUEST_TIMEOUT);
        let client = reqwest::blocking::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|e| McpError::Transport(e.to_string()))?;
        Ok(Self {
            client,
            url: url.to_string(),
            headers: headers.clone(),
            next_id: 1,
            session_id: None,
            protocol_version: PROTOCOL_VERSION.to_string(),
            server_info: None,
        })
    }

    /// Perform the handshake and return what the server reported.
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
        self.protocol_version = info.protocol_version.clone();
        self.notification("notifications/initialized")?;
        self.server_info = Some(info.clone());
        Ok(info)
    }

    /// What `initialize` reported, if the handshake ran.
    pub fn server_info(&self) -> Option<&ServerInfo> {
        self.server_info.as_ref()
    }

    /// `tools/list`.
    pub fn list_tools(&mut self) -> Result<Vec<types::McpTool>, McpError> {
        let result = self.request("tools/list", serde_json::json!({}))?;
        serde_json::from_value::<types::ToolsListResult>(result)
            .map(|r| r.tools)
            .map_err(|e| McpError::Protocol(e.to_string()))
    }

    /// `tools/call`, returning the joined text content.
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

    /// Release the session (best effort).
    pub fn shutdown(&mut self) {
        if let Some(sid) = self.session_id.take() {
            let mut req = self.client.delete(&self.url).header("Mcp-Session-Id", sid);
            for (k, v) in &self.headers {
                req = req.header(k, v);
            }
            let _ = req.send();
        }
    }

    /// POST one JSON-RPC message and return the matching response, if any.
    fn post(&mut self, msg: &serde_json::Value) -> Result<Option<serde_json::Value>, McpError> {
        let mut req = self
            .client
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .header("Content-Type", "application/json")
            .header("MCP-Protocol-Version", &self.protocol_version)
            .json(msg);
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        if let Some(sid) = &self.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }
        let resp = req.send().map_err(|e| McpError::Transport(e.to_string()))?;
        if let Some(sid) = resp
            .headers()
            .get("Mcp-Session-Id")
            .and_then(|v| v.to_str().ok())
        {
            self.session_id = Some(sid.to_string());
        }
        let status = resp.status();
        if status.as_u16() == 404 && self.session_id.is_some() {
            // The server forgot the session: re-initialize once and retry.
            self.session_id = None;
            self.initialize()?;
            return self.post(msg);
        }
        if status.as_u16() == 202 {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(McpError::Transport(format!("http status {status}")));
        }
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let body = resp.text().map_err(|e| McpError::Transport(e.to_string()))?;
        let want_id = msg.get("id").and_then(|i| i.as_u64());
        let candidates = if content_type.contains("text/event-stream") {
            parse_sse_json(&body)
        } else if body.trim().is_empty() {
            Vec::new()
        } else {
            vec![
                serde_json::from_str::<serde_json::Value>(&body)
                    .map_err(|e| McpError::Protocol(e.to_string()))?,
            ]
        };
        for v in candidates {
            if v.get("id").and_then(|i| i.as_u64()) == want_id {
                if let Some(err) = v.get("error") {
                    return Err(McpError::Rpc(err.to_string()));
                }
                return Ok(Some(v.get("result").cloned().unwrap_or(serde_json::Value::Null)));
            }
            // Notification or stale response: ignore.
        }
        Ok(None)
    }

    fn request(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, McpError> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = serde_json::json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        match self.post(&msg)? {
            Some(result) => Ok(result),
            None => Err(McpError::Protocol(format!("no response for {method}"))),
        }
    }

    fn notification(&mut self, method: &str) -> Result<(), McpError> {
        self.post(&serde_json::json!({"jsonrpc": "2.0", "method": method}))
            .map(|_| ())
    }
}

impl Drop for HttpClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Extract the JSON-RPC messages from an SSE body (`data:` lines grouped by
/// blank-line-delimited events; other fields are ignored).
pub fn parse_sse_json(body: &str) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    let mut data = String::new();
    for line in body.lines() {
        if line.is_empty() {
            if !data.is_empty() {
                if let Ok(v) = serde_json::from_str(&data) {
                    out.push(v);
                }
                data.clear();
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(rest.trim_start());
        }
    }
    if !data.is_empty() {
        if let Ok(v) = serde_json::from_str(&data) {
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::sync::mpsc::Receiver;

    #[derive(Debug, Clone)]
    struct SeenRequest {
        method: String,
        session: Option<String>,
        auth: Option<String>,
        body: String,
    }

    /// Minimal HTTP/1.1 server: for each accepted connection read one request
    /// and reply with the next canned response.
    fn fake_http_server(
        responses: Vec<(u16, &'static str, String)>,
    ) -> (String, Receiver<SeenRequest>, std::thread::JoinHandle<()>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            for (status, ctype, body) in responses {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let mut content_length = 0usize;
                let mut session = None;
                let mut auth = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        content_length = v.trim().parse().unwrap();
                    }
                    if let Some(v) = lower.strip_prefix("mcp-session-id:") {
                        session = Some(v.trim().to_string());
                    }
                    if let Some(v) = lower.strip_prefix("authorization:") {
                        auth = Some(v.trim().to_string());
                    }
                }
                let mut body_bytes = vec![0u8; content_length];
                reader.read_exact(&mut body_bytes).unwrap();
                tx.send(SeenRequest {
                    method: request_line.split_whitespace().next().unwrap_or("").to_string(),
                    session,
                    auth,
                    body: String::from_utf8_lossy(&body_bytes).to_string(),
                })
                .unwrap();
                let mut stream = stream;
                let head = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\nMcp-Session-Id: s-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(body.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });
        (format!("http://{addr}/mcp"), rx, handle)
    }

    fn json_result(id: u64, result: serde_json::Value) -> String {
        serde_json::json!({"jsonrpc":"2.0","id":id,"result":result}).to_string()
    }

    #[test]
    fn sse_parser_extracts_data_events() {
        let body = "event: message\ndata: {\"a\":1}\n\ndata: {\"b\":2}\n\ndata: not-json\n\n";
        let v = parse_sse_json(body);
        assert_eq!(v.len(), 2);
        assert_eq!(v[1]["b"], 2);
    }

    #[test]
    fn http_initialize_list_and_call() {
        let init = json_result(
            1,
            serde_json::json!({"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"web","version":"1"}}),
        );
        let list = format!("event: message\ndata: {}\n\n", json_result(2, serde_json::json!({"tools":[{"name":"t","description":"d","inputSchema":{"type":"object"}}]})));
        let call = json_result(3, serde_json::json!({"content":[{"type":"text","text":"hi from http"}]}));
        let (url, seen, _h) = fake_http_server(vec![
            (200, "application/json", init),
            (202, "application/json", String::new()),
            (200, "text/event-stream", list),
            (200, "application/json", call),
            (200, "application/json", String::new()), // DELETE
        ]);
        let mut headers = BTreeMap::new();
        headers.insert("Authorization".to_string(), "Bearer tok".to_string());
        let mut c = HttpClient::new(&url, &headers, Some(5_000)).unwrap();
        let info = c.initialize().unwrap();
        assert_eq!(info.name, "web");
        let tools = c.list_tools().unwrap();
        assert_eq!(tools[0].name, "t");
        assert_eq!(c.call_tool("t", serde_json::json!({})).unwrap(), "hi from http");
        c.shutdown();

        let reqs: Vec<SeenRequest> = seen.try_iter().collect();
        assert_eq!(reqs.len(), 5);
        assert!(reqs[0].body.contains("\"method\":\"initialize\""));
        assert!(reqs[1].body.contains("notifications/initialized"));
        assert_eq!(reqs[2].method, "POST");
        // Every request carries the auth header once configured.
        assert_eq!(reqs[0].auth.as_deref(), Some("bearer tok"));
        // The session id assigned by the initialize response is echoed after.
        assert_eq!(reqs[0].session, None);
        assert_eq!(reqs[2].session.as_deref(), Some("s-1"));
        assert_eq!(reqs[4].method, "DELETE");
        assert_eq!(reqs[4].session.as_deref(), Some("s-1"));
    }

    #[test]
    fn http_session_expiry_reinitializes_once() {
        let init = json_result(
            1,
            serde_json::json!({"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"w","version":"1"}}),
        );
        // Ids keep counting across the retry: 1 init, 2 tools/list (404),
        // 3 re-init, 4 tools/list.
        let init2 = json_result(
            3,
            serde_json::json!({"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"w","version":"1"}}),
        );
        // The retried tools/list reuses its original id 2.
        let list = json_result(2, serde_json::json!({"tools":[]}));
        let (url, _seen, _h) = fake_http_server(vec![
            (200, "application/json", init),
            (202, "application/json", String::new()),
            (404, "application/json", String::new()), // expired session on tools/list
            (200, "application/json", init2),
            (202, "application/json", String::new()),
            (200, "application/json", list),
            (200, "application/json", String::new()), // DELETE
        ]);
        let mut c = HttpClient::new(&url, &BTreeMap::new(), Some(5_000)).unwrap();
        c.initialize().unwrap();
        assert!(c.list_tools().unwrap().is_empty());
    }

    #[test]
    fn http_resources_list_over_sse() {
        let init = json_result(
            1,
            serde_json::json!({"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"w","version":"1"}}),
        );
        let res = format!(
            "event: message\ndata: {}\n\n",
            json_result(2, serde_json::json!({"resources":[{"uri":"res://a","name":"A"}]}))
        );
        let (url, seen, _h) = fake_http_server(vec![
            (200, "application/json", init),
            (202, "application/json", String::new()),
            (200, "text/event-stream", res),
            (200, "application/json", String::new()), // DELETE
        ]);
        let mut c = HttpClient::new(&url, &BTreeMap::new(), Some(5_000)).unwrap();
        c.initialize().unwrap();
        assert_eq!(c.list_resources().unwrap()[0].uri, "res://a");
        c.shutdown();
        let reqs: Vec<SeenRequest> = seen.try_iter().collect();
        assert!(reqs[2].body.contains("resources/list"));
    }

    #[test]
    fn http_error_status_is_a_transport_error() {
        let (url, _seen, _h) = fake_http_server(vec![(500, "application/json", String::new())]);
        let mut c = HttpClient::new(&url, &BTreeMap::new(), Some(5_000)).unwrap();
        match c.initialize() {
            Err(McpError::Transport(msg)) => assert!(msg.contains("500")),
            other => panic!("expected a transport error, got {other:?}"),
        }
    }

    #[test]
    fn header_env_expansion_is_the_managers_job() {
        // The client stores headers verbatim; expansion happens before construction.
        let h = BTreeMap::from([("Authorization".to_string(), "Bearer x".to_string())]);
        let c = HttpClient::new("http://127.0.0.1:1/mcp", &h, Some(1_000)).unwrap();
        assert_eq!(c.headers.get("Authorization").unwrap(), "Bearer x");
    }
}
