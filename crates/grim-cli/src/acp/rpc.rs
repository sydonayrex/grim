//! Newline-delimited JSON-RPC 2.0 framing for the ACP frontend.
//!
//! ACP runs one JSON object per line over stdio (the reference client uses
//! `RpcSerialization.ndJsonRpc`). There is no batch support: one message per
//! line, and a line that is not a JSON-RPC message is a typed error rather
//! than a panic.

use std::io::{BufRead, Write};

use serde::{Deserialize, Serialize};

/// A JSON-RPC request id: number or string.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RpcId {
    /// Numeric id (the common case).
    Num(i64),
    /// String id.
    Str(String),
}

impl From<i64> for RpcId {
    fn from(v: i64) -> Self {
        RpcId::Num(v)
    }
}

impl From<String> for RpcId {
    fn from(v: String) -> Self {
        RpcId::Str(v)
    }
}

/// One JSON-RPC 2.0 message: a request, a notification or a response.
///
/// A request has `id` + `method`; a notification has `method` only; a response
/// has `id` plus exactly one of `result`/`error`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcMessage {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Present on requests and responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<RpcId>,
    /// Present on requests and notifications.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Request/notification parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
    /// Response result (`Some(Value::Null)` is a valid null result).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    /// Response error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcMessage {
    /// Build a request.
    pub fn request(id: impl Into<RpcId>, method: impl Into<String>, params: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id: Some(id.into()),
            method: Some(method.into()),
            params: Some(params),
            result: None,
            error: None,
        }
    }

    /// Build a notification (no id).
    pub fn notification(method: impl Into<String>, params: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id: None,
            method: Some(method.into()),
            params: Some(params),
            result: None,
            error: None,
        }
    }

    /// Build a successful response.
    pub fn response(id: RpcId, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id: Some(id),
            method: None,
            params: None,
            result: Some(result),
            error: None,
        }
    }

    /// Build an error response.
    pub fn error_response(id: Option<RpcId>, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            method: None,
            params: None,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// A JSON-RPC error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    /// Error code (e.g. `-32601` method not found).
    pub code: i64,
    /// Human-readable message.
    pub message: String,
    /// Optional structured data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "json-rpc error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for RpcError {}

/// Why a line could not be read as a JSON-RPC message.
#[derive(Debug)]
pub enum AcpRpcError {
    /// Transport failure.
    Io(std::io::Error),
    /// The line was not valid JSON-RPC.
    Malformed(serde_json::Error),
}

impl std::fmt::Display for AcpRpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AcpRpcError::Io(e) => write!(f, "{e}"),
            AcpRpcError::Malformed(e) => write!(f, "malformed message: {e}"),
        }
    }
}

impl std::error::Error for AcpRpcError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AcpRpcError::Io(e) => Some(e),
            AcpRpcError::Malformed(e) => Some(e),
        }
    }
}

impl From<std::io::Error> for AcpRpcError {
    fn from(e: std::io::Error) -> Self {
        AcpRpcError::Io(e)
    }
}

impl From<serde_json::Error> for AcpRpcError {
    fn from(e: serde_json::Error) -> Self {
        AcpRpcError::Malformed(e)
    }
}

/// Read one message. Empty lines are skipped; `Ok(None)` means end of stream.
pub fn read_message(reader: &mut impl BufRead) -> Result<Option<RpcMessage>, AcpRpcError> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        return Ok(Some(serde_json::from_str(trimmed)?));
    }
}

/// Write one message as a single line and flush it.
pub fn write_message(writer: &mut impl Write, msg: &RpcMessage) -> std::io::Result<()> {
    serde_json::to_writer(&mut *writer, msg)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn reader(s: &str) -> std::io::Cursor<Vec<u8>> {
        std::io::Cursor::new(s.as_bytes().to_vec())
    }

    #[test]
    fn reads_one_object_per_line_and_skips_blanks() {
        let mut r = reader("\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n");
        let msg = read_message(&mut r).unwrap().unwrap();
        assert_eq!(msg.id, Some(RpcId::Num(1)));
        assert_eq!(msg.method.as_deref(), Some("initialize"));
        assert_eq!(msg.params, Some(json!({})));
        assert!(read_message(&mut r).unwrap().is_none());
    }

    #[test]
    fn notification_has_no_id() {
        let mut r = reader("{\"jsonrpc\":\"2.0\",\"method\":\"session/cancel\",\"params\":{\"sessionId\":\"s1\"}}\n");
        let msg = read_message(&mut r).unwrap().unwrap();
        assert_eq!(msg.id, None);
        assert_eq!(msg.method.as_deref(), Some("session/cancel"));
    }

    #[test]
    fn response_carries_result_or_error() {
        let mut r = reader("{\"jsonrpc\":\"2.0\",\"id\":\"a\",\"result\":{\"ok\":true}}\n{\"jsonrpc\":\"2.0\",\"id\":2,\"error\":{\"code\":-32601,\"message\":\"nope\"}}\n");
        let ok = read_message(&mut r).unwrap().unwrap();
        assert_eq!(ok.id, Some(RpcId::Str("a".into())));
        assert_eq!(ok.result, Some(json!({"ok": true})));
        let err = read_message(&mut r).unwrap().unwrap();
        assert_eq!(err.error.unwrap().code, -32601);
    }

    #[test]
    fn malformed_line_is_a_typed_error_not_a_panic() {
        let mut r = reader("this is not json\n");
        match read_message(&mut r) {
            Err(AcpRpcError::Malformed(_)) => {}
            other => panic!("expected Malformed, got {other:?}"),
        }
    }

    #[test]
    fn write_message_emits_exactly_one_line() {
        let mut out = Vec::new();
        write_message(&mut out, &RpcMessage::notification("session/update", json!({"a": 1})))
            .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, "{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{\"a\":1}}\n");
        assert_eq!(text.matches('\n').count(), 1);
    }

    #[test]
    fn round_trip_request_response() {
        let req = RpcMessage::request(7, "session/prompt", json!({"sessionId": "s"}));
        let mut buf = Vec::new();
        write_message(&mut buf, &req).unwrap();
        let mut r = reader(&String::from_utf8(buf).unwrap());
        assert_eq!(read_message(&mut r).unwrap().unwrap(), req);

        let resp = RpcMessage::response(RpcId::Num(7), serde_json::Value::Null);
        let mut buf = Vec::new();
        write_message(&mut buf, &resp).unwrap();
        // A null result is still a result, not a missing field.
        assert!(String::from_utf8(buf).unwrap().contains("\"result\":null"));
    }
}
