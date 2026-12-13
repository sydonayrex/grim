//! MCP JSON-RPC 2.0 wire types (subset: initialize, tools/list, tools/call).

use serde::{Deserialize, Serialize};

/// A tool advertised by an MCP server via `tools/list`.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, rename = "inputSchema")]
    pub input_schema: serde_json::Value,
}

#[derive(Deserialize)]
pub struct ToolsListResult {
    #[serde(default)]
    pub tools: Vec<McpTool>,
}

#[derive(Deserialize, Default)]
pub struct ContentItem {
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Deserialize)]
pub struct CallToolResult {
    #[serde(default)]
    pub content: Vec<ContentItem>,
    #[serde(default, rename = "isError")]
    pub is_error: bool,
}

/// A resource advertised by an MCP server via `resources/list`.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
pub struct McpResource {
    pub uri: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, rename = "mimeType")]
    pub mime_type: Option<String>,
}

/// `resources/list` result.
#[derive(Deserialize)]
pub struct ResourcesListResult {
    #[serde(default)]
    pub resources: Vec<McpResource>,
}

/// One entry of a `resources/read` result.
#[derive(Deserialize)]
pub struct ResourceContent {
    pub uri: String,
    #[serde(default, rename = "mimeType")]
    pub mime_type: Option<String>,
    #[serde(default)]
    pub text: String,
}

/// `resources/read` result.
#[derive(Deserialize)]
pub struct ResourceReadResult {
    #[serde(default)]
    pub contents: Vec<ResourceContent>,
}

/// A prompt advertised by an MCP server via `prompts/list`.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
pub struct McpPrompt {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub arguments: Vec<PromptArgument>,
}

/// One argument of an MCP prompt.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
pub struct PromptArgument {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub required: bool,
}

/// `prompts/list` result.
#[derive(Deserialize)]
pub struct PromptsListResult {
    #[serde(default)]
    pub prompts: Vec<McpPrompt>,
}

/// One message of a rendered prompt.
#[derive(Deserialize)]
pub struct PromptMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: ContentItem,
}

/// `prompts/get` result.
#[derive(Deserialize)]
pub struct PromptGetResult {
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub messages: Vec<PromptMessage>,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tools_list_result() {
        let v: ToolsListResult = serde_json::from_value(serde_json::json!({
            "tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}]
        }))
        .unwrap();
        assert_eq!(v.tools[0].name, "echo");
        assert_eq!(v.tools[0].input_schema["type"], "object");
    }

    #[test]
    fn parses_call_result_with_missing_fields() {
        let v: CallToolResult = serde_json::from_value(serde_json::json!({
            "content": [{"type": "text", "text": "hi"}]
        }))
        .unwrap();
        assert!(!v.is_error);
        assert_eq!(v.content[0].text, "hi");
    }

    #[test]
    fn call_result_reads_the_is_error_flag() {
        // The spec field is camelCase `isError`; a server-reported error must
        // not deserialize as success.
        let v: CallToolResult = serde_json::from_value(serde_json::json!({
            "content": [{"type": "text", "text": "boom"}], "isError": true
        }))
        .unwrap();
        assert!(v.is_error);
    }

    #[test]
    fn resource_and_prompt_shapes() {
        let r: ResourcesListResult = serde_json::from_value(serde_json::json!({
            "resources": [{"uri": "a2ui://x", "name": "X", "mimeType": "application/json"}]
        }))
        .unwrap();
        assert_eq!(r.resources[0].uri, "a2ui://x");
        assert_eq!(r.resources[0].mime_type.as_deref(), Some("application/json"));

        let read: ResourceReadResult = serde_json::from_value(serde_json::json!({
            "contents": [{"uri": "a2ui://x", "text": "hello"}]
        }))
        .unwrap();
        assert_eq!(read.contents[0].text, "hello");

        let p: PromptsListResult = serde_json::from_value(serde_json::json!({
            "prompts": [{"name": "review", "description": "d",
                "arguments": [{"name": "file", "required": true}]}]
        }))
        .unwrap();
        assert_eq!(p.prompts[0].name, "review");
        assert!(p.prompts[0].arguments[0].required);

        let got: PromptGetResult = serde_json::from_value(serde_json::json!({
            "description": "d",
            "messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}]
        }))
        .unwrap();
        assert_eq!(got.messages[0].content.text, "hi");
    }

    #[test]
    fn mcp_tool_tolerates_missing_description_and_schema() {
        let v: McpTool = serde_json::from_value(serde_json::json!({"name": "x"})).unwrap();
        assert_eq!(v.name, "x");
        assert!(v.description.is_empty());
        assert!(v.input_schema.is_null());
    }
}
