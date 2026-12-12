//! MCP server registry: config from `$XDG_CONFIG_HOME/grim/mcp.toml`, one `McpClient` per enabled server, tools exposed to the model with `mcp_<server>_<tool>` names.
//! All MCP output is untrusted: truncated hard.

use crate::mcp::client::{McpClient, McpConnection};
use crate::mcp::types::McpTool;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const MAX_TOOL_OUTPUT_CHARS: usize = 20_000;

#[derive(serde::Deserialize, Clone, Default)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: HashMap<String, ServerConfig>,
}

#[derive(serde::Deserialize, Clone, Default)]
pub struct ServerConfig {
    /// Executable for a stdio server. Exactly one of `command`/`url`.
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    /// Extra environment variables for the child process.
    #[serde(default)]
    pub env: std::collections::BTreeMap<String, String>,
    /// Working directory for the child process.
    #[serde(default)]
    pub cwd: Option<std::path::PathBuf>,
    /// Streamable HTTP endpoint (mutually exclusive with `command`).
    #[serde(default)]
    pub url: Option<String>,
    /// HTTP headers for `url` servers.
    #[serde(default)]
    pub headers: std::collections::BTreeMap<String, String>,
    /// Per-request timeout override, in milliseconds.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

pub struct McpManager {
    pub config: McpConfig,
    clients: HashMap<String, McpConnection>,
    tools: Vec<(String, McpTool)>, // (server name, tool)
    statuses: Vec<String>,
    /// Why `mcp.toml` could not be read, if it could not.
    config_error: Option<String>,
}

pub type SharedMcp = Arc<Mutex<McpManager>>;

/// Model-facing tool name for an MCP server tool: `mcp_<server>_<tool>`,
/// lowercased, non-alphanumerics collapsed to `_`.
pub fn sanitize(server: &str, tool: &str) -> String {
    let clean: String = format!("{server}_{tool}")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("mcp_{clean}")
}

impl McpManager {
    pub fn load() -> Self {
        let mut config_error = None;
        let config = match crate::paths::config_dir().map(|d| d.join("mcp.toml")) {
            Some(path) => match std::fs::read_to_string(&path) {
                Ok(text) => match toml::from_str::<McpConfig>(&text) {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        config_error =
                            Some(format!("{}: invalid mcp.toml: {e}", path.display()));
                        McpConfig::default()
                    }
                },
                // A missing file is not an error.
                Err(_) => McpConfig::default(),
            },
            None => McpConfig::default(),
        };
        Self {
            config,
            clients: HashMap::new(),
            tools: Vec::new(),
            statuses: Vec::new(),
            config_error,
        }
    }

    /// Spawn + initialize every enabled server and cache its tool list.
    /// Failures are reported in status lines, never fatal.
    pub fn connect_all(&mut self) -> Vec<String> {
        self.statuses.clear();
        self.tools.clear();
        if let Some(err) = &self.config_error {
            self.statuses.push(err.clone());
        }
        let servers: Vec<(String, ServerConfig)> = self
            .config
            .servers
            .iter()
            .filter(|(_, c)| c.enabled)
            .map(|(n, c)| (n.clone(), c.clone()))
            .collect();
        for (name, cfg) in servers {
            if let Some(status) = self.connect_one(&name, &cfg) {
                self.statuses.push(status);
            }
        }
        self.statuses.clone()
    }

    /// Register a server handed in at runtime (e.g. by an ACP `session/new`)
    /// and connect it immediately. Its tools join the shared tool list.
    pub fn register_session_server(&mut self, name: &str, cfg: ServerConfig) {
        self.config.servers.insert(name.to_string(), cfg.clone());
        let status = self.connect_one(name, &cfg);
        if let Some(status) = status {
            self.statuses.push(status);
        }
    }

    /// Connect one server. Returns a status line (also pushed by callers).
    fn connect_one(&mut self, name: &str, cfg: &ServerConfig) -> Option<String> {
        let conn = match (&cfg.command, &cfg.url) {
            (Some(_), Some(_)) | (None, None) => {
                return Some(format!(
                    "{name}: FAILED \u{2014} exactly one of command/url is required"
                ));
            }
            (Some(command), None) => {
                McpClient::spawn_with(command, &cfg.args, &cfg.env, cfg.cwd.as_deref())
                    .map(McpConnection::Stdio)
            }
            (None, Some(url)) => {
                let mut headers = std::collections::BTreeMap::new();
                for (key, value) in &cfg.headers {
                    match expand_env(value) {
                        Ok(value) => {
                            headers.insert(key.clone(), value);
                        }
                        Err(e) => return Some(format!("{name}: FAILED \u{2014} {e}")),
                    }
                }
                crate::mcp::http::HttpClient::new(url, &headers, cfg.timeout_ms)
                    .map(McpConnection::Http)
            }
        };
        match conn.and_then(|mut c| {
            let info = c.initialize()?;
            let tools = c.list_tools()?;
            Ok((c, info, tools))
        }) {
            Ok((client, info, tools)) => {
                let mut added = 0usize;
                for t in tools {
                    let prefixed = sanitize(name, &t.name);
                    if let Some((other, _)) = self
                        .tools
                        .iter()
                        .find(|(s, x)| sanitize(s, &x.name) == prefixed)
                    {
                        self.statuses.push(format!(
                            "{name}: tool '{}' collides with server '{other}' as {prefixed}; skipped",
                            t.name
                        ));
                        continue;
                    }
                    self.tools.push((name.to_string(), t));
                    added += 1;
                }
                self.clients.insert(name.to_string(), client);
                Some(format!(
                    "{name}: connected to {} {}, {added} tool(s)",
                    info.name, info.version
                ))
            }
            Err(e) => Some(format!("{name}: FAILED \u{2014} {e}")),
        }
    }

    /// grim `ToolDef`s for every connected MCP tool, with prefixed names.
    pub fn tool_defs(&self) -> Vec<grim_format::ToolDef> {
        self.tools
            .iter()
            .map(|(server, t)| grim_format::ToolDef {
                r#type: "function".to_string(),
                function: grim_format::FunctionDef {
                    name: sanitize(server, &t.name),
                    description: Some(format!("(mcp:{server}) {}", t.description)),
                    parameters: if t.input_schema.is_null() {
                        None
                    } else {
                        Some(t.input_schema.clone())
                    },
                },
            })
            .collect()
    }

    /// Route a model tool call to its MCP server. Output is truncated hard —
    /// it is untrusted input destined for a small context window.
    pub fn call(&mut self, prefixed: &str, arguments_json: &str) -> Result<String, String> {
        let (server, tool) = self
            .tools
            .iter()
            .find(|(s, t)| sanitize(s, &t.name) == prefixed)
            .map(|(s, t)| (s.clone(), t.name.clone()))
            .ok_or_else(|| format!("unknown mcp tool: {prefixed}"))?;
        let args: serde_json::Value = serde_json::from_str(arguments_json)
            .unwrap_or(serde_json::Value::Object(Default::default()));
        let client = self
            .clients
            .get_mut(&server)
            .ok_or_else(|| format!("mcp server {server} not connected"))?;
        let out = client.call_tool(&tool, args).map_err(|e| e.to_string())?;
        let mut truncated: String = out.chars().take(MAX_TOOL_OUTPUT_CHARS).collect();
        if out.chars().count() > MAX_TOOL_OUTPUT_CHARS {
            truncated.push_str("\n[truncated by grim]");
        }
        Ok(truncated)
    }

    pub fn status_lines(&self) -> Vec<String> {
        self.statuses.clone()
    }
}

/// Expand `${NAME}` from the environment; an undefined variable is an error.
fn expand_env(value: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            return Err(format!("unterminated ${{ in value: {value}"));
        };
        let name = &after[..end];
        let val = std::env::var(name)
            .map_err(|_| format!("undefined environment variable {name} in value: {value}"))?;
        out.push_str(&val);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_is_prefixed_and_clean() {
        assert_eq!(
            sanitize("File System", "read_file"),
            "mcp_file_system_read_file"
        );
        assert_eq!(sanitize("git", "commit!"), "mcp_git_commit_");
    }

    #[test]
    fn call_unknown_tool_errors() {
        let mut m = McpManager::load();
        assert!(m.call("mcp_nope_x", "{}").is_err());
    }

    #[test]
    fn load_without_config_is_empty() {
        let _guard = crate::paths::env_lock();
        let dir = tempfile::tempdir().unwrap();
        unsafe { std::env::set_var("XDG_CONFIG_HOME", dir.path()) };
        let m = McpManager::load();
        unsafe { std::env::remove_var("XDG_CONFIG_HOME") };
        assert!(m.config.servers.is_empty());
    }

    #[test]
    fn parse_mcp_toml() {
        let cfg: McpConfig = toml::from_str(
            "[servers.filesystem]\ncommand = \"mcp-server-fs\"\nargs = [\"/tmp\"]\nenabled = false\n",
        )
        .unwrap();
        assert_eq!(
            cfg.servers["filesystem"].command.as_deref(),
            Some("mcp-server-fs")
        );
        assert!(!cfg.servers["filesystem"].enabled);
        assert!(cfg.servers["filesystem"].env.is_empty());
        assert!(cfg.servers["filesystem"].url.is_none());
    }

    /// A minimal stdio MCP server advertising one tool named `t`.
    fn fake_server(dir: &std::path::Path, seen: Option<&std::path::Path>) -> String {
        let script = dir.join("srv.sh");
        let record = seen
            .map(|p| format!("printf '%s|%s' \"$MY_VAR\" \"$PWD\" > {}\n", p.display()))
            .unwrap_or_default();
        std::fs::write(
            &script,
            format!(
                r#"#!/bin/sh
{record}read _init
printf '%s\n' '{{"jsonrpc":"2.0","id":1,"result":{{"protocolVersion":"2024-11-05","capabilities":{{}},"serverInfo":{{"name":"fake","version":"9"}}}}}}'
read _notif
read _list
printf '%s\n' '{{"jsonrpc":"2.0","id":2,"result":{{"tools":[{{"name":"t","description":"d","inputSchema":{{"type":"object"}}}}]}}}}'
read _hold
"#
            ),
        )
        .unwrap();
        script.to_string_lossy().to_string()
    }

    /// Write an mcp.toml under a temp XDG_CONFIG_HOME and return the guard dir.
    fn config_home(toml: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let grim = dir.path().join("grim");
        std::fs::create_dir_all(&grim).unwrap();
        std::fs::write(grim.join("mcp.toml"), toml).unwrap();
        unsafe { std::env::set_var("XDG_CONFIG_HOME", dir.path()) };
        dir
    }

    #[test]
    fn env_and_cwd_reach_the_child() {
        let _guard = crate::paths::env_lock();
        let work = tempfile::tempdir().unwrap();
        let seen = work.path().join("seen.txt");
        let script = fake_server(work.path(), Some(&seen));
        let _cfg = config_home(&format!(
            "[servers.s]\ncommand = \"sh\"\nargs = [\"{script}\"]\nenv = {{ MY_VAR = \"hello\" }}\ncwd = \"{}\"\n",
            work.path().display()
        ));
        let mut m = McpManager::load();
        let status = m.connect_all();
        unsafe { std::env::remove_var("XDG_CONFIG_HOME") };
        assert!(status.iter().any(|l| l.contains("connected to fake 9")), "{status:?}");
        let recorded = std::fs::read_to_string(&seen).unwrap();
        assert!(recorded.starts_with("hello|"), "{recorded}");
        assert!(recorded.contains(&work.path().to_string_lossy().to_string()));
    }

    #[test]
    fn duplicate_sanitized_tool_names_are_rejected() {
        let _guard = crate::paths::env_lock();
        let work = tempfile::tempdir().unwrap();
        let script = fake_server(work.path(), None);
        let _cfg = config_home(&format!(
            "[servers.\"a b\"]\ncommand = \"sh\"\nargs = [\"{script}\"]\n[servers.a_b]\ncommand = \"sh\"\nargs = [\"{script}\"]\n"
        ));
        let mut m = McpManager::load();
        let status = m.connect_all();
        unsafe { std::env::remove_var("XDG_CONFIG_HOME") };
        assert_eq!(m.tool_defs().len(), 1);
        assert!(status.iter().any(|l| l.contains("collides")), "{status:?}");
    }

    #[test]
    fn malformed_config_is_reported() {
        let _guard = crate::paths::env_lock();
        let _cfg = config_home("this is [ not toml");
        let mut m = McpManager::load();
        let status = m.connect_all();
        unsafe { std::env::remove_var("XDG_CONFIG_HOME") };
        assert!(status.iter().any(|l| l.contains("invalid mcp.toml")), "{status:?}");
    }

    #[test]
    fn session_server_registration_connects_and_lists_tools() {
        let _guard = crate::paths::env_lock();
        let work = tempfile::tempdir().unwrap();
        let script = fake_server(work.path(), None);
        let mut m = McpManager::load();
        m.register_session_server(
            "injected",
            ServerConfig {
                command: Some("sh".into()),
                args: vec![script],
                ..Default::default()
            },
        );
        assert_eq!(m.tool_defs()[0].function.name, "mcp_injected_t");
    }

    #[test]
    fn env_expansion_in_header_values() {
        let _guard = crate::paths::env_lock();
        unsafe { std::env::set_var("GRIM_TEST_TOKEN", "abc123") };
        assert_eq!(expand_env("Bearer ${GRIM_TEST_TOKEN}").unwrap(), "Bearer abc123");
        assert_eq!(expand_env("plain").unwrap(), "plain");
        assert!(expand_env("${GRIM_TEST_MISSING_9X}").is_err());
        unsafe { std::env::remove_var("GRIM_TEST_TOKEN") };
    }

    #[test]
    fn tool_defs_use_prefixed_function_shape() {
        let mut m = McpManager::load();
        m.tools.push((
            "fs".into(),
            McpTool {
                name: "read".into(),
                description: "Read a file".into(),
                input_schema: serde_json::json!({"type": "object"}),
            },
        ));
        let defs = m.tool_defs();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].r#type, "function");
        assert_eq!(defs[0].function.name, "mcp_fs_read");
        assert_eq!(
            defs[0].function.description.as_deref(),
            Some("(mcp:fs) Read a file")
        );
        assert_eq!(
            defs[0].function.parameters.as_ref().unwrap()["type"],
            "object"
        );
    }
}
