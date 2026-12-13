//! Tool and session hooks: user shell commands run around the agent loop.
//!
//! Configured in `$XDG_CONFIG_HOME/grim/hooks.toml`:
//!
//! ```toml
//! [hooks.pre_tool]
//! command = "cargo fmt --check"
//! timeout_ms = 10000
//! ```
//!
//! A hook receives a JSON payload on stdin and is killed after its timeout.
//! A non-zero `pre_tool` exit blocks the tool call and feeds its stderr back to
//! the model.

use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

/// Default hook timeout.
pub const DEFAULT_HOOK_TIMEOUT_MS: u64 = 10_000;

/// All configured hooks.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize)]
pub struct HookConfig {
    /// Runs before a tool call; a non-zero exit blocks it.
    #[serde(default)]
    pub pre_tool: Option<HookCommand>,
    /// Runs after a tool call with its output.
    #[serde(default)]
    pub post_tool: Option<HookCommand>,
    /// Runs once when the agent runtime starts.
    #[serde(default)]
    pub session_start: Option<HookCommand>,
}

/// One hook command.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct HookCommand {
    /// Shell command (run with `sh -c`).
    pub command: String,
    /// Wall-clock bound.
    #[serde(default = "default_timeout")]
    pub timeout_ms: u64,
}

fn default_timeout() -> u64 {
    DEFAULT_HOOK_TIMEOUT_MS
}

/// How a hook ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookOutcome {
    /// Exited 0.
    Allowed {
        /// What it printed on stdout.
        stdout: String,
    },
    /// Exited non-zero (or could not run); `message` goes to the model.
    Blocked {
        /// stderr, or a synthesized reason.
        message: String,
    },
    /// Killed after its timeout.
    TimedOut,
}

/// Read `hooks.toml`. A missing or invalid file means no hooks.
pub fn load_hooks() -> HookConfig {
    crate::paths::config_dir()
        .and_then(|d| std::fs::read_to_string(d.join("hooks.toml")).ok())
        .and_then(|t| parse_hooks(&t))
        .unwrap_or_default()
}

/// Parse the `[hooks]` table of a hooks.toml document.
fn parse_hooks(text: &str) -> Option<HookConfig> {
    #[derive(serde::Deserialize, Default)]
    struct File {
        #[serde(default)]
        hooks: HookConfig,
    }
    toml::from_str::<File>(text).ok().map(|f| f.hooks)
}

/// Payload for a tool hook.
pub fn tool_payload(
    event: &str,
    tool: &str,
    arguments: &str,
    cwd: &Path,
    output: Option<&str>,
) -> serde_json::Value {
    let mut v = serde_json::json!({
        "event": event,
        "tool": tool,
        "arguments": arguments,
        "cwd": cwd,
    });
    if let Some(out) = output {
        v["output"] = serde_json::Value::String(out.to_string());
    }
    v
}

/// Run one hook with `payload` on stdin, bounded by its timeout.
pub fn run_hook(cmd: &HookCommand, payload: &serde_json::Value) -> HookOutcome {
    let mut child = match std::process::Command::new("sh")
        .arg("-c")
        .arg(&cmd.command)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return HookOutcome::Blocked {
                message: format!("hook failed to start: {e}"),
            };
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(payload.to_string().as_bytes());
        // Dropping stdin closes it so the hook sees EOF.
    }
    let mut stdout_pipe = child.stdout.take().expect("stdout piped");
    let mut stderr_pipe = child.stderr.take().expect("stderr piped");
    let out_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let start = Instant::now();
    let timeout = Duration::from_millis(cmd.timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return HookOutcome::TimedOut;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return HookOutcome::Blocked {
                    message: format!("hook wait failed: {e}"),
                };
            }
        }
    };
    let stdout = String::from_utf8_lossy(&out_reader.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).into_owned();
    if status.success() {
        HookOutcome::Allowed { stdout }
    } else {
        HookOutcome::Blocked {
            message: if stderr.trim().is_empty() {
                format!("hook exited with {status}")
            } else {
                stderr
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(command: &str, timeout_ms: u64) -> HookCommand {
        HookCommand {
            command: command.to_string(),
            timeout_ms,
        }
    }

    #[test]
    fn parses_hooks_toml() {
        let cfg = parse_hooks(
            "[hooks.pre_tool]\ncommand = \"cargo fmt --check\"\n\
             [hooks.post_tool]\ncommand = \"echo done\"\ntimeout_ms = 500\n",
        )
        .unwrap();
        assert_eq!(cfg.pre_tool.unwrap().command, "cargo fmt --check");
        let post = cfg.post_tool.unwrap();
        assert_eq!(post.timeout_ms, 500);
        assert!(cfg.session_start.is_none());
    }

    #[test]
    fn timeout_defaults() {
        let cfg: HookConfig = parse_hooks("[hooks.pre_tool]\ncommand = \"true\"\n").unwrap();
        assert_eq!(cfg.pre_tool.unwrap().timeout_ms, DEFAULT_HOOK_TIMEOUT_MS);
    }

    #[test]
    fn hook_receives_the_payload_and_can_allow() {
        let dir = tempfile::tempdir().unwrap();
        let seen = dir.path().join("seen.json");
        let payload = tool_payload("pre_tool", "write_file", "{}", dir.path(), None);
        let outcome = run_hook(
            &cmd(&format!("cat > {}", seen.display()), 5_000),
            &payload,
        );
        assert!(matches!(outcome, HookOutcome::Allowed { .. }));
        let recorded = std::fs::read_to_string(seen).unwrap();
        assert!(recorded.contains("\"tool\":\"write_file\""));
        assert!(recorded.contains("\"event\":\"pre_tool\""));
    }

    #[test]
    fn nonzero_exit_blocks_with_stderr() {
        let outcome = run_hook(
            &cmd("echo 'not allowed here' >&2; exit 3", 5_000),
            &serde_json::json!({"event": "pre_tool"}),
        );
        match outcome {
            HookOutcome::Blocked { message } => assert!(message.contains("not allowed here")),
            other => panic!("expected Blocked, got {other:?}"),
        }
    }

    #[test]
    fn timeout_kills_the_hook() {
        let start = Instant::now();
        let outcome = run_hook(&cmd("sleep 10", 50), &serde_json::json!({}));
        assert_eq!(outcome, HookOutcome::TimedOut);
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn post_tool_payload_carries_the_output() {
        let dir = tempfile::tempdir().unwrap();
        let seen = dir.path().join("seen.json");
        let payload = tool_payload("post_tool", "run_command", "{}", dir.path(), Some("exit 0"));
        run_hook(&cmd(&format!("cat > {}", seen.display()), 5_000), &payload);
        assert!(std::fs::read_to_string(seen).unwrap().contains("\"output\":\"exit 0\""));
    }
}
