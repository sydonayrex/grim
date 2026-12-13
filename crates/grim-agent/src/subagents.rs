//! Sequential sub-agents: the model can delegate a self-contained subtask.
//!
//! A sub-agent runs on the same worker thread with a fresh history, the same
//! tools minus `task` itself (depth 1), and a bounded iteration count. Its
//! final answer is returned to the parent as a tool result; its intermediate
//! steps never enter the parent transcript.

/// Maximum generate/act iterations for one sub-agent.
pub const MAX_SUBAGENT_ITERS: usize = 20;

/// Result of one sub-agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentOutcome {
    /// The final assistant text (or a cap notice).
    pub final_text: String,
    /// Tool names the sub-agent invoked, in order.
    pub tools_used: Vec<String>,
    /// How many generate/act iterations it took.
    pub iterations: usize,
}

/// Tools offered to a sub-agent: everything except `task` (depth 1).
pub fn sub_tools(all: &[grim_format::ToolDef]) -> Vec<grim_format::ToolDef> {
    all.iter()
        .filter(|t| t.function.name != "task")
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str) -> grim_format::ToolDef {
        grim_format::ToolDef {
            r#type: "function".into(),
            function: grim_format::FunctionDef {
                name: name.into(),
                description: None,
                parameters: None,
            },
        }
    }

    #[test]
    fn sub_tools_exclude_task_only() {
        let all = vec![tool("read_file"), tool("task"), tool("run_command")];
        let names: Vec<String> = sub_tools(&all)
            .into_iter()
            .map(|t| t.function.name)
            .collect();
        assert_eq!(names, vec!["read_file", "run_command"]);
    }

    #[test]
    fn outcome_is_plain_data() {
        let o = SubagentOutcome {
            final_text: "done".into(),
            tools_used: vec!["read_file".into()],
            iterations: 2,
        };
        assert_eq!(o.clone(), o);
        assert_eq!(MAX_SUBAGENT_ITERS, 20);
    }
}
