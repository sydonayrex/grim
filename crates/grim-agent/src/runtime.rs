//! AgentRuntime thread and channel protocol for the in-process engine.
//! The worker owns the `Engine`, tokenizer, and sampler.

use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use crate::types::{acceptance_rate, DiagnosticsSnapshot, StopReason};
use grim_core::sampler::{Sampler, SamplingParams, ThinkingLevel};
use grim_engine::{Engine, EngineConfig, Request};
use grim_format::{GgufProvider, GgufTokenizer, render_messages_or_last};
use grim_speculative::Strategy;

/// Command sent from the UI thread to the worker.
#[derive(Debug)]
pub enum AgentCommand {
    LoadModel {
        name: String,
    },
    Generate {
        /// Correlates the turn's events; assigned by the frontend.
        turn_id: u64,
        messages: Vec<grim_format::ChatMessage>,
    },
    SetContextLimit {
        limit: Option<u64>,
    },
    SetSamplingParams {
        temperature: Option<f32>,
        top_p: Option<f32>,
    },
    /// UI → worker: change the thinking/reasoning effort level.
    SetThinking {
        level: grim_core::sampler::ThinkingLevel,
    },
    /// UI → worker: toggle plan mode (read-only tools only, plan prompt).
    SetPlanMode {
        enabled: bool,
    },
    /// UI → worker: replace the tool list offered to the model
    /// (built-ins + MCP tools after servers connect).
    SetTools {
        tools: Vec<grim_format::ToolDef>,
    },
    /// UI -> worker: retarget the tool sandbox and checkpoint store.
    SetSandboxRoot {
        root: PathBuf,
    },
    /// UI -> worker: the user's decision for a tool call awaiting approval.
    ToolDecision {
        turn_id: u64,
        call_id: String,
        decision: ToolDecision,
    },
    /// UI → worker: summarize these older messages with the same engine
    /// (compaction). Reply is AgentEvent::CompactionDone.
    Compact {
        to_summarize: Vec<grim_format::ChatMessage>,
    },
    Cancel,
    Quit,
}

/// User decision for a tool call awaiting approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolDecision {
    /// Run this call now.
    AllowOnce,
    /// Run it and persist an always-allow rule.
    AllowAlways,
    /// Do not run it.
    RejectOnce,
}

/// Event produced by the worker and consumed by the UI thread.
#[derive(Debug)]
pub enum AgentEvent {
    ModelLoadStarted {
        name: String,
    },
    ModelLoadOk {
        name: String,
        quant: Option<String>,
        context_length: u64,
        strategy: String,
    },
    ModelLoadFailed {
        name: String,
        error: String,
    },
    Token {
        turn_id: u64,
        text: String,
    },
    /// UI: a chunk of model reasoning (think-marker spans of the stream).
    Thinking {
        turn_id: u64,
        text: String,
    },
    /// AgentRuntime → UI: the model emitted a tool call. The UI replies with
    /// `AgentCommand::ToolDecision`.
    ToolCall {
        turn_id: u64,
        call_id: String,
        name: String,
        arguments: String,
    },
    /// AgentRuntime → UI: a tool the worker auto-executed (read-only or covered by an always-allow rule).
    /// The UI mirrors it into the transcript and the message history it owns, so the.
    ToolExec {
        turn_id: u64,
        call_id: String,
        name: String,
        arguments: String,
        output: String,
    },
    /// AgentRuntime → UI: the model emitted `update_tasks`; the UI replaces its
    /// sidebar task list with these items.
    TaskSync {
        tasks: Vec<crate::tools::TaskItem>,
    },
    TurnComplete {
        turn_id: u64,
        stats: TurnStats,
    },
    Diagnostics {
        snap: DiagnosticsSnapshot,
    },
    Error {
        message: String,
    },
    /// AgentRuntime → UI: compaction summary finished generating. The UI splices
    /// the summary into its canonical message history.
    McpStatus {
        line: String,
    },
    CompactionDone {
        summary: String,
        compacted_tokens: u64,
    },
}



/// Turn-level statistics emitted with `TurnComplete`.
/// `decode_tps` is `None` when the turn produced no tokens (e.g.
#[derive(Debug)]
pub struct TurnStats {
    pub encode_ms: f64,
    pub prompt_tokens: usize,
    pub prefill_ms: Option<f64>,
    pub decode_tps: Option<f64>,
    pub tokens_generated: usize,
    pub accepted_per_step: Option<f64>,
    pub cancelled: bool,
    pub context_used: u64,
    /// Why the turn ended.
    pub stop_reason: StopReason,
}

/// Sampling parameters forwarded to the worker at construction time.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub max_tokens: usize,
    pub seed: u64,
    pub repeat_penalty: f32,
    /// Tool sandbox root; `None` means the process working directory.
    pub sandbox_root: Option<PathBuf>,
    /// Maximum generate/act iterations per turn.
    pub max_iters: usize,
    /// How long an approval prompt may wait, in milliseconds.
    pub approval_timeout_ms: u64,
}

/// RAII guard that redirects stderr to a temporary log file for the duration of a model load.
/// Uses the `gag` crate which safely handles the platform-specific details of stderr redirection without corrupting.
pub fn is_eos_token(tok: &GgufTokenizer, id: u32) -> bool {
    (tok.eos_token_id == Some(id))
        || tok.token_to_id.get("<|im_end|>").copied() == Some(id)
        || tok.token_to_id.get("<|endoftext|>").copied() == Some(id)
        || tok.token_to_id.get("</s>").copied() == Some(id)
}

/// BOS prefix candidates, mirroring run.rs:873-879.
pub fn bos_prefix(tok: &GgufTokenizer) -> Vec<u32> {
    for candidate in ["<|startoftext|>", "<s>", "<|im_start|>"] {
        if let Some(&id) = tok.token_to_id.get(candidate) {
            return vec![id];
        }
    }
    Vec::new()
}

/// Wall-clock bound before a turn is abandoned when the engine produces no
/// logits. `GRIM_TUI_STALL_TIMEOUT_MS` overrides it (a long prefill on a slow
/// backend can legitimately exceed the 10 s default).
pub fn stall_timeout_ms() -> u64 {
    std::env::var("GRIM_TUI_STALL_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000)
}

/// Tools a plan-mode turn may still use: research only, never mutations.
/// (`update_tasks` is handled before this check; it only touches the sidebar.)
pub fn plan_mode_allows(name: &str) -> bool {
    matches!(name, "read_file" | "list_files" | "search_files")
}

/// Extracts a panic message string from a panic payload, if possible.
pub fn panic_message(p: Box<dyn Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        return s.to_string();
    }
    if let Some(s) = p.downcast_ref::<String>() {
        return s.clone();
    }
    "unknown panic".into()
}

/// Outcome of a single worker command.
enum WorkerOutcome {
    Quit,
    Ignored,
    ModelLoadOk {
        name: String,
        quant: Option<String>,
        context_length: u64,
        strategy: String,
    },
    ModelLoadFailed {
        name: String,
        error: String,
    },
}

/// Owns all engine state for the lifetime of the worker thread.
/// `rx` is intentionally *not* stored here: it lives in `spawn_agent` so a panic in any.
struct AgentRuntime {
    engine: Engine,
    sampler: Box<dyn Sampler>,
    sampling_params: SamplingParams,
    seed: u64,
    tokenizer: Option<GgufTokenizer>,
    vocab: usize,
    current_id: Option<String>,
    ctx_override: Option<u64>,
    next_request_id: u64,
    max_tokens: usize,
    tx: Sender<AgentEvent>,
    /// When true, the agentic loop runs with tool calling.
    tools_enabled: bool,
    /// Sandbox root directory for tool execution.
    sandbox_root: PathBuf,
    /// Set by Cancel command; checked in the generate loop to abort early.
    cancel_requested: bool,
    /// Active backend name for diagnostics display (rocm, cuda, metal, cpu).
    backend: String,
    /// Persisted always-allow rules shared with the UI thread. A mutation
    /// tool covered by a rule runs without the approval prompt.
    permissions: crate::permissions::SharedPermissions,
    /// Plan mode: mutations are hard-blocked and a plan-first system
    /// preamble is injected into each prompt.
    plan_mode: bool,
    /// File-store checkpoints captured before mutating tool calls.
    checkpoint_store: crate::checkpoints::CheckpointStore,
    /// MCP servers shared with the UI thread; routes `mcp_*` tool calls.
    mcp: crate::mcp::manager::SharedMcp,
    /// Tool definitions offered to the model (built-ins + MCP).
    tools: Vec<grim_format::ToolDef>,
    /// Maximum generate/act iterations per turn.
    max_iters: usize,
    /// Approval wait bound, in milliseconds.
    approval_timeout_ms: u64,
    /// A Quit arrived mid-turn; every loop unwinds and the worker exits.
    quit_requested: bool,
    /// Commands received mid-turn, replayed after it.
    deferred: std::collections::VecDeque<AgentCommand>,
}

/// System preamble injected when plan mode is active. Read-only tools stay
/// available so the model can research the codebase before writing the plan.
const PLAN_MODE_PREAMBLE: &str = "PLAN MODE ACTIVE. You are exploring and planning only. \
You may use read_file, list_files, search_files, and update_tasks to research the codebase. \
write_file, edit_file, and run_command are DISABLED in this mode — any call to them is rejected. \
Research thoroughly, then present a concrete implementation plan: files to change, what to change, \
and in what order. End the plan with a question asking the user whether to proceed with implementation.";

/// What the generate loop should do after draining pending commands.
#[derive(Debug, PartialEq, Eq)]
enum TurnControl {
    /// Keep generating.
    Continue,
    /// Stop this generation (a cancel).
    Cancel,
    /// Stop and leave the runtime (a quit).
    Quit,
}

/// Drain queued commands without losing any: `Cancel` and `Quit` are
/// reported to the caller, everything else is deferred for replay after the
/// turn instead of being dropped.
fn drain_turn_commands(
    rx: &Receiver<AgentCommand>,
    deferred: &mut std::collections::VecDeque<AgentCommand>,
) -> TurnControl {
    loop {
        match rx.try_recv() {
            Ok(AgentCommand::Cancel) => return TurnControl::Cancel,
            Ok(AgentCommand::Quit) => return TurnControl::Quit,
            Ok(cmd) => deferred.push_back(cmd),
            Err(_) => return TurnControl::Continue,
        }
    }
}

impl AgentRuntime {
    fn handle(&mut self, cmd: AgentCommand, rx: &Receiver<AgentCommand>) -> WorkerOutcome {
        match cmd {
            AgentCommand::Quit => WorkerOutcome::Quit,
            AgentCommand::Cancel => {
                self.cancel_requested = true;
                WorkerOutcome::Ignored
            }
            AgentCommand::SetThinking { level } => {
                self.sampling_params.thinking_level = level;
                // Rebuild the sampler so the new thinking level takes effect.
                self.sampler = self.sampling_params.into_sampler(self.seed);
                WorkerOutcome::Ignored
            }
            AgentCommand::SetPlanMode { enabled } => {
                self.plan_mode = enabled;
                WorkerOutcome::Ignored
            }
            AgentCommand::SetTools { tools } => {
                self.tools = tools;
                WorkerOutcome::Ignored
            }
            // Decisions are consumed by the agentic loop's wait; if one
            // reaches here no turn is waiting for it.
            AgentCommand::ToolDecision { .. } => WorkerOutcome::Ignored,
            AgentCommand::SetSandboxRoot { root } => {
                self.checkpoint_store = crate::checkpoints::CheckpointStore::open(&root);
                self.sandbox_root = root;
                WorkerOutcome::Ignored
            }
            AgentCommand::SetContextLimit { limit } => {
                self.ctx_override = limit;
                WorkerOutcome::Ignored
            }
            AgentCommand::Compact { to_summarize } => {
                // Same-engine summarization, quiet run (no Token events).
                let msgs = crate::compact::summary_messages(&to_summarize);
                let (summary, stats) = self.generate_inner(0, &msgs, rx, None, false);
                let _ = self.tx.send(AgentEvent::CompactionDone {
                    summary,
                    compacted_tokens: stats.context_used,
                });
                WorkerOutcome::Ignored
            }
            AgentCommand::SetSamplingParams { temperature, top_p } => {
                if let Some(t) = temperature {
                    self.sampling_params.temperature = t;
                }
                if let Some(p) = top_p {
                    self.sampling_params.top_p = p;
                }
                self.sampler = self.sampling_params.into_sampler(self.seed);
                WorkerOutcome::Ignored
            }
            AgentCommand::LoadModel { name } => self.load_model(name),
            AgentCommand::Generate { turn_id, messages } => {
                // Plan mode prepends its preamble without touching the UI's
                // copy of the history.
                let messages = if self.plan_mode {
                    let mut m = Vec::with_capacity(messages.len() + 1);
                    m.push(grim_format::ChatMessage {
                        role: "system".to_string(),
                        content: PLAN_MODE_PREAMBLE.to_string(),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                    m.extend(messages);
                    m
                } else {
                    messages
                };
                if self.tools_enabled {
                    self.agentic_generate(
                        turn_id,
                        messages,
                        rx,
                        &self.tools.clone(),
                        self.sandbox_root.clone(),
                    );
                } else {
                    let (_text, stats) = self.generate(turn_id, &messages, rx, None);
                    let _ = self.tx.send(AgentEvent::TurnComplete { turn_id, stats });
                }
                WorkerOutcome::Ignored
            }
        }
    }

    /// Load a model, hot-swapping the previous one.
    /// Never leaves the worker in a silent no-model state: on failure the old model stays.
    fn load_model(&mut self, name: String) -> WorkerOutcome {
        let _ = self
            .tx
            .send(AgentEvent::ModelLoadStarted { name: name.clone() });

        let resolved = grim_core::catalog::resolve_model_preferring_grim(&name).or_else(|| {
            let p = std::path::Path::new(&name);
            if p.exists() {
                Some(p.to_path_buf())
            } else {
                None
            }
        });

        let Some(resolved) = resolved else {
            return WorkerOutcome::ModelLoadFailed {
                name,
                error: "not found".into(),
            };
        };
        let path_str = resolved.to_string_lossy().to_string();

        // 1. new load (old model stays resident so a failure keeps it usable).
        let model = match grim_engine::model_loader::load_from_path(&path_str) {
            Ok(m) => m,
            Err(e) => {
                // 3. old model resident: retry once after dropping it to free VRAM.
                if let Some(old) = self.current_id.clone() {
                    self.engine.unload_model(&old);
                    match grim_engine::model_loader::load_from_path(&path_str) {
                        Ok(m) => m,
                        Err(e2) => {
                            return WorkerOutcome::ModelLoadFailed {
                                name,
                                error: format!("load failed after retry: {e2}"),
                            };
                        }
                    }
                } else {
                    return WorkerOutcome::ModelLoadFailed {
                        name,
                        error: format!("load failed: {e}"),
                    };
                }
            }
        };
        let id = resolved
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&name)
            .to_string();

        // 2. register new, then unload old (brief coexistence;
        // the serial worker prevents any Generate from interleaving).
        self.engine.register_model(&id, model);
        if let Some(old) = self.current_id.clone() {
            if old != id {
                self.engine.unload_model(&old);
            }
        }

        // tokenizer by extension (run.rs:615-636 pattern).
        self.tokenizer = tokenizer_for_path(&path_str);
        self.vocab = self
            .tokenizer
            .as_ref()
            .map(|t| t.tokens.len())
            .unwrap_or(512);

        // sampler is rebuilt with the configured sampling params and seed on every load.
        self.sampler = self.sampling_params.into_sampler(self.seed);

        let catalog_entry = grim_core::catalog::list_local_models()
            .into_iter()
            .find(|e| e.path == path_str);
        let quant = catalog_entry.as_ref().map(|e| e.quant.clone());
        let context_length = catalog_entry
            .as_ref()
            .map(|e| e.context_length)
            .unwrap_or(0);
        let strategy = self
            .engine
            .strategy_for(&id)
            .map(|s| match s {
                Strategy::Plain => "plain (no speculation)",
                Strategy::DSpark => "DSpark",
                Strategy::NativeMtp => "native MTP",
                Strategy::DFlash2 => "DFlash2",
            })
            .unwrap_or("plain")
            .to_string();

        self.current_id = Some(id.clone());
        // Update active backend for diagnostics display.
        self.backend = std::env::var("GRIM_BACKEND").unwrap_or_else(|_| "rocm".into());
        let snapshot = self.make_snapshot(context_length, 0);
        let _ = self.tx.send(AgentEvent::Diagnostics { snap: snapshot });
        WorkerOutcome::ModelLoadOk {
            name,
            quant,
            context_length,
            strategy,
        }
    }

    /// Build a snapshot from engine telemetry + turn fields.
    fn make_snapshot(&self, context_length: u64, context_used: u64) -> DiagnosticsSnapshot {
        let (kv_used, kv_total, kv_used_blk, kv_total_blk) = self.engine.kv_cache_telemetry();
        // Probe for actual ROCm GPUs (not limited by the model loader's
        // fallback logic which returns only CPU when given Device::Cpu).
        let n = grim_backend_rocm::RocmDevice::probe()
            .map(|d| d.len())
            .unwrap_or(0);
        let (vram_used, vram_total, _) = grim_server::probe_vram_and_gpus(n);
        let (ram_used, ram_total) = grim_server::probe_sys_ram();

        DiagnosticsSnapshot {
            model_name: self.current_id.clone(),
            quant: None,
            backend: self.backend.clone(),
            strategy: None,
            encode_ms: None,
            prompt_tokens: 0,
            prefill_ms: self.engine.last_ttft_ms(),
            decode_tps: self.engine.tokens_per_sec().map(|v| v as f64),
            turn_tps: None,
            tokens_generated: 0,
            kv_used_bytes: kv_used,
            kv_total_bytes: kv_total,
            kv_blocks_used: kv_used_blk,
            kv_blocks_total: kv_total_blk,
            ctx_used: context_used,
            ctx_limit: self.ctx_override.unwrap_or(context_length),
            accepted_per_step: None,
            vram_used_bytes: vram_used,
            vram_total_bytes: vram_total,
            ram_used_bytes: ram_used,
            ram_total_bytes: ram_total,
            loading: false,
            generating: false,
        }
    }

    /// Run one turn of generation, streaming tokens and diagnostics.
    /// Returns the collected assistant text and turn stats.
    fn generate(
        &mut self,
        turn_id: u64,
        messages: &[grim_format::ChatMessage],
        rx: &Receiver<AgentCommand>,
        tools: Option<&[grim_format::ToolDef]>,
    ) -> (String, TurnStats) {
        self.generate_inner(turn_id, messages, rx, tools, true)
    }

    /// Like `generate`, but can suppress Token/Diagnostics streaming — used
    /// by compaction so the summary is not rendered into the transcript.
    fn generate_inner(
        &mut self,
        turn_id: u64,
        messages: &[grim_format::ChatMessage],
        rx: &Receiver<AgentCommand>,
        tools: Option<&[grim_format::ToolDef]>,
        emit_tokens: bool,
    ) -> (String, TurnStats) {
        let mut generated_text = String::new();
        let default_stats = TurnStats {
            encode_ms: 0.0,
            prompt_tokens: 0,
            prefill_ms: None,
            decode_tps: None,
            tokens_generated: 0,
            accepted_per_step: None,
            cancelled: false,
            context_used: 0,
            stop_reason: StopReason::default(),
        };
        let Some(model_id) = self.current_id.clone() else {
            let _ = self.tx.send(AgentEvent::Error {
                message: "no model loaded; use /model first".into(),
            });
            return (generated_text, default_stats);
        };
        let Some(tok) = self.tokenizer.clone() else {
            let _ = self.tx.send(AgentEvent::Error {
                message: "tokenizer unavailable".into(),
            });
            return (generated_text, default_stats);
        };

        let t0 = Instant::now();
        let prompt_ids = build_prompt_ids_with_tools(&tok, messages, tools);
        let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);

        let ctx_limit = self.ctx_override.unwrap_or_else(|| {
            grim_core::catalog::list_local_models()
                .iter()
                .find(|e| e.path.ends_with(&model_id))
                .map(|e| e.context_length)
                .unwrap_or(0)
        });

        let req = Request {
            id: request_id,
            prompt_tokens: prompt_ids.len(),
            max_new_tokens: 0,
            priority: 0,
            consumed_tokens: 0,
            // always explicit: the None default routes to "first registered",
            // which is wrong during the hot-swap window.
            model_id: Some(model_id),
            adapter_ids: vec![],
            input_ids: Some(prompt_ids.clone()),
            session: None,
            turn_boundaries: Vec::new(),
            token_bytes: None,
            text_alignment: None,
            generation_reserve: 0,
        };

        let mut history: Vec<u32> = prompt_ids.clone();
        let mut generated_count: usize = 0;
        let mut thought_splitter = ThoughtSplitter::default();
        let mut accepted_total: usize = 0;
        let mut accepted_steps: usize = 0;
        let mut cancelled = false;
        let mut last_logits_at = Instant::now();
        // Wall-clock bound on a stalled engine; tunable because a long prompt
        // prefill on a slow backend can legitimately exceed the default.
        let no_logits_timeout = Duration::from_millis(stall_timeout_ms());
        let mut last_diag = Instant::now();
        let turn_start = Instant::now();

        if let Err(e) = self.engine.enqueue_request(req) {
            let _ = self.tx.send(AgentEvent::Error {
                message: format!("enqueue failed: {e}"),
            });
            return (generated_text, default_stats);
        }

        loop {
            // Check for cancel flag (set by Cancel command in handle) or
            // cancel command in the channel.
            if self.cancel_requested {
                self.cancel_requested = false;
                cancelled = true;
                break;
            }
            match drain_turn_commands(rx, &mut self.deferred) {
                TurnControl::Continue => {}
                TurnControl::Cancel => {
                    // Also visible to the agentic loop after this returns.
                    self.cancel_requested = true;
                    cancelled = true;
                    break;
                }
                TurnControl::Quit => {
                    self.quit_requested = true;
                    cancelled = true;
                    break;
                }
            }
            if generated_count >= self.max_tokens {
                break;
            }
            if let Err(e) = self.engine.tick() {
                let _ = self.tx.send(AgentEvent::Error {
                    message: format!("engine tick failed: {e}"),
                });
                break;
            }
            let outcome = self.engine.last_outcome(request_id);
            let Some(outcome) = outcome else {
                // Request not driven this tick (e.g. paused). Skip sampling;
                // stall-guard bounds wall-clock time, not tick count.
                if last_logits_at.elapsed() > no_logits_timeout {
                    let _ = self.tx.send(AgentEvent::Error {
                        message: "engine produced no logits for 10s".into(),
                    });
                    break;
                }
                continue;
            };
            let Some(logits) = outcome.logits.as_deref() else {
                continue;
            };
            last_logits_at = Instant::now();

            if outcome.speculative {
                accepted_total += outcome.accepted_tokens.max(1);
                accepted_steps += 1;
            }

            let full = match logits.to_vec_f32() {
                Ok(v) => v,
                Err(e) => {
                    let _ = self.tx.send(AgentEvent::Error {
                        message: format!("logits readback failed: {e}"),
                    });
                    break;
                }
            };
            let vocab = self.vocab;
            let start = full.len().saturating_sub(vocab);
            let slice = &full[start..];
            let local = grim_backend_cpu::cpu_tensor(
                slice.to_vec(),
                grim_tensor::Shape::new(vec![slice.len()]),
            );
            let token = self
                .sampler
                .sample(&local, &history)
                .unwrap_or(0)
                .min((vocab as u32).saturating_sub(1));
            history.push(token);
            generated_count += 1;
            self.engine.record_generated_token(request_id, token);

            if is_eos_token(&tok, token) {
                break;
            }
            let text = tok.decode(&[token]);
            generated_text.push_str(&text);
            if emit_tokens {
                let (thought, visible) = thought_splitter.feed(&text);
                if !thought.is_empty() {
                    let _ = self.tx.send(AgentEvent::Thinking { turn_id, text: thought });
                }
                if !visible.is_empty() {
                    let _ = self.tx.send(AgentEvent::Token { turn_id, text: visible });
                }
            }

            if last_diag.elapsed() >= Duration::from_millis(100) {
                if emit_tokens {
                    let snap =
                        self.make_snapshot(ctx_limit, (prompt_ids.len() + generated_count) as u64);
                    let _ = self.tx.send(AgentEvent::Diagnostics { snap });
                }
                last_diag = Instant::now();
            }
        }

        self.engine.finish_request(request_id);

        if emit_tokens {
            let (thought, visible) = thought_splitter.finish();
            if !thought.is_empty() {
                let _ = self.tx.send(AgentEvent::Thinking { turn_id, text: thought });
            }
            if !visible.is_empty() {
                let _ = self.tx.send(AgentEvent::Token { turn_id, text: visible });
            }
        }

        let stop_reason = if cancelled {
            StopReason::Cancelled
        } else if generated_count >= self.max_tokens {
            StopReason::MaxTokens
        } else {
            StopReason::EndTurn
        };
        let elapsed = turn_start.elapsed().as_secs_f64();
        let stats = TurnStats {
            encode_ms,
            prompt_tokens: prompt_ids.len(),
            prefill_ms: self.engine.last_ttft_ms(),
            decode_tps: if generated_count > 0 {
                Some(generated_count as f64 / elapsed.max(1e-9))
            } else {
                None
            },
            tokens_generated: generated_count,
            accepted_per_step: acceptance_rate(accepted_total, accepted_steps),
            cancelled,
            context_used: (prompt_ids.len() + generated_count) as u64,
            stop_reason,
        };
        let snap = self.make_snapshot(ctx_limit, stats.context_used);
        let _ = self.tx.send(AgentEvent::Diagnostics { snap });
        // Note: TurnComplete is now sent by the caller (agentic_generate) after
        // the tool loop resolves, or directly by generate when tools are off.
        (generated_text, stats)
    }

    /// Run an agentic turn with tool calling. Loops: generate → parse tool
    /// calls → emit ToolCall → wait for ToolResult → inject → re-generate.
    fn agentic_generate(
        &mut self,
        turn_id: u64,
        mut messages: Vec<grim_format::ChatMessage>,
        rx: &Receiver<AgentCommand>,
        tools: &[grim_format::ToolDef],
        sandbox_root: PathBuf,
    ) {
        use grim_server::tool_parse::{self, ToolFamily};
        let max_iters = self.max_iters; // Prevent infinite loops.
        // Clear any stale cancel request at the start of a new turn.
        self.cancel_requested = false;
        // Hooks are re-read per turn so a config edit applies without a restart.
        let hooks = crate::hooks::load_hooks();
        let mut total_stats = TurnStats {
            encode_ms: 0.0,
            prompt_tokens: 0,
            prefill_ms: None,
            decode_tps: None,
            tokens_generated: 0,
            accepted_per_step: None,
            cancelled: false,
            context_used: 0,
            stop_reason: StopReason::default(),
        };

        for _ in 0..max_iters {
            let (generated_text, stats) = self.generate(turn_id, &messages, rx, Some(tools));
            total_stats.tokens_generated += stats.tokens_generated;
            total_stats.context_used = stats.context_used;
            total_stats.stop_reason = stats.stop_reason;
            total_stats.encode_ms += stats.encode_ms;
            total_stats.prompt_tokens = stats.prompt_tokens;
            total_stats.prefill_ms = stats.prefill_ms;
            total_stats.decode_tps = stats.decode_tps;
            total_stats.accepted_per_step = stats.accepted_per_step;

            // A quit ends the turn immediately.
            if self.quit_requested {
                let _ = self.tx.send(AgentEvent::TurnComplete {
                    turn_id,
                    stats: total_stats,
                });
                return;
            }

            // Check for cancel between generation iterations.
            if self.cancel_requested {
                self.cancel_requested = false;
                total_stats.cancelled = true;
                total_stats.stop_reason = StopReason::Cancelled;
                let _ = self.tx.send(AgentEvent::TurnComplete {
                    turn_id,
                    stats: total_stats,
                });
                return;
            }

            // Parse the generated text for tool calls.
            let family = ToolFamily::Auto; // Try all conventions.
            let outcome = tool_parse::parse_tool_calls(&generated_text, family);
            let calls = match outcome.calls {
                Some(calls) if !calls.is_empty() => calls,
                _ => {
                    // No tool calls - the turn is complete.
                    let _ = self.tx.send(AgentEvent::TurnComplete {
                        turn_id,
                        stats: total_stats,
                    });
                    return;
                }
            };

            // Record the assistant message that produced these calls BEFORE appending tool results, so the message history
            // matches the canonical sequence (assistant with tool_calls, then one tool message per call) on the next render.
            messages.push(grim_format::ChatMessage {
                role: "assistant".to_string(),
                content: crate::tools::strip_tool_markup(&generated_text),
                tool_calls: Some(calls.clone()),
                tool_call_id: None,
                name: None,
            });

            // Process each tool call.
            for call in calls {
                let call_id = call.id.clone();
                let name = call.name.clone();

                // A sub-agent runs on this thread with a fresh history; only
                // its final answer returns to the parent.
                if name == "task" {
                    let args: serde_json::Value =
                        serde_json::from_str(&call.arguments).unwrap_or_default();
                    let prompt = args["prompt"].as_str().unwrap_or_default().to_string();
                    let description = args["description"].as_str().unwrap_or("subtask").to_string();
                    let outcome = if prompt.trim().is_empty() {
                        crate::subagents::SubagentOutcome {
                            final_text: "error: task needs a prompt".to_string(),
                            tools_used: Vec::new(),
                            iterations: 0,
                        }
                    } else {
                        self.run_subagent(turn_id, &description, &prompt, rx)
                    };
                    let output = format!(
                        "{}\n\n[sub-agent: {} iteration(s), tools: {}]",
                        outcome.final_text,
                        outcome.iterations,
                        if outcome.tools_used.is_empty() {
                            "none".to_string()
                        } else {
                            outcome.tools_used.join(", ")
                        }
                    );
                    let _ = self.tx.send(AgentEvent::ToolExec {
                        turn_id,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: call.arguments.clone(),
                        output: output.clone(),
                    });
                    messages.push(grim_format::ChatMessage {
                        role: "tool".to_string(),
                        content: output,
                        tool_call_id: Some(call_id),
                        name: Some(name),
                        tool_calls: None,
                    });
                    continue;
                }

                // update_tasks targets the UI sidebar, not the filesystem: parse it here, push the new list to
                // the UI, and reply with a summary - no approval needed, it mutates no user data.
                if name == "update_tasks" {
                    let output = match crate::tools::parse_update_tasks(&call.arguments) {
                        Ok(items) => {
                            let summary = crate::tools::summarize_tasks(&items);
                            let _ = self.tx.send(AgentEvent::TaskSync { tasks: items });
                            summary
                        }
                        Err(e) => format!("error: {e}"),
                    };
                    let _ = self.tx.send(AgentEvent::ToolExec {
                        turn_id,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: call.arguments.clone(),
                        output: output.clone(),
                    });
                    messages.push(grim_format::ChatMessage {
                        role: "tool".to_string(),
                        content: output,
                        tool_call_id: Some(call_id),
                        name: Some(name),
                        tool_calls: None,
                    });
                    continue;
                }

                // Plan mode blocks mutations: answer the model with a rejection
                // instead of prompting the user, so the loop keeps going and
                // the model must present a plan as text. Research tools stay
                // available, matching the preamble.
                if self.plan_mode && !plan_mode_allows(&name) {
                    let output = format!(
                        "rejected: plan mode is active. {name} is disabled; \
                         present the plan and ask the user to exit plan mode."
                    );
                    let _ = self.tx.send(AgentEvent::ToolExec {
                        turn_id,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: call.arguments.clone(),
                        output: output.clone(),
                    });
                    messages.push(grim_format::ChatMessage {
                        role: "tool".to_string(),
                        content: output,
                        tool_call_id: Some(call_id),
                        name: Some(name),
                        tool_calls: None,
                    });
                    continue;
                }

                // pre_tool hook: a non-zero exit blocks the call and its
                // message is fed back to the model as the tool result.
                if let Some(hook) = &hooks.pre_tool {
                    let payload = crate::hooks::tool_payload(
                        "pre_tool",
                        &name,
                        &call.arguments,
                        &sandbox_root,
                        None,
                    );
                    let rejection = match crate::hooks::run_hook(hook, &payload) {
                        crate::hooks::HookOutcome::Allowed { .. } => None,
                        crate::hooks::HookOutcome::Blocked { message } => {
                            Some(format!("blocked by pre_tool hook: {message}"))
                        }
                        crate::hooks::HookOutcome::TimedOut => {
                            Some("blocked: pre_tool hook timed out".to_string())
                        }
                    };
                    if let Some(output) = rejection {
                        let _ = self.tx.send(AgentEvent::ToolExec {
                            turn_id,
                            call_id: call_id.clone(),
                            name: name.clone(),
                            arguments: call.arguments.clone(),
                            output: output.clone(),
                        });
                        messages.push(grim_format::ChatMessage {
                            role: "tool".to_string(),
                            content: output,
                            tool_call_id: Some(call_id),
                            name: Some(name),
                            tool_calls: None,
                        });
                        continue;
                    }
                }

                // Auto-execute read-only built-in tools; everything else (mutations and ALL mcp_* tools, since
                // they are not in this match) requires either an always-allow rule or approval.
                let is_read_only =
                    matches!(name.as_str(), "read_file" | "list_files" | "search_files");
                let allowed = is_read_only || {
                    self.permissions
                        .lock()
                        .map(|p| p.permits(&name, &call.arguments))
                        .unwrap_or(false)
                };
                if allowed {
                    let result = crate::tools::execute_tool_checked(
                        &call,
                        &crate::tools::Sandbox::new(sandbox_root.clone()),
                        &self.checkpoint_store,
                        &self.mcp.clone(),
                    );
                    let output = match result {
                        Ok(s) => s,
                        Err(e) => format!("error: {e}"),
                    };
                    self.run_post_tool_hook(
                        hooks.post_tool.as_ref(),
                        &name,
                        &call.arguments,
                        &output,
                        &sandbox_root,
                    );
                    // Mirror the exchange to the UI so the transcript shows
                    // the call and the next turn's history includes it.
                    let _ = self.tx.send(AgentEvent::ToolExec {
                        turn_id,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: call.arguments.clone(),
                        output: output.clone(),
                    });
                    messages.push(grim_format::ChatMessage {
                        role: "tool".to_string(),
                        content: output,
                        tool_call_id: Some(call_id),
                        name: Some(name),
                        tool_calls: None,
                    });
                } else {
                    // Mutation tool - emit ToolCall and wait for the user's decision.
                    let _ = self.tx.send(AgentEvent::ToolCall {
                        turn_id,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: call.arguments.clone(),
                    });
                    let decision = self.wait_for_decision(rx, turn_id, &call_id);
                    let output = match decision {
                        None | Some(ToolDecision::RejectOnce) => {
                            "tool call denied by user".to_string()
                        }
                        Some(decision) => {
                            if decision == ToolDecision::AllowAlways {
                                if let Ok(mut rules) = self.permissions.lock() {
                                    rules.add(crate::permissions::rule_for_tool_call(
                                        &name,
                                        &call.arguments,
                                    ));
                                    let _ = rules.save();
                                }
                            }
                            match crate::tools::execute_tool_checked(
                                &call,
                                &crate::tools::Sandbox::new(sandbox_root.clone()),
                                &self.checkpoint_store,
                                &self.mcp.clone(),
                            ) {
                                Ok(s) => s,
                                Err(e) => format!("error: {e}"),
                            }
                        }
                    };
                    self.run_post_tool_hook(
                        hooks.post_tool.as_ref(),
                        &name,
                        &call.arguments,
                        &output,
                        &sandbox_root,
                    );
                    let _ = self.tx.send(AgentEvent::ToolExec {
                        turn_id,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: call.arguments.clone(),
                        output: output.clone(),
                    });
                    messages.push(grim_format::ChatMessage {
                        role: "tool".to_string(),
                        content: output,
                        tool_call_id: Some(call_id),
                        name: Some(name),
                        tool_calls: None,
                    });
                }
            }
        }
        total_stats.stop_reason = StopReason::MaxTurnRequests;
        let _ = self.tx.send(AgentEvent::TurnComplete {
            turn_id,
            stats: total_stats,
        });
    }

    /// Run a nested agent on this thread: fresh history, nothing streamed to
    /// the frontend, the same tools minus `task`, bounded iterations.
    fn run_subagent(
        &mut self,
        turn_id: u64,
        description: &str,
        prompt: &str,
        rx: &Receiver<AgentCommand>,
    ) -> crate::subagents::SubagentOutcome {
        use grim_server::tool_parse::{self, ToolFamily};
        let tools = crate::subagents::sub_tools(&self.tools);
        let mut messages = vec![grim_format::ChatMessage {
            role: "user".to_string(),
            content: format!("{description}\n\n{prompt}"),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let mut tools_used = Vec::new();
        for iteration in 0..crate::subagents::MAX_SUBAGENT_ITERS {
            let (text, stats) = self.generate_inner(turn_id, &messages, rx, Some(&tools), false);
            if stats.cancelled {
                return crate::subagents::SubagentOutcome {
                    final_text: "[sub-agent cancelled]".to_string(),
                    tools_used,
                    iterations: iteration + 1,
                };
            }
            let calls = tool_parse::parse_tool_calls(&text, ToolFamily::Auto)
                .calls
                .unwrap_or_default();
            if calls.is_empty() {
                return crate::subagents::SubagentOutcome {
                    final_text: crate::tools::strip_tool_markup(&text),
                    tools_used,
                    iterations: iteration + 1,
                };
            }
            messages.push(grim_format::ChatMessage {
                role: "assistant".to_string(),
                content: crate::tools::strip_tool_markup(&text),
                tool_calls: Some(calls.clone()),
                tool_call_id: None,
                name: None,
            });
            for call in calls {
                tools_used.push(call.name.clone());
                // No interactive approval inside a sub-agent: read-only tools
                // run, mutations need an always-allow rule.
                let is_read_only =
                    matches!(call.name.as_str(), "read_file" | "list_files" | "search_files");
                let allowed = is_read_only
                    || self
                        .permissions
                        .lock()
                        .map(|p| p.permits(&call.name, &call.arguments))
                        .unwrap_or(false);
                let output = if allowed {
                    match crate::tools::execute_tool_checked(
                        &call,
                        &crate::tools::Sandbox::new(self.sandbox_root.clone()),
                        &self.checkpoint_store,
                        &self.mcp.clone(),
                    ) {
                        Ok(o) => o,
                        Err(e) => format!("error: {e}"),
                    }
                } else {
                    "error: this tool needs approval in the main agent".to_string()
                };
                messages.push(grim_format::ChatMessage {
                    role: "tool".to_string(),
                    content: output,
                    tool_call_id: Some(call.id),
                    name: Some(call.name),
                    tool_calls: None,
                });
            }
        }
        crate::subagents::SubagentOutcome {
            final_text: "[sub-agent hit its iteration cap]".to_string(),
            tools_used,
            iterations: crate::subagents::MAX_SUBAGENT_ITERS,
        }
    }

    /// Run the post_tool hook, if any. Its failure is logged, not fatal -
    /// the tool already ran.
    fn run_post_tool_hook(
        &mut self,
        hook: Option<&crate::hooks::HookCommand>,
        name: &str,
        arguments: &str,
        output: &str,
        cwd: &std::path::Path,
    ) {
        if let Some(hook) = hook {
            let payload =
                crate::hooks::tool_payload("post_tool", name, arguments, cwd, Some(output));
            if let crate::hooks::HookOutcome::Blocked { message } =
                crate::hooks::run_hook(hook, &payload)
            {
                eprintln!("[hooks] post_tool failed for {name}: {message}");
            }
        }
    }

    /// Wait for the user's decision on `call_id`, discarding unrelated
    /// commands. `None` means the wait timed out, the channel closed, or a
    /// cancel arrived (which is recorded for the outer loop).
    fn wait_for_decision(
        &mut self,
        rx: &Receiver<AgentCommand>,
        turn_id: u64,
        call_id: &str,
    ) -> Option<ToolDecision> {
        let deadline = Instant::now() + Duration::from_millis(self.approval_timeout_ms);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            match rx.recv_timeout(remaining) {
                Ok(AgentCommand::ToolDecision {
                    turn_id: t,
                    call_id: c,
                    decision,
                }) if t == turn_id && c == call_id => return Some(decision),
                Ok(AgentCommand::Quit) => {
                    self.quit_requested = true;
                    return None;
                }
                Ok(AgentCommand::Cancel) => {
                    self.cancel_requested = true;
                    return None;
                }
                Ok(cmd) => self.deferred.push_back(cmd),
                Err(_) => return None,
            }
        }
    }
}

/// Build prompt token ids with optional tool definitions exposed to the
/// chat template via the `tools` Jinja variable.
fn build_prompt_ids_with_tools(
    tok: &GgufTokenizer,
    messages: &[grim_format::ChatMessage],
    tools: Option<&[grim_format::ToolDef]>,
) -> Vec<u32> {
    let mut ids = Vec::new();
    if tok.add_bos_token {
        if let Some(b) = tok.bos_token_id {
            ids.push(b);
        }
    } else if let Some(&b) = bos_prefix(tok).first() {
        ids.push(b);
    }
    let text = if tok.chat_template.is_some() {
        if let Some(tools) = tools {
            grim_format::render_messages_or_last_with_tools(tok, messages, Some(tools), None)
        } else {
            render_messages_or_last(tok, messages)
        }
    } else {
        messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default()
    };
    ids.extend(tok.encode(&text));
    ids
}

/// Build prompt token ids: BOS (when configured or a candidate exists) plus
/// the chat-template rendered messages, mirroring run.rs:863-886.
#[allow(dead_code)]
fn build_prompt_ids(tok: &GgufTokenizer, messages: &[grim_format::ChatMessage]) -> Vec<u32> {
    let mut ids = Vec::new();
    if tok.add_bos_token {
        if let Some(b) = tok.bos_token_id {
            ids.push(b);
        }
    } else if let Some(&b) = bos_prefix(tok).first() {
        ids.push(b);
    }
    let text = if tok.chat_template.is_some() {
        render_messages_or_last(tok, messages)
    } else {
        messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default()
    };
    ids.extend(tok.encode(&text));
    ids
}

/// Load a tokenizer by file extension (run.rs:615-636 pattern). Best-effort:
/// a missing tokenizer results in raw-id decoding.
fn tokenizer_for_path(path_str: &str) -> Option<GgufTokenizer> {
    let lower = path_str.to_lowercase();
    if lower.ends_with(".gguf") {
        if let Ok(provider) = GgufProvider::open(path_str) {
            return provider.tokenizer().ok();
        }
    } else if lower.ends_with(".grim") {
        let sibling = format!("{}.gguf", path_str.trim_end_matches(".grim"));
        if std::path::Path::new(&sibling).exists() {
            if let Ok(provider) = GgufProvider::open(&sibling) {
                return provider.tokenizer().ok();
            }
        }
    } else if lower.ends_with(".safetensors") || lower.ends_with(".bin") {
        let dir = std::path::Path::new(path_str)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let tj = dir.join("tokenizer.json");
        if tj.exists() {
            if let Some(tj_str) = tj.to_str() {
                return GgufTokenizer::from_hf_json(tj_str).ok();
            }
        }
    }
    None
}

/// Spawn the worker thread. The worker exits on `Quit`; a backend panic in
/// any command handler becomes an `Error` event rather than killing the UI thread.
pub fn spawn_agent(
    params: AgentConfig,
    rx: Receiver<AgentCommand>,
    tx: Sender<AgentEvent>,
    permissions: crate::permissions::SharedPermissions,
    mcp: crate::mcp::manager::SharedMcp,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
            repeat_penalty: params.repeat_penalty,
            thinking_level: ThinkingLevel::Default,
            min_tokens: 0,
            min_p: 0.0,
        };
        let mut worker = AgentRuntime {
            engine: Engine::new(EngineConfig::default()),
            sampler: sampling.into_sampler(params.seed),
            sampling_params: sampling,
            seed: params.seed,
            tokenizer: None,
            vocab: 512,
            current_id: None,
            ctx_override: None,
            next_request_id: 1,
            max_tokens: params.max_tokens,
            tx,
            tools_enabled: true, // Agentic coding mode enabled by default in TUI.
            sandbox_root: params
                .sandbox_root
                .clone()
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))),
            cancel_requested: false,
            backend: "rocm".into(), // Updated when a model is loaded.
            permissions,
            plan_mode: false,
            checkpoint_store: crate::checkpoints::CheckpointStore::open(
                &params
                    .sandbox_root
                    .clone()
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))),
            ),
            mcp,
            tools: crate::tools::coding_tools(),
            max_iters: params.max_iters,
            approval_timeout_ms: params.approval_timeout_ms,
            quit_requested: false,
            deferred: std::collections::VecDeque::new(),
        };

        // session_start hook: once per runtime, before any command.
        let hooks = crate::hooks::load_hooks();
        if let Some(hook) = &hooks.session_start {
            let payload = serde_json::json!({
                "event": "session_start",
                "cwd": std::env::current_dir()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            });
            let _ = crate::hooks::run_hook(hook, &payload);
        }

        while let Ok(cmd) = rx.recv() {
            if matches!(dispatch(&mut worker, cmd, &rx), WorkerOutcome::Quit) {
                break;
            }
            replay_deferred(&mut worker, &rx);
            if worker.quit_requested {
                break;
            }
        }
    })
}

/// Dispatch one command with panic isolation, forwarding its outcome events.
fn dispatch(
    worker: &mut AgentRuntime,
    cmd: AgentCommand,
    rx: &Receiver<AgentCommand>,
) -> WorkerOutcome {
    match std::panic::catch_unwind(AssertUnwindSafe(|| worker.handle(cmd, rx))) {
        Ok(WorkerOutcome::Quit) => WorkerOutcome::Quit,
        Ok(WorkerOutcome::Ignored) => WorkerOutcome::Ignored,
        Ok(WorkerOutcome::ModelLoadOk {
            name,
            quant,
            context_length,
            strategy,
        }) => {
            let _ = worker.tx.send(AgentEvent::ModelLoadOk {
                name,
                quant,
                context_length,
                strategy,
            });
            WorkerOutcome::Ignored
        }
        Ok(WorkerOutcome::ModelLoadFailed { name, error }) => {
            let _ = worker.tx.send(AgentEvent::ModelLoadFailed { name, error });
            WorkerOutcome::Ignored
        }
        Err(payload) => {
            let _ = worker.tx.send(AgentEvent::Error {
                message: panic_message(payload),
            });
            WorkerOutcome::Ignored
        }
    }
}

/// Replay commands deferred during a turn. Stops as soon as a quit is
/// requested, so a queued Generate or LoadModel never runs after /exit.
fn replay_deferred(worker: &mut AgentRuntime, rx: &Receiver<AgentCommand>) {
    while let Some(next) = worker.deferred.pop_front() {
        if worker.quit_requested {
            worker.deferred.push_front(next);
            break;
        }
        if matches!(dispatch(worker, next, rx), WorkerOutcome::Quit) {
            worker.quit_requested = true;
            break;
        }
    }
}

/// Incremental splitter for `think`-style reasoning spans in a token stream.
///
/// Markers can be split across deltas, so a suffix that could be the start of
/// the active marker is held back until the next feed (or [`Self::finish`]).
#[derive(Debug, Default)]
pub struct ThoughtSplitter {
    inside: bool,
    pending: String,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl ThoughtSplitter {
    /// Feed a delta; returns `(thought, visible)` text ready to emit.
    pub fn feed(&mut self, text: &str) -> (String, String) {
        self.pending.push_str(text);
        let mut thought = String::new();
        let mut visible = String::new();
        loop {
            let marker = if self.inside { THINK_CLOSE } else { THINK_OPEN };
            match self.pending.find(marker) {
                Some(pos) => {
                    let before: String = self.pending.drain(..pos).collect();
                    if self.inside {
                        thought.push_str(&before);
                    } else {
                        visible.push_str(&before);
                    }
                    self.pending.drain(..marker.len());
                    self.inside = !self.inside;
                }
                None => {
                    let hold = partial_suffix_len(&self.pending, marker);
                    let ready = self.pending.len() - hold;
                    let ready_text: String = self.pending.drain(..ready).collect();
                    if self.inside {
                        thought.push_str(&ready_text);
                    } else {
                        visible.push_str(&ready_text);
                    }
                    break;
                }
            }
        }
        (thought, visible)
    }

    /// Flush held-back text at the end of a turn.
    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.pending);
        let inside = std::mem::replace(&mut self.inside, false);
        if inside {
            (rest, String::new())
        } else {
            (String::new(), rest)
        }
    }
}

/// Length of the longest suffix of `s` that is a prefix of `marker`.
fn partial_suffix_len(s: &str, marker: &str) -> usize {
    let max = marker.len().min(s.len());
    (1..=max)
        .rev()
        .find(|&n| s.is_char_boundary(s.len() - n) && marker.starts_with(&s[s.len() - n..]))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tok() -> GgufTokenizer {
        let pairs = [
            ("<s>", 0u32),
            ("<|im_end|>", 3),
            ("<|endoftext|>", 4),
            ("</s>", 5),
        ];
        let mut token_to_id = HashMap::new();
        for (k, v) in pairs {
            token_to_id.insert(k.to_string(), v);
        }
        GgufTokenizer {
            tokens: vec!["<s>".into()],
            token_to_id,
            scores: None,
            model_type: String::new(),
            bpe_merges: None,
            byte_decoder: None,
            eos_token_id: Some(2),
            bos_token_id: Some(0),
            add_bos_token: false,
            unk_token_id: None,
            chat_template: None,
            architecture: None,
            pre: None,
            added_tokens: Vec::new(),
        }
    }

    #[test]
    fn eos_detection_covers_all_stop_tokens() {
        let t = tok();
        assert!(is_eos_token(&t, 2));
        assert!(is_eos_token(&t, 3));
        assert!(is_eos_token(&t, 4));
        assert!(is_eos_token(&t, 5));
        assert!(!is_eos_token(&t, 9));
    }

    #[test]
    fn bos_prefix_finds_first_candidate() {
        assert_eq!(bos_prefix(&tok()), vec![0]);
    }

    #[test]
    fn plan_mode_allows_only_research_tools() {
        for name in ["read_file", "list_files", "search_files"] {
            assert!(plan_mode_allows(name), "{name}");
        }
        for name in [
            "write_file",
            "edit_file",
            "run_command",
            "task",
            "update_tasks",
            "mcp_x_y",
        ] {
            assert!(!plan_mode_allows(name), "{name}");
        }
    }

    fn plain_runtime() -> AgentRuntime {
        let (tx, _rx) = std::sync::mpsc::channel();
        let sampling = SamplingParams {
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            thinking_level: ThinkingLevel::Default,
            min_tokens: 0,
            min_p: 0.0,
        };
        AgentRuntime {
            engine: Engine::new(EngineConfig::default()),
            sampler: sampling.into_sampler(1),
            sampling_params: sampling,
            seed: 1,
            tokenizer: None,
            vocab: 512,
            current_id: None,
            ctx_override: None,
            next_request_id: 1,
            max_tokens: 8,
            tx,
            tools_enabled: true,
            sandbox_root: std::path::PathBuf::from("."),
            cancel_requested: false,
            backend: "cpu".into(),
            permissions: crate::permissions::shared(
                crate::permissions::PermissionRules::default(),
            ),
            plan_mode: false,
            checkpoint_store: crate::checkpoints::CheckpointStore::open(
                std::path::Path::new("."),
            ),
            mcp: std::sync::Arc::new(std::sync::Mutex::new(
                crate::mcp::manager::McpManager::load(),
            )),
            tools: Vec::new(),
            max_iters: 2,
            approval_timeout_ms: 100,
            quit_requested: false,
            deferred: std::collections::VecDeque::new(),
        }
    }

    #[test]
    fn drain_defers_commands_and_reports_control() {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(AgentCommand::SetPlanMode { enabled: true }).unwrap();
        tx.send(AgentCommand::Quit).unwrap();
        let mut deferred = std::collections::VecDeque::new();
        assert_eq!(drain_turn_commands(&rx, &mut deferred), TurnControl::Quit);
        assert_eq!(deferred.len(), 1, "the non-control command is not dropped");
        assert!(matches!(deferred[0], AgentCommand::SetPlanMode { .. }));
        assert_eq!(drain_turn_commands(&rx, &mut deferred), TurnControl::Continue);
        tx.send(AgentCommand::Cancel).unwrap();
        assert_eq!(drain_turn_commands(&rx, &mut deferred), TurnControl::Cancel);
        assert_eq!(deferred.len(), 1, "Cancel is reported, not queued");
    }

    #[test]
    fn replay_applies_deferred_commands_and_stops_on_quit() {
        let _guard = crate::paths::env_lock();
        let dir = tempfile::tempdir().unwrap();
        unsafe { std::env::set_var("XDG_DATA_HOME", dir.path()) };
        let mut rt = plain_runtime();
        let (_cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        rt.deferred.push_back(AgentCommand::SetPlanMode { enabled: true });
        rt.deferred
            .push_back(AgentCommand::SetThinking { level: ThinkingLevel::High });
        replay_deferred(&mut rt, &cmd_rx);
        assert!(rt.plan_mode);
        assert!(rt.deferred.is_empty());

        rt.quit_requested = true;
        rt.deferred.push_back(AgentCommand::SetPlanMode { enabled: false });
        replay_deferred(&mut rt, &cmd_rx);
        assert!(rt.plan_mode, "a pending quit stops the replay");
        assert_eq!(rt.deferred.len(), 1);
        unsafe { std::env::remove_var("XDG_DATA_HOME") };
    }

    #[test]
    fn thought_splitter_separates_think_spans() {
        let mut sp = ThoughtSplitter::default();
        assert_eq!(sp.feed("plain "), (String::new(), "plain ".into()));
        // Marker split across two deltas.
        let (t, v) = sp.feed("<thi");
        assert_eq!((t.as_str(), v.as_str()), ("", ""));
        let (t, v) = sp.feed("nk>hmm");
        assert_eq!((t.as_str(), v.as_str()), ("hmm", ""));
        let (t, v) = sp.feed(" ok</thin");
        assert_eq!((t.as_str(), v.as_str()), (" ok", ""));
        let (t, v) = sp.feed("k>done");
        assert_eq!((t.as_str(), v.as_str()), ("", "done"));
    }

    #[test]
    fn thought_splitter_finish_flushes_held_text() {
        let mut sp = ThoughtSplitter::default();
        let (t, v) = sp.feed("abc<th");
        assert_eq!((t.as_str(), v.as_str()), ("", "abc"));
        let (t, v) = sp.finish();
        assert_eq!((t.as_str(), v.as_str()), ("", "<th"));
        let mut sp = ThoughtSplitter::default();
        let (t, v) = sp.feed("<think>open");
        assert_eq!((t.as_str(), v.as_str()), ("open", ""));
        let (t, v) = sp.finish();
        assert_eq!((t.as_str(), v.as_str()), ("", ""));
    }

    #[test]
    fn stall_timeout_reads_env_with_default() {
        let _guard = crate::paths::env_lock();
        unsafe { std::env::remove_var("GRIM_TUI_STALL_TIMEOUT_MS") };
        assert_eq!(stall_timeout_ms(), 10_000);
        unsafe { std::env::set_var("GRIM_TUI_STALL_TIMEOUT_MS", "600000") };
        assert_eq!(stall_timeout_ms(), 600_000);
        unsafe { std::env::set_var("GRIM_TUI_STALL_TIMEOUT_MS", "not-a-number") };
        assert_eq!(stall_timeout_ms(), 10_000);
        unsafe { std::env::remove_var("GRIM_TUI_STALL_TIMEOUT_MS") };
    }

    #[test]
    fn panic_message_extracts_string() {
        let p = std::panic::catch_unwind(|| panic!("boom")).unwrap_err();
        assert!(panic_message(p).contains("boom"));
        assert_eq!(panic_message(Box::new("plain string")), "plain string");
        assert_eq!(panic_message(Box::new(42_i32)), "unknown panic");
    }

    #[test]
    fn build_prompt_ids_prepends_bos() {
        let t = tok();
        let ids = build_prompt_ids(&t, &[]);
        assert_eq!(ids.first(), Some(&0));
    }
}
