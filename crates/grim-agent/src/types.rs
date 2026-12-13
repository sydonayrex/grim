//! Shared data types between the harness runtime and frontends.

/// Per-model / per-turn snapshot rendered by a frontend's diagnostics panel.
/// Every telemetry field is optional because the engine can legitimately
/// return `None` (prefill not yet run, no KV cache, ...).
#[derive(Debug, Default, Clone)]
pub struct DiagnosticsSnapshot {
    /// Model id chosen by the user.
    pub model_name: Option<String>,
    /// Quantization label, e.g. `Q8_0`.
    pub quant: Option<String>,
    /// Backend + device, e.g. `rocm gfx1100` or `cpu`.
    pub backend: String,
    /// Speculative strategy label at load time.
    pub strategy: Option<String>,
    /// Encode time in ms (tokenizer.encode).
    pub encode_ms: Option<f64>,
    /// Prompt token count (after chat template + BOS).
    pub prompt_tokens: usize,
    /// Most recent TTFT in ms.
    pub prefill_ms: Option<f64>,
    /// Engine tokens-per-sec EMA.
    pub decode_tps: Option<f64>,
    /// Per-turn measured tok/s.
    pub turn_tps: Option<f64>,
    /// Tokens generated in the current turn.
    pub tokens_generated: usize,
    /// KV cache used bytes.
    pub kv_used_bytes: u64,
    /// KV cache total bytes.
    pub kv_total_bytes: u64,
    /// KV cache blocks used.
    pub kv_blocks_used: u64,
    /// KV cache total blocks.
    pub kv_blocks_total: u64,
    /// Tokens currently in context.
    pub ctx_used: u64,
    /// Context length limit from the model (or user override).
    pub ctx_limit: u64,
    /// Average accepted speculative tokens per step this turn.
    pub accepted_per_step: Option<f64>,
    /// Total VRAM used.
    pub vram_used_bytes: u64,
    /// Total VRAM.
    pub vram_total_bytes: u64,
    /// Total system RAM used.
    pub ram_used_bytes: u64,
    /// Total system RAM.
    pub ram_total_bytes: u64,
    /// True during a load or a load-retry.
    pub loading: bool,
    /// True during a streaming generation.
    pub generating: bool,
}

/// Why an agent turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StopReason {
    /// The turn ended successfully.
    #[default]
    EndTurn,
    /// The agent hit its token limit.
    MaxTokens,
    /// The agent hit its request limit for the turn.
    MaxTurnRequests,
    /// The agent refused to continue.
    Refusal,
    /// The client cancelled the turn.
    Cancelled,
}

impl StopReason {
    /// Stable wire name (matches the ACP schema).
    pub fn as_str(&self) -> &'static str {
        match self {
            StopReason::EndTurn => "end_turn",
            StopReason::MaxTokens => "max_tokens",
            StopReason::MaxTurnRequests => "max_turn_requests",
            StopReason::Refusal => "refusal",
            StopReason::Cancelled => "cancelled",
        }
    }
}

/// Average accepted tokens per step. Returns `None` when there were no steps.
pub fn acceptance_rate(accepted: usize, steps: usize) -> Option<f64> {
    if steps == 0 {
        None
    } else {
        Some(accepted as f64 / steps as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acceptance_rate_handles_zero_steps() {
        assert_eq!(acceptance_rate(0, 0), None);
        assert_eq!(acceptance_rate(7, 3), Some(7.0 / 3.0));
    }

    #[test]
    fn stop_reason_defaults_to_end_turn() {
        assert_eq!(StopReason::default(), StopReason::EndTurn);
    }

    #[test]
    fn snapshot_default_is_empty() {
        let s = DiagnosticsSnapshot::default();
        assert!(s.model_name.is_none());
        assert_eq!(s.ctx_limit, 0);
    }
}
