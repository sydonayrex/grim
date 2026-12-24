//! Machine-readable fallback taxonomy (D2): every eager/host fallback emits
//! one JSON line when `GRIM_FALLBACK_LOG` is set, so silent downgrades show
//! up as countable events instead of free-form prose in stderr.
//!
//! Fire-and-forget by design: emission never fails, never panics, never
//! allocates on the hot path when disabled (one env read per call).

/// Why a fast path gave up and the caller degraded. One variant per
/// fallback class — adding a new fallback site without a variant is a
/// review failure, not a reason to reuse `Other`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackReason {
    GraphCaptureBegin,
    GraphCaptureEnd,
    GraphCaptureReplay,
    KvSeed,
    KvReseed,
    QkvArenaDevice,
    QkvStickyConfig,
    FusedQkvAttention,
    MoeDeviceDispatch,
    RopeDevBase,
    FusedFfn,
    Mxfp4Qkv,
    FusedQuantGemmDisabled,
    DeltaRuleDevice,
    MlaAbsorbedDecode,
    ShortConvDevice,
    SpeculativeDraft,
    LoraFusion,
    Other,
}

/// One fallback event. `component` is the emitting crate/module path
/// (e.g. `"grim-engine/scheduler"`); `detail` is a short human fragment.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FallbackEvent {
    pub component: &'static str,
    pub reason: FallbackReason,
    pub detail: String,
}

impl FallbackEvent {
    pub fn new(component: &'static str, reason: FallbackReason, detail: impl Into<String>) -> Self {
        Self {
            component,
            reason,
            detail: detail.into(),
        }
    }

    /// Render the machine-readable line (no I/O — unit-testable).
    pub fn format(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            format!(
                "{{\"component\":\"{}\",\"reason\":\"other\",\"detail\":\"serialization failed\"}}",
                self.component,
            )
        })
    }
}

/// True when fallback logging is on (`GRIM_FALLBACK_LOG=1/json/true`).
pub fn fallback_enabled() -> bool {
    matches!(
        std::env::var("GRIM_FALLBACK_LOG").as_deref(),
        Ok("1") | Ok("json") | Ok("true")
    )
}

/// Emit one JSON line to stderr when enabled; silent no-op otherwise.
/// Never fails — a logging path must not break the path it observes.
pub fn emit_fallback(component: &'static str, reason: FallbackReason, detail: impl Into<String>) {
    if !fallback_enabled() {
        return;
    }
    eprintln!("{}", FallbackEvent::new(component, reason, detail).format());
}

// ── T1: Per-request fast-path telemetry line + GRIM_STRICT_FASTPATH ─────────

/// Status of a named fast path during a request.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FastPathStatus {
    /// Fast path executed as requested.
    On,
    /// Fast path executed partially (with reason explaining the reduction).
    OnPartial(String),
    /// Fast path did not execute (reason explains why).
    Off(String),
}

impl FastPathStatus {
    pub fn is_off(&self) -> bool {
        matches!(self, Self::Off(_))
    }

    pub fn format_short(&self) -> String {
        match self {
            Self::On => "ON".to_string(),
            Self::OnPartial(r) => format!("ON(partial:{r})"),
            Self::Off(r) => format!("OFF({r})"),
        }
    }
}

/// One fast-path entry in the per-request telemetry summary.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct FastPathEntry {
    pub name: &'static str,
    pub status: FastPathStatus,
}

/// True when `GRIM_STRICT_FASTPATH=1` (or `true`/`on`).
pub fn strict_fastpath_enabled() -> bool {
    matches!(
        std::env::var("GRIM_STRICT_FASTPATH").as_deref(),
        Ok("1") | Ok("true") | Ok("on") | Ok("TRUE") | Ok("ON")
    )
}

/// Collects per-request fast-path states (`decode_graph`, `mtp`,
/// `restricted_draft_vocab`, `prefix_reuse`, plus optional metrics) and emits
/// one structured line at request completion.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct FastPathCollector {
    pub entries: Vec<FastPathEntry>,
    pub accept_per_round: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub verify_width: Option<usize>,
    pub suffix_mode: Option<String>,
    pub kv_format: Option<String>,
    /// True when restricted-vocab tier is active, marking confidence as slice-local.
    pub confidence_slice_local: bool,
    /// Number of verify rounds served by suffix/prompt-lookup drafting.
    pub suffix_rounds: u64,
    /// Total tokens accepted on suffix/prompt-lookup verify rounds.
    pub suffix_accepted_tokens: u64,
    /// Number of verify rounds served by MTP drafting.
    pub mtp_rounds: u64,
    /// Total tokens accepted on MTP verify rounds.
    pub mtp_accepted_tokens: u64,
    /// Maximum verify width observed during this request.
    pub max_verify_width: usize,
    /// Number of verify rounds with width >= 16.
    pub wide_verify_rounds_16plus: u64,
}

impl FastPathCollector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record or update a fast-path status by name.
    pub fn record(&mut self, name: &'static str, status: FastPathStatus) {
        if let Some(existing) = self.entries.iter_mut().find(|e| e.name == name) {
            existing.status = status;
        } else {
            self.entries.push(FastPathEntry { name, status });
        }
    }

    /// Convenience helper for `On`.
    pub fn record_on(&mut self, name: &'static str) {
        self.record(name, FastPathStatus::On);
    }

    /// Convenience helper for `Off(reason)`.
    pub fn record_off(&mut self, name: &'static str, reason: impl Into<String>) {
        self.record(name, FastPathStatus::Off(reason.into()));
    }

    /// Convenience helper for `OnPartial(reason)`.
    pub fn record_partial(&mut self, name: &'static str, reason: impl Into<String>) {
        self.record(name, FastPathStatus::OnPartial(reason.into()));
    }

    /// Record one speculative verify round's source, width, and accepted count.
    pub fn record_verify_round(&mut self, used_suffix: bool, width: usize, accepted: usize) {
        if used_suffix {
            self.suffix_rounds += 1;
            self.suffix_accepted_tokens += accepted as u64;
        } else {
            self.mtp_rounds += 1;
            self.mtp_accepted_tokens += accepted as u64;
        }
        if width > self.max_verify_width {
            self.max_verify_width = width;
        }
        if width >= 16 {
            self.wide_verify_rounds_16plus += 1;
        }
    }

    /// Render the single structured telemetry line for logs/benchmarks.
    pub fn format_line(&self, request_id: u64) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(self.entries.len() + 6);
        for e in &self.entries {
            parts.push(format!("{}={}", e.name, e.status.format_short()));
        }
        if let Some(w) = self.verify_width {
            parts.push(format!("verify_width={w}"));
        }
        if let Some(s) = &self.suffix_mode {
            parts.push(format!("suffix={s}"));
        }
        if let Some(kv) = &self.kv_format {
            parts.push(format!("kv={kv}"));
        }
        if self.confidence_slice_local {
            parts.push("conf_scope=slice_local".to_string());
        }
        if let Some(a) = self.accept_per_round {
            parts.push(format!("accept_per_round={a:.3}"));
        }
        if let Some(t) = self.ttft_ms {
            parts.push(format!("ttft_ms={t:.2}"));
        }
        if let Some(d) = self.decode_ms {
            parts.push(format!("decode_ms={d:.2}"));
        }
        if self.suffix_rounds > 0 || self.mtp_rounds > 0 {
            parts.push(format!(
                "suffix_rounds={} suffix_acc={} mtp_rounds={} mtp_acc={} max_verify_width={} wide_16plus={}",
                self.suffix_rounds,
                self.suffix_accepted_tokens,
                self.mtp_rounds,
                self.mtp_accepted_tokens,
                self.max_verify_width,
                self.wide_verify_rounds_16plus
            ));
        }
        format!("[fastpath] req={request_id} {}", parts.join(" "))
    }

    /// Return all entries recorded as `Off`.
    pub fn off_entries(&self) -> Vec<&FastPathEntry> {
        self.entries.iter().filter(|e| e.status.is_off()).collect()
    }

    /// Under `strict`, return an `Err` naming every `Off` fast path and its reason.
    pub fn enforce_strict(&self, request_id: u64, strict: bool) -> Result<(), String> {
        if !strict {
            return Ok(());
        }
        let offs = self.off_entries();
        if offs.is_empty() {
            return Ok(());
        }
        let detail = offs
            .iter()
            .map(|e| format!("{}={}", e.name, e.status.format_short()))
            .collect::<Vec<_>>()
            .join(", ");
        Err(format!(
            "GRIM_STRICT_FASTPATH=1 violation for req={request_id}: {detail}"
        ))
    }

    /// Convenience: check using the `GRIM_STRICT_FASTPATH` env var.
    pub fn check_strict_env(&self, request_id: u64) -> Result<(), String> {
        self.enforce_strict(request_id, strict_fastpath_enabled())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fastpath_line_formats_all_states_and_metrics() {
        let mut fp = FastPathCollector::new();
        fp.record_on("decode_graph");
        fp.record_off("restricted_draft_vocab", "cross_device_head");
        fp.record_partial("prefix_reuse", "kv_only_no_recurrent");
        fp.record_on("mtp");
        fp.accept_per_round = Some(1.75);
        fp.ttft_ms = Some(123.4);
        fp.decode_ms = Some(45.6);
        let line = fp.format_line(7);
        assert!(line.contains("[fastpath] req=7"));
        assert!(line.contains("decode_graph=ON"));
        assert!(line.contains("restricted_draft_vocab=OFF(cross_device_head)"));
        assert!(line.contains("prefix_reuse=ON(partial:kv_only_no_recurrent)"));
        assert!(line.contains("mtp=ON"));
        assert!(line.contains("accept_per_round=1.750"));
        assert!(line.contains("ttft_ms=123.40"));
        assert!(line.contains("decode_ms=45.60"));
    }

    #[test]
    fn fastpath_strict_mode_rejects_off_entries() {
        let mut fp = FastPathCollector::new();
        fp.record_on("decode_graph");
        fp.record_off("restricted_draft_vocab", "cross_device_head");
        assert!(fp.enforce_strict(9, false).is_ok());
        let err = fp.enforce_strict(9, true).unwrap_err();
        assert!(err.contains("GRIM_STRICT_FASTPATH=1"));
        assert!(err.contains("restricted_draft_vocab=OFF(cross_device_head)"));
    }

    #[test]
    fn fastpath_strict_mode_passes_when_no_off_entries() {
        let mut fp = FastPathCollector::new();
        fp.record_on("decode_graph");
        fp.record_partial("prefix_reuse", "device_ckpt_only");
        assert!(fp.enforce_strict(1, true).is_ok());
    }

    #[test]
    fn fastpath_record_updates_existing_entry() {
        let mut fp = FastPathCollector::new();
        fp.record_on("mtp");
        fp.record_off("mtp", "no_nextn_block");
        assert_eq!(fp.entries.len(), 1);
        assert!(fp.entries[0].status.is_off());
    }

    /// D2: every reason serializes to a distinct snake_case token — the
    /// taxonomy is only useful if downstream `jq`/counters can split on it.
    #[test]
    fn fallback_reasons_serialize_distinct_snake_case() {
        let reasons = [
            FallbackReason::GraphCaptureBegin,
            FallbackReason::GraphCaptureEnd,
            FallbackReason::GraphCaptureReplay,
            FallbackReason::KvSeed,
            FallbackReason::KvReseed,
            FallbackReason::QkvArenaDevice,
            FallbackReason::QkvStickyConfig,
            FallbackReason::FusedQkvAttention,
            FallbackReason::MoeDeviceDispatch,
            FallbackReason::RopeDevBase,
            FallbackReason::FusedFfn,
            FallbackReason::Mxfp4Qkv,
            FallbackReason::FusedQuantGemmDisabled,
            FallbackReason::DeltaRuleDevice,
            FallbackReason::MlaAbsorbedDecode,
            FallbackReason::ShortConvDevice,
            FallbackReason::SpeculativeDraft,
            FallbackReason::LoraFusion,
            FallbackReason::Other,
        ];
        let mut seen = std::collections::HashSet::new();
        for r in reasons {
            let s = serde_json::to_string(&r).unwrap();
            assert!(
                s.starts_with('"') && !s.contains(char::is_uppercase),
                "snake_case token required, got {s}"
            );
            assert!(seen.insert(s), "duplicate reason token");
        }
    }

    /// D2: the emitted line round-trips through a JSON parser with all
    /// three fields present — proves machine-readability, not just prose.
    #[test]
    fn fallback_event_line_is_machine_readable_json() {
        let line = FallbackEvent::new(
            "grim-engine/scheduler",
            FallbackReason::GraphCaptureBegin,
            "capture_key=test ETA fallback",
        )
        .format();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["component"], "grim-engine/scheduler");
        assert_eq!(v["reason"], "graph_capture_begin");
        assert!(v["detail"].as_str().unwrap().contains("fallback"));
    }
}
