//! Online draft-source policy (astrum P5): E/cost gate, output-neutral.
//!
//! Learns per (context-length bucket) EMA of committed tokens/ms for each draft
//! source and selects the better one with hysteresis. Output-neutral: changes
//! WHEN drafts are taken, never the tokens accepted. Gated by
//! `GRIM_ASTRUM_DRAFT_POLICY=1` at call sites (this module is pure logic).

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftSource {
    Mtp,
    Suffix,
    /// No draft source: plain decode wins the arbitration margin.
    ///
    /// `Suffix` stays a unit variant because the frozen
    /// `speculative_wrapper.rs` matches it as `DraftSource::Suffix`; the suffix
    /// window length `k` is an input of [`choose_source`], not carried here.
    None,
}

/// Per-step verify cost model used by draft-source arbitration (Task 10).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VerifyCost {
    /// Fixed cost of one verify step, in milliseconds.
    pub base_ms: f64,
    /// Extra cost per verified draft row, in milliseconds.
    pub per_row_ms: f64,
}

#[derive(Debug, Clone, Copy)]
struct Ema {
    value: f64,
    seeded: bool,
}

impl Ema {
    fn new() -> Self {
        Self { value: 0.0, seeded: false }
    }
    fn observe(&mut self, x: f64, alpha: f64) {
        if !self.seeded {
            self.value = x;
            self.seeded = true;
        } else {
            self.value = alpha * x + (1.0 - alpha) * self.value;
        }
    }
    fn get(&self) -> f64 {
        self.value
    }
    fn has_data(&self) -> bool {
        self.seeded
    }
}

const BUCKETS: usize = 3; // 0: <=512, 1: 513..=2048, 2: 2049+
const ALPHA: f64 = 0.1;

fn bucket(ctx_len: usize) -> usize {
    if ctx_len <= 512 { 0 } else if ctx_len <= 2048 { 1 } else { 2 }
}

#[derive(Debug, Clone)]
struct SourceStats {
    per_bucket: [Ema; BUCKETS],
}

impl SourceStats {
    fn new() -> Self {
        Self { per_bucket: [Ema::new(), Ema::new(), Ema::new()] }
    }
}

/// Online E/cost draft-source selector.
pub struct DraftPolicy {
    margin: f64,
    mtp: SourceStats,
    suffix: SourceStats,
    last: [DraftSource; BUCKETS],
}

impl DraftPolicy {
    pub fn new(margin: f64) -> Self {
        Self {
            margin,
            mtp: SourceStats::new(),
            suffix: SourceStats::new(),
            last: [DraftSource::Mtp; BUCKETS],
        }
    }

    /// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
    /// Kill-switch: `GRIM_ASTRUM_DRAFT_POLICY=0|false|off` disables it
    /// (output-neutral: it only chooses the draft source).
    pub fn from_env() -> Option<Self> {
        if let Ok(v) = std::env::var("GRIM_ASTRUM_DRAFT_POLICY") {
            let v = v.trim().to_ascii_lowercase();
            if v == "0" || v == "false" || v == "off" {
                return None;
            }
        }
        let margin = std::env::var("GRIM_ASTRUM_DRAFT_MARGIN")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.05);
        Some(Self::new(margin))
    }

    /// Select source for a context length (bucketed). MTP is the default until
    /// data shows suffix wins by more than `margin` with hysteresis.
    pub fn select(&mut self, ctx_len: usize) -> DraftSource {
        let b = bucket(ctx_len);
        let mtp = &self.mtp.per_bucket[b];
        let sfx = &self.suffix.per_bucket[b];
        let chosen = if !sfx.has_data() {
            DraftSource::Mtp
        } else if !mtp.has_data() {
            DraftSource::Suffix
        } else {
            let m = mtp.get();
            let s = sfx.get();
            if s > m * (1.0 + self.margin) {
                DraftSource::Suffix
            } else if m > s * (1.0 + self.margin) {
                DraftSource::Mtp
            } else {
                self.last[b] // hysteresis: keep previous within margin
            }
        };
        self.last[b] = chosen;
        chosen
    }

    /// Observe a completed draft round: committed tokens produced at `cost_ms`.
    pub fn observe(&mut self, src: DraftSource, committed: usize, cost_ms: f64) {
        self.observe_in_bucket(src, 0, committed, cost_ms);
    }

    /// Observe in an explicit context bucket (0/1/2) for deterministic testing/wiring.
    pub fn observe_in_bucket(
        &mut self,
        src: DraftSource,
        ctx_bucket: usize,
        committed: usize,
        cost_ms: f64,
    ) {
        let b = ctx_bucket.min(BUCKETS - 1);
        let x = if cost_ms > 0.0 {
            committed as f64 / cost_ms
        } else {
            0.0
        };
        match src {
            DraftSource::Mtp => self.mtp.per_bucket[b].observe(x, ALPHA),
            DraftSource::Suffix => self.suffix.per_bucket[b].observe(x, ALPHA),
            // Plain decode is not a draft source: nothing to learn.
            DraftSource::None => {}
        }
    }

    /// Convenience: observe and return the current selection for a context length.
    pub fn observe_and_select(
        &mut self,
        src: DraftSource,
        ctx_len: usize,
        committed: usize,
        cost_ms: f64,
    ) -> DraftSource {
        let b = bucket(ctx_len);
        self.observe_in_bucket(src, b, committed, cost_ms);
        self.select(ctx_len)
    }
}

pub fn draft_policy_enabled() -> bool {
    std::env::var("GRIM_ASTRUM_DRAFT_POLICY").ok().as_deref() == Some("1")
}

/// Minimum suffix match the prompt-lookup drafter will use (`SuffixDrafter`
/// clamps `min_match` to 3).
pub const SUFFIX_MIN_MATCH: usize = 3;

/// Relative gain over plain decode required before any draft source is used.
pub const PLAIN_MARGIN: f64 = 0.05;

/// Expected emitted tokens for a draft chain of up to `k` extra tokens with
/// per-token acceptance probability `p`: `1 + p + p^2 + ... + p^k`.
fn expected_chain(p: f64, k: usize) -> f64 {
    let p = p.clamp(0.0, 1.0);
    let mut acc = 1.0;
    let mut term = 1.0;
    for _ in 0..k {
        term *= p;
        acc += term;
    }
    acc
}

/// Pick the draft source with the highest expected tokens per millisecond.
///
/// `mtp_accept_ewma` is the observed (or assumed) per-token MTP acceptance; it
/// doubles as the conservative per-token acceptance proxy for a suffix chain.
/// `suffix_match_len` is the longest repeated suffix at the current tail (0 =
/// none). The cost model charges `base_ms` per verify step plus `per_row_ms`
/// per verified draft row (MTP = 1 row, suffix = k rows).
///
/// A draft source is only used when it beats plain decode by
/// [`PLAIN_MARGIN`]; with no usable cost model the decision falls back to
/// availability (suffix when a >= 3 token match exists).
pub fn choose_source(
    mtp_accept_ewma: f32,
    suffix_match_len: usize,
    cost: &VerifyCost,
) -> DraftSource {
    let base = cost.base_ms;
    if base <= 0.0 || !base.is_finite() {
        return if suffix_match_len >= SUFFIX_MIN_MATCH {
            DraftSource::Suffix
        } else {
            DraftSource::Mtp
        };
    }
    let per_row = if cost.per_row_ms.is_finite() {
        cost.per_row_ms.max(0.0)
    } else {
        f64::INFINITY
    };
    let p = (mtp_accept_ewma as f64).clamp(0.0, 1.0);
    let plain = 1.0 / base;
    let mtp = expected_chain(p, 1) / (base + per_row);
    let suffix = if suffix_match_len >= SUFFIX_MIN_MATCH {
        expected_chain(p, suffix_match_len) / (base + per_row * suffix_match_len as f64)
    } else {
        f64::NEG_INFINITY
    };
    let floor = plain * (1.0 + PLAIN_MARGIN);
    if suffix >= mtp && suffix > floor {
        DraftSource::Suffix
    } else if mtp > floor {
        DraftSource::Mtp
    } else {
        DraftSource::None
    }
}
