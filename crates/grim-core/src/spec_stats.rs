//! Speculative decoding counters reported by a `CausalLm`.

/// Cumulative speculative-decode counters.
///
/// `drafted_at[pos]` counts verified windows that proposed a token at draft
/// position `pos` (position 0 = the first draft token); `accepted_at[pos]`
/// counts how many of those were accepted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecStats {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub drafted_at: [u64; 8],
    pub accepted_at: [u64; 8],
}

impl SpecStats {
    /// Acceptance rate at draft position `pos`.
    ///
    /// 0.0 when nothing was drafted there or `pos` is out of range - never NaN.
    pub fn rate_at(&self, pos: usize) -> f64 {
        match (self.drafted_at.get(pos), self.accepted_at.get(pos)) {
            (Some(&d), Some(&a)) if d > 0 => a as f64 / d as f64,
            _ => 0.0,
        }
    }
}
