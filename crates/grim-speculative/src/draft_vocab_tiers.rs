//! Adaptive draft-vocabulary tiering (Card D1).
//!
//! Pure-Rust state machine (no GPU). Tracks observed anchor/verified token IDs
//! per request and widens the restricted draft-vocab row count when escapes
//! past the current tier boundary exceed 1/8 of observations after a minimum
//! sample count of 16.
//!
//! Enabled behind `GRIM_MTP_VOCAB_TIERS=1` (default OFF). An explicit
//! `GRIM_MTP_DRAFT_VOCAB > 0` override always wins.

/// Minimum observations before any tier promotion is considered.
pub const MIN_TIER_OBSERVATIONS: usize = 16;

/// True when `GRIM_MTP_VOCAB_TIERS=1` (or `true`/`on`).
pub fn vocab_tiers_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MTP_VOCAB_TIERS").as_deref(),
        Ok("1") | Ok("true") | Ok("on") | Ok("TRUE") | Ok("ON")
    )
}

/// Adaptive draft-vocab tier controller.
#[derive(Debug, Clone)]
pub struct DraftVocabTiers {
    /// Strictly ascending tier sizes; the last entry is the full vocab size.
    tiers: Vec<usize>,
    /// Index into `tiers` of the currently active tier.
    current_idx: usize,
    /// Explicit fixed override (`GRIM_MTP_DRAFT_VOCAB > 0`). Always wins.
    explicit_override: Option<usize>,
    /// Total observations since last reset/promotion.
    observations: usize,
    /// Observations with `token_id >= tiers[current_idx]` since last reset/promotion.
    escapes: usize,
}

impl DraftVocabTiers {
    /// Create a controller from ascending `tiers` (plus `full_vocab` appended if
    /// needed) and an optional explicit override (`Some(n)` for `n > 0`).
    pub fn new(mut tiers: Vec<usize>, full_vocab: usize, explicit_override: Option<usize>) -> Self {
        tiers.retain(|&t| t > 0 && t < full_vocab);
        tiers.sort_unstable();
        tiers.dedup();
        tiers.push(full_vocab.max(1));
        Self {
            tiers,
            current_idx: 0,
            explicit_override: explicit_override.filter(|&n| n > 0),
            observations: 0,
            escapes: 0,
        }
    }

    /// Default tier ladder for Qwen-family vocabularies (~152K–248K):
    /// 32K -> 64K -> 96K -> 150K -> full_vocab (filtered to `< full_vocab`).
    /// Informed by `GRIM_MTP_DRAFT_VOCAB_AUDIT` hit rates at 32K/64K and
    /// special tokens near the top of the ID range.
    pub fn for_vocab(full_vocab: usize, explicit_override: Option<usize>) -> Self {
        Self::new(vec![32_768, 65_536, 98_304, 150_000], full_vocab, explicit_override)
    }

    /// Current active draft-vocab row count. Explicit override always wins.
    pub fn active_rows(&self) -> usize {
        if let Some(n) = self.explicit_override {
            return n;
        }
        self.tiers[self.current_idx]
    }

    /// True if currently on the top (full-vocab) tier.
    pub fn is_full_vocab(&self) -> bool {
        self.explicit_override.is_none() && self.current_idx + 1 >= self.tiers.len()
    }

    /// Total observations recorded in the current window.
    pub fn observations(&self) -> usize {
        self.observations
    }

    /// Escapes recorded in the current window.
    pub fn escapes(&self) -> usize {
        self.escapes
    }

    /// Reset per-request state back to the smallest tier.
    pub fn reset(&mut self) {
        self.current_idx = 0;
        self.observations = 0;
        self.escapes = 0;
    }

    /// Observe one verified/anchor token ID. After at least 16 observations,
    /// if strictly more than 1/8 (`escapes * 8 > observations`) fall at or
    /// above the current tier boundary, promote to the next tier and reset
    /// the window counters. Returns `true` if the tier widened.
    pub fn observe(&mut self, token_id: u32) -> bool {
        if self.explicit_override.is_some() || self.current_idx + 1 >= self.tiers.len() {
            return false;
        }
        let boundary = self.tiers[self.current_idx];
        self.observations += 1;
        if (token_id as usize) >= boundary {
            self.escapes += 1;
        }
        if self.observations >= MIN_TIER_OBSERVATIONS && self.escapes * 8 > self.observations {
            self.current_idx += 1;
            self.observations = 0;
            self.escapes = 0;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stays_at_first_tier_below_min_observations() {
        let mut t = DraftVocabTiers::new(vec![32_768, 65_536], 151_936, None);
        assert_eq!(t.active_rows(), 32_768);
        // 15 escapes out of 15 observations: still < 16 minimum, must NOT widen.
        for _ in 0..15 {
            assert!(!t.observe(100_000));
        }
        assert_eq!(t.active_rows(), 32_768);
        // 16th observation pushes past minimum -> promotes.
        assert!(t.observe(100_000));
        assert_eq!(t.active_rows(), 65_536);
    }

    #[test]
    fn one_eighth_boundary_is_strictly_greater() {
        let mut t = DraftVocabTiers::new(vec![32_768, 65_536], 151_936, None);
        // Exactly 2/16 == 1/8 escapes must NOT promote.
        for _ in 0..14 {
            assert!(!t.observe(100));
        }
        assert!(!t.observe(40_000));
        assert!(!t.observe(40_000));
        assert_eq!(t.active_rows(), 32_768);
        // 3/17 > 1/8 (24 > 17) -> promotes!
        assert!(t.observe(40_000));
        assert_eq!(t.active_rows(), 65_536);
    }

    #[test]
    fn promotes_to_full_vocab_and_resets_cleanly() {
        let mut t = DraftVocabTiers::new(vec![32_768, 65_536], 151_936, None);
        for _ in 0..16 {
            t.observe(150_000);
        }
        assert_eq!(t.active_rows(), 65_536);
        for _ in 0..16 {
            t.observe(150_000);
        }
        assert_eq!(t.active_rows(), 151_936);
        assert!(t.is_full_vocab());
        // Already at full vocab: observe returns false.
        assert!(!t.observe(151_935));

        t.reset();
        assert_eq!(t.active_rows(), 32_768);
        assert_eq!(t.observations(), 0);
        assert_eq!(t.escapes(), 0);
        assert!(!t.is_full_vocab());
    }

    #[test]
    fn explicit_override_always_wins() {
        let mut t = DraftVocabTiers::new(vec![32_768, 65_536], 151_936, Some(48_000));
        assert_eq!(t.active_rows(), 48_000);
        for _ in 0..32 {
            assert!(!t.observe(150_000));
        }
        assert_eq!(t.active_rows(), 48_000);
        t.reset();
        assert_eq!(t.active_rows(), 48_000);
    }
}
