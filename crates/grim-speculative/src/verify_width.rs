//! Cost-aware speculation width (D-cut / CAST / DAS transfers).
//!
//! Picks how many already-drafted tokens to verify in one target pass by
//! maximising expected committed tokens per millisecond. Pure Rust logic:
//! no backend dependency, no wall-clock reads, deterministic for a given
//! profile and observation sequence. Enabled with `GRIM_SPEC_WIDTH=1`.

/// Measured cost model for one verification round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WidthConfig {
    /// Fixed target-forward cost (ms) for a verify pass.
    pub verify_base_ms: f64,
    /// Marginal target-forward cost (ms) per packed token.
    pub verify_slope_ms: f64,
    /// Draft cost (ms) already paid before verification.
    pub draft_cost_ms: f64,
    /// Fallback per-position survival probability when no confidence head exists.
    pub default_confidence: f32,
    /// Hard bounds on the number of drafted tokens verified.
    pub min_k: usize,
    pub max_k: usize,
    /// Early-exit threshold on cumulative reach probability (strata `early_cut = 0.04`).
    /// Draft/verify stops extending once `survival < early_cut` (0.0 disables).
    pub early_cut: f32,
}

impl Default for WidthConfig {
    fn default() -> Self {
        // Calibrated to measured RDNA4 Qwen4-35B-A3B MTP timings:
        // plain decode 30.5 ms/step (32.76 tok/s); MTP d2 (3 rows) 80.8 ms/step
        // (21.40 tok/s, 1.73 tok/step, accept 0.61); MTP head forward ~30.5 ms.
        // verify_base  = plain decode step cost
        // verify_slope = (80.8 - 30.5) / 2 = 25.15 ms per extra row
        // draft_cost   = MTP head forward (one layer, ~30.5 ms)
        // default_confidence = measured accept rate at d2 (0.61)
        Self {
            verify_base_ms: 30.5,
            verify_slope_ms: 25.0,
            draft_cost_ms: 30.5,
            default_confidence: 0.61,
            min_k: 1,
            max_k: 8,
            early_cut: 0.04,
        }
    }
}

/// Online width selector with a context-length budget class.
#[derive(Debug, Clone)]
pub struct WidthController {
    config: WidthConfig,
    /// Cap on verify width for short contexts (`context_len <= 64`). Default 1
    /// ("short context: no speculation"); raised by `GRIM_SPEC_WIDTH_SHORT_CAP`
    /// for unclamped short-context A/B experiments.
    short_cap: usize,
    accept_ema: f64,
    steps: u64,
    /// Per-width measured verify latency EMA in ms (index = verify width `k`, 1..=8).
    verify_ms_ema: [Option<f64>; 9],
}

impl WidthController {
    pub fn new(config: WidthConfig) -> Self {
        Self {
            config,
            short_cap: 3.min(config.max_k),
            accept_ema: 0.75,
            steps: 0,
            verify_ms_ema: [None; 9],
        }
    }

    /// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
    /// Kill-switch: `GRIM_SPEC_WIDTH=0|false|off` disables the controller.
    /// `GRIM_SPEC_WIDTH_PROFILE` optionally supplies
    /// `verify_base_ms,verify_slope_ms,draft_cost_ms`.
    pub fn from_env() -> Option<Self> {
        if let Ok(v) = std::env::var("GRIM_SPEC_WIDTH") {
            let v = v.trim().to_ascii_lowercase();
            if v == "0" || v == "false" || v == "off" {
                return None;
            }
        }
        let mut config = WidthConfig::default();
        if let Ok(profile) = std::env::var("GRIM_SPEC_WIDTH_PROFILE") {
            let parts: Vec<f64> = profile
                .split(',')
                .filter_map(|p| p.trim().parse::<f64>().ok())
                .collect();
            if parts.len() == 3 && parts.iter().all(|v| v.is_finite() && *v >= 0.0) {
                config.verify_base_ms = parts[0];
                config.verify_slope_ms = parts[1];
                config.draft_cost_ms = parts[2];
            }
        }
        let mut wc = Self::new(config);
        if let Ok(v) = std::env::var("GRIM_SPEC_WIDTH_SHORT_CAP") {
            let v = v.trim();
            wc.short_cap = if v.eq_ignore_ascii_case("unclamped") {
                wc.config.max_k
            } else {
                v.parse::<usize>().unwrap_or(1)
            }
            .clamp(1, wc.config.max_k);
        }
        Some(wc)
    }

    pub fn config(&self) -> &WidthConfig {
        &self.config
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn accept_rate(&self) -> f64 {
        self.accept_ema
    }

    pub fn observe(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let rate = (accepted.min(proposed) as f64) / proposed as f64;
        if self.steps == 0 {
            self.accept_ema = rate;
        } else {
            self.accept_ema = 0.8 * self.accept_ema + 0.2 * rate;
        }
        self.steps += 1;
    }

    /// Record a measured target-verify latency (ms) for verify width `k` (`1..=8`).
    pub fn observe_verify_ms(&mut self, width: usize, ms: f64) {
        if width == 0 || width >= self.verify_ms_ema.len() || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.verify_ms_ema[width] = Some(match self.verify_ms_ema[width] {
            Some(prev) => 0.8 * prev + 0.2 * ms,
            None => ms,
        });
    }

    /// True when the draft chain should continue extending given cumulative reach
    /// probability `survival` (early-exits when `survival < early_cut`).
    pub fn should_continue_draft(&self, survival: f32) -> bool {
        self.config.early_cut <= 0.0 || survival >= self.config.early_cut
    }

    /// Choose a verify width `k` for this round.
    ///
    /// `confidence` holds per-position survival estimates; `proposed` is the
    /// number of drafted tokens available. Short contexts skip speculation
    /// (the extra draft tax rarely buys a saved target pass); long contexts get
    /// a wider budget, capped by the measured max.
    pub fn choose(&self, confidence: &[f32], proposed: usize, context_len: usize) -> usize {
        let cap = if context_len <= 64 {
            self.short_cap
        } else if context_len >= 2048 {
            self.config.max_k + 1
        } else {
            self.config.max_k
        }
        .min(proposed);
        let floor = self.config.min_k.min(cap);
        if cap <= floor {
            return cap.max(1).min(proposed);
        }

        let mut best = floor;
        let mut best_utility = f64::NEG_INFINITY;
        let mut survival = 1.0f64;
        let mut expected = 1.0f64; // the guaranteed next-token (bonus) emission
        for k in 1..=cap {
            let c = confidence
                .get(k - 1)
                .copied()
                .unwrap_or(self.config.default_confidence)
                .clamp(0.01, 1.0) as f64;
            survival *= c;
            expected += survival;
            let verify_ms = self
                .verify_ms_ema
                .get(k)
                .copied()
                .flatten()
                .unwrap_or(self.config.verify_base_ms + self.config.verify_slope_ms * k as f64);
            let cost = verify_ms + self.config.draft_cost_ms;
            let utility = expected / cost.max(1e-6);
            if utility > best_utility {
                best_utility = utility;
                best = k;
            }
            if !self.should_continue_draft(survival as f32) {
                break;
            }
        }
        best.max(floor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_cut_stops_deep_low_confidence_draft_chain() {
        let c = WidthController::new(WidthConfig::default());
        assert!(c.should_continue_draft(0.50));
        assert!(!c.should_continue_draft(0.03));
        // High confidence for 3 steps -> allows depth=3..4; sharp drop stops early.
        assert_eq!(c.choose(&[0.95, 0.95, 0.95, 0.95], 4, 256), 4);
        assert!(c.choose(&[0.90, 0.03, 0.99, 0.99], 4, 256) <= 2);
    }

    #[test]
    fn measured_verify_ms_ema_steers_depth3_vs_depth4() {
        let mut c = WidthController::new(WidthConfig::default());
        // If depth=4 verify is much more expensive than depth=3, controller prefers depth=3.
        c.observe_verify_ms(1, 10.0);
        c.observe_verify_ms(2, 11.0);
        c.observe_verify_ms(3, 12.0);
        c.observe_verify_ms(4, 30.0);
        assert_eq!(c.choose(&[0.9, 0.9, 0.9, 0.9], 4, 256), 3);
    }

    #[test]
    fn width_respects_proposed_and_bounds() {
        let c = WidthController::new(WidthConfig {
            max_k: 8,
            ..Default::default()
        });
        assert_eq!(c.choose(&[1.0; 8], 3, 128), 3);
        assert_eq!(c.choose(&[1.0; 8], 3, 16), 3); // short context: default short_cap=3
        assert!(c.choose(&[1.0; 16], 16, 4096) <= 9); // long context: max_k + 1
        assert_eq!(c.choose(&[], 0, 128), 0);
    }

    #[test]
    fn short_context_cap_is_overrideable() {
        let mut c = WidthController::new(WidthConfig {
            max_k: 8,
            ..Default::default()
        });
        assert_eq!(c.choose(&[1.0; 8], 3, 16), 3); // default short_cap=3
        c.short_cap = 1;
        assert_eq!(c.choose(&[1.0; 8], 3, 16), 1);
        c.short_cap = 2;
        assert_eq!(c.choose(&[1.0; 8], 3, 16), 2);
        c.short_cap = 8;
        assert_eq!(c.choose(&[1.0; 8], 3, 16), 3);
    }

    #[test]
    fn width_truncates_on_low_confidence() {
        let c = WidthController::new(WidthConfig::default());
        let conf = [0.95, 0.95, 0.05, 0.05, 0.05];
        let k = c.choose(&conf, 5, 128);
        assert!(k <= 2, "deep low-confidence positions must not be verified, got {k}");
        assert!(k >= 1);
    }

    #[test]
    fn width_is_deterministic() {
        let a = WidthController::new(WidthConfig::default());
        let b = WidthController::new(WidthConfig::default());
        assert_eq!(a.choose(&[0.9, 0.8, 0.7], 3, 512), b.choose(&[0.9, 0.8, 0.7], 3, 512));
    }

    #[test]
    fn observe_tracks_ema_without_wall_clock() {
        let mut c = WidthController::new(WidthConfig::default());
        c.observe(2, 3);
        c.observe(1, 3);
        assert_eq!(c.steps(), 2);
        assert!(c.accept_rate() > 0.0 && c.accept_rate() < 1.0);
    }
}
