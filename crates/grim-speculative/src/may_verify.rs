//! Adaptive `may_verify` speculation gate with mandatory probe exception
//! (`kProbeChance = 0.85`, Q9) so EMA never permanently disables
//! speculation after a low-acceptance phase.

/// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
/// Kill-switch: `GRIM_SPEC_MAY_VERIFY=0|false|off` disables the gate.
#[inline]
pub fn spec_may_verify_enabled() -> bool {
    match std::env::var("GRIM_SPEC_MAY_VERIFY") {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            !(v == "0" || v == "false" || v == "off")
        }
        Err(_) => true,
    }
}

/// Adaptive speculative verification gate with per-slot acceptance EMA and
/// Basalt's probe exception (`probe_chance = 0.85` -> 15% probe probability
/// when `chance[0] < min_chance`).
#[derive(Debug, Clone)]
pub struct MayVerifyGate {
    chance: Vec<f32>,
    min_chance: f32,
    ema_alpha: f32,
    probe_chance: f32,
    rng_state: u64,
}

impl MayVerifyGate {
    pub fn new(
        depth: usize,
        min_chance: f32,
        ema_alpha: f32,
        probe_chance: f32,
        seed: u64,
    ) -> Self {
        Self {
            chance: vec![1.0; depth.max(1)],
            min_chance,
            ema_alpha: ema_alpha.clamp(0.01, 1.0),
            probe_chance: probe_chance.clamp(0.0, 1.0),
            rng_state: seed.max(1),
        }
    }

    /// Adapt the per-slot EMA to the model's actual MTP depth. The gate is
    /// constructed before a model is available, so the wrapper calls this on
    /// its first decode step. Preserves accumulated chances when the depth is
    /// unchanged.
    pub fn ensure_depth(&mut self, depth: usize) {
        let n = depth.max(1);
        if self.chance.len() != n {
            self.chance.resize(n, 1.0);
        }
    }

    /// Default Basalt parameters: `min_chance = 0.35`, `ema_alpha = 0.2`,
    /// `probe_chance = 0.85`.
    pub fn with_defaults(depth: usize) -> Self {
        Self::new(depth, 0.35, 0.2, 0.85, 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_unit_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Returns `true` when verification should run: either `chance[0] >= min_chance`
    /// OR the probe exception fires (`u >= probe_chance`).
    pub fn should_verify(&mut self) -> bool {
        if self.chance[0] >= self.min_chance {
            return true;
        }
        self.next_unit_f32() >= self.probe_chance
    }

    /// Updates per-slot acceptance EMA after a verification step.
    pub fn observe(&mut self, accepted: usize, drafted: usize) {
        let n = drafted.min(self.chance.len());
        let a = self.ema_alpha;
        for slot in 0..n {
            let hit = if slot < accepted { 1.0f32 } else { 0.0f32 };
            self.chance[slot] = (1.0 - a) * self.chance[slot] + a * hit;
        }
    }

    pub fn chance(&self, slot: usize) -> f32 {
        self.chance.get(slot).copied().unwrap_or(0.0)
    }
}

/// Request-local acceptance-triggered fallback (DeepSeek-V4 DSpark transfer).
/// When a window of `min_proposals` shows acceptance below `threshold`, the
/// next `cooldown_steps` steps run target-only; then a single probe step
/// re-enters speculation. The controller is seeded deterministically and never
/// reads the clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallbackConfig {
    pub min_proposals: usize,
    pub accept_threshold: f32,
    pub cooldown_steps: usize,
}

impl Default for FallbackConfig {
    fn default() -> Self {
        Self {
            min_proposals: 32,
            accept_threshold: 0.60,
            cooldown_steps: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpecFallback {
    config: FallbackConfig,
    accepted: usize,
    proposed: usize,
    cooldown: usize,
    speculating: bool,
    /// True once on the step that tripped the fallback; consumed for telemetry.
    tripped: bool,
}

impl SpecFallback {
    pub fn new(config: FallbackConfig) -> Self {
        Self {
            config,
            accepted: 0,
            proposed: 0,
            cooldown: 0,
            speculating: true,
            tripped: false,
        }
    }

    /// `GRIM_SPEC_FALLBACK=1` enables the controller (default OFF).
    pub fn from_env() -> Option<Self> {
        if !spec_may_verify_enabled() {
            return None;
        }
        if std::env::var("GRIM_SPEC_FALLBACK").ok().as_deref() != Some("1") {
            return None;
        }
        Some(Self::new(FallbackConfig::default()))
    }

    pub fn speculating(&self) -> bool {
        self.speculating
    }

    pub fn cooldown_remaining(&self) -> usize {
        self.cooldown
    }

    /// Consume the one-shot trip flag (for telemetry).
    pub fn take_tripped(&mut self) -> bool {
        std::mem::take(&mut self.tripped)
    }

    /// Reset on a new request id.
    pub fn reset(&mut self) {
        *self = Self::new(self.config);
    }

    pub fn observe(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        if !self.speculating {
            if self.cooldown > 0 {
                self.cooldown -= 1;
            }
            if self.cooldown == 0 {
                // Re-entry probe: start a fresh measurement window.
                self.speculating = true;
                self.tripped = false;
                self.accepted = 0;
                self.proposed = 0;
            }
            return;
        }
        self.accepted += accepted.min(proposed);
        self.proposed += proposed;
        if self.proposed >= self.config.min_proposals {
            let rate = self.accepted as f32 / self.proposed as f32;
            if rate < self.config.accept_threshold {
                self.speculating = false;
                self.tripped = true;
                self.cooldown = self.config.cooldown_steps;
                self.accepted = 0;
                self.proposed = 0;
            }
        }
    }
}

/// Cross-request verification budget allocator (D-Cut, arXiv:2607.14647).
///
/// Under high concurrency, long drafts waste computation on rejected tokens.
/// D-Cut allocates a shared verification budget across concurrent requests
/// by survival score: high-confidence requests get more verify depth, low-
/// confidence requests get less.  This prevents low-acceptance requests from
/// starving high-acceptance ones.
///
/// The allocator is request-scoped: each active request registers its
/// confidence profile and receives an allocated verify depth.
#[derive(Debug, Clone)]
pub struct CrossRequestBudget {
    /// Total verification budget (number of draft positions) across all
    /// concurrent requests.
    pub total_budget: usize,
    /// Per-request confidence scores (one per active request).
    requests: Vec<RequestBudget>,
}

#[derive(Debug, Clone)]
struct RequestBudget {
    /// Request id (opaque, for tracking).
    id: u64,
    /// Per-position confidence scores for this request's draft.
    confidence: Vec<f32>,
    /// Allocated verify depth (set by `allocate`).
    allocated: usize,
}

impl CrossRequestBudget {
    /// Create a new cross-request budget with the given total budget.
    pub fn new(total_budget: usize) -> Self {
        Self {
            total_budget: total_budget.max(1),
            requests: Vec::new(),
        }
    }

    /// Register a request with its draft confidence profile.
    /// Returns the request's index in the allocator.
    pub fn register(&mut self, id: u64, confidence: Vec<f32>) -> usize {
        let idx = self.requests.len();
        self.requests.push(RequestBudget {
            id,
            confidence,
            allocated: 0,
        });
        idx
    }

    /// Remove a completed request.
    pub fn unregister(&mut self, id: u64) {
        self.requests.retain(|r| r.id != id);
    }

    /// Allocate the verification budget across all registered requests.
    /// High-confidence requests get more depth; low-confidence get less.
    /// Returns the allocated depth for each request (in registration order).
    pub fn allocate(&mut self) -> Vec<usize> {
        if self.requests.is_empty() {
            return Vec::new();
        }

        // Compute survival score for each request: product of per-position
        // confidences (cumulative acceptance probability).
        let scores: Vec<f64> = self
            .requests
            .iter()
            .map(|r| {
                let mut survival = 1.0f64;
                for &c in &r.confidence {
                    survival *= c.clamp(0.01, 1.0) as f64;
                }
                survival.max(1e-6)
            })
            .collect();

        // Normalize scores to get allocation weights.
        let total_score: f64 = scores.iter().sum();
        let weights: Vec<f64> = scores.iter().map(|s| s / total_score).collect();

        // Allocate budget proportionally to weights, with minimum 1 per request.
        let n = self.requests.len();
        let mut allocated = vec![1usize; n];
        let mut remaining = self.total_budget.saturating_sub(n);

        // Sort requests by weight descending for greedy allocation.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            weights[b]
                .partial_cmp(&weights[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        for &idx in &order {
            if remaining == 0 {
                break;
            }
            let extra = (weights[idx] * remaining as f64).round() as usize;
            let extra = extra.min(remaining);
            allocated[idx] += extra;
            remaining = remaining.saturating_sub(extra);
        }

        // Distribute any leftover budget to the highest-weight request.
        if remaining > 0 && !order.is_empty() {
            allocated[order[0]] += remaining;
        }

        // Clamp each allocation to the request's draft length.
        for (i, req) in self.requests.iter().enumerate() {
            allocated[i] = allocated[i].min(req.confidence.len().max(1));
        }

        // Store allocated values.
        for (i, req) in self.requests.iter_mut().enumerate() {
            req.allocated = allocated[i];
        }

        allocated
    }

    /// Get the allocated depth for a request by index.
    pub fn allocated(&self, idx: usize) -> usize {
        self.requests.get(idx).map(|r| r.allocated).unwrap_or(1)
    }

    /// Number of active requests.
    pub fn num_requests(&self) -> usize {
        self.requests.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_acceptance_trips_target_only_then_probes() {
        let mut f = SpecFallback::new(FallbackConfig {
            min_proposals: 4,
            accept_threshold: 0.5,
            cooldown_steps: 3,
        });
        assert!(f.speculating());
        for _ in 0..4 {
            f.observe(0, 1);
        }
        assert!(!f.speculating());
        assert_eq!(f.cooldown_remaining(), 3);
        f.observe(1, 1);
        assert_eq!(f.cooldown_remaining(), 2);
        f.observe(1, 1);
        f.observe(1, 1);
        assert!(f.speculating(), "must probe again after the cooldown");
    }

    #[test]
    fn cross_request_budget_allocates_by_survival() {
        let mut budget = CrossRequestBudget::new(6);
        // High-confidence request
        budget.register(1, vec![0.9, 0.9, 0.9]);
        // Low-confidence request
        budget.register(2, vec![0.3, 0.3, 0.3]);
        let alloc = budget.allocate();
        assert_eq!(alloc.len(), 2);
        // High-confidence should get more
        assert!(alloc[0] > alloc[1], "high-conf should get more: {:?}", alloc);
        // Total should not exceed budget
        assert!(alloc.iter().sum::<usize>() <= 6 + 2, "total: {:?}", alloc);
    }

    #[test]
    fn cross_request_budget_empty() {
        let mut budget = CrossRequestBudget::new(4);
        let alloc = budget.allocate();
        assert!(alloc.is_empty());
    }

    #[test]
    fn cross_request_budget_single_request() {
        let mut budget = CrossRequestBudget::new(4);
        budget.register(1, vec![0.8, 0.8]);
        let alloc = budget.allocate();
        assert_eq!(alloc.len(), 1);
        assert!(alloc[0] >= 1);
    }
    #[test]
    fn healthy_acceptance_never_trips() {
        let mut f = SpecFallback::new(FallbackConfig::default());
        for _ in 0..100 {
            f.observe(3, 4);
        }
        assert!(f.speculating());
    }
}
