//! Dynamic Speculative Speculation-Depth PID Controller.
//! Automatically adjusts the speculative rollout depth $K \in [1, 5]$ online based on empirical token.

/// Configuration for the speculative rollout depth PID controller.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeDepthPidConfig {
    /// Target acceptance rate $\alpha^*$ (default 0.75).
    pub target_acceptance_rate: f32,
    /// Proportional gain $K_p$ (default 2.0).
    pub kp: f32,
    /// Integral gain $K_i$ (default 0.2).
    pub ki: f32,
    /// Derivative gain $K_d$ (default 0.1).
    pub kd: f32,
    /// Exponential moving average smoothing factor for acceptance rate (default 0.9).
    pub ema_decay: f32,
    /// Minimum rollout depth (default 1).
    pub min_depth: usize,
    /// Maximum rollout depth (default 5).
    pub max_depth: usize,
}

impl Default for SpeculativeDepthPidConfig {
    fn default() -> Self {
        Self {
            target_acceptance_rate: 0.75,
            kp: 2.0,
            ki: 0.2,
            kd: 0.1,
            ema_decay: 0.9,
            min_depth: 1,
            max_depth: 5,
        }
    }
}

/// Online PID controller that tunes speculative decoding depth $K$.
#[derive(Debug, Clone)]
pub struct SpeculativeDepthPidController {
    config: SpeculativeDepthPidConfig,
    current_depth: usize,
    ema_acceptance: f32,
    integral_error: f32,
    prev_error: f32,
    initialized: bool,
}

impl SpeculativeDepthPidController {
    /// Create a new PID controller with configuration.
    pub fn new(config: SpeculativeDepthPidConfig) -> Self {
        let initial_depth = (config.min_depth + config.max_depth) / 2;
        Self {
            config,
            current_depth: initial_depth.max(1),
            ema_acceptance: 0.75,
            integral_error: 0.0,
            prev_error: 0.0,
            initialized: false,
        }
    }

    /// Default PID controller.
    pub fn with_default_config() -> Self {
        Self::new(SpeculativeDepthPidConfig::default())
    }

    /// Current speculation depth $K$.
    pub fn current_depth(&self) -> usize {
        self.current_depth
    }

    /// Current smoothed acceptance rate estimate.
    pub fn acceptance_rate(&self) -> f32 {
        self.ema_acceptance
    }

    /// Update controller with step observation (`accepted_tokens`, `proposed_tokens`)
    /// and return the adjusted speculation depth $K_{t+1}$.
    pub fn update(&mut self, accepted_tokens: usize, proposed_tokens: usize) -> usize {
        if proposed_tokens == 0 {
            return self.current_depth;
        }

        let step_alpha = (accepted_tokens as f32) / (proposed_tokens as f32);

        if !self.initialized {
            self.ema_acceptance = step_alpha;
            self.initialized = true;
        } else {
            self.ema_acceptance = self.config.ema_decay * self.ema_acceptance
                + (1.0 - self.config.ema_decay) * step_alpha;
        }

        // Error: positive if acceptance is above target (can speculate more),
        // negative if acceptance is below target (should speculate less).
        let error = self.ema_acceptance - self.config.target_acceptance_rate;
        self.integral_error = (self.integral_error + error).clamp(-10.0, 10.0);
        let derivative_error = error - self.prev_error;
        self.prev_error = error;

        let delta = self.config.kp * error
            + self.config.ki * self.integral_error
            + self.config.kd * derivative_error;

        let target_float = (self.current_depth as f32) + delta;
        let new_depth = target_float.round() as isize;

        let clamped_depth = new_depth.clamp(
            self.config.min_depth as isize,
            self.config.max_depth as isize,
        ) as usize;

        self.current_depth = clamped_depth;
        self.current_depth
    }
}

/// Maximum supported draft depth for `AdaptiveDepthBandit`.
pub const ADAPT_MAX_DEPTH: usize = 8;

/// Configuration for the online adaptive speculative depth bandit (`ADAPT`).
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveDepthConfig {
    /// Sliding window of recent `(drafted, accepted)` outcomes (default 48).
    pub window: usize,
    /// Relative step-time slope `kappa` for interpolating unobserved depths (default 0.18).
    pub kappa: f64,
    /// Relative throughput gain required to move to a deeper depth (default 0.02 = +2%).
    pub hysteresis: f64,
    /// Probe a neighbor depth every N steps (`0` disables exploration; default 16).
    pub explore_interval: usize,
    /// EMA smoothing factor for per-depth wall time in ms (default 0.2).
    pub time_ema_alpha: f64,
    /// Minimum depth floor (default 0, allowing plain decode bypass).
    pub min_depth: usize,
}

impl Default for AdaptiveDepthConfig {
    fn default() -> Self {
        Self {
            window: 48,
            kappa: 0.18,
            hysteresis: 0.02,
            explore_interval: 16,
            time_ema_alpha: 0.2,
            min_depth: 0,
        }
    }
}

/// Online bandit maximizing expected tokens/sec `E[L(d)] / T[d]` over `d in [0, d_max]`.
#[derive(Debug, Clone)]
pub struct AdaptiveDepthBandit {
    config: AdaptiveDepthConfig,
    step_ms: [f64; ADAPT_MAX_DEPTH + 1],
    step_n: [u32; ADAPT_MAX_DEPTH + 1],
    steps: usize,
    last_chosen: usize,
    hist: std::collections::VecDeque<(u8, u8)>,
}

impl AdaptiveDepthBandit {
    pub fn new(config: AdaptiveDepthConfig) -> Self {
        Self {
            config,
            step_ms: [0.0; ADAPT_MAX_DEPTH + 1],
            step_n: [0; ADAPT_MAX_DEPTH + 1],
            steps: 0,
            last_chosen: 0,
            hist: std::collections::VecDeque::new(),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(AdaptiveDepthConfig::default())
    }

    /// Last depth selected by `choose()`.
    pub fn current_depth(&self) -> usize {
        self.last_chosen
    }

    /// Current EMA wall-time estimate (ms) for depth `d` (0.0 if unobserved).
    pub fn step_time_ms(&self, d: usize) -> f64 {
        let di = d.min(ADAPT_MAX_DEPTH);
        self.step_ms[di]
    }

    /// Record outcome of a completed step: `drafted` tokens proposed (`0` = plain),
    /// `accepted` tokens accepted, and wall-clock `elapsed_ms`.
    pub fn record(&mut self, drafted: usize, accepted: usize, elapsed_ms: f64) {
        let di = drafted.min(ADAPT_MAX_DEPTH);
        let accepted_clamped = accepted.min(di);
        let ms = if elapsed_ms.is_finite() && elapsed_ms > 1e-3 {
            elapsed_ms
        } else {
            1e-3
        };
        if self.step_n[di] == 0 || (self.step_n[di] == 1 && ms < self.step_ms[di] * 0.5) {
            self.step_ms[di] = ms;
        } else {
            let a = self.config.time_ema_alpha.clamp(0.01, 1.0);
            self.step_ms[di] = (1.0 - a) * self.step_ms[di] + a * ms;
        }
        self.step_n[di] = self.step_n[di].saturating_add(1);
        if di > 0 && self.config.window > 0 {
            self.hist.push_back((di as u8, accepted_clamped as u8));
            while self.hist.len() > self.config.window {
                self.hist.pop_front();
            }
        }
    }

    /// Select the depth `d in [min_depth, d_max]` maximizing expected tokens/sec.
    pub fn choose(&mut self, d_max: usize) -> usize {
        let dmax = d_max.min(ADAPT_MAX_DEPTH);
        let dmin = std::env::var("GRIM_SPEC_MIN_DEPTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(self.config.min_depth)
            .min(dmax);
        if dmax == 0 {
            self.last_chosen = 0;
            return 0;
        }
        self.steps = self.steps.saturating_add(1);

        // Per-position acceptance q[i] with Beta(1.2, 2.0) prior (mean 0.6, weight 2).
        let mut q = [0.6f64; ADAPT_MAX_DEPTH];
        for i in 0..dmax {
            let mut acc = 1.2f64;
            let mut tri = 2.0f64;
            for &(d, a) in &self.hist {
                if (d as usize) > i && (a as usize) >= i {
                    tri += 1.0;
                    if (a as usize) > i {
                        acc += 1.0;
                    }
                }
            }
            q[i] = acc / tri;
        }

        // Reference observed depth for interpolating unobserved T[d].
        let mut ref_d: Option<usize> = None;
        for d in 0..=dmax {
            if self.step_n[d] > 0
                && ref_d.map_or(true, |r| self.step_n[d] > self.step_n[r])
            {
                ref_d = Some(d);
            }
        }
        let kappa = self.config.kappa.max(0.0);
        let mut t = [1.0f64; ADAPT_MAX_DEPTH + 1];
        for d in 0..=dmax {
            if self.step_n[d] > 0 {
                t[d] = self.step_ms[d].max(1e-3);
            } else if let Some(r) = ref_d {
                t[d] = self.step_ms[r].max(1e-3) * (1.0 + kappa * d as f64)
                    / (1.0 + kappa * r as f64);
            } else {
                t[d] = 1.0 + kappa * d as f64;
            }
        }

        // Expected tokens/sec V[d] = E[L(d)] / T[d], with hysteresis favoring shallower depth.
        let hyst = self.config.hysteresis.max(0.0);
        let mut best = dmin;
        let mut best_v = -1.0f64;
        let mut e = 1.0f64;
        let mut chain = 1.0f64;
        for d in 0..=dmax {
            if d > 0 {
                chain *= q[d - 1];
                e += chain;
            }
            if d < dmin {
                continue;
            }
            let v = e / t[d];
            if best_v < 0.0 || v > best_v * (1.0 + hyst) {
                best_v = v;
                best = d;
            }
        }

        // Periodic neighbor exploration keeps adjacent T[d] estimates fresh.
        let ex = self.config.explore_interval;
        if ex >= 2 {
            if self.steps % ex == ex / 2 && best + 1 <= dmax {
                best += 1;
            } else if self.steps % ex == 0 && best > dmin {
                best -= 1;
            }
        }

        self.last_chosen = best;
        best
    }
}

/// Unified propose-depth authority for `SpeculativeCausalLm`.
/// Default: `Adaptive(AdaptiveDepthBandit)`. Rollback: `GRIM_SPEC_DEPTH_MODE=pid`.
#[derive(Debug, Clone)]
pub enum DepthController {
    Adaptive(AdaptiveDepthBandit),
    Pid(SpeculativeDepthPidController),
}

impl DepthController {
    pub fn adaptive(config: AdaptiveDepthConfig) -> Self {
        Self::Adaptive(AdaptiveDepthBandit::new(config))
    }

    pub fn pid(config: SpeculativeDepthPidConfig) -> Self {
        Self::Pid(SpeculativeDepthPidController::new(config))
    }

    /// Construct from `GRIM_SPEC_DEPTH_MODE` (`pid` = legacy PID rollback; default = `Adaptive`).
    pub fn from_env() -> Self {
        match std::env::var("GRIM_SPEC_DEPTH_MODE")
            .ok()
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("pid") => Self::Pid(SpeculativeDepthPidController::with_default_config()),
            _ => Self::Adaptive(AdaptiveDepthBandit::with_default_config()),
        }
    }

    pub fn choose(&mut self, d_max: usize) -> usize {
        match self {
            Self::Adaptive(b) => b.choose(d_max),
            Self::Pid(p) => p.current_depth().min(d_max),
        }
    }

    pub fn record(&mut self, drafted: usize, accepted: usize, elapsed_ms: f64) {
        match self {
            Self::Adaptive(b) => b.record(drafted, accepted, elapsed_ms),
            // PID is COST-BLIND by construction: it tunes depth from the accept
            // rate only and IGNORES `elapsed_ms`. A step whose cost doubled at
            // equal acceptance does not move its depth - which is exactly why
            // the Adaptive arm (which prices time) is the default. Kept as the
            // documented rollback (`GRIM_SPEC_DEPTH_MODE=pid`); out of scope
            // for cost-aware tuning.
            Self::Pid(p) => {
                p.update(accepted, drafted);
            }
        }
    }

    pub fn current_depth(&self) -> usize {
        match self {
            Self::Adaptive(b) => b.current_depth(),
            Self::Pid(p) => p.current_depth(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_speculative_depth_pid_scaling() {
        let mut controller = SpeculativeDepthPidController::with_default_config();
        assert_eq!(controller.current_depth(), 3);

        // High acceptance (100% accepted) -> depth should scale up to max (5)
        for _ in 0..10 {
            controller.update(3, 3);
        }
        assert_eq!(controller.current_depth(), 5);

        // Low acceptance (0% accepted) -> depth should scale down to min (1)
        for _ in 0..20 {
            controller.update(0, 5);
        }
        assert_eq!(controller.current_depth(), 1);
    }

    /// A5: at EQUAL acceptance a depth that costs twice as much must lose.
    /// The Adaptive arm is constructed explicitly (the default constructor
    /// reads the env). Mutation: if `record` ignored `elapsed_ms` (the old
    /// 1.0-ms floor), both depths tie and the second assert picks depth 2.
    #[test]
    fn adaptive_depth_prefers_shallow_when_cost_doubles_at_equal_acceptance() {
        let cfg = AdaptiveDepthConfig {
            window: 48,
            kappa: 0.0,
            hysteresis: 0.0,
            explore_interval: 0,
            min_depth: 1,
            ..AdaptiveDepthConfig::default()
        };
        let mut cheap = DepthController::adaptive(cfg.clone());
        for _ in 0..8 {
            cheap.record(1, 1, 10.0);
            cheap.record(2, 2, 20.0);
        }
        assert_eq!(
            cheap.choose(2),
            1,
            "depth 2 at 2x cost with equal acceptance must not win"
        );

        // Control: same acceptance at the SAME cost -> deeper wins.
        let mut equal_cost = DepthController::adaptive(cfg);
        for _ in 0..8 {
            equal_cost.record(1, 1, 10.0);
            equal_cost.record(2, 2, 10.0);
        }
        assert_eq!(
            equal_cost.choose(2),
            2,
            "equal cost and equal acceptance must prefer the deeper window"
        );
    }
}
