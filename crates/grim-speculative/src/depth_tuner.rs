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

/// Parse the `GRIM_SPEC_MIN_DEPTH` floor. `None` = not set (or unparseable),
/// so the caller's configured default applies; `Some(n)` = an explicit floor.
pub fn spec_depth_floor(value: Option<&str>) -> Option<usize> {
    value.and_then(|v| v.trim().parse::<usize>().ok())
}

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
    /// Marginal step-cost ratio cap for EXPLORATION (default 1.35).
    ///
    /// The campaign M3/M2 bound: probing one more verify row is skipped when
    /// the next depth's step time is more than this multiple of the current
    /// one. Attention cost is ~linear in verify rows (measured 1.49 at 8k-32k
    /// KV), so without the cap the bandit would keep paying for a third row it
    /// already knows is expensive. `f64::INFINITY` restores unconditional
    /// probing.
    pub explore_max_marginal_cost: f64,
    /// Re-probe a depth suppressed by the marginal-cost cap after this many
    /// consecutive skips (default 4; 0 disables the backoff).
    ///
    /// A suppressed depth's `t[d]` is never refreshed while it is skipped, so
    /// without a backoff one transient expensive sample (a competing process,
    /// a cold clock) would lock that depth out for the controller's lifetime -
    /// and the controller lives in `SpeculativeCausalLM`, i.e. across
    /// requests. The forced probe pays the expensive step once, then the
    /// refreshed estimate decides again.
    pub probe_backoff_skips: usize,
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
            explore_max_marginal_cost: 1.35,
            probe_backoff_skips: 4,
        }
    }
}

/// Online bandit maximizing expected tokens/sec `E[L(d)] / T[d]` over `d in [0, d_max]`.
#[derive(Debug, Clone)]
pub struct AdaptiveDepthBandit {
    config: AdaptiveDepthConfig,
    step_ms: [f64; ADAPT_MAX_DEPTH + 1],
    step_n: [u32; ADAPT_MAX_DEPTH + 1],
    /// Consecutive exploration skips caused by the marginal-cost cap, per depth.
    cap_skips: [u32; ADAPT_MAX_DEPTH + 1],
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
            cap_skips: [0; ADAPT_MAX_DEPTH + 1],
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
        // A fresh sample ends any marginal-cost suppression streak for this depth.
        self.cap_skips[di] = 0;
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
        let dmin = spec_depth_floor(std::env::var("GRIM_SPEC_MIN_DEPTH").ok().as_deref())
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

        // Periodic neighbor exploration keeps adjacent T[d] estimates fresh,
        // but never probes a depth whose marginal step cost exceeds the cap:
        // one more verify row must be cheaper than `explore_max_marginal_cost`
        // times the current one to be worth a probe.
        let ex = self.config.explore_interval;
        if ex >= 2 {
            let cap = self.config.explore_max_marginal_cost.max(0.0);
            let marginal_ok = |from: usize| {
                let next = from + 1;
                next <= dmax && t[next] <= t[from].max(1e-9) * cap
            };
            if self.steps % ex == ex / 2 && best + 1 <= dmax {
                let next = best + 1;
                if marginal_ok(best) {
                    self.cap_skips[next] = 0;
                    best = next;
                } else {
                    self.cap_skips[next] = self.cap_skips[next].saturating_add(1);
                    let backoff = self.config.probe_backoff_skips;
                    if backoff > 0 && self.cap_skips[next] as usize >= backoff {
                        // One forced probe refreshes the stale estimate; the
                        // next decision uses whatever `record` reports.
                        self.cap_skips[next] = 0;
                        best = next;
                    }
                }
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
        let floor = spec_depth_floor(std::env::var("GRIM_SPEC_MIN_DEPTH").ok().as_deref())
            .unwrap_or(0)
            .min(d_max);
        self.choose_with_floor(d_max, floor)
    }

    /// [`choose`] with the floor resolved by the caller, so the policy is
    /// testable without mutating the process environment.
    ///
    /// The floor is the owner's measurement pin (`GRIM_SPEC_MIN_DEPTH`): a cold
    /// streak may lower depth but never below it, and the bandit's periodic
    /// probe keeps sampling above it so a recovered accept rate can raise it
    /// again. Default 0 preserves the plain-decode bypass.
    pub fn choose_with_floor(&mut self, d_max: usize, floor: usize) -> usize {
        let floor = floor.min(d_max);
        match self {
            Self::Adaptive(b) => b.choose(d_max).max(floor),
            // The PID rollback is cost-blind, so a cold streak can drive it to
            // its own min; the owner's floor binds it too.
            Self::Pid(p) => p.current_depth().min(d_max).max(floor),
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

    /// The env floor parses strictly: unset or garbage means "no explicit
    /// floor", never a silent 0 that would disable a configured pin.
    #[test]
    fn min_depth_floor_parses_strictly() {
        assert_eq!(spec_depth_floor(None), None);
        assert_eq!(spec_depth_floor(Some("2")), Some(2));
        assert_eq!(spec_depth_floor(Some(" 3 ")), Some(3));
        assert_eq!(spec_depth_floor(Some("0")), Some(0));
        assert_eq!(spec_depth_floor(Some("nope")), None);
        assert_eq!(spec_depth_floor(Some("-1")), None);
    }

    /// The floor binds the PID rollback too, and never exceeds the requested
    /// depth (mutation: drop the `.max(floor)` -> RED).
    #[test]
    fn pid_arm_respects_the_min_depth_floor() {
        let mut pid = DepthController::pid(SpeculativeDepthPidConfig {
            min_depth: 1,
            max_depth: 5,
            ..Default::default()
        });
        // Drive the PID down to its own floor.
        for _ in 0..30 {
            pid.record(5, 0, 10.0);
        }
        assert_eq!(pid.choose_with_floor(4, 0), 1, "no floor: the PID's own min");
        assert_eq!(pid.choose_with_floor(4, 2), 2, "the floor lifts the PID arm");
        assert_eq!(pid.choose_with_floor(2, 3), 2, "never above the requested depth");
    }

    /// A cold streak lowers depth to the floor and not below it; the same
    /// streak without a floor drops to the plain-decode bypass (depth 0).
    #[test]
    fn cold_streak_stays_at_the_floor() {
        let cfg = AdaptiveDepthConfig {
            kappa: 0.18,
            explore_interval: 0,
            min_depth: 2,
            ..AdaptiveDepthConfig::default()
        };
        let mut pinned = DepthController::adaptive(cfg.clone());
        pinned.record(0, 0, 47.0);
        for _ in 0..4 {
            pinned.record(3, 0, 118.0);
        }
        assert_eq!(
            pinned.choose(3),
            2,
            "four rejects may lower depth to the floor, not below"
        );

        let mut free = DepthController::adaptive(AdaptiveDepthConfig {
            min_depth: 0,
            ..cfg
        });
        free.record(0, 0, 47.0);
        for _ in 0..4 {
            free.record(3, 0, 118.0);
        }
        assert_eq!(free.choose(3), 0, "no floor: the cost-blind arm drops to 0");
    }

    /// The bandit keeps sampling the arm above the floor, so a recovered
    /// accept rate can raise the depth again instead of a cold streak locking
    /// it out (mutation: drop the probe block -> RED).
    #[test]
    fn probe_samples_the_arm_above_the_floor() {
        let cfg = AdaptiveDepthConfig {
            kappa: 0.0,
            hysteresis: 0.0,
            explore_interval: 4,
            min_depth: 2,
            probe_backoff_skips: 2,
            ..AdaptiveDepthConfig::default()
        };
        let mut c = DepthController::adaptive(cfg);
        c.record(0, 0, 10.0);
        c.record(2, 0, 20.0);
        c.record(3, 0, 40.0);
        let picks: Vec<usize> = (0..12).map(|_| c.choose(3)).collect();
        assert!(
            picks.contains(&3),
            "the epsilon probe must sample depth 3 within 12 windows, got {picks:?}"
        );
    }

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

    /// J4: the exploration probe obeys the M3/M2 bound. With the third verify
    /// row costing 2x the second, no probe may select depth 2; at 1.1x it does.
    /// The L2 backoff is disabled here so this isolates the cap itself.
    #[test]
    fn exploration_skips_depth_above_marginal_cost_cap() {
        let cfg = AdaptiveDepthConfig {
            kappa: 0.0,
            hysteresis: 0.0,
            explore_interval: 2,
            min_depth: 0,
            probe_backoff_skips: 0,
            ..AdaptiveDepthConfig::default()
        };
        let mut expensive = DepthController::adaptive(cfg.clone());
        expensive.record(0, 0, 10.0);
        expensive.record(1, 1, 10.0);
        expensive.record(2, 2, 20.0); // T2/T1 = 2.0 > 1.35
        let picks: Vec<usize> = (0..12).map(|_| expensive.choose(2)).collect();
        assert!(
            !picks.contains(&2),
            "depth 2 at 2x marginal cost must not be probed, got {picks:?}"
        );

        // Control: the same shape at 1.1x marginal cost is probed.
        let mut cheap = DepthController::adaptive(cfg);
        cheap.record(0, 0, 10.0);
        cheap.record(1, 1, 10.0);
        cheap.record(2, 2, 11.0);
        let picks: Vec<usize> = (0..12).map(|_| cheap.choose(2)).collect();
        assert!(
            picks.contains(&2),
            "depth 2 at 1.1x marginal cost must still be probed, got {picks:?}"
        );
    }

    /// L2: one expensive sample must not lock a depth out forever. The first
    /// T2 sample is 2x T1, so the cap suppresses depth 2 - but after
    /// `probe_backoff_skips` consecutive suppressions the bandit forces one
    /// probe, and a cheap fresh sample makes depth 2 selectable again.
    /// Mutation: remove the forced probe (or the `cap_skips` reset in
    /// `record`) -> depth 2 is never picked -> RED.
    #[test]
    fn suppressed_depth_is_reprobed_after_backoff() {
        let cfg = AdaptiveDepthConfig {
            kappa: 0.0,
            hysteresis: 0.0,
            explore_interval: 2,
            min_depth: 0,
            probe_backoff_skips: 3,
            ..AdaptiveDepthConfig::default()
        };
        let mut c = DepthController::adaptive(cfg.clone());
        c.record(0, 0, 10.0);
        c.record(1, 1, 10.0);
        c.record(2, 2, 20.0); // T2/T1 = 2.0 > 1.35: depth 2 is suppressed
        let picks: Vec<usize> = (0..12).map(|_| c.choose(2)).collect();
        assert!(
            picks.contains(&2),
            "a suppressed depth must be re-probed after the backoff, got {picks:?}"
        );

        // The forced probe's fresh sample is cheap: depth 2 stays selectable.
        c.record(2, 2, 10.0);
        let picks: Vec<usize> = (0..12).map(|_| c.choose(2)).collect();
        assert!(
            picks.contains(&2),
            "a cheap fresh sample must clear the suppression, got {picks:?}"
        );

        // Control: with the backoff disabled the same shape never probes depth 2.
        let mut never = DepthController::adaptive(AdaptiveDepthConfig {
            probe_backoff_skips: 0,
            ..cfg
        });
        never.record(0, 0, 10.0);
        never.record(1, 1, 10.0);
        never.record(2, 2, 20.0);
        let picks: Vec<usize> = (0..12).map(|_| never.choose(2)).collect();
        assert!(
            !picks.contains(&2),
            "with backoff disabled the cap must keep suppressing depth 2, got {picks:?}"
        );
    }

    /// L1: the depth-1 recommendation and the marginal-cost cap are justified
    /// by the COMMITTED 3-repeat sweep, never by constants in this file.
    ///
    /// `docs/benchmarks/ab-mtp-depth-sweep-2026-12-20.json` records M=1..5
    /// (depth 0..4; depth 5 is clamped to 4) at ctx 512, 96-token decode, 3
    /// repeats per arm. Re-generate each arm with:
    ///   flock /tmp/grim-gpu.lock env GRIM_CONTEXT=512 GRIM_MTP=on \
    ///     GRIM_MTP_DEPTH=<d> grim-cli bench --mode decode -m <27B MTP model> \
    ///     --tokens 96 --prompt "The quick brown fox jumps over the lazy dog. Count to ten:"
    ///
    /// Mutation checks: depth 1 not the cheapest/fastest arm, a deeper row
    /// cheaper than the previous one, M3/M2 crossing the cap at short context,
    /// or a bandit that no longer selects depth 1 all go RED.
    #[test]
    fn committed_depth_sweep_selects_depth_one() {
        let raw = include_str!("../../../docs/benchmarks/ab-mtp-depth-sweep-2026-12-20.json");
        let doc: serde_json::Value =
            serde_json::from_str(raw).expect("depth sweep artifact parses");
        assert_eq!(doc["schema"], "mtp-depth-sweep/v1");
        let arms = doc["arms"].as_array().expect("arms array");
        let arm = |d: usize| {
            arms.iter()
                .find(|a| a["depth"].as_u64() == Some(d as u64))
                .unwrap_or_else(|| panic!("artifact is missing depth {d}"))
        };
        let cost = |d: usize| arm(d)["median_step_p50_ms"].as_f64().expect("median cost");
        let rate = |d: usize, p: usize| arm(d)["accept_rate_at"][p].as_f64().expect("accept rate");

        // 3 repeats per arm: this is not a single-sample session.
        for d in 1..=4 {
            assert_eq!(
                arm(d)["runs"].as_array().expect("runs").len(),
                3,
                "depth {d} needs 3 repeats"
            );
        }

        // Depth 1 is the cheapest and the fastest arm; every extra row costs more.
        for d in 2..=4 {
            assert!(
                cost(1) < cost(d),
                "depth 1 ({}) must undercut depth {d} ({})",
                cost(1),
                cost(d)
            );
            assert!(
                cost(d) > cost(d - 1),
                "one more row must cost more (depth {d})"
            );
        }
        let tok = |d: usize| arm(d)["median_tok_s"].as_f64().expect("median tok/s");
        for d in 2..=4 {
            assert!(
                tok(1) > tok(d),
                "depth 1 must be fastest: {} vs {d}: {}",
                tok(1),
                tok(d)
            );
        }

        // At ctx 512 the M3/M2 ratio stays under the cap, so exploration may
        // still refresh depth 2; the cap's bite is the long-context attention
        // cost measured by `mtp_verify_row_cost` (>= 8k fails in every run).
        assert!(
            cost(3) / cost(2) < 1.35,
            "M3/M2 at ctx 512 = {:.3}",
            cost(3) / cost(2)
        );

        // Replay the measured costs and per-position acceptance through the
        // bandit: it must select depth 1.
        let cfg = AdaptiveDepthConfig {
            kappa: 0.0,
            hysteresis: AdaptiveDepthConfig::default().hysteresis,
            explore_interval: 0,
            min_depth: 0,
            window: 4096,
            ..AdaptiveDepthConfig::default()
        };
        let mut c = DepthController::adaptive(cfg);
        c.record(0, 0, cost(0));
        for d in 1..=4usize {
            for s in 0..100usize {
                let accepted = (0..d)
                    .filter(|&p| s < (rate(d, p) * 100.0) as usize)
                    .count();
                c.record(d, accepted, cost(d));
            }
        }
        assert_eq!(c.choose(4), 1, "the committed sweep must select depth 1");

        // L6: one longer-context point (ctx 2048, ~2k-token prompt, 2
        // repeats): depth 1 is still the fastest arm. Beyond 2k remains
        // INFERRED - ctx 4096 OOMs on the MTP arms (campaign record).
        let long = doc["long_context_check"]["arms"]
            .as_array()
            .expect("2k arms");
        let larm = |d: usize| {
            long.iter()
                .find(|a| a["depth"].as_u64() == Some(d as u64))
                .unwrap_or_else(|| panic!("artifact is missing the 2k depth {d} arm"))
        };
        let ltok = |d: usize| larm(d)["median_tok_s"].as_f64().expect("2k median tok/s");
        for d in 2..=4 {
            assert_eq!(larm(d)["runs"].as_array().expect("2k runs").len(), 2);
            assert!(
                ltok(1) > ltok(d),
                "at 2k context depth 1 ({}) must still beat depth {d} ({})",
                ltok(1),
                ltok(d)
            );
        }

        // With this sweep the 2% hysteresis is not what decides depth 1:
        // depth 1's raw utility (E[tokens]/T[step]) is ~4% above depth 2's
        // (0.02689 vs 0.02586). The earlier single-sample comment had the
        // direction backwards: there depth 2 was ~1.4% ahead on raw utility
        // (2.5038 tok / 78.89 ms vs 1.8637 / 59.55) and only the hysteresis
        // kept depth 1.
    }
}
