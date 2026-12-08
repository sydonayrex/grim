//! Runtime safety & halting guards for looped inference:
//! - `ThinkingSpanTracker`: tracks active `<think>...</think>` spans so `LoopCD-Hidden`
//!   automatically zeros `omega` outside thinking tokens.
//! - `detect_outlier_mask_f32`: protects massive-outlier channels (`|h_i| > thresh * rms(h)`).
//! - `riccati_damp_step`: contractive orbit damper (`rho < 0.618034`) for deep passes (`p >= 3`).
//! - `EchoLockHaltState`: innovation-driven adaptive early halting (`T_min >= 2`).

/// Contractive golden-ratio bound for Riccati orbit damping (`(sqrt(5) - 1) / 2`).
pub const RICCATI_RHO_MAX: f32 = 0.618_034;

/// Stateful per-session tracker for `<think>...</think>` token spans across prefill and decode.
#[derive(Debug, Clone)]
pub struct ThinkingSpanTracker {
    pub think_start_id: u32,
    pub think_end_id: u32,
    pub in_thinking: bool,
}

impl ThinkingSpanTracker {
    pub fn new(think_start_id: u32, think_end_id: u32) -> Self {
        Self {
            think_start_id,
            think_end_id,
            in_thinking: false,
        }
    }

    pub fn reset(&mut self) {
        self.in_thinking = false;
    }

    /// Advance state across `token_ids` (resetting whenever `positions[i] == 0`) and return
    /// a per-token boolean mask indicating whether each token lies inside an active `<think>` span.
    pub fn step(&mut self, token_ids: &[u32], positions: &[u32]) -> Vec<bool> {
        let mut mask = Vec::with_capacity(token_ids.len());
        for (i, &tok) in token_ids.iter().enumerate() {
            if positions.get(i).copied() == Some(0) {
                self.in_thinking = false;
            }
            if tok == self.think_start_id {
                self.in_thinking = true;
                mask.push(true);
            } else if tok == self.think_end_id {
                // Include the closing `</think>` token itself, then disable for subsequent answer tokens.
                mask.push(true);
                self.in_thinking = false;
            } else {
                mask.push(self.in_thinking);
            }
        }
        mask
    }
}

/// Return a boolean mask (`true` = normal channel, `false` = massive outlier) over `[rows, dim]`.
pub fn detect_outlier_mask_f32(
    h: &[f32],
    rows: usize,
    dim: usize,
    outlier_rms_thresh: f32,
    eps: f32,
) -> Vec<bool> {
    let mut keep = vec![true; rows * dim];
    if outlier_rms_thresh <= 0.0 || dim == 0 {
        return keep;
    }
    for r in 0..rows {
        let row = &h[r * dim..(r + 1) * dim];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let lim = outlier_rms_thresh * (mean_sq + eps).sqrt();
        for c in 0..dim {
            if row[c].abs() > lim {
                keep[r * dim + c] = false;
            }
        }
    }
    keep
}

/// Contractive Riccati orbit damper for deep interior passes (`pass_idx >= 3`).
/// Leaves `pass_idx < 3` or `rho <= 0.0` untouched.
pub fn riccati_damp_step(
    h_cur: &[f32],
    h_prev: &[f32],
    pass_idx: usize,
    rho: f32,
) -> Vec<f32> {
    if pass_idx < 3 || rho <= 0.0 {
        return h_cur.to_vec();
    }
    let alpha = rho.min(RICCATI_RHO_MAX);
    h_cur
        .iter()
        .zip(h_prev.iter())
        .map(|(&c, &p)| p + alpha * (c - p))
        .collect()
}

/// Closed-loop innovation-driven adaptive halting (`T_min >= 2`).
#[derive(Debug, Clone)]
pub struct EchoLockHaltState {
    pub t_min: usize,
    pub step_ratio_thresh: f32,
    pub streak_needed: usize,
    streak: usize,
}

impl EchoLockHaltState {
    pub fn new(t_min: usize, step_ratio_thresh: f32, streak_needed: usize) -> Self {
        Self {
            t_min: t_min.max(2),
            step_ratio_thresh,
            streak_needed: streak_needed.max(1),
            streak: 0,
        }
    }

    pub fn reset(&mut self) {
        self.streak = 0;
    }

    /// Observe pass `completed_passes` (1-based) and return `true` if the loop should halt early.
    pub fn should_halt(&mut self, completed_passes: usize, h_cur: &[f32], h_prev: &[f32]) -> bool {
        if completed_passes < self.t_min {
            return false;
        }
        let mut diff_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for (&c, &p) in h_cur.iter().zip(h_prev.iter()) {
            let d = (c - p) as f64;
            diff_sq += d * d;
            norm_sq += (c as f64) * (c as f64);
        }
        let sr = (diff_sq.sqrt() / (norm_sq.sqrt() + 1e-12)) as f32;
        if sr <= self.step_ratio_thresh {
            self.streak += 1;
        } else {
            self.streak = 0;
        }
        self.streak >= self.streak_needed
    }
}
