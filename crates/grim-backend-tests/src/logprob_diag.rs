//! WS-4: Top-2 logprob near-tie parity diagnostic (`openset` `lp.py` pattern).
//!
//! Classifies greedy token divergences across backends/kernels into benign FP
//! near-ties (`margin < 0.05 nats`) vs hard numeric bugs (`margin >= 0.10 nats`).

use serde::{Deserialize, Serialize};

/// Top-2 log-softmax summary for one decode position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Top2Logprob {
    pub top1_id: usize,
    pub top1_logprob: f32,
    pub top2_id: usize,
    pub top2_logprob: f32,
}

impl Top2Logprob {
    /// Compute top-1 and top-2 token IDs and log-probabilities directly from raw logits.
    pub fn from_logits(logits: &[f32]) -> Self {
        if logits.is_empty() {
            return Self {
                top1_id: 0,
                top1_logprob: 0.0,
                top2_id: 0,
                top2_logprob: 0.0,
            };
        }
        let max_v = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let lse = max_v
            + logits
                .iter()
                .map(|&x| (x - max_v).exp())
                .sum::<f32>()
                .ln();

        let mut i1 = 0usize;
        let mut v1 = f32::NEG_INFINITY;
        let mut i2 = 0usize;
        let mut v2 = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > v1 {
                v2 = v1;
                i2 = i1;
                v1 = x;
                i1 = i;
            } else if x > v2 {
                v2 = x;
                i2 = i;
            }
        }
        let lp1 = v1 - lse;
        let lp2 = if logits.len() > 1 { v2 - lse } else { lp1 };
        Self {
            top1_id: i1,
            top1_logprob: lp1,
            top2_id: i2,
            top2_logprob: lp2,
        }
    }

    /// Non-negative gap `log p_1 - log p_2` in nats.
    pub fn margin_nats(&self) -> f32 {
        (self.top1_logprob - self.top2_logprob).max(0.0)
    }
}

/// Classification of the first greedy divergence between two arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DivergenceVerdict {
    Identical,
    BenignNearTie { pos: usize, margin_nats: f32 },
    Borderline { pos: usize, margin_nats: f32 },
    HardDivergence { pos: usize, margin_nats: f32 },
}

/// Compare two greedy decode streams and classify the first divergence by top-2 margin.
pub fn classify_divergence(arm_a: &[Top2Logprob], arm_b: &[Top2Logprob]) -> DivergenceVerdict {
    let n = arm_a.len().min(arm_b.len());
    for pos in 0..n {
        if arm_a[pos].top1_id != arm_b[pos].top1_id {
            let margin = arm_a[pos].margin_nats().min(arm_b[pos].margin_nats());
            return if margin < 0.05 {
                DivergenceVerdict::BenignNearTie {
                    pos,
                    margin_nats: margin,
                }
            } else if margin < 0.10 {
                DivergenceVerdict::Borderline {
                    pos,
                    margin_nats: margin,
                }
            } else {
                DivergenceVerdict::HardDivergence {
                    pos,
                    margin_nats: margin,
                }
            };
        }
    }
    DivergenceVerdict::Identical
}
