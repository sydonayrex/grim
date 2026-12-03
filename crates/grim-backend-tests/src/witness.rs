//! WS-4: Unified 3-class evidence witness (`hrx` Numerical / Compiler / Physical gate)
//! and deterministic paired bootstrap median CI (`openset` `analyze.py` pattern).

use crate::logprob_diag::DivergenceVerdict;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericalEvidence {
    pub verdict: DivergenceVerdict,
    pub tokens_compared: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompilerEvidence {
    pub backend: String,
    pub isa_or_arch: String,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalEvidence {
    pub median_ratio: f64,
    pub ci95_lo: f64,
    pub ci95_hi: f64,
    pub samples: usize,
}

/// Single-ID witness joining Numerical, Compiler, and Physical evidence classes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WitnessReport {
    pub witness_id: String,
    pub numerical: NumericalEvidence,
    pub compiler: CompilerEvidence,
    pub physical: PhysicalEvidence,
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Compute `(median, ci95_lo, ci95_hi)` via deterministic seeded percentile bootstrap.
pub fn paired_bootstrap_median_ci(ratios: &[f64], resamples: usize, seed: u64) -> (f64, f64, f64) {
    if ratios.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut base = ratios.to_vec();
    base.sort_by(|a, b| a.total_cmp(b));
    let med = median_sorted(&base);
    if resamples == 0 || ratios.len() == 1 {
        return (med, med, med);
    }

    let mut state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
    let mut next_usize = |bound: usize| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as usize) % bound
    };

    let n = ratios.len();
    let mut sample = Vec::with_capacity(n);
    let mut meds = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        sample.clear();
        for _ in 0..n {
            sample.push(ratios[next_usize(n)]);
        }
        sample.sort_by(|a, b| a.total_cmp(b));
        meds.push(median_sorted(&sample));
    }
    meds.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = ((resamples as f64) * 0.025).floor() as usize;
    let hi_idx = (((resamples as f64) * 0.975).ceil() as usize).min(resamples - 1);
    (med, meds[lo_idx].min(med), meds[hi_idx].max(med))
}
