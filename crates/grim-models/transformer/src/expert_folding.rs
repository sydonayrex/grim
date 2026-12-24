//! ExFold expert folding (arXiv:2608.24938).
//!
//! Unified training-free expert folding for MoE prefill-decode acceleration.
//! ExFold casts both prefill and decode as one budgeted output-approximation
//! problem: execute only a phase-specific constrained expert set while
//! projecting the contribution of budget-excluded experts onto retained
//! experts using calibrated scalar projectors.
//!
//! Prefill: token-level Top-K folding (execute only constrained expert set)
//! Decode: batch-level expert-pool folding
//! Both: excluded contributions recovered by one shared folding mechanism.

use grim_core::error::Result;

/// Whether load-time ExFold projector calibration is requested.
///
/// Calibration runs every expert on a sample input, so it is opt-in:
/// set `GRIM_EXFOLD_CALIBRATE=1` (or true/on).
pub fn exfold_calibrate_enabled() -> bool {
    match std::env::var("GRIM_EXFOLD_CALIBRATE") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"),
        Err(_) => false,
    }
}

/// A scalar projector that folds an excluded expert's contribution into a
/// retained expert.  Calibrated on unlabeled data as the cosine similarity
/// between the two experts' output vectors (directionally aligned but
/// differing in magnitude).
#[derive(Debug, Clone, Copy)]
pub struct ScalarProjector {
    /// Scaling factor: retained_expert_output += projector * excluded_expert_output
    pub scale: f32,
}

impl ScalarProjector {
    pub fn new(scale: f32) -> Self {
        Self { scale }
    }

    /// Identity projector (no folding).
    pub fn identity() -> Self {
        Self { scale: 0.0 }
    }
}

/// A matrix of scalar projectors: projectors[i][j] folds expert j's
/// contribution into expert i.
#[derive(Debug, Clone)]
pub struct ProjectorMatrix {
    /// projectors[retained_idx][excluded_idx]
    pub projectors: Vec<Vec<ScalarProjector>>,
    pub num_retained: usize,
    pub num_excluded: usize,
}

impl ProjectorMatrix {
    /// Create an empty (identity) projector matrix.
    pub fn new(num_retained: usize, num_excluded: usize) -> Self {
        Self {
            projectors: vec![vec![ScalarProjector::identity(); num_excluded]; num_retained],
            num_retained,
            num_excluded,
        }
    }

    /// Calibrate projectors from paired expert outputs.
    /// `retained_outputs[i]` is the output vector of retained expert i.
    /// `excluded_outputs[j]` is the output vector of excluded expert j.
    /// The projector scale is computed as the cosine similarity between
    /// the retained and excluded expert outputs.
    pub fn calibrate(retained_outputs: &[Vec<f32>], excluded_outputs: &[Vec<f32>]) -> Self {
        let num_retained = retained_outputs.len();
        let num_excluded = excluded_outputs.len();
        let mut projectors = vec![vec![ScalarProjector::identity(); num_excluded]; num_retained];

        for i in 0..num_retained {
            for j in 0..num_excluded {
                let r = &retained_outputs[i];
                let e = &excluded_outputs[j];
                if r.is_empty() || e.is_empty() {
                    continue;
                }
                let len = r.len().min(e.len());
                // Cosine similarity
                let mut dot = 0.0f32;
                let mut norm_r = 0.0f32;
                let mut norm_e = 0.0f32;
                for k in 0..len {
                    dot += r[k] * e[k];
                    norm_r += r[k] * r[k];
                    norm_e += e[k] * e[k];
                }
                let denom = (norm_r.sqrt() * norm_e.sqrt()).max(1e-9);
                let cos_sim = (dot / denom).clamp(-1.0, 1.0);
                projectors[i][j] = ScalarProjector::new(cos_sim);
            }
        }
        Self {
            projectors,
            num_retained,
            num_excluded,
        }
    }

    /// Calibrate from paired expert outputs (alias of [`Self::calibrate`]).
    ///
    /// Kept as the documented Track-B B5 entry point so callers and tests use
    /// the full-implementation name.
    pub fn calibrate_from_expert_outputs(
        retained_outputs: &[Vec<f32>],
        excluded_outputs: &[Vec<f32>],
    ) -> Self {
        Self::calibrate(retained_outputs, excluded_outputs)
    }

    /// Calibrate projectors from several paired expert-output samples.
    ///
    /// `retained_samples[s][i]` and `excluded_samples[s][j]` are the output
    /// vectors of retained expert `i` and excluded expert `j` on sample `s`.
    /// Each pair's scale is the mean cosine similarity over samples (the
    /// scalar projector approximation of the directionally aligned outputs).
    pub fn calibrate_from_samples(
        retained_samples: &[Vec<Vec<f32>>],
        excluded_samples: &[Vec<Vec<f32>>],
    ) -> Self {
        if retained_samples.is_empty() || excluded_samples.is_empty() {
            return Self::new(0, 0);
        }
        let num_retained = retained_samples[0].len();
        let num_excluded = excluded_samples[0].len();
        let mut projectors = vec![vec![ScalarProjector::identity(); num_excluded]; num_retained];
        for i in 0..num_retained {
            for j in 0..num_excluded {
                let mut sum = 0.0f32;
                let mut n = 0usize;
                for s in 0..retained_samples.len().min(excluded_samples.len()) {
                    let r = &retained_samples[s][i];
                    let e = &excluded_samples[s][j];
                    if r.is_empty() || e.is_empty() {
                        continue;
                    }
                    let len = r.len().min(e.len());
                    let mut dot = 0.0f32;
                    let mut nr = 0.0f32;
                    let mut ne = 0.0f32;
                    for k in 0..len {
                        dot += r[k] * e[k];
                        nr += r[k] * r[k];
                        ne += e[k] * e[k];
                    }
                    let denom = (nr.sqrt() * ne.sqrt()).max(1e-9);
                    sum += (dot / denom).clamp(-1.0, 1.0);
                    n += 1;
                }
                if n > 0 {
                    projectors[i][j] = ScalarProjector::new(sum / n as f32);
                }
            }
        }
        Self {
            projectors,
            num_retained,
            num_excluded,
        }
    }

    /// Combined fold scale for retained expert `retained_idx`:
    /// `1 + sum_j projectors[retained_idx][j]`.
    pub fn scale_for_retained(&self, retained_idx: usize) -> f32 {
        if retained_idx >= self.num_retained {
            return 1.0;
        }
        let mut scale = 1.0f32;
        for j in 0..self.num_excluded.min(self.projectors[retained_idx].len()) {
            scale += self.projectors[retained_idx][j].scale;
        }
        scale
    }

    /// Fold excluded expert outputs into retained expert outputs.
    /// `retained` and `excluded` are output vectors (one per expert).
    /// Returns the folded retained outputs.
    pub fn fold(&self, retained: &[Vec<f32>], excluded: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut result: Vec<Vec<f32>> = retained.to_vec();
        for i in 0..self.num_retained.min(retained.len()) {
            for j in 0..self.num_excluded.min(excluded.len()) {
                let scale = self.projectors[i][j].scale;
                if scale.abs() > 1e-6 {
                    let len = result[i].len().min(excluded[j].len());
                    for k in 0..len {
                        result[i][k] += scale * excluded[j][k];
                    }
                }
            }
        }
        result
    }
}

/// Token-level expert folding for prefill acceleration.
/// Given a token's routed expert outputs, retain only top-k and fold the rest.
pub fn token_level_fold(
    expert_outputs: &[Vec<f32>],
    retained_indices: &[usize],
    excluded_indices: &[usize],
    projectors: &ProjectorMatrix,
) -> Result<Vec<Vec<f32>>> {
    let retained: Vec<Vec<f32>> = retained_indices
        .iter()
        .map(|&i| expert_outputs[i].clone())
        .collect();
    let excluded: Vec<Vec<f32>> = excluded_indices
        .iter()
        .map(|&i| expert_outputs[i].clone())
        .collect();
    Ok(projectors.fold(&retained, &excluded))
}

/// Batch-level expert folding for decode acceleration.
/// Given a batch of routed expert outputs, fold excluded experts into retained.
pub fn batch_level_fold(
    batch_expert_outputs: &[Vec<Vec<f32>>], // [batch][expert][hidden]
    retained_indices: &[usize],
    excluded_indices: &[usize],
    projectors: &ProjectorMatrix,
) -> Result<Vec<Vec<Vec<f32>>>> {
    let mut result = Vec::with_capacity(batch_expert_outputs.len());
    for batch in batch_expert_outputs {
        let retained: Vec<Vec<f32>> = retained_indices
            .iter()
            .map(|&i| batch[i].clone())
            .collect();
        let excluded: Vec<Vec<f32>> = excluded_indices
            .iter()
            .map(|&i| batch[i].clone())
            .collect();
        result.push(projectors.fold(&retained, &excluded));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projector_identity_has_zero_scale() {
        let p = ScalarProjector::identity();
        assert_eq!(p.scale, 0.0);
    }

    #[test]
    fn projector_matrix_new_is_identity() {
        let m = ProjectorMatrix::new(2, 3);
        assert_eq!(m.num_retained, 2);
        assert_eq!(m.num_excluded, 3);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(m.projectors[i][j].scale, 0.0);
            }
        }
    }

    #[test]
    fn calibrate_computes_cosine_similarity() {
        // Aligned vectors → high cosine similarity
        let retained = vec![vec![1.0, 2.0, 3.0]];
        let excluded = vec![vec![2.0, 4.0, 6.0]]; // parallel to retained
        let m = ProjectorMatrix::calibrate(&retained, &excluded);
        assert!(m.projectors[0][0].scale > 0.99, "parallel vectors should have ~1.0 cosine: {}", m.projectors[0][0].scale);
    }

    #[test]
    fn calibrate_orthogonal_gives_zero() {
        let retained = vec![vec![1.0, 0.0]];
        let excluded = vec![vec![0.0, 1.0]]; // orthogonal
        let m = ProjectorMatrix::calibrate(&retained, &excluded);
        assert!(m.projectors[0][0].scale.abs() < 1e-6, "orthogonal should have ~0 cosine: {}", m.projectors[0][0].scale);
    }

    #[test]
    fn fold_applies_projector() {
        let retained = vec![vec![1.0, 2.0]];
        let excluded = vec![vec![0.5, 0.5]];
        let mut m = ProjectorMatrix::new(1, 1);
        m.projectors[0][0] = ScalarProjector::new(2.0);
        let result = m.fold(&retained, &excluded);
        assert_eq!(result[0][0], 1.0 + 2.0 * 0.5);
        assert_eq!(result[0][1], 2.0 + 2.0 * 0.5);
    }

    #[test]
    fn token_level_fold_works() {
        let outputs = vec![
            vec![1.0, 2.0], // expert 0 (retained)
            vec![3.0, 4.0], // expert 1 (excluded)
        ];
        let mut m = ProjectorMatrix::new(1, 1);
        m.projectors[0][0] = ScalarProjector::new(0.5);
        let result = token_level_fold(&outputs, &[0], &[1], &m).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0][0], 1.0 + 0.5 * 3.0);
    }

    #[test]
    fn batch_level_fold_works() {
        let batch = vec![
            vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        ];
        let mut m = ProjectorMatrix::new(1, 1);
        m.projectors[0][0] = ScalarProjector::new(0.5);
        let result = batch_level_fold(&batch, &[0], &[1], &m).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0][0][0], 1.0 + 0.5 * 3.0);
    }

    #[test]
    fn exfold_calibrate_from_expert_outputs_matches_calibrate() {
        let retained = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let excluded = vec![vec![1.0, 1.0]];
        let a = ProjectorMatrix::calibrate_from_expert_outputs(&retained, &excluded);
        let b = ProjectorMatrix::calibrate(&retained, &excluded);
        for i in 0..2 {
            for j in 0..1 {
                assert!((a.projectors[i][j].scale - b.projectors[i][j].scale).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn exfold_calibrate_from_samples_averages_cosine() {
        // Sample 0: parallel (+1 cosine); sample 1: orthogonal (0 cosine) -> 0.5.
        let r = vec![
            vec![vec![1.0, 0.0]],
            vec![vec![1.0, 0.0]],
        ];
        let e = vec![
            vec![vec![2.0, 0.0]],
            vec![vec![0.0, 1.0]],
        ];
        let m = ProjectorMatrix::calibrate_from_samples(&r, &e);
        assert!((m.projectors[0][0].scale - 0.5).abs() < 1e-6, "got {}", m.projectors[0][0].scale);
    }

    #[test]
    fn exfold_scale_for_retained_sums_projectors() {
        let mut m = ProjectorMatrix::new(1, 2);
        m.projectors[0][0] = ScalarProjector::new(0.25);
        m.projectors[0][1] = ScalarProjector::new(-0.1);
        assert!((m.scale_for_retained(0) - 1.15).abs() < 1e-6);
        // Out-of-range retained index is a no-op factor of 1.
        assert_eq!(m.scale_for_retained(5), 1.0);
    }

    #[test]
    fn exfold_calibrate_disabled_by_default() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { std::env::remove_var("GRIM_EXFOLD_CALIBRATE"); }
        assert!(!exfold_calibrate_enabled());
        unsafe { std::env::set_var("GRIM_EXFOLD_CALIBRATE", "1"); }
        assert!(exfold_calibrate_enabled());
        unsafe { std::env::remove_var("GRIM_EXFOLD_CALIBRATE"); }
    }
}