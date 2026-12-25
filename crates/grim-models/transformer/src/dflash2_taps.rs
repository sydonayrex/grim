//! Reusable hidden-state tap packing for DFlash2-compatible target models.
//!
//! Converts per-layer tap buffers (each `[ctx_seq, hidden_size]`) into the
//! concatenated `[ctx_seq, n_taps * hidden_size]` layout expected by a DFlash2
//! drafter's `fc` projection, and defines the optional middle-layer scoring
//! hook used by HiDraft.

/// Configuration for target hidden-state tapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapConfig {
    /// Target layer or loop-application indices to tap (in `fc` column order).
    pub tap_layers: Vec<usize>,
    /// Optional middle full-attention layer index for HiDraft page scoring
    /// (e.g. `Some(29)` for Inkling-2-Mini's 48-application loop).
    pub scoring_layer: Option<usize>,
    /// Number of trailing query tokens to retain at `scoring_layer` (paper default: 8).
    pub scoring_q_tokens: usize,
}

impl TapConfig {
    pub fn new(tap_layers: Vec<usize>) -> Self {
        Self {
            tap_layers,
            scoring_layer: None,
            scoring_q_tokens: 0,
        }
    }

    pub fn with_hidraft_scoring(mut self, scoring_layer: usize, q_tokens: usize) -> Self {
        self.scoring_layer = Some(scoring_layer);
        self.scoring_q_tokens = q_tokens;
        self
    }

    /// True when no taps or scoring layer are configured (zero-cost fast path).
    pub fn is_empty(&self) -> bool {
        self.tap_layers.is_empty() && self.scoring_layer.is_none()
    }
}

/// Pack `per_layer` tap buffers (`n_taps` slices, each `ctx_seq * hidden_size`)
/// into a single row-major `[ctx_seq, n_taps * hidden_size]` buffer.
pub fn pack_taps_row_major(
    per_layer: &[Vec<f32>],
    ctx_seq: usize,
    hidden_size: usize,
) -> Vec<f32> {
    let n_taps = per_layer.len();
    let row_width = n_taps * hidden_size;
    let mut out = vec![0.0f32; ctx_seq * row_width];
    for (tap_idx, layer_buf) in per_layer.iter().enumerate() {
        assert_eq!(
            layer_buf.len(),
            ctx_seq * hidden_size,
            "tap layer {tap_idx} length mismatch"
        );
        for row in 0..ctx_seq {
            let src_off = row * hidden_size;
            let dst_off = row * row_width + tap_idx * hidden_size;
            out[dst_off..dst_off + hidden_size]
                .copy_from_slice(&layer_buf[src_off..src_off + hidden_size]);
        }
    }
    out
}

/// Extract the trailing `q_tokens` query rows from a `[seq_len, q_dim]` buffer
/// for HiDraft page scoring. Returns `None` if `q_tokens == 0` or `seq_len == 0`.
pub fn tail_scoring_queries(
    queries: &[f32],
    seq_len: usize,
    q_dim: usize,
    q_tokens: usize,
) -> Option<(usize, Vec<f32>)> {
    if q_tokens == 0 || seq_len == 0 || q_dim == 0 {
        return None;
    }
    assert_eq!(queries.len(), seq_len * q_dim);
    let take = q_tokens.min(seq_len);
    let start_row = seq_len - take;
    Some((take, queries[start_row * q_dim..].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tap_config_is_zero_cost_noop() {
        let cfg = TapConfig::new(Vec::new());
        assert!(cfg.is_empty());
        let packed = pack_taps_row_major(&[], 4, 8);
        assert!(packed.is_empty());
        assert!(tail_scoring_queries(&[], 0, 8, 8).is_none());
    }

    #[test]
    fn pack_taps_matches_cpu_reference_layout() {
        // ctx_seq=2, hidden=3, n_taps=2
        let t0 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t1 = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let packed = pack_taps_row_major(&[t0, t1], 2, 3);
        assert_eq!(
            packed,
            vec![
                1.0, 2.0, 3.0, 10.0, 20.0, 30.0, // row 0: [tap0, tap1]
                4.0, 5.0, 6.0, 40.0, 50.0, 60.0, // row 1: [tap0, tap1]
            ]
        );
    }

    #[test]
    fn tail_scoring_queries_clamps_to_seq_len() {
        let q = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 3 rows x 2 dim
        let (n, tail) = tail_scoring_queries(&q, 3, 2, 2).unwrap();
        assert_eq!(n, 2);
        assert_eq!(tail, vec![3.0, 4.0, 5.0, 6.0]);

        let (n_all, tail_all) = tail_scoring_queries(&q, 3, 2, 8).unwrap();
        assert_eq!(n_all, 3);
        assert_eq!(tail_all, q);
    }
}
