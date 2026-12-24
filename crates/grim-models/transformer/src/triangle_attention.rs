//! Triangle attention for prefill acceleration (ACL 2026, "Accelerating Prefilling
//! via Decoding-time Contribution Sparsity").
//!
//! Triangle attention replaces dense attention with a triangular mask in a
//! subset of layers during prefill.  The mask keeps positions that contribute
//! to decoding (recent window + sinks) and drops positions that have nontrivial
//! prefill scores but negligible decode contribution.
//!
//! The mask is causal: position `i` attends to position `j` iff `j <= i` and
//! `j` is in the kept set `{0..sink_size} ∪ {i-window+1..i}`.

/// Generate a triangle attention mask for a sequence of length `seq_len`.
///
/// Returns a `seq_len × seq_len` boolean matrix (row-major) where
/// `mask[i * seq_len + j]` is true iff position `i` attends to position `j`.
///
/// - `window_size`: number of recent positions each query attends to (0 = all)
/// - `sink_size`: number of initial positions always attended to (attention sinks)
pub fn triangle_attention_mask(seq_len: usize, window_size: usize, sink_size: usize) -> Vec<bool> {
    let mut mask = vec![false; seq_len * seq_len];
    if seq_len == 0 {
        return mask;
    }
    let w = if window_size == 0 { seq_len } else { window_size };
    let s = sink_size.min(seq_len);
    for i in 0..seq_len {
        for j in 0..=i {
            // Sink positions: always attended
            if j < s {
                mask[i * seq_len + j] = true;
                continue;
            }
            // Window: recent positions
            if j >= i.saturating_sub(w - 1) {
                mask[i * seq_len + j] = true;
            }
        }
    }
    mask
}

/// Count the number of attended positions for a given query position.
pub fn attended_count(seq_len: usize, query_pos: usize, window_size: usize, sink_size: usize) -> usize {
    if seq_len == 0 || query_pos >= seq_len {
        return 0;
    }
    let w = if window_size == 0 { seq_len } else { window_size };
    let s = sink_size.min(seq_len);
    let mut count = 0;
    for j in 0..=query_pos {
        if j < s || j >= query_pos.saturating_sub(w - 1) {
            count += 1;
        }
    }
    count
}

/// Sparsity ratio: fraction of positions masked out (1.0 - density).
pub fn sparsity_ratio(seq_len: usize, window_size: usize, sink_size: usize) -> f64 {
    if seq_len == 0 {
        return 0.0;
    }
    let total = seq_len * seq_len;
    let attended: usize = (0..seq_len)
        .map(|i| attended_count(seq_len, i, window_size, sink_size))
        .sum();
    1.0 - (attended as f64 / total as f64)
}

/// Whether triangle attention is enabled via env var.
pub fn triangle_attention_enabled() -> bool {
    match std::env::var("GRIM_TRIANGLE_ATTENTION") {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "on"
        }
        Err(_) => false,
    }
}

/// Default sink count (always-attended leading positions).
pub const DEFAULT_TRIANGLE_SINK: usize = 4;
/// Default recent-window width.
pub const DEFAULT_TRIANGLE_WINDOW: usize = 256;

/// The triangle mask parameters, as `(window, sink)`.
///
/// Reads `GRIM_TRIANGLE_SINK` and `GRIM_TRIANGLE_WINDOW` (falling back to the
/// defaults above). Returns `None` when triangle attention is disabled.
pub fn triangle_attention_params() -> Option<(usize, usize)> {
    if !triangle_attention_enabled() {
        return None;
    }
    let parse = |name: &str, default: usize| -> usize {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(default)
    };
    let sink = parse("GRIM_TRIANGLE_SINK", DEFAULT_TRIANGLE_SINK);
    let window = parse("GRIM_TRIANGLE_WINDOW", DEFAULT_TRIANGLE_WINDOW);
    Some((window, sink))
}

/// Whether query position `i` keeps key position `j` under the triangle mask.
///
/// This is the exact predicate the HIP kernels apply:
/// `j <= i` and (`j < sink` or `j >= i - window + 1`). `window == 0` means
/// "no window" (keep every causal position).
pub fn triangle_keep(i: usize, j: usize, window: usize, sink: usize) -> bool {
    if j > i {
        return false;
    }
    if j < sink {
        return true;
    }
    if window == 0 {
        return true;
    }
    j >= i.saturating_sub(window - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialize env-mutating tests: the process environment is global and
    /// the test harness runs tests in parallel.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn triangle_mask_is_causal() {
        let mask = triangle_attention_mask(4, 2, 1);
        // Position 0 attends to 0
        assert!(mask[0 * 4 + 0]);
        // Position 1 attends to 0 (sink) and 1
        assert!(mask[1 * 4 + 0]);
        assert!(mask[1 * 4 + 1]);
        // Position 1 does not attend to position 2 (causal)
        assert!(!mask[1 * 4 + 2]);
        // Position 2 attends to 0 (sink), 1, 2 (window of 2: positions 1,2)
        assert!(mask[2 * 4 + 0]); // sink
        assert!(mask[2 * 4 + 1]); // window
        assert!(mask[2 * 4 + 2]); // window
    }

    #[test]
    fn triangle_mask_full_window_is_causal() {
        let mask = triangle_attention_mask(4, 0, 0);
        // With window=0 (all), should be full causal
        for i in 0..4 {
            for j in 0..=i {
                assert!(mask[i * 4 + j], "i={i} j={j}");
            }
            for j in (i + 1)..4 {
                assert!(!mask[i * 4 + j], "i={i} j={j}");
            }
        }
    }

    #[test]
    fn attended_count_correct() {
        // seq=4, window=2, sink=1
        // pos 0: sink(0) + window(0) = 1
        assert_eq!(attended_count(4, 0, 2, 1), 1);
        // pos 1: sink(0) + window(0,1) = 2 (0 is both sink and window)
        assert_eq!(attended_count(4, 1, 2, 1), 2);
        // pos 2: sink(0) + window(1,2) = 3
        assert_eq!(attended_count(4, 2, 2, 1), 3);
        // pos 3: sink(0) + window(2,3) = 3
        assert_eq!(attended_count(4, 3, 2, 1), 3);
    }

    #[test]
    fn sparsity_ratio_increases_with_smaller_window() {
        let full = sparsity_ratio(8, 0, 0);
        let windowed = sparsity_ratio(8, 2, 1);
        assert!(windowed > full, "windowed should be sparser: {windowed} vs {full}");
        assert!(windowed < 1.0, "should not be fully sparse");
    }

    #[test]
    fn empty_sequence() {
        let mask = triangle_attention_mask(0, 2, 1);
        assert!(mask.is_empty());
        assert_eq!(attended_count(0, 0, 2, 1), 0);
        assert_eq!(sparsity_ratio(0, 2, 1), 0.0);
    }

    #[test]
    fn triangle_attention_disabled_by_default() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { std::env::remove_var("GRIM_TRIANGLE_ATTENTION"); }
        assert!(!triangle_attention_enabled());
        assert!(triangle_attention_params().is_none());
    }

    #[test]
    fn triangle_keep_matches_mask_matrix() {
        let seq = 16;
        let (window, sink) = (4usize, 2usize);
        let mask = triangle_attention_mask(seq, window, sink);
        for i in 0..seq {
            for j in 0..seq {
                assert_eq!(
                    triangle_keep(i, j, window, sink),
                    mask[i * seq + j],
                    "i={i} j={j}"
                );
            }
        }
    }

    #[test]
    fn triangle_keep_drops_middle_positions() {
        // i=10, window=3, sink=2 -> keep j in {0,1} (sink) and {8,9,10} (window).
        for j in 0..=10 {
            let keep = triangle_keep(10, j, 3, 2);
            let expected = j < 2 || j >= 8;
            assert_eq!(keep, expected, "j={j}");
        }
        // No future tokens.
        assert!(!triangle_keep(5, 6, 3, 2));
        // window == 0 keeps full causal range.
        assert!(triangle_keep(5, 0, 0, 0));
        assert!(triangle_keep(5, 4, 0, 0));
    }
}