//! Pure-Rust reference implementation of the DFlash2 candidate selector.
//!
//! At each drafted position, keeps the top-`k` candidate tokens and their unary
//! logits, then runs a greedy walk along positions using a low-rank bilinear
//! edge score between consecutive tokens' `prev`/`next` codebooks and the
//! projected hidden state `hp`.
//!
//! Serves as the deterministic CPU oracle for verifying future ROCm/HIP kernels.

/// Run the DFlash2 greedy bilinear selector walk over `steps` positions.
///
/// - `cand`: `[steps, topk]` candidate global token IDs.
/// - `unary`: `[steps, topk]` candidate unary logits.
/// - `hp`: `[steps, rank]` projected hidden states for each drafted position.
/// - `prev_cb`: `[vocab, rank]` predecessor token codebook.
/// - `next_cb`: `[vocab, rank]` successor token codebook.
/// - `anchor`: already-committed anchor token preceding position 0.
///
/// Returns `[steps]` selected token IDs.
pub fn dflash2_select_ref(
    cand: &[u32],
    unary: &[f32],
    hp: &[f32],
    prev_cb: &[f32],
    next_cb: &[f32],
    anchor: u32,
    steps: usize,
    topk: usize,
    rank: usize,
) -> Vec<u32> {
    assert_eq!(cand.len(), steps * topk);
    assert_eq!(unary.len(), steps * topk);
    assert_eq!(hp.len(), steps * rank);

    let mut selected = Vec::with_capacity(steps);
    let mut prev_tok = anchor;

    for s in 0..steps {
        let hp_row = &hp[s * rank..(s + 1) * rank];
        let prev_row = &prev_cb[prev_tok as usize * rank..(prev_tok as usize + 1) * rank];

        let mut best_tok = cand[s * topk];
        let mut best_score = f32::NEG_INFINITY;

        for k in 0..topk {
            let tok = cand[s * topk + k];
            let next_row = &next_cb[tok as usize * rank..(tok as usize + 1) * rank];
            let mut edge = 0.0f32;
            for r in 0..rank {
                edge += prev_row[r] * next_row[r] * hp_row[r];
            }
            let score = unary[s * topk + k] + edge;
            if score > best_score {
                best_score = score;
                best_tok = tok;
            }
        }

        selected.push(best_tok);
        prev_tok = best_tok;
    }

    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_picks_highest_unary_when_codebooks_are_zero() {
        let cand = vec![1, 2, 3, 4, 5, 6];
        let unary = vec![0.1, 2.5, 0.3, 1.0, 0.2, 3.0];
        let hp = vec![1.0; 2 * 2];
        let prev_cb = vec![0.0; 10 * 2];
        let next_cb = vec![0.0; 10 * 2];
        let out = dflash2_select_ref(&cand, &unary, &hp, &prev_cb, &next_cb, 0, 2, 3, 2);
        assert_eq!(out, vec![2, 6]);
    }

    #[test]
    fn selector_edge_score_flips_choice_based_on_predecessor() {
        // Two steps, topk=2, rank=1
        let cand = vec![1, 2, 1, 2];
        // Slight unary preference for token 1 at both steps
        let unary = vec![1.0, 0.9, 1.0, 0.9];
        let hp = vec![1.0, 1.0];
        // prev_cb[anchor=0] = 10.0, next_cb[2] = 1.0 -> edge +10.0 flips step 0 to token 2
        // prev_cb[2] = -10.0, next_cb[2] = 1.0 -> edge -10.0 keeps step 1 at token 1
        let prev_cb = vec![10.0, 0.0, -10.0];
        let next_cb = vec![0.0, 0.0, 1.0];
        let out = dflash2_select_ref(&cand, &unary, &hp, &prev_cb, &next_cb, 0, 2, 2, 1);
        assert_eq!(out, vec![2, 1]);
    }
}
