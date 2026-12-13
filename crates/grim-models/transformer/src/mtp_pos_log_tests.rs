//! Gate for the nextn position log truncation - the cache-side half of "a
//! rejected draft must leave the draft state at the committed prefix".
//!
//! `truncate_pos_log` is what `predict_nextn_draft` runs before every draft:
//! it keeps the leading positions below the bonus position and returns the
//! nextn cache cursor. After a reject the bonus position rewinds, so the
//! rejected rows' entries must disappear; the full behavioral proxy (next
//! draft == a fresh session's draft at the prefix) additionally needs a model
//! with nextn weights and is not covered here.

use crate::qwen35::truncate_pos_log;

#[test]
fn keeps_only_positions_below_the_bonus() {
    let mut log = vec![0u32, 1, 2, 3, 4];
    assert_eq!(truncate_pos_log(&mut log, 3), 3);
    assert_eq!(log, vec![0, 1, 2]);
}

#[test]
fn reject_rewinds_and_is_idempotent() {
    let mut log = vec![0u32, 1, 2, 3, 4];
    assert_eq!(truncate_pos_log(&mut log, 3), 3);
    // A new draft logs further positions, then another reject at the same
    // prefix must drop them again and give the same cursor.
    log.push(5);
    log.push(6);
    assert_eq!(truncate_pos_log(&mut log, 3), 3);
    assert_eq!(log, vec![0, 1, 2]);
    // Idempotent at an unchanged prefix.
    assert_eq!(truncate_pos_log(&mut log, 3), 3);
}

#[test]
fn zero_bonus_clears_the_log() {
    let mut log = vec![0u32, 1, 2];
    assert_eq!(truncate_pos_log(&mut log, 0), 0);
    assert!(log.is_empty());
}

#[test]
fn keeps_the_leading_run_even_with_gaps() {
    // The contract is "leading entries below bonus", not contiguity: a gap is
    // kept (the cursor is the count, so callers must have pushed in order).
    let mut log = vec![0u32, 1, 3];
    assert_eq!(truncate_pos_log(&mut log, 5), 3);
    assert_eq!(log, vec![0, 1, 3]);
    // An entry at or past the bonus stops the run.
    let mut log = vec![0u32, 5, 2];
    assert_eq!(truncate_pos_log(&mut log, 3), 1);
    assert_eq!(log, vec![0]);
}

#[test]
fn returned_cursor_equals_the_new_length() {
    for bonus in 0u32..6 {
        let mut log = vec![0u32, 1, 2, 3, 4];
        let len = truncate_pos_log(&mut log, bonus);
        assert_eq!(len, log.len(), "cursor must be the cache length, bonus={bonus}");
    }
}
