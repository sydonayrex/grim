//! Trigram suffix (prompt-lookup) drafter.
//!
//! Indexes a recent token ring by trigram and drafts by finding the longest
//! suffix match among retained candidates that also occurred earlier, emitting
//! the tokens that followed that occurrence. O(1) append; bounded memory (ring
//! + capped position lists). Default-off integration; usable standalone.

use crate::draft_backbone::DraftBlock;
use grim_backend_cpu::CpuStorage;
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

/// Trigram-indexed prompt-lookup drafter over a recent token stream.
pub struct SuffixDrafter {
    capacity: usize,
    ring: Vec<u32>,
    total: usize, // total tokens ever appended (ring head == total % capacity when full)
    prompt_len: usize, // prompt tokens seeded at request start
    // trigram -> newest ring positions (absolute indices in [total-len, total)); capped.
    index: HashMap<(u32, u32, u32), Vec<usize>>,
}

const MAX_POS_PER_TRIGRAM: usize = 4;
pub const MAX_MATCH_DEPTH: usize = 64;

impl SuffixDrafter {
    /// `capacity_tokens`: ring size (recent tokens retained). Default use: 8192.
    pub fn new(capacity_tokens: usize) -> Self {
        let cap = capacity_tokens.max(4);
        Self {
            capacity: cap,
            ring: Vec::with_capacity(cap.min(8192)),
            total: 0,
            prompt_len: 0,
            index: HashMap::new(),
        }
    }

    /// Clear ring and trigram index (per-request reset).
    pub fn reset(&mut self) {
        self.ring.clear();
        self.total = 0;
        self.prompt_len = 0;
        self.index.clear();
    }

    /// Seed the ring with prompt tokens at request start (preserved across
    /// subsequent `sync_from_history` calls).
    pub fn seed_prompt(&mut self, prompt: &[u32]) {
        self.reset();
        self.append(prompt);
        self.prompt_len = prompt.len();
    }

    /// Keep the ring synchronized with `generated_history` while preserving any
    /// prompt tokens seeded via `seed_prompt`.
    pub fn sync_from_history(&mut self, history: &[u32]) {
        let gen_len = self.total.saturating_sub(self.prompt_len);
        if history.len() < gen_len {
            let prompt_keep = self.prompt_len.min(self.ring.len());
            let saved_prompt: Vec<u32> = if prompt_keep > 0 && self.total == self.ring.len() {
                self.ring[..prompt_keep].to_vec()
            } else {
                Vec::new()
            };
            self.seed_prompt(&saved_prompt);
        }
        let gen_len = self.total.saturating_sub(self.prompt_len);
        if history.len() > gen_len {
            self.append(&history[gen_len..]);
        }
    }

    pub fn ring_len(&self) -> usize {
        self.ring.len()
    }

    fn base_abs(&self) -> usize {
        self.total.saturating_sub(self.ring_len())
    }

    fn get_abs(&self, abs: usize) -> Option<u32> {
        let base = self.base_abs();
        if abs < base || abs >= self.total {
            return None;
        }
        Some(self.ring[abs % self.capacity])
    }

    fn push_token(&mut self, tok: u32) {
        if self.ring.len() < self.capacity {
            self.ring.push(tok);
        } else {
            let slot = self.total % self.capacity;
            self.ring[slot] = tok;
        }
        let abs_pos = self.total; // position of this token
        self.total += 1;

        // index trigram ending at abs_pos (needs 3 tokens)
        if abs_pos >= 2 {
            if let (Some(a), Some(b), Some(c)) = (
                self.get_abs(abs_pos - 2),
                self.get_abs(abs_pos - 1),
                self.get_abs(abs_pos),
            ) {
                let key = (a, b, c);
                let v = self.index.entry(key).or_default();
                // cap per trigram, keep newest
                if v.len() >= MAX_POS_PER_TRIGRAM {
                    v.remove(0);
                }
                v.push(abs_pos);
            }
        }
    }

    /// Append tokens, updating the trigram index.
    pub fn append(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push_token(t);
        }
    }

    /// Draft up to `max_len` tokens by longest suffix match among retained
    /// candidates (min match `min_match`). Returns `(match_len, block)`.
    pub fn draft_with_match(&self, min_match: usize, max_len: usize) -> (usize, DraftBlock) {
        let (match_len, tokens) = self.draft_tokens_with_match(min_match, max_len);
        (match_len, make_block(tokens))
    }

    /// Draft up to `max_len` tokens by longest suffix match among retained
    /// candidates (min match `min_match`). Returns an empty `DraftBlock` when
    /// no match qualifies.
    pub fn draft(&self, min_match: usize, max_len: usize) -> DraftBlock {
        self.draft_with_match(min_match, max_len).1
    }

    fn draft_tokens_with_match(&self, min_match: usize, max_len: usize) -> (usize, Vec<u32>) {
        let len = self.ring_len();
        let min_m = min_match.max(3);
        if len < min_m {
            return (0, Vec::new());
        }
        let base = self.base_abs();
        let end = self.total; // exclusive, current tail end
        // Try longest match lengths first among retained trigram candidates.
        let max_match = len.saturating_sub(1).min(MAX_MATCH_DEPTH);
        for m in (min_m..=max_match).rev() {
            let suffix_start = end - m;
            // trigram key from first 3 of suffix
            let Some(a) = self.get_abs(suffix_start) else { continue };
            let Some(b) = self.get_abs(suffix_start + 1) else { continue };
            let Some(c) = self.get_abs(suffix_start + 2) else { continue };
            let Some(cands) = self.index.get(&(a, b, c)) else { continue };
            // check candidates newest-first, skip any that overlap the suffix or are stale
            for &cand_end_abs in cands.iter().rev() {
                // cand_end_abs is the abs pos of the 3rd trigram token (suffix_start+2 match)
                let cand_start = match cand_end_abs.checked_sub(2) {
                    Some(v) => v,
                    None => continue,
                };
                if cand_start < base {
                    continue; // evicted
                }
                // ensure candidate occurrence + continuation doesn't overlap current suffix
                if cand_start + m >= suffix_start {
                    continue;
                }
                // verify full match of length m
                if !self.matches(cand_start, suffix_start, m) {
                    continue;
                }
                // emit tokens following the matched occurrence
                let mut out = Vec::new();
                for j in 0..max_len {
                    let src = cand_start + m + j;
                    if src >= suffix_start {
                        break; // don't read into/overlap the suffix itself
                    }
                    if let Some(tok) = self.get_abs(src) {
                        out.push(tok);
                    } else {
                        break;
                    }
                }
                if !out.is_empty() {
                    return (m, out);
                }
            }
        }
        (0, Vec::new())
    }

    fn matches(&self, a_start: usize, b_start: usize, m: usize) -> bool {
        for i in 0..m {
            match (self.get_abs(a_start + i), self.get_abs(b_start + i)) {
                (Some(x), Some(y)) if x == y => {}
                _ => return false,
            }
        }
        true
    }
}

fn make_block(tokens: Vec<u32>) -> DraftBlock {
    let n = tokens.len().max(1);
    let base_logits = Tensor::new(
        Arc::new(CpuStorage::new(
            vec![0.0f32; n],
            Shape::new(vec![n, 1]),
            DType::F32,
        )) as Arc<dyn grim_tensor::BackendStorage>,
        Shape::new(vec![n, 1]),
        DType::F32,
        QuantProvenance::GrimNative,
        Device::Cpu,
    );
    let confidence = vec![1.0f32; tokens.len()];
    DraftBlock {
        point_mass: false,
        tokens,
        base_logits,
        confidence,
    }
}

// ── W1/W2: Wide suffix verify with AIMD controller and bucketed caps ────────

/// True when `GRIM_WIDE_SUFFIX_VERIFY=1` (or `true`/`on`). Default OFF.
pub fn wide_suffix_enabled() -> bool {
    matches!(
        std::env::var("GRIM_WIDE_SUFFIX_VERIFY").as_deref(),
        Ok("1") | Ok("true") | Ok("on") | Ok("TRUE") | Ok("ON")
    )
}

/// Bucketed verify widths supported by wide suffix verify, ordered ascending.
pub const WIDE_SUFFIX_BUCKETS: [usize; 3] = [16, 32, 64];

/// Minimum suffix match length required to trigger wide verify.
pub const WIDE_SUFFIX_MIN_MATCH: usize = 10;

/// Consecutive `< 50%` rounds before pausing wide suffix drafts.
pub const WIDE_SUFFIX_PAUSE_AFTER_MISSES: usize = 3;

/// Number of rounds to pause wide suffix drafts after hitting the miss threshold.
pub const WIDE_SUFFIX_PAUSE_ROUNDS: usize = 16;

/// Round `len` down to the largest bucket `<= min(len, tier_cap)`, or `0` if
/// `len` is below the minimum bucket.
pub fn bucket_wide_len(len: usize, tier_cap: usize) -> usize {
    let capped = len.min(tier_cap);
    for &b in WIDE_SUFFIX_BUCKETS.iter().rev() {
        if capped >= b {
            return b;
        }
    }
    0
}

/// Additive-increase, step-down (AIMD-style) controller for wide suffix verify
/// length. Starts and floors at `16` (never `0`). Non-repeating text is gated
/// out by `match_len >= WIDE_SUFFIX_MIN_MATCH`, and 3 consecutive `< 50%`
/// rounds pause wide drafts for 16 rounds.
#[derive(Debug, Clone)]
pub struct WideSuffixAimd {
    current_len: usize,
    tier_cap: usize,
    add_step: usize,
    consecutive_misses: usize,
    pause_remaining: usize,
    /// Optional telemetry: unique experts touched per verify width (MoE, W2).
    pub unique_experts_by_width: HashMap<usize, usize>,
}

impl WideSuffixAimd {
    pub fn new(tier_cap: usize) -> Self {
        let cap = tier_cap.min(MAX_MATCH_DEPTH);
        let floor = WIDE_SUFFIX_BUCKETS[0].min(cap);
        Self {
            current_len: floor,
            tier_cap: cap,
            add_step: 16,
            consecutive_misses: 0,
            pause_remaining: 0,
            unique_experts_by_width: HashMap::new(),
        }
    }

    pub fn current_len(&self) -> usize {
        self.current_len
    }

    pub fn tier_cap(&self) -> usize {
        self.tier_cap
    }

    pub fn is_paused(&self) -> bool {
        self.pause_remaining > 0
    }

    pub fn pause_remaining(&self) -> usize {
        self.pause_remaining
    }

    /// Decrement pause cooldown by one round if currently paused.
    pub fn tick_pause(&mut self) {
        self.pause_remaining = self.pause_remaining.saturating_sub(1);
    }

    /// Observe one verify round's `(accepted, proposed)`.
    /// - `>= 75%` accepted: step up (`+16`), clamped to `tier_cap`, reset miss streak.
    /// - `50..74%` accepted: hold, reset miss streak.
    /// - `< 50%` accepted: step down (`-16`), floored at `16`; after 3 consecutive
    ///   low-acceptance rounds, pause wide drafts for 16 rounds.
    pub fn observe(&mut self, accepted: usize, proposed: usize) {
        let floor = WIDE_SUFFIX_BUCKETS[0].min(self.tier_cap);
        if proposed > 0 && accepted * 4 >= proposed * 3 {
            let next = self.current_len.saturating_add(self.add_step);
            self.current_len = next.min(self.tier_cap).max(floor);
            self.consecutive_misses = 0;
        } else if proposed > 0 && accepted * 2 >= proposed {
            self.consecutive_misses = 0;
        } else {
            self.current_len = self.current_len.saturating_sub(self.add_step).max(floor);
            self.consecutive_misses += 1;
            if self.consecutive_misses >= WIDE_SUFFIX_PAUSE_AFTER_MISSES {
                self.pause_remaining = WIDE_SUFFIX_PAUSE_ROUNDS;
                self.consecutive_misses = 0;
            }
        }
    }

    /// Record unique MoE experts touched at verify width `width` (W2).
    pub fn record_unique_experts(&mut self, width: usize, unique_experts: usize) {
        self.unique_experts_by_width.insert(width, unique_experts);
    }

    /// Reset to initial floor (e.g. new request).
    pub fn reset(&mut self) {
        self.current_len = WIDE_SUFFIX_BUCKETS[0].min(self.tier_cap);
        self.consecutive_misses = 0;
        self.pause_remaining = 0;
        self.unique_experts_by_width.clear();
    }
}

impl SuffixDrafter {
    /// W1: Propose a bucketed wide suffix match capped by `tier_cap` and the
    /// AIMD controller's current length budget. Requires `match_len >=
    /// WIDE_SUFFIX_MIN_MATCH` (10) and continuation `>= 16`.
    pub fn draft_wide_bucketed(
        &self,
        min_match: usize,
        controller: &WideSuffixAimd,
        mtp_first_token: Option<u32>,
    ) -> DraftBlock {
        if controller.is_paused() {
            return make_block(Vec::new());
        }
        let budget = controller.current_len().min(controller.tier_cap());
        if budget < WIDE_SUFFIX_BUCKETS[0] {
            return make_block(Vec::new());
        }
        let effective_min = min_match.max(WIDE_SUFFIX_MIN_MATCH);
        let (match_len, raw_tokens) = self.draft_tokens_with_match(effective_min, budget);
        if match_len < WIDE_SUFFIX_MIN_MATCH || raw_tokens.is_empty() {
            return make_block(Vec::new());
        }
        let mut combined =
            Vec::with_capacity(raw_tokens.len() + usize::from(mtp_first_token.is_some()));
        if let Some(first) = mtp_first_token {
            combined.push(first);
        }
        combined.extend(raw_tokens);
        let bucket = bucket_wide_len(combined.len(), controller.tier_cap());
        if bucket == 0 {
            return make_block(Vec::new());
        }
        combined.truncate(bucket);
        make_block(combined)
    }
}

#[cfg(test)]
mod wide_tests {
    use super::*;

    #[test]
    fn bucket_wide_len_respects_buckets_and_tier_cap() {
        assert_eq!(bucket_wide_len(0, 64), 0);
        assert_eq!(bucket_wide_len(15, 64), 0);
        assert_eq!(bucket_wide_len(16, 64), 16);
        assert_eq!(bucket_wide_len(31, 64), 16);
        assert_eq!(bucket_wide_len(48, 32), 32); // capped by 16 GB tier cap (32)
        assert_eq!(bucket_wide_len(64, 64), 64);
    }

    #[test]
    fn aimd_grows_at_75_holds_at_50_floors_at_16_and_pauses_after_3_misses() {
        let mut c = WideSuffixAimd::new(64);
        assert_eq!(c.current_len(), 16);
        assert!(!c.is_paused());

        // >= 75% steps up
        c.observe(12, 16);
        assert_eq!(c.current_len(), 32);

        // 50..74% holds
        c.observe(16, 32);
        assert_eq!(c.current_len(), 32);

        // >= 75% steps up again
        c.observe(24, 32);
        assert_eq!(c.current_len(), 48);

        // < 50% steps down, floored at 16; 3 consecutive misses pause for 16 rounds
        c.observe(0, 48);
        assert_eq!(c.current_len(), 32);
        assert!(!c.is_paused());
        c.observe(0, 32);
        assert_eq!(c.current_len(), 16);
        assert!(!c.is_paused());
        c.observe(0, 16);
        assert_eq!(c.current_len(), 16); // floor 16, never 0
        assert!(c.is_paused());
        assert_eq!(c.pause_remaining(), WIDE_SUFFIX_PAUSE_ROUNDS);
    }

    #[test]
    fn wide_draft_requires_match_len_10() {
        let mut sfx = SuffixDrafter::new(1024);
        // Only a 6-token match with a 20-token continuation -> rejected for wide verify
        let mut seq: Vec<u32> = (1..=6).collect();
        seq.extend(100..120);
        seq.extend(1..=6);
        sfx.append(&seq);
        let aimd = WideSuffixAimd::new(32);
        let blk = sfx.draft_wide_bucketed(3, &aimd, None);
        assert!(blk.is_empty());

        // Now a 10-token match with a 20-token continuation -> accepted at bucket 16
        let mut sfx2 = SuffixDrafter::new(1024);
        let mut seq2: Vec<u32> = (1..=10).collect();
        seq2.extend(200..220);
        seq2.extend(1..=10);
        sfx2.append(&seq2);
        let blk2 = sfx2.draft_wide_bucketed(3, &aimd, None);
        assert_eq!(blk2.tokens.len(), 16);
    }

    #[test]
    fn wide_suffix_records_moe_unique_experts() {
        let mut c = WideSuffixAimd::new(64);
        c.record_unique_experts(16, 22);
        c.record_unique_experts(32, 39);
        assert_eq!(c.unique_experts_by_width.get(&16), Some(&22));
        assert_eq!(c.unique_experts_by_width.get(&32), Some(&39));
    }

    #[test]
    fn longest_match_among_retained_candidates() {
        let mut sfx = SuffixDrafter::new(1024);
        // Earlier 12-token sequence followed by [90, 91, 92, 93]
        sfx.append(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 90, 91, 92, 93]);
        // Short 3-token decoy [10, 11, 12] followed by [77, 78]
        sfx.append(&[50, 51, 10, 11, 12, 77, 78]);
        // Current tail repeats the full 12-token sequence
        sfx.append(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let (match_len, blk) = sfx.draft_with_match(3, 8);
        assert_eq!(match_len, 12);
        assert_eq!(blk.tokens, vec![90, 91, 92, 93, 50, 51, 10, 11]);
    }

    #[test]
    fn reset_clears_history_and_index() {
        let mut sfx = SuffixDrafter::new(1024);
        sfx.append(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3]);
        let (m, blk) = sfx.draft_with_match(3, 4);
        assert!(m >= 3 && !blk.is_empty());
        sfx.reset();
        let (m2, blk2) = sfx.draft_with_match(3, 4);
        assert_eq!(m2, 0);
        assert!(blk2.is_empty());
    }

    #[test]
    fn ring_wraparound_reads_exact_tokens() {
        let mut sfx = SuffixDrafter::new(8);
        sfx.append(&[1, 2, 3, 4, 10, 20, 30, 99, 42, 10, 20, 30]);
        let (m, blk) = sfx.draft_with_match(3, 4);
        assert_eq!(m, 3);
        assert_eq!(blk.tokens, vec![99, 42]);
    }

    #[test]
    fn append_30k_tokens_no_trie_rebuild_cliff() {
        let mut sfx = SuffixDrafter::new(8192);
        let t0 = std::time::Instant::now();
        let toks: Vec<u32> = (0u32..30_000)
            .map(|i| i.wrapping_mul(2654435761) % 5000)
            .collect();
        sfx.append(&toks);
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "30k append took too long: {elapsed:?}"
        );
    }
}
