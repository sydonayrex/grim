//! Conversation checkpoint cache at message boundaries (astrum P10).
//!
//! Caches recurrent-state checkpoints (and pinned radix KV block references) at
//! previous turn boundaries so an edited-last-message chat can reuse the long
//! prefix. CPU-manageable cache logic; engine wiring restores on prefix hit.
//! Gated by `GRIM_ASTRUM_CONVERSATION_CKPT=1` at call sites. Default OFF.

use crate::BlockId;

/// Reason a checkpoint was created (used by FlashState cost-aware eviction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(usize)]
pub enum CheckpointKind {
    #[default]
    Other = 0,
    MsgStart = 1,
    EndUbatch = 2,
    End4 = 3,
    Signature = 4,
}

impl CheckpointKind {
    const COUNT: usize = 5;
    const PRIORS: [f64; Self::COUNT] = [0.2, 0.5, 0.3, 0.5, 0.9];

    fn idx(self) -> usize {
        self as usize
    }
}

/// Recurrent-state snapshot at a conversation prefix boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationCheckpoint {
    /// Prefix token ids at the boundary (hashed/compared for prefix match).
    pub key: Vec<u32>,
    /// Serialized recurrent state bytes (engine/hybrid-model specific).
    pub state_bytes: Vec<u8>,
    /// Radix-shared KV block ids referenced by this prefix (caller may pin via pool).
    pub kv_block_ids: Vec<BlockId>,
    /// Checkpoint kind for cost-aware eviction.
    pub kind: CheckpointKind,
}

/// Restored checkpoint data returned on a prefix hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoredState {
    pub key: Vec<u32>,
    pub state_bytes: Vec<u8>,
    pub kv_block_ids: Vec<BlockId>,
}

/// Checkpoint cadence (tokens between snapshots) that a byte budget can
/// afford: how many checkpoints fit, spread over `window_tokens`, rounded UP
/// to `granularity` and clamped to `[granularity, window_tokens]`.
///
/// This is the budget-derived replacement for a hardcoded cadence: a larger
/// budget buys more checkpoints (a smaller cadence), a tiny budget degrades to
/// one checkpoint per window instead of OOMing.
pub fn budget_derived_cadence(
    byte_budget: usize,
    bytes_per_checkpoint: usize,
    window_tokens: usize,
    granularity: usize,
) -> usize {
    let granularity = granularity.max(1);
    if window_tokens == 0 {
        return granularity;
    }
    if byte_budget == 0 || bytes_per_checkpoint == 0 {
        return window_tokens.max(granularity);
    }
    let fits = (byte_budget / bytes_per_checkpoint).max(1);
    let raw = window_tokens.div_ceil(fits);
    // Saturating: a huge window with a tiny granularity must clamp, not
    // overflow (debug builds panic on the multiply).
    let rounded = raw.div_ceil(granularity).saturating_mul(granularity);
    rounded.clamp(granularity, window_tokens.max(granularity))
}

/// Cost-aware (FlashState) conversation checkpoint cache, capped (default 4)
/// and optionally byte-budgeted so a long-lived server cannot grow the host
/// pool without bound. Rollback: `GRIM_RESUME_V2=0` restores pure LRU eviction.
#[derive(Debug)]
pub struct ConversationCheckpointCache {
    cap: usize,
    entries: Vec<ConversationCheckpoint>,
    hits: [f64; CheckpointKind::COUNT],
    tries: [f64; CheckpointKind::COUNT],
    /// Optional hard cap on resident checkpoint bytes (`None` = count-capped only).
    byte_budget: Option<usize>,
    /// Bytes currently held by `entries` (key ids + state payload + block ids).
    resident_bytes: usize,
}

impl Default for ConversationCheckpointCache {
    fn default() -> Self {
        Self::new(4)
    }
}

impl ConversationCheckpointCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: Vec::new(),
            hits: [0.0; CheckpointKind::COUNT],
            tries: [0.0; CheckpointKind::COUNT],
            byte_budget: None,
            resident_bytes: 0,
        }
    }

    /// Count-capped cache that also refuses to hold more than `byte_budget`
    /// bytes of checkpoint data.
    pub fn with_byte_budget(cap: usize, byte_budget: usize) -> Self {
        let mut c = Self::new(cap);
        c.set_byte_budget(byte_budget);
        c
    }

    /// Install (or clear, with `0`) the resident-byte budget and enforce it.
    pub fn set_byte_budget(&mut self, byte_budget: usize) {
        self.byte_budget = if byte_budget == 0 {
            None
        } else {
            Some(byte_budget)
        };
        self.enforce_byte_budget();
    }

    pub fn byte_budget(&self) -> Option<usize> {
        self.byte_budget
    }

    /// Bytes currently held by the cached checkpoints.
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    fn entry_bytes(e: &ConversationCheckpoint) -> usize {
        e.key.len() * std::mem::size_of::<u32>()
            + e.state_bytes.len()
            + e.kv_block_ids.len() * std::mem::size_of::<BlockId>()
    }

    fn value_of(&self, e: &ConversationCheckpoint) -> f64 {
        self.entry_value(e.kind, e.key.len())
    }

    /// Evict the lowest-value entries until the byte budget holds. The
    /// just-inserted entry competes like any other, so the pool can never
    /// exceed the budget (a checkpoint that cannot fit is simply not cached).
    fn enforce_byte_budget(&mut self) {
        let Some(budget) = self.byte_budget else {
            return;
        };
        while self.resident_bytes > budget && !self.entries.is_empty() {
            let idx = self
                .entries
                .iter()
                .enumerate()
                .min_by(|a, b| self.value_of(a.1).total_cmp(&self.value_of(b.1)))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let removed = self.entries.remove(idx);
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(Self::entry_bytes(&removed));
        }
    }

    fn resume_rate(&self, kind: CheckpointKind) -> f64 {
        let k = kind.idx();
        (self.hits[k] + 2.0 * CheckpointKind::PRIORS[k]) / (self.tries[k] + 2.0)
    }

    fn entry_value(&self, kind: CheckpointKind, key_len: usize) -> f64 {
        (self.resume_rate(kind) * (key_len as f64)).max(0.0)
    }

    fn use_cost_aware() -> bool {
        !matches!(
            std::env::var("GRIM_RESUME_V2").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    }

    /// Save a checkpoint at `key` with default `CheckpointKind::Other`.
    pub fn save(&mut self, key: Vec<u32>, state_bytes: Vec<u8>, kv_block_ids: Vec<BlockId>) {
        self.save_with_kind(key, state_bytes, kv_block_ids, CheckpointKind::Other);
    }

    /// Save a checkpoint at `key` tagged with `kind`.
    /// Under cost-aware mode, evicts the lowest `value = rate(kind) * key.len()` entry
    /// (and skips insertion if the new entry is worth less than all kept entries).
    pub fn save_with_kind(
        &mut self,
        key: Vec<u32>,
        state_bytes: Vec<u8>,
        kv_block_ids: Vec<BlockId>,
        kind: CheckpointKind,
    ) {
        let mut resident = self.resident_bytes;
        self.entries.retain(|e| {
            let keep = e.key != key;
            if !keep {
                resident = resident.saturating_sub(Self::entry_bytes(e));
            }
            keep
        });
        self.resident_bytes = resident;
        if self.entries.len() >= self.cap {
            if Self::use_cost_aware() {
                let new_val = self.entry_value(kind, key.len());
                if let Some((min_idx, min_val)) = self
                    .entries
                    .iter()
                    .enumerate()
                    .map(|(i, e)| (i, self.entry_value(e.kind, e.key.len())))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                {
                    if new_val < min_val {
                        return;
                    }
                    let removed = self.entries.remove(min_idx);
                    self.resident_bytes = self
                        .resident_bytes
                        .saturating_sub(Self::entry_bytes(&removed));
                }
            } else {
                let removed = self.entries.remove(0);
                self.resident_bytes = self
                    .resident_bytes
                    .saturating_sub(Self::entry_bytes(&removed));
            }
        }
        let entry = ConversationCheckpoint {
            key,
            state_bytes,
            kv_block_ids,
            kind,
        };
        self.resident_bytes += Self::entry_bytes(&entry);
        self.entries.push(entry);
        self.enforce_byte_budget();
    }

    /// Restore if any cached key is a prefix of `tokens` (or exact match).
    /// Returns the longest matching prefix checkpoint and updates per-kind resume stats.
    pub fn restore_if_prefix_matches(&mut self, tokens: &[u32]) -> Option<RestoredState> {
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.entries.iter().enumerate() {
            if !e.key.is_empty() && tokens.starts_with(&e.key) && e.key.len() >= best_len {
                best = Some(i);
                best_len = e.key.len();
            }
        }
        let idx = best?;
        let ckpt = self.entries.remove(idx);
        let k = ckpt.kind.idx();
        self.hits[k] += 1.0;
        self.tries[k] += 1.0;
        let restored = RestoredState {
            key: ckpt.key.clone(),
            state_bytes: ckpt.state_bytes.clone(),
            kv_block_ids: ckpt.kv_block_ids.clone(),
        };
        self.entries.push(ckpt);
        Some(restored)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Learns short token signatures at prompt divergence points (e.g. rewritten
/// `<system-reminder>` tails) so prefill splits right before the edit boundary.
#[derive(Debug, Clone)]
pub struct DivergenceSignatureRing {
    sig_len: usize,
    max_sigs: usize,
    sigs: Vec<Vec<u32>>,
}

impl Default for DivergenceSignatureRing {
    fn default() -> Self {
        Self::new(4, 4)
    }
}

impl DivergenceSignatureRing {
    pub fn new(sig_len: usize, max_sigs: usize) -> Self {
        Self {
            sig_len: sig_len.max(1),
            max_sigs: max_sigs.max(1),
            sigs: Vec::new(),
        }
    }

    /// Compare `prev` and `curr` prompts; if they diverge inside `prev` with at least
    /// `sig_len` remaining tokens, record `prev[div_pos..div_pos + sig_len]`.
    pub fn observe_prompt_pair(&mut self, prev: &[u32], curr: &[u32]) {
        let common = prev
            .iter()
            .zip(curr.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if common > 0 && common + self.sig_len <= prev.len() {
            let sig = prev[common..common + self.sig_len].to_vec();
            self.sigs.retain(|s| s != &sig);
            self.sigs.push(sig);
            while self.sigs.len() > self.max_sigs {
                self.sigs.remove(0);
            }
        }
    }

    /// Return sorted, deduplicated split offsets in `(0, tokens.len())` at the last
    /// occurrence of each learned signature inside `tokens`.
    pub fn find_split_points(&self, tokens: &[u32]) -> Vec<usize> {
        let mut splits = Vec::new();
        if tokens.len() <= self.sig_len {
            return splits;
        }
        for sig in &self.sigs {
            if sig.len() != self.sig_len {
                continue;
            }
            if let Some(pos) = tokens
                .windows(self.sig_len)
                .rposition(|w| w == sig.as_slice())
            {
                if pos > 0 && pos < tokens.len() {
                    splits.push(pos);
                }
            }
        }
        splits.sort_unstable();
        splits.dedup();
        splits
    }
}

pub fn conversation_ckpt_enabled() -> bool {
    std::env::var("GRIM_ASTRUM_CONVERSATION_CKPT")
        .ok()
        .as_deref()
        == Some("1")
}
