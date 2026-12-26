//! `NativeMtp` - model-native Multi-Token Prediction.
//! §5.3.1.

use grim_core::error::Result;
use grim_tensor::Tensor;

use crate::draft_backbone::DraftBlock;

/// Implemented directly by a target model that was trained with its own
/// multi-token-prediction head(s). Carries the M2-graph / realign / GDN hooks
/// (the 2026-12-24 merge folded them back onto this trait; the leftover
/// `m2_graph_provider.rs` duplicate stays out of scope).
pub trait NativeMtp: grim_core::CausalLm {
    /// Returns the causal LM trait reference.
    fn as_causal_lm(&self) -> &dyn grim_core::CausalLm;

    /// How many extra tokens the model can natively predict ahead in one pass (vLLM's `num_speculative_tokens`).
    /// Typically small (1 is a good default).
    fn mtp_depth(&self) -> usize;

    /// Runs the trunk once and returns predictions for the next `mtp_depth()` positions, reusing
    /// the same KV cache entries the target forward pass would have written anyway.
    fn predict_multi(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<DraftBlock>;

    /// Real unpadded seq for fixed-M graph verify (DFlash2). Default no-op.
    fn set_graph_real_seq(&self, _real_seq: usize) {}

    /// Like [`predict_multi`], but the base/trunk forward for `input_ids` has already been run by
    /// the caller and its logits are supplied as `base_logits`. This must **not** run the base
    /// forward again: re-appending the same input token at the same position double-counts a token
    /// and desynchronizes the KV cache (acceptance collapses to 0 and output garbles).
    ///
    /// The session's last hidden state is expected to be the output of the just-run base forward.
    /// Returns an empty block if the implementation cannot draft without a forward.
    fn predict_multi_after_forward(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        base_logits: &Tensor,
    ) -> Result<DraftBlock>;

    /// Optional m=2 DecodeGraph capture/replay hook for 1-pass batched MTP.
    /// Returns `Ok(Some(logits))` with `[batch, vocab]` logits when handled by the
    /// graph, or `Ok(None)` to fall back to eager `CausalLm::forward`.
    fn forward_m2_graph(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn grim_core::session::SessionT,
        _tokens: &[u32],
        _pos: u32,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Whether this MTP actually implements the m=2 decode graph (capture/replay
    /// plus the in-graph rollback). Only then may the caller skip the recurrent
    /// pre-window snapshot: the graph's own checkpoint restores state on reject.
    /// A model without the graph (eager window) MUST keep the snapshot, or a
    /// rejected window leaves the recurrent state advanced past the base row.
    fn supports_m2_graph(&self) -> bool {
        false
    }

    /// Restore the recurrent state inside `graph_slot` to the pre-step D2D snapshot
    /// when a speculative verification step rejects one or more draft tokens.
    fn restore_m2_graph_recurrent(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Publish row `row` of the graph's `head_input` into `session.last_hidden_state`
    /// so `predict_multi_after_forward` can draft from row `accepted_count` without re-running the trunk.
    fn prewarm_m2_graph(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Drop per-request state held OUTSIDE the session (the M=2 decode graph's
    /// KV/recurrent cursor and the nextn draft cache) when a fresh session
    /// starts. The graph and nextn cache live on the shared model wrapper, so
    /// without this a second request inherits the first one's KV rows and
    /// position log - measured as a first-window token flip that disappears
    /// when the same prompt runs alone in a fresh process.
    fn reset_for_new_session(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    fn publish_m2_graph_hidden_row(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn grim_core::session::SessionT,
        _row: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Roll back the graph's recurrent + KV state from a verify pass of `1 + verify_len` tokens
    /// at `base_pos` to `base_pos + 1 + accepted_count` using in-place causal state replay over
    /// the already-computed projections (zero GEMVs, zero trunk graph re-run).
    fn rollback_m2_graph_to_accepted(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _base_pos: u32,
        _accepted_tokens: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Commit M=2 speculative KDA state (`S_spec -> S`) when all draft tokens are accepted.
    fn commit_m2_graph_spec_state(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }
    // ── Chained draft (GRIM_MTP_DRAFT_CHAIN=1): greedy, depth-1, M=2 graph only ──

    /// Enqueue the nextn draft for the NEXT iteration asynchronously. The
    /// draft token lands in pinned staging via an event-ordered chain; the
    /// host does not wait. Ok(false) = declined (caller drafts serially).
    fn enqueue_chained_draft(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn grim_core::session::SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        _emitted_logits: &Tensor,
    ) -> Result<bool> {
        Ok(false)
    }

    /// M=2 trunk verify with slot 1 supplied by the chained draft.
    fn forward_m2_graph_chained(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn grim_core::session::SessionT,
        _base_token: u32,
        _pos: u32,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Read the chained draft token (valid after the chained verify returned).
    fn read_chained_draft_token(&self, _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) -> u32 {
        0
    }

    /// Block until any in-flight chained draft has executed its pinned copy.
    fn drain_chained_draft(&self, _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) {}

    /// Run the trunk over a packed candidate tree and return `[nodes, vocab]`
    /// logits. `depths[i]` is the tree depth of node `i` (absolute RoPE
    /// position is `base_pos + depths[i]`) and `parents[i]` is the parent index
    /// (root sentinel 0). Return `Ok(None)` when the model cannot support this
    /// shape; the wrapper then keeps the linear path. Implementations must
    /// hard-fail rather than silently run causal attention for a tree.
    fn forward_tree(
        &self,
        _session: &mut dyn grim_core::session::SessionT,
        _tokens: &[u32],
        _depths: &[usize],
        _parents: &[u32],
        _base_pos: u32,
        _adapters: &[grim_core::model::AdapterHandle],
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Whether this model supports device-side replay binding. Default false;
    /// the wrapper fails loudly when replay is requested on an unsupported model.
    fn supports_replay_binding(&self) -> bool {
        false
    }

    /// Append one recurrent-state replay record (token id + absolute
    /// position) behind the committed frontier. Default no-op for models
    /// without replayable recurrent state.
    fn append_replay_record(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _token: u32,
        _pos: u32,
    ) -> Result<()> {
        Ok(())
    }

    /// Commit the accepted prefix of replay records (`h += accepted`).
    fn commit_replay_records(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _accepted: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// E2: Adopt existing drafter state only if its covered token sequence
    /// matches `context_tokens`; otherwise reset. Returns `true` if reused.
    fn adopt_state_if_matching(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _context_tokens: &[u32],
    ) -> Result<bool> {
        self.reset_for_new_session(graph_slot)?;
        Ok(false)
    }

    /// E2: Terminal-round commit (EOS, max_tokens, cancel): record accepted
    /// tokens into drafter state without proposing new drafts.
    fn commit_terminal_round(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _accepted_tokens: &[u32],
    ) -> Result<()> {
        Ok(())
    }

    /// Whether the LAST `forward_m2_graph` window was served by an in-adapter
    /// per-row eager fallback (already advanced the session; the commit must
    /// normalise absolutely). Default: never.
    fn m2_graph_served_eager(&self) -> bool {
        false
    }

    /// Repeat-penalty realign (rp > 1.0): when the pipeline commits a token
    /// other than the raw argmax the drafter conditioned on, the next window's
    /// drafts must extend the COMMITTED token. Default: no-op (models whose
    /// drafter is stateless per window lose only the flipped window's drafts).
    fn realign_after_emission(&self, _emitted: u32) -> Result<()> {
        Ok(())
    }

    /// Snapshot the drafter/model recurrent state alongside a KV rollback
    /// (Mamba-family targets; `None` = nothing to save). Default: no state.
    fn gdn_state_snapshot(
        &self,
        _session: &mut dyn grim_core::session::SessionT,
    ) -> Result<Option<crate::mamba_speculative::MambaStepState>> {
        Ok(None)
    }

    /// Restore a state snapshot produced by [`Self::gdn_state_snapshot`].
    /// Default: nothing to restore.
    fn gdn_state_restore(
        &self,
        _session: &mut dyn grim_core::session::SessionT,
        _snapshot: &crate::mamba_speculative::MambaStepState,
    ) -> Result<()> {
        Ok(())
    }
}

/// E2: Fingerprint + covered token history for MTP drafter state reuse.
/// Ensures back-to-back requests with a shared prefix reuse state only when
/// every covered token matches verbatim (preventing first-window flips).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrafterStateRecord {
    covered_tokens: Vec<u32>,
    fingerprint: u64,
    terminal_commits: u64,
}

impl DrafterStateRecord {
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministic FNV-1a 64-bit hash over `tokens`.
    pub fn fingerprint_tokens(tokens: &[u32]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &t in tokens {
            for b in t.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn covered_tokens(&self) -> &[u32] {
        &self.covered_tokens
    }

    pub fn terminal_commits(&self) -> u64 {
        self.terminal_commits
    }

    /// Adopt existing drafter state iff `self.covered_tokens` is non-empty and
    /// matches `context_tokens` exactly (both fingerprint and token sequence).
    /// On mismatch, clears state and returns `false`.
    pub fn adopt_if_matching(&mut self, context_tokens: &[u32]) -> bool {
        if !self.covered_tokens.is_empty()
            && self.covered_tokens.len() == context_tokens.len()
            && self.fingerprint == Self::fingerprint_tokens(context_tokens)
            && self.covered_tokens.as_slice() == context_tokens
        {
            return true;
        }
        self.reset();
        false
    }

    /// Record accepted tokens on a normal or terminal round (EOS/max_tokens/cancel)
    /// without proposing new drafts.
    pub fn commit_terminal(&mut self, accepted_tokens: &[u32]) {
        self.covered_tokens.extend_from_slice(accepted_tokens);
        self.fingerprint = Self::fingerprint_tokens(&self.covered_tokens);
        self.terminal_commits += 1;
    }

    /// Explicitly clear covered history and fingerprint.
    pub fn reset(&mut self) {
        self.covered_tokens.clear();
        self.fingerprint = Self::fingerprint_tokens(&[]);
    }
}

#[cfg(test)]
mod e2_tests {
    use super::*;

    #[test]
    fn adopt_reuses_exact_match_and_resets_on_mismatch() {
        let mut rec = DrafterStateRecord::new();
        let prefix = [10u32, 20, 30, 40];
        // Fresh state cannot adopt.
        assert!(!rec.adopt_if_matching(&prefix));

        rec.commit_terminal(&prefix);
        assert_eq!(rec.terminal_commits(), 1);
        assert_eq!(rec.covered_tokens(), &prefix);

        // Identical shared prefix adopts cleanly (matches fresh-process run).
        assert!(rec.adopt_if_matching(&prefix));
        assert_eq!(rec.covered_tokens(), &prefix);

        // Single-token divergence must reject and clear (no stale cross-request state).
        let diverged = [10u32, 20, 99, 40];
        assert!(!rec.adopt_if_matching(&diverged));
        assert!(rec.covered_tokens().is_empty());
    }

    #[test]
    fn terminal_commit_extends_without_proposing() {
        let mut rec = DrafterStateRecord::new();
        rec.commit_terminal(&[1, 2, 3]);
        rec.commit_terminal(&[4, 5]);
        assert_eq!(rec.covered_tokens(), &[1, 2, 3, 4, 5]);
        assert_eq!(rec.terminal_commits(), 2);
        assert_eq!(
            rec.fingerprint(),
            DrafterStateRecord::fingerprint_tokens(&[1, 2, 3, 4, 5])
        );
    }
}
