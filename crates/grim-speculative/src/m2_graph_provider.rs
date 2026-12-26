//! `M2GraphProvider` - optional M=2 decode-graph, chained-draft, tree-verify,
//! replay-binding and GDN-state hooks for `NativeMtp` providers.
//!
//! These methods were previously part of `NativeMtp` itself, forcing every
//! provider (including simple ones like `MtpProviderAdapter`) to inherit ~20
//! graph/replay/chain methods.  Extracting them into a supertrait keeps
//! `NativeMtp` minimal (core drafting only) while letting Inkling2 (and any
//! future graph-capable provider) opt into the full feature set.
//!
//! `NativeMtp: M2GraphProvider`, so every `&dyn NativeMtp` can call these
//! methods directly.  All methods have default (no-op / `Ok(None)` / `false`)
//! implementations, so providers that don't need them don't have to override.

use grim_core::error::Result;
use grim_core::model::AdapterHandle;
use grim_core::session::SessionT;
use grim_tensor::Tensor;

/// Optional graph/replay/chain/state hooks for NativeMtp providers.
pub trait M2GraphProvider {
    /// Optional m=2 DecodeGraph capture/replay hook for 1-pass batched MTP.
    fn forward_m2_graph(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _tokens: &[u32],
        _pos: u32,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Whether the immediately preceding `forward_m2_graph` call served the
    /// window eagerly (per-row serve) instead of through the graph.
    fn m2_graph_served_eager(&self) -> bool {
        false
    }

    /// Whether this MTP actually implements the m=2 decode graph.
    fn supports_m2_graph(&self) -> bool {
        false
    }

    /// Restore recurrent state inside `graph_slot` to the pre-step D2D snapshot.
    fn restore_m2_graph_recurrent(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Publish row `row` of the graph's `head_input` into `session.last_hidden_state`.
    fn prewarm_m2_graph(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Drop per-request state held OUTSIDE the session.
    fn reset_for_new_session(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Set real (unpadded) token count for next graph verify step.
    fn set_graph_real_seq(&self, _real_seq: usize) {}

    /// Publish a specific row of the graph's head_input.
    fn publish_m2_graph_hidden_row(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _row: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Roll back the graph's recurrent + KV state.
    fn rollback_m2_graph_to_accepted(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _base_pos: u32,
        _accepted_tokens: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Commit M=2 speculative KDA state.
    fn commit_m2_graph_spec_state(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Enqueue the nextn draft for the NEXT iteration asynchronously.
    fn enqueue_chained_draft(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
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
        _session: &mut dyn SessionT,
        _base_token: u32,
        _pos: u32,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Read the chained draft token.
    fn read_chained_draft_token(&self, _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) -> u32 {
        0
    }

    /// Block until any in-flight chained draft has executed its pinned copy.
    fn drain_chained_draft(&self, _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) {}

    /// Run the trunk over a packed candidate tree.
    fn forward_tree(
        &self,
        _session: &mut dyn SessionT,
        _tokens: &[u32],
        _depths: &[usize],
        _parents: &[u32],
        _base_pos: u32,
        _adapters: &[AdapterHandle],
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Whether this model supports device-side replay binding.
    fn supports_replay_binding(&self) -> bool {
        false
    }

    /// Append one recurrent-state replay record.
    fn append_replay_record(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _token: u32,
        _pos: u32,
    ) -> Result<()> {
        Ok(())
    }

    /// Commit the accepted prefix of replay records.
    fn commit_replay_records(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _accepted: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Realign the drafter cache after emission under repeat penalty.
    fn realign_after_emission(&self, _emitted: u32) -> Result<()> {
        Ok(())
    }

    /// Snapshot the model's recurrent SSM + short-conv state.
    fn gdn_state_snapshot(
        &self,
        _session: &mut dyn SessionT,
    ) -> Result<Option<crate::mamba_speculative::MambaStepState>> {
        Ok(None)
    }

    /// Restore the model's recurrent SSM + short-conv state.
    fn gdn_state_restore(
        &self,
        _session: &mut dyn SessionT,
        _state: &crate::mamba_speculative::MambaStepState,
    ) -> Result<()> {
        Ok(())
    }
}