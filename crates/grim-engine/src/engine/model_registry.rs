//! Model registration/unloading.

use crate::*;

impl Engine {
    pub fn register_model(&mut self, id: &str, model: Box<dyn CausalLm>) {
        self.elastic_slabs.register(
            id,
            grim_memory::elastic_slab::SlabKind::Weight,
            1024 * 1024 * 1024,
            false,
        );
        // Registration reads the startup-resolved knobs, never the process
        // environment; clone the bundle to release the `self.config` borrow
        // before the `&mut self` call.
        let settings = self.config.settings.clone();
        // PROVISIONAL 2026-12-23: default-on by owner order; gate evidence
        // pending. An in-model native MTP provider is detected and routed to
        // the speculative wrapper; kill-switch GRIM_MTP=off|0|false keeps the
        // plain registration.
        if let Err(model) = self.register_native_mtp_if_capable(id, model) {
            self.register_speculative(id, model, None, None, None, &settings);
        }
        // Track the load order and evict the oldest idle models beyond the cap
        // so a long-lived server process cannot pin every model ever loaded.
        self.model_load_order.retain(|name| name != id);
        self.model_load_order.push(id.to_string());
        let cap = self.config.settings.max_loaded_models;
        let evicted = self.evict_idle_models(cap);
        for name in evicted {
            eprintln!("[grim-engine] evicted idle model '{name}' (loaded-model cap {cap})");
        }
    }

    /// Install the small-M policy for a loaded model.
    ///
    /// The handle is stored on the registry entry, so unloading or idle
    /// eviction drops it, and it is installed on the model's device so
    /// process-level dispatch reads see it. Returns false for an unknown id.
    pub fn install_model_small_m_policy(
        &mut self,
        id: &str,
        handle: grim_core::small_m::SmallMPolicyHandle,
    ) -> bool {
        let Some(entry) = self.models.get_mut(id) else {
            return false;
        };
        if let grim_tensor::Device::Rocm(ord) = entry.device {
            if let Some(dev) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                dev.install_small_m_policy(handle.clone());
            }
        }
        entry.small_m_policy = Some(handle);
        true
    }

    /// Make `draft_id` inherit `target_id`'s small-M policy instead of
    /// resolving one of its own. The draft shares the target's handle (same
    /// `Arc`), so per-handle reads agree; re-installing on the target later
    /// requires re-inheriting. Returns false if either is missing or the
    /// target has no policy yet.
    pub fn inherit_model_small_m_policy(&mut self, draft_id: &str, target_id: &str) -> bool {
        let Some(handle) = self
            .models
            .get(target_id)
            .and_then(|e| e.small_m_policy.clone())
        else {
            return false;
        };
        let Some(draft) = self.models.get_mut(draft_id) else {
            return false;
        };
        draft.small_m_policy = Some(handle);
        true
    }

    /// Unload least-recently-loaded models that no active request uses until at
    /// most `keep` models stay loaded. Returns the evicted names.
    pub fn evict_idle_models(&mut self, keep: usize) -> Vec<String> {
        let busy: std::collections::HashSet<String> =
            self.request_model_ids.values().cloned().collect();
        let mut evicted = Vec::new();
        let mut kept = Vec::new();
        for name in std::mem::take(&mut self.model_load_order) {
            if self.models.len() > keep && !busy.contains(&name) && self.models.contains_key(&name)
            {
                self.models.remove(&name);
                evicted.push(name);
            } else {
                kept.push(name);
            }
        }
        self.model_load_order = kept;
        evicted
    }

    /// Build a DSpark-wrapped model from a target + draft backbone, sizing the
    /// markov/confidence heads from the target's real hyperparameters.
    ///
    /// dats-demm §3: this wires the previously-dead markov/confidence/scheduler
    /// stack end-to-end — `Strategy::DSpark` in the decode loop is now
    /// reachable from production entrypoints (CLI `--draft-model`, engine
    /// `load_and_register_speculative`).
    pub fn build_dspark_model(
        model: Box<dyn CausalLm>,
        draft: Arc<dyn DraftBackbone>,
    ) -> Box<SpeculativeCausalLm> {
        let vocab = model
            .arch_hyperparams()
            .map(|h| h.vocab_size)
            .unwrap_or(128256);
        // ponytail: UniformMarkovHead ignores hidden today; pass it through
        // anyway once the head grows a projection.
        let markov = Arc::new(grim_speculative::UniformMarkovHead::new(
            vocab,
            8,
            0xD5_A4_ED_u64,
        ));
        let confidence = Arc::new(grim_speculative::EntropyConfidenceHead);
        let scheduler = grim_speculative::ConfidenceScheduler::new(
            grim_speculative::ThroughputProfile::default(),
            grim_speculative::SpeculationConfig::default(),
        );
        let mut wrapped = grim_speculative::SpeculativeCausalLm::with_dspark(
            model, draft, markov, confidence, scheduler,
        );
        // Task 10.6: GPU rejection-sampling verifier (CPU fallback for non-ROCm).
        wrapped.set_gpu_verifier(std::sync::Arc::new(
            crate::engine::speculative::RocmSpeculativeVerifier,
        ));
        Box::new(wrapped)
    }

    pub fn register_with_dspark(
        &mut self,
        id: &str,
        model: Box<dyn CausalLm>,
        draft: Arc<dyn DraftBackbone>,
        markov: Arc<dyn MarkovHead>,
        confidence: Arc<dyn ConfidenceHead>,
    ) {
        let settings = self.config.settings.clone();
        self.register_speculative(
            id,
            model,
            Some(draft),
            Some(markov),
            Some(confidence),
            &settings,
        );
    }

    /// Dynamically reconfigure the MoE VRAM budget at a safe point between inference steps.
    /// # Contract Dynamically adjusts the split between KV cache pages and MoE expert cache slots.
    pub fn reconfigure_moe_budget(
        &mut self,
        new_kv_envelope_bytes: usize,
        new_expert_envelope_bytes: usize,
    ) -> Result<usize> {
        let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
        let block_bytes = pool.block_bytes();
        let target_blocks = new_kv_envelope_bytes.checked_div(block_bytes).unwrap_or(0);
        pool.resize_capacity(target_blocks);
        Ok(new_expert_envelope_bytes)
    }

    /// Unload a model from memory by its name. Returns true if the model was loaded.
    pub fn unload_model(&mut self, name: &str) -> bool {
        self.model_load_order.retain(|n| n != name);
        self.models.remove(name).is_some()
    }

    /// DG-1: Reclaim physical backing for idle VMM slabs across all captured decode graphs
    /// while preserving their reserved virtual addresses (zero graph invalidation).
    pub fn reclaim_idle_slabs(&self) -> usize {
        #[cfg(feature = "rocm")]
        {
            self.decode_graphs
                .values()
                .map(|g| g.reclaim_idle_vmm_slabs())
                .sum()
        }
        #[cfg(not(feature = "rocm"))]
        {
            0
        }
    }
}
