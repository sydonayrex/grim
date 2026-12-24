//! Request enqueue/admission/session hydration lifecycle.

use crate::*;

/// Whether the opt-in text-match alignment path is enabled (`GRIM_TEXTMATCH=1`).
/// Default OFF: until the outcome gate passes, the token-id path is the only
/// behavior a user gets.
pub(crate) fn textmatch_enabled() -> bool {
    std::env::var("GRIM_TEXTMATCH").as_deref() == Ok("1")
}

impl Engine {
    /// Model context window for a request, in tokens.
    ///
    /// Prefers the model's declared context (`ModelConfig::context_length`,
    /// then `max_seq_len` from the architecture hyperparameters) and only
    /// falls back to the engine's batched-token budget when the model reports
    /// nothing. The batched-token budget is a scheduling limit, not the
    /// context window: using it here would silently disable alignment for
    /// prompts longer than one batch.
    fn model_context_limit(&self, request: &grim_scheduler::Request) -> usize {
        let entry = request
            .model_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .and_then(|id| self.models.get(id))
            .or_else(|| self.models.values().next());
        let Some(entry) = entry else {
            return self.context_limit();
        };
        // The registry's `config` is a generic shell for some load paths, so
        // ask the model itself before giving up.
        let mut declared = entry.config.context_length();
        if declared == 0 {
            declared = entry.model.target().config().context_length();
        }
        if declared == 0 {
            declared = entry
                .arch_hyperparams
                .as_ref()
                .map_or(0, |hp| hp.max_seq_len as u64);
        }
        if declared > 0 {
            declared as usize
        } else {
            self.context_limit()
        }
    }

    /// True when the request's model carries recurrent state, resolved from
    /// the request's own model id (the request is not registered yet).
    fn request_model_is_hybrid(&self, request: &grim_scheduler::Request) -> bool {
        request
            .model_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .and_then(|id| self.models.get(id))
            .or_else(|| self.models.values().next())
            .map(|m| m.model.target().has_recurrent_state())
            // Unknown model: fail closed, exactly like `model_uses_hybrid_kv`.
            .unwrap_or(true)
    }

    /// Rewrite a request's prompt onto the cached token split when its TEXT
    /// matches a cached prefix at a boundary shared by both tokenizations
    /// (T2.4).
    ///
    /// On a hit `input_ids` becomes `cached_ids ++ incoming[j..]` and every
    /// prompt-shaped field is updated in the same step so the model, the
    /// scheduler, the context guard and the sampling history never disagree:
    ///
    /// - `prompt_ids_agree` (`prompt_tokens` rewritten with `input_ids`),
    /// - the context guard (model context, re-checked with `generation_reserve`),
    /// - `turn_boundaries` (dropped inside the replaced region, shifted after),
    /// - `consumed_tokens` (the prefill cursor restarts at the prompt start),
    /// - `text_alignment` (how prefill registration indexes `token_bytes`).
    ///
    /// The rewrite is TEXT-IDENTICAL by construction: the match only returns a
    /// boundary whose byte offset agrees with the incoming token boundary, and
    /// that identity is checked again here before anything is mutated. A
    /// request already carrying an alignment (scythe waitlist retry) is left
    /// untouched. Returns true when the request was rewritten.
    pub(crate) fn align_request_text(&self, request: &mut grim_scheduler::Request) -> bool {
        self.align_request_text_mode(request, false)
    }

    /// [`Self::align_request_text`] with the mutation hook
    /// `allow_nonboundary`: when set the radix walk ignores the shared
    /// incoming-boundary rule. The text-identity check below must still reject
    /// the request, which is what proves that check is load-bearing (the walk's
    /// own boundary rule is not the only defense). Never enabled in production.
    pub(crate) fn align_request_text_mode(
        &self,
        request: &mut grim_scheduler::Request,
        allow_nonboundary: bool,
    ) -> bool {
        if request.text_alignment.is_some() {
            // Already aligned when it was first enqueued; re-aligning could
            // change the prompt under a pinned/queued request.
            return false;
        }
        if !textmatch_enabled() {
            return false;
        }
        // Hybrid models can only consume a seeded prefix together with a
        // matching recurrent checkpoint (T2). Without that opt-in a rewrite
        // would only lengthen their prefill, so keep the id path.
        let hybrid = self.request_model_is_hybrid(request);
        if hybrid && !self.hybrid_prefix_enabled {
            return false;
        }
        let (Some(ids), Some(tb)) = (request.input_ids.as_ref(), request.token_bytes.as_ref())
        else {
            return false;
        };
        if ids.is_empty() || tb.len() != ids.len() {
            // 1:1 is a hard precondition: a mismatched carrier would index the
            // wrong bytes and silently misalign the rewrite.
            return false;
        }
        let pieces: Vec<&[u8]> = tb.pieces().collect();
        let matched = {
            let pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            if allow_nonboundary {
                pool.match_prefix_decoded_unbounded(&pieces)
            } else {
                // Keep the last prompt token for prefill: its logits produce
                // the first decode token.
                pool.match_prefix_decoded(&pieces, ids.len().saturating_sub(1))
            }
        };
        if matched.is_empty() {
            return false;
        }
        let cached = matched.cached_tokens();
        let incoming = matched.incoming_tokens;
        // Text identity: the cached half must spell exactly the incoming text
        // up to the seam. Rejecting anything else keeps T2 the SAME text as the
        // caller sent (never a duplicated or dropped token fragment).
        if tb.boundary(incoming) != Some(matched.matched_bytes) {
            return false;
        }
        let mut rewritten = matched.cached_token_ids;
        rewritten.extend_from_slice(&ids[incoming..]);
        if cached % grim_memory::BLOCK_SIZE != 0 || rewritten.is_empty() {
            return false;
        }
        // Context guard: the model's own window, with the requested output
        // budget reserved. Rewriting may change the prompt length, so the
        // bound the route enforced on the original prompt is re-checked here.
        if rewritten.len().saturating_add(request.generation_reserve)
            > self.model_context_limit(request)
        {
            return false;
        }
        // A hybrid rewrite may never lengthen prefill: the seed is the only
        // thing that makes it cheaper, and it can still fail if the matching
        // recurrent checkpoint is gone.
        if hybrid && rewritten.len() > ids.len() {
            return false;
        }
        // Turn boundaries inside the replaced region have no exact image under
        // the cached split (the seam is the only shared position), so they are
        // dropped; boundaries after it shift by the length delta.
        request.turn_boundaries = request
            .turn_boundaries
            .iter()
            .filter_map(|&b| match b {
                0 => Some(0),
                _ if b < incoming => None,
                _ if b == incoming => Some(cached),
                _ => Some(b - incoming + cached),
            })
            .filter(|&b| b <= rewritten.len())
            .collect();
        request.input_ids = Some(rewritten);
        request.prompt_tokens = request.input_ids.as_ref().map_or(0, Vec::len);
        request.consumed_tokens = 0;
        request.text_alignment = Some(grim_scheduler::TextAlignment {
            cached_tokens: cached,
            incoming_tokens: incoming,
        });
        log::info!(
            "[grim-engine] req {} text-match: cached {cached} ids cover {incoming} incoming tokens -> prompt {} tokens",
            request.id,
            request.prompt_tokens
        );
        true
    }

    /// The ids a request will actually run on.
    ///
    /// For an admitted request this is the (possibly text-aligned) prompt the
    /// engine copied into `request_input_ids`; for one parked on the scythe
    /// VRAM waitlist it is the already-aligned prompt carried by the parked
    /// request. The server's sampling history must use exactly these ids.
    pub fn effective_input_ids(&self, id: u64) -> Option<Vec<u32>> {
        self.request_input_ids.get(&id).cloned().or_else(|| {
            self.scythe_vram_waitlist
                .iter()
                .find(|r| r.id == id)
                .and_then(|r| r.input_ids.clone())
        })
    }

    pub fn enqueue_request(&mut self, request: grim_scheduler::Request) -> Result<()> {
        self.enqueue_request_with_kv(request)
    }

    /// Enqueue a request and configure its session's sampling parameters
    /// (deriving `sampling_greedy` from `sampling.temperature <= 0.0` at
    /// session construction so greedy requests never default to non-greedy).
    pub fn enqueue_request_with_sampling(
        &mut self,
        request: grim_scheduler::Request,
        sampling: grim_core::sampler::SamplingParams,
    ) -> Result<()> {
        let req_id = request.id;
        self.enqueue_request_with_kv(request)?;
        self.configure_session_sampling(req_id, sampling);
        Ok(())
    }

    /// Apply `SamplingParams` to an existing request session, deriving
    /// `sampling_greedy` from `temperature <= 0.0` and mirroring `repeat_penalty`.
    pub fn configure_session_sampling(
        &mut self,
        request_id: u64,
        sampling: grim_core::sampler::SamplingParams,
    ) {
        if let Some(session) = self.sessions.get_mut(&request_id) {
            session.set_sampling_params(sampling);
        }
    }

    /// Allocate a session with a paged KV cache wired in and prefix caching active (§5.1).
    pub fn enqueue_request_with_kv(&mut self, mut request: grim_scheduler::Request) -> Result<()> {
        // T2.4: align the prompt text against cached blocks BEFORE placement,
        // so scythe's VRAM pin/admission arithmetic and the memory certificate
        // all see the length the model will actually run.
        self.align_request_text(&mut request);
        // WI-HYBRID Layer 2: record the session hash (if any) so the decode
        // loop can affinity the graph slot and prefill can pin the blocks.
        if let Some(sess) = &request.session {
            let model = request.model_id.as_deref().unwrap_or("");
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&model, &mut h);
            std::hash::Hash::hash(&sess, &mut h);
            self.request_session
                .insert(request.id, std::hash::Hasher::finish(&h));
        }
        // SCYTHE-2 farm mode: pin the request to a controller-chosen replica BEFORE the session exists, so its
        // KV pages are allocated on the pinned replica's device and stay there for the request's lifetime.
        let base_for_pin = request
            .model_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.models.keys().next().cloned());
        let mut pin_rank = None;
        if let Some(base) = base_for_pin.as_deref() {
            if self.scythe_armed() && self.scythe_replicas.contains_key(base) {
                // WI-SB2: consult the VRAM guard before anything is allocated.
                let caps_raw = self
                    .capability_profiler
                    .as_ref()
                    .map(|p| p.capabilities())
                    .unwrap_or_default();
                match self.scythe_admission_decision(
                    base,
                    request.prompt_tokens,
                    request.max_new_tokens,
                    &caps_raw,
                ) {
                    ScytheAdmission::Pin(rank) => {
                        self.scythe_pin.insert(request.id, rank);
                        log::info!(
                            "[scythe2] request {} ({} tok) pinned to farm rank {rank}",
                            request.id,
                            request.prompt_tokens
                        );
                        pin_rank = Some(rank);
                    }
                    ScytheAdmission::WaitVram => {
                        // Hold the request out of the scheduler entirely: no session, no pin, no admission
                        // - a rank must be able to hold it before it enters the queue.
                        log::info!(
                            "[scythe2] request {} parked on VRAM waitlist (WI-SB2)",
                            request.id
                        );
                        self.scythe_vram_waitlist.push(request);
                        return Ok(());
                    }
                    ScytheAdmission::Bypass => {}
                }
            }
        }
        self.admit_placed_request(request, pin_rank)
    }

    /// Session creation + scheduler entry for an already-placed request.
    /// `pin_rank` (farm mode) selects the pinned replica's device for the KV.
    pub(crate) fn admit_placed_request(
        &mut self,
        request: grim_scheduler::Request,
        pin_rank: Option<usize>,
    ) -> Result<()> {
        // Turn boundaries are recorded here; the prompt was already aligned
        // before placement, so these are the post-alignment offsets.
        if !request.turn_boundaries.is_empty() {
            self.request_turn_boundaries
                .insert(request.id, request.turn_boundaries.clone());
        }
        // Honor the model's actual device instead of silently forcing CPU.
        // Under a farm pin, that is the pinned replica's device.
        let base_for_pin = request
            .model_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.models.keys().next().cloned());
        let device = if pin_rank.is_some() {
            base_for_pin
                .as_deref()
                .map(|base| self.effective_model_id(request.id, base))
                .and_then(|rid| self.models.get(&rid).map(|m| m.device.clone()))
                .unwrap_or(grim_tensor::Device::Cpu)
        } else {
            match request.model_id.as_deref() {
                Some(id) if !id.is_empty() => self
                    .models
                    .get(id)
                    .map(|m| m.device.clone())
                    .unwrap_or(grim_tensor::Device::Cpu),
                _ => self
                    .models
                    .values()
                    .next()
                    .map(|m| m.device.clone())
                    .unwrap_or(grim_tensor::Device::Cpu),
            }
        };
        log::info!(
            "[grim-engine] admit_placed_request: request {} model_id={:?} resolved device={:?}",
            request.id,
            request.model_id,
            device
        );
        // R4 - memory-sovereign admission gate. If the model reported hyperparameters and the backend can probe current
        // free device memory, certify this request's footprint (prompt + max_tokens) fits within what is *currently* free.
        if let Some(base_model) = request
            .model_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|id| self.models.get(id))
            .or_else(|| self.models.values().next())
        {
            if let Some(hparams) = &base_model.arch_hyperparams {
                let target_seq_len = request.prompt_tokens.saturating_add(request.max_new_tokens);
                if let Some(free_device) = free_device_memory(&device) {
                    let override_gb = std::env::var("GRIM_HOST_ALLOWANCE_GB")
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok());
                    let (host_allowance, host_authority) =
                        BoundaryVector::live_host_allowance(override_gb);
                    let reserve = std::env::var("GRIM_MEMORY_RESERVE_GB")
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(2)
                        * 1024
                        * 1024
                        * 1024;
                    let mut live_boundary =
                        BoundaryVector::standard(host_allowance, free_device, reserve);
                    live_boundary.host_authority = host_authority;
                    if let Err(e) = MemoryCertificate::certify(
                        hparams,
                        live_boundary,
                        target_seq_len,
                        1,
                        2,
                        request.id.to_string(),
                    ) {
                        return Err(Error::Config(format!(
                            "request {} ({} tokens) exceeds current memory envelope: {}",
                            request.id, target_seq_len, e
                        )));
                    }
                }
            }
        }

        // WI-HYBRID Layer 2 (step 2): pool-level admission accounting. The
        // device-memory certificate above knows nothing about the block pool,
        // so a pool exhausted by pinned + live blocks could admit a request
        // whose KV demand can never be satisfied (the append-crash scenario).
        // Demand = one block per BLOCK_SIZE tokens of (prompt + max_tokens).
        // If allocatable capacity falls short, drop the OLDEST pins (spec:
        // "pin sweep drops oldest pins when admission can't be satisfied").
        // Still short after the rescue: log and proceed — over-demand is the
        // scheduler/scythe-waitlist's contract to queue, and the atomic
        // append makes any true exhaustion a loud step error, never silent
        // KV corruption.
        let needed_blocks = request
            .prompt_tokens
            .saturating_add(request.max_new_tokens)
            .div_ceil(grim_memory::BLOCK_SIZE);
        {
            let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            let allocatable = pool.allocatable_blocks();
            if allocatable < needed_blocks {
                let dropped = pool.drop_oldest_pins(needed_blocks - allocatable);
                log::info!(
                    "[grim-engine] admission: pool short by {} blocks for request {} — dropped {} oldest session pins (allocatable now {})",
                    needed_blocks.saturating_sub(pool.allocatable_blocks()),
                    request.id,
                    dropped,
                    pool.allocatable_blocks()
                );
            }
        }
        let mut kv = grim_memory::PagedKvCache::new(
            self.block_pool.clone(),
            self.config.num_kv_heads,
            self.config.head_dim,
            BLOCK_SIZE,
        );
        let backend = grim_nn::pick_device_for_storage_device(&device);
        kv.set_device(device.clone(), backend);
        let mut session = Box::new(grim_core::session::Inner::with_kv(device, Box::new(kv)));
        // T2: let the model install its per-session hooks (recurrent
        // snapshot/restore) before the first forward, so radix admission can
        // restore a checkpoint into a session that has no model state yet.
        // Resolve the model the same way `model_for_request` does: an empty or
        // unknown id falls back to the first registered model.
        let resolved = request
            .model_id
            .as_deref()
            .and_then(|mid| self.models.get(mid))
            .or_else(|| self.models.iter().next().map(|(_, e)| e));
        if let Some(entry) = resolved {
            entry.model.target().prepare_session(session.as_mut());
        }

        self.sessions.insert(request.id, session);
        self.request_model_ids
            .insert(request.id, request.model_id.clone().unwrap_or_default());
        self.request_adapters
            .insert(request.id, request.adapter_ids.clone());
        // Store the real input token IDs if provided
        if let Some(input_ids) = request.input_ids.clone() {
            self.request_input_ids.insert(request.id, input_ids);
        }
        self.request_rng.insert(
            request.id,
            DeterministicRng::from_seed(request.id.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        self.scheduler.enqueue(request);
        Ok(())
    }

    /// F3b helper: copy pool layer storage into the session's page tensors for every received block (all layers present per block).
    /// Mirror of what the pull path does for un-received blocks.
    pub(crate) fn hydrate_session_from_pool(&mut self, id: u64) {
        let num_blocks = {
            let pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.num_blocks()
        };
        // Collect under the pool lock, then write into the session.
        let mut payload: Vec<(usize, usize, Vec<f32>, Vec<f32>)> = Vec::new();
        {
            let pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            for b in 0..num_blocks {
                if !pool.block_is_received(b) {
                    continue;
                }
                let mut layer = 0usize;
                while let Some(k) = pool.read_layer_keys(b, layer) {
                    match pool.read_layer_values(b, layer) {
                        Some(v) => payload.push((b, layer, k.to_vec(), v.to_vec())),
                        None => break,
                    }
                    layer += 1;
                }
            }
        }
        if payload.is_empty() {
            return;
        }
        if let Some(session) = self.sessions.get_mut(&id) {
            if let Some(kv) = session.kv_mut() {
                for (b, layer, k, v) in payload {
                    let _ = kv.write_layer_block(layer, b, &k, &v);
                }
            }
        }
    }

    pub fn finish_request(&mut self, id: u64) {
        if let Err(err) = self.emit_and_check_fastpath(id) {
            // Preserve non-panicking finish_request signature while surfacing strict-mode failure loudly.
            tracing::error!("{err}");
        }
        self.scheduler.finish(id);
        // Layer 1.5: release this request's radix-tree claims BEFORE the KV
        // rollback below — the tree's refcounts (+1 per seeded claim, +1 per
        // registered chunk) balance exactly one `remove_prefix` over the full
        // block table, after which unreferenced cached prefixes become
        // LRU-evictable again.
        let had_radix_claim = self.radix_seeded_blocks.contains_key(&id)
            || self.radix_registered_blocks.contains_key(&id);
        if self.radix_enabled && had_radix_claim {
            let blocks: Option<Vec<usize>> = self
                .sessions
                .get(&id)
                .and_then(|s| s.block_table().map(|t| t.to_vec()))
                .map(|t| t.iter().map(|&b| b as usize).collect());
            if let Some(blocks) = blocks {
                let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                pool.remove_prefix(&blocks);
            }
        }
        self.radix_seeded_blocks.remove(&id);
        self.radix_registered_blocks.remove(&id);
        if let Some(session) = self.sessions.get_mut(&id) {
            let _ = session.rollback_kv_to(0);
        }
        self.sessions.remove(&id);
        // P2-1: keep the per-model decode graph warm across requests. The old
        // behavior removed it here, forcing the next request to pay alloc +
        // capture + seed again (~170 ms of warm TTFT). Callers that unload a
        // model drop the whole engine instance, which drops the graph with it.
        self.last_outcomes.remove(&id);
        self.request_rng.remove(&id);
        self.request_model_ids.remove(&id);
        self.request_adapters.remove(&id);
        self.request_input_ids.remove(&id);
        self.prefill_progress.remove(&id);
        // WI-HYBRID Layer 2: the request→session mapping dies with the
        // request; the session-scoped slot + its LRU entry persist by design
        // (that IS the affinity).
        self.request_session.remove(&id);
        self.request_turn_boundaries.remove(&id);
        self.request_last_token.remove(&id);
        self.decode_graph_input_buffers.remove(&id);
        // Release the farm slot so the controller's load view stays honest.
        // The rank stays counted for a short cooldown (see `scythe_admission_decision`) so the NEXT admission still.
        if let Some(rank) = self.scythe_pin.remove(&id) {
            self.scythe_pin_cooldown
                .push((rank, std::time::Instant::now()));
        }
        // A cancelled request must not linger on the WI-SB2 VRAM waitlist.
        self.scythe_vram_waitlist.retain(|r| r.id != id);
    }
}

#[cfg(test)]
mod sampling_wiring_tests {
    use super::*;
    use grim_core::sampler::SamplingParams;

    #[test]
    fn enqueue_request_with_sampling_derives_greedy_from_temperature() {
        let mut engine = Engine::new(EngineConfig::default());
        let greedy_req = grim_scheduler::Request {
            id: 101,
            prompt_tokens: 4,
            max_new_tokens: 8,
            ..Default::default()
        };
        engine
            .enqueue_request_with_sampling(
                greedy_req,
                SamplingParams {
                    temperature: 0.0,
                    repeat_penalty: 1.15,
                    ..SamplingParams::default()
                },
            )
            .expect("enqueue greedy request");
        let s_greedy = engine.sessions.get(&101).expect("greedy session exists");
        assert!(
            s_greedy.sampling_greedy(),
            "temperature == 0.0 must derive sampling_greedy = true"
        );
        assert!((s_greedy.repeat_penalty() - 1.15).abs() < 1e-6);

        let sampled_req = grim_scheduler::Request {
            id: 102,
            prompt_tokens: 4,
            max_new_tokens: 8,
            ..Default::default()
        };
        let sp = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            ..SamplingParams::default()
        };
        engine
            .enqueue_request_with_sampling(sampled_req, sp)
            .expect("enqueue sampled request");
        let s_sampled = engine.sessions.get(&102).expect("sampled session exists");
        assert!(
            !s_sampled.sampling_greedy(),
            "temperature > 0.0 must derive sampling_greedy = false"
        );
        assert_eq!(s_sampled.sampling_params(), sp);
    }
}
