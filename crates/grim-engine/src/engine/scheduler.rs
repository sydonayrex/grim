//! Scheduler loops: prefill/decode drives, graph capture, bucket groups, step.

use crate::*;
use grim_models_transformer::DecodeGraphModel;

fn scheduler_graph_capture_enabled(
    device: &grim_tensor::Device,
    device_capture_enabled: bool,
) -> bool {
    matches!(device, grim_tensor::Device::Rocm(_)) && device_capture_enabled
}

/// Identity of a request's captured decode graph.
///
/// A captured graph bakes in the node set it recorded. The resolved LoRA
/// adapter set adds adapter segments and dispatched LoRA accumulates, and a
/// speculative strategy (MTP/nextn verify or a draft model) records draft and
/// verify nodes. Neither is visible in the request id, so both are folded
/// into the key: two steps that disagree on either must never replay each
/// other's graph. Adapter ids are order-insensitive (sorted, deduped).
fn graph_capture_identity(
    request_id: u64,
    model_id: &str,
    adapter_ids: &[u32],
    strategy: Strategy,
) -> String {
    let mut adapters = adapter_ids.to_vec();
    adapters.sort_unstable();
    adapters.dedup();
    format!("decode_req_{request_id}_{model_id}_a{adapters:?}_s{strategy:?}")
}

impl Engine {
    /// Capture identity for `request_id` served by `model_id`: the adapter
    /// set resolved for the request plus the model's speculative strategy.
    fn graph_capture_identity_for(&self, request_id: u64, model_id: &str) -> String {
        let adapter_ids = self
            .request_adapters
            .get(&request_id)
            .cloned()
            .unwrap_or_default();
        let strategy = self
            .models
            .get(model_id)
            .map(|m| m.model.strategy())
            .unwrap_or(Strategy::Plain);
        graph_capture_identity(request_id, model_id, &adapter_ids, strategy)
    }

    /// Run one engine iteration. For each scheduled prefill or decode request,
    /// drive the speculative wrapper against the request's session and capture per-request outcomes.
    pub fn tick(&mut self) -> Result<grim_scheduler::SchedulerOutput> {
        let tick_start = Instant::now();

        // Background capability profiler tick check (~100ms cadence)
        if let Some(ref profiler) = self.capability_profiler {
            if profiler.age() >= Duration::from_millis(100) {
                profiler.tick();
                // WI-INF2: pull the (possibly bumped) capability epoch into the placement cache.
                // This is the existing mode-B staleness path - `sync_epoch` clears the fast slots so the.
                if let Some(ref mut ctrl) = self.scythe_ctrl {
                    ctrl.cache.sync_epoch(grim_backend_rocm::current_epoch());
                }
            }
        }

        // WI-SB2: give parked requests a chance to place before this pass's
        // admission, so freed VRAM is picked up in the same tick.
        self.retry_scythe_vram_waitlist();

        // Disagg failover (§5.6): refresh the effective role each tick from observed peer heartbeats.
        // A silent peer fails the node over to colocated execution, which gates the remote KV.
        {
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            self.disagg_evaluate_failover(now_ms);
        }

        let output = self.scheduler.schedule();
        let schedule_elapsed = tick_start.elapsed();

        // Run prefill, then decode in a single deterministic pass - for §5.3 correctness, prefills share block pool and decode uses the KV they just wrote.
        // We process them in the order the scheduler produced them so a paused predicate is.
        let prefill = output.prefill_ids.clone();
        let had_prefill = !prefill.is_empty();
        let mut prefill_elapsed = Duration::ZERO;
        let mut prefill_tokens_in_tick = 0usize;
        for id in prefill {
            if self.scheduler.is_paused(id) {
                continue;
            }
            let pf_start = Instant::now();
            let n_prefilled = self.drive_prefill(id)?;
            prefill_tokens_in_tick += n_prefilled;
            prefill_elapsed += pf_start.elapsed();
        }
        let mut decode_elapsed = Duration::ZERO;
        let mut total_accepted = 0usize;
        let mut decode_count = 0usize;

        // Process active decode steps across all scheduled requests via step_batch (WI-X1)
        let mut decode_items = Vec::new();
        for &id in &output.decode_ids {
            if !self.scheduler.is_paused(id) {
                if let Some((model_id, _)) = self.model_for_request(id) {
                    let start_pos = self.sessions.get(&id).map(|s| s.current_pos()).unwrap_or(0);
                    let next_token = self
                        .request_last_token
                        .get(&id)
                        .copied()
                        .unwrap_or(start_pos as u32);
                    let ids = grim_backend_cpu::cpu_tensor(
                        vec![next_token as f32],
                        grim_tensor::Shape::new(vec![1]),
                    );
                    let positions = grim_backend_cpu::cpu_tensor(
                        vec![start_pos as f32],
                        grim_tensor::Shape::new(vec![1]),
                    );
                    decode_items.push((id, model_id.to_string(), ids, positions));
                }
            }
        }

        if !decode_items.is_empty() {
            let dec_start = Instant::now();
            let batch_refs: Vec<(u64, &str, &grim_tensor::Tensor, &grim_tensor::Tensor)> =
                decode_items
                    .iter()
                    .map(|(id, m, ids, pos)| (*id, m.as_str(), ids, pos))
                    .collect();
            let batch_results = self.step_batch(&batch_refs)?;
            decode_count = batch_results.len();
            for (id, outcome) in batch_results {
                total_accepted += outcome.accepted_tokens;
                self.last_outcomes.insert(id, outcome);
            }
            decode_elapsed = dec_start.elapsed();
        }

        // MIN-4: Record actual forward-pass wall time, not schedule time.
        // TTFT = time to first token (prefill), ITL = inter-token latency (decode).
        let ttft_ms = prefill_elapsed.as_secs_f64() * 1000.0;
        if had_prefill {
            self.last_ttft_ms = Some(ttft_ms);
        }
        let itl_ms = if decode_count > 0 {
            let itl = decode_elapsed.as_secs_f64() * 1000.0 / decode_count as f64;
            self.last_itl_ms = Some(itl);
            itl
        } else {
            0.0
        };
        self.self_tuning_controller.record_ttft(ttft_ms);
        self.self_tuning_controller.record_itl(itl_ms);

        // MIN-3: Apply ALL tuned params, not just max_batched_tokens and
        // chunked_prefill_size.
        let tuned_params = self.self_tuning_controller.tune_all();
        self.scheduler.max_batched_tokens = tuned_params.max_batched_tokens;
        self.scheduler.chunked_prefill_size = tuned_params.chunked_prefill_size;
        // Speculative block length and KV compression bit width are stored
        // on the engine for the speculative wrapper to pick up at decode time.
        self.tuned_speculative_block_len = tuned_params.speculative_block_len;
        self.tuned_kv_compression_bit_width = tuned_params.kv_compression_bit_width;

        // Accumulate prefill tokens and update prefill tokens/sec EMA
        if prefill_tokens_in_tick > 0 && prefill_elapsed.as_secs_f32() > 0.0 {
            let inst_prefill_tps = (prefill_tokens_in_tick as f32) / prefill_elapsed.as_secs_f32();
            if self.prefill_tokens_per_sec_ema == 0.0 {
                self.prefill_tokens_per_sec_ema = inst_prefill_tps;
            } else {
                self.prefill_tokens_per_sec_ema =
                    0.7 * self.prefill_tokens_per_sec_ema + 0.3 * inst_prefill_tps;
            }
            self.total_tokens_prefilled += prefill_tokens_in_tick as u64;
        } else if prefill_tokens_in_tick > 0 {
            self.total_tokens_prefilled += prefill_tokens_in_tick as u64;
        }

        // WI-E2: accumulate accepted tokens for the acceptance-rate metric.
        self.accepted_tokens_total += total_accepted as u64;
        let _ = (schedule_elapsed, total_accepted);
        let tick_elapsed = tick_start.elapsed();
        if total_accepted > 0 && tick_elapsed.as_secs_f32() > 0.0 {
            let inst_tps = (total_accepted as f32) / tick_elapsed.as_secs_f32();
            if self.tokens_per_sec_ema == 0.0 {
                self.tokens_per_sec_ema = inst_tps;
            } else {
                self.tokens_per_sec_ema = 0.7 * self.tokens_per_sec_ema + 0.3 * inst_tps;
            }
            self.total_tokens_generated += total_accepted as u64;
        }
        Ok(output)
    }

    /// WI-M2 drift watch (gguf_multigpu_context_plan.md): hold the process-wide prefill latch up for the duration of the pass.
    /// While it is set, ANY HIP context switch to a non-zero device on any thread.
    /// Returns the number of newly prefilled prompt tokens processed in this pass.
    pub(crate) fn drive_prefill(&mut self, id: u64) -> Result<usize> {
        grim_backend_rocm::set_prefill_in_flight(true);
        let outcome = self.drive_prefill_inner(id);
        grim_backend_rocm::set_prefill_in_flight(false);
        // Task 6.2: a completed prefill is a successful GPU step - arm the
        // watchdog so any later stall trips the banner + exit 101. Only ROCm
        // work can stall the ROCm watchdog, so a CPU request neither arms it
        // nor disarms it while another ROCm model is loaded.
        if outcome.is_ok() {
            self.update_rocm_watchdog(id);
        }
        outcome
    }

    /// True when the request's model lives on a ROCm device.
    fn request_device_is_rocm(&self, id: u64) -> bool {
        self.model_for_request(id)
            .and_then(|(mid, _)| self.models.get(&mid).map(|m| m.device.is_rocm()))
            .unwrap_or(false)
    }

    /// True when any loaded model lives on a ROCm device. The watchdog flag is
    /// process-global, so it stays armed while such a model exists.
    fn any_rocm_model(&self) -> bool {
        self.models.values().any(|m| m.device.is_rocm())
    }

    /// Arm the ROCm watchdog after ROCm work; disarm it only when no ROCm
    /// model is loaded at all (a CPU step must not blind a ROCm run).
    fn update_rocm_watchdog(&self, id: u64) {
        if self.request_device_is_rocm(id) {
            grim_backend_rocm::arm_rocm_watchdog();
        } else if !self.any_rocm_model() {
            grim_backend_rocm::disarm_rocm_watchdog();
        }
    }

    /// Identity of the disk-prefix tier for a request: `(model_fingerprint,
    /// env_hash)`.
    ///
    /// The model fingerprint is content-derived when the model file resolves
    /// (path + size + mtime + leading bytes) and always mixes the model's
    /// declared config identity - never the bare model-id string. The env hash
    /// mixes the real runtime choices (payload dtype, paged attention, drafter,
    /// config identity, `GRIM_*` environment) instead of constants.
    fn disk_prefix_identity(&self, id: u64) -> Option<(u64, u64)> {
        let model_id = self.request_model_ids.get(&id)?;
        let model = self.models.get(model_id)?;
        let path = grim_core::catalog::resolve_model_path(model_id);
        let cfg = model.config.as_ref();
        let mut config_identity = format!(
            "{}:{:?}:{}:{:?}",
            cfg.name(),
            cfg.modality(),
            cfg.context_length(),
            model.device,
        );
        if let Some(hp) = model.arch_hyperparams.as_ref() {
            config_identity.push_str(&format!(
                ":{:?}:{}:{}:{}:{}:{}",
                hp.architecture,
                hp.num_layers,
                hp.num_heads,
                hp.num_kv_heads,
                hp.head_dim,
                hp.vocab_size,
            ));
        }
        let model_fp =
            grim_memory::prefix_store::model_identity_fingerprint(path.as_deref(), &config_identity);
        let paged = self
            .sessions
            .get(&id)
            .map(|s| s.has_paged_kv())
            .unwrap_or(false);
        let has_draft = model.model.strategy() != Strategy::Plain;
        let env_hash = grim_memory::ModelEnvFingerprint::compute(
            path.as_deref(),
            grim_memory::PrefixKvDtype::F32,
            paged as u32,
            has_draft,
            &config_identity,
        );
        Some((model_fp, env_hash))
    }

    /// Geometry a disk checkpoint must match before it is installed into this
    /// request's session. Unknown shape fields stay `None` (unchecked) rather
    /// than guessed.
    fn disk_prefix_expectation(
        &self,
        id: u64,
        prompt_len: usize,
    ) -> grim_memory::prefix_store::PrefixLoadExpectation {
        let hp = self
            .model_for_request(id)
            .and_then(|(mid, _)| self.models.get(&mid))
            .and_then(|m| m.arch_hyperparams.as_ref());
        let mut expect = grim_memory::prefix_store::PrefixLoadExpectation::new(grim_memory::PrefixKvDtype::F32);
        expect.page_size = Some(grim_memory::BLOCK_SIZE as u32);
        expect.max_prefix_tokens = Some(prompt_len);
        if let Some(hp) = hp {
            expect.num_layers = Some(hp.num_layers as u32);
            expect.stride = Some((hp.num_kv_heads * hp.head_dim) as u32);
        } else {
            expect.stride = Some((self.config.num_kv_heads * self.config.head_dim) as u32);
        }
        expect
    }

    /// Load a disk checkpoint and install it into the request's session.
    /// Returns the number of block-aligned tokens restored, or 0 when nothing
    /// was installed (load miss, mismatch, or install failure) - in which case
    /// the caller must NOT skip any prefill.
    fn try_restore_disk_prefix(&mut self, id: u64, full_input: &[u32]) -> usize {
        let Some((model_fp, env_hash)) = self.disk_prefix_identity(id) else {
            return 0;
        };
        let Some(store) = self.disk_prefix_store.as_ref() else {
            return 0;
        };
        let tok_hash = grim_memory::hash_tokens_u64(full_input);
        let expect = self.disk_prefix_expectation(id, full_input.len());
        // One exact-hash checkpoint first; a continuation that only shares a
        // prefix falls back to the content-addressed block chain.
        let loaded = match store.load_v3(model_fp, env_hash, tok_hash, &expect) {
            Ok(ckpt) => ckpt,
            Err(e) => {
                log::warn!("[grim-engine] req {id} disk-prefix load failed: {e}");
                None
            }
        };
        let chain = if loaded.is_none() {
            let hashes = grim_memory::prefix_store::cumulative_block_hashes(
                full_input,
                grim_memory::BLOCK_SIZE,
            );
            match store.load_chain(model_fp, env_hash, &hashes, &expect) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("[grim-engine] req {id} disk-prefix chain load failed: {e}");
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        if loaded.is_none() && chain.is_empty() {
            return 0;
        }
        // Leave at least one prompt token unprefilled: the first decode
        // token's logits come from the last prefill pass.
        let cap = full_input.len().saturating_sub(1);
        let pool = self.block_pool.clone();
        let Some(session) = self.sessions.get_mut(&id) else {
            return 0;
        };
        let restored = {
            let Some(kv) = session.kv_mut() else {
                return 0;
            };
            // The model hydrates its private KV arena itself at first forward
            // (Qwen35 explicitly); other models hydrate lazily on append.
            let installed = match loaded {
                Some(ckpt) => grim_memory::prefix_store::install_prefix_kv(
                    &ckpt, kv, &pool, &[], cap,
                ),
                None => grim_memory::prefix_store::install_block_chain(
                    &chain, kv, &pool, &[], cap,
                ),
            };
            match installed {
                Ok(n) => n,
                Err(e) => {
                    log::warn!("[grim-engine] req {id} disk-prefix install failed: {e}");
                    0
                }
            }
        };
        // The install published the block table; the session position must
        // agree before the next chunk is prefilled at `[restored..target)`.
        if restored > 0 {
            session.advance_pos(restored);
        }
        restored
    }

    pub(crate) fn drive_prefill_inner(&mut self, id: u64) -> Result<usize> {
        tracing::debug!(
            "[pin-dbg] prefill req {id} session_recorded={}",
            self.request_session.contains_key(&id)
        );
        // Chunked prefill (F9 follow-on): the scheduler may carry several running copies of `id` (one per
        // pass, each with the cumulative consumed count), so take the LATEST bound, not the first copy's.
        let mut prompt_tokens = None;
        let mut consumed_tokens = 0usize;
        // T2.4: text provenance + the alignment admission applied to it, read
        // from the same running copies so registration indexes them correctly.
        let mut token_bytes: Option<grim_scheduler::TokenBytes> = None;
        let mut text_alignment: Option<grim_scheduler::TextAlignment> = None;
        for r in self.scheduler.running.iter().filter(|r| r.id == id) {
            prompt_tokens = Some(r.prompt_tokens);
            consumed_tokens = consumed_tokens.max(r.consumed_tokens);
            if r.token_bytes.is_some() {
                token_bytes = r.token_bytes.clone();
            }
            if r.text_alignment.is_some() {
                text_alignment = r.text_alignment;
            }
        }
        let prompt_tokens = match prompt_tokens {
            Some(p) => p,
            None => return Ok(0),
        };
        if prompt_tokens == 0 {
            return Ok(0);
        }
        // Only the tokens the scheduler has budgeted but the engine has not yet prefilled run through the model.
        // Everything else (radix matching, KV registration, disagg handoff) still sees the full prompt below.
        let already0 = self.prefill_progress.get(&id).copied().unwrap_or(0);
        let target = consumed_tokens.min(prompt_tokens);
        // Build the full input_ids tensor: use real token IDs if provided,
        // otherwise fall back to synthetic position indices (0..prompt_tokens) for backward compatibility.
        let full_input: Vec<u32> = self
            .request_input_ids
            .get(&id)
            .cloned()
            .filter(|v| !v.is_empty() && v.len() == prompt_tokens)
            .unwrap_or_else(|| (0..prompt_tokens as u32).collect());
        let has_real_ids = self
            .request_input_ids
            .get(&id)
            .filter(|v| !v.is_empty() && v.len() == prompt_tokens)
            .is_some();

        // Layer 1.5 (session-continuity design): CONSUME the radix prefix
        // cache — it was registration-only before this and `seed_prefix` had
        // no callers. On the FIRST prefill pass of a request with real token
        // ids, claim matched prefix blocks (tree refcount +1), seed + hydrate
        // the session's paged KV from the shared pool, and start the prefill
        // cursor past the matched tokens.
        // WS-3b: divergence-signature learning (strictly scoped to `Some(session)`),
        // LoRA disk-prefix bypass accounting, and conversation checkpoint lookup.
        // Tokens a disk-prefix install actually restored into the session; only
        // a successful install may produce a prefill skip.
        let mut disk_restored_tokens = 0usize;
        if already0 == 0 && has_real_ids && !full_input.is_empty() {
            if let Some(&sess_hash) = self.request_session.get(&id) {
                if let Some(prev) = self.last_session_prompt.get(&sess_hash) {
                    self.divergence_sigs.observe_prompt_pair(prev, &full_input);
                }
                let splits = self.divergence_sigs.find_split_points(&full_input);
                if !splits.is_empty() {
                    self.sig_splits += splits.len() as u64;
                }
                self.last_session_prompt.insert(sess_hash, full_input.clone());
            }
            let has_lora = self
                .request_adapters
                .get(&id)
                .map_or(false, |a| !a.is_empty());
            let mut ckpt_skip_tokens = 0usize;
            if has_lora {
                self.disk_prefix_lora_bypasses += 1;
            } else {
                let mut ckpt_hit = false;
                if let Some(restored) = self
                    .conversation_ckpts
                    .restore_if_prefix_matches(&full_input)
                {
                    ckpt_hit = true;
                    ckpt_skip_tokens = restored.key.len();
                }
                if !ckpt_hit && self.disk_prefix_store.is_some() {
                    if self.model_uses_hybrid_kv(id) {
                        // Recurrent/conv state has no disk representation in
                        // this tier; restoring KV alone would silently corrupt
                        // the recurrence. Skip the tier explicitly instead.
                        log::info!(
                            "[grim-engine] req {id} disk-prefix tier skipped: hybrid model (recurrent state not persisted)"
                        );
                    } else {
                        disk_restored_tokens = self.try_restore_disk_prefix(id, &full_input);
                        ckpt_hit = disk_restored_tokens > 0;
                    }
                }
                if ckpt_hit {
                    self.conv_ckpt_hits += 1;
                }
            }
            if disk_restored_tokens > 0 {
                // The install published the block table and advanced the
                // session position; the skip is exactly what it restored.
                self.prefill_progress.insert(id, disk_restored_tokens);
                self.disk_prefix_hits += 1;
                log::info!(
                    "[grim-engine] req {id} disk-prefix resume: restored {disk_restored_tokens} of {} prompt tokens",
                    full_input.len()
                );
            } else if ckpt_skip_tokens >= grim_memory::BLOCK_SIZE
                && !self.model_uses_hybrid_kv(id)
            {
                let cap = full_input.len().saturating_sub(1);
                let aligned = ckpt_skip_tokens.min(cap);
                let aligned = aligned - (aligned % grim_memory::BLOCK_SIZE);
                if aligned > 0 {
                    self.prefill_progress.insert(id, aligned);
                }
            }
        }

        let mut already = already0.max(disk_restored_tokens);
        if self.radix_enabled
            && already0 == 0
            && disk_restored_tokens == 0
            && has_real_ids
            && !full_input.is_empty()
        {
            let (matched_blocks, matched_tokens, promoted) = {
                let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                // ponytail: match_prefix_promoting = match + LRU-promote in one call,
                // so a hit doesn't simultaneously make itself eviction-eligible.
                pool.match_prefix_promoting(&full_input)
            };
            self.radix_lookups += 1;
            // Seeding is only sound when (a) the model keeps all its state in
            // the paged KV pages (hybrid models with recurrent/conv state are
            // excluded via model_uses_hybrid_kv, unless T2 found a matching
            // recurrent checkpoint) and (b) at least one block remains to
            // prefill — the first decode token's logits come from the last
            // prefill pass. The skip is block-aligned: `matched_tokens` is a
            // multiple of BLOCK_SIZE.
            let skip_cap = full_input.len().saturating_sub(1);
            let skip_tokens = {
                let raw = matched_tokens.min(skip_cap);
                raw - (raw % grim_memory::BLOCK_SIZE)
            };
            let hybrid = self.model_uses_hybrid_kv(id);

            // T2: a hybrid model may consume the seed only when a recurrent
            // checkpoint exists at EXACTLY the depth being seeded. The lookup
            // is on the deepest block that would be seeded — a checkpoint on a
            // shallower node would restore state at the wrong depth while the
            // KV is seeded deeper, silently corrupting the recurrence.
            let mut hybrid_snapshot: Option<grim_memory::SharedSessionSnapshot> = None;
            if hybrid && self.hybrid_prefix_enabled && skip_tokens >= grim_memory::BLOCK_SIZE {
                let deepest = matched_blocks
                    .get(skip_tokens / grim_memory::BLOCK_SIZE - 1)
                    .copied();
                if let Some(block_id) = deepest {
                    let checkpoint = {
                        let mut pool =
                            self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                        pool.checkpoint_for_block(block_id)
                    };
                    if let Some(cp) = checkpoint {
                        debug_assert_eq!(
                            cp.token_offset % grim_memory::BLOCK_SIZE,
                            0,
                            "hybrid recurrent checkpoint must sit on a prefill chunk boundary"
                        );
                        if cp.token_offset == skip_tokens {
                            if let Some(snap) = cp.session_snapshot.clone() {
                                log::info!(
                                    "[grim-engine] req {id} T2 recurrent checkpoint hit: \
                                     block={block_id} depth={}",
                                    cp.token_offset,
                                );
                                hybrid_snapshot = Some(snap);
                            }
                        }
                    }
                }
            }

            let seed_ok = skip_tokens >= grim_memory::BLOCK_SIZE
                && (!hybrid || hybrid_snapshot.is_some());
            if seed_ok {
                debug_assert!(
                    !hybrid || hybrid_snapshot.is_some(),
                    "never seed hybrid KV without the matching recurrent fold"
                );
                let seed_blocks = &matched_blocks[..skip_tokens / grim_memory::BLOCK_SIZE];
                // Claim the matched nodes for the lifetime of this request.
                {
                    let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                    pool.insert_prefix(&full_input[..skip_tokens], seed_blocks);
                }
                if let Some(session) = self.sessions.get_mut(&id) {
                    // T2: restore the recurrent state BEFORE seeding the KV.
                    // The restore sets the session position to the checkpoint
                    // depth; `seed_prefix` then makes `committed_tokens`
                    // agree, so no `advance_pos` is needed on this path.
                    let had_hybrid_snapshot = hybrid_snapshot.is_some();
                    if let Some(snap) = hybrid_snapshot {
                        let guard = snap.lock().unwrap_or_else(|e| e.into_inner());
                        // `guard` is `MutexGuard<Box<dyn Any + Send>>`; deref
                        // twice so the `&dyn Any` the session receives points at
                        // the inner snapshot, not at the `Box` (whose `Any`
                        // impl would downcast to the box, never the snapshot).
                        session.restore_recurrent_state_ref(&**guard)?;
                    }
                    // `seed_prefix` refcounts the blocks and wires the block
                    // table; the pool's K/V bytes are staged lazily per layer
                    // on the session's first appends, when the model's real
                    // stride is known (the arena-bridge problem is unsolvable
                    // at engine level because EngineConfig kv geometry may
                    // differ from the registered model's).
                    if let Some(kv) = session.kv_mut() {
                        kv.seed_prefix(seed_blocks);
                    }
                    if !had_hybrid_snapshot {
                        session.advance_pos(skip_tokens);
                    }
                    self.prefill_progress.insert(id, skip_tokens);
                    self.radix_seeded_blocks.insert(id, seed_blocks.len());
                    self.radix_hit_requests += 1;
                    self.radix_hit_tokens += skip_tokens as u64;
                    already = skip_tokens;
                    log::info!(
                        "[grim-engine] req {id} radix hit+reuse: skipping {} of {} prompt tokens ({} blocks, promoted={})",
                        skip_tokens,
                        full_input.len(),
                        seed_blocks.len(),
                        promoted,
                    );
                }
            } else if matched_tokens > 0 {
                // Task 10.7: CacheBlend non-prefix chunk matching
                // When prefix match cannot be consumed, check if CacheBlend can stitch
                // reusable non-prefix chunk segments
                let chunk_size = 64usize;
                if full_input.len() >= chunk_size * 2 {
                    let blend_engine = crate::cache_blend::CacheBlendEngine::new(chunk_size);
                    let n_chunks = full_input.len() / chunk_size;
                    let hashes: Vec<u64> = (0..n_chunks)
                        .map(|i| {
                            use std::hash::{Hash, Hasher};
                            let mut hasher = std::collections::hash_map::DefaultHasher::new();
                            full_input[i * chunk_size..(i + 1) * chunk_size].hash(&mut hasher);
                            hasher.finish()
                        })
                        .collect();
                    let layout = blend_engine.plan_stitched_prompt(&hashes, chunk_size, |_h| None);
                    if layout.cached_token_count > 0 {
                        log::info!(
                            "[grim-engine] req {id} cache-blend non-prefix layout planned: {} tokens reusable",
                            layout.cached_token_count
                        );
                    }
                }
                log::info!(
                    "[grim-engine] req {id} radix match not consumed ({}/{} tokens; skip_tokens={}, hybrid={}, promoted={})",
                    matched_tokens,
                    full_input.len(),
                    skip_tokens,
                    self.model_uses_hybrid_kv(id),
                    promoted,
                );
            }
        }
        if target <= already {
            return Ok(0); // this pass budgeted no new prompt tokens
        }

        // The chunk actually prefilled this pass: tokens [already, target) with their true positions.
        // Models place KV by sequential append, so the session position after this call equals `target`.
        let chunk: Vec<u32> = full_input[already..target].to_vec();
        let chunk_len = chunk.len();
        let ids = grim_backend_cpu::cpu_tensor(
            chunk.iter().map(|&t| t as f32).collect::<Vec<f32>>(),
            grim_tensor::Shape::new(vec![chunk_len]),
        );
        let positions = grim_backend_cpu::cpu_tensor(
            (already..target).map(|t| t as f32).collect::<Vec<f32>>(),
            grim_tensor::Shape::new(vec![chunk_len]),
        );
        if let Some((model_id, _)) = self.model_for_request(id) {
            let model_id = model_id.to_string();
            let is_terminal_chunk = target >= prompt_tokens;
            if let Some(session) = self.sessions.get_mut(&id) {
                session.set_skip_output_projection(!is_terminal_chunk);
                if let Some(g) = self.decode_graphs.get(&model_id) {
                    if let Some(model) = self.models.get(&model_id) {
                        let inner_any = grim_core::Model::as_any(model.model.inner_target());
                        if let Some(gm) = inner_any.downcast_ref::<grim_models_transformer::Qwen35>() {
                            let _ = gm.attach_decode_graph_arenas(session.as_mut(), &g.buffers);
                        } else if let Some(gm) = inner_any.downcast_ref::<grim_models_transformer::Lfm2>() {
                            let _ = gm.attach_decode_graph_arenas(session.as_mut(), &g.buffers);
                        }
                    }
                }
            }
            let forward_res = self.drive_forward(&model_id, id, &ids, &positions);
            if let Some(session) = self.sessions.get_mut(&id) {
                session.set_skip_output_projection(false);
            }
            let outcome = forward_res?;
            // Record progress only after the forward succeeded — a failed
            // pass must retry the same chunk, not skip it.
            self.prefill_progress.insert(id, target);
            // `current_pos` is owned by the model/session - the underlying forward already advanced it via `session.advance_pos(seq_len)`.
            // The engine does *not* double-count.
            self.last_outcomes.insert(id, outcome);

            // Radix prefix cache: register computed KV blocks and semantic state anchors.
            // Only blocks beyond (seeded + previously registered) are inserted —
            // re-inserting matched/already-registered nodes would double their
            // tree refcount and leak their eviction eligibility (Layer 1.5).
            if self.radix_enabled && !full_input.is_empty() {
                let skip_blocks = self.radix_seeded_blocks.get(&id).copied().unwrap_or(0)
                    + self.radix_registered_blocks.get(&id).copied().unwrap_or(0);
                if let Some(session) = self.sessions.get(&id) {
                    if let Some(block_table) = session.block_table() {
                        if block_table.len() > skip_blocks {
                            let usize_blocks: Vec<usize> =
                                block_table.iter().map(|&b| b as usize).collect();
                            let registered_now = usize_blocks.len() - skip_blocks;
                            // T2: snapshot the recurrent state at this pass's
                            // completion depth so a later request matching the
                            // prefix can restore it instead of re-prefilling.
                            // Only a block-aligned depth is stored — the KV seed
                            // on admission is block-aligned, so a partial-block
                            // checkpoint could never be paired with it.
                            let cadence_chunks: usize = match std::env::var(
                                "GRIM_SNAPSHOT_CHUNK_CADENCE",
                            )
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            {
                                Some(v) => v.max(1),
                                None => {
                                    // Budget-derived cadence: how many
                                    // snapshots the checkpoint pool's byte
                                    // budget can hold decides their spacing;
                                    // the historical 4 chunks is only the
                                    // fallback before anything is observed.
                                    let guard = self
                                        .block_pool
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    let derived = guard
                                        .recurrent_checkpoints
                                        .suggested_cadence_chunks(full_input.len(), 2048);
                                    drop(guard);
                                    // Budget pressure may only make snapshots
                                    // LESS frequent than the historical 4
                                    // chunks: a denser cadence is a latency
                                    // question that needs its own gate, and
                                    // none has been measured yet.
                                    derived.unwrap_or(4).max(4)
                                }
                            };
                            let at_end = target >= full_input.len();
                            let on_cadence = at_end
                                || full_input.len() <= 2048
                                || (target % (cadence_chunks * 2048) == 0);
                            let snapshot = if self.hybrid_prefix_enabled
                                && self.model_uses_hybrid_kv(id)
                                && target > 0
                                && target % grim_memory::BLOCK_SIZE == 0
                                && on_cadence
                            {
                                session.snapshot_recurrent_state().ok().flatten()
                            } else {
                                None
                            };
                            let mut pool =
                                self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                            if snapshot.is_some() {
                                pool.insert_prefix_with_session_snapshot_at(
                                    &full_input,
                                    &usize_blocks,
                                    target,
                                    snapshot,
                                    skip_blocks,
                                );
                            } else {
                                pool.insert_prefix_with_recurrent_state_at(
                                    &full_input,
                                    &usize_blocks,
                                    Vec::new(),
                                    skip_blocks,
                                );
                            }
                            // T2.4: record the exact text of the blocks this
                            // pass registered so a later re-tokenized prompt
                            // can match them by text. Opt-in only.
                            if crate::engine::requests::textmatch_enabled() {
                                if let Some(tb) = token_bytes.as_ref() {
                                    // Blocks inside the cached head keep the
                                    // cached ids' text, which this request does
                                    // not know: never record them (a wrong text
                                    // would poison the text index).
                                    let first = skip_blocks.max(
                                        text_alignment.map_or(0, |a| {
                                            a.cached_tokens.div_ceil(grim_memory::BLOCK_SIZE)
                                        }),
                                    );
                                    if first < usize_blocks.len() {
                                        let decoded = decoded_blocks_for_registration(
                                            &full_input,
                                            tb,
                                            text_alignment,
                                            skip_blocks,
                                            usize_blocks.len(),
                                        );
                                        pool.record_prefix_decoded(
                                            &full_input,
                                            first,
                                            &usize_blocks[first..],
                                            &decoded[first - skip_blocks..],
                                        );
                                    }
                                }
                            }
                            self.radix_registered_blocks
                                .insert(id, skip_blocks + registered_now);
                        }
                    }
                }
            }

            // HW-1: persist conversation checkpoints at turn boundaries (MsgStart) and
            // learned divergence-signature splits (Signature), plus DiskPrefixStore when
            // no LoRA adapter is active.
            let has_lora = self
                .request_adapters
                .get(&id)
                .map_or(false, |a| !a.is_empty());
            if !has_lora && has_real_ids && !full_input.is_empty() {
                let kv_block_ids: Vec<grim_memory::BlockId> = self
                    .sessions
                    .get(&id)
                    .and_then(|s| s.block_table())
                    .map(|t| t.iter().map(|&b| b as grim_memory::BlockId).collect())
                    .unwrap_or_default();
                if let Some(boundaries) = self.request_turn_boundaries.get(&id).cloned() {
                    for b in boundaries {
                        if b > 0 && b <= full_input.len() {
                            self.conversation_ckpts.save_with_kind(
                                full_input[..b].to_vec(),
                                Vec::new(),
                                kv_block_ids.clone(),
                                grim_memory::CheckpointKind::MsgStart,
                            );
                        }
                    }
                }
                let sig_splits = self.divergence_sigs.find_split_points(&full_input);
                for s in sig_splits {
                    if s > 0 && s <= full_input.len() {
                        self.conversation_ckpts.save_with_kind(
                            full_input[..s].to_vec(),
                            Vec::new(),
                            kv_block_ids.clone(),
                            grim_memory::CheckpointKind::Signature,
                        );
                    }
                }
                self.conversation_ckpts.save_with_kind(
                    full_input.clone(),
                    Vec::new(),
                    kv_block_ids,
                    grim_memory::CheckpointKind::MsgStart,
                );
                // Persist only once the prompt is fully prefilled: a partial
                // chunk has no complete block table and must never be saved
                // as a resumable prefix.
                if is_terminal_chunk && self.disk_prefix_store.is_some() {
                    if self.model_uses_hybrid_kv(id) {
                        log::info!(
                            "[grim-engine] req {id} disk-prefix save skipped: hybrid model (recurrent state not persisted)"
                        );
                    } else if let Some((model_fp, env_hash)) = self.disk_prefix_identity(id) {
                        let store = self.disk_prefix_store.as_ref().expect("checked above");
                        let hashes = grim_memory::prefix_store::cumulative_block_hashes(
                            &full_input,
                            grim_memory::BLOCK_SIZE,
                        );
                        // ONE copy out of the session: each missing block is
                        // captured once and the same records feed both the
                        // chain and (in the background) the exact checkpoint.
                        let mut chain = Vec::new();
                        if let Some(session) = self.sessions.get(&id) {
                            if let (Some(kv), Some(table)) =
                                (session.kv_cache(), session.block_table())
                            {
                                for (b, &h) in hashes.iter().enumerate() {
                                    if b >= table.len()
                                        || store.has_block(model_fp, env_hash, h)
                                    {
                                        continue;
                                    }
                                    if let Some(rec) =
                                        grim_memory::prefix_store::PrefixBlockRecord::from_kv_block(
                                            kv,
                                            table[b] as usize,
                                            grim_memory::BLOCK_SIZE,
                                            kv.num_layers(),
                                            grim_memory::BLOCK_SIZE as u32,
                                        )
                                    {
                                        chain.push((h, rec));
                                    }
                                }
                            }
                        }
                        // The exact full-prompt checkpoint is written only the
                        // first time this prefix family is seen; afterwards the
                        // chain covers it and rewriting it every turn would
                        // negate the continuation savings.
                        let exact = if !hashes.is_empty()
                            && chain.len() == hashes.len()
                            && store.should_write_exact(model_fp, env_hash, &hashes)
                        {
                            Some(grim_memory::prefix_store::ExactFromChain {
                                token_hash: grim_memory::hash_tokens_u64(&full_input),
                                prefix_len: full_input.len(),
                                tail_valid_tokens: (full_input.len()
                                    % grim_memory::BLOCK_SIZE)
                                    as u32,
                            })
                        } else {
                            None
                        };
                        if !chain.is_empty() {
                            let outcome = store.save_chain_async(
                                model_fp, env_hash, exact, chain,
                            );
                            if !outcome.accepted() {
                                log::info!(
                                    "[grim-engine] req {id} disk-prefix save dropped: {outcome:?}"
                                );
                            }
                        }
                    }
                }
            }

            // Disaggregation handoff: if disagg_router is configured for Prefill role, stream real KV blocks generated during prefill over the network to the decode node.
            // Failover gate (§5.6): once the orchestrator fails this node over to Colocated (decode peer silent.
            if let Some(router) = &self.config.disagg_router {
                if router.pool_role == grim_disagg::PoolRole::Prefill
                    && self.disagg_effective_role() == grim_disagg::PoolRole::Prefill
                {
                    // The pool is shared across concurrent requests, so the handoff must carry only
                    // this request's physical blocks - a full-pool scan would leak other requests' KV cache.
                    let block_ids: Vec<usize> = self
                        .sessions
                        .get(&id)
                        .and_then(|s| s.block_table())
                        .map(|t| t.iter().map(|&b| b as usize).collect())
                        .unwrap_or_default();
                    if !block_ids.is_empty() {
                        if let Some(session) = self.sessions.get(&id) {
                            if let Some(kv) = session.kv_cache() {
                                let num_layers = kv.num_layers();
                                for layer in 0..num_layers {
                                    for &b_id in &block_ids {
                                        if let Some((k_slice, v_slice)) =
                                            kv.layer_block_slice(layer, b_id)
                                        {
                                            // Carry the block's valid token count on the wire;
                                            // a partially-filled tail block must not arrive marked as full.
                                            let num_tokens = kv
                                                .block_num_tokens(b_id)
                                                .unwrap_or(0)
                                                .min(k_slice.len());
                                            if let Err(e) = router.send_layer_block_remote(
                                                b_id,
                                                layer as u32,
                                                k_slice,
                                                v_slice,
                                                num_tokens,
                                            ) {
                                                log::warn!(
                                                    "[grim-engine] Disagg prefill KV transfer failed for req {id}, layer {layer}, block {b_id}: {e}"
                                                );
                                            } else {
                                                // A landed transfer proves the decode peer is alive (§5.6).
                                                self.disagg_record_peer_heartbeat(
                                                    grim_disagg::PoolRole::Decode,
                                                    std::time::SystemTime::now()
                                                        .duration_since(std::time::UNIX_EPOCH)
                                                        .map(|d| d.as_millis() as u64)
                                                        .unwrap_or(0),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // WI-HYBRID-ATTENTION-OFFLOAD (Phase 1):
            // Watermark policy: demote only prefix blocks beyond watermark (never the last N blocks).
            // Default keep_tail = 4 blocks (64 tokens).
            if let Ok(watermark_str) = std::env::var("GRIM_KV_WATERMARK_BLOCKS") {
                if let Ok(watermark) = watermark_str.parse::<usize>() {
                    let block_ids: Vec<usize> = self
                        .sessions
                        .get(&id)
                        .and_then(|s| s.block_table())
                        .map(|t| t.iter().map(|&b| b as usize).collect())
                        .unwrap_or_default();
                    if block_ids.len() > watermark {
                        let keep_tail = std::env::var("GRIM_KV_KEEP_TAIL_BLOCKS")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(2);
                        let demote_end = block_ids.len().saturating_sub(keep_tail);
                        let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                        if pool.has_spill() {
                            for &bid in &block_ids[..demote_end] {
                                pool.demote_block(bid);
                            }
                        }
                    }
                }
            }

            // WI-HYBRID Layer 2: session-tagged requests pin their KV blocks
            // (idle-time pin) so the radix LRU can't reclaim the cached
            // prefix between turns under other traffic's pressure. Advisory
            // only — rollback/free still reclaims pinned pages.
            if self.request_session.contains_key(&id) {
                let pin_secs = session_pin_secs();
                let block_ids: Vec<usize> = self
                    .sessions
                    .get(&id)
                    .and_then(|s| s.block_table())
                    .map(|t| t.iter().map(|&b| b as usize).collect())
                    .unwrap_or_default();
                if !block_ids.is_empty() {
                    let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                    pool.pin_blocks(&block_ids, pin_secs);
                    tracing::debug!(
                        "[pin-dbg] prefill pinned {block_ids:?} for {pin_secs}s; is_pinned now: {:?}",
                        block_ids
                            .iter()
                            .map(|&b| pool.is_block_pinned(b))
                            .collect::<Vec<_>>()
                    );
                }
            }

            return Ok(chunk_len);
        }
        Ok(0)
    }

    /// Drives a decode step for sequence `id`, recording the outcome step.
    pub fn drive_decode(&mut self, id: u64) -> Result<()> {
        let outcome = self.drive_decode_with_outcome(id)?;
        // Task 6.2: a successful decode step arms the watchdog for ROCm work.
        self.update_rocm_watchdog(id);
        if let Some(outcome) = outcome {
            self.last_outcomes.insert(id, outcome);
        }
        Ok(())
    }

    pub(crate) fn drive_decode_with_outcome(&mut self, id: u64) -> Result<Option<StepOutcome>> {
        // Disaggregated decode: ensure required KV blocks are present in the local pool before executing the decode step.
        // When this is a Decode node, the KV cache was generated on the Prefill node.
        if let Some(ref router) = self.config.disagg_router {
            if router.pool_role == grim_disagg::PoolRole::Decode {
                let elem_per_token = self.config.num_kv_heads * self.config.head_dim;
                let block_elems = elem_per_token * BLOCK_SIZE;
                let req_blocks: Vec<usize> = self
                    .sessions
                    .get(&id)
                    .and_then(|s| s.block_table())
                    .map(|t| t.iter().map(|&b| b as usize).collect())
                    .unwrap_or_default();
                let num_layers = self
                    .sessions
                    .get(&id)
                    .and_then(|s| s.kv_cache())
                    .map(|kv| kv.num_layers())
                    .unwrap_or(1)
                    .max(1);
                for &block_id in &req_blocks {
                    let already_received = {
                        let pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                        pool.block_is_received(block_id)
                    };
                    if already_received {
                        continue;
                    }
                    let mut fetch_ok = true;
                    for layer in 0..num_layers {
                        match router.fetch_kv_block(block_id, layer as u32, block_elems) {
                            // V3 wire carries the block's valid token count; storing `block_elems
                            // / elem_per_token` instead would mark every (partially-filled) block as fully valid.
                            Ok((k_data, v_data, num_tokens)) => {
                                if layer == 0 {
                                    let mut pool =
                                        self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                                    pool.write_keys(block_id, &k_data, num_tokens);
                                    pool.write_values(block_id, &v_data);
                                }
                                if let Some(session) = self.sessions.get_mut(&id) {
                                    if let Some(kv) = session.kv_mut() {
                                        let _ =
                                            kv.write_layer_block(layer, block_id, &k_data, &v_data);
                                    }
                                }
                            }
                            Err(e) => {
                                // F3: a failed layer must not leave the block marked received (write_keys
                                // auto-marks on layer 0), or that block would attend stale pages forever.
                                fetch_ok = false;
                                log::warn!(
                                    "[grim-engine] Disagg decode KV fetch failed for req {id}, layer {layer}, block {block_id}: {e}"
                                );
                            }
                        }
                    }
                    {
                        let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                        pool.set_received(block_id, fetch_ok);
                    }
                }
            }
        }

        let start_pos = self.sessions.get(&id).map(|s| s.current_pos()).unwrap_or(0);
        // Use the previously sampled token if available, otherwise fall back
        // to position index for backward compatibility.
        let next_token = self
            .request_last_token
            .get(&id)
            .copied()
            .unwrap_or(start_pos as u32);

        let model_id = self.model_for_request(id).map(|(m, _)| m.to_string());
        let model_id = model_id.as_deref();

        // Graph capture path: consult the actual ROCm device gate before
        // allocating persistent graph input buffers. The scheduler must not
        // perform graph-buffer work when the device itself has capture disabled.
        let graph_capture = model_id.is_some_and(|mid| {
            self.models
                .get(mid)
                .map(|m| match m.device {
                    grim_tensor::dtype::Device::Rocm(ord) => {
                        let rocm = grim_backend_rocm::RocmDevice::shared(ord);
                        scheduler_graph_capture_enabled(&m.device, rocm.graph_capture_enabled())
                    }
                    _ => false,
                })
                .unwrap_or(false)
        });

        if graph_capture {
            let model_id = model_id.ok_or_else(|| Error::Config("no model for request".into()))?;
            // The captured graph's node set depends on the adapter set and the
            // speculative strategy, not just on the request id.
            let effective = self.effective_model_id(id, model_id);
            let capture_key = self.graph_capture_identity_for(id, &effective);
            // Get or create persistent GPU buffers for this request, update them
            // in-place with the new token/position, then clone the tensor handles
            // for the forward call (avoids borrow conflict with self).
            let (input_ids, positions) = {
                let buffers = self.get_or_create_graph_input_buffers(id, model_id)?;
                let ordinal = match buffers.input_ids.device() {
                    grim_tensor::dtype::Device::Rocm(ord) => *ord,
                    _ => return Err(Error::Backend("graph buffers must be on ROCm".into())),
                };
                // Update the persistent GPU buffers in-place with the new token/position.
                // Async H2D on the active stream, ordered vs later launches — no host sync.
                let rocm = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
                rocm.write_f32_into_async(&**buffers.input_ids.storage(), &[next_token as f32])?;
                rocm.write_f32_into_async(&**buffers.positions.storage(), &[start_pos as f32])?;
                // Clone the tensor handles (Arc clones are cheap) to release the borrow.
                (buffers.input_ids.clone(), buffers.positions.clone())
            };
            let outcome = self.drive_forward_graph_capture(
                model_id,
                id,
                &input_ids,
                &positions,
                &capture_key,
            )?;
            Ok(Some(outcome))
        } else {
            let ids = grim_backend_cpu::cpu_tensor(
                vec![next_token as f32],
                grim_tensor::Shape::new(vec![1]),
            );
            let positions = grim_backend_cpu::cpu_tensor(
                vec![start_pos as f32],
                grim_tensor::Shape::new(vec![1]),
            );
            if let Some(model_id) = model_id {
                let outcome = self.drive_forward(model_id, id, &ids, &positions)?;
                Ok(Some(outcome))
            } else {
                Ok(None)
            }
        }
    }

    /// P4: per-item graph fast-lane for `step_batch`. Adapter-free single-token
    /// decode items D2D-copy their inputs into the request's persistent GPU
    /// buffers, then replay the captured graph. Returns `None` for anything
    /// unsuitable (non-ROCm, disabled, multi-token prefill chunk, copy miss)
    /// so the caller falls back to the eager batched path. Zero host traffic:
    /// the 1-elem copies stay device-resident.
    pub(crate) fn try_graph_decode_item(
        &mut self,
        req_id: u64,
        model_id: &str,
        input_ids: &grim_tensor::Tensor,
        positions: &grim_tensor::Tensor,
    ) -> Option<StepOutcome> {
        if input_ids.shape().elem_count() != 1 || positions.shape().elem_count() != 1 {
            return None;
        }
        let effective = self.effective_model_id(req_id, model_id);
        let ordinal = match self.models.get(&effective).map(|m| &m.device) {
            Some(grim_tensor::dtype::Device::Rocm(ord)) => *ord,
            _ => return None,
        };
        let rocm = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
        if !rocm.graph_capture_enabled() {
            return None;
        }
        let (input_clone, pos_clone) = {
            let buffers = self
                .get_or_create_graph_input_buffers(req_id, &effective)
                .ok()?;
            grim_tensor::MemoryOps::copy_slice_into(
                &rocm,
                &**buffers.input_ids.storage(),
                input_ids.storage().as_ref(),
                0,
                1,
            )
            .ok()?;
            grim_tensor::MemoryOps::copy_slice_into(
                &rocm,
                &**buffers.positions.storage(),
                positions.storage().as_ref(),
                0,
                1,
            )
            .ok()?;
            (buffers.input_ids.clone(), buffers.positions.clone())
        };
        let capture_key = self.graph_capture_identity_for(req_id, &effective);
        self.drive_forward_graph_capture(model_id, req_id, &input_clone, &pos_clone, &capture_key)
            .ok()
    }

    /// P3: batch graph fast-lane for `step_batch`. Groups adapter-free items
    /// by (model_id, DecodeBatchBucket) and replays through a captured
    /// DecodeBucketGraphPool. Returns `None` when batch graph capture/replay
    /// is not available (non-ROCm, disabled, wrong batch size, etc.).
    pub(crate) fn try_batch_graph_decode(
        &mut self,
        req_id: u64,
        model_id: &str,
        input_ids: &grim_tensor::Tensor,
        positions: &grim_tensor::Tensor,
    ) -> Option<StepOutcome> {
        // Only single-token items qualify for batch graph decode.
        if input_ids.shape().elem_count() != 1 || positions.shape().elem_count() != 1 {
            return None;
        }
        let effective = self.effective_model_id(req_id, model_id);
        let ordinal = match self.models.get(&effective).map(|m| &m.device) {
            Some(grim_tensor::dtype::Device::Rocm(ord)) => *ord,
            _ => return None,
        };
        let rocm = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
        if !rocm.graph_capture_enabled() {
            return None;
        }
        // Determine batch size from the pool: use the item's token as batch=1
        // for the per-request graph path, or fall through to batch grouping
        // in step_batch for multi-item batches. Here we handle the case where
        // a batch graph pool already exists for this model and the item fits.
        let tid: u32 = self
            .request_last_token
            .get(&req_id)
            .copied()
            .or_else(|| {
                input_ids
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .map(|f| f as u32)
            })
            .unwrap_or(0);

        // Replay through an existing bucket graph pool: batch=1 (B1) bucket.
        // Returns None when the pool or the captured graph does not exist yet —
        // step_batch's grouping path creates pools on first multi-item batch.
        let bucket = grim_backend_rocm::DecodeBatchBucket::B1;
        let pool = self.batch_graph_pools.get_mut(&effective)?;
        if !pool.contains_bucket(bucket) {
            return None;
        }
        let logits_storage = pool.replay_batch(bucket, &rocm, &[tid]).ok()?;
        use grim_tensor::backend::BackendStorage as _;
        let logits = logits_storage.to_cpu_vec_f32().ok()?;
        let vocab = logits.len();
        let logits_tensor =
            grim_backend_cpu::cpu_tensor(logits, grim_tensor::Shape::new(vec![1, vocab]));
        let accepted = self
            .sessions
            .get_mut(&req_id)
            .map(|s| s.as_mut().last_accepted_tokens())
            .unwrap_or(1);
        Some(StepOutcome {
            logits: Some(std::sync::Arc::new(logits_tensor)),
            accepted_tokens: accepted,
            speculative: false,
            emitted_token_ids: Vec::new(),
        })
    }

    /// Get or create persistent GPU buffers for graph-captured decode inputs.
    pub(crate) fn get_or_create_graph_input_buffers(
        &mut self,
        request_id: u64,
        model_id: &str,
    ) -> Result<&mut GraphCaptureInputBuffers> {
        if !self.decode_graph_input_buffers.contains_key(&request_id) {
            let loaded = self
                .models
                .get(model_id)
                .ok_or_else(|| Error::Config(format!("unknown model {model_id}")))?;
            let ordinal = match loaded.device {
                grim_tensor::dtype::Device::Rocm(ord) => ord,
                _ => return Err(Error::Config("graph capture requires ROCm device".into())),
            };
            let rocm = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
            // Create persistent GPU buffers for token ID and position (1 x F32 each).
            // These are allocated once per request and updated in-place between replays,
            // matching the verified semantics from tests/test_hip_graph_capture.rs.
            let input_ids_storage = grim_tensor::CoreTensorOps::from_cpu(
                &rocm,
                &[0.0f32],
                &grim_tensor::Shape::new(vec![1]),
                grim_tensor::DType::F32,
            )?;
            let input_ids = grim_tensor::Tensor::new(
                std::sync::Arc::from(input_ids_storage),
                grim_tensor::Shape::new(vec![1]),
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                grim_tensor::dtype::Device::Rocm(ordinal),
            );
            let positions_storage = grim_tensor::CoreTensorOps::from_cpu(
                &rocm,
                &[0.0f32],
                &grim_tensor::Shape::new(vec![1]),
                grim_tensor::DType::F32,
            )?;
            let positions = grim_tensor::Tensor::new(
                std::sync::Arc::from(positions_storage),
                grim_tensor::Shape::new(vec![1]),
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                grim_tensor::dtype::Device::Rocm(ordinal),
            );
            let buffers = GraphCaptureInputBuffers {
                input_ids,
                positions,
            };
            self.decode_graph_input_buffers.insert(request_id, buffers);
        }
        self.decode_graph_input_buffers
            .get_mut(&request_id)
            .ok_or_else(|| Error::Backend("graph input buffer missing after creation".into()))
    }

    /// Push the Small-M policy of the registry entry serving `model_id` onto
    /// this thread for the duration of a forward; the guard pops it on drop.
    /// Dispatch reads the thread-local stack, so this is what makes a served
    /// forward see the policy the run path installed.
    pub(crate) fn enter_model_small_m_policy(
        &self,
        model_id: &str,
    ) -> Option<grim_core::small_m::SmallMPolicyGuard> {
        let handle = self.models.get(model_id).and_then(|m| m.small_m_policy.clone())?;
        Some(grim_core::small_m::enter_small_m_policy(&handle))
    }

    pub(crate) fn drive_forward(
        &mut self,
        model_id: &str,
        request_id: u64,
        input_ids: &grim_tensor::Tensor,
        positions: &grim_tensor::Tensor,
    ) -> Result<StepOutcome> {
        // Resolve adapters for this specific request from the adapter registry
        let adapter_ids = self
            .request_adapters
            .get(&request_id)
            .cloned()
            .unwrap_or_default();
        let adapters = { self.resolve_adapters(&adapter_ids).unwrap_or_default() };
        self.drive_forward_with_adapters(model_id, request_id, input_ids, positions, &adapters)
    }

    /// `drive_forward` with explicit adapters: the batched-LoRA decode pass (`step_batch`) drives *base* forwards
    /// through this with `&[]` and applies adapter deltas once per adapter segment afterwards.
    pub(crate) fn drive_forward_with_adapters(
        &mut self,
        model_id: &str,
        request_id: u64,
        input_ids: &grim_tensor::Tensor,
        positions: &grim_tensor::Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<StepOutcome> {
        // SCYTHE-2 farm mode: a pinned request executes on its replica, not
        // the base registration (same weights, different device).
        let model_id = self.effective_model_id(request_id, model_id);
        let model_id = model_id.as_str();
        // Small-M policy: kernel dispatch reads the thread-local stack, so the
        // per-model handle from the registry entry is pushed around this
        // forward and popped on the way out (including `?` early returns).
        let _small_m_guard = self.enter_model_small_m_policy(model_id);
        let was_speculative_path = match self.models.get(model_id) {
            Some(m) => m.model.strategy() != Strategy::Plain,
            None => return Err(Error::Config(format!("unknown model {model_id}"))),
        };
        let session = self
            .sessions
            .get_mut(&request_id)
            .ok_or_else(|| Error::Config("no session for request".into()))?
            .as_mut();
        let loaded = self
            .models
            .get(model_id)
            .ok_or_else(|| Error::Config(format!("unknown model {model_id}")))?;
        let live = self.scheduler.running.len() as f32 / self.config.max_num_seqs.max(1) as f32;
        let logits = loaded.model.decode_one(
            session,
            input_ids,
            positions,
            live,
            self.scheduler.running.len(),
            adapters,
        )?;
        // MIN-2: Report the actual accepted token count from the session (set by the speculative wrapper's decode_one).
        // Non-speculative paths default to 1.
        let accepted_tokens = session.last_accepted_tokens();
        let _ = (loaded, was_speculative_path);
        Ok(StepOutcome {
            logits: Some(Arc::new(logits)),
            accepted_tokens,
            speculative: was_speculative_path,
            emitted_token_ids: session.emitted_token_ids().to_vec(),
        })
    }

    /// Graph-capture-aware decode forward: captures the full decode step on the
    /// first call, replays it on subsequent calls with in-place input updates.
    ///
    /// The capture semantics follow `tests/test_hip_graph_capture.rs`:
    /// 1. First call: `begin_graph_capture` → `decode_one` → `end_graph_capture` → `replay_graph`
    /// 2. Subsequent calls: update input buffers in-place → `replay_graph`
    ///
    /// All ops inside `decode_one` automatically dispatch on the capture stream
    /// (via `active_stream()` → `capture_stream` when `capture_active`), so the
    /// model code is capture-unaware.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn drive_forward_graph_capture(
        &mut self,
        model_id: &str,
        request_id: u64,
        input_ids: &grim_tensor::Tensor,
        positions: &grim_tensor::Tensor,
        capture_key: &str,
    ) -> Result<StepOutcome> {
        let _step_t0 = if std::env::var("GRIM_STEP_TRACE").is_ok() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let adapter_ids = self
            .request_adapters
            .get(&request_id)
            .cloned()
            .unwrap_or_default();
        let adapters = { self.resolve_adapters(&adapter_ids).unwrap_or_default() };
        let model_id_eff = self.effective_model_id(request_id, model_id);
        let model_id = model_id_eff.as_str();
        let loaded = self
            .models
            .get(model_id)
            .ok_or_else(|| Error::Config(format!("unknown model {model_id}")))?;

        // WI-HYBRID Layer 2: session-scoped slot key (None when untagged).
        let session_slot_key = self
            .request_session
            .get(&request_id)
            .map(|h| format!("{model_id}#s{h}"));

        // Only ROCm devices support graph capture.
        let ordinal = match &loaded.device {
            grim_tensor::dtype::Device::Rocm(ord) => *ord,
            _ => {
                // Non-ROCm: fall back to eager.
                return self.drive_forward(model_id, request_id, input_ids, positions);
            }
        };

        let rocm = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
        if !rocm.graph_capture_enabled() {
            return self.drive_forward(model_id, request_id, input_ids, positions);
        }

        // P2: fixed-buffer DecodeGraph for Lfm2 on ROCm
        if let Some(lfm2) = loaded
            .model
            .target()
            .as_any()
            .downcast_ref::<grim_models_transformer::Lfm2>()
        {
            let tid: u32 = self
                .request_last_token
                .get(&request_id)
                .copied()
                .or_else(|| {
                    input_ids
                        .to_vec_f32()
                        .ok()
                        .and_then(|v| v.first().copied())
                        .map(|f| f as u32)
                })
                .unwrap_or(0);

            let graph_slot_key = session_slot_key
                .clone()
                .unwrap_or_else(|| model_id.to_string());
            if !self.decode_graphs.contains_key(&graph_slot_key) {
                let max_ctx = 4096;
                match lfm2.get_or_create_decode_graph(max_ctx, 1) {
                    Ok(mut g) => {
                        // A5 Phase 2: seed graph KV arenas from the eager
                        // device caches (fail-closed to eager). Runs outside
                        // the capture bracket. `current_pos` on the session
                        // (advanced by prior forwards) = valid arena rows.
                        let seed_ok: std::result::Result<(), String> = (|| {
                            let sess = self
                                .sessions
                                .get(&request_id)
                                .ok_or_else(|| "no session".to_string())?;
                            let valid_rows = sess.current_pos() as u32;
                            let caches = sess
                                .model_state()
                                .and_then(|s| {
                                    s.downcast_ref::<
                                        Vec<Option<
                                            grim_models_transformer::Lfm2LayerCache,
                                        >>,
                                    >()
                                })
                                .ok_or_else(|| "no LFM2 caches".to_string())?;
                            let srcs = lfm2
                                .eager_kv_seed_sources(caches, valid_rows)
                                .map_err(|e| format!("export: {e}"))?;
                            let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
                            g.buffers
                                .seed_kv_arena_from_eager(&dev, &srcs)
                                .map_err(|e| format!("seed: {e}"))?;
                            g.buffers
                                .seed_gdl_state_from_eager(&dev, &srcs)
                                .map_err(|e| format!("gdl seed: {e}"))?;
                            let conv_seeds = lfm2
                                .eager_conv_seed_rings(sess.as_ref())
                                .map_err(|e| format!("conv export: {e}"))?;
                            if !conv_seeds.is_empty() {
                                g.buffers
                                    .seed_conv_rings(&conv_seeds)
                                    .map_err(|e| format!("conv seed: {e}"))?;
                            }
                            Ok(())
                        })();
                        if let Err(e) = seed_ok {
                            tracing::warn!(
                                "[grim] decode-graph: KV seed failed for request {request_id} ({e}); eager fallback"
                            );
                            grim_core::emit_fallback(
                                "grim-engine/scheduler",
                                grim_core::FallbackReason::KvSeed,
                                format!("request {request_id}: {e}"),
                            );
                            return self.drive_forward(model_id, request_id, input_ids, positions);
                        }
                        if g.begin_capture().is_err() {
                            return self.drive_forward(model_id, request_id, input_ids, positions);
                        }
                        let ok =
                            lfm2.forward_capture(&mut g, tid).is_ok() && g.end_capture().is_ok();
                        if !ok {
                            let _ = g.abort_capture();
                            return self.drive_forward(model_id, request_id, input_ids, positions);
                        }
                        // `current_pos` already set by the KV seed
                        // (`= valid_rows`); replays append after it.
                        self.decode_graphs.insert(graph_slot_key.clone(), g);
                        let graph_pos = self
                            .sessions
                            .get(&request_id)
                            .map(|s| s.current_pos() as u32)
                            .unwrap_or(0);
                        if let Some(g) = self.decode_graphs.get_mut(&graph_slot_key) {
                            let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
                            g.buffers
                                .write_pos_async(&rocm, graph_pos, g.stream)
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "graph position seed failed: {e}"
                                    ))
                                })?;
                            g.buffers
                                .token_ids_dev
                                .write_host_f32_async(&[f32::from_bits(tid)], g.stream)
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "graph token seed failed: {e}"
                                    ))
                                })?;
                            g.replay()?;
                        }
                    }
                    Err(_) => {
                        return self.drive_forward(model_id, request_id, input_ids, positions);
                    }
                }
            } else {
                let Some(g) = self.decode_graphs.get_mut(&graph_slot_key) else {
                    return self.drive_forward(model_id, request_id, input_ids, positions);
                };
                // P2-1 Layer 1: the slot is reused across requests, so its
                // arenas must be re-bound to THIS request's prefill state
                // (same seed path as the miss branch, cheap D2D, outside any
                // capture bracket). Without it the replay would attend over
                // the previous request's KV rows.
                let seed_ok: std::result::Result<(), String> = (|| {
                    let sess = self
                        .sessions
                        .get(&request_id)
                        .ok_or_else(|| "no session".to_string())?;
                    let valid_rows = sess.current_pos() as u32;
                    let caches = sess
                        .model_state()
                        .and_then(|s| {
                            s.downcast_ref::<Vec<Option<grim_models_transformer::Lfm2LayerCache>>>()
                        })
                        .ok_or_else(|| "no LFM2 caches".to_string())?;
                    let srcs = lfm2
                        .eager_kv_seed_sources(caches, valid_rows)
                        .map_err(|e| format!("export: {e}"))?;
                    let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
                    g.buffers
                        .seed_kv_arena_from_eager(&dev, &srcs)
                        .map_err(|e| format!("seed: {e}"))?;
                    g.buffers
                        .seed_gdl_state_from_eager(&dev, &srcs)
                        .map_err(|e| format!("gdl seed: {e}"))?;
                    let conv_seeds = lfm2
                        .eager_conv_seed_rings(sess.as_ref())
                        .map_err(|e| format!("conv export: {e}"))?;
                    if !conv_seeds.is_empty() {
                        g.buffers
                            .seed_conv_rings(&conv_seeds)
                            .map_err(|e| format!("conv seed: {e}"))?;
                    }
                    Ok(())
                })();
                if let Err(e) = seed_ok {
                    tracing::warn!(
                        "[grim] decode-graph: slot re-seed failed for {graph_slot_key} ({e}); eager step"
                    );
                    grim_core::emit_fallback(
                        "grim-engine/scheduler",
                        grim_core::FallbackReason::KvReseed,
                        format!("{graph_slot_key}: {e}"),
                    );
                    self.decode_graphs.remove(&graph_slot_key);
                    return self.drive_forward(model_id, request_id, input_ids, positions);
                }
                if lfm2.forward_replay(g, tid).is_err() {
                    grim_core::emit_fallback(
                        "grim-engine/scheduler",
                        grim_core::FallbackReason::GraphCaptureReplay,
                        graph_slot_key.clone(),
                    );
                    self.decode_graphs.remove(&graph_slot_key);
                    return self.drive_forward(model_id, request_id, input_ids, positions);
                }
                g.buffers.current_pos = g.buffers.current_pos.wrapping_add(1);
            }

            let Some(g) = self.decode_graphs.get(&graph_slot_key) else {
                return self.drive_forward(model_id, request_id, input_ids, positions);
            };
            let logits_arc = match self.graph_capture_logits.get(capture_key) {
                Some(cached) => cached.clone(),
                None => {
                    let t = g.logits_tensor()?;
                    let arc = Arc::new(t);
                    self.graph_capture_logits
                        .insert(capture_key.to_string(), arc.clone());
                    arc
                }
            };
            let accepted = self
                .sessions
                .get_mut(&request_id)
                .map(|s| s.as_mut().last_accepted_tokens())
                .unwrap_or(1);
            return Ok(StepOutcome {
                logits: Some(logits_arc),
                accepted_tokens: accepted,
                speculative: false,
                emitted_token_ids: Vec::new(),
            });
        }

        // Replay path: inputs already updated async above. No decode_one,
        // no D2H — one hipGraphLaunch rewrites the capture-time output
        // buffers, so the cached logits Arc stays valid with fresh data.
        if rocm.has_captured_graph(capture_key) {
            let replayed = rocm.replay_graph(capture_key)?;
            if replayed {
                if let Some(cached) = self.graph_capture_logits.get(capture_key).cloned() {
                    let accepted = self
                        .sessions
                        .get_mut(&request_id)
                        .map(|s| s.as_mut().last_accepted_tokens())
                        .unwrap_or(1);
                    return Ok(StepOutcome {
                        logits: Some(cached),
                        accepted_tokens: accepted,
                        speculative: false,
                        emitted_token_ids: Vec::new(),
                    });
                }
                // Graph present but logits evicted — fall through to re-capture.
                self.graph_capture_logits.remove(capture_key);
                let _ = rocm.drop_captured_graph(capture_key);
            } else {
                self.graph_capture_logits.remove(capture_key);
            }
        }

        // Capture path: run decode_one with the capture stream active.
        // All ops dispatch on the capture stream automatically.
        //
        // P2-2 action item (PLAN-improve-grim-perf): models whose decode step
        // is not capture-clean (e.g. Qwen3.5 dense still has per-step D2H
        // host round-trips) make capture fail HERE — previously a hard `Err`
        // with no fallback, killing the request. Degrade to the eager step
        // instead; a clean capture path (LFM2) is unaffected.
        if rocm.begin_graph_capture(capture_key).is_err() {
            tracing::warn!("[grim] graph capture: begin failed for {capture_key}; eager step");
            grim_core::emit_fallback(
                "grim-engine/scheduler",
                grim_core::FallbackReason::GraphCaptureBegin,
                capture_key.to_string(),
            );
            return self.drive_forward(model_id, request_id, input_ids, positions);
        }
        // Scope borrows: session + model disjoint from logits cache insert below.
        let (result, accepted, running) = {
            let session = self
                .sessions
                .get_mut(&request_id)
                .ok_or_else(|| Error::Config("no session for request".into()))?
                .as_mut();
            let live = self.scheduler.running.len() as f32 / self.config.max_num_seqs.max(1) as f32;
            let running = self.scheduler.running.len();
            let loaded = self
                .models
                .get(model_id)
                .ok_or_else(|| Error::Config(format!("unknown model {model_id}")))?;
            let out = loaded
                .model
                .decode_one(session, input_ids, positions, live, running, &adapters);
            let acc = session.last_accepted_tokens();
            (out, acc, running)
        };
        if rocm.end_graph_capture(capture_key).is_err() {
            tracing::warn!("[grim] graph capture: end failed for {capture_key}; eager step");
            grim_core::emit_fallback(
                "grim-engine/scheduler",
                grim_core::FallbackReason::GraphCaptureEnd,
                capture_key.to_string(),
            );
            return self.drive_forward(model_id, request_id, input_ids, positions);
        }
        // Replay immediately to execute the captured graph.
        if rocm.replay_graph(capture_key).is_err() {
            tracing::warn!("[grim] graph capture: replay failed for {capture_key}; eager step");
            grim_core::emit_fallback(
                "grim-engine/scheduler",
                grim_core::FallbackReason::GraphCaptureReplay,
                capture_key.to_string(),
            );
            return self.drive_forward(model_id, request_id, input_ids, positions);
        }
        let logits = result?;
        // Cache output handle: replay rewrites the same device buffers, so
        // future replays return this Arc with fresh contents — zero transfers.
        self.graph_capture_logits
            .insert(capture_key.to_string(), Arc::new(logits.clone()));
        let _ = running;
        if let Some(t0) = _step_t0 {
            tracing::debug!(
                "[grim] step trace: total {:?} (generic capture bracket)",
                t0.elapsed()
            );
        }
        Ok(StepOutcome {
            logits: Some(Arc::new(logits)),
            accepted_tokens: accepted,
            speculative: false,
            emitted_token_ids: Vec::new(),
        })
    }

    /// P3 pre-pass for `step_batch`: groups adapter-free, single-token Lfm2/ROCm
    /// decode items per (model, power-of-2 bucket) and replays one captured batch
    /// graph per group. Every failure leaves the items unprocessed for the
    /// per-item eager/graph loop.
    pub(crate) fn drive_batch_bucket_groups(
        &mut self,
        items: &[(u64, &str, &grim_tensor::Tensor, &grim_tensor::Tensor)],
        out: &mut HashMap<usize, StepOutcome>,
    ) {
        if !grim_backend_rocm::decode_graph_enabled() {
            return;
        }
        use grim_backend_rocm::DecodeBatchBucket;
        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, &(req_id, model_id, input_ids, positions)) in items.iter().enumerate() {
            if input_ids.shape().elem_count() != 1 || positions.shape().elem_count() != 1 {
                continue;
            }
            let adapter_free = self
                .request_adapters
                .get(&req_id)
                .map(|a| a.is_empty())
                .unwrap_or(true);
            if !adapter_free {
                continue;
            }
            let effective = self.effective_model_id(req_id, model_id);
            let eligible = self.models.get(&effective).is_some_and(|m| {
                matches!(m.device, grim_tensor::dtype::Device::Rocm(_))
                    && m.model
                        .target()
                        .as_any()
                        .downcast_ref::<grim_models_transformer::Lfm2>()
                        .is_some()
            });
            if !eligible {
                continue;
            }
            groups.entry(effective).or_default().push(idx);
        }
        for (model_id, idxs) in groups {
            if idxs.len() < 2 {
                continue;
            }
            // Slice into power-of-2 bucket chunks, largest first.
            let mut rest = idxs.as_slice();
            while rest.len() >= 2 {
                let n = rest.len();
                let bucket_size = [32usize, 16, 8, 4, 2]
                    .into_iter()
                    .find(|&b| b <= n)
                    .unwrap_or(2);
                let chunk = &rest[..bucket_size];
                let bucket = match DecodeBatchBucket::from_batch_size(bucket_size) {
                    Some(b) => b,
                    None => {
                        rest = &rest[1..];
                        continue;
                    }
                };
                let served = self
                    .replay_bucket_group(&model_id, bucket, chunk, items, out)
                    .unwrap_or(false);
                if served {
                    rest = &rest[bucket_size..];
                } else {
                    // Shrink: drop one item to eager rather than looping.
                    rest = &rest[1..];
                }
            }
        }
    }

    /// Replay one batch bucket graph for `idxs` (all items single-token,
    /// adapter-free, same model). Returns Ok(true) when every item got logits.
    /// Slot assignment (request → bucket row) is pinned on first capture so
    /// each slot's KV arena stays bound to one request across steps.
    pub(crate) fn replay_bucket_group(
        &mut self,
        model_id: &str,
        bucket: grim_backend_rocm::DecodeBatchBucket,
        idxs: &[usize],
        items: &[(u64, &str, &grim_tensor::Tensor, &grim_tensor::Tensor)],
        out: &mut HashMap<usize, StepOutcome>,
    ) -> Result<bool> {
        let bsz = bucket.batch_size();
        if idxs.len() != bsz {
            return Ok(false);
        }
        // Slot pinning: replay only when the request set matches the captured
        // pin (order-insensitive membership, slot by pinned index).
        let key = (model_id.to_string(), bsz as u32);
        let pinned = self.batch_bucket_slots.get(&key).cloned();
        let req_ids: Vec<u64> = idxs.iter().map(|&i| items[i].0).collect();
        let order: Vec<usize> = if let Some(pin) = &pinned {
            if pin.len() != bsz {
                return Ok(false);
            }
            let mut ord = Vec::with_capacity(bsz);
            for want in pin {
                match req_ids.iter().position(|r| r == want) {
                    Some(pos) => ord.push(pos),
                    None => return Ok(false),
                }
            }
            ord
        } else {
            (0..bsz).collect()
        };

        let ordinal = match &self.models.get(model_id).map(|m| m.device.clone()) {
            Some(grim_tensor::dtype::Device::Rocm(ord)) => *ord,
            _ => return Ok(false),
        };
        let rocm = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
        if !rocm.graph_capture_enabled() {
            return Ok(false);
        }
        let lfm2 = match self.models.get(model_id).and_then(|m| {
            m.model
                .target()
                .as_any()
                .downcast_ref::<grim_models_transformer::Lfm2>()
        }) {
            Some(l) => l,
            None => return Ok(false),
        };

        // Tokens + positions in pinned slot order.
        let mut token_ids: Vec<u32> = Vec::with_capacity(bsz);
        let mut positions_u32: Vec<u32> = Vec::with_capacity(bsz);
        for &oi in &order {
            let (req_id, _model_id, input_ids, positions) = items[idxs[oi]];
            let tid = self
                .request_last_token
                .get(&req_id)
                .copied()
                .or_else(|| {
                    input_ids
                        .to_vec_f32()
                        .ok()
                        .and_then(|v| v.first().copied())
                        .map(|f| f as u32)
                })
                .unwrap_or(0);
            let pos = positions
                .to_vec_f32()
                .ok()
                .and_then(|v| v.first().copied())
                .map(|f| f as u32)
                .unwrap_or(0);
            token_ids.push(tid);
            positions_u32.push(pos);
        }

        // Lazily allocate + capture the bucket graph once.
        {
            let pool = self
                .batch_graph_pools
                .entry(model_id.to_string())
                .or_default();
            if !pool.contains_bucket(bucket) {
                let cfg = &lfm2.cfg;
                let max_ctx: usize = 4096;
                let n_q = cfg.num_heads * cfg.head_dim;
                let n_k = cfg.num_kv_heads * cfg.head_dim;
                pool.allocate_buffers_for_bucket(
                    bucket,
                    &rocm,
                    cfg.num_layers,
                    cfg.hidden_size,
                    n_q,
                    n_k,
                    n_k,
                    cfg.intermediate_size,
                    max_ctx,
                    cfg.vocab_size,
                    cfg.num_heads,
                )?;
                let seed = token_ids.clone();
                pool.capture_batch_graph(bucket, |g| {
                    lfm2.forward_capture_batch(g, &seed)
                        .map_err(|e| grim_backend_rocm::Error::Backend(format!("{e}")))
                })?;
                self.batch_bucket_slots.insert(key, req_ids.clone());
            }
        }

        let pool = self
            .batch_graph_pools
            .get_mut(model_id)
            .ok_or_else(|| Error::Backend("batch pool missing after capture".into()))?;
        let logits_storage =
            pool.replay_batch_with_pos(bucket, &rocm, &token_ids, &positions_u32)?;
        use grim_tensor::backend::BackendStorage as _;
        let logits = logits_storage.to_cpu_vec_f32()?;
        let vocab = lfm2.cfg.vocab_size;
        if vocab == 0 || logits.len() != bsz * vocab {
            return Err(Error::Backend(format!(
                "batch graph logits len {} != {bsz}*{vocab}",
                logits.len()
            )));
        }
        for (slot, &oi) in order.iter().enumerate() {
            let idx = idxs[oi];
            let (req_id, ..) = items[idx];
            let row = logits[slot * vocab..(slot + 1) * vocab].to_vec();
            let t = grim_backend_cpu::cpu_tensor(row, grim_tensor::Shape::new(vec![1, vocab]));
            let accepted = self
                .sessions
                .get_mut(&req_id)
                .map(|s| s.as_mut().last_accepted_tokens())
                .unwrap_or(1);
            out.insert(
                idx,
                StepOutcome {
                    logits: Some(Arc::new(t)),
                    accepted_tokens: accepted,
                    speculative: false,
                    emitted_token_ids: Vec::new(),
                },
            );
        }
        Ok(true)
    }

    /// Public stepping API: drive one forward pass for `request_id` against a caller-supplied target model id, with caller-supplied adapters and an explicit input tensor.
    /// Returns the speculative wrapper's emitted logits.
    pub fn step_one(
        &mut self,
        request_id: u64,
        target_model_id: &str,
        input_ids: &grim_tensor::Tensor,
        positions: &grim_tensor::Tensor,
    ) -> Result<StepOutcome> {
        self.drive_forward(target_model_id, request_id, input_ids, positions)
    }

    /// Execute a grouped batch step across multiple co-scheduled requests (WI-X1).
    /// Drives decoding across up to N requests in a single scheduling tick, returning each request's.
    pub fn step_batch(
        &mut self,
        items: &[(u64, &str, &grim_tensor::Tensor, &grim_tensor::Tensor)],
    ) -> Result<Vec<(u64, StepOutcome)>> {
        #[derive(Clone)]
        enum Slot {
            /// Fully stepped in phase A (legacy path or no logits).
            Done(u64, StepOutcome),
            /// Base logits staged; adapter delta applied in phase B.
            Staged {
                request_id: u64,
                model_id: String,
                base: Arc<grim_tensor::Tensor>,
                adapter: u32,
                accepted_tokens: usize,
            },
        }
        let mut slots: Vec<Slot> = Vec::with_capacity(items.len());

        // P3 pre-pass: group adapter-free, single-token, ROCm Lfm2 decode items
        // per (effective model, power-of-2 bucket) and replay ONE captured batch
        // graph per group. Items the graph cannot serve stay in the per-item
        // loop below (adapters/eager fallbacks unaffected).
        // WI-HYBRID Layer 2: session-slot affinity bookkeeping for every
        // item — device-agnostic, and it runs BEFORE any graph consumption
        // this tick so LRU eviction sees fresh recency.
        for &(req_id, model_id, _, _) in items {
            if let Some(h) = self.request_session.get(&req_id).copied() {
                let key = format!("{model_id}#s{h}");
                let prefix = format!("{model_id}#s");
                let graph_keys: Vec<String> = self.decode_graphs.keys().cloned().collect();
                if let Some(victim) = session_slot_victim(
                    &prefix,
                    &graph_keys,
                    &self.session_slot_last_use,
                    session_graph_slots(),
                    &key,
                ) {
                    self.decode_graphs.remove(&victim);
                    self.session_slot_last_use.remove(&victim);
                }
                self.session_slot_last_use
                    .insert(key, std::time::Instant::now());
            }
        }

        let mut prebatched: HashMap<usize, StepOutcome> = HashMap::new();
        self.drive_batch_bucket_groups(items, &mut prebatched);

        for (item_idx, &(req_id, model_id, input_ids, positions)) in items.iter().enumerate() {
            if let Some(outcome) = prebatched.remove(&item_idx) {
                slots.push(Slot::Done(req_id, outcome));
                continue;
            }
            let effective = self.effective_model_id(req_id, model_id);
            let strategy_plain = self
                .models
                .get(&effective)
                .map(|m| m.model.strategy() == Strategy::Plain)
                .unwrap_or(false);
            let adapter_ids = self
                .request_adapters
                .get(&req_id)
                .cloned()
                .unwrap_or_default();

            if !strategy_plain || adapter_ids.len() > 1 {
                // Legacy path: adapters applied inside decode_one.
                let outcome = self.drive_forward(model_id, req_id, input_ids, positions)?;
                slots.push(Slot::Done(req_id, outcome));
                continue;
            }

            // P4 graph fast-lane: adapter-free decode items replay the
            // per-request captured graph (1 launch) instead of a full eager
            // forward. Anything unsuitable returns None -> eager below.
            if adapter_ids.is_empty()
                && let Some(outcome) =
                    self.try_graph_decode_item(req_id, model_id, input_ids, positions)
            {
                let Some(base) = outcome.logits else {
                    slots.push(Slot::Done(req_id, outcome));
                    continue;
                };
                slots.push(Slot::Staged {
                    request_id: req_id,
                    model_id: effective,
                    base,
                    adapter: 0,
                    accepted_tokens: outcome.accepted_tokens,
                });
                continue;
            }

            // P3 batch graph fast-lane: group adapter-free items by model +
            // DecodeBatchBucket, replay through DecodeBucketGraphPool.
            if adapter_ids.is_empty()
                && let Some(outcome) =
                    self.try_batch_graph_decode(req_id, model_id, input_ids, positions)
            {
                let Some(base) = outcome.logits else {
                    slots.push(Slot::Done(req_id, outcome));
                    continue;
                };
                slots.push(Slot::Staged {
                    request_id: req_id,
                    model_id: effective,
                    base,
                    adapter: 0,
                    accepted_tokens: outcome.accepted_tokens,
                });
                continue;
            }

            // Batched-LoRA path: base forward now, delta applied per segment.
            let outcome =
                self.drive_forward_with_adapters(model_id, req_id, input_ids, positions, &[])?;
            let Some(base) = outcome.logits else {
                slots.push(Slot::Done(req_id, outcome));
                continue;
            };
            slots.push(Slot::Staged {
                request_id: req_id,
                model_id: effective,
                base,
                adapter: adapter_ids.first().copied().unwrap_or(0),
                accepted_tokens: outcome.accepted_tokens,
            });
        }

        // Phase B: group staged rows by model (vocab is per-model constant),
        // stable-sort by adapter id so equal ids are contiguous, apply once.
        let mut staged_count = 0usize;
        let mut group_order: Vec<String> = Vec::new();
        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        for (slot_idx, slot) in slots.iter().enumerate() {
            let Slot::Staged { model_id, .. } = slot else {
                continue;
            };
            staged_count += 1;
            let entry = groups.entry(model_id.clone()).or_insert_with(|| {
                group_order.push(model_id.clone());
                Vec::new()
            });
            entry.push(slot_idx);
        }

        if staged_count > 0 {
            // Scratch space per group: (slot index, staged rows, adapter id).
            let mut stacked: Vec<f32> = Vec::new();
            let mut row_adapters: Vec<u32> = Vec::new();
            let mut layout: Vec<(usize, usize)> = Vec::new();

            for model_id in &group_order {
                let slot_idxs = &groups[model_id];
                let mut sorted: Vec<usize> = slot_idxs.clone();
                let adapter_of = |s: &Slot| match s {
                    Slot::Staged { adapter, .. } => *adapter,
                    Slot::Done(..) => 0,
                };
                sorted.sort_by_key(|&i| adapter_of(&slots[i]));

                // Group width: every staged tensor of the same model shares its vocab.
                // A mismatch would mean cross-model corruption - fail loudly instead.
                let dim_of = |s: &Slot| -> usize {
                    match s {
                        Slot::Staged { base, .. } => {
                            base.shape().dims().last().copied().unwrap_or(0)
                        }
                        Slot::Done(..) => 0,
                    }
                };
                let dim = dim_of(&slots[sorted[0]]);
                if dim == 0 {
                    return Err(Error::Config(format!(
                        "step_batch: model {model_id} produced a zero-width logits row"
                    )));
                }

                stacked.clear();
                row_adapters.clear();
                layout.clear();
                for &i in &sorted {
                    let Slot::Staged { base, .. } = &slots[i] else {
                        continue;
                    };
                    let rows = base.shape().elem_count() / dim;
                    let data = base.to_vec_f32()?;
                    if data.len() != rows * dim {
                        return Err(Error::Config(format!(
                            "step_batch: model {model_id} staged logits len {} is not \
                             rows*{dim} — refusing to stack",
                            data.len()
                        )));
                    }
                    stacked.extend_from_slice(&data);
                    let adapter = adapter_of(&slots[i]);
                    row_adapters.extend(std::iter::repeat_n(adapter, rows));
                    layout.push((i, rows));
                }

                // The adapter deltas must land on the device the model's
                // logits live on, so downstream on-device sampling (WI-X3) keeps working.
                let model_device = self.models.get(model_id).map(|m| m.device.clone());
                self.apply_batched_lora_to_rows(
                    &mut stacked,
                    &row_adapters,
                    dim,
                    model_device.as_ref(),
                )?;

                // Scatter adapted rows back into the staged slots.
                let mut offset = 0usize;
                for &(i, rows) in &layout {
                    let (request_id, accepted_tokens, base) = match &slots[i] {
                        Slot::Staged {
                            request_id,
                            base,
                            accepted_tokens,
                            ..
                        } => (*request_id, *accepted_tokens, base.clone()),
                        Slot::Done(..) => continue,
                    };
                    let shape = base.shape().clone();
                    let data = stacked[offset..offset + rows * dim].to_vec();
                    offset += rows * dim;
                    let adapted = Self::logits_tensor_like(data, shape, &base)?;
                    slots[i] = Slot::Done(
                        request_id,
                        StepOutcome {
                            logits: Some(Arc::new(adapted)),
                            accepted_tokens,
                            speculative: false,
                            emitted_token_ids: Vec::new(),
                        },
                    );
                }
            }
        }

        Ok(slots
            .into_iter()
            .map(|slot| match slot {
                Slot::Done(id, outcome) => (id, outcome),
                Slot::Staged { .. } => unreachable!("staged slot left unfilled by phase B"),
            })
            .collect())
    }
}

/// Exact text of the blocks registered by one prefill pass, indexed like
/// `blocks[skip_blocks..]`.
///
/// `input_ids` may have been rewritten by admission to
/// `cached ++ incoming[incoming_tokens..]` (`alignment`): from the seam on,
/// token `k` carries the bytes of original token
/// `incoming_tokens + (k - cached_tokens)`. Blocks before the seam were seeded
/// from the cache and are never registered, so the head needs no mapping.
fn decoded_blocks_for_registration(
    input_ids: &[u32],
    token_bytes: &grim_scheduler::TokenBytes,
    alignment: Option<grim_scheduler::TextAlignment>,
    skip_blocks: usize,
    total_blocks: usize,
) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(total_blocks.saturating_sub(skip_blocks));
    for b in skip_blocks..total_blocks {
        let start = b * grim_memory::BLOCK_SIZE;
        let end = (start + grim_memory::BLOCK_SIZE).min(input_ids.len());
        let mut text = Vec::new();
        for k in start..end {
            let piece = match alignment {
                Some(a) if k >= a.cached_tokens => a.incoming_tokens + (k - a.cached_tokens),
                // Head tokens are seeded, not registered; index unchanged is
                // the only honest fallback if a caller ever reaches one.
                Some(_) => k,
                None => k,
            };
            if let Some(p) = token_bytes.piece(piece) {
                text.extend_from_slice(p);
            }
        }
        out.push(text);
    }
    out
}

#[cfg(test)]
mod scheduler_fallback_tests {
    use super::*;

    fn tiny_cpu_llama() -> Box<dyn grim_core::model::CausalLm> {
        Box::new(grim_models_transformer::Llama::random(
            grim_tensor::Device::Cpu,
            grim_models_transformer::LlamaConfig {
                vocab_size: 32,
                hidden_size: 16,
                num_heads: 2,
                num_kv_heads: 1,
                head_dim: 8,
                num_layers: 1,
                intermediate_size: 32,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                partial_rotary_factor: 1.0,
                yarn: None,
                max_seq_len: 32,
                ..Default::default()
            },
        ))
    }

    fn prefilled_engine() -> Engine {
        let mut engine = Engine::new(EngineConfig::default());
        engine.register_model("small", tiny_cpu_llama());
        engine
            .enqueue_request(grim_scheduler::Request {
                id: 1,
                prompt_tokens: 2,
                input_ids: Some(vec![3, 5]),
                max_new_tokens: 1,
                ..Default::default()
            })
            .expect("enqueue");
        engine.tick().expect("prefill tick");
        engine
    }

    fn decode_tensors(token: f32, pos: f32) -> (grim_tensor::Tensor, grim_tensor::Tensor) {
        let ids = grim_backend_cpu::cpu_tensor(vec![token], grim_tensor::Shape::new(vec![1]));
        let positions = grim_backend_cpu::cpu_tensor(vec![pos], grim_tensor::Shape::new(vec![1]));
        (ids, positions)
    }

    #[test]
    fn cpu_prefill_does_not_arm_rocm_watchdog() {
        // WATCHDOG_ARMED is process-global; serialize with the GPU-tier tests.
        let _lock = grim_backend_rocm::gpu_test_lock();
        grim_backend_rocm::disarm_rocm_watchdog();
        let engine = prefilled_engine();
        assert!(
            !grim_backend_rocm::watchdog_armed(),
            "a CPU prefill must not arm the ROCm watchdog"
        );
        // The predicates agree: this model is on CPU.
        assert!(!engine.request_device_is_rocm(1));
        assert!(!engine.any_rocm_model());
    }

    #[test]
    fn graph_capture_gate_requires_rocm_and_device_opt_in() {
        assert!(scheduler_graph_capture_enabled(
            &grim_tensor::Device::Rocm(0),
            true
        ));
        assert!(!scheduler_graph_capture_enabled(
            &grim_tensor::Device::Rocm(0),
            false
        ));
        assert!(!scheduler_graph_capture_enabled(
            &grim_tensor::Device::Cpu,
            true
        ));
    }

    /// Mutation gate: the capture identity must change when the LoRA adapter
    /// set or the speculative (MTP) strategy changes. Dropping either
    /// component makes one of these inequalities fail, which is exactly the
    /// stale-graph replay the key exists to prevent.
    #[test]
    fn graph_capture_identity_partitions_on_lora_and_mtp() {
        let plain = graph_capture_identity(1, "m", &[], Strategy::Plain);
        let lora = graph_capture_identity(1, "m", &[7], Strategy::Plain);
        let mtp = graph_capture_identity(1, "m", &[], Strategy::NativeMtp);
        assert_ne!(plain, lora, "adapter set must partition the graph cache");
        assert_ne!(plain, mtp, "MTP strategy must partition the graph cache");
        // Same configuration is stable and adapter order does not matter.
        assert_eq!(plain, graph_capture_identity(1, "m", &[], Strategy::Plain));
        assert_eq!(
            graph_capture_identity(1, "m", &[7, 3], Strategy::Plain),
            graph_capture_identity(1, "m", &[3, 7], Strategy::Plain)
        );
        assert_ne!(
            graph_capture_identity(1, "m", &[7], Strategy::Plain),
            graph_capture_identity(1, "m", &[8], Strategy::Plain)
        );
    }

    /// C1 route-assertion link: the scheduler pushes the registry entry's
    /// Small-M policy around a served forward, so the dispatch-facing
    /// accessors read it inside the forward and the stack is clean after.
    #[test]
    fn served_forward_pushes_the_registry_small_m_policy() {
        let mut engine = prefilled_engine();
        assert!(
            engine.enter_model_small_m_policy("small").is_none(),
            "no policy installed yet"
        );
        let mut p = grim_core::small_m::SmallMPolicy::seed(grim_core::small_m::ModelFlavor::Inkling2Mini);
        p.format.dot4 = false;
        let handle = std::sync::Arc::new(grim_core::small_m::SmallMPolicyCell::new(p));
        assert!(engine.install_model_small_m_policy("small", handle));
        {
            let _g = engine
                .enter_model_small_m_policy("small")
                .expect("policy guard for an installed handle");
            assert!(!grim_core::small_m::current_format_params().unwrap().dot4);
        }
        assert!(grim_core::small_m::current_small_m_policy().is_none());
    }

    /// M6: on a non-ROCm device the graph-capture path must degrade to the
    /// eager step with identical logits and no stored graph. A fallback that
    /// silently corrupts (or panics) instead of matching `drive_forward`
    /// would hide here — this pins equivalence.
    #[test]
    fn graph_capture_falls_back_to_eager_with_identical_logits_on_cpu() {
        let mut eager_engine = prefilled_engine();
        let mut graph_engine = prefilled_engine();
        let (ids, positions) = decode_tensors(7.0, 2.0);

        let eager = eager_engine
            .drive_forward("small", 1, &ids, &positions)
            .expect("eager forward");
        let via_capture = graph_engine
            .drive_forward_graph_capture("small", 1, &ids, &positions, "test-key")
            .expect("graph-capture path must fall back, not fail");

        assert!(
            graph_engine.decode_graphs.is_empty(),
            "CPU fallback must not store a decode graph"
        );
        let a = eager.logits.expect("eager logits").to_vec_f32().unwrap();
        let b = via_capture
            .logits
            .expect("capture logits")
            .to_vec_f32()
            .unwrap();
        assert_eq!(a.len(), b.len());
        assert_eq!(a, b, "fallback logits must equal eager logits exactly");
    }
}

#[cfg(test)]
mod scheduler_fallback_gpu_tests {
    use super::*;
    use std::sync::Arc;

    fn gpu_dev() -> Option<Arc<grim_backend_rocm::RocmDevice>> {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            return None;
        }
        grim_backend_rocm::RocmDevice::try_new(0).ok().map(Arc::new)
    }

    /// Opt into graph capture for the engine fallback legs below. The shared
    /// device singleton snapshots the flag at first construction, so this
    /// must run before any `shared(0)` use in the process; when another test
    /// already built it without the flag, there is nothing honest to do but
    /// skip (the CPU test covers the disabled branch instead).
    /// Returns the previous value for restoration.
    fn capture_env() -> Option<String> {
        // SAFETY: gpu_test_lock serializes this binary's GPU tests; no other
        // thread here mutates process env during the window.
        unsafe {
            let prev = std::env::var("GRIM_CAPTURE_GRAPH").ok();
            std::env::set_var("GRIM_CAPTURE_GRAPH", "1");
            prev
        }
    }

    fn restore_capture_env(prev: Option<String>) {
        // SAFETY: same serialization window as `capture_env`.
        unsafe {
            match prev {
                Some(v) => std::env::set_var("GRIM_CAPTURE_GRAPH", v),
                None => std::env::remove_var("GRIM_CAPTURE_GRAPH"),
            }
        }
    }

    fn rocm_tensor(
        dev: &grim_backend_rocm::RocmDevice,
        data: Vec<f32>,
        shape: grim_tensor::Shape,
    ) -> grim_tensor::Tensor {
        use grim_tensor::CoreTensorOps;
        let storage = dev
            .from_cpu(&data, &shape, grim_tensor::DType::F32)
            .unwrap();
        grim_tensor::Tensor::new(
            Arc::from(storage),
            shape,
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            grim_tensor::Device::Rocm(0),
        )
    }

    fn rocm_linear(
        dev: &grim_backend_rocm::RocmDevice,
        rows: usize,
        cols: usize,
        seed: f32,
    ) -> grim_nn::Linear {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + 1) as f32) * 0.37 + seed).sin() * 0.2)
            .collect();
        grim_nn::Linear::from_tensor(
            rocm_tensor(dev, w, grim_tensor::Shape::new(vec![rows, cols])),
            None,
        )
    }

    fn rocm_norm(dev: &grim_backend_rocm::RocmDevice, dim: usize) -> grim_nn::RmsNorm {
        grim_nn::RmsNorm::new(
            rocm_tensor(dev, vec![1.0f32; dim], grim_tensor::Shape::new(vec![dim])),
            1e-5,
        )
    }

    struct MapProvider {
        tensors: std::collections::HashMap<String, grim_tensor::provider::RawTensor>,
    }

    impl grim_tensor::TensorProvider for MapProvider {
        fn get(
            &self,
            name: &str,
        ) -> std::result::Result<grim_tensor::provider::RawTensor, grim_tensor::Error> {
            self.tensors.get(name).cloned().ok_or_else(|| {
                grim_tensor::Error::Backend(format!("test provider: missing tensor '{name}'"))
            })
        }

        fn meta(
            &self,
            name: &str,
        ) -> std::result::Result<grim_tensor::provider::TensorMeta, grim_tensor::Error> {
            let raw = self.get(name)?;
            Ok(grim_tensor::provider::TensorMeta {
                dtype: raw.dtype,
                provenance: raw.provenance,
                shape: raw.shape,
                fusion_mask: 0,
            })
        }
    }

    fn f32_raw(data: Vec<f32>, shape: Vec<usize>) -> grim_tensor::provider::RawTensor {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        grim_tensor::provider::RawTensor {
            bytes,
            shape,
            dtype: grim_tensor::DType::F32,
            provenance: grim_tensor::QuantProvenance::GrimNative,
        }
    }

    /// Minimal 1-layer Softmax LFM2 on ROCm for fallback-path tests. Dense,
    /// non-MoE, no ShortConv, no fused packs — exercises the engine's graph
    /// plumbing, not model quality. Built through `Lfm2Block::load` (never a
    /// struct literal) so private fields can't break this harness.
    fn tiny_rocm_lfm2(dev: &grim_backend_rocm::RocmDevice) -> grim_models_transformer::Lfm2 {
        use grim_models_transformer::lfm2::{Lfm2, Lfm2AttentionMode, Lfm2Block, Lfm2Config};
        let hidden = 32usize;
        let (nh, nkv, hd, inter, vocab) = (2usize, 1usize, 8usize, 64usize, 32usize);
        let synth = |rows: usize, cols: usize, seed: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i + 1) as f32) * 0.37 + seed).sin() * 0.2)
                .collect()
        };
        let mut map = std::collections::HashMap::new();
        map.insert(
            "attn_norm.weight".to_string(),
            f32_raw(vec![1.0; hidden], vec![hidden]),
        );
        map.insert(
            "attn_q.weight".to_string(),
            f32_raw(synth(nh * hd, hidden, 11.0), vec![nh * hd, hidden]),
        );
        map.insert(
            "attn_k.weight".to_string(),
            f32_raw(synth(nkv * hd, hidden, 22.0), vec![nkv * hd, hidden]),
        );
        map.insert(
            "attn_v.weight".to_string(),
            f32_raw(synth(nkv * hd, hidden, 33.0), vec![nkv * hd, hidden]),
        );
        map.insert(
            "attn_output.weight".to_string(),
            f32_raw(synth(hidden, nh * hd, 44.0), vec![hidden, nh * hd]),
        );
        map.insert(
            "attn_q_norm.weight".to_string(),
            f32_raw(vec![1.0; hd], vec![hd]),
        );
        map.insert(
            "attn_k_norm.weight".to_string(),
            f32_raw(vec![1.0; hd], vec![hd]),
        );
        map.insert(
            "ffn_norm.weight".to_string(),
            f32_raw(vec![1.0; hidden], vec![hidden]),
        );
        map.insert(
            "ffn_gate.weight".to_string(),
            f32_raw(synth(inter, hidden, 55.0), vec![inter, hidden]),
        );
        map.insert(
            "ffn_up.weight".to_string(),
            f32_raw(synth(inter, hidden, 66.0), vec![inter, hidden]),
        );
        map.insert(
            "ffn_down.weight".to_string(),
            f32_raw(synth(hidden, inter, 77.0), vec![hidden, inter]),
        );
        let provider = MapProvider { tensors: map };
        let ws = grim_nn::WeightSource::root(&provider, grim_tensor::Device::Rocm(0));
        let cfg = Lfm2Config {
            vocab_size: vocab,
            hidden_size: hidden,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            num_layers: 1,
            intermediate_size: inter,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            n_shortconv_l_cache: 0,
            is_recr: vec![false],
            n_layer_dense_lead: 1,
            n_expert: 0,
            n_expert_used: 1,
            n_ff_exp: 0,
            n_embd_out: hidden,
            mxfp4_qkv_attention: false,
            attention_mode: Lfm2AttentionMode::Softmax,
            attention_mode_per_layer: None,
        };
        let block = Lfm2Block::load(&ws, &cfg, 0).expect("synthetic block load");
        block.validate(0).expect("synthetic block coherent");
        Lfm2 {
            cfg,
            device: grim_tensor::Device::Rocm(0),
            tok_embeddings: grim_nn::Embedding {
                weight: rocm_tensor(
                    dev,
                    (0..vocab * hidden)
                        .map(|i| ((i % 13) as f32 * 0.05) - 0.3)
                        .collect(),
                    grim_tensor::Shape::new(vec![vocab, hidden]),
                ),
            },
            layers: vec![block],
            norm: rocm_norm(dev, hidden),
            output: rocm_linear(dev, vocab, hidden, 88.0),
            dense_2_out: None,
            dense_2_out_bias: None,
        }
    }

    /// M6 GPU leg: KV-seed failure must fall back to the eager step — Ok
    /// with finite logits, no stored graph. The seed only Errs when
    /// valid_rows > 0 with missing KV sources (`eager_kv_seed_sources`
    /// fail-closed contract); a fresh session (valid_rows == 0)
    /// legitimately no-op-seeds and captures. So this test prefills to
    /// advance current_pos, then strips the KV state to make the seed
    /// genuinely fail closed.
    #[test]
    #[ignore]
    fn graph_capture_seed_fail_falls_back_to_eager_on_gpu() {
        let Some(dev) = gpu_dev() else {
            eprintln!("Skipping GPU test (set GRIM_RUN_GPU_TESTS=1)");
            return;
        };
        let _guard = grim_backend_rocm::device::util::gpu_test_lock();
        let prev_env = capture_env();
        if !grim_backend_rocm::RocmDevice::shared(0).graph_capture_enabled() {
            eprintln!(
                "Skipping: shared device predates capture opt-in (CPU test covers off-branch)"
            );
            restore_capture_env(prev_env);
            return;
        }
        let lfm2 = tiny_rocm_lfm2(&dev);
        let n_layers = lfm2.cfg.num_layers;
        let mut engine = Engine::new(EngineConfig::default());
        let sess = grim_core::model::CausalLm::new_session(&lfm2);
        engine.register_model("lfm2tiny", Box::new(lfm2));
        engine.sessions.insert(7, sess);

        // Prefill one token through the eager path so current_pos > 0.
        let pre_ids = rocm_tensor(&dev, vec![3.0], grim_tensor::Shape::new(vec![1]));
        let pre_pos = rocm_tensor(&dev, vec![0.0], grim_tensor::Shape::new(vec![1]));
        engine
            .drive_forward("lfm2tiny", 7, &pre_ids, &pre_pos)
            .expect("prefill eager forward");

        // Strip the KV state: current_pos stays > 0 but the seed sources
        // are gone, so the decode-graph seed must fail closed to eager.
        engine
            .sessions
            .get_mut(&7)
            .expect("session 7 present after prefill")
            .set_model_state(Box::new(vec![
                None::<grim_models_transformer::Lfm2LayerCache>;
                n_layers
            ]));

        let ids = rocm_tensor(&dev, vec![5.0], grim_tensor::Shape::new(vec![1]));
        let pos = rocm_tensor(&dev, vec![1.0], grim_tensor::Shape::new(vec![1]));
        let out = engine
            .drive_forward_graph_capture("lfm2tiny", 7, &ids, &pos, "m6-seed-fail")
            .expect("seed failure must fall back to eager, not fail");
        restore_capture_env(prev_env);
        assert!(
            engine.decode_graphs.is_empty(),
            "seed-fail fallback must not store a decode graph"
        );
        let v = out.logits.expect("logits").to_vec_f32().unwrap();
        assert!(!v.is_empty() && v.iter().all(|x| x.is_finite()));
    }

    /// M6 GPU leg: after a real prefill, the capture path (or its eager
    /// fallback) must stay Ok with finite logits; a stored graph must replay
    /// Ok on the next step. Either dispatch is valid — silent corruption or
    /// a hard error is not.
    #[test]
    #[ignore]
    fn graph_capture_prefilled_path_stays_ok_on_gpu() {
        let Some(dev) = gpu_dev() else {
            eprintln!("Skipping GPU test (set GRIM_RUN_GPU_TESTS=1)");
            return;
        };
        let _guard = grim_backend_rocm::device::util::gpu_test_lock();
        let prev_env = capture_env();
        if !grim_backend_rocm::RocmDevice::shared(0).graph_capture_enabled() {
            eprintln!(
                "Skipping: shared device predates capture opt-in (CPU test covers off-branch)"
            );
            restore_capture_env(prev_env);
            return;
        }
        let lfm2 = tiny_rocm_lfm2(&dev);
        let mut engine = Engine::new(EngineConfig::default());
        let sess = grim_core::model::CausalLm::new_session(&lfm2);
        engine.register_model("lfm2tiny", Box::new(lfm2));
        engine.sessions.insert(7, sess);

        // Prefill two tokens through the eager path to populate KV caches.
        for (tok, pos) in [(3.0f32, 0.0f32), (5.0, 1.0)] {
            let ids = rocm_tensor(&dev, vec![tok], grim_tensor::Shape::new(vec![1]));
            let positions = rocm_tensor(&dev, vec![pos], grim_tensor::Shape::new(vec![1]));
            engine
                .drive_forward("lfm2tiny", 7, &ids, &positions)
                .expect("prefill eager forward");
        }
        let ids = rocm_tensor(&dev, vec![7.0], grim_tensor::Shape::new(vec![1]));
        let pos = rocm_tensor(&dev, vec![2.0], grim_tensor::Shape::new(vec![1]));
        let out = engine
            .drive_forward_graph_capture("lfm2tiny", 7, &ids, &pos, "m6-prefilled")
            .expect("capture-or-fallback must stay Ok");
        restore_capture_env(prev_env);
        let v = out.logits.expect("logits").to_vec_f32().unwrap();
        assert!(!v.is_empty() && v.iter().all(|x| x.is_finite()));

        // If a graph was stored, the replay leg must also stay Ok.
        if !engine.decode_graphs.is_empty() {
            let ids2 = rocm_tensor(&dev, vec![9.0], grim_tensor::Shape::new(vec![1]));
            let pos2 = rocm_tensor(&dev, vec![3.0], grim_tensor::Shape::new(vec![1]));
            let out2 = engine
                .drive_forward_graph_capture("lfm2tiny", 7, &ids2, &pos2, "m6-prefilled")
                .expect("replay leg must stay Ok");
            let v2 = out2.logits.expect("logits").to_vec_f32().unwrap();
            assert!(!v2.is_empty() && v2.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    #[ignore]
    fn graph_capture_seeds_shortconv_state_before_replay() {
        let Some(dev) = gpu_dev() else {
            eprintln!("Skipping GPU test (set GRIM_RUN_GPU_TESTS=1)");
            return;
        };
        let _guard = grim_backend_rocm::device::util::gpu_test_lock();
        let prev_env = capture_env();
        if !grim_backend_rocm::RocmDevice::shared(0).graph_capture_enabled() {
            eprintln!("Skipping: shared device predates capture opt-in");
            restore_capture_env(prev_env);
            return;
        }

        let mut lfm2 = tiny_rocm_lfm2(&dev);
        let hidden = lfm2.cfg.hidden_size;
        let l_cache = 3usize;
        lfm2.cfg.n_shortconv_l_cache = l_cache;
        lfm2.cfg.is_recr[0] = true;
        let block = &mut lfm2.layers[0];
        block.wq = None;
        block.wk = None;
        block.wv = None;
        block.wo = None;
        block.attn_q_norm = None;
        block.attn_k_norm = None;
        block.shortconv_in_proj = Some(rocm_linear(&dev, 3 * hidden, hidden, 301.0));
        let conv_data: Vec<f32> = (0..hidden * l_cache)
            .map(|i| ((i % 7) as f32 * 0.03) - 0.1)
            .collect();
        block.shortconv_conv_vec = Some(conv_data.clone());
        block.shortconv_conv = Some(rocm_tensor(
            &dev,
            conv_data,
            grim_tensor::Shape::new(vec![hidden, l_cache]),
        ));
        block.shortconv_out_proj = Some(rocm_linear(&dev, hidden, hidden, 302.0));

        let mut eager_session = grim_core::model::CausalLm::new_session(&lfm2);
        let prefill = [(3.0f32, 0.0f32), (5.0, 1.0)];
        for (token, pos) in prefill {
            let ids = rocm_tensor(&dev, vec![token], grim_tensor::Shape::new(vec![1]));
            let positions = rocm_tensor(&dev, vec![pos], grim_tensor::Shape::new(vec![1]));
            grim_core::model::CausalLm::forward(
                &lfm2,
                eager_session.as_mut(),
                &ids,
                &positions,
                &[],
            )
            .expect("eager shortconv prefill");
        }
        let eager_ids = rocm_tensor(&dev, vec![7.0], grim_tensor::Shape::new(vec![1]));
        let eager_pos = rocm_tensor(&dev, vec![2.0], grim_tensor::Shape::new(vec![1]));
        let eager_logits = grim_core::model::CausalLm::forward(
            &lfm2,
            eager_session.as_mut(),
            &eager_ids,
            &eager_pos,
            &[],
        )
        .expect("eager shortconv decode")
        .to_vec_f32()
        .expect("eager shortconv logits");

        let mut engine = Engine::new(EngineConfig::default());
        let session = grim_core::model::CausalLm::new_session(&lfm2);
        engine.register_model("lfm2shortconv", Box::new(lfm2));
        engine.sessions.insert(7, session);
        for (token, pos) in prefill {
            let ids = rocm_tensor(&dev, vec![token], grim_tensor::Shape::new(vec![1]));
            let positions = rocm_tensor(&dev, vec![pos], grim_tensor::Shape::new(vec![1]));
            engine
                .drive_forward("lfm2shortconv", 7, &ids, &positions)
                .expect("scheduler shortconv prefill");
        }
        let ids = rocm_tensor(&dev, vec![7.0], grim_tensor::Shape::new(vec![1]));
        let pos = rocm_tensor(&dev, vec![2.0], grim_tensor::Shape::new(vec![1]));
        let graph_out = engine
            .drive_forward_graph_capture("lfm2shortconv", 7, &ids, &pos, "shortconv-seed")
            .expect("scheduler graph capture");
        restore_capture_env(prev_env);

        assert!(
            !engine.decode_graphs.is_empty(),
            "ShortConv graph must be stored after successful capture"
        );
        let graph_logits = graph_out
            .logits
            .expect("graph logits")
            .to_vec_f32()
            .expect("graph shortconv logits");
        let mut worst = 0.0f32;
        for (index, (eager, graph)) in eager_logits.iter().zip(&graph_logits).enumerate() {
            worst = worst.max((eager - graph).abs());
            assert!(
                (eager - graph).abs() < 5e-2,
                "ShortConv seed mismatch at {index}: eager={eager}, graph={graph}"
            );
        }
        eprintln!("[scheduler-shortconv-seed] max abs diff = {worst:.6}");
    }
}

/// T2.4 outcome gate: a re-tokenized prompt whose token-id path misses must
/// hit the radix cache through TEXT alignment, while staying within the
/// near-tie / logprob tolerance of the original-text run.
#[cfg(test)]
mod textmatch_outcome_tests {
    use super::*;
    use grim_scheduler::{Request, TextAlignment, TokenBytes};

    /// Serializes every test here: `GRIM_TEXTMATCH` is process-wide.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Near-tie threshold in nats (plan default): a flip is only acceptable
    /// when the reference top-1/top-2 margin is strictly below this.
    const EPSILON: f32 = 0.05;
    /// Maximum allowed change of the reference token's logprob.
    const MAX_LOGPROB_DELTA: f32 = 0.1;
    const VOCAB: usize = 96;

    /// RAII env var guard. Its owner must hold [`ENV_LOCK`]: every test in
    /// this module takes that lock, so none can observe another's value.
    /// Other tests in the binary run concurrently and may call
    /// `textmatch_enabled()`, but they never attach `token_bytes`, so the
    /// aligned path stays inert for them.
    struct EnvGuard(&'static str, Option<std::ffi::OsString>);
    impl EnvGuard {
        fn set(key: &'static str, value: &str) -> Self {
            let prev = std::env::var_os(key);
            // SAFETY: the process environment is shared, so mutating it is
            // unsafe in edition 2024. All tests in this module hold
            // ENV_LOCK for the guard's lifetime; no other code attaches the
            // token provenance that would make the value observable.
            unsafe { std::env::set_var(key, value) };
            Self(key, prev)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            // SAFETY: see EnvGuard::set.
            unsafe {
                match &self.1 {
                    Some(v) => std::env::set_var(self.0, v),
                    None => std::env::remove_var(self.0),
                }
            }
        }
    }

    fn small_llama() -> Box<dyn grim_core::model::CausalLm> {
        Box::new(grim_models_transformer::Llama::random(
            grim_tensor::Device::Cpu,
            grim_models_transformer::LlamaConfig {
                vocab_size: VOCAB,
                hidden_size: 32,
                num_heads: 2,
                num_kv_heads: 1,
                head_dim: 16,
                num_layers: 2,
                intermediate_size: 64,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                partial_rotary_factor: 1.0,
                yarn: None,
                max_seq_len: 256,
                ..Default::default()
            },
        ))
    }

    fn fresh_engine() -> Engine {
        let mut engine = Engine::new(EngineConfig::default());
        engine.register_model("small", small_llama());
        engine
    }

    /// 48-byte fixture text.
    fn text() -> Vec<u8> {
        b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL".to_vec()
    }

    /// Original split: one byte per token over the first `n` bytes, ids 1..=n.
    fn original_ids(n: usize) -> Vec<u32> {
        (0..n).map(|i| 1 + i as u32).collect()
    }

    fn original_pieces(n: usize) -> TokenBytes {
        TokenBytes::from_pieces((0..n).map(|i| vec![text()[i]]))
    }

    /// Re-tokenized split of the SAME text: 2-byte tokens, except a 24-byte
    /// token at bytes 16..40 so the second cached block end (32) is NOT an
    /// incoming token boundary while the first (16) is.
    fn retokenized() -> (Vec<u32>, TokenBytes) {
        let t = text();
        let mut pieces: Vec<Vec<u8>> = Vec::new();
        let mut pos = 0usize;
        while pos < t.len() {
            let len = if pos == 16 { 24 } else { 2 };
            pieces.push(t[pos..(pos + len).min(t.len())].to_vec());
            pos += len;
        }
        let ids: Vec<u32> = (0..pieces.len() as u32).map(|i| 49 + i).collect();
        (ids, TokenBytes::from_pieces(pieces))
    }

    fn feed_token() -> u32 {
        5
    }

    /// Enqueue, prefill + decode `max_new` steps, feeding the same token every
    /// step so runs see identical decode inputs, and collect per-step logits.
    fn run(
        engine: &mut Engine,
        id: u64,
        prompt: Vec<u32>,
        tb: Option<TokenBytes>,
        max_new: usize,
    ) -> Vec<Vec<f32>> {
        engine
            .enqueue_request(Request {
                id,
                prompt_tokens: prompt.len(),
                input_ids: Some(prompt),
                token_bytes: tb,
                max_new_tokens: max_new,
                ..Default::default()
            })
            .expect("enqueue");
        let mut out = Vec::new();
        for _ in 0..=max_new {
            engine.tick().expect("tick");
            if let Some(outcome) = engine.last_outcome(id) {
                if let Some(logits) = &outcome.logits {
                    out.push(logits.to_vec_f32().expect("logits"));
                }
            }
            engine.record_generated_token(id, feed_token());
        }
        out
    }

    /// The distribution at the last processed prompt position: a prefill
    /// outcome has one row per chunk token, a decode outcome one row.
    fn last_row(logits: &[f32], vocab: usize) -> &[f32] {
        &logits[logits.len() - vocab..]
    }

    fn log_softmax(logits: &[f32]) -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|x| (x - max).exp()).sum();
        let lse = max + sum.ln();
        logits.iter().map(|x| x - lse).collect()
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                if x > bv { (i, x) } else { (bi, bv) }
            })
            .0
    }

    /// Top-1 minus top-2 margin in LOGPROB space (nats).
    fn margin_lp(logits: &[f32]) -> f32 {
        let lp = log_softmax(logits);
        let mut top = [f32::NEG_INFINITY; 2];
        for &x in &lp {
            if x > top[0] {
                top[1] = top[0];
                top[0] = x;
            } else if x > top[1] {
                top[1] = x;
            }
        }
        top[0] - top[1]
    }

    /// Every acceptance rule `other` breaks when compared to `reference`.
    /// Empty means the gate accepts.
    fn violations(reference: &[Vec<f32>], other: &[Vec<f32>], vocab: usize) -> Vec<String> {
        let mut out = Vec::new();
        if reference.len() != other.len() {
            out.push(format!(
                "step count {} != {}",
                reference.len(),
                other.len()
            ));
            return out;
        }
        for (step, (r, a)) in reference.iter().zip(other).enumerate() {
            let (r, a) = (last_row(r, vocab), last_row(a, vocab));
            let r_lp = log_softmax(r);
            let a_lp = log_softmax(a);
            let r_tok = argmax(r);
            let delta = (r_lp[r_tok] - a_lp[r_tok]).abs();
            if delta > MAX_LOGPROB_DELTA {
                out.push(format!("step {step}: |logprob delta| = {delta}"));
            }
            if argmax(a) != r_tok && margin_lp(r) >= EPSILON {
                out.push(format!(
                    "step {step}: flip at logprob margin {} >= {EPSILON}",
                    margin_lp(r)
                ));
            }
        }
        out
    }

    /// The rewritten ids spell the original text: the cached half is the
    /// incoming text up to the seam and the tail is the rest.
    fn rewritten_text(rewritten: &[u32], retok_pieces: &[Vec<u8>]) -> Vec<u8> {
        let j = 16 + retok_pieces.len() - rewritten.len();
        let mut out = text()[..16].to_vec();
        for p in &retok_pieces[j..] {
            out.extend_from_slice(p);
        }
        out
    }

    /// Scenario 1: text match hits where the id path misses, the rewrite is
    /// text-identical, and the seeded run equals a full-prefill run of the
    /// SAME rewritten ids (validates the seeded KV without a checkpoint).
    fn gate(hits_where_ids_miss: &mut bool, seeded_matches_prefill: &mut bool) {
        let (retok_ids, retok_bytes) = retokenized();
        let retok_pieces: Vec<Vec<u8>> = retok_bytes.pieces().map(<[u8]>::to_vec).collect();

        // Original-text reference run (cold).
        let mut reference_engine = fresh_engine();
        let reference = run(
            &mut reference_engine,
            1,
            original_ids(48),
            Some(original_pieces(48)),
            2,
        );
        reference_engine.finish_request(1);

        // Warm engine: register the original prompt, then resubmit the text
        // with a different token split.
        let mut warm = fresh_engine();
        run(&mut warm, 1, original_ids(48), Some(original_pieces(48)), 0);
        warm.finish_request(1);
        let (_, hits_before, tokens_before) = warm.radix_cache_telemetry();
        assert_eq!(
            (hits_before, tokens_before),
            (0, 0),
            "the id path alone must miss the re-tokenized prompt"
        );
        let aligned = run(&mut warm, 2, retok_ids, Some(retok_bytes), 2);
        let rewritten = warm
            .request_input_ids
            .get(&2)
            .cloned()
            .expect("aligned request carries ids");
        let (_, hits, hit_tokens) = warm.radix_cache_telemetry();
        assert_eq!(hits, 1, "text match must consume the prefix");
        assert_eq!(
            hit_tokens, 16,
            "exactly the first cached block may be reused (second block end is not an incoming boundary)"
        );
        warm.finish_request(2);
        *hits_where_ids_miss = hit_tokens > 0;

        // (a) the rewrite is text-identical.
        assert_eq!(
            rewritten_text(&rewritten, &retok_pieces),
            text(),
            "rewritten prompt must spell the original text"
        );

        // (b) seeded run vs full prefill of the SAME rewritten ids.
        let mut cold_engine = fresh_engine();
        let cold = run(&mut cold_engine, 3, rewritten, None, 2);
        cold_engine.finish_request(3);
        let broken = violations(&cold, &aligned, VOCAB);
        assert!(
            broken.is_empty(),
            "seeded run must match a full-prefill run of the same ids: {broken:?}"
        );
        *seeded_matches_prefill = broken.is_empty();

        // The plan's original-text acceptance as well.
        let broken = violations(&reference, &aligned, VOCAB);
        assert!(broken.is_empty(), "gate must accept the aligned run: {broken:?}");

        eprintln!(
            "[textmatch-gate] platform=CPU model=Llama::random(vocab={VOCAB},hidden=32,layers=2) \
             block=16 hit_tokens={hit_tokens} text_identical=true seeded_eq_prefill=true"
        );
    }

    /// Scenario 2: force the id path. Same fixture, gate off -> hit counter 0.
    fn mutation_id_path() {
        let mut id_only = fresh_engine();
        run(&mut id_only, 1, original_ids(48), Some(original_pieces(48)), 0);
        id_only.finish_request(1);
        let (retok_ids, retok_bytes) = retokenized();
        run(&mut id_only, 2, retok_ids, Some(retok_bytes), 2);
        let (_, hits_off, tokens_off) = id_only.radix_cache_telemetry();
        assert_eq!(
            (hits_off, tokens_off),
            (0, 0),
            "mutation: with the gate off the id path must miss (hit counter 0)"
        );
        id_only.finish_request(2);
    }

    /// Scenario 3: force a non-boundary match. The unbounded walk matches a
    /// cached second block that ends mid-token; the text-identity check in the
    /// rewrite rejects exactly that (the last full incoming boundary is
    /// earlier than the matched cached text).
    fn mutation_non_boundary() {
        let (retok_ids, retok_bytes) = retokenized();
        let piece_vecs: Vec<Vec<u8>> = retok_bytes.pieces().map(<[u8]>::to_vec).collect();
        let pieces: Vec<&[u8]> = piece_vecs.iter().map(Vec::as_slice).collect();

        let mut warm = fresh_engine();
        run(&mut warm, 1, original_ids(32), Some(original_pieces(32)), 0);
        warm.finish_request(1);
        let mutated = {
            let pool = warm.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.match_prefix_decoded_unbounded(&pieces)
        };
        // The same mutation through the REAL rewrite: the unbounded walk is
        // taken, and the text-identity check must reject the request without
        // touching any field.
        let mut probe = Request {
            id: 9,
            prompt_tokens: retok_ids.len(),
            input_ids: Some(retok_ids.clone()),
            token_bytes: Some(retok_bytes.clone()),
            ..Default::default()
        };
        let before_ids = probe.input_ids.clone();
        assert!(
            !warm.align_request_text_mode(&mut probe, true),
            "non-boundary match must be rejected by align_request_text"
        );
        assert_eq!(probe.input_ids, before_ids, "rejected rewrite must not mutate");
        assert!(probe.text_alignment.is_none());
        assert_eq!(probe.prompt_tokens, retok_ids.len());
        assert_eq!(mutated.blocks.len(), 2, "unbounded walk takes both blocks");
        // The identity check the rewrite runs: tb.boundary(j) must equal the
        // matched byte count. It does not, so `align_request_text` rejects.
        let seam = retok_bytes.boundary(mutated.incoming_tokens);
        assert_ne!(
            seam,
            Some(mutated.matched_bytes),
            "mutation must break text identity at the seam"
        );
        // The splice really is corrupted text.
        let mut spliced = text()[..mutated.cached_token_ids.len()].to_vec();
        for p in &pieces[mutated.incoming_tokens..] {
            spliced.extend_from_slice(p);
        }
        assert_ne!(spliced, text(), "non-boundary splice duplicates bytes");
        // (b) alone cannot catch it: the corrupted ids are self-consistent, a
        // seeded run of them would match their own full prefill. That is why
        // the identity check (a) is the load-bearing one for this mutation.
        let mut corrupted = mutated.cached_token_ids.clone();
        corrupted.extend_from_slice(&retok_ids[mutated.incoming_tokens..]);
        assert_eq!(corrupted.len(), 32 + retok_ids.len() - mutated.incoming_tokens);
    }

    /// ONE test: the env gate is process-wide, so every scenario that needs it
    /// runs inside a single lock+guard.
    #[test]
    fn textmatch_gate() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::set("GRIM_TEXTMATCH", "1");
        let (mut hits, mut seeded) = (false, false);
        gate(&mut hits, &mut seeded);
        assert!(hits && seeded);
        mutation_non_boundary();
        drop(_env);
        mutation_id_path();
    }

    /// A5 on a REAL checkpoint: the toy model's margins are ~0.005 nats, too
    /// flat to prove a corruption can be told apart from a re-tokenization.
    /// MiniCPM5-1B (llama arch, byte-level BPE) is loaded on CPU and the same
    /// text is submitted twice: once as encoded whole, once encoded in two
    /// chunks (a different token split at the seam, identical text).
    ///
    /// Skipped when the checkpoint is absent, like the other model journeys.
    #[test]
    fn real_checkpoint_text_match_gate() {
        use grim_format::GgufProvider;
        // Expensive (minutes on CPU): only when a checkpoint is named.
        let Ok(path) = std::env::var("GRIM_TEXTMATCH_MODEL") else {
            eprintln!("[test-skip] set GRIM_TEXTMATCH_MODEL to run the real-checkpoint gate");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("[test-skip] {path} not present");
            return;
        }
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::set("GRIM_TEXTMATCH", "1");

        let model = crate::model_loader::load_model_from_gguf(&path, grim_tensor::Device::Cpu)
            .expect("load MiniCPM5 on CPU");
        let provider = GgufProvider::open(&path).expect("open gguf");
        let tok = provider.tokenizer().expect("tokenizer");
        let mut engine = Engine::new(EngineConfig::default());
        engine.register_model("real", model);

        let text = "The quick brown fox jumps over the lazy dog. \
                    Pack my box with five dozen liquor jugs. \
                    How vexingly quick daft zebras jump!";
        let t_ids = tok.encode(text);
        let t_pieces: Vec<Vec<u8>> = t_ids.iter().map(|&id| tok.token_bytes(id)).collect();
        assert_eq!(t_pieces.concat(), text.as_bytes(), "whole encode is byte-exact");
        // Split INSIDE a word near the middle: a space is already a hard
        // pre-token boundary, so the split would be identical. Byte-level BPE
        // has no dummy prefix, so a mid-word suffix still encodes exactly.
        let k = (0..text.len())
            .filter(|&i| text.is_char_boundary(i) && text.as_bytes()[i] != b' ')
            .min_by_key(|&i| i.abs_diff(text.len() / 2))
            .expect("text has a mid-word position");
        let u_ids: Vec<u32> = tok
            .encode(&text[..k])
            .into_iter()
            .chain(tok.encode(&text[k..]))
            .collect();
        let u_pieces: Vec<Vec<u8>> = u_ids.iter().map(|&id| tok.token_bytes(id)).collect();
        assert_eq!(u_pieces.concat(), text.as_bytes(), "split encode is byte-exact");
        assert_ne!(t_ids, u_ids, "the seam must change the token split");

        // Reference run of the original text (also populates the cache).
        let vocab = tok.tokens.len();
        let reference = run(
            &mut engine,
            1,
            t_ids.clone(),
            Some(TokenBytes::from_pieces(t_pieces)),
            1,
        );
        engine.finish_request(1);
        // The re-tokenized submission.
        let aligned = run(
            &mut engine,
            2,
            u_ids.clone(),
            Some(TokenBytes::from_pieces(u_pieces.clone())),
            1,
        );
        let rewritten = engine.request_input_ids.get(&2).cloned().expect("ids");
        let (_, hits, hit_tokens) = engine.radix_cache_telemetry();
        engine.finish_request(2);
        assert_eq!(hits, 1, "text match must consume the prefix");
        assert!(hit_tokens > 0, "must reuse at least one block");

        // (b) seeded run vs full prefill of the SAME rewritten ids.
        let mut cold_engine = Engine::new(EngineConfig::default());
        cold_engine.register_model(
            "real",
            crate::model_loader::load_model_from_gguf(&path, grim_tensor::Device::Cpu)
                .expect("load second copy"),
        );
        let cold = run(&mut cold_engine, 3, rewritten, None, 1);
        let seeded_broken = violations(&cold, &aligned, vocab);

        // (i) original-text comparison: margins/deltas per step.
        let text_broken = violations(&reference, &aligned, vocab);
        let mut max_margin = 0.0f32;
        let mut max_delta = 0.0f32;
        let mut flips = 0;
        for (r, a) in reference.iter().zip(&aligned) {
            let (r, a) = (last_row(r, vocab), last_row(a, vocab));
            let (rl, al) = (log_softmax(r), log_softmax(a));
            let rt = argmax(r);
            max_delta = max_delta.max((rl[rt] - al[rt]).abs());
            max_margin = max_margin.max(margin_lp(r));
            if argmax(a) != rt {
                flips += 1;
            }
        }
        eprintln!(
            "[real-gate] hit_tokens={hit_tokens} flips={flips} max_margin={max_margin:.4} \
             max_delta={max_delta:.4} text_violations={text_broken:?} \
             seeded_violations={seeded_broken:?}"
        );
        assert!(
            seeded_broken.is_empty(),
            "seeded run must match full prefill of the same ids: {seeded_broken:?}"
        );

        // The gate's ability to FAIL on this model: lie about the first
        // cached block's text. The rewrite then splices ids that do not spell
        // the request's text; the original-text comparison must catch it.
        let first_block = {
            let pool = engine.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            *pool.match_prefix(&t_ids).0.first().expect("cached block")
        };
        let lie: Vec<u8> = u_pieces[..2].concat();
        {
            let mut pool = engine.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.overwrite_prefix_decoded_for_test(first_block, lie);
        }
        let lied = run(
            &mut engine,
            4,
            u_ids.clone(),
            Some(TokenBytes::from_pieces(u_pieces)),
            1,
        );
        let lied_rewritten = engine.request_input_ids.get(&4).cloned().expect("ids");
        engine.finish_request(4);
        let lie_broken = violations(&reference, &lied, vocab);
        // (b) cannot see the lie: the corrupted ids are self-consistent.
        let mut lied_cold_engine = Engine::new(EngineConfig::default());
        lied_cold_engine.register_model(
            "real",
            crate::model_loader::load_model_from_gguf(&path, grim_tensor::Device::Cpu)
                .expect("load third copy"),
        );
        let lied_cold = run(&mut lied_cold_engine, 5, lied_rewritten, None, 1);
        let lied_seeded_broken = violations(&lied_cold, &lied, vocab);
        eprintln!(
            "[real-gate-lie] text_violations={lie_broken:?} seeded_violations={lied_seeded_broken:?}"
        );
        assert!(
            !lie_broken.is_empty(),
            "a lying text index must fail the original-text gate"
        );

    }

    /// A6: the REAL admission rewrite keeps every prompt-shaped field
    /// consistent, and corrupting any ONE of them is detected.
    #[test]
    fn every_rewritten_field_is_checked() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::set("GRIM_TEXTMATCH", "1");

        let engine = fresh_engine();
        // Cache a 32-token prefix (two blocks) whose text is the first 32
        // bytes of the fixture.
        let cached_ids: Vec<u32> = (1..=32).collect();
        let t = text();
        {
            let mut pool = engine.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.insert_prefix_decoded_at(
                &cached_ids,
                &[t[..16].to_vec(), t[16..32].to_vec()],
                &[100, 101],
                0,
            );
        }
        let (incoming_ids, incoming_tb) = retokenized();
        let original_len = incoming_ids.len();
        let mut req = Request {
            id: 7,
            prompt_tokens: original_len,
            input_ids: Some(incoming_ids),
            token_bytes: Some(incoming_tb),
            max_new_tokens: 0,
            turn_boundaries: vec![0, 5, 12, 20],
            ..Default::default()
        };
        assert!(engine.align_request_text(&mut req), "fixture must align");
        let rewritten: Vec<u32> = req.input_ids.clone().expect("rewritten ids");
        assert_eq!(rewritten.len(), 21, "16 cached ids + 5 incoming tokens");
        assert_eq!(req.prompt_tokens, 21);
        assert_eq!(
            req.turn_boundaries,
            vec![0, 20],
            "inside-region boundary dropped, later one shifted, out-of-range one clamped away"
        );
        assert_eq!(
            req.text_alignment,
            Some(TextAlignment {
                cached_tokens: 16,
                incoming_tokens: 8
            })
        );
        assert_eq!(req.consumed_tokens, 0);
        // A second alignment attempt on an already-aligned request is a no-op.
        let before = req.input_ids.clone();
        assert!(!engine.align_request_text(&mut req));
        assert_eq!(req.input_ids, before);

        // The invariant every consumer relies on; the server-side sampling
        // history is passed alongside because it is updated from these ids.
        fn consistent(req: &Request, history: &[u32], original_len: usize) -> bool {
            req.prompt_ids_agree()
                && req.consumed_tokens == 0
                && history == req.input_ids.as_deref().unwrap_or(&[])
                && req.turn_boundaries.iter().all(|&b| b <= req.prompt_tokens)
                && req.turn_boundaries.first() == Some(&0)
                && req.text_alignment.is_some()
                && req.token_bytes.as_ref().map_or(0, TokenBytes::len) == original_len
        }
        let history = rewritten.clone();
        assert!(consistent(&req, &history, original_len), "baseline must pass");

        let mut bad = req.clone();
        bad.prompt_tokens += 1;
        assert!(!consistent(&bad, &history, original_len), "prompt_tokens mutation must fail");

        let mut bad = req.clone();
        bad.input_ids.as_mut().unwrap().pop();
        assert!(!consistent(&bad, &history, original_len), "request_input_ids mutation must fail");

        let mut bad = req.clone();
        bad.consumed_tokens = 8;
        assert!(!consistent(&bad, &history, original_len), "consumed_tokens mutation must fail");

        let mut bad_history = history.clone();
        bad_history.push(0);
        assert!(
            !consistent(&req, &bad_history, original_len),
            "REQUEST_HISTORIES mutation must fail"
        );

        let mut bad = req.clone();
        bad.turn_boundaries.push(req.prompt_tokens + 1);
        assert!(!consistent(&bad, &history, original_len), "turn_boundaries mutation must fail");

        // Context guard: the model's context, with the intended output
        // budget, bounds the rewrite.
        let model_ctx = engine
            .model("small")
            .expect("registered model")
            .model
            .target()
            .config()
            .context_length() as usize;
        assert!(model_ctx > 0, "fixture model declares its context");
        let fresh = |max_new: usize, reserve: usize| Request {
            id: 8,
            prompt_tokens: retokenized().0.len(),
            input_ids: Some(retokenized().0),
            token_bytes: Some(retokenized().1),
            max_new_tokens: max_new,
            generation_reserve: reserve,
            ..Default::default()
        };
        // The reserve is the ONLY input to the guard: a huge scheduler
        // max_new_tokens (admission accounting) must not veto alignment...
        let mut scoped = fresh(model_ctx + 1, 0);
        assert!(
            engine.align_request_text(&mut scoped),
            "the guard must ignore max_new_tokens"
        );
        // ...while a huge reserve must.
        let mut guarded = fresh(0, model_ctx + 1);
        assert!(
            !engine.align_request_text(&mut guarded),
            "context guard mutation must reject the rewrite"
        );
    }
}
