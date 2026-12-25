//! Scheduler loops: prefill/decode drives, graph capture, bucket groups, step.

use crate::*;
use grim_models_transformer::DecodeGraphModel;

fn scheduler_graph_capture_enabled(
    device: &grim_tensor::Device,
    device_capture_enabled: bool,
) -> bool {
    matches!(device, grim_tensor::Device::Rocm(_)) && device_capture_enabled
}

/// Read-only facts about the KV block pool, captured under one lock at the
/// start of a tick so per-request decisions do not re-acquire the pool mutex.
///
/// Mutations (claim / register / demote / pin) still take the lock: the
/// session's `PagedKvCache` shares the same mutex, so it can never be held
/// across a forward pass. The snapshot only covers reads that are stable for
/// the duration of a tick (attachment state today; more facts as callers
/// need them).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BlockPoolSnapshot {
    /// A host/NVMe spill tier is attached, so demote-before-drop does work.
    has_spill: bool,
}

impl BlockPoolSnapshot {
    fn capture(pool: &std::sync::Mutex<KvBlockPool>) -> Self {
        let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        Self {
            has_spill: guard.has_spill(),
        }
    }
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
        // One pool read for the whole tick: the per-request paths below take
        // this instead of re-locking for facts that cannot change mid-tick.
        let pool_snapshot = BlockPoolSnapshot::capture(&self.block_pool);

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
            let n_prefilled = self.drive_prefill(id, &pool_snapshot)?;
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
        // chunked_prefill_size. The controller is control logic on the hot
        // path: it runs at most once per `TuneCadence::INTERVAL_TICKS` ticks
        // and only after a tick that carried work, so idle ticks cost nothing.
        let material = had_prefill || decode_count > 0;
        if self.config.settings.tune.should_tune(material) {
            let tuned_params = self.self_tuning_controller.tune_all();
            self.scheduler.max_batched_tokens = tuned_params.max_batched_tokens;
            self.scheduler.chunked_prefill_size = tuned_params.chunked_prefill_size;
            // Speculative block length and KV compression bit width are stored
            // on the engine for the speculative wrapper to pick up at decode time.
            self.tuned_speculative_block_len = tuned_params.speculative_block_len;
            self.tuned_kv_compression_bit_width = tuned_params.kv_compression_bit_width;
        }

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
    pub(crate) fn drive_prefill(&mut self, id: u64, snapshot: &BlockPoolSnapshot) -> Result<usize> {
        grim_backend_rocm::set_prefill_in_flight(true);
        let outcome = self.drive_prefill_inner(id, snapshot);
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

    pub(crate) fn drive_prefill_inner(
        &mut self,
        id: u64,
        snapshot: &BlockPoolSnapshot,
    ) -> Result<usize> {
        tracing::debug!(
            "[pin-dbg] prefill req {id} session_recorded={}",
            self.request_session.contains_key(&id)
        );
        // Chunked prefill (F9 follow-on): the scheduler may carry several running copies of `id` (one per
        // pass, each with the cumulative consumed count), so take the LATEST bound, not the first copy's.
        let mut prompt_tokens = None;
        let mut consumed_tokens = 0usize;
        for r in self.scheduler.running.iter().filter(|r| r.id == id) {
            prompt_tokens = Some(r.prompt_tokens);
            consumed_tokens = consumed_tokens.max(r.consumed_tokens);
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
        if already0 == 0 && has_real_ids && !full_input.is_empty() {
            if let Some(&sess_hash) = self.request_session.get(&id) {
                if let Some(prev) = self.last_session_prompt.get(&sess_hash) {
                    self.divergence_sigs.observe_prompt_pair(prev, &full_input);
                }
                let splits = self.divergence_sigs.find_split_points(&full_input);
                if !splits.is_empty() {
                    self.sig_splits += splits.len() as u64;
                }
                self.last_session_prompt
                    .insert(sess_hash, full_input.clone());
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
                if !ckpt_hit {
                    if let Some(ref store) = self.disk_prefix_store {
                        let model_fp = {
                            let mut h = std::collections::hash_map::DefaultHasher::new();
                            std::hash::Hash::hash(
                                self.request_model_ids
                                    .get(&id)
                                    .map(String::as_str)
                                    .unwrap_or(""),
                                &mut h,
                            );
                            std::hash::Hasher::finish(&h)
                        };
                        let env_hash = grim_memory::ModelEnvFingerprint::compute(
                            None,
                            grim_memory::PrefixKvDtype::F32,
                            0,
                            false,
                            "",
                        );
                        let tok_hash = {
                            let mut h = std::collections::hash_map::DefaultHasher::new();
                            std::hash::Hash::hash(&full_input, &mut h);
                            std::hash::Hasher::finish(&h)
                        };
                        match store.load_with_env(model_fp, env_hash, tok_hash) {
                            Ok(Some(loaded)) => {
                                // Hybrid-free gate: only checkpoint bytes that are
                                // F32 KV for attention layers with no recurrent
                                // state may be consumed (see L3 prefix-TTFT plan).
                                match loaded.validate() {
                                    Ok(()) => {
                                        ckpt_hit = true;
                                        ckpt_skip_tokens = loaded.meta.prefix_len;
                                    }
                                    Err(reject) => log::warn!(
                                        "[grim-engine] disk prefix checkpoint rejected for req {id}: {reject}"
                                    ),
                                }
                            }
                            Ok(None) => {}
                            Err(e) => log::warn!(
                                "[grim-engine] disk prefix load failed for req {id}: {e}"
                            ),
                        }
                    }
                }
                if ckpt_hit {
                    self.conv_ckpt_hits += 1;
                }
            }
            if ckpt_skip_tokens >= grim_memory::BLOCK_SIZE && !self.model_uses_hybrid_kv(id) {
                let cap = full_input.len().saturating_sub(1);
                let aligned = ckpt_skip_tokens.min(cap);
                let aligned = aligned - (aligned % grim_memory::BLOCK_SIZE);
                if aligned > 0 {
                    self.prefill_progress.insert(id, aligned);
                }
            }
        }

        let mut already = already0;
        if self.radix_enabled && already0 == 0 && has_real_ids && !full_input.is_empty() {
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
                        let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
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

            let seed_ok =
                skip_tokens >= grim_memory::BLOCK_SIZE && (!hybrid || hybrid_snapshot.is_some());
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
                        if let Some(gm) =
                            inner_any.downcast_ref::<grim_models_transformer::Qwen35>()
                        {
                            let _ = gm.attach_decode_graph_arenas(session.as_mut(), &g.buffers);
                        } else if let Some(gm) =
                            inner_any.downcast_ref::<grim_models_transformer::Lfm2>()
                        {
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
                            let cadence_chunks = self.config.settings.snapshot_chunk_cadence;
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
                // The disk checkpoint format carries attention KV pages only:
                // recurrent state (GDN matrices, short-conv rings) has no
                // representation here, and the consume path refuses hybrid
                // models anyway. Saving for a hybrid model would persist a
                // checkpoint that can never be restored - skip it instead.
                if let Some(ref store) = self.disk_prefix_store {
                    if self.model_uses_hybrid_kv(id) {
                        log::debug!("[grim-engine] disk prefix save skipped for hybrid req {id}");
                    } else {
                        let mut kv_bytes = Vec::new();
                        let mut num_attn_layers = 0u32;
                        if let Some(session) = self.sessions.get(&id) {
                            if let (Some(kv), Some(table)) =
                                (session.kv_cache(), session.block_table())
                            {
                                num_attn_layers = kv.num_layers() as u32;
                                for layer in 0..kv.num_layers() {
                                    for &b_id in table {
                                        if let Some((k_slice, v_slice)) =
                                            kv.layer_block_slice(layer, b_id as usize)
                                        {
                                            for &v in k_slice.iter().chain(v_slice.iter()) {
                                                kv_bytes.extend_from_slice(&v.to_le_bytes());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let model_fp = {
                            let mut h = std::collections::hash_map::DefaultHasher::new();
                            std::hash::Hash::hash(
                                self.request_model_ids
                                    .get(&id)
                                    .map(String::as_str)
                                    .unwrap_or(""),
                                &mut h,
                            );
                            std::hash::Hasher::finish(&h)
                        };
                        let env_hash = grim_memory::ModelEnvFingerprint::compute(
                            None,
                            grim_memory::PrefixKvDtype::F32,
                            0,
                            false,
                            "",
                        );
                        let tok_hash = {
                            let mut h = std::collections::hash_map::DefaultHasher::new();
                            std::hash::Hash::hash(&full_input, &mut h);
                            std::hash::Hasher::finish(&h)
                        };
                        // The KV pages are f32 in memory (they are serialized
                        // element-by-element above), so the checkpoint is tagged
                        // F32 - the tag must describe the bytes, not the arena the
                        // model happens to decode from.
                        let ckpt = grim_memory::PrefixCheckpoint {
                            meta: grim_memory::PrefixCheckpointMeta {
                                model_fingerprint: model_fp,
                                env_hash,
                                kv_dtype: grim_memory::PrefixKvDtype::F32,
                                prefix_len: full_input.len(),
                                num_attn_layers,
                                num_gdn_layers: 0,
                            },
                            kv_bytes,
                            recurrent_bytes: Vec::new(),
                        };
                        match ckpt.validate() {
                            Ok(()) => {
                                let _ = store.save(tok_hash, &ckpt);
                            }
                            Err(reject) => log::warn!(
                                "[grim-engine] disk prefix save skipped for req {id}: {reject}"
                            ),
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
            if let Some(watermark) = self.config.settings.kv_watermark_blocks {
                let block_ids: Vec<usize> = self
                    .sessions
                    .get(&id)
                    .and_then(|s| s.block_table())
                    .map(|t| t.iter().map(|&b| b as usize).collect())
                    .unwrap_or_default();
                if block_ids.len() > watermark {
                    let keep_tail = self.config.settings.kv_keep_tail_blocks;
                    let demote_end = block_ids.len().saturating_sub(keep_tail);
                    // No spill tier attached: demote would be a no-op, so the
                    // snapshot spares the lock entirely (the default path).
                    if snapshot.has_spill {
                        let mut pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                        for &bid in &block_ids[..demote_end] {
                            pool.demote_block(bid);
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
                // One lock for the whole request's arrival state instead of
                // one per block; nothing else touches these blocks between the
                // read and the fetch loop below.
                let already_received: Vec<bool> = {
                    let pool = self.block_pool.lock().unwrap_or_else(|e| e.into_inner());
                    req_blocks
                        .iter()
                        .map(|&block_id| pool.block_is_received(block_id))
                        .collect()
                };
                for (&block_id, &received) in req_blocks.iter().zip(&already_received) {
                    if received {
                        continue;
                    }
                    let mut fetch_ok = true;
                    // Layer-0 KV is kept until the end so the data write and
                    // the received mark share one lock acquire (was three:
                    // arrival check, layer-0 write, received mark).
                    let mut layer0: Option<(Vec<f32>, Vec<f32>, usize)> = None;
                    for layer in 0..num_layers {
                        match router.fetch_kv_block(block_id, layer as u32, block_elems) {
                            // V3 wire carries the block's valid token count; storing `block_elems
                            // / elem_per_token` instead would mark every (partially-filled) block as fully valid.
                            Ok((k_data, v_data, num_tokens)) => {
                                if let Some(session) = self.sessions.get_mut(&id) {
                                    if let Some(kv) = session.kv_mut() {
                                        let _ =
                                            kv.write_layer_block(layer, block_id, &k_data, &v_data);
                                    }
                                }
                                if layer == 0 {
                                    layer0 = Some((k_data, v_data, num_tokens));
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
                        if let Some((k_data, v_data, num_tokens)) = layer0 {
                            pool.write_keys(block_id, &k_data, num_tokens);
                            pool.write_values(block_id, &v_data);
                        }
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
        // Ensure the snapshot ring exists BEFORE borrowing the pool (vocab
        // comes from the pool buffer's shape; the bucket fixes batch=1).
        let vocab = {
            let pool = self.batch_graph_pools.get(&effective)?;
            if !pool.contains_bucket(bucket) {
                return None;
            }
            pool.get_buffers(bucket)
                .map(|b| b.head_output.shape().elem_count() / bucket.batch_size())
                .unwrap_or(0)
        };
        if vocab == 0 {
            return None;
        }
        let slot = match self.b1_logits_snapshot(&rocm, ordinal, vocab) {
            Ok(slot) => slot,
            Err(e) => {
                eprintln!("[b1-graph] ring snapshot alloc failed, falling back to eager: {e}");
                return None;
            }
        };
        {
            let pool = self.batch_graph_pools.get_mut(&effective)?;
            // Replay rewrites the pool buffer; the D2D copy below snapshots
            // it into the ring slot stream-ordered BEFORE any consumer can
            // observe it, and before the NEXT replay can overwrite it.
            let storage: &grim_backend_rocm::RocmStorage =
                pool.replay_batch(bucket, &rocm, &[tid]).ok()?;
            use grim_tensor::backend::BackendStorage as _;
            let nbytes = vocab * std::mem::size_of::<f32>();
            // Both sides must actually hold the `vocab * 4` bytes this copy
            // will touch; reject before issuing the raw D2D copy.
            if storage.shape().elem_count() * std::mem::size_of::<f32>() < nbytes
                || slot.bytes() < nbytes
            {
                return None;
            }
            let src_ptr = storage.device_ptr()?;
            let dst_ptr = slot.device_ptr()?;
            let _guard = grim_backend_rocm::DeviceGuard::set(ordinal as i32);
            // SAFETY: pool buffer and ring slot are both live `vocab * 4`-
            // byte device allocations on this context (checked above); the copy
            // is stream-ordered after the replay and before any consumer.
            let res = unsafe {
                grim_backend_rocm::hipMemcpyAsync(
                    dst_ptr as *mut std::ffi::c_void,
                    src_ptr as *const std::ffi::c_void,
                    nbytes,
                    grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                    rocm.active_stream(),
                )
            };
            if res != grim_backend_rocm::hipSuccess {
                eprintln!("[b1-graph] pool D2D copy failed rc={res}");
                return None;
            }
        }
        // D2D-first (2026-12-23): the logits stay device-resident. See the
        // ring docs on Engine (`b1_logits_ring`) for the ownership invariant:
        // consumers get an Arc of a ring slot, never the pool buffer. The
        // server's `sample_on_device` consumes this tensor directly (4-byte
        // token D2H only); CPU fallback paths keep their on-demand D2H in
        // `cpu_sample_fallback`.
        use grim_tensor::backend::BackendStorage as _;
        let shape = grim_tensor::Shape::new(vec![1, vocab]);
        let dtype = slot.dtype();
        let prov = slot.provenance();
        let storage: std::sync::Arc<dyn grim_tensor::backend::BackendStorage> = slot;
        let logits_tensor = grim_tensor::Tensor::new(
            storage,
            shape,
            dtype,
            prov,
            grim_tensor::Device::Rocm(ordinal),
        );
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

    /// D2D-snapshot a graph-pool logits buffer into the B1 ring, returning
    /// the slot Arc. Slots are (re)allocated whenever the ring is empty or
    /// the (ordinal, vocab) shape changed; the ring is engine-lifetime so the
    /// device allocations are stable across steps.
    /// Batched-lane ring snapshot: one slot of `need_bytes`, reusing a stable
    /// slot when size and device match (see `b1_logits_ring` docs for the
    /// ownership invariant).
    fn batch_logits_ring_snapshot(
        &mut self,
        rocm: &grim_backend_rocm::device::roc_device::RocmDevice,
        ordinal: usize,
        need_bytes: usize,
    ) -> Result<std::sync::Arc<grim_backend_rocm::RocmStorage>> {
        const RING_DEPTH: usize = 8;
        let shape_ok = self
            .batch_logits_ring
            .first()
            .is_some_and(|s| s.bytes() >= need_bytes && s.device_ordinal() == ordinal);
        if self.batch_logits_ring.len() != RING_DEPTH || !shape_ok {
            let vocab = need_bytes / std::mem::size_of::<f32>();
            let mut ring = Vec::with_capacity(RING_DEPTH);
            for _ in 0..RING_DEPTH {
                ring.push(std::sync::Arc::new(
                    grim_backend_rocm::RocmStorage::alloc_gpu(
                        &grim_tensor::Shape::new(vec![vocab]),
                        grim_tensor::DType {
                            arith: grim_tensor::ArithType::F32,
                            storage: grim_tensor::Storage::Native,
                        },
                        &rocm.allocator_handle(),
                        ordinal,
                    )?,
                ));
            }
            self.batch_logits_ring = ring;
            self.batch_logits_ring_cursor = 0;
        }
        let cursor = self.batch_logits_ring_cursor % RING_DEPTH;
        self.batch_logits_ring_cursor = self.batch_logits_ring_cursor.wrapping_add(1);
        Ok(self.batch_logits_ring[cursor].clone())
    }

    fn b1_logits_snapshot(
        &mut self,
        rocm: &grim_backend_rocm::device::roc_device::RocmDevice,
        ordinal: usize,
        vocab: usize,
    ) -> Result<std::sync::Arc<grim_backend_rocm::RocmStorage>> {
        const RING_DEPTH: usize = 8;
        let need_bytes = vocab * std::mem::size_of::<f32>();
        if self.b1_logits_ring.len() != RING_DEPTH
            || self
                .b1_logits_ring
                .first()
                .is_none_or(|s| s.bytes() < need_bytes || s.device_ordinal() != ordinal)
        {
            let mut ring = Vec::with_capacity(RING_DEPTH);
            for _ in 0..RING_DEPTH {
                ring.push(std::sync::Arc::new(
                    grim_backend_rocm::RocmStorage::alloc_gpu(
                        &grim_tensor::Shape::new(vec![vocab]),
                        grim_tensor::DType {
                            arith: grim_tensor::ArithType::F32,
                            storage: grim_tensor::Storage::Native,
                        },
                        &rocm.allocator_handle(),
                        ordinal,
                    )?,
                ));
            }
            self.b1_logits_ring = ring;
            self.b1_logits_ring_cursor = 0;
        }
        let cursor = self.b1_logits_ring_cursor % RING_DEPTH;
        self.b1_logits_ring_cursor = self.b1_logits_ring_cursor.wrapping_add(1);
        Ok(self.b1_logits_ring[cursor].clone())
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
        let handle = self
            .models
            .get(model_id)
            .and_then(|m| m.small_m_policy.clone())?;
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
        let _step_t0 = if self.config.settings.step_trace {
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

        // D2D-first (2026-12-23): snapshot the pool logits buffer bsz x vocab
        // D2D into the engine-owned batch ring, then hand out per-row DEVICE
        // views (RocmStorageView over the shared slot Arc) — no full-vocab
        // D2H. The server's `sample_on_device` samples each row's device
        // tensor directly; `cpu_sample_fallback` remains the gated fallback.
        let vocab = lfm2.cfg.vocab_size;
        if vocab == 0 {
            return Err(Error::Backend("batch graph: zero vocab".into()));
        }
        let need_bytes = bsz * vocab * std::mem::size_of::<f32>();
        let slot = self
            .batch_logits_ring_snapshot(&rocm, ordinal, need_bytes)
            .map_err(|e| Error::Backend(format!("batch graph logits ring snapshot: {e}")))?;
        {
            let pool = self
                .batch_graph_pools
                .get_mut(model_id)
                .ok_or_else(|| Error::Backend("batch pool missing after capture".into()))?;
            let logits_storage =
                pool.replay_batch_with_pos(bucket, &rocm, &token_ids, &positions_u32)?;
            use grim_tensor::backend::BackendStorage as _;
            if logits_storage.shape().elem_count() != bsz * vocab {
                return Err(Error::Backend(format!(
                    "batch graph logits len {} != {bsz}*{vocab}",
                    logits_storage.shape().elem_count()
                )));
            }
            if slot.bytes() < need_bytes {
                return Err(Error::Backend(format!(
                    "batch graph logits: ring slot is {} bytes, need {need_bytes}",
                    slot.bytes()
                )));
            }
            let src_ptr = logits_storage.device_ptr().ok_or_else(|| {
                Error::Backend("batch graph logits: pool buffer has no device ptr".into())
            })?;
            let dst_ptr = slot.device_ptr().ok_or_else(|| {
                Error::Backend("batch graph logits: ring slot has no device ptr".into())
            })?;
            let _guard = grim_backend_rocm::DeviceGuard::set(ordinal as i32);
            // SAFETY: pool buffer and ring slot are both live `need_bytes`-
            // byte device allocations on this context; the copy is
            // stream-ordered after the replay and before any consumer.
            let res = unsafe {
                grim_backend_rocm::hipMemcpyAsync(
                    dst_ptr as *mut std::ffi::c_void,
                    src_ptr as *const std::ffi::c_void,
                    need_bytes,
                    grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                    rocm.active_stream(),
                )
            };
            if res != grim_backend_rocm::hipSuccess {
                return Err(Error::Backend(format!(
                    "batch graph logits D2D snapshot: hipMemcpyAsync rc={res}"
                )));
            }
        }
        for (slot_i, &oi) in order.iter().enumerate() {
            let idx = idxs[oi];
            let (req_id, ..) = items[idx];
            let view = grim_backend_rocm::RocmStorageView::from_offset(
                slot.clone(),
                slot_i * vocab * std::mem::size_of::<f32>(),
                vocab * std::mem::size_of::<f32>(),
                grim_tensor::Shape::new(vec![1, vocab]),
            )?;
            let t = grim_tensor::Tensor::new(
                std::sync::Arc::new(view),
                grim_tensor::Shape::new(vec![1, vocab]),
                grim_tensor::DType {
                    arith: grim_tensor::ArithType::F32,
                    storage: grim_tensor::Storage::Native,
                },
                grim_tensor::QuantProvenance::GrimNative,
                grim_tensor::Device::Rocm(ordinal),
            );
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

                // D2D-first bypass (2026-12-23): when EVERY staged row in the
                // group is adapter-free (adapter 0 is a no-op delta —
                // adapters.rs `seg.adapter_id == 0` skips) and its base is a
                // DEVICE-resident tensor, stacking on the CPU would only pay
                // a full-vocab D2H per row plus a re-upload. Emit the device
                // bases directly instead. Rows WITH adapters keep the CPU
                // stack + apply path unchanged (adapter-only, rare).
                let all_adapter_free_device = sorted.iter().all(|&i| match &slots[i] {
                    Slot::Staged { base, adapter, .. } => *adapter == 0 && base.device().is_rocm(),
                    _ => false,
                });
                if all_adapter_free_device {
                    for &i in &sorted {
                        if let Slot::Staged {
                            request_id,
                            base,
                            accepted_tokens,
                            ..
                        } = &slots[i]
                        {
                            slots[i] = Slot::Done(
                                *request_id,
                                StepOutcome {
                                    logits: Some(base.clone()),
                                    accepted_tokens: *accepted_tokens,
                                    speculative: false,
                                    emitted_token_ids: Vec::new(),
                                },
                            );
                        }
                    }
                    continue;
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

#[cfg(test)]
mod scheduler_fallback_tests {
    use super::*;

    fn tiny_cpu_llama() -> Box<dyn grim_core::model::CausalLm> {
        tiny_cpu_llama_ctx(32, 32)
    }

    fn tiny_cpu_llama_ctx(
        vocab_size: usize,
        max_seq_len: usize,
    ) -> Box<dyn grim_core::model::CausalLm> {
        Box::new(grim_models_transformer::Llama::random(
            grim_tensor::Device::Cpu,
            grim_models_transformer::LlamaConfig {
                vocab_size,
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
                max_seq_len,
                ..Default::default()
            },
        ))
    }

    /// T3.3: the self-tuning controller is control logic on the serving tick,
    /// so a pass runs at most once per `TuneCadence::INTERVAL_TICKS` ticks (and
    /// only on ticks that carried work). The knob below snaps to a bound on
    /// every pass and the controller input alternates sign each tick, so every
    /// pass flips the applied value - counting flips counts passes.
    #[test]
    fn tune_all_runs_at_most_once_per_cadence_interval() {
        use grim_scheduler::self_tuning::{KnobKind, KnobTuner};
        // Start away from both tuner bounds so every pass is observable as a
        // change of the applied value.
        let mut engine = Engine::new(EngineConfig {
            max_batched_tokens: 1024,
            ..EngineConfig::default()
        });
        engine.register_model("small", tiny_cpu_llama_ctx(256, 256));
        engine
            .enqueue_request(grim_scheduler::Request {
                id: 1,
                prompt_tokens: 2,
                input_ids: Some(vec![3, 5]),
                max_new_tokens: 64,
                ..Default::default()
            })
            .expect("enqueue");
        engine.self_tuning_controller.max_batched_tokens = KnobTuner::new_fixed(
            KnobKind::MaxBatchedTokens,
            0.0,    // target
            64.0,   // floor
            4096.0, // ceiling
            512.0,  // initial
            0.1,    // scale step
        );
        let mut applied_changes = 0usize;
        let mut last = engine.scheduler.max_batched_tokens;
        for _ in 1..=40u32 {
            // Aim at the opposite bound from wherever the last pass left the
            // knob, so every pass flips the applied value; ticks without a
            // pass change nothing.
            let at_ceiling = engine.scheduler.max_batched_tokens >= 4096;
            engine.self_tuning_controller.ema_ttft_ms = 500.0;
            engine
                .self_tuning_controller
                .max_batched_tokens
                .ema_observed = if at_ceiling { 1000.0 } else { -1000.0 };
            engine.tick().expect("tick");
            let now = engine.scheduler.max_batched_tokens;
            if now != last {
                applied_changes += 1;
                last = now;
            }
        }
        assert_eq!(
            applied_changes, 3,
            "40 working ticks may run the controller at most on ticks 1, 17 and 33; \
             per-tick tuning applies a change every tick"
        );
    }

    /// T3.3: an idle tick carries no new latency sample, so even an elapsed
    /// cadence interval must not run the controller (the "after a material
    /// change" half of the rule).
    #[test]
    fn tune_all_skips_idle_ticks() {
        use grim_scheduler::self_tuning::{KnobKind, KnobTuner};
        let mut engine = Engine::new(EngineConfig::default());
        engine.self_tuning_controller.max_batched_tokens =
            KnobTuner::new_fixed(KnobKind::MaxBatchedTokens, 0.0, 64.0, 4096.0, 512.0, 0.1);
        let initial = engine.scheduler.max_batched_tokens;
        for tick in 1..=40u32 {
            engine.self_tuning_controller.ema_ttft_ms =
                if tick % 2 == 0 { 1000.0 } else { -1000.0 };
            engine.tick().expect("idle tick");
        }
        assert_eq!(
            engine.scheduler.max_batched_tokens, initial,
            "no work in any tick: the controller must not run"
        );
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
        let mut p =
            grim_core::small_m::SmallMPolicy::seed(grim_core::small_m::ModelFlavor::Inkling2Mini);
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

    /// T3.3: the per-tick snapshot agrees with the pool it summarizes, so a
    /// decision taken from it (the demote gate) sees the same facts a direct
    /// lock would - and the default pool has no spill tier to demote into.
    #[test]
    fn block_pool_snapshot_matches_the_pool() {
        let engine = Engine::new(EngineConfig::default());
        let expected = {
            let pool = engine.block_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.has_spill()
        };
        let snap = BlockPoolSnapshot::capture(&engine.block_pool);
        assert_eq!(snap.has_spill, expected);
        assert!(!snap.has_spill, "no spill manager is attached by default");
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
