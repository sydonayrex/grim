//! Unified Charon MoE dispatch: device-side route (single-block sort) +
//! grouped decode over per-expert pointer banks with per-projection format
//! ids. Capture-safe: routing is device-resident, the sort workspace is a
//! stable pool address keyed like `kq_native`'s `PAIR_OUT`, and the decode
//! grid is the worst-case block count with a device-side early exit.

use std::ffi::c_void;

use grim_tensor::error::{Error, Result};

use crate::device::roc_device::RocmDevice;
use crate::device::routing::charon_unified_table::MAX_SLOTS_PER_BLOCK;
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, arg, check_hip, hipMemsetAsync, kernels::charon_unified::UnifiedFmt};

impl RocmDevice {
    /// Validate the three per-projection format ids (loud refusal before any
    /// launch — a bad id must never silently decode at the wrong stride).
    fn validate_unified_fmts(gate: i32, up: i32, down: i32) -> Result<()> {
        let ok = |f: i32| (0..UnifiedFmt::ALL.len() as i32).contains(&f);
        if !ok(gate) || !ok(up) || !ok(down) {
            return Err(Error::Backend(format!(
                "charon unified: format id out of table (gate {gate} up {up} down {down}, table {} entries)",
                UnifiedFmt::ALL.len()
            )));
        }
        Ok(())
    }

    /// Device route + grouped unified decode, writing into CALLER-PROVIDED
    /// `out`. `routing_*` are device-resident pair arrays (from
    /// `moe_route_topk_on_device`); `gate_ptrs`/`up_ptrs`/`down_ptrs` are the
    /// u64-per-expert device pointer arrays (kq_native layout, u32-word
    /// storage). `block_size` = tokens per decode block (slots per block),
    /// capped by the 32 KiB dynamic-LDS budget.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_grouped_unified_into(
        &self,
        activations: &RocmStorage,
        gate_ptrs: &RocmStorage,
        up_ptrs: &RocmStorage,
        down_ptrs: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out: &RocmStorage,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        batch: usize,
        block_size: usize,
        gate_fmt: UnifiedFmt,
        up_fmt: UnifiedFmt,
        down_fmt: UnifiedFmt,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        down_row_bytes: usize,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        Self::validate_unified_fmts(gate_fmt.id() as i32, up_fmt.id() as i32, down_fmt.id() as i32)?;
        if block_size == 0 || block_size > MAX_SLOTS_PER_BLOCK {
            return Err(Error::Backend(format!(
                "charon unified: block_size {block_size} out of 1..={MAX_SLOTS_PER_BLOCK}"
            )));
        }
        let lds_bytes = block_size * inter * 4;
        if lds_bytes > 32 * 1024 {
            return Err(Error::Backend(format!(
                "charon unified: LDS {lds_bytes} B (block_size {block_size} x inter {inter}) exceeds the 32 KiB dynamic-LDS budget"
            )));
        }
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        // ── Tuned slots-per-block ────────────────────────────────────────
        // Key: geometry only; the tuned value rides the config (tile_kv =
        // slots) exactly like flash-decode's split counts.
        let moe_key = crate::autotune::MoeKernelKey {
            kernel: "grim_moe_fused_grouped_unified".to_string(),
            gpu_arch: self.gpu_target.clone(),
            hidden,
            inter,
            num_experts,
            top_k: if batch > 0 { num_pairs / batch } else { 1 },
            skew_bucket: 0, // routing histogram unavailable at launch; uniform bucket
        };
        let tuned: Option<usize> = {
            let tuner = self.autotuner.lock().unwrap_or_else(|e| e.into_inner());
            tuner.lookup_moe(&moe_key).and_then(|cfg| {
                let slots = cfg.tile_kv as usize;
                (slots > 0 && slots <= MAX_SLOTS_PER_BLOCK).then_some(slots)
            })
        };
        let run = |slots: usize| -> Result<()> {
            Self::dispatch_unified_impl(
                self, activations, gate_ptrs, up_ptrs, down_ptrs,
                routing_tokens, routing_experts, routing_weights, num_pairs, out,
                hidden, inter, num_experts, batch, slots,
                gate_fmt, up_fmt, down_fmt,
                gate_row_bytes, up_row_bytes, down_row_bytes, routed_scaling_factor,
            )
        };
        let mut candidates_reached = false;
        let slots = if let Some(slots) = tuned {
            slots
        } else {
            let gate_on = matches!(
                std::env::var("GRIM_MOE_AUTOTUNE").as_deref(),
                Ok("1" | "true" | "on")
            );
            // batch 1 forces slots=1 (deterministic epilogue) — nothing to tune.
            let candidates = if gate_on && batch > 1 && self.active_capture_stream().is_none() {
                crate::autotune::charon_unified_candidates(inter)
            } else {
                Vec::new()
            };
            candidates_reached = candidates.len() >= 2;
            if candidates.len() >= 2 {
                // Measured sweep: interleaved rounds over full real dispatches,
                // QD adoption bar (max(1%, 2x elite spread) over >= 3 rounds).
                let mut arms: Vec<(&str, Box<dyn FnMut() + '_>)> = candidates
                    .iter()
                    .map(|(sl, _)| {
                        let sl = *sl as usize;
                        (
                            match sl { 1 => "s1", 2 => "s2", 4 => "s4", 8 => "s8", _ => "s16" },
                            Box::new(move || {
                                Self::dispatch_unified_impl(
                                    self, activations, gate_ptrs, up_ptrs, down_ptrs,
                                    routing_tokens, routing_experts, routing_weights, num_pairs, out,
                                    hidden, inter, num_experts, batch, sl,
                                    gate_fmt, up_fmt, down_fmt,
                                    gate_row_bytes, up_row_bytes, down_row_bytes,
                                    routed_scaling_factor,
                                )
                                .expect("charon autotune arm");
                            }) as Box<dyn FnMut() + '_>,
                        )
                    })
                    .collect();
                let cfg = crate::device::compute::bench::AbConfig::default();
                let outcome = crate::device::compute::bench::time_interleaved(self, &mut arms, &cfg)
                    .map_err(|e| grim_tensor::error::Error::Backend(format!("charon autotune sweep: {e}")))?;
                let winner_slots = outcome
                    .adopt(&cfg)
                    .map(|i| match arms[i].0 { "s1" => 1usize, "s2" => 2, "s4" => 4, "s8" => 8, _ => 16 })
                    .unwrap_or(block_size);
                if outcome.adopt(&cfg).is_some() {
                    let stats = &outcome.stats[outcome.winner];
                    let mut t = self.autotuner.lock().unwrap_or_else(|e| e.into_inner());
                    t.record_moe(
                        moe_key.clone(),
                        crate::autotune::AutotuneConfig {
                            block_dim: 256,
                            tile_kv: winner_slots as u32,
                            cycles_per_invocation: (stats.p50_ms * 1e6) as u64,
                            ..Default::default()
                        },
                    )?;
                    drop(t);
                    self.save_default_autotune_cache()?;
                }
                winner_slots
            } else {
                block_size
            }
        };
        // Sweep arms accumulated into `out` via atomicAdd — re-zero before the
        // final run so the caller gets THIS dispatch's result, not the sweep's
        // sum.
        if tuned.is_none() && candidates_reached {
            check_hip("charon autotune re-zero out", unsafe {
                hipMemsetAsync(
                    out.device_ptr_checked()? as *mut c_void,
                    0,
                    out.bytes(),
                    self.active_stream(),
                )
            })?;
        }
        run(slots)
    }

    /// The full dispatch sequence at an EXPLICIT slots-per-block: memset-free
    /// (caller zeroes), route + decode + deterministic reduce. Public
    /// wrappers resolve the tuned config around this.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_unified_impl(
        &self,
        activations: &RocmStorage,
        gate_ptrs: &RocmStorage,
        up_ptrs: &RocmStorage,
        down_ptrs: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out: &RocmStorage,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        batch: usize,
        block_size: usize,
        gate_fmt: UnifiedFmt,
        up_fmt: UnifiedFmt,
        down_fmt: UnifiedFmt,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        down_row_bytes: usize,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        if block_size == 0 || block_size > MAX_SLOTS_PER_BLOCK {
            return Err(grim_tensor::error::Error::Backend(format!(
                "charon unified: block_size {block_size} out of 1..={MAX_SLOTS_PER_BLOCK}"
            )));
        }
        let lds_bytes = block_size * inter * 4;
        if lds_bytes > 32 * 1024 {
            return Err(grim_tensor::error::Error::Backend(format!(
                "charon unified: LDS {lds_bytes} B (block_size {block_size} x inter {inter}) exceeds the 32 KiB dynamic-LDS budget"
            )));
        }
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        // Route workspace: sorted triples + plan, stable per
        // (ordinal, num_pairs, num_experts, block_size) — capture-safe.
        use grim_tensor::{ArithType as _AT, Shape};
        static WS: std::sync::OnceLock<
            std::sync::Mutex<Option<(usize, (usize, usize, usize), [RocmStorage; 4])>>,
        > = std::sync::OnceLock::new();
        let cell = WS.get_or_init(|| std::sync::Mutex::new(None));
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        let key = (num_pairs, num_experts, block_size);
        if !matches!(guard.as_ref(), Some((ord, k, _)) if *ord == self.ordinal && *k == key) {
            let max_slots = num_pairs + num_experts * (block_size.saturating_sub(1)).max(1);
            let f32ty = grim_tensor::DType { arith: _AT::F32, storage: grim_tensor::Storage::Native };
            let u32ty = grim_tensor::DType { arith: _AT::U32, storage: grim_tensor::Storage::Native };
            let mk = |n: usize, ty: grim_tensor::DType| -> Result<RocmStorage> {
                RocmStorage::alloc_gpu(&Shape::new(vec![n]), ty, &self.allocator, self.ordinal)
            };
            let st = mk(max_slots, u32ty.clone())?;
            let se = mk(max_slots, u32ty.clone())?;
            let sw = mk(max_slots, f32ty)?;
            let plan = mk(1 + num_experts, u32ty)?;
            *guard = Some((self.ordinal, key, [st, se, sw, plan]));
        }
        // Extract the workspace raw pointers while the guard is held; the
        // launches below only need addresses (the workspace outlives them —
        // the pool entry is only replaced under the same mutex).
        let (st_ptr, se_ptr, sw_ptr, plan_ptr, max_slots) = {
            let ws = &guard.as_ref().unwrap().2;
            (
                ws[0].device_ptr_checked()?,
                ws[1].device_ptr_checked()?,
                ws[2].device_ptr_checked()?,
                ws[3].device_ptr_checked()?,
                ws[0].shape_metadata().elem_count(),
            )
        };
        drop(guard);

        // 1. Route (single block, deterministic stable counting sort).
        let mut pt = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut pe = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut pw = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut np = num_pairs as i32;
        let mut ne = num_experts as i32;
        let mut nrt = batch as i32;
        let mut bs = block_size as i32;
        let mut ms = max_slots as i32;
        let mut st = st_ptr as *mut c_void;
        let mut se = se_ptr as *mut c_void;
        let mut sw = sw_ptr as *mut c_void;
        let mut pl = plan_ptr as *mut c_void;
        // Dynamic LDS: the route's smem histogram is num_experts words — the
        // size MUST be passed at launch (unsized dynamic LDS page-faults; the
        // kq_native launcher comment is the standing warning).
        self.launch_compute_kernel_with_solution(
            "grim_charon_u_route",
            HipDim3::new(1, 1, 1),
            HipDim3::new(512, 1, 1),
            &mut [
                arg(&mut pt), arg(&mut pe), arg(&mut pw),
                arg(&mut np), arg(&mut ne), arg(&mut nrt), arg(&mut bs), arg(&mut ms),
                arg(&mut st), arg(&mut se), arg(&mut sw), arg(&mut pl),
            ],
            None,
            num_experts * std::mem::size_of::<u32>(),
        )?;

        // 2. Decode. Worst-case grid; blocks past the device total exit.
        // DETERMINISM (nanoattention audit: reassociated combine flipped MoE
        // picks): at batch 1 force block_size 1 and the fixed-order
        // pairs_reduce epilogue — per-slot rows summed in slot order.
        let det = batch == 1;
        let bs_eff = if det { 1 } else { block_size };
        let pair_out_ptr = if det {
            use grim_tensor::{ArithType as _AT2, Storage as _ST2, DType as _DT2};
            static PO: std::sync::OnceLock<
                std::sync::Mutex<Option<(usize, usize, usize, RocmStorage)>>,
            > = std::sync::OnceLock::new();
            let cell = PO.get_or_init(|| std::sync::Mutex::new(None));
            let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
            let key = num_pairs * hidden;
            if !matches!(g.as_ref(), Some((ord, k, _, _)) if *ord == self.ordinal && *k == key) {
                let po = RocmStorage::alloc_gpu(
                    &Shape::new(vec![key]),
                    _DT2 { arith: _AT2::F32, storage: _ST2::Native },
                    &self.allocator, self.ordinal)?;
                *g = Some((self.ordinal, key, 0usize, po));
            }
            let po_ptr = g.as_ref().unwrap().3.device_ptr_checked()?;
            Some(po_ptr)
        } else {
            None
        };
        let worst_blocks = max_slots.div_ceil(bs_eff) as u32;
        let mut a = activations.device_ptr_checked()? as *mut c_void;
        let mut g = gate_ptrs.device_ptr_checked()? as *mut c_void;
        let mut u = up_ptrs.device_ptr_checked()? as *mut c_void;
        let mut d = down_ptrs.device_ptr_checked()? as *mut c_void;
        let mut st2 = st_ptr as *mut c_void;
        let mut se2 = se_ptr as *mut c_void;
        let mut sw2 = sw_ptr as *mut c_void;
        let mut pl2 = plan_ptr as *mut c_void;
        let mut o = out.device_ptr_checked()? as *mut c_void;
        let mut hi = hidden as i32;
        let mut ii = inter as i32;
        let mut ne2 = num_experts as i32;
        let mut batch_i = batch as i32;
        let mut nrt2 = batch as i32;
        let mut bs2 = bs_eff as i32;
        let mut gf = gate_fmt.id() as i32;
        let mut uf = up_fmt.id() as i32;
        let mut df = down_fmt.id() as i32;
        let mut grb = gate_row_bytes as i32;
        let mut urb = up_row_bytes as i32;
        let mut drb = down_row_bytes as i32;
        let mut rsf = routed_scaling_factor;
        let mut det_i: i32 = if det { 1 } else { 0 };
        let mut po_ptr_v = pair_out_ptr.unwrap_or(0) as *mut c_void;
        // bs 1 = the decode-graph case: the s1 specialization has no slot or
        // accumulator arrays (scalar registers, unrollable) and vectorized
        // decoders for the hot contracts.
        let entry = if bs_eff == 1 {
            "grim_moe_fused_grouped_unified_s1"
        } else {
            "grim_moe_fused_grouped_unified"
        };
        self.launch_compute_kernel_with_solution(
            entry,
            HipDim3::new(worst_blocks, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a), arg(&mut g), arg(&mut u), arg(&mut d),
                arg(&mut st2), arg(&mut se2), arg(&mut sw2), arg(&mut pl2),
                arg(&mut o),
                arg(&mut hi), arg(&mut ii), arg(&mut ne2), arg(&mut batch_i),
                arg(&mut nrt2), arg(&mut bs2),
                arg(&mut gf), arg(&mut uf), arg(&mut df),
                arg(&mut grb), arg(&mut urb), arg(&mut drb),
                arg(&mut rsf),
                arg(&mut det_i),
                arg(&mut po_ptr_v),
            ],
            None,
            bs_eff * inter * std::mem::size_of::<f32>(),
        )?;
        // DETERMINISTIC epilogue: fixed-order slot reduce (nanoattention
        // audit — a reassociated float combine flipped MoE picks).
        if let Some(po) = pair_out_ptr {
            let mut pov = po as *mut c_void;
            let mut o2 = out.device_ptr_checked()? as *mut c_void;
            let mut hi2 = hidden as i32;
            let mut np2 = num_pairs as i32;
            self.launch_compute_kernel(
                "grim_moe_pairs_reduce",
                HipDim3::new((hidden as u32).div_ceil(256), 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [arg(&mut pov), arg(&mut o2), arg(&mut hi2), arg(&mut np2)],
            )?;
        }
        Ok(())
    }

    /// Zero `out` then run the unified dispatch (batch 1 uses the
    /// deterministic slot-reduce epilogue; batch > 1 accumulates via atomicAdd).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_grouped_unified_zeroed(
        &self,
        activations: &RocmStorage,
        gate_ptrs: &RocmStorage,
        up_ptrs: &RocmStorage,
        down_ptrs: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out: &RocmStorage,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        batch: usize,
        block_size: usize,
        gate_fmt: UnifiedFmt,
        up_fmt: UnifiedFmt,
        down_fmt: UnifiedFmt,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        down_row_bytes: usize,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        check_hip("unified hipMemsetAsync(out, 0)", unsafe {
            hipMemsetAsync(
                out.device_ptr_checked()? as *mut c_void,
                0,
                out.bytes(),
                self.active_stream(),
            )
        })?;
        self.moe_fused_grouped_unified_into(
            activations, gate_ptrs, up_ptrs, down_ptrs,
            routing_tokens, routing_experts, routing_weights, num_pairs, out,
            hidden, inter, num_experts, batch, block_size,
            gate_fmt, up_fmt, down_fmt,
            gate_row_bytes, up_row_bytes, down_row_bytes, routed_scaling_factor,
        )
    }
}