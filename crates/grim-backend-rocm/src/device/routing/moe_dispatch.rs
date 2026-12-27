//! MoE routing and Charon kernel dispatchers for `RocmDevice`.

//! Fused MoE resident-dispatch launchers (routing, w8a8, awq, mxfp4 variants).
//!
//! astrum P3 (gated, default OFF): route-prior/residency/trace plumbing composes
//! `grim_memory::moe_budget` primitives.

use std::ffi::c_void;

// T1 arm recorder: `GRIM_TRACE_ARM=1` ring shared by every MoE launcher below.
// Declared here (not in `routing/mod.rs`) because sibling modules refer to it as
// `moe_arm::...` and a plain `mod` inside a non-`mod.rs` file resolves under
// `moe_dispatch/`, so `#[path]` is needed. Moving it out breaks those paths.
#[path = "moe_arm.rs"]
pub mod moe_arm;

use grim_memory::moe_budget::{ExpertRouteTrace, ResidentProfileFreq};
use grim_tensor::backend::BackendStorage;
use grim_tensor::dtype::DType;
use grim_tensor::error::{Error, Result};
use grim_tensor::{CoreTensorOps, Shape};

#[cfg(feature = "training")]
#[allow(unused_imports)]
use crate::device::roc_device::CharonBackwardResult;
use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, RocmHandle, arg, check_hip, dtype_f32, hipFreeAsync, hipMemsetAsync,
    upload_device_buffer,
};

// ── astrum P3: route-prior / residency / trace plumbing (default OFF) ──────

/// Apply selection-only cache-conditioned route prior to host logits.
/// `logits` layout: `[seq_len, num_experts]` row-major. Adds
/// `profile.route_bonus(layer, expert, resident_slots, lambda)` to each token's
/// logit for resident experts. No-op when lambda <= 0, slots == 0, or dims mismatch.
/// Does NOT renormalize (softmax/top-k downstream handles selection weights).
pub fn astrum_apply_route_prior_to_logits(
    logits: &mut [f32],
    num_experts: usize,
    layer: usize,
    profile: &ResidentProfileFreq,
    resident_slots: usize,
    lambda: f32,
) {
    if lambda <= 0.0 || resident_slots == 0 || num_experts == 0 {
        return;
    }
    for token_logits in logits.chunks_mut(num_experts) {
        if token_logits.len() != num_experts {
            break;
        }
        for (expert, slot) in token_logits.iter_mut().enumerate() {
            let bonus = profile.route_bonus(layer, expert, resident_slots, lambda);
            if bonus != 0.0 {
                *slot += bonus;
            }
        }
    }
}

/// Record routed expert selections from a host `RoutingAssignment` into a trace.
/// Counts each (layer, expert) occurrence (per token-pair in assignment).
pub fn astrum_record_routing_assignment(
    trace: &mut ExpertRouteTrace,
    layer: usize,
    assignment: &crate::kernels::charon::RoutingAssignment,
) {
    for &expert in &assignment.experts {
        trace.record(layer, expert as usize);
    }
}

/// Record routed experts from device-resident routing buffers (u32 expert ids).
/// Caller is responsible for D2H readback when needed; this is a CPU-side ingest hook.
pub fn astrum_record_routed_experts(trace: &mut ExpertRouteTrace, layer: usize, experts: &[u32]) {
    for &e in experts {
        trace.record(layer, e as usize);
    }
}

/// Consult residency for an expert using profile when available, else fallback.
pub fn astrum_is_resident<F>(
    layer: usize,
    expert: usize,
    profile: Option<&ResidentProfileFreq>,
    resident_slots: usize,
    fallback: F,
) -> bool
where
    F: FnOnce(usize) -> bool,
{
    if resident_slots > 0 {
        if let Some(p) = profile {
            return p.is_resident(layer, expert);
        }
    }
    fallback(expert)
}

/// env-gated route prior lambda (0.0 when unset/off).
pub fn astrum_route_prior_lambda_from_env() -> f32 {
    std::env::var("GRIM_ASTRUM_ROUTE_PRIOR")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.0)
}

/// env-gated resident slots (0 when unset/off).
pub fn astrum_expert_resident_slots_from_env() -> usize {
    std::env::var("GRIM_ASTRUM_EXPERT_RESIDENT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0)
}

/// Device scratch for the deterministic per-pair MoE combine, cached per
/// (ordinal, num_pairs, hidden, has_ascale) - see
/// `RocmDevice::moe_det_scratch`.
struct MoeDetScratch {
    ordinal: usize,
    num_pairs: usize,
    hidden: usize,
    has_ascale: bool,
    /// [num_pairs, hidden] f32: each pair's gathered activation row.
    gathered: RocmStorage,
    /// [num_pairs] u32: pair index used as the kernel's token id.
    ids: RocmStorage,
    /// [num_pairs, hidden] f32: each pair's weighted down row.
    rows: RocmStorage,
    /// [num_pairs] f32: each pair's gathered activation scale.
    ascale: RocmStorage,
}

impl RocmDevice {
    /// Fused MoE dispatch helper: allocates output buffer, uploads flat expert weights,
    /// and launches `grim_moe_fused_dispatch`.
    pub fn moe_fused_dispatch(
        &self,
        activations: &RocmStorage,
        gate_flat: &[f32],
        up_flat: &[f32],
        down_flat: &[f32],
        assignment: &crate::kernels::charon::RoutingAssignment,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_buf = self.from_cpu(gate_flat, &Shape::new(vec![gate_flat.len()]), DType::F32)?;
        let up_buf = self.from_cpu(up_flat, &Shape::new(vec![up_flat.len()]), DType::F32)?;
        let down_buf = self.from_cpu(down_flat, &Shape::new(vec![down_flat.len()]), DType::F32)?;

        self.moe_fused_dispatch_resident(
            activations,
            &*gate_buf,
            &*up_buf,
            &*down_buf,
            assignment,
            out_shape,
            hidden,
            inter,
            routed_scaling_factor,
        )
    }

    /// Fused MoE dispatch against weight buffers that are already resident on the device.
    /// Unlike [`Self::moe_fused_dispatch`], no host `&[f32]` weight arrays are uploaded per call - callers keep the.
    pub fn moe_fused_dispatch_resident(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        assignment: &crate::kernels::charon::RoutingAssignment,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchResident,
            moe_arm::Arm::FusedDispatch,
            moe_arm::fmt::F32,
            assignment.tokens.len(),
        );
        let stream = self.launch_charon_fused_dispatch(
            activations,
            gate_r.device_ptr_checked()?,
            up_r.device_ptr_checked()?,
            down_r.device_ptr_checked()?,
            assignment,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Fused grouped MoE dispatch against weight buffers that are already resident on the device.
    ///
    /// Stacks / takes contiguous `[num_experts, inter * hidden]` gate/up and `[num_experts, hidden * inter]` down weights,
    /// token-sorts the routing assignment via `moe_align_block_size`, and launches `grim_moe_fused_grouped`.
    pub fn moe_fused_grouped_dispatch_resident(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        sorted: &crate::kernels::charon::SortedRouting,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        // DETERMINISM: a single-token batch runs over per-slot rows and the
        // fixed-order reduce instead of the CTA-completion-order atomicAdd.
        let det = self.moe_grouped_combine_deterministic(
            activations,
            gate_r.device_ptr_checked()?,
            up_r.device_ptr_checked()?,
            down_r.device_ptr_checked()?,
            sorted,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
            "grim_moe_fused_grouped",
        )?;
        let stream = if det {
            self.active_stream()
        } else {
            self.launch_charon_grouped_dispatch_entry(
                activations,
                gate_r.device_ptr_checked()?,
                up_r.device_ptr_checked()?,
                down_r.device_ptr_checked()?,
                sorted,
                &out_storage,
                hidden,
                inter,
                routed_scaling_factor,
                num_experts,
                "grim_moe_fused_grouped",
                None,
                None,
            )?
        };
        moe_arm::note_arm(
            moe_arm::Launcher::FusedGroupedResident,
            moe_arm::Arm::FusedGrouped,
            moe_arm::fmt::F32,
            out_shape.dims().first().copied().unwrap_or(0),
        );
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Fused grouped MoE dispatch for GELU-activation experts (e.g. GLM-5.2).
    /// Calls `grim_moe_fused_grouped_gelu` with the resident expert weights and sorted routing.
    pub fn moe_fused_grouped_dispatch_gelu_resident(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        sorted: &crate::kernels::charon::SortedRouting,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        // DETERMINISM: same per-slot-rows path as the FP32 resident dispatch.
        let det = self.moe_grouped_combine_deterministic(
            activations,
            gate_r.device_ptr_checked()?,
            0,
            down_r.device_ptr_checked()?,
            sorted,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
            "grim_moe_fused_grouped_gelu",
        )?;
        let stream = if det {
            self.active_stream()
        } else {
            self.launch_charon_grouped_dispatch_entry(
                activations,
                gate_r.device_ptr_checked()?,
                0,
                down_r.device_ptr_checked()?,
                sorted,
                &out_storage,
                hidden,
                inter,
                routed_scaling_factor,
                num_experts,
                "grim_moe_fused_grouped_gelu",
                None,
                None,
            )?
        };
        moe_arm::note_arm(
            moe_arm::Launcher::FusedGroupedGeluResident,
            moe_arm::Arm::FusedGroupedGelu,
            moe_arm::fmt::F32,
            out_shape.dims().first().copied().unwrap_or(0),
        );
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Device-side MoE routing (D2D): computes per-token top-k expert selection +
    /// softmax-normalized combine weights entirely on-device via `grim_moe_route_topk`.
    ///
    /// `logits` is the gate projection output `[seq_len, num_experts]` (device-resident).
    /// Writes sortless (token, expert, weight) triples into the three caller-owned
    /// device buffers, sized `seq_len * top_k`. No host round-trip: the gate logits
    /// never leave the device and the routing table is never re-uploaded H2D.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_topk_on_device(
        &self,
        logits: &RocmStorage,
        bias: Option<&RocmStorage>,
        out_tokens: &RocmStorage,
        out_experts: &RocmStorage,
        out_weights: &RocmStorage,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
        route_mode: i32,
        norm_weights: bool,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let l_ptr = logits
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_route_topk: logits has no device ptr".into()))?;
        let bias_ptr = bias.and_then(|b| b.device_ptr).unwrap_or(0);
        let ot_ptr = out_tokens
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_route_topk: out_tokens has no device ptr".into()))?;
        let oe_ptr = out_experts.device_ptr.ok_or_else(|| {
            Error::Backend("moe_route_topk: out_experts has no device ptr".into())
        })?;
        let ow_ptr = out_weights.device_ptr.ok_or_else(|| {
            Error::Backend("moe_route_topk: out_weights has no device ptr".into())
        })?;

        let mut l = l_ptr as *mut c_void;
        let mut b = bias_ptr as *mut c_void;
        let mut ot = ot_ptr as *mut c_void;
        let mut oe = oe_ptr as *mut c_void;
        let mut ow = ow_ptr as *mut c_void;
        let mut seq_i = seq_len as i32;
        let mut nexp_i = num_experts as i32;
        let mut topk_i = top_k as i32;
        let mut mode_i = route_mode;
        let mut normw_i = i32::from(norm_weights);

        self.launch_compute_kernel(
            "grim_moe_route_topk",
            HipDim3::new(seq_len as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut l),
                arg(&mut b),
                arg(&mut ot),
                arg(&mut oe),
                arg(&mut ow),
                arg(&mut seq_i),
                arg(&mut nexp_i),
                arg(&mut topk_i),
                arg(&mut mode_i),
                arg(&mut normw_i),
            ],
        )
    }

    /// Sortless Charon fused dispatch fed by device-resident routing buffers.
    /// Unlike [`Self::moe_fused_dispatch`]/[`Self::moe_fused_dispatch_resident`], no
    /// host `upload_device_buffer` of the routing table is performed — `routing_tokens`,
    /// `routing_experts`, `routing_weights` are already on-device (produced by
    /// [`Self::moe_route_topk_on_device`]), so the dispatch is fully D2D.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let stream = self.moe_fused_dispatch_resident_routing_into(
            activations,
            gate_buf,
            up_buf,
            down_buf,
            routing_tokens,
            routing_experts,
            routing_weights,
            num_pairs,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// M2 (PLAN-kernel-fusion): same launch as
    /// [`Self::moe_fused_dispatch_resident_routing`] but writing into
    /// CALLER-PROVIDED `out` — no allocation inside. Graph-capture-safe:
    /// `out` is a stable pool address. Returns the stream used.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_into(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("resident_routing: out has no device ptr".into()))?;

        // Zero output (atomicAdd accumulation).
        check_hip("resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        let wave = self.wavefront_size() as u32;
        let block_x = crate::kernels::charon::choose_block_dim(num_pairs, wave);
        let grid_x = if num_pairs == 0 {
            0
        } else {
            (num_pairs as u32).div_ceil(block_x)
        };
        if grid_x == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchResidentRoutingInto,
            moe_arm::Arm::FusedDispatch,
            moe_arm::fmt::F32,
            num_pairs,
        );
        // DETERMINISM: the kernel accumulates each pair's down row into the
        // token row with atomicAdd; on a single-token batch run it over
        // per-pair rows (pair-index token ids) and sum those in fixed order.
        if self.moe_combine_deterministic(
            activations,
            routing_tokens,
            None,
            num_pairs,
            hidden,
            out_storage,
            |gathered, ids, _ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
                let mut uw = up_r.device_ptr_checked()? as *mut c_void;
                let mut dw = down_r.device_ptr_checked()? as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
                let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_pairs_i = num_pairs as i32;
                let mut rsf = routed_scaling_factor;
                self.launch_compute_kernel(
                    "grim_moe_fused_dispatch",
                    HipDim3::new(grid_x, 1, 1),
                    HipDim3::new(block_x, 1, 1),
                    &mut [
                        arg(&mut a),
                        arg(&mut gw),
                        arg(&mut uw),
                        arg(&mut dw),
                        arg(&mut tok_ptr),
                        arg(&mut exp_ptr),
                        arg(&mut w_ptr),
                        arg(&mut optr),
                        arg(&mut hidden_i),
                        arg(&mut inter_i),
                        arg(&mut num_pairs_i),
                        arg(&mut rsf),
                    ],
                )?;
                Ok(())
            },
        )? {
            return Ok(self.active_stream());
        }
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch",
            HipDim3::new(grid_x, 1, 1),
            HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// Variant A: CTA-parallel resident MoE dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_into_cta(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("resident_routing: out has no device ptr".into()))?;

        check_hip("resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        if num_pairs == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchResidentRoutingIntoCta,
            moe_arm::Arm::FusedDispatchCta,
            moe_arm::fmt::F32,
            num_pairs,
        );
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_cta",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// Variant A + B: CTA-parallel resident MoE dispatch with local intermediate activation accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_into_ab(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("resident_routing: out has no device ptr".into()))?;

        check_hip("resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        if num_pairs == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        // Shared memory: inter floats for act_local + 512 floats for reduction scratch
        let smem_bytes = (inter + 512) * std::mem::size_of::<f32>();

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchResidentRoutingIntoAb,
            moe_arm::Arm::FusedDispatchAb,
            moe_arm::fmt::F32,
            num_pairs,
        );
        let stream = self.launch_compute_kernel_with_solution(
            "grim_moe_fused_dispatch_ab",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
            None,
            smem_bytes,
        )?;

        Ok(stream)
    }

    /// Variant A + B + C: CTA-parallel (A) + Local Intermediate Reduction (B) + float4 Vectorized Loads (C).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_into_abc(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("resident_routing: out has no device ptr".into()))?;

        check_hip("resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        if num_pairs == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        let smem_bytes = (inter + 512) * std::mem::size_of::<f32>();

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchResidentRoutingIntoAbc,
            moe_arm::Arm::FusedDispatchAbc,
            moe_arm::fmt::F32,
            num_pairs,
        );
        let stream = self.launch_compute_kernel_with_solution(
            "grim_moe_fused_dispatch_abc",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
            None,
            smem_bytes,
        )?;

        Ok(stream)
    }

    /// Variant Normal + C + A: CTA-parallel (A) with float4 loads (C), retaining normal immediate down projection.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_into_normal_ca(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("resident_routing: out has no device ptr".into()))?;

        check_hip("resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        if num_pairs == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchResidentRoutingIntoNormalCa,
            moe_arm::Arm::FusedDispatchNormalCa,
            moe_arm::fmt::F32,
            num_pairs,
        );
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_normal_ca",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// WI-gpu-native-moe Phase 2: sortless W8A8-int8 fused dispatch fed by
    /// device-resident routing buffers (D2D). Same contract as
    /// [`Self::moe_fused_dispatch_resident_routing`], but the expert stacks
    /// are packed int8 blobs ([u64 prefix | codes | per-row f32 scales],
    /// concatenated per expert) consumed by
    /// `grim_moe_fused_dispatch_w8a8_int8`, plus a device-resident
    /// per-token activation scale (`a_scale`, `[batch]`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_w8a8_int8(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let stream = self.moe_fused_dispatch_resident_routing_w8a8_int8_into(
            activations,
            gate_buf,
            up_buf,
            down_buf,
            a_scale_buf,
            routing_tokens,
            routing_experts,
            routing_weights,
            num_pairs,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Capture-safe variant of
    /// [`Self::moe_fused_dispatch_resident_routing_w8a8_int8`]: writes into
    /// CALLER-PROVIDED `out` (stable pool address, no allocation inside).
    /// Returns the stream used.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_w8a8_int8_into(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8 resident_routing: gate_buf downcast failed".into())
            })?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8 resident_routing: up_buf downcast failed".into())
            })?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8 resident_routing: down_buf downcast failed".into())
            })?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8 resident_routing: a_scale_buf downcast failed".into())
            })?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("w8a8 resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("w8a8 resident_routing: out has no device ptr".into()))?;

        // Zero output (atomicAdd accumulation).
        check_hip("w8a8 resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        let wave = self.wavefront_size() as u32;
        let block_x = crate::kernels::charon::choose_block_dim(num_pairs, wave);
        let grid_x = if num_pairs == 0 {
            0
        } else {
            (num_pairs as u32).div_ceil(block_x)
        };
        if grid_x == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut asc = ascale_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchW8a8Int8Into,
            moe_arm::Arm::W8a8Int8,
            moe_arm::fmt::W8A8_INT8,
            num_pairs,
        );
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_w8a8_int8",
            HipDim3::new(grid_x, 1, 1),
            HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut asc),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// WI-gpu-native-moe #2: sortless W8A8-int8 DOT4 dispatch fed by
    /// device-resident routing buffers (D2D). Same contract as
    /// [`Self::moe_fused_dispatch_resident_routing_w8a8_int8`], but the
    /// gate/up contraction runs on V_DOT4. REQUIRES `hidden % 32 == 0`
    /// (per-32 activation blocks); misaligned shapes are refused loudly so
    /// the caller falls back to the scalar sortless kernel — never silent
    /// wrong-codegen (the kernel simply does not exist off the arch guard
    /// on non-RDNA, same discipline).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_w8a8_int8_dot4(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let stream = self.moe_fused_dispatch_resident_routing_w8a8_int8_dot4_into(
            activations,
            gate_buf,
            up_buf,
            down_buf,
            a_scale_buf,
            routing_tokens,
            routing_experts,
            routing_weights,
            num_pairs,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Capture-safe variant of
    /// [`Self::moe_fused_dispatch_resident_routing_w8a8_int8_dot4`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_w8a8_int8_dot4_into(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        if hidden % 32 != 0 {
            return Err(Error::Backend(format!(
                "w8a8_dot4 resident_routing: hidden={hidden} not a multiple of 32"
            )));
        }
        if !crate::kernels::charon::dot4_supported(self.gcn_arch()) {
            return Err(Error::Backend(format!(
                "w8a8_dot4 resident_routing: no dot4 on {}",
                self.gcn_arch()
            )));
        }
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_dot4 resident_routing: gate_buf downcast failed".into())
            })?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_dot4 resident_routing: up_buf downcast failed".into())
            })?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_dot4 resident_routing: down_buf downcast failed".into())
            })?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_dot4 resident_routing: a_scale_buf downcast failed".into())
            })?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("w8a8_dot4 resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("w8a8_dot4 resident_routing: out has no device ptr".into())
        })?;

        // Zero output (atomicAdd accumulation).
        check_hip("w8a8_dot4 resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        let wave = self.wavefront_size() as u32;
        let block_x = crate::kernels::charon::choose_block_dim(num_pairs, wave);
        let grid_x = if num_pairs == 0 {
            0
        } else {
            (num_pairs as u32).div_ceil(block_x)
        };
        if grid_x == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut asc = ascale_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchW8a8Int8Dot4Into,
            moe_arm::Arm::W8a8Int8Dot4,
            moe_arm::fmt::W8A8_INT8,
            num_pairs,
        );
        // DETERMINISM: the kernel accumulates each pair's down row into the
        // token row with atomicAdd; on a single-token batch run it over
        // per-pair rows (pair-index token ids) and sum those in fixed order.
        if self.moe_combine_deterministic(
            activations,
            routing_tokens,
            Some(ascale_r),
            num_pairs,
            hidden,
            out_storage,
            |gathered, ids, ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
                let mut uw = up_r.device_ptr_checked()? as *mut c_void;
                let mut dw = down_r.device_ptr_checked()? as *mut c_void;
                let mut asc = ascale.ok_or_else(|| {
                    Error::Backend("w8a8_dot4 det combine: no gathered a_scale".into())
                })? as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
                let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_pairs_i = num_pairs as i32;
                let mut rsf = routed_scaling_factor;
                self.launch_compute_kernel(
                    "grim_moe_fused_dispatch_w8a8_int8_dot4",
                    HipDim3::new(grid_x, 1, 1),
                    HipDim3::new(block_x, 1, 1),
                    &mut [
                        arg(&mut a),
                        arg(&mut gw),
                        arg(&mut uw),
                        arg(&mut dw),
                        arg(&mut asc),
                        arg(&mut tok_ptr),
                        arg(&mut exp_ptr),
                        arg(&mut w_ptr),
                        arg(&mut optr),
                        arg(&mut hidden_i),
                        arg(&mut inter_i),
                        arg(&mut num_pairs_i),
                        arg(&mut rsf),
                    ],
                )?;
                Ok(())
            },
        )? {
            return Ok(self.active_stream());
        }
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_w8a8_int8_dot4",
            HipDim3::new(grid_x, 1, 1),
            HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut asc),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// WI-gpu-native-moe Phase 2: sortless W8A8-FP8 fused dispatch fed by
    /// device-resident routing buffers (D2D). Contract mirrors
    /// [`Self::moe_fused_dispatch_resident_routing_w8a8_int8`]; per-expert
    /// blobs are `[u64 prefix | fp8-E4M3 codes | ONE f32 scale]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_w8a8_fp8(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let stream = self.moe_fused_dispatch_resident_routing_w8a8_fp8_into(
            activations,
            gate_buf,
            up_buf,
            down_buf,
            a_scale_buf,
            routing_tokens,
            routing_experts,
            routing_weights,
            num_pairs,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Capture-safe variant of
    /// [`Self::moe_fused_dispatch_resident_routing_w8a8_fp8`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_w8a8_fp8_into(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_fp8 resident_routing: gate_buf downcast failed".into())
            })?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_fp8 resident_routing: up_buf downcast failed".into())
            })?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_fp8 resident_routing: down_buf downcast failed".into())
            })?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("w8a8_fp8 resident_routing: a_scale_buf downcast failed".into())
            })?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("w8a8_fp8 resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("w8a8_fp8 resident_routing: out has no device ptr".into())
        })?;

        // Zero output (atomicAdd accumulation).
        check_hip("w8a8_fp8 resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        let wave = self.wavefront_size() as u32;
        let block_x = crate::kernels::charon::choose_block_dim(num_pairs, wave);
        let grid_x = if num_pairs == 0 {
            0
        } else {
            (num_pairs as u32).div_ceil(block_x)
        };
        if grid_x == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut asc = ascale_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchW8a8Fp8Into,
            moe_arm::Arm::W8a8Fp8,
            moe_arm::fmt::W8A8_FP8,
            num_pairs,
        );
        // DETERMINISM: the kernel accumulates each pair's down row into the
        // token row with atomicAdd; on a single-token batch run it over
        // per-pair rows (pair-index token ids) and sum those in fixed order.
        if self.moe_combine_deterministic(
            activations,
            routing_tokens,
            Some(ascale_r),
            num_pairs,
            hidden,
            out_storage,
            |gathered, ids, ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
                let mut uw = up_r.device_ptr_checked()? as *mut c_void;
                let mut dw = down_r.device_ptr_checked()? as *mut c_void;
                let mut asc = ascale.ok_or_else(|| {
                    Error::Backend("w8a8_fp8 det combine: no gathered a_scale".into())
                })? as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
                let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_pairs_i = num_pairs as i32;
                let mut rsf = routed_scaling_factor;
                self.launch_compute_kernel(
                    "grim_moe_fused_dispatch_w8a8_fp8",
                    HipDim3::new(grid_x, 1, 1),
                    HipDim3::new(block_x, 1, 1),
                    &mut [
                        arg(&mut a),
                        arg(&mut gw),
                        arg(&mut uw),
                        arg(&mut dw),
                        arg(&mut asc),
                        arg(&mut tok_ptr),
                        arg(&mut exp_ptr),
                        arg(&mut w_ptr),
                        arg(&mut optr),
                        arg(&mut hidden_i),
                        arg(&mut inter_i),
                        arg(&mut num_pairs_i),
                        arg(&mut rsf),
                    ],
                )?;
                Ok(())
            },
        )? {
            return Ok(self.active_stream());
        }
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_w8a8_fp8",
            HipDim3::new(grid_x, 1, 1),
            HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut asc),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// WI-gpu-native-moe Phase 2: sortless AWQ fused dispatch fed by
    /// device-resident routing buffers (D2D). Per-expert blobs are
    /// `[u64 qw_len | qweight | u64 qz_len | qzeros | u64 sc_len | f16
    /// scales]`; segment offsets are derived here from
    /// bits/group/hidden/inter (single implementation of the layout math —
    /// must match `awq_split_bank`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_awq(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        bits: u8,
        group_size: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let stream = self.moe_fused_dispatch_resident_routing_awq_into(
            activations,
            gate_buf,
            up_buf,
            down_buf,
            a_scale_buf,
            routing_tokens,
            routing_experts,
            routing_weights,
            num_pairs,
            &out_storage,
            hidden,
            inter,
            bits,
            group_size,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Capture-safe variant of
    /// [`Self::moe_fused_dispatch_resident_routing_awq`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_awq_into(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        bits: u8,
        group_size: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        let vpw = match bits {
            4 => 8usize,
            2 => 16usize,
            8 => 1usize,
            b => {
                return Err(Error::Backend(format!(
                    "awq resident_routing: unsupported bit width {b}"
                )));
            }
        };
        if group_size == 0 {
            return Err(Error::Backend(
                "awq resident_routing: group_size is 0".into(),
            ));
        }
        // (qw_off, qz_off, sc_off, stride) for a [rows=out, cols=k] projection.
        let proj_offsets = |out: usize, k: usize| -> (i64, i64, i64, u64) {
            let qw_len = k.div_ceil(vpw) * out * 4;
            let groups = k.div_ceil(group_size);
            let qz_len = groups * out.div_ceil(vpw) * 4;
            let sc_len = groups * out * 2;
            let qw_off = 8i64;
            let qz_off = (8 + qw_len + 8) as i64;
            let sc_off = (8 + qw_len + 8 + qz_len + 8) as i64;
            let stride = (8 + qw_len + 8 + qz_len + 8 + sc_len) as u64;
            (qw_off, qz_off, sc_off, stride)
        };
        let (g_qw, g_qz, g_sc, g_stride) = proj_offsets(inter, hidden);
        let (d_qw, d_qz, d_sc, d_stride) = proj_offsets(hidden, inter);

        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("awq resident_routing: gate_buf downcast failed".into())
            })?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("awq resident_routing: up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("awq resident_routing: down_buf downcast failed".into())
            })?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("awq resident_routing: a_scale_buf downcast failed".into())
            })?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("awq resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("awq resident_routing: out has no device ptr".into()))?;

        // Zero output (atomicAdd accumulation).
        check_hip("awq resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        let wave = self.wavefront_size() as u32;
        let block_x = crate::kernels::charon::choose_block_dim(num_pairs, wave);
        let grid_x = if num_pairs == 0 {
            0
        } else {
            (num_pairs as u32).div_ceil(block_x)
        };
        if grid_x == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
        let mut uw = up_r.device_ptr_checked()? as *mut c_void;
        let mut dw = down_r.device_ptr_checked()? as *mut c_void;
        let mut asc = ascale_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut bits_i = bits as i32;
        let mut group_i = group_size as i32;
        let mut g_qw_o = g_qw;
        let mut g_qz_o = g_qz;
        let mut g_sc_o = g_sc;
        let mut g_stride = g_stride;
        let mut d_qw_o = d_qw;
        let mut d_qz_o = d_qz;
        let mut d_sc_o = d_sc;
        let mut d_stride = d_stride;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchAwqInto,
            moe_arm::Arm::Awq,
            moe_arm::fmt::AWQ,
            num_pairs,
        );
        // DETERMINISM: the kernel accumulates each pair's down row into the
        // token row with atomicAdd; on a single-token batch run it over
        // per-pair rows (pair-index token ids) and sum those in fixed order.
        if self.moe_combine_deterministic(
            activations,
            routing_tokens,
            Some(ascale_r),
            num_pairs,
            hidden,
            out_storage,
            |gathered, ids, ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gate_r.device_ptr_checked()? as *mut c_void;
                let mut uw = up_r.device_ptr_checked()? as *mut c_void;
                let mut dw = down_r.device_ptr_checked()? as *mut c_void;
                let mut asc = ascale
                    .ok_or_else(|| Error::Backend("awq det combine: no gathered a_scale".into()))?
                    as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
                let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_pairs_i = num_pairs as i32;
                let mut bits_i = bits as i32;
                let mut group_i = group_size as i32;
                let mut g_qw_o = g_qw;
                let mut g_qz_o = g_qz;
                let mut g_sc_o = g_sc;
                let mut g_stride = g_stride;
                let mut d_qw_o = d_qw;
                let mut d_qz_o = d_qz;
                let mut d_sc_o = d_sc;
                let mut d_stride = d_stride;
                let mut rsf = routed_scaling_factor;
                self.launch_compute_kernel(
                    "grim_moe_fused_dispatch_awq",
                    HipDim3::new(grid_x, 1, 1),
                    HipDim3::new(block_x, 1, 1),
                    &mut [
                        arg(&mut a),
                        arg(&mut gw),
                        arg(&mut uw),
                        arg(&mut dw),
                        arg(&mut asc),
                        arg(&mut tok_ptr),
                        arg(&mut exp_ptr),
                        arg(&mut w_ptr),
                        arg(&mut optr),
                        arg(&mut hidden_i),
                        arg(&mut inter_i),
                        arg(&mut num_pairs_i),
                        arg(&mut bits_i),
                        arg(&mut group_i),
                        arg(&mut g_qw_o),
                        arg(&mut g_qz_o),
                        arg(&mut g_sc_o),
                        arg(&mut g_stride),
                        arg(&mut d_qw_o),
                        arg(&mut d_qz_o),
                        arg(&mut d_sc_o),
                        arg(&mut d_stride),
                        arg(&mut rsf),
                    ],
                )?;
                Ok(())
            },
        )? {
            return Ok(self.active_stream());
        }
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_awq",
            HipDim3::new(grid_x, 1, 1),
            HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut asc),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut bits_i),
                arg(&mut group_i),
                arg(&mut g_qw_o),
                arg(&mut g_qz_o),
                arg(&mut g_sc_o),
                arg(&mut g_stride),
                arg(&mut d_qw_o),
                arg(&mut d_qz_o),
                arg(&mut d_sc_o),
                arg(&mut d_stride),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// WI-gpu-native-moe Phase 2: sortless MXFP4 fused dispatch fed by
    /// device-resident routing buffers (D2D). Codes and shared-exponent
    /// stacks are separate buffers, each concatenated per expert with NO
    /// length prefixes (validated at stack-build time). Shapes must satisfy
    /// `(rows*cols) % 32 == 0`; misaligned shapes are refused loudly here
    /// (the kernel cannot address partial 32-groups).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_mxfp4(
        &self,
        activations: &RocmStorage,
        gate_codes: &dyn BackendStorage,
        up_codes: &dyn BackendStorage,
        down_codes: &dyn BackendStorage,
        gate_exps: &dyn BackendStorage,
        up_exps: &dyn BackendStorage,
        down_exps: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let stream = self.moe_fused_dispatch_resident_routing_mxfp4_into(
            activations,
            gate_codes,
            up_codes,
            down_codes,
            gate_exps,
            up_exps,
            down_exps,
            a_scale_buf,
            routing_tokens,
            routing_experts,
            routing_weights,
            num_pairs,
            &out_storage,
            hidden,
            inter,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Capture-safe variant of
    /// [`Self::moe_fused_dispatch_resident_routing_mxfp4`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_resident_routing_mxfp4_into(
        &self,
        activations: &RocmStorage,
        gate_codes: &dyn BackendStorage,
        up_codes: &dyn BackendStorage,
        down_codes: &dyn BackendStorage,
        gate_exps: &dyn BackendStorage,
        up_exps: &dyn BackendStorage,
        down_exps: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
    ) -> Result<*mut c_void> {
        if (inter * hidden) % 32 != 0 {
            return Err(Error::Backend(format!(
                "mxfp4 resident_routing: inter*hidden={} not a multiple of 32",
                inter * hidden,
            )));
        }
        let gw_c = gate_codes
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: gate_codes downcast failed".into())
            })?;
        let uw_c = up_codes
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: up_codes downcast failed".into())
            })?;
        let dw_c = down_codes
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: down_codes downcast failed".into())
            })?;
        let gw_e = gate_exps
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: gate_exps downcast failed".into())
            })?;
        let uw_e = up_exps
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: up_exps downcast failed".into())
            })?;
        let dw_e = down_exps
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: down_exps downcast failed".into())
            })?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mxfp4 resident_routing: a_scale_buf downcast failed".into())
            })?;

        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("mxfp4 resident_routing: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("mxfp4 resident_routing: out has no device ptr".into())
        })?;

        // Zero output (atomicAdd accumulation).
        check_hip("mxfp4 resident_routing hipMemset(output, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        let wave = self.wavefront_size() as u32;
        let block_x = crate::kernels::charon::choose_block_dim(num_pairs, wave);
        let grid_x = if num_pairs == 0 {
            0
        } else {
            (num_pairs as u32).div_ceil(block_x)
        };
        if grid_x == 0 {
            return Ok(self.active_stream());
        }

        let mut a = a_ptr as *mut c_void;
        let mut gw = gw_c.device_ptr_checked()? as *mut c_void;
        let mut uw = uw_c.device_ptr_checked()? as *mut c_void;
        let mut dw = dw_c.device_ptr_checked()? as *mut c_void;
        let mut ge = gw_e.device_ptr_checked()? as *mut c_void;
        let mut ue = uw_e.device_ptr_checked()? as *mut c_void;
        let mut de = dw_e.device_ptr_checked()? as *mut c_void;
        let mut asc = ascale_r.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;

        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchMxfp4Into,
            moe_arm::Arm::Mxfp4,
            moe_arm::fmt::MXFP4,
            num_pairs,
        );
        // DETERMINISM: the kernel accumulates each pair's down row into the
        // token row with atomicAdd; on a single-token batch run it over
        // per-pair rows (pair-index token ids) and sum those in fixed order.
        if self.moe_combine_deterministic(
            activations,
            routing_tokens,
            Some(ascale_r),
            num_pairs,
            hidden,
            out_storage,
            |gathered, ids, ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gw_c.device_ptr_checked()? as *mut c_void;
                let mut uw = uw_c.device_ptr_checked()? as *mut c_void;
                let mut dw = dw_c.device_ptr_checked()? as *mut c_void;
                let mut ge = gw_e.device_ptr_checked()? as *mut c_void;
                let mut ue = uw_e.device_ptr_checked()? as *mut c_void;
                let mut de = dw_e.device_ptr_checked()? as *mut c_void;
                let mut asc = ascale.ok_or_else(|| {
                    Error::Backend("mxfp4 det combine: no gathered a_scale".into())
                })? as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
                let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_pairs_i = num_pairs as i32;
                let mut rsf = routed_scaling_factor;
                self.launch_compute_kernel(
                    "grim_moe_fused_dispatch_mxfp4",
                    HipDim3::new(grid_x, 1, 1),
                    HipDim3::new(block_x, 1, 1),
                    &mut [
                        arg(&mut a),
                        arg(&mut gw),
                        arg(&mut uw),
                        arg(&mut dw),
                        arg(&mut ge),
                        arg(&mut ue),
                        arg(&mut de),
                        arg(&mut asc),
                        arg(&mut tok_ptr),
                        arg(&mut exp_ptr),
                        arg(&mut w_ptr),
                        arg(&mut optr),
                        arg(&mut hidden_i),
                        arg(&mut inter_i),
                        arg(&mut num_pairs_i),
                        arg(&mut rsf),
                    ],
                )?;
                Ok(())
            },
        )? {
            return Ok(self.active_stream());
        }
        let stream = self.launch_compute_kernel(
            "grim_moe_fused_dispatch_mxfp4",
            HipDim3::new(grid_x, 1, 1),
            HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut ge),
                arg(&mut ue),
                arg(&mut de),
                arg(&mut asc),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
            ],
        )?;

        Ok(stream)
    }

    /// Fused grouped MoE dispatch for CompressedTensors W8A8 INT8.
    pub fn moe_fused_grouped_dispatch_w8a8_int8(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        sorted: &crate::kernels::charon::SortedRouting,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("a_scale_buf downcast failed".into()))?;

        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        // SPEED-DOT policy: decode-shaped W8A8-int8 MoE prefers the dot4/sudot4
        // grouped kernel on RDNA2/3/4. `dot4_entry_for` gates on arch and
        // returns None for training-unsafe paths (the dot4 kernels don't write
        // the backward pre-activation stash); the scalar kernel stays the
        // fallback so behavior off RDNA is unchanged.
        let dot4_entry = crate::kernels::charon::dot4_entry_for(
            crate::kernels::charon::CharonDot4Quant::W8A8Int8,
            self.gcn_arch(),
            false,
        );
        let (stream, arm) = match dot4_entry {
            Some(entry) if hidden % 32 == 0 && inter % 32 == 0 => (
                self.launch_charon_grouped_dispatch_dot4(
                    entry,
                    activations,
                    gate_r.device_ptr_checked()?,
                    up_r.device_ptr_checked()?,
                    down_r.device_ptr_checked()?,
                    ascale_r.device_ptr_checked()?,
                    sorted,
                    &out_storage,
                    hidden,
                    inter,
                    routed_scaling_factor,
                )?,
                moe_arm::Arm::GroupedW8a8Int8Dot4,
            ),
            _ => (
                self.launch_charon_grouped_dispatch_w8a8_int8(
                    activations,
                    gate_r.device_ptr_checked()?,
                    up_r.device_ptr_checked()?,
                    down_r.device_ptr_checked()?,
                    ascale_r.device_ptr_checked()?,
                    sorted,
                    &out_storage,
                    hidden,
                    inter,
                    num_experts,
                    routed_scaling_factor,
                )?,
                moe_arm::Arm::GroupedW8a8Int8,
            ),
        };
        moe_arm::note_arm(
            moe_arm::Launcher::GroupedW8a8Int8,
            arm,
            moe_arm::fmt::W8A8_INT8,
            out_shape.dims().first().copied().unwrap_or(0),
        );
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Fused grouped MoE dispatch for CompressedTensors W8A8 FP8.
    pub fn moe_fused_grouped_dispatch_w8a8_fp8(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        sorted: &crate::kernels::charon::SortedRouting,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("a_scale_buf downcast failed".into()))?;

        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        moe_arm::note_arm(
            moe_arm::Launcher::GroupedW8a8Fp8,
            moe_arm::Arm::GroupedW8a8Fp8,
            moe_arm::fmt::W8A8_FP8,
            out_shape.dims().first().copied().unwrap_or(0),
        );
        let stream = self.launch_charon_grouped_dispatch_w8a8_fp8(
            activations,
            gate_r.device_ptr_checked()?,
            up_r.device_ptr_checked()?,
            down_r.device_ptr_checked()?,
            ascale_r.device_ptr_checked()?,
            sorted,
            &out_storage,
            hidden,
            inter,
            num_experts,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }

    /// Fused grouped MoE dispatch for AWQ.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_grouped_dispatch_awq(
        &self,
        activations: &RocmStorage,
        gate_buf: &dyn BackendStorage,
        up_buf: &dyn BackendStorage,
        down_buf: &dyn BackendStorage,
        a_scale_buf: &dyn BackendStorage,
        sorted: &crate::kernels::charon::SortedRouting,
        out_shape: &Shape,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        bits: u8,
        group_size: usize,
        gate_qw_off: i64,
        gate_qz_off: i64,
        gate_sc_off: i64,
        gate_stride: u64,
        down_qw_off: i64,
        down_qz_off: i64,
        down_sc_off: i64,
        down_stride: u64,
        routed_scaling_factor: f32,
    ) -> Result<(RocmStorage, RocmHandle)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gate_r = gate_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("gate_buf downcast failed".into()))?;
        let up_r = up_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("up_buf downcast failed".into()))?;
        let down_r = down_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("down_buf downcast failed".into()))?;
        let ascale_r = a_scale_buf
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("a_scale_buf downcast failed".into()))?;

        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        moe_arm::note_arm(
            moe_arm::Launcher::GroupedAwq,
            moe_arm::Arm::GroupedAwq,
            moe_arm::fmt::AWQ,
            out_shape.dims().first().copied().unwrap_or(0),
        );
        let stream = self.launch_charon_grouped_dispatch_awq(
            activations,
            gate_r.device_ptr_checked()?,
            up_r.device_ptr_checked()?,
            down_r.device_ptr_checked()?,
            ascale_r.device_ptr_checked()?,
            sorted,
            &out_storage,
            hidden,
            inter,
            num_experts,
            bits,
            group_size,
            gate_qw_off,
            gate_qz_off,
            gate_sc_off,
            gate_stride,
            down_qw_off,
            down_qz_off,
            down_sc_off,
            down_stride,
            routed_scaling_factor,
        )?;
        Ok((out_storage, RocmHandle::new(Some(stream))))
    }
}

impl RocmDevice {
    /// WhiteCrow u4-group128 grouped dispatch (`grim_moe_fused_dispatch_whitecrow`):
    /// expert weights ride stacked per-expert WhiteCrow blobs (one blob per
    /// projection, expert `e` at `e * stride`, each blob
    /// `[u64][qweight u32][u64][scales bf16][u64][zeros u8]`); activations are
    /// f32 and the kernel decodes u4 weights in-register. One block per
    /// (token, expert) pair; routing is read from device buffers, so the
    /// launch is decode-graph capture-safe. Writes `routing_scaling * w`
    /// -accumulated results into `out` (zeroed here via stream memset).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_whitecrow_grouped_into(
        &self,
        activations: &RocmStorage,
        gate_blob: &RocmStorage,
        up_blob: &RocmStorage,
        down_blob: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
        gate_stride: u64,
        down_stride: u64,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations.device_ptr.ok_or_else(|| {
            Error::Backend("whitecrow dispatch: activations has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("whitecrow dispatch: out has no device ptr".into()))?;

        // atomicAdd accumulation requires a zeroed destination; a stream
        // memset is a capture-safe graph node.
        check_hip("whitecrow dispatch hipMemsetAsync(out, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        let mut a = a_ptr as *mut c_void;
        let mut gw = gate_blob.device_ptr_checked()? as *mut c_void;
        let mut uw = up_blob.device_ptr_checked()? as *mut c_void;
        let mut dw = down_blob.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut rsf = routed_scaling_factor;
        let mut gs = gate_stride;
        let mut ds = down_stride;

        // One 256-thread block per pair; shared staging holds `inter` f32.
        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchWhitecrowGroupedInto,
            moe_arm::Arm::WhitecrowGrouped,
            moe_arm::fmt::WHITECROW_U4,
            num_pairs,
        );

        // DETERMINISM: the kernel below sums each pair's down row into the
        // token row with atomicAdd, so the float order is the CTA completion
        // order. On a single-token batch, run it over per-pair rows instead
        // (pair-index token ids) and sum those in fixed index order.
        if self.moe_combine_deterministic(
            activations,
            routing_tokens,
            None,
            num_pairs,
            hidden,
            out_storage,
            |gathered, ids, _ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gate_blob.device_ptr_checked()? as *mut c_void;
                let mut uw = up_blob.device_ptr_checked()? as *mut c_void;
                let mut dw = down_blob.device_ptr_checked()? as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
                let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_pairs_i = num_pairs as i32;
                let mut rsf = routed_scaling_factor;
                let mut gs = gate_stride;
                let mut ds = down_stride;
                self.launch_compute_kernel_with_solution(
                    "grim_moe_fused_dispatch_whitecrow",
                    HipDim3::new(num_pairs as u32, 1, 1),
                    HipDim3::new(256, 1, 1),
                    &mut [
                        arg(&mut a),
                        arg(&mut gw),
                        arg(&mut uw),
                        arg(&mut dw),
                        arg(&mut tok_ptr),
                        arg(&mut exp_ptr),
                        arg(&mut w_ptr),
                        arg(&mut optr),
                        arg(&mut hidden_i),
                        arg(&mut inter_i),
                        arg(&mut num_pairs_i),
                        arg(&mut rsf),
                        arg(&mut gs),
                        arg(&mut ds),
                    ],
                    None,
                    inter * std::mem::size_of::<f32>(),
                )?;
                Ok(())
            },
        )? {
            return Ok(self.active_stream());
        }

        let stream = self.launch_compute_kernel_with_solution(
            "grim_moe_fused_dispatch_whitecrow",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
                arg(&mut gs),
                arg(&mut ds),
            ],
            None,
            inter * std::mem::size_of::<f32>(),
        )?;
        Ok(stream)
    }
}

impl RocmDevice {
    /// Native K-quant grouped dispatch (`grim_moe_fused_dispatch_kq_native`):
    /// gate/up decode in-register from the resident IQ3_S per-expert banks,
    /// down from Q4_K, addressed through device pointer arrays (one u64 base
    /// pointer per expert — the banks themselves are the model's own weights,
    /// so this arm allocates no weight bytes). One block per (token, expert)
    /// pair; routing read from device buffers; capture-safe. Output is
    /// zeroed here via a stream memset, then accumulated with
    /// `routed_scaling * w`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_kq_native_into(
        &self,
        activations: &RocmStorage,
        gate_ptrs: &RocmStorage,
        up_ptrs: &RocmStorage,
        down_ptrs: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
        gate_row_bytes: u64,
        down_row_bytes: u64,
        down_fmt: i32,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_ptr = activations
            .device_ptr
            .ok_or_else(|| Error::Backend("kq dispatch: activations has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("kq dispatch: out has no device ptr".into()))?;

        check_hip("kq dispatch hipMemsetAsync(out, 0)", unsafe {
            hipMemsetAsync(
                out_ptr as *mut c_void,
                0,
                out_storage.bytes(),
                self.active_stream(),
            )
        })?;

        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        let mut a = a_ptr as *mut c_void;
        let mut g = gate_ptrs.device_ptr_checked()? as *mut c_void;
        let mut u = up_ptrs.device_ptr_checked()? as *mut c_void;
        let mut d = down_ptrs.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = out_ptr as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut num_experts_i = gate_ptrs.shape().dims()[0] as i32 / 2;
        let mut batch_i = out_storage.shape().dims()[0] as i32;
        let mut rsf = routed_scaling_factor;
        let mut phase_mask_i: i32 = std::env::var("GRIM_MOE_KQ_PHASE_MASK")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(3);
        let mut gate_row_bytes_i = gate_row_bytes as i32;
        let mut down_row_bytes_i = down_row_bytes as i32;
        let mut jlimit_i: i32 = std::env::var("GRIM_MOE_KQ_JLIMIT")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(inter as i32);
        let mut down_fmt_i = down_fmt;

        // One 256-thread block per pair; dynamic shared staging holds `inter`
        // f32 — the size MUST be passed at launch (unsized dynamic LDS page-
        // faults the GPU; see the WhiteCrow twin of this launcher).
        // DETERMINISM scratch: per-pair down rows, reduced in fixed order.
        use grim_tensor::{ArithType as _AT, Storage as _ST};
        static PAIR_OUT: std::sync::OnceLock<
            std::sync::Mutex<Option<(usize, usize, RocmStorage)>>,
        > = std::sync::OnceLock::new();
        let pcell = PAIR_OUT.get_or_init(|| std::sync::Mutex::new(None));
        let mut pguard = pcell.lock().unwrap_or_else(|e| e.into_inner());
        let np_key = num_pairs;
        if !matches!(pguard.as_ref(), Some((ord, key, _)) if *ord == self.ordinal && *key == np_key)
        {
            let po = RocmStorage::alloc_gpu(
                &Shape::new(vec![num_pairs * hidden]),
                DType {
                    arith: _AT::F32,
                    storage: _ST::Native,
                },
                &self.allocator,
                self.ordinal,
            )?;
            *pguard = Some((self.ordinal, np_key, po));
        }
        let pair_out_p = pguard
            .as_ref()
            .ok_or_else(|| Error::Backend("moe pair_out guard is None".into()))?
            .2
            .device_ptr_checked()? as *mut c_void;
        drop(pguard);
        let mut pair_out_p = pair_out_p;
        let mut det_i: i32 = if batch_i == 1 { 1 } else { 0 };
        moe_arm::note_arm(
            moe_arm::Launcher::FusedDispatchKqNativeInto,
            moe_arm::Arm::KqNative,
            moe_arm::fmt::kq(moe_arm::fmt::KQ_UNKNOWN, down_fmt.clamp(0, 255) as u8),
            num_pairs,
        );
        let stream = self.launch_compute_kernel_with_solution(
            "grim_moe_fused_dispatch_kq_native",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut g),
                arg(&mut u),
                arg(&mut d),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut rsf),
                arg(&mut num_experts_i),
                arg(&mut batch_i),
                arg(&mut phase_mask_i),
                arg(&mut gate_row_bytes_i),
                arg(&mut down_row_bytes_i),
                arg(&mut jlimit_i),
                arg(&mut down_fmt_i),
                arg(&mut pair_out_p),
                arg(&mut det_i),
            ],
            None,
            inter * std::mem::size_of::<f32>(),
        )?;
        // DETERMINISM: the kernel now writes per-pair rows into pair_out;
        // reduce them into `out` in fixed pair order (batch is always 1 on
        // this decode path — one token's 4..top_k pairs).
        if det_i == 1 {
            let reduce_blocks = hidden.div_ceil(256) as u32;
            let mut po = pair_out_p;
            let mut np_i = num_pairs as i32;
            let mut hi2 = hidden as i32;
            self.launch_compute_kernel(
                "grim_moe_pairs_reduce",
                HipDim3::new(reduce_blocks, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [arg(&mut po), arg(&mut optr), arg(&mut hi2), arg(&mut np_i)],
            )?;
        }
        Ok(stream)
    }

    /// Weighted fixed-order reduction of per-expert rows `[rows, hidden]`
    /// into one token output: `out[h] = sum_r wts[r] * rows[r][h]`.
    /// The grouped MoE kernels' non-scatter branch writes UNWEIGHTED rows, so
    /// this is the exact deterministic replacement for the `atomicAdd`
    /// scatter combine (`grim_moe_rows_reduce_w`, kernels/iq_gemm.rs).
    pub fn launch_moe_rows_reduce_w(
        &self,
        rows: &RocmStorage,
        wts: &RocmStorage,
        out: &RocmStorage,
        hidden: usize,
        nrows: usize,
    ) -> Result<()> {
        let mut rp = rows
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_rows_reduce_w: rows has no ptr".into()))?;
        let mut wp = wts
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_rows_reduce_w: wts has no ptr".into()))?;
        let mut op = out
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_rows_reduce_w: out has no ptr".into()))?;
        let mut hi = hidden as i32;
        let mut nr = nrows as i32;
        self.launch_compute_kernel(
            "grim_moe_rows_reduce_w",
            HipDim3::new(hidden.div_ceil(256) as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut rp),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut hi),
                arg(&mut nr),
            ],
        )?;
        Ok(())
    }

    /// Batched weighted fixed-order reduction of per-expert rows `[seq, k_top, hidden]`
    /// into `[seq, hidden]` in a single kernel launch (`grim_moe_rows_reduce_w_batched`).
    /// Per-token accumulation order (`r = 0..k_top` ascending) is bitwise identical to
    /// `launch_moe_rows_reduce_w`.
    pub fn launch_moe_rows_reduce_w_batched(
        &self,
        rows: &RocmStorage,
        wts: &RocmStorage,
        out: &RocmStorage,
        hidden: usize,
        k_top: usize,
        seq: usize,
    ) -> Result<()> {
        let mut rp = rows
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_rows_reduce_w_batched: rows has no ptr".into()))?;
        let mut wp = wts
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_rows_reduce_w_batched: wts has no ptr".into()))?;
        let mut op = out
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_rows_reduce_w_batched: out has no ptr".into()))?;
        let mut hi = hidden as i32;
        let mut kt = k_top as i32;
        let mut sq = seq as i32;
        self.launch_compute_kernel(
            "grim_moe_rows_reduce_w_batched",
            HipDim3::new(hidden.div_ceil(256) as u32, seq as u32, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut rp),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut hi),
                arg(&mut kt),
                arg(&mut sq),
            ],
        )?;
        Ok(())
    }

    /// Fixed-order reduction of per-expert rows `[rows, hidden]` into one
    /// token output. The deterministic half of the grouped-MoE combine: a
    /// kernel that writes each expert slot's weighted row to its own row
    /// (no `atomicAdd`) is followed by this, which sums slot 0..rows in
    /// index order. Same kernel the native KQ dispatch uses
    /// (`grim_moe_pairs_reduce`, kernels/iq_gemm.rs).
    pub fn launch_moe_pairs_reduce(
        &self,
        pair_out: &RocmStorage,
        out: &RocmStorage,
        hidden: usize,
        rows: usize,
    ) -> Result<()> {
        let po = pair_out
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_pairs_reduce: pair_out has no ptr".into()))?;
        let op = out
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_pairs_reduce: out has no ptr".into()))?;
        self.launch_moe_pairs_reduce_ptr(po, op, hidden, rows)
    }

    fn launch_moe_pairs_reduce_ptr(
        &self,
        pair_out: u64,
        out: u64,
        hidden: usize,
        rows: usize,
    ) -> Result<()> {
        let mut po = pair_out;
        let mut op = out;
        let mut hi = hidden as i32;
        let mut np = rows as i32;
        self.launch_compute_kernel(
            "grim_moe_pairs_reduce",
            HipDim3::new(hidden.div_ceil(256) as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [arg(&mut po), arg(&mut op), arg(&mut hi), arg(&mut np)],
        )?;
        Ok(())
    }

    /// Deterministic combine for the grouped (token-sorted) MoE arms on a
    /// single-token batch.
    ///
    /// The grouped kernels scatter each routed slot into the token row with
    /// `atomicAdd`, so the float sum order is the CTA completion order. Here
    /// the kernel is launched over per-slot rows instead - the gather hands it
    /// pair-index token ids, every `(slot, h)` is written exactly once - and
    /// the rows are summed in fixed index order by `grim_moe_pairs_reduce`.
    /// Same terms, fixed order.
    ///
    /// Padding slots (sentinel token id, weight 0) gather row 0, never an
    /// out-of-range row, and contribute exactly +0.
    ///
    /// Returns `Ok(false)` - caller keeps the atomic launch - for multi-token
    /// batches (the reduce writes one token row), empty routing, or an active
    /// graph-capture session (the gather needs an H2D upload, which capture
    /// refuses).
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_combine_deterministic(
        &self,
        activations: &RocmStorage,
        gate_ptr: u64,
        up_ptr: u64,
        down_ptr: u64,
        sorted: &crate::kernels::charon::SortedRouting,
        out_storage: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
        entry: &str,
    ) -> Result<bool> {
        if out_storage.shape().dims().first().copied() != Some(1)
            || sorted.num_tokens_post_padded == 0
            || self.active_capture_stream().is_some()
        {
            return Ok(false);
        }
        // One routed token: every real token id is 0, padding clamps to 0 too.
        let gather: Vec<f32> = sorted
            .sorted_token_ids
            .iter()
            .map(|&t| f32::from_bits(crate::kernels::charon::gather_token_for_slot(t, 1)))
            .collect();
        let tok_dev = self.from_cpu(&gather, &Shape::new(vec![gather.len()]), DType::U32)?;
        let tok_r = tok_dev
            .as_ref()
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("grouped det combine: token ids not RocmStorage".into())
            })?;
        let exp_ptr = upload_device_buffer(self.ordinal, &sorted.sorted_expert_ids)?;
        let w_ptr = upload_device_buffer(self.ordinal, &sorted.sorted_weights)?;
        let wave = self.wavefront_size() as u32;
        let plan = crate::kernels::charon::plan_grouped_dispatch(sorted, wave);
        let ran = self.moe_combine_deterministic(
            activations,
            tok_r,
            None,
            sorted.num_tokens_post_padded,
            hidden,
            out_storage,
            |gathered, ids, _ascale, rows| {
                let mut a = gathered as *mut c_void;
                let mut gw = gate_ptr as *mut c_void;
                let mut uw = up_ptr as *mut c_void;
                let mut dw = down_ptr as *mut c_void;
                let mut tok_ptr = ids as *mut c_void;
                let mut exp_p = exp_ptr;
                let mut w_p = w_ptr;
                let mut optr = rows as *mut c_void;
                let mut hidden_i = hidden as i32;
                let mut inter_i = inter as i32;
                let mut num_tokens_i = sorted.num_tokens_post_padded as i32;
                let mut block_size_i = sorted.block_size as i32;
                let mut rsf = routed_scaling_factor;
                let grid = HipDim3::new(plan.grid_x, 1, 1);
                let block = HipDim3::new(plan.block_x, 1, 1);
                if entry == "grim_moe_fused_grouped" {
                    // FP32 entry takes the two trailing backward-stash pointers.
                    let mut shg = 0 as *mut c_void;
                    let mut shu = 0 as *mut c_void;
                    self.launch_compute_kernel(
                        entry,
                        grid,
                        block,
                        &mut [
                            arg(&mut a),
                            arg(&mut gw),
                            arg(&mut uw),
                            arg(&mut dw),
                            arg(&mut tok_ptr),
                            arg(&mut exp_p),
                            arg(&mut w_p),
                            arg(&mut optr),
                            arg(&mut hidden_i),
                            arg(&mut inter_i),
                            arg(&mut num_tokens_i),
                            arg(&mut block_size_i),
                            arg(&mut rsf),
                            arg(&mut shg),
                            arg(&mut shu),
                        ],
                    )?;
                } else {
                    self.launch_compute_kernel(
                        entry,
                        grid,
                        block,
                        &mut [
                            arg(&mut a),
                            arg(&mut gw),
                            arg(&mut uw),
                            arg(&mut dw),
                            arg(&mut tok_ptr),
                            arg(&mut exp_p),
                            arg(&mut w_p),
                            arg(&mut optr),
                            arg(&mut hidden_i),
                            arg(&mut inter_i),
                            arg(&mut num_tokens_i),
                            arg(&mut block_size_i),
                            arg(&mut rsf),
                        ],
                    )?;
                }
                Ok(())
            },
        )?;
        // Stream-ordered free: the launch and reduce above are already enqueued.
        if self.active_capture_stream().is_none() {
            unsafe {
                let st = self.active_stream();
                let _ = hipFreeAsync(exp_ptr, st);
                let _ = hipFreeAsync(w_ptr, st);
            }
        }
        Ok(ran)
    }

    /// Deterministic combine for a per-pair scatter MoE arm on a single-token
    /// batch.
    ///
    /// The resident MoE kernels accumulate each pair's down row into the
    /// token row with `atomicAdd`, so the float sum order is the CTA
    /// completion order. This gathers each pair's activation row (and the
    /// per-token act scale, when the arm takes one) into its own row, runs
    /// the arm's kernel with pair-index token ids - every `(pair, h)` is then
    /// written exactly once - and sums the weighted per-pair rows in fixed
    /// index order (`grim_moe_pairs_reduce`). Same terms as the atomic path,
    /// fixed summation order; bitwise reproducible across runs.
    ///
    /// `launch(gathered_act, pair_ids, gathered_ascale, rows)` must launch the
    /// arm's kernel over exactly `num_pairs` blocks, writing its usual
    /// weighted value `routed_scaling_factor * w * acc` into
    /// `rows[pair * hidden + h]` (the same value the atomic path adds).
    ///
    /// Returns `Ok(false)` - caller keeps the atomic path - for multi-token
    /// batches (the reduce writes one token row) and empty routing.
    #[allow(clippy::too_many_arguments)]
    fn moe_combine_deterministic(
        &self,
        activations: &RocmStorage,
        routing_tokens: &RocmStorage,
        a_scale: Option<&RocmStorage>,
        num_pairs: usize,
        hidden: usize,
        out_storage: &RocmStorage,
        launch: impl FnOnce(u64, u64, Option<u64>, u64) -> Result<()>,
    ) -> Result<bool> {
        if num_pairs == 0 || out_storage.shape().dims()[0] != 1 {
            return Ok(false);
        }
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("moe det combine: out has no device ptr".into()))?;
        let (gathered, ids, rows, ascale) =
            self.moe_det_scratch(num_pairs, hidden, a_scale.is_some())?;
        let mut xp = activations
            .device_ptr
            .ok_or_else(|| Error::Backend("moe det combine: activations has no ptr".into()))?;
        let mut tp = routing_tokens
            .device_ptr
            .ok_or_else(|| Error::Backend("moe det combine: routing tokens has no ptr".into()))?;
        let mut gp = gathered;
        let mut ip = ids;
        let mut hi = hidden as i32;
        self.launch_compute_kernel(
            "grim_moe_gather_rows_ids",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut xp),
                arg(&mut tp),
                arg(&mut gp),
                arg(&mut ip),
                arg(&mut hi),
            ],
        )?;
        let ascale_arg = match a_scale {
            Some(asc) => {
                let mut ap = asc
                    .device_ptr
                    .ok_or_else(|| Error::Backend("moe det combine: a_scale has no ptr".into()))?;
                let mut agp = ascale;
                let mut one = 1i32;
                self.launch_compute_kernel(
                    "grim_moe_gather_rows",
                    HipDim3::new(num_pairs as u32, 1, 1),
                    HipDim3::new(32, 1, 1),
                    &mut [arg(&mut ap), arg(&mut tp), arg(&mut agp), arg(&mut one)],
                )?;
                Some(ascale)
            }
            None => None,
        };
        // The arm kernels accumulate into their out argument with atomicAdd;
        // per-pair rows are unique addresses, but the buffer is reused across
        // calls and must start at zero for the value to be exactly the pair's.
        check_hip("moe det combine hipMemset(rows, 0)", unsafe {
            hipMemsetAsync(
                rows as *mut c_void,
                0,
                num_pairs * hidden * std::mem::size_of::<f32>(),
                self.active_stream(),
            )
        })?;
        launch(gathered, ids, ascale_arg, rows)?;
        self.launch_moe_pairs_reduce_ptr(rows, out_ptr, hidden, num_pairs)?;
        Ok(true)
    }

    /// Device scratch for [`Self::moe_combine_deterministic`], cached by
    /// (ordinal, num_pairs, hidden, has_ascale) and never evicted: entries
    /// live for the process so a captured graph keeps stable addresses.
    fn moe_det_scratch(
        &self,
        num_pairs: usize,
        hidden: usize,
        has_ascale: bool,
    ) -> Result<(u64, u64, u64, u64)> {
        use grim_tensor::dtype::{ArithType, Storage};
        static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<MoeDetScratch>>> =
            std::sync::OnceLock::new();
        let cell = CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        let ptrs = |e: &MoeDetScratch| -> Result<(u64, u64, u64, u64)> {
            Ok((
                e.gathered
                    .device_ptr
                    .ok_or_else(|| Error::Backend("moe det scratch: gathered".into()))?,
                e.ids
                    .device_ptr
                    .ok_or_else(|| Error::Backend("moe det scratch: ids".into()))?,
                e.rows
                    .device_ptr
                    .ok_or_else(|| Error::Backend("moe det scratch: rows".into()))?,
                e.ascale
                    .device_ptr
                    .ok_or_else(|| Error::Backend("moe det scratch: ascale".into()))?,
            ))
        };
        if let Some(e) = guard.iter().find(|e| {
            e.ordinal == self.ordinal
                && e.num_pairs == num_pairs
                && e.hidden == hidden
                && e.has_ascale == has_ascale
        }) {
            return ptrs(e);
        }
        let f32d = || DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        };
        let u32d = || DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        };
        let n = (num_pairs * hidden).max(1);
        let entry = MoeDetScratch {
            ordinal: self.ordinal,
            num_pairs,
            hidden,
            has_ascale,
            gathered: RocmStorage::alloc_gpu(
                &Shape::new(vec![n]),
                f32d(),
                &self.allocator,
                self.ordinal,
            )?,
            ids: RocmStorage::alloc_gpu(
                &Shape::new(vec![num_pairs.max(1)]),
                u32d(),
                &self.allocator,
                self.ordinal,
            )?,
            rows: RocmStorage::alloc_gpu(
                &Shape::new(vec![n]),
                f32d(),
                &self.allocator,
                self.ordinal,
            )?,
            ascale: RocmStorage::alloc_gpu(
                &Shape::new(vec![num_pairs.max(1)]),
                f32d(),
                &self.allocator,
                self.ordinal,
            )?,
        };
        let out = ptrs(&entry)?;
        guard.push(entry);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// PREFILL dequant-once MoE arm (eval/prefill shapes, seq_len >= 32).
// For each expert: dequant its three packed banks into a rolling f32 scratch
// (44 MB, fits where a whole-layer F16 copy would not), gather the pairs
// routed to it, run gate/up/down matmuls on the proven matmul path, and
// scaled scatter-add into the layer output. NOT capture-safe (host routing
// readback) — decode stays on the per-pair kernel.
// ---------------------------------------------------------------------------
pub struct MoEDequantGemmScratch {
    pub bg_t: RocmStorage, // [inter, hidden]  (A x B^T convention)
    pub bu_t: RocmStorage, // [inter, hidden]
    pub bd_t: RocmStorage, // [hidden, inter]
    /// Per-count-bucket gather/matmul buffers, sorted by bucket size. The
    /// matmul validates A's rows against the output's M, so every GEMM must
    /// run at a shape where A, B and C agree — the bucket IS that shape.
    /// Rows beyond the expert's real count hold stale data; only `count`
    /// rows are ever scattered, and silu of stale finite data is finite.
    pub buckets: Vec<(usize, MoEBucketBufs)>,
    /// Pair-indexed down outputs, rows in TOKEN-sorted order (determinism).
    pub dtf: RocmStorage, // [num_pairs, hidden]
    pub key: (usize, usize, usize),
}

pub struct MoEBucketBufs {
    pub xe: RocmStorage, // [bucket, hidden]
    pub yg: RocmStorage, // [bucket, inter]
    pub yu: RocmStorage, // [bucket, inter]
    pub dt: RocmStorage, // [bucket, hidden]
}

static MOE_DG_SCRATCH: std::sync::OnceLock<
    std::sync::Mutex<Option<(usize, MoEDequantGemmScratch)>>,
> = std::sync::OnceLock::new();

impl MoEDequantGemmScratch {
    /// Device bytes held by this scratch (T6 window sweep accounting).
    pub fn charged_bytes(&self) -> u64 {
        let mut total =
            self.bg_t.bytes() + self.bu_t.bytes() + self.bd_t.bytes() + self.dtf.bytes();
        for (_, b) in &self.buckets {
            total += b.xe.bytes() + b.yg.bytes() + b.yu.bytes() + b.dt.bytes();
        }
        total as u64
    }
}

impl RocmDevice {
    /// Device bytes held by the prefill dequant-once GEMM scratch (T6 window
    /// sweep accounting). `None` when no scratch is allocated for this device.
    pub fn moe_prefill_gemm_scratch_bytes(&self) -> Option<u64> {
        let cell = MOE_DG_SCRATCH.get()?;
        let guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some((ord, s)) if *ord == self.ordinal => Some(s.charged_bytes()),
            _ => None,
        }
    }

    /// See the module-level comment. Returns Ok(()) after writing `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dequant_gemm_prefill_into(
        &self,
        x_rocm: &RocmStorage,
        g_ptrs: &RocmStorage,
        u_ptrs: &RocmStorage,
        d_ptrs: &RocmStorage,
        tokens_rocm: &RocmStorage,
        experts_rocm: &RocmStorage,
        weights_rocm: &RocmStorage,
        num_pairs: usize,
        out: &RocmStorage,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
        gate_row_bytes: u64,
        down_row_bytes: u64,
        gate_fmt: i32,
        down_fmt: i32,
    ) -> Result<()> {
        self.moe_dequant_gemm_prefill_range_into(
            x_rocm,
            g_ptrs,
            u_ptrs,
            d_ptrs,
            tokens_rocm,
            experts_rocm,
            weights_rocm,
            0,
            num_pairs,
            num_pairs,
            out,
            0,
            hidden,
            inter,
            routed_scaling_factor,
            gate_row_bytes,
            down_row_bytes,
            gate_fmt,
            down_fmt,
            false,
            false,
        )
    }

    /// Windowed form of [`Self::moe_dequant_gemm_prefill_into`]: processes the
    /// pairs `[pair_base, pair_base + pair_count)` of the full routing buffers.
    ///
    /// - Token ids stay ABSOLUTE: `offs` is indexed by the absolute token row and
    ///   the token reduce writes absolute rows of `out` (`[tokens_total, hidden]`,
    ///   zero-filled by the caller). Token rows outside the window keep
    ///   `lo == hi` and are left untouched (`reduce_skip_empty`), so consecutive
    ///   windows never clobber each other.
    /// - `pair_capacity` keys the scratch, so every window of one sweep reuses the
    ///   same buffers; a smaller tail window is processed as-is (no padding).
    /// - `reduce_after_loop` runs the per-token reduce once after all expert
    ///   segments instead of after every segment.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dequant_gemm_prefill_range_into(
        &self,
        x_rocm: &RocmStorage,
        g_ptrs: &RocmStorage,
        u_ptrs: &RocmStorage,
        d_ptrs: &RocmStorage,
        tokens_rocm: &RocmStorage,
        experts_rocm: &RocmStorage,
        weights_rocm: &RocmStorage,
        pair_base: usize,
        pair_count: usize,
        pair_capacity: usize,
        out: &RocmStorage,
        tokens_total: usize,
        hidden: usize,
        inter: usize,
        routed_scaling_factor: f32,
        gate_row_bytes: u64,
        down_row_bytes: u64,
        gate_fmt: i32,
        down_fmt: i32,
        reduce_skip_empty: bool,
        reduce_after_loop: bool,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        use grim_tensor::{ArithType, MemoryOps, Storage};
        if std::env::var_os("GRIM_MOE_PREFILL_GEMM_TRACE").is_some() {
            eprintln!(
                "[dg-entry] arm entered: pair_base={pair_base} pair_count={pair_count} tokens_total={tokens_total} hidden={hidden} inter={inter}"
            );
        }
        if pair_count == 0 {
            return Ok(());
        }

        moe_arm::note_arm(
            moe_arm::Launcher::PrefillDequantGemmInto,
            moe_arm::Arm::PrefillDequantGemm,
            moe_arm::fmt::kq(
                u8::try_from(gate_fmt).unwrap_or(moe_arm::fmt::KQ_UNKNOWN),
                u8::try_from(down_fmt).unwrap_or(moe_arm::fmt::KQ_UNKNOWN),
            ),
            pair_count,
        );

        // 1. Routing readback (tiny; prefill is not capture-bound). The buffers
        //    hold the FULL routing table; this call owns [pair_base, pair_end).
        let tok_host = tokens_rocm
            .copy_to_host()
            .map_err(|e| Error::Backend(e.to_string()))?;
        let exp_host = experts_rocm
            .copy_to_host()
            .map_err(|e| Error::Backend(e.to_string()))?;
        let w_host = weights_rocm
            .copy_to_host()
            .map_err(|e| Error::Backend(e.to_string()))?;
        let u32le = |b: &[u8], i: usize| {
            u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
        };
        let f32le = |b: &[u8], i: usize| {
            f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
        };
        let mut order: Vec<usize> = (0..pair_count).collect();
        order.sort_by_key(|&l| u32le(&exp_host, pair_base + l));

        // Determinism: rank every pair of THIS RANGE by (token, original
        // index). Each expert's down rows land at these positions in a
        // pair-indexed buffer, and the final per-token reduction sums them in
        // this fixed order — no atomics.
        let mut tsorted: Vec<usize> = (0..pair_count).collect();
        tsorted.sort_by_key(|&l| (u32le(&tok_host, pair_base + l), l));
        let rank_of_orig: Vec<usize> = {
            let mut r = vec![0usize; pair_count];
            for (pos, &l) in tsorted.iter().enumerate() {
                r[l] = pos;
            }
            r
        };
        // Absolute token span of this range (whole rows => [a, b)).
        let (tok_lo, tok_hi) = if tsorted.is_empty() {
            (0usize, 0usize)
        } else {
            (
                u32le(&tok_host, pair_base + tsorted[0]) as usize,
                u32le(&tok_host, pair_base + tsorted[tsorted.len() - 1]) as usize + 1,
            )
        };
        let num_tokens = if tokens_total == 0 {
            tok_hi
        } else {
            tokens_total
        };
        let mut offs: Vec<i32> = vec![0i32; num_tokens + 1];
        {
            let mut s = 0usize;
            while s < tsorted.len() {
                let t = u32le(&tok_host, pair_base + tsorted[s]) as usize;
                let mut e2 = s;
                while e2 < tsorted.len() && u32le(&tok_host, pair_base + tsorted[e2]) as usize == t
                {
                    e2 += 1;
                }
                offs[t] = s as i32;
                offs[t + 1] = e2 as i32;
                s = e2;
            }
            // Forward-fill for tokens with no pairs inside this range (lo == hi).
            // Rows outside [tok_lo, tok_hi) keep 0/0: the reduce skips them when
            // `reduce_skip_empty` (windowed callers), so nothing outside the
            // window is written.
            let mut prev = if tok_lo < offs.len() { offs[tok_lo] } else { 0 };
            for t in tok_lo..tok_hi {
                if offs[t] != offs[t + 1] {
                    prev = offs[t + 1];
                } else {
                    offs[t] = prev;
                    offs[t + 1] = prev;
                }
            }
            // Rows AFTER the range: offs[tok_hi] is the window's pair end and is
            // also read as the last in-window token's `hi`, so it cannot be
            // zeroed - extend the end forward instead. Every following token then
            // sees [end, end) and is skipped; a 0 there would make the first
            // out-of-window token read lo > hi and be zero-written.
            for t in tok_hi..num_tokens {
                offs[t] = pair_count as i32;
                offs[t + 1] = pair_count as i32;
            }
        }
        let offs_st = MemoryOps::from_cpu_bytes(
            self as &dyn grim_tensor::BackendDevice,
            unsafe { std::slice::from_raw_parts(offs.as_ptr() as *const u8, offs.len() * 4) },
            &Shape::new(vec![offs.len()]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .map_err(|e2| Error::Backend(format!("dg offs h2d: {e2}")))?;
        let sorted_toks: Vec<i32> = order
            .iter()
            .map(|&l| u32le(&tok_host, pair_base + l) as i32)
            .collect();
        let sorted_wts: Vec<f32> = order
            .iter()
            .map(|&l| f32le(&w_host, pair_base + l) * routed_scaling_factor)
            .collect();

        // 2. Scratch + stream. The cache guard is held for the whole arm so
        // the storages stay borrowed (RocmStorage is not Clone); the arm is
        // called once per layer, sequentially.
        let cell = MOE_DG_SCRATCH.get_or_init(|| std::sync::Mutex::new(None));
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        // Capacity-keyed: every window of one sweep (including the smaller
        // tail) reuses the same buffers; the key never shrinks with a tail.
        let cap = pair_capacity.max(pair_count);
        let need_key = (hidden, inter, cap);
        if !matches!(guard.as_ref(), Some((ord, s)) if *ord == self.ordinal && s.key == need_key) {
            let f32ty = DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            };
            let s = MoEDequantGemmScratch {
                bg_t: RocmStorage::alloc_gpu(
                    &Shape::new(vec![inter, hidden]),
                    f32ty.clone(),
                    &self.allocator,
                    self.ordinal,
                )?,
                bu_t: RocmStorage::alloc_gpu(
                    &Shape::new(vec![inter, hidden]),
                    f32ty.clone(),
                    &self.allocator,
                    self.ordinal,
                )?,
                bd_t: RocmStorage::alloc_gpu(
                    &Shape::new(vec![hidden, inter]),
                    f32ty.clone(),
                    &self.allocator,
                    self.ordinal,
                )?,
                buckets: {
                    let mut buckets = Vec::new();
                    let mut b = 32usize;
                    while b < cap {
                        buckets.push((
                            b,
                            MoEBucketBufs {
                                xe: RocmStorage::alloc_gpu(
                                    &Shape::new(vec![b, hidden]),
                                    f32ty.clone(),
                                    &self.allocator,
                                    self.ordinal,
                                )?,
                                yg: RocmStorage::alloc_gpu(
                                    &Shape::new(vec![b, inter]),
                                    f32ty.clone(),
                                    &self.allocator,
                                    self.ordinal,
                                )?,
                                yu: RocmStorage::alloc_gpu(
                                    &Shape::new(vec![b, inter]),
                                    f32ty.clone(),
                                    &self.allocator,
                                    self.ordinal,
                                )?,
                                dt: RocmStorage::alloc_gpu(
                                    &Shape::new(vec![b, hidden]),
                                    f32ty.clone(),
                                    &self.allocator,
                                    self.ordinal,
                                )?,
                            },
                        ));
                        b *= 2;
                    }
                    buckets.push((
                        cap,
                        MoEBucketBufs {
                            xe: RocmStorage::alloc_gpu(
                                &Shape::new(vec![cap, hidden]),
                                f32ty.clone(),
                                &self.allocator,
                                self.ordinal,
                            )?,
                            yg: RocmStorage::alloc_gpu(
                                &Shape::new(vec![cap, inter]),
                                f32ty.clone(),
                                &self.allocator,
                                self.ordinal,
                            )?,
                            yu: RocmStorage::alloc_gpu(
                                &Shape::new(vec![cap, inter]),
                                f32ty.clone(),
                                &self.allocator,
                                self.ordinal,
                            )?,
                            dt: RocmStorage::alloc_gpu(
                                &Shape::new(vec![cap, hidden]),
                                f32ty.clone(),
                                &self.allocator,
                                self.ordinal,
                            )?,
                        },
                    ));
                    buckets
                },
                dtf: RocmStorage::alloc_gpu(
                    &Shape::new(vec![cap, hidden]),
                    f32ty.clone(),
                    &self.allocator,
                    self.ordinal,
                )?,
                key: need_key,
            };
            *guard = Some((self.ordinal, s));
        }
        let scratch = &guard
            .as_ref()
            .ok_or_else(|| Error::Backend("moe scratch guard is None".into()))?
            .1;
        let _stream = self.active_stream();

        let gate_ptrs_p = g_ptrs.device_ptr_checked()? as *mut c_void;
        let up_ptrs_p = u_ptrs.device_ptr_checked()? as *mut c_void;
        let down_ptrs_p = d_ptrs.device_ptr_checked()? as *mut c_void;
        let a_x_p = x_rocm.device_ptr_checked()? as *mut c_void;
        let out_p = out.device_ptr_checked()? as *mut c_void;

        // 3. Per-expert segments in the sorted order.
        let (mut t_up, mut t_dq, mut t_ga, mut t_gm, mut t_si, mut t_sc) = (
            std::time::Instant::now(),
            std::time::Instant::now(),
            std::time::Instant::now(),
            std::time::Instant::now(),
            std::time::Instant::now(),
            std::time::Instant::now(),
        );
        let mut n_experts_seen = 0usize;
        let mut seg_start = 0usize;
        while seg_start < pair_count {
            let e = u32le(&exp_host, pair_base + order[seg_start]) as usize;
            let mut seg_end = seg_start;
            while seg_end < pair_count && u32le(&exp_host, pair_base + order[seg_end]) == e as u32 {
                seg_end += 1;
            }
            let count = seg_end - seg_start;
            let toks_slice: Vec<i32> = sorted_toks[seg_start..seg_end].to_vec();
            let wts_slice: Vec<f32> = sorted_wts[seg_start..seg_end].to_vec();
            t_up = std::time::Instant::now();
            let toks_st = MemoryOps::from_cpu_bytes(
                self as &dyn grim_tensor::BackendDevice,
                unsafe { std::slice::from_raw_parts(toks_slice.as_ptr() as *const u8, count * 4) },
                &Shape::new(vec![count]),
                DType {
                    arith: ArithType::U32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e2| Error::Backend(format!("dg toks h2d: {e2}")))?;
            let wts_st = MemoryOps::from_cpu_bytes(
                self as &dyn grim_tensor::BackendDevice,
                unsafe { std::slice::from_raw_parts(wts_slice.as_ptr() as *const u8, count * 4) },
                &Shape::new(vec![count]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e2| Error::Backend(format!("dg wts h2d: {e2}")))?;
            let mut toks_p = crate::device::util::as_rocm(toks_st.as_ref())?.device_ptr_checked()?
                as *mut c_void;
            let mut wts_p =
                crate::device::util::as_rocm(wts_st.as_ref())?.device_ptr_checked()? as *mut c_void;
            let idx_slice: Vec<i32> = order[seg_start..seg_end]
                .iter()
                .map(|&orig| rank_of_orig[orig] as i32)
                .collect();
            let idx_st = MemoryOps::from_cpu_bytes(
                self as &dyn grim_tensor::BackendDevice,
                unsafe { std::slice::from_raw_parts(idx_slice.as_ptr() as *const u8, count * 4) },
                &Shape::new(vec![count]),
                DType {
                    arith: ArithType::U32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e2| Error::Backend(format!("dg idx h2d: {e2}")))?;
            let idx_p =
                crate::device::util::as_rocm(idx_st.as_ref())?.device_ptr_checked()? as *mut c_void;

            // (a) dequant expert e's banks, transposed, into the scratch.
            t_dq = std::time::Instant::now();
            n_experts_seen += 1;
            let mut gate_ptrs_p = gate_ptrs_p;
            let mut up_ptrs_p = up_ptrs_p;
            let mut down_ptrs_p = down_ptrs_p;
            let mut og = scratch.bg_t.device_ptr_checked()? as *mut c_void;
            let mut ou = scratch.bu_t.device_ptr_checked()? as *mut c_void;
            let mut od = scratch.bd_t.device_ptr_checked()? as *mut c_void;
            let mut inter_i = inter as i32;
            let mut hidden_i = hidden as i32;
            let mut expert_i = e as i32;
            let mut grb_i = gate_row_bytes as i32;
            let mut drb_i = down_row_bytes as i32;
            let mut gfmt_i = gate_fmt;
            let mut dfmt_i = down_fmt;
            self.launch_compute_kernel(
                "grim_dequant_expert_banks_f32",
                HipDim3::new(hidden.max(inter) as u32, 3, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut gate_ptrs_p),
                    arg(&mut up_ptrs_p),
                    arg(&mut down_ptrs_p),
                    arg(&mut og),
                    arg(&mut ou),
                    arg(&mut od),
                    arg(&mut inter_i),
                    arg(&mut hidden_i),
                    arg(&mut expert_i),
                    arg(&mut grb_i),
                    arg(&mut drb_i),
                    arg(&mut gfmt_i),
                    arg(&mut dfmt_i),
                ],
            )?;

            // Bucket this expert's count: all GEMMs run at the bucket shape
            // (A rows == C rows) so the matmul shape checks pass and every
            // buffer is preallocated — no per-call allocation.
            let bucket = scratch
                .buckets
                .iter()
                .find(|(b, _)| *b >= count)
                .map(|(b, bufs)| (*b, bufs))
                .ok_or_else(|| {
                    Error::Backend(format!(
                        "no bucket for count={count} (pair_count={pair_count})"
                    ))
                })?;
            let (bsize, bb) = bucket;

            // (b) gather this expert's token rows into the bucket's Xe.
            t_ga = std::time::Instant::now();
            let mut a_x_p = a_x_p;
            let mut xe_p = bb.xe.device_ptr_checked()? as *mut c_void;
            self.launch_compute_kernel(
                "grim_moe_gather_rows",
                HipDim3::new(count as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut a_x_p),
                    arg(&mut toks_p),
                    arg(&mut xe_p),
                    arg(&mut hidden_i),
                ],
            )?;

            // (c) gate / up matmuls on the proven path, into preallocated
            //     bucket outputs: Y[bsize,inter] = Xe[bsize,hidden] x B[hidden,inter]
            t_gm = std::time::Instant::now();
            let bg_ref: &dyn grim_tensor::BackendStorage = &scratch.bg_t;
            let bu_ref: &dyn grim_tensor::BackendStorage = &scratch.bu_t;
            let bd_ref: &dyn grim_tensor::BackendStorage = &scratch.bd_t;
            self.matmul_op_into(&bb.xe, bg_ref, &bb.yg, crate::autotune::GemmOp::Ffn)?;
            self.matmul_op_into(&bb.xe, bu_ref, &bb.yu, crate::autotune::GemmOp::Ffn)?;
            let mut yg_p = bb.yg.device_ptr_checked()? as *mut c_void;
            let mut yu_p = bb.yu.device_ptr_checked()? as *mut c_void;

            // Probe: manual gate dot vs the bucket GEMM (first expert, layer 0).
            if std::env::var_os("GRIM_MOE_PREFILL_GEMM_TRACE").is_some() && seg_start == 0 {
                static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                if ONCE.set(()).is_ok() {
                    let rd = |ptr: *const c_void, n: usize| -> Vec<f32> {
                        let mut b = vec![0u8; n * 4];
                        let _ = unsafe {
                            // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                            crate::memory::storage::count_blocking_d2h();
                            crate::hipMemcpy(
                                b.as_mut_ptr() as *mut c_void,
                                ptr,
                                n * 4,
                                crate::HipMemcpyKind::DeviceToHost,
                            )
                        };
                        b.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let xe0 = rd(bb.xe.device_ptr_checked()? as *const c_void, hidden);
                    let bg0 = rd(scratch.bg_t.device_ptr_checked()? as *const c_void, hidden);
                    let manual: f32 = xe0.iter().zip(&bg0).map(|(a, b)| a * b).sum();
                    let yg0 = rd(yg_p as *const c_void, 4);
                    eprintln!(
                        "[dg-parity] count={count} bucket={bsize} manual_gate_y0={manual:.5} gemm_y0={:.5} xe0[0..3]={:?} bg0[0..3]={:?}",
                        yg0[0],
                        &xe0[..3],
                        &bg0[..3]
                    );
                }
            }

            // (d) silu(gate) * up over the whole bucket.
            t_si = std::time::Instant::now();
            let mut n_silu = (bsize * inter) as i32;
            let blocks = (bsize * inter).div_ceil(256) as u32;
            self.launch_compute_kernel(
                "grim_silu_mul",
                HipDim3::new(blocks, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut yg_p),
                    arg(&mut yu_p),
                    arg(&mut yg_p),
                    arg(&mut n_silu),
                ],
            )?;

            // (e) down matmul: D[bsize,hidden] = C[bsize,inter] x Bd[inter,hidden]
            self.matmul_op_into(&bb.yg, bd_ref, &bb.dt, crate::autotune::GemmOp::Ffn)?;
            let mut dt_p = bb.dt.device_ptr_checked()? as *mut c_void;

            // Probe: silu output and the down GEMM (first expert, layer 0).
            if std::env::var_os("GRIM_MOE_PREFILL_GEMM_TRACE").is_some() && seg_start == 0 {
                static ONCE2: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                if ONCE2.set(()).is_ok() {
                    let rd = |ptr: *const c_void, n: usize| -> Vec<f32> {
                        let mut b = vec![0u8; n * 4];
                        let _ = unsafe {
                            // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                            crate::memory::storage::count_blocking_d2h();
                            crate::hipMemcpy(
                                b.as_mut_ptr() as *mut c_void,
                                ptr,
                                n * 4,
                                crate::HipMemcpyKind::DeviceToHost,
                            )
                        };
                        b.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let c0 = rd(yg_p as *const c_void, inter); // post-silu row 0
                    let yu0 = rd(yu_p as *const c_void, 4);
                    eprintln!("[dg-parity2] yu0[0..4]={:?}", yu0);
                    let bd0 = rd(scratch.bd_t.device_ptr_checked()? as *const c_void, inter);
                    let manual_d: f32 = c0.iter().zip(&bd0).map(|(a, b)| a * b).sum();
                    let dt0 = rd(dt_p as *const c_void, 4);
                    eprintln!(
                        "[dg-parity2] c0[0..3]={:?} bd0[0..3]={:?} manual_d0={manual_d:.5} gemm_d0={:.5}",
                        &c0[..3],
                        &bd0[..3],
                        dt0[0]
                    );
                }
            }

            // (f) scaled scatter-add into the layer output.
            t_sc = std::time::Instant::now();
            if std::env::var_os("GRIM_DG_NO_SCATTER").is_some() {
                seg_start = seg_end;
                continue;
            }
            // DETERMINISTIC: write w*D into pair-indexed rows (token-sorted
            // order), then reduce per token in fixed order. No atomics.
            let mut idx_p2 = idx_p;
            let mut dtf_p = scratch.dtf.device_ptr_checked()? as *mut c_void;
            self.launch_compute_kernel(
                "grim_moe_scatter_rows_idx",
                HipDim3::new(count as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut dtf_p),
                    arg(&mut idx_p2),
                    arg(&mut wts_p),
                    arg(&mut dt_p),
                    arg(&mut hidden_i),
                ],
            )?;
            if !reduce_after_loop {
                let offs_r = crate::device::util::as_rocm(offs_st.as_ref())?;
                crate::kernels::iq_gemm::launch_moe_token_reduce(
                    self,
                    &scratch.dtf,
                    offs_r,
                    out,
                    hidden,
                    num_tokens,
                    reduce_skip_empty,
                )?;
            }

            if std::env::var_os("GRIM_MOE_PREFILL_GEMM_TRACE").is_some() && seg_start == 0 {
                static ONCE3: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                if ONCE3.set(()).is_ok() {
                    let tok0 = toks_slice[0] as usize;
                    let mut head = [0f32; 4];
                    let _ = unsafe {
                        // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                        crate::memory::storage::count_blocking_d2h();
                        crate::hipMemcpy(
                            head.as_mut_ptr() as *mut c_void,
                            (out_p as usize + tok0 * hidden * 4) as *mut c_void,
                            16,
                            crate::HipMemcpyKind::DeviceToHost,
                        )
                    };
                    let mut dt_head = [0f32; 4];
                    let _ = unsafe {
                        // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                        crate::memory::storage::count_blocking_d2h();
                        crate::hipMemcpy(
                            dt_head.as_mut_ptr() as *mut c_void,
                            dt_p as *const c_void,
                            16,
                            crate::HipMemcpyKind::DeviceToHost,
                        )
                    };
                    eprintln!(
                        "[dg-scatter] tok0={tok0} w0={:.4} out[tok0][0..4]={head:?} dt[0][0..4]={dt_head:?}",
                        wts_slice[0]
                    );
                }
            }
            seg_start = seg_end;
        }
        // Per-expert reduce after the loop: dtf now holds every pair of the
        // range, so one reduce per token is enough (windowed callers).
        if reduce_after_loop {
            let offs_r = crate::device::util::as_rocm(offs_st.as_ref())?;
            crate::kernels::iq_gemm::launch_moe_token_reduce(
                self,
                &scratch.dtf,
                offs_r,
                out,
                hidden,
                num_tokens,
                reduce_skip_empty,
            )?;
        }
        if std::env::var_os("GRIM_MOE_PREFILL_GEMM_TRACE").is_some() {
            let covered: usize = {
                // recompute coverage cheaply from the segments already walked
                let mut c = 0usize;
                let mut s = 0usize;
                while s < pair_count {
                    let e = u32le(&exp_host, pair_base + order[s]) as u32;
                    let mut t = s;
                    while t < pair_count && u32le(&exp_host, pair_base + order[t]) == e {
                        t += 1;
                    }
                    c += t - s;
                    s = t;
                }
                c
            };
            eprintln!(
                "[dg-trace] layer done: covered={covered}/{pair_count} experts={} upload={}ms dequant={}ms gather={}ms gemm={}ms silu={}ms scatter={}ms",
                n_experts_seen,
                t_up.elapsed().as_millis(),
                t_dq.elapsed().as_millis(),
                t_ga.elapsed().as_millis(),
                t_gm.elapsed().as_millis(),
                t_si.elapsed().as_millis(),
                t_sc.elapsed().as_millis(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod astrum_p3_moe_dispatch_tests {
    use super::*;
    use grim_memory::moe_budget::{ExpertRouteTrace, ResidentProfileFreq};

    #[test]
    fn astrum_route_prior_applies_to_logits_when_enabled() {
        let mut logits = vec![0.0f32, 0.0, 1.0, 0.0]; // token 0: experts 0,1,2,3
        let mut trace = ExpertRouteTrace::new(1, 4);
        for _ in 0..50 {
            trace.record(0, 2);
        }
        let profile = ResidentProfileFreq::from_trace(&trace, 1);
        astrum_apply_route_prior_to_logits(&mut logits, 4, 0, &profile, 1, 2.0);
        assert!(logits[2] > 1.0); // resident expert got bonus
    }

    #[test]
    fn astrum_record_routing_assignment_updates_trace() {
        let mut trace = ExpertRouteTrace::new(1, 8);
        let assignment = crate::kernels::charon::RoutingAssignment {
            tokens: vec![0, 1],
            experts: vec![3, 7],
            weights: vec![0.5, 0.5],
        };
        astrum_record_routing_assignment(&mut trace, 0, &assignment);
        assert_eq!(trace.count(0, 3), 1);
        assert_eq!(trace.count(0, 7), 1);
    }
}
