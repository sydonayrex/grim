//! GRAVE Phase 4 — fused GDN-2 launcher (one launch per GDL layer).
//!
//! Wraps `kernels::gla_kernels::GLA_KERNEL_SOURCE` (`grim_gla_state_update_output`)
//! in the same capture-safe shape as `fused_ops.rs`: the `_into` variant takes
//! caller-provided `out` + in-place `state` and allocates nothing, so a
//! surrounding `begin/end_capture` bracket records a real node.
//!
//! Dims contract (host-validated, perimeter defense): `dk == 64`, `dv == 64`,
//! `heads >= 1`. Other shapes return a clean backend error — never a silent
//! wrong-math launch (the kernel early-returns on `dv > 64` as backstop).

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, Shape};

use crate::device::roc_device::RocmDevice;
use crate::kernels::gla_kernels::{gla_fused_enabled, gla_state_fp8_enabled};
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, RocmHandle, arg, as_rocm, dev_ptr, dtype_f32};

/// All device pointers for one fused GDN-2 launch. Layouts: q/k/alpha/b
/// `[batch, heads, dk]`, v/w/norm_w `[batch, heads, dv]`, gate
/// `[batch, heads]`, state `[batch, heads, dk, dv]` (in-place),
/// out `[batch, heads, dv]`.
pub struct GlaLaunchArgs<'a> {
    pub q: &'a RocmStorage,
    pub k: &'a RocmStorage,
    pub v: &'a RocmStorage,
    pub alpha: &'a RocmStorage,
    pub b_gate: &'a RocmStorage,
    pub w_gate: &'a RocmStorage,
    pub norm_w: &'a RocmStorage,
    pub out_gate: &'a RocmStorage,
    pub state: &'a RocmStorage,
    pub out: &'a RocmStorage,
    pub heads: usize,
    pub batch: usize,
    pub dk: usize,
    pub dv: usize,
    pub eps: f32,
}

impl RocmDevice {
    /// Fused GDN-2 step writing into caller `out`, updating `state` in place.
    /// Returns the stream pointer for capture chaining (mirrors
    /// `launch_fused_qkv_dot4_into`).
    pub fn launch_gla_state_update_output_into(&self, a: &GlaLaunchArgs) -> Result<*mut c_void> {
        if !gla_fused_enabled() {
            return Err(Error::Backend(
                "launch_gla: fused path disabled via GRIM_GLA_FUSED=0 (split path not yet implemented)".into(),
            ));
        }
        if gla_state_fp8_enabled() {
            return Err(Error::Backend(
                "launch_gla: GRIM_GLA_STATE_FP8=1 needs the FP8 parity re-run (plan §Phase 4.5)"
                    .into(),
            ));
        }
        // Perimeter defense: exact dims, valid pointers, LDS-resident shape.
        if a.dk != 64 || a.dv != 64 {
            return Err(Error::Backend(format!(
                "launch_gla: need dk==64 && dv==64 (LDS fast path), got dk={} dv={}",
                a.dk, a.dv
            )));
        }
        if a.heads == 0 || a.batch == 0 {
            return Err(Error::Backend(
                "launch_gla: heads and batch must be >= 1".into(),
            ));
        }
        let n = a.batch;
        for (name, s, want) in [
            ("q", a.q, n * a.heads * a.dk),
            ("k", a.k, n * a.heads * a.dk),
            ("alpha", a.alpha, n * a.heads * a.dk),
            ("b_gate", a.b_gate, n * a.heads * a.dk),
            ("v", a.v, n * a.heads * a.dv),
            ("w_gate", a.w_gate, n * a.heads * a.dv),
            ("norm_w", a.norm_w, n * a.heads * a.dv),
            ("out_gate", a.out_gate, n * a.heads),
            ("state", a.state, n * a.heads * a.dk * a.dv),
            ("out", a.out, n * a.heads * a.dv),
        ] {
            if !s.device_ptr_is_valid() {
                return Err(Error::Backend(format!(
                    "launch_gla: {name} lacks a valid device pointer"
                )));
            }
            if s.shape().elem_count() != want {
                return Err(Error::Backend(format!(
                    "launch_gla: {name} holds {} elems, need {want}",
                    s.shape().elem_count()
                )));
            }
        }
        let mut q_ptr = dev_ptr(a.q)?;
        let mut k_ptr = dev_ptr(a.k)?;
        let mut v_ptr = dev_ptr(a.v)?;
        let mut alpha_ptr = dev_ptr(a.alpha)?;
        let mut b_ptr = dev_ptr(a.b_gate)?;
        let mut w_ptr = dev_ptr(a.w_gate)?;
        let mut norm_ptr = dev_ptr(a.norm_w)?;
        let mut gate_ptr = dev_ptr(a.out_gate)?;
        let mut state_ptr = dev_ptr(a.state)?;
        let mut out_ptr = dev_ptr(a.out)?;
        let mut dk_i = a.dk as i32;
        let mut dv_i = a.dv as i32;
        let mut eps_f = a.eps;
        // Grid (heads, batch): one 64-thread block (2× wave32) per
        // (batch, head) slot — matches __launch_bounds__(64).
        let grid = HipDim3 {
            x: a.heads as u32,
            y: a.batch as u32,
            z: 1,
        };
        let block = HipDim3 { x: 64, y: 1, z: 1 };
        self.launch_compute_kernel(
            "grim_gla_state_update_output",
            grid,
            block,
            &mut [
                arg(&mut q_ptr),
                arg(&mut k_ptr),
                arg(&mut v_ptr),
                arg(&mut alpha_ptr),
                arg(&mut b_ptr),
                arg(&mut w_ptr),
                arg(&mut norm_ptr),
                arg(&mut gate_ptr),
                arg(&mut state_ptr),
                arg(&mut out_ptr),
                arg(&mut dk_i),
                arg(&mut dv_i),
                arg(&mut eps_f),
            ],
        )?;
        Ok(self.active_stream())
    }

    /// Allocating wrapper (eager path): allocates `out [batch, heads, dv]` f32.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gla_state_update_output(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        b_gate: &dyn BackendStorage,
        w_gate: &dyn BackendStorage,
        norm_w: &dyn BackendStorage,
        out_gate: &dyn BackendStorage,
        state: &RocmStorage,
        heads: usize,
        batch: usize,
        dk: usize,
        dv: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.launch_gla_state_update_output_into(&GlaLaunchArgs {
            q: as_rocm(q)?,
            k: as_rocm(k)?,
            v: as_rocm(v)?,
            alpha: as_rocm(alpha)?,
            b_gate: as_rocm(b_gate)?,
            w_gate: as_rocm(w_gate)?,
            norm_w: as_rocm(norm_w)?,
            out_gate: as_rocm(out_gate)?,
            state,
            out: &out_storage,
            heads,
            batch,
            dk,
            dv,
            eps,
        })?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// Q3: Launches `grim_kda_gated_delta_rule_batched` writing raw pre-norm
    /// `[num_v * head_dim]` into `acc_out` and updating `state [num_v, head_dim, head_dim]`
    /// in place. Applies internal SiLU to `conv_out`, L2 norm with `eps`,
    /// `softplus(alpha + dt_bias) * ssm_a`, `sigmoid(beta)`, and `rsqrt(head_dim)` scaling.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_kda_delta_rule_raw_into(
        &self,
        conv_out: &RocmStorage,
        alpha: &RocmStorage,
        beta: &RocmStorage,
        dt_bias: &RocmStorage,
        ssm_a: &RocmStorage,
        state: &RocmStorage,
        acc_out: &RocmStorage,
        num_v: usize,
        num_k: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch_kda_delta_rule_raw_into_offsets(
            conv_out, alpha, 0, beta, 0, dt_bias, ssm_a, state, acc_out, 0, num_v, num_k, head_dim,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kda_delta_rule_raw_into_offsets(
        &self,
        conv_out: &RocmStorage,
        alpha: &RocmStorage,
        alpha_byte_offset: usize,
        beta: &RocmStorage,
        beta_byte_offset: usize,
        dt_bias: &RocmStorage,
        ssm_a: &RocmStorage,
        state: &RocmStorage,
        acc_out: &RocmStorage,
        acc_out_byte_offset: usize,
        num_v: usize,
        num_k: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let total = num_v * head_dim;
        if total == 0 {
            return Ok(());
        }
        let ab_bytes = num_v.saturating_mul(std::mem::size_of::<f32>());
        let acc_bytes = total.saturating_mul(std::mem::size_of::<f32>());
        if alpha_byte_offset.saturating_add(ab_bytes) > alpha.bytes {
            return Err(Error::Backend(format!(
                "kda_delta_rule_offsets: alpha {alpha_byte_offset}+{ab_bytes} > {}",
                alpha.bytes
            )));
        }
        if beta_byte_offset.saturating_add(ab_bytes) > beta.bytes {
            return Err(Error::Backend(format!(
                "kda_delta_rule_offsets: beta {beta_byte_offset}+{ab_bytes} > {}",
                beta.bytes
            )));
        }
        if acc_out_byte_offset.saturating_add(acc_bytes) > acc_out.bytes {
            return Err(Error::Backend(format!(
                "kda_delta_rule_offsets: acc_out {acc_out_byte_offset}+{acc_bytes} > {}",
                acc_out.bytes
            )));
        }
        let mut conv_ptr = dev_ptr(conv_out)?;
        let mut alpha_ptr = dev_ptr(alpha)?.wrapping_add(alpha_byte_offset as u64);
        let mut beta_ptr = dev_ptr(beta)?.wrapping_add(beta_byte_offset as u64);
        let mut dt_ptr = dev_ptr(dt_bias)?;
        let mut a_ptr = dev_ptr(ssm_a)?;
        let mut state_ptr = dev_ptr(state)?;
        let mut acc_ptr = dev_ptr(acc_out)?.wrapping_add(acc_out_byte_offset as u64);
        let mut nv = num_v as i32;
        let mut nk = num_k as i32;
        let mut hd = head_dim as i32;
        let mut eps_v = eps;
        let (mut null_p1, mut null_p2, mut null_p3, mut null_p4) = (0u64, 0u64, 0u64, 0u64);

        let use_lds = !matches!(
            std::env::var("GRIM_KDA_LDS").as_deref(),
            Ok("0" | "false" | "off")
        ) && head_dim > 0
            && head_dim <= 256;
        let (kname, grid_x, block_x) = if use_lds {
            ("grim_kda_gated_delta_rule_batched_lds", num_v as u32, head_dim as u32)
        } else {
            let bx = 256u32;
            ("grim_kda_gated_delta_rule_batched", ((total as u32) + bx - 1) / bx, bx)
        };
        self.launch_compute_kernel(
            kname,
            HipDim3 {
                x: grid_x,
                y: 1,
                z: 1,
            },
            HipDim3 {
                x: block_x,
                y: 1,
                z: 1,
            },
            &mut [
                arg(&mut conv_ptr),
                arg(&mut alpha_ptr),
                arg(&mut beta_ptr),
                arg(&mut dt_ptr),
                arg(&mut a_ptr),
                arg(&mut state_ptr),
                arg(&mut acc_ptr),
                arg(&mut nv),
                arg(&mut nk),
                arg(&mut hd),
                arg(&mut eps_v),
                arg(&mut null_p1),
                arg(&mut null_p2),
                arg(&mut null_p3),
                arg(&mut null_p4),
            ],
        )?;
        Ok(())
    }

    /// One-launch 2-row (or N-row) raw KDA window: runs the decode core
    /// token-serial in one CTA per value head (bit-identical to N sequential
    /// [`Self::launch_kda_delta_rule_raw_into`] calls), writes raw acc for every
    /// row, and snapshots S after row 0 into `s_out` (base row of a verify
    /// window). S is updated in place.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_kda_step_window_raw_into(
        &self,
        conv_out_seq: &RocmStorage,
        alpha_seq: &RocmStorage,
        beta_seq: &RocmStorage,
        dt_bias: &RocmStorage,
        ssm_a: &RocmStorage,
        state: &RocmStorage,
        acc_seq: &RocmStorage,
        s_out: &RocmStorage,
        seq_len: usize,
        num_v: usize,
        num_k: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        if num_v == 0 || head_dim == 0 {
            return Ok(());
        }
        let mut conv_ptr = dev_ptr(conv_out_seq)?;
        let mut alpha_ptr = dev_ptr(alpha_seq)?;
        let mut beta_ptr = dev_ptr(beta_seq)?;
        let mut dt_ptr = dev_ptr(dt_bias)?;
        let mut a_ptr = dev_ptr(ssm_a)?;
        let mut state_ptr = dev_ptr(state)?;
        let mut acc_ptr = dev_ptr(acc_seq)?;
        let mut sout_ptr = dev_ptr(s_out)?;
        let mut t = seq_len as i32;
        let mut nv = num_v as i32;
        let mut nk = num_k as i32;
        let mut hd = head_dim as i32;
        let mut eps_v = eps;
        self.launch_compute_kernel(
            "grim_kda_step_window_raw",
            HipDim3 {
                x: num_v as u32,
                y: 1,
                z: 1,
            },
            HipDim3 {
                x: head_dim as u32,
                y: 1,
                z: 1,
            },
            &mut [
                arg(&mut conv_ptr),
                arg(&mut alpha_ptr),
                arg(&mut beta_ptr),
                arg(&mut dt_ptr),
                arg(&mut a_ptr),
                arg(&mut state_ptr),
                arg(&mut acc_ptr),
                arg(&mut sout_ptr),
                arg(&mut t),
                arg(&mut nv),
                arg(&mut nk),
                arg(&mut hd),
                arg(&mut eps_v),
            ],
        )?;
        Ok(())
    }
}
