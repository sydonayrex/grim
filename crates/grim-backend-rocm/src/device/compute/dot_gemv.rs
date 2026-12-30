//! Core tensor computation, GEMM, elementwise, autograd, and optimizer operations for `RocmDevice`.
//! Dot-product GEMV launchers (dot4/dot2/dot8), fp32 GEMV, and activation quantization.

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::{ArithType, DType};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, CoreTensorOps, Shape};

use crate::device::roc_device::RocmDevice;
use crate::device::routing::moe_arm;
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, arg};

/// `GRIM_MOE_EXPERT_RUN=1` selects GhostRaven row-shared expert-run MoE kernels
/// for MTP verify windows (`rows` 2..=4). Default off; unsupported formats are
/// hard errors.
pub(crate) fn moe_expert_run_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MOE_EXPERT_RUN").as_deref(),
        Ok("1" | "true" | "on")
    )
}

// ── M-row arm geometry ──────────────────────────────────────────────────────
//
// The M-row GEMV arms (`rows_rN`, `rows_hvN`) serve a window of `m` rows with
// one CTA per row group: `grid.y = ceil(m / R)` where R is the arm's rows per
// CTA. Group `g` covers rows `[g*R, min((g+1)*R, m))`; the kernels clip the
// last group (`active_rows = min(R, m - row_base)`) and guard rows past the
// window. The functions below are that index math, shared by the launchers so
// the CPU oracle in `row_geometry_tests` checks the same expression the
// launch uses.

/// Number of row groups a window of `m` rows needs at `rows_per_group` rows
/// per CTA (the launch's `grid.y`).
pub(crate) fn row_group_grid_y(m: usize, rows_per_group: usize) -> u32 {
    assert!(rows_per_group > 0, "row group width must be positive");
    let groups = m.div_ceil(rows_per_group);
    u32::try_from(groups).unwrap_or(u32::MAX)
}

/// `(row_base, active_rows)` for group `group`: the first row it serves and
/// how many rows it serves (0 for a group past the window, which the kernels
/// return on). Test-only mirror of the kernels' clipping.
#[cfg(test)]
pub(crate) fn row_group_bounds(m: usize, rows_per_group: usize, group: usize) -> (usize, usize) {
    assert!(rows_per_group > 0, "row group width must be positive");
    let row_base = group * rows_per_group;
    (row_base, m.saturating_sub(row_base).min(rows_per_group))
}

/// `grid.x` for the 16-column, 4-wave CTA (`rows_hvN` and `rows_r5`).
pub(crate) fn col_wave_grid_x(n: usize) -> u32 {
    u32::try_from(n.div_ceil(16)).unwrap_or(u32::MAX)
}

/// First column of wave `wave` in block `block_x` (16 columns per block,
/// 4 per wave). Test-only mirror of the kernel's column map.
#[cfg(test)]
pub(crate) fn col_wave_base(block_x: usize, wave: usize) -> usize {
    block_x * 16 + wave * 4
}

/// Columns wave `wave` actually writes: `min(4, n - col_base)`, 0 past `n`.
#[cfg(test)]
pub(crate) fn col_wave_active(n: usize, col_base: usize) -> usize {
    n.saturating_sub(col_base).min(4)
}

/// The IQ2-family row ladder: which weight-reuse arm a window width picks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Iq2RowsArm {
    /// M=1, or wider than the 8-row arm: the per-row base kernel.
    Base,
    R2,
    R4,
    R5,
    R8,
}

impl Iq2RowsArm {
    /// Rows per CTA the arm serves (1 for the base kernel).
    #[cfg(test)]
    pub(crate) fn rows_per_group(self) -> usize {
        match self {
            Iq2RowsArm::Base => 1,
            Iq2RowsArm::R2 => 2,
            Iq2RowsArm::R4 => 4,
            Iq2RowsArm::R5 => 5,
            Iq2RowsArm::R8 => 8,
        }
    }
}

/// The measured IQ2 ladder (RX 9070 XT, K=5120, ~64 MB weights): `rows_r2` at
/// M=2, `rows_r4` at M=3..=4, `rows_r5` at M=5, `rows_r8` at M=6..=16, base
/// above. Pure so a CPU test pins every width.
pub(crate) fn iq2_rows_arm(m: usize) -> Iq2RowsArm {
    match m {
        2 => Iq2RowsArm::R2,
        3 | 4 => Iq2RowsArm::R4,
        5 => Iq2RowsArm::R5,
        6..=16 => Iq2RowsArm::R8,
        _ => Iq2RowsArm::Base,
    }
}

/// The IQ4_XS high-occupancy ladder: `hv2` keeps M=2, `hv4` M=3..=4, `hv8`
/// wins from M=5 (A/B at N=K=4096, gfx1201, 2026-12-19). `None` = no hv arm.
pub(crate) fn iq4xs_hv_arm(m: usize) -> Option<usize> {
    match m {
        2 => Some(2),
        3 | 4 => Some(4),
        _ if m >= 5 => Some(8),
        _ => None,
    }
}

impl RocmDevice {
    /// Launch grim_quantize_q8_1 activation quantizer.
    pub fn launch_quantize_q8_1(
        &self,
        src: &RocmStorage,
        dst: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // res0-T2 SPARSITY PROBE (decode-route): the linear_decode_into*
        // probes miss every path that arrives prequantized or through the
        // graph capture — but EVERY decode projection quantizes through
        // HERE, so this sees the real m=1 decode activation rows. Same JSONL
        // shape as the gemm_launchers probe (tag [sparse-probe-q]); filter
        // on "m":1 post-hoc. Slow by design (D2H sync); cap with
        // GRIM_SPARSE_PROBE_MAX_CALLS.
        if std::env::var("GRIM_SPARSE_PROBE").as_deref() == Ok("1") {
            static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let max_calls: usize = std::env::var("GRIM_SPARSE_PROBE_MAX_CALLS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2000);
            let c = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if c < max_calls {
                if let Ok(host) = src.copy_to_host() {
                    let vals: Vec<f32> = host
                        .chunks_exact(4)
                        .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                        .collect();
                    let mut gmax = 0f32;
                    for v in &vals {
                        gmax = gmax.max(v.abs());
                    }
                    let groups_per_row = k / 32;
                    let mut dead = [0usize; 3];
                    let taus = [0.02f32, 0.05, 0.1];
                    let mut total_groups = 0usize;
                    for row in 0..m {
                        for g0 in 0..groups_per_row {
                            let start = (row * k) + g0 * 32;
                            let g = vals[start..start + 32]
                                .iter()
                                .fold(0f32, |mx, v| mx.max(v.abs()));
                            total_groups += 1;
                            for (ti, tau) in taus.iter().enumerate() {
                                if g < tau * gmax {
                                    dead[ti] += 1;
                                }
                            }
                        }
                    }
                    eprintln!(
                        "[sparse-probe-q] {{\"call\":{c},\"m\":{m},\"k\":{k},\"groups\":{total_groups},\"dead02\":{},\"dead05\":{},\"dead10\":{},\"gmax\":{gmax:.4}}}",
                        dead[0], dead[1], dead[2]
                    );
                }
            }
        }
        let src_ptr = src
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_q8_1: src has no device ptr".into()))?;
        let dst_ptr = dst
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_q8_1: dst has no device ptr".into()))?;
        let n_q_blocks = k / 32;
        let total_blocks = (n_q_blocks * m) as u32;
        let grid_dim = HipDim3::new(total_blocks, 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut sptr = src_ptr;
        let mut dptr = dst_ptr;
        let mut kk = k as i32;
        let mut mm = m as i32;
        if std::env::var("GRIM_TRACE_FUSED_QKV").is_ok() {
            eprintln!(
                "[trace] quantize_q8_1 src={:#x} dst={:#x} k={k} m={m}",
                { src_ptr },
                { dst_ptr }
            );
        }
        let q81_sym = if crate::kernels::ghost_raven::ghost_raven_enabled() {
            "grim_ghost_raven_quantize_q8_1"
        } else {
            "grim_quantize_q8_1"
        };
        let handle = self.launch_compute_kernel(
            q81_sym,
            grid_dim,
            block_dim,
            &mut [arg(&mut sptr), arg(&mut dptr), arg(&mut kk), arg(&mut mm)],
        )?;

        // P1-1 (PLAN-improve-grim-perf): real dependency edge for the
        // quantize -> dot4 GEMV producer/consumer pair, replacing the old
        // `if !is_rdna34 { synchronize() }` arch-gated guess. The event is
        // recorded on the quantize launch's stream; the consuming GEMV's
        // stream waits on it before its own launch. Correct under eager AND
        // capture (the wait becomes a DAG edge), on every arch, and removes
        // the host-side stall entirely.
        let ev = if self.active_capture_stream().is_some() {
            std::ptr::null_mut()
        } else {
            self.q81_quant_event()
        };
        if !ev.is_null() {
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            unsafe { crate::hipEventRecord(ev, handle) };
        }
        Ok(handle)
    }

    /// P1-1: lazily-created, per-device event used to order the
    /// quantize_q8_1 producer against its dot4 GEMV consumer. Reused across
    /// launches (hipEventRecord re-arms a recorded event).
    pub(crate) fn q81_quant_event(&self) -> *mut c_void {
        let mut guard = self.q81_event.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            // `hipEventCreate` allocates on the CALLING THREAD's current device,
            // and the result is cached for this device's whole lifetime. A thread
            // that arrives drifted would therefore create the event on the wrong
            // ordinal and every later record/wait would order work on the wrong
            // device — the context-drift page fault, cached and permanent.
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            let mut new_ev: *mut c_void = std::ptr::null_mut();
            let res = unsafe { crate::hipEventCreate(&mut new_ev) };
            if res != 0 {
                return std::ptr::null_mut();
            }
            *guard = Some(new_ev);
        }
        guard.unwrap_or(std::ptr::null_mut())
    }

    /// SPEED-DOT: Q8_0 x Q8_1 GEMV via V_DOT4_I32_IU8 (RDNA3/4).
    pub fn launch_dot4_q80_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let ev = if self.active_capture_stream().is_some() {
            std::ptr::null_mut()
        } else {
            self.q81_quant_event()
        };
        if !ev.is_null() {
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            unsafe { crate::hipStreamWaitEvent(self.active_stream(), ev, 0) };
        }
        if std::env::var("GRIM_TRACE_FUSED_QKV").is_ok() {
            eprintln!(
                "[trace] dot4_q80_q81 act={:p} w={:p} out={:p} n={n} k={k}",
                act_q81.device_ptr.unwrap_or(0) as *const std::ffi::c_void,
                b_storage.device_ptr.unwrap_or(0) as *const std::ffi::c_void,
                out_storage.device_ptr.unwrap_or(0) as *const std::ffi::c_void
            );
        }
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv: out has no device ptr".into()))?;
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q80_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            if v2 {
                "grim_dot4_q80_q81_gemv_v2"
            } else {
                "grim_dot4_q80_q81_gemv"
            },
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_q80_q81_gemv_v1_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_q81_gemv_v1: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv_v1: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv_v1: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut bptr, mut optr) = (a_ptr, b_ptr, out_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_dot4_q80_q81_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_q80_q81_gemv_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_q81_gemv_v2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv_v2: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_gemv_v2: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut bptr, mut optr) = (a_ptr, b_ptr, out_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_dot4_q80_q81_gemv_v2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Down-projection activation-reuse experiment: consume a Q8.1 activation
    /// row and fuse the residual epilogue into the Q8.0 dot4 launch.
    /// Q2_0 x Q8_0 GEMV (upstream GGUF tag 42), ported from llama.cpp
    /// `ggml_vec_dot_q2_0_q8_0_generic`.
    ///
    /// `act_q80` is Q8_0-quantized activations ([M, K], 34 B per 32 weights);
    /// `b_storage` is the packed Q2_0 weight ([N, K], 18 B per 64 weights).
    /// The kernel never materializes the weight in f32, which is the point:
    /// the Qwen3.8-Flash-Next expert banks are ~14.6 GB packed.
    ///
    /// `K` must be a multiple of 64 so every weight block pairs with exactly
    /// two activation blocks.
    pub fn launch_dot4_q2_0_q80_gemv(
        &self,
        act_q80: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 64 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q2_0_q80_gemv: K must be 64-aligned (k={k})"
            )));
        }
        let a_ptr = act_q80.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q2_0_q80_gemv: act_q80 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2_0_q80_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2_0_q80_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        // Strata S2 fast GEMV (`GRIM_STRATA_S2_GEMV=1`): zero-point factorized
        // sudot4 path, bit-identical to the scalar kernel (same ABI).
        let entry = if crate::device::util::knobs::GRIM_STRATA_S2_GEMV.get().ok() == Some("1") {
            "grim_dot4_q2_0_s2_fast_gemv"
        } else {
            "grim_dot4_q2_0_q80_gemv"
        };
        self.launch_compute_kernel(
            entry,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch the Prism PQ2_0 x Q8_0 dot4 GEMV (Task 10.5). Geometry clone of
    /// the Q2_0 launcher: 128-weight weight blocks (34 B), 4 q8_0 blocks per
    /// weight block. K must be 128-aligned; wave32 only (kernel lives in the
    /// RDNA dot_gemv guard).
    /// Parity twin of [`launch_dot4_pq2_0_q80_gemv`] reading the activation as
    /// raw f32 (no q8_0 act quantize). Env-gated by `GRIM_PQ2_F32ACT=1` at the
    /// decode dispatch; slower (4x activation bytes) but numerically exact to
    /// the dequant matmul the reference runs.
    pub fn launch_dot4_pq2_0_f32act_gemv(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 128 != 0 {
            return Err(Error::Backend(format!(
                "dot4_pq2_0_f32act_gemv: K must be 128-aligned (k={k})"
            )));
        }
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_pq2_0_f32act_gemv: act has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_pq2_0_f32act_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_pq2_0_f32act_gemv: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_pq2_0_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_pq2_0_q80_gemv(
        &self,
        act_q80: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 128 != 0 {
            return Err(Error::Backend(format!(
                "dot4_pq2_0_q80_gemv: K must be 128-aligned (k={k})"
            )));
        }
        let a_ptr = act_q80.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_pq2_0_q80_gemv: act_q80 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_pq2_0_q80_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_pq2_0_q80_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_pq2_0_q80_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Down-projection activation-reuse experiment: consume a prequantized Q8.1 activation
    /// row and fuse the residual epilogue into the Q8.0 dot4 launch.
    pub fn launch_dot4_q80_q81_add_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        residual: Option<&RocmStorage>,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q80_q81_add_gemv: K must be 32-aligned (k={k})"
            )));
        }
        let ev = if self.active_capture_stream().is_some() {
            std::ptr::null_mut()
        } else {
            self.q81_quant_event()
        };
        if !ev.is_null() {
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            unsafe { crate::hipStreamWaitEvent(self.active_stream(), ev, 0) };
        }
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_q81_add_gemv: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_add_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_q81_add_gemv: out has no device ptr".into()))?;
        let res_ptr = match residual {
            Some(r) => r.device_ptr.ok_or_else(|| {
                Error::Backend("dot4_q80_q81_add_gemv: residual has no device ptr".into())
            })?,
            None => 0,
        };
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut resptr = res_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q80_q81_add_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut resptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// PLAN 2: Fused activation quantize + dot4 Q8_0 GEMV directly from f32 activations.
    pub fn launch_dot4_q80_f32act_gemv(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // res0-T2 SPARSITY LEVER: opt-in k-group skip (GRIM_KGROUP_SKIP_TAU,
        // e.g. 0.10) routes every production caller through the skip variant.
        // Off by default — the skip kernel trades exact dense output for
        // weight-byte skipping; accuracy is gated by oracle closeness + PPL,
        // not byte-identity (tests/q80_dot4_kgroup_skip.rs,
        // docs/benchmarks.md sec 15).
        static SKIP_TAU: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let skip_tau = *SKIP_TAU.get_or_init(|| {
            std::env::var("GRIM_KGROUP_SKIP_TAU")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|t: &f32| *t > 0.0)
        });
        if let Some(t) = skip_tau {
            return self.launch_dot4_q80_f32act_gemv_skip(
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
                t,
            );
        }
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q80_F32ACT_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_f32act_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_f32act_gemv: out has no device ptr".into()))?;
        let waves4 = v2 && matches!(std::env::var("GRIM_DOT4_WAVES").as_deref(), Ok("4"));
        let (grid_dim, block_dim, kname) = if waves4 {
            (
                HipDim3::new((n as u32).div_ceil(16), m as u32, 1),
                HipDim3::new(128, 1, 1),
                "grim_dot4_q80_f32act_gemv_v2_4w",
            )
        } else {
            (
                HipDim3::new((n as u32).div_ceil(4), m as u32, 1),
                HipDim3::new(32, 1, 1),
                if v2 {
                    "grim_dot4_q80_f32act_gemv_v2"
                } else {
                    "grim_dot4_q80_f32act_gemv"
                },
            )
        };
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kname,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// res0-T2 SPARSITY LEVER: skip variant of [`Self::launch_dot4_q80_f32act_gemv`].
    /// `tau > 0` drops 32-wide activation blocks whose max|a| < tau * row-max
    /// from the weight stream (bit-identical to dense at tau = 0). Opt-in:
    /// production callers gate on `GRIM_KGROUP_SKIP_TAU` before choosing this.
    pub fn launch_dot4_q80_f32act_gemv_skip(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        tau: f32,
    ) -> Result<*mut c_void> {
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_skip: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_skip: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_skip: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut tt = tau;
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_gemv_skip",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut tt),
            ],
        )
    }

    pub fn launch_dot4_q80_f32act_gemv_v1_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_v1: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_f32act_gemv_v1: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_v1: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut bptr, mut optr) = (a_ptr, b_ptr, out_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_q80_f32act_gemv_v2_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_v2: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_f32act_gemv_v2: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_v2: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut bptr, mut optr) = (a_ptr, b_ptr, out_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_gemv_v2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// ForestRaven GEMV: F32 activations (quantized in-register) against a
    /// per-row absmax INT8 blob (`Block(Int8PerChannel)`).
    ///
    /// Contract (refused, not clamped): `k % 32 == 0` (the kernel strides
    /// 32-element blocks) and `b.bytes == 16 + n*k + 4*n` (framed blob:
    /// `[u64 len][codes][u64 len][scales]`). A tail K would read codes past
    /// the segment into the scales stream -- numerically silent -- and a
    /// short blob would read past the allocation -- a fault. Both are host
    /// errors with exact sizes attached, so the fix is always on the caller.
    pub fn launch_dot4_forest_gemv(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // astrum P2: measured dispatch table (default OFF -> Plain = existing heuristics).
        {
            use crate::device::compute::gemv_dispatch_table::{
                GemvKey, GemvVariant, current_variant,
            };
            let key = GemvKey::new("forest", self.gcn_arch(), m as u32, n);
            match current_variant(&key) {
                GemvVariant::Plain => {} // fall through to existing heuristics
                GemvVariant::RowsR2 if m >= 2 => {
                    return self.launch_dot4_forest_gemv_rows_named(
                        "grim_dot4_forest_gemv_rows_r2",
                        2,
                        act_f32,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                    );
                }
                _ => {} // unmapped variant: fall through to existing heuristics
            }
        }
        static V10: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v10 = *V10.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FOREST_V10").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FOREST_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if v10 && v2 {
            return self.launch_dot4_forest_gemv_v10_for_ab(
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if v2 && m >= 4 {
            return self.launch_dot4_forest_gemv_rows_named(
                "grim_dot4_forest_gemv_rows_r8",
                8,
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if v2 && m >= 2 {
            return self.launch_dot4_forest_gemv_rows_named(
                "grim_dot4_forest_gemv_rows_r2",
                2,
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        self.launch_dot4_forest_gemv_named(
            if v2 {
                "grim_dot4_forest_gemv_v2"
            } else {
                "grim_dot4_forest_gemv"
            },
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_forest_gemv_v1_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_named(
            "grim_dot4_forest_gemv",
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_forest_gemv_v2_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_named(
            "grim_dot4_forest_gemv_v2",
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_forest_gemv_rows2_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_rows_named(
            "grim_dot4_forest_gemv_rows_r2",
            2,
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_forest_gemv_rows8_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_rows_named(
            "grim_dot4_forest_gemv_rows_r8",
            8,
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_forest_gemv_v10_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V11_COOP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v11 = *V11_COOP.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FOREST_V11_COOP").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m == 1 {
            let kernel_name = if v11 {
                "grim_dot4_forest_gemv_v11_coop"
            } else {
                "grim_dot4_forest_gemv_v10"
            };
            self.launch_dot4_forest_gemv_v10_named(
                kernel_name,
                1,
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )
        } else if m <= 2 {
            let kernel_name = if v11 {
                "grim_dot4_forest_gemv_rows_r2_v11_coop"
            } else {
                "grim_dot4_forest_gemv_rows_r2_v10"
            };
            self.launch_dot4_forest_gemv_v10_named(
                kernel_name,
                2,
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )
        } else {
            self.launch_dot4_forest_gemv_v10_named(
                "grim_dot4_forest_gemv_rows_r8_v10",
                8,
                act_f32,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )
        }
    }

    /// ForestRaven Variant A: 4-wave cooperative quantization + 128-bit uint4 B vector loads.
    pub fn launch_dot4_forest_gemv_v11_coop_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_v10_named(
            "grim_dot4_forest_gemv_v11_coop",
            1,
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// ForestRaven Variant B: 2-row weight reuse for dual decode (M=2).
    pub fn launch_dot4_forest_gemv_rows_r2_v10_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_v10_named(
            "grim_dot4_forest_gemv_rows_r2_v10",
            2,
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// ForestRaven Variant A+B (Combined): 2-row weight reuse (M=2) + 128-bit uint4 vector loads + cooperative LDS.
    pub fn launch_dot4_forest_gemv_rows_r2_v11_coop_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_v10_named(
            "grim_dot4_forest_gemv_rows_r2_v11_coop",
            2,
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    fn launch_dot4_forest_gemv_v10_named(
        &self,
        kernel_name: &str,
        rows_per_block: usize,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 || k == 0 {
            return Err(Error::Backend(format!(
                "dot4_forest_gemv: K must be a nonzero multiple of 32 (block loop), got k={k}"
            )));
        }
        if m == 0 || n == 0 {
            return Err(Error::Backend(format!(
                "dot4_forest_gemv: m and n must be nonzero, got m={m} n={n}"
            )));
        }
        let a_ptr = act_f32
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: act_f32 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: out has no device ptr".into()))?;
        let grid_x = n.div_ceil(16) as u32;
        let grid_y = m.div_ceil(rows_per_block) as u32;
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_dot4_forest_gemv");
        self.launch_compute_kernel(
            kernel_name,
            HipDim3::new(grid_x, grid_y, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_dot4_forest_gemv_named(
        &self,
        kernel_name: &str,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_forest_gemv_rows_named(
            kernel_name,
            1,
            act_f32,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    fn launch_dot4_forest_gemv_rows_named(
        &self,
        kernel_name: &str,
        rows_per_block: usize,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 || k == 0 {
            return Err(Error::Backend(format!(
                "dot4_forest_gemv: K must be a nonzero multiple of 32 (block loop), got k={k}"
            )));
        }
        let want_bytes = 16usize
            .checked_add(n.checked_mul(k).ok_or_else(|| {
                Error::Backend(format!("dot4_forest_gemv: n*k overflows (n={n}, k={k})"))
            })?)
            .and_then(|b| b.checked_add(4 * n))
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: blob size overflows".into()))?;
        if b_storage.bytes != want_bytes {
            return Err(Error::Backend(format!(
                "dot4_forest_gemv: framed blob is {} bytes, need {} (16 + {n}*{k} codes + 4*{n} scales) -- truncated upload or wrong tensor",
                b_storage.bytes, want_bytes
            )));
        }
        let a_ptr = act_f32
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: act_f32 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_forest_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = m.div_ceil(rows_per_block) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        // Route GROUP name: both the v1 and v2 forest kernels record under the
        // family name, so dispatch gates that count "grim_dot4_forest_gemv"
        // see either variant (same pattern as the w4a4 family's group route).
        crate::device::compute::kernel_infra::record_kernel_route("grim_dot4_forest_gemv");
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// ForestRaven slow path: host-dequantize the framed blob to F32, upload,
    /// and run the regular F32 matmul. Correct everywhere the kernel cannot
    /// go (non-RDNA3/4, K tails, large prefill, `GRIM_DOT_GEMV=0`).
    ///
    /// This is per-call D2H + H2D plus an F32 GEMM: fine for one-shot prefill,
    /// unacceptable per-token -- which is why the dispatch prefers the kernel
    /// whenever its contract holds. The route is visible in benchmarks
    /// because it runs different kernels, not because it logs.
    pub fn forest_fallback_matmul(
        &self,
        a: &dyn BackendStorage,
        b_storage: &RocmStorage,
        out_shape: &Shape,
        _m: usize,
        n: usize,
        k: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let blob = b_storage
            .copy_to_host()
            .map_err(|e| Error::Backend(format!("forest fallback: blob download failed: {e}")))?;
        let w = grim_quant::dequant_forest(&blob, n, k)
            .map_err(|e| Error::Backend(format!("forest fallback: blob decode failed: {e}")))?;
        let b_f32 = CoreTensorOps::from_cpu(
            self,
            &w,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: grim_tensor::dtype::Storage::Native,
            },
        )?;
        self.matmul(a, b_f32.as_ref(), out_shape)
    }

    /// PLAN 4 Task 3: norm-fused single-projection dot4 GEMV directly from
    /// the residual stream. Bit-identical to separate rms_norm_into +
    /// f32act launches. Graph-capture safe (caller-owned buffers only).
    pub fn launch_dot4_q80_norm_f32act_gemv_into(
        &self,
        res: &RocmStorage,
        gamma: &RocmStorage,
        eps: f32,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q80_norm_f32act: K must be 32-aligned (k={k})"
            )));
        }
        let res_ptr = res
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_norm_f32act: res has no device ptr".into()))?;
        let gamma_ptr = gamma.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_norm_f32act: gamma has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_norm_f32act: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q80_norm_f32act: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut resptr, mut gammaptr, mut epsv) = (res_ptr, gamma_ptr, eps);
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q80_norm_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut resptr),
                arg(&mut gammaptr),
                arg(&mut epsv),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot4_q80_norm_f32act_argmax_u64_into(
        &self,
        res: &RocmStorage,
        gamma: &RocmStorage,
        eps: f32,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q80_norm_f32act_argmax: K must be 32-aligned (k={k})"
            )));
        }
        let res_ptr = res.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_norm_f32act_argmax: res has no device ptr".into())
        })?;
        let gamma_ptr = gamma.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_norm_f32act_argmax: gamma has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_norm_f32act_argmax: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_norm_f32act_argmax: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut resptr, mut gammaptr, mut epsv) = (res_ptr, gamma_ptr, eps);
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q80_norm_f32act_argmax_u64",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut resptr),
                arg(&mut gammaptr),
                arg(&mut epsv),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// Graph fusion: residual add + RMSNorm + Q8_0 Gate/Up GEMV + SiLU.
    pub fn fused_add_rms_norm_gate_up_silu_dot4_into(
        &self,
        base: &RocmStorage,
        attn: &RocmStorage,
        gamma: &RocmStorage,
        eps: f32,
        wg: &RocmStorage,
        wu: &RocmStorage,
        residual_out: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "fused add+rms+gateup: K must be 32-aligned (k={k})"
            )));
        }
        let base_ptr = base
            .device_ptr
            .ok_or_else(|| Error::Backend("fused add+rms+gateup: base has no device ptr".into()))?;
        let attn_ptr = attn
            .device_ptr
            .ok_or_else(|| Error::Backend("fused add+rms+gateup: attn has no device ptr".into()))?;
        let gamma_ptr = gamma.device_ptr.ok_or_else(|| {
            Error::Backend("fused add+rms+gateup: gamma has no device ptr".into())
        })?;
        let wg_ptr = wg
            .device_ptr
            .ok_or_else(|| Error::Backend("fused add+rms+gateup: gate has no device ptr".into()))?;
        let wu_ptr = wu
            .device_ptr
            .ok_or_else(|| Error::Backend("fused add+rms+gateup: up has no device ptr".into()))?;
        let residual_ptr = residual_out.device_ptr.ok_or_else(|| {
            Error::Backend("fused add+rms+gateup: residual output has no device ptr".into())
        })?;
        let out_ptr = out.device_ptr.ok_or_else(|| {
            Error::Backend("fused add+rms+gateup: output has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut baseptr, mut attnptr, mut gammaptr) = (base_ptr, attn_ptr, gamma_ptr);
        let (mut wgptr, mut wuptr) = (wg_ptr, wu_ptr);
        let (mut residualptr, mut outptr) = (residual_ptr, out_ptr);
        let mut epsv = eps;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_add_rms_norm_gate_up_silu_q80_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut baseptr),
                arg(&mut attnptr),
                arg(&mut gammaptr),
                arg(&mut epsv),
                arg(&mut wgptr),
                arg(&mut wuptr),
                arg(&mut residualptr),
                arg(&mut outptr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// One-wave 8-output activation-reuse experiment for residual-add Q8_0 GEMV.
    pub fn launch_dot4_q80_f32act_add_gemv_tile8(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        residual: Option<&RocmStorage>,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q80_f32act_add_tile8: K must be 32-aligned (k={k})"
            )));
        }
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_tile8: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_tile8: weight has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_tile8: out has no device ptr".into())
        })?;
        let residual_ptr = residual.and_then(|r| r.device_ptr).unwrap_or(0);
        let grid_dim = HipDim3::new((n as u32).div_ceil(8), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut bptr, mut resptr, mut optr) = (a_ptr, b_ptr, residual_ptr, out_ptr);
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_add_gemv_tile8",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut resptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// One-wave 16-output tile experiment for residual-add Q8_0 GEMV.
    pub fn launch_dot4_q80_f32act_add_gemv_tile16(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        residual: Option<&RocmStorage>,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q80_f32act_add_tile16: K must be 32-aligned (k={k})"
            )));
        }
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_tile16: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_tile16: weight has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_tile16: out has no device ptr".into())
        })?;
        let residual_ptr = residual.and_then(|r| r.device_ptr).unwrap_or(0);
        let grid_dim = HipDim3::new((n as u32).div_ceil(16), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut bptr, mut resptr, mut optr) = (a_ptr, b_ptr, residual_ptr, out_ptr);
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_add_gemv_tile16",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut resptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Phase D.2: Fused activation quantize + dot4 Q8_0 GEMV with optional residual add epilogue directly from f32 activations.
    /// When residual is Some, computes C = residual + A * B. Supports in-place addition when residual is out_storage.
    pub fn launch_dot4_q80_f32act_add_gemv(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        residual: Option<&RocmStorage>,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if matches!(
            std::env::var("GRIM_DOT4_TILE16").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        ) {
            return self.launch_dot4_q80_f32act_add_gemv_tile16(
                act_f32,
                b_storage,
                residual,
                out_storage,
                m,
                n,
                k,
            );
        }
        if matches!(
            std::env::var("GRIM_DOT4_TILE8").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        ) {
            return self.launch_dot4_q80_f32act_add_gemv_tile8(
                act_f32,
                b_storage,
                residual,
                out_storage,
                m,
                n,
                k,
            );
        }
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_gemv: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_gemv: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_add_gemv: out has no device ptr".into())
        })?;
        let res_ptr = match residual {
            Some(r) => r.device_ptr.ok_or_else(|| {
                Error::Backend("dot4_q80_f32act_add_gemv: residual has no device ptr".into())
            })?,
            None => 0,
        };
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut resptr = res_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_add_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut resptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Phase D.2 wrapper: fused activation quantize + QKV dot4 GEMV in a single kernel.
    /// Takes f32 activation input directly, bypassing standalone launch_quantize_q8_1.
    pub fn fused_qkv_dot4_into(
        &self,
        a: &dyn BackendStorage,
        wq: &RocmStorage,
        wk: &RocmStorage,
        wv: &RocmStorage,
        q_out: &RocmStorage,
        k_out: &RocmStorage,
        v_out: &RocmStorage,
        n_q: usize,
        n_kv: usize,
        k: usize,
        act_q81: &RocmStorage,
    ) -> Result<()> {
        let a_rocm = a
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("fused_qkv_dot4_into: a not RocmStorage".into()))?;
        let m = a.shape().elem_count() / k.max(1);
        let dot_fused_ok = k != 0
            && k % 32 == 0
            && self.supports_dot4()
            && !matches!(
                std::env::var("GRIM_DOT_GEMV").as_deref(),
                Ok("0" | "false" | "off")
            );
        if dot_fused_ok {
            self.launch_dot4_qkv_q80_f32act_gemv_into(
                a_rocm, wq, wk, wv, q_out, k_out, v_out, m, n_q, n_kv, k,
            )
        } else {
            self.launch_quantize_q8_1(a_rocm, act_q81, m, k)?;
            self.launch_dot4_qkv_q80_gemv_into(
                act_q81, wq, wk, wv, q_out, k_out, v_out, m, n_q, n_kv, k,
            )
        }
    }

    /// Phase D.2: one dot4 GEMV launch covering the three QKV projections directly from f32 activation.
    pub fn launch_dot4_qkv_q80_f32act_gemv_into(
        &self,
        act_f32: &RocmStorage,
        wq: &RocmStorage,
        wk: &RocmStorage,
        wv: &RocmStorage,
        q_out: &RocmStorage,
        k_out: &RocmStorage,
        v_out: &RocmStorage,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) -> Result<()> {
        if n_q % 4 != 0 || n_kv % 4 != 0 {
            return Err(Error::Backend(format!(
                "dot4_qkv_f32act: sections must be 4-aligned (n_q={n_q}, n_kv={n_kv})"
            )));
        }
        let a_ptr = act_f32
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: act_f32 has no device ptr".into()))?;
        let wq_ptr = wq
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: wq has no device ptr".into()))?;
        let wk_ptr = wk
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: wk has no device ptr".into()))?;
        let wv_ptr = wv
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: wv has no device ptr".into()))?;
        let q_ptr = q_out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: q out has no device ptr".into()))?;
        let k_ptr = k_out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: k out has no device ptr".into()))?;
        let v_ptr = v_out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_f32act: v out has no device ptr".into()))?;
        let grid_x = ((n_q + 2 * n_kv) as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut wqptr, mut wkptr, mut wvptr) = (a_ptr, wq_ptr, wk_ptr, wv_ptr);
        let (mut qptr, mut kptr, mut vptr) = (q_ptr, k_ptr, v_ptr);
        let mut mm = m as i32;
        let mut nq = n_q as i32;
        let mut nkv = n_kv as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_qkv_q80_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wqptr),
                arg(&mut wkptr),
                arg(&mut wvptr),
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut mm),
                arg(&mut nq),
                arg(&mut nkv),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// PLAN 4 (DukeNukem): norm-fused QKV — rms_norm prologue + quantize +
    /// QKV dot4 GEMV in one launch. Bit-identical to separate rms_norm_into
    /// + f32act launches (same traversal, formula, quantizer). Graph-capture
    /// safe (caller-owned buffers, no H2D/sync/alloc).
    pub fn launch_dot4_qkv_q80_norm_f32act_gemv_into(
        &self,
        res: &RocmStorage,
        gamma: &RocmStorage,
        eps: f32,
        wq: &RocmStorage,
        wk: &RocmStorage,
        wv: &RocmStorage,
        q_out: &RocmStorage,
        k_out: &RocmStorage,
        v_out: &RocmStorage,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) -> Result<()> {
        if n_q % 4 != 0 || n_kv % 4 != 0 {
            return Err(Error::Backend(format!(
                "dot4_qkv_norm_f32act: sections must be 4-aligned (n_q={n_q}, n_kv={n_kv})"
            )));
        }
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_qkv_norm_f32act: KD must be 32-aligned (k={k})"
            )));
        }
        let res_ptr = res
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_norm_f32act: res has no device ptr".into()))?;
        let gamma_ptr = gamma.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_qkv_norm_f32act: gamma has no device ptr".into())
        })?;
        let wq_ptr = wq
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_norm_f32act: wq has no device ptr".into()))?;
        let wk_ptr = wk
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_norm_f32act: wk has no device ptr".into()))?;
        let wv_ptr = wv
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv_norm_f32act: wv has no device ptr".into()))?;
        let q_ptr = q_out.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_qkv_norm_f32act: q out has no device ptr".into())
        })?;
        let k_ptr = k_out.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_qkv_norm_f32act: k out has no device ptr".into())
        })?;
        let v_ptr = v_out.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_qkv_norm_f32act: v out has no device ptr".into())
        })?;
        let grid_x = ((n_q + 2 * n_kv) as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut resptr, mut gammaptr, mut epsv) = (res_ptr, gamma_ptr, eps);
        let (mut wqptr, mut wkptr, mut wvptr) = (wq_ptr, wk_ptr, wv_ptr);
        let (mut qptr, mut kptr, mut vptr) = (q_ptr, k_ptr, v_ptr);
        let mut mm = m as i32;
        let mut nq = n_q as i32;
        let mut nkv = n_kv as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_qkv_q80_norm_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut resptr),
                arg(&mut gammaptr),
                arg(&mut epsv),
                arg(&mut wqptr),
                arg(&mut wkptr),
                arg(&mut wvptr),
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut mm),
                arg(&mut nq),
                arg(&mut nkv),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// PLAN 4 wrapper: norm-fused QKV dot4 directly from the residual stream.
    /// Caller skips the standalone `rms_norm_into`; predicates mirror
    /// `fused_qkv_dot4_into` so kill-switches (`GRIM_DOT_GEMV`, arch,
    /// alignment, Q80 weights) keep working — verified at the call site.
    pub fn fused_qkv_dot4_norm_into(
        &self,
        res: &RocmStorage,
        gamma: &RocmStorage,
        eps: f32,
        wq: &RocmStorage,
        wk: &RocmStorage,
        wv: &RocmStorage,
        q_out: &RocmStorage,
        k_out: &RocmStorage,
        v_out: &RocmStorage,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) -> Result<()> {
        self.launch_dot4_qkv_q80_norm_f32act_gemv_into(
            res,
            gamma,
            eps,
            wq,
            wk,
            wv,
            q_out,
            k_out,
            v_out,
            res.shape().elem_count() / k.max(1),
            n_q,
            n_kv,
            k,
        )
    }

    /// Phase D.2 wrapper: fused activation quantize + gate/up GEMV with SiLU epilogue directly from f32 activations.
    /// Takes f32 activation input directly, bypassing standalone launch_quantize_q8_1.
    pub fn fused_gate_up_silu_dot4_into(
        &self,
        a: &dyn BackendStorage,
        wg: &RocmStorage,
        wu: &RocmStorage,
        out: &RocmStorage,
        n: usize,
        k: usize,
        act_q81: &RocmStorage,
    ) -> Result<()> {
        let a_rocm = a
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("fused_gate_up_silu: a not RocmStorage".into()))?;
        let m = a.shape().elem_count() / k.max(1);
        let dot_fused_ok = k != 0
            && k % 32 == 0
            && self.supports_dot4()
            && !matches!(
                std::env::var("GRIM_DOT_GEMV").as_deref(),
                Ok("0" | "false" | "off")
            );
        if dot_fused_ok {
            let use_prequant = matches!(
                std::env::var("GRIM_DOT4_PREQUANT").as_deref(),
                Ok("1") | Ok("true") | Ok("on")
            );
            if use_prequant {
                self.launch_quantize_q8_1(a_rocm, act_q81, m, k)?;
                self.launch_dot4_gate_up_silu_q80_gemv_into(act_q81, wg, wu, out, m, n, k)
            } else {
                self.launch_dot4_gate_up_silu_q80_f32act_gemv_into(a_rocm, wg, wu, out, m, n, k)
            }
        } else {
            self.launch_quantize_q8_1(a_rocm, act_q81, m, k)?;
            self.launch_dot4_gate_up_silu_q80_gemv_into(act_q81, wg, wu, out, m, n, k)
        }
    }

    /// Phase D.2: fused activation quantize + gate/up GEMV + SiLU directly from f32 activation.
    pub fn launch_dot4_gate_up_silu_q80_f32act_gemv_into(
        &self,
        act_f32: &RocmStorage,
        wg: &RocmStorage,
        wu: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_gate_up_silu_f32act: act_f32 has no device ptr".into())
        })?;
        let wg_ptr = wg.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_gate_up_silu_f32act: wg has no device ptr".into())
        })?;
        let wu_ptr = wu.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_gate_up_silu_f32act: wu has no device ptr".into())
        })?;
        let out_ptr = out.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_gate_up_silu_f32act: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut wgptr, mut wuptr, mut optr) = (a_ptr, wg_ptr, wu_ptr, out_ptr);
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_gate_up_silu_q80_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wgptr),
                arg(&mut wuptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// PLAN-kernel-launch-reduction Phase B: one dot4 GEMV launch covering the
    /// three QKV projections. Sections must be 4-aligned so no 4-col group
    /// spans two weight blobs. Graph-capture safe (caller-owned outputs).
    pub fn launch_dot4_qkv_q80_gemv_into(
        &self,
        act_q81: &RocmStorage,
        wq: &RocmStorage,
        wk: &RocmStorage,
        wv: &RocmStorage,
        q_out: &RocmStorage,
        k_out: &RocmStorage,
        v_out: &RocmStorage,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) -> Result<()> {
        if n_q % 4 != 0 || n_kv % 4 != 0 {
            return Err(Error::Backend(format!(
                "dot4_qkv: sections must be 4-aligned (n_q={n_q}, n_kv={n_kv})"
            )));
        }
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: act_q81 has no device ptr".into()))?;
        let wq_ptr = wq
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: wq has no device ptr".into()))?;
        let wk_ptr = wk
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: wk has no device ptr".into()))?;
        let wv_ptr = wv
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: wv has no device ptr".into()))?;
        let q_ptr = q_out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: q out has no device ptr".into()))?;
        let k_ptr = k_out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: k out has no device ptr".into()))?;
        let v_ptr = v_out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_qkv: v out has no device ptr".into()))?;
        let grid_x = ((n_q + 2 * n_kv) as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut wqptr, mut wkptr, mut wvptr) = (a_ptr, wq_ptr, wk_ptr, wv_ptr);
        let (mut qptr, mut kptr, mut vptr) = (q_ptr, k_ptr, v_ptr);
        let mut mm = m as i32;
        let mut nq = n_q as i32;
        let mut nkv = n_kv as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_qkv_q80_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wqptr),
                arg(&mut wkptr),
                arg(&mut wvptr),
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut mm),
                arg(&mut nq),
                arg(&mut nkv),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// PLAN-kernel-launch-reduction Phase A: fused gate+up GEMV + SiLU —
    /// one launch replaces (gate GEMV, up GEMV, silu_mul). Graph-capture safe.
    pub fn launch_dot4_gate_up_silu_q80_gemv_into(
        &self,
        act_q81: &RocmStorage,
        wg: &RocmStorage,
        wu: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_gate_up_silu: act_q81 has no device ptr".into()))?;
        let wg_ptr = wg
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_gate_up_silu: wg has no device ptr".into()))?;
        let wu_ptr = wu
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_gate_up_silu: wu has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_gate_up_silu: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut aptr, mut wgptr, mut wuptr, mut optr) = (a_ptr, wg_ptr, wu_ptr, out_ptr);
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_gate_up_silu_q80_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wgptr),
                arg(&mut wuptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// Public door for the §6 A/B (`tests/precision_kernel_ab.rs`), which times
    /// one codegen path at a time instead of letting `quantized_matmul` choose.
    /// A thin wrapper, not a copy: both entry points must stay in lockstep or
    /// the A/B would measure a kernel the runtime never runs.
    pub fn launch_dot4_fp8_gemv_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_fp8_gemv(a_storage, b_storage, out_storage, m, n, k)
    }

    pub fn launch_dot4_fp8_gemv_v1_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_fp8_gemv_named(
            "grim_dot4_fp8_gemv",
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_fp8_gemv_v2_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_fp8_gemv_named(
            "grim_dot4_fp8_gemv_v2",
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_fp8_gemv_rows2_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_fp8_gemv_rows_named(
            "grim_dot4_fp8_gemv_rows_r2",
            2,
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_fp8_gemv_rows8_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_fp8_gemv_rows_named(
            "grim_dot4_fp8_gemv_rows_r8",
            8,
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_fp8_gemv_v10_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 || k == 0 {
            return Err(Error::Backend(format!(
                "dot4_fp8_gemv: K must be a nonzero multiple of 32 (block loop), got k={k}"
            )));
        }
        if m == 0 || n == 0 {
            return Err(Error::Backend(format!(
                "dot4_fp8_gemv: m and n must be nonzero, got m={m} n={n}"
            )));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gemv: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gemv: out has no device ptr".into()))?;
        let (kernel_name, rows_per_block) = if m == 1 {
            ("grim_dot4_fp8_gemv_v10", 1usize)
        } else if m <= 2 {
            ("grim_dot4_fp8_gemv_rows_r2_v10", 2usize)
        } else {
            ("grim_dot4_fp8_gemv_rows_r8_v10", 8usize)
        };
        let grid_x = n.div_ceil(16) as u32;
        let grid_y = m.div_ceil(rows_per_block) as u32;
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_dot4_fp8_gemv");
        self.launch_compute_kernel(
            kernel_name,
            HipDim3::new(grid_x, grid_y, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Fused Gate-Up + SwiGLU FP8 kernel launch.
    pub fn launch_dot4_fp8_gate_up_silu_v10_for_ab(
        &self,
        a_storage: &RocmStorage,
        gate_w_storage: &RocmStorage,
        up_w_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 || k == 0 {
            return Err(Error::Backend(format!(
                "dot4_fp8_gate_up: K must be a nonzero multiple of 32, got k={k}"
            )));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gate_up: a has no device ptr".into()))?;
        let gw_ptr = gate_w_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gate_up: gate_w has no device ptr".into()))?;
        let uw_ptr = up_w_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gate_up: up_w has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gate_up: out has no device ptr".into()))?;

        let grid_x = n.div_ceil(16) as u32;
        let grid_y = m as u32;
        let mut aptr = a_ptr;
        let mut gwptr = gw_ptr;
        let mut uwptr = uw_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_fp8_gate_up_silu_v10",
            HipDim3::new(grid_x, grid_y, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut gwptr),
                arg(&mut uwptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub(crate) fn launch_dot4_fp8_gemv(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V10: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v10 = *V10.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FP8_V10").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FP8_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if v10 && v2 {
            return self.launch_dot4_fp8_gemv_v10_for_ab(
                a_storage,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if v2 && m >= 2 {
            return self.launch_dot4_fp8_gemv_rows_named(
                "grim_dot4_fp8_gemv_rows_r2",
                2,
                a_storage,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        self.launch_dot4_fp8_gemv_named(
            if v2 {
                "grim_dot4_fp8_gemv_v2"
            } else {
                "grim_dot4_fp8_gemv"
            },
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    fn launch_dot4_fp8_gemv_named(
        &self,
        kernel_name: &str,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_fp8_gemv_rows_named(
            kernel_name,
            1,
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    fn launch_dot4_fp8_gemv_rows_named(
        &self,
        kernel_name: &str,
        rows_per_block: usize,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gemv: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_fp8_gemv: out has no device ptr".into()))?;
        let (cols_per_block, threads_per_block) = if rows_per_block > 1 {
            (16usize, 128u32)
        } else {
            (4usize, 32u32)
        };
        let grid_x = n.div_ceil(cols_per_block) as u32;
        let grid_y = m.div_ceil(rows_per_block) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(threads_per_block, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Phase 4.5f: Q2_K x Q8_1 GEMV via sudot4 + two-dot decomposition (RDNA3/4).
    /// Public A/B wrapper around [`Self::launch_dot4_q2k_q81_gemv`] -- Q2_K (84 B / 256 weights).
    ///
    /// The dispatch gates this kernel to RDNA2 on a claim that was never
    /// tested, and the parity tests that could refute it are themselves
    /// gfx103x-gated. `dot4_q4k_arch_probe` needs the launcher reachable to
    /// settle the same question for this scheme. Adds no behaviour.
    pub fn launch_dot4_q2k_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q2k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q2k_q81_gemv_fast",
        )
    }

    /// Step 2.1 A/B: sub-block-per-lane Q2_K GEMV (`grim_dot4_q2k_q81_gemv_sub`).
    pub fn launch_dot4_q2k_q81_gemv_sub_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q2k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q2k_q81_gemv_sub",
        )
    }

    /// Step 2.2 (#1 + #2) A/B: sub-block-per-lane Q2_K GEMV v2 (`grim_dot4_q2k_q81_gemv_sub_v2`).
    pub fn launch_dot4_q2k_q81_gemv_sub_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q2k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q2k_q81_gemv_sub_v2",
        )
    }

    /// Q2_K Variation 3: 8-Column Wave Tile (`grim_dot4_q2k_q81_gemv_sub_v6_vec_col8`).
    pub fn launch_dot4_q2k_q81_gemv_sub_v6_vec_col8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(8);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q2k_q81_gemv_sub_v6_vec_col8",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Q2_K Variation 4: Multi-Row Dual Weight Reuse (`grim_dot4_q2k_q81_gemv_rows_r2`).
    pub fn launch_dot4_q2k_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q2k_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// The STOCK Q2_K dot4 kernel, for A/B and as the parity oracle's
    /// counterpart. It is NOT what the default dispatch runs.
    pub fn launch_dot4_q2k_q81_gemv_stock_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q2k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q2k_q81_gemv",
        )
    }

    pub(crate) fn launch_dot4_q2k_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Small-M policy (T2): resettable; the policy min-m wins over the env.
        if m >= crate::device::compute::small_m_policy::rows_r2_min_m("GRIM_Q2K_ROWS_R2") {
            return self.launch_dot4_q2k_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V6_COL8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v6_col8 = *SUB_V6_COL8.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q2K_SUB_V6_COL8").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m == 1 && sub_v6_col8 {
            return self.launch_dot4_q2k_q81_gemv_sub_v6_vec_col8_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v2 = *SUB_V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q2K_SUB_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static SUB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub = *SUB.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q2K_SUB").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fast = *FAST.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q2K_DOT4_FAST").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        let kernel_name = if sub && sub_v2 {
            "grim_dot4_q2k_q81_gemv_sub_v2"
        } else if sub {
            "grim_dot4_q2k_q81_gemv_sub"
        } else if fast {
            "grim_dot4_q2k_q81_gemv_fast"
        } else {
            "grim_dot4_q2k_q81_gemv"
        };
        self.launch_dot4_q2k_q81_gemv_with(act_q81, b_storage, out_storage, m, n, k, kernel_name)
    }

    fn launch_dot4_q2k_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q2k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Whether `IQ4_NL` `m >= 3` dispatches to `rows_hv4` (`GRIM_IQ4NL_ROWS_HV4`,
    /// default 1; set `0|false|off|no` to disable). Read per call, never latched.
    pub fn iq4nl_rows_hv4_enabled() -> bool {
        match std::env::var("GRIM_IQ4NL_ROWS_HV4") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            ),
            Err(_) => true,
        }
    }

    /// Launch the IQ4_NL x Q8_1 dot4 GEMV kernel (`grim_dot4_iq4nl_q81_gemv`).
    pub(crate) fn launch_dot4_iq4nl_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if Self::iq4nl_rows_hv4_enabled() && m >= 3 && k % 256 == 0 {
            return self.launch_dot4_iq4nl_q81_gemv_rows_hv_proto_for_ab(
                4,
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // Small-M policy (T2): resettable; the policy min-m wins over the env.
        if m >= crate::device::compute::small_m_policy::rows_r2_min_m("GRIM_IQ4NL_ROWS_R2") {
            return self.launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fast = *FAST.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ4NL_FAST").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if fast {
            return self.launch_dot4_iq4nl_q81_gemv_fast_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq4nl_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq4nl_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Public A/B wrapper for IQ4_NL x Q8_1 dot4 GEMV.
    pub fn launch_dot4_iq4nl_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4nl_q81_gemv(act_q81, b_storage, out_storage, m, n, k)
    }

    /// IQ4_NL Variation 1: Fast Word-Wide Dequant (`grim_dot4_iq4nl_q81_gemv_fast`).
    pub fn launch_dot4_iq4nl_q81_gemv_fast_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_fast: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_fast: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_fast: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_gemv_fast",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// IQ4_NL Variation 2: Software Prefetching + Fast Dequant (`grim_dot4_iq4nl_q81_gemv_prefetch`).
    pub fn launch_dot4_iq4nl_q81_gemv_prefetch_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_prefetch: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_prefetch: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_prefetch: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_gemv_prefetch",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// IQ4_NL Variation 3: 8-Column Wave Tile (`grim_dot4_iq4nl_q81_gemv_col8`).
    pub fn launch_dot4_iq4nl_q81_gemv_col8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_col8: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_col8: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_col8: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(8);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_gemv_col8",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// IQ4_NL Variation 4: Dual-Row Weight Reuse (`grim_dot4_iq4nl_q81_gemv_rows_r2`).
    pub fn launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4nl_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// res8-T2: IQ4_XS x Q8_1 GEMV via sudot4 over the kvalues_iq4nl table.
    /// A/B wrapper for the word-nibble FAST kernel. NOT the production
    /// dispatch: the decode leg still routes IQ4_XS through the f32-act
    /// `_grouped` fused kernel (103.9 GB/s at n=4096/k=5120 per the census)
    /// until the A/B earns a default switch.
    pub fn launch_dot4_iq4xs_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_fast",
        )
    }

    /// res8-T2: the byte-wise STOCK IQ4_XS dot4 kernel — the fast kernel's
    /// byte-identity oracle and A/B counterpart.
    pub fn launch_dot4_iq4xs_q81_gemv_stock_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv",
        )
    }

    /// Step 2.1 A/B: sub-block-per-lane IQ4_XS GEMV (`grim_dot4_iq4xs_q81_gemv_sub`).
    pub fn launch_dot4_iq4xs_q81_gemv_sub_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_sub",
        )
    }

    /// Step 2.2 (#1 + #2) A/B: sub-block-per-lane IQ4_XS GEMV v2 (`grim_dot4_iq4xs_q81_gemv_sub_v2`).
    pub fn launch_dot4_iq4xs_q81_gemv_sub_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_sub_v2",
        )
    }

    /// Task 2.3 A/B: v5 — v2 with manual software pipelining (next superblock's
    /// loads issued before the current superblock's decode). Same geometry as
    /// v2 (32-thread CTA, 4 columns), bit-exact vs v2.
    pub fn launch_dot4_iq4xs_q81_gemv_v5_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_sub_v5",
        )
    }

    /// Task 2.3 diagnostic: v2's exact A+B access pattern with zero decode
    /// compute. Isolates the memory path from the VALU decode path.
    pub fn launch_iq4xs_q81_gemv_load_probe_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_iq4xs_q81_gemv_load_probe",
        )
    }

    /// Task 2.3 diagnostic: v2's exact B access pattern, no A row, no decode.
    pub fn launch_iq4xs_q81_gemv_loadb_probe_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_iq4xs_q81_gemv_loadb_probe",
        )
    }

    /// Task 2.2+ A/B: v8 — v7 with the B (DRAM) loads issued before the
    /// A row is touched, so the 8 DRAM-bound B requests are in flight
    /// while the branchy fp16->f32 A-scale conversion runs (in v2/v7 the
    /// compiler emits the conversion before the B loads and the final
    /// wait retires ~60 instructions late). Bit-exact vs v2/v7 — same
    /// decode, same arithmetic order, same per-lane superblock walk.
    pub fn launch_dot4_iq4xs_q81_gemv_v8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_sub_v8",
        )
    }

    /// Task 2.2 A/B: v7 — v2 with the IQ4_XS nibble decode done word-wide
    /// (one v_perm_b32 pair per 32-bit word instead of per byte). Bit-exact
    /// vs v2; cuts the decode block that keeps DRAM idle.
    pub fn launch_dot4_iq4xs_q81_gemv_v7_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_sub_v7",
        )
    }

    /// Task 2.3 A/B: v5b — pipelined v2 that refills each column's registers
    /// with the next superblock's data as soon as the column is consumed
    /// (no second buffer, so occupancy is preserved).
    pub fn launch_dot4_iq4xs_q81_gemv_v5b_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq4xs_q81_gemv_sub_v5b",
        )
    }

    /// PLAN-iq4xs-multirow: v9 A/B (M>1) entry points. Separate from the
    /// M=1 production dispatch; grid_y = ceil(M / R), blockDim (32,1,1).
    /// Gated on k % 256 == 0 (the iq4xs superblock alignment r2/r8 assume).
    /// Not routed into `launch_dot4_iq4xs_q81_gemv` — deliberate: the M=1
    /// arm is v8 and stays the default until v9 clears its ship bars.
    /// PLAN-iq4xs-multirow follow-up: hoisted-kv (hv) A/B entries. The hv
    /// kernel decodes each (j,w) word-pair ONCE per superblock into
    /// kv_lo/kv_hi registers and reuses them across R rows; only the A-side
    /// is per-row. Separate arm; r2/r8 and the M=1 production dispatch
    /// (v8) are untouched. Grid: blockIdx.x = ceil(N/4),
    /// blockIdx.y = ceil(M/R); blockDim (32,1,1). R is runtime.
    pub fn launch_dot4_iq4xs_q81_gemv_rows_hv2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            2,
            "grim_dot4_iq4xs_q81_gemv_rows_hv2",
        )
    }

    pub fn launch_dot4_iq4xs_q81_gemv_rows_hv8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            8,
            "grim_dot4_iq4xs_q81_gemv_rows_hv8",
        )
    }

    /// A/B entry for the 4-row hv arm (the pre-2026-12-19 m=3..7 route).
    pub fn launch_dot4_iq4xs_q81_gemv_rows_hv4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            4,
            "grim_dot4_iq4xs_q81_gemv_rows_hv4",
        )
    }

    /// Whether 3-output fused `IQ4_NL` `rows_hv4` launch is enabled
    /// (`GRIM_IQ4NL_MULTI_OUT`, default ON).
    pub fn iq4nl_multi_out_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ4NL_MULTI_OUT")
                    .ok()
                    .as_deref()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("0" | "false" | "off" | "no")
            )
        })
    }

    /// Launch `grim_dot4_iq4nl_q81_gemv_rows_hv4_multi3`: computes three
    /// `IQ4_NL x Q8_1` GEMVs sharing the same quantized `act_q81` buffer in
    /// one launch (`blockIdx.z in {0, 1, 2}`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot4_iq4nl_q81_gemv_rows_hv4_multi3(
        &self,
        act_q81: &RocmStorage,
        b0: &RocmStorage,
        n0: usize,
        out0: &RocmStorage,
        b1: &RocmStorage,
        n1: usize,
        out1: &RocmStorage,
        b2: &RocmStorage,
        n2: usize,
        out2: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let max_n = n0.max(n1).max(n2);
        if max_n == 0 {
            return Ok(());
        }
        if k % 256 != 0 {
            return Err(Error::Backend(format!(
                "iq4nl_rows_hv4_multi3 requires K % 256 == 0, got K={k}"
            )));
        }
        let mut a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: act_q81 has no device ptr".into()))?;
        let mut b0_ptr = b0
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: b0 has no device ptr".into()))?;
        let mut n0_i = n0 as i32;
        let mut c0_ptr = out0
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: out0 has no device ptr".into()))?;
        let mut b1_ptr = b1
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: b1 has no device ptr".into()))?;
        let mut n1_i = n1 as i32;
        let mut c1_ptr = out1
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: out1 has no device ptr".into()))?;
        let mut b2_ptr = b2
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: b2 has no device ptr".into()))?;
        let mut n2_i = n2 as i32;
        let mut c2_ptr = out2
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4nl multi3: out2 has no device ptr".into()))?;
        let mut m_i = m as i32;
        let mut k_i = k as i32;
        let grid_x = col_wave_grid_x(max_n);
        let grid_y = row_group_grid_y(m, 4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 3);
        let block_dim = HipDim3::new(128, 1, 1);
        self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_gemv_rows_hv4_multi3",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_ptr),
                arg(&mut b0_ptr),
                arg(&mut n0_i),
                arg(&mut c0_ptr),
                arg(&mut b1_ptr),
                arg(&mut n1_i),
                arg(&mut c1_ptr),
                arg(&mut b2_ptr),
                arg(&mut n2_i),
                arg(&mut c2_ptr),
                arg(&mut m_i),
                arg(&mut k_i),
            ],
        )?;
        Ok(())
    }

    /// Prototype hv row-sharing launcher for IQ4_NL (quest Q11): `rows` in
    /// {2,4,8} selects `grim_dot4_iq4nl_q81_gemv_rows_hv{rows}`. Same grid and
    /// block as the IQ4_XS hv wrappers (16 columns x `rows` per CTA, 128 thr).
    pub fn launch_dot4_iq4nl_q81_gemv_rows_hv_proto_for_ab(
        &self,
        rows: usize,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let name = match rows {
            2 => "grim_dot4_iq4nl_q81_gemv_rows_hv2",
            4 => "grim_dot4_iq4nl_q81_gemv_rows_hv4",
            8 => "grim_dot4_iq4nl_q81_gemv_rows_hv8",
            other => {
                return Err(Error::Backend(format!(
                    "iq4nl hv prototype: rows={other} not in {{2,4,8}}"
                )));
            }
        };
        self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            rows,
            name,
        )
    }

    /// Prototype DPP-reduction hv launcher (bakeoff T4): `rows` in {4,8}
    /// selects `grim_dot4_iq4nl_q81_gemv_rows_hv{rows}_dpp`, the same kernel
    /// with the wave sum done by permlanex16 + DPP instead of `__shfl_xor`.
    pub fn launch_dot4_iq4nl_q81_gemv_rows_hv_dpp_proto_for_ab(
        &self,
        rows: usize,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let name = match rows {
            4 => "grim_dot4_iq4nl_q81_gemv_rows_hv4_dpp",
            8 => "grim_dot4_iq4nl_q81_gemv_rows_hv8_dpp",
            other => {
                return Err(Error::Backend(format!(
                    "iq4nl hv dpp prototype: rows={other} not in {{4,8}}"
                )));
            }
        };
        self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            rows,
            name,
        )
    }

    /// Prototype hv row-sharing launcher for Q4_K (quest Q11): `rows` in
    /// {2,4,8} selects `grim_dot4_q4k_q81_gemv_rows_hv{rows}`.
    pub fn launch_dot4_q4k_q81_gemv_rows_hv_proto_for_ab(
        &self,
        rows: usize,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let name = match rows {
            2 => "grim_dot4_q4k_q81_gemv_rows_hv2",
            4 => "grim_dot4_q4k_q81_gemv_rows_hv4",
            8 => "grim_dot4_q4k_q81_gemv_rows_hv8",
            other => {
                return Err(Error::Backend(format!(
                    "q4k hv prototype: rows={other} not in {{2,4,8}}"
                )));
            }
        };
        self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            rows,
            name,
        )
    }

    fn launch_dot4_iq4xs_q81_gemv_rows_hv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        rows_per_cta: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        assert!(
            k % 256 == 0,
            "iq4xs hv: k must be a multiple of 256 (got {k}); kernel assumes superblock alignment"
        );
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4xs hv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4xs hv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4xs hv: out has no device ptr".into()))?;
        let grid_x = col_wave_grid_x(n);
        let grid_y = row_group_grid_y(m, rows_per_cta);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_iq4xs_q81_gemv_rows2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_rows_with(act_q81, b_storage, out_storage, m, n, k, 2)
    }

    pub fn launch_dot4_iq4xs_q81_gemv_rows8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq4xs_q81_gemv_rows_with(act_q81, b_storage, out_storage, m, n, k, 8)
    }

    fn launch_dot4_iq4xs_q81_gemv_rows_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        rows_per_cta: usize,
    ) -> Result<*mut c_void> {
        let kernel_name = match rows_per_cta {
            2 => "grim_dot4_iq4xs_q81_gemv_rows_r2",
            8 => "grim_dot4_iq4xs_q81_gemv_rows_r8",
            other => {
                return Err(crate::Error::Backend(format!(
                    "iq4xs rows: unsupported rows_per_cta {other} (wired: 2, 8)"
                )));
            }
        };
        assert!(
            k % 256 == 0,
            "iq4xs rows: k must be a multiple of 256 (got {k}); kernel assumes superblock alignment"
        );
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4xs rows: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4xs rows: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("iq4xs rows: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(rows_per_cta as u32);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub(crate) fn launch_dot4_iq4xs_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static ROWS_HV2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let rows_hv2 = *ROWS_HV2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ4XS_ROWS_HV2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m >= 16 && self.gpu_target.starts_with("gfx12") && k % 256 == 0 {
            return self.launch_mmq_wmma_iu8_m16n64_named(
                "grim_mmq_iq4xs_q81_wmma_iu8_m16n64",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // Task 8 MTP window: GRIM_MTP_WINDOW_SHARED selects the fully shared
        // 4row_u4_multi (one weight read per 4 columns for all m rows) ahead
        // of the rows_hv ladder. Only bitwise-equal arms are wired here;
        // tests/mtp_window_kernel_parity.rs::window_shared_rows_bitwise_equal_m1
        // is the gate. Default off: without the flag this path is unchanged.
        let window_shared = crate::device::compute::small_m_policy::mtp_window_mode()
            == grim_core::small_m::MtpWindowMode::Shared;
        if m >= 2 && m <= 8 && window_shared && k % 256 == 0 && self.gpu_target.starts_with("gfx12")
        {
            return self.launch_dot4_4row_u4_multi_for_ab(
                "grim_dot4_iq4xs_q81_gemv_4row_u4_multi",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // A/B at N=K=4096, gfx1201 (2026-12-19): hv8 wins from m=5 (one
        // 8-row group: 18.0-18.1 us vs hv4's 20.9-21.3, +16-18%), while at
        // m=3..4 hv4 is still ahead (15.2/14.5 vs hv8 15.9/15.4, +5-6%).
        // hv2 keeps m=2 (rows_r2/hv2 tie there). The ladder is `iq4xs_hv_arm`,
        // pinned by `row_geometry_tests`.
        if rows_hv2 && k % 256 == 0 {
            match iq4xs_hv_arm(m) {
                Some(8) => {
                    return self.launch_dot4_iq4xs_q81_gemv_rows_hv8_for_ab(
                        act_q81,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                    );
                }
                Some(4) => {
                    return self.launch_dot4_iq4xs_q81_gemv_rows_hv_with(
                        act_q81,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                        4,
                        "grim_dot4_iq4xs_q81_gemv_rows_hv4",
                    );
                }
                Some(2) => {
                    return self.launch_dot4_iq4xs_q81_gemv_rows_hv2_for_ab(
                        act_q81,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                    );
                }
                _ => {}
            }
        }
        if m >= 2 && m <= 8 && k % 256 == 0 && self.gpu_target.starts_with("gfx12") {
            return self.launch_dot4_4row_u4_multi_for_ab(
                "grim_dot4_iq4xs_q81_gemv_4row_u4_multi",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // M=1 (A/B 2026-12-19, gfx1201): sub_v8 is the arm at both regimes -
        // 730 GB/s vs 4row_u4's 295 GB/s kernel-only at N=K=4096 (IC-resident)
        // and 581 GB/s vs 544 GB/s at N=K=14336 (DRAM-honest, 92% vs 86% of
        // the HBM ceiling, two process runs each). The old `m == 1` 4row_u4
        // branch (added for "2.5-3.2x cold DRAM") predates the v8 ship
        // override and is a measured loss now, so M=1 falls through to the
        // v8 default below.
        static SUB_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v2 = *SUB_V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ4XS_SUB_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static SUB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub = *SUB.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ4XS_SUB").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        // Task 2.2 v3 (opt-in until the ship bar is measured): 8-wave CTA with
        // the activation row staged in static LDS (8x less A traffic).
        // Refused above K=17408 (LDS capacity); falls back to the v2 arm.
        static V3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v3 = *V3.get_or_init(|| {
            matches!(
                std::env::var("GRIM_IQ4XS_V3").as_deref(),
                Ok("1" | "true" | "on")
            ) && k <= 17408
                && k % 256 == 0
        });
        if v3 {
            return self.launch_dot4_iq4xs_q81_gemv_v3_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // Task 2.2 v4 (opt-in): v2's body on a 128-thread CTA (4 waves, 16
        // columns) with a 4x superblock unroll — no LDS, no barrier. K gate
        // is just the format's alignment requirement.
        static V4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v4 = *V4.get_or_init(|| {
            matches!(
                std::env::var("GRIM_IQ4XS_V4").as_deref(),
                Ok("1" | "true" | "on")
            ) && k % 256 == 0
        });
        if v4 {
            return self.launch_dot4_iq4xs_q81_gemv_v4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // v8 is the production arm (ship override 2026-11-03): v7 (word-wide
        // nibble decode) with B-first load ordering. Measured cold-cache on
        // Dev1/gfx1201 (9060 XT): v8/v2 1.064x at k=5120 n=17408, 1.118x at
        // k=17408 n=5120 (+~18 and ~+30 GB/s). Bit-exact vs v2. Set
        // GRIM_IQ4XS_V8=0 to fall back to the v2 arm (both still bit-exact).
        static V8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v8 = *V8.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ4XS_V8").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        self.launch_dot4_iq4xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            if v8 {
                "grim_dot4_iq4xs_q81_gemv_sub_v8"
            } else if sub && sub_v2 {
                "grim_dot4_iq4xs_q81_gemv_sub_v2"
            } else if sub {
                "grim_dot4_iq4xs_q81_gemv_sub"
            } else {
                "grim_dot4_iq4xs_q81_gemv_fast"
            },
        )
    }

    /// Task 2.2 A/B entry: the v3 LDS-row kernel driven directly, so the
    /// parity gate exercises it regardless of the process-wide env arm.
    pub fn launch_dot4_iq4xs_q81_gemv_v3_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        assert!(
            k <= 17408 && k % 256 == 0,
            "v3 supports K in (256-multiples, <= 17408)"
        );
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4xs_q81_gemv_v3: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq4xs_q81_gemv_v3: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4xs_q81_gemv_v3: out has no device ptr".into())
        })?;
        // v3 geometry: 32 columns per CTA (8 waves x 4), 256 threads.
        let grid_x = (n as u32).div_ceil(32);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4xs_q81_gemv_sub_v3",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Task 2.2 v4: WhiteCrow v5-style 4-wave CTA (128 threads, 16 cols/block)
    /// with 4-superblock unroll and ZERO LDS.
    pub fn launch_dot4_iq4xs_q81_gemv_v4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4xs_q81_gemv_v4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq4xs_q81_gemv_v4: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4xs_q81_gemv_v4: out has no device ptr".into())
        })?;
        // v4 geometry: 16 columns per CTA (4 waves x 4), 128 threads.
        let grid_x = (n as u32).div_ceil(16);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq4xs_q81_gemv_sub_v4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_dot4_iq4xs_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq4xs_q81_gemv: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq4xs_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq4xs_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch IQ3_XXS dot4 GEMV (`grim_dot4_iq3xxs_q81_gemv`).
    pub fn launch_dot4_iq3xxs_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq3xxs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq3xxs_q81_gemv",
        )
    }

    /// Launch IQ3_XXS dot4 GEMV with LDS Codebook Preload (`grim_dot4_iq3xxs_q81_gemv_v2_lds`).
    pub fn launch_dot4_iq3xxs_q81_gemv_v2_lds_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq3xxs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq3xxs_q81_gemv_v2_lds",
        )
    }

    /// Launch IQ3_XXS Dual-Row Weight Reuse dot4 GEMV (`grim_dot4_iq3xxs_q81_gemv_rows_r2`).
    pub fn launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(16);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq3xxs_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch IQ3_XXS Quad-Row Weight Reuse dot4 GEMV (`grim_dot4_iq3xxs_q81_gemv_rows_r4`).
    pub fn launch_dot4_iq3xxs_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r4: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(16);
        let grid_y = (m as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq3xxs_q81_gemv_rows_r4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch IQ3_XXS 5-Row Weight Reuse dot4 GEMV (`grim_dot4_iq3xxs_q81_gemv_rows_r5`).
    pub fn launch_dot4_iq3xxs_q81_gemv_rows_r5_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r5: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r5: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv_rows_r5: out has no device ptr".into())
        })?;
        let grid_x = col_wave_grid_x(n);
        let grid_y = row_group_grid_y(m, 5);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq3xxs_q81_gemv_rows_r5",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub(crate) fn launch_dot4_iq3xxs_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if m == 5 {
            self.launch_dot4_iq3xxs_q81_gemv_rows_r5_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )
        } else if m >= 3 {
            self.launch_dot4_iq3xxs_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )
        } else if m == 2 {
            self.launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )
        } else {
            self.launch_dot4_iq3xxs_q81_gemv_v2_lds_for_ab(act_q81, b_storage, out_storage, m, n, k)
        }
    }

    fn launch_dot4_iq3xxs_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3xxs_q81_gemv: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq3xxs_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq3xxs_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch IQ3_S dot4 GEMV (`grim_dot4_iq3s_q81_gemv`).
    pub fn launch_dot4_iq3s_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq3s_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq3s_q81_gemv",
        )
    }

    /// Launch IQ3_S dot4 GEMV with LDS Codebook Preload (`grim_dot4_iq3s_q81_gemv_v2_lds`).
    pub fn launch_dot4_iq3s_q81_gemv_v2_lds_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq3s_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq3s_q81_gemv_v2_lds",
        )
    }

    /// High-occupancy grouped MoE `dot4` GEMV (`grid = (ceil(N/4), top_k, 1)` wave32 CTAs).
    /// `fmt`: `0 = IQ3_S`, `2 = IQ3_XXS`, `7 = IQ4_XS` (needs `K % 256 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot4_moe_grouped(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_storage: &RocmStorage,
        top_k: usize,
        n: usize,
        k: usize,
        shared_a: bool,
    ) -> Result<*mut c_void> {
        self.launch_dot4_moe_grouped_batched(
            fmt,
            act_q81,
            b_ptrs,
            router_experts,
            out_storage,
            1,
            top_k,
            n,
            k,
            shared_a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot4_moe_grouped_batched(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_storage: &RocmStorage,
        rows: usize,
        top_k: usize,
        n: usize,
        k: usize,
        shared_a: bool,
    ) -> Result<*mut c_void> {
        let entry = match fmt {
            0 => "grim_dot4_iq3s_q81_moe_grouped",
            1 => "grim_dot4_q4k_q81_moe_ptrs",
            2 => "grim_dot4_iq3xxs_q81_moe_grouped",
            3 => "grim_dot4_iq2s_q81_moe_grouped",
            4 => "grim_dot4_iq2xs_q81_moe_grouped",
            5 => "grim_dot4_iq2xxs_q81_moe_grouped",
            6 => "grim_dot4_iq1m_q81_moe_ptrs",
            // IQ4_XS walks 256-weight super-blocks (sub_v8 lane decomposition);
            // a K that is not a multiple of 256 has no correct walk here. The
            // callers refuse the fused path for such K (try_build returns None),
            // so this is a loud backstop, never a silent wrong answer.
            7 if k % 256 == 0 => "grim_dot4_iq4xs_q81_moe_grouped",
            7 => {
                return Err(Error::Backend(format!(
                    "launch_dot4_moe_grouped: IQ4_XS (fmt 7) requires K % 256 == 0, got K={k}"
                )));
            }
            // Qwen4 GhostRaven-supported formats, addressed via `B_ptrs`
            // (one device pointer per expert). IDs 8/9 extend the 0..7
            // K-quant ids without colliding with IQ2_S (3) or IQ4_XS (7).
            // Their dot4 mirrors live in `kernels/ghost_raven.rs` and share
            // the GhostRaven device helper so both arm selections are bitwise.
            8 if k % 32 == 0 => "grim_dot4_qwen4_iq4nl_q81_moe_grouped",
            8 => {
                return Err(Error::Backend(format!(
                    "launch_dot4_moe_grouped: Qwen4 IQ4_NL (fmt 8) requires K % 32 == 0, got K={k}"
                )));
            }
            9 if k % 256 == 0 => "grim_dot4_qwen4_q3k_q81_moe_grouped",
            9 => {
                return Err(Error::Backend(format!(
                    "launch_dot4_moe_grouped: Qwen4 Q3_K (fmt 9) requires K % 256 == 0, got K={k}"
                )));
            }
            _ => {
                return Err(Error::Backend(format!(
                    "launch_dot4_moe_grouped: unsupported fmt {fmt}"
                )));
            }
        };
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let total_slots = rows * top_k;
        let mut a = act_q81.device_ptr_checked()? as *mut c_void;
        let mut b = b_ptrs.device_ptr_checked()? as *mut c_void;
        let mut exp = router_experts.device_ptr_checked()? as *mut c_void;
        let mut c = out_storage.device_ptr_checked()? as *mut c_void;
        let mut tk_i = total_slots as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut sa_i = if shared_a {
            if rows > 1 { top_k as i32 } else { 1i32 }
        } else {
            0i32
        };
        // Expert-run arm (default off, GRIM_MOE_EXPERT_RUN=1): for verify
        // windows (rows 2..=4), one weight panel per chunk of up to 2 member
        // slots instead of one per routed slot. Bitwise parity GPU gate:
        // tests/moe_expert_run_parity.rs. Unsupported formats are hard errors.
        if moe_expert_run_enabled() && (2..=4).contains(&rows) {
            return self.launch_ghost_raven_moe_expert_run(
                fmt,
                act_q81,
                b_ptrs,
                router_experts,
                out_storage,
                total_slots,
                n,
                k,
                sa_i,
            );
        }
        let grid = HipDim3::new(n.div_ceil(4) as u32, total_slots as u32, 1);
        let block = HipDim3::new(32, 1, 1);
        moe_arm::note_arm(
            moe_arm::Launcher::Dot4MoeGroupedBatched,
            moe_arm::Arm::Dot4MoeGrouped,
            moe_arm::fmt::kq(fmt as u8, moe_arm::fmt::KQ_UNKNOWN),
            total_slots,
        );
        self.launch_compute_kernel(
            entry,
            grid,
            block,
            &mut [
                arg(&mut a),
                arg(&mut b),
                arg(&mut exp),
                arg(&mut c),
                arg(&mut tk_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut sa_i),
            ],
        )
    }

    /// Map a Qwen4 GhostRaven/GhostCrow kernel format id to the
    /// `kq_native_fmt_id` recorded by the MoE arm ring (`7 = IQ4_NL -> 8`,
    /// `3 = Q3_K -> 9`). Unknown ids are recorded as `KQ_UNKNOWN` rather than
    /// silently aliasing another format.
    fn qwen4_ghost_kq_fmt_id(fmt: i32) -> u8 {
        match fmt {
            7 => 8,
            3 => 9,
            _ => moe_arm::fmt::KQ_UNKNOWN,
        }
    }

    /// GhostRaven Qwen4 grouped MoE `dot4` GEMV over the per-expert pointer
    /// table (`B_ptrs[e]`), using the same 8-argument ABI and grid as
    /// [`Self::launch_dot4_moe_grouped_batched`].
    ///
    /// `fmt` is the Qwen4 GhostRaven format id: `7 = IQ4_NL`, `3 = Q3_K`.
    /// Unsupported formats and misaligned `K` are hard errors (never mapped
    /// onto another decode). Bitwise equal to the `fmt 8`/`fmt 9` dot4
    /// arm of [`Self::launch_dot4_moe_grouped_batched`].
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_raven_qwen4_moe_grouped(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_storage: &RocmStorage,
        rows: usize,
        top_k: usize,
        n: usize,
        k: usize,
        shared_a: bool,
    ) -> Result<*mut c_void> {
        let entry = match fmt {
            7 if k % 32 == 0 => "grim_ghost_raven_qwen4_iq4nl_q81_moe_grouped",
            7 => {
                return Err(Error::Backend(format!(
                    "launch_ghost_raven_qwen4_moe_grouped: IQ4_NL (fmt 7) requires K % 32 == 0, got K={k}"
                )));
            }
            3 if k % 256 == 0 => "grim_ghost_raven_qwen4_q3k_q81_moe_grouped",
            3 => {
                return Err(Error::Backend(format!(
                    "launch_ghost_raven_qwen4_moe_grouped: Q3_K (fmt 3) requires K % 256 == 0, got K={k}"
                )));
            }
            _ => {
                return Err(Error::Backend(format!(
                    "launch_ghost_raven_qwen4_moe_grouped: unsupported Qwen4 GhostRaven fmt {fmt}"
                )));
            }
        };
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let total_slots = rows * top_k;
        let mut a = act_q81.device_ptr_checked()? as *mut c_void;
        let mut b = b_ptrs.device_ptr_checked()? as *mut c_void;
        let mut exp = router_experts.device_ptr_checked()? as *mut c_void;
        let mut c = out_storage.device_ptr_checked()? as *mut c_void;
        let mut tk_i = total_slots as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut sa_i = if shared_a {
            if rows > 1 { top_k as i32 } else { 1i32 }
        } else {
            0i32
        };
        let grid = HipDim3::new(n.div_ceil(4) as u32, total_slots as u32, 1);
        let block = HipDim3::new(32, 1, 1);
        moe_arm::note_arm(
            moe_arm::Launcher::GhostRavenQwen4MoeGrouped,
            moe_arm::Arm::GhostRavenQwen4MoeGrouped,
            moe_arm::fmt::kq(Self::qwen4_ghost_kq_fmt_id(fmt), moe_arm::fmt::KQ_UNKNOWN),
            total_slots,
        );
        self.launch_compute_kernel(
            entry,
            grid,
            block,
            &mut [
                arg(&mut a),
                arg(&mut b),
                arg(&mut exp),
                arg(&mut c),
                arg(&mut tk_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut sa_i),
            ],
        )
    }

    /// 4-wave (`block=128`) pointer-table GhostRaven MoE GEMV over `B_ptrs[e]`.
    /// Dispatches `grim_ghost_raven_{iq4nl,q3k}_q81_moe_grouped_ptrs`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_raven_moe_grouped_ptrs(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_ptrs: &RocmStorage,
        expert_ids: &RocmStorage,
        expert_weights: &RocmStorage,
        out_storage: &RocmStorage,
        k_top: usize,
        n: usize,
        k: usize,
        input_per_expert: i32,
        scatter_add: bool,
        s2: f32,
    ) -> Result<*mut c_void> {
        let entry = match fmt {
            7 if k % 32 == 0 => "grim_ghost_raven_iq4nl_q81_moe_grouped_ptrs",
            3 if k % 256 == 0 => "grim_ghost_raven_q3k_q81_moe_grouped_ptrs",
            _ => {
                return Err(Error::Backend(format!(
                    "launch_ghost_raven_moe_grouped_ptrs: unsupported fmt={fmt} for K={k}"
                )));
            }
        };
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let mut a = act_q81.device_ptr_checked()? as *mut c_void;
        let mut b = b_ptrs.device_ptr_checked()? as *mut c_void;
        let mut ids = expert_ids.device_ptr_checked()? as *mut c_void;
        let mut wts = expert_weights.device_ptr_checked()? as *mut c_void;
        let mut c = out_storage.device_ptr_checked()? as *mut c_void;
        let mut k_top_i = k_top as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut ipe_i = input_per_expert;
        let mut sa_i = if scatter_add { 1i32 } else { 0i32 };
        let mut s2_f = s2;
        let grid = HipDim3::new(n.div_ceil(16) as u32, k_top as u32, 1);
        let block = HipDim3::new(128, 1, 1);
        self.launch_compute_kernel(
            entry,
            grid,
            block,
            &mut [
                arg(&mut a),
                arg(&mut b),
                arg(&mut ids),
                arg(&mut wts),
                arg(&mut c),
                arg(&mut k_top_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut ipe_i),
                arg(&mut sa_i),
                arg(&mut s2_f),
            ],
        )
    }

    /// GhostCrow Qwen4 fused `gate+up` grouped MoE GEMV (`GRIM_QWEN4_PAIR=1`).
    ///
    /// Replaces two separate projection launches with
    /// `grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped` over the per-expert
    /// pointer table (fmt `7 = IQ4_NL`). Packed W4 group-32 blobs use the
    /// dedicated [`Self::launch_ghost_crow_qwen4_w4_g32_pair`] entry point
    /// (calling `grim_ghost_crow_w4_g32_pair_nk_row8_f32`) because that kernel
    /// takes F32 activations, contiguous codes and per-group f32 scales rather
    /// than a Q8_1 pointer table. Off or unsupported formats are hard errors —
    /// never a silent fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_crow_qwen4_gate_up_pair(
        &self,
        fmt: i32,
        act: &RocmStorage,
        b_gate_ptrs: &RocmStorage,
        b_up_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_gate: &RocmStorage,
        out_up: &RocmStorage,
        rows: usize,
        top_k: usize,
        n: usize,
        k: usize,
        shared_a: bool,
    ) -> Result<*mut c_void> {
        if std::env::var("GRIM_QWEN4_PAIR").as_deref() != Ok("1") {
            return Err(Error::Backend(
                "launch_ghost_crow_qwen4_gate_up_pair: requires GRIM_QWEN4_PAIR=1".into(),
            ));
        }
        let entry = match fmt {
            7 if k % 32 == 0 => "grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped",
            7 => {
                return Err(Error::Backend(format!(
                    "launch_ghost_crow_qwen4_gate_up_pair: IQ4_NL (fmt 7) requires K % 32 == 0, got K={k}"
                )));
            }
            _ => {
                return Err(Error::Backend(format!(
                    "launch_ghost_crow_qwen4_gate_up_pair: unsupported Qwen4 GhostCrow fmt {fmt}"
                )));
            }
        };
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let total_slots = rows * top_k;
        let mut a = act.device_ptr_checked()? as *mut c_void;
        let mut bg = b_gate_ptrs.device_ptr_checked()? as *mut c_void;
        let mut bu = b_up_ptrs.device_ptr_checked()? as *mut c_void;
        let mut exp = router_experts.device_ptr_checked()? as *mut c_void;
        let mut cg = out_gate.device_ptr_checked()? as *mut c_void;
        let mut cu = out_up.device_ptr_checked()? as *mut c_void;
        let mut tk_i = total_slots as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut sa_i = if shared_a {
            if rows > 1 { top_k as i32 } else { 1i32 }
        } else {
            0i32
        };
        let grid = HipDim3::new(n.div_ceil(4) as u32, total_slots as u32, 1);
        let block = HipDim3::new(32, 1, 1);
        moe_arm::note_arm(
            moe_arm::Launcher::GhostCrowQwen4GateUpPair,
            moe_arm::Arm::GhostCrowQwen4GateUpPair,
            moe_arm::fmt::kq(Self::qwen4_ghost_kq_fmt_id(fmt), moe_arm::fmt::KQ_UNKNOWN),
            total_slots,
        );
        self.launch_compute_kernel(
            entry,
            grid,
            block,
            &mut [
                arg(&mut a),
                arg(&mut bg),
                arg(&mut bu),
                arg(&mut exp),
                arg(&mut cg),
                arg(&mut cu),
                arg(&mut tk_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut sa_i),
            ],
        )
    }

    /// Packed W4 group-32 paired gate+up (`grim_ghost_crow_w4_g32_pair_nk_row8_f32`)
    /// on the active compute stream, gated by `GRIM_QWEN4_PAIR=1`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_crow_qwen4_w4_g32_pair(
        &self,
        a_f32: &RocmStorage,
        qw_gate: &RocmStorage,
        qw_up: &RocmStorage,
        scales_gate: &RocmStorage,
        scales_up: &RocmStorage,
        out_gate: &RocmStorage,
        out_up: &RocmStorage,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        if std::env::var("GRIM_QWEN4_PAIR").as_deref() != Ok("1") {
            return Err(Error::Backend(
                "launch_ghost_crow_qwen4_w4_g32_pair: requires GRIM_QWEN4_PAIR=1".into(),
            ));
        }
        if m == 0 || m > 8 {
            return Err(Error::Backend(format!(
                "launch_ghost_crow_qwen4_w4_g32_pair: kernel supports M in 1..=8, got M={m}"
            )));
        }
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "launch_ghost_crow_qwen4_w4_g32_pair: W4 group-32 requires K % 32 == 0, got K={k}"
            )));
        }
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        crate::kernels::ghost_crow::launch_ghost_crow_w4_g32_pair_nk_row8_on_stream(
            self,
            a_f32.device_ptr_checked()?,
            qw_gate.device_ptr_checked()?,
            qw_up.device_ptr_checked()?,
            scales_gate.device_ptr_checked()?,
            scales_up.device_ptr_checked()?,
            out_gate.device_ptr_checked()?,
            out_up.device_ptr_checked()?,
            m as i32,
            k as i32,
            n as i32,
            self.active_stream().cast(),
        )
    }

    /// GhostRaven expert-run grouped MoE GEMV: the first slot carrying an
    /// expert loads its weight panel once and applies it to every member slot
    /// of the run, 2 members at a time. Slot ordering, A-row mapping (`shared_a`,
    /// resolved by the caller) and the per-slot C layout are the grouped
    /// kernel's, so a member's row is bitwise its grouped-kernel row.
    ///
    /// `fmt` is the `launch_dot4_moe_grouped_batched` K-quant id
    /// (`0 = IQ3_S`, `1 = Q4_K`, `2 = IQ3_XXS`, `3 = IQ2_S`,
    /// `4 = IQ2_XS`, `5 = IQ2_XXS`, `6 = IQ1_M`). Other formats are hard
    /// errors, never a silent fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_raven_moe_expert_run(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_storage: &RocmStorage,
        total_slots: usize,
        n: usize,
        k: usize,
        shared_a: i32,
    ) -> Result<*mut c_void> {
        let entry = match fmt {
            0 => "grim_ghost_raven_iq3s_q81_moe_expert_run",
            1 if k % 256 == 0 => "grim_ghost_raven_q4k_q81_moe_expert_run",
            2 if k % 256 == 0 => "grim_ghost_raven_iq3xxs_q81_moe_expert_run",
            3 if k % 256 == 0 => "grim_ghost_raven_iq2s_q81_moe_expert_run",
            4 if k % 256 == 0 => "grim_ghost_raven_iq2xs_q81_moe_expert_run",
            5 if k % 256 == 0 => "grim_ghost_raven_iq2xxs_q81_moe_expert_run",
            6 if k % 256 == 0 => "grim_ghost_raven_iq1m_q81_moe_expert_run",
            _ => {
                return Err(Error::Backend(format!(
                    "launch_ghost_raven_moe_expert_run: unsupported fmt {fmt} for K={k}"
                )));
            }
        };
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let mut a = act_q81.device_ptr_checked()? as *mut c_void;
        let mut b = b_ptrs.device_ptr_checked()? as *mut c_void;
        let mut exp = router_experts.device_ptr_checked()? as *mut c_void;
        let mut c = out_storage.device_ptr_checked()? as *mut c_void;
        let mut slots_i = total_slots as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut sa_i = shared_a;
        let grid = HipDim3::new(n.div_ceil(4) as u32, total_slots as u32, 1);
        let block = HipDim3::new(32, 1, 1);
        moe_arm::note_arm(
            moe_arm::Launcher::GhostRavenMoeExpertRun,
            moe_arm::Arm::GhostRavenMoeExpertRun,
            moe_arm::fmt::kq(fmt as u8, moe_arm::fmt::KQ_UNKNOWN),
            total_slots,
        );
        self.launch_compute_kernel(
            entry,
            grid,
            block,
            &mut [
                arg(&mut a),
                arg(&mut b),
                arg(&mut exp),
                arg(&mut c),
                arg(&mut slots_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut sa_i),
            ],
        )
    }

    /// Expert-run gate+up IQ3_S MoE GEMV for verify windows (`rows` 2..=4): streams each
    /// expert's gate and up weight panels once per run chunk via the bitwise
    /// IQ3_S expert-run kernel (`shared_a = top_k`, as in the grouped pair).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_raven_moe_gate_up_expert_run(
        &self,
        act_q81: &RocmStorage,
        b_gate_ptrs: &RocmStorage,
        b_up_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_gate: &RocmStorage,
        out_up: &RocmStorage,
        rows: usize,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let total_slots = rows * top_k;
        self.launch_ghost_raven_moe_expert_run(
            0,
            act_q81,
            b_gate_ptrs,
            router_experts,
            out_gate,
            total_slots,
            n,
            k,
            top_k as i32,
        )?;
        self.launch_ghost_raven_moe_expert_run(
            0,
            act_q81,
            b_up_ptrs,
            router_experts,
            out_up,
            total_slots,
            n,
            k,
            top_k as i32,
        )
    }

    /// Fused gate + up grouped MoE decode GEMV (currently IQ3_S, `fmt == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot4_moe_gate_up_grouped(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_gate_ptrs: &RocmStorage,
        b_up_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_gate: &RocmStorage,
        out_up: &RocmStorage,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_moe_gate_up_grouped_batched(
            fmt,
            act_q81,
            b_gate_ptrs,
            b_up_ptrs,
            router_experts,
            out_gate,
            out_up,
            1,
            top_k,
            n,
            k,
        )
    }

    /// Batched fused gate + up grouped MoE GEMV (`grid.z = rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot4_moe_gate_up_grouped_batched(
        &self,
        fmt: i32,
        act_q81: &RocmStorage,
        b_gate_ptrs: &RocmStorage,
        b_up_ptrs: &RocmStorage,
        router_experts: &RocmStorage,
        out_gate: &RocmStorage,
        out_up: &RocmStorage,
        rows: usize,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let entry = match fmt {
            0 => "grim_dot4_iq3s_q81_moe_gate_up",
            _ => {
                return Err(Error::Backend(format!(
                    "launch_dot4_moe_gate_up_grouped: unsupported fmt {fmt}"
                )));
            }
        };
        if moe_expert_run_enabled() && (2..=4).contains(&rows) {
            return self.launch_ghost_raven_moe_gate_up_expert_run(
                act_q81,
                b_gate_ptrs,
                b_up_ptrs,
                router_experts,
                out_gate,
                out_up,
                rows,
                top_k,
                n,
                k,
            );
        }
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let mut a = act_q81.device_ptr_checked()? as *mut c_void;
        let mut bg = b_gate_ptrs.device_ptr_checked()? as *mut c_void;
        let mut bu = b_up_ptrs.device_ptr_checked()? as *mut c_void;
        let mut exp = router_experts.device_ptr_checked()? as *mut c_void;
        let mut cg = out_gate.device_ptr_checked()? as *mut c_void;
        let mut cu = out_up.device_ptr_checked()? as *mut c_void;
        let mut tk_i = top_k as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let grid = HipDim3::new(n.div_ceil(4) as u32, top_k as u32, rows as u32);
        let block = HipDim3::new(32, 1, 1);
        moe_arm::note_arm(
            moe_arm::Launcher::Dot4MoeGateUpGroupedBatched,
            moe_arm::Arm::Dot4MoeGateUp,
            moe_arm::fmt::kq(0, moe_arm::fmt::KQ_UNKNOWN),
            rows * top_k,
        );
        self.launch_compute_kernel(
            entry,
            grid,
            block,
            &mut [
                arg(&mut a),
                arg(&mut bg),
                arg(&mut bu),
                arg(&mut exp),
                arg(&mut cg),
                arg(&mut cu),
                arg(&mut tk_i),
                arg(&mut n_i),
                arg(&mut k_i),
            ],
        )
    }

    /// Weighted reduction of `[top_k, hidden]` MoE expert outputs into `[1, hidden]`.
    pub fn launch_dot4_moe_rows_reduce_w(
        &self,
        rows: &RocmStorage,
        weights: &RocmStorage,
        out: &RocmStorage,
        hidden: usize,
        top_k: usize,
        scale: f32,
    ) -> Result<*mut c_void> {
        self.launch_dot4_moe_rows_reduce_w_batched(rows, weights, out, 1, hidden, top_k, scale)
    }

    /// Batched weighted reduction of `[batch_rows, top_k, hidden]` MoE expert outputs into `[batch_rows, hidden]`.
    pub fn launch_dot4_moe_rows_reduce_w_batched(
        &self,
        rows: &RocmStorage,
        weights: &RocmStorage,
        out: &RocmStorage,
        batch_rows: usize,
        hidden: usize,
        top_k: usize,
        scale: f32,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let mut r_p = rows.device_ptr_checked()? as *mut c_void;
        let mut w_p = weights.device_ptr_checked()? as *mut c_void;
        let mut o_p = out.device_ptr_checked()? as *mut c_void;
        let mut h_i = hidden as i32;
        let mut nr_i = top_k as i32;
        let mut sc_f = scale;
        let grid = HipDim3::new(hidden.div_ceil(256) as u32, batch_rows as u32, 1);
        let block = HipDim3::new(256, 1, 1);
        self.launch_compute_kernel(
            "grim_dot4_moe_rows_reduce_w_f32",
            grid,
            block,
            &mut [
                arg(&mut r_p),
                arg(&mut w_p),
                arg(&mut o_p),
                arg(&mut h_i),
                arg(&mut nr_i),
                arg(&mut sc_f),
            ],
        )
    }

    /// ForestRaven grouped MoE dispatch (`grim_moe_fused_dispatch_forest_raven`):
    /// one 256-thread block per (token, expert) pair over expert-strided
    /// ForestRaven framed blobs (`[u64][i8 codes][u64][f32 row scales]`), the
    /// weight dot on V_DOT4_I32_IU8 with i32 accumulation. Writes UNWEIGHTED
    /// per-pair rows into `pair_out` (`[num_pairs, hidden]`); the caller applies
    /// the routing weight in its fixed-order reduce.
    ///
    /// Refuses shapes the kernel cannot address (`hidden`/`inter` not multiples
    /// of 32) rather than clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_forest_raven_into(
        &self,
        activations: &RocmStorage,
        gate_blob: &RocmStorage,
        up_blob: &RocmStorage,
        down_blob: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        pair_out: &RocmStorage,
        hidden: usize,
        inter: usize,
        gate_stride: u64,
        down_stride: u64,
    ) -> Result<*mut c_void> {
        if !crate::kernels::charon::dot4_supported(self.gcn_arch()) {
            return Err(Error::Backend(format!(
                "forest_raven moe: no dot4 on {}",
                self.gcn_arch()
            )));
        }
        if hidden % 32 != 0 || inter % 32 != 0 {
            return Err(Error::Backend(format!(
                "forest_raven moe: hidden={hidden} inter={inter} must be multiples of 32"
            )));
        }
        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        let smem = hidden                 // x q8 codes
            + (hidden / 32) * 4          // x block scales
            + inter * 4                  // act f32
            + inter                      // act q8 codes
            + (inter / 32) * 4; // act block scales
        let mut a = activations.device_ptr_checked()? as *mut c_void;
        let mut gw = gate_blob.device_ptr_checked()? as *mut c_void;
        let mut uw = up_blob.device_ptr_checked()? as *mut c_void;
        let mut dw = down_blob.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = pair_out.device_ptr_checked()? as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut gs = gate_stride;
        let mut ds = down_stride;
        self.launch_compute_kernel_with_solution(
            "grim_moe_fused_dispatch_forest_raven",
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
                arg(&mut gs),
                arg(&mut ds),
            ],
            None,
            smem,
        )
    }

    /// Launch IQ3_S Dual-Row Weight Reuse dot4 GEMV (`grim_dot4_iq3s_q81_gemv_rows_r2`).
    pub fn launch_dot4_iq3s_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3s_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3s_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3s_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(16);
        // rows_r8 was measured against rows_r4 at N=28672 K=5120 for
        // m in {8,16,17,24,32,48,64}: it wins everywhere (1.09x at 17, 1.25x at
        // 24, 1.30x at 32, 1.29x at 48, 1.32x at 64) and the outputs are
        // bitwise identical, so the old 6..=16 band was leaving 9-32% on the
        // table above 16. Above 64 is still unmeasured and stays on r4.
        let (kernel_name, grid_y) = if (6..=64).contains(&m) {
            ("grim_dot4_iq3s_q81_gemv_rows_r8", (m as u32).div_ceil(8))
        } else if m >= 3 {
            ("grim_dot4_iq3s_q81_gemv_rows_r4", (m as u32).div_ceil(4))
        } else {
            ("grim_dot4_iq3s_q81_gemv_rows_r2", (m as u32).div_ceil(2))
        };
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch IQ3_S eight-row weight reuse dot4 GEMV (`grim_dot4_iq3s_q81_gemv_rows_r8`).
    pub fn launch_dot4_iq3s_q81_gemv_rows_r8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq3s_q81_gemv_rows_n_for_ab(
            "grim_dot4_iq3s_q81_gemv_rows_r8",
            8,
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Launch IQ3_S four-row weight reuse dot4 GEMV
    /// (`grim_dot4_iq3s_q81_gemv_rows_r4`) directly - the dispatch below picks
    /// it for `3 <= m` outside the r8 band, and the m sweep needs both arms at
    /// the same m.
    pub fn launch_dot4_iq3s_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq3s_q81_gemv_rows_n_for_ab(
            "grim_dot4_iq3s_q81_gemv_rows_r4",
            4,
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    fn launch_dot4_iq3s_q81_gemv_rows_n_for_ab(
        &self,
        kernel: &str,
        rows_per_block: usize,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: out has no device ptr")))?;
        let grid_dim = HipDim3::new(
            (n as u32).div_ceil(16),
            (m as u32).div_ceil(rows_per_block as u32),
            1,
        );
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub(crate) fn launch_dot4_iq3s_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if m >= 2 {
            self.launch_dot4_iq3s_q81_gemv_rows_r2_for_ab(act_q81, b_storage, out_storage, m, n, k)
        } else {
            self.launch_dot4_iq3s_q81_gemv_v2_lds_for_ab(act_q81, b_storage, out_storage, m, n, k)
        }
    }

    /// IQ3_S x f32-activation GEMV (`grim_dot4_iq3s_f32act_gemv`): removes the
    /// separate `grim_quantize_q8_1` launch by reading the activation as f32.
    /// MEASURED SLOWER than v2_lds (108 vs 143 GB/s at M=1), so no dispatch
    /// wires it; kept as the recorded A/B arm.
    #[allow(dead_code)]
    pub(crate) fn launch_dot4_iq3s_f32act_gemv(
        &self,
        a_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_f32
            .device_ptr
            .ok_or_else(|| Error::Backend("iq3s f32act: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("iq3s f32act: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("iq3s f32act: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_iq3s_f32act_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_dot4_iq3s_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq3s_q81_gemv: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq3s_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_iq3s_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Phase 4.5f: Q3_K x Q8_1 GEMV via sudot4 + two-dot + sign correction (RDNA3/4).
    /// Public A/B wrapper around [`Self::launch_dot4_q3k_q81_gemv`] -- Q3_K (110 B / 256 weights).
    ///
    /// The dispatch gates this kernel to RDNA2 on a claim that was never
    /// tested, and the parity tests that could refute it are themselves
    /// gfx103x-gated. `dot4_q4k_arch_probe` needs the launcher reachable to
    /// settle the same question for this scheme. Adds no behaviour.
    pub fn launch_dot4_q3k_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q3k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q3k_q81_gemv_fast",
        )
    }

    /// Step 2.1 A/B: sub-block-per-lane Q3_K GEMV (`grim_dot4_q3k_q81_gemv_sub`).
    pub fn launch_dot4_q3k_q81_gemv_sub_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q3k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q3k_q81_gemv_sub",
        )
    }

    /// Step 2.2 (#1 + #2) A/B: sub-block-per-lane Q3_K GEMV v2 (`grim_dot4_q3k_q81_gemv_sub_v2`).
    pub fn launch_dot4_q3k_q81_gemv_sub_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q3k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q3k_q81_gemv_sub_v2",
        )
    }

    /// Q3_K M=1 Variation 1: 128-bit vectorized loads (`grim_dot4_q3k_q81_gemv_sub_v4_vec`).
    pub fn launch_dot4_q3k_q81_gemv_sub_v4_vec_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let sym = if crate::kernels::ghost_raven::ghost_raven_enabled() {
            "grim_ghost_raven_q3k_q81_gemv_sub_v4_vec"
        } else {
            "grim_dot4_q3k_q81_gemv_sub_v4_vec"
        };
        self.launch_dot4_q3k_q81_gemv_with(act_q81, b_storage, out_storage, m, n, k, sym)
    }

    /// Q3_K M=2 Variation 4: Vectorized Dual-Row Weight Reuse (`grim_dot4_q3k_q81_gemv_rows_r2_vec`).
    pub fn launch_dot4_q3k_q81_gemv_rows_r2_vec_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q3k_q81_gemv_rows_r2_vec",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Q3_K M=3..4: Vectorized 4-Row Weight Reuse (`grim_dot4_q3k_q81_gemv_rows_r4_vec`).
    pub fn launch_dot4_q3k_q81_gemv_rows_r4_vec_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q3k_q81_gemv_rows_r4_vec",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// The STOCK Q3_K dot4 kernel (per-byte magnitude loads), kept as the
    /// fast kernel's byte-identity oracle and A/B counterpart. NOT what the
    /// default dispatch runs once the word-wide-mask variant is live.
    pub fn launch_dot4_q3k_q81_gemv_stock_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q3k_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_q3k_q81_gemv",
        )
    }

    pub(crate) fn launch_dot4_q3k_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static ROWS_R4_VEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let rows_r4_vec = *ROWS_R4_VEC.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q3K_ROWS_R4_VEC").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if (3..=8).contains(&m) && rows_r4_vec {
            return self.launch_dot4_q3k_q81_gemv_rows_r4_vec_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static ROWS_R2_VEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let rows_r2_vec = *ROWS_R2_VEC.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q3K_ROWS_R2_VEC").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m == 2 && rows_r2_vec {
            return self.launch_dot4_q3k_q81_gemv_rows_r2_vec_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V4_VEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v4_vec = *SUB_V4_VEC.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q3K_SUB_V4_VEC").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m == 1 && sub_v4_vec {
            return self.launch_dot4_q3k_q81_gemv_sub_v4_vec_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v2 = *SUB_V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q3K_SUB_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static SUB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub = *SUB.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q3K_SUB").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fast = *FAST.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q3K_DOT4_FAST").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        let kernel_name = if sub && sub_v2 {
            "grim_dot4_q3k_q81_gemv_sub_v2"
        } else if sub {
            "grim_dot4_q3k_q81_gemv_sub"
        } else if fast {
            "grim_dot4_q3k_q81_gemv_fast"
        } else {
            "grim_dot4_q3k_q81_gemv"
        };
        self.launch_dot4_q3k_q81_gemv_with(act_q81, b_storage, out_storage, m, n, k, kernel_name)
    }

    fn launch_dot4_q3k_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q3k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-DOT: Q4_K x Q8_1 GEMV via V_DOT4_I32_IU8 (RDNA3/4).
    /// Public A/B wrapper around [`Self::launch_dot4_q4k_q81_gemv`].
    ///
    /// The B7 kill criterion compares a candidate format against "grim's
    /// existing Q4_K fused-dequant path". On gfx1200 that path is currently the
    /// scalar kernel, because the dispatch gates this dot4 GEMV to RDNA2 on the
    /// belief that it mis-computes on RDNA3/4. Testing that belief needs the
    /// launcher reachable from an integration test, hence this wrapper. It adds
    /// no behaviour, so the test measures the production kernel.
    pub fn launch_dot4_q4k_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q4k_q81_gemv(act_q81, b_storage, out_storage, m, n, k)
    }

    pub(crate) fn launch_dot4_q4k_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Test-only arm selector for B1 A/B measurements (no default change).
        if let Ok(arm) = std::env::var("GRIM_Q4K_FORCE_ARM") {
            match arm.as_str() {
                "sub_v3" => {
                    return self.launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab(
                        act_q81,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                    );
                }
                "u4" => {
                    if m == 1 {
                        return self.launch_dot4_4row_u4_for_ab(
                            "grim_dot4_q4k_q81_gemv_4row_u4",
                            act_q81,
                            b_storage,
                            out_storage,
                            m,
                            n,
                            k,
                        );
                    } else if m == 2 {
                        return self.launch_dot4_4row_u4_multi_for_ab(
                            "grim_dot4_q4k_q81_gemv_2row_u4",
                            act_q81,
                            b_storage,
                            out_storage,
                            m,
                            n,
                            k,
                        );
                    } else if m <= 8 {
                        return self.launch_dot4_4row_u4_multi_for_ab(
                            "grim_dot4_q4k_q81_gemv_4row_u4_multi",
                            act_q81,
                            b_storage,
                            out_storage,
                            m,
                            n,
                            k,
                        );
                    } else {
                        return Err(Error::Backend(format!(
                            "GRIM_Q4K_FORCE_ARM=u4 only supports m<=8, got m={m}"
                        )));
                    }
                }
                "rows" => {
                    if m >= 3 {
                        return self.launch_dot4_q4k_q81_gemv_rows_r4_for_ab(
                            act_q81,
                            b_storage,
                            out_storage,
                            m,
                            n,
                            k,
                        );
                    } else {
                        return self.launch_dot4_q4k_q81_gemv_rows_r2_for_ab(
                            act_q81,
                            b_storage,
                            out_storage,
                            m,
                            n,
                            k,
                        );
                    }
                }
                "" => {}
                other => {
                    return Err(Error::Backend(format!(
                        "GRIM_Q4K_FORCE_ARM: unknown arm '{other}' (expected sub_v3|u4|rows)"
                    )));
                }
            }
        }
        // Explicit GRIM_MTP_WINDOW_MULTI=0 forces the bitwise per-row window
        // for Q4_K too, so the exact-window arm can be measured per kernel
        // class instead of only via GRIM_MTP_ROWWISE_BLOCK. The small-M policy
        // resolves the mode first (resettable, no OnceLock).
        let window_mode = crate::device::compute::small_m_policy::mtp_window_mode();
        use grim_core::small_m::MtpWindowMode;
        let force_perrow = window_mode == MtpWindowMode::Rowwise
            || (window_mode == MtpWindowMode::Auto
                && matches!(
                    std::env::var("GRIM_MTP_WINDOW_MULTI").as_deref(),
                    Ok("0" | "false" | "off")
                ));
        // m=2 prefers the 32-thread rows_r2 arm: its float tail is now the
        // m=1 tree, and it is bitwise at both the body and head shapes
        // (tests/mtp_window_kernel_parity.rs::
        // q4k_m_equals_two_bitwise_matches_two_single_rows). It measures
        // 0.72-0.90x an m=1 call - two independent dot chains per lane hide
        // the GEMV latency - versus 1.24 for the 2-row specialization.
        // GRIM_Q4K_WINDOW_ROWS=0 restores the old window at m=2.
        let window_shared = window_mode == MtpWindowMode::Shared
            || (window_mode == MtpWindowMode::Auto
                && matches!(
                    std::env::var("GRIM_MTP_WINDOW_SHARED").as_deref(),
                    Ok("1" | "true" | "on")
                ));
        let prefer_rows = match std::env::var("GRIM_Q4K_WINDOW_ROWS").as_deref() {
            Ok("0" | "false" | "off") => false,
            // Bakeoff arm: the whole rows family (rows_r2 at m=2, rows_r4 above).
            Ok("1" | "true" | "on") => true,
            // Default: only the gated m=2 rows_r2 form, and only when no
            // legacy window flag explicitly asks for another entry.
            _ => m == 2 && !window_shared,
        };
        if !force_perrow
            && !prefer_rows
            && m >= 2
            && m <= 8
            && k % 256 == 0
            && self.gpu_target.starts_with("gfx12")
        {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!("[q4k-route] window m={m} n={n}");
            }
            // m=2 gets its own specialization: same single weight read and the
            // same per-row math, but two accumulators instead of eight. The
            // GRIM_MTP_WINDOW_SHARED arm keeps its pinned `_multi` route (its
            // gate asserts the kernel name).
            // Live env read: the parity tests toggle this flag per test, so a
            // OnceLock latch would make the route depend on test order.
            let kname = if m == 2 && !window_shared {
                "grim_dot4_q4k_q81_gemv_2row_u4"
            } else {
                "grim_dot4_q4k_q81_gemv_4row_u4_multi"
            };
            return self.launch_dot4_4row_u4_multi_for_ab(
                kname,
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m == 1 && k % 256 == 0 && self.gpu_target.starts_with("gfx12") {
            if matches!(
                std::env::var("GRIM_SUB_ROWS").as_deref(),
                Ok("1" | "true" | "on")
            ) {
                return self.launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab(
                    act_q81,
                    b_storage,
                    out_storage,
                    m,
                    n,
                    k,
                );
            }
            return self.launch_dot4_4row_u4_for_ab(
                "grim_dot4_q4k_q81_gemv_4row_u4",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static Q4K_WMMA_IU8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let q4k_wmma_iu8 = *Q4K_WMMA_IU8.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q4K_WMMA_IU8").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m >= 16 && q4k_wmma_iu8 && self.gpu_target.starts_with("gfx12") {
            return self.launch_mmq_q4k_q81_wmma_iu8_m16n64(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static Q4K_MMQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let q4k_mmq = *Q4K_MMQ.get_or_init(|| {
            matches!(
                std::env::var("GRIM_Q4K_MMQ").as_deref(),
                Ok("1" | "true" | "on")
            )
        });
        if m >= 8 && q4k_mmq {
            return self.launch_mmq_q4k_q81_m16n64(act_q81, b_storage, out_storage, m, n, k);
        }
        // Small-M policy (T2): resettable; the policy min-m wins over the env.
        if m >= crate::device::compute::small_m_policy::rows_r4_min_m("GRIM_Q4K_ROWS_R2") {
            return self.launch_dot4_q4k_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m >= crate::device::compute::small_m_policy::rows_r2_min_m("GRIM_Q4K_ROWS_R2") {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!("[q4k-rows] rows_r2 m={m} n={n}");
            }
            return self.launch_dot4_q4k_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V3_PREFETCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v3 = *SUB_V3_PREFETCH.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q4K_SUB_V3_PREFETCH").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m == 1 && sub_v3 {
            return self.launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv: out has no device ptr".into()))?;
        static SUB_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v2 = *SUB_V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q4K_SUB_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static SUB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub = *SUB.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q4K_SUB").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        let (kernel_name, cols_per_block): (&str, u32) = if sub && sub_v2 {
            ("grim_dot4_q4k_q81_gemv_sub_v2", 4)
        } else if sub {
            ("grim_dot4_q4k_q81_gemv_sub", 4)
        } else {
            ("grim_dot4_q4k_q81_gemv_fast", 2)
        };
        let grid_x = (n as u32).div_ceil(cols_per_block);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-DOT: Q5_K x Q8_1 GEMV via V_DOT4_I32_IU8 (RDNA3/4).
    /// Public A/B wrapper around [`Self::launch_dot4_q5k_q81_gemv`] -- Q5_K (176 B / 256 weights).
    pub fn launch_dot4_q5k_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q5k_q81_gemv(act_q81, b_storage, out_storage, m, n, k)
    }

    /// Dispatch entry: uses dual-row reuse `rows_r2` for M=2 (1.60x speedup),
    /// defaulting to `grim_dot4_q5k_q81_gemv_sub_v2` for M=1.
    pub(crate) fn launch_dot4_q5k_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Small-M policy (T2): ROWS_R2 is resettable and policy-backed at
        // each use below, so no OnceLock is latched here.
        // BITWISE MTP WINDOW (default): m=1..8 all run the m=1 kernel with
        // grid.y = m (independent per-row CTAs, identical code), because
        // tests/mtp_window_kernel_parity.rs requires M=2 row A to be bitwise
        // equal to a standalone M=1 call for lossless MTP. rows_r4/rows_r2
        // round differently (measured Q5K max 1.5e-5). Opt into them with
        // GRIM_MTP_WINDOW_MULTI=1.
        //
        // Task 8 REJECT: GRIM_MTP_WINDOW_SHARED deliberately does not select
        // the Q5_K `_multi` kernel. It is not bitwise equal to M=1 (1.5e-5
        // measured), and the lane rule is to reject such a kernel, never to
        // ship an "almost equal" variant under the lossless flag.
        let window_multi = crate::device::compute::small_m_policy::mtp_window_mode()
            == grim_core::small_m::MtpWindowMode::Multi;
        // m=2 prefers rows_r2: its float tail now matches the m=1 tree, the
        // parity gate proves the rows bitwise, and it measures 1.062 vs 1.805
        // on ssm_out (window summary 0.950 with the rows family).
        // GRIM_Q5K_WINDOW_ROWS=0 restores the per-row window at m=2.
        let prefer_rows = m == 2
            && !matches!(
                std::env::var("GRIM_Q5K_WINDOW_ROWS").as_deref(),
                Ok("0" | "false" | "off")
            );
        if m >= 1
            && m <= 8
            && !window_multi
            && !prefer_rows
            && k % 256 == 0
            && self.gpu_target.starts_with("gfx12")
        {
            return self.launch_dot4_4row_u4_for_ab(
                "grim_dot4_q5k_q81_gemv_4row_u4",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m >= 16 && self.gpu_target.starts_with("gfx12") && k % 256 == 0 {
            return self.launch_mmq_wmma_iu8_m16n64_named(
                "grim_mmq_q5k_q81_wmma_iu8_m16n64",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m >= crate::device::compute::small_m_policy::rows_r4_min_m("GRIM_Q5K_ROWS_R2") {
            return self.launch_dot4_q5k_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m >= crate::device::compute::small_m_policy::rows_r2_min_m("GRIM_Q5K_ROWS_R2") {
            return self.launch_dot4_q5k_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m >= 2 && m <= 8 && k % 256 == 0 && self.gpu_target.starts_with("gfx12") {
            return self.launch_dot4_4row_u4_multi_for_ab(
                "grim_dot4_q5k_q81_gemv_4row_u4_multi",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m == 1 && k % 256 == 0 && self.gpu_target.starts_with("gfx12") {
            return self.launch_dot4_4row_u4_for_ab(
                "grim_dot4_q5k_q81_gemv_4row_u4",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v2 = *SUB_V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q5K_SUB_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        self.launch_dot4_q5k_q81_gemv_named(
            if sub_v2 {
                "grim_dot4_q5k_q81_gemv_sub_v2"
            } else {
                "grim_dot4_q5k_q81_gemv_sub"
            },
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Step 2.1 A/B: sub-block-per-lane Q5_K GEMV (`grim_dot4_q5k_q81_gemv_sub`).
    /// Same grid/block as the stock kernel. Not on a dispatch path until measured.
    pub fn launch_dot4_q5k_q81_gemv_sub_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q5k_q81_gemv_named(
            "grim_dot4_q5k_q81_gemv_sub",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Step 2.2 (#1 + #2) A/B: sub-block-per-lane Q5_K GEMV v2 (`grim_dot4_q5k_q81_gemv_sub_v2`).
    pub fn launch_dot4_q5k_q81_gemv_sub_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q5k_q81_gemv_named(
            "grim_dot4_q5k_q81_gemv_sub_v2",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Prefetch A/B: sub-block-per-lane Q5_K GEMV v3 (`grim_dot4_q5k_q81_gemv_sub_v3_prefetch`).
    pub fn launch_dot4_q5k_q81_gemv_sub_v3_prefetch_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q5k_q81_gemv_named(
            "grim_dot4_q5k_q81_gemv_sub_v3_prefetch",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Quad-row A/B: Q5_K GEMV with 4-row weight reuse (`grim_dot4_q5k_q81_gemv_rows_r4`).
    pub fn launch_dot4_q5k_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q5k_q81_gemv_rows_r4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q5k_q81_gemv_rows_r4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q5k_q81_gemv_rows_r4: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q5k_q81_gemv_rows_r4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Dual-row A/B: Q5_K GEMV with 2-row weight reuse (`grim_dot4_q5k_q81_gemv_rows_r2`).
    pub fn launch_dot4_q5k_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q5k_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q5k_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q5k_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q5k_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_dot4_q5k_q81_gemv_named(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q5k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q5k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q5k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// M7.2c: the Q4_K STOCK kernel (the pre-`_fast` 4-column variant) with
    /// the group hoist applied. The default dispatch launches the `_fast`
    /// 2-column variant, so the stock one is reached through this launcher
    /// rather than through the GRIM_DOT4_FAST switch (whose OnceLock is
    /// process-wide and would make the parity gate order-dependent).
    pub fn launch_dot4_q4k_q81_gemv_stock_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_stock: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv_stock: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_stock: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// res0-T1-4 A/B launcher: the Q4_K DMMV variant (2 columns x ALL M
    /// rows per workgroup, M <= 8, weight bytes read once instead of M
    /// times). Grid (n/2, 1). NOT on any dispatch path.
    pub fn launch_dot4_q4k_q81_gemv_dmmv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if m > 8 {
            return Err(Error::Backend(format!(
                "dot4_q4k_dmmv: M={m} > 8 exceeds the kernel's register contract"
            )));
        }
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_dmmv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_dmmv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_dmmv: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(2), 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_dmmv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// M7.2c: the RETAINED ORACLE for the Q4_K group hoist — the pre-change
    /// stock kernel body, kept alive so the hoist can be gated on
    /// BYTE-IDENTICAL output rather than a hand-written oracle. It uses the
    /// STOCK 4-column grid (the default dispatch launches the `_fast`
    /// 2-column variant). Not on any dispatch path.
    pub fn launch_dot4_q4k_q81_gemv_ref_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_ref: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv_ref: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv_ref: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_ref",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Step 2.1 A/B: sub-block-per-lane Q4_K GEMV (`grim_dot4_q4k_q81_gemv_sub`).
    pub fn launch_dot4_q4k_q81_gemv_sub_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv_sub: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q4k_q81_gemv_sub: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_sub",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Step 2.2 (#1 + #2) A/B: sub-block-per-lane Q4_K GEMV v2 (`grim_dot4_q4k_q81_gemv_sub_v2`).
    pub fn launch_dot4_q4k_q81_gemv_sub_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub_v2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub_v2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub_v2: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_sub_v2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Q4_K sub-block GEMV v3 with super-block software pipelining (prefetch).
    pub fn launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // m == 1 only: sub_v3 wins at m=1 (+16.3% gfx1201 / +18.7% gfx1200) but LOSES at
        // m >= 2 (docs/benchmarks/2026-12-13-perf-transfers.md:19,57), so a verify or
        // multi-row call must never reach it.
        if m != 1 {
            return Err(Error::Backend(format!(
                "dot4_q4k_q81_gemv_sub_v3_prefetch is m==1-only, got m={m}"
            )));
        }
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub_v3_prefetch: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub_v3_prefetch: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_sub_v3_prefetch: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_sub_v3_prefetch",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// RDNA4 (`gfx12`) INT8 WMMA `m16n64` launcher shared by `Q4_K`, `Q5_K`, and `IQ4_XS`.
    pub fn launch_mmq_wmma_iu8_m16n64_named(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_y = (m as u32).div_ceil(16);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// RDNA4 INT8 WMMA `m16n64` launcher for the M-fastest grid order used by
    /// the register-direct family (Q6_K, Q3_K, IQ3_XXS, ...): `blockIdx.x` is
    /// the 16-row M tile and `blockIdx.y` the 64-column N tile, so consecutive
    /// CTAs share a weight tile in cache across M tiles. The generic
    /// [`Self::launch_mmq_wmma_iu8_m16n64_named`] is N-fastest and must not be
    /// used for these entries.
    pub fn launch_mmq_wmma_iu8_m16n64_mfirst_named(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let grid_dim = HipDim3::new((m as u32).div_ceil(16), (n as u32).div_ceil(64), 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Generic host launcher for any `grim_mmq_<tag>_wmma_<tm>x<tn>` entry of
    /// the MMQ engine: q8_1 activations, packed weights, f32 `[m, n]` output.
    /// Grid follows the kernel's own tile; thread count from `wmma_threads`.
    ///
    /// When [`Self::mmq_split_k_for_launch`] returns a factor > 1 the K range is
    /// split across `grid.z`, the kernel writes `splits` `[m, n]` f32 planes
    /// into a partials buffer, and `grim_split_k_reduction_f32` sums them into
    /// `out_storage` on the same stream (ascending, no atomics - deterministic).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mmq_wmma_for_ab(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        tile_m: usize,
        tile_n: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let threads = crate::kernels::mmq_rdna::wmma_threads(tile_m, tile_n);
        let grid_x = (n as u32).div_ceil(tile_n as u32);
        let grid_y = (m as u32).div_ceil(tile_m as u32);
        let splits = self.mmq_split_k_for_launch(
            kernel_name,
            grid_x as usize * grid_y as usize,
            k / 32,
            threads,
            m,
            n,
            out_storage,
        );
        // splits > 1: the kernel writes each split's plane into partials, then
        // the reduction sums them into the real output. A failed allocation
        // degrades to the unsplit launch instead of failing the matmul.
        let partials = if splits > 1 {
            let dtype = DType {
                arith: ArithType::F32,
                storage: grim_tensor::dtype::Storage::Native,
            };
            match RocmStorage::alloc_gpu(
                &Shape::new(vec![splits, m, n]),
                dtype,
                &self.allocator,
                self.ordinal(),
            ) {
                Ok(p) => Some(p),
                Err(e) => {
                    eprintln!(
                        "[mmq-splitk] {kernel_name}: partials alloc failed ({e}); running unsplit"
                    );
                    None
                }
            }
        } else {
            None
        };
        let splits = if partials.is_some() { splits } else { 1 };
        let c_ptr = match &partials {
            Some(p) => p.device_ptr.ok_or_else(|| {
                Error::Backend(format!("{kernel_name}: partials has no device ptr"))
            })?,
            None => out_ptr,
        };
        let grid_dim = HipDim3::new(grid_x, grid_y, splits as u32);
        let block_dim = HipDim3::new(threads, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = c_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let stream = self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        if let Some(partials) = &partials {
            self.launch_split_k_reduction(partials, out_storage, m, n, splits as u32)?;
        }
        Ok(stream)
    }

    /// Split-K factor for one MMQ WMMA launch.
    ///
    /// Always 1 for non-WMMA entries (the DP4A kernel has no split-K), for the
    /// residual-add entries - their epilogue adds `resid` per split, which the
    /// reduction would sum `splits` times - and while capturing a graph (the
    /// partials allocation and the extra reduction must not enter the graph).
    /// Otherwise it is [`crate::kernels::mmq_rdna::mmq_split_k_for`], pinned by
    /// `GRIM_MMQ_SPLITK=0|<n>` when set, then clamped so the `[splits, m, n]`
    /// f32 partials stay under 25% of the free VRAM (printed when it binds).
    fn mmq_split_k_for_launch(
        &self,
        entry: &str,
        grid_ctas: usize,
        k_blocks: usize,
        threads: u32,
        m: usize,
        n: usize,
        out_storage: &RocmStorage,
    ) -> usize {
        use crate::kernels::mmq_rdna;
        if !entry.contains("_wmma_")
            || entry.ends_with("_resid")
            || k_blocks == 0
            || out_storage.dtype.arith != ArithType::F32
            || self.is_capturing()
        {
            return 1;
        }
        let requested = match mmq_rdna::mmq_split_k_env_override() {
            Some(0) => return 1,
            Some(n) => n,
            None if !mmq_rdna::MMQ_SPLITK_AUTO_ENABLED => return 1,
            None => {
                let cu_count = crate::device::probe::active_cu_count(self.ordinal()) as usize;
                let blocks_per_cu = self
                    .kernel_max_blocks_per_cu(entry, threads)
                    .unwrap_or(1)
                    .max(1) as usize;
                mmq_rdna::mmq_split_k_for(grid_ctas, k_blocks, cu_count, blocks_per_cu)
            }
        };
        // One block per split is the useful floor: empty splits would only
        // cost a CTA and a reduction lane.
        let mut splits = requested.clamp(1, k_blocks);
        if splits > 1 {
            if let Some(free) = crate::free_device_memory(self.ordinal()) {
                let (clamped, changed) = mmq_rdna::mmq_split_k_vram_clamp(splits, m, n, free);
                if changed {
                    eprintln!(
                        "[mmq-splitk] {entry} m={m} n={n}: splits {splits} -> {clamped}: \
                         partials {} MB exceeds 1/{} of {} MB free VRAM",
                        (splits as u64) * (m as u64) * (n as u64) * 4 / 1_000_000,
                        mmq_rdna::MMQ_SPLITK_VRAM_DIVISOR,
                        free / 1_000_000
                    );
                    splits = clamped;
                }
            }
        }
        splits
    }

    /// LDS-tiled MMQ (TILE_M=16, TILE_N=64, TILE_K=256) for Q4_K x Q8_1 prefill (`m >= 8`).
    pub fn launch_mmq_q4k_q81_wmma_iu8_m16n64(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("mmq_q4k_q81_wmma_iu8_m16n64: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("mmq_q4k_q81_wmma_iu8_m16n64: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("mmq_q4k_q81_wmma_iu8_m16n64: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_y = (m as u32).div_ceil(16);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_mmq_q4k_q81_wmma_iu8_m16n64",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_mmq_q4k_q81_m16n64(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("mmq_q4k_q81_m16n64: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("mmq_q4k_q81_m16n64: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("mmq_q4k_q81_m16n64: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_y = (m as u32).div_ceil(16);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_mmq_q4k_q81_m16n64",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Q4_K dual-row weight reuse GEMV (R=2).
    /// Quad-row A/B: Q4_K GEMV with 4-row weight reuse (`grim_dot4_q4k_q81_gemv_rows_r4`).
    pub fn launch_dot4_q4k_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_rows_r4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_rows_r4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_rows_r4: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_rows_r4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_q4k_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q4k_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q4k_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// M7.2c: the RETAINED ORACLE for the Q6_K group hoist. Not on any
    /// dispatch path; only the parity gate launches it.
    pub fn launch_dot4_q6k_q81_gemv_ref_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_ref: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_q81_gemv_ref: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_q81_gemv_ref: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q6k_q81_gemv_ref",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-DOT: Q6_K x Q8_1 GEMV via V_DOT4_I32_IU8 (RDNA3/4).
    /// Public A/B wrapper around [`Self::launch_dot4_q6k_q81_gemv`] -- Q6_K (210 B / 256 weights).
    ///
    /// The dispatch gates this kernel to RDNA2 on a claim that was never
    /// tested, and the parity tests that could refute it are themselves
    /// gfx103x-gated. `dot4_q4k_arch_probe` needs the launcher reachable to
    /// settle the same question for this scheme. Adds no behaviour.
    pub fn launch_dot4_q6k_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q6k_q81_gemv_named(
            "grim_dot4_q6k_q81_gemv",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Q6_K GEMV dispatch for the MTP verify window. Public so the window
    /// parity tests can drive the real form selection (`GRIM_Q6K_HEAD_PATH`).
    pub fn launch_dot4_q6k_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let path = q6k_head_path();
        if m >= 2
            && m <= 8
            && k % 256 == 0
            && self.gpu_target.starts_with("gfx12")
            && matches!(
                path,
                Q6kHeadPath::Shared | Q6kHeadPath::Table | Q6kHeadPath::SharedArgmax
            )
        {
            // One launch for every row: the weight super-block is read and
            // decoded once and applied to all M activation rows, each row
            // keeping its own accumulator and reduction (the m=1 expression).
            // tests/mtp_window_kernel_parity.rs::
            // window_shared_rows_bitwise_equal_m1 is the admission gate.
            return self.launch_dot4_4row_u4_multi_for_ab(
                "grim_dot4_q6k_q81_gemv_4row_u4_multi",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m >= 1 && m <= 8 && k % 256 == 0 && self.gpu_target.starts_with("gfx12") {
            // Bitwise MTP window: run the SAME per-row kernel as m=1 with
            // grid.y = m, so each row is an independent CTA executing the
            // identical code. Reachable by default and whenever
            // GRIM_Q6K_HEAD_PATH=rowwise (or GRIM_MTP_WINDOW_MULTI=0).
            return self.launch_dot4_4row_u4_for_ab(
                "grim_dot4_q6k_q81_gemv_4row_u4",
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        // Small-M policy (T2): resettable; the policy min-m wins over the env.
        if m >= crate::device::compute::small_m_policy::rows_r4_min_m("GRIM_Q6K_ROWS_R2") {
            static Q6K_R4_V4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let q6k_r4_v4 = *Q6K_R4_V4.get_or_init(|| {
                !matches!(
                    std::env::var("GRIM_Q6K_R4_V4").as_deref(),
                    Ok("0" | "false" | "off")
                )
            });
            if q6k_r4_v4 {
                return self.launch_dot4_q6k_q81_gemv_rows_r4_v4(
                    act_q81,
                    b_storage,
                    out_storage,
                    m,
                    n,
                    k,
                );
            }
            return self.launch_dot4_q6k_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m == 2 && crate::device::compute::small_m_policy::rows_r2_min_m("GRIM_Q6K_ROWS_R2") <= 2
        {
            static Q6K_R2_V4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let q6k_r2_v4 = *Q6K_R2_V4.get_or_init(|| {
                !matches!(
                    std::env::var("GRIM_Q6K_R2_V4").as_deref(),
                    Ok("0" | "false" | "off")
                )
            });
            if q6k_r2_v4 {
                return self.launch_dot4_q6k_q81_gemv_rows_r2_v4(
                    act_q81,
                    b_storage,
                    out_storage,
                    m,
                    n,
                    k,
                );
            }
            return self.launch_dot4_q6k_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        if m == 1 {
            static Q6K_V4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let q6k_v4 = *Q6K_V4.get_or_init(|| {
                !matches!(
                    std::env::var("GRIM_Q6K_V4").as_deref(),
                    Ok("0" | "false" | "off")
                )
            });
            if q6k_v4 {
                return self.launch_dot4_q6k_q81_gemv_sub_v4(
                    act_q81,
                    b_storage,
                    out_storage,
                    m,
                    n,
                    k,
                );
            }
            return self.launch_dot4_q6k_q81_gemv_sub_v3_prefetch_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            );
        }
        static SUB_V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub_v2 = *SUB_V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q6K_SUB_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static SUB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sub = *SUB.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_Q6K_SUB").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        self.launch_dot4_q6k_q81_gemv_named(
            if sub && sub_v2 {
                "grim_dot4_q6k_q81_gemv_sub_v2"
            } else if sub {
                "grim_dot4_q6k_q81_gemv_sub"
            } else {
                "grim_dot4_q6k_q81_gemv"
            },
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Step 2.1 A/B: sub-block-per-lane Q6_K GEMV (`grim_dot4_q6k_q81_gemv_sub`).
    pub fn launch_dot4_q6k_q81_gemv_sub_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q6k_q81_gemv_named(
            "grim_dot4_q6k_q81_gemv_sub",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Step 2.2 (#1 + #2) A/B: sub-block-per-lane Q6_K GEMV v2 (`grim_dot4_q6k_q81_gemv_sub_v2`).
    pub fn launch_dot4_q6k_q81_gemv_sub_v2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q6k_q81_gemv_named(
            "grim_dot4_q6k_q81_gemv_sub_v2",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// Q6_K GEMV v3 with super-block software pipelining (prefetch).
    /// High-occupancy Q6_K M=1 GEMV (v4, 64 threads = 2 wave32s x 2 cols, ~36 VGPRs).
    pub fn launch_dot4_q6k_q81_gemv_sub_v4(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_sub_v4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_sub_v4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_sub_v4: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(64, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q6k_q81_gemv_sub_v4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_q6k_q81_gemv_sub_v3_prefetch_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_q6k_q81_gemv_named(
            "grim_dot4_q6k_q81_gemv_sub_v3_prefetch",
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// High-occupancy Q6_K M=2 GEMV v4 (64 threads = 2 wave32s x 2 cols x 2 rows).
    pub fn launch_dot4_q6k_q81_gemv_rows_r2_v4(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r2_v4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r2_v4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r2_v4: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(64, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q6k_q81_gemv_rows_r2_v4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Q6_K GEMV dual-row weight reuse (R=2).
    pub fn launch_dot4_q6k_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q6k_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Q6_K GEMV quad-row weight reuse (R=4, for M >= 3).
    /// High-occupancy Q6_K M>=3 GEMV v4 (64 threads = 2 wave32s x 2 cols x 4 rows).
    pub fn launch_dot4_q6k_q81_gemv_rows_r4_v4(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r4_v4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r4_v4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r4_v4: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(64, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q6k_q81_gemv_rows_r4_v4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_q6k_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r4: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_q81_gemv_rows_r4: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot4_q6k_q81_gemv_rows_r4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_dot4_q6k_q81_gemv_named(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_q81_gemv: act_q81 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_q81_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_q81_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// M7.2h: Q6_K dot4 GEMV with f32 activations — exact path for the LM head.
    ///
    /// Like launch_dot4_q6k_q81_gemv but reads f32 activations directly
    /// (no Q8_1 quantization). Not on any dispatch path; wired in via
    /// launch_dot4_q6k_f32act_gemv_for_ab.
    pub fn launch_dot4_q6k_f32act_gemv_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q6k_f32act_gemv: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_f32act_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot4_q6k_f32act_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        // BITWISE MTP WINDOW (default): the LM head is the token, so its M=2..8
        // rows must equal standalone M=1 calls bitwise (the multi arm rounds
        // differently - it pre-scales the sub-block scales). The multi arm is
        // opt-in: it saves ~5.5 ms/step at M=3..5 but is not bitwise.
        let window_multi = crate::device::compute::small_m_policy::mtp_window_mode()
            == grim_core::small_m::MtpWindowMode::Multi;
        if m >= 2 && m <= 8 && window_multi && k % 256 == 0 && self.gpu_target.starts_with("gfx12")
        {
            let grid_dim = HipDim3::new(grid_x, 1, 1);
            let block_dim = HipDim3::new(128, 1, 1);
            let (mut aptr, mut bptr, mut optr) = (a_ptr, b_ptr, out_ptr);
            let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
            return self.launch_compute_kernel(
                "grim_dot4_q6k_f32act_gemv_4row_multi",
                grid_dim,
                block_dim,
                &mut [
                    arg(&mut aptr),
                    arg(&mut bptr),
                    arg(&mut optr),
                    arg(&mut mm),
                    arg(&mut nn),
                    arg(&mut kk),
                ],
            );
        }
        // m=1 (the LM-head hot case): v2 stages one column at a time to cut
        // live VGPRs. Bit-identical math, so the default can flip once the A/B
        // shows a win.
        let v2 = matches!(
            std::env::var("GRIM_Q6K_F32ACT_V2").as_deref(),
            Ok("1" | "true" | "on")
        );
        let q6k_mrow = matches!(
            std::env::var("GRIM_Q6K_F32ACT_MROW").as_deref(),
            Ok("1" | "true" | "on")
        );
        let (kernel_name, grid_y) = if m >= 2 && m <= 8 && q6k_mrow && k % 256 == 0 {
            ("grim_dot4_q6k_f32act_gemv_mrow", (m as u32).div_ceil(4))
        } else if m <= 8 && !window_multi {
            // BITWISE window: the base kernel is row-independent
            // (row = blockIdx.y), so grid.y = m reproduces each row exactly as
            // a standalone M=1 call. The _r2/_r4 variants round differently.
            (
                if v2 {
                    "grim_dot4_q6k_f32act_gemv_v2"
                } else {
                    "grim_dot4_q6k_f32act_gemv"
                },
                m as u32,
            )
        } else if m >= 3 {
            ("grim_dot4_q6k_f32act_gemv_r4", (m as u32).div_ceil(4))
        } else if m == 2 {
            ("grim_dot4_q6k_f32act_gemv_r2", (m as u32).div_ceil(2))
        } else {
            (
                if v2 {
                    "grim_dot4_q6k_f32act_gemv_v2"
                } else {
                    "grim_dot4_q6k_f32act_gemv"
                },
                m as u32,
            )
        };
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-FP32-GEMV: custom FP32 matrix-vector multiply for the output
    /// projection (lm_head). Replaces rocBLAS which is pathologically slow at M=1.
    pub(crate) fn launch_fp32_gemv(
        &self,
        act: &dyn BackendStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static TILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tile = *TILE.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FP32_MM_TILE").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FP32_GEMV_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });

        // BITWISE MTP WINDOW (default): m=1..8 all run the m=1 kernel with
        // grid.y = m - each row is an independent CTA executing identical
        // code, so an M=2 row is bitwise equal to a standalone M=1 call
        // (tests/mtp_window_kernel_parity.rs requires exactly that for
        // lossless MTP). The wmma12/mm-tile arms below round differently
        // (measured max_diff 4.53e-6). GRIM_MTP_WINDOW_MULTI=1 restores them.
        let window_multi = crate::device::compute::small_m_policy::mtp_window_mode()
            == grim_core::small_m::MtpWindowMode::Multi;
        // m=1 ALWAYS keeps the dedicated 4-wave streaming GEMV (608 GB/s hot
        // path), whatever the window policy: the bitwise requirement is only
        // about M=2..8 vs 2x M=1. For m=2..8 the same kernel with grid.y=m is
        // bitwise by construction; GRIM_MTP_WINDOW_MULTI=1 trades that for the
        // faster multi-row arms.
        static FP32_ROWS_R4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fp32_rows_r4 = *FP32_ROWS_R4.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_FP32_ROWS_R4").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if m >= 2 && m <= 8 && !window_multi && fp32_rows_r4 && k % 4 == 0 {
            if let Some(act_rocm) = act.as_any().downcast_ref::<RocmStorage>() {
                return self.launch_fp32_gemv_4wave_rows_r4(act_rocm, weight, out, m, n, k);
            }
        }
        if m >= 1 && m <= 8 && (m == 1 || !window_multi) && k % 4 == 0 {
            if let Some(act_rocm) = act.as_any().downcast_ref::<RocmStorage>() {
                return self.launch_fp32_gemv_proto_for_ab(
                    "grim_fp32_gemv_4wave_1row",
                    1,
                    128,
                    act_rocm,
                    weight,
                    out,
                    m,
                    n,
                    k,
                );
            }
        }
        // RDNA4 (gfx12) 3x BF16 hi+lo emulated FP32 WMMA for M >= 8 (up to 2.33x faster than
        // fp32_mm_tile on cold DRAM, max_diff=4.53e-6).
        if m >= 8 && self.gpu_target.starts_with("gfx12") && k % 16 == 0 {
            if let Some(act_rocm) = act.as_any().downcast_ref::<RocmStorage>() {
                return self.launch_fp32_wmma12_bf16hilo_for_ab(act_rocm, weight, out, m, n, k);
            }
        }
        // 2D MM-Tile with 256-thread CTA + float4 vectorization for M in 2..8 (or non-gfx12)
        if tile && k % 4 == 0 {
            if let Some(act_rocm) = act.as_any().downcast_ref::<RocmStorage>() {
                return self.launch_fp32_mm_tile_for_ab(act_rocm, weight, out, m, n, k);
            }
        }

        self.launch_fp32_gemv_named(
            if v2 {
                "grim_fp32_gemv_v2"
            } else {
                "grim_fp32_gemv"
            },
            act,
            weight,
            out,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot4_4row_u4_multi_for_ab(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no ptr")))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: w has no ptr")))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no ptr")))?;
        // Single grid_y=1 launch: each wave reuses the loaded weight super-block across all M rows!
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), 1, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Exact rescoring of a candidate list. `cand_tok` is `[m, n_cand]` u32
    /// and `cand_val` `[m, n_cand]` f32 (in: ids, out: exact values). Each
    /// (row, candidate) runs one warp with the m=1 kernel's lane mapping and
    /// expression, so a reranked value is bitwise the m=1 GEMV's.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q6k_rerank_candidates_for_ab(
        &self,
        act_q81: &RocmStorage,
        weight: &RocmStorage,
        cand_tok: &RocmStorage,
        cand_val: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        n_cand: usize,
    ) -> Result<()> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("rerank: act_q81 has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("rerank: w has no ptr".into()))?;
        let t_ptr = cand_tok
            .device_ptr
            .ok_or_else(|| Error::Backend("rerank: cand_tok has no ptr".into()))?;
        let v_ptr = cand_val
            .device_ptr
            .ok_or_else(|| Error::Backend("rerank: cand_val has no ptr".into()))?;
        let (mut ap, mut wp, mut tp, mut vp) = (a_ptr, w_ptr, t_ptr, v_ptr);
        let (mut mm, mut nn, mut kk, mut nc) = (m as i32, n as i32, k as i32, n_cand as i32);
        self.launch_compute_kernel(
            "grim_q6k_rerank_candidates",
            HipDim3::new((m * n_cand) as u32, 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut tp),
                arg(&mut vp),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut nc),
            ],
        )?;
        Ok(())
    }

    /// Q6_K head monotone-bound pass (bakeoff T2): writes (lower, upper) per
    /// (row, column) into `out` ([M][N][2] f32). Same grid/block as the head
    /// GEMV (4 columns per 128-thread block).
    pub fn launch_q6k_head_bounds_for_ab(
        &self,
        act_q81: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        mut_ctl: usize,
    ) -> Result<()> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("bounds: act_q81 has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("bounds: w has no ptr".into()))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("bounds: out has no ptr".into()))?;
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk, mut mc) = (m as i32, n as i32, k as i32, mut_ctl as i32);
        self.launch_compute_kernel(
            "grim_q6k_head_bounds",
            HipDim3::new((n as u32).div_ceil(4), 1, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut mc),
            ],
        )?;
        Ok(())
    }

    /// Q6_K shared-read head plus the fused candidate merge (the head
    /// emission chain). `cand` is `[m, ceil(n/4)]` float2 scratch,
    /// `best_val`/`best_tok` are `[m]`; after the call `best_tok` holds each
    /// row's argmax token id (ties keep the lower id) and `best_val` its value.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q6k_head_argmax_for_ab(
        &self,
        act_q81: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        cand: &RocmStorage,
        best_val: &RocmStorage,
        best_tok: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let n_blocks = n.div_ceil(4);
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("head argmax: act_q81 has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("head argmax: w has no ptr".into()))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("head argmax: out has no ptr".into()))?;
        let c_ptr = cand
            .device_ptr
            .ok_or_else(|| Error::Backend("head argmax: cand has no ptr".into()))?;
        let v_ptr = best_val
            .device_ptr
            .ok_or_else(|| Error::Backend("head argmax: best_val has no ptr".into()))?;
        let t_ptr = best_tok
            .device_ptr
            .ok_or_else(|| Error::Backend("head argmax: best_tok has no ptr".into()))?;
        {
            let (mut ap, mut wp, mut op, mut cp) = (a_ptr, w_ptr, o_ptr, c_ptr);
            let (mut mm, mut nn, mut kk, mut nb) = (m as i32, n as i32, k as i32, n_blocks as i32);
            self.launch_compute_kernel(
                "grim_q6k_head_shared_argmax",
                HipDim3::new(n_blocks as u32, 1, 1),
                HipDim3::new(128, 1, 1),
                &mut [
                    arg(&mut ap),
                    arg(&mut wp),
                    arg(&mut op),
                    arg(&mut cp),
                    arg(&mut mm),
                    arg(&mut nn),
                    arg(&mut kk),
                    arg(&mut nb),
                ],
            )?;
        }
        let (mut cp, mut vp, mut tp) = (c_ptr, v_ptr, t_ptr);
        let mut nb = n_blocks as i32;
        self.launch_compute_kernel(
            "grim_head_argmax_merge",
            HipDim3::new(m as u32, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [arg(&mut cp), arg(&mut vp), arg(&mut tp), arg(&mut nb)],
        )?;
        Ok(())
    }

    pub fn launch_dot4_4row_u4_for_ab(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no ptr")))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: w has no ptr")))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no ptr")))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_dot4_4wave_1row_for_ab(
        &self,
        kernel_name: &str,
        act_q81: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no ptr")))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: w has no ptr")))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no ptr")))?;
        let grid_dim = HipDim3::new(n as u32, m as u32, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_fp32_gemv_4wave_rows_r4(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4: act has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4: w has no ptr".into()))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4: out has no ptr".into()))?;
        let grid_dim = HipDim3::new(n as u32, (m as u32).div_ceil(4), 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_fp32_gemv_4wave_rows_r4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fp32_gemv_4wave_rows_r4_pair(
        &self,
        act: &dyn BackendStorage,
        weight0: &dyn BackendStorage,
        weight1: &dyn BackendStorage,
        out0: &RocmStorage,
        out1: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr()
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4_pair: act has no ptr".into()))?;
        let w0_ptr = weight0
            .device_ptr()
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4_pair: w0 has no ptr".into()))?;
        let w1_ptr = weight1
            .device_ptr()
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4_pair: w1 has no ptr".into()))?;
        let o0_ptr = out0
            .device_ptr
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4_pair: out0 has no ptr".into()))?;
        let o1_ptr = out1
            .device_ptr
            .ok_or_else(|| Error::Backend("grim_fp32_gemv_4wave_rows_r4_pair: out1 has no ptr".into()))?;
        let grid_dim = HipDim3::new(n as u32, (m as u32).div_ceil(4), 2);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut w0p, mut w1p, mut o0p, mut o1p) = (a_ptr, w0_ptr, w1_ptr, o0_ptr, o1_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_fp32_gemv_4wave_rows_r4_pair",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut w0p),
                arg(&mut w1p),
                arg(&mut o0p),
                arg(&mut o1p),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_fp32_gemv_proto_for_ab(
        &self,
        kernel_name: &str,
        rows_per_cta: u32,
        threads_per_cta: u32,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act has no ptr")))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: w has no ptr")))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no ptr")))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(rows_per_cta), m as u32, 1);
        let block_dim = HipDim3::new(threads_per_cta, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Bitwise MTP-window multi-row FP32 GEMV: 4 activation rows per CTA,
    /// streaming each weight row once. Grid = (N, ceil(M/4)), block = 128.
    pub fn launch_fp32_gemv_4wave_4rows_mtp(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv_4wave_4rows_mtp: act has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv_4wave_4rows_mtp: weight has no ptr".into()))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv_4wave_4rows_mtp: out has no ptr".into()))?;
        let grid_dim = HipDim3::new(n as u32, m.div_ceil(4) as u32, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_fp32_gemv_4wave_4rows_mtp",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_fp32_gemv_nt4_m1_for_ab(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv_nt4_m1: act has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv_nt4_m1: w has no ptr".into()))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv_nt4_m1: out has no ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), m as u32, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_fp32_gemv_nt4_m1",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_fp32_wmma12_bf16hilo_for_ab(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_wmma12_bf16hilo: act has no ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_wmma12_bf16hilo: w has no ptr".into()))?;
        let o_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_wmma12_bf16hilo: out has no ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(64), (m as u32).div_ceil(16), 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let (mut ap, mut wp, mut op) = (a_ptr, w_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_fp32_wmma12_bf16hilo_m16n64",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut wp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_fp32_gemv_v1_for_ab(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fp32_gemv_named("grim_fp32_gemv", act, weight, out, m, n, k)
    }

    pub fn launch_fp32_gemv_v2_for_ab(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fp32_gemv_named("grim_fp32_gemv_v2", act, weight, out, m, n, k)
    }

    /// 2D CTA-tiled MM / GEMV variant based on Charon/Scythe architectural lessons.
    pub fn launch_fp32_mm_tile_for_ab(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr()
            .ok_or_else(|| Error::Backend("fp32_mm_tile: act has no device ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_mm_tile: weight has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_mm_tile: out has no device ptr".into()))?;
        if m <= 32 && n <= 256 {
            let grid_dim = HipDim3::new(n as u32, m as u32, 1);
            let block_dim = HipDim3::new(256, 1, 1);
            let mut aptr = a_ptr;
            let mut wptr = w_ptr;
            let mut optr = out_ptr;
            let mut mm = m as i32;
            let mut nn = n as i32;
            let mut kk = k as i32;
            return self.launch_compute_kernel(
                "grim_fp32_gemv_row_per_cta",
                grid_dim,
                block_dim,
                &mut [
                    arg(&mut aptr),
                    arg(&mut wptr),
                    arg(&mut optr),
                    arg(&mut mm),
                    arg(&mut nn),
                    arg(&mut kk),
                ],
            );
        }
        let grid_x = (n as u32).div_ceil(64);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut wptr = w_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_fp32_mm_tile",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Step 1: Launch Split-K + Cooperative LDS Activation Caching FP32 MM-tile.
    pub fn launch_fp32_mm_splitk_lds_for_ab(
        &self,
        act: &RocmStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        split_k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr()
            .ok_or_else(|| Error::Backend("fp32_mm_splitk_lds: act has no device ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_mm_splitk_lds: weight has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_mm_splitk_lds: out has no device ptr".into()))?;

        if split_k > 1 {
            crate::check_hip("fp32_mm_splitk hipMemset(output, 0)", unsafe {
                crate::device::handles::hipMemsetAsync(
                    out_ptr as *mut c_void,
                    0,
                    out.bytes(),
                    self.active_stream(),
                )
            })?;
        }

        let grid_x = (n as u32).div_ceil(64);
        let grid_dim = HipDim3::new(grid_x, m as u32, split_k as u32);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut wptr = w_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut sk = split_k as i32;
        self.launch_compute_kernel(
            "grim_fp32_mm_splitk_lds",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut sk),
            ],
        )
    }

    /// Step 2: Fused Gate-Up GEMV + SwiGLU in-register epilogue launch.
    pub fn launch_fp32_gate_up_silu_mm_tile_for_ab(
        &self,
        act: &RocmStorage,
        gate_w: &RocmStorage,
        up_w: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr()
            .ok_or_else(|| Error::Backend("fp32_gate_up: act has no device ptr".into()))?;
        let gw_ptr = gate_w
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gate_up: gate_w has no device ptr".into()))?;
        let uw_ptr = up_w
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gate_up: up_w has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gate_up: out has no device ptr".into()))?;

        let grid_x = (n as u32).div_ceil(64);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut gwptr = gw_ptr;
        let mut uwptr = uw_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_fp32_gate_up_silu_mm_tile",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut gwptr),
                arg(&mut uwptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_fp32_gemv_named(
        &self,
        kernel_name: &str,
        act: &dyn BackendStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act
            .device_ptr()
            .ok_or_else(|| Error::Backend("fp32_gemv: act has no device ptr".into()))?;
        let w_ptr = weight
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv: weight has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("fp32_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut wptr = w_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut wptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// twinkie-zombieland P1: launch dedicated F32 M=1 GEMV into pool slot.
    pub fn launch_f32_gemv_into(
        &self,
        act: &dyn BackendStorage,
        weight: &RocmStorage,
        out: &RocmStorage,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // m = batch rows of `act` (shape [m, k]); out is [m, n].
        let m = act.shape().elem_count() / k.max(1);
        self.launch_fp32_gemv(act, weight, out, m.max(1), n, k)
    }

    /// Phase 4.5b: Launch grim_quantize_u4_group128 activation quantizer (RDNA4 gfx1200/gfx1201).
    pub fn launch_quantize_u4_group128(
        &self,
        src: &RocmStorage,
        dst_codes: &RocmStorage,
        dst_scales: &RocmStorage,
        dst_sums: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let src_ptr = src
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_u4_group128: src has no device ptr".into()))?;
        let dst_codes_ptr = dst_codes.device_ptr.ok_or_else(|| {
            Error::Backend("quantize_u4_group128: dst_codes has no device ptr".into())
        })?;
        let dst_scales_ptr = dst_scales.device_ptr.ok_or_else(|| {
            Error::Backend("quantize_u4_group128: dst_scales has no device ptr".into())
        })?;
        let dst_sums_ptr = dst_sums.device_ptr.ok_or_else(|| {
            Error::Backend("quantize_u4_group128: dst_sums has no device ptr".into())
        })?;

        if k % 128 != 0 {
            return Err(Error::Backend(format!(
                "quantize_u4_group128: K={k} must be a multiple of 128"
            )));
        }
        let n_groups = k / 128;
        let total_blocks = (n_groups * m) as u32;
        let grid_dim = HipDim3::new(total_blocks, 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut sptr = src_ptr;
        let mut dc_ptr = dst_codes_ptr;
        let mut ds_ptr = dst_scales_ptr;
        let mut dsum_ptr = dst_sums_ptr;
        let mut kk = k as i32;
        let mut mm = m as i32;
        self.launch_compute_kernel(
            "grim_quantize_u4_group128",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut sptr),
                arg(&mut dc_ptr),
                arg(&mut ds_ptr),
                arg(&mut dsum_ptr),
                arg(&mut kk),
                arg(&mut mm),
            ],
        )
    }

    /// Phase 4.5b: W4A4 sudot8 GEMV via V_DOT8_I32_IU4 (RDNA4 gfx1200/gfx1201).
    pub fn launch_dot8_w4a4_gemv(
        &self,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // WhiteCrowX (WMMA IU4) A/B arm. Opt-in only: GRIM_WHITECROW_X=1
        // selects it from the measured crossover upward (X beats every dot8
        // arm from M=8 on at gfx1201 for both N widths and loses at M<=4).
        // The default route below is unchanged.
        if m >= 8
            && self.gpu_target.starts_with("gfx12")
            && std::env::var("GRIM_WHITECROW_X").as_deref() == Ok("1")
        {
            return self.launch_whitecrow_x_for_ab(
                a_codes,
                a_scales,
                a_sums,
                b_qweight,
                b_scales,
                b_zeros,
                out_storage,
                m,
                n,
                k,
            );
        }

        // Small-M policy (T2): resettable; the policy min-m wins over the env.
        if m >= crate::device::compute::small_m_policy::rows_r2_min_m("GRIM_WHITECROW_ROWS_R2") {
            // Measured 2026-12-17 (medians of 5 runs, ~45 MB working set,
            // min-of-samples per run): at M=3/4 the four-row arm beats both
            // rows_r2 and v5 on both cards - gfx1201 rows_r4 1.68x/1.73x vs
            // rows_r2 1.47x/1.54x; gfx1200 rows_r4 2.68x/3.19x vs 1.48x/1.96x.
            // The window is capped at M=4: M>=5 has no measurement yet.
            if m <= 4
                && m >= crate::device::compute::small_m_policy::rows_r4_min_m(
                    "GRIM_WHITECROW_ROWS_R4",
                )
            {
                return self.launch_dot8_w4a4_gemv_rows_proto_for_ab(
                    4,
                    a_codes,
                    a_scales,
                    a_sums,
                    b_qweight,
                    b_scales,
                    b_zeros,
                    out_storage,
                    m,
                    n,
                    k,
                );
            }
            return self.launch_dot8_w4a4_gemv_rows_r2_for_ab(
                a_codes,
                a_scales,
                a_sums,
                b_qweight,
                b_scales,
                b_zeros,
                out_storage,
                m,
                n,
                k,
            );
        }

        // v5 is the SHIPPED kernel (bit-identical to v1, predicated tail);
        // v1 remains the in-tree reference.
        self.launch_dot8_w4a4_gemv_named(
            "grim_dot8_w4a4_gemv_v5",
            a_codes,
            a_scales,
            a_sums,
            b_qweight,
            b_scales,
            b_zeros,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot8_w4a4_gemv_v1_for_ab(
        &self,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot8_w4a4_gemv_named(
            "grim_dot8_w4a4_gemv",
            a_codes,
            a_scales,
            a_sums,
            b_qweight,
            b_scales,
            b_zeros,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// v5 A/B launcher: `grim_dot8_w4a4_gemv_v5` (v3 layout + predicated tail).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot8_w4a4_gemv_v5_for_ab(
        &self,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot8_w4a4_gemv_named(
            "grim_dot8_w4a4_gemv_v5",
            a_codes,
            a_scales,
            a_sums,
            b_qweight,
            b_scales,
            b_zeros,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// WhiteCrow Multi-Row (R=2) sudot8 GEMV (`grim_dot8_w4a4_gemv_rows_r2`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot8_w4a4_gemv_rows_r2_for_ab(
        &self,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_c = a_codes
            .device_ptr
            .ok_or_else(|| Error::Backend("a_codes has no dev ptr".into()))?;
        let a_s = a_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("a_scales has no dev ptr".into()))?;
        let a_sum = a_sums
            .device_ptr
            .ok_or_else(|| Error::Backend("a_sums has no dev ptr".into()))?;
        let b_qw = b_qweight
            .device_ptr
            .ok_or_else(|| Error::Backend("b_qweight has no dev ptr".into()))?;
        let b_sc = b_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("b_scales has no dev ptr".into()))?;
        let b_zr = b_zeros
            .device_ptr
            .ok_or_else(|| Error::Backend("b_zeros has no dev ptr".into()))?;
        let optr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("out has no dev ptr".into()))?;

        let grid_x = (n as u32).div_ceil(16);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut a_c_ = a_c;
        let mut a_s_ = a_s;
        let mut a_sum_ = a_sum;
        let mut b_qw_ = b_qw;
        let mut b_sc_ = b_sc;
        let mut b_zr_ = b_zr;
        let mut optr_ = optr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        crate::device::compute::kernel_infra::record_kernel_route("grim_dot8_w4a4_gemv");
        self.launch_compute_kernel(
            "grim_dot8_w4a4_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_c_),
                arg(&mut a_s_),
                arg(&mut a_sum_),
                arg(&mut b_qw_),
                arg(&mut b_sc_),
                arg(&mut b_zr_),
                arg(&mut optr_),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Prototype multi-row u4-lane launcher (quest Q9): `rows` in {2,4,8}    /// selects `grim_dot8_w4a4_gemv_rows_r{2,4,8}`, grid.y = ceil(M/rows).
    /// rows=2 is the shipped kernel, reachable here so the r-space is driven
    /// through one code path.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dot8_w4a4_gemv_rows_proto_for_ab(
        &self,
        rows: usize,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let entry = match rows {
            2 => "grim_dot8_w4a4_gemv_rows_r2",
            4 => "grim_dot8_w4a4_gemv_rows_r4",
            8 => "grim_dot8_w4a4_gemv_rows_r8",
            other => {
                return Err(Error::Backend(format!(
                    "u4 rows prototype: rows={other} not in {{2,4,8}}"
                )));
            }
        };
        let a_c = a_codes
            .device_ptr
            .ok_or_else(|| Error::Backend("a_codes has no dev ptr".into()))?;
        let a_s = a_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("a_scales has no dev ptr".into()))?;
        let a_sum = a_sums
            .device_ptr
            .ok_or_else(|| Error::Backend("a_sums has no dev ptr".into()))?;
        let b_qw = b_qweight
            .device_ptr
            .ok_or_else(|| Error::Backend("b_qweight has no dev ptr".into()))?;
        let b_sc = b_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("b_scales has no dev ptr".into()))?;
        let b_zr = b_zeros
            .device_ptr
            .ok_or_else(|| Error::Backend("b_zeros has no dev ptr".into()))?;
        let optr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("out has no dev ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(16), (m as u32).div_ceil(rows as u32), 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut a_c_ = a_c;
        let mut a_s_ = a_s;
        let mut a_sum_ = a_sum;
        let mut b_qw_ = b_qw;
        let mut b_sc_ = b_sc;
        let mut b_zr_ = b_zr;
        let mut optr_ = optr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route(entry);
        self.launch_compute_kernel(
            entry,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_c_),
                arg(&mut a_s_),
                arg(&mut a_sum_),
                arg(&mut b_qw_),
                arg(&mut b_sc_),
                arg(&mut b_zr_),
                arg(&mut optr_),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// WhiteCrowX A/B launcher (`grim_whitecrow_x_gemv`, WMMA IU4 arm).
    /// grid = (N/(16*NIN) tiles, ceil(M/(nwaves*16*R)) row bands), 128 threads
    /// = 4 waves below M=128, 256 above. `GRIM_WCX_TILE` picks the (NIN, R)
    /// variant: `r2` (4,2), `n8` (8,1), `r4` (2,4); default (4,1).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_whitecrow_x_for_ab(
        &self,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 128 != 0 {
            return Err(Error::Backend(format!(
                "whitecrow_x_gemv: K={k} must be a multiple of 128 (one WhiteCrow group)"
            )));
        }
        let (kernel, nin, rows) = match std::env::var("GRIM_WCX_TILE").as_deref() {
            Ok("r2") => ("grim_whitecrow_x_gemv_r2", 4usize, 2usize),
            Ok("n8") => ("grim_whitecrow_x_gemv_n8", 8, 1),
            Ok("r4") => ("grim_whitecrow_x_gemv_r4", 2, 4),
            _ => ("grim_whitecrow_x_gemv", 4, 1),
        };
        let a_c = a_codes
            .device_ptr
            .ok_or_else(|| Error::Backend("a_codes has no dev ptr".into()))?;
        let a_s = a_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("a_scales has no dev ptr".into()))?;
        let a_sum = a_sums
            .device_ptr
            .ok_or_else(|| Error::Backend("a_sums has no dev ptr".into()))?;
        let b_qw = b_qweight
            .device_ptr
            .ok_or_else(|| Error::Backend("b_qweight has no dev ptr".into()))?;
        let b_sc = b_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("b_scales has no dev ptr".into()))?;
        let b_zr = b_zeros
            .device_ptr
            .ok_or_else(|| Error::Backend("b_zeros has no dev ptr".into()))?;
        let optr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("out has no dev ptr".into()))?;
        let grid_dim = if m >= 128 {
            HipDim3::new(
                (n as u32).div_ceil((16 * nin) as u32),
                (m as u32).div_ceil((8 * 16 * rows) as u32),
                1,
            )
        } else if m >= 64 {
            HipDim3::new(
                (n as u32).div_ceil((16 * nin) as u32),
                (m as u32).div_ceil((4 * 16 * rows) as u32),
                1,
            )
        } else {
            HipDim3::new((n as u32).div_ceil(64), (m as u32).div_ceil(16), 1)
        };
        let block_dim = HipDim3::new(if m >= 128 { 256 } else { 128 }, 1, 1);
        let mut a_c_ = a_c;
        let mut a_s_ = a_s;
        let mut a_sum_ = a_sum;
        let mut b_qw_ = b_qw;
        let mut b_sc_ = b_sc;
        let mut b_zr_ = b_zr;
        let mut optr_ = optr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route(kernel);
        self.launch_compute_kernel(
            kernel,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_c_),
                arg(&mut a_s_),
                arg(&mut a_sum_),
                arg(&mut b_qw_),
                arg(&mut b_sc_),
                arg(&mut b_zr_),
                arg(&mut optr_),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Harness probe: empty kernel (launch+sync floor). See
    /// grim_empty_probe in kernels/dot_gemv.rs.
    pub fn launch_empty_probe(&self) -> Result<()> {
        self.launch_compute_kernel(
            "grim_empty_probe",
            HipDim3::new(1, 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [],
        )?;
        Ok(())
    }

    /// Harness probe: read-only DRAM streaming ceiling over `words` u32 of
    /// `src` (4 x uint4 per thread, coalesced). See grim_stream_read_probe.
    pub fn launch_stream_read_probe(
        &self,
        src: &RocmStorage,
        out: &RocmStorage,
        words: usize,
    ) -> Result<()> {
        let src_ptr = src
            .device_ptr
            .ok_or_else(|| Error::Backend("stream_read_probe: src has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("stream_read_probe: out has no device ptr".into()))?;
        let mut sp = src_ptr;
        let mut op = out_ptr;
        let mut w = words as i64;
        let threads: u32 = 256;
        let blocks = (words as u64).div_ceil((threads * 16) as u64) as u32;
        self.launch_compute_kernel(
            "grim_stream_read_probe",
            HipDim3::new(blocks, 1, 1),
            HipDim3::new(threads, 1, 1),
            &mut [arg(&mut sp), arg(&mut op), arg(&mut w)],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dot8_w4a4_gemv_named(
        &self,
        kernel: &str,
        a_codes: &RocmStorage,
        a_scales: &RocmStorage,
        a_sums: &RocmStorage,
        b_qweight: &RocmStorage,
        b_scales: &RocmStorage,
        b_zeros: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_codes_ptr = a_codes
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: a_codes has no device ptr".into()))?;
        let a_scales_ptr = a_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: a_scales has no device ptr".into()))?;
        let a_sums_ptr = a_sums
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: a_sums has no device ptr".into()))?;
        let b_qw_ptr = b_qweight
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: b_qweight has no device ptr".into()))?;
        let b_sc_ptr = b_scales
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: b_scales has no device ptr".into()))?;
        let b_zr_ptr = b_zeros
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: b_zeros has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot8_w4a4_gemv: out has no device ptr".into()))?;

        if k % 128 != 0 {
            return Err(Error::Backend(format!(
                "dot8_w4a4_gemv: K={k} must be divisible by 128"
            )));
        }

        let grid_x = if kernel == "grim_dot8_w4a4_gemv_v5" {
            (n as u32).div_ceil(16)
        } else {
            (n as u32).div_ceil(4)
        };
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = if kernel == "grim_dot8_w4a4_gemv_v5" {
            HipDim3::new(128, 1, 1)
        } else {
            HipDim3::new(32, 1, 1)
        };

        let mut a_c = a_codes_ptr;
        let mut a_s = a_scales_ptr;
        let mut a_sum = a_sums_ptr;
        let mut b_qw = b_qw_ptr;
        let mut b_sc = b_sc_ptr;
        let mut b_zr = b_zr_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        if kernel.starts_with("grim_dot8_w4a4_gemv_v") {
            crate::device::compute::kernel_infra::record_kernel_route("grim_dot8_w4a4_gemv");
        }
        self.launch_compute_kernel(
            kernel,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_c),
                arg(&mut a_s),
                arg(&mut a_sum),
                arg(&mut b_qw),
                arg(&mut b_sc),
                arg(&mut b_zr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-DOT: Q8_0 GEMV via `V_DOT2_F32_f16` at M=1 (RDNA3/4).
    /// utilization vs WMMA's 1/16 at m=1. Requires K % 32 == 0 (Q8_0 layout).
    /// Activations arrive as packed fp16 (exact same precision as the WMMA
    /// path's internal cast); dot4_i32_i8 is UNSIGNED-only on gfx12, so the
    /// signed fp16 dot is the vector-dot primitive for Q8_0 codes.
    pub(crate) fn launch_dot2_q80_gemv(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_f16
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_q80_gemv: act_f16 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_q80_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_q80_gemv: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n as u32, 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot2_q80_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// TreePie (WS-A A6) 5.0 bpw GEMV at M=1 over `V_DOT2_F32_F16`.
    ///
    /// B is the packed TreePie layout -- N columns, each `ceil(K/32)` groups of
    /// 5 i32 (4 payload words + 1 sign plane) -- and is decoded in-register, so
    /// no dequantized copy of B is uploaded. Activations arrive as packed f16,
    /// the same precision the WMMA path casts to, and the two decoded halves
    /// feed the dot2 operand word directly, so the decode is bit-exact rather
    /// than tolerance-checked.
    ///
    /// Requires K % 32 == 0: the 5.0 bpw claim only holds at 32-value
    /// granularity, and a ragged tail would silently overstate the density.
    /// ScrubJay (WS-B B6) activation quantizer: f32 activations -> the five
    /// ScrubJay B-planes, so the decode GEMV can consume them.
    ///
    /// Mirrors [`Self::launch_quantize_u4_group128`]'s shape (max-reduce, then
    /// codebook assignment, then write) but per 8-value ScrubJay block rather
    /// than per 128-value group, since each block carries its own selector and
    /// E4M3 scale.
    ///
    /// Requires K % 128 == 0: one launch group is one wave of 32 lanes x 4
    /// values, and a group is 16 whole ScrubJay blocks.
    pub fn launch_scrub_jay_quantize_u8(
        &self,
        src: &RocmStorage,
        idx: &RocmStorage,
        sel: &RocmStorage,
        scl: &RocmStorage,
        sgn: &RocmStorage,
        k: usize,
        n_rows: usize,
    ) -> Result<*mut c_void> {
        if k % 128 != 0 {
            return Err(Error::Backend(format!(
                "scrub_jay_quantize_u8: K={k} must be a multiple of 128 (one wave x 4 values)"
            )));
        }
        let n_groups = (k / 128) * n_rows;
        let grid_dim = HipDim3::new(n_groups as u32, 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        fn p(t: &RocmStorage, what: &str) -> Result<u64> {
            t.device_ptr.ok_or_else(|| {
                Error::Backend(format!("scrub_jay_quantize_u8: {what} has no device ptr"))
            })
        }
        let mut srcp = p(src, "src")?;
        let mut idxp = p(idx, "idx")?;
        let mut selp = p(sel, "sel")?;
        let mut sclr = p(scl, "scl")?;
        let mut sgnp = p(sgn, "sgn")?;
        let mut kk = k as i32;
        let mut nr = n_rows as i32;
        self.launch_compute_kernel(
            "grim_scrub_jay_quantize_u8",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut srcp),
                arg(&mut idxp),
                arg(&mut selp),
                arg(&mut sclr),
                arg(&mut sgnp),
                arg(&mut kk),
                arg(&mut nr),
            ],
        )
    }

    pub fn launch_tree_pie_gemv(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V10: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v10 = *V10.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_TREE_PIE_V10").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_TREE_PIE_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if v10 && v2 {
            self.launch_tree_pie_gemv_v10_for_ab(act_f16, b_storage, out_storage, n, k)
        } else if v2 {
            self.launch_tree_pie_gemv_v2_for_ab(act_f16, b_storage, out_storage, n, k)
        } else {
            self.launch_tree_pie_gemv_v1_for_ab(act_f16, b_storage, out_storage, n, k)
        }
    }

    pub fn launch_tree_pie_gemv_v1_for_ab(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "tree_pie_gemv: K={k} must be a multiple of 32 (TreePie packs 32 values per 5 words)"
            )));
        }
        if n == 0 {
            return Err(Error::Backend("tree_pie_gemv: N must be > 0".into()));
        }
        let a_ptr = act_f16
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: act_f16 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n as u32, 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_tree_pie_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_tree_pie_gemv_v2_for_ab(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "tree_pie_gemv: K={k} must be a multiple of 32 (TreePie packs 32 values per 5 words)"
            )));
        }
        if n == 0 {
            return Err(Error::Backend("tree_pie_gemv: N must be > 0".into()));
        }
        let a_ptr = act_f16
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: act_f16 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_tree_pie_gemv");
        self.launch_compute_kernel(
            "grim_tree_pie_gemv_v2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// TreePie prefill GEMM for `M > 1`: `TP_M_TILE` rows of A per block, sharing
    /// one B decode across them.
    ///
    /// Same B layout and the same decode as [`Self::launch_tree_pie_gemv`], so the
    /// two cannot disagree about the format; only the accumulator count differs.
    /// `K % 32 == 0` is required for the same reason it is on the GEMV path: the
    /// 5.0 bpw claim only holds at 32-value granularity.
    pub fn launch_tree_pie_gemm(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_TREE_PIE_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if v2 {
            self.launch_tree_pie_gemm_v2_for_ab(act_f16, b_storage, out_storage, m, n, k)
        } else {
            self.launch_tree_pie_gemm_v1_for_ab(act_f16, b_storage, out_storage, m, n, k)
        }
    }

    pub fn launch_tree_pie_gemm_v1_for_ab(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_tree_pie_gemm_named(
            "grim_tree_pie_gemm",
            1,
            act_f16,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_tree_pie_gemm_v2_for_ab(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_tree_pie_gemm_named(
            "grim_tree_pie_gemm_v2",
            4,
            act_f16,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_tree_pie_gemv_v10_for_ab(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "tree_pie_gemv: K={k} must be a multiple of 32 (TreePie packs 32 values per 5 words)"
            )));
        }
        if n == 0 {
            return Err(Error::Backend("tree_pie_gemv: N must be > 0".into()));
        }
        let a_ptr = act_f16
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: act_f16 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemv: out has no device ptr".into()))?;
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_tree_pie_gemv");
        self.launch_compute_kernel(
            "grim_tree_pie_gemv_v10",
            HipDim3::new(n.div_ceil(16) as u32, 1, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_tree_pie_gemm_v10_for_ab(
        &self,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_f16
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemm: act_f16 has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemm: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemm: out has no device ptr".into()))?;
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_tree_pie_gemm_v10",
            HipDim3::new(n.div_ceil(4) as u32, m.div_ceil(8) as u32, 1),
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    fn launch_tree_pie_gemm_named(
        &self,
        kernel_name: &str,
        cols_per_block: usize,
        act_f16: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "tree_pie_gemm: K={k} must be a multiple of 32 (TreePie packs 32 values per 5 words)"
            )));
        }
        if m == 0 || n == 0 {
            return Err(Error::Backend(
                "tree_pie_gemm: m and n must be non-zero".to_string(),
            ));
        }
        const TP_M_TILE: usize = 8;
        let b_ptr = b_storage
            .device_ptr_u64()
            .ok_or_else(|| Error::Backend("tree_pie_gemm: b has no device ptr".into()))?
            as u64;
        let b_ptr = b_ptr as *mut c_void;
        let a_ptr = act_f16.device_ptr.ok_or_else(|| {
            Error::Backend("tree_pie_gemm: activations have no device ptr".into())
        })?;
        let o_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_pie_gemm: out has no device ptr".into()))?;

        let (mut ap, mut bp, mut op) = (a_ptr, b_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        let grid_x = n.div_ceil(cols_per_block) as u32;
        let tiles = m.div_ceil(TP_M_TILE).max(1) as u32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_tree_pie_gemm");
        self.launch_compute_kernel(
            kernel_name,
            HipDim3::new(grid_x, tiles, 1),
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut ap),
                arg(&mut bp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// ScrubJay (WS-B B6) 5.5 bpw fused dequant + GEMV at M=1.
    ///
    /// B stays in its packed form in VRAM (5.5 bpw) and the codebook lookup plus
    /// scale/sign reconstruction happens in-register, so no dequantized copy is
    /// uploaded. The frozen 16x16 codebook is compiled into the kernel.
    ///
    /// The five B planes are separate arrays (struct-of-arrays) rather than one
    /// interleaved blob: the selector, sign mask and scale are per-block and
    /// read once per 8 values, while the index is per-value, so AoS would make
    /// the hot per-value load stride 12 bytes instead of 1.
    ///
    /// Requires K % 8 == 0 (the ScrubJay block granularity).
    pub fn launch_scrub_jay_gemv(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V10: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v10 = *V10.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_SCRUB_JAY_V10").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_SCRUB_JAY_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if v10 && v2 {
            self.launch_scrub_jay_gemv_v10_for_ab(
                a_storage,
                b_sel,
                b_idx,
                b_sgn,
                b_scl,
                out_storage,
                pre_scale,
                n,
                k,
            )
        } else if v2 {
            self.launch_scrub_jay_gemv_v2_for_ab(
                a_storage,
                b_sel,
                b_idx,
                b_sgn,
                b_scl,
                out_storage,
                pre_scale,
                n,
                k,
            )
        } else {
            self.launch_scrub_jay_gemv_v1_for_ab(
                a_storage,
                b_sel,
                b_idx,
                b_sgn,
                b_scl,
                out_storage,
                pre_scale,
                n,
                k,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_scrub_jay_gemv_v1_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_scrub_jay_gemv_named(
            "grim_scrub_jay_gemv",
            1,
            a_storage,
            b_sel,
            b_idx,
            b_sgn,
            b_scl,
            out_storage,
            pre_scale,
            n,
            k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_scrub_jay_gemv_v2_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_scrub_jay_gemv_named(
            "grim_scrub_jay_gemv_v2",
            4,
            a_storage,
            b_sel,
            b_idx,
            b_sgn,
            b_scl,
            out_storage,
            pre_scale,
            n,
            k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_scrub_jay_gemv_named(
        &self,
        kernel_name: &str,
        cols_per_block: usize,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 8 != 0 {
            return Err(Error::Backend(format!(
                "scrub_jay_gemv: K={k} must be a multiple of 8 (ScrubJay blocks are 8 values)"
            )));
        }
        if n == 0 {
            return Err(Error::Backend("scrub_jay_gemv: N must be > 0".into()));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: a has no device ptr".into()))?;
        let sel_ptr = b_sel
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_sel has no device ptr".into()))?;
        let idx_ptr = b_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_idx has no device ptr".into()))?;
        let sgn_ptr = b_sgn
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_sgn has no device ptr".into()))?;
        let scl_ptr = b_scl
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_scl has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n.div_ceil(cols_per_block) as u32, 1, 1);
        let block_dim = HipDim3::new((cols_per_block as u32) * 32, 1, 1);
        let mut aptr = a_ptr;
        let mut selp = sel_ptr;
        let mut idxp = idx_ptr;
        let mut sgnp = sgn_ptr;
        let mut sclp = scl_ptr;
        let mut pre = pre_scale;
        let mut optr = out_ptr;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_scrub_jay_gemv");
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut selp),
                arg(&mut idxp),
                arg(&mut sgnp),
                arg(&mut sclp),
                arg(&mut pre),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Prefill/batched tiled ScrubJay GEMM (M > 1).
    pub fn launch_scrub_jay_gemm_tiled(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V10: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v10 = *V10.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_SCRUB_JAY_V10").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_SCRUB_JAY_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        if v10 && v2 {
            self.launch_scrub_jay_gemm_v10_for_ab(
                a_storage,
                b_sel,
                b_idx,
                b_sgn,
                b_scl,
                out_storage,
                pre_scale,
                m,
                n,
                k,
            )
        } else if v2 {
            self.launch_scrub_jay_gemm_v9_for_ab(
                a_storage,
                b_sel,
                b_idx,
                b_sgn,
                b_scl,
                out_storage,
                pre_scale,
                m,
                n,
                k,
            )
        } else {
            self.launch_scrub_jay_gemm_v1_for_ab(
                a_storage,
                b_sel,
                b_idx,
                b_sgn,
                b_scl,
                out_storage,
                pre_scale,
                m,
                n,
                k,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_scrub_jay_gemm_v1_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 8 != 0 {
            return Err(Error::Backend(format!(
                "scrub_jay_gemm_tiled: K={k} must be a multiple of 8 (ScrubJay blocks are 8 values)"
            )));
        }
        if m == 0 || n == 0 {
            return Err(Error::Backend(
                "scrub_jay_gemm_tiled: M and N must be > 0".into(),
            ));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemm_tiled: a has no device ptr".into()))?;
        let sel_ptr = b_sel.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_sel has no device ptr".into())
        })?;
        let idx_ptr = b_idx.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_idx has no device ptr".into())
        })?;
        let sgn_ptr = b_sgn.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_sgn has no device ptr".into())
        })?;
        let scl_ptr = b_scl.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_scl has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemm_tiled: out has no device ptr".into()))?;

        let block_dim = HipDim3::new(16, 16, 1);
        let grid_dim = HipDim3::new(n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1);

        let mut aptr = a_ptr;
        let mut selp = sel_ptr;
        let mut idxp = idx_ptr;
        let mut sgnp = sgn_ptr;
        let mut sclp = scl_ptr;
        let mut pre = pre_scale;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        crate::device::compute::kernel_infra::record_kernel_route("grim_scrub_jay_gemm_tiled");
        self.launch_compute_kernel(
            "grim_scrub_jay_gemm_tiled",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut selp),
                arg(&mut idxp),
                arg(&mut sgnp),
                arg(&mut sclp),
                arg(&mut pre),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_scrub_jay_gemm_v9_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 8 != 0 {
            return Err(Error::Backend(format!(
                "scrub_jay_gemm_tiled: K={k} must be a multiple of 8 (ScrubJay blocks are 8 values)"
            )));
        }
        if m == 0 || n == 0 {
            return Err(Error::Backend(
                "scrub_jay_gemm_tiled: M and N must be > 0".into(),
            ));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemm_tiled: a has no device ptr".into()))?;
        let sel_ptr = b_sel.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_sel has no device ptr".into())
        })?;
        let idx_ptr = b_idx.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_idx has no device ptr".into())
        })?;
        let sgn_ptr = b_sgn.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_sgn has no device ptr".into())
        })?;
        let scl_ptr = b_scl.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_scl has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemm_tiled: out has no device ptr".into()))?;

        let block_dim = HipDim3::new(32, 1, 1);
        let grid_dim = HipDim3::new(n.div_ceil(4) as u32, m.div_ceil(8) as u32, 1);

        let mut aptr = a_ptr;
        let mut selp = sel_ptr;
        let mut idxp = idx_ptr;
        let mut sgnp = sgn_ptr;
        let mut sclp = scl_ptr;
        let mut pre = pre_scale;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        crate::device::compute::kernel_infra::record_kernel_route("grim_scrub_jay_gemm_tiled");
        self.launch_compute_kernel(
            "grim_scrub_jay_gemm_rows_v9",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut selp),
                arg(&mut idxp),
                arg(&mut sgnp),
                arg(&mut sclp),
                arg(&mut pre),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_scrub_jay_gemv_v10_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 8 != 0 {
            return Err(Error::Backend(format!(
                "scrub_jay_gemv: K={k} must be a multiple of 8 (ScrubJay blocks are 8 values)"
            )));
        }
        if n == 0 {
            return Err(Error::Backend("scrub_jay_gemv: N must be > 0".into()));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: a has no device ptr".into()))?;
        let sel_ptr = b_sel
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_sel has no device ptr".into()))?;
        let idx_ptr = b_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_idx has no device ptr".into()))?;
        let sgn_ptr = b_sgn
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_sgn has no device ptr".into()))?;
        let scl_ptr = b_scl
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: b_scl has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemv: out has no device ptr".into()))?;
        let mut aptr = a_ptr;
        let mut selp = sel_ptr;
        let mut idxp = idx_ptr;
        let mut sgnp = sgn_ptr;
        let mut sclp = scl_ptr;
        let mut pre = pre_scale;
        let mut optr = out_ptr;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_scrub_jay_gemv");
        self.launch_compute_kernel(
            "grim_scrub_jay_gemv_v10",
            HipDim3::new(n.div_ceil(8) as u32, 1, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut selp),
                arg(&mut idxp),
                arg(&mut sgnp),
                arg(&mut sclp),
                arg(&mut pre),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_scrub_jay_gemm_v10_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_sel: &RocmStorage,
        b_idx: &RocmStorage,
        b_sgn: &RocmStorage,
        b_scl: &RocmStorage,
        out_storage: &RocmStorage,
        pre_scale: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if k % 8 != 0 {
            return Err(Error::Backend(format!(
                "scrub_jay_gemm_tiled: K={k} must be a multiple of 8 (ScrubJay blocks are 8 values)"
            )));
        }
        if m == 0 || n == 0 {
            return Err(Error::Backend(
                "scrub_jay_gemm_tiled: M and N must be > 0".into(),
            ));
        }
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemm_tiled: a has no device ptr".into()))?;
        let sel_ptr = b_sel.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_sel has no device ptr".into())
        })?;
        let idx_ptr = b_idx.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_idx has no device ptr".into())
        })?;
        let sgn_ptr = b_sgn.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_sgn has no device ptr".into())
        })?;
        let scl_ptr = b_scl.device_ptr.ok_or_else(|| {
            Error::Backend("scrub_jay_gemm_tiled: b_scl has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("scrub_jay_gemm_tiled: out has no device ptr".into()))?;
        let mut aptr = a_ptr;
        let mut selp = sel_ptr;
        let mut idxp = idx_ptr;
        let mut sgnp = sgn_ptr;
        let mut sclp = scl_ptr;
        let mut pre = pre_scale;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_scrub_jay_gemm_tiled");
        self.launch_compute_kernel(
            "grim_scrub_jay_gemm_rows_v10",
            HipDim3::new(n.div_ceil(16) as u32, m.div_ceil(8) as u32, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut selp),
                arg(&mut idxp),
                arg(&mut sgnp),
                arg(&mut sclp),
                arg(&mut pre),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Phase 4.5d: BF16 × BF16 GEMV via V_DOT2_F32_BF16 (RDNA3/4 dot12-insts).
    /// A is BF16 [M, K], B is row-major/transposed BF16 weights [N, K].
    pub(crate) fn launch_dot2_bf16_gemv(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_BF16_GEMV_V2").as_deref(),
                Ok("0" | "false" | "off")
            )
        });
        self.launch_dot2_bf16_gemv_named(
            if v2 {
                "grim_dot2_bf16_gemv_v2"
            } else {
                "grim_dot2_bf16_gemv"
            },
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot2_bf16_gemv_v1_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot2_bf16_gemv_named(
            "grim_dot2_bf16_gemv",
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    pub fn launch_dot2_bf16_gemv_v2_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot2_bf16_gemv_named(
            "grim_dot2_bf16_gemv_v2",
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    fn launch_dot2_bf16_gemv_named(
        &self,
        kernel_name: &str,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_bf16_gemv: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_bf16_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_bf16_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch FP16 dot2 GEMV baseline (`grim_dot2_f16_gemv`).
    pub fn launch_dot2_f16_gemv_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_f16_gemv: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_f16_gemv: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("dot2_f16_gemv: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_dot2_f16_gemv",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch FP16 MM-Tile (`grim_f16_mm_tile`).
    pub fn launch_f16_mm_tile_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_f16_mm_tile",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch FP16 MM-Tile Prefetch (`grim_f16_mm_tile_prefetch` - Variant 3).
    pub fn launch_f16_mm_tile_prefetch_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile_prefetch: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile_prefetch: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile_prefetch: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_f16_mm_tile_prefetch",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch FP16 MM-Tile 2-Row (`grim_f16_mm_tile_2row` - Variant 1).
    pub fn launch_f16_mm_tile_2row_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile_2row: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile_2row: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("f16_mm_tile_2row: out has no device ptr".into()))?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_f16_mm_tile_2row",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Launch FP16 MM-Tile 2-Row Prefetch (`grim_f16_mm_tile_2row_prefetch` - Variant 1 + 3).
    pub fn launch_f16_mm_tile_2row_prefetch_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage.device_ptr.ok_or_else(|| {
            Error::Backend("f16_mm_tile_2row_prefetch: a has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("f16_mm_tile_2row_prefetch: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("f16_mm_tile_2row_prefetch: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(64);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_f16_mm_tile_2row_prefetch",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Unified FP16 Dispatch:
    /// - For decode (M <= 2), routes to memory-coalesced + software-pipelined `grim_f16_mm_tile_2row_prefetch`.
    ///   - M=1: 316.57 us (563.24 GB/s, 1.71x faster than WMMA)
    ///   - M=2: 313.99 us total / 157.00 us per token (1.71x faster than WMMA)
    /// - For batched/prefill (M >= 3), routes to Matrix Core `grim_wmma_gemm_b_transposed`.
    pub fn launch_f16_dispatch_optimal(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if m <= 2 {
            self.launch_f16_mm_tile_2row_prefetch_for_ab(a_storage, b_storage, out_storage, m, n, k)
        } else {
            self.launch_wmma_gemm_b_transposed(a_storage, b_storage, out_storage, m, n, k)
        }
    }

    // =========================================================================
    // IQ2_XXS, IQ2_XS, IQ2_S Dot4 GEMV Launchers
    // =========================================================================

    fn launch_dot4_iq2xxs_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(kernel_name, grid_dim, block_dim, &mut kernel_args)
    }

    /// Launch base IQ2_XXS dot4 GEMV (`grim_dot4_iq2xxs_q81_gemv`).
    pub fn launch_dot4_iq2xxs_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2xxs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq2xxs_q81_gemv",
        )
    }

    /// Launch IQ2_XXS Dual-Row Weight Reuse dot4 GEMV (`grim_dot4_iq2xxs_q81_gemv_rows_r2`).
    pub fn launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2xxs_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2xxs_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2xxs_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(32, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(
            "grim_dot4_iq2xxs_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut kernel_args,
        )
    }

    /// Shared launcher for the quad-row IQ2 dot4 GEMV kernels:
    /// one warp per 4 columns, 4 warps per block, one 4-row group per `blockIdx.y`.
    fn launch_dot4_iq2_rows_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        rows_per_group: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let grid_dim = HipDim3::new(col_wave_grid_x(n), row_group_grid_y(m, rows_per_group), 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(kernel_name, grid_dim, block_dim, &mut kernel_args)
    }

    /// Launch IQ2_XXS Quad-Row Weight Reuse dot4 GEMV (`grim_dot4_iq2xxs_q81_gemv_rows_r4`).
    pub fn launch_dot4_iq2xxs_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            4,
            "grim_dot4_iq2xxs_q81_gemv_rows_r4",
        )
    }

    /// PROTOTYPE: IQ2_XXS eight-row weight reuse (`grim_dot4_iq2xxs_q81_gemv_rows_r8`).
    pub fn launch_dot4_iq2xxs_q81_gemv_rows_r8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            8,
            "grim_dot4_iq2xxs_q81_gemv_rows_r8",
        )
    }

    /// PROTOTYPE: IQ2_XXS five-row weight reuse (`grim_dot4_iq2xxs_q81_gemv_rows_r5`).
    pub fn launch_dot4_iq2xxs_q81_gemv_rows_r5_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            5,
            "grim_dot4_iq2xxs_q81_gemv_rows_r5",
        )
    }

    /// Master IQ2_XXS dispatch, per measured arm (RX 9070 XT, K=5120,
    /// ~64 MB weights, pinned clocks): base at M=1, `rows_r2` at M=2,
    /// `rows_r4` at M=3..=4, `rows_r5` at M=5, `rows_r8` at M=6..=16,
    /// base above. Each arm reads a weight block once per row group.
    pub fn launch_dot4_iq2xxs_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        match iq2_rows_arm(m) {
            Iq2RowsArm::R2 => self.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R4 => self.launch_dot4_iq2xxs_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R5 => self.launch_dot4_iq2xxs_q81_gemv_rows_r5_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R8 => self.launch_dot4_iq2xxs_q81_gemv_rows_r8_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::Base => {
                self.launch_dot4_iq2xxs_q81_gemv_for_ab(act_q81, b_storage, out_storage, m, n, k)
            }
        }
    }

    fn launch_dot4_iq2xs_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(kernel_name, grid_dim, block_dim, &mut kernel_args)
    }

    /// Launch base IQ2_XS dot4 GEMV (`grim_dot4_iq2xs_q81_gemv`).
    pub fn launch_dot4_iq2xs_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2xs_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq2xs_q81_gemv",
        )
    }

    /// Launch IQ2_XS Dual-Row Weight Reuse dot4 GEMV (`grim_dot4_iq2xs_q81_gemv_rows_r2`).
    pub fn launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2xs_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2xs_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2xs_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_x = (n as u32).div_ceil(16);
        let grid_y = (m as u32).div_ceil(2);
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(
            "grim_dot4_iq2xs_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut kernel_args,
        )
    }

    /// Launch IQ2_XS Quad-Row Weight Reuse dot4 GEMV (`grim_dot4_iq2xs_q81_gemv_rows_r4`).
    pub fn launch_dot4_iq2xs_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            4,
            "grim_dot4_iq2xs_q81_gemv_rows_r4",
        )
    }

    /// Launch IQ2_XS 5-row Weight Reuse dot4 GEMV
    /// (`grim_dot4_iq2xs_q81_gemv_rows_r5`).
    pub fn launch_dot4_iq2xs_q81_gemv_rows_r5_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            5,
            "grim_dot4_iq2xs_q81_gemv_rows_r5",
        )
    }

    /// Launch IQ2_XS 8-row Weight Reuse dot4 GEMV
    /// (`grim_dot4_iq2xs_q81_gemv_rows_r8`).
    pub fn launch_dot4_iq2xs_q81_gemv_rows_r8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            8,
            "grim_dot4_iq2xs_q81_gemv_rows_r8",
        )
    }

    /// Master IQ2_XS dispatch, per measured arm (RX 9070 XT, K=5120,
    /// ~64 MB weights, pinned clocks): base at M=1, `rows_r2` at M=2,
    /// `rows_r4` at M=3..=4, `rows_r5` at M=5, `rows_r8` at M=6..=16,
    /// base above.
    pub fn launch_dot4_iq2xs_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        match iq2_rows_arm(m) {
            Iq2RowsArm::R2 => self.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R4 => self.launch_dot4_iq2xs_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R5 => self.launch_dot4_iq2xs_q81_gemv_rows_r5_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R8 => self.launch_dot4_iq2xs_q81_gemv_rows_r8_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::Base => {
                self.launch_dot4_iq2xs_q81_gemv_for_ab(act_q81, b_storage, out_storage, m, n, k)
            }
        }
    }

    fn launch_dot4_iq2s_q81_gemv_with(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: act_q81 has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel_name}: out has no device ptr")))?;
        let grid_x = (n as u32).div_ceil(4);
        let grid_dim = HipDim3::new(grid_x, m as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(kernel_name, grid_dim, block_dim, &mut kernel_args)
    }

    /// Launch base IQ2_S dot4 GEMV (`grim_dot4_iq2s_q81_gemv`).
    pub fn launch_dot4_iq2s_q81_gemv_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2s_q81_gemv_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            "grim_dot4_iq2s_q81_gemv",
        )
    }

    /// Launch IQ2_S Dual-Row Weight Reuse dot4 GEMV (`grim_dot4_iq2s_q81_gemv_rows_r2`).
    pub fn launch_dot4_iq2s_q81_gemv_rows_r2_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = act_q81.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2s_q81_gemv_rows_r2: act_q81 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2s_q81_gemv_rows_r2: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_iq2s_q81_gemv_rows_r2: out has no device ptr".into())
        })?;
        let grid_dim = HipDim3::new((n as u32).div_ceil(16), (m as u32).div_ceil(2), 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut a_arg = a_ptr;
        let mut b_arg = b_ptr;
        let mut out_arg = out_ptr;
        let mut m_arg = m as i32;
        let mut n_arg = n as i32;
        let mut k_arg = k as i32;
        let mut kernel_args: [*mut c_void; 6] = [
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut out_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        self.launch_compute_kernel(
            "grim_dot4_iq2s_q81_gemv_rows_r2",
            grid_dim,
            block_dim,
            &mut kernel_args,
        )
    }

    /// Launch IQ2_S Quad-Row Weight Reuse dot4 GEMV (`grim_dot4_iq2s_q81_gemv_rows_r4`).
    pub fn launch_dot4_iq2s_q81_gemv_rows_r4_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            4,
            "grim_dot4_iq2s_q81_gemv_rows_r4",
        )
    }

    /// Launch IQ2_S 5-row Weight Reuse dot4 GEMV
    /// (`grim_dot4_iq2s_q81_gemv_rows_r5`).
    pub fn launch_dot4_iq2s_q81_gemv_rows_r5_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            5,
            "grim_dot4_iq2s_q81_gemv_rows_r5",
        )
    }

    /// Launch IQ2_S 8-row Weight Reuse dot4 GEMV
    /// (`grim_dot4_iq2s_q81_gemv_rows_r8`).
    pub fn launch_dot4_iq2s_q81_gemv_rows_r8_for_ab(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_dot4_iq2_rows_with(
            act_q81,
            b_storage,
            out_storage,
            m,
            n,
            k,
            8,
            "grim_dot4_iq2s_q81_gemv_rows_r8",
        )
    }

    /// Master IQ2_S dispatch, per measured arm (RX 9070 XT, K=5120,
    /// ~64 MB weights, pinned clocks): base at M=1, `rows_r2` at M=2,
    /// `rows_r4` at M=3..=4, `rows_r5` at M=5, `rows_r8` at M=6..=16,
    /// base above.
    pub fn launch_dot4_iq2s_q81_gemv(
        &self,
        act_q81: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        match iq2_rows_arm(m) {
            Iq2RowsArm::R2 => self.launch_dot4_iq2s_q81_gemv_rows_r2_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R4 => self.launch_dot4_iq2s_q81_gemv_rows_r4_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R5 => self.launch_dot4_iq2s_q81_gemv_rows_r5_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::R8 => self.launch_dot4_iq2s_q81_gemv_rows_r8_for_ab(
                act_q81,
                b_storage,
                out_storage,
                m,
                n,
                k,
            ),
            Iq2RowsArm::Base => {
                self.launch_dot4_iq2s_q81_gemv_for_ab(act_q81, b_storage, out_storage, m, n, k)
            }
        }
    }

    /// Synthesis gate: is the G1 f32-act path enabled? Default OFF until the
    /// gfx1200/gfx1201 parity + crossover gates land in-tree.
    pub fn synth_g1_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            matches!(
                std::env::var("GRIM_SYNTH_G1").as_deref(),
                Ok("1" | "true" | "on")
            )
        })
    }

    /// G1 f32-act GEMV launcher (Q4_K / IQ4_XS). Unlike the dot4 q8_1 family,
    /// A is f32 [M,K] (caller pads M to a multiple of 4 with zero rows);
    /// B packed blocks; C [M,N] f32. Grid: one 256-thread block per 8 rows.
    /// Returns Err on contract violation (never silent CPU fallback).
    pub fn launch_synth_g1_gemv(
        &self,
        a_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        kernel_name: &str,
    ) -> Result<*mut c_void> {
        if !kernel_name.starts_with("grim_synth_g") {
            return Err(Error::Backend(format!(
                "synth_g1: unknown kernel {kernel_name}"
            )));
        }
        let a_ptr = a_f32
            .device_ptr
            .ok_or_else(|| Error::Backend("synth_g1: activation has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("synth_g1: weights have no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("synth_g1: out has no device ptr".into()))?;
        if k % 256 != 0 || n % 8 != 0 || m % 4 != 0 {
            return Err(Error::Backend(format!(
                "synth_g1: contract is k%256==0, n%8==0, m%4==0 (got m={m} n={n} k={k})"
            )));
        }
        let dpp = kernel_name.contains("_dpp");
        let grid_x = if dpp {
            n as u32
        } else {
            (n as u32).div_ceil(8)
        };
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        // Kernel signature is (W, A, O, N, K, M) — weights first.
        self.launch_compute_kernel(
            kernel_name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut bptr),
                arg(&mut aptr),
                arg(&mut optr),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut mm),
            ],
        )
    }

    /// G3 expert-dedup mega launcher (tandem pattern). Runs are built host-side
    /// by `kernels::synth_g1::group_runs_by_expert`; weight banks are
    /// [E][I][H/256][144B] / [E][H][I/256][144B] Q4_K. Out is accumulated
    /// (`+= w * down(...)`) — caller zeroes it first.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_synth_g3_expert_dedup(
        &self,
        wg: &RocmStorage,
        wu: &RocmStorage,
        wd: &RocmStorage,
        a_f32: &RocmStorage,
        run_toks: &RocmStorage,
        run_off: &RocmStorage,
        run_exp: &RocmStorage,
        run_w: &RocmStorage,
        out_storage: &RocmStorage,
        h: usize,
        inter: usize,
        num_experts: usize,
        n_runs: usize,
    ) -> Result<*mut c_void> {
        let ptr = |s: &RocmStorage, w: &str| {
            s.device_ptr
                .ok_or_else(|| Error::Backend(format!("synth_g3: {w} has no device ptr")))
        };
        let mut p_wg = ptr(wg, "gate weights")?;
        let mut p_wu = ptr(wu, "up weights")?;
        let mut p_wd = ptr(wd, "down weights")?;
        let mut p_a = ptr(a_f32, "activations")?;
        let mut p_rt = ptr(run_toks, "run_toks")?;
        let mut p_ro = ptr(run_off, "run_off")?;
        let mut p_re = ptr(run_exp, "run_exp")?;
        let mut p_rw = ptr(run_w, "run_w")?;
        let mut p_out = ptr(out_storage, "out")?;
        if h % 256 != 0 || inter % 256 != 0 || inter > 2048 {
            return Err(Error::Backend(format!(
                "synth_g3: contract h%256==0, inter%256==0, inter<=2048 (got h={h} inter={inter})"
            )));
        }
        let grid_dim = HipDim3::new(n_runs as u32, 1, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut hh = h as i32;
        let mut ii = inter as i32;
        let mut ee = num_experts as i32;
        self.launch_compute_kernel(
            "grim_synth_g3_expert_dedup",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut p_wg),
                arg(&mut p_wu),
                arg(&mut p_wd),
                arg(&mut p_a),
                arg(&mut p_rt),
                arg(&mut p_ro),
                arg(&mut p_re),
                arg(&mut p_rw),
                arg(&mut p_out),
                arg(&mut hh),
                arg(&mut ii),
                arg(&mut ee),
            ],
        )
    }
}

/// Which multi-row form the Q6_K MTP verify window runs.
///
/// Every form keeps the m=1 kernel's per-row expression; a form is admitted
/// only when `tests/mtp_window_kernel_parity.rs` proves it bitwise (or
/// argmax-exact, for the screened forms) at its shape. Design and the
/// reference-engine survey: `docs/mtp_head_kernel_paths_2026-12-10.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Q6kHeadPath {
    /// m=1 kernel with `grid.y = m`: bitwise by construction, one weight read per row.
    Rowwise,
    /// One launch for all rows; the weight super-block is read once.
    Shared,
    /// `Shared` plus a fused per-row block argmax.
    SharedArgmax,
    /// Coarse screen over all rows, exact rescoring of the shortlist.
    Screen,
    /// Bit-plane monotone lower bound, exact rescoring of survivors.
    Plane,
    /// Shared read + bound screen + fused argmax.
    Unified,
    /// Measured form table: decide per (quant, shape, M band).
    Table,
}

/// Resolve the window form. Legacy spellings keep working:
/// `GRIM_MTP_WINDOW_MULTI=0` forces the per-row window, `=1` or
/// `GRIM_MTP_WINDOW_SHARED=1` selects the shared read.
fn q6k_head_path() -> Q6kHeadPath {
    // Small-M policy (T2): an installed family policy wins over env.
    if let Some(f) = grim_core::small_m::current_family_params() {
        use grim_core::small_m::Q6kHeadPath as P;
        match f.q6k_head_path {
            P::Auto => {}
            P::Table => return Q6kHeadPath::Table,
            P::Rowwise => return Q6kHeadPath::Rowwise,
            P::Shared => return Q6kHeadPath::Shared,
            P::SharedArgmax => return Q6kHeadPath::SharedArgmax,
            P::Screen => return Q6kHeadPath::Screen,
            P::Plane => return Q6kHeadPath::Plane,
            P::Unified => return Q6kHeadPath::Unified,
        }
    }
    if matches!(
        std::env::var("GRIM_MTP_WINDOW_MULTI").as_deref(),
        Ok("0" | "false" | "off")
    ) {
        return Q6kHeadPath::Rowwise;
    }
    if matches!(
        std::env::var("GRIM_MTP_WINDOW_MULTI").as_deref(),
        Ok("1" | "true" | "on")
    ) || matches!(
        std::env::var("GRIM_MTP_WINDOW_SHARED").as_deref(),
        Ok("1" | "true" | "on")
    ) {
        return Q6kHeadPath::Shared;
    }
    match std::env::var("GRIM_Q6K_HEAD_PATH")
        .ok()
        .map(|v| v.to_ascii_lowercase())
        .as_deref()
    {
        Some("rowwise") => Q6kHeadPath::Rowwise,
        Some("shared") => Q6kHeadPath::Shared,
        Some("shared_argmax") => Q6kHeadPath::SharedArgmax,
        Some("screen") => Q6kHeadPath::Screen,
        Some("plane") => Q6kHeadPath::Plane,
        Some("unified") => Q6kHeadPath::Unified,
        // Default: the measured table. It admits the shared-read form for
        // Q6_K at 2..8 rows (attested bitwise by the parity suite); every
        // other form falls back to the per-row window until attested.
        _ => Q6kHeadPath::Table,
    }
}

#[cfg(test)]
mod whitecrow_x_tests {
    // ── Fragment-layout oracle (host) ─────────────────────────────────────

    /// Expand one 128-value group's 64 code bytes from WhiteCrowX fragment
    /// order to logical K order: fragment f = K elements 32f..32f+31, dword
    /// d holds K elements 8d..8d+7, LSB first (V_WMMA_I32_16X16X32_IU4 ISA
    /// order).
    fn expand_x_group(codes: &[u8; 64]) -> [u8; 128] {
        let mut out = [0u8; 128];
        for f in 0..4 {
            for d in 0..4 {
                for j in 0..8 {
                    let byte = codes[16 * f + 4 * d + j / 2];
                    out[32 * f + 8 * d + j] = (byte >> (4 * (j % 2))) & 0xF;
                }
            }
        }
        out
    }

    /// The base WhiteCrow order the dot8 arm consumes: element e is nibble
    /// e%2 of byte e/2.
    fn expand_base_group(codes: &[u8; 64]) -> [u8; 128] {
        let mut out = [0u8; 128];
        for (e, v) in out.iter_mut().enumerate() {
            *v = (codes[e / 2] >> (4 * (e % 2))) & 0xF;
        }
        out
    }

    fn lcg_codes(seed: u64) -> [u8; 64] {
        let mut s = seed;
        let mut codes = [0u8; 64];
        for b in codes.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        codes
    }

    /// Gate 1: the X fragment order expands to exactly the logical order the
    /// base WhiteCrow dequantizer reads. This is the "layout variant, not a
    /// new codec" claim made executable.
    #[test]
    fn x_fragment_order_expands_to_base_whitecrow_order() {
        for seed in 0..16 {
            let codes = lcg_codes(seed);
            assert_eq!(
                expand_x_group(&codes),
                expand_base_group(&codes),
                "seed {seed}"
            );
        }
    }

    /// The oracle above is only a gate if a one-nibble packing error makes it
    /// fail: swap the two nibbles of byte 0 and require a mismatch.
    #[test]
    fn x_layout_oracle_rejects_one_nibble_permutation() {
        let mut codes = [0u8; 64];
        codes[0] = 0x21;
        let mut mutated = codes;
        mutated[0] = (codes[0] >> 4) | (codes[0] << 4);
        assert_eq!(expand_x_group(&codes), expand_base_group(&codes));
        assert_ne!(expand_x_group(&mutated), expand_base_group(&codes));
    }
}

/// GPU M-sweep for the WhiteCrow arms (`GRIM_WCX_BENCH=1` + `GRIM_GPU_TEST=1`).
///
/// Lives here rather than in `tests/` because the W4A4 arms, the M-routing
/// policy and this harness must move together; the sweep is opt-in so the
/// default lib-test run stays host-only. Protocol: 3 warmup launches, then 5
/// samples of `iters` launches, minimum reported (docs/benchmarks.md).
#[cfg(test)]
mod wcx_bench {
    use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

    use crate::{RocmDevice, as_rocm};

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Lcg(seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493))
        }
        fn u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f32(&mut self) -> f32 {
            ((self.u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn gpu_device() -> Option<RocmDevice> {
        if !crate::device::util::gpu_test_enabled() {
            return None;
        }
        crate::device::util::require_gpu_device()
    }

    fn time_min_us(mut launch: impl FnMut(), mut sync: impl FnMut(), iters: usize) -> f64 {
        for _ in 0..3 {
            launch();
        }
        sync();
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                launch();
            }
            sync();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        best
    }

    fn u32_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
    fn i32_bytes(v: &[i32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
    fn u16_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// One random WhiteCrow problem: signed u4 activations + unsigned u4
    /// weights with per-128 group bf16 scale and u8 zero.
    struct Host {
        k: usize,
        a_codes: Vec<u32>,
        a_scales: Vec<f32>,
        a_sums: Vec<i32>,
        b_qw: Vec<u32>,
        b_sc: Vec<u16>,
        b_zr: Vec<u8>,
    }

    fn build(m: usize, n: usize, k: usize, seed: u64) -> Host {
        let mut rng = Lcg::new(seed);
        let n_groups = k / 128;
        let wpc = k / 8;
        let mut a_codes = vec![0u32; m * n_groups * 16];
        let mut a_scales = vec![0f32; m * n_groups];
        let mut a_sums = vec![0i32; m * n_groups];
        for row in 0..m {
            for g in 0..n_groups {
                let mut sum = 0i32;
                for w in 0..16 {
                    let mut word = 0u32;
                    for e in 0..8 {
                        // signed 4-bit two's complement in [-8, 7]
                        let q = ((rng.u32() % 16) as i32) - 8;
                        sum += q;
                        word |= ((q as u32) & 0xF) << (4 * e);
                    }
                    a_codes[row * n_groups * 16 + g * 16 + w] = word;
                }
                a_scales[row * n_groups + g] = 0.01 + rng.f32().abs() * 0.25;
                a_sums[row * n_groups + g] = sum;
            }
        }
        let mut b_qw = vec![0u32; n * wpc];
        let mut b_sc = vec![0u16; n * n_groups];
        let mut b_zr = vec![0u8; n * n_groups];
        for col in 0..n {
            for w in 0..wpc {
                let mut word = 0u32;
                for e in 0..8 {
                    word |= (rng.u32() & 0xF) << (4 * e);
                }
                b_qw[col * wpc + w] = word;
            }
            for g in 0..n_groups {
                let s = 0.01 + rng.f32().abs() * 0.25;
                b_sc[col * n_groups + g] = (s.to_bits() >> 16) as u16;
                b_zr[col * n_groups + g] = (rng.u32() % 16) as u8;
            }
        }
        Host {
            k,
            a_codes,
            a_scales,
            a_sums,
            b_qw,
            b_sc,
            b_zr,
        }
    }

    /// FP64 host reference for the WhiteCrow expression:
    /// C[r][c] = sum_g da[r,g]*db[c,g]*(sum_i a_i*w_i - z[c,g]*sum_a[r,g]).
    fn oracle(h: &Host, row: usize, col: usize) -> f64 {
        let n_groups = h.k / 128;
        let wpc = h.k / 8;
        let mut acc = 0f64;
        for g in 0..n_groups {
            let da = h.a_scales[row * n_groups + g] as f64;
            let db = f32::from_bits((h.b_sc[col * n_groups + g] as u32) << 16) as f64;
            let z = h.b_zr[col * n_groups + g] as i64;
            let mut dot = 0i64;
            for w in 0..16 {
                let aw = h.a_codes[row * n_groups * 16 + g * 16 + w];
                let bw = h.b_qw[col * wpc + g * 16 + w];
                for e in 0..8 {
                    let a = (((aw >> (4 * e)) & 0xF) as i32 as i8) << 4 >> 4;
                    let b = ((bw >> (4 * e)) & 0xF) as i32;
                    dot += (a as i32 * b) as i64;
                }
            }
            acc += da * db * (dot - z * h.a_sums[row * n_groups + g] as i64) as f64;
        }
        acc
    }

    fn arm_name(arm: usize) -> &'static str {
        match arm {
            0 => "v5",
            1 => "rows_r2",
            2 => "rows_r4",
            _ => "x",
        }
    }

    /// Boundary + parity gate for the X arm against `grim_dot8_w4a4_gemv_v5`.
    ///
    /// The integer core is exact in both arms (i32 WMMA / i32 sudot8), so the
    /// only admissible difference is f32 association in the per-group scale
    /// accumulation; the gate is rel-L2 <= 1e-5 plus per-element relative
    /// checks, not bitwise equality. Shapes cover N%16 tails (1, 8, 13), the
    /// M=1 and M=513 tile tails, and both the N-split (M<64) and M-split
    /// (M>=64) launch shapes. A K=128 single-group case is checked bitwise:
    /// one term per output means no association can differ. K%128 is refused
    /// by the launcher before any device work.
    #[test]
    fn whitecrow_x_parity_gate() {
        let Some(dev) = gpu_device() else {
            println!("GPU tests disabled.");
            return;
        };
        if !dev.gcn_arch().starts_with("gfx12") {
            println!("Requires gfx12 (RDNA4), got {}: skip", dev.gcn_arch());
            return;
        }
        let _lock = crate::device::util::take_gpu_test_lock_logged();

        // (m, n, k)
        let shapes: &[(usize, usize, usize)] = &[
            (1, 16, 128),
            (1, 17, 256),
            (3, 5, 256),
            (15, 24, 384),
            (16, 32, 512),
            (17, 48, 256),
            (63, 13, 128),
            (64, 64, 384),
            (65, 72, 256),
            (64, 1, 128),
            (129, 96, 512),
            (513, 112, 384),
            (512, 16, 128),
        ];

        let mut worst_l2 = 0f64;
        let mut worst_abs_rel = 0f64;
        for &(m, n, k) in shapes {
            let h = build(
                m,
                n,
                k,
                0xA11CE ^ ((m as u64) << 3) ^ ((n as u64) << 17) ^ (k as u64),
            );
            let ng = k / 128;
            let wpc = k / 8;

            let a_codes_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &u32_bytes(&h.a_codes),
                &Shape::new(vec![m, ng * 16]),
                DType {
                    arith: ArithType::U32,
                    storage: Storage::Native,
                },
            )
            .unwrap();
            let a_scales_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &f32_bytes(&h.a_scales),
                &Shape::new(vec![m, ng]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .unwrap();
            let a_sums_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &i32_bytes(&h.a_sums),
                &Shape::new(vec![m, ng]),
                DType {
                    arith: ArithType::U32,
                    storage: Storage::Native,
                },
            )
            .unwrap();
            let b_qw_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &u32_bytes(&h.b_qw),
                &Shape::new(vec![n, wpc]),
                DType {
                    arith: ArithType::U32,
                    storage: Storage::Native,
                },
            )
            .unwrap();
            let b_sc_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &u16_bytes(&h.b_sc),
                &Shape::new(vec![n, ng]),
                DType {
                    arith: ArithType::BF16,
                    storage: Storage::Native,
                },
            )
            .unwrap();
            let b_zr_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &h.b_zr,
                &Shape::new(vec![n, ng]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();
            let y_dev = MemoryOps::from_cpu_bytes(
                &dev,
                &vec![0u8; m * n * 4],
                &Shape::new(vec![m, n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .unwrap();

            let a_c = as_rocm(&*a_codes_dev).unwrap();
            let a_s = as_rocm(&*a_scales_dev).unwrap();
            let a_sum = as_rocm(&*a_sums_dev).unwrap();
            let b_qw = as_rocm(&*b_qw_dev).unwrap();
            let b_sc = as_rocm(&*b_sc_dev).unwrap();
            let b_zr = as_rocm(&*b_zr_dev).unwrap();
            let y_st = as_rocm(&*y_dev).unwrap();
            let read_out = || -> Vec<f32> {
                y_st.copy_to_host()
                    .unwrap()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<f32>>()
            };

            dev.launch_dot8_w4a4_gemv_v5_for_ab(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k)
                .unwrap();
            dev.synchronize();
            let reference = read_out();
            dev.launch_whitecrow_x_for_ab(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k)
                .unwrap();
            dev.synchronize();
            let got = read_out();

            let (mut num2, mut den2, mut max_abs_rel, mut max_abs, mut ref_max) =
                (0f64, 0f64, 0f64, 0f64, 0f64);
            for (g, r) in got.iter().zip(&reference) {
                let d = (*g as f64) - (*r as f64);
                num2 += d * d;
                den2 += (*r as f64) * (*r as f64);
                max_abs = max_abs.max(d.abs());
                ref_max = ref_max.max((*r as f64).abs());
                // Relative error is only meaningful where catastrophic
                // cancellation of the per-group terms cannot dominate.
                if r.abs() > 0.1 {
                    max_abs_rel = max_abs_rel.max(d.abs() / (*r as f64).abs());
                }
            }
            let rel_l2 = (num2 / den2.max(f64::MIN_POSITIVE)).sqrt();
            println!(
                "  gate M={m:>3} N={n:>3} K={k:>3}: rel_l2 {rel_l2:.2e} max_abs_rel {max_abs_rel:.2e} max_abs {max_abs:.2e}"
            );
            assert!(rel_l2 <= 1e-5, "M={m} N={n} K={k}: rel_l2 {rel_l2:e}");
            // Both arms carry the same exact integer core; the residual is
            // f32 association in the per-group scale accumulation, i.e. ulps
            // of the intermediate term magnitude.
            assert!(
                max_abs <= 1e-5 * ref_max.max(1.0),
                "M={m} N={n} K={k}: max_abs {max_abs:e} vs ref_max {ref_max:e}"
            );
            assert!(
                max_abs_rel <= 1e-4,
                "M={m} N={n} K={k}: max_abs_rel {max_abs_rel:e}"
            );
            worst_l2 = worst_l2.max(rel_l2);
            worst_abs_rel = worst_abs_rel.max(max_abs_rel);

            // Independent formula on a small shape.
            if m * n <= 256 {
                for r in 0..m {
                    for c in 0..n {
                        let want = oracle(&h, r, c);
                        let got = got[r * n + c] as f64;
                        let rel = if want.abs() > 1e-3 {
                            (got - want).abs() / want.abs()
                        } else {
                            (got - want).abs()
                        };
                        assert!(
                            rel <= 1e-4,
                            "oracle M={m} N={n} K={k} [{r},{c}]: {got} vs {want}"
                        );
                    }
                }
            }
        }
        println!("gate worst: rel_l2 {worst_l2:.2e}, max_abs_rel {worst_abs_rel:.2e}");

        // K%128 is refused up front: the group is the unit of scale and zero.
        let h = build(1, 16, 128, 7);
        let a_codes_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &u32_bytes(&h.a_codes),
            &Shape::new(vec![1, 16]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let a_scales_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &f32_bytes(&h.a_scales),
            &Shape::new(vec![1, 1]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let a_sums_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &i32_bytes(&h.a_sums),
            &Shape::new(vec![1, 1]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let b_qw_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &u32_bytes(&h.b_qw),
            &Shape::new(vec![16, 16]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let b_sc_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &u16_bytes(&h.b_sc),
            &Shape::new(vec![16, 1]),
            DType {
                arith: ArithType::BF16,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let b_zr_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &h.b_zr,
            &Shape::new(vec![16, 1]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let y_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &vec![0u8; 16 * 4],
            &Shape::new(vec![1, 16]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let err = dev
            .launch_whitecrow_x_for_ab(
                as_rocm(&*a_codes_dev).unwrap(),
                as_rocm(&*a_scales_dev).unwrap(),
                as_rocm(&*a_sums_dev).unwrap(),
                as_rocm(&*b_qw_dev).unwrap(),
                as_rocm(&*b_sc_dev).unwrap(),
                as_rocm(&*b_zr_dev).unwrap(),
                as_rocm(&*y_dev).unwrap(),
                1,
                16,
                100,
            )
            .expect_err("K=100 must be refused");
        println!("  gate K%128 rejection: {err}");
        assert!(err.to_string().contains("multiple of 128"));
    }

    /// Routing gate: `GRIM_WHITECROW_X=1` must select the X arm from M=8 up
    /// and must not touch the route below it. Identity is proven by output
    /// equality, not by trust: X is the only arm whose f32 association differs
    /// from v5, so at M=8 production must match the X launcher bitwise (and
    /// differ from v5), while at M=4 it must still match v5 bitwise.
    #[test]
    fn whitecrow_x_routing_gate() {
        let Some(dev) = gpu_device() else {
            println!("GPU tests disabled.");
            return;
        };
        if !dev.gcn_arch().starts_with("gfx12") {
            println!("Requires gfx12 (RDNA4), got {}: skip", dev.gcn_arch());
            return;
        }
        let _lock = crate::device::util::take_gpu_test_lock_logged();

        let (m, n, k) = (8usize, 32usize, 256usize);
        let h = build(m, n, k, 0xD15);
        let ng = k / 128;
        let wpc = k / 8;
        let a_codes_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &u32_bytes(&h.a_codes),
            &Shape::new(vec![m, ng * 16]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let a_scales_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &f32_bytes(&h.a_scales),
            &Shape::new(vec![m, ng]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let a_sums_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &i32_bytes(&h.a_sums),
            &Shape::new(vec![m, ng]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let b_qw_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &u32_bytes(&h.b_qw),
            &Shape::new(vec![n, wpc]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let b_sc_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &u16_bytes(&h.b_sc),
            &Shape::new(vec![n, ng]),
            DType {
                arith: ArithType::BF16,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let b_zr_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &h.b_zr,
            &Shape::new(vec![n, ng]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let y_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &vec![0u8; m * n * 4],
            &Shape::new(vec![m, n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .unwrap();
        let a_c = as_rocm(&*a_codes_dev).unwrap();
        let a_s = as_rocm(&*a_scales_dev).unwrap();
        let a_sum = as_rocm(&*a_sums_dev).unwrap();
        let b_qw = as_rocm(&*b_qw_dev).unwrap();
        let b_sc = as_rocm(&*b_sc_dev).unwrap();
        let b_zr = as_rocm(&*b_zr_dev).unwrap();
        let y_st = as_rocm(&*y_dev).unwrap();
        let read_out = || -> Vec<f32> {
            y_st.copy_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        };
        let run = |rows: usize, f: &dyn Fn(usize)| {
            f(rows);
            dev.synchronize();
            read_out()
        };

        dev.launch_dot8_w4a4_gemv_v5_for_ab(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k)
            .unwrap();
        dev.synchronize();
        let v5_ref = read_out();
        dev.launch_whitecrow_x_for_ab(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k)
            .unwrap();
        dev.synchronize();
        let x_ref = read_out();
        assert_ne!(
            x_ref, v5_ref,
            "X must be distinguishable from v5 for this gate"
        );

        temp_env::with_var("GRIM_WHITECROW_X", Some("1"), || {
            let prod8 = run(m, &|rows: usize| {
                dev.launch_dot8_w4a4_gemv(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, rows, n, k)
                    .unwrap();
            });
            assert_eq!(prod8, x_ref, "M=8 with GRIM_WHITECROW_X=1 must route to X");
            let prod4 = run(4, &|rows: usize| {
                dev.launch_dot8_w4a4_gemv(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, rows, n, k)
                    .unwrap();
            });
            assert_eq!(
                &prod4[..4 * n],
                &v5_ref[..4 * n],
                "M=4 must keep the default dot8 route (bitwise v5)"
            );
        });
        temp_env::with_var("GRIM_WHITECROW_X", None::<&str>, || {
            let prod8 = run(m, &|rows: usize| {
                dev.launch_dot8_w4a4_gemv(a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, rows, n, k)
                    .unwrap();
            });
            assert_eq!(
                prod8, v5_ref,
                "default route (no env) at M=8 must stay on the dot8 arms (bitwise v5)"
            );
        });
        println!("routing gate: M>=8 -> X under GRIM_WHITECROW_X=1, M=4 and default unchanged");
    }

    #[test]
    fn bench_wcx_m_sweep() {
        if std::env::var("GRIM_WCX_BENCH").as_deref() != Ok("1") {
            println!("GRIM_WCX_BENCH != 1: skip");
            return;
        }
        let Some(dev) = gpu_device() else {
            println!("GPU tests disabled.");
            return;
        };
        if !dev.gcn_arch().starts_with("gfx12") {
            println!("Requires gfx12 (RDNA4), got {}: skip", dev.gcn_arch());
            return;
        }
        let _lock = crate::device::util::take_gpu_test_lock_logged();

        let k: usize = 5120;
        let ms: Vec<usize> = std::env::var("GRIM_WCX_M")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| vec![1, 2, 4, 8, 16, 32, 64, 128, 256, 512]);
        let ns: Vec<usize> = std::env::var("GRIM_WCX_N")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| vec![5120, 17408]);
        let n_arms: usize = std::env::var("GRIM_WCX_ARMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        // Optional explicit arm list (e.g. "3" for X only) for fast iteration.
        let arm_list: Option<Vec<usize>> = std::env::var("GRIM_WCX_ARM_LIST")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect());

        for &n in &ns {
            let weight_bytes = n * k / 2 + n * (k / 128) * 3;
            println!(
                "\nN={n} K={k}: weight blob {:.2} MB (codes + scales/zeros)",
                weight_bytes as f64 / 1e6
            );
            println!("       M | arm     |    us | GB/s(w-traffic) | iters");
            for &m in &ms {
                let h = build(m, n, k, 0x5EED ^ (m as u64) ^ ((n as u64) << 20));
                let ng = k / 128;
                let wpc = k / 8;

                let a_codes_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &u32_bytes(&h.a_codes),
                    &Shape::new(vec![m, ng * 16]),
                    DType {
                        arith: ArithType::U32,
                        storage: Storage::Native,
                    },
                )
                .expect("a codes");
                let a_scales_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &f32_bytes(&h.a_scales),
                    &Shape::new(vec![m, ng]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )
                .expect("a scales");
                let a_sums_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &i32_bytes(&h.a_sums),
                    &Shape::new(vec![m, ng]),
                    DType {
                        arith: ArithType::U32,
                        storage: Storage::Native,
                    },
                )
                .expect("a sums");
                let b_qw_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &u32_bytes(&h.b_qw),
                    &Shape::new(vec![n, wpc]),
                    DType {
                        arith: ArithType::U32,
                        storage: Storage::Native,
                    },
                )
                .expect("b qw");
                let b_sc_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &u16_bytes(&h.b_sc),
                    &Shape::new(vec![n, ng]),
                    DType {
                        arith: ArithType::BF16,
                        storage: Storage::Native,
                    },
                )
                .expect("b sc");
                let b_zr_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &h.b_zr,
                    &Shape::new(vec![n, ng]),
                    DType {
                        arith: ArithType::U8,
                        storage: Storage::Native,
                    },
                )
                .expect("b zr");
                let y_dev = MemoryOps::from_cpu_bytes(
                    &dev,
                    &vec![0u8; m * n * 4],
                    &Shape::new(vec![m, n]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )
                .expect("y");

                let a_c = as_rocm(&*a_codes_dev).unwrap();
                let a_s = as_rocm(&*a_scales_dev).unwrap();
                let a_sum = as_rocm(&*a_sums_dev).unwrap();
                let b_qw = as_rocm(&*b_qw_dev).unwrap();
                let b_sc = as_rocm(&*b_sc_dev).unwrap();
                let b_zr = as_rocm(&*b_zr_dev).unwrap();
                let y_st = as_rocm(&*y_dev).unwrap();

                let read_out = || -> Vec<f32> {
                    y_st.copy_to_host()
                        .unwrap()
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect::<Vec<f32>>()
                };

                // Reference output + host-oracle check on a corner of it.
                dev.launch_dot8_w4a4_gemv_v5_for_ab(
                    a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k,
                )
                .expect("v5 launch");
                dev.synchronize();
                let ref_out = read_out();
                for &(r, c) in &[(0usize, 0usize), (m - 1, n - 1), (0, n - 1), (m - 1, 0)] {
                    let want = oracle(&h, r, c);
                    let got = ref_out[r * n + c] as f64;
                    let rel = if want.abs() > 0.0 {
                        (got - want).abs() / want.abs()
                    } else {
                        (got - want).abs()
                    };
                    println!(
                        "       oracle M={m} N={n} [{r},{c}]: got {got:.6e} want {want:.6e} rel {rel:.2e}"
                    );
                }

                let iters = match m {
                    0..=8 => 100,
                    9..=64 => 30,
                    _ => 8,
                };

                for arm in arm_list.clone().unwrap_or_else(|| (0..n_arms).collect()) {
                    let rows = match arm {
                        0 => 1,
                        1 => 2,
                        2 => 4,
                        _ => 16,
                    };
                    let launch = |dev: &RocmDevice| match arm {
                        0 => dev.launch_dot8_w4a4_gemv_v5_for_ab(
                            a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k,
                        ),
                        1 => dev.launch_dot8_w4a4_gemv_rows_r2_for_ab(
                            a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k,
                        ),
                        2 => dev.launch_dot8_w4a4_gemv_rows_proto_for_ab(
                            4, a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k,
                        ),
                        _ => dev.launch_whitecrow_x_for_ab(
                            a_c, a_s, a_sum, b_qw, b_sc, b_zr, y_st, m, n, k,
                        ),
                    };
                    launch(&dev).expect("arm launch");
                    dev.synchronize();
                    let out = read_out();
                    let mut diff = 0usize;
                    let mut max_abs = 0f32;
                    let mut max_rel = 0f32;
                    let (mut num2, mut den2) = (0f64, 0f64);
                    for (g, x) in out.iter().zip(&ref_out) {
                        let d = (g - x).abs();
                        if d > 0.0 {
                            diff += 1;
                            max_abs = max_abs.max(d);
                            if x.abs() > 0.0 {
                                max_rel = max_rel.max(d / x.abs());
                            }
                        }
                        num2 += (d as f64) * (d as f64);
                        den2 += (*x as f64) * (*x as f64);
                    }
                    let rel_l2 = if den2 > 0.0 {
                        (num2 / den2).sqrt()
                    } else {
                        0.0
                    };
                    // Independent-formula gate: every element against the
                    // FP64 host oracle when the shape is small enough to
                    // afford it.
                    let mut oracle_rel = 0f64;
                    if m * n <= 4096 {
                        for r in 0..m {
                            for c in 0..n {
                                let want = oracle(&h, r, c);
                                let got = out[r * n + c] as f64;
                                let rel = if want.abs() > 0.0 {
                                    (got - want).abs() / want.abs()
                                } else {
                                    (got - want).abs()
                                };
                                oracle_rel = oracle_rel.max(rel);
                            }
                        }
                    }
                    let us = time_min_us(
                        || {
                            launch(&dev).expect("launch");
                        },
                        || dev.synchronize(),
                        iters,
                    );
                    let traffic = weight_bytes as f64 * ((m + rows - 1) / rows) as f64;
                    println!(
                        "  {:>5} | {:>7} | {:>5.1} | {:>15.1} | {:>5}{}",
                        m,
                        arm_name(arm),
                        us,
                        traffic / 1e9 / (us * 1e-6),
                        iters,
                        if arm == 0 {
                            format!(" | oracle max_rel {oracle_rel:.2e}")
                        } else {
                            format!(
                                " | vs v5 diff {diff} max_abs {max_abs:e} max_rel {max_rel:.2e} rel_l2 {rel_l2:.2e} | oracle max_rel {oracle_rel:.2e}"
                            )
                        }
                    );
                }
            }
        }
    }
}

/// CPU oracle for the M-row arms' index/geometry math (T6a.2).
///
/// The parity table (`tests/mtp_row_tiers.rs`) can only run on a GPU, but the
/// row-group partition it depends on is pure integer math: these tests check
/// it exhaustively and check that the kernel sources carry the same guards the
/// launchers compute their grids from.
#[cfg(test)]
mod row_geometry_tests {
    use super::*;

    /// Every row of a window is served by exactly one group, for every arm
    /// width, and the group count is `ceil(m / R)`. Exhaustive over the widths
    /// the arms use (2/4/5/8) and the MTP window plus headroom.
    #[test]
    fn row_groups_partition_the_window() {
        for m in 1..=64usize {
            for r in [2usize, 4, 5, 8] {
                let groups = row_group_grid_y(m, r) as usize;
                assert_eq!(groups, m.div_ceil(r), "m={m} r={r}");
                let mut seen = vec![0usize; m];
                for g in 0..groups {
                    let (base, active) = row_group_bounds(m, r, g);
                    assert_eq!(base, g * r);
                    assert!(
                        active >= 1 && active <= r,
                        "m={m} r={r} g={g} active={active}"
                    );
                    for row in base..base + active {
                        assert!(row < m, "arm served row {row} past m={m}");
                        seen[row] += 1;
                    }
                }
                assert!(seen.iter().all(|&c| c == 1), "m={m} r={r}: {seen:?}");
                // A group past the window serves nothing: the kernels return
                // on `row_base >= M` / the per-row `row < M` guard.
                let (base, active) = row_group_bounds(m, r, groups);
                assert!(base >= m);
                assert_eq!(active, 0);
            }
        }
    }

    /// The 16-column, 4-wave column map (`rows_hvN`, `rows_r5`) covers each
    /// column of `[0, n)` exactly once, at ragged widths too.
    #[test]
    fn col_waves_partition_the_columns() {
        for n in [1usize, 15, 16, 17, 255, 256, 257, 4096, 5120, 65536] {
            let mut seen = vec![0usize; n];
            for block_x in 0..col_wave_grid_x(n) as usize {
                for wave in 0..4 {
                    let base = col_wave_base(block_x, wave);
                    let active = col_wave_active(n, base);
                    assert!(active <= 4);
                    for col in base..base + active {
                        assert!(col < n, "wave wrote column {col} past n={n}");
                        seen[col] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&c| c == 1), "n={n}: {seen:?}");
        }
    }

    /// The HIP sources carry the same group math the launchers use: the
    /// `rows_r5` kernel clips to `active_rows` and the `rows_hvN` macro guards
    /// each row of the group. A launcher/geometry change that outruns the
    /// kernel guard would make the parity table read stale rows.
    #[test]
    fn kernel_guards_match_the_launcher_geometry() {
        let src = crate::kernels::dot_gemv::KERNEL_SOURCE;

        let r5 = kernel_body(src, "grim_dot4_iq3xxs_q81_gemv_rows_r5");
        assert!(r5.contains("const int row_base = blockIdx.y * 5;"), "{r5}");
        assert!(
            r5.contains("const int active_rows = (row_base + 5 <= M) ? 5 : (M - row_base);"),
            "{r5}"
        );
        assert!(
            r5.contains("if (row_base >= M || col_base >= N) return;"),
            "{r5}"
        );

        let start = src
            .find("#define GRIM_ROWS_HV_KERNEL(FNAME, R)")
            .expect("rows_hv macro definition");
        let rest = &src[start..];
        let end = rest
            .find("#undef GRIM_ROWS_HV_KERNEL")
            .expect("rows_hv macro end");
        let hv = &rest[..end];
        assert!(hv.contains("const int row_base = blockIdx.y * R;"), "{hv}");
        assert!(hv.contains("const int row = row_base + r;"), "{hv}");
        assert!(
            hv.contains("if (row < M)"),
            "the hv loop must guard each row: {hv}"
        );
        assert!(hv.contains("if (row_base >= M) return;"), "{hv}");
    }

    /// The IQ2 and IQ4_XS arm ladders are pinned: M=2..=5 must reach a true
    /// M-row arm (never the per-row base), and the 5-row window must reach
    /// `rows_r5` / `hv8`.
    #[test]
    fn m_row_arm_ladders_are_pinned() {
        use Iq2RowsArm::*;
        let want = [
            (1usize, Base),
            (2, R2),
            (3, R4),
            (4, R4),
            (5, R5),
            (6, R8),
            (16, R8),
            (17, Base),
        ];
        for (m, arm) in want {
            assert_eq!(iq2_rows_arm(m), arm, "m={m}");
        }
        for m in 2..=5usize {
            assert_ne!(
                iq2_rows_arm(m),
                Base,
                "M={m} must not fall back to the per-row kernel"
            );
        }
        assert_eq!(iq4xs_hv_arm(1), None);
        assert_eq!(iq4xs_hv_arm(2), Some(2));
        assert_eq!(iq4xs_hv_arm(3), Some(4));
        assert_eq!(iq4xs_hv_arm(4), Some(4));
        assert_eq!(iq4xs_hv_arm(5), Some(8));
        assert_eq!(iq4xs_hv_arm(6), Some(8));
        assert_eq!(iq4xs_hv_arm(32), Some(8));
        // The MTP window fits one group at every arm the ladder selects.
        for m in 2..=5usize {
            assert_eq!(row_group_grid_y(m, iq2_rows_arm(m).rows_per_group()), 1);
        }
    }

    /// Body of `name` in the aggregate kernel source, from its signature to
    /// the next kernel.
    fn kernel_body<'a>(src: &'a str, name: &str) -> &'a str {
        let sig = format!("{name}(");
        let start = src.find(&sig).unwrap_or_else(|| panic!("{name} not found"));
        let rest = &src[start..];
        let end = rest[1..]
            .find("extern \"C\" __global__")
            .map(|i| i + 1)
            .unwrap_or(rest.len());
        &rest[..end]
    }
}
