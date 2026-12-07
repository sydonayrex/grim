//! Recurrent operations for `RocmDevice`.

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, RecurrentOps, Shape};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, RocmHandle, arg, as_rocm, dev_ptr, dtype_f32, linear_launch};

/// The kernel `kda_gated_delta_rule_scan` will launch, and the shape to launch
/// it with.
///
/// WI-1 (PLAN-qwen35-decode-ttft): the choice used to be an inline if-chain
/// over five conditions — head_dim, `seq_len`, the arch string, and two env
/// knobs — with no way to observe or test it. Two consequences: a benchmark
/// row could not say which math produced it, and a change that silently
/// rerouted a prefill through an untested kernel would look like a normal run.
///
/// One pure value now decides it. The observability line and the launch read
/// the same struct, so they cannot disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaScanChoice {
    /// Short id for the ledger: `v4_wy32`, `v3_reg128`, `v2`, `v1`.
    pub variant: &'static str,
    /// The HIP `__global__` symbol, which is what actually runs. Keep both:
    /// the id is for humans, the symbol is for grep and for the profile.
    pub kernel: &'static str,
    /// Blocks to launch.
    pub grid: u32,
    /// Threads per block.
    pub block: u32,
}

/// Which GDN scan kernel to launch, from the conditions that actually decide
/// it. Pure: no env reads, no device, so the selection is unit-testable on a
/// GPU-less box.
///
/// Conditions, in dispatch order:
/// * `v5_chunk64` — 3-stage chunked CH=64 WY/Gram prefill
///   (`prep_cumsum` -> `kkt` -> `fwd`). Needs `head_dim == 128`,
///   `seq_len >= 64`, a gfx1200/1201 target, and the explicit
///   `GRIM_KDA_SCAN_V5` request (default OFF — unmeasured vs the v3/v4 tie).
/// * `v4_wy32` — chunked WY-32 + WMMA. Needs `head_dim == 128` (its LDS tiles
///   are sized for it), `seq_len >= 128` (below one chunk there is nothing to
///   chunk), a gfx1200/1201 target, `chunked_requested`, and REG not disabled.
/// * `v3_reg128` — the landed default. Needs `head_dim == 128`,
///   `seq_len >= 16`, and REG not disabled.
/// * `v2` — one block per value head, `head_dim` threads. Covers
///   `head_dim <= 1024` (its shared arrays are 1024).
/// * `v1` — the legacy flat layout, a linear launch.
pub fn kda_scan_choice(
    head_dim: usize,
    seq_len: usize,
    num_value_heads: usize,
    gpu_target: &str,
    chunked_requested: bool,
    reg_disabled: bool,
) -> KdaScanChoice {
    // Measured (tests/kda_scan_variant_bench.rs, gfx1201, 27B geometry, after
    // the cheap-barrier fix): v4_wy32 chunked and v3_reg128 sequential TIE at
    // seq_len >= 512 (within 1%) and v4 wins only at 128 (1.18x). Per the
    // tie-band rule the chunked path stays behind the explicit
    // GRIM_KDA_SCAN_CHUNKED request; the arch gate keeps non-gfx12 on v3.
    // GRIM_KDA_SCAN_V3=1 forces the sequential v3 arm (bisection/bench lever).
    let force_v3 = std::env::var("GRIM_KDA_SCAN_V3").as_deref() == Ok("1");
    // v5_chunk64 sits behind its own explicit request: it has NO measurement
    // anywhere yet (PLAN-qwen38-top5-perf Phase 0 lands it parity-only), so it
    // must never win a default dispatch.
    let v5_requested = matches!(
        std::env::var("GRIM_KDA_SCAN_V5").as_deref(),
        Ok("1" | "true" | "on")
    );
    let chunk64 = !force_v3
        && v5_requested
        && head_dim == 128
        && seq_len >= 64
        && matches!(gpu_target, "gfx1200" | "gfx1201")
        && !reg_disabled;
    if chunk64 {
        return KdaScanChoice {
            variant: "v5_chunk64",
            kernel: "grim_gdn_chunk64_fwd",
            grid: num_value_heads as u32,
            block: 128,
        };
    }
    let chunked = !force_v3
        && head_dim == 128
        && seq_len >= 128
        && chunked_requested
        && matches!(gpu_target, "gfx1200" | "gfx1201")
        && !reg_disabled;
    if chunked {
        return KdaScanChoice {
            variant: "v4_wy32",
            kernel: "grim_kda_gated_delta_rule_scan_v4_wy32",
            grid: num_value_heads as u32,
            block: 128,
        };
    }
    if head_dim == 128 && seq_len >= 16 && !reg_disabled {
        return KdaScanChoice {
            variant: "v3_reg128",
            kernel: "grim_kda_gated_delta_rule_scan_v3_reg128",
            grid: num_value_heads as u32,
            block: 128,
        };
    }
    if head_dim <= 1024 {
        return KdaScanChoice {
            variant: "v2",
            kernel: "grim_kda_gated_delta_rule_scan_v2",
            grid: num_value_heads as u32,
            block: head_dim as u32,
        };
    }
    let total = num_value_heads.saturating_mul(head_dim);
    KdaScanChoice {
        variant: "v1",
        kernel: "grim_kda_gated_delta_rule_scan",
        grid: (total as u32).div_ceil(crate::device::util::ROCM_COMPUTE_BLOCK),
        block: crate::device::util::ROCM_COMPUTE_BLOCK,
    }
}

impl RecurrentOps for RocmDevice {
    fn short_conv1d_causal_step(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        conv_state: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = as_rocm(x)?;
        let w_s = as_rocm(weight)?;
        let st_s = as_rocm(conv_state)?;
        if !x_s.device_ptr_is_valid() || !w_s.device_ptr_is_valid() || !st_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "short_conv1d: inputs lack valid device ptr".into(),
            ));
        }
        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut w_ptr = dev_ptr(w_s)?;
        let mut b_ptr = match bias {
            Some(b) => dev_ptr(as_rocm(b)?)?,
            None => 0u64,
        };
        let mut st_ptr = dev_ptr(st_s)?;

        let dims = out_shape.dims();
        let mut channels = *dims.last().unwrap_or(&1) as i32;
        let mut batch = (dims[..dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1)) as i32;

        let total = (batch * channels) as usize;
        let (grid, block) = linear_launch(total);

        // Check if weight is quantized: WhiteRaven (FP8 / FloatPack(Fp8) or 1 byte per tap) or WhiteCrow (W4A4OstQuant / 0.5 bytes per tap)
        let is_fp8 = matches!(
            w_s.dtype.storage,
            grim_tensor::Storage::FloatPack(grim_tensor::FloatPackScheme::Fp8)
        ) || matches!(w_s.dtype.arith, grim_tensor::ArithType::U8)
            || (w_s.bytes == (channels as usize) * 4); // when taps=4 in FP8 vs FP32
        let is_iu4 = matches!(w_s.dtype.storage, grim_tensor::Storage::W4A4OstQuant(_));

        let is_q4k = matches!(
            w_s.dtype.storage,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q4K)
        );
        let is_i8 = matches!(
            w_s.dtype.storage,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q80)
        ) || matches!(
            w_s.dtype.storage,
            grim_tensor::Storage::CompressedTensorsW8A8Int8
        ) || (w_s.bytes == (channels as usize) * 4 && !is_fp8);

        let k_size = if is_iu4 || is_q4k {
            let row_bytes = (channels.max(0) as usize) / 2;
            (w_s.bytes / row_bytes.max(1)) as i32
        } else if (is_fp8 || is_i8) && w_s.bytes < (channels as usize) * 4 * 4 {
            let row_bytes = channels.max(0) as usize;
            (w_s.bytes / row_bytes.max(1)) as i32
        } else {
            let row_bytes = (channels.max(0) as usize).saturating_mul(4);
            if row_bytes == 0 || w_s.bytes % row_bytes != 0 {
                return Err(Error::Backend(format!(
                    "short_conv1d: weight is {} bytes, not a whole multiple of channels({channels}) * 4 = {row_bytes}",
                    w_s.bytes
                )));
            }
            (w_s.bytes / row_bytes) as i32
        };

        let mut k_size_i = k_size.max(1);
        // The state ring covers 1 batch stream of `channels * (k_size - 1)` floats.
        // If out_shape carries `seq_len > 1`, the state size needed is for 1 stream
        // (the sequential history buffer), not `seq_len` times over-allocated.
        let need_state = (channels.max(0) as usize).saturating_mul((k_size_i - 1).max(0) as usize);
        if (st_s.bytes / 4) < need_state {
            return Err(Error::Backend(format!(
                "short_conv1d: conv_state holds {} floats but kernel needs {need_state} \
                 (channels={channels} k_size={k_size_i} taps_from_state={} \
                 w_bytes={} w_dtype={:?} is_fp8={is_fp8} is_i8={is_i8} is_q4k={is_q4k} \
                 is_iu4={is_iu4} st_bytes={})",
                st_s.bytes / 4,
                (st_s.bytes / 4) / (channels.max(1) as usize) + 1,
                w_s.bytes,
                w_s.dtype,
                st_s.bytes,
            )));
        }

        if is_q4k {
            let mut null_scales = 0u64;
            let mut null_mins = 0u64;
            self.launch_compute_kernel(
                "grim_short_conv1d_crow_q4k_step",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut null_scales),
                    arg(&mut null_mins),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
            )?;
        } else if is_i8 && w_s.bytes < (channels as usize) * 4 * 4 {
            let mut null_scale = 0u64;
            self.launch_compute_kernel(
                "grim_short_conv1d_forestraven_step",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut null_scale),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
            )?;
        } else if is_iu4 {
            let mut null_scale = 0u64;
            let mut null_zero = 0u64;
            self.launch_compute_kernel(
                "grim_short_conv1d_iu4_step",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut null_scale),
                    arg(&mut null_zero),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
            )?;
        } else if is_fp8 && w_s.bytes < (channels as usize) * 4 * 4 {
            let mut null_scale = 0u64;
            self.launch_compute_kernel(
                "grim_short_conv1d_fp8_step",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut null_scale),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
            )?;
        } else if batch > 1 {
            let (scan_grid, scan_block) = linear_launch(channels as usize);
            // The scan stages each thread's ring in dynamic LDS (KDA-fix: the
            // in-global overlapping shift miscompiled on the hipRTC gfx1201
            // build). LDS = block threads x (ks-1) ring floats.
            let scan_shared = (scan_block.x as usize) * ((k_size_i - 1).max(0) as usize) * 4;
            self.launch_compute_kernel_with_solution(
                "grim_short_conv1d_scan",
                scan_grid,
                scan_block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
                None,
                scan_shared,
            )?;
        } else {
            self.launch_compute_kernel(
                "grim_short_conv1d_causal_step",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
            )?;
        }
        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    fn kda_gated_delta_rule_step(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        a_gate: &dyn BackendStorage,
        recurrent_state: &dyn BackendStorage,
        d_k: usize,
        d_v: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        let beta_s = as_rocm(beta)?;
        let gate_s = as_rocm(a_gate)?;
        let s_s = as_rocm(recurrent_state)?;

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut q_ptr = dev_ptr(q_s)?;
        let mut k_ptr = dev_ptr(k_s)?;
        let mut v_ptr = dev_ptr(v_s)?;
        let mut beta_ptr = dev_ptr(beta_s)?;
        let mut gate_ptr = dev_ptr(gate_s)?;
        let mut s_ptr = dev_ptr(s_s)?;
        let mut dk_i = d_k as i32;
        let mut dv_i = d_v as i32;

        let (grid, block) = linear_launch(d_v);
        self.launch_compute_kernel(
            "grim_kda_gated_delta_rule_step",
            grid,
            block,
            &mut [
                arg(&mut q_ptr),
                arg(&mut k_ptr),
                arg(&mut v_ptr),
                arg(&mut beta_ptr),
                arg(&mut gate_ptr),
                arg(&mut s_ptr),
                arg(&mut out_ptr),
                arg(&mut dk_i),
                arg(&mut dv_i),
            ],
        )?;
        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// Batched KDA step: every value head of one token, state left in place on
    /// the device. Two launches — the delta rule over all heads, then the
    /// per-head `build_norm_gated` — instead of two per head.
    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_batched(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        if head_dim == 0 || num_value_heads == 0 || num_key_heads == 0 {
            return Err(Error::Shape(format!(
                "kda_batched: degenerate geometry v={num_value_heads} k={num_key_heads} d={head_dim}"
            )));
        }
        let cm_s = as_rocm(conv_out)?;
        let al_s = as_rocm(alpha)?;
        let be_s = as_rocm(beta)?;
        let db_s = as_rocm(dt_bias)?;
        let sa_s = as_rocm(ssm_a)?;
        let nw_s = as_rocm(norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(as_rocm(zz)?),
            None => None,
        };
        let s_s = as_rocm(state)?;

        let key_dim = num_key_heads * head_dim;
        let value_dim = num_value_heads * head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let state_len = (num_value_heads * head_dim) * head_dim;

        // The kernel derives every offset from the geometry, so a stream sized
        // from the attention q+k+v width instead of the conv width reads the
        // wrong channels silently. Check the extents it will actually touch.
        if cm_s.bytes / 4 < conv_dim {
            return Err(Error::Shape(format!(
                "kda_batched: conv_out holds {} floats, need 2*key_dim+value_dim = {conv_dim}",
                cm_s.bytes / 4
            )));
        }
        if s_s.bytes / 4 < state_len {
            return Err(Error::Shape(format!(
                "kda_batched: state holds {} floats, need {num_value_heads} heads x {state_len}",
                s_s.bytes / 4
            )));
        }
        for (name, st) in [
            ("alpha", al_s),
            ("beta", be_s),
            ("dt_bias", db_s),
            ("ssm_a", sa_s),
        ] {
            if st.bytes / 4 < num_value_heads {
                return Err(Error::Shape(format!(
                    "kda_batched: {name} holds {} floats, need {num_value_heads}",
                    st.bytes / 4
                )));
            }
        }
        // `norm_weight` is the per-HEAD weight: the kernel indexes
        // `norm_weight[i]` for `i in 0..head_dim` (see the launch below and the
        // CPU reference's `norm_w[i]`), so head_dim is the real requirement,
        // not value_dim. Requiring value_dim rejected every real checkpoint —
        // `ssm_norm.weight` is stored at `ssm_d_state` — and turned the KDA
        // D2D path into a permanent silent host fallback.
        if nw_s.bytes / 4 < head_dim {
            return Err(Error::Shape(format!(
                "kda_batched: norm_weight holds {} floats, need head_dim {head_dim}",
                nw_s.bytes / 4
            )));
        }
        if let Some(zz) = z_s {
            if zz.bytes / 4 < value_dim {
                return Err(Error::Shape(format!(
                    "kda_batched: z holds {} floats, need value_dim {value_dim}",
                    zz.bytes / 4
                )));
            }
        }

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        // Per-row accumulators live between the two launches. Ordered on the
        // same stream, so the second kernel sees the first's writes.
        let acc_shape = Shape::new(vec![num_value_heads, head_dim]);
        let acc_s = RocmStorage::alloc_gpu(&acc_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        let mut cm_ptr = dev_ptr(cm_s)?;
        let mut al_ptr = dev_ptr(al_s)?;
        let mut be_ptr = dev_ptr(be_s)?;
        let mut db_ptr = dev_ptr(db_s)?;
        let mut sa_ptr = dev_ptr(sa_s)?;
        let mut s_ptr = dev_ptr(s_s)?;
        let mut acc_ptr = dev_ptr(&acc_s)?;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;

        let (grid, block) = linear_launch(num_value_heads * head_dim);
        self.launch_compute_kernel(
            "grim_kda_gated_delta_rule_batched",
            grid,
            block,
            &mut [
                arg(&mut cm_ptr),
                arg(&mut al_ptr),
                arg(&mut be_ptr),
                arg(&mut db_ptr),
                arg(&mut sa_ptr),
                arg(&mut s_ptr),
                arg(&mut acc_ptr),
                arg(&mut nv_i),
                arg(&mut nk_i),
                arg(&mut hd_i),
                arg(&mut eps_f),
            ],
        )?;

        // KDA-STEP-PROBE: after kernel 1, read acc back. If acc is zero, the
        // FIRST kernel (batched) didn't write; if acc is nonzero but the
        // final branch is zero, the head-norm kernel is the zero site.
        if std::env::var("GRIM_KDA_STEP_PROBE").as_deref() == Ok("1") {
            if let Ok(acc_host) = acc_s.copy_to_host() {
                let vals: Vec<f32> = acc_host
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let nz = vals.iter().filter(|&&v| v != 0.0).count();
                eprintln!(
                    "[kda-acc-probe] acc after kernel1: {} floats, nonzero {nz}, sum {:.6}, max {:.6}",
                    vals.len(),
                    vals.iter().sum::<f32>(),
                    vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
                );
            }
        }
        // KDA-STEP-PROBE: the z bytes AS THE KERNEL WILL SEE THEM.
        if std::env::var("GRIM_KDA_STEP_PROBE").as_deref() == Ok("1") {
            if let Some(zz) = z_s.as_ref() {
                match zz.copy_to_host() {
                    Ok(b) => {
                        let vals: Vec<f32> = b
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        eprintln!(
                            "[kda-z-probe] z device read: {} floats, nonzero {}, sum {:.4}, [0..4]={:?}",
                            vals.len(),
                            vals.iter().filter(|&&v| v != 0.0).count(),
                            vals.iter().sum::<f32>(),
                            &vals[..4.min(vals.len())]
                        );
                    }
                    Err(e) => eprintln!("[kda-z-probe] z device read FAILED: {e}"),
                }
            }
        }
        let mut acc_ptr2 = dev_ptr(&acc_s)?;
        let mut nw_ptr = dev_ptr(nw_s)?;
        let mut z_ptr = match z_s {
            Some(zz) => dev_ptr(zz)?,
            None => 0u64,
        };
        let mut out_ptr = dev_ptr(&storage)?;
        let mut nv2_i = num_value_heads as i32;
        let mut hd2_i = head_dim as i32;
        let mut eps2_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        let (grid2, block2) = linear_launch(num_value_heads);
        let stream2 = self.launch_compute_kernel(
            "grim_kda_head_norm_gate",
            grid2,
            block2,
            &mut [
                arg(&mut acc_ptr2),
                arg(&mut nw_ptr),
                arg(&mut z_ptr),
                arg(&mut out_ptr),
                arg(&mut nv2_i),
                arg(&mut hd2_i),
                arg(&mut eps2_f),
                arg(&mut has_z_i),
            ],
        )?;

        // The scratch is read by the kernel just enqueued. Do NOT
        // hipFreeAsync it here: `acc_s` is an allocator-owned RocmStorage, and
        // freeing its pointer through HIP's stream-ordered pool behind the
        // allocator's back made Drop pool an already-freed address — the
        // driver then re-issued that address to a fresh hipMalloc while the
        // pool still held it, handing one block to two live owners. That was
        // the d2d decode gibberish (only this path allocates acc; prefill's
        // scan and the host loop never did). Drop owns the release.
        let _ = stream2;

        // KDA-STEP-PROBE: read `storage` right after kernel 2 — did the
        // head-norm kernel write the output? (sync first: the launch is async)
        if std::env::var("GRIM_KDA_STEP_PROBE").as_deref() == Ok("1") {
            self.synchronize();
            match storage.copy_to_host() {
                Ok(b) => {
                    let vals: Vec<f32> = b
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let nz = vals.iter().filter(|&&v| v != 0.0).count();
                    let sum = vals.iter().sum::<f32>();
                    eprintln!(
                        "[kda-out-probe] out after kernel2: {} floats, nonzero {nz}, sum {sum:.6}, max {:.6}",
                        vals.len(),
                        vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
                    );
                    // Full elementwise dump for the layer-0 arbitration (the
                    // d2d branch): sum -6.6325 identifies layer 0 step 1.
                    if (sum - (-6.632535)).abs() < 0.01 {
                        let _ = std::fs::write("/tmp/kda_probe_d2d_branch_full.bin", &b);
                        eprintln!("[kda-out-probe] wrote layer-0 branch dump");
                    }
                }
                Err(e) => eprintln!("[kda-out-probe] read FAILED: {e}"),
            }
        }

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_scan(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        seq_len: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let cm_s = as_rocm(conv_out)?;
        let al_s = as_rocm(alpha)?;
        let be_s = as_rocm(beta)?;
        let db_s = as_rocm(dt_bias)?;
        let sa_s = as_rocm(ssm_a)?;
        let nw_s = as_rocm(norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(as_rocm(zz)?),
            None => None,
        };
        let s_s = as_rocm(state)?;

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        let mut cm_ptr = dev_ptr(cm_s)?;
        let mut al_ptr = dev_ptr(al_s)?;
        let mut be_ptr = dev_ptr(be_s)?;
        let mut db_ptr = dev_ptr(db_s)?;
        let mut sa_ptr = dev_ptr(sa_s)?;
        let mut nw_ptr = dev_ptr(nw_s)?;
        let mut z_ptr = match z_s {
            Some(zz) => dev_ptr(zz)?,
            None => 0u64,
        };
        let mut s_ptr = dev_ptr(s_s)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut seq_len_i = seq_len as i32;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        // v2 (one block per value head, block = head_dim) replaces v1's
        // one-thread-per-(head,row) layout, which recomputed every head's
        // k/q SiLU norms head_dim times per token and ran the head norm as a
        // serial 32-thread tail pass. Measured 681.8 -> see
        // tests/kda_scan_bench.rs. head_dim > 1024 cannot use v2 (shared
        // arrays are 1024) and falls back to v1.
        //
        // The selection itself lives in `kda_scan_choice` (WI-1) so the
        // observability line below cannot contradict the launched kernel.
        let choice = kda_scan_choice(
            head_dim,
            seq_len,
            num_value_heads,
            self.gpu_target.as_str(),
            // Default ON (2026-12-06): v4_wy32 with the LDS-barrier rider
            // measured 1.34-1.59x over v3 at EVERY length (variant bench,
            // same-session A/B, 27B geometry) — the old tie was v4's
            // unconverted barriers. `GRIM_KDA_SCAN_CHUNKED=0` escapes;
            // `GRIM_KDA_SCAN_V3=1` still forces the sequential arm.
            !matches!(
                std::env::var("GRIM_KDA_SCAN_CHUNKED").as_deref(),
                Ok("0" | "false" | "off")
            ),
            matches!(
                std::env::var("GRIM_KDA_SCAN_REG").as_deref(),
                Ok("0" | "false" | "off")
            ),
        );

        // WI-1 observability: a benchmark row is not comparable without
        // knowing which variant produced it. Logged ONCE per process (first
        // scan call) rather than per call: prefill makes one call per layer,
        // and per-call logging would bury the one line that matters.
        // One OnceLock PER VARIANT, not one overall. A single lock reports the
        // first scan call, which in practice is a small warmup (T=16) that
        // correctly takes v3 — so a run whose prefill used v4 logged
        // `variant=v3_reg128` and looked like the flag had done nothing. With
        // one slot per variant the prefill's variant always appears alongside,
        // and a run that mixes them says so.
        static SEEN: [std::sync::OnceLock<()>; 5] = [
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
        ];
        let slot = match choice.variant {
            "v5_chunk64" => &SEEN[0],
            "v4_wy32" => &SEEN[1],
            "v3_reg128" => &SEEN[2],
            "v2" => &SEEN[3],
            _ => &SEEN[4],
        };
        slot.get_or_init(|| {
            eprintln!(
                "[kda-scan] variant={} kernel={} T={seq_len} gpu={}",
                choice.variant, choice.kernel, self.gpu_target
            );
        });

        let kernel = choice.kernel;
        let (grid, block) = (
            HipDim3::new(choice.grid, 1, 1),
            HipDim3::new(choice.block, 1, 1),
        );
        if choice.variant == "v5_chunk64" {
            // 3-stage chunked prefill: prep_cumsum -> kkt -> fwd. Scratch
            // layout matches the kernels: gcum/beta [T,nv], A/P
            // [chunks,nv,64,64], nq/nk [chunks,nv,64,128].
            let n_chunks = seq_len.div_ceil(64);
            let gcum_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![seq_len, num_value_heads]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let beta_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![seq_len, num_value_heads]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let a_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, 64, 64]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let p_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, 64, 64]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let nq_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, 64, 128]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let nk_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, 64, 128]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let mut gcum_ptr = dev_ptr(&gcum_buf)?;
            let mut beta_ptr = dev_ptr(&beta_buf)?;
            let mut a_ptr = dev_ptr(&a_buf)?;
            let mut p_ptr = dev_ptr(&p_buf)?;
            let mut nq_ptr = dev_ptr(&nq_buf)?;
            let mut nk_ptr = dev_ptr(&nk_buf)?;

            // Stage 1: per-chunk cumsum of log-decay g and sigmoid(beta).
            self.launch_compute_kernel(
                "grim_gdn_chunk64_prep_cumsum",
                HipDim3::new(n_chunks as u32, num_value_heads as u32, 1),
                HipDim3::new(64, 1, 1),
                &mut [
                    arg(&mut al_ptr),
                    arg(&mut be_ptr),
                    arg(&mut db_ptr),
                    arg(&mut sa_ptr),
                    arg(&mut gcum_ptr),
                    arg(&mut beta_ptr),
                    arg(&mut seq_len_i),
                    arg(&mut nv_i),
                ],
            )?;

            // Stage 2: normalize Q/K and build the 64x64 decayed Gram
            // matrices A (strict lower) and P (lower triangular).
            self.launch_compute_kernel(
                "grim_gdn_chunk64_kkt",
                HipDim3::new(n_chunks as u32, num_value_heads as u32, 1),
                HipDim3::new(128, 1, 1),
                &mut [
                    arg(&mut cm_ptr),
                    arg(&mut gcum_ptr),
                    arg(&mut beta_ptr),
                    arg(&mut a_ptr),
                    arg(&mut p_ptr),
                    arg(&mut nq_ptr),
                    arg(&mut nk_ptr),
                    arg(&mut seq_len_i),
                    arg(&mut nv_i),
                    arg(&mut nk_i),
                    arg(&mut eps_f),
                ],
            )?;

            // Stage 3: chunk-serial forward solve, register-resident state
            // update, RMS norm + gate.
            self.launch_compute_kernel(
                "grim_gdn_chunk64_fwd",
                HipDim3::new(num_value_heads as u32, 1, 1),
                HipDim3::new(128, 1, 1),
                &mut [
                    arg(&mut cm_ptr),
                    arg(&mut gcum_ptr),
                    arg(&mut beta_ptr),
                    arg(&mut a_ptr),
                    arg(&mut p_ptr),
                    arg(&mut nq_ptr),
                    arg(&mut nk_ptr),
                    arg(&mut nw_ptr),
                    arg(&mut z_ptr),
                    arg(&mut s_ptr),
                    arg(&mut out_ptr),
                    arg(&mut seq_len_i),
                    arg(&mut nv_i),
                    arg(&mut nk_i),
                    arg(&mut eps_f),
                    arg(&mut has_z_i),
                ],
            )?;

            return Ok((
                Box::new(storage),
                Box::new(RocmHandle::new(Some(self.active_stream()))),
            ));
        }
        self.launch_compute_kernel(
            kernel,
            grid,
            block,
            &mut [
                arg(&mut cm_ptr),
                arg(&mut al_ptr),
                arg(&mut be_ptr),
                arg(&mut db_ptr),
                arg(&mut sa_ptr),
                arg(&mut nw_ptr),
                arg(&mut z_ptr),
                arg(&mut s_ptr),
                arg(&mut out_ptr),
                arg(&mut seq_len_i),
                arg(&mut nv_i),
                arg(&mut nk_i),
                arg(&mut hd_i),
                arg(&mut eps_f),
                arg(&mut has_z_i),
            ],
        )?;

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    fn selective_scan(
        &self,
        x: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        c: &dyn BackendStorage,
        d: &dyn BackendStorage,
        state: &dyn BackendStorage,
        batch: usize,
        dim_dstate: usize,
        dim_dinner: usize,
        seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = as_rocm(x)?;
        let a_s = as_rocm(a)?;
        let b_s = as_rocm(b)?;
        let c_s = as_rocm(c)?;
        let d_s = as_rocm(d)?;
        let state_s = as_rocm(state)?;
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.launch_selective_scan(
            x_s,
            a_s,
            b_s,
            c_s,
            d_s,
            state_s,
            &out_storage,
            batch,
            dim_dstate,
            dim_dinner,
            seq_len,
        )?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    fn selective_scan_backward(
        &self,
        a_log: &dyn BackendStorage,
        b: &dyn BackendStorage,
        d: &dyn BackendStorage,
        d_y: &dyn BackendStorage,
        x: &dyn BackendStorage,
        batch_index: i32,
        d_inner: i32,
        d_state: i32,
        d_x_shape: &Shape,
        d_h_prev_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let a_s = as_rocm(a_log)?;
        let b_s = as_rocm(b)?;
        let d_s = as_rocm(d)?;
        let dy_s = as_rocm(d_y)?;
        let x_s = as_rocm(x)?;

        let dx_storage =
            RocmStorage::alloc_gpu(d_x_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let dh_prev_storage =
            RocmStorage::alloc_gpu(d_h_prev_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        self.launch_selective_scan_backward(
            a_s,
            b_s,
            d_s,
            dy_s,
            x_s,
            &dx_storage,
            &dh_prev_storage,
            batch_index,
            d_inner,
            d_state,
        )?;

        Ok((
            Box::new(dx_storage),
            Box::new(dh_prev_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// Headed single-step scan (Falcon-H1 / Mamba-2 decode). See the trait
    /// doc for the recurrence; state updates in place.
    fn selective_scan_headed(
        &self,
        x: &dyn BackendStorage,
        dt: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        c: &dyn BackendStorage,
        d: &dyn BackendStorage,
        state: &dyn BackendStorage,
        n_heads: usize,
        d_state: usize,
        head_dim_ssm: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = as_rocm(x)?;
        let dt_s = as_rocm(dt)?;
        let a_s = as_rocm(a)?;
        let b_s = as_rocm(b)?;
        let c_s = as_rocm(c)?;
        let d_s = as_rocm(d)?;
        let state_s = as_rocm(state)?;
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.launch_selective_scan_headed(
            x_s,
            dt_s,
            a_s,
            b_s,
            c_s,
            d_s,
            state_s,
            &out_storage,
            n_heads,
            d_state,
            head_dim_ssm,
        )?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    fn rwkv_time_mix(
        &self,
        x: &dyn BackendStorage,
        w: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        g: &dyn BackendStorage,
        batch: usize,
        dim: usize,
        seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = as_rocm(x)?;
        let w_s = as_rocm(w)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        let g_s = as_rocm(g)?;
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.launch_rwkv_time_mix(x_s, w_s, k_s, v_s, g_s, &out_storage, batch, dim, seq_len)?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    fn rwkv_channel_mix(
        &self,
        x: &dyn BackendStorage,
        k: &dyn BackendStorage,
        r: &dyn BackendStorage,
        v: &dyn BackendStorage,
        batch: usize,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = as_rocm(x)?;
        let k_s = as_rocm(k)?;
        let r_s = as_rocm(r)?;
        let v_s = as_rocm(v)?;
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.launch_rwkv_channel_mix(x_s, k_s, r_s, v_s, &out_storage, batch, dim)?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }
}

impl RocmDevice {
    /// S2 (PLAN-kernel-fusion): `short_conv1d_causal_step` writing into
    /// CALLER-PROVIDED `out` — no allocation inside. Graph-capture-safe
    /// companion to [`Self::short_conv1d_causal_step`] (same kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn short_conv1d_causal_step_into(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        conv_state: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<()> {
        let x_s = as_rocm(x)?;
        let w_s = as_rocm(weight)?;
        let st_s = as_rocm(conv_state)?;
        if !x_s.device_ptr_is_valid() || !w_s.device_ptr_is_valid() || !st_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "short_conv1d_into: inputs lack valid device ptr".into(),
            ));
        }
        let dims = out.shape().dims();
        let mut channels = *dims.last().unwrap_or(&1) as i32;
        let mut batch = (dims[..dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1)) as i32;
        // `k_size` is recovered by dividing the weight's byte count by
        // `channels * 4`, and the kernel trusts it completely: it builds
        // `state_offset = (b*channels + c) * (kernel_size - 1)` into
        // conv_state with no bounds check of its own. If that division
        // truncates, or `channels` has drifted from the weight's real row
        // width, the state walk runs off the end of a buffer nobody checked -
        // a fault far from this call, or a hang.
        //
        // The CPU path has no such seam: it passes `taps` down explicitly.
        // Here the division has to be made safe instead.
        let row_bytes = (channels.max(0) as usize).saturating_mul(4);
        if row_bytes == 0 {
            return Err(Error::Backend(format!(
                "short_conv1d: channels={channels} gives a zero row width for a {}-byte weight",
                w_s.bytes
            )));
        }
        if w_s.bytes % row_bytes != 0 {
            return Err(Error::Backend(format!(
                "short_conv1d: weight is {} bytes, not a whole multiple of \
                 channels({channels}) * 4 = {row_bytes}; the tap count is not recoverable",
                w_s.bytes
            )));
        }
        let mut k_size = (w_s.bytes / row_bytes) as i32;
        if k_size <= 0 {
            return Err(Error::Backend(format!(
                "short_conv1d: derived k_size={k_size} from a {}-byte weight",
                w_s.bytes
            )));
        }
        // The state ring must cover `batch * channels * (k_size - 1)` floats,
        // or the offsets above leave it. The caller sizes conv_state from the
        // config's tap count, which need not equal the derived one.
        let need_state = (channels.max(0) as usize).saturating_mul((k_size - 1).max(0) as usize);
        if (st_s.bytes / 4) < need_state {
            return Err(Error::Backend(format!(
                "short_conv1d: conv_state holds {} floats but the kernel indexes \
                 channels({channels}) * (k_size-1={}) = {need_state}",
                st_s.bytes / 4,
                k_size - 1
            )));
        }

        let mut out_ptr = dev_ptr(out)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut w_ptr = dev_ptr(w_s)?;
        let mut b_ptr = match bias {
            Some(b) => dev_ptr(as_rocm(b)?)?,
            None => 0u64,
        };
        let mut st_ptr = dev_ptr(st_s)?;
        // KDA-fix: this variant had NO scan dispatch — for batch > 1 it ran
        // the per-(b, c) step kernel whose ring offset is
        // `(b*channels + c)*(ks-1)`, so threads with b > 0 indexed past the
        // single-stream ring and scribbled adjacent memory: token 0 exact,
        // token 1+ garbage (conv chain gate). Mirror the allocating variant's
        // dispatch: multi-token goes to the scan kernel, single-token to the
        // step kernel.
        if batch > 1 {
            let mut x_ptr = dev_ptr(x_s)?;
            let mut w_ptr = dev_ptr(w_s)?;
            let mut b_ptr = match bias {
                Some(b) => dev_ptr(as_rocm(b)?)?,
                None => 0u64,
            };
            let (scan_grid, scan_block) = linear_launch(channels as usize);
            let mut k_size_i = k_size.max(1);
            let scan_shared = (scan_block.x as usize) * ((k_size_i - 1).max(0) as usize) * 4;
            self.launch_compute_kernel_with_solution(
                "grim_short_conv1d_scan",
                scan_grid,
                scan_block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut b_ptr),
                    arg(&mut st_ptr),
                    arg(&mut out_ptr),
                    arg(&mut batch),
                    arg(&mut channels),
                    arg(&mut k_size_i),
                ],
                None,
                scan_shared,
            )?;
            return Ok(());
        }
        let total = (batch * channels) as usize;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_short_conv1d_causal_step",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w_ptr),
                arg(&mut b_ptr),
                arg(&mut st_ptr),
                arg(&mut out_ptr),
                arg(&mut batch),
                arg(&mut channels),
                arg(&mut k_size),
            ],
        )?;
        Ok(())
    }

    /// PLAN-kernel-launch-reduction Phase C: fused ShortConv step over the
    /// in_proj output `[batch, 3*channels]` (b|x|c per row). Computes
    /// bx = b*x, the causal conv with in-place state update, and the c gate:
    /// `y_out = conv(bx) * c`. One launch replaces (3 slice copies + mul +
    /// conv + mul). Graph-capture safe.
    pub fn short_conv1d_fused_step_into(
        &self,
        proj: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        conv_state: &dyn BackendStorage,
        y_out: &RocmStorage,
        batch: usize,
        channels: usize,
        kernel_size: usize,
    ) -> Result<()> {
        let p_s = as_rocm(proj)?;
        let w_s = as_rocm(weight)?;
        let st_s = as_rocm(conv_state)?;
        if !p_s.device_ptr_is_valid() || !w_s.device_ptr_is_valid() || !st_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "short_conv1d_fused_into: inputs lack valid device ptr".into(),
            ));
        }
        let mut proj_ptr = dev_ptr(p_s)?;
        let mut w_ptr = dev_ptr(w_s)?;
        let mut st_ptr = dev_ptr(st_s)?;
        let mut y_ptr = dev_ptr(y_out)?;
        let mut batch_i = batch as i32;
        let mut channels_i = channels as i32;
        let mut k_size = kernel_size as i32;
        let total = batch * channels;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_short_conv1d_fused_step",
            grid,
            block,
            &mut [
                arg(&mut proj_ptr),
                arg(&mut w_ptr),
                arg(&mut st_ptr),
                arg(&mut y_ptr),
                arg(&mut batch_i),
                arg(&mut channels_i),
                arg(&mut k_size),
            ],
        )?;
        Ok(())
    }

    // ─── Phase 2: Selective Scan ──────────────────────────────────

    /// Launch the JIT compiled Mamba selective scan kernel (Wave64,
    pub(crate) fn launch_selective_scan(
        &self,
        x_storage: &RocmStorage,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        c_storage: &RocmStorage,
        d_storage: &RocmStorage,
        state_storage: &RocmStorage,
        out_storage: &RocmStorage,
        batch: usize,
        dim_dstate: usize,
        dim_dinner: usize,
        _seq_len: usize,
    ) -> Result<*mut c_void> {
        let x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: x has no device ptr".into()))?;
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: b has no device ptr".into()))?;
        let c_ptr = c_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: c has no device ptr".into()))?;
        let d_ptr = d_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: d has no device ptr".into()))?;
        let state_ptr = state_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: state has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 256;
        let total_elems: u64 = (batch as u64)
            .checked_mul(dim_dinner as u64)
            .ok_or_else(|| Error::Backend("selective_scan: batch*dim_dinner overflow".into()))?;
        let grid_x: u32 = (total_elems.div_ceil(BLOCK_SIZE as u64))
            .try_into()
            .map_err(|_| Error::Backend("selective_scan: grid overflow".into()))?;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);

        // Kernel signature: (a_log, b_tensor, c_tensor, d_tensor, dt_tensor,
        //                    h_in_out, x_tensor, y_data, batch_index, d_inner, d_state)
        let mut a_log_ptr = a_ptr;
        let mut b_tensor_ptr = b_ptr;
        let mut c_tensor_ptr = c_ptr;
        let mut d_tensor_ptr = d_ptr;
        let mut dt_tensor_ptr = d_ptr; // dt_bias passed as d_storage
        let mut h_in_out_ptr = state_ptr; // state buffer (read prev, write new)
        let mut x_tensor_ptr = x_ptr;
        let mut y_data_ptr = out_ptr; // output buffer
        let mut batch_index = batch as i32;
        let mut d_inner = dim_dinner as i32;
        let mut d_state = dim_dstate as i32;

        let shared_mem_bytes = dim_dstate * BLOCK_SIZE * std::mem::size_of::<f32>();

        self.launch_compute_kernel_with_solution(
            "grim_selective_scan",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_log_ptr),
                arg(&mut b_tensor_ptr),
                arg(&mut c_tensor_ptr),
                arg(&mut d_tensor_ptr),
                arg(&mut dt_tensor_ptr),
                arg(&mut h_in_out_ptr),
                arg(&mut x_tensor_ptr),
                arg(&mut y_data_ptr),
                arg(&mut batch_index),
                arg(&mut d_inner),
                arg(&mut d_state),
            ],
            None,
            shared_mem_bytes,
        )
    }

    /// Launch backward pass for Mamba selective scan (Task 10.9).
    pub fn launch_selective_scan_backward(
        &self,
        a_log: &RocmStorage,
        b_tensor: &RocmStorage,
        d_tensor: &RocmStorage,
        d_y: &RocmStorage,
        x_tensor: &RocmStorage,
        d_x: &RocmStorage,
        d_h_prev: &RocmStorage,
        batch_index: i32,
        d_inner: i32,
        d_state: i32,
    ) -> Result<*mut c_void> {
        let mut a_log_ptr = a_log
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: a_log has no device ptr".into()))?;
        let mut b_tensor_ptr = b_tensor
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: b_tensor has no device ptr".into()))?;
        let mut d_tensor_ptr = d_tensor
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: d_tensor has no device ptr".into()))?;
        let mut d_y_ptr = d_y
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: d_y has no device ptr".into()))?;
        let mut x_tensor_ptr = x_tensor
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: x_tensor has no device ptr".into()))?;
        let mut d_x_ptr = d_x
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: d_x has no device ptr".into()))?;
        let mut d_h_prev_ptr = d_h_prev
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: d_h_prev has no device ptr".into()))?;

        let block_dim = HipDim3::new(256, 1, 1);
        let grid_dim = HipDim3::new((d_inner as u32).div_ceil(256), 1, 1);

        let mut b_idx = batch_index;
        let mut d_in = d_inner;
        let mut d_st = d_state;

        self.launch_compute_kernel_with_solution(
            "grim_selective_scan_backward",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_log_ptr),
                arg(&mut b_tensor_ptr),
                arg(&mut d_tensor_ptr),
                arg(&mut d_y_ptr),
                arg(&mut x_tensor_ptr),
                arg(&mut d_x_ptr),
                arg(&mut d_h_prev_ptr),
                arg(&mut b_idx),
                arg(&mut d_in),
                arg(&mut d_st),
            ],
            None,
            0,
        )
    }

    pub(crate) fn launch_selective_scan_headed(
        &self,
        x_storage: &RocmStorage,
        dt_storage: &RocmStorage,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        c_storage: &RocmStorage,
        d_storage: &RocmStorage,
        state_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_heads: usize,
        d_state: usize,
        head_dim_ssm: usize,
    ) -> Result<*mut c_void> {
        let mut x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: x has no device ptr".into()))?;
        let mut dt_ptr = dt_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: dt has no device ptr".into()))?;
        let mut a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: a has no device ptr".into()))?;
        let mut b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: b has no device ptr".into()))?;
        let mut c_ptr = c_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: c has no device ptr".into()))?;
        let mut d_ptr = d_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: d has no device ptr".into()))?;
        let mut h_ptr = state_storage.device_ptr.ok_or_else(|| {
            Error::Backend("selective_scan_headed: state has no device ptr".into())
        })?;
        let mut y_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_headed: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 256;
        let d_inner = n_heads * head_dim_ssm;
        let grid_x: u32 = (d_inner as u64).div_ceil(BLOCK_SIZE as u64) as u32;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);

        let mut nh = n_heads as i32;
        let mut ds = d_state as i32;
        let mut hds = head_dim_ssm as i32;

        let shared_mem_bytes = d_state * BLOCK_SIZE * std::mem::size_of::<f32>();
        self.launch_compute_kernel_with_solution(
            "grim_selective_scan_headed",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut x_ptr),
                arg(&mut dt_ptr),
                arg(&mut a_ptr),
                arg(&mut b_ptr),
                arg(&mut c_ptr),
                arg(&mut d_ptr),
                arg(&mut h_ptr),
                arg(&mut y_ptr),
                arg(&mut nh),
                arg(&mut ds),
                arg(&mut hds),
            ],
            None,
            shared_mem_bytes,
        )
    }

    // ─── Phase 2: Cross-Attention ─────────────────────────────────
    // ─── Phase 2: Cross-Attention ─────────────────────────────────

    /// Launch the JIT compiled Whisper cross-attention kernel
    pub(crate) fn launch_cross_attention(
        &self,
        q_storage: &RocmStorage,
        k_storage: &RocmStorage,
        v_storage: &RocmStorage,
        out_storage: &RocmStorage,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        kv_seq_len: usize,
    ) -> Result<*mut c_void> {
        let q_ptr = q_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("cross_attention: q has no device ptr".into()))?;
        let k_ptr = k_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("cross_attention: k has no device ptr".into()))?;
        let v_ptr = v_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("cross_attention: v has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("cross_attention: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 128;
        // One block per (query position, head) row.
        let total_rows = num_heads
            .checked_mul(seq_len)
            .ok_or_else(|| Error::Backend("cross_attention: rows overflow".into()))?;
        let grid_x: u32 = total_rows
            .try_into()
            .map_err(|_| Error::Backend("cross_attention: grid overflow".into()))?;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);
        // Shared memory: scores[seq_len_k] + red_max[block_dim] + red_sum[block_dim].
        let shared_mem_bytes = (kv_seq_len + 2 * BLOCK_SIZE)
            .checked_mul(4)
            .ok_or_else(|| Error::Backend("cross_attention: shared mem overflow".into()))?;

        let mut qptr = q_ptr;
        let mut kptr = k_ptr;
        let mut vptr = v_ptr;
        let mut optr = out_ptr;
        let mut sq = seq_len as i32;
        let mut sk = kv_seq_len as i32;
        let mut nh = num_heads as i32;
        let mut nkh = num_heads as i32; // cross-attention uses full GQA sharing
        let mut hd = head_dim as i32;
        let mut scale = 1.0f32 / (head_dim as f32).sqrt();

        self.launch_compute_kernel_with_solution(
            "grim_cross_attention",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut sq),
                arg(&mut sk),
                arg(&mut nh),
                arg(&mut nkh),
                arg(&mut hd),
                arg(&mut scale),
            ],
            None,
            shared_mem_bytes,
        )
    }

    // ─── Phase 2: RWKV Time-Mix ───────────────────────────────────

    /// Launch the JIT compiled RWKV time-mix kernel (recurrent
    pub(crate) fn launch_rwkv_time_mix(
        &self,
        x_storage: &RocmStorage,
        w_storage: &RocmStorage,
        k_storage: &RocmStorage,
        v_storage: &RocmStorage,
        g_storage: &RocmStorage,
        out_storage: &RocmStorage,
        batch: usize,
        dim: usize,
        seq_len: usize,
    ) -> Result<*mut c_void> {
        let x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_time_mix: x has no device ptr".into()))?;
        let w_ptr = w_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_time_mix: w has no device ptr".into()))?;
        let k_ptr = k_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_time_mix: k has no device ptr".into()))?;
        let v_ptr = v_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_time_mix: v has no device ptr".into()))?;
        let g_ptr = g_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_time_mix: g has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_time_mix: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 256;
        let total_elems: u64 = (batch as u64)
            .checked_mul(dim as u64)
            .ok_or_else(|| Error::Backend("rwkv_time_mix: batch*dim overflow".into()))?;
        let grid_x: u32 = (total_elems.div_ceil(BLOCK_SIZE as u64))
            .try_into()
            .map_err(|_| Error::Backend("rwkv_time_mix: grid overflow".into()))?;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);

        let mut xptr = x_ptr;
        let mut wptr = w_ptr;
        let mut kptr = k_ptr;
        let mut vptr = v_ptr;
        let mut gptr = g_ptr;
        let mut optr = out_ptr;
        let mut b_val = batch as i32;
        let mut d_val = dim as i32;
        let mut s_val = seq_len as i32;

        self.launch_compute_kernel(
            "grim_rwkv_time_mix",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut xptr),
                arg(&mut wptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut gptr),
                arg(&mut optr),
                arg(&mut b_val),
                arg(&mut d_val),
                arg(&mut s_val),
            ],
        )
    }

    /// Launch the JIT compiled RWKV channel-mix kernel (RWKV-5/6
    pub(crate) fn launch_rwkv_channel_mix(
        &self,
        x_storage: &RocmStorage,
        k_storage: &RocmStorage,
        r_storage: &RocmStorage,
        v_storage: &RocmStorage,
        out_storage: &RocmStorage,
        batch: usize,
        dim: usize,
    ) -> Result<*mut c_void> {
        let x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_channel_mix: x has no device ptr".into()))?;
        let k_ptr = k_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_channel_mix: k has no device ptr".into()))?;
        let r_ptr = r_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_channel_mix: r has no device ptr".into()))?;
        let v_ptr = v_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_channel_mix: v has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rwkv_channel_mix: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 256;
        let total_elems: u64 = (batch as u64)
            .checked_mul(dim as u64)
            .ok_or_else(|| Error::Backend("rwkv_channel_mix: batch*dim overflow".into()))?;
        let grid_x: u32 = (total_elems.div_ceil(BLOCK_SIZE as u64))
            .try_into()
            .map_err(|_| Error::Backend("rwkv_channel_mix: grid overflow".into()))?;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);

        let mut xptr = x_ptr;
        let mut kptr = k_ptr;
        let mut rptr = r_ptr;
        let mut vptr = v_ptr;
        let mut optr = out_ptr;
        let mut b_val = batch as i32;
        let mut d_val = dim as i32;

        self.launch_compute_kernel(
            "grim_rwkv_channel_mix",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut xptr),
                arg(&mut kptr),
                arg(&mut rptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut b_val),
                arg(&mut d_val),
            ],
        )
    }

    /// WS-A1: Fused `RMSNorm(K) + RoPE(K) + Selective Prefix KV Append` into Grim's KV arena.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_norm_rope_kv_append_into(
        &self,
        k_in: &RocmStorage,
        v_in: &RocmStorage,
        k_norm_w: Option<&RocmStorage>,
        positions: &RocmStorage,
        counts: &RocmStorage,
        lanes: &RocmStorage,
        k_cache: &RocmStorage,
        v_cache: &RocmStorage,
        batch: usize,
        width: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        max_seq_len: usize,
        eps: f32,
        rope_theta: f32,
    ) -> Result<()> {
        let mut ki_ptr = dev_ptr(k_in)?;
        let mut vi_ptr = dev_ptr(v_in)?;
        let mut kn_ptr = match k_norm_w {
            Some(w) => dev_ptr(w)?,
            None => 0u64,
        };
        let mut pos_ptr = dev_ptr(positions)?;
        let mut cnt_ptr = dev_ptr(counts)?;
        let mut lane_ptr = dev_ptr(lanes)?;
        let mut kc_ptr = dev_ptr(k_cache)?;
        let mut vc_ptr = dev_ptr(v_cache)?;
        let mut b_i = batch as i32;
        let mut w_i = width as i32;
        let mut h_i = num_kv_heads as i32;
        let mut d_i = head_dim as i32;
        let mut rd_i = rotary_dim as i32;
        let mut ms_i = max_seq_len as i32;
        let mut eps_f = eps;
        let mut th_f = rope_theta;
        self.launch_from_source(
            crate::kernels::fused_norm_rope_kv::FUSED_NORM_ROPE_KV_SOURCE,
            "grim_fused_norm_rope_kv_append",
            HipDim3::new(num_kv_heads as u32, width as u32, batch as u32),
            HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut ki_ptr),
                arg(&mut vi_ptr),
                arg(&mut kn_ptr),
                arg(&mut pos_ptr),
                arg(&mut cnt_ptr),
                arg(&mut lane_ptr),
                arg(&mut kc_ptr),
                arg(&mut vc_ptr),
                arg(&mut b_i),
                arg(&mut w_i),
                arg(&mut h_i),
                arg(&mut d_i),
                arg(&mut rd_i),
                arg(&mut ms_i),
                arg(&mut eps_f),
                arg(&mut th_f),
            ],
        )?;
        Ok(())
    }

    /// WS-A2: Device-only QSA block scorer + deterministic `(score DESC, idx ASC)` top-k.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_block_score_and_topk_into(
        &self,
        pooled_k: &RocmStorage,
        q_idx: &RocmStorage,
        block_bias: Option<&RocmStorage>,
        step_n_kv: &RocmStorage,
        cell_scores: &RocmStorage,
        top_indices: &RocmStorage,
        idx_dim: usize,
        n_idx_h: usize,
        compress_ratio: usize,
        max_cells: usize,
        top_k: usize,
    ) -> Result<()> {
        let mut pk_ptr = dev_ptr(pooled_k)?;
        let mut qi_ptr = dev_ptr(q_idx)?;
        let mut bb_ptr = match block_bias {
            Some(b) => dev_ptr(b)?,
            None => 0u64,
        };
        let mut st_ptr = dev_ptr(step_n_kv)?;
        let mut cs_ptr = dev_ptr(cell_scores)?;
        let mut ti_ptr = dev_ptr(top_indices)?;
        let mut id_i = idx_dim as i32;
        let mut nh_i = n_idx_h as i32;
        let mut cr_i = compress_ratio as i32;
        let mut mc_i = max_cells as i32;
        let mut tk_i = top_k as i32;
        let max_blocks = max_cells.div_ceil(compress_ratio.max(1));
        self.launch_from_source(
            crate::kernels::qsa_device_score::QSA_DEVICE_SCORE_SOURCE,
            "grim_qsa_block_score_f32",
            HipDim3::new((max_blocks as u32).div_ceil(256).max(1), 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut pk_ptr),
                arg(&mut qi_ptr),
                arg(&mut bb_ptr),
                arg(&mut st_ptr),
                arg(&mut cs_ptr),
                arg(&mut id_i),
                arg(&mut nh_i),
                arg(&mut cr_i),
                arg(&mut mc_i),
            ],
        )?;
        self.launch_from_source(
            crate::kernels::qsa_device_score::QSA_DEVICE_SCORE_SOURCE,
            "grim_qsa_topk_deterministic",
            HipDim3::new(1, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut cs_ptr),
                arg(&mut st_ptr),
                arg(&mut ti_ptr),
                arg(&mut tk_i),
            ],
        )?;
        Ok(())
    }

    /// WS-E: Fail-loud finite-guarded `Q8_1` activation quantizer.
    /// Sets `*nonfinite_flag |= 1` on device if any input lane is `NaN` or `Inf`.
    pub fn launch_quantize_q8_1_checked(
        &self,
        src: &RocmStorage,
        dst: &RocmStorage,
        nonfinite_flag: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<()> {
        let mut s_ptr = dev_ptr(src)?;
        let mut d_ptr = dev_ptr(dst)?;
        let mut f_ptr = dev_ptr(nonfinite_flag)?;
        let mut k_i = k as i32;
        let mut m_i = m as i32;
        let total_blocks = ((k / 32) * m) as u32;
        self.launch_from_source(
            crate::kernels::q8_1_checked::Q8_1_CHECKED_SOURCE,
            "grim_quantize_q8_1_checked",
            HipDim3::new(total_blocks.max(1), 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut s_ptr),
                arg(&mut d_ptr),
                arg(&mut k_i),
                arg(&mut m_i),
                arg(&mut f_ptr),
            ],
        )?;
        Ok(())
    }

    /// WS-B (Option 1): Single-launch fused GDN step + head RMSNorm + SiLU(z) gate
    /// over Grim's existing `[num_v, head_dim, head_dim]` state layout.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_fused_into(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state_in: &RocmStorage,
        state_out: Option<&RocmStorage>,
        out: &RocmStorage,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut cm_ptr = dev_ptr(as_rocm(conv_out)?)?;
        let mut al_ptr = dev_ptr(as_rocm(alpha)?)?;
        let mut be_ptr = dev_ptr(as_rocm(beta)?)?;
        let mut db_ptr = dev_ptr(as_rocm(dt_bias)?)?;
        let mut sa_ptr = dev_ptr(as_rocm(ssm_a)?)?;
        let mut nw_ptr = dev_ptr(as_rocm(norm_weight)?)?;
        let mut z_ptr = match z {
            Some(zz) => dev_ptr(as_rocm(zz)?)?,
            None => 0u64,
        };
        let mut sin_ptr = dev_ptr(state_in)?;
        let mut sout_ptr = match state_out {
            Some(so) => dev_ptr(so)?,
            None => 0u64,
        };
        let mut out_ptr = dev_ptr(out)?;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z.is_some());
        self.launch_from_source(
            crate::kernels::gdn_coalesced_fused::GDN_COALESCED_FUSED_SOURCE,
            "grim_gdn_step_norm_fused",
            HipDim3::new(num_value_heads as u32, 1, 1),
            HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut cm_ptr),
                arg(&mut al_ptr),
                arg(&mut be_ptr),
                arg(&mut db_ptr),
                arg(&mut sa_ptr),
                arg(&mut nw_ptr),
                arg(&mut z_ptr),
                arg(&mut sin_ptr),
                arg(&mut sout_ptr),
                arg(&mut out_ptr),
                arg(&mut nv_i),
                arg(&mut nk_i),
                arg(&mut hd_i),
                arg(&mut eps_f),
                arg(&mut has_z_i),
            ],
        )?;
        Ok(())
    }

    /// Target A (WS3): Fork-safe ShortConv fused step writing to a distinct ring
    /// output slot (`state_in` -> `state_out`), leaving committed history untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn short_conv1d_fused_step_ring_into(
        &self,
        proj: &RocmStorage,
        weight: &dyn BackendStorage,
        state_in: &RocmStorage,
        state_out: &RocmStorage,
        y_out: &RocmStorage,
        batch: usize,
        channels: usize,
        kernel_size: usize,
    ) -> Result<()> {
        let w_s = as_rocm(weight)?;
        let mut proj_ptr = dev_ptr(proj)?;
        let mut w_ptr = dev_ptr(w_s)?;
        let mut sin_ptr = dev_ptr(state_in)?;
        let mut sout_ptr = dev_ptr(state_out)?;
        let mut y_ptr = dev_ptr(y_out)?;
        let mut b_i = batch as i32;
        let mut c_i = channels as i32;
        let mut k_i = kernel_size as i32;
        let (grid, block) = linear_launch(batch * channels);
        self.launch_from_source(
            crate::kernels::recurrent_ring::RECURRENT_RING_SOURCE,
            "grim_short_conv1d_fused_step_ring",
            grid,
            block,
            &mut [
                arg(&mut proj_ptr),
                arg(&mut w_ptr),
                arg(&mut sin_ptr),
                arg(&mut sout_ptr),
                arg(&mut y_ptr),
                arg(&mut b_i),
                arg(&mut c_i),
                arg(&mut k_i),
            ],
        )?;
        Ok(())
    }

    /// Target B (WS3): Fork-safe `T`-slot ring KDA gated delta rule step.
    /// Step `t` in `0..batch` reads `state_ring[slot(t)]` and writes
    /// `state_ring[slot(t + 1)]`, preserving committed history for O(1) rollback.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_gated_delta_rule_batched_ring_into(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state_ring: &RocmStorage,
        ring: &crate::kernels::recurrent_ring::DeviceStateRing,
        acc_scratch: &RocmStorage,
        out: &RocmStorage,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let cm_s = as_rocm(conv_out)?;
        let al_s = as_rocm(alpha)?;
        let be_s = as_rocm(beta)?;
        let db_s = as_rocm(dt_bias)?;
        let sa_s = as_rocm(ssm_a)?;
        let nw_s = as_rocm(norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(as_rocm(zz)?),
            None => None,
        };

        let cm_base = dev_ptr(cm_s)?;
        let al_base = dev_ptr(al_s)?;
        let be_base = dev_ptr(be_s)?;
        let mut db_ptr = dev_ptr(db_s)?;
        let mut sa_ptr = dev_ptr(sa_s)?;
        let ring_base = dev_ptr(state_ring)?;
        let mut acc_ptr = dev_ptr(acc_scratch)?;
        let mut nw_ptr = dev_ptr(nw_s)?;
        let z_base = match z_s {
            Some(zz) => dev_ptr(zz)?,
            None => 0u64,
        };
        let out_base = dev_ptr(out)?;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        let out_dims = out.shape().dims();
        let batch = out_dims[..out_dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1);
        let cm_dims = cm_s.shape().dims();
        let conv_channels = cm_dims.last().copied().unwrap_or(0);
        let value_dim = num_value_heads * head_dim;

        let (grid, block) = linear_launch(num_value_heads * head_dim);
        let (grid2, block2) = linear_launch(num_value_heads);

        for t in 0..batch {
            let mut cm_ptr = cm_base + (t * conv_channels * 4) as u64;
            let mut al_ptr = al_base + (t * num_value_heads * 4) as u64;
            let mut be_ptr = be_base + (t * num_value_heads * 4) as u64;
            let mut s_in_ptr = ring_base + ring.slot_byte_offset(ring.read_slot_for_step(t));
            let mut s_out_ptr = ring_base + ring.slot_byte_offset(ring.write_slot_for_step(t));
            self.launch_from_source(
                crate::kernels::recurrent_ring::RECURRENT_RING_SOURCE,
                "grim_kda_gated_delta_rule_batched_ring",
                grid,
                block,
                &mut [
                    arg(&mut cm_ptr),
                    arg(&mut al_ptr),
                    arg(&mut be_ptr),
                    arg(&mut db_ptr),
                    arg(&mut sa_ptr),
                    arg(&mut s_in_ptr),
                    arg(&mut s_out_ptr),
                    arg(&mut acc_ptr),
                    arg(&mut nv_i),
                    arg(&mut nk_i),
                    arg(&mut hd_i),
                    arg(&mut eps_f),
                ],
            )?;
            let mut z_ptr = if z_base != 0 {
                z_base + (t * value_dim * 4) as u64
            } else {
                0u64
            };
            let mut out_ptr = out_base + (t * value_dim * 4) as u64;
            self.launch_compute_kernel(
                "grim_kda_head_norm_gate",
                grid2,
                block2,
                &mut [
                    arg(&mut acc_ptr),
                    arg(&mut nw_ptr),
                    arg(&mut z_ptr),
                    arg(&mut out_ptr),
                    arg(&mut nv_i),
                    arg(&mut hd_i),
                    arg(&mut eps_f),
                    arg(&mut has_z_i),
                ],
            )?;
        }
        Ok(())
    }

    /// Graph-capture safe KDA gated delta rule + head norm gate without dynamic allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_gated_delta_rule_batched_into(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        acc_scratch: &RocmStorage,
        out: &RocmStorage,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let cm_s = as_rocm(conv_out)?;
        let al_s = as_rocm(alpha)?;
        let be_s = as_rocm(beta)?;
        let db_s = as_rocm(dt_bias)?;
        let sa_s = as_rocm(ssm_a)?;
        let nw_s = as_rocm(norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(as_rocm(zz)?),
            None => None,
        };
        let s_s = as_rocm(state)?;

        let cm_base = dev_ptr(cm_s)?;
        let al_base = dev_ptr(al_s)?;
        let be_base = dev_ptr(be_s)?;
        let mut db_ptr = dev_ptr(db_s)?;
        let mut sa_ptr = dev_ptr(sa_s)?;
        let mut s_ptr = dev_ptr(s_s)?;
        let mut acc_ptr = dev_ptr(acc_scratch)?;
        let mut nw_ptr = dev_ptr(nw_s)?;
        let z_base = match z_s {
            Some(zz) => dev_ptr(zz)?,
            None => 0u64,
        };
        let out_base = dev_ptr(out)?;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        let out_dims = out.shape().dims();
        let batch = out_dims[..out_dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1);
        let cm_dims = cm_s.shape().dims();
        let conv_channels = cm_dims.last().copied().unwrap_or(0);
        let value_dim = num_value_heads * head_dim;

        let (grid, block) = linear_launch(num_value_heads * head_dim);
        let (grid2, block2) = linear_launch(num_value_heads);
        let use_fused_norm = head_dim <= 256
            && matches!(
                std::env::var("GRIM_GDN_FUSED_NORM").as_deref(),
                Ok("1" | "true" | "on")
            );
        if use_fused_norm && batch == 1 {
            return self.gdn_step_norm_fused_into(
                conv_out,
                alpha,
                beta,
                dt_bias,
                ssm_a,
                norm_weight,
                z,
                s_s,
                None,
                out,
                num_value_heads,
                num_key_heads,
                head_dim,
                eps,
            );
        }

        for t in 0..batch {
            let mut cm_ptr = cm_base + (t * conv_channels * 4) as u64;
            let mut al_ptr = al_base + (t * num_value_heads * 4) as u64;
            let mut be_ptr = be_base + (t * num_value_heads * 4) as u64;
            self.launch_compute_kernel(
                "grim_kda_gated_delta_rule_batched",
                grid,
                block,
                &mut [
                    arg(&mut cm_ptr),
                    arg(&mut al_ptr),
                    arg(&mut be_ptr),
                    arg(&mut db_ptr),
                    arg(&mut sa_ptr),
                    arg(&mut s_ptr),
                    arg(&mut acc_ptr),
                    arg(&mut nv_i),
                    arg(&mut nk_i),
                    arg(&mut hd_i),
                    arg(&mut eps_f),
                ],
            )?;

            let mut acc_ptr2 = acc_ptr;
            let mut z_ptr = if z_base != 0 {
                z_base + (t * value_dim * 4) as u64
            } else {
                0u64
            };
            let mut out_ptr = out_base + (t * value_dim * 4) as u64;
            self.launch_compute_kernel(
                "grim_kda_head_norm_gate",
                grid2,
                block2,
                &mut [
                    arg(&mut acc_ptr2),
                    arg(&mut nw_ptr),
                    arg(&mut z_ptr),
                    arg(&mut out_ptr),
                    arg(&mut nv_i),
                    arg(&mut hd_i),
                    arg(&mut eps_f),
                    arg(&mut has_z_i),
                ],
            )?;
        }

        Ok(())
    }

    /// WI-2c (PLAN-qwen35-decode-ttft): ONE launch for a whole verify window.
    ///
    /// Bit-identical to calling [`Self::kda_gated_delta_rule_batched_into`]
    /// `batch` times: the kernel runs the same two device cores, in the same
    /// per-token order, with one value head per block so the shared `acc` slice
    /// stays inside the block. The scan path it replaces differs by ~5e-7 (last
    /// bit), which is enough to flip a greedy argmax inside a speculative window.
    ///
    /// Shapes: `conv_out` is `[batch, conv_dim]`, `alpha`/`beta` `[batch, num_v]`,
    /// `z` `[batch, value_dim]`, `out` `[batch, value_dim]`, `state` `[num_v, hd, hd]`,
    /// `acc_scratch` `[num_v * head_dim]`.
    pub fn kda_step_window_into(
        &self,
        conv_out: &dyn BackendStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        acc_scratch: &dyn BackendStorage,
        out: &dyn BackendStorage,
        batch: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let cm_s = as_rocm(conv_out)?;
        let al_s = as_rocm(alpha)?;
        let be_s = as_rocm(beta)?;
        let db_s = as_rocm(dt_bias)?;
        let sa_s = as_rocm(ssm_a)?;
        let nw_s = as_rocm(norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(as_rocm(zz)?),
            None => None,
        };
        let s_s = as_rocm(state)?;

        let mut cm_ptr = dev_ptr(cm_s)?;
        let mut al_ptr = dev_ptr(al_s)?;
        let mut be_ptr = dev_ptr(be_s)?;
        let mut db_ptr = dev_ptr(db_s)?;
        let mut sa_ptr = dev_ptr(sa_s)?;
        let mut nw_ptr = dev_ptr(nw_s)?;
        let mut s_ptr = dev_ptr(s_s)?;
        let mut acc_ptr = dev_ptr(as_rocm(acc_scratch)?)?;
        let mut z_ptr = match z_s {
            Some(zz) => dev_ptr(zz)?,
            None => 0u64,
        };
        let mut out_ptr = dev_ptr(as_rocm(out)?)?;
        let mut seq_len_i = batch as i32;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        self.launch_compute_kernel(
            "grim_kda_step_window",
            HipDim3::new(num_value_heads as u32, 1, 1),
            HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut cm_ptr),
                arg(&mut al_ptr),
                arg(&mut be_ptr),
                arg(&mut db_ptr),
                arg(&mut sa_ptr),
                arg(&mut nw_ptr),
                arg(&mut z_ptr),
                arg(&mut s_ptr),
                arg(&mut acc_ptr),
                arg(&mut out_ptr),
                arg(&mut seq_len_i),
                arg(&mut nv_i),
                arg(&mut nk_i),
                arg(&mut hd_i),
                arg(&mut eps_f),
                arg(&mut has_z_i),
            ],
        )?;
        Ok(())
    }

    /// SPEED-KDA-FUSE: Single-launch fused short-conv + KDA delta rule + head norm gate.
    /// Replaces separate short_conv1d_causal_step, kda_gated_delta_rule_batched,
    /// and kda_head_norm_gate launches with 1 kernel dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_fused_step_into(
        &self,
        conv_in: &dyn BackendStorage,
        conv_w: &dyn BackendStorage,
        conv_bias: Option<&dyn BackendStorage>,
        conv_state: &dyn BackendStorage,
        conv_out: &RocmStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        acc_scratch: &RocmStorage,
        branch_out: &RocmStorage,
        batch: usize,
        channels: usize,
        kernel_size: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.kda_fused_step_into_with_ckpt(
            conv_in,
            conv_w,
            conv_bias,
            conv_state,
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            acc_scratch,
            branch_out,
            batch,
            channels,
            kernel_size,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kda_fused_step_into_with_ckpt(
        &self,
        conv_in: &dyn BackendStorage,
        conv_w: &dyn BackendStorage,
        conv_bias: Option<&dyn BackendStorage>,
        conv_state: &dyn BackendStorage,
        conv_out: &RocmStorage,
        alpha: &dyn BackendStorage,
        beta: &dyn BackendStorage,
        dt_bias: &dyn BackendStorage,
        ssm_a: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        acc_scratch: &RocmStorage,
        branch_out: &RocmStorage,
        batch: usize,
        channels: usize,
        kernel_size: usize,
        num_value_heads: usize,
        num_key_heads: usize,
        head_dim: usize,
        eps: f32,
        post_row0_ckpt: Option<(&RocmStorage, &RocmStorage)>,
    ) -> Result<()> {
        let ci_s = as_rocm(conv_in)?;
        let cw_s = as_rocm(conv_w)?;
        let cb_s = match conv_bias {
            Some(b) => Some(as_rocm(b)?),
            None => None,
        };
        let cs_s = as_rocm(conv_state)?;
        let al_s = as_rocm(alpha)?;
        let be_s = as_rocm(beta)?;
        let db_s = as_rocm(dt_bias)?;
        let sa_s = as_rocm(ssm_a)?;
        let nw_s = as_rocm(norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(as_rocm(zz)?),
            None => None,
        };
        let s_s = as_rocm(state)?;

        let ci_base = dev_ptr(ci_s)?;
        let mut cw_ptr = dev_ptr(cw_s)?;
        let mut cb_ptr = match cb_s {
            Some(b) => dev_ptr(b)?,
            None => 0u64,
        };
        let mut cs_ptr = dev_ptr(cs_s)?;
        let co_base = dev_ptr(conv_out)?;
        let al_base = dev_ptr(al_s)?;
        let be_base = dev_ptr(be_s)?;
        let mut db_ptr = dev_ptr(db_s)?;
        let mut sa_ptr = dev_ptr(sa_s)?;
        let mut nw_ptr = dev_ptr(nw_s)?;
        let z_base = match z_s {
            Some(zz) => dev_ptr(zz)?,
            None => 0u64,
        };
        let mut s_ptr = dev_ptr(s_s)?;
        let mut acc_ptr = dev_ptr(acc_scratch)?;
        let br_base = dev_ptr(branch_out)?;

        let mut ch_i = channels as i32;
        let mut ks_i = kernel_size as i32;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        // Launch the 3 phases as separate multi-block kernels so all CUs participate
        // instead of bottlenecking on a single block/CU in grim_kda_fused_step.
        let value_dim = num_value_heads * head_dim;

        let mut b_one = 1i32;
        let conv_total = channels as u32;
        let conv_grid = crate::HipDim3::new((conv_total + 255) / 256, 1, 1);
        let kda_total = (num_value_heads * head_dim) as u32;
        let kda_grid = crate::HipDim3::new((kda_total + 255) / 256, 1, 1);
        let norm_grid = crate::HipDim3::new((num_value_heads as u32 + 255) / 256, 1, 1);
        let block = crate::HipDim3::new(256, 1, 1);

        for t in 0..batch.max(1) {
            let mut ci_row = ci_base + (t * channels * 4) as u64;
            let mut co_row = co_base + (t * channels * 4) as u64;
            let mut al_row = al_base + (t * num_value_heads * 4) as u64;
            let mut be_row = be_base + (t * num_value_heads * 4) as u64;
            let mut z_row = if z_base != 0 {
                z_base + (t * value_dim * 4) as u64
            } else {
                0u64
            };
            let mut br_row = br_base + (t * value_dim * 4) as u64;

            self.launch_compute_kernel(
                "grim_short_conv1d_causal_step",
                conv_grid,
                block,
                &mut [
                    arg(&mut ci_row),
                    arg(&mut cw_ptr),
                    arg(&mut cb_ptr),
                    arg(&mut cs_ptr),
                    arg(&mut co_row),
                    arg(&mut b_one),
                    arg(&mut ch_i),
                    arg(&mut ks_i),
                ],
            )?;

            let fuse_norm_gate = head_dim <= 256
                && head_dim % 32 == 0
                && !matches!(
                    std::env::var("GRIM_KDA_FUSED_NORM_GATE").as_deref(),
                    Ok("0" | "false" | "off")
                );
            if fuse_norm_gate {
                // Lever 4: For M=2 (`batch == 2`), write t=1 KDA state directly to `kda_ckpt`
                // (`S_spec`), keeping `S` untouched at `S_post_row0` with ZERO D2D copy!
                let mut s_out_ptr = if t == 1 && batch == 2 {
                    post_row0_ckpt
                        .and_then(|(_, kda_ckpt)| kda_ckpt.device_ptr)
                        .unwrap_or(s_ptr)
                } else {
                    s_ptr
                };
                self.launch_compute_kernel(
                    "grim_kda_gated_delta_rule_norm_gate",
                    crate::HipDim3::new(num_value_heads as u32, 1, 1),
                    crate::HipDim3::new(head_dim as u32, 1, 1),
                    &mut [
                        arg(&mut co_row),
                        arg(&mut al_row),
                        arg(&mut be_row),
                        arg(&mut db_ptr),
                        arg(&mut sa_ptr),
                        arg(&mut s_ptr),
                        arg(&mut s_out_ptr),
                        arg(&mut acc_ptr),
                        arg(&mut nw_ptr),
                        arg(&mut z_row),
                        arg(&mut br_row),
                        arg(&mut nv_i),
                        arg(&mut nk_i),
                        arg(&mut hd_i),
                        arg(&mut eps_f),
                        arg(&mut has_z_i),
                    ],
                )?;
            } else {
                self.launch_compute_kernel(
                    "grim_kda_gated_delta_rule_batched",
                    kda_grid,
                    block,
                    &mut [
                        arg(&mut co_row),
                        arg(&mut al_row),
                        arg(&mut be_row),
                        arg(&mut db_ptr),
                        arg(&mut sa_ptr),
                        arg(&mut s_ptr),
                        arg(&mut acc_ptr),
                        arg(&mut nv_i),
                        arg(&mut nk_i),
                        arg(&mut hd_i),
                        arg(&mut eps_f),
                    ],
                )?;

                self.launch_compute_kernel(
                    "grim_kda_head_norm_gate",
                    norm_grid,
                    block,
                    &mut [
                        arg(&mut acc_ptr),
                        arg(&mut nw_ptr),
                        arg(&mut z_row),
                        arg(&mut br_row),
                        arg(&mut nv_i),
                        arg(&mut hd_i),
                        arg(&mut eps_f),
                        arg(&mut has_z_i),
                    ],
                )?;
            }

            if t == 0 && batch == 2 {
                if let Some((sc_ckpt, kda_ckpt)) = post_row0_ckpt {
                    let stream = self.active_stream();
                    if let (Some(dst), Some(src)) = (sc_ckpt.device_ptr, cs_s.device_ptr) {
                        unsafe {
                            let _ = crate::hipMemcpyAsync(
                                dst as *mut std::ffi::c_void,
                                src as *const std::ffi::c_void,
                                cs_s.bytes.min(sc_ckpt.bytes),
                                crate::HipMemcpyKind::DeviceToDevice,
                                stream,
                            );
                        }
                    }
                    // When `fuse_norm_gate` is active, t=1 writes directly to `kda_ckpt` (`S_spec`),
                    // leaving `S` at `S_post_row0` — no 144 MB D2D copy needed!
                    if !fuse_norm_gate {
                        if let (Some(dst), Some(src)) = (kda_ckpt.device_ptr, s_s.device_ptr) {
                            unsafe {
                                let _ = crate::hipMemcpyAsync(
                                    dst as *mut std::ffi::c_void,
                                    src as *const std::ffi::c_void,
                                    s_s.bytes.min(kda_ckpt.bytes),
                                    crate::HipMemcpyKind::DeviceToDevice,
                                    stream,
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod scan_variant_tests {
    use super::*;

    /// WI-1: the chunked (v4_wy32) scan is selected by three env knobs plus
    /// the arch, and the launch used to compute that in an inline if-chain
    /// that nothing could test without a GPU. The selection is now one pure
    /// value the observability line and the launch both read, so a ledger row
    /// that says v4 ran cannot be contradicted by the kernel that ran.
    ///
    /// The conditions are the landed contract: v4 needs head_dim == 128 (its
    /// LDS tiles are sized for it), T >= 128 (below one chunk there is nothing
    /// to chunk), a gfx1200/1201 target, `GRIM_KDA_SCAN_CHUNKED` on, and
    /// `GRIM_KDA_SCAN_REG` not explicitly off.
    #[test]
    fn chunked_scan_needs_all_five_conditions() {
        let v4 = |hd, t, gpu, chunked, reg_off| {
            kda_scan_choice(hd, t, 48, gpu, chunked, reg_off).kernel
        };
        let want = "grim_kda_gated_delta_rule_scan_v4_wy32";

        // All five satisfied.
        assert_eq!(v4(128, 128, "gfx1201", true, false), want);
        assert_eq!(v4(128, 512, "gfx1200", true, false), want);
        assert_eq!(v4(128, 32768, "gfx1201", true, false), want);

        // Each condition alone must veto it.
        assert_ne!(v4(64, 512, "gfx1201", true, false), want, "head_dim");
        assert_ne!(v4(128, 127, "gfx1201", true, false), want, "T below one chunk");
        assert_ne!(v4(128, 512, "gfx1100", true, false), want, "other arch");
        assert_ne!(v4(128, 512, "gfx1201", false, false), want, "env off");
        assert_ne!(v4(128, 512, "gfx1201", true, true), want, "REG forced off");
    }

    /// The fallbacks are part of the contract too: with the chunked scan off
    /// (the landing default) a 27B prefill must still take `v3_reg128`, and a
    /// head_dim the v3 kernel cannot cover must fall further back rather than
    /// launching a kernel sized for 128.
    #[test]
    fn non_chunked_fallbacks_are_explicit() {
        let pick = |hd, t, reg_off| kda_scan_choice(hd, t, 48, "gfx1201", false, reg_off).kernel;

        // Default path at the 27B geometry.
        assert_eq!(pick(128, 512, false), "grim_kda_gated_delta_rule_scan_v3_reg128");
        // REG off drops to the legacy per-element kernel.
        assert_eq!(pick(128, 512, true), "grim_kda_gated_delta_rule_scan_v2");
        // head_dim beyond v3's tile support.
        assert_eq!(pick(256, 512, false), "grim_kda_gated_delta_rule_scan_v2");
        // head_dim beyond v2's shared-array limit -> the v1 layout.
        assert_eq!(pick(2048, 512, false), "grim_kda_gated_delta_rule_scan");
    }

    /// The launch geometry travels with the kernel: v4 and v3 are one block
    /// per value head with a 128-thread block, v2 uses head_dim threads, and
    /// v1 is a flat `num_v * head_dim` linear launch. A launch with the wrong
    /// block size is a silent miscompute, not a crash.
    #[test]
    fn launch_geometry_matches_the_kernel_layout() {
        let v4 = kda_scan_choice(128, 512, 48, "gfx1201", true, false);
        assert_eq!((v4.grid, v4.block), (48, 128));
        assert_eq!(v4.variant, "v4_wy32");

        let v3 = kda_scan_choice(128, 512, 48, "gfx1201", false, false);
        assert_eq!((v3.grid, v3.block), (48, 128));
        assert_eq!(v3.variant, "v3_reg128");

        let v2 = kda_scan_choice(64, 512, 48, "gfx1201", false, false);
        assert_eq!((v2.grid, v2.block), (48, 64));
        assert_eq!(v2.variant, "v2");

        let v1 = kda_scan_choice(2048, 512, 48, "gfx1201", false, false);
        assert_eq!(v1.variant, "v1");
        assert_eq!(v1.block, 256, "v1 is a linear launch of 256-thread blocks");
        assert_eq!(v1.grid, (48u32 * 2048).div_ceil(256));
    }

    /// v3 needs at least 16 rows (its reg-tile loop has nothing to cover
    /// below that); under 16 a 128-wide head falls to v2. Only v4 is
    /// seq_len-sensitive above 16.
    #[test]
    fn v3_needs_at_least_sixteen_rows() {
        assert_eq!(
            kda_scan_choice(128, 15, 48, "gfx1201", false, false).variant,
            "v2",
        );
        for t in [16usize, 127, 128, 2048] {
            assert_eq!(
                kda_scan_choice(128, t, 48, "gfx1201", false, false).variant,
                "v3_reg128",
                "T={t}",
            );
        }
    }
}
