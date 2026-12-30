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
    /// Short id for the ledger: `v5_chunk64`, `v3_reg128`, `v2`, `v1`.
    pub variant: &'static str,
    /// The HIP `__global__` symbol, which is what actually runs. Keep both:
    /// the id is for humans, the symbol is for grep and for the profile.
    pub kernel: &'static str,
    /// Blocks to launch.
    pub grid: u32,
    /// Threads per block.
    pub block: u32,
}

/// Unified troubleshooting flags parsed once from `GRIM_GDN_DEBUG`
/// (comma-separated: `trace`, `force_v3`, `force_v2`, `force_host`).
/// Normal users never need this; all production fast paths are always-on by default.
#[derive(Debug, Clone, Copy, Default)]
pub struct GdnDebugFlags {
    pub trace: bool,
    pub force_v3: bool,
    pub force_v2: bool,
    pub force_host: bool,
    pub force_fp32: bool,
}

impl GdnDebugFlags {
    pub fn get() -> Self {
        static FLAGS: std::sync::OnceLock<GdnDebugFlags> = std::sync::OnceLock::new();
        *FLAGS.get_or_init(|| {
            let mut f = GdnDebugFlags::default();
            if let Ok(raw) = std::env::var("GRIM_GDN_DEBUG") {
                for tok in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
                    match tok.as_str() {
                        "trace" | "1" | "all" => f.trace = true,
                        "force_v3" | "v3" => f.force_v3 = true,
                        "force_v2" | "v2" => f.force_v2 = true,
                        "force_host" | "host" => f.force_host = true,
                        "force_fp32" | "fp32" => f.force_fp32 = true,
                        _ => {}
                    }
                }
            }
            f
        })
    }
}

/// Chunk length for the v5 chunked GDN prefill: `GRIM_GDN_CH=16` or
/// `GRIM_GDN_CH=32` selects the CH=16 / CH=32 copies, anything else
/// (including unset) keeps the CH=64 default.
///
/// The smaller-chunk kernels exist only as the RDNA4 WMMA12 variants, so the
/// dispatcher honors this only when WMMA12 is selected; on other paths the
/// knob is ignored and CH=64 runs.
pub fn gdn_chunk_len() -> usize {
    static CH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CH.get_or_init(|| match std::env::var("GRIM_GDN_CH") {
        Ok(v) if v.trim() == "32" => 32,
        Ok(v) if v.trim() == "64" => 64,
        // Default 16: with inv+cs2 it measured 277.5 us vs 554 us at CH=64
        // (T=128, 2.0x). Owner-approved default flip 2026-12-19.
        _ => 16,
    })
}

/// Which GDN scan kernel to launch, from geometry alone (compile-time policy,
/// zero runtime env gates).
///
/// Conditions, in dispatch order:
/// * `v5_chunk64` — 3-stage chunked `CH=64` WY/Gram prefill (`cumsum` -> `kkt` -> `fwd`).
///   Needs `head_dim == 128` and `seq_len >= 64`. Works on all ROCm architectures in FP32.
///   `GRIM_GDN_CH=32` / `=16` swap in the smaller-chunk copies on the RDNA4
///   WMMA12 path (see [`gdn_chunk_len`]); the variant id stays `v5_chunk64`.
/// * `v3_reg128` — register-resident token scan. Needs `head_dim == 128` and `seq_len >= 16`.
/// * `v2` — one block per value head, `head_dim` threads (`head_dim <= 1024`).
/// * `v1` — legacy flat layout, linear launch.
pub fn kda_scan_choice(head_dim: usize, seq_len: usize, num_value_heads: usize) -> KdaScanChoice {
    if head_dim == 128 && seq_len >= 64 {
        return KdaScanChoice {
            variant: "v5_chunk64",
            kernel: "grim_gdn_chunk64_fwd",
            grid: num_value_heads as u32,
            block: 128,
        };
    }
    if head_dim == 128 && seq_len >= 16 {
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

        let (mut null_p1, mut null_p2, mut null_p3, mut null_p4) = (0u64, 0u64, 0u64, 0u64);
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
                // Optional commit-plane rows: not recorded on this path.
                arg(&mut null_p1),
                arg(&mut null_p2),
                arg(&mut null_p3),
                arg(&mut null_p4),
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
        self.kda_gated_delta_rule_scan_win(
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            seq_len,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            out_shape,
            None,
            None,
            None,
            None,
        )
    }

    /// `kda_gated_delta_rule_scan` with optional commit-plane rows recorded by
    /// the v2 kernel (the only variant a verify window of <= 8 rows reaches).
    #[allow(clippy::too_many_arguments)]
    fn kda_gated_delta_rule_scan_win(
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
        nk_win: Option<&dyn BackendStorage>,
        v_win: Option<&dyn BackendStorage>,
        decay_win: Option<&dyn BackendStorage>,
        beta_win: Option<&dyn BackendStorage>,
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
        let dbg = GdnDebugFlags::get();
        let mut choice = kda_scan_choice(head_dim, seq_len, num_value_heads);
        if dbg.force_v2 && head_dim <= 1024 {
            choice = KdaScanChoice {
                variant: "v2",
                kernel: "grim_kda_gated_delta_rule_scan_v2",
                grid: num_value_heads as u32,
                block: head_dim as u32,
            };
        } else if dbg.force_v3 && head_dim == 128 {
            choice = KdaScanChoice {
                variant: "v3_reg128",
                kernel: "grim_kda_gated_delta_rule_scan_v3_reg128",
                grid: num_value_heads as u32,
                block: 128,
            };
        }

        if dbg.trace {
            eprintln!(
                "[gdn-debug] variant={} kernel={} T={seq_len} nv={num_value_heads} nk={num_key_heads} hd={head_dim} gpu={}",
                choice.variant, choice.kernel, self.gpu_target
            );
        } else {
            static SEEN: [std::sync::OnceLock<()>; 4] = [
                std::sync::OnceLock::new(),
                std::sync::OnceLock::new(),
                std::sync::OnceLock::new(),
                std::sync::OnceLock::new(),
            ];
            let slot = match choice.variant {
                "v5_chunk64" => &SEEN[0],
                "v3_reg128" => &SEEN[1],
                "v2" => &SEEN[2],
                _ => &SEEN[3],
            };
            slot.get_or_init(|| {
                eprintln!(
                    "[kda-scan] variant={} kernel={} T={seq_len} gpu={}",
                    choice.variant, choice.kernel, self.gpu_target
                );
            });
        }

        if choice.variant == "v5_chunk64" {
            // `GRIM_GDN_CH=16/32` are measured A/B arms of the same pipeline:
            // they exist only as the RDNA4 WMMA12 kernels, so elsewhere the
            // knob is ignored and CH=64 -- the default -- runs unchanged.
            let wmma = !dbg.force_fp32 && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201");
            let ch: usize = if wmma { gdn_chunk_len() } else { 64 };
            let n_chunks = seq_len.div_ceil(ch);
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
                &Shape::new(vec![n_chunks, num_value_heads, ch, ch]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let p_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, ch, ch]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let nq_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, ch, 128]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let nk_buf = RocmStorage::alloc_gpu(
                &Shape::new(vec![n_chunks, num_value_heads, ch, 128]),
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
            let prep_kernel = match ch {
                16 => "grim_gdn_chunk16_prep_cumsum",
                32 => "grim_gdn_chunk32_prep_cumsum",
                _ => "grim_gdn_chunk64_prep_cumsum",
            };
            self.launch_compute_kernel(
                prep_kernel,
                HipDim3::new(n_chunks as u32, num_value_heads as u32, 1),
                HipDim3::new(ch as u32, 1, 1),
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

            // Stage 2: normalize Q/K and build CHxCH decayed Gram matrices A, P.
            // On RDNA4 (gfx1200/gfx1201), use hardware WMMA12 (FP16 operands, FP32 accumulators)
            // unless `GRIM_GDN_DEBUG=force_fp32` is set. CH=16/32 copies exist only for WMMA12.
            let kkt_kernel = match ch {
                16 => "grim_gdn_chunk16_kkt_wmma12",
                32 => "grim_gdn_chunk32_kkt_wmma12",
                _ if wmma => "grim_gdn_chunk64_kkt_wmma12",
                _ => "grim_gdn_chunk64_kkt",
            };
            self.launch_compute_kernel(
                kkt_kernel,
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

            // Stage 3: chunk-serial forward solve, register-resident state update, RMS norm + gate.
            let fwd_kernel = match ch {
                16 => "grim_gdn_chunk16_fwd_wmma12",
                32 => "grim_gdn_chunk32_fwd_wmma12",
                _ if wmma => "grim_gdn_chunk64_fwd_wmma12",
                _ => "grim_gdn_chunk64_fwd",
            };
            // TEMPORARY DIAGNOSTIC (GRIM_GDN_STRIP): swap in one stripped
            // CH=64 WMMA12 arm. Only the hand-written CH=64 WMMA12 kernel
            // has arms; other chunk lengths / the FP32 path ignore the knob.
            let fwd_kernel = if ch == 64 && wmma {
                match crate::kernels::compute_kernels::gdn_strip_mode() {
                    Some("solve") => "grim_gdn_chunk64_fwd_wmma12_vsolve",
                    Some("carry") => "grim_gdn_chunk64_fwd_wmma12_vcarry",
                    Some("global") => "grim_gdn_chunk64_fwd_wmma12_vglobal",
                    Some("pred") => "grim_gdn_chunk64_fwd_wmma12_vpred",
                    Some("norm") => "grim_gdn_chunk64_fwd_wmma12_vnorm",
                    _ => fwd_kernel,
                }
            } else {
                fwd_kernel
            };
            // GRIM_GDN_GLD=vec|prefetch|lds: swap in the stamped arm whose
            // three uniform-global dots load through that mechanism. The
            // default kernel stays byte-identical.
            let fwd_kernel = if ch == 64 && wmma {
                match crate::kernels::compute_kernels::gdn_gld_mode() {
                    Some("vec") => "grim_gdn_chunk64_fwd_wmma12_gvec",
                    Some("prefetch") => "grim_gdn_chunk64_fwd_wmma12_gprefetch",
                    Some("lds") => "grim_gdn_chunk64_fwd_wmma12_glds",
                    _ => fwd_kernel,
                }
            } else {
                fwd_kernel
            };
            // GRIM_GDN_SOLVE=inv: precompute T = (I + A)^-1 per (chunk, value
            // head) and run the T-matvec fwd arm. WMMA12 only -- the FP32
            // kernel keeps the substitution.
            let use_inv = wmma
                && crate::kernels::compute_kernels::gdn_solve_mode() == Some("inv")
                && crate::kernels::compute_kernels::gdn_strip_mode().is_none();
            let t_buf = if use_inv {
                Some(RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_chunks, num_value_heads, ch, ch]),
                    dtype_f32(),
                    &self.allocator,
                    self.ordinal,
                )?)
            } else {
                None
            };
            let mut t_ptr = match &t_buf {
                Some(b) => dev_ptr(b)?,
                None => 0u64,
            };
            if use_inv {
                // Stage 2b: T = (I + A)^-1, one block per (chunk, value head),
                // ch threads (one column each).
                self.launch_compute_kernel(
                    &format!("grim_gdn_chunk{ch}_inv_t"),
                    HipDim3::new(n_chunks as u32, num_value_heads as u32, 1),
                    HipDim3::new(ch as u32, 1, 1),
                    &mut [
                        arg(&mut a_ptr),
                        arg(&mut t_ptr),
                        arg(&mut seq_len_i),
                        arg(&mut nv_i),
                    ],
                )?;
            }
            // GRIM_GDN_COLSPLIT=2: split the 128 value columns of a head
            // across two 64-thread workgroups and run the per-token RMS norm
            // + gate in an epilogue kernel. Composes with GRIM_GDN_SOLVE=inv;
            // the strip and GLD diagnostic arms keep precedence, and the norm
            // knob is subsumed (the norm is already an epilogue over tokens).
            // The GLD arms exist for CH=64 only, so they block only there.
            let gld_active = ch == 64 && crate::kernels::compute_kernels::gdn_gld_mode().is_some();
            let use_cs = wmma
                && crate::kernels::compute_kernels::gdn_colsplit_mode() == Some(2)
                && crate::kernels::compute_kernels::gdn_strip_mode().is_none()
                && !gld_active;
            // GRIM_GDN_NORM=batch: batch the per-token RMS norm reductions.
            // Composes with GRIM_GDN_SOLVE=inv through the same stamp; the
            // strip and GLD diagnostic arms keep precedence.
            let use_norm = wmma
                && !use_cs
                && crate::kernels::compute_kernels::gdn_norm_mode() == Some("batch")
                && crate::kernels::compute_kernels::gdn_strip_mode().is_none()
                && !gld_active;
            let fwd_kernel = if use_cs {
                if use_inv {
                    format!("grim_gdn_chunk{ch}_fwd_wmma12_inv_cs2")
                } else {
                    format!("grim_gdn_chunk{ch}_fwd_wmma12_cs2")
                }
            } else if use_inv {
                if use_norm {
                    format!("grim_gdn_chunk{ch}_fwd_wmma12_inv_nbatch")
                } else {
                    format!("grim_gdn_chunk{ch}_fwd_wmma12_inv")
                }
            } else if use_norm {
                format!("grim_gdn_chunk{ch}_fwd_wmma12_nbatch")
            } else {
                fwd_kernel.to_string()
            };
            // The variant-level trace above prints the pre-selection kernel
            // name; this prints what actually launches - always under
            // GRIM_GDN_DEBUG, otherwise once per process.
            static LAUNCHED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if dbg.trace || LAUNCHED.set(()).is_ok() {
                eprintln!(
                    "[kda-scan] launched variant=v5_chunk64 ch={ch} kkt={kkt_kernel} fwd={fwd_kernel} T={seq_len} gpu={}",
                    self.gpu_target
                );
            }
            let mut fwd_args: Vec<*mut c_void> = vec![
                arg(&mut cm_ptr),
                arg(&mut gcum_ptr),
                arg(&mut beta_ptr),
                arg(&mut a_ptr),
            ];
            if use_inv {
                // T_all sits right after A_all in the inv arm's signature.
                fwd_args.push(arg(&mut t_ptr));
            }
            if use_cs {
                // Pre-norm a_scaled and the two per-block partial sums of
                // a_scaled^2, written by the split fwd and consumed by the
                // epilogue.
                let a_scr_buf = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_chunks, num_value_heads, ch, 128]),
                    dtype_f32(),
                    &self.allocator,
                    self.ordinal,
                )?;
                let ss_scr_buf = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_chunks, num_value_heads, ch, 2]),
                    dtype_f32(),
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut a_scr_ptr = dev_ptr(&a_scr_buf)?;
                let mut ss_scr_ptr = dev_ptr(&ss_scr_buf)?;
                fwd_args.extend([
                    arg(&mut p_ptr),
                    arg(&mut nq_ptr),
                    arg(&mut nk_ptr),
                    arg(&mut s_ptr),
                    arg(&mut a_scr_ptr),
                    arg(&mut ss_scr_ptr),
                    arg(&mut seq_len_i),
                    arg(&mut nv_i),
                    arg(&mut nk_i),
                ]);
                self.launch_compute_kernel(
                    &fwd_kernel,
                    HipDim3::new(num_value_heads as u32, 2, 1),
                    HipDim3::new(64, 1, 1),
                    &mut fwd_args,
                )?;
                // Stage 3b: combine block 0's partial then block 1's, apply
                // the RMS norm, the norm weight and the optional gate.
                self.launch_compute_kernel(
                    &format!("grim_gdn_chunk{ch}_norm_epi"),
                    HipDim3::new(n_chunks as u32, num_value_heads as u32, ch as u32),
                    HipDim3::new(128, 1, 1),
                    &mut [
                        arg(&mut a_scr_ptr),
                        arg(&mut ss_scr_ptr),
                        arg(&mut nw_ptr),
                        arg(&mut z_ptr),
                        arg(&mut out_ptr),
                        arg(&mut seq_len_i),
                        arg(&mut nv_i),
                        arg(&mut eps_f),
                        arg(&mut has_z_i),
                    ],
                )?;
            } else {
                fwd_args.extend([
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
                ]);
                self.launch_compute_kernel(
                    &fwd_kernel,
                    HipDim3::new(num_value_heads as u32, 1, 1),
                    HipDim3::new(128, 1, 1),
                    &mut fwd_args,
                )?;
            }

            return Ok((
                Box::new(storage),
                Box::new(RocmHandle::new(Some(self.active_stream()))),
            ));
        }

        let kernel = choice.kernel;
        let (mut nk_p, mut v_p, mut dw_p, mut be_p) = (0u64, 0u64, 0u64, 0u64);
        if let Some(w) = nk_win {
            nk_p = dev_ptr(as_rocm(w)?)?;
        }
        if let Some(w) = v_win {
            v_p = dev_ptr(as_rocm(w)?)?;
        }
        if let Some(w) = decay_win {
            dw_p = dev_ptr(as_rocm(w)?)?;
        }
        if let Some(w) = beta_win {
            be_p = dev_ptr(as_rocm(w)?)?;
        }
        let (grid, block) = (
            HipDim3::new(choice.grid, 1, 1),
            HipDim3::new(choice.block, 1, 1),
        );
        if kernel == "grim_kda_gated_delta_rule_scan_v2" {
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
                    arg(&mut nk_p),
                    arg(&mut v_p),
                    arg(&mut dw_p),
                    arg(&mut be_p),
                ],
            )?;
        } else {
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
        }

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
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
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

/// Per-row window rows the eager batched scan can emit for the commit plane
/// (`grim_gdn_commit_ssm_n`): normalised k, raw silu(v), decay and beta.
pub struct KdaWindowRows<'a> {
    pub nk: &'a dyn BackendStorage,
    pub v: &'a dyn BackendStorage,
    pub decay: &'a dyn BackendStorage,
    pub beta: &'a dyn BackendStorage,
    /// First window row to write (the launcher offsets by its own batch index
    /// on top of this, so a per-token call passes the token's row).
    pub row: usize,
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
        self.short_conv1d_causal_step_into_offset(x, 0, weight, bias, conv_state, out)
    }

    pub fn short_conv1d_causal_step_into_offset(
        &self,
        x: &dyn BackendStorage,
        x_byte_offset: usize,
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
        let need_x_bytes = (batch.max(1) as usize).saturating_mul(row_bytes);
        if x_byte_offset.saturating_add(need_x_bytes) > x_s.bytes {
            return Err(Error::Backend(format!(
                "short_conv1d_into_offset: offset {x_byte_offset} + {need_x_bytes} > x.bytes {}",
                x_s.bytes
            )));
        }
        let mut x_ptr = dev_ptr(x_s)?.wrapping_add(x_byte_offset as u64);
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
            let mut x_ptr = dev_ptr(x_s)?.wrapping_add(x_byte_offset as u64);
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
        let mut b_tensor_ptr = b_tensor.device_ptr.ok_or_else(|| {
            Error::Backend("selective_scan_bwd: b_tensor has no device ptr".into())
        })?;
        let mut d_tensor_ptr = d_tensor.device_ptr.ok_or_else(|| {
            Error::Backend("selective_scan_bwd: d_tensor has no device ptr".into())
        })?;
        let mut d_y_ptr = d_y
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: d_y has no device ptr".into()))?;
        let mut x_tensor_ptr = x_tensor.device_ptr.ok_or_else(|| {
            Error::Backend("selective_scan_bwd: x_tensor has no device ptr".into())
        })?;
        let mut d_x_ptr = d_x
            .device_ptr
            .ok_or_else(|| Error::Backend("selective_scan_bwd: d_x has no device ptr".into()))?;
        let mut d_h_prev_ptr = d_h_prev.device_ptr.ok_or_else(|| {
            Error::Backend("selective_scan_bwd: d_h_prev has no device ptr".into())
        })?;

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
        self.kda_gated_delta_rule_batched_into_win(
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            acc_scratch,
            out,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            None,
        )
    }

    /// [`Self::kda_gated_delta_rule_batched_into`] with optional per-row window
    /// rows written for the off-graph commit plane: normalised k
    /// `[batch, num_k, head_dim]`, raw silu(v) `[batch, num_v, head_dim]`,
    /// decay `[batch, num_v]` and beta `[batch, num_v]`.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_gated_delta_rule_batched_into_win(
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
        win: Option<KdaWindowRows<'_>>,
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

        for t in 0..batch {
            let mut cm_ptr = cm_base + (t * conv_channels * 4) as u64;
            let (mut nk_ptr, mut v_ptr, mut dec_ptr, mut bet_ptr) = match win.as_ref() {
                Some(w) => (
                    dev_ptr(as_rocm(w.nk)?)? + ((t + w.row) * num_key_heads * head_dim * 4) as u64,
                    dev_ptr(as_rocm(w.v)?)? + ((t + w.row) * num_value_heads * head_dim * 4) as u64,
                    dev_ptr(as_rocm(w.decay)?)? + ((t + w.row) * num_value_heads * 4) as u64,
                    dev_ptr(as_rocm(w.beta)?)? + ((t + w.row) * num_value_heads * 4) as u64,
                ),
                None => (0u64, 0u64, 0u64, 0u64),
            };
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
                    arg(&mut nk_ptr),
                    arg(&mut v_ptr),
                    arg(&mut dec_ptr),
                    arg(&mut bet_ptr),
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
        self.kda_step_window_into_win(
            conv_out,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            norm_weight,
            z,
            state,
            acc_scratch,
            out,
            batch,
            num_value_heads,
            num_key_heads,
            head_dim,
            eps,
            None,
        )
    }

    /// `kda_step_window_into` with the optional per-row commit-plane rows
    /// (normalised k, silu(v), decay, beta) recorded into `win`.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_step_window_into_win(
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
        win: Option<crate::device::device_recurrent::KdaWindowRows<'_>>,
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

        let (mut nk_p, mut v_p, mut dw_p, mut be_p) = (0u64, 0u64, 0u64, 0u64);
        if let Some(w) = win.as_ref() {
            nk_p = dev_ptr(as_rocm(w.nk)?)?;
            v_p = dev_ptr(as_rocm(w.v)?)?;
            dw_p = dev_ptr(as_rocm(w.decay)?)?;
            be_p = dev_ptr(as_rocm(w.beta)?)?;
        }
        self.launch_compute_kernel(
            if matches!(
                std::env::var("GRIM_KDA_STEP_WINDOW_COLLECTIVE").as_deref(),
                Ok("1" | "true" | "on")
            ) {
                "grim_kda_step_window_v2"
            } else {
                "grim_kda_step_window"
            },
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
                arg(&mut nk_p),
                arg(&mut v_p),
                arg(&mut dw_p),
                arg(&mut be_p),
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
                let (mut null_p1, mut null_p2, mut null_p3, mut null_p4) = (0u64, 0u64, 0u64, 0u64);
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
                        // Optional commit-plane rows: not recorded here.
                        arg(&mut null_p1),
                        arg(&mut null_p2),
                        arg(&mut null_p3),
                        arg(&mut null_p4),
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

    /// The chunked (`v5_chunk64`) scan is selected from geometry alone and
    /// the launch used to compute that in an inline if-chain that nothing
    /// could test without a GPU. The selection is now one pure value the
    /// observability line and the launch both read, so a ledger row that says
    /// v5 ran cannot be contradicted by the kernel that ran.
    ///
    /// The conditions are the landed contract: v5 needs head_dim == 128 (its
    /// tiles are sized for it) and T >= 64 (below one chunk there is nothing
    /// to chunk). `GRIM_GDN_DEBUG` can still force v2/v3 at launch time, but
    /// that override lives in the launch, not in this selector.
    #[test]
    fn chunked_scan_v5_chunk64_is_automatic_from_geometry() {
        let pick = |hd, t| kda_scan_choice(hd, t, 48).kernel;
        let want = "grim_gdn_chunk64_fwd";

        assert_eq!(pick(128, 64), want);
        assert_eq!(pick(128, 128), want);
        assert_eq!(pick(128, 512), want);
        assert_eq!(pick(128, 32768), want);

        assert_ne!(pick(64, 512), want, "head_dim != 128");
        assert_ne!(pick(128, 63), want, "T below one CH=64 chunk");
    }

    #[test]
    fn non_chunked_fallbacks_are_explicit() {
        let pick = |hd, t| kda_scan_choice(hd, t, 48).kernel;

        assert_eq!(pick(128, 16), "grim_kda_gated_delta_rule_scan_v3_reg128");
        assert_eq!(pick(128, 63), "grim_kda_gated_delta_rule_scan_v3_reg128");
        assert_eq!(pick(128, 15), "grim_kda_gated_delta_rule_scan_v2");
        assert_eq!(pick(256, 512), "grim_kda_gated_delta_rule_scan_v2");
        assert_eq!(pick(2048, 512), "grim_kda_gated_delta_rule_scan");
    }

    #[test]
    fn launch_geometry_matches_the_kernel_layout() {
        let v5 = kda_scan_choice(128, 512, 48);
        assert_eq!((v5.grid, v5.block), (48, 128));
        assert_eq!(v5.variant, "v5_chunk64");

        let v3 = kda_scan_choice(128, 32, 48);
        assert_eq!((v3.grid, v3.block), (48, 128));
        assert_eq!(v3.variant, "v3_reg128");

        let v2 = kda_scan_choice(64, 512, 48);
        assert_eq!((v2.grid, v2.block), (48, 64));
        assert_eq!(v2.variant, "v2");

        let v1 = kda_scan_choice(2048, 512, 48);
        assert_eq!(v1.variant, "v1");
        assert_eq!(v1.block, 256, "v1 is a linear launch of 256-thread blocks");
        assert_eq!(v1.grid, (48u32 * 2048).div_ceil(256));
    }

    #[test]
    fn v3_covers_16_to_63_and_v5_covers_64_plus() {
        assert_eq!(kda_scan_choice(128, 15, 48).variant, "v2");
        for t in [16usize, 32, 63] {
            assert_eq!(kda_scan_choice(128, t, 48).variant, "v3_reg128", "T={t}");
        }
        for t in [64usize, 128, 2048] {
            assert_eq!(kda_scan_choice(128, t, 48).variant, "v5_chunk64", "T={t}");
        }
    }
}
