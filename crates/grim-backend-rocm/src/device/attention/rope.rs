//! RoPE-family launchers (yarn/base/mRoPE, RMSNorm+RoPE fusion).

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, Shape};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, RocmHandle, arg, as_rocm, dev_ptr, dtype_f32, hipFreeAsync, linear_launch,
    upload_device_buffer,
};

static YARN_POS_SCRATCH: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<(usize, usize), (usize, usize)>>,
> = std::sync::OnceLock::new();

impl RocmDevice {
    /// Pre-upload `positions` repeated `heads` times per row (`[p0 x heads, p1 x heads, ...]`)
    /// into the per-`(ordinal, total_len)` YaRN RoPE positions scratch buffer on the active stream
    /// (called outside HIP graph capture before replaying a graph containing `rope_launch_yarn`).
    pub fn set_yarn_pos_scratch_rows(&self, positions: &[u32], heads: usize) -> Result<()> {
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let total = positions.len() * heads;
        let mut vals = Vec::with_capacity(total);
        for &p in positions {
            for _ in 0..heads {
                vals.push(p);
            }
        }
        let mut cache = YARN_POS_SCRATCH
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = cache.entry((self.ordinal, total)).or_insert((0, 0));
        if entry.1 < total {
            if entry.0 != 0 {
                unsafe {
                    let _ = hipFreeAsync(entry.0 as *mut std::ffi::c_void, self.active_stream());
                }
            }
            let new_cap = total.next_power_of_two().max(64);
            let mut new_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            crate::check_hip("set_yarn_pos_scratch_rows hipMalloc", unsafe {
                crate::hipMalloc(&mut new_ptr, new_cap * std::mem::size_of::<u32>())
            })?;
            *entry = (new_ptr as usize, new_cap);
        }
        let ptr = entry.0 as *mut std::ffi::c_void;
        crate::check_hip("set_yarn_pos_scratch_rows hipMemcpyAsync", unsafe {
            crate::device::handles::hipMemcpyAsync(
                ptr,
                vals.as_ptr() as *const std::ffi::c_void,
                vals.len() * std::mem::size_of::<u32>(),
                crate::HipMemcpyKind::HostToDevice,
                self.active_stream(),
            )
        })
    }

    /// Pre-upload `count` copies of `pos` into the per-device YaRN RoPE positions scratch
    /// buffer on the active stream (legacy single-row helper).
    pub fn set_yarn_pos_scratch(&self, pos: u32, count: usize) -> Result<()> {
        self.set_yarn_pos_scratch_rows(&[pos], count)
    }

    /// Host-side YaRN frequency ramp and rope mscale — the ONE definition,
    /// shared by the eager `grim_rope_yarn` launch and the graph's
    /// capture-safe `rope_dev_yarn_pos0_into` (a frequency table computed
    /// anywhere else can silently drift from this ramp).
    pub fn yarn_inv_freq_and_mscale(cfg: &grim_tensor::RopeConfig) -> (Vec<f32>, f32) {
        let d = cfg.dim;
        let rotary_dim = cfg.rotary_dim.min(d);
        let rotary_half = rotary_dim / 2;
        // ggml semantics (measured against the llama.cpp reference on
        // Bonsai-27B, 2026-11-06): the frequency exponent denominator is the
        // ROTARY dimension count (n_rot = rotary_dim), NOT the full head
        // dim. For full-rotary models the two coincide; for partial rotary
        // (rotary_dim < head_dim, e.g. Bonsai 64-of-256) using `d` skews
        // every rotated angle by up to 4x.
        let inv_freq: Vec<f32> = (0..rotary_half)
            .map(|i| {
                let freq = 1.0_f32 / cfg.base.powf((2 * i) as f32 / rotary_dim as f32);
                match cfg.yarn {
                    None => freq,
                    Some(y) => {
                        // llama.cpp's YaRN ramp (ggml-cpu/ops.cpp `rope_yarn`),
                        // NOT the HF-transformers wavelength formulation that
                        // used to sit here. The two disagree by ~29% on the
                        // rotated components for Xing4.0; llama.cpp's is the
                        // ground truth every checkpoint is validated against.
                        // The ramp is over the DIMENSION INDEX with bounds
                        // from ggml_rope_yarn_corr_dims, and mixes the
                        // interpolated angle with the extrapolated one.
                        // ggml_rope_yarn_corr_dims uses n_dims (= n_rot,
                        // the rotary count) for both the multiplier and the
                        // high clamp — same denominator rule as the freq
                        // fix above.
                        let corr = |n_rot: f32| {
                            (rotary_dim as f32)
                                * ((y.original_max_pos as f32
                                    / (n_rot * 2.0 * std::f32::consts::PI))
                                    .ln())
                                / (2.0 * cfg.base.ln())
                        };
                        let low = corr(y.beta_fast).floor().max(0.0);
                        let high = corr(y.beta_slow)
                            .ceil()
                            .min((rotary_dim.saturating_sub(1)) as f32);
                        let t = (i as f32 - low) / (high - low).max(0.001);
                        let ramp = 1.0 - t.clamp(0.0, 1.0);
                        (freq / y.factor) * (1.0 - ramp) + freq * ramp
                    }
                }
            })
            .collect();
        // See the long comment in `rope_launch_yarn`: the rope mscale is NOT
        // the kq-scale mscale, and llama.cpp's (1 + 0.1*ln(1/freq_scale))
        // boost belongs here with the ramp that gates it.
        let mscale = cfg
            .yarn
            .map(|y| y.rope_mscale.unwrap_or(y.attention_factor) * (1.0 + 0.1 * (y.factor).ln()))
            .unwrap_or(1.0_f32);
        (inv_freq, mscale)
    }

    /// GPU-side YaRN / partial-rotary RoPE: computes `inv_freq[]` on the host, uploads it once per call, then dispatches `grim_rope_yarn` entirely on-device.
    /// # Contract - `x_s` must have a valid device pointer (caller checks `device_ptr_is_valid`).
    pub(crate) fn rope_launch_yarn(
        &self,
        x_s: &RocmStorage,
        positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // P1-3: raw HIP ops below bind to the calling thread's current
        // device — pin to the owning ordinal (see matmul_op fix, 2026-08-23e).
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dims = out_shape.dims();
        if dims.len() != 3 || dims[2] != cfg.dim {
            return Err(Error::Shape(format!(
                "rope_launch_yarn: expected [B,S,D={}], got {:?}",
                cfg.dim, dims
            )));
        }
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let rotary_dim = cfg.rotary_dim.min(d);
        let rotary_half = rotary_dim / 2;
        if positions.len() != s {
            return Err(Error::Shape(
                "rope_launch_yarn: positions length must match seq_len".into(),
            ));
        }

        // Cache YaRN inv_freq[] per (ordinal, config) so steady-state decode does zero
        // hipMalloc/hipFreeAsync/sync hipMemcpy per Q/K RoPE call.
        type FreqKey = (usize, usize, u32, u32, u32, u32, u32);
        static YARN_FREQ_CACHE: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<FreqKey, (usize, f32)>>,
        > = std::sync::OnceLock::new();
        let (yf, ybf, ybs, yoc) = match cfg.yarn {
            Some(ref y) => (
                y.factor.to_bits(),
                y.beta_fast.to_bits(),
                y.beta_slow.to_bits(),
                y.original_max_pos as u32,
            ),
            None => (0, 0, 0, 0),
        };
        let freq_key: FreqKey = (
            self.ordinal,
            rotary_half,
            cfg.base.to_bits(),
            yf,
            ybf,
            ybs,
            yoc,
        );
        let (mut freq_ptr, mscale) = {
            let mut cache = YARN_FREQ_CACHE
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(&(ptr, ms)) = cache.get(&freq_key) {
                (ptr as *mut std::ffi::c_void, ms)
            } else {
                let (inv_freq, ms) = Self::yarn_inv_freq_and_mscale(cfg);
                let ptr = upload_device_buffer(self.ordinal, &inv_freq)?;
                cache.insert(freq_key, (ptr as usize, ms));
                (ptr, ms)
            }
        };

        // Reuse a per-device positions scratch buffer updated async on the active stream.
        // During HIP graph capture, the caller pre-updates YARN_POS_SCRATCH via
        // `set_yarn_pos_scratch` before replay so no host stack pointer is baked into the graph.
        let mut pos_ptr = {
            let mut cache = YARN_POS_SCRATCH
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let entry = cache
                .entry((self.ordinal, positions.len()))
                .or_insert((0, 0));
            if entry.1 < positions.len() {
                if entry.0 != 0 {
                    unsafe {
                        let _ =
                            hipFreeAsync(entry.0 as *mut std::ffi::c_void, self.active_stream());
                    }
                }
                let new_cap = positions.len().next_power_of_two().max(64);
                let mut new_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
                crate::check_hip("rope_launch_yarn hipMalloc(pos_scratch)", unsafe {
                    crate::hipMalloc(&mut new_ptr, new_cap * std::mem::size_of::<u32>())
                })?;
                *entry = (new_ptr as usize, new_cap);
            }
            let ptr = entry.0 as *mut std::ffi::c_void;
            if !self.is_capturing() {
                crate::check_hip("rope_launch_yarn hipMemcpyAsync(pos)", unsafe {
                    crate::device::handles::hipMemcpyAsync(
                        ptr,
                        positions.as_ptr() as *const std::ffi::c_void,
                        std::mem::size_of_val(positions),
                        crate::HipMemcpyKind::HostToDevice,
                        self.active_stream(),
                    )
                })?;
            }
            ptr
        };

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut b_i = b as i32;
        let mut s_i = s as i32;
        let mut d_i = d as i32;
        let mut rh_i = rotary_half as i32;
        let mut ms_f = mscale;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };

        // Launch grid covers max(b*s*rotary_half, b*s*copy_len) threads to
        // handle both the rotate pass and the verbatim-copy pass in one kernel launch.
        let copy_len = d - 2 * rotary_half;
        let total = b
            * s
            * rotary_half
                .max(if copy_len > 0 { copy_len } else { 0 })
                .max(1);
        let (grid, block) = linear_launch(total);

        let stream = self.launch_compute_kernel(
            "grim_rope_yarn",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut pos_ptr),
                arg(&mut freq_ptr),
                arg(&mut out_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut rh_i),
                arg(&mut ms_f),
                arg(&mut inter_i),
            ],
        )?;

        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Item 3: device-base RoPE writing into a CALLER-PROVIDED output buffer.
    /// No allocation inside — required for HIP graph capture (stable pointers
    /// across replays). Same kernel as `rope_dev_base`, different output target.
    pub fn rope_dev_base_into(
        &self,
        q_storage: &dyn BackendStorage,
        pos_base_dev: &dyn BackendStorage,
        out_storage: &RocmStorage,
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
        num_heads: usize,
        steps: usize,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dim = cfg.dim;
        let base = cfg.base;
        let q_s = as_rocm(q_storage)?;
        let pos_s = as_rocm(pos_base_dev)?;
        if !q_s.device_ptr_is_valid() || !pos_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rope_dev_base_into: input lacks a valid device pointer".into(),
            ));
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "rope_dev_base_into expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let expected_s = (num_heads * steps) as i32;
        if s != expected_s {
            return Err(Error::Shape(format!(
                "rope_dev_base_into: out_shape middle dim {s} != num_heads({num_heads})*steps({steps})={expected_s}"
            )));
        }
        let d = dim as i32;
        let half = d / 2;

        let mut out_ptr = dev_ptr(out_storage)?;
        let mut x_ptr = dev_ptr(q_s)?;
        let mut pos_ptr = dev_ptr(pos_s)?;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };
        let mut heads_i = num_heads as i32;
        let mut rotary_i = cfg.rotary_dim.min(dim) as i32;

        // One thread per (batch, step, half-pair): the kernel loops over heads.
        let nh = num_heads.max(1) as i32;
        let total = (b * (s / nh) * half) as usize;
        let (grid, block) = linear_launch(total);

        self.launch_compute_kernel(
            "grim_rope_dev_base",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut pos_ptr),
                arg(&mut out_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut half_i),
                arg(&mut base_f),
                arg(&mut inter_i),
                arg(&mut heads_i),
                arg(&mut rotary_i),
            ],
        )?;

        Ok(())
    }

    /// Capture-safe YaRN RoPE into a caller-provided buffer: the [`Self::rope_launch_yarn`]
    /// math (same ramp, same mscale, same `grim_rope_yarn` rotation) with NO
    /// allocation and NO upload inside — the inv_freq table is a persistent
    /// device buffer the caller builds once at graph creation, and the
    /// position is a single device u32 broadcast to every row (`grim_rope_yarn_pos0`).
    /// `rope_dev_base_into` cannot serve a YaRN model: it takes only `base`
    /// and no ramp/mscale, so a YaRN checkpoint's graph path rotates by the
    /// WRONG ANGLES while preserving every pair's norm (rms-identical,
    /// values permuted by angle).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_dev_yarn_pos0_into(
        &self,
        x_storage: &dyn BackendStorage,
        pos_dev: &dyn BackendStorage,
        inv_freq_dev: &RocmStorage,
        out_storage: &RocmStorage,
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dims = out_shape.dims();
        if dims.len() != 3 || dims[2] != cfg.dim {
            return Err(Error::Shape(format!(
                "rope_dev_yarn_pos0_into expects (B,S,D={}), got {:?}",
                cfg.dim, dims
            )));
        }
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let rotary_dim = cfg.rotary_dim.min(d);
        let rotary_half = rotary_dim / 2;
        let x_s = as_rocm(x_storage)?;
        let pos_s = as_rocm(pos_dev)?;
        if !x_s.device_ptr_is_valid() || !pos_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rope_dev_yarn_pos0_into: input lacks a valid device pointer".into(),
            ));
        }
        let (_, mscale) = Self::yarn_inv_freq_and_mscale(cfg);

        let mut x_ptr = dev_ptr(x_s)?;
        let mut pos_ptr = dev_ptr(pos_s)?;
        let mut freq_ptr = dev_ptr(inv_freq_dev)?;
        let mut out_ptr = dev_ptr(out_storage)?;
        let mut b_i = b as i32;
        let mut s_i = s as i32;
        let mut d_i = d as i32;
        let mut rh_i = rotary_half as i32;
        let mut ms_f = mscale;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };

        let copy_len = d - 2 * rotary_half;
        let total = b
            * s
            * rotary_half
                .max(if copy_len > 0 { copy_len } else { 0 })
                .max(1);
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_rope_yarn_pos0",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut pos_ptr),
                arg(&mut freq_ptr),
                arg(&mut out_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut rh_i),
                arg(&mut ms_f),
                arg(&mut inter_i),
            ],
        )?;
        Ok(())
    }

    /// PLAN-decode-throughput-restore: fused QK-norm + device-base RoPE,
    /// written into caller-provided buffers (capture-safe, in place OK).
    /// Normalizes each head row with `gamma`/`eps` (plain RMS over head_dim),
    /// then applies NeoX/interleaved rotation. Requires head_dim == 64
    /// (half == warpSize) — the caller falls back to the split path otherwise.
    pub fn qk_rope_dev_base_into(
        &self,
        x: &dyn BackendStorage,
        pos_base_dev: &dyn BackendStorage,
        gamma: &dyn BackendStorage,
        eps: f32,
        out: &RocmStorage,
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
        num_heads: usize,
        steps: usize,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dim = cfg.dim;
        let base = cfg.base;
        let x_s = as_rocm(x)?;
        let pos_s = as_rocm(pos_base_dev)?;
        if !x_s.device_ptr_is_valid() || !pos_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "qk_rope_dev_base_into: input lacks a valid device pointer".into(),
            ));
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "qk_rope_dev_base_into expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let expected_s = (num_heads * steps) as i32;
        if s != expected_s {
            return Err(Error::Shape(format!(
                "qk_rope_dev_base_into: middle dim {s} != num_heads*steps={expected_s}"
            )));
        }
        let d = dim as i32;
        let half = d / 2;
        let rotary_dim = if cfg.rotary_dim > 0 {
            cfg.rotary_dim
        } else {
            dim
        } as i32;
        let use_wide = std::env::var("GRIM_FUSED_QK_ROPE")
            .map(|v| v == "1")
            .unwrap_or(false)
            || d != 64
            || rotary_dim != d;
        if use_wide {
            if !matches!(d, 64 | 128 | 256)
                || rotary_dim <= 0
                || rotary_dim > d
                || (rotary_dim % 2 != 0)
            {
                return Err(Error::Backend(format!(
                    "qk_rope_dev_base_into wide path requires head_dim in {{64,128,256}} and even rotary_dim <= d, got d={d}, rotary_dim={rotary_dim}"
                )));
            }
        } else if half != 32 {
            return Err(Error::Backend(format!(
                "qk_rope_dev_base_into requires head_dim 64 (half==warpSize), got {d}"
            )));
        }

        let mut out_ptr = dev_ptr(out)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut pos_ptr = dev_ptr(pos_s)?;
        let mut g_ptr = dev_ptr(as_rocm(gamma)?)?;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut rotary_i = rotary_dim;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };
        let mut heads_i = num_heads as i32;
        let mut eps_f = eps;

        if use_wide {
            let grid = HipDim3::new((b * s) as u32, 1, 1);
            let block = HipDim3::new(d as u32, 1, 1);
            self.launch_compute_kernel(
                "grim_qk_rope_wide_dev_base",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut pos_ptr),
                    arg(&mut g_ptr),
                    arg(&mut out_ptr),
                    arg(&mut b_i),
                    arg(&mut s_i),
                    arg(&mut d_i),
                    arg(&mut rotary_i),
                    arg(&mut base_f),
                    arg(&mut inter_i),
                    arg(&mut heads_i),
                    arg(&mut eps_f),
                ],
            )?;
        } else {
            let total = (b * s * half) as usize;
            let (grid, block) = linear_launch(total);

            self.launch_compute_kernel(
                "grim_qk_rope_dev_base",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut pos_ptr),
                    arg(&mut g_ptr),
                    arg(&mut out_ptr),
                    arg(&mut b_i),
                    arg(&mut s_i),
                    arg(&mut d_i),
                    arg(&mut half_i),
                    arg(&mut base_f),
                    arg(&mut inter_i),
                    arg(&mut heads_i),
                    arg(&mut eps_f),
                ],
            )?;
        }
        Ok(())
    }

    /// PLAN 4 Task 4: QK-rope + KV-append fusion for the K/V pair — one
    /// launch replaces (qk_rope k, kv_append k, kv_append v). Bit-identical
    /// to the separate launches (pair-identical thread mapping, same
    /// offsets, same f16 conversion). Q rope stays separate (no append);
    /// bump stays after attention (which reads pre-bump total_dev).
    /// Same `half == 32` warpSize constraint as `qk_rope_dev_base_into`;
    /// caller falls back to the split path otherwise. Graph-capture safe
    /// (caller-owned buffers, no H2D/sync/alloc).
    ///
    /// F16 gate replicated from `kernels::qkv_attention::kv_f16_enabled`
    /// (not imported: that module's f16 plumbing stays out of this commit;
    /// this 4-line contract is pinned by `docs/debug-vars.md`).
    pub fn qk_rope_append_kv_into(
        &self,
        k: &dyn BackendStorage,
        pos_base_dev: &dyn BackendStorage,
        gamma_k: &dyn BackendStorage,
        eps: f32,
        v: &dyn BackendStorage,
        k_out: &RocmStorage,
        k_arena: &dyn BackendStorage,
        v_arena: &dyn BackendStorage,
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
        nkv_heads: usize,
        steps: usize,
        kv_stride: usize,
        arena_slot_stride: usize,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        // Storage truth (mirrors kv_append): uniform F32 or uniform F16
        // arenas work regardless of GRIM_F16_KV; mixed or packed fail loud.
        let mut k_f16_opt: Option<bool> = None;
        for (arena, what) in [(k_arena, "rope_append k"), (v_arena, "rope_append v")] {
            let s = arena
                .as_any()
                .downcast_ref::<RocmStorage>()
                .ok_or_else(|| Error::Backend(format!("{what}: arena must be RocmStorage")))?;
            let is_f16 = match s.dtype.arith {
                grim_tensor::dtype::ArithType::F16 => true,
                grim_tensor::dtype::ArithType::F32 => false,
                other => {
                    return Err(Error::Backend(format!(
                        "{what}: arena dtype {other:?} needs the paged quant path"
                    )));
                }
            };
            match k_f16_opt {
                None => k_f16_opt = Some(is_f16),
                Some(prev) if prev != is_f16 => {
                    return Err(Error::Backend(
                        "rope_append: K/V arenas must share one dtype (storage truth)".into(),
                    ));
                }
                _ => {}
            }
        }
        let f16_want = k_f16_opt.unwrap_or(false);
        let dim = cfg.dim;
        let base = cfg.base;
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "qk_rope_append_kv expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let expected_s = (nkv_heads * steps) as i32;
        if s != expected_s {
            return Err(Error::Shape(format!(
                "qk_rope_append_kv: middle dim {s} != nkv_heads*steps={expected_s}"
            )));
        }
        let d = dim as i32;
        let half = d / 2;
        if half != 32 {
            return Err(Error::Backend(format!(
                "qk_rope_append_kv requires head_dim 64 (half==warpSize), got {d}"
            )));
        }
        let k_s = as_rocm(k)?;
        let pos_s = as_rocm(pos_base_dev)?;
        let v_s = as_rocm(v)?;
        if !k_s.device_ptr_is_valid() || !pos_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "qk_rope_append_kv: input lacks a valid device pointer".into(),
            ));
        }
        let mut k_ptr = dev_ptr(k_s)?;
        let mut pos_ptr = dev_ptr(pos_s)?;
        let mut g_ptr = dev_ptr(as_rocm(gamma_k)?)?;
        let mut v_ptr = dev_ptr(v_s)?;
        let mut k_out_ptr = dev_ptr(k_out)?;
        let mut k_arena_ptr = dev_ptr(as_rocm(k_arena)?)?;
        let mut v_arena_ptr = dev_ptr(as_rocm(v_arena)?)?;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };
        let mut nkv_i = nkv_heads as i32;
        let mut eps_f = eps;
        let mut kv_stride_i = kv_stride as i32;
        let mut steps_i = steps as i32;
        let mut slot_stride_i = arena_slot_stride as i32;
        let mut f16_i = f16_want as i32;

        let total = (b * s * half) as usize;
        let (grid, block) = linear_launch(total);

        self.launch_compute_kernel(
            "grim_qk_rope_append_kv",
            grid,
            block,
            &mut [
                arg(&mut k_ptr),
                arg(&mut pos_ptr),
                arg(&mut g_ptr),
                arg(&mut v_ptr),
                arg(&mut k_out_ptr),
                arg(&mut k_arena_ptr),
                arg(&mut v_arena_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut half_i),
                arg(&mut base_f),
                arg(&mut inter_i),
                arg(&mut nkv_i),
                arg(&mut eps_f),
                arg(&mut kv_stride_i),
                arg(&mut steps_i),
                arg(&mut slot_stride_i),
                arg(&mut f16_i),
            ],
        )?;
        Ok(())
    }

    /// Item 2: device-base RoPE for the decode path. Instead of uploading a
    /// per-layer per-token `positions[]` host vector, the single base position
    /// lives in a device buffer (`pos_base_dev`, one u32) and the kernel derives
    /// each step's position as `base + si` internally. Same fp32 math as `rope`.
    ///
    /// `pos_base_dev` must point to device memory holding one u32 (the absolute
    /// position of step 0); `steps` query positions are rotated by base..base+steps-1.
    /// `q_storage` is the per-head, RoPE-normalized Q/K (already reshaped to
    /// `[1, heads*steps, head_dim]`). Returns the rotated storage.
    pub fn rope_dev_base(
        &self,
        q_storage: &dyn BackendStorage,
        pos_base_dev: &dyn BackendStorage,
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
        num_heads: usize,
        steps: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dim = cfg.dim;
        let base = cfg.base;
        let q_s = as_rocm(q_storage)?;
        let pos_s = as_rocm(pos_base_dev)?;
        if !q_s.device_ptr_is_valid() || !pos_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rope_dev_base: input lacks a valid device pointer".into(),
            ));
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "rope_dev_base expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let expected_s = (num_heads * steps) as i32;
        if s != expected_s {
            return Err(Error::Shape(format!(
                "rope_dev_base: out_shape middle dim {s} != num_heads({num_heads})*steps({steps})={expected_s}"
            )));
        }
        let d = dim as i32;
        let half = d / 2;

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut x_ptr = dev_ptr(q_s)?;
        let mut pos_ptr = dev_ptr(pos_s)?;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };
        let mut heads_i = num_heads as i32;
        let mut rotary_i = cfg.rotary_dim.min(dim) as i32;

        // One thread per (batch, step, half-pair): the kernel loops over heads.
        let nh = num_heads.max(1) as i32;
        let total = (b * (s / nh) * half) as usize;
        let (grid, block) = linear_launch(total);

        self.launch_compute_kernel(
            "grim_rope_dev_base",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut pos_ptr),
                arg(&mut out_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut half_i),
                arg(&mut base_f),
                arg(&mut inter_i),
                arg(&mut heads_i),
                arg(&mut rotary_i),
            ],
        )?;

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// SPEED-DOT-OPFUSE (Phase 4a): fused RMSNorm + RoPE for Q/K paths.
    /// Normalizes x across head_dim d with optional norm_weight, then applies RoPE rotation
    /// using positions.
    pub fn rmsnorm_rope(
        &self,
        x_storage: &dyn BackendStorage,
        norm_weight: Option<&dyn BackendStorage>,
        positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dim = cfg.dim;
        let base = cfg.base;
        let x_s = as_rocm(x_storage)?;
        if !x_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rmsnorm_rope: x lacks valid device ptr".into(),
            ));
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "rmsnorm_rope expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let d = dim as i32;
        let half = d / 2;
        if positions.len() != s as usize {
            return Err(Error::Shape(
                "rmsnorm_rope: positions length must match seq_len".into(),
            ));
        }

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut w_ptr = match norm_weight {
            Some(w) => dev_ptr(as_rocm(w)?)?,
            None => 0u64,
        };
        let mut pos_ptr = upload_device_buffer(self.ordinal, positions)?;
        let mut eps_f = eps;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };

        let total = (b * s * half) as usize;
        let (grid, block) = linear_launch(total);

        self.launch_compute_kernel(
            "grim_rmsnorm_rope",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w_ptr),
                arg(&mut pos_ptr),
                arg(&mut out_ptr),
                arg(&mut eps_f),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut half_i),
                arg(&mut base_f),
                arg(&mut inter_i),
            ],
        )?;

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// Launch LFM2-style fused QKV projection: MXFP4 GEMM (x @ W_qkv) followed by per-head QK-Norm + RoPE (YaRN-aware).
    /// The GEMM result is staged in a scratch buffer (or `out_all` if provided) and consumed.
    pub fn launch_fused_mxfp4_gemm_qk_norm_rope_kv(
        &self,
        x_storage: &RocmStorage,
        gamma_q_storage: &RocmStorage,
        gamma_k_storage: &RocmStorage,
        w_codes_storage: &RocmStorage,
        w_exps_storage: &RocmStorage,
        q_out_storage: Option<&RocmStorage>,
        k_cache_storage: Option<&RocmStorage>,
        v_cache_storage: Option<&RocmStorage>,
        out_all_storage: Option<&RocmStorage>,
        positions_storage: Option<&RocmStorage>,
        m: usize,
        k: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        inv_freq_storage: Option<&RocmStorage>,
        mscale: f32,
        eps: f32,
        max_seq_len: usize,
        rope_interleaved: bool,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let gamma_q_ptr = gamma_q_storage.device_ptr.ok_or_else(|| {
            Error::Backend("fused_mxfp4_gemm_qk_norm_rope_kv: gamma_q has no device ptr".into())
        })?;
        let gamma_k_ptr = gamma_k_storage.device_ptr.ok_or_else(|| {
            Error::Backend("fused_mxfp4_gemm_qk_norm_rope_kv: gamma_k has no device ptr".into())
        })?;

        let n_q = num_q_heads * head_dim;
        let n_k = num_kv_heads * head_dim;
        let n_total = n_q + 2 * n_k;

        // Stage the raw QKV GEMM output. Reuse `out_all` if supplied; otherwise
        // allocate a transient scratch buffer freed after the stream syncs.
        let scratch = if out_all_storage.is_some() {
            None
        } else {
            Some(RocmStorage::alloc_gpu(
                &Shape::from_slice(&[m, n_total]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?)
        };
        let gemm_storage: &RocmStorage = match (out_all_storage, &scratch) {
            (Some(o), _) => o,
            (None, Some(s)) => s,
            (None, None) => unreachable!(),
        };
        let gemm_ptr = gemm_storage.device_ptr.ok_or_else(|| {
            Error::Backend("fused_mxfp4_gemm_qk_norm_rope_kv: gemm buffer has no device ptr".into())
        })?;

        // Phase 1: MXFP4 GEMM -> gemm_out (C = x @ W_qkv)
        self.launch_mxfp4_gemm_tiled(
            x_storage,
            w_codes_storage.device_ptr_u64().ok_or_else(|| {
                Error::Backend("fused_mxfp4_gemm_qk_norm_rope_kv: codes ptr".into())
            })?,
            w_exps_storage.device_ptr_u64().ok_or_else(|| {
                Error::Backend("fused_mxfp4_gemm_qk_norm_rope_kv: exps ptr".into())
            })?,
            gemm_storage,
            m,
            n_total,
            k,
        )?;

        // Phase 2: per-head QK-Norm + RoPE -> q_out / k_cache / v_cache
        let q_out_ptr = q_out_storage.and_then(|s| s.device_ptr).unwrap_or(0);
        let k_cache_ptr = k_cache_storage.and_then(|s| s.device_ptr).unwrap_or(0);
        let v_cache_ptr = v_cache_storage.and_then(|s| s.device_ptr).unwrap_or(0);
        let positions_ptr = positions_storage.and_then(|s| s.device_ptr).unwrap_or(0);
        let inv_freq_ptr = inv_freq_storage.and_then(|s| s.device_ptr).unwrap_or(0);

        let total = m * (num_q_heads + 2 * num_kv_heads);
        let (grid, block) = linear_launch(total);

        let mut gemmptr = gemm_ptr;
        let mut gqptr = gamma_q_ptr;
        let mut gkptr = gamma_k_ptr;
        let mut posptr = positions_ptr;
        let mut qptr = q_out_ptr;
        let mut kptr = k_cache_ptr;
        let mut vptr = v_cache_ptr;
        let mut mm = m as i32;
        let mut nq = num_q_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut rd = rotary_dim as i32;
        let mut theta = rope_theta;
        let mut invfreqptr = inv_freq_ptr;
        let mut mscale_val = mscale;
        let mut eps_val = eps;
        let mut max_seq = max_seq_len as i32;
        let mut rope_ilv = rope_interleaved as i32;

        let stream = self.launch_compute_kernel(
            "grim_qk_norm_rope",
            grid,
            block,
            &mut [
                arg(&mut gemmptr),
                arg(&mut gqptr),
                arg(&mut gkptr),
                arg(&mut posptr),
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut mm),
                arg(&mut nq),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut rd),
                arg(&mut theta),
                arg(&mut invfreqptr),
                arg(&mut mscale_val),
                arg(&mut eps_val),
                arg(&mut max_seq),
                arg(&mut rope_ilv),
            ],
        )?;

        // The transient scratch buffer returns to the caching allocator when `scratch` drops at scope exit.
        // The previous code additionally hipFree'd the pointer by hand - a double free that also.
        drop(scratch);

        Ok(stream)
    }

    /// Launch Multimodal 3D Rotary Position Embedding (M-RoPE) for Q and K tensors.
    pub fn launch_mrope_qk(
        &self,
        q_storage: &RocmStorage,
        k_storage: &RocmStorage,
        positions_storage: &RocmStorage,
        num_tokens: usize,
        num_q_heads: usize,
        num_k_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        section_t: usize,
        section_h: usize,
        section_w: usize,
        rope_theta: f32,
    ) -> Result<*mut c_void> {
        let q_ptr = q_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("mrope_qk: q has no device ptr".into()))?;
        let k_ptr = k_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("mrope_qk: k has no device ptr".into()))?;
        let pos_ptr = positions_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("mrope_qk: positions has no device ptr".into()))?;

        let block_dim = HipDim3::new((rotary_dim / 2) as u32, 1, 1);
        let grid_dim = HipDim3::new(num_tokens as u32, (num_q_heads + num_k_heads) as u32, 1);

        let mut qptr = q_ptr;
        let mut kptr = k_ptr;
        let mut posptr = pos_ptr;
        let mut nt = num_tokens as i32;
        let mut nqh = num_q_heads as i32;
        let mut nkh = num_k_heads as i32;
        let mut hd = head_dim as i32;
        let mut rd = rotary_dim as i32;
        let mut st = section_t as i32;
        let mut sh = section_h as i32;
        let mut sw = section_w as i32;
        let mut theta = rope_theta;

        self.launch_compute_kernel(
            "grim_mrope_qk",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut posptr),
                arg(&mut nt),
                arg(&mut nqh),
                arg(&mut nkh),
                arg(&mut hd),
                arg(&mut rd),
                arg(&mut st),
                arg(&mut sh),
                arg(&mut sw),
                arg(&mut theta),
            ],
        )
    }
}
