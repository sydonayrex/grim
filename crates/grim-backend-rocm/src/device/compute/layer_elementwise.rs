//! Core tensor computation, GEMM, elementwise, autograd, and optimizer operations for `RocmDevice`.
//! Bare-impl elementwise/normalization ops (gelu, axpy, norms, silu-mul).

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, Shape};

use crate::device::roc_device::RocmDevice;
use crate::device::util::dev_ptr_dyn;
use crate::memory::storage::RocmStorage;
use crate::{RocmHandle, arg, as_rocm, dev_ptr, dtype_f32, linear_launch, warp_rows_launch};

impl RocmDevice {
    /// S2 (PLAN-kernel-fusion): elementwise `out = a * b` into
    /// CALLER-PROVIDED `out` — no allocation inside. Graph-capture-safe
    /// companion to [`Self::mul`] (same `grim_mul` kernel).
    pub fn mul_into(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<()> {
        let a_s = as_rocm(a)?;
        let b_s = as_rocm(b)?;
        if !a_s.device_ptr_is_valid() || !b_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "mul_into: inputs lack a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        let mut out_ptr = dev_ptr(out)?;
        let mut a_ptr = dev_ptr(a_s)?;
        let mut b_ptr = dev_ptr(b_s)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_mul",
            grid,
            block,
            &mut [
                arg(&mut a_ptr),
                arg(&mut b_ptr),
                arg(&mut out_ptr),
                arg(&mut n),
            ],
        )?;
        Ok(())
    }

    /// Fused gate: out *= sigmoid(gate) in one launch (Qwen3.5 attention
    /// output gate epilogue).
    pub fn sigmoid_mul_into(&self, gate: &dyn BackendStorage, out: &RocmStorage) -> Result<()> {
        let g_s = as_rocm(gate)?;
        if !g_s.device_ptr_is_valid() || !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "sigmoid_mul_into: inputs lack a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        let mut out_ptr = dev_ptr(out)?;
        let mut g_ptr = dev_ptr(g_s)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_sigmoid_mul",
            grid,
            block,
            &mut [arg(&mut g_ptr), arg(&mut out_ptr), arg(&mut n)],
        )?;
        Ok(())
    }

    /// Broadcast a per-channel vector `in` [dk] across heads -> `out` [nh, dk].
    /// Used by the on-device GDL-2 gate path so the shared erase/write/decay
    /// gates reach the fused kernel without a host readback.
    pub fn broadcast_heads(
        &self,
        in_: &dyn BackendStorage,
        out: &RocmStorage,
        dk: usize,
        nh: usize,
    ) -> Result<()> {
        let in_s = as_rocm(in_)?;
        if !in_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "broadcast_heads: input lacks a valid device pointer".into(),
            ));
        }
        if dk == 0 || nh == 0 || dk > 1024 {
            return Err(Error::Shape(format!(
                "broadcast_heads: require 1 <= dk <= 1024 and nh > 0, got dk={dk}, nh={nh}"
            )));
        }
        let total = dk
            .checked_mul(nh)
            .ok_or_else(|| Error::Shape("broadcast_heads: dk * nh overflow".into()))?;
        if in_s.shape().elem_count() != dk || out.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "broadcast_heads: expected input [{dk}] and output [{nh}, {dk}], got {} and {} elements",
                in_s.shape().elem_count(),
                out.shape().elem_count(),
            )));
        }
        let mut dk_i = i32::try_from(dk)
            .map_err(|_| Error::Shape(format!("broadcast_heads: dk={dk} exceeds i32")))?;
        let mut nh_i = i32::try_from(nh)
            .map_err(|_| Error::Shape(format!("broadcast_heads: nh={nh} exceeds i32")))?;
        let mut out_ptr = dev_ptr(out)?;
        let mut in_ptr = dev_ptr(in_s)?;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_broadcast_heads",
            grid,
            block,
            &mut [
                arg(&mut in_ptr),
                arg(&mut out_ptr),
                arg(&mut dk_i),
                arg(&mut nh_i),
            ],
        )?;
        Ok(())
    }

    /// GQA head-repeat: expand K/V from `[nkv, hd]` to `[nh, hd]` by repeating
    /// each KV head `kv_group` times (`kv_h = h / kv_group`). One launch handles
    /// both K and V. `nh` must equal `nkv * kv_group`.
    pub fn head_repeat(
        &self,
        k_in: &dyn BackendStorage,
        v_in: &dyn BackendStorage,
        k_out: &RocmStorage,
        v_out: &RocmStorage,
        nkv: usize,
        nh: usize,
        kv_group: usize,
        hd: usize,
    ) -> Result<()> {
        let k_in_s = as_rocm(k_in)?;
        let v_in_s = as_rocm(v_in)?;
        if !k_in_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "head_repeat: k_in lacks a valid device pointer".into(),
            ));
        }
        if !v_in_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "head_repeat: v_in lacks a valid device pointer".into(),
            ));
        }
        if hd == 0 || nh == 0 || nkv == 0 || kv_group == 0 {
            return Err(Error::Shape(format!(
                "head_repeat: require hd>0, nh>0, nkv>0, kv_group>0 (got hd={hd}, nh={nh}, nkv={nkv}, kv_group={kv_group})"
            )));
        }
        if nh != nkv * kv_group {
            return Err(Error::Shape(format!(
                "head_repeat: nh must equal nkv * kv_group (got nh={nh}, nkv={nkv}, kv_group={kv_group})"
            )));
        }
        let total = hd
            .checked_mul(nh)
            .ok_or_else(|| Error::Shape("head_repeat: hd * nh overflow".into()))?;
        if k_in_s.shape().elem_count() != nkv * hd {
            return Err(Error::Shape(format!(
                "head_repeat: expected k_in [{nkv}, {hd}], got {} elements",
                k_in_s.shape().elem_count()
            )));
        }
        if v_in_s.shape().elem_count() != nkv * hd {
            return Err(Error::Shape(format!(
                "head_repeat: expected v_in [{nkv}, {hd}], got {} elements",
                v_in_s.shape().elem_count()
            )));
        }
        if k_out.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "head_repeat: expected k_out [{nh}, {hd}], got {} elements",
                k_out.shape().elem_count()
            )));
        }
        if v_out.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "head_repeat: expected v_out [{nh}, {hd}], got {} elements",
                v_out.shape().elem_count()
            )));
        }
        let mut nkv_i = i32::try_from(nkv)
            .map_err(|_| Error::Shape(format!("head_repeat: nkv={nkv} exceeds i32")))?;
        let mut nh_i = i32::try_from(nh)
            .map_err(|_| Error::Shape(format!("head_repeat: nh={nh} exceeds i32")))?;
        let mut kv_group_i = i32::try_from(kv_group)
            .map_err(|_| Error::Shape(format!("head_repeat: kv_group={kv_group} exceeds i32")))?;
        let mut hd_i = i32::try_from(hd)
            .map_err(|_| Error::Shape(format!("head_repeat: hd={hd} exceeds i32")))?;
        let mut k_in_ptr = dev_ptr(k_in_s)?;
        let mut v_in_ptr = dev_ptr(v_in_s)?;
        let mut k_out_ptr = dev_ptr(k_out)?;
        let mut v_out_ptr = dev_ptr(v_out)?;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_head_repeat",
            grid,
            block,
            &mut [
                arg(&mut k_in_ptr),
                arg(&mut v_in_ptr),
                arg(&mut k_out_ptr),
                arg(&mut v_out_ptr),
                arg(&mut nkv_i),
                arg(&mut nh_i),
                arg(&mut kv_group_i),
                arg(&mut hd_i),
            ],
        )?;
        Ok(())
    }

    /// Elementwise `out = silu(x)` into CALLER-PROVIDED `out` — no allocation inside.
    pub fn silu_into(&self, x: &dyn BackendStorage, out: &RocmStorage) -> Result<()> {
        let x_s = as_rocm(x)?;
        if !x_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "silu_into: input lacks a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        let mut out_ptr = dev_ptr(out)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_silu",
            grid,
            block,
            &mut [arg(&mut x_ptr), arg(&mut out_ptr), arg(&mut n)],
        )?;
        Ok(())
    }

    /// Elementwise `out = sigmoid(x)` into CALLER-PROVIDED `out` — no allocation inside.
    pub fn sigmoid_into(&self, x: &dyn BackendStorage, out: &RocmStorage) -> Result<()> {
        let x_s = as_rocm(x)?;
        if !x_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "sigmoid_into: input lacks a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        let mut out_ptr = dev_ptr(out)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_sigmoid",
            grid,
            block,
            &mut [arg(&mut x_ptr), arg(&mut out_ptr), arg(&mut n)],
        )?;
        Ok(())
    }

    /// Elementwise SiLU activation returning newly allocated storage.
    pub fn silu(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn BackendStorage>> {
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.silu_into(x, &out)?;
        Ok(Box::new(out))
    }

    /// Elementwise Sigmoid activation returning newly allocated storage.
    pub fn sigmoid(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn BackendStorage>> {
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.sigmoid_into(x, &out)?;
        Ok(Box::new(out))
    }

    /// Elementwise `out = gelu(x)` into CALLER-PROVIDED `out` — no allocation inside.
    pub fn gelu_into(&self, x: &dyn BackendStorage, out: &RocmStorage) -> Result<()> {
        let x_s = as_rocm(x)?;
        if !x_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "gelu_into: input lacks a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        let mut out_ptr = dev_ptr(out)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_gelu",
            grid,
            block,
            &mut [arg(&mut x_ptr), arg(&mut out_ptr), arg(&mut n)],
        )?;
        Ok(())
    }

    /// Elementwise GeLU activation returning newly allocated storage.
    pub fn gelu(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn BackendStorage>> {
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.gelu_into(x, &out)?;
        Ok(Box::new(out))
    }

    /// Elementwise GeLU-tanh gated multiplication `out = (gelu_tanh(gate)) * up` into CALLER-PROVIDED `out`.
    pub fn gelu_tanh_mul_into(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<()> {
        let mut gate_ptr = dev_ptr_dyn(gate)?;
        let mut up_ptr = dev_ptr_dyn(up)?;
        let total = out.shape().elem_count();
        if gate.shape().elem_count() != total || up.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "gelu_tanh_mul_into: elem mismatch gate={} up={} out={total}",
                gate.shape().elem_count(),
                up.shape().elem_count()
            )));
        }
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "gelu_tanh_mul_into: out lacks a valid device pointer".into(),
            ));
        }
        let mut out_ptr = dev_ptr(out)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_gelu_tanh_mul",
            grid,
            block,
            &mut [
                arg(&mut gate_ptr),
                arg(&mut up_ptr),
                arg(&mut out_ptr),
                arg(&mut n),
            ],
        )?;
        Ok(())
    }

    /// Elementwise GeLU-tanh gated multiplication returning newly allocated storage.
    pub fn gelu_tanh_mul(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn BackendStorage>> {
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.gelu_tanh_mul_into(gate, up, &out)?;
        Ok(Box::new(out))
    }

    /// Elementwise `out = cap * tanh(x / cap)` into CALLER-PROVIDED `out`.
    pub fn tanh_softcap_into(
        &self,
        x: &dyn BackendStorage,
        cap: f32,
        out: &RocmStorage,
    ) -> Result<()> {
        let x_s = as_rocm(x)?;
        if !x_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "tanh_softcap_into: input lacks a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        let mut out_ptr = dev_ptr(out)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut cap_f = cap;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_tanh_softcap",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut cap_f),
                arg(&mut out_ptr),
                arg(&mut n),
            ],
        )?;
        Ok(())
    }

    /// `out = a + s * b` writing into CALLER-PROVIDED `out`.
    pub fn axpy_into(
        &self,
        a: &dyn BackendStorage,
        s: f32,
        b: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<()> {
        let a_s = as_rocm(a)?;
        let b_s = as_rocm(b)?;
        if !a_s.device_ptr_is_valid() || !b_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "axpy_into: inputs lack a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        if a.shape().elem_count() != total || b.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "axpy_into: elem mismatch a={} b={} out={total}",
                a.shape().elem_count(),
                b.shape().elem_count()
            )));
        }
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "axpy_into: out lacks a valid device pointer".into(),
            ));
        }
        let mut out_ptr = dev_ptr(out)?;
        let mut a_ptr = dev_ptr(a_s)?;
        let mut b_ptr = dev_ptr(b_s)?;
        let mut s_f = s;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_axpy",
            grid,
            block,
            &mut [
                arg(&mut a_ptr),
                arg(&mut s_f),
                arg(&mut b_ptr),
                arg(&mut out_ptr),
                arg(&mut n),
            ],
        )?;
        Ok(())
    }

    /// `out = a + s * b` returning a newly allocated storage.
    pub fn axpy(
        &self,
        a: &dyn BackendStorage,
        s: f32,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn BackendStorage>> {
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.axpy_into(a, s, b, &out)?;
        Ok(Box::new(out))
    }

    /// `y = rms_norm(x, weight)` writing into CALLER-PROVIDED `out` — no
    /// allocation inside. Same kernel as [`CoreTensorOps::rms_norm`].
    /// `out_shape` carries row semantics explicitly (like
    /// `rope_dev_base_into`): it may reshape flat storage, so QK-norm over
    /// `[nh, hd]` rows can target a `[1, n]` slot and vice versa, provided
    /// element counts agree. In-place (`out` aliases `x`) is safe: the
    /// kernel reduces each row fully before storing it.
    /// Fused residual-add + RMS norm writing into caller-provided buffers.
    /// Decode-graph hot path: replaces (add_into + rms_norm_into) pairs with
    /// ONE launch. `norm_out` may alias `residual` (the kernel reads residual
    /// only in pass 1 and only reads the sum in pass 2).
    pub fn fused_add_rms_norm_into(
        &self,
        x: &dyn BackendStorage,
        residual: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        sum_out: &RocmStorage,
        norm_out: &RocmStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        use crate::device::util::dev_ptr_dyn;
        let mut x_ptr = dev_ptr_dyn(x)?;
        let mut r_ptr = dev_ptr_dyn(residual)?;
        let mut w_ptr = dev_ptr_dyn(weight)?;
        let row_len = out_shape
            .dims()
            .last()
            .copied()
            .ok_or_else(|| Error::Shape("fused_add_rms_norm_into: empty out dims".into()))?;
        let total = out_shape.elem_count();
        if x.shape().elem_count() != total
            || residual.shape().elem_count() != total
            || sum_out.shape().elem_count() != total
            || norm_out.shape().elem_count() != total
        {
            return Err(Error::Shape(format!(
                "fused_add_rms_norm_into: elem mismatch x={} r={} sum={} norm={} shape={total}",
                x.shape().elem_count(),
                residual.shape().elem_count(),
                sum_out.shape().elem_count(),
                norm_out.shape().elem_count()
            )));
        }
        if !sum_out.device_ptr_is_valid() || !norm_out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "fused_add_rms_norm_into: outputs lack valid device pointers".into(),
            ));
        }
        let mut y_ptr = dev_ptr(sum_out)?;
        let mut n_ptr = dev_ptr(norm_out)?;
        let mut row_len_i = row_len as i32;
        let mut eps_f = eps;
        let mut total_i = total as i32;
        let rows = total / row_len.max(1);
        if rows >= 1
            && rows <= 16
            && row_len >= 1024
            && !matches!(
                std::env::var("GRIM_RMS_NORM_DECODE").as_deref(),
                Ok("0" | "false" | "off")
            )
        {
            self.launch_compute_kernel(
                "grim_add_rms_norm_decode",
                crate::HipDim3::new(rows as u32, 1, 1),
                crate::HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut r_ptr),
                    arg(&mut w_ptr),
                    arg(&mut y_ptr),
                    arg(&mut n_ptr),
                    arg(&mut row_len_i),
                    arg(&mut eps_f),
                ],
            )?;
            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
        }
        let (grid, block) = warp_rows_launch(rows);
        self.launch_compute_kernel(
            "grim_add_rms_norm",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut r_ptr),
                arg(&mut w_ptr),
                arg(&mut y_ptr),
                arg(&mut n_ptr),
                arg(&mut row_len_i),
                arg(&mut eps_f),
                arg(&mut total_i),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
    }

    /// GRAVE Phase 1: elementwise f32 -> f16 conversion with element offsets
    /// (prefill writes into the f16 KV arena). Graph-capture safe.
    pub fn convert_f32_to_f16_into(
        &self,
        src: &dyn BackendStorage,
        src_off: usize,
        dst: &RocmStorage,
        dst_off: usize,
        n: usize,
    ) -> Result<()> {
        use crate::device::util::dev_ptr_dyn;
        let mut src_ptr = dev_ptr_dyn(src)?;
        let mut dst_ptr = dev_ptr(dst)?;
        let mut src_off_i = src_off as i32;
        let mut dst_off_i = dst_off as i32;
        let mut n_i = n as i32;
        let (grid, block) = linear_launch(n);
        self.launch_compute_kernel(
            "grim_f32_to_f16",
            grid,
            block,
            &mut [
                arg(&mut src_ptr),
                arg(&mut dst_ptr),
                arg(&mut src_off_i),
                arg(&mut dst_off_i),
                arg(&mut n_i),
            ],
        )?;
        Ok(())
    }

    pub fn rms_norm_into(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &RocmStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        use crate::device::util::dev_ptr_dyn;
        let mut x_ptr = dev_ptr_dyn(x)?;
        let mut w_ptr = dev_ptr_dyn(weight)?;
        let row_len = out_shape
            .dims()
            .last()
            .copied()
            .ok_or_else(|| Error::Shape("rms_norm_into: empty out dims".into()))?;
        let total = out_shape.elem_count();
        if x.shape().elem_count() != total || out.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "rms_norm_into: elem mismatch x={} out={} shape={total}",
                x.shape().elem_count(),
                out.shape().elem_count()
            )));
        }
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rms_norm_into: out lacks a valid device pointer".into(),
            ));
        }
        let mut out_ptr = dev_ptr(out)?;
        // Elementwise-INT8 weight (ForestRaven framed blob, 1-D norm): same
        // branch as the allocating `rms_norm`. WITHOUT this, the packed blob
        // reaches the F32 kernel and its header + i8 codes are read as f32
        // weights — i8 byte pairs spell NaN/Inf patterns, so every replayed
        // decode step NaNs the normed hidden (the .grim-vs-GGUF graph
        // divergence: GGUF norms are F32 and never took this path).
        if let Some(rs) = weight.as_any().downcast_ref::<RocmStorage>() {
            if matches!(
                rs.dtype().storage,
                grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Int8PerChannel)
            ) {
                let elem = rs.shape().elem_count();
                let base = w_ptr as usize;
                let mut codes_ptr = (base + 8) as *mut c_void;
                let mut scales_ptr = (base + 8 + elem + 8) as *mut c_void;
                let mut row_len_i = row_len as i32;
                let mut eps_f = eps;
                let mut total_i = total as i32;
                let (grid, block) = warp_rows_launch(total / row_len.max(1));
                // In-place (out aliases x) is safe: the kernel reads
                // x_row[col] and writes o_row[col] within one statement,
                // disjoint cols per lane.
                self.launch_compute_kernel(
                    "grim_rms_norm_i8",
                    grid,
                    block,
                    &mut [
                        arg(&mut x_ptr),
                        arg(&mut codes_ptr),
                        arg(&mut scales_ptr),
                        arg(&mut out_ptr),
                        arg(&mut row_len_i),
                        arg(&mut eps_f),
                        arg(&mut total_i),
                    ],
                )?;
                return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
            }
        }
        let mut row_len_i = row_len as i32;
        let mut eps_f = eps;
        let mut total_i = total as i32;
        let rows = total / row_len.max(1);
        if rows >= 1
            && rows <= 1_000_000
            && row_len >= 1024
            && !matches!(
                std::env::var("GRIM_RMS_NORM_DECODE").as_deref(),
                Ok("0" | "false" | "off")
            )
        {
            self.launch_compute_kernel(
                "grim_rms_norm_decode",
                crate::HipDim3::new(rows as u32, 1, 1),
                crate::HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_ptr),
                    arg(&mut out_ptr),
                    arg(&mut row_len_i),
                    arg(&mut eps_f),
                ],
            )?;
            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
        }
        let (grid, block) = warp_rows_launch(rows);
        // GRIM_DEBUG_NORM_SHAPES=1: one line per DISTINCT (dims, row_len) with
        // the launch geometry. A 2048-row x row_len=2 norm and a 1-row x 4096
        // norm have the SAME element count and wildly different cost, so the
        // element count alone cannot tell you whether a launch is misconfigured.
        // OnceLock, not a bare `var_os`: this sits on a per-layer path and the
        // eager fallback runs it ~81 times per token.
        static NORM_SHAPES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NORM_SHAPES.get_or_init(|| std::env::var_os("GRIM_DEBUG_NORM_SHAPES").is_some()) {
            use std::sync::{Mutex, OnceLock};
            static SEEN: OnceLock<Mutex<std::collections::HashSet<(Vec<usize>, usize)>>> =
                OnceLock::new();
            let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
            let key = (out_shape.dims().to_vec(), row_len);
            if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(key) {
                eprintln!(
                    "[norm-shapes] dims={:?} row_len={} total={} rows={} grid=({},{},1) block={}",
                    out_shape.dims(),
                    row_len,
                    total,
                    total / row_len.max(1),
                    grid.x,
                    grid.y,
                    block.x,
                );
            }
        }
        self.launch_compute_kernel(
            "grim_rms_norm",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w_ptr),
                arg(&mut out_ptr),
                arg(&mut row_len_i),
                arg(&mut eps_f),
                arg(&mut total_i),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
    }

    /// `y = (x - mean) / sqrt(var + eps) * w + b` per row (mean/variance
    /// LayerNorm, unlike RMS norm). `bias` may be `None` (kernel receives a
    /// NULL pointer). Writes into CALLER-PROVIDED `out`; in-place (`out`
    /// aliases `x`) is safe: each element is read once before the write pass.
    /// Capture-safe: pure kernel launches, no allocation, no sync.
    pub fn layer_norm_into(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        eps: f32,
        out: &RocmStorage,
        out_shape: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        use crate::device::util::dev_ptr_dyn;
        let mut x_ptr = dev_ptr_dyn(x)?;
        let mut w_ptr = dev_ptr_dyn(weight)?;
        let mut b_ptr: *mut c_void = match bias {
            Some(b) => dev_ptr_dyn(b)?,
            None => std::ptr::null_mut(),
        };
        let row_len = out_shape
            .dims()
            .last()
            .copied()
            .ok_or_else(|| Error::Shape("layer_norm_into: empty out dims".into()))?;
        let total = out_shape.elem_count();
        if x.shape().elem_count() != total || out.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "layer_norm_into: elem mismatch x={} out={} shape={total}",
                x.shape().elem_count(),
                out.shape().elem_count()
            )));
        }
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "layer_norm_into: out lacks a valid device pointer".into(),
            ));
        }
        let mut out_ptr = dev_ptr(out)?;
        let mut row_len_i = row_len as i32;
        let mut eps_f = eps;
        let mut total_i = total as i32;
        // Elementwise-INT8 weight/bias (ForestRaven framed blobs): frame
        // offsets computable host-side (1 B/elem — codes @+8, single f32
        // scale @+8+len+8); the kernel loads scales from device memory.
        // Bias codes may be NULL (unbiased norm -> add 0).
        let w_packed = weight.as_any().downcast_ref::<RocmStorage>().filter(|rs| {
            matches!(
                rs.dtype().storage,
                grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Int8PerChannel)
            )
        });
        if let Some(rs) = w_packed {
            let w_base_ptr = dev_ptr_dyn(weight)? as usize;
            let w_elem = rs.shape().elem_count();
            let mut w_codes = (w_base_ptr as usize + 8) as *mut c_void;
            let mut w_scales = (w_base_ptr as usize + 8 + w_elem + 8) as *mut c_void;
            let (mut b_codes, mut b_scales) = match bias {
                Some(b) => {
                    let bs = b.as_any().downcast_ref::<RocmStorage>().filter(|bs| {
                        matches!(
                            bs.dtype().storage,
                            grim_tensor::dtype::Storage::Block(
                                grim_tensor::dtype::BlockDtype::Int8PerChannel
                            )
                        )
                    });
                    match bs {
                        Some(bs) => {
                            let bbase = match dev_ptr_dyn(b) {
                                Ok(p) => p as usize,
                                Err(e) => return Err(e),
                            };
                            let belem = bs.shape().elem_count();
                            (
                                (bbase + 8) as *mut c_void,
                                (bbase + 8 + belem + 8) as *mut c_void,
                            )
                        }
                        None => (std::ptr::null_mut(), std::ptr::null_mut()),
                    }
                }
                None => (std::ptr::null_mut(), std::ptr::null_mut()),
            };
            let (grid, block) = warp_rows_launch(total / row_len.max(1));
            let handle = self.launch_compute_kernel(
                "grim_layer_norm_i8",
                grid,
                block,
                &mut [
                    arg(&mut x_ptr),
                    arg(&mut w_codes),
                    arg(&mut w_scales),
                    arg(&mut b_codes),
                    arg(&mut b_scales),
                    arg(&mut out_ptr),
                    arg(&mut row_len_i),
                    arg(&mut eps_f),
                    arg(&mut total_i),
                ],
            )?;
            let _ = handle; // launch fn returns the kernel handle ptr; stream-ordered
            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
        }
        let (grid, block) = warp_rows_launch(total / row_len.max(1));
        self.launch_compute_kernel(
            "grim_layer_norm",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w_ptr),
                arg(&mut b_ptr),
                arg(&mut out_ptr),
                arg(&mut row_len_i),
                arg(&mut eps_f),
                arg(&mut total_i),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
    }

    /// `y = a + b` writing into CALLER-PROVIDED `out` — no allocation inside.
    /// Same kernel as [`CoreTensorOps::add`]. In-place (`out` aliases an
    /// input) is safe: strictly per-element.
    pub fn add_into(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<Box<dyn ComputeHandle>> {
        let a_s = as_rocm(a)?;
        let b_s = as_rocm(b)?;
        if !a_s.device_ptr_is_valid() || !b_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "add_into: inputs lack a valid device pointer".into(),
            ));
        }
        let total = out.shape().elem_count();
        if a.shape().elem_count() != total || b.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "add_into: elem mismatch a={} b={} out={total}",
                a.shape().elem_count(),
                b.shape().elem_count()
            )));
        }
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "add_into: out lacks a valid device pointer".into(),
            ));
        }
        let mut out_ptr = dev_ptr(out)?;
        let mut a_ptr = dev_ptr(a_s)?;
        let mut b_ptr = dev_ptr(b_s)?;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_add",
            grid,
            block,
            &mut [
                arg(&mut a_ptr),
                arg(&mut b_ptr),
                arg(&mut out_ptr),
                arg(&mut n),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
    }

    /// `y = silu(gate) * up` writing into CALLER-PROVIDED `out` — no
    /// allocation inside. Same kernel as [`CoreTensorOps::silu_mul`].
    pub fn silu_mul_into(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<Box<dyn ComputeHandle>> {
        let gate_ptr_dyn = crate::device::util::dev_ptr_dyn(gate)?;
        let up_ptr_dyn = crate::device::util::dev_ptr_dyn(up)?;
        let total = out.shape().elem_count();
        if gate.shape().elem_count() != total || up.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "silu_mul_into: elem mismatch gate={} up={} out={total}",
                gate.shape().elem_count(),
                up.shape().elem_count()
            )));
        }
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "silu_mul_into: out lacks a valid device pointer".into(),
            ));
        }
        let mut out_ptr = dev_ptr(out)?;
        let mut gate_ptr = gate_ptr_dyn;
        let mut up_ptr = up_ptr_dyn;
        let mut n = total as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_silu_mul",
            grid,
            block,
            &mut [
                arg(&mut gate_ptr),
                arg(&mut up_ptr),
                arg(&mut out_ptr),
                arg(&mut n),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
    }
}

/// Xing4.0 MHC gate tensors produced by one `grim_mhc_gates` launch.
pub struct MhcGateTensors {
    pub pre: Box<dyn BackendStorage>,
    pub post: Box<dyn BackendStorage>,
    pub comb: Box<dyn BackendStorage>,
}

impl RocmDevice {
    /// Fused Xing4.0 hyper-connection gate math, one block per token.
    ///
    /// `proj` is `[seq, (2 + hc) * hc]` (pre | post | comb), `base` is `[mix]`,
    /// `scale` is `[3]`. Emits `pre` `[hc, seq]`, `post` `[hc, seq]`, and the
    /// Sinkhorn-normalized `comb` `[hc * hc, seq]` — all stream-major with the
    /// token index last, so downstream per-stream weight vectors are contiguous
    /// row slices. All device-resident.
    ///
    /// This exists so the gate math never round-trips to the host: the Sinkhorn
    /// iterations need per-token row/column reductions over `hc * hc` values,
    /// which no dim-wise reduction primitive exposes, and the projection is
    /// only 24 floats per token.
    pub fn mhc_gates_into(
        &self,
        proj: &dyn BackendStorage,
        base: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        seq: usize,
        hc: usize,
        iters: usize,
        hc_eps: f32,
        clamp_min: f32,
        clamp_max: f32,
    ) -> Result<MhcGateTensors> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        if seq == 0 {
            return Err(Error::Backend("mhc_gates_into: empty sequence".into()));
        }
        if hc == 0 || hc > 8 {
            return Err(Error::Backend(format!(
                "mhc_gates_into: hc must be 1..=8, got {hc}"
            )));
        }
        let proj_s = as_rocm(proj)?;
        let base_s = as_rocm(base)?;
        let scale_s = as_rocm(scale)?;
        if !proj_s.device_ptr_is_valid()
            || !base_s.device_ptr_is_valid()
            || !scale_s.device_ptr_is_valid()
        {
            return Err(Error::Backend(
                "mhc_gates_into: an input lacks a valid device pointer".into(),
            ));
        }
        let mix = (2 + hc) * hc;
        if proj_s.shape().elem_count() != seq * mix {
            return Err(Error::Shape(format!(
                "mhc_gates_into: proj holds {} elements, expected {seq}x{mix}",
                proj_s.shape().elem_count()
            )));
        }

        // Stream-major / token-last so each per-stream weight vector is a
        // contiguous row slice downstream (see grim_mhc_gates).
        let pre_shape = Shape::new(vec![hc, seq]);
        let comb_shape = Shape::new(vec![hc * hc, seq]);
        let pre = RocmStorage::alloc_gpu(&pre_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let post = RocmStorage::alloc_gpu(&pre_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let comb = RocmStorage::alloc_gpu(&comb_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        let mut proj_ptr = dev_ptr(proj_s)?;
        let mut base_ptr = dev_ptr(base_s)?;
        let mut scale_ptr = dev_ptr(scale_s)?;
        let mut pre_ptr = dev_ptr(&pre)?;
        let mut post_ptr = dev_ptr(&post)?;
        let mut comb_ptr = dev_ptr(&comb)?;
        let mut s = seq as i32;
        let mut h = hc as i32;
        let mut it = iters as i32;
        let mut eps = hc_eps;
        let mut cmin = clamp_min;
        let mut cmax = clamp_max;

        // One block per token; 64 threads keeps the shared-memory max reduction
        // in two wave32 waves on RDNA.
        self.launch_compute_kernel(
            "grim_mhc_gates",
            crate::HipDim3::new(seq as u32, 1, 1),
            crate::HipDim3::new(64, 1, 1),
            &mut [
                arg(&mut proj_ptr),
                arg(&mut base_ptr),
                arg(&mut scale_ptr),
                arg(&mut pre_ptr),
                arg(&mut post_ptr),
                arg(&mut comb_ptr),
                arg(&mut s),
                arg(&mut h),
                arg(&mut it),
                arg(&mut eps),
                arg(&mut cmin),
                arg(&mut cmax),
            ],
        )?;

        Ok(MhcGateTensors {
            pre: Box::new(pre),
            post: Box::new(post),
            comb: Box::new(comb),
        })
    }

    /// Same gate math as [`Self::mhc_gates_into`], writing into CALLER-provided
    /// storages so the decode-graph capture allocates nothing. `seq` must be 1
    /// for the graph step; the kernel itself is seq-generic.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_gates_launch_into(
        &self,
        proj: &dyn BackendStorage,
        base: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        pre_out: &RocmStorage,
        post_out: &RocmStorage,
        comb_out: &RocmStorage,
        seq: usize,
        hc: usize,
        iters: usize,
        hc_eps: f32,
        clamp_min: f32,
        clamp_max: f32,
    ) -> Result<()> {
        if seq == 0 {
            return Err(Error::Backend(
                "mhc_gates_launch_into: empty sequence".into(),
            ));
        }
        if hc == 0 || hc > 8 {
            return Err(Error::Backend(format!(
                "mhc_gates_launch_into: hc must be 1..=8, got {hc}"
            )));
        }
        let proj_s = as_rocm(proj)?;
        let base_s = as_rocm(base)?;
        let scale_s = as_rocm(scale)?;
        let mix = (2 + hc) * hc;
        if proj_s.shape().elem_count() != seq * mix {
            return Err(Error::Shape(format!(
                "mhc_gates_launch_into: proj holds {} elements, expected {seq}x{mix}",
                proj_s.shape().elem_count()
            )));
        }
        if pre_out.shape().elem_count() != hc * seq
            || post_out.shape().elem_count() != hc * seq
            || comb_out.shape().elem_count() != hc * hc * seq
        {
            return Err(Error::Shape(format!(
                "mhc_gates_launch_into: gate buffers sized pre={} post={} comb={}, expected {}/{}/{}",
                pre_out.shape().elem_count(),
                post_out.shape().elem_count(),
                comb_out.shape().elem_count(),
                hc * seq,
                hc * seq,
                hc * hc * seq
            )));
        }
        let mut proj_ptr = dev_ptr(proj_s)?;
        let mut base_ptr = dev_ptr(base_s)?;
        let mut scale_ptr = dev_ptr(scale_s)?;
        let mut pre_ptr = dev_ptr(pre_out)?;
        let mut post_ptr = dev_ptr(post_out)?;
        let mut comb_ptr = dev_ptr(comb_out)?;
        let mut s = seq as i32;
        let mut h = hc as i32;
        let mut it = iters as i32;
        let mut eps = hc_eps;
        let mut cmin = clamp_min;
        let mut cmax = clamp_max;
        self.launch_compute_kernel(
            "grim_mhc_gates",
            crate::HipDim3::new(seq as u32, 1, 1),
            crate::HipDim3::new(64, 1, 1),
            &mut [
                arg(&mut proj_ptr),
                arg(&mut base_ptr),
                arg(&mut scale_ptr),
                arg(&mut pre_ptr),
                arg(&mut post_ptr),
                arg(&mut comb_ptr),
                arg(&mut s),
                arg(&mut h),
                arg(&mut it),
                arg(&mut eps),
                arg(&mut cmin),
                arg(&mut cmax),
            ],
        )?;
        Ok(())
    }

    /// Capture-safe grouped FP32 RMS match:
    /// `out[g, :] = src[g, :] * (rms(ref[g, :]) / rms(src[g, :]))` for `group_len` channels per group.
    pub fn rms_match_into(
        &self,
        src: &dyn BackendStorage,
        ref_t: &dyn BackendStorage,
        out: &RocmStorage,
        group_len: usize,
        eps: f32,
    ) -> Result<()> {
        use crate::device::util::dev_ptr_dyn;
        let total = src.shape().elem_count();
        if group_len == 0
            || total % group_len != 0
            || ref_t.shape().elem_count() != total
            || out.shape().elem_count() != total
        {
            return Err(Error::Shape(format!(
                "rms_match_into: shape mismatch total={total} group_len={group_len} ref={} out={}",
                ref_t.shape().elem_count(),
                out.shape().elem_count()
            )));
        }
        let mut src_ptr = dev_ptr_dyn(src)?;
        let mut ref_ptr = dev_ptr_dyn(ref_t)?;
        let mut out_ptr = dev_ptr(out)?;
        let mut group_i = group_len as i32;
        let mut eps_f = eps;
        let mut total_i = total as i32;
        let (grid, block) = warp_rows_launch(total / group_len);
        self.launch_compute_kernel(
            "grim_rms_match_f32",
            grid,
            block,
            &mut [
                arg(&mut src_ptr),
                arg(&mut ref_ptr),
                arg(&mut out_ptr),
                arg(&mut group_i),
                arg(&mut eps_f),
                arg(&mut total_i),
            ],
        )?;
        Ok(())
    }

    /// Capture-safe fixed-address pre-folded LoRA accumulate:
    /// `out += (x @ a_t) @ b_eff_t` using pre-allocated `scratch_r` (`[rows, rank]`) and
    /// `delta_scratch` (`[rows, out_dim]`) with zero `hipMalloc` and zero host syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_addmm_into(
        &self,
        x: &dyn BackendStorage,
        a_t: &dyn BackendStorage,
        b_eff_t: &dyn BackendStorage,
        scratch_r: &RocmStorage,
        delta_scratch: &RocmStorage,
        out: &RocmStorage,
    ) -> Result<()> {
        self.matmul_into(x, a_t, scratch_r)?;
        self.matmul_into(scratch_r, b_eff_t, delta_scratch)?;
        self.add_into(out, delta_scratch, out)?;
        Ok(())
    }

    /// Capture-safe loop cross-pass blend kernel:
    /// - `mode == 0` (WorkspaceEntry): `out = a + w_b * (b - a) + w_c * c`
    /// - `mode == 1` (CrossPassMixer): `out = a + w_b * a + w_c * c`
    /// - `mode == 2` (LoopCD-Hidden):  `out = a + omega * (a - b)`
    #[allow(clippy::too_many_arguments)]
    pub fn loop_blend_into(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        c: &dyn BackendStorage,
        w_b: &dyn BackendStorage,
        w_c: &dyn BackendStorage,
        out: &RocmStorage,
        cols: usize,
        mode: i32,
        omega: f32,
    ) -> Result<()> {
        use crate::device::util::dev_ptr_dyn;
        let total = a.shape().elem_count();
        if cols == 0 || total % cols != 0 || out.shape().elem_count() != total {
            return Err(Error::Shape(format!(
                "loop_blend_into: shape mismatch total={total} cols={cols} out={}",
                out.shape().elem_count()
            )));
        }
        let mut a_ptr = dev_ptr_dyn(a)?;
        let mut b_ptr = dev_ptr_dyn(b)?;
        let mut c_ptr = dev_ptr_dyn(c)?;
        let mut wb_ptr = dev_ptr_dyn(w_b)?;
        let mut wc_ptr = dev_ptr_dyn(w_c)?;
        let mut out_ptr = dev_ptr(out)?;
        let mut cols_i = cols as i32;
        let mut total_i = total as i32;
        let mut mode_i = mode;
        let mut omega_f = omega;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_loop_blend_f32",
            grid,
            block,
            &mut [
                arg(&mut a_ptr),
                arg(&mut b_ptr),
                arg(&mut c_ptr),
                arg(&mut wb_ptr),
                arg(&mut wc_ptr),
                arg(&mut out_ptr),
                arg(&mut cols_i),
                arg(&mut total_i),
                arg(&mut mode_i),
                arg(&mut omega_f),
            ],
        )?;
        Ok(())
    }

    /// Fused `silu(x * scale)` on GPU (eliminates separate mul_scalar + silu launches
    /// in `Qwen38HyperConnection::prepare`).
    pub fn scale_silu(
        &self,
        x: &dyn BackendStorage,
        scale: f32,
        shape: &Shape,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let x_s = as_rocm(x)?;
        let out = RocmStorage::alloc_gpu(shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let n = shape.elem_count();
        let mut x_ptr = dev_ptr(x_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut scale_f = scale;
        let mut n_i = n as i32;
        let (grid, block) = linear_launch(n);
        self.launch_compute_kernel(
            "grim_scale_silu_f32",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut out_ptr),
                arg(&mut scale_f),
                arg(&mut n_i),
            ],
        )?;
        Ok(out)
    }

    /// Fused `sum_{c=0..hc_count-1} sigmoid(mix[t, c*H + d]) * x_norm[t, c*H + d]` on GPU
    /// (eliminates separate sigmoid + reduce_weighted_streams launches in `Qwen38HyperConnection::prepare`).
    pub fn sigmoid_weighted_stream_reduce(
        &self,
        x_norm: &dyn BackendStorage,
        mix: &dyn BackendStorage,
        seq_len: usize,
        hc_count: usize,
        hidden_size: usize,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let xn_s = as_rocm(x_norm)?;
        let mix_s = as_rocm(mix)?;
        let out_shape = Shape::new(vec![seq_len, hidden_size]);
        let out = RocmStorage::alloc_gpu(&out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let total = seq_len * hidden_size;
        let mut xn_ptr = dev_ptr(xn_s)?;
        let mut mix_ptr = dev_ptr(mix_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut seq_i = seq_len as i32;
        let mut hc_i = hc_count as i32;
        let mut hid_i = hidden_size as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_sigmoid_weighted_stream_reduce_f32",
            grid,
            block,
            &mut [
                arg(&mut xn_ptr),
                arg(&mut mix_ptr),
                arg(&mut out_ptr),
                arg(&mut seq_i),
                arg(&mut hc_i),
                arg(&mut hid_i),
            ],
        )?;
        Ok(out)
    }

    /// Broadcast-multiply `[rows, cols]` by per-row scalars `[rows, 1]` on GPU (zero D2H).
    pub fn mul_row_scalar(
        &self,
        x: &dyn BackendStorage,
        row_scales: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let x_s = as_rocm(x)?;
        let sc_s = as_rocm(row_scales)?;
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let total = rows * cols;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut sc_ptr = dev_ptr(sc_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut rows_i = rows as i32;
        let mut cols_i = cols as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_mul_row_scalar_f32",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut sc_ptr),
                arg(&mut out_ptr),
                arg(&mut rows_i),
                arg(&mut cols_i),
            ],
        )?;
        Ok(out)
    }

    /// Single-launch grouped RMSNorm over `[rows, num_groups * group_size]` with contiguous
    /// weight `[num_groups * group_size]` (replaces 4 narrow + 4 rms_norm + 4 concat launches).
    pub fn grouped_rms_norm(
        &self,
        x: &dyn BackendStorage,
        w: &dyn BackendStorage,
        rows: usize,
        num_groups: usize,
        group_size: usize,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let x_s = as_rocm(x)?;
        let w_s = as_rocm(w)?;
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut w_ptr = dev_ptr(w_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut ng_i = num_groups as i32;
        let mut gs_i = group_size as i32;
        let mut eps_f = eps;
        let grid = crate::HipDim3 {
            x: num_groups as u32,
            y: rows as u32,
            z: 1,
        };
        let block = crate::HipDim3 { x: 256, y: 1, z: 1 };
        self.launch_compute_kernel(
            "grim_grouped_rms_norm_f32",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w_ptr),
                arg(&mut out_ptr),
                arg(&mut ng_i),
                arg(&mut gs_i),
                arg(&mut eps_f),
            ],
        )?;
        Ok(out)
    }

    /// Fused `prev_residual + (2 * sigmoid(inject_proj / hc_count)) * branch` on GPU
    /// (replaces 8 launches in `Qwen38HyperConnection::inject`: mul_scalar, sigmoid,
    /// mul_scalar(2), 4x row_scale/concat, add).
    pub fn hc_inject(
        &self,
        prev_residual: &dyn BackendStorage,
        inject_proj: &dyn BackendStorage,
        branch: &dyn BackendStorage,
        seq_len: usize,
        hc_count: usize,
        hidden_size: usize,
        out_shape: &Shape,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let pr_s = as_rocm(prev_residual)?;
        let ip_s = as_rocm(inject_proj)?;
        let br_s = as_rocm(branch)?;
        let out = RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let total = seq_len * hc_count * hidden_size;
        let mut pr_ptr = dev_ptr(pr_s)?;
        let mut ip_ptr = dev_ptr(ip_s)?;
        let mut br_ptr = dev_ptr(br_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut seq_i = seq_len as i32;
        let mut hc_i = hc_count as i32;
        let mut hid_i = hidden_size as i32;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_hc_inject_f32",
            grid,
            block,
            &mut [
                arg(&mut pr_ptr),
                arg(&mut ip_ptr),
                arg(&mut br_ptr),
                arg(&mut out_ptr),
                arg(&mut seq_i),
                arg(&mut hc_i),
                arg(&mut hid_i),
            ],
        )?;
        Ok(out)
    }

    /// Single-row (decode) PLE gate on GPU: `gated[c*H + i] = sigmoid(sqrt(|dot(k,q)/sqrt(H)|)*sign) * v[i]`.
    pub fn ple_gate_f32(
        &self,
        key: &dyn BackendStorage,
        query: &dyn BackendStorage,
        value: &dyn BackendStorage,
        hc_count: usize,
        hidden_size: usize,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let k_s = as_rocm(key)?;
        let q_s = as_rocm(query)?;
        let v_s = as_rocm(value)?;
        let out_shape = Shape::new(vec![1, hc_count * hidden_size]);
        let out = self.alloc_f32_uninit(&out_shape)?;
        let mut k_ptr = dev_ptr(k_s)?;
        let mut q_ptr = dev_ptr(q_s)?;
        let mut v_ptr = dev_ptr(v_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut hc_i = hc_count as i32;
        let mut hid_i = hidden_size as i32;
        let grid = crate::HipDim3::new(hc_count as u32, 1, 1);
        let block = crate::HipDim3::new(256, 1, 1);
        self.launch_compute_kernel(
            "grim_ple_gate_f32",
            grid,
            block,
            &mut [
                arg(&mut k_ptr),
                arg(&mut q_ptr),
                arg(&mut v_ptr),
                arg(&mut out_ptr),
                arg(&mut hc_i),
                arg(&mut hid_i),
            ],
        )?;
        Ok(out)
    }

    /// Single-row (decode) PLE dilated conv + residual add on GPU, updating `state` in place.
    pub fn ple_dilated_conv_step_f32(
        &self,
        gated: &dyn BackendStorage,
        conv_in: &dyn BackendStorage,
        state: &dyn BackendStorage,
        conv_w: &dyn BackendStorage,
        hc_dim: usize,
        conv_kernel: usize,
        conv_dilation: usize,
    ) -> Result<RocmStorage> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let g_s = as_rocm(gated)?;
        let ci_s = as_rocm(conv_in)?;
        let st_s = as_rocm(state)?;
        let cw_s = as_rocm(conv_w)?;
        let out_shape = Shape::new(vec![1, hc_dim]);
        let out = self.alloc_f32_uninit(&out_shape)?;
        let mut g_ptr = dev_ptr(g_s)?;
        let mut ci_ptr = dev_ptr(ci_s)?;
        let mut st_ptr = dev_ptr(st_s)?;
        let mut cw_ptr = dev_ptr(cw_s)?;
        let mut out_ptr = dev_ptr(&out)?;
        let mut hd_i = hc_dim as i32;
        let mut ck_i = conv_kernel as i32;
        let mut cd_i = conv_dilation as i32;
        let (grid, block) = linear_launch(hc_dim);
        self.launch_compute_kernel(
            "grim_ple_dilated_conv_step_f32",
            grid,
            block,
            &mut [
                arg(&mut g_ptr),
                arg(&mut ci_ptr),
                arg(&mut st_ptr),
                arg(&mut cw_ptr),
                arg(&mut out_ptr),
                arg(&mut hd_i),
                arg(&mut ck_i),
                arg(&mut cd_i),
            ],
        )?;
        Ok(out)
    }

    /// Fused `silu(gate) * up -> q8_1` quantization directly into `dst_q81` (`rows * (cols/32) * 36` B).
    pub fn launch_silu_mul_quantize_q8_1(
        &self,
        gate: &RocmStorage,
        up: &RocmStorage,
        dst_q81: &RocmStorage,
        rows: usize,
        cols: usize,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let mut g_ptr = dev_ptr(gate)?;
        let mut u_ptr = dev_ptr(up)?;
        let mut d_ptr = dev_ptr(dst_q81)?;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let n_blocks = rows * (cols / 32);
        let grid = crate::HipDim3::new(n_blocks as u32, 1, 1);
        let block = crate::HipDim3::new(32, 1, 1);
        self.launch_compute_kernel(
            "grim_silu_mul_quantize_q8_1_f32",
            grid,
            block,
            &mut [
                arg(&mut g_ptr),
                arg(&mut u_ptr),
                arg(&mut d_ptr),
                arg(&mut r_i),
                arg(&mut c_i),
            ],
        )
    }

    /// Quantize & append `n_rows` FP32 K/V rows (`[n_rows, kv_dim]`) into an E2M1 FP4
    /// KV arena (`dst_packed`: `[max_seq, kv_dim / 2]` u8, `dst_scales`: `[max_seq, kv_dim / 16]` f32).
    pub fn kv_append_fp4(
        &self,
        src: &dyn BackendStorage,
        dst_packed: &dyn BackendStorage,
        dst_scales: &dyn BackendStorage,
        n_rows: usize,
        kv_dim: usize,
        start_row: usize,
    ) -> Result<()> {
        if n_rows == 0 || kv_dim == 0 {
            return Ok(());
        }
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let src_s = as_rocm(src)?;
        let pk_s = as_rocm(dst_packed)?;
        let sc_s = as_rocm(dst_scales)?;
        let mut src_ptr = dev_ptr(src_s)?;
        let mut pk_ptr = dev_ptr(pk_s)?;
        let mut sc_ptr = dev_ptr(sc_s)?;
        let mut nr_i = n_rows as i32;
        let mut kvd_i = kv_dim as i32;
        let mut sr_i = start_row as i32;
        let total_groups = n_rows * (kv_dim / 16);
        let (grid, block) = linear_launch(total_groups);
        self.launch_compute_kernel(
            "grim_kv_append_fp4_e2m1",
            grid,
            block,
            &mut [
                arg(&mut src_ptr),
                arg(&mut pk_ptr),
                arg(&mut sc_ptr),
                arg(&mut nr_i),
                arg(&mut kvd_i),
                arg(&mut sr_i),
            ],
        )?;
        Ok(())
    }

    /// Fused GQA single-query decode attention over an E2M1 FP4 KV arena.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_attend_fp4(
        &self,
        q: &dyn BackendStorage,
        k_packed: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_packed: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        out: &dyn BackendStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
    ) -> Result<()> {
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let q_s = as_rocm(q)?;
        let kp_s = as_rocm(k_packed)?;
        let ks_s = as_rocm(k_scales)?;
        let vp_s = as_rocm(v_packed)?;
        let vs_s = as_rocm(v_scales)?;
        let o_s = as_rocm(out)?;
        let mut q_ptr = dev_ptr(q_s)?;
        let mut kp_ptr = dev_ptr(kp_s)?;
        let mut ks_ptr = dev_ptr(ks_s)?;
        let mut vp_ptr = dev_ptr(vp_s)?;
        let mut vs_ptr = dev_ptr(vs_s)?;
        let mut o_ptr = dev_ptr(o_s)?;
        let mut nh_i = num_heads as i32;
        let mut nkv_i = num_kv_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut seq_i = seq_len as i32;
        let mut inv_sqrt_d = (head_dim as f32).sqrt().recip();
        self.launch_compute_kernel(
            "grim_kv_attend_fp4_e2m1",
            crate::HipDim3::new(num_heads as u32, 1, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut q_ptr),
                arg(&mut kp_ptr),
                arg(&mut ks_ptr),
                arg(&mut vp_ptr),
                arg(&mut vs_ptr),
                arg(&mut o_ptr),
                arg(&mut nh_i),
                arg(&mut nkv_i),
                arg(&mut hd_i),
                arg(&mut seq_i),
                arg(&mut inv_sqrt_d),
            ],
        )?;
        Ok(())
    }

    /// Pack `(exp_ids[k], weights[k] * scale)` into a single contiguous `[2 * k]` u32
    /// buffer so host readback is 1 D2H copy instead of 2.
    pub fn pack_router_topk_into(
        &self,
        exp_ids: &dyn BackendStorage,
        weights: &dyn BackendStorage,
        packed_out: &dyn BackendStorage,
        k: usize,
        scale: f32,
    ) -> Result<()> {
        if k == 0 {
            return Ok(());
        }
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let e_s = as_rocm(exp_ids)?;
        let w_s = as_rocm(weights)?;
        let p_s = as_rocm(packed_out)?;
        let mut e_ptr = dev_ptr(e_s)?;
        let mut w_ptr = dev_ptr(w_s)?;
        let mut p_ptr = dev_ptr(p_s)?;
        let mut k_i = k as i32;
        let mut scale_f = scale;
        let (grid, block) = linear_launch(k);
        self.launch_compute_kernel(
            "grim_pack_router_u32_f32",
            grid,
            block,
            &mut [
                arg(&mut e_ptr),
                arg(&mut w_ptr),
                arg(&mut p_ptr),
                arg(&mut k_i),
                arg(&mut scale_f),
            ],
        )?;
        Ok(())
    }

    /// Commit `n_accept` accepted speculative tokens into `ssm_state` (`[num_v, 128, 128]`)
    /// in 1 GPU launch (zero D2H/H2D).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_commit_ssm_n(
        &self,
        ssm_state: &dyn BackendStorage,
        nk_win: &dyn BackendStorage,
        v_win: &dyn BackendStorage,
        decay_win: &dyn BackendStorage,
        beta_win: &dyn BackendStorage,
        num_v: usize,
        num_k: usize,
        n_accept: usize,
    ) -> Result<()> {
        if n_accept == 0 || num_v == 0 || num_k == 0 {
            return Ok(());
        }
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let s_s = as_rocm(ssm_state)?;
        let nk_s = as_rocm(nk_win)?;
        let v_s = as_rocm(v_win)?;
        let dec_s = as_rocm(decay_win)?;
        let b_s = as_rocm(beta_win)?;
        let mut s_ptr = dev_ptr(s_s)?;
        let mut nk_ptr = dev_ptr(nk_s)?;
        let mut v_ptr = dev_ptr(v_s)?;
        let mut dec_ptr = dev_ptr(dec_s)?;
        let mut b_ptr = dev_ptr(b_s)?;
        let mut nv_i = num_v as i32;
        let mut nk_i = num_k as i32;
        let mut n_i = n_accept as i32;
        self.launch_compute_kernel(
            "grim_gdn_commit_ssm_n",
            crate::HipDim3::new(num_v as u32, 1, 1),
            crate::HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut s_ptr),
                arg(&mut nk_ptr),
                arg(&mut v_ptr),
                arg(&mut dec_ptr),
                arg(&mut b_ptr),
                arg(&mut nv_i),
                arg(&mut nk_i),
                arg(&mut n_i),
            ],
        )?;
        Ok(())
    }

    /// Commit `n_accept` accepted speculative tokens from `qkv_window` (`[n_accept, channels]`)
    /// into `conv_state` (`[channels, k_minus_1]`) in 1 GPU launch (zero D2H/H2D).
    pub fn gdn_commit_conv_n(
        &self,
        conv_state: &dyn BackendStorage,
        qkv_window: &dyn BackendStorage,
        channels: usize,
        k_minus_1: usize,
        n_accept: usize,
    ) -> Result<()> {
        if n_accept == 0 || k_minus_1 == 0 || channels == 0 {
            return Ok(());
        }
        let _dev_guard = crate::DeviceGuard::set(self.ordinal as i32);
        let st_s = as_rocm(conv_state)?;
        let qkv_s = as_rocm(qkv_window)?;
        let mut st_ptr = dev_ptr(st_s)?;
        let mut qkv_ptr = dev_ptr(qkv_s)?;
        let mut ch_i = channels as i32;
        let mut km1_i = k_minus_1 as i32;
        let mut n_i = n_accept as i32;
        let (grid, block) = linear_launch(channels);
        self.launch_compute_kernel(
            "grim_gdn_commit_conv_n",
            grid,
            block,
            &mut [
                arg(&mut st_ptr),
                arg(&mut qkv_ptr),
                arg(&mut ch_i),
                arg(&mut km1_i),
                arg(&mut n_i),
            ],
        )?;
        Ok(())
    }
}
