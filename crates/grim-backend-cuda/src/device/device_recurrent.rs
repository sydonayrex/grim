//! Recurrent (SSM / RWKV / Conv1D / KDA) operations for `CudaDevice`.

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::DType;
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, RecurrentOps, Shape};

use crate::device::cuda_device::CudaDevice;
use crate::kernels::registry::KernelId;
use crate::memory::storage::CudaStorage;

/// Downcasts to CUDA storage and rejects non-F32 inputs: every kernel in this
/// module reads `float*`.
fn cuda_f32<'a>(name: &str, s: &'a dyn BackendStorage) -> Result<&'a CudaStorage> {
    let st = s
        .as_any()
        .downcast_ref::<CudaStorage>()
        .ok_or_else(|| Error::Backend(format!("{name} is not CudaStorage")))?;
    CudaDevice::ensure_f32_input(name, st)?;
    Ok(st)
}

/// A 256-thread linear launch over `n` elements.
fn linear_256(n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    (((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1))
}

impl RecurrentOps for CudaDevice {
    /// Single-step Mamba selective scan over `batch * dim_dinner` rows.
    /// `d` is both the dt bias and the D bypass (the ROCm launcher passes one
    /// pointer for both), and `a` is used as given: the caller has already
    /// applied `A = exp(a_log + 1)`.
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
        _seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = cuda_f32("selective_scan x", x)?;
        let a_s = cuda_f32("selective_scan a", a)?;
        let b_s = cuda_f32("selective_scan b", b)?;
        let c_s = cuda_f32("selective_scan c", c)?;
        let d_s = cuda_f32("selective_scan d", d)?;
        let st_s = cuda_f32("selective_scan state", state)?;

        let n_elems = batch
            .checked_mul(dim_dinner)
            .ok_or_else(|| Error::Shape("selective_scan: batch*dim_dinner overflow".into()))?;
        if x_s.bytes / 4 < n_elems {
            return Err(Error::Shape(format!(
                "selective_scan: x holds {} floats, need {n_elems}",
                x_s.bytes / 4
            )));
        }
        if a_s.bytes / 4 < dim_dinner * dim_dstate || b_s.bytes / 4 < dim_dinner * dim_dstate {
            return Err(Error::Shape(format!(
                "selective_scan: a/b hold {} / {} floats, need {}",
                a_s.bytes / 4,
                b_s.bytes / 4,
                dim_dinner * dim_dstate
            )));
        }
        if c_s.bytes / 4 < dim_dinner || d_s.bytes / 4 < dim_dinner {
            return Err(Error::Shape(format!(
                "selective_scan: c/d hold {} / {} floats, need {dim_dinner}",
                c_s.bytes / 4,
                d_s.bytes / 4
            )));
        }
        let state_elems = n_elems
            .checked_mul(dim_dstate)
            .ok_or_else(|| Error::Shape("selective_scan: state size overflow".into()))?;
        if st_s.bytes / 4 < state_elems {
            return Err(Error::Shape(format!(
                "selective_scan: state holds {} floats, need {state_elems}",
                st_s.bytes / 4
            )));
        }
        if out_shape.elem_count() < n_elems {
            return Err(Error::Shape(format!(
                "selective_scan: out_shape holds {} elements, need {n_elems}",
                out_shape.elem_count()
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        if out_shape.elem_count() > n_elems {
            // The scan is a single decode step: positions past batch*d_inner
            // are not written by the kernel, so zero them rather than hand
            // back uninitialised VRAM.
            out.fill_zeroes()?;
        }

        let mut a_ptr = Self::dev_ptr_or_err("selective_scan a", a_s)?;
        let mut b_ptr = Self::dev_ptr_or_err("selective_scan b", b_s)?;
        let mut c_ptr = Self::dev_ptr_or_err("selective_scan c", c_s)?;
        let mut d_ptr = Self::dev_ptr_or_err("selective_scan d", d_s)?;
        let mut dt_ptr = d_ptr;
        let mut st_ptr = Self::dev_ptr_or_err("selective_scan state", st_s)?;
        let mut x_ptr = Self::dev_ptr_or_err("selective_scan x", x_s)?;
        let mut y_ptr = Self::dev_ptr_or_err("selective_scan out", &out)?;
        let mut batch_i = batch as i32;
        let mut dinner_i = dim_dinner as i32;
        let mut dstate_i = dim_dstate as i32;

        let (grid, block) = linear_256(n_elems);
        // One thread-private state row per thread: d_state floats each.
        let shared_bytes = dim_dstate * block.0 as usize * std::mem::size_of::<f32>();
        let handle = self.launch_kernel_config(
            KernelId::SELECTIVE_SCAN,
            grid,
            block,
            shared_bytes,
            &mut [
                &mut a_ptr as *mut *mut c_void as *mut c_void,
                &mut b_ptr as *mut *mut c_void as *mut c_void,
                &mut c_ptr as *mut *mut c_void as *mut c_void,
                &mut d_ptr as *mut *mut c_void as *mut c_void,
                &mut dt_ptr as *mut *mut c_void as *mut c_void,
                &mut st_ptr as *mut *mut c_void as *mut c_void,
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut y_ptr as *mut *mut c_void as *mut c_void,
                &mut batch_i as *mut i32 as *mut c_void,
                &mut dinner_i as *mut i32 as *mut c_void,
                &mut dstate_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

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
        let x_s = cuda_f32("selective_scan_headed x", x)?;
        let dt_s = cuda_f32("selective_scan_headed dt", dt)?;
        let a_s = cuda_f32("selective_scan_headed a", a)?;
        let b_s = cuda_f32("selective_scan_headed b", b)?;
        let c_s = cuda_f32("selective_scan_headed c", c)?;
        let d_s = cuda_f32("selective_scan_headed d", d)?;
        let st_s = cuda_f32("selective_scan_headed state", state)?;

        let d_inner = n_heads
            .checked_mul(head_dim_ssm)
            .ok_or_else(|| Error::Shape("selective_scan_headed: n_heads*head_dim overflow".into()))?;
        let state_elems = d_inner
            .checked_mul(d_state)
            .ok_or_else(|| Error::Shape("selective_scan_headed: state size overflow".into()))?;
        if x_s.bytes / 4 < d_inner {
            return Err(Error::Shape(format!(
                "selective_scan_headed: x holds {} floats, need {d_inner}",
                x_s.bytes / 4
            )));
        }
        if dt_s.bytes / 4 < n_heads || a_s.bytes / 4 < n_heads || d_s.bytes / 4 < n_heads {
            return Err(Error::Shape(format!(
                "selective_scan_headed: dt/a/d hold {} / {} / {} floats, need {n_heads}",
                dt_s.bytes / 4,
                a_s.bytes / 4,
                d_s.bytes / 4
            )));
        }
        if b_s.bytes / 4 < d_state || c_s.bytes / 4 < d_state {
            return Err(Error::Shape(format!(
                "selective_scan_headed: b/c hold {} / {} floats, need {d_state}",
                b_s.bytes / 4,
                c_s.bytes / 4
            )));
        }
        if st_s.bytes / 4 < state_elems {
            return Err(Error::Shape(format!(
                "selective_scan_headed: state holds {} floats, need {state_elems}",
                st_s.bytes / 4
            )));
        }
        if out_shape.elem_count() < d_inner {
            return Err(Error::Shape(format!(
                "selective_scan_headed: out_shape holds {} elements, need {d_inner}",
                out_shape.elem_count()
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        if out_shape.elem_count() > d_inner {
            out.fill_zeroes()?;
        }

        let mut x_ptr = Self::dev_ptr_or_err("selective_scan_headed x", x_s)?;
        let mut dt_ptr = Self::dev_ptr_or_err("selective_scan_headed dt", dt_s)?;
        let mut a_ptr = Self::dev_ptr_or_err("selective_scan_headed a", a_s)?;
        let mut b_ptr = Self::dev_ptr_or_err("selective_scan_headed b", b_s)?;
        let mut c_ptr = Self::dev_ptr_or_err("selective_scan_headed c", c_s)?;
        let mut d_ptr = Self::dev_ptr_or_err("selective_scan_headed d", d_s)?;
        let mut st_ptr = Self::dev_ptr_or_err("selective_scan_headed state", st_s)?;
        let mut y_ptr = Self::dev_ptr_or_err("selective_scan_headed out", &out)?;
        let mut nh_i = n_heads as i32;
        let mut ds_i = d_state as i32;
        let mut hds_i = head_dim_ssm as i32;

        let (grid, block) = linear_256(d_inner);
        let shared_bytes = d_state * block.0 as usize * std::mem::size_of::<f32>();
        let handle = self.launch_kernel_config(
            KernelId::SELECTIVE_SCAN_HEADED,
            grid,
            block,
            shared_bytes,
            &mut [
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut dt_ptr as *mut *mut c_void as *mut c_void,
                &mut a_ptr as *mut *mut c_void as *mut c_void,
                &mut b_ptr as *mut *mut c_void as *mut c_void,
                &mut c_ptr as *mut *mut c_void as *mut c_void,
                &mut d_ptr as *mut *mut c_void as *mut c_void,
                &mut st_ptr as *mut *mut c_void as *mut c_void,
                &mut y_ptr as *mut *mut c_void as *mut c_void,
                &mut nh_i as *mut i32 as *mut c_void,
                &mut ds_i as *mut i32 as *mut c_void,
                &mut hds_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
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
        let a_s = cuda_f32("selective_scan_backward a_log", a_log)?;
        let b_s = cuda_f32("selective_scan_backward b", b)?;
        let d_s = cuda_f32("selective_scan_backward d", d)?;
        let dy_s = cuda_f32("selective_scan_backward d_y", d_y)?;
        let x_s = cuda_f32("selective_scan_backward x", x)?;

        if d_inner < 0 || d_state < 0 || batch_index < 0 {
            return Err(Error::Shape(format!(
                "selective_scan_backward: negative geometry batch={batch_index} d_inner={d_inner} d_state={d_state}"
            )));
        }
        let (d_in, d_st, b_idx) = (d_inner as usize, d_state as usize, batch_index as usize);
        let rows = (b_idx + 1) * d_in;
        if a_s.bytes / 4 < d_in * d_st || b_s.bytes / 4 < d_in * d_st {
            return Err(Error::Shape(format!(
                "selective_scan_backward: a/b hold {} / {} floats, need {}",
                a_s.bytes / 4,
                b_s.bytes / 4,
                d_in * d_st
            )));
        }
        if d_s.bytes / 4 < d_in || dy_s.bytes / 4 < rows || x_s.bytes / 4 < rows {
            return Err(Error::Shape(format!(
                "selective_scan_backward: d/d_y/x hold {} / {} / {} floats, need {d_in} / {rows} / {rows}",
                d_s.bytes / 4,
                dy_s.bytes / 4,
                x_s.bytes / 4
            )));
        }
        if d_x_shape.elem_count() < rows || d_h_prev_shape.elem_count() < rows * d_st {
            return Err(Error::Shape(format!(
                "selective_scan_backward: d_x_shape {} and d_h_prev_shape {} elements, need {rows} and {}",
                d_x_shape.elem_count(),
                d_h_prev_shape.elem_count(),
                rows * d_st
            )));
        }

        let d_x = CudaStorage::alloc_gpu(d_x_shape, DType::F32, self.ordinal)?;
        let d_h_prev = CudaStorage::alloc_gpu(d_h_prev_shape, DType::F32, self.ordinal)?;

        let mut a_ptr = Self::dev_ptr_or_err("selective_scan_backward a", a_s)?;
        let mut b_ptr = Self::dev_ptr_or_err("selective_scan_backward b", b_s)?;
        let mut d_ptr = Self::dev_ptr_or_err("selective_scan_backward d", d_s)?;
        let mut dy_ptr = Self::dev_ptr_or_err("selective_scan_backward d_y", dy_s)?;
        let mut x_ptr = Self::dev_ptr_or_err("selective_scan_backward x", x_s)?;
        let mut dx_ptr = Self::dev_ptr_or_err("selective_scan_backward d_x", &d_x)?;
        let mut dh_ptr = Self::dev_ptr_or_err("selective_scan_backward d_h_prev", &d_h_prev)?;
        let mut b_idx_i = batch_index;
        let mut din_i = d_inner;
        let mut dst_i = d_state;

        let (grid, block) = linear_256(d_in);
        let handle = self.launch_kernel_config(
            KernelId::SELECTIVE_SCAN_BACKWARD,
            grid,
            block,
            0,
            &mut [
                &mut a_ptr as *mut *mut c_void as *mut c_void,
                &mut b_ptr as *mut *mut c_void as *mut c_void,
                &mut d_ptr as *mut *mut c_void as *mut c_void,
                &mut dy_ptr as *mut *mut c_void as *mut c_void,
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut dx_ptr as *mut *mut c_void as *mut c_void,
                &mut dh_ptr as *mut *mut c_void as *mut c_void,
                &mut b_idx_i as *mut i32 as *mut c_void,
                &mut din_i as *mut i32 as *mut c_void,
                &mut dst_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(d_x), Box::new(d_h_prev), handle))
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
        let x_s = cuda_f32("rwkv_time_mix x", x)?;
        let w_s = cuda_f32("rwkv_time_mix w", w)?;
        let k_s = cuda_f32("rwkv_time_mix k", k)?;
        let v_s = cuda_f32("rwkv_time_mix v", v)?;
        let g_s = cuda_f32("rwkv_time_mix g", g)?;

        let total = batch
            .checked_mul(dim)
            .ok_or_else(|| Error::Shape("rwkv_time_mix: batch*dim overflow".into()))?;
        if x_s.bytes / 4 < total * seq_len {
            return Err(Error::Shape(format!(
                "rwkv_time_mix: x holds {} floats, need {}",
                x_s.bytes / 4,
                total * seq_len
            )));
        }
        if out_shape.elem_count() < total * seq_len {
            return Err(Error::Shape(format!(
                "rwkv_time_mix: out_shape holds {} elements, need {}",
                out_shape.elem_count(),
                total * seq_len
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut x_ptr = Self::dev_ptr_or_err("rwkv_time_mix x", x_s)?;
        let mut w_ptr = Self::dev_ptr_or_err("rwkv_time_mix w", w_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("rwkv_time_mix k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("rwkv_time_mix v", v_s)?;
        let mut g_ptr = Self::dev_ptr_or_err("rwkv_time_mix g", g_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("rwkv_time_mix out", &out)?;
        let mut batch_i = batch as i32;
        let mut dim_i = dim as i32;
        let mut seq_i = seq_len as i32;
        let mut w_len = (w_s.bytes / 4) as i32;
        let mut k_len = (k_s.bytes / 4) as i32;
        let mut v_len = (v_s.bytes / 4) as i32;
        let mut g_len = (g_s.bytes / 4) as i32;

        let (grid, block) = linear_256(total);
        let handle = self.launch_kernel_config(
            KernelId::RWKV_TIME_MIX,
            grid,
            block,
            0,
            &mut [
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut w_ptr as *mut *mut c_void as *mut c_void,
                &mut k_ptr as *mut *mut c_void as *mut c_void,
                &mut v_ptr as *mut *mut c_void as *mut c_void,
                &mut g_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut batch_i as *mut i32 as *mut c_void,
                &mut dim_i as *mut i32 as *mut c_void,
                &mut seq_i as *mut i32 as *mut c_void,
                &mut w_len as *mut i32 as *mut c_void,
                &mut k_len as *mut i32 as *mut c_void,
                &mut v_len as *mut i32 as *mut c_void,
                &mut g_len as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

    fn rwkv_channel_mix(
        &self,
        x: &dyn BackendStorage,
        k: &dyn BackendStorage,
        r: &dyn BackendStorage,
        v: &dyn BackendStorage,
        _batch: usize,
        _dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = cuda_f32("rwkv_channel_mix x", x)?;
        let k_s = cuda_f32("rwkv_channel_mix k", k)?;
        let r_s = cuda_f32("rwkv_channel_mix r", r)?;
        let v_s = cuda_f32("rwkv_channel_mix v", v)?;

        let n = out_shape.elem_count();
        if x_s.bytes / 4 < n {
            return Err(Error::Shape(format!(
                "rwkv_channel_mix: x holds {} floats, need {n}",
                x_s.bytes / 4
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut x_ptr = Self::dev_ptr_or_err("rwkv_channel_mix x", x_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("rwkv_channel_mix k", k_s)?;
        let mut r_ptr = Self::dev_ptr_or_err("rwkv_channel_mix r", r_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("rwkv_channel_mix v", v_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("rwkv_channel_mix out", &out)?;
        let mut n_i = n as i32;
        let mut k_len = (k_s.bytes / 4) as i32;
        let mut r_len = (r_s.bytes / 4) as i32;
        let mut v_len = (v_s.bytes / 4) as i32;

        let (grid, block) = linear_256(n);
        let handle = self.launch_kernel_config(
            KernelId::RWKV_CHANNEL_MIX,
            grid,
            block,
            0,
            &mut [
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut k_ptr as *mut *mut c_void as *mut c_void,
                &mut r_ptr as *mut *mut c_void as *mut c_void,
                &mut v_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut n_i as *mut i32 as *mut c_void,
                &mut k_len as *mut i32 as *mut c_void,
                &mut r_len as *mut i32 as *mut c_void,
                &mut v_len as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

    /// Standard delta rule decode (DeltaNet / SolarOpen2): `S`
    /// `[num_heads, d_v, d_k]` is updated in place, `out` is `[num_heads, d_v]`.
    fn delta_rule_decode(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        beta: f32,
        state: &dyn BackendStorage,
        d_k: usize,
        d_v: usize,
        num_heads: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = cuda_f32("delta_rule_decode q", q)?;
        let k_s = cuda_f32("delta_rule_decode k", k)?;
        let v_s = cuda_f32("delta_rule_decode v", v)?;
        let st_s = cuda_f32("delta_rule_decode state", state)?;

        let state_elems = num_heads
            .checked_mul(d_k)
            .and_then(|x| x.checked_mul(d_v))
            .ok_or_else(|| Error::Shape("delta_rule_decode: state size overflow".into()))?;
        if st_s.bytes / 4 < state_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: state holds {} floats, need {state_elems}",
                st_s.bytes / 4
            )));
        }
        let qk_elems = num_heads * d_k;
        let v_elems = num_heads * d_v;
        if q_s.bytes / 4 < qk_elems || k_s.bytes / 4 < qk_elems || v_s.bytes / 4 < v_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: q/k hold {} / {}, v holds {}; need {qk_elems} / {v_elems}",
                q_s.bytes / 4,
                k_s.bytes / 4,
                v_s.bytes / 4
            )));
        }
        if out_shape.elem_count() < v_elems {
            return Err(Error::Shape(format!(
                "delta_rule_decode: out_shape holds {} elements, need {v_elems}",
                out_shape.elem_count()
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut q_ptr = Self::dev_ptr_or_err("delta_rule_decode q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("delta_rule_decode k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("delta_rule_decode v", v_s)?;
        let mut s_ptr = Self::dev_ptr_or_err("delta_rule_decode state", st_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("delta_rule_decode out", &out)?;
        let mut dk_i = d_k as i32;
        let mut dv_i = d_v as i32;
        let mut nh_i = num_heads as i32;
        let mut beta_f = beta;

        let (grid, block) = linear_256(num_heads * d_v);
        let handle = self.launch_kernel_config(
            KernelId::DELTA_RULE_DECODE,
            grid,
            block,
            0,
            &mut [
                &mut q_ptr as *mut *mut c_void as *mut c_void,
                &mut k_ptr as *mut *mut c_void as *mut c_void,
                &mut v_ptr as *mut *mut c_void as *mut c_void,
                &mut s_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut dk_i as *mut i32 as *mut c_void,
                &mut dv_i as *mut i32 as *mut c_void,
                &mut nh_i as *mut i32 as *mut c_void,
                &mut beta_f as *mut f32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

    /// RWKV-4 WKV recurrence, one token step. `(aa, bb, pp)` are updated in
    /// place; `out` carries the gated WKV output.
    fn rwkv_wkv_recurrence(
        &self,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        r: &dyn BackendStorage,
        time_first: &dyn BackendStorage,
        time_decay: &dyn BackendStorage,
        state_aa: &dyn BackendStorage,
        state_bb: &dyn BackendStorage,
        state_pp: &dyn BackendStorage,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let k_s = cuda_f32("rwkv_wkv k", k)?;
        let v_s = cuda_f32("rwkv_wkv v", v)?;
        let r_s = cuda_f32("rwkv_wkv r", r)?;
        let tf_s = cuda_f32("rwkv_wkv time_first", time_first)?;
        let td_s = cuda_f32("rwkv_wkv time_decay", time_decay)?;
        let aa_s = cuda_f32("rwkv_wkv state_aa", state_aa)?;
        let bb_s = cuda_f32("rwkv_wkv state_bb", state_bb)?;
        let pp_s = cuda_f32("rwkv_wkv state_pp", state_pp)?;

        for (name, s) in [
            ("k", k_s),
            ("v", v_s),
            ("r", r_s),
            ("time_first", tf_s),
            ("time_decay", td_s),
            ("state_aa", aa_s),
            ("state_bb", bb_s),
            ("state_pp", pp_s),
        ] {
            if s.bytes / 4 < dim {
                return Err(Error::Shape(format!(
                    "rwkv_wkv_recurrence: {name} holds {} floats, need {dim}",
                    s.bytes / 4
                )));
            }
        }
        if out_shape.elem_count() < dim {
            return Err(Error::Shape(format!(
                "rwkv_wkv_recurrence: out_shape holds {} elements, need {dim}",
                out_shape.elem_count()
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut k_ptr = Self::dev_ptr_or_err("rwkv_wkv k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("rwkv_wkv v", v_s)?;
        let mut r_ptr = Self::dev_ptr_or_err("rwkv_wkv r", r_s)?;
        let mut tf_ptr = Self::dev_ptr_or_err("rwkv_wkv time_first", tf_s)?;
        let mut td_ptr = Self::dev_ptr_or_err("rwkv_wkv time_decay", td_s)?;
        let mut aa_ptr = Self::dev_ptr_or_err("rwkv_wkv state_aa", aa_s)?;
        let mut bb_ptr = Self::dev_ptr_or_err("rwkv_wkv state_bb", bb_s)?;
        let mut pp_ptr = Self::dev_ptr_or_err("rwkv_wkv state_pp", pp_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("rwkv_wkv out", &out)?;
        let mut dim_i = dim as i32;

        let (grid, block) = linear_256(dim);
        let handle = self.launch_kernel_config(
            KernelId::RWKV_WKV_RECURRENCE,
            grid,
            block,
            0,
            &mut [
                &mut k_ptr as *mut *mut c_void as *mut c_void,
                &mut v_ptr as *mut *mut c_void as *mut c_void,
                &mut r_ptr as *mut *mut c_void as *mut c_void,
                &mut tf_ptr as *mut *mut c_void as *mut c_void,
                &mut td_ptr as *mut *mut c_void as *mut c_void,
                &mut aa_ptr as *mut *mut c_void as *mut c_void,
                &mut bb_ptr as *mut *mut c_void as *mut c_void,
                &mut pp_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut dim_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

    /// RWKV-4 channel-mix with token shift. `ffn_xx` is the previous token's
    /// hidden and is updated in place.
    fn rwkv_channel_mix_full(
        &self,
        x: &dyn BackendStorage,
        mix_k: &dyn BackendStorage,
        mix_r: &dyn BackendStorage,
        ffn_xx: &dyn BackendStorage,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = cuda_f32("rwkv_channel_mix_full x", x)?;
        let mk_s = cuda_f32("rwkv_channel_mix_full mix_k", mix_k)?;
        let mr_s = cuda_f32("rwkv_channel_mix_full mix_r", mix_r)?;
        let xx_s = cuda_f32("rwkv_channel_mix_full ffn_xx", ffn_xx)?;

        for (name, s) in [("x", x_s), ("mix_k", mk_s), ("mix_r", mr_s), ("ffn_xx", xx_s)] {
            if s.bytes / 4 < dim {
                return Err(Error::Shape(format!(
                    "rwkv_channel_mix_full: {name} holds {} floats, need {dim}",
                    s.bytes / 4
                )));
            }
        }
        if out_shape.elem_count() < dim {
            return Err(Error::Shape(format!(
                "rwkv_channel_mix_full: out_shape holds {} elements, need {dim}",
                out_shape.elem_count()
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut x_ptr = Self::dev_ptr_or_err("rwkv_cm_full x", x_s)?;
        let mut mk_ptr = Self::dev_ptr_or_err("rwkv_cm_full mix_k", mk_s)?;
        let mut mr_ptr = Self::dev_ptr_or_err("rwkv_cm_full mix_r", mr_s)?;
        let mut xx_ptr = Self::dev_ptr_or_err("rwkv_cm_full ffn_xx", xx_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("rwkv_cm_full out", &out)?;
        let mut dim_i = dim as i32;

        let (grid, block) = linear_256(dim);
        let handle = self.launch_kernel_config(
            KernelId::RWKV_CHANNEL_MIX_FULL,
            grid,
            block,
            0,
            &mut [
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut mk_ptr as *mut *mut c_void as *mut c_void,
                &mut mr_ptr as *mut *mut c_void as *mut c_void,
                &mut xx_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut dim_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

    /// Depthwise 1D causal convolution step on CUDA GPU.
    /// Executes the causal convolution step kernel against resident GPU state buffers.
    fn short_conv1d_causal_step(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        conv_state: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("short_conv1d: x is not CudaStorage".into()))?;
        let w_s = weight
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("short_conv1d: weight is not CudaStorage".into()))?;
        let st_s = conv_state
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("short_conv1d: conv_state is not CudaStorage".into()))?;

        Self::ensure_f32_input("short_conv1d x", x_s)?;
        Self::ensure_f32_input("short_conv1d weight", w_s)?;
        Self::ensure_f32_input("short_conv1d conv_state", st_s)?;

        let mut x_ptr = Self::dev_ptr_or_err("short_conv1d x", x_s)?;
        let mut w_ptr = Self::dev_ptr_or_err("short_conv1d weight", w_s)?;
        let mut b_ptr = match bias {
            Some(b) => {
                let b_s = b.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
                    Error::Backend("short_conv1d: bias is not CudaStorage".into())
                })?;
                Self::ensure_f32_input("short_conv1d bias", b_s)?;
                Self::dev_ptr_or_err("short_conv1d bias", b_s)?
            }
            None => std::ptr::null_mut(),
        };
        let mut st_ptr = Self::dev_ptr_or_err("short_conv1d conv_state", st_s)?;

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut out_ptr = Self::dev_ptr_or_err("short_conv1d out", &out)?;

        let dims = out_shape.dims();
        let mut channels = *dims.last().unwrap_or(&1) as i32;
        // A 1-D out_shape [channels] means one token row: batch is the product
        // of the leading dims, NOT dims[0] (which is the channel count there).
        // Taking dims[0] as batch launched `channels * channels` threads whose
        // in-place conv_state writes ran far past the state buffer and
        // corrupted neighbouring allocations (the reference CPU impl treats
        // the input as a single row).
        let mut batch = (out_shape.elem_count() / channels.max(1) as usize) as i32;
        let mut k_size = (w_s.bytes() / (channels as usize * 4)) as i32;
        let total = (batch * channels) as usize;
        if x_s.shape.elem_count() < total {
            return Err(Error::Shape(format!(
                "short_conv1d: x holds {} elements, need {total}",
                x_s.shape.elem_count()
            )));
        }
        // The kernel shifts and writes [batch, channels, kernel_size-1] of
        // in-place state; a shorter buffer would be corrupted past its end.
        let state_needed = total
            .checked_mul(k_size.saturating_sub(1) as usize)
            .ok_or_else(|| Error::Shape("short_conv1d: state size overflow".into()))?;
        if st_s.shape.elem_count() < state_needed {
            return Err(Error::Shape(format!(
                "short_conv1d: conv_state holds {} elements, need {state_needed}",
                st_s.shape.elem_count()
            )));
        }

        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut w_ptr as *mut *mut c_void as *mut c_void,
            &mut b_ptr as *mut *mut c_void as *mut c_void,
            &mut st_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut batch as *mut i32 as *mut c_void,
            &mut channels as *mut i32 as *mut c_void,
            &mut k_size as *mut i32 as *mut c_void,
        ];

        let handle =
            self.launch_rank1_kernel(KernelId::SHORT_CONV1D_CAUSAL_STEP, &mut args, total)?;
        Ok((Box::new(out), handle))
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
        let q_s = q.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
            Error::Backend("kda_gated_delta_rule_step: q is not CudaStorage".into())
        })?;
        let k_s = k.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
            Error::Backend("kda_gated_delta_rule_step: k is not CudaStorage".into())
        })?;
        let v_s = v.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
            Error::Backend("kda_gated_delta_rule_step: v is not CudaStorage".into())
        })?;
        let beta_s = beta.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
            Error::Backend("kda_gated_delta_rule_step: beta is not CudaStorage".into())
        })?;
        let a_gate_s = a_gate
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("kda_gated_delta_rule_step: a_gate is not CudaStorage".into())
            })?;
        let state_s = recurrent_state
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend(
                    "kda_gated_delta_rule_step: recurrent_state is not CudaStorage".into(),
                )
            })?;

        Self::ensure_f32_input("kda q", q_s)?;
        Self::ensure_f32_input("kda k", k_s)?;
        Self::ensure_f32_input("kda v", v_s)?;
        Self::ensure_f32_input("kda beta", beta_s)?;
        Self::ensure_f32_input("kda a_gate", a_gate_s)?;
        Self::ensure_f32_input("kda state", state_s)?;

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut q_ptr = Self::dev_ptr_or_err("kda q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("kda k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("kda v", v_s)?;
        let mut beta_ptr = Self::dev_ptr_or_err("kda beta", beta_s)?;
        let mut gate_ptr = Self::dev_ptr_or_err("kda a_gate", a_gate_s)?;
        let mut s_ptr = Self::dev_ptr_or_err("kda state", state_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("kda out", &out)?;
        let mut dk_i = d_k as i32;
        let mut dv_i = d_v as i32;

        let mut args: [*mut c_void; 9] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut beta_ptr as *mut *mut c_void as *mut c_void,
            &mut gate_ptr as *mut *mut c_void as *mut c_void,
            &mut s_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut dk_i as *mut i32 as *mut c_void,
            &mut dv_i as *mut i32 as *mut c_void,
        ];

        let handle =
            self.launch_rank1_kernel(KernelId::KDA_GATED_DELTA_RULE_STEP, &mut args, d_v)?;
        Ok((Box::new(out), handle))
    }

    /// Batched KDA decode step: every value head of one token, state left in
    /// place on the device. Two launches - the delta rule over all heads,
    /// then the per-head RMS norm + `silu(z)` gate.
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
        if head_dim == 0 || num_value_heads == 0 || num_key_heads == 0 {
            return Err(Error::Shape(format!(
                "kda_batched: degenerate geometry v={num_value_heads} k={num_key_heads} d={head_dim}"
            )));
        }
        let cm_s = cuda_f32("kda_batched conv_out", conv_out)?;
        let al_s = cuda_f32("kda_batched alpha", alpha)?;
        let be_s = cuda_f32("kda_batched beta", beta)?;
        let db_s = cuda_f32("kda_batched dt_bias", dt_bias)?;
        let sa_s = cuda_f32("kda_batched ssm_a", ssm_a)?;
        let nw_s = cuda_f32("kda_batched norm_weight", norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(cuda_f32("kda_batched z", zz)?),
            None => None,
        };
        let st_s = cuda_f32("kda_batched state", state)?;

        let key_dim = num_key_heads * head_dim;
        let value_dim = num_value_heads * head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        if cm_s.bytes / 4 < conv_dim {
            return Err(Error::Shape(format!(
                "kda_batched: conv_out holds {} floats, need 2*key_dim+value_dim = {conv_dim}",
                cm_s.bytes / 4
            )));
        }
        if st_s.bytes / 4 < num_value_heads * head_dim * head_dim {
            return Err(Error::Shape(format!(
                "kda_batched: state holds {} floats, need {} heads x {}",
                st_s.bytes / 4,
                num_value_heads,
                head_dim * head_dim
            )));
        }
        for (name, s) in [
            ("alpha", al_s),
            ("beta", be_s),
            ("dt_bias", db_s),
            ("ssm_a", sa_s),
        ] {
            if s.bytes / 4 < num_value_heads {
                return Err(Error::Shape(format!(
                    "kda_batched: {name} holds {} floats, need {num_value_heads}",
                    s.bytes / 4
                )));
            }
        }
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
        if out_shape.elem_count() < value_dim {
            return Err(Error::Shape(format!(
                "kda_batched: out_shape holds {} elements, need {value_dim}",
                out_shape.elem_count()
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let acc = CudaStorage::alloc_gpu(
            &Shape::new(vec![num_value_heads, head_dim]),
            DType::F32,
            self.ordinal,
        )?;

        let mut cm_ptr = Self::dev_ptr_or_err("kda conv_out", cm_s)?;
        let mut al_ptr = Self::dev_ptr_or_err("kda alpha", al_s)?;
        let mut be_ptr = Self::dev_ptr_or_err("kda beta", be_s)?;
        let mut db_ptr = Self::dev_ptr_or_err("kda dt_bias", db_s)?;
        let mut sa_ptr = Self::dev_ptr_or_err("kda ssm_a", sa_s)?;
        let mut s_ptr = Self::dev_ptr_or_err("kda state", st_s)?;
        let mut acc_ptr = Self::dev_ptr_or_err("kda acc", &acc)?;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;

        let total = num_value_heads * head_dim;
        let (grid, block) = linear_256(total);
        let _rule = self.launch_kernel_config(
            KernelId::KDA_GATED_DELTA_RULE_BATCHED,
            grid,
            block,
            0,
            &mut [
                &mut cm_ptr as *mut *mut c_void as *mut c_void,
                &mut al_ptr as *mut *mut c_void as *mut c_void,
                &mut be_ptr as *mut *mut c_void as *mut c_void,
                &mut db_ptr as *mut *mut c_void as *mut c_void,
                &mut sa_ptr as *mut *mut c_void as *mut c_void,
                &mut s_ptr as *mut *mut c_void as *mut c_void,
                &mut acc_ptr as *mut *mut c_void as *mut c_void,
                &mut nv_i as *mut i32 as *mut c_void,
                &mut nk_i as *mut i32 as *mut c_void,
                &mut hd_i as *mut i32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
            ],
        )?;

        let mut acc_ptr2 = Self::dev_ptr_or_err("kda acc", &acc)?;
        let mut nw_ptr = Self::dev_ptr_or_err("kda norm_weight", nw_s)?;
        let mut z_ptr = match z_s {
            Some(zz) => Self::dev_ptr_or_err("kda z", zz)?,
            None => std::ptr::null_mut(),
        };
        let mut out_ptr = Self::dev_ptr_or_err("kda out", &out)?;
        let mut nv2_i = num_value_heads as i32;
        let mut hd2_i = head_dim as i32;
        let mut eps2_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        // Same stream as the first launch, so the head-norm pass reads the
        // delta-rule output without a host sync.
        let (grid2, block2) = linear_256(num_value_heads);
        let handle = self.launch_kernel_config(
            KernelId::KDA_HEAD_NORM_GATE,
            grid2,
            block2,
            0,
            &mut [
                &mut acc_ptr2 as *mut *mut c_void as *mut c_void,
                &mut nw_ptr as *mut *mut c_void as *mut c_void,
                &mut z_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut nv2_i as *mut i32 as *mut c_void,
                &mut hd2_i as *mut i32 as *mut c_void,
                &mut eps2_f as *mut f32 as *mut c_void,
                &mut has_z_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }

    /// KDA prefill scan: one block per value head, token-serial, state left on
    /// the device. `blockDim.x` is `head_dim` rounded up to a multiple of 32
    /// (the block reductions need full warps), so `head_dim <= 1024`.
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
        if head_dim == 0 || num_value_heads == 0 || num_key_heads == 0 {
            return Err(Error::Shape(format!(
                "kda_scan: degenerate geometry v={num_value_heads} k={num_key_heads} d={head_dim}"
            )));
        }
        if head_dim > 1024 {
            return Err(Error::Shape(format!(
                "kda_scan: head_dim {head_dim} exceeds the 1024-thread block limit"
            )));
        }
        let cm_s = cuda_f32("kda_scan conv_out", conv_out)?;
        let al_s = cuda_f32("kda_scan alpha", alpha)?;
        let be_s = cuda_f32("kda_scan beta", beta)?;
        let db_s = cuda_f32("kda_scan dt_bias", dt_bias)?;
        let sa_s = cuda_f32("kda_scan ssm_a", ssm_a)?;
        let nw_s = cuda_f32("kda_scan norm_weight", norm_weight)?;
        let z_s = match z {
            Some(zz) => Some(cuda_f32("kda_scan z", zz)?),
            None => None,
        };
        let st_s = cuda_f32("kda_scan state", state)?;

        let key_dim = num_key_heads * head_dim;
        let value_dim = num_value_heads * head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        if cm_s.bytes / 4 < seq_len * conv_dim {
            return Err(Error::Shape(format!(
                "kda_scan: conv_out holds {} floats, need seq_len*conv_dim = {}",
                cm_s.bytes / 4,
                seq_len * conv_dim
            )));
        }
        if st_s.bytes / 4 < num_value_heads * head_dim * head_dim {
            return Err(Error::Shape(format!(
                "kda_scan: state holds {} floats, need {} heads x {}",
                st_s.bytes / 4,
                num_value_heads,
                head_dim * head_dim
            )));
        }
        for (name, s) in [
            ("alpha", al_s),
            ("beta", be_s),
        ] {
            if s.bytes / 4 < seq_len * num_value_heads {
                return Err(Error::Shape(format!(
                    "kda_scan: {name} holds {} floats, need seq_len*num_value_heads = {}",
                    s.bytes / 4,
                    seq_len * num_value_heads
                )));
            }
        }
        for (name, s) in [
            ("dt_bias", db_s),
            ("ssm_a", sa_s),
        ] {
            if s.bytes / 4 < num_value_heads {
                return Err(Error::Shape(format!(
                    "kda_scan: {name} holds {} floats, need {num_value_heads}",
                    s.bytes / 4
                )));
            }
        }
        if nw_s.bytes / 4 < head_dim {
            return Err(Error::Shape(format!(
                "kda_scan: norm_weight holds {} floats, need head_dim {head_dim}",
                nw_s.bytes / 4
            )));
        }
        if let Some(zz) = z_s {
            if zz.bytes / 4 < seq_len * value_dim {
                return Err(Error::Shape(format!(
                    "kda_scan: z holds {} floats, need seq_len*value_dim = {}",
                    zz.bytes / 4,
                    seq_len * value_dim
                )));
            }
        }
        if out_shape.elem_count() < seq_len * value_dim {
            return Err(Error::Shape(format!(
                "kda_scan: out_shape holds {} elements, need seq_len*value_dim = {}",
                out_shape.elem_count(),
                seq_len * value_dim
            )));
        }

        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut cm_ptr = Self::dev_ptr_or_err("kda_scan conv_out", cm_s)?;
        let mut al_ptr = Self::dev_ptr_or_err("kda_scan alpha", al_s)?;
        let mut be_ptr = Self::dev_ptr_or_err("kda_scan beta", be_s)?;
        let mut db_ptr = Self::dev_ptr_or_err("kda_scan dt_bias", db_s)?;
        let mut sa_ptr = Self::dev_ptr_or_err("kda_scan ssm_a", sa_s)?;
        let mut nw_ptr = Self::dev_ptr_or_err("kda_scan norm_weight", nw_s)?;
        let mut z_ptr = match z_s {
            Some(zz) => Self::dev_ptr_or_err("kda_scan z", zz)?,
            None => std::ptr::null_mut(),
        };
        let mut s_ptr = Self::dev_ptr_or_err("kda_scan state", st_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("kda_scan out", &out)?;
        let mut seq_i = seq_len as i32;
        let mut nv_i = num_value_heads as i32;
        let mut nk_i = num_key_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut eps_f = eps;
        let mut has_z_i = i32::from(z_s.is_some());

        // Full warps so the block reductions are well defined.
        let block_x = head_dim.div_ceil(32) * 32;
        let handle = self.launch_kernel_config(
            KernelId::KDA_GATED_DELTA_RULE_SCAN,
            (num_value_heads as u32, 1, 1),
            (block_x as u32, 1, 1),
            0,
            &mut [
                &mut cm_ptr as *mut *mut c_void as *mut c_void,
                &mut al_ptr as *mut *mut c_void as *mut c_void,
                &mut be_ptr as *mut *mut c_void as *mut c_void,
                &mut db_ptr as *mut *mut c_void as *mut c_void,
                &mut sa_ptr as *mut *mut c_void as *mut c_void,
                &mut nw_ptr as *mut *mut c_void as *mut c_void,
                &mut z_ptr as *mut *mut c_void as *mut c_void,
                &mut s_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut seq_i as *mut i32 as *mut c_void,
                &mut nv_i as *mut i32 as *mut c_void,
                &mut nk_i as *mut i32 as *mut c_void,
                &mut hd_i as *mut i32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
                &mut has_z_i as *mut i32 as *mut c_void,
            ],
        )?;
        Ok((Box::new(out), handle))
    }
}
