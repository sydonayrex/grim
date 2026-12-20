//! recurrent_ops ops for MetalDevice — moved verbatim from lib.rs.

use grim_tensor::backend::ComputeHandle;
#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, CoreTensorOps, RecurrentOps, Shape};

#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLCommandBuffer};

use crate::*;

impl RecurrentOps for MetalDevice {
    fn selective_scan(
        &self,
        x: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        c: &dyn BackendStorage,
        d: &dyn BackendStorage,
        _state: &dyn BackendStorage,
        batch: usize,
        dim_dstate: usize,
        dim_dinner: usize,
        seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_v = x.to_cpu_vec_f32()?;
        let a_v = a.to_cpu_vec_f32()?;
        let b_v = b.to_cpu_vec_f32()?;
        let c_v = c.to_cpu_vec_f32()?;
        let d_v = d.to_cpu_vec_f32()?;

        let mut out = vec![0.0f32; batch * seq_len * dim_dinner];
        for b_idx in 0..batch {
            for d_idx in 0..dim_dinner {
                let mut h = vec![0.0f32; dim_dstate];
                let d_val = if d_v.len() > d_idx { d_v[d_idx] } else { 0.0 };

                for t in 0..seq_len {
                    let x_idx = (b_idx * seq_len + t) * dim_dinner + d_idx;
                    let x_t = x_v[x_idx];
                    let mut y_t = d_val * x_t;

                    for (s, h_s) in h.iter_mut().enumerate() {
                        let a_idx = d_idx * dim_dstate + s;
                        let b_idx_off = (b_idx * seq_len + t) * dim_dstate + s;
                        let c_idx_off = (b_idx * seq_len + t) * dim_dstate + s;

                        let a_val = if a_v.len() > a_idx { a_v[a_idx] } else { 1.0 };
                        let b_val = if b_v.len() > b_idx_off {
                            b_v[b_idx_off]
                        } else {
                            1.0
                        };
                        let c_val = if c_v.len() > c_idx_off {
                            c_v[c_idx_off]
                        } else {
                            1.0
                        };

                        *h_s = a_val * *h_s + x_t * b_val;
                        y_t += c_val * *h_s;
                    }
                    out[x_idx] = y_t;
                }
            }
        }

        let out_storage = self.from_cpu(&out, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let wb = w.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let kb = k.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let vb = v.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let gb = g.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(wb), Some(kb), Some(vb), Some(gb)) = (wb, kb, vb, gb) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("rwkv_time_mix: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.rwkv_time_mix_seq);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(wb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(kb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 4);
                    }
                    let vals = [batch as i32, dim as i32, seq_len as i32];
                    for (i, val) in vals.iter().enumerate() {
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 5 + i);
                        }
                    }
                    let total = (batch * dim) as u64;
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size((total + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((
                        out_storage,
                        Box::new(MetalHandle { command_buffer: cmd }),
                    ));
                }
            }
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let k_vec = k.to_cpu_vec_f32()?;
        let v_vec = v.to_cpu_vec_f32()?;
        let g_vec = g.to_cpu_vec_f32()?;
        let w_vec = w.to_cpu_vec_f32()?;
        tracing::warn!("Metal rwkv_time_mix: falling back to CPU execution");
        let mut out = vec![0.0f32; batch * seq_len * dim];
        for b in 0..batch {
            for d in 0..dim {
                let mut state = 0.0f32;
                let w_val = if w_vec.len() > d { w_vec[d] } else { 0.9f32 };

                for t in 0..seq_len {
                    let idx = (b * seq_len + t) * dim + d;
                    let k_t = if k_vec.len() > idx {
                        k_vec[idx]
                    } else {
                        x_vec[idx]
                    };
                    let v_t = if v_vec.len() > idx {
                        v_vec[idx]
                    } else {
                        x_vec[idx]
                    };
                    let g_t = if g_vec.len() > idx {
                        g_vec[idx]
                    } else {
                        1.0f32
                    };

                    state = w_val * state + k_t * v_t;
                    let sig = 1.0f32 / (1.0f32 + (-g_t).exp());
                    out[idx] = state * sig;
                }
            }
        }

        let out_storage = self.from_cpu(&out, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let kb = k.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let rb = r.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let vb = v.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(xb), Some(kb), Some(rb), Some(vb)) = (xb, kb, rb, vb) {
                    let total = out_shape.elem_count();
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("rwkv_channel_mix: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.rwkv_channel_mix);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(kb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(rb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 4);
                    }
                    let total_val = total as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&total_val), 4, 5);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let k_vec = k.to_cpu_vec_f32()?;
        let r_vec = r.to_cpu_vec_f32()?;
        let v_vec = v.to_cpu_vec_f32()?;
        tracing::warn!("Metal rwkv_channel_mix: falling back to CPU execution");
        let elem_count = out_shape.elem_count();
        let mut out = vec![0.0f32; elem_count];
        for i in 0..elem_count {
            let x_val = x_vec[i];
            let k_val = if k_vec.len() > i { k_vec[i] } else { x_val };
            let r_val = if r_vec.len() > i { r_vec[i] } else { 1.0f32 };
            let v_val = if v_vec.len() > i { v_vec[i] } else { x_val };

            let sig_r = 1.0f32 / (1.0f32 + (-r_val).exp());
            let relu_k = k_val.max(0.0f32);
            out[i] = sig_r * (relu_k * relu_k) * v_val;
        }

        let _ = batch;
        let _ = dim;

        let out_storage = self.from_cpu(&out, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let co = conv_out.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let al = alpha.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let be = beta.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let dt = dt_bias.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let sa = ssm_a.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let nw = norm_weight.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let st = state.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let zb = z.and_then(|t| t.as_any().downcast_ref::<MetalStorage>()).and_then(|m| m.buffer.as_ref());
                if let (Some(co), Some(al), Some(be), Some(dt), Some(sa), Some(nw), Some(st)) =
                    (co, al, be, dt, sa, nw, st)
                {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("kda_scan: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.kda_batched);
                    let nv = num_value_heads as i32;
                    let nk = num_key_heads as i32;
                    let hd = head_dim as i32;
                    let hz = i32::from(z.is_some());
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dt), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(sa), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(nw), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(zb.unwrap_or(co)), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(st), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 8);
                        enc.setBytes_length_atIndex(mtl_bytes(&nv), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&nk), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&hd), 4, 11);
                        enc.setBytes_length_atIndex(mtl_bytes(&eps), 4, 12);
                        enc.setBytes_length_atIndex(mtl_bytes(&hz), 4, 13);
                    }
                    let conv_dim = 2 * num_key_heads * head_dim + num_value_heads * head_dim;
                    for t in 0..seq_len {
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(co), t * conv_dim * 4, 0);
                            enc.setBuffer_offset_atIndex(Some(al), t * num_value_heads * 4, 1);
                            enc.setBuffer_offset_atIndex(Some(be), t * num_value_heads * 4, 2);
                            if z.is_some() {
                                enc.setBuffer_offset_atIndex(
                                    Some(zb.unwrap()),
                                    t * num_value_heads * head_dim * 4,
                                    6,
                                );
                            }
                        }
                        let off = (t * num_value_heads * head_dim) as i32;
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&off), 4, 14);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(num_value_heads as u64, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                    }
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "kda_gated_delta_rule_scan not implemented for this backend".into(),
        ))
    }

    fn selective_scan_backward(
        &self,
        a_log: &dyn BackendStorage,
        b: &dyn BackendStorage,
        d: &dyn BackendStorage,
        d_y: &dyn BackendStorage,
        _x: &dyn BackendStorage,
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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a_log.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let db = d.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let yb = d_y.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(ab), Some(bb), Some(db), Some(yb)) = (ab, bb, db, yb) {
                    let dx_storage = self.zeros(d_x_shape, DType::F32)?;
                    let dh_storage = self.zeros(d_h_prev_shape, DType::F32)?;
                    let dxb = dx_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let dhb = dh_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("selective_scan_backward: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.selective_scan_backward);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(db), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(yb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(dxb), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(dhb), 0, 5);
                    }
                    let bi = batch_index;
                    let di = d_inner;
                    let ds = d_state;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&bi), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&di), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&ds), 4, 8);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((d_inner as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((
                        dx_storage,
                        dh_storage,
                        Box::new(MetalHandle { command_buffer: cmd }),
                    ));
                }
            }
        }
        Err(Error::Unimplemented(
            "selective_scan_backward not implemented for this backend".into(),
        ))
    }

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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let co = conv_out.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let al = alpha.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let be = beta.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let dt = dt_bias.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let sa = ssm_a.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let nw = norm_weight.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let st = state.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let zb = z.and_then(|t| t.as_any().downcast_ref::<MetalStorage>()).and_then(|m| m.buffer.as_ref());
                if let (Some(co), Some(al), Some(be), Some(dt), Some(sa), Some(nw), Some(st)) =
                    (co, al, be, dt, sa, nw, st)
                {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("kda_batched: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.kda_batched);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(co), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(al), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(be), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(dt), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(sa), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(nw), 0, 5);
                        // Absent z aliases conv_out; has_z is 0.
                        enc.setBuffer_offset_atIndex(Some(zb.unwrap_or(co)), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(st), 0, 7);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 8);
                    }
                    let nv = num_value_heads as i32;
                    let nk = num_key_heads as i32;
                    let hd = head_dim as i32;
                    let hz = i32::from(z.is_some());
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&nv), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&nk), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&hd), 4, 11);
                        enc.setBytes_length_atIndex(mtl_bytes(&eps), 4, 12);
                        enc.setBytes_length_atIndex(mtl_bytes(&hz), 4, 13);
                        let zero: i32 = 0;
                        enc.setBytes_length_atIndex(mtl_bytes(&zero), 4, 14);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_value_heads as u64, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "kda_gated_delta_rule_batched not implemented for this backend".into(),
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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let kb = k.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let vb = v.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let bb = beta.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let gb = a_gate.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let sb = recurrent_state.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(qb), Some(kb), Some(vb), Some(bb), Some(gb), Some(sb)) =
                    (qb, kb, vb, bb, gb, sb)
                {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage
                        .as_any()
                        .downcast_ref::<MetalStorage>()
                        .unwrap()
                        .buffer
                        .as_ref()
                        .unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("kda_step: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.kda_step);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(kb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(bb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(sb), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 6);
                    }
                    let dk = d_k as i32;
                    let dv = d_v as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&dk), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&dv), 4, 8);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((d_v as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((
                        out_storage,
                        Box::new(MetalHandle {
                            command_buffer: cmd,
                        }),
                    ));
                }
            }
        }
        Err(Error::Unimplemented(
            "kda_gated_delta_rule_step not implemented for this backend".into(),
        ))
    }

    fn short_conv1d_causal_step(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        state: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let wb = weight.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let sb = state.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = bias.and_then(|b| b.as_any().downcast_ref::<MetalStorage>()).and_then(|s| s.buffer.as_ref());
                if let (Some(xb), Some(wb), Some(sb)) = (xb, wb, sb) {
                    let dims = x.shape().dims();
                    if dims.len() == 2 {
                        let (batch, channels) = (dims[0], dims[1]);
                        let kernel_size = weight.shape().elem_count() / channels.max(1);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("short_conv1d: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.short_conv1d);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(wb), 0, 1);
                            // An absent bias aliases x; has_bias is 0.
                            enc.setBuffer_offset_atIndex(Some(bb.unwrap_or(xb)), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(sb), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 4);
                        }
                        let total = (batch * channels) as i32;
                        let ch = channels as i32;
                        let ks = kernel_size as i32;
                        let hb = i32::from(bias.is_some());
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&ch), 4, 5);
                            enc.setBytes_length_atIndex(mtl_bytes(&ks), 4, 6);
                            enc.setBytes_length_atIndex(mtl_bytes(&hb), 4, 7);
                            enc.setBytes_length_atIndex(mtl_bytes(&total), 4, 8);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(((total as u64) + 255) / 256, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "short_conv1d_causal_step not implemented for this backend".into(),
        ))
    }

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
        _out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let q_s = q.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: q not MetalStorage".into())
                })?;
                let k_s = k.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: k not MetalStorage".into())
                })?;
                let v_s = v.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: v not MetalStorage".into())
                })?;
                let st_s = state.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: state not MetalStorage".into())
                })?;

                let q_buf = q_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: q buffer None".into())
                })?;
                let k_buf = k_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: k buffer None".into())
                })?;
                let v_buf = v_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: v buffer None".into())
                })?;
                let st_buf = st_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: state buffer None".into())
                })?;

                let total_d = d_k.max(d_v);
                let out_storage = self.zeros(&Shape::new(vec![total_d]), q.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: out allocation failed".into())
                })?;
                let out_buf = out_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("delta_rule_decode: out buffer None".into())
                })?;

                let ctx = inner.get_or_create_context()?;
                let cmd = ctx.get_or_create_command_buffer()?;
                let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                enc.setComputePipelineState(&ctx.pipelines.delta_rule_decode);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(q_buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(k_buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(v_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(st_buf), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(out_buf), 0, 4);
                }

                let betas = [d_k as i32, d_v as i32, (num_heads as f32 * beta) as i32];
                unsafe {
                    for (i, &v) in betas.iter().enumerate() {
                        enc.setBytes_length_atIndex(
                            mtl_bytes(&v),
                            4,
                            5 + i,
                        );
                    }
                }

                let threads = mtl_size(total_d as u64, 1, 1);
                let groups = mtl_size((total_d + 255) / 256, 1, 1);
                enc.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                enc.endEncoding();

                return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
            } else {
                Err(Error::Backend("MetalDevice inner is None".into()))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (q, k, v, beta, state, d_k, d_v, num_heads, out_shape);
            Err(Error::Unimplemented(
                "delta_rule_decode requires a Metal device".into(),
            ))
        }
    }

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
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let k_s = k.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: k not MetalStorage".into())
                })?;
                let v_s = v.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: v not MetalStorage".into())
                })?;
                let r_s = r.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: r not MetalStorage".into())
                })?;
                let tf_s = time_first.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: time_first not MetalStorage".into())
                })?;
                let td_s = time_decay.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: time_decay not MetalStorage".into())
                })?;
                let aa_s = state_aa.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: state_aa not MetalStorage".into())
                })?;
                let bb_s = state_bb.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: state_bb not MetalStorage".into())
                })?;
                let pp_s = state_pp.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: state_pp not MetalStorage".into())
                })?;

                let k_buf = k_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: k buffer None".into())
                })?;
                let v_buf = v_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: v buffer None".into())
                })?;
                let r_buf = r_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: r buffer None".into())
                })?;
                let tf_buf = tf_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: time_first buffer None".into())
                })?;
                let td_buf = td_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: time_decay buffer None".into())
                })?;
                let aa_buf = aa_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: state_aa buffer None".into())
                })?;
                let bb_buf = bb_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: state_bb buffer None".into())
                })?;
                let pp_buf = pp_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: state_pp buffer None".into())
                })?;

                let out_storage = self.zeros(out_shape, k.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: out allocation failed".into())
                })?;
                let out_buf = out_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_wkv_recurrence: out buffer None".into())
                })?;

                let ctx = inner.get_or_create_context()?;
                let cmd = ctx.get_or_create_command_buffer()?;
                let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                enc.setComputePipelineState(&ctx.pipelines.rwkv_wkv_recurrence);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(aa_buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(bb_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(pp_buf), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(tf_buf), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(td_buf), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(k_buf), 0, 6);
                    enc.setBuffer_offset_atIndex(Some(v_buf), 0, 7);
                    enc.setBuffer_offset_atIndex(Some(r_buf), 0, 8);
                }

                let dim_i = dim as i32;
                unsafe {
                    enc.setBytes_length_atIndex(
                        mtl_bytes(&dim_i),
                        4,
                        9,
                    );
                }

                let threads = mtl_size(dim as u64, 1, 1);
                let groups = mtl_size((dim + 255) / 256, 1, 1);
                enc.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                enc.endEncoding();

                return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
            } else {
                Err(Error::Backend("MetalDevice inner is None".into()))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (k, v, r, time_first, time_decay, state_aa, state_bb, state_pp, dim, out_shape);
            Err(Error::Unimplemented(
                "rwkv_wkv_recurrence requires a Metal device".into(),
            ))
        }
    }

    fn rwkv_channel_mix_full(
        &self,
        x: &dyn BackendStorage,
        mix_k: &dyn BackendStorage,
        mix_r: &dyn BackendStorage,
        ffn_xx: &dyn BackendStorage,
        dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let x_s = x.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: x not MetalStorage".into())
                })?;
                let mk_s = mix_k.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: mix_k not MetalStorage".into())
                })?;
                let mr_s = mix_r.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: mix_r not MetalStorage".into())
                })?;
                let ffn_s = ffn_xx.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: ffn_xx not MetalStorage".into())
                })?;

                let x_buf = x_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: x buffer None".into())
                })?;
                let mk_buf = mk_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: mix_k buffer None".into())
                })?;
                let mr_buf = mr_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: mix_r buffer None".into())
                })?;
                let ffn_buf = ffn_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: ffn_xx buffer None".into())
                })?;

                let out_storage = self.zeros(out_shape, x.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: out allocation failed".into())
                })?;
                let out_buf = out_s.buffer.as_ref().ok_or_else(|| {
                    Error::Backend("rwkv_channel_mix_full: out buffer None".into())
                })?;

                let ctx = inner.get_or_create_context()?;
                let cmd = ctx.get_or_create_command_buffer()?;
                let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                enc.setComputePipelineState(&ctx.pipelines.rwkv_channel_mix_full);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(x_buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(mk_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(mr_buf), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(ffn_buf), 0, 4);
                }

                let dim_i = dim as i32;
                unsafe {
                    enc.setBytes_length_atIndex(
                        mtl_bytes(&dim_i),
                        4,
                        5,
                    );
                }

                let threads = mtl_size(dim as u64, 1, 1);
                let groups = mtl_size((dim + 255) / 256, 1, 1);
                enc.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                enc.endEncoding();

                return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
            } else {
                Err(Error::Backend("MetalDevice inner is None".into()))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (x, mix_k, mix_r, ffn_xx, dim, out_shape);
            Err(Error::Unimplemented(
                "rwkv_channel_mix_full requires a Metal device".into(),
            ))
        }
    }
}

impl MetalDevice {
    pub fn kda_head_norm_gate_impl(
        &self,
        acc: &dyn BackendStorage,
        norm_weight: &dyn BackendStorage,
        z: Option<&dyn BackendStorage>,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = acc.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let nb = norm_weight.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let zb = z.and_then(|t| t.as_any().downcast_ref::<MetalStorage>()).and_then(|m| m.buffer.as_ref());
                if let (Some(ab), Some(nb)) = (ab, nb) {
                    let out_shape = Shape::new(vec![num_heads, head_dim]);
                    let out_storage = self.zeros(&out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("kda_head_norm_gate: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.kda_head_norm_gate);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(nb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(zb.unwrap_or(ab)), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 3);
                    }
                    let hd = head_dim as i32;
                    let hz = i32::from(z.is_some());
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&hd), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&eps), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&hz), 4, 6);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_heads as u64, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "kda_head_norm_gate not implemented for this backend".into(),
        ))
    }
}
