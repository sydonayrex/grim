//! optimizer_ops ops for MetalDevice.

use grim_tensor::backend::ComputeHandle;
#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, OptimizerOps};

#[cfg(target_vendor = "apple")]
use objc2::rc::Retained;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLBuffer, MTLCommandBuffer};

use crate::*;

/// Write f32 values into an existing storage (buffer or host shadow).
fn write_back(storage: &dyn BackendStorage, values: &[f32]) -> Result<()> {
    let s = storage
        .as_any()
        .downcast_ref::<MetalStorage>()
        .ok_or_else(|| Error::Backend("optimizer: storage is not MetalStorage".into()))?;
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4)
    };
    if let Some(ref buf) = s.buffer {
        let n = bytes.len().min(buf.length() as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buf.contents().as_ptr() as *mut u8,
                n,
            );
        }
    } else if let Some(ref data) = s.data {
        let mut guard = data.lock().unwrap_or_else(|e| e.into_inner());
        let n = bytes.len().min(guard.len());
        guard[..n].copy_from_slice(&bytes[..n]);
    } else {
        return Err(Error::Backend("optimizer: storage has no backing".into()));
    }
    Ok(())
}

#[cfg(target_vendor = "apple")]
fn buf_of(s: &dyn BackendStorage) -> Option<&Retained<ProtocolObject<dyn MTLBuffer>>> {
    s.as_any()
        .downcast_ref::<MetalStorage>()
        .and_then(|m| m.buffer.as_ref())
}

impl OptimizerOps for MetalDevice {
    fn fused_adamw_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if let (Some(pb), Some(gb), Some(mb), Some(vb)) =
                    (buf_of(p), buf_of(g), buf_of(m), buf_of(v))
                {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("adamw_step: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_adamw);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(pb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(mb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 3);
                    }
                    let n = total as i32;
                    let vals = [lr, beta1, beta2, eps, weight_decay, bc1, bc2];
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&n), 4, 4);
                        for (i, val) in vals.iter().enumerate() {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 5 + i);
                        }
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle { command_buffer: cmd }));
                }
            }
        }
        let mut p_vec = p.to_cpu_vec_f32()?;
        let g_vec = g.to_cpu_vec_f32()?;
        let mut m_vec = m.to_cpu_vec_f32()?;
        let mut v_vec = v.to_cpu_vec_f32()?;
        let bc1 = bc1.max(1e-7);
        let bc2 = bc2.max(1e-7);
        for i in 0..total.min(p_vec.len()) {
            let grad = g_vec[i];
            let mut param = p_vec[i];
            if weight_decay != 0.0 {
                param -= lr * weight_decay * param;
            }
            let m_val = beta1 * m_vec[i] + (1.0 - beta1) * grad;
            let v_val = beta2 * v_vec[i] + (1.0 - beta2) * grad * grad;
            m_vec[i] = m_val;
            v_vec[i] = v_val;
            param -= lr * (m_val / bc1) / ((v_val / bc2).sqrt() + eps);
            p_vec[i] = param;
        }
        write_back(p, &p_vec)?;
        write_back(m, &m_vec)?;
        write_back(v, &v_vec)?;
        Ok(Box::new(grim_tensor::backend::ReadyHandle))
    }

    fn fused_lion_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        exp_avg: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if let (Some(pb), Some(gb), Some(eb)) = (buf_of(p), buf_of(g), buf_of(exp_avg)) {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("lion_step: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_lion);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(pb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(eb), 0, 2);
                    }
                    let n = total as i32;
                    let vals = [lr, beta1, beta2, weight_decay];
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&n), 4, 3);
                        for (i, val) in vals.iter().enumerate() {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 4 + i);
                        }
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle { command_buffer: cmd }));
                }
            }
        }
        let mut p_vec = p.to_cpu_vec_f32()?;
        let g_vec = g.to_cpu_vec_f32()?;
        let mut m_vec = exp_avg.to_cpu_vec_f32()?;
        for i in 0..total.min(p_vec.len()) {
            let grad = g_vec[i];
            let mut param = p_vec[i];
            if weight_decay != 0.0 {
                param -= lr * weight_decay * param;
            }
            let c = beta1 * m_vec[i] + (1.0 - beta1) * grad;
            let update = if c > 0.0 {
                1.0
            } else if c < 0.0 {
                -1.0
            } else {
                0.0
            };
            param -= lr * update;
            p_vec[i] = param;
            m_vec[i] = beta2 * m_vec[i] + (1.0 - beta2) * grad;
        }
        write_back(p, &p_vec)?;
        write_back(exp_avg, &m_vec)?;
        Ok(Box::new(grim_tensor::backend::ReadyHandle))
    }

    fn fused_madam_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        gamma: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if let (Some(pb), Some(gb), Some(mb), Some(vb)) =
                    (buf_of(p), buf_of(g), buf_of(m), buf_of(v))
                {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("madam_step: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_madam);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(pb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(mb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 3);
                    }
                    let n = total as i32;
                    let vals = [lr, beta1, beta2, eps, gamma, weight_decay, bc1, bc2];
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&n), 4, 4);
                        for (i, val) in vals.iter().enumerate() {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 5 + i);
                        }
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle { command_buffer: cmd }));
                }
            }
        }
        let mut p_vec = p.to_cpu_vec_f32()?;
        let g_vec = g.to_cpu_vec_f32()?;
        let mut m_vec = m.to_cpu_vec_f32()?;
        let mut v_vec = v.to_cpu_vec_f32()?;
        for i in 0..total.min(p_vec.len()) {
            let grad = g_vec[i];
            let m_val = beta1 * m_vec[i] + (1.0 - beta1) * grad;
            let v_val = beta2 * v_vec[i] + (1.0 - beta2) * grad * grad;
            m_vec[i] = m_val;
            v_vec[i] = v_val;
            let denom = (v_val / bc2).sqrt() + eps;
            let mult = 1.0 / (1.0 + gamma * (grad.abs() / denom));
            let step = (m_val / bc1 / denom) * mult;
            let param = p_vec[i];
            p_vec[i] = param - lr * (step + weight_decay * param);
        }
        write_back(p, &p_vec)?;
        write_back(m, &m_vec)?;
        write_back(v, &v_vec)?;
        Ok(Box::new(grim_tensor::backend::ReadyHandle))
    }
}
