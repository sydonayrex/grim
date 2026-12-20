//! elementwise_ops ops for MetalDevice — moved verbatim from lib.rs.

use grim_tensor::backend::ComputeHandle;
#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, CoreTensorOps, ElementwiseOps, Shape};


use crate::*;

impl ElementwiseOps for MetalDevice {
    fn add_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                return self.run_unary(
                    inner,
                    &inner.pipelines.add_scalar,
                    x,
                    Some(scalar),
                    out_shape,
                    Some(2),
                    3,
                );
            }
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let res: Vec<f32> = x_vec.into_iter().map(|v| v + scalar).collect();
        let out_storage = self.from_cpu(&res, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn mul_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                return self.run_unary(
                    inner,
                    &inner.pipelines.mul_scalar,
                    x,
                    Some(scalar),
                    out_shape,
                    Some(2),
                    3,
                );
            }
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let res: Vec<f32> = x_vec.into_iter().map(|v| v * scalar).collect();
        let out_storage = self.from_cpu(&res, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn sqrt(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                return self.run_unary(inner, &inner.pipelines.sqrt, x, None, out_shape, None, 2);
            }
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let res: Vec<f32> = x_vec.into_iter().map(|v| v.sqrt()).collect();
        let out_storage = self.from_cpu(&res, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn recip(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                return self.run_unary(inner, &inner.pipelines.recip, x, None, out_shape, None, 2);
            }
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let res: Vec<f32> = x_vec.into_iter().map(|v| 1.0 / v).collect();
        let out_storage = self.from_cpu(&res, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn sub(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if a.dtype().arith != ArithType::F32 || b.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(a.dtype())));
                }
                return self.run_elementwise(inner, &inner.pipelines.sub, a, b, out);
            }
        }
        let a_vec = a.to_cpu_vec_f32()?;
        let b_vec = b.to_cpu_vec_f32()?;
        if a_vec.len() != b_vec.len() {
            return Err(Error::Backend(format!(
                "Metal sub length mismatch: {} vs {}",
                a_vec.len(),
                b_vec.len()
            )));
        }
        let res: Vec<f32> = a_vec.iter().zip(b_vec.iter()).map(|(x, y)| x - y).collect();
        let out_storage = self.from_cpu(&res, out, a.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn reduce_sum(&self, x: &dyn BackendStorage) -> Result<f32> {
        let v = x.to_cpu_vec_f32()?;
        if v.is_empty() {
            return Err(Error::Backend("reduce_sum: empty tensor".into()));
        }
        Ok(v.iter().sum())
    }

    fn reduce_max(&self, x: &dyn BackendStorage) -> Result<f32> {
        let v = x.to_cpu_vec_f32()?;
        v.iter()
            .copied()
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .ok_or_else(|| Error::Backend("reduce_max: empty tensor".into()))
    }

    fn argmax(&self, x: &dyn BackendStorage) -> Result<u32> {
        let v = x.to_cpu_vec_f32()?;
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .ok_or_else(|| Error::Backend("argmax: empty tensor".into()))
    }
}

#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLCommandBuffer, MTLDevice};

impl grim_tensor::SamplingOps for MetalDevice {
    /// Repeat penalty runs in place on the device, then greedy draws use the
    /// device argmax. Stochastic draws delegate to the shared trait path.
    fn sample_on_device_with_penalty(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
        repeat_penalty: f32,
        history: &[u32],
    ) -> Result<u32> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if let Some(logits_s) = logits.as_any().downcast_ref::<MetalStorage>() {
                    if let Some(logits_buf) = logits_s.buffer.as_ref() {
                        let vocab = logits_s.shape.elem_count();

                        if repeat_penalty > 1.0 && !history.is_empty() && vocab > 0 {
                            let mut seen = std::collections::HashSet::new();
                            let uniq: Vec<u32> = history
                                .iter()
                                .copied()
                                .filter(|t| seen.insert(*t))
                                .collect();
                            if !uniq.is_empty() {
                                let bytes: Vec<u8> =
                                    uniq.iter().flat_map(|t| t.to_le_bytes()).collect();
                                let ids = self.from_cpu_bytes(
                                    &bytes,
                                    &Shape::new(vec![uniq.len()]),
                                    DType::U32,
                                )?;
                                let ids_buf = ids
                                    .as_any()
                                    .downcast_ref::<MetalStorage>()
                                    .unwrap()
                                    .buffer
                                    .as_ref()
                                    .unwrap();
                                let cmd = self.get_or_create_command_buffer()?;
                                let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                                    Error::from(MetalError::Ffi(
                                        "repeat_penalty: encoder failed".into(),
                                    ))
                                })?;
                                enc.setComputePipelineState(&inner.pipelines.repeat_penalty);
                                unsafe {
                                    enc.setBuffer_offset_atIndex(Some(logits_buf), 0, 0);
                                    enc.setBuffer_offset_atIndex(Some(ids_buf), 0, 1);
                                }
                                let hist_len = uniq.len() as i32;
                                let vocab_val = vocab as i32;
                                unsafe {
                                    enc.setBytes_length_atIndex(
                                        mtl_bytes(&hist_len),
                                        4,
                                        2,
                                    );
                                    enc.setBytes_length_atIndex(
                                        mtl_bytes(&vocab_val),
                                        4,
                                        3,
                                    );
                                    enc.setBytes_length_atIndex(
                                        mtl_bytes(&repeat_penalty),
                                        4,
                                        4,
                                    );
                                }
                                enc.dispatchThreadgroups_threadsPerThreadgroup(
                                    mtl_size(((uniq.len() as u64) + 255) / 256, 1, 1),
                                    mtl_size(256, 1, 1),
                                );
                                enc.endEncoding();
                                cmd.commit();
                                cmd.waitUntilCompleted();
                            }
                        }

                        let greedy =
                            temperature <= 0.0 || (top_k == 1 && (top_p >= 1.0 || top_p <= 0.0));
                        if greedy && vocab > 0 {
                            let out_buf = inner
                                .device
                                .newBufferWithLength_options(
                                    4,
                                    objc2_metal::MTLResourceOptions::StorageModeShared,
                                )
                                .ok_or_else(|| {
                                    Error::from(MetalError::AllocationFailed(
                                        "sample_argmax: alloc out failed".into(),
                                    ))
                                })?;
                            let cmd = self.get_or_create_command_buffer()?;
                            let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "sample_argmax: encoder failed".into(),
                                ))
                            })?;
                            enc.setComputePipelineState(&inner.pipelines.sample_argmax);
                            unsafe {
                                enc.setBuffer_offset_atIndex(Some(logits_buf), 0, 0);
                                enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
                            }
                            let n = vocab as i32;
                            unsafe {
                                enc.setBytes_length_atIndex(mtl_bytes(&n), 4, 2);
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(1, 1, 1),
                                mtl_size(256, 1, 1),
                            );
                            enc.endEncoding();
                            cmd.commit();
                            cmd.waitUntilCompleted();
                            let idx = unsafe { *(out_buf.contents().as_ptr() as *const u32) };
                            return Ok(idx);
                        }
                    }
                }
            }
        }
        self.sample_on_device(logits, temperature, top_p, top_k, seed)
    }
}
