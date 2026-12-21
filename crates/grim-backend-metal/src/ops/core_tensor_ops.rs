//! core_tensor_ops ops for MetalDevice — moved verbatim from lib.rs.

use grim_tensor::backend::ComputeHandle;
#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, CoreTensorOps, Shape};

use grim_backend_cpu::{CpuDevice, CpuStorage};

#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

use crate::*;

impl CoreTensorOps for MetalDevice {
    /// Audit B5: device-side 2-D transpose via `grim_transpose_2d` - keeps LoRA A/B transposes resident on GPU.
    /// Non-Apple builds (and anything without a Metal context) fall back to the trait's host default.
    fn transpose_2d(
        &self,
        x: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if x.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(x.dtype())));
                }
                let ctx = inner.as_ref();
                if x.shape().elem_count() != rows * cols {
                    return Err(Error::Shape(format!(
                        "transpose_2d: storage holds {} elements, expected {rows}×{cols}",
                        x.shape().elem_count()
                    )));
                }
                let n = rows * cols;
                let x_s = x
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .ok_or_else(|| Error::Backend("Metal transpose_2d: x is not MetalStorage".into()))?;
                let src_buf = x_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("Metal transpose_2d: x has no GPU buffer".into()))?;
                let out_buf = ctx
                    .device
                    .newBufferWithLength_options(
                        n * 4,
                        objc2_metal::MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or_else(|| Error::Backend("Metal transpose_2d: alloc out failed".into()))?;
                let cmd_buffer = self.get_or_create_command_buffer()?;
                let encoder = cmd_buffer
                    .computeCommandEncoder()
                    .ok_or_else(|| Error::Backend("Metal transpose_2d: encoder failed".into()))?;
                encoder.setComputePipelineState(&ctx.pipelines.transpose_2d);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(src_buf), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
                }
                let r = rows as u32;
                let c = cols as u32;
                unsafe {
                    encoder.setBytes_length_atIndex(mtl_bytes(&r), 4, 2);
                    encoder.setBytes_length_atIndex(mtl_bytes(&c), 4, 3);
                }
                let grid = mtl_size(((n + 255) / 256) as u64, 1, 1);
                let threads = mtl_size(256, 1, 1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threads);
                encoder.endEncoding();

                let storage = MetalStorage {
                    buffer: Some(out_buf),
                    data: None,
                    shape: out_shape.clone(),
                    dtype: x.dtype(),
                    provenance: QuantProvenance::GrimNative,
                };
                return Ok((
                    Box::new(storage),
                    Box::new(MetalHandle {
                        command_buffer: cmd_buffer,
                    }),
                ));
            }
        }
        // Fallback: trait default host path.
        let v = x.to_cpu_vec_f32()?;
        if v.len() != rows * cols {
            return Err(Error::Shape(format!(
                "transpose_2d: storage holds {} elements, expected {rows}×{cols}",
                v.len()
            )));
        }
        let mut out = vec![0.0f32; v.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = v[r * cols + c];
            }
        }
        let storage = self.from_cpu(&out, out_shape, x.dtype())?;
        Ok((storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        let elem_count = shape.elem_count();
        let bytes = elem_count * dtype_byte_size(&dtype)?;
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                use objc2_metal::MTLResourceOptions;

                let buffer = inner
                    .device
                    .newBufferWithLength_options(
                        bytes,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or_else(|| {
                        Error::from(MetalError::AllocationFailed(
                            "Failed to allocate Metal buffer".into(),
                        ))
                    })?;

                let contents = buffer.contents();
                // SAFETY: `MTLBuffer::contents` returns a valid writable
                // pointer for the buffer's full length (`bytes`).
                unsafe {
                    std::ptr::write_bytes(contents.as_ptr() as *mut u8, 0, bytes);
                }

                Ok(Box::new(MetalStorage {
                    buffer: Some(buffer),
                    data: None,
                    shape: shape.clone(),
                    dtype,
                    provenance: QuantProvenance::GrimNative,
                }))
            } else {
                Ok(Box::new(MetalStorage {
                    buffer: None,
                    data: Some(std::sync::Mutex::new(vec![0u8; bytes])),
                    shape: shape.clone(),
                    dtype,
                    provenance: QuantProvenance::GrimNative,
                }))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Ok(Box::new(MetalStorage {
                data: std::sync::Mutex::new(vec![0u8; bytes]),
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
            }))
        }
    }

    fn matmul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.matmul_with_op_internal(a, b, out, None)
    }

    fn add(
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
                self.run_elementwise(inner, &inner.pipelines.add, a, b, out)
            } else {
                run_fallback_binary(self, a, b, out, |cpu_dev, a_cpu, b_cpu, out_shape| {
                    cpu_dev.add(a_cpu, b_cpu, out_shape)
                })
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            run_fallback_binary(self, a, b, out, |cpu_dev, a_cpu, b_cpu, out_shape| {
                cpu_dev.add(a_cpu, b_cpu, out_shape)
            })
        }
    }

    fn mul(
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
                self.run_elementwise(inner, &inner.pipelines.mul, a, b, out)
            } else {
                run_fallback_binary(self, a, b, out, |cpu_dev, a_cpu, b_cpu, out_shape| {
                    cpu_dev.mul(a_cpu, b_cpu, out_shape)
                })
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            run_fallback_binary(self, a, b, out, |cpu_dev, a_cpu, b_cpu, out_shape| {
                cpu_dev.mul(a_cpu, b_cpu, out_shape)
            })
        }
    }

    fn silu_mul(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if gate.dtype().arith != ArithType::F32 || up.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(gate.dtype())));
                }
                self.run_elementwise(inner, &inner.pipelines.silu_mul, gate, up, out)
            } else {
                run_fallback_binary(self, gate, up, out, |cpu_dev, g_cpu, u_cpu, out_shape| {
                    cpu_dev.silu_mul(g_cpu, u_cpu, out_shape)
                })
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            run_fallback_binary(self, gate, up, out, |cpu_dev, g_cpu, u_cpu, out_shape| {
                cpu_dev.silu_mul(g_cpu, u_cpu, out_shape)
            })
        }
    }

    fn rms_norm_inplace(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let wb = weight
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let row_len = out.dims().last().copied().unwrap_or(1);
                let total = out.elem_count();
                if let (Some(xb), Some(wb)) = (xb, wb) {
                    if row_len > 0 && total % row_len == 0 {
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi(
                                "rms_norm_inplace: encoder failed".into(),
                            ))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.rms_norm_inplace);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(wb), 0, 1);
                        }
                        let rl = row_len as i32;
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&rl), 4, 2);
                            enc.setBytes_length_atIndex(mtl_bytes(&eps), 4, 3);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size((total / row_len) as u64, 1, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok(Box::new(MetalHandle {
                            command_buffer: cmd,
                        }));
                    }
                }
            }
        }
        let (_storage, handle) = self.rms_norm(x, weight, eps, out)?;
        Ok(handle)
    }

    fn rms_norm(
        &self,
        x: &dyn BackendStorage,
        w: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if x.dtype().arith != ArithType::F32 || w.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(x.dtype())));
                }

                let x_s = x.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("Metal rms_norm: input x is not MetalStorage".into())
                })?;
                let w_s = w.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("Metal rms_norm: input w is not MetalStorage".into())
                })?;
                let x_buf = x_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("x has no GPU buffer".into()))?;
                let w_buf = w_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("w has no GPU buffer".into()))?;

                let out_storage = self.zeros(out, x.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                let out_buf = out_s.buffer.as_ref().unwrap();

                let total = out.elem_count();
                let row_len = x.shape().dims().last().copied().unwrap_or(1) as i32;

                let cmd_buffer = self.get_or_create_command_buffer()?;
                let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                encoder.setComputePipelineState(&inner.pipelines.rms_norm);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(x_buf), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(w_buf), 0, 1);
                    encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                }

                let row_len_val = row_len;
                let eps_val = eps;
                let total_val = total as i32;

                unsafe {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&row_len_val),
                        4,
                        3,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&eps_val),
                        4,
                        4,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&total_val),
                        4,
                        5,
                    );
                }

                let threads_per_group = mtl_size(256, 1, 1);
                let groups = mtl_size(((total + 255) / 256) as u64, 1, 1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads_per_group);
                encoder.endEncoding();

                Ok((
                    out_storage,
                    Box::new(MetalHandle {
                        command_buffer: cmd_buffer,
                    }),
                ))
            } else {
                run_fallback_binary(self, x, w, out, |cpu_dev, x_cpu, w_cpu, out_shape| {
                    cpu_dev.rms_norm(x_cpu, w_cpu, eps, out_shape)
                })
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            run_fallback_binary(self, x, w, out, |cpu_dev, x_cpu, w_cpu, out_shape| {
                cpu_dev.rms_norm(x_cpu, w_cpu, eps, out_shape)
            })
        }
    }

    fn softmax(
        &self,
        x: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if x.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(x.dtype())));
                }

                let x_s = x.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("Metal softmax: input x is not MetalStorage".into())
                })?;
                let x_buf = x_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("x has no GPU buffer".into()))?;

                let out_storage = self.zeros(out, x.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                let out_buf = out_s.buffer.as_ref().unwrap();

                let total = out.elem_count();
                let last_dim = out.dims().last().copied().unwrap_or(1) as i32;

                let cmd_buffer = self.get_or_create_command_buffer()?;
                let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                encoder.setComputePipelineState(&inner.pipelines.softmax);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(x_buf), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 1);
                }

                let last_dim_val = last_dim;
                let total_val = total as i32;

                unsafe {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&last_dim_val),
                        4,
                        2,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&total_val),
                        4,
                        3,
                    );
                }

                let threads_per_group = mtl_size(256, 1, 1);
                let groups = mtl_size(((total + 255) / 256) as u64, 1, 1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads_per_group);
                encoder.endEncoding();

                Ok((
                    out_storage,
                    Box::new(MetalHandle {
                        command_buffer: cmd_buffer,
                    }),
                ))
            } else {
                let x_vec = x.to_cpu_vec_f32()?;
                tracing::warn!(
                    "Metal softmax: GPU path unavailable, falling back to CPU execution"
                );
                let cpu_dev = CpuDevice::new();
                let x_cpu = cpu_dev.from_cpu(&x_vec, x.shape(), x.dtype())?;
                let x_storage = x_cpu.as_any().downcast_ref::<CpuStorage>().ok_or_else(|| {
                    Error::Backend("Failed to downcast input x to CpuStorage".into())
                })?;
                let (res_storage, handle) = cpu_dev.softmax(x_storage, out)?;
                let res_vec = res_storage.to_cpu_vec_f32()?;
                let out_metal = self.from_cpu(&res_vec, out, x.dtype())?;
                Ok((out_metal, handle))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let x_vec = x.to_cpu_vec_f32()?;
            tracing::warn!("Metal softmax: non-Apple target, falling back to CPU execution");
            let cpu_dev = CpuDevice::new();
            let x_cpu = cpu_dev.from_cpu(&x_vec, x.shape(), x.dtype())?;
            let x_storage = x_cpu
                .as_any()
                .downcast_ref::<CpuStorage>()
                .ok_or_else(|| Error::Backend("Failed to downcast input x to CpuStorage".into()))?;
            let (res_storage, handle) = cpu_dev.softmax(x_storage, out)?;
            let res_vec = res_storage.to_cpu_vec_f32()?;
            let out_metal = self.from_cpu(&res_vec, out, x.dtype())?;
            Ok((out_metal, handle))
        }
    }

    fn embedding(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if weight.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(weight.dtype())));
                }

                let w_s = weight
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .ok_or_else(|| {
                        Error::Backend("Metal embedding: weight is not MetalStorage".into())
                    })?;
                let w_buf = w_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("weight has no GPU buffer".into()))?;

                // Create a temporary buffer for indices.
                let indices_bytes = indices.len().checked_mul(4).ok_or_else(|| {
                    Error::from(MetalError::AllocationFailed("Indices size overflow".into()))
                })?;
                let indices_u8 = unsafe {
                    std::slice::from_raw_parts(indices.as_ptr() as *const u8, indices_bytes)
                };
                let indices_buffer = self.new_buffer_with_bytes(indices_u8, BufferUsage::Shared)?;

                let out_storage = self.zeros(out, weight.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                let out_buf = out_s.buffer.as_ref().unwrap();

                let embedding_dim = out.dims().last().copied().unwrap_or(1) as i32;
                let num_indices = indices.len() as i32;
                let total = out.elem_count();

                let cmd_buffer = self.get_or_create_command_buffer()?;
                let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                encoder.setComputePipelineState(&inner.pipelines.embedding);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(w_buf), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(&indices_buffer), 0, 1);
                    encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                }

                unsafe {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&embedding_dim),
                        4,
                        3,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&num_indices),
                        4,
                        4,
                    );
                }

                let threads_per_group = mtl_size(256, 1, 1);
                let groups = mtl_size(((total + 255) / 256) as u64, 1, 1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads_per_group);
                encoder.endEncoding();

                Ok((
                    out_storage,
                    Box::new(MetalHandle {
                        command_buffer: cmd_buffer,
                    }),
                ))
            } else {
                let w_vec = weight.to_cpu_vec_f32()?;
                tracing::warn!(
                    "Metal embedding: GPU path unavailable, falling back to CPU execution"
                );
                let cpu_dev = CpuDevice::new();
                let w_cpu = cpu_dev.from_cpu(&w_vec, weight.shape(), weight.dtype())?;
                let w_storage = w_cpu.as_any().downcast_ref::<CpuStorage>().ok_or_else(|| {
                    Error::Backend("Failed to downcast weight to CpuStorage".into())
                })?;
                let (res_storage, handle) = cpu_dev.embedding(w_storage, indices, out)?;
                let res_vec = res_storage.to_cpu_vec_f32()?;
                let out_metal = self.from_cpu(&res_vec, out, weight.dtype())?;
                Ok((out_metal, handle))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let w_vec = weight.to_cpu_vec_f32()?;
            tracing::warn!("Metal embedding: non-Apple target, falling back to CPU execution");
            let cpu_dev = CpuDevice::new();
            let w_cpu = cpu_dev.from_cpu(&w_vec, weight.shape(), weight.dtype())?;
            let w_storage = w_cpu
                .as_any()
                .downcast_ref::<CpuStorage>()
                .ok_or_else(|| Error::Backend("Failed to downcast weight to CpuStorage".into()))?;
            let (res_storage, handle) = cpu_dev.embedding(w_storage, indices, out)?;
            let res_vec = res_storage.to_cpu_vec_f32()?;
            let out_metal = self.from_cpu(&res_vec, out, weight.dtype())?;
            Ok((out_metal, handle))
        }
    }

    fn from_cpu(
        &self,
        data: &[f32],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        let bytes = shape
            .elem_count()
            .checked_mul(dtype_byte_size(&dtype)?)
            .ok_or_else(|| {
                Error::from(MetalError::AllocationFailed("Buffer size overflow".into()))
            })?;
        if data.len() * 4 < bytes {
            return Err(Error::from(MetalError::DataMismatch(format!(
                "from_cpu: source slice ({} bytes) too small for destination ({} bytes)",
                data.len() * 4,
                bytes
            ))));
        }

        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref _inner) = self.inner {
                let data_bytes =
                    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
                let buffer = self.new_buffer_with_bytes(data_bytes, BufferUsage::Shared)?;

                Ok(Box::new(MetalStorage {
                    buffer: Some(buffer),
                    data: None,
                    shape: shape.clone(),
                    dtype,
                    provenance: QuantProvenance::GrimNative,
                }))
            } else {
                let mut fallback_data = vec![0u8; bytes];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr() as *const u8,
                        fallback_data.as_mut_ptr(),
                        bytes,
                    );
                }
                Ok(Box::new(MetalStorage {
                    buffer: None,
                    data: Some(std::sync::Mutex::new(fallback_data)),
                    shape: shape.clone(),
                    dtype,
                    provenance: QuantProvenance::GrimNative,
                }))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let mut fallback_data = vec![0u8; bytes];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    fallback_data.as_mut_ptr(),
                    bytes,
                );
            }
            Ok(Box::new(MetalStorage {
                data: std::sync::Mutex::new(fallback_data),
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
            }))
        }
    }

    fn advise(
        &self,
        _storage: &dyn BackendStorage,
        _advice: grim_tensor::backend::MemAdvice,
    ) -> Result<()> {
        Ok(())
    }
}

impl MetalDevice {
    /// C[M,N] = A[M,K] @ B[N,K]^T with f16 inputs, f32 accumulation.
    pub fn decode_gemm_f16(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("decode_gemm_f16: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.decode_gemm_f16);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "decode_gemm_f16 not implemented for this backend".into(),
        ))
    }

    /// `C = (A @ B^T) * a_scale * b_scale` for FP8 E4M3 inputs.
    pub fn w8a8_fp8_gemm(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
        a_scale: f32,
        b_scale: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("w8a8_fp8_gemm: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.w8a8_fp8_gemm);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                            enc.setBytes_length_atIndex(mtl_bytes(&a_scale), 4, 6);
                            enc.setBytes_length_atIndex(mtl_bytes(&b_scale), 4, 7);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "w8a8_fp8_gemm not implemented for this backend".into(),
        ))
    }

    /// `C = (A @ B^T) * a_scale * b_scale` for int8 inputs.
    pub fn w8a8_int8_gemm(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
        a_scale: f32,
        b_scale: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("w8a8_int8_gemm: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.w8a8_int8_gemm);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                            enc.setBytes_length_atIndex(mtl_bytes(&a_scale), 4, 6);
                            enc.setBytes_length_atIndex(mtl_bytes(&b_scale), 4, 7);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "w8a8_int8_gemm not implemented for this backend".into(),
        ))
    }

    /// `c[col] = a . dequant(B[col, :])` for NVFP4 B.
    pub fn nvfp4_gemv(
        &self,
        a: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let n = out_shape.elem_count();
                    let k = a.shape().elem_count();
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("nvfp4_gemv: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.nvfp4_gemv);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (n_v, k_v) = (n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 4);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((n as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "nvfp4_gemv not implemented for this backend".into(),
        ))
    }

    /// `c[col] = a . dequant(B[col, :])` for Nutcracker B.
    pub fn nutfp4_gemv(
        &self,
        a: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let n = out_shape.elem_count();
                    let k = a.shape().elem_count();
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("nutfp4_gemv: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.nutfp4_gemv);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (n_v, k_v) = (n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 4);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((n as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "nutfp4_gemv not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_q8_0(B)^T`, quantizing B on the fly.
    pub fn fused_quant_gemm_q8_0(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_q8_0: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_q8_0);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_q8_0 not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_mxfp4(B)^T`, quantizing B on the fly.
    pub fn fused_quant_gemm_mxfp4(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_mxfp4: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_mxfp4);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_mxfp4 not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_fp8(B)^T`, quantizing B on the fly.
    pub fn fused_quant_gemm_fp8(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_fp8: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_fp8);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_fp8 not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_q4k(B)^T`, quantizing B on the fly. Composes the
    /// verified Q4_K quantize and fused dequant-GEMM kernels on one command
    /// buffer (nothing leaves the device).
    pub fn fused_quant_gemm_q4_k(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let (packed, _qh) = self.quantize_on_device(b, grim_tensor::QuantFormat::Q4K)?;
        self.quantized_matmul(
            a,
            packed.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q8_0,
            out_shape,
        )
    }

    /// `C = A @ dequant_iq4nl(B)^T`, rounding B to the codebook on the fly.
    pub fn fused_quant_gemm_iq4nl(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_iq4nl: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_iq4nl);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_iq4nl not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_nutfp4(B)^T`, quantizing B to Nutcracker on the fly.
    pub fn fused_quant_gemm_nutcracker(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_nutcracker: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_nutcracker);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_nutcracker not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_q6k(B)^T`, quantizing B to Q6_K on the fly.
    pub fn fused_quant_gemm_q6_k(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_q6_k: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_q6_k);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_q6_k not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_q5k(B)^T`, quantizing B to Q5_K on the fly.
    pub fn fused_quant_gemm_q5_k(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_q5_k: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_q5_k);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_q5_k not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_iq4xs(B)^T`, quantizing B to the IQ4_XS structure on
    /// the fly (super-block d, 6-bit per-32 multipliers, IQ4_NL codebook).
    pub fn fused_quant_gemm_iq4xs(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_iq4xs: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_iq4xs);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_iq4xs not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_q8_0(B)^T` for B packed as standard 34-byte blocks.
    pub fn fused_quant_gemm_q8_0_packed(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
        row_groups: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("q8_0_packed_gemm: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.q8_0_packed_gemm);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v, rg_v) = (m as i32, n as i32, k as i32, row_groups as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                            enc.setBytes_length_atIndex(mtl_bytes(&rg_v), 4, 6);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_q8_0_packed not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_mxfp8(B)^T`, quantizing B on the fly.
    pub fn fused_quant_gemm_mxfp8(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_mxfp8: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_mxfp8);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_mxfp8 not implemented for this backend".into(),
        ))
    }

    /// `C = A @ dequant_nvfp4(B)^T`, quantizing B on the fly.
    pub fn fused_quant_gemm_nvfp4(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = a.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let bb = b.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(ab), Some(bb)) = (ab, bb) {
                    let dims = out_shape.dims();
                    if dims.len() == 2 {
                        let (m, n) = (dims[0], dims[1]);
                        let k = a.shape().dims().last().copied().unwrap_or(0);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("fused_quant_gemm_nvfp4: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.fused_quant_gemm_nvfp4);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(bb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                        }
                        let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                            enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size(n as u64, m as u64, 1),
                            mtl_size(16, 16, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "fused_quant_gemm_nvfp4 not implemented for this backend".into(),
        ))
    }
}
