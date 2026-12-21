//! quant_ops ops for MetalDevice — moved verbatim from lib.rs.

use grim_tensor::backend::{ ComputeHandle };
#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{ BackendStorage, CoreTensorOps, QuantOps, Shape };


#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

use crate::*;

impl QuantOps for MetalDevice {
    fn quantize(
        &self,
        x: &dyn BackendStorage,
        format: QuantFormat,
    ) -> Result<Box<dyn BackendStorage>> {
        let (out, handle) = self.quantize_on_device(x, format)?;
        // This signature has no handle to hand back, so the caller has no way
        // to wait on the GPU work: finish it here before returning the buffer.
        handle.synchronize()?;
        Ok(out)
    }

    fn quantized_matmul(
        &self,
        a: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        b_scales: &[f32],
        _format: grim_tensor::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_dims = a.shape().dims();
        let out_dims = out_shape.dims();
        let m = a_dims[0];
        let k = a_dims[1];
        let n = out_dims[1];

        // --- Apple Silicon GPU fast-path ---------------------------------------- Each thread computes one output element [row, col] by dequantizing its column of B on-the-fly inside the kernel.
        // Both A and B-packed must be device-resident MetalStorage buffers.
        #[cfg(target_vendor = "apple")]
        {
            let a_s = a.as_any().downcast_ref::<MetalStorage>();
            let b_s = b_packed.as_any().downcast_ref::<MetalStorage>();
            if let (Some(a_s), Some(b_s)) = (a_s, b_s) {
                if let (Some(a_buf), Some(b_buf)) = (a_s.buffer.as_ref(), b_s.buffer.as_ref()) {
                    if let Ok(ctx) = MetalContext::get() {
                        if let DTypeStorage::ResidualPacked(cfg) = b_packed.dtype().storage {
                            let residuals =
                                match b_packed.provenance() {
                                    QuantProvenance::WithResiduals {
                                        outlier_count,
                                        outlier_indices_offset,
                                        outlier_values_offset,
                                        backup1_bpw,
                                        backup1_codes_offset,
                                        backup1_scale_offset,
                                        backup2_bpw,
                                        backup2_codes_offset,
                                        backup2_scale_offset,
                                        ..
                                    } => (
                                        outlier_count,
                                        outlier_indices_offset,
                                        outlier_values_offset,
                                        backup1_bpw,
                                        backup1_codes_offset,
                                        backup1_scale_offset,
                                        backup2_bpw,
                                        backup2_codes_offset,
                                        backup2_scale_offset,
                                    ),
                                    _ => return Err(Error::Unimplemented(
                                        "Metal ResidualPacked requires WithResiduals provenance"
                                            .into(),
                                    )),
                                };
                            if cfg.bpw == 0 || cfg.bpw > 8 || k == 0 || n == 0 {
                                return Err(Error::Shape(
                                    "invalid ResidualPacked dimensions or bitwidth".into(),
                                ));
                            }
                            let row_stride = ((k * cfg.bpw as usize).div_ceil(8) + 255) / 256 * 256;
                            let bytes = unsafe {
                                std::slice::from_raw_parts(
                                    b_buf.contents().as_ptr() as *const u8,
                                    b_buf.length() as usize,
                                )
                            };
                            let decode_scales = |offset: usize| -> Vec<f32> {
                                if offset == 0 {
                                    vec![1.0; n]
                                } else {
                                    (0..n)
                                        .map(|i| {
                                            bytes.get(offset + i).copied().unwrap_or(255) as f32
                                                / 255.0
                                        })
                                        .collect()
                                }
                            };
                            let (
                                outlier_count,
                                oi_off,
                                ov_off,
                                b1,
                                b1_off,
                                b1_scale,
                                b2,
                                b2_off,
                                b2_scale,
                            ) = residuals;
                            let mut scales = vec![1.0f32; n];
                            scales[..b_scales.len().min(n)]
                                .copy_from_slice(&b_scales[..b_scales.len().min(n)]);
                            scales.extend(decode_scales(b1_scale));
                            scales.extend(decode_scales(b2_scale));
                            let mut indices = Vec::<u32>::with_capacity(outlier_count);
                            let mut values = Vec::<f32>::with_capacity(outlier_count);
                            for i in 0..outlier_count {
                                let p = oi_off + i * 6;
                                let q = ov_off + i * 6;
                                if p + 4 > bytes.len() || q + 2 > bytes.len() {
                                    return Err(Error::Backend(
                                        "ResidualPacked outlier region exceeds Metal buffer".into(),
                                    ));
                                }
                                indices
                                    .push(u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()));
                                let h = u16::from_le_bytes(bytes[q..q + 2].try_into().unwrap());
                                let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
                                let exp = ((h >> 10) & 0x1f) as i32;
                                let mant = (h & 0x3ff) as u32;
                                values.push(if exp == 0 {
                                    sign * (mant as f32) * 2.0f32.powi(-24)
                                } else {
                                    sign * (1.0 + mant as f32 / 1024.0) * 2.0f32.powi(exp - 25)
                                });
                            }
                            let make_buf = |ptr: std::ptr::NonNull<std::ffi::c_void>, len: usize| {
                                unsafe {
                                    ctx.device.newBufferWithBytes_length_options(
                                        ptr,
                                        len,
                                        MTLResourceOptions::StorageModeShared,
                                    )
                                }
                                .ok_or_else(|| {
                                        Error::from(MetalError::AllocationFailed(
                                            "ResidualPacked auxiliary buffer allocation failed"
                                                .into(),
                                        ))
                                    })
                            };
                            let scales_buf = make_buf(mtl_bytes(scales.as_ptr()), scales.len() * 4)?;
                            let idx_buf =
                                make_buf(mtl_bytes(indices.as_ptr()), indices.len().max(1) * 4)?;
                            let val_buf =
                                make_buf(mtl_bytes(values.as_ptr()), values.len().max(1) * 4)?;
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_buf = out_storage
                                .as_any()
                                .downcast_ref::<MetalStorage>()
                                .unwrap()
                                .buffer
                                .as_ref()
                                .unwrap();
                            let cmd = self.get_or_create_command_buffer()?;
                            let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            enc.setComputePipelineState(&ctx.pipelines.residualpacked_matmul);
                            let bound_buffers = [
                                Some(a_buf),
                                Some(b_buf),
                                Some(&scales_buf),
                                Some(&idx_buf),
                                Some(&val_buf),
                                Some(out_buf),
                            ];
                            for (idx, buf) in bound_buffers.iter().enumerate() {
                                unsafe {
                                    enc.setBuffer_offset_atIndex(buf.map(|v| &**v), 0, idx);
                                }
                            }
                            let vals = [
                                m as i32,
                                n as i32,
                                k as i32,
                                cfg.bpw as i32,
                                row_stride as i32,
                                0,
                                b1 as i32,
                                b1_off as i32,
                                b1_scale as i32,
                                b2 as i32,
                                b2_off as i32,
                                b2_scale as i32,
                                outlier_count as i32,
                            ];
                            unsafe {
                                for (i, v) in vals.iter().enumerate() {
                                    enc.setBytes_length_atIndex(mtl_bytes(v), 4, 6 + i);
                                }
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size((n + 15) / 16, (m + 15) / 16, 1),
                                mtl_size(16, 16, 1),
                            );
                            enc.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd,
                                }),
                            ));
                        }
                        // Q4_K fast-path
                        if let DTypeStorage::KQuant(KQuantScheme::Q4K) = b_packed.dtype().storage {
                            if k >= 256 && k % 256 == 0 {
                                let out_storage = self.zeros(out_shape, DType::F32)?;
                                let out_s =
                                    out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                                let out_buf = out_s.buffer.as_ref().unwrap();

                                let cmd_buffer = self.get_or_create_command_buffer()?;
                                let encoder =
                                    cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                        Error::from(MetalError::Ffi(
                                            "Failed to create compute encoder".into(),
                                        ))
                                    })?;

                                encoder
                                    .setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_q4k);
                                unsafe {
                                    encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                    encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                    encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                                }

                                let m_val = m as i32;
                                let n_val = n as i32;
                                let k_val = k as i32;
                                unsafe {
                                    encoder.setBytes_length_atIndex(
                                        mtl_bytes(&m_val),
                                        4,
                                        3,
                                    );
                                    encoder.setBytes_length_atIndex(
                                        mtl_bytes(&n_val),
                                        4,
                                        4,
                                    );
                                    encoder.setBytes_length_atIndex(
                                        mtl_bytes(&k_val),
                                        4,
                                        5,
                                    );
                                }

                                let threads_per_group = mtl_size(16, 16, 1);
                                let groups =
                                    mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                    groups,
                                    threads_per_group,
                                );
                                encoder.endEncoding();

                                return Ok((
                                    out_storage,
                                    Box::new(MetalHandle {
                                        command_buffer: cmd_buffer,
                                    }),
                                ));
                            }
                        }

                        // FP8 fast-path
                        if let DTypeStorage::FloatPack(FloatPackScheme::Fp8) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();

                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;

                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_fp8);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }

                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    3,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    5,
                                );
                            }

                            let threads_per_group = mtl_size(16, 16, 1);
                            let groups =
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                groups,
                                threads_per_group,
                            );
                            encoder.endEncoding();

                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        // MXFP4 fast-path — fused dequant+INT8 GEMM via simdgroup_matrix
                        if let DTypeStorage::FloatPack(FloatPackScheme::MxFp4) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();

                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;

                            encoder
                                .setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_mxfp4);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }

                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    5,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    6,
                                );
                            }

                            // 16×16 threadgroup = 256 threads, matching CUDA block size.
                            let threads_per_group = mtl_size(16, 16, 1);
                            let groups =
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                groups,
                                threads_per_group,
                            );
                            encoder.endEncoding();

                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::FloatPack(FloatPackScheme::MxFp8) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_mxfp8);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::FloatPack(FloatPackScheme::NvFp4) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_nvfp4);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::FloatPack(FloatPackScheme::NutFp4) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_nutfp4);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::GroupInt(cfg) = b_packed.dtype().storage {
                            let blob_bytes = b_buf.length();
                            let (qw_off, qz_off, sc_off, gi_off, has_g_idx) =
                                grim_quant::gptq_segment_offsets(
                                    cfg.bits,
                                    cfg.group_size,
                                    k,
                                    n,
                                    blob_bytes,
                                )?;
                            let vpw: i32 = match cfg.bits {
                                2 => 16,
                                4 => 8,
                                _ => 1,
                            };
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.gptq_gemm);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            let bits_val = cfg.bits as i32;
                            let gs_val = cfg.group_size as i32;
                            let hg_val = i32::from(has_g_idx);
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                                encoder.setBytes_length_atIndex(mtl_bytes(&bits_val), 4, 6);
                                encoder.setBytes_length_atIndex(mtl_bytes(&gs_val), 4, 7);
                                encoder.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                                encoder.setBytes_length_atIndex(mtl_bytes(&hg_val), 4, 9);
                                encoder.setBytes_length_atIndex(mtl_bytes(&qw_off), 8, 10);
                                encoder.setBytes_length_atIndex(mtl_bytes(&qz_off), 8, 11);
                                encoder.setBytes_length_atIndex(mtl_bytes(&sc_off), 8, 12);
                                encoder.setBytes_length_atIndex(mtl_bytes(&gi_off), 8, 13);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::Awq(cfg) = b_packed.dtype().storage {
                            let (qw_off, qz_off, sc_off) = grim_quant::awq_segment_offsets(
                                cfg.bits,
                                cfg.group_size,
                                k,
                                n,
                            )?;
                            let vpw: i32 = match cfg.bits {
                                2 => 16,
                                4 => 8,
                                _ => 1,
                            };
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.awq_gemm);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            let bits_val = cfg.bits as i32;
                            let gs_val = cfg.group_size as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                                encoder.setBytes_length_atIndex(mtl_bytes(&bits_val), 4, 6);
                                encoder.setBytes_length_atIndex(mtl_bytes(&gs_val), 4, 7);
                                encoder.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                                encoder.setBytes_length_atIndex(mtl_bytes(&qw_off), 8, 9);
                                encoder.setBytes_length_atIndex(mtl_bytes(&qz_off), 8, 10);
                                encoder.setBytes_length_atIndex(mtl_bytes(&sc_off), 8, 11);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::W4A16(cfg) = b_packed.dtype().storage {
                            // Blob: u32 code words [k/8, n] followed by f32
                            // group scales [ceil(k/group), n], no prefixes.
                            let codes_bytes = (k / 8) * n * 4;
                            let sc_off = codes_bytes;
                            let group_size = cfg.group_size;
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.marlin_gemm);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), sc_off, 2);
                            }
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 3);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            let gs_val = group_size as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 5);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 6);
                                encoder.setBytes_length_atIndex(mtl_bytes(&gs_val), 4, 7);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::KQuant(KQuantScheme::IQ4NL) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq4nl);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) =
                            b_packed.dtype().storage
                        {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq4xs);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(mtl_bytes(&m_val), 4, 3);
                                encoder.setBytes_length_atIndex(mtl_bytes(&n_val), 4, 4);
                                encoder.setBytes_length_atIndex(mtl_bytes(&k_val), 4, 5);
                            }
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                                mtl_size(16, 16, 1),
                            );
                            encoder.endEncoding();
                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        // Q8_0 scaled-quantized fallback (k >= 32, k % 32 == 0).
                        // Gate on the storage scheme: IQ/MX formats have their
                        // own dequant branches below and must not be decoded as
                        // int8 with a bogus scale.
                        if k >= 32
                            && k % 32 == 0
                            && matches!(
                                b_packed.dtype().storage,
                                DTypeStorage::KQuant(KQuantScheme::Q80)
                            )
                        {
                            // Pad / truncate scales to exactly n * (k/32) entries.
                            let blocks_per_col = k / 32;
                            let scales_len = n * blocks_per_col;
                            let mut scales_f32 = vec![1.0f32; scales_len];
                            let copy_len = b_scales.len().min(scales_len);
                            scales_f32[..copy_len].copy_from_slice(&b_scales[..copy_len]);

                            let scales_buf = unsafe {
                                ctx.device.newBufferWithBytes_length_options(
                                    mtl_bytes(scales_f32.as_ptr()),
                                    scales_f32.len() * 4,
                                    MTLResourceOptions::StorageModeShared,
                                )
                            }
                            .ok_or_else(|| {
                                    Error::from(MetalError::AllocationFailed(
                                        "Failed to allocate scales buffer".into(),
                                    ))
                                })?;

                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s =
                                out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();

                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi(
                                    "Failed to create compute encoder".into(),
                                ))
                            })?;

                            encoder.setComputePipelineState(&ctx.pipelines.quantized_matmul);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(&scales_buf), 0, 2);
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 3);
                            }

                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    5,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    6,
                                );
                            }

                            // 16×16 threadgroup = 256 threads, matching CUDA block size.
                            let threads_per_group = mtl_size(16, 16, 1);
                            let groups =
                                mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                groups,
                                threads_per_group,
                            );
                            encoder.endEncoding();

                            return Ok((
                                out_storage,
                                Box::new(MetalHandle {
                                    command_buffer: cmd_buffer,
                                }),
                            ));
                        }

                        // IQ2/IQ3 fused dequant + GEMM fast-paths
                        if let DTypeStorage::KQuant(KQuantScheme::IQ2XXS) = b_packed.dtype().storage {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq2xxs);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 2);
                            }
                            let grid_buf = ctx
                                .cached_table(
                                    "iq2xxs_grid",
                                    table_bytes(&grim_quant::iq_tables::IQ2XXS_GRID),
                                )
                                .map_err(Error::from)?;
                            let signs_buf = ctx
                                .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                                .map_err(Error::from)?;
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                                encoder.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    3,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    5,
                                );
                            }
                            let threads = mtl_size(16, 16, 1);
                            let groups = mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                            encoder.endEncoding();
                            return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd_buffer })));
                        }

                        if let DTypeStorage::KQuant(KQuantScheme::IQ2XS) = b_packed.dtype().storage {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq2xs);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 2);
                            }
                            let grid_buf = ctx
                                .cached_table(
                                    "iq2xs_grid",
                                    table_bytes(&grim_quant::iq_tables::IQ2XS_GRID),
                                )
                                .map_err(Error::from)?;
                            let signs_buf = ctx
                                .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                                .map_err(Error::from)?;
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                                encoder.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    3,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    5,
                                );
                            }
                            let threads = mtl_size(16, 16, 1);
                            let groups = mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                            encoder.endEncoding();
                            return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd_buffer })));
                        }

                        if let DTypeStorage::KQuant(KQuantScheme::IQ2S) = b_packed.dtype().storage {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq2s);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 2);
                            }
                            let grid_buf = ctx
                                .cached_table(
                                    "iq2s_grid",
                                    table_bytes(&grim_quant::iq_tables::IQ2S_GRID),
                                )
                                .map_err(Error::from)?;
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    3,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    5,
                                );
                            }
                            let threads = mtl_size(16, 16, 1);
                            let groups = mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                            encoder.endEncoding();
                            return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd_buffer })));
                        }

                        if let DTypeStorage::KQuant(KQuantScheme::IQ3XXS) = b_packed.dtype().storage {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq3xxs);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 2);
                            }
                            let grid_buf = ctx
                                .cached_table(
                                    "iq3xxs_grid",
                                    table_bytes(&grim_quant::iq_tables::IQ3XXS_GRID),
                                )
                                .map_err(Error::from)?;
                            let signs_buf = ctx
                                .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                                .map_err(Error::from)?;
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                                encoder.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    3,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    5,
                                );
                            }
                            let threads = mtl_size(16, 16, 1);
                            let groups = mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                            encoder.endEncoding();
                            return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd_buffer })));
                        }

                        if let DTypeStorage::KQuant(KQuantScheme::IQ3S) = b_packed.dtype().storage {
                            let out_storage = self.zeros(out_shape, DType::F32)?;
                            let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                            let out_buf = out_s.buffer.as_ref().unwrap();
                            let cmd_buffer = self.get_or_create_command_buffer()?;
                            let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                            })?;
                            encoder.setComputePipelineState(&ctx.pipelines.fused_dequant_gemm_iq3s);
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 0);
                                encoder.setBuffer_offset_atIndex(Some(a_buf), 0, 1);
                                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 2);
                            }
                            let grid_buf = ctx
                                .cached_table(
                                    "iq3s_grid",
                                    table_bytes(&grim_quant::iq_tables::IQ3S_GRID),
                                )
                                .map_err(Error::from)?;
                            unsafe {
                                encoder.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                            }
                            let m_val = m as i32;
                            let n_val = n as i32;
                            let k_val = k as i32;
                            unsafe {
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&m_val),
                                    4,
                                    3,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&n_val),
                                    4,
                                    4,
                                );
                                encoder.setBytes_length_atIndex(
                                    mtl_bytes(&k_val),
                                    4,
                                    5,
                                );
                            }
                            let threads = mtl_size(16, 16, 1);
                            let groups = mtl_size(((n + 15) / 16) as u64, ((m + 15) / 16) as u64, 1);
                            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
                            encoder.endEncoding();
                            return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd_buffer })));
                        }

                    }
                }
            }
        }
        // --- end GPU fast-path ---------------------------------------------------

        // CPU fallback: dequant b and compute matmul on host.
        tracing::warn!("Metal quantized_matmul: falling back to CPU execution");
        let a_vec = a.to_cpu_vec_f32()?;
        let mut b_dequant = vec![0.0f32; k * n];
        let blocks_per_col = k / 32;

        #[cfg(target_vendor = "apple")]
        let b_bytes = if let Some(m_s) = b_packed.as_any().downcast_ref::<MetalStorage>() {
            if let Some(ref buf) = m_s.buffer {
                let ptr = buf.contents().as_ptr() as *const u8;
                let len = m_s.shape.elem_count();
                unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
            } else if let Some(ref d) = m_s.data {
                d.lock().unwrap_or_else(|e| e.into_inner()).clone()
            } else {
                vec![0u8; k * n]
            }
        } else {
            vec![0u8; k * n]
        };

        #[cfg(not(target_vendor = "apple"))]
        let b_bytes = if let Some(m_s) = b_packed.as_any().downcast_ref::<MetalStorage>() {
            m_s.data.lock().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            vec![0u8; k * n]
        };

        for col in 0..n {
            for block in 0..blocks_per_col {
                let scale_idx = col * blocks_per_col + block;
                let scale = if scale_idx < b_scales.len() {
                    b_scales[scale_idx]
                } else {
                    1.0f32
                };
                for i in 0..32 {
                    let byte_offset = (col * blocks_per_col + block) * 32 + i;
                    let byte_val = if byte_offset < b_bytes.len() {
                        b_bytes[byte_offset]
                    } else {
                        128u8
                    };
                    let q_val = (byte_val as i16 - 128) as f32 / 127.0f32;
                    let r = block * 32 + i;
                    if r < k {
                        b_dequant[r * n + col] = q_val * scale;
                    }
                }
            }
        }

        let mut c_vec = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a_vec[row * k + p] * b_dequant[p * n + col];
                }
                c_vec[row * n + col] = sum;
            }
        }

        let out_storage = self.from_cpu(&c_vec, out_shape, a.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn quantized_matmul_backward_dx(
        &self,
        dy: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        b_scales: &[f32],
        default_bpw: u8,
        m: usize,
        n: usize,
        k: usize,
        out_shape: &Shape,
        residuals: Option<&grim_tensor::QuantizedMatmulBackwardResiduals>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
#[cfg(target_vendor = "apple")]
        {
        if let DTypeStorage::FloatPack(FloatPackScheme::MxFp8) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward mxfp8: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_mxfp8);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::Q4K) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward q4k: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_q4k);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::FloatPack(FloatPackScheme::Fp8) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward fp8: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_fp8);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4NL) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4nl: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4nl);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ2XXS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq2xxs);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq2xxs_grid",
                            table_bytes(&grim_quant::iq_tables::IQ2XXS_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ2XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq2xs);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq2xs_grid",
                            table_bytes(&grim_quant::iq_tables::IQ2XS_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ2S) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq2s);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq2s_grid",
                            table_bytes(&grim_quant::iq_tables::IQ2S_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ3XXS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq3xxs);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq3xxs_grid",
                            table_bytes(&grim_quant::iq_tables::IQ3XXS_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ3S) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq3s);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq3s_grid",
                            table_bytes(&grim_quant::iq_tables::IQ3S_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::Awq(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let (qw_off, qz_off, sc_off) =
                        grim_quant::awq_segment_offsets(cfg.bits, cfg.group_size, k, n)?;
                    let vpw: i32 = match cfg.bits {
                        2 => 16,
                        4 => 8,
                        _ => 1,
                    };
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward awq: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.awq_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let bits_v = cfg.bits as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&bits_v), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                        enc.setBytes_length_atIndex(mtl_bytes(&qw_off), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&qz_off), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&sc_off), 4, 11);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::W4A16(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward marlin: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.marlin_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 6);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::FloatPack(FloatPackScheme::MxFp4) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_mxfp4);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq2s_grid",
                            table_bytes(&grim_quant::iq_tables::IQ2S_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::Awq(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let (qw_off, qz_off, sc_off) =
                        grim_quant::awq_segment_offsets(cfg.bits, cfg.group_size, k, n)?;
                    let vpw: i32 = match cfg.bits {
                        2 => 16,
                        4 => 8,
                        _ => 1,
                    };
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward awq: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.awq_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let bits_v = cfg.bits as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&bits_v), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                        enc.setBytes_length_atIndex(mtl_bytes(&qw_off), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&qz_off), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&sc_off), 4, 11);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::W4A16(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward marlin: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.marlin_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 6);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::FloatPack(FloatPackScheme::NvFp4) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_nvfp4);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq2s_grid",
                            table_bytes(&grim_quant::iq_tables::IQ2S_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::Awq(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let (qw_off, qz_off, sc_off) =
                        grim_quant::awq_segment_offsets(cfg.bits, cfg.group_size, k, n)?;
                    let vpw: i32 = match cfg.bits {
                        2 => 16,
                        4 => 8,
                        _ => 1,
                    };
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward awq: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.awq_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let bits_v = cfg.bits as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&bits_v), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                        enc.setBytes_length_atIndex(mtl_bytes(&qw_off), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&qz_off), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&sc_off), 4, 11);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::W4A16(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward marlin: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.marlin_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 6);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::FloatPack(FloatPackScheme::NutFp4) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq2xxs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_nutfp4);
                    let metal_ctx = MetalContext::get().map_err(Error::from)?;
                    let grid_buf = metal_ctx
                        .cached_table(
                            "iq2s_grid",
                            table_bytes(&grim_quant::iq_tables::IQ2S_GRID),
                        )
                        .map_err(Error::from)?;
                    let signs_buf = metal_ctx
                        .cached_table("iq2_signs", &grim_quant::iq_tables::KSIGNS_IQ2XS)
                        .map_err(Error::from)?;
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&grid_buf), 0, 6);
                        enc.setBuffer_offset_atIndex(Some(&signs_buf), 0, 7);
                    }
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::KQuant(KQuantScheme::IQ4XS) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward iq4xs: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.fused_dequant_backward_gemm_iq4xs);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let (m_v, n_v, k_v) = (m as i32, n as i32, k as i32);
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::Awq(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let (qw_off, qz_off, sc_off) =
                        grim_quant::awq_segment_offsets(cfg.bits, cfg.group_size, k, n)?;
                    let vpw: i32 = match cfg.bits {
                        2 => 16,
                        4 => 8,
                        _ => 1,
                    };
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward awq: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.awq_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let bits_v = cfg.bits as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&bits_v), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                        enc.setBytes_length_atIndex(mtl_bytes(&qw_off), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&qz_off), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&sc_off), 4, 11);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        if let DTypeStorage::W4A16(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward marlin: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.marlin_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let gs_v = cfg.group_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 6);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        }
        #[cfg(target_vendor = "apple")]
        {
        if let DTypeStorage::GroupInt(cfg) = b_packed.dtype().storage {
            if let Some(ref inner) = self.inner {
                let dy_b = dy.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let b_b = b_packed.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(dy_b), Some(b_b)) = (dy_b, b_b) {
                    let blob_bytes = b_buf_len(b_b);
                    let (qw_off, qz_off, sc_off, gi_off, has_g_idx) =
                        grim_quant::gptq_segment_offsets(cfg.bits, cfg.group_size, k, n, blob_bytes)?;
                    let vpw: i32 = match cfg.bits {
                        2 => 16,
                        4 => 8,
                        3 => 0,
                        _ => 1,
                    };
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("backward gptq: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.gptq_backward_gemm);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(dy_b), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(b_b), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let m_v = m as i32;
                    let n_v = n as i32;
                    let k_v = k as i32;
                    let bits_v = cfg.bits as i32;
                    let gs_v = cfg.group_size as i32;
                    let hg_v = i32::from(has_g_idx);
                    let diag_v: i32 = i32::from(std::env::var_os("GRIM_GPTQ_DIAG").is_some());
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&m_v), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&n_v), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&k_v), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&bits_v), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&gs_v), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&vpw), 4, 8);
                        enc.setBytes_length_atIndex(mtl_bytes(&hg_v), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&qw_off), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&qz_off), 4, 11);
                        enc.setBytes_length_atIndex(mtl_bytes(&sc_off), 4, 12);
                        enc.setBytes_length_atIndex(mtl_bytes(&gi_off), 4, 13);
                        enc.setBytes_length_atIndex(mtl_bytes(&diag_v), 4, 14);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(k as u64, m as u64, 1),
                        mtl_size(16, 16, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }

        }

        // Basic validation - only Q8_0 (8-bit) supported, requires k >= 32 and block-aligned
        if default_bpw != 8 || k < 32 || k % 32 != 0 {
            return Err(Error::Unimplemented(
                "Metal Q8_0 backward supports only 8-bit block-aligned tensors".into(),
            ));
        }

        // For residuals (outliers, backup layers), fall back to CPU
        // This matches ROCm behavior where residuals cause a fallback path
        if let Some(res) = residuals {
            if res.outlier_count > 0 || res.backup1_bpw > 0 || res.backup2_bpw > 0 {
                let dy_vec = dy.to_cpu_vec_f32()?;
                let b_bytes = b_packed.to_cpu_vec_f32()?;
                let mut dx = vec![0.0f32; m * k];
                let blocks_per_col = k / 32;

                for row in 0..m {
                    for ki in 0..k {
                        let block = ki / 32;
                        let in_block = ki % 32;
                        let mut sum = 0.0f32;
                        for col in 0..n {
                            let idx = (col * blocks_per_col + block) * 32 + in_block;
                            let q = b_bytes.get(idx).copied().unwrap_or(0.0);
                            let scale = b_scales
                                .get(col * blocks_per_col + block)
                                .copied()
                                .unwrap_or(1.0);
                            sum += dy_vec[row * n + col] * q * scale;
                        }
                        dx[row * k + ki] = sum;
                    }
                }
                return Ok((
                    self.from_cpu(&dx, out_shape, DType::F32)?,
                    self.make_metal_handle()?,
                ));
            }
        }

        // Apple Metal GPU fast-path
        #[cfg(target_vendor = "apple")]
        if let Some(ref inner) = self.inner {
            let dy_s = dy.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                Error::Backend("Metal Q8_0 backward dy is not MetalStorage".into())
            })?;
            let b_s = b_packed
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| {
                    Error::Backend("Metal Q8_0 backward b is not MetalStorage".into())
                })?;

            let dy_buf = dy_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("Metal Q8_0 backward dy has no GPU buffer".into()))?;
            let b_buf = b_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("Metal Q8_0 backward b has no GPU buffer".into()))?;

            let ctx = MetalContext::get()?;
            let scale_count = n * (k / 32);
            let mut scales = vec![1.0f32; scale_count];
            let copy_len = b_scales.len().min(scale_count);
            scales[..copy_len].copy_from_slice(&b_scales[..copy_len]);

            let scales_buf = unsafe {
                ctx.device.newBufferWithBytes_length_options(
                    mtl_bytes(scales.as_ptr()),
                    scales.len() * 4,
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or_else(|| {
                Error::from(MetalError::Ffi(
                    "Failed to allocate Q8_0 scale buffer".into(),
                ))
            })?;

            let dx_storage = self.zeros(out_shape, DType::F32)?;
            let dx_s = dx_storage
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("dx_storage is not MetalStorage".into()))?;
            let dx_buf = dx_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("dx storage has no GPU buffer".into()))?;

            let cmd = self.get_or_create_command_buffer()?;
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
            })?;

            encoder.setComputePipelineState(&inner.pipelines.quantized_matmul_backward);
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(dy_buf), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(b_buf), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(&scales_buf), 0, 2);
                encoder.setBuffer_offset_atIndex(Some(dx_buf), 0, 3);
            }

            let m_i = m as i32;
            let n_i = n as i32;
            let k_i = k as i32;
            unsafe {
                encoder.setBytes_length_atIndex(
                    mtl_bytes(&m_i),
                    4,
                    4,
                );
                encoder.setBytes_length_atIndex(
                    mtl_bytes(&n_i),
                    4,
                    5,
                );
                encoder.setBytes_length_atIndex(
                    mtl_bytes(&k_i),
                    4,
                    6,
                );
            }

            // Grid: (k/16) threadgroups in x, (m/16) in y, 1 in z
            // Each thread Computes dx[row, k_idx] for row < m, k_idx < k
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(((k + 15) / 16) as u64, ((m + 15) / 16) as u64, 1),
                mtl_size(16, 16, 1),
            );
            encoder.endEncoding();

            return Ok((
                dx_storage,
                Box::new(MetalHandle {
                    command_buffer: cmd,
                }),
            ));
        }

        // Non-Apple fallback to CPU
        // CPU fallback implementation for quantized matmul backward
        let dy_vec = dy.to_cpu_vec_f32()?;
        let b_bytes = b_packed.to_cpu_vec_f32()?;
        let mut dx = vec![0.0f32; m * k];
        let blocks_per_col = k / 32;

        for row in 0..m {
            for ki in 0..k {
                let block = ki / 32;
                let in_block = ki % 32;
                let mut sum = 0.0f32;
                for col in 0..n {
                    let idx = (col * blocks_per_col + block) * 32 + in_block;
                    let q = b_bytes.get(idx).copied().unwrap_or(0.0);
                    let scale = b_scales
                        .get(col * blocks_per_col + block)
                        .copied()
                        .unwrap_or(1.0);
                    sum += dy_vec[row * n + col] * q * scale;
                }
                dx[row * k + ki] = sum;
            }
        }
        Ok((
            self.from_cpu(&dx, out_shape, DType::F32)?,
            self.make_metal_handle()?,
        ))
    }
}

impl MetalDevice {
    pub fn silu_mul_quant_q8_0(
        &self,
        x: &dyn BackendStorage,
        gate: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let gb = gate.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(xb), Some(gb)) = (xb, gb) {
                    let total = out_shape.elem_count();
                    let n_blocks = (total + 31) / 32;
                    let out_dtype = DType {
                        arith: ArithType::F32,
                        storage: DTypeStorage::KQuant(KQuantScheme::Q80),
                    };
                    let out_storage = self.zeros(&Shape::new(vec![n_blocks * 34]), out_dtype)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("silu_mul_quant_q8_0: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.silu_mul_quant_q8_0);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let total_val = total as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&total_val), 4, 3);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(n_blocks as u64, 1, 1),
                        mtl_size(32, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "silu_mul_quant_q8_0 not implemented for this backend".into(),
        ))
    }
}

#[cfg(target_vendor = "apple")]
fn b_buf_len(buf: &objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>) -> usize {
    buf.length()
}
