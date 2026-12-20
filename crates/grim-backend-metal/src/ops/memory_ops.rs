//! memory_ops ops for MetalDevice — moved verbatim from lib.rs.

#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::Result;
use grim_tensor::{BackendStorage, MemoryOps, Shape};

#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLBuffer, MTLDevice};

use crate::*;

impl MemoryOps for MetalDevice {
    fn from_cpu_bytes(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                use objc2_metal::MTLResourceOptions;
                let buffer = inner
                    .device
                    .newBufferWithLength_options(
                        data.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or_else(|| {
                        Error::from(MetalError::AllocationFailed(
                            "Failed to allocate Metal buffer".into(),
                        ))
                    })?;

                let contents = buffer.contents();
                // SAFETY: `data.len()` bytes were allocated in `buffer`, and
                // `contents` points to its writable storage.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        contents.as_ptr() as *mut u8,
                        data.len(),
                    );
                }

                return Ok(Box::new(MetalStorage {
                    buffer: Some(buffer),
                    data: None,
                    shape: shape.clone(),
                    dtype,
                    provenance: QuantProvenance::GrimNative,
                }));
            }
        }
        #[cfg(target_vendor = "apple")]
        {
            Ok(Box::new(MetalStorage {
                buffer: None,
                data: Some(std::sync::Mutex::new(data.to_vec())),
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
            }))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Ok(Box::new(MetalStorage {
                data: std::sync::Mutex::new(data.to_vec()),
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
            }))
        }
    }

    fn gather_rows_into(
        &self,
        dst: &dyn BackendStorage,
        dst_row_off: usize,
        src: &dyn BackendStorage,
        rows: &[u32],
        row_elems: usize,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        if row_elems == 0 {
            return Err(Error::Shape(
                "gather_rows_into: row_elems must be non-zero".into(),
            ));
        }
        let src_rows = src.shape().dims().first().copied().unwrap_or(0);
        let dst_rows = dst.shape().dims().first().copied().unwrap_or(0);
        if dst_row_off + rows.len() > dst_rows {
            return Err(Error::Shape(format!(
                "gather_rows_into: {} rows at offset {dst_row_off} overflow dst ({dst_rows} rows)",
                rows.len()
            )));
        }
        for &r in rows {
            if r as usize >= src_rows {
                return Err(Error::Shape(format!(
                    "gather_rows_into: source row {r} out of range (src has {src_rows} rows)"
                )));
            }
        }
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let sb = src
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let db = dst
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                if let (Some(sb), Some(db)) = (sb, db) {
                    let row_bytes = row_elems * dtype_byte_size(&src.dtype())?;
                    let idx_bytes: Vec<u8> =
                        rows.iter().flat_map(|r| r.to_le_bytes()).collect();
                    let idx = self.from_cpu_bytes(
                        &idx_bytes,
                        &Shape::new(vec![rows.len()]),
                        DType {
                            arith: ArithType::U32,
                            storage: DTypeStorage::Native,
                        },
                    )?;
                    let ib = idx
                        .as_any()
                        .downcast_ref::<MetalStorage>()
                        .unwrap()
                        .buffer
                        .as_ref()
                        .unwrap();
                    let total_bytes = rows.len() * row_bytes;
                    let dst_off = dst_row_off * row_bytes;
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("gather_rows: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.gather_rows);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(sb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(ib), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(db), 0, 2);
                    }
                    let rb = row_bytes as i32;
                    let dbo = dst_off as i32;
                    let tb = total_bytes as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&rb), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&dbo), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&tb), 4, 5);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total_bytes as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    // No compute handle is returned, so finish the work here.
                    cmd.commit();
                    cmd.waitUntilCompleted();
                    return Ok(());
                }
            }
        }
        for (i, &r) in rows.iter().enumerate() {
            self.copy_slice_range(
                dst,
                (dst_row_off + i) * row_elems,
                src,
                (r as usize) * row_elems,
                row_elems,
            )?;
        }
        Ok(())
    }
}

impl MetalDevice {
    /// Scatter K/V into the pre-shuffled paged KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn reshape_and_cache_preshuffled(
        &self,
        key: &dyn BackendStorage,
        value: &dyn BackendStorage,
        k_cache: &dyn BackendStorage,
        v_cache: &dyn BackendStorage,
        slot_mapping: &dyn BackendStorage,
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        block_size: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let kb = key.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let vb = value.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let kcb = k_cache.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let vcb = v_cache.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let smb = slot_mapping.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(kb), Some(vb), Some(kcb), Some(vcb), Some(smb)) = (kb, vb, kcb, vcb, smb) {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("reshape_and_cache_preshuffled: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.reshape_cache_preshuffled);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(kb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(kcb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(vcb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(smb), 0, 4);
                    }
                    let nh = num_heads as i32;
                    let hd = head_dim as i32;
                    let bs = block_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&nh), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&hd), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&bs), 4, 7);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_tokens as u64, num_heads as u64, 1),
                        mtl_size(head_dim as u64, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle { command_buffer: cmd }));
                }
            }
        }
        Err(Error::Unimplemented(
            "reshape_and_cache_preshuffled not implemented for this backend".into(),
        ))
    }
}
