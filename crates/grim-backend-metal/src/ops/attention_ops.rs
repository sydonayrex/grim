//! attention_ops ops for MetalDevice — moved verbatim from lib.rs.

use grim_tensor::backend::ComputeHandle;
#[allow(unused_imports)]
use grim_tensor::dtype::{
    DType, FloatPackScheme, KQuantScheme, QuantFormat, QuantProvenance, Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{AttentionOps, BackendStorage, CoreTensorOps, Shape};

#[cfg(target_vendor = "apple")]
use objc2::rc::Retained;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

use crate::*;

impl AttentionOps for MetalDevice {
    fn kv_dequant_attention(
        &self,
        q: &dyn BackendStorage,
        k_tensor: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_tensor: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        quant_bits: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if q.dtype().arith != ArithType::F32 {
                    return Err(Error::from(MetalError::UnsupportedDType(q.dtype())));
                }

                let q_s = q.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("kv_dequant_attention q is not MetalStorage".into())
                })?;
                let k_s = k_tensor
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .ok_or_else(|| {
                        Error::Backend("kv_dequant_attention k_tensor is not MetalStorage".into())
                    })?;
                let ks_s = k_scales
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .ok_or_else(|| {
                        Error::Backend("kv_dequant_attention k_scales is not MetalStorage".into())
                    })?;
                let v_s = v_tensor
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .ok_or_else(|| {
                        Error::Backend("kv_dequant_attention v_tensor is not MetalStorage".into())
                    })?;
                let vs_s = v_scales
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .ok_or_else(|| {
                        Error::Backend("kv_dequant_attention v_scales is not MetalStorage".into())
                    })?;

                let q_buf = q_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("q has no GPU buffer".into()))?;
                let k_buf = k_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("k_tensor has no GPU buffer".into()))?;
                let ks_buf = ks_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("k_scales has no GPU buffer".into()))?;
                let v_buf = v_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("v_tensor has no GPU buffer".into()))?;
                let vs_buf = vs_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("v_scales has no GPU buffer".into()))?;

                let out_dims = out_shape.dims();
                if out_dims.len() != 3 {
                    return Err(Error::Backend("kv_dequant_attention expects 3-D output shape [seq_len, num_heads, head_dim]".into()));
                }
                let seq_len = out_dims[0];
                let num_heads = out_dims[1];
                let head_dim = out_dims[2];

                let out_storage = self.zeros(out_shape, q.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                let out_buf = out_s.buffer.as_ref().unwrap();

                let cmd_buffer = self.get_or_create_command_buffer()?;
                let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                encoder.setComputePipelineState(&inner.pipelines.kv_dequant_attn);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(q_buf), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(k_buf), 0, 1);
                    encoder.setBuffer_offset_atIndex(Some(ks_buf), 0, 2);
                    encoder.setBuffer_offset_atIndex(Some(v_buf), 0, 3);
                    encoder.setBuffer_offset_atIndex(Some(vs_buf), 0, 4);
                    encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 5);
                }

                let num_heads_val = num_heads as i32;
                let num_kv_heads_val = num_kv_heads as i32;
                let head_dim_val = head_dim as i32;
                let seq_len_val = seq_len as i32;
                let kv_seq_len_val = kv_seq_len as i32;
                let cache_offset_val = cache_offset as i32;
                let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                let quant_bits_val = quant_bits as i32;

                unsafe {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&num_heads_val),
                        4,
                        6,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&num_kv_heads_val),
                        4,
                        7,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&head_dim_val),
                        4,
                        8,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&seq_len_val),
                        4,
                        9,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&kv_seq_len_val),
                        4,
                        10,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&cache_offset_val),
                        4,
                        11,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&inv_sqrt_d),
                        4,
                        12,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&quant_bits_val),
                        4,
                        13,
                    );
                }

                let threads_per_group = mtl_size(1, 1, 1);
                let groups = mtl_size(seq_len as u64, num_heads as u64, 1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads_per_group);
                encoder.endEncoding();

                Ok((
                    out_storage,
                    Box::new(MetalHandle {
                        command_buffer: cmd_buffer,
                    }),
                ))
            } else {
                Err(Error::Backend(
                    "Metal device inner is None (fallback mode)".into(),
                ))
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (
                q,
                k_tensor,
                k_scales,
                v_tensor,
                v_scales,
                num_kv_heads,
                kv_seq_len,
                cache_offset,
                quant_bits,
                out_shape,
            );
            Err(Error::Unimplemented(
                "kv_dequant_attention not supported on non-Apple platform".into(),
            ))
        }
    }

    fn qkv_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
        out_max: Option<&dyn BackendStorage>,
        out_sum: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.qkv_attention(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            out_max,
            out_sum,
        )
    }

    #[allow(unused_variables)] // params only used on the cfg-gated Apple path
    fn qkv_attention_whitecrow(
        &self,
        q: &dyn BackendStorage,
        k_arena: &dyn BackendStorage,
        v_arena: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kb = k_arena.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vb = v_arena.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(kb), Some(vb)) = (qb, kb, vb) {
                    let dims = out_shape.dims();
                    if dims.len() == 3 {
                        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("qkv_attention_whitecrow: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.qkv_attn_whitecrow);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(kb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(vb), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 3);
                        }
                        let abs_first = cache_offset as usize;
                        let window_lo = match window {
                            Some(w) => abs_first.saturating_sub(w.saturating_sub(1)),
                            None => 0,
                        };
                        let abs_i = cache_offset as i32;
                        let nh = num_heads as i32;
                        let nkv = num_kv_heads as i32;
                        let hd = head_dim as i32;
                        let sl = seq_len as i32;
                        let ksl = kv_seq_len as i32;
                        let wl = window_lo as i32;
                        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&nh), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&nkv), 4, 5);
                            enc.setBytes_length_atIndex(mtl_bytes(&hd), 4, 6);
                            enc.setBytes_length_atIndex(mtl_bytes(&sl), 4, 7);
                            enc.setBytes_length_atIndex(mtl_bytes(&ksl), 4, 8);
                            enc.setBytes_length_atIndex(mtl_bytes(&abs_i), 4, 9);
                            enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 10);
                            enc.setBytes_length_atIndex(mtl_bytes(&wl), 4, 11);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(seq_len as u64, num_heads as u64, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "qkv_attention_whitecrow not implemented for this backend".into(),
        ))
    }

    fn qkv_attention_paged_quant(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        max_blocks: usize,
        page_size: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
        quant_format: grim_tensor::PagedKvQuantFormat,
        k_scale: f32,
        v_scale: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if !matches!(
                quant_format,
                grim_tensor::PagedKvQuantFormat::Int8
                    | grim_tensor::PagedKvQuantFormat::Fp8E4M3
                    | grim_tensor::PagedKvQuantFormat::Fp8E5M2
                    | grim_tensor::PagedKvQuantFormat::Int4
                    | grim_tensor::PagedKvQuantFormat::Fp4E2M1
                    | grim_tensor::PagedKvQuantFormat::MxFp4
                    | grim_tensor::PagedKvQuantFormat::MxFp8
                    | grim_tensor::PagedKvQuantFormat::NvFp4
                    | grim_tensor::PagedKvQuantFormat::NutFp4
            ) {
                return Err(Error::Unimplemented(
                    format!("paged_quant format {quant_format:?} is not implemented on Metal").into(),
                ));
            }
            if let Some(ref inner) = self.inner {
                let dims = out_shape.dims();
                if dims.len() != 3 || cache_offset != 0 {
                    return Err(Error::from(MetalError::DataMismatch(
                        "paged_quant int8 expects [batch, heads, dim] with cache_offset 0".into(),
                    )));
                }
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let tb = block_tables.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kb = k_pages.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vb = v_pages.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(tb), Some(kb), Some(vb)) = (qb, tb, kb, vb) {
                    let (num_heads, head_dim) = (dims[1], dims[2]);
                    let slots = max_blocks * page_size * num_kv_heads;
                    let k_bytes: Vec<u8> = std::iter::repeat_n(k_scale, slots).flat_map(|s| s.to_le_bytes()).collect();
                    let v_bytes: Vec<u8> = std::iter::repeat_n(v_scale, slots).flat_map(|s| s.to_le_bytes()).collect();
                    let k_s = self.from_cpu_bytes(&k_bytes, &Shape::new(vec![slots]), DType::F32)?;
                    let v_s = self.from_cpu_bytes(&v_bytes, &Shape::new(vec![slots]), DType::F32)?;
                    let kb_s = k_s.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let vb_s = v_s.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("paged_quant: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.qkv_paged_dequant_attn);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(tb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(kb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(kb_s), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(vb), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(vb_s), 0, 5);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 6);
                    }
                    let vals = [
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        kv_seq_len as i32,
                        page_size as i32,
                    ];
                    for (i, val) in vals.iter().enumerate() {
                        unsafe { enc.setBytes_length_atIndex(mtl_bytes(val), 4, 7 + i); }
                    }
                    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                    let fmt = quant_format as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 12);
                        enc.setBytes_length_atIndex(mtl_bytes(&fmt), 4, 13);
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
            "qkv_attention_paged_quant not implemented for this backend".into(),
        ))
    }

    fn qkv_attention_paged(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        max_blocks: usize,
        page_size: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // The Metal `grim_qkv_attention_paged` kernel accepts a `window_lo` + `has_window` argument pair; SWA layers compute the lower bound host-side and the kernel masks below it.
        // No host fallback needed.

        #[cfg(target_vendor = "apple")]
        if let Some(ref inner) = self.inner {
            let dims = out_shape.dims();
            if dims.len() != 3 {
                return Err(Error::from(MetalError::DataMismatch(
                    "paged attention expects [batch, heads, dim]".into(),
                )));
            }
            let q_s = q
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("paged q is not MetalStorage".into()))?;
            if num_kv_heads == 0 || dims[1] % num_kv_heads != 0 {
                return Err(Error::from(MetalError::DataMismatch(
                    "paged attention requires num_heads divisible by num_kv_heads".into(),
                )));
            }
            let table_s = block_tables
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("paged block table is not MetalStorage".into()))?;
            let k_s = k_pages
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("paged k pages is not MetalStorage".into()))?;
            let v_s = v_pages
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("paged v pages is not MetalStorage".into()))?;
            let q_buf = q_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("q has no GPU buffer".into()))?;
            let table_buf = table_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("block table has no GPU buffer".into()))?;
            let k_buf = k_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("k pages has no GPU buffer".into()))?;
            let v_buf = v_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("v pages has no GPU buffer".into()))?;
            let out_storage = self.zeros(out_shape, DType::F32)?;
            let out_buf = out_storage
                .as_any()
                .downcast_ref::<MetalStorage>()
                .unwrap()
                .buffer
                .as_ref()
                .unwrap();
            let cmd = self.get_or_create_command_buffer()?;
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
            })?;
            encoder.setComputePipelineState(&inner.pipelines.qkv_paged_attn);
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(q_buf), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(k_buf), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(v_buf), 0, 2);
                encoder.setBuffer_offset_atIndex(Some(table_buf), 0, 3);
                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 4);
            }
            // SWA: window_lo = max(0, cache_offset - window + 1).
            let abs_first = cache_offset as usize;
            let window_lo_val: i32 = match window {
                Some(w) => abs_first.saturating_sub(w.saturating_sub(1)) as i32,
                None => 0,
            };
            let has_window_val: i32 = if window.is_some() { 1 } else { 0 };
            let vals = [
                dims[0] as i32,
                dims[1] as i32,
                dims[2] as i32,
                page_size as i32,
                max_blocks as i32,
                kv_seq_len as i32,
                num_kv_heads as i32,
                window_lo_val,
                has_window_val,
            ];
            unsafe {
                for (i, value) in vals.iter().enumerate() {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(value as *const i32),
                        4,
                        5 + i,
                    );
                }
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                mtl_size(dims[2] as u64, dims[1] as u64, dims[0] as u64),
                mtl_size(32, 1, 1),
            );
            encoder.endEncoding();
            return Ok((
                out_storage,
                Box::new(MetalHandle {
                    command_buffer: cmd,
                }),
            ));
        }
        Err(Error::Unimplemented(
            "Metal paged attention requires Apple Metal GPU support".into(),
        ))
    }

    #[allow(unused_variables)] // params only used on the cfg-gated Apple path
    fn tree_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        tree_parents: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let dims = out_shape.dims();
        if dims.len() != 4 {
            return Err(Error::from(MetalError::DataMismatch(
                "tree attention expects [batch, 1+gamma, heads, dim]".into(),
            )));
        }
        if num_kv_heads == 0 || dims[2] % num_kv_heads != 0 {
            return Err(Error::from(MetalError::DataMismatch(
                "tree attention requires num_heads divisible by num_kv_heads".into(),
            )));
        }
        #[cfg(target_vendor = "apple")]
        if let Some(ref inner) = self.inner {
            let q_s = q
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("tree q is not MetalStorage".into()))?;
            let k_s = k
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("tree k is not MetalStorage".into()))?;
            let v_s = v
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("tree v is not MetalStorage".into()))?;
            let p_s = tree_parents
                .as_any()
                .downcast_ref::<MetalStorage>()
                .ok_or_else(|| Error::Backend("tree parents is not MetalStorage".into()))?;
            let q_buf = q_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("q has no GPU buffer".into()))?;
            let k_buf = k_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("k has no GPU buffer".into()))?;
            let v_buf = v_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("v has no GPU buffer".into()))?;
            let p_buf = p_s
                .buffer
                .as_ref()
                .ok_or_else(|| Error::Backend("parents has no GPU buffer".into()))?;
            let out_storage = self.zeros(out_shape, DType::F32)?;
            let out_buf = out_storage
                .as_any()
                .downcast_ref::<MetalStorage>()
                .unwrap()
                .buffer
                .as_ref()
                .unwrap();
            let cmd = self.get_or_create_command_buffer()?;
            let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
            })?;
            encoder.setComputePipelineState(&inner.pipelines.tree_attn);
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(q_buf), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(k_buf), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(v_buf), 0, 2);
                encoder.setBuffer_offset_atIndex(Some(p_buf), 0, 3);
                encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 4);
            }
            let vals = [
                dims[0] as i32,
                dims[2] as i32,
                kv_seq_len as i32,
                dims[3] as i32,
                (dims[1] - 1) as i32,
                cache_offset as i32,
                num_kv_heads as i32,
            ];
            unsafe {
                for (i, value) in vals.iter().enumerate() {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(value as *const i32),
                        4,
                        5 + i,
                    );
                }
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                mtl_size(dims[3] as u64, (dims[1] * dims[2]) as u64, dims[0] as u64),
                mtl_size(256, 1, 1),
            );
            encoder.endEncoding();
            return Ok((
                out_storage,
                Box::new(MetalHandle {
                    command_buffer: cmd,
                }),
            ));
        }
        Err(Error::Unimplemented(
            "Metal tree attention requires Apple Metal GPU support".into(),
        ))
    }

    fn sage_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.qkv_attention(
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            out_shape,
            None,
            None,
        )
    }

    #[allow(clippy::needless_range_loop)]
    fn mla_absorbed_decode(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        _w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        _v_head_dim: usize,
        seq_len: usize,
        _w_uv_offset_words: usize,
        _w_uv_head_stride_words: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        // GPU fast path: online-softmax latent attention, one threadgroup per
        // head, writing straight into `out`.
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qa = q_absorbed
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let qr = q_rope
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let kv = kv_cache
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let ob = out
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                if let (Some(qa), Some(qr), Some(kv), Some(ob)) = (qa, qr, kv, ob) {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi(
                            "mla_absorbed_decode: encoder failed".into(),
                        ))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.mla_absorbed_decode);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qa), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(qr), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(kv), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 3);
                    }
                    let vals = [kv_lora_rank as i32, qk_rope_dim as i32, seq_len as i32];
                    for (i, val) in vals.iter().enumerate() {
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 4 + i);
                        }
                    }
                    let inv_sqrt_d = 1.0f32 / ((kv_lora_rank + qk_rope_dim) as f32).sqrt();
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 7);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_heads as u64, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle {
                        command_buffer: cmd,
                    }));
                }
            }
        }

        // CPU fallback: decode on the host and write into `out`.
        let q_abs_vec = q_absorbed.to_cpu_vec_f32()?;
        let q_rope_vec = q_rope.to_cpu_vec_f32()?;
        let kv_cache_vec = kv_cache.to_cpu_vec_f32()?;

        let d_total = kv_lora_rank + qk_rope_dim;
        let scale = 1.0f32 / (d_total as f32).sqrt();

        let mut scores = vec![0.0f32; seq_len];
        let mut out_acc = vec![0.0f32; num_heads * kv_lora_rank];

        for h in 0..num_heads {
            let q_abs_head = &q_abs_vec[h * kv_lora_rank..(h + 1) * kv_lora_rank];
            let q_rope_head = &q_rope_vec[h * qk_rope_dim..(h + 1) * qk_rope_dim];

            let mut max_score = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kv_slot = &kv_cache_vec[t * d_total..(t + 1) * d_total];
                let k_abs = &kv_slot[..kv_lora_rank];
                let k_rope = &kv_slot[kv_lora_rank..];

                let mut dot = 0.0f32;
                for i in 0..kv_lora_rank {
                    dot += q_abs_head[i] * k_abs[i];
                }
                for i in 0..qk_rope_dim {
                    dot += q_rope_head[i] * k_rope[i];
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for t in 0..seq_len {
                let p = (scores[t] - max_score).exp();
                scores[t] = p;
                sum_exp += p;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            let out_head = &mut out_acc[h * kv_lora_rank..(h + 1) * kv_lora_rank];
            for t in 0..seq_len {
                let weight = scores[t] * inv_sum;
                let v_latent = &kv_cache_vec[t * d_total..t * d_total + kv_lora_rank];
                for i in 0..kv_lora_rank {
                    out_head[i] += weight * v_latent[i];
                }
            }
        }

        let bytes: Vec<u8> = out_acc.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_s = out
            .as_any()
            .downcast_ref::<MetalStorage>()
            .ok_or_else(|| Error::Backend("mla_absorbed_decode: out is not MetalStorage".into()))?;
        if let Some(ref buf) = out_s.buffer {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().as_ptr() as *mut u8,
                    bytes.len(),
                );
            }
        } else if let Some(ref data) = out_s.data {
            let mut guard = data.lock().unwrap_or_else(|e| e.into_inner());
            let n = bytes.len().min(guard.len());
            guard[..n].copy_from_slice(&bytes[..n]);
        } else {
            return Err(Error::Backend(
                "mla_absorbed_decode: out has no storage".into(),
            ));
        }
        Ok(Box::new(grim_tensor::backend::ReadyHandle))
    }

    fn mla_absorbed_decode_scaled(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        _w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        _v_head_dim: usize,
        seq_len: usize,
        _w_uv_offset_words: usize,
        _w_uv_head_stride_words: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        // GPU fast path: online-softmax latent attention, one threadgroup per
        // head, writing straight into `out`.
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qa = q_absorbed
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let qr = q_rope
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let kv = kv_cache
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let ob = out
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                if let (Some(qa), Some(qr), Some(kv), Some(ob)) = (qa, qr, kv, ob) {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi(
                            "mla_absorbed_decode: encoder failed".into(),
                        ))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.mla_absorbed_decode);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qa), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(qr), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(kv), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 3);
                    }
                    let vals = [kv_lora_rank as i32, qk_rope_dim as i32, seq_len as i32];
                    for (i, val) in vals.iter().enumerate() {
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 4 + i);
                        }
                    }
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 7);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_heads as u64, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle {
                        command_buffer: cmd,
                    }));
                }
            }
        }

        // CPU fallback: decode on the host and write into `out`.
        let q_abs_vec = q_absorbed.to_cpu_vec_f32()?;
        let q_rope_vec = q_rope.to_cpu_vec_f32()?;
        let kv_cache_vec = kv_cache.to_cpu_vec_f32()?;

        let d_total = kv_lora_rank + qk_rope_dim;
        let scale = inv_sqrt_d;

        let mut scores = vec![0.0f32; seq_len];
        let mut out_acc = vec![0.0f32; num_heads * kv_lora_rank];

        for h in 0..num_heads {
            let q_abs_head = &q_abs_vec[h * kv_lora_rank..(h + 1) * kv_lora_rank];
            let q_rope_head = &q_rope_vec[h * qk_rope_dim..(h + 1) * qk_rope_dim];

            let mut max_score = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kv_slot = &kv_cache_vec[t * d_total..(t + 1) * d_total];
                let k_abs = &kv_slot[..kv_lora_rank];
                let k_rope = &kv_slot[kv_lora_rank..];

                let mut dot = 0.0f32;
                for i in 0..kv_lora_rank {
                    dot += q_abs_head[i] * k_abs[i];
                }
                for i in 0..qk_rope_dim {
                    dot += q_rope_head[i] * k_rope[i];
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for t in 0..seq_len {
                let p = (scores[t] - max_score).exp();
                scores[t] = p;
                sum_exp += p;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            let out_head = &mut out_acc[h * kv_lora_rank..(h + 1) * kv_lora_rank];
            for t in 0..seq_len {
                let weight = scores[t] * inv_sum;
                let v_latent = &kv_cache_vec[t * d_total..t * d_total + kv_lora_rank];
                for i in 0..kv_lora_rank {
                    out_head[i] += weight * v_latent[i];
                }
            }
        }

        let bytes: Vec<u8> = out_acc.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_s = out
            .as_any()
            .downcast_ref::<MetalStorage>()
            .ok_or_else(|| Error::Backend("mla_absorbed_decode: out is not MetalStorage".into()))?;
        if let Some(ref buf) = out_s.buffer {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().as_ptr() as *mut u8,
                    bytes.len(),
                );
            }
        } else if let Some(ref data) = out_s.data {
            let mut guard = data.lock().unwrap_or_else(|e| e.into_inner());
            let n = bytes.len().min(guard.len());
            guard[..n].copy_from_slice(&bytes[..n]);
        } else {
            return Err(Error::Backend(
                "mla_absorbed_decode: out has no storage".into(),
            ));
        }
        Ok(Box::new(grim_tensor::backend::ReadyHandle))
    }

    fn mla_q_kv_norm_split(
        &self,
        q_raw: &dyn BackendStorage,
        kv_raw: &dyn BackendStorage,
        q_norm_w: &dyn BackendStorage,
        kv_norm_w: &dyn BackendStorage,
        qk_nope_dim: usize,
        qk_rope_dim: usize,
        v_dim: usize,
        eps: f32,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let (q_norm, h1) = self.rms_norm(q_raw, q_norm_w, eps, q_raw.shape())?;
        let (kv_norm, h2) = self.rms_norm(kv_raw, kv_norm_w, eps, kv_raw.shape())?;
        // GPU split: the four MLA tensors are strided views of the two
        // normalized rows, so copy them on the device instead of reading the
        // results back to the host.
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let q_shape = q_raw.shape().dims();
                let seq = q_shape[0];
                let q_dim = q_shape.last().copied().unwrap_or(qk_nope_dim + qk_rope_dim);
                let kv_shape = kv_raw.shape().dims();
                let kv_dim = kv_shape.last().copied().unwrap_or(qk_rope_dim + v_dim);

                let q_buf = q_norm
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref())
                    .ok_or_else(|| Error::Backend("mla split: q_norm has no GPU buffer".into()))?;
                let kv_buf = kv_norm
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref())
                    .ok_or_else(|| Error::Backend("mla split: kv_norm has no GPU buffer".into()))?;

                let q_nope_storage =
                    self.zeros(&Shape::new(vec![seq, qk_nope_dim]), q_raw.dtype())?;
                let q_rope_storage =
                    self.zeros(&Shape::new(vec![seq, qk_rope_dim]), q_raw.dtype())?;
                let k_rope_storage =
                    self.zeros(&Shape::new(vec![seq, qk_rope_dim]), kv_raw.dtype())?;
                let v_storage = self.zeros(&Shape::new(vec![seq, v_dim]), kv_raw.dtype())?;

                let cmd = self.get_or_create_command_buffer()?;
                let encoder = cmd.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("mla split: encoder failed".into()))
                })?;
                encoder.setComputePipelineState(&inner.pipelines.copy_strided);

                let dst_buf = |s: &Box<dyn BackendStorage>| {
                    s.as_any()
                        .downcast_ref::<MetalStorage>()
                        .unwrap()
                        .buffer
                        .as_ref()
                        .unwrap()
                        .clone()
                };
                let encode = |src: &Retained<ProtocolObject<dyn MTLBuffer>>,
                              dst: &Retained<ProtocolObject<dyn MTLBuffer>>,
                              row_len: usize,
                              rows: usize,
                              stride: usize,
                              offset: usize| {
                    unsafe {
                        encoder.setBuffer_offset_atIndex(Some(src), 0, 0);
                        encoder.setBuffer_offset_atIndex(Some(dst), 0, 1);
                    }
                    let vals = [
                        row_len as i32,
                        rows as i32,
                        stride as i32,
                        offset as i32,
                    ];
                    for (i, val) in vals.iter().enumerate() {
                        unsafe {
                            encoder.setBytes_length_atIndex(mtl_bytes(val), 4, 2 + i);
                        }
                    }
                    let total = (row_len * rows) as u64;
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(total.div_ceil(256).max(1), 1, 1),
                        mtl_size(256, 1, 1),
                    );
                };

                encode(
                    q_buf,
                    &dst_buf(&q_nope_storage),
                    qk_nope_dim.min(q_dim),
                    seq,
                    q_dim,
                    0,
                );
                encode(
                    q_buf,
                    &dst_buf(&q_rope_storage),
                    qk_rope_dim.min(q_dim.saturating_sub(qk_nope_dim)),
                    seq,
                    q_dim,
                    qk_nope_dim.min(q_dim),
                );
                encode(
                    kv_buf,
                    &dst_buf(&k_rope_storage),
                    qk_rope_dim.min(kv_dim),
                    seq,
                    kv_dim,
                    0,
                );
                encode(
                    kv_buf,
                    &dst_buf(&v_storage),
                    v_dim.min(kv_dim.saturating_sub(qk_rope_dim)),
                    seq,
                    kv_dim,
                    qk_rope_dim.min(kv_dim),
                );
                encoder.endEncoding();
                return Ok((
                    q_nope_storage,
                    q_rope_storage,
                    k_rope_storage,
                    v_storage,
                    Box::new(MetalHandle {
                        command_buffer: cmd,
                    }),
                ));
            }
        }

        h1.synchronize()?;
        h2.synchronize()?;

        let q_vec = q_norm.to_cpu_vec_f32()?;
        let kv_vec = kv_norm.to_cpu_vec_f32()?;

        let q_shape = q_raw.shape().dims();
        let seq = q_shape[0];
        let q_dim = q_shape.last().copied().unwrap_or(qk_nope_dim + qk_rope_dim);
        let kv_shape = kv_raw.shape().dims();
        let kv_dim = kv_shape.last().copied().unwrap_or(qk_rope_dim + v_dim);

        let mut q_nope_vec = Vec::with_capacity(seq * qk_nope_dim);
        let mut q_rope_vec = Vec::with_capacity(seq * qk_rope_dim);
        let mut k_rope_vec = Vec::with_capacity(seq * qk_rope_dim);
        let mut v_vec = Vec::with_capacity(seq * v_dim);

        for s in 0..seq {
            let q_row = &q_vec[s * q_dim..(s + 1) * q_dim];
            q_nope_vec.extend_from_slice(&q_row[..qk_nope_dim.min(q_row.len())]);
            q_rope_vec.extend_from_slice(&q_row[qk_nope_dim.min(q_row.len())..]);

            let kv_row = &kv_vec[s * kv_dim..(s + 1) * kv_dim];
            k_rope_vec.extend_from_slice(&kv_row[..qk_rope_dim.min(kv_row.len())]);
            v_vec.extend_from_slice(&kv_row[qk_rope_dim.min(kv_row.len())..]);
        }

        let q_nope_storage = self.from_cpu(
            &q_nope_vec,
            &Shape::new(vec![seq, qk_nope_dim]),
            q_raw.dtype(),
        )?;
        let q_rope_storage = self.from_cpu(
            &q_rope_vec,
            &Shape::new(vec![seq, qk_rope_dim]),
            q_raw.dtype(),
        )?;
        let k_rope_storage = self.from_cpu(
            &k_rope_vec,
            &Shape::new(vec![seq, qk_rope_dim]),
            kv_raw.dtype(),
        )?;
        let v_storage = self.from_cpu(&v_vec, &Shape::new(vec![seq, v_dim]), kv_raw.dtype())?;

        Ok((
            q_nope_storage,
            q_rope_storage,
            k_rope_storage,
            v_storage,
            Box::new(grim_tensor::backend::ReadyHandle),
        ))
    }

    fn rerope(
        &self,
        k: &dyn BackendStorage,
        old_positions: &[u32],
        new_positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let kb = k
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let dims = out_shape.dims();
                if let Some(kb) = kb {
                    if dims.len() == 3 && old_positions.len() == dims[1]
                        && new_positions.len() == dims[1]
                    {
                        let (b, seq, d) = (dims[0], dims[1], dims[2]);
                        let old_bytes: Vec<u8> =
                            old_positions.iter().flat_map(|p| p.to_le_bytes()).collect();
                        let new_bytes: Vec<u8> =
                            new_positions.iter().flat_map(|p| p.to_le_bytes()).collect();
                        let u32_dtype = DType {
                            arith: ArithType::U32,
                            storage: DTypeStorage::Native,
                        };
                        let old_s = self.from_cpu_bytes(
                            &old_bytes,
                            &Shape::new(vec![old_positions.len()]),
                            u32_dtype.clone(),
                        )?;
                        let new_s = self.from_cpu_bytes(
                            &new_bytes,
                            &Shape::new(vec![new_positions.len()]),
                            u32_dtype,
                        )?;
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage
                            .as_any()
                            .downcast_ref::<MetalStorage>()
                            .unwrap()
                            .buffer
                            .as_ref()
                            .unwrap();
                        let oldb = old_s
                            .as_any()
                            .downcast_ref::<MetalStorage>()
                            .unwrap()
                            .buffer
                            .as_ref()
                            .unwrap();
                        let newb = new_s
                            .as_any()
                            .downcast_ref::<MetalStorage>()
                            .unwrap()
                            .buffer
                            .as_ref()
                            .unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("rerope: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.rerope);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(kb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(oldb), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(newb), 0, 3);
                        }
                        let sl = seq as i32;
                        let dv = d as i32;
                        let base = cfg.base;
                        let ilv = i32::from(cfg.interleaved);
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&sl), 4, 4);
                            enc.setBytes_length_atIndex(mtl_bytes(&dv), 4, 5);
                            enc.setBytes_length_atIndex(mtl_bytes(&base), 4, 6);
                            enc.setBytes_length_atIndex(mtl_bytes(&ilv), 4, 7);
                        }
                        enc.dispatchThreads_threadsPerThreadgroup(
                            mtl_size((d / 2) as u64, (b * seq) as u64, 1),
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
                }
            }
        }
        Err(Error::Unimplemented(
            "rerope not implemented for this backend".into(),
        ))
    }

    fn mla_absorbed_prefill(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        out: &dyn BackendStorage,
        q_len: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        q_abs_offset: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qa = q_absorbed
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let qr = q_rope
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let kvc = kv_cache
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let ob = out
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                if let (Some(qa), Some(qr), Some(kvc), Some(ob)) = (qa, qr, kvc, ob) {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi(
                            "mla_absorbed_prefill: encoder failed".into(),
                        ))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.mla_absorbed_prefill);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qa), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(qr), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(kvc), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 3);
                    }
                    let vals = [
                        num_heads as i32,
                        kv_lora_rank as i32,
                        qk_rope_dim as i32,
                        q_abs_offset as i32,
                        kv_len as i32,
                    ];
                    for (i, val) in vals.iter().enumerate() {
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(val), 4, 4 + i);
                        }
                    }
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 9);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_heads as u64, q_len as u64, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle { command_buffer: cmd }));
                }
            }
        }
        Err(Error::Unimplemented(
            "mla_absorbed_prefill not implemented for this backend".into(),
        ))
    }

    fn qkv_attention_alibi(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        alibi_slopes: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kb = k.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vb = v.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let sb = alibi_slopes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(kb), Some(vb), Some(sb)) = (qb, kb, vb, sb) {
                    let dims = out_shape.dims();
                    if dims.len() == 3 {
                        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("qkv_attention_alibi: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.qkv_attn_alibi);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(kb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(vb), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(sb), 0, 4);
                        }
                        let vals = [
                            num_heads as i32,
                            num_kv_heads as i32,
                            head_dim as i32,
                            seq_len as i32,
                            kv_seq_len as i32,
                            cache_offset as i32,
                        ];
                        for (i, val) in vals.iter().enumerate() {
                            unsafe {
                                enc.setBytes_length_atIndex(mtl_bytes(val), 4, 5 + i);
                            }
                        }
                        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                        let abs_first = cache_offset as usize;
                        let window_lo = match window {
                            Some(w) => abs_first.saturating_sub(w.saturating_sub(1)),
                            None => 0,
                        };
                        let window_lo_val = window_lo as i32;
                        let has_window = i32::from(window.is_some());
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 11);
                            enc.setBytes_length_atIndex(mtl_bytes(&window_lo_val), 4, 12);
                            enc.setBytes_length_atIndex(mtl_bytes(&has_window), 4, 13);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(seq_len as u64, num_heads as u64, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "qkv_attention_alibi not implemented for this backend".into(),
        ))
    }

    fn qkv_attention_i8(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kcb = k_codes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let ksb = k_scales.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vcb = v_codes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vsb = v_scales.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(kcb), Some(ksb), Some(vcb), Some(vsb)) = (qb, kcb, ksb, vcb, vsb) {
                    let dims = out_shape.dims();
                    if dims.len() == 3 {
                        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("qkv_attention_i8: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.qkv_attn_i8kv);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(kcb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ksb), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(vcb), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(vsb), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 5);
                        }
                        let vals = [
                            num_heads as i32,
                            num_kv_heads as i32,
                            head_dim as i32,
                            seq_len as i32,
                            kv_seq_len as i32,
                            cache_offset as i32,
                        ];
                        for (i, val) in vals.iter().enumerate() {
                            unsafe { enc.setBytes_length_atIndex(mtl_bytes(val), 4, 6 + i); }
                        }
                        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                        let abs_first = cache_offset as usize;
                        let window_lo = match window {
                            Some(w) => abs_first.saturating_sub(w.saturating_sub(1)),
                            None => 0,
                        };
                        let window_lo_val = window_lo as i32;
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 12);
                            enc.setBytes_length_atIndex(mtl_bytes(&window_lo_val), 4, 13);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(seq_len as u64, num_heads as u64, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "qkv_attention_i8 not implemented for this backend".into(),
        ))
    }
    fn qkv_attention_i4(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kcb = k_codes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let ksb = k_scales.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vcb = v_codes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vsb = v_scales.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(kcb), Some(ksb), Some(vcb), Some(vsb)) = (qb, kcb, ksb, vcb, vsb) {
                    let dims = out_shape.dims();
                    if dims.len() == 3 {
                        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("qkv_attention_i4: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.qkv_attn_i4kv);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(kcb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ksb), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(vcb), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(vsb), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 5);
                        }
                        let vals = [
                            num_heads as i32,
                            num_kv_heads as i32,
                            head_dim as i32,
                            seq_len as i32,
                            kv_seq_len as i32,
                            cache_offset as i32,
                        ];
                        for (i, val) in vals.iter().enumerate() {
                            unsafe { enc.setBytes_length_atIndex(mtl_bytes(val), 4, 6 + i); }
                        }
                        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                        let abs_first = cache_offset as usize;
                        let window_lo = match window {
                            Some(w) => abs_first.saturating_sub(w.saturating_sub(1)),
                            None => 0,
                        };
                        let window_lo_val = window_lo as i32;
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 12);
                            enc.setBytes_length_atIndex(mtl_bytes(&window_lo_val), 4, 13);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(seq_len as u64, num_heads as u64, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "qkv_attention_i4 not implemented for this backend".into(),
        ))
    }
    fn qkv_attention_i2v4(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kcb = k_codes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let ksb = k_scales.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vcb = v_codes.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let vsb = v_scales.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(kcb), Some(ksb), Some(vcb), Some(vsb)) = (qb, kcb, ksb, vcb, vsb) {
                    let dims = out_shape.dims();
                    if dims.len() == 3 {
                        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
                        let out_storage = self.zeros(out_shape, DType::F32)?;
                        let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                        let cmd = self.get_or_create_command_buffer()?;
                        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                            Error::from(MetalError::Ffi("qkv_attention_i2v4: encoder failed".into()))
                        })?;
                        enc.setComputePipelineState(&inner.pipelines.qkv_attn_i2v4kv);
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(kcb), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(ksb), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(vcb), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(vsb), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(ob), 0, 5);
                        }
                        let vals = [
                            num_heads as i32,
                            num_kv_heads as i32,
                            head_dim as i32,
                            seq_len as i32,
                            kv_seq_len as i32,
                            cache_offset as i32,
                        ];
                        for (i, val) in vals.iter().enumerate() {
                            unsafe { enc.setBytes_length_atIndex(mtl_bytes(val), 4, 6 + i); }
                        }
                        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                        let abs_first = cache_offset as usize;
                        let window_lo = match window {
                            Some(w) => abs_first.saturating_sub(w.saturating_sub(1)),
                            None => 0,
                        };
                        let window_lo_val = window_lo as i32;
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 12);
                            enc.setBytes_length_atIndex(mtl_bytes(&window_lo_val), 4, 13);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            mtl_size(seq_len as u64, num_heads as u64, 1),
                            mtl_size(256, 1, 1),
                        );
                        enc.endEncoding();
                        return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                    }
                }
            }
        }
        Err(Error::Unimplemented(
            "qkv_attention_i2v4 not implemented for this backend".into(),
        ))
    }

    fn rope(
        &self,
        x: &dyn BackendStorage,
        positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let dim = cfg.dim;
        let base = cfg.base;
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let x_s = x.as_any().downcast_ref::<MetalStorage>().ok_or_else(|| {
                    Error::Backend("Metal rope: input x is not MetalStorage".into())
                })?;
                let x_buf = x_s
                    .buffer
                    .as_ref()
                    .ok_or_else(|| Error::Backend("x has no GPU buffer".into()))?;

                let out_storage = self.zeros(out_shape, x.dtype())?;
                let out_s = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap();
                let out_buf = out_s.buffer.as_ref().unwrap();

                let num_tokens = positions.len();
                let num_heads = (out_shape.elem_count() / (num_tokens * dim)) as i32;
                let head_dim = dim as i32;

                // Upload positions to a temporary GPU buffer.
                let pos_data = std::sync::Arc::new(positions.to_vec());
                let pos_buf = inner
                    .device
                    .newBufferWithLength_options(
                        positions.len() * std::mem::size_of::<u32>(),
                        objc2_metal::MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or_else(|| {
                        Error::from(MetalError::AllocationFailed(
                            "Failed to allocate pos buffer for rope".into(),
                        ))
                    })?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pos_data.as_ptr() as *const u8,
                        pos_buf.contents().as_ptr() as *mut u8,
                        positions.len() * std::mem::size_of::<u32>(),
                    );
                }

                let total = out_shape.elem_count();

                let cmd_buffer = self.get_or_create_command_buffer()?;
                let encoder = cmd_buffer.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("Failed to create compute encoder".into()))
                })?;

                let num_tokens_val = num_tokens as i32;
                let num_heads_val = num_heads;
                let head_dim_val = head_dim;
                let base_val = base;

                if !cfg.is_plain() {
                    // Partial-rotary / YaRN: dispatch grim_rope_yarn. The YaRN
                    // ramp + mscale are recomputed inside the kernel.
                    let rotary_dim = cfg.rotary_dim.min(dim) as i32;
                    let rotary_half = (rotary_dim / 2) as usize;
                    let (
                        has_yarn,
                        yarn_factor,
                        yarn_orig_max,
                        yarn_beta_fast,
                        yarn_beta_slow,
                        mscale,
                    ) = match cfg.yarn {
                        Some(y) => (
                            1i32,
                            y.factor,
                            y.original_max_pos as f32,
                            y.beta_fast,
                            y.beta_slow,
                            y.attention_factor,
                        ),
                        None => (0i32, 1.0f32, 8192.0f32, 32.0f32, 1.0f32, 1.0f32),
                    };
                    encoder.setComputePipelineState(&inner.pipelines.rope_yarn);
                    unsafe {
                        encoder.setBuffer_offset_atIndex(Some(x_buf), 0, 0);
                        encoder.setBuffer_offset_atIndex(Some(&pos_buf), 0, 1);
                        encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                    }
                    // Scalar buffers 3..14.
                    unsafe {
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&num_tokens_val),
                            4,
                            3,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&num_heads_val),
                            4,
                            4,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&head_dim_val),
                            4,
                            5,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&rotary_dim),
                            4,
                            6,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&has_yarn),
                            4,
                            7,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&base_val),
                            4,
                            8,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&yarn_factor),
                            4,
                            9,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&yarn_orig_max),
                            4,
                            10,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&yarn_beta_fast),
                            4,
                            11,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&yarn_beta_slow),
                            4,
                            12,
                        );
                        encoder.setBytes_length_atIndex(
                            mtl_bytes(&mscale),
                            4,
                            13,
                        );
                    }
                    // Grid covers max(num_tokens*num_heads*rotary_half, *copy_len).
                    let copy_len = dim - 2 * rotary_half;
                    let total_pairs = (num_tokens
                        * num_heads as usize
                        * rotary_half
                            .max(if copy_len > 0 { copy_len } else { 0 })
                            .max(1)) as u64;
                    let threads_per_group = mtl_size(256, 1, 1);
                    let groups = mtl_size((total_pairs + 255) / 256, 1, 1);
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads_per_group);
                    encoder.endEncoding();
                    return Ok((
                        out_storage,
                        Box::new(MetalHandle {
                            command_buffer: cmd_buffer,
                        }),
                    ));
                }

                // Plain full-rotary RoPE.
                encoder.setComputePipelineState(&inner.pipelines.rope);
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(x_buf), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(&pos_buf), 0, 1);
                    encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
                }

                unsafe {
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&num_tokens_val),
                        4,
                        3,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&num_heads_val),
                        4,
                        4,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&head_dim_val),
                        4,
                        5,
                    );
                    encoder.setBytes_length_atIndex(
                        mtl_bytes(&base_val),
                        4,
                        6,
                    );
                }

                let half_dim = dim / 2;
                let total_pairs = (total / (half_dim * 2)).max(1);
                let threads_per_group = mtl_size(256, 1, 1);
                let groups = mtl_size(((total_pairs + 255) / 256) as u64, 1, 1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads_per_group);
                encoder.endEncoding();

                return Ok((
                    out_storage,
                    Box::new(MetalHandle {
                        command_buffer: cmd_buffer,
                    }),
                ));
            }
        }

        // CPU fallback: non-Apple target or Metal unavailable. Plain RoPE only;
        // refuse non-plain configs so the block-level CPU Rope::forward runs.
        if !cfg.is_plain() {
            return Err(Error::Unimplemented(
                "Metal rope: partial-rotary / YaRN not available on non-Apple CPU fallback; falling back to CPU rope module"
                    .into(),
            ));
        }
        let x_vec = x.to_cpu_vec_f32()?;
        let num_tokens = positions.len();
        let num_heads = out_shape.elem_count() / (num_tokens * dim);
        let half_dim = dim / 2;

        let mut res = x_vec.clone();
        for (t, &pos) in positions.iter().enumerate() {
            let p = pos as f32;
            for h in 0..num_heads {
                for i in 0..half_dim {
                    let freq = 1.0f32 / base.powf((2 * i) as f32 / dim as f32);
                    let val = p * freq;
                    let cos_v = val.cos();
                    let sin_v = val.sin();

                    let base_idx = (t * num_heads + h) * dim;
                    let idx0 = base_idx + i;
                    let idx1 = base_idx + i + half_dim;

                    let v0 = x_vec[idx0];
                    let v1 = x_vec[idx1];

                    res[idx0] = v0 * cos_v - v1 * sin_v;
                    res[idx1] = v0 * sin_v + v1 * cos_v;
                }
            }
        }

        let out_storage = self.from_cpu(&res, out_shape, x.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn flash_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        _causal: bool,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let (out_storage, _h) = self.qkv_attention(
            q,
            k,
            v,
            num_kv_heads,
            seq_len,
            0,
            None,
            out_shape,
            None,
            None,
        )?;
        let _ = num_heads;
        let _ = head_dim;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn cross_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let (out_storage, _h) = self.qkv_attention(
            q, k, v, num_heads, kv_seq_len, 0, None, out_shape, None, None,
        )?;

        let _ = head_dim;
        let _ = seq_len;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }
}

impl MetalDevice {
    /// Fused QK-Norm + RoPE, applied in place to Q and K.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        gamma_q: &dyn BackendStorage,
        gamma_k: &dyn BackendStorage,
        positions: &dyn BackendStorage,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        eps: f32,
        interleaved: bool,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let kb = k.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let gqb = gamma_q.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let gkb = gamma_k.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                let pb = positions.as_any().downcast_ref::<MetalStorage>().and_then(|s| s.buffer.as_ref());
                if let (Some(qb), Some(kb), Some(gqb), Some(gkb), Some(pb)) = (qb, kb, gqb, gkb, pb) {
                    let tokens = q.shape().dims().first().copied().unwrap_or(0);
                    let total = tokens * num_q_heads + tokens * num_kv_heads;
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("qk_norm_rope: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.qk_norm_rope);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(kb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(gqb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(gkb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(pb), 0, 4);
                    }
                    let vals = [
                        num_q_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                    ];
                    for (i, v) in vals.iter().enumerate() {
                        unsafe {
                            enc.setBytes_length_atIndex(mtl_bytes(v), 4, 5 + i);
                        }
                    }
                    let ilv = i32::from(interleaved);
                    let tk = tokens as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&rope_theta), 4, 9);
                        enc.setBytes_length_atIndex(mtl_bytes(&eps), 4, 10);
                        enc.setBytes_length_atIndex(mtl_bytes(&ilv), 4, 11);
                        enc.setBytes_length_atIndex(mtl_bytes(&tk), 4, 12);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        mtl_size(total as u64, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle { command_buffer: cmd }));
                }
            }
        }
        Err(Error::Unimplemented(
            "qk_norm_rope not implemented for this backend".into(),
        ))
    }
}

impl MetalDevice {
    /// Paged decode attention over the pre-shuffled KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn preshuffled_paged_attention(
        &self,
        q: &dyn BackendStorage,
        k_cache: &dyn BackendStorage,
        v_cache: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        context_lens: &dyn BackendStorage,
        num_seqs: usize,
        num_heads: usize,
        head_dim: usize,
        block_size: usize,
        max_blocks: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let qb = q.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let kcb = k_cache.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let vcb = v_cache.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let btb = block_tables.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let clb = context_lens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(qb), Some(kcb), Some(vcb), Some(btb), Some(clb)) = (qb, kcb, vcb, btb, clb) {
                    let out_shape = Shape::new(vec![num_seqs, num_heads, head_dim]);
                    let out_storage = self.zeros(&out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("preshuffled_paged_attention: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.preshuffled_paged_attention);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(qb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(kcb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(vcb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(btb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(clb), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 5);
                    }
                    let vals = [num_heads as i32, head_dim as i32, block_size as i32, max_blocks as i32];
                    for (i, v) in vals.iter().enumerate() {
                        unsafe { enc.setBytes_length_atIndex(mtl_bytes(v), 4, 6 + i); }
                    }
                    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
                    unsafe { enc.setBytes_length_atIndex(mtl_bytes(&inv_sqrt_d), 4, 10); }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(num_seqs as u64, num_heads as u64, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "preshuffled_paged_attention not implemented for this backend".into(),
        ))
    }
}
