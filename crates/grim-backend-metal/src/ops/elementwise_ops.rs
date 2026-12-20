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

    fn row_scale(
        &self,
        x: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        _rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                let sb = scale
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref());
                if let (Some(xb), Some(sb)) = (xb, sb) {
                    let out_storage = self.zeros(out_shape, x.dtype())?;
                    let ob = out_storage
                        .as_any()
                        .downcast_ref::<MetalStorage>()
                        .unwrap()
                        .buffer
                        .as_ref()
                        .unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("row_scale: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.row_scale);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(sb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let cols_val = cols as i32;
                    let total = out_shape.elem_count() as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&cols_val), 4, 3);
                        enc.setBytes_length_atIndex(mtl_bytes(&total), 4, 4);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total as u64) + 255) / 256, 1, 1),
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
        let xv = x.to_cpu_vec_f32()?;
        let sv = scale.to_cpu_vec_f32()?;
        let res: Vec<f32> = (0..xv.len()).map(|i| xv[i] * sv[i / cols.max(1)]).collect();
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

/// Host-side multinomial sampler used when no Metal GPU path applies.
fn cpu_sample_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
) -> Result<u32> {
    if logits.is_empty() {
        return Err(Error::Backend("sample_on_device: empty logits".into()));
    }
    if temperature <= 0.0 || (top_k == 1 && (top_p >= 1.0 || top_p <= 0.0)) {
        return Ok(logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0));
    }
    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l / temperature))
        .collect();
    scaled.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    if top_k > 0 && (top_k as usize) < scaled.len() {
        scaled.truncate(top_k as usize);
    }
    let mx = scaled[0].1;
    if !mx.is_finite() {
        return Err(Error::Backend(format!(
            "sample_on_device: logits have non-finite maximum ({mx})"
        )));
    }
    let mut probs: Vec<(usize, f32)> = scaled
        .iter()
        .map(|&(i, l)| (i, (l - mx).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    for p in probs.iter_mut() {
        p.1 /= sum.max(1e-12);
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cum += p.1;
            if cum >= top_p {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut);
    }
    // Small xorshift draw; the GPU path uses its own counter-based RNG.
    let mut r = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    r ^= r >> 12;
    r ^= r << 25;
    r ^= r >> 27;
    let u = ((r.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
    let mut cum = 0.0f32;
    for (idx, p) in &probs {
        cum += p;
        if u < cum {
            return Ok(*idx as u32);
        }
    }
    Ok(probs.last().map(|p| p.0 as u32).unwrap_or(0))
}

impl grim_tensor::SamplingOps for MetalDevice {
    fn sample_on_device(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
    ) -> Result<u32> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let greedy =
                    temperature <= 0.0 || (top_k == 1 && (top_p >= 1.0 || top_p <= 0.0));
                if greedy {
                    // Reuse the device argmax in the penalty path.
                    return self.sample_on_device_with_penalty(
                        logits, temperature, top_p, top_k, seed, 1.0, &[],
                    );
                }
                if let Some(logits_s) = logits.as_any().downcast_ref::<MetalStorage>() {
                    if let Some(logits_buf) = logits_s.buffer.as_ref() {
                        let vocab = logits_s.shape.elem_count();
                        if vocab > 0 {
                            let out_buf = inner
                                .device
                                .newBufferWithLength_options(
                                    4,
                                    objc2_metal::MTLResourceOptions::StorageModeShared,
                                )
                                .ok_or_else(|| {
                                    Error::from(MetalError::AllocationFailed(
                                        "sample: alloc token failed".into(),
                                    ))
                                })?;
                            let status_buf = inner
                                .device
                                .newBufferWithLength_options(
                                    4,
                                    objc2_metal::MTLResourceOptions::StorageModeShared,
                                )
                                .ok_or_else(|| {
                                    Error::from(MetalError::AllocationFailed(
                                        "sample: alloc status failed".into(),
                                    ))
                                })?;
                            let cmd = self.get_or_create_command_buffer()?;
                            let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                                Error::from(MetalError::Ffi("sample: encoder failed".into()))
                            })?;
                            enc.setComputePipelineState(
                                &inner.pipelines.sample_logits_stochastic,
                            );
                            unsafe {
                                enc.setBuffer_offset_atIndex(Some(logits_buf), 0, 0);
                                enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 1);
                                enc.setBuffer_offset_atIndex(Some(&status_buf), 0, 2);
                            }
                            let vocab_val = vocab as i32;
                            let top_k_val = top_k as i32;
                            let seed_lo = seed as u32;
                            let position = 0i32;
                            unsafe {
                                enc.setBytes_length_atIndex(mtl_bytes(&vocab_val), 4, 3);
                                enc.setBytes_length_atIndex(mtl_bytes(&temperature), 4, 4);
                                enc.setBytes_length_atIndex(mtl_bytes(&top_k_val), 4, 5);
                                enc.setBytes_length_atIndex(mtl_bytes(&top_p), 4, 6);
                                enc.setBytes_length_atIndex(mtl_bytes(&seed_lo), 4, 7);
                                enc.setBytes_length_atIndex(mtl_bytes(&position), 4, 8);
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                mtl_size(1, 1, 1),
                                mtl_size(256, 1, 1),
                            );
                            enc.endEncoding();
                            cmd.commit();
                            cmd.waitUntilCompleted();
                            let status =
                                unsafe { *(status_buf.contents().as_ptr() as *const i32) };
                            if status != 0 {
                                return Err(Error::Backend(
                                    "sample_on_device: logits have a non-finite maximum"
                                        .into(),
                                ));
                            }
                            return Ok(unsafe {
                                *(out_buf.contents().as_ptr() as *const u32)
                            });
                        }
                    }
                }
            }
        }
        cpu_sample_logits(&logits.to_cpu_vec_f32()?, temperature, top_p, top_k, seed)
    }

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
        // No GPU path: apply the penalty on the host copy, then sample.
        let mut cpu = logits.to_cpu_vec_f32()?;
        if repeat_penalty > 1.0 && !history.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for t in history.iter().copied().filter(|t| seen.insert(*t)) {
                if let Some(l) = cpu.get_mut(t as usize) {
                    *l = if *l < 0.0 {
                        *l * repeat_penalty
                    } else {
                        *l / repeat_penalty
                    };
                }
            }
        }
        cpu_sample_logits(&cpu, temperature, top_p, top_k, seed)
    }

    fn speculative_rejection_sample(
        &self,
        target_probs: &dyn BackendStorage,
        draft_probs: &dyn BackendStorage,
        draft_tokens: &dyn BackendStorage,
        uniform_rands: &dyn BackendStorage,
        accepted_tokens: &dyn BackendStorage,
        accepted_lens: &dyn BackendStorage,
        batch_size: usize,
        num_draft_tokens: usize,
        vocab_size: usize,
    ) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let tp = target_probs.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let dp = draft_probs.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let dt = draft_tokens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let ur = uniform_rands.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let at = accepted_tokens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let al = accepted_lens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(tp), Some(dp), Some(dt), Some(ur), Some(at), Some(al)) =
                    (tp, dp, dt, ur, at, al)
                {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("spec rejection: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.spec_rejection_sample);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(tp), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(dp), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(dt), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(ur), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(at), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(al), 0, 5);
                    }
                    let nd = num_draft_tokens as i32;
                    let vs = vocab_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&nd), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&vs), 4, 7);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(batch_size as u64, 1, 1),
                        mtl_size(1, 1, 1),
                    );
                    enc.endEncoding();
                    cmd.commit();
                    cmd.waitUntilCompleted();
                    return Ok(());
                }
            }
        }
        Err(Error::Unimplemented(
            "speculative_rejection_sample not implemented for this backend".into(),
        ))
    }

    fn speculative_tree_verify(
        &self,
        candidate_paths: &dyn BackendStorage,
        target_logits: &dyn BackendStorage,
        path_lens: &dyn BackendStorage,
        best_path_idx: &dyn BackendStorage,
        best_accepted_len: &dyn BackendStorage,
        num_paths: usize,
        max_path_len: usize,
        vocab_size: usize,
    ) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let cp = candidate_paths.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let tl = target_logits.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let pl = path_lens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let bp = best_path_idx.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let bl = best_accepted_len.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(cp), Some(tl), Some(pl), Some(bp), Some(bl)) = (cp, tl, pl, bp, bl) {
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("tree verify: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.spec_tree_verify);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(cp), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(tl), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(pl), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(bp), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(bl), 0, 4);
                    }
                    let np = num_paths as i32;
                    let mpl = max_path_len as i32;
                    let vs = vocab_size as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&np), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&mpl), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&vs), 4, 7);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(1, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    cmd.commit();
                    cmd.waitUntilCompleted();
                    return Ok(());
                }
            }
        }
        Err(Error::Unimplemented(
            "speculative_tree_verify not implemented for this backend".into(),
        ))
    }
}

impl MetalDevice {
    /// MoE token alignment into the block-padded expert-sorted layout.
    /// `expert_token_count[e]` ends up holding expert e's end offset.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_align_block_size(
        &self,
        topk_ids: &dyn BackendStorage,
        topk_weights: &dyn BackendStorage,
        sorted_token_ids: &dyn BackendStorage,
        sorted_expert_ids: &dyn BackendStorage,
        sorted_weights: &dyn BackendStorage,
        expert_token_count: &dyn BackendStorage,
        num_tokens_post_padded: &dyn BackendStorage,
        num_tokens: usize,
        topk: usize,
        num_experts: usize,
        block_size: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let args = [
                    topk_ids,
                    topk_weights,
                    sorted_token_ids,
                    sorted_expert_ids,
                    sorted_weights,
                    expert_token_count,
                    num_tokens_post_padded,
                ];
                let mut bufs = Vec::with_capacity(args.len());
                for s in args {
                    bufs.push(
                        s.as_any()
                            .downcast_ref::<MetalStorage>()
                            .and_then(|m| m.buffer.as_ref())
                            .ok_or_else(|| {
                                Error::Backend(
                                    "moe_align_block_size: argument has no GPU buffer".into(),
                                )
                            })?,
                    );
                }
                let cmd = self.get_or_create_command_buffer()?;
                let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                    Error::from(MetalError::Ffi("moe_align_block_size: encoder failed".into()))
                })?;
                enc.setComputePipelineState(&inner.pipelines.moe_align_block_size);
                for (i, b) in bufs.iter().enumerate() {
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(*b), 0, i);
                    }
                }
                let vals = [
                    num_tokens as i32,
                    topk as i32,
                    num_experts as i32,
                    block_size as i32,
                ];
                for (i, v) in vals.iter().enumerate() {
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(v), 4, 7 + i);
                    }
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(1, 1, 1),
                    mtl_size(1, 1, 1),
                );
                enc.endEncoding();
                return Ok(Box::new(MetalHandle {
                    command_buffer: cmd,
                }));
            }
        }
        Err(Error::Unimplemented(
            "moe_align_block_size not implemented for this backend".into(),
        ))
    }
}

impl grim_tensor::FusionOps for MetalDevice {
    fn broadcast_bias(
        &self,
        bias: &dyn BackendStorage,
        _batch: usize,
        out_dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                return self.run_unary(
                    inner,
                    &inner.pipelines.broadcast_bias,
                    bias,
                    Some(out_dim as f32),
                    out_shape,
                    Some(2),
                    3,
                );
            }
        }
        let bv = bias.to_cpu_vec_f32()?;
        let res: Vec<f32> = (0..out_shape.elem_count())
            .map(|i| bv[i % out_dim.max(1)])
            .collect();
        let out_storage = self.from_cpu(&res, out_shape, bias.dtype())?;
        Ok((out_storage, Box::new(grim_tensor::backend::ReadyHandle)))
    }

    fn scale_bias_epilogue(
        &self,
        out: &dyn BackendStorage,
        a_scale: Option<&dyn BackendStorage>,
        b_scale: Option<&dyn BackendStorage>,
        bias: Option<&dyn BackendStorage>,
        batch: usize,
        out_dim: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        self.scale_bias_epilogue_impl(out, a_scale, b_scale, bias, batch, out_dim)
    }
}

impl MetalDevice {
    /// In-place scale+bias epilogue on a `[batch, out_dim]` output.
    pub fn scale_bias_epilogue_impl(
        &self,
        out: &dyn BackendStorage,
        a_scale: Option<&dyn BackendStorage>,
        b_scale: Option<&dyn BackendStorage>,
        bias: Option<&dyn BackendStorage>,
        batch: usize,
        out_dim: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                if let Some(ob) = out
                    .as_any()
                    .downcast_ref::<MetalStorage>()
                    .and_then(|s| s.buffer.as_ref())
                {
                    let ab = a_scale
                        .and_then(|s| s.as_any().downcast_ref::<MetalStorage>())
                        .and_then(|s| s.buffer.as_ref());
                    let bb = b_scale
                        .and_then(|s| s.as_any().downcast_ref::<MetalStorage>())
                        .and_then(|s| s.buffer.as_ref());
                    let pb = bias
                        .and_then(|s| s.as_any().downcast_ref::<MetalStorage>())
                        .and_then(|s| s.buffer.as_ref());
                    let total = batch * out_dim;
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi(
                            "scale_bias_epilogue: encoder failed".into(),
                        ))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.scale_bias_epilogue);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 0);
                        // Unbound optional inputs alias `out`; their flag is 0.
                        enc.setBuffer_offset_atIndex(Some(ab.unwrap_or(ob)), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(bb.unwrap_or(ob)), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(pb.unwrap_or(ob)), 0, 3);
                    }
                    let out_dim_val = out_dim as i32;
                    let total_val = total as i32;
                    let has_a = i32::from(ab.is_some());
                    let has_b = i32::from(bb.is_some());
                    let has_bias = i32::from(pb.is_some());
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&out_dim_val), 4, 4);
                        enc.setBytes_length_atIndex(mtl_bytes(&total_val), 4, 5);
                        enc.setBytes_length_atIndex(mtl_bytes(&has_a), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&has_b), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&has_bias), 4, 8);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((total as u64) + 255) / 256, 1, 1),
                        mtl_size(256, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok(Box::new(MetalHandle {
                        command_buffer: cmd,
                    }));
                }
            }
        }
        Err(Error::Unimplemented(
            "scale_bias_epilogue not implemented for this backend".into(),
        ))
    }
}

impl MetalDevice {
    /// WMMA MoE gate/up projection: returns `act[pair, i] = silu(gate_i) * up_i`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_wmma_gate_up(
        &self,
        x: &dyn BackendStorage,
        gate_w: &dyn BackendStorage,
        up_w: &dyn BackendStorage,
        router_tokens: &dyn BackendStorage,
        router_experts: &dyn BackendStorage,
        hidden: u32,
        inter: u32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let num_pairs = router_tokens.shape().elem_count();
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let gb = gate_w.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let ub = up_w.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let tb = router_tokens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let eb = router_experts.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(xb), Some(gb), Some(ub), Some(tb), Some(eb)) = (xb, gb, ub, tb, eb) {
                    let act_storage = self.zeros(&Shape::new(vec![num_pairs, inter as usize]), DType::F32)?;
                    let ab = act_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("moe_wmma_gate_up: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.moe_wmma_gate_up);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(gb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ub), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(tb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(eb), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(ab), 0, 5);
                    }
                    let hv = hidden as i32;
                    let iv = inter as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&hv), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&iv), 4, 7);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((inter as u64) + 7) / 8, num_pairs as u64, 1),
                        mtl_size(32, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((act_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "moe_wmma_gate_up not implemented for this backend".into(),
        ))
    }
}

impl MetalDevice {
    /// WMMA MoE down projection, accumulating `rsf * w * (D[e] . act)` into
    /// `out[tok, :]` (which must start zeroed).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_wmma_down(
        &self,
        act: &dyn BackendStorage,
        down_w: &dyn BackendStorage,
        router_tokens: &dyn BackendStorage,
        router_experts: &dyn BackendStorage,
        router_weights: &dyn BackendStorage,
        batch: usize,
        hidden: u32,
        inter: u32,
        rsf: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let num_pairs = router_tokens.shape().elem_count();
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let ab = act.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let db = down_w.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let tb = router_tokens.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let eb = router_experts.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let wb = router_weights.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(ab), Some(db), Some(tb), Some(eb), Some(wb)) = (ab, db, tb, eb, wb) {
                    let out_storage = self.zeros(&Shape::new(vec![batch, hidden as usize]), DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("moe_wmma_down: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.moe_wmma_down);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(ab), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(db), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(tb), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(eb), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(wb), 0, 4);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 5);
                    }
                    let iv = inter as i32;
                    let hv = hidden as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&iv), 4, 6);
                        enc.setBytes_length_atIndex(mtl_bytes(&hv), 4, 7);
                        enc.setBytes_length_atIndex(mtl_bytes(&rsf), 4, 8);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(((hidden as u64) + 7) / 8, num_pairs as u64, 1),
                        mtl_size(32, 1, 1),
                    );
                    enc.endEncoding();
                    return Ok((out_storage, Box::new(MetalHandle { command_buffer: cmd })));
                }
            }
        }
        Err(Error::Unimplemented(
            "moe_wmma_down not implemented for this backend".into(),
        ))
    }
}

impl MetalDevice {
    /// `out = gelu_tanh(x) * y`.
    pub fn gelu_tanh_mul(
        &self,
        x: &dyn BackendStorage,
        y: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                let yb = y.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let (Some(xb), Some(yb)) = (xb, yb) {
                    let total = out_shape.elem_count();
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("gelu_tanh_mul: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.gelu_tanh_mul);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(yb), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 2);
                    }
                    let tv = total as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&tv), 4, 3);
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
        Err(Error::Unimplemented(
            "gelu_tanh_mul not implemented for this backend".into(),
        ))
    }

    /// Elementwise `tanh`.
    pub fn tanh_op(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(ref inner) = self.inner {
                let xb = x.as_any().downcast_ref::<MetalStorage>().and_then(|m| m.buffer.as_ref());
                if let Some(xb) = xb {
                    let total = out_shape.elem_count();
                    let out_storage = self.zeros(out_shape, DType::F32)?;
                    let ob = out_storage.as_any().downcast_ref::<MetalStorage>().unwrap().buffer.as_ref().unwrap();
                    let cmd = self.get_or_create_command_buffer()?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| {
                        Error::from(MetalError::Ffi("tanh: encoder failed".into()))
                    })?;
                    enc.setComputePipelineState(&inner.pipelines.tanh_kernel);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(xb), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(ob), 0, 1);
                    }
                    let tv = total as i32;
                    unsafe {
                        enc.setBytes_length_atIndex(mtl_bytes(&tv), 4, 2);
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
        Err(Error::Unimplemented(
            "tanh not implemented for this backend".into(),
        ))
    }
}
