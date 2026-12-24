//! Serving, collective operations, memory, and graph capture operations for `RocmDevice`.

use std::ffi::c_void;

use grim_tensor::backend::{ReadyHandle, ScythePlacement};
use grim_tensor::dtype::{ArithType, DType};
use grim_tensor::error::{Error, Result};
use grim_tensor::{
    BackendStorage, CollectiveOps, CoreTensorOps, GraphCaptureOps, MemoryOps, Shape,
};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, HipMemcpyKind, RocmHandle, arg, as_rocm, check_hip, detect_gpu_arch, dev_ptr,
    dtype_f32, hipMemcpy, hipMemcpyAsync, hipSuccess,
};

/// One verify round's accept result, packed so a single device-to-host copy
/// returns both the count and the emitted ids.
///
/// Device layout, one row per batch entry:
/// `[accepted_len, id0, id1, ...]` - `PackedAccept::row_stride` u32 words per
/// row, of which at most `max_ids` are ids. The accept kernel
/// (`grim_speculative_rejection_sample_packed`) writes it; [`from_row`]
/// reads it back strictly (a short buffer or an out-of-range length is an
/// error, never a truncation).
///
/// [`from_row`]: PackedAccept::from_row
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedAccept {
    /// Number of emitted ids: accepted drafts plus the residual/bonus token.
    pub accepted_len: u32,
    /// The emitted ids, `accepted_len` of them.
    pub emitted_ids: Vec<u32>,
}

impl PackedAccept {
    /// u32 words per batch row for `num_draft_tokens` drafts.
    pub fn row_stride(num_draft_tokens: usize) -> usize {
        num_draft_tokens + 2
    }

    /// Maximum number of emitted ids in one row.
    pub fn max_ids(num_draft_tokens: usize) -> usize {
        num_draft_tokens + 1
    }

    /// The kernel layout for this result: `[accepted_len, id0, ...]`.
    pub fn to_words(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.emitted_ids.len() + 1);
        words.push(self.accepted_len);
        words.extend_from_slice(&self.emitted_ids);
        words
    }

    /// Unpack row `row` of a `[batch][accepted_len, ids...]` readback.
    pub fn from_row(words: &[u32], row: usize, num_draft_tokens: usize) -> Result<Self> {
        let stride = Self::row_stride(num_draft_tokens);
        let max_ids = Self::max_ids(num_draft_tokens);
        let base = row
            .checked_mul(stride)
            .ok_or_else(|| Error::Backend(format!("PackedAccept: row {row} overflows")))?;
        let row_words = words.get(base..base + stride).ok_or_else(|| {
            Error::Backend(format!(
                "PackedAccept: readback has {} words, need {} for row {row} (stride {stride})",
                words.len(),
                base + stride
            ))
        })?;
        let accepted_len = row_words[0] as usize;
        if accepted_len > max_ids {
            return Err(Error::Backend(format!(
                "PackedAccept: accepted_len {accepted_len} exceeds the {max_ids} ids one round can emit (truncated readback?)"
            )));
        }
        Ok(Self {
            accepted_len: accepted_len as u32,
            emitted_ids: row_words[1..1 + accepted_len].to_vec(),
        })
    }
}

impl CollectiveOps for RocmDevice {
    /// SCYTHE-2 WI-5: BackendDevice::all_reduce for RocmDevice.
    /// [see: `RowParallelLinear::forward`, `BackendDevice::all_reduce`] Performs the sum collective entirely on the ROCm device: - Cross-GPU: when.
    fn all_reduce(
        &self,
        inputs: &[&dyn grim_tensor::BackendStorage],
        op: &str,
    ) -> grim_tensor::error::Result<(
        Box<dyn grim_tensor::BackendStorage>,
        Box<dyn grim_tensor::backend::ComputeHandle>,
    )> {
        // P1-3: raw HIP ops below bind to the calling thread's current
        // device — pin to the owning ordinal (see matmul_op fix, 2026-08-23e).
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        if inputs.is_empty() {
            return Err(Error::Backend("all_reduce: no inputs".into()));
        }
        if op != "sum" {
            return Err(Error::Backend(format!(
                "all_reduce: only 'sum' supported, got '{op}'"
            )));
        }

        let shape = inputs[0].shape().clone();
        let dtype = inputs[0].dtype();
        let total = shape.elem_count();
        let stream = self.active_stream();
        let stream_u64 = stream as u64;
        let rccl = self.rccl.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let is_f32 = dtype.arith == ArithType::F32;
        // TP activations arrive as F16/BF16 single tensors per rank; routing them through
        // RCCL (instead of the old host round-trip) needs the matching NCCL dtype.
        let rccl_dtype = match dtype.arith {
            ArithType::F32 => Some(crate::rccl::NCCL_FLOAT32),
            ArithType::F16 => Some(crate::rccl::NCCL_FLOAT16),
            ArithType::BF16 => Some(crate::rccl::NCCL_BFLOAT16),
            _ => None,
        };

        // ── Cross-GPU all-reduce via RCCL (device-side) ─────────────────── When an RCCL handle is attached
        // and we have multiple GPUs, perform the collective directly on device memory via ncclAllReduce.
        if let Some(rccl_handle) = &rccl {
            if rccl_handle.num_gpus > 1 {
                if is_f32 {
                    let out_storage =
                        RocmStorage::alloc_gpu(&shape, dtype_f32(), &self.allocator, self.ordinal)?;
                    let out_ptr = dev_ptr(&out_storage)?;

                    if inputs.len() == 1 {
                        // Single tensor: direct cross-GPU all-reduce.
                        let send_ptr = dev_ptr(as_rocm(inputs[0])?)?;
                        rccl_handle.sum_gradients_device(
                            send_ptr,
                            out_ptr,
                            total,
                            stream_u64,
                            self.ordinal,
                        )?;
                    } else {
                        // Multiple shards: accumulate on-device first, then all-reduce.
                        let temp_storage = RocmStorage::alloc_gpu(
                            &shape,
                            dtype_f32(),
                            &self.allocator,
                            self.ordinal,
                        )?;
                        let temp_ptr = dev_ptr(&temp_storage)?;
                        self.device_accumulate_f32(inputs, temp_ptr)?;
                        rccl_handle.sum_gradients_device(
                            temp_ptr,
                            out_ptr,
                            total,
                            stream_u64,
                            self.ordinal,
                        )?;
                    }

                    return Ok((
                        Box::new(out_storage),
                        Box::new(RocmHandle::new(Some(stream))),
                    ));
                } else if let Some(nccl_dt) = rccl_dtype {
                    // F16/BF16 TP activations: all-reduce in the native dtype - previously this
                    // fell through to a full D2H→CPU-sum→H2D round trip per RowParallel layer per token.
                    let out_storage = RocmStorage::alloc_gpu(
                        &shape,
                        dtype.clone(),
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let out_ptr = dev_ptr(&out_storage)?;

                    if inputs.len() == 1 {
                        let send_ptr = dev_ptr(as_rocm(inputs[0])?)?;
                        rccl_handle.all_reduce_device(
                            send_ptr,
                            out_ptr,
                            total,
                            nccl_dt,
                            stream_u64,
                            self.ordinal,
                        )?;
                    } else {
                        let all_same = inputs.iter().all(|s| s.shape() == inputs[0].shape());
                        if all_same {
                            let temp_storage = RocmStorage::alloc_gpu(
                                &shape,
                                dtype.clone(),
                                &self.allocator,
                                self.ordinal,
                            )?;
                            let temp_ptr = dev_ptr(&temp_storage)?;
                            self.device_accumulate(inputs, temp_ptr, &dtype)?;
                            rccl_handle.all_reduce_device(
                                temp_ptr,
                                out_ptr,
                                total,
                                nccl_dt,
                                stream_u64,
                                self.ordinal,
                            )?;
                        } else {
                            // Mismatched shapes: execute CPU fallback
                            let mut acc = inputs[0].to_cpu_vec_f32()?;
                            for other in &inputs[1..] {
                                let v = other.to_cpu_vec_f32()?;
                                if v.len() != acc.len() {
                                    return Err(Error::Backend(format!(
                                        "all_reduce: input shape mismatch (first {} != other {})",
                                        acc.len(),
                                        v.len()
                                    )));
                                }
                                for (a, b) in acc.iter_mut().zip(v.iter()) {
                                    *a += b;
                                }
                            }
                            let storage = self.from_cpu(&acc, &shape, dtype)?;
                            return Ok((storage, Box::new(ReadyHandle)));
                        }
                    }

                    return Ok((
                        Box::new(out_storage),
                        Box::new(RocmHandle::new(Some(stream))),
                    ));
                }
            }
        }

        // ── Intra-process device-side fan-in (no RCCL) ────────────────────
        // Avoid the CPU round-trip: sum partials directly on the GPU.
        let is_supported_device_dtype = matches!(
            dtype.arith,
            ArithType::F32 | ArithType::F16 | ArithType::BF16
        );
        if is_supported_device_dtype && total > 0 {
            if inputs.len() == 1 {
                // Identity: device-to-device copy (no D2H + H2D round-trip).
                let bytes = total * crate::dtype_byte_size(&dtype);
                let out_storage =
                    RocmStorage::alloc_gpu(&shape, dtype.clone(), &self.allocator, self.ordinal)?;
                let src_ptr = dev_ptr(as_rocm(inputs[0])?)? as *const c_void;
                let dst_ptr = out_storage.device_ptr_checked()? as *mut c_void;
                check_hip("hipMemcpyAsync(D2D) all_reduce", unsafe {
                    hipMemcpyAsync(
                        dst_ptr,
                        src_ptr,
                        bytes,
                        HipMemcpyKind::DeviceToDevice,
                        stream,
                    )
                })?;
                return Ok((
                    Box::new(out_storage),
                    Box::new(RocmHandle::new(Some(stream))),
                ));
            }

            // Multi-input: device-side element-wise sum via grim_all_reduce_accum*.
            let all_same = inputs.iter().all(|s| s.shape() == inputs[0].shape());
            if all_same {
                let out_storage =
                    RocmStorage::alloc_gpu(&shape, dtype.clone(), &self.allocator, self.ordinal)?;
                let out_ptr = dev_ptr(&out_storage)?;
                self.device_accumulate(inputs, out_ptr, &dtype)?;
                return Ok((
                    Box::new(out_storage),
                    Box::new(RocmHandle::new(Some(stream))),
                ));
            }
        }

        // ── CPU fallback ─────────────────────────────────────────────────── Used for non-supported dtypes or
        // mismatched shard shapes where the device accum kernel cannot apply.
        let mut acc = inputs[0].to_cpu_vec_f32()?;
        for other in &inputs[1..] {
            let v = other.to_cpu_vec_f32()?;
            if v.len() != acc.len() {
                return Err(Error::Backend(format!(
                    "all_reduce: input shape mismatch (first {} != other {})",
                    acc.len(),
                    v.len()
                )));
            }
            for (a, b) in acc.iter_mut().zip(v.iter()) {
                *a += b;
            }
        }
        let storage = self.from_cpu(&acc, &shape, dtype)?;
        Ok((storage, Box::new(ReadyHandle)))
    }

    /// SCYTHE-2 WI-1/WI-6: WaveTune bilinear latency predictor for RocmDevice. [see: `(M, N, K)`, `2604.10187`]
    fn estimate_gemm_latency_ms(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        _placement: &grim_tensor::backend::ScythePlacement,
    ) -> f64 {
        // Peak TFLOPS from arch string (same table as capability_profiler.rs).
        let arch = detect_gpu_arch(self.ordinal as i32);
        let tflops_fp16: f64 = if arch.starts_with("gfx1100") {
            61.4
        } else if arch.starts_with("gfx1102") {
            26.0
        } else if arch.starts_with("gfx12") {
            80.0
        } else if arch.starts_with("gfx9") {
            190.0
        } else {
            20.0 // conservative unknown
        };
        // Apply dtype factor: FP8 is 2× FP16 on RDNA4+; FP32 is 0.5×.
        let dtype_factor = match dtype.arith {
            ArithType::F32 => 0.5,
            _ => 1.0,
        };
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let peak = tflops_fp16 * dtype_factor * 1e12; // FLOPS/s
        if peak <= 0.0 {
            return f64::INFINITY;
        }
        flops / peak * 1e3 // ms
    }

    /// SCYTHE-2 WI-6: CommFuse decomposed P2P fan-in override.
    /// [see: `crate::comm_fuse::comm_fuse_fan_in`, `to_cpu_vec_f32`] Assembles column-shard partials entirely on the ROCm device: - Device-side: places each.
    fn comm_fuse_reduce(
        &self,
        partials: &[(&dyn BackendStorage, &ScythePlacement)],
    ) -> Result<Box<dyn BackendStorage>> {
        if partials.is_empty() {
            return Err(Error::Backend("comm_fuse_reduce: no partials".into()));
        }

        let dims0 = partials[0].0.shape().dims();
        let m = dims0[0];
        let n_total: usize = partials
            .iter()
            .map(|(s, _)| s.shape().dims().get(1).copied().unwrap_or(0))
            .sum();
        let dtype = partials[0].0.dtype();
        let is_supported_device_dtype = matches!(
            dtype.arith,
            ArithType::F32 | ArithType::F16 | ArithType::BF16
        );
        let stream = self.active_stream();
        let stream_u64 = stream as u64;
        let rccl = self.rccl.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let elem_bytes = crate::dtype_byte_size(&dtype);

        // ── Device-side assembly + optional RCCL all-reduce ────────────────
        if is_supported_device_dtype {
            // WI-M1 context discipline: the synchronous D2D memcpys below execute in the calling thread's current device
            // context; pin THIS device or a drifted thread assembles the fan-in buffer against foreign mappings.
            let _ctx = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            let out_shape = Shape::from_slice(&[m, n_total]);
            let out_storage =
                RocmStorage::alloc_gpu(&out_shape, dtype.clone(), &self.allocator, self.ordinal)?;
            let out_ptr_val = dev_ptr(&out_storage)?;
            let out_ptr_usize = out_ptr_val as usize;

            // Task 10.8: assemble with the fused P2P epilogue kernel — one
            // launch per partial instead of m synchronous per-row D2D
            // memcpys. The kernel atomicAdd-accumulates into the zeroed
            // assembly buffer, so ranges stay disjoint-correct like the copy
            // path. F16/BF16 keep the D2D loop (the kernel reads f32 only).
            let mut col_offset = 0usize;
            if dtype.arith == ArithType::F32 {
                check_hip("hipMemsetAsync comm_fuse zero", unsafe {
                    crate::device::handles::hipMemsetAsync(
                        out_ptr_val as *mut c_void,
                        0,
                        m * n_total * elem_bytes,
                        stream,
                    )
                })?;
                for (storage, _placement) in partials {
                    let s = as_rocm(*storage)?;
                    let n_cols = s.shape().dims().get(1).copied().unwrap_or(0);
                    if n_cols > 0 {
                        crate::kernels::comm_fuse::launch_comm_fuse_p2p_epilogue(
                            self,
                            s,
                            &out_storage,
                            col_offset as u32,
                            m as u32,
                            n_cols as u32,
                            n_total as u32,
                        )?;
                    }
                    col_offset += n_cols;
                }
            } else {
                for (storage, _placement) in partials {
                    let s = as_rocm(*storage)?;
                    let partial_ptr = dev_ptr(s)? as usize;
                    let n_cols = s.shape().dims().get(1).copied().unwrap_or(0);
                    for row in 0..m {
                        let src = (partial_ptr + row * n_cols * elem_bytes) as *const c_void;
                        let dst = (out_ptr_usize + (row * n_total + col_offset) * elem_bytes)
                            as *mut c_void;
                        check_hip("hipMemcpy(D2D) comm_fuse", unsafe {
                            crate::hipMemcpy(
                                dst,
                                src,
                                n_cols * elem_bytes,
                                crate::HipMemcpyKind::DeviceToDevice,
                            )
                        })?;
                    }
                    col_offset += n_cols;
                }
            }

            // Optional RCCL cross-GPU all-reduce on the assembled buffer.
            let total_elems = m * n_total;
            if let Some(rccl_handle) = &rccl {
                if rccl_handle.num_gpus > 1 {
                    let rccl_dtype = match dtype.arith {
                        ArithType::F32 => Some(crate::rccl::NCCL_FLOAT32),
                        ArithType::F16 => Some(crate::rccl::NCCL_FLOAT16),
                        ArithType::BF16 => Some(crate::rccl::NCCL_BFLOAT16),
                        _ => None,
                    };
                    if let Some(nccl_dt) = rccl_dtype {
                        rccl_handle.all_reduce_device(
                            out_ptr_val,
                            out_ptr_val,
                            total_elems,
                            nccl_dt,
                            stream_u64,
                            self.ordinal,
                        )?;
                    }
                }
            }

            return Ok(Box::new(out_storage));
        }

        // ── CPU fallback (non-F32 dtypes) ──────────────────────────────────
        let mut host_data: Vec<Vec<f32>> = Vec::with_capacity(partials.len());
        let mut n_cols_list: Vec<usize> = Vec::with_capacity(partials.len());
        for (storage, _placement) in partials {
            let data = storage.to_cpu_vec_f32()?;
            let n_cols = storage.shape().dims().get(1).copied().unwrap_or(0);
            host_data.push(data);
            n_cols_list.push(n_cols);
        }
        let slice_refs: Vec<(&[f32], usize)> = host_data
            .iter()
            .zip(n_cols_list.iter())
            .map(|(d, &nc)| (d.as_slice(), nc))
            .collect();

        let result =
            crate::kernels::comm_fuse::comm_fuse_fan_in(&slice_refs, m, n_total, partials[0].1)?;

        let out_shape = Shape::from_slice(&[result.shape.0, result.shape.1]);
        let out_storage = self.from_cpu(&result.data, &out_shape, DType::F32)?;
        Ok(out_storage)
    }
}

impl MemoryOps for RocmDevice {
    fn from_cpu_bytes(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        // GSQ-RCO convert-on-load: encode the 2.25 bpw packed weight into the
        // W4A4OstQuant blob on the HOST and upload only the lanes, so the packed
        // copy never lands in VRAM. Holding both is ~29 GB for the 27B (10.4
        // packed + ~18.5 lanes) — it fits neither one card nor two — while the
        // lanes alone (~18.5 GB) split cleanly. The repack is LOSSLESS (same
        // codes, same dequant; citycrow's round-trip tests pin it), so this is a
        // layout change, not a requant: outputs are bit-identical to the memo
        // path. Anything that fails the gate falls back to the packed upload and
        // the existing lazy memo below.
        if let Some(blob) = self.try_convert_gsq_rco_to_ostquant_blob(data, shape, &dtype) {
            let blob_dtype = DType {
                arith: ArithType::U8,
                storage: crate::DTypeStorage::W4A4OstQuant(grim_tensor::dtype::OstQuantConfig {
                    group_size: grim_quant::citycrow::CITYCROW_GROUP,
                }),
            };
            return RocmStorage::copy_from_host_raw_bytes(
                &blob,
                shape,
                blob_dtype,
                &self.allocator,
                self.ordinal,
            )
            .map(|s| Box::new(s) as Box<dyn BackendStorage>);
        }
        RocmStorage::copy_from_host_raw_bytes(data, shape, dtype, &self.allocator, self.ordinal)
            .map(|s| Box::new(s) as Box<dyn BackendStorage>)
    }

    fn alloc_storage(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        RocmStorage::alloc_gpu(shape, dtype, &self.allocator, self.ordinal)
            .map(|s| Box::new(s) as Box<dyn BackendStorage>)
    }

    fn copy_slice_into(
        &self,
        dst: &dyn BackendStorage,
        src: &dyn BackendStorage,
        dst_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        self.copy_slice_range(dst, dst_elem_offset, src, 0, count)
    }

    fn copy_slice_range(
        &self,
        dst: &dyn BackendStorage,
        dst_elem_offset: usize,
        src: &dyn BackendStorage,
        src_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        // P1-3: raw HIP ops below bind to the calling thread's current
        // device — pin to the owning ordinal (see matmul_op fix, 2026-08-23e).
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        // Accept both RocmStorage and RocmStorageView via the trait — views carry
        // a byte offset in their device_ptr, so the D2D copy lands correctly.
        let dst_ptr_base = dst
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_slice_range: dst lacks a device pointer".into()))?
            as *mut c_void;
        let src_ptr_base = src
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_slice_range: src lacks a device pointer".into()))?
            as *mut c_void;
        if dst.device_ordinal() != src.device_ordinal() {
            return Err(Error::Backend(format!(
                "copy_slice_range: cross-device D2D (dst ordinal {}, src ordinal {}) — \
                 use copy_via_route for routed transfers",
                dst.device_ordinal(),
                src.device_ordinal()
            )));
        }
        if dst_elem_offset + count > dst.shape().elem_count() {
            return Err(Error::Shape(format!(
                "copy_slice_range: dst overflow (offset={dst_elem_offset} + count={count} > {})",
                dst.shape().elem_count()
            )));
        }
        if src_elem_offset + count > src.shape().elem_count() {
            return Err(Error::Shape(format!(
                "copy_slice_range: src overflow (offset={src_elem_offset} + count={count} > {})",
                src.shape().elem_count()
            )));
        }
        // GRAVE Phase 1: element size follows the storage dtype — the f16 KV
        // arena has 2-byte elements; U8 has 1-byte elements; the old f32 hardcode
        // copied 4x the bytes and D2D-failed (or overread) on U8/f16 arenas.
        let elem_size = match dst.dtype().arith {
            grim_tensor::ArithType::U8 => 1usize,
            grim_tensor::ArithType::F16 | grim_tensor::ArithType::BF16 => 2usize,
            grim_tensor::ArithType::I64 => 8usize,
            _ => 4usize,
        };
        let bytes = count * elem_size;
        let dst_ptr = unsafe { dst_ptr_base.add(dst_elem_offset * elem_size) };
        let src_ptr = unsafe { (src_ptr_base as *const c_void).add(src_elem_offset * elem_size) };
        if std::env::var("GRIM_DEBUG_COPY").is_ok() {
            let mg = |x: &dyn BackendStorage| {
                x.as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>()
                    .map(|r| r.is_managed())
            };
            eprintln!(
                "[copy] dst_ptr={:p} src_ptr={:p} bytes={} dst_ord={} src_ord={} cur_dev={} \
                 self_ord={} capture={} dst_managed={:?} src_managed={:?} \
                 dst_dims={:?} src_dims={:?} dst_dtype={:?} src_dtype={:?} stream={:p}",
                dst_ptr,
                src_ptr,
                bytes,
                dst.device_ordinal(),
                src.device_ordinal(),
                self.current_device_for_trace(),
                self.ordinal,
                self.active_capture_stream().is_some(),
                mg(dst),
                mg(src),
                dst.shape().dims(),
                src.shape().dims(),
                dst.dtype().arith,
                src.dtype().arith,
                self.active_stream(),
            );
        }
        let st = unsafe {
            hipMemcpyAsync(
                dst_ptr,
                src_ptr,
                bytes,
                HipMemcpyKind::DeviceToDevice,
                self.active_stream(),
            )
        };
        if st != hipSuccess {
            // Async D2D was rejected for this copy. Try the synchronous form on
            // the null stream: some ROCm configurations refuse a D2D async copy
            // that hipMemcpy performs, and losing the async-ness here is a far
            // better outcome than failing the reshape and falling back to the
            // host. Report which path was taken.
            let st_sync =
                unsafe { hipMemcpy(dst_ptr, src_ptr, bytes, HipMemcpyKind::DeviceToDevice) };
            if std::env::var("GRIM_DEBUG_COPY").is_ok() {
                // The allocation byte count on each side is the load-bearing
                // number here, and NOTHING in the status separates the three
                // candidate causes: a src shorter than `bytes`, a dst shorter
                // than `bytes`, and pointers the current context cannot reach
                // all return hipErrorInvalidValue (1).
                let sb = src
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>();
                let db = dst
                    .as_any()
                    .downcast_ref::<crate::memory::storage::RocmStorage>();
                let sbytes = sb.map(|r| r.bytes());
                let dbytes = db.map(|r| r.bytes());
                eprintln!(
                    "[copy] REFUSED async={async_status} ({async_name}) sync={sync_status} ({sync_name}) \
                     need={bytes} src_bytes={sbytes:?} dst_bytes={dbytes:?} \
                     cur_dev={cur} self_ord={own} dst_ord={dord} src_ord={sord} capture={cap} \
                     src_managed={sb:?} dst_managed={db:?} \
                     dst={dst_ptr:p} src={src_ptr:p} src_dims={sd:?} dst_dims={dd:?}",
                    async_status = st,
                    async_name = crate::device::helpers::hip_status_name(st),
                    sync_status = st_sync,
                    sync_name = crate::device::helpers::hip_status_name(st_sync),
                    bytes = bytes,
                    sbytes = sbytes,
                    dbytes = dbytes,
                    cur = self.current_device_for_trace(),
                    own = self.ordinal,
                    dord = dst.device_ordinal(),
                    sord = src.device_ordinal(),
                    cap = self.active_capture_stream().is_some(),
                    sb = sb.map(|r| r.is_managed()),
                    db = db.map(|r| r.is_managed()),
                    dst_ptr = dst_ptr,
                    src_ptr = src_ptr,
                    sd = src.shape().dims(),
                    dd = dst.shape().dims(),
                );
            }
            if st_sync == hipSuccess {
                return Ok(());
            }
            // If the driver rejects hipMemcpy calls (e.g. virtual address translation quirk on unified memory),
            // launch the GPU grim_copy_bytes kernel directly.
            // 8-byte transfers if aligned, else byte-by-byte.
            let is_aligned8 = (((dst_ptr as u64) | (src_ptr as u64) | (bytes as u64)) & 7) == 0;
            let transfer_units = if is_aligned8 { bytes / 8 } else { bytes };
            let (grid, block) = crate::device::util::linear_launch(transfer_units.max(1));
            let mut d_raw = dst_ptr as u64;
            let mut s_raw = src_ptr as u64;
            let mut b_raw = bytes as u64;
            match self.launch_compute_kernel(
                "grim_copy_bytes",
                grid,
                block,
                &mut [
                    crate::device::util::arg(&mut d_raw),
                    crate::device::util::arg(&mut s_raw),
                    crate::device::util::arg(&mut b_raw),
                ],
            ) {
                Ok(stream) => {
                    let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                    let sync_res = unsafe { crate::device::handles::hipStreamSynchronize(stream) };
                    if sync_res == hipSuccess {
                        return Ok(());
                    }
                }
                Err(e) => {
                    if std::env::var("GRIM_DEBUG_COPY").is_ok()
                        || crate::device::util::is_debug_enabled()
                    {
                        eprintln!("[copy] grim_copy_bytes launch failed: {e}");
                    }
                }
            }
            return Err(Error::Backend(format!(
                "copy_slice_range: D2D refused — async {st} ({}), sync {st_sync} ({}), \
                 bytes={bytes} cur_dev={} self_ord={} src_dims={:?} dst_dims={:?}",
                crate::device::helpers::hip_status_name(st),
                crate::device::helpers::hip_status_name(st_sync),
                self.current_device_for_trace(),
                self.ordinal,
                src.shape().dims(),
                dst.shape().dims(),
            )));
        }
        Ok(())
    }
    /// Byte-counted D2D copy for packed KV pages.
    ///
    /// `copy_slice_range` derives the byte width from the storage dtype, so it
    /// cannot address packed data whose element is a fraction of a byte. This
    /// counts raw bytes, which is what a quantized page append needs.
    fn copy_bytes_into(
        &self,
        dst: &dyn BackendStorage,
        dst_byte_offset: usize,
        src: &dyn BackendStorage,
        src_byte_offset: usize,
        count: usize,
    ) -> Result<()> {
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dst_ptr = dst
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_bytes_into: dst lacks a device pointer".into()))?
            as *mut c_void;
        let src_ptr = src
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_bytes_into: src lacks a device pointer".into()))?
            as *const c_void;
        if dst.device_ordinal() != src.device_ordinal() {
            if std::env::var_os("GRIM_D2D_TRACE").is_some() {
                eprintln!(
                    "[d2d-cross] dst={} src={} bt={:?}",
                    dst.device_ordinal(),
                    src.device_ordinal(),
                    std::backtrace::Backtrace::force_capture()
                );
            }
            return Err(Error::Backend(format!(
                "copy_bytes_into: cross-device D2D (dst ordinal {}, src ordinal {})",
                dst.device_ordinal(),
                src.device_ordinal()
            )));
        }
        let dst_ptr = unsafe { dst_ptr.add(dst_byte_offset) };
        let src_ptr = unsafe { src_ptr.add(src_byte_offset) };
        let seam_stream = self.active_stream();
        let st = unsafe {
            hipMemcpyAsync(
                dst_ptr,
                src_ptr,
                count,
                HipMemcpyKind::DeviceToDevice,
                seam_stream,
            )
        };
        crate::device::compute::kernel_infra::trace_capture_state(
            "copy_bytes_into(D2D)",
            seam_stream,
        );
        if st != hipSuccess && self.is_capturing() {
            // During a capture bracket a failed async D2D used to fall through
            // to a SYNCHRONOUS hipMemcpy on the null stream: the copy EXECUTES
            // immediately (so the capture walk sees correct data and every
            // eager-vs-warmup comparison passes) but is never recorded, so the
            // replayed graph runs without it. Fail loudly instead.
            return Err(Error::Backend(format!(
                "copy_bytes_into: async D2D failed while capturing (hip status {st}, count={count}); \
                 a sync fallback here would execute outside the graph"
            )));
        }
        if st != hipSuccess {
            let st_sync =
                unsafe { hipMemcpy(dst_ptr, src_ptr, count, HipMemcpyKind::DeviceToDevice) };
            if st_sync == hipSuccess {
                return Ok(());
            }
            let is_aligned8 = (((dst_ptr as u64) | (src_ptr as u64) | (count as u64)) & 7) == 0;
            let transfer_units = if is_aligned8 { count / 8 } else { count };
            let (grid, block) = crate::device::util::linear_launch(transfer_units.max(1));
            let mut d_raw = dst_ptr as u64;
            let mut s_raw = src_ptr as u64;
            let mut b_raw = count as u64;
            match self.launch_compute_kernel(
                "grim_copy_bytes",
                grid,
                block,
                &mut [
                    crate::device::util::arg(&mut d_raw),
                    crate::device::util::arg(&mut s_raw),
                    crate::device::util::arg(&mut b_raw),
                ],
            ) {
                Ok(stream) => {
                    let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                    let sync_res = unsafe { crate::device::handles::hipStreamSynchronize(stream) };
                    if sync_res == hipSuccess {
                        return Ok(());
                    }
                }
                Err(e) => {
                    if std::env::var("GRIM_DEBUG_COPY").is_ok()
                        || crate::device::util::is_debug_enabled()
                    {
                        eprintln!("[copy_bytes_into] grim_copy_bytes launch failed: {e}");
                    }
                }
            }
            return Err(Error::Backend(format!(
                "copy_bytes_into: D2D refused — async {st}, sync {st_sync}, count={count}"
            )));
        }
        Ok(())
    }
}

impl GraphCaptureOps for RocmDevice {
    fn begin_graph_capture(&self, key: &str) -> Result<()> {
        self.begin_graph_capture(key)
    }

    fn end_graph_capture(&self, key: &str) -> Result<()> {
        self.end_graph_capture(key)
    }

    fn replay_graph(&self, key: &str) -> Result<bool> {
        self.replay_graph(key)
    }

    fn has_captured_graph(&self, key: &str) -> bool {
        self.has_captured_graph(key)
    }
}

impl RocmDevice {
    /// Launch GPU Speculative Rejection Sampling kernel.
    pub fn launch_speculative_rejection_sample(
        &self,
        target_probs_storage: &RocmStorage,
        draft_probs_storage: &RocmStorage,
        draft_tokens_storage: &RocmStorage,
        uniform_rands_storage: &RocmStorage,
        accepted_tokens_storage: &RocmStorage,
        accepted_lens_storage: &RocmStorage,
        batch_size: usize,
        num_draft_tokens: usize,
        vocab_size: usize,
    ) -> Result<*mut c_void> {
        let tp_ptr = target_probs_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: target_probs has no device ptr".into()))?;
        let dp_ptr = draft_probs_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: draft_probs has no device ptr".into()))?;
        let dt_ptr = draft_tokens_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: draft_tokens has no device ptr".into()))?;
        let ur_ptr = uniform_rands_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: uniform_rands has no device ptr".into()))?;
        let at_ptr = accepted_tokens_storage.device_ptr.ok_or_else(|| {
            Error::Backend("spec_sample: accepted_tokens has no device ptr".into())
        })?;
        let al_ptr = accepted_lens_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: accepted_lens has no device ptr".into()))?;

        let block_dim = HipDim3::new(256, 1, 1);
        let grid_dim = HipDim3::new(batch_size as u32, 1, 1);

        let mut tpptr = tp_ptr;
        let mut dpptr = dp_ptr;
        let mut dtptr = dt_ptr;
        let mut urptr = ur_ptr;
        let mut atptr = at_ptr;
        let mut alptr = al_ptr;
        let mut bs = batch_size as i32;
        let mut ndt = num_draft_tokens as i32;
        let mut vs = vocab_size as i32;

        self.launch_compute_kernel(
            "grim_speculative_rejection_sample",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut tpptr),
                arg(&mut dpptr),
                arg(&mut dtptr),
                arg(&mut urptr),
                arg(&mut atptr),
                arg(&mut alptr),
                arg(&mut bs),
                arg(&mut ndt),
                arg(&mut vs),
            ],
        )
    }

    /// Launch the rejection sampler and read the whole accept result back in
    /// ONE device-to-host copy.
    ///
    /// The packed kernel writes `[accepted_len, id0, id1, ...]` per batch row,
    /// so the count and the emitted ids arrive together (the caller used to
    /// need `al.to_cpu_vec_f32()` plus `at.to_cpu_vec_f32()` - two host
    /// round-trips per verify round). `packed_out_storage` must hold
    /// `batch_size * PackedAccept::row_stride(num_draft_tokens)` u32 words.
    ///
    /// The launch stream is synchronized before the readback: the copies are
    /// on a non-blocking stream, so a synchronous D2H is not implicitly
    /// ordered behind the kernel.
    pub fn launch_speculative_rejection_sample_packed(
        &self,
        target_probs_storage: &RocmStorage,
        draft_probs_storage: &RocmStorage,
        draft_tokens_storage: &RocmStorage,
        uniform_rands_storage: &RocmStorage,
        packed_out_storage: &RocmStorage,
        batch_size: usize,
        num_draft_tokens: usize,
        vocab_size: usize,
    ) -> Result<Vec<PackedAccept>> {
        if batch_size == 0 || vocab_size == 0 {
            return Err(Error::Backend(format!(
                "spec_sample: empty geometry batch={batch_size} vocab={vocab_size}"
            )));
        }
        let stride = PackedAccept::row_stride(num_draft_tokens);
        let need = batch_size
            .checked_mul(stride)
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| {
                Error::Backend("spec_sample: packed readback geometry overflows".into())
            })?;
        if packed_out_storage.bytes() < need {
            return Err(Error::Backend(format!(
                "spec_sample: packed readback has {} B < {need} B for batch {batch_size} x stride {stride}",
                packed_out_storage.bytes()
            )));
        }
        let tp_ptr = target_probs_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: target_probs has no device ptr".into()))?;
        let dp_ptr = draft_probs_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: draft_probs has no device ptr".into()))?;
        let dt_ptr = draft_tokens_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: draft_tokens has no device ptr".into()))?;
        let ur_ptr = uniform_rands_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: uniform_rands has no device ptr".into()))?;
        let pk_ptr = packed_out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("spec_sample: packed readback has no device ptr".into())
        })?;

        let block_dim = HipDim3::new(256, 1, 1);
        let grid_dim = HipDim3::new(batch_size as u32, 1, 1);
        let mut tpptr = tp_ptr;
        let mut dpptr = dp_ptr;
        let mut dtptr = dt_ptr;
        let mut urptr = ur_ptr;
        let mut pkptr = pk_ptr;
        let mut bs = batch_size as i32;
        let mut ndt = num_draft_tokens as i32;
        let mut vs = vocab_size as i32;
        let stream = self.launch_compute_kernel(
            "grim_speculative_rejection_sample_packed",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut tpptr),
                arg(&mut dpptr),
                arg(&mut dtptr),
                arg(&mut urptr),
                arg(&mut pkptr),
                arg(&mut bs),
                arg(&mut ndt),
                arg(&mut vs),
            ],
        )?;
        check_hip("spec_sample: stream sync before packed readback", unsafe {
            crate::hipStreamSynchronize(stream)
        })?;
        // Exactly one D2H for the whole accept result.
        let words = packed_out_storage.to_cpu_vec_u32()?;
        (0..batch_size)
            .map(|row| PackedAccept::from_row(&words, row, num_draft_tokens))
            .collect()
    }

    /// Launch GPU stochastic sampler (WI-X3): temperature + top-k + Gumbel-max
    /// on device; only the chosen token id crosses back to host.
    pub fn launch_sample_stochastic(
        &self,
        logits_storage: &RocmStorage,
        out_tokens_storage: &RocmStorage,
        temperature: f32,
        top_k: u32,
        seed: u64,
        batch_size: usize,
        vocab_size: usize,
    ) -> Result<*mut c_void> {
        let lg_ptr = logits_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("sample_stochastic: logits has no device ptr".into()))?;
        let ot_ptr = out_tokens_storage.device_ptr.ok_or_else(|| {
            Error::Backend("sample_stochastic: out_tokens has no device ptr".into())
        })?;

        let block_dim = HipDim3::new(256, 1, 1);
        let grid_dim = HipDim3::new(batch_size as u32, 1, 1);

        let mut lgptr = lg_ptr;
        let mut otptr = ot_ptr;
        let mut temp = temperature;
        let mut tk = top_k as i32;
        let mut sd = seed;
        let mut bs = batch_size as i32;
        let mut vs = vocab_size as i32;

        self.launch_compute_kernel(
            "grim_sample_stochastic",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut lgptr),
                arg(&mut otptr),
                arg(&mut temp),
                arg(&mut tk),
                arg(&mut sd),
                arg(&mut bs),
                arg(&mut vs),
            ],
        )
    }
}
impl RocmDevice {
    /// Host-side GSQ-RCO → W4A4OstQuant blob for convert-on-load.
    ///
    /// Returns `None` whenever conversion is not applicable — wrong scheme,
    /// non-2-D shape, or the arch/K gate fails — and the caller uploads the
    /// packed bytes exactly as before. `Err` from the encoder is also a
    /// fallback (None), never a load failure: the lazy memo path remains the
    /// reference and must keep working.
    fn try_convert_gsq_rco_to_ostquant_blob(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: &DType,
    ) -> Option<Vec<u8>> {
        if !matches!(
            dtype.storage,
            crate::DTypeStorage::KQuant(grim_tensor::KQuantScheme::GsqRco3p5)
        ) {
            return None;
        }
        let dims = shape.dims();
        if dims.len() != 2 {
            return None;
        }
        let (n, k) = (dims[0], dims[1]);
        // Same gate the W4A4OstQuant dispatch arm enforces at serve time —
        // converting a weight the arm would refuse would strand it.
        if crate::quantization::w4a4_ostquant_supported(
            crate::quantization::gcn_arch(&self.gpu_target),
            k,
        )
        .is_err()
        {
            return None;
        }
        let (qw, sc, zr) = self
            .encode_u4_lanes(data, n, k, grim_tensor::KQuantScheme::GsqRco3p5)
            .ok()?;
        // The blob layout launch_w4a4_ostquant_gemv_blob parses:
        // [u64 qw_len][qweight][u64 sc_len][scales][u64 zr_len][zeros].
        let mut blob = Vec::with_capacity(24 + qw.len() + sc.len() + zr.len());
        blob.extend_from_slice(&(qw.len() as u64).to_le_bytes());
        blob.extend_from_slice(&qw);
        blob.extend_from_slice(&(sc.len() as u64).to_le_bytes());
        blob.extend_from_slice(&sc);
        blob.extend_from_slice(&(zr.len() as u64).to_le_bytes());
        blob.extend_from_slice(&zr);
        Some(blob)
    }
}

#[cfg(test)]
mod packed_accept_tests {
    use super::*;

    /// Round trip through the kernel layout.
    #[test]
    fn packed_accept_round_trips() {
        let a = PackedAccept {
            accepted_len: 3,
            emitted_ids: vec![7, 8, 9],
        };
        let words = a.to_words();
        assert_eq!(words, vec![3, 7, 8, 9], "len at offset 0, then the ids");
        assert_eq!(PackedAccept::from_row(&words, 0, 2).unwrap(), a);
    }

    /// A length larger than a round can emit is refused, not truncated.
    #[test]
    fn packed_accept_refuses_an_out_of_range_len() {
        // max_ids = 3 for two drafts, but the kernel word says 4.
        let words = [4u32, 1, 2, 3];
        let err = PackedAccept::from_row(&words, 0, 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("accepted_len"), "{err}");
    }

    /// A short readback is an explicit error, never a silent partial result.
    #[test]
    fn packed_accept_refuses_a_short_buffer() {
        let words = [3u32, 1, 2]; // stride is 4, only 3 words present
        assert!(PackedAccept::from_row(&words, 0, 2).is_err());
        let empty: [u32; 0] = [];
        assert!(PackedAccept::from_row(&empty, 0, 2).is_err());
    }

    /// Rows are read at their stride, independently.
    #[test]
    fn packed_accept_reads_each_row_at_its_stride() {
        let words = [1u32, 42, 0, 0, 2, 7, 8, 0];
        let row0 = PackedAccept::from_row(&words, 0, 2).unwrap();
        assert_eq!((row0.accepted_len, row0.emitted_ids), (1, vec![42]));
        let row1 = PackedAccept::from_row(&words, 1, 2).unwrap();
        assert_eq!((row1.accepted_len, row1.emitted_ids), (2, vec![7, 8]));
        assert!(PackedAccept::from_row(&words, 2, 2).is_err());
    }

    /// The full round can accept: len == max_ids is legal.
    #[test]
    fn packed_accept_allows_the_full_round() {
        let words = [3u32, 5, 6, 7];
        let a = PackedAccept::from_row(&words, 0, 2).unwrap();
        assert_eq!(a.accepted_len, 3);
        assert_eq!(a.emitted_ids.len(), PackedAccept::max_ids(2));
    }
}
