//! Device storage abstraction for GPU VRAM buffers on CUDA devices.

use grim_tensor::dtype::{
    ArithType, BlockDtype, DType, FloatPackScheme, KQuantScheme, QuantProvenance,
    Storage as DTypeStorage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, Shape};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, MutexGuard};

use crate::device::cuda_device::CudaDevice;
use crate::device::handles::{
    cudaFree, cudaGetDevice, cudaMalloc, cudaMemcpy, cudaMemcpyDeviceToHost,
    cudaMemcpyHostToDevice, cudaMemset, cudaSetDevice, cudaSuccess,
};

// ---------- Device block reuse pool ----------

/// Upper bound on device memory cached per GPU ordinal. Blocks freed past the
/// cap are returned to the driver immediately, so a long-running process
/// cannot hoard VRAM.
pub(crate) const MAX_CACHED_BYTES_PER_ORDINAL: usize = 512 * 1024 * 1024;

/// Process-global cache of freed device blocks, keyed by `(ordinal, bytes)`.
///
/// Every block in here came from `cudaMalloc` and is owned by the pool until a
/// new `CudaStorage` takes it or [`trim_device_cache`] releases it. Lookup is
/// exact-size only: a request of `n` bytes never takes a block of another size.
///
/// Reuse is intentionally unsynchronized. All work on a device is issued on
/// that device's single blocking stream, so a kernel (or a legacy-default-
/// stream synchronous copy) that reuses a block is ordered after the last
/// kernel that used it. Callers that issue work on private non-blocking
/// streams must synchronize that stream before dropping storages it used.
struct GpuBlockPool {
    /// Free blocks per size class: oldest at the front, freshest at the back
    /// (reuse prefers the most recently freed block).
    blocks: HashMap<(usize, usize), VecDeque<u64>>,
    /// Bytes currently cached per ordinal (the sum of its `blocks`).
    cached_bytes: HashMap<usize, usize>,
}

impl GpuBlockPool {
    fn take(&mut self, ordinal: usize, bytes: usize) -> Option<u64> {
        let key = (ordinal, bytes);
        let block = self.blocks.get_mut(&key)?.pop_back()?;
        if self.blocks.get(&key).is_some_and(VecDeque::is_empty) {
            self.blocks.remove(&key);
        }
        let cached = self.cached_bytes.entry(ordinal).or_insert(0);
        *cached = cached.saturating_sub(bytes);
        Some(block)
    }

    /// Pops the oldest block of the size class holding the most bytes for
    /// `ordinal` (a per-class FIFO approximation of global LRU).
    fn evict_one(&mut self, ordinal: usize) -> Option<u64> {
        let key = self
            .blocks
            .iter()
            .filter(|((o, _), blocks)| *o == ordinal && !blocks.is_empty())
            .max_by_key(|((_, bytes), blocks)| bytes.saturating_mul(blocks.len()))
            .map(|(key, _)| *key)?;
        let blocks = self.blocks.get_mut(&key)?;
        let block = blocks.pop_front()?;
        if blocks.is_empty() {
            self.blocks.remove(&key);
        }
        let cached = self.cached_bytes.entry(ordinal).or_insert(0);
        *cached = cached.saturating_sub(key.1);
        Some(block)
    }

    /// Caches `block`, evicting oldest blocks while over the cap. Returns the
    /// blocks the caller must release (the evicted ones, or `block` itself
    /// when it cannot be cached).
    fn recycle(&mut self, ordinal: usize, bytes: usize, block: u64) -> Vec<u64> {
        if bytes == 0 || bytes > MAX_CACHED_BYTES_PER_ORDINAL {
            return vec![block];
        }
        let mut released = Vec::new();
        while self.cached_bytes.get(&ordinal).copied().unwrap_or(0) + bytes
            > MAX_CACHED_BYTES_PER_ORDINAL
        {
            match self.evict_one(ordinal) {
                Some(evicted) => released.push(evicted),
                None => break,
            }
        }
        if self.cached_bytes.get(&ordinal).copied().unwrap_or(0) + bytes
            <= MAX_CACHED_BYTES_PER_ORDINAL
        {
            self.blocks
                .entry((ordinal, bytes))
                .or_default()
                .push_back(block);
            *self.cached_bytes.entry(ordinal).or_insert(0) += bytes;
        } else {
            released.push(block);
        }
        released
    }

    /// Removes every cached block for `ordinal`, returning them for release.
    fn drain_ordinal(&mut self, ordinal: usize) -> Vec<u64> {
        self.cached_bytes.remove(&ordinal);
        let mut drained = Vec::new();
        self.blocks.retain(|(o, _), blocks| {
            if *o == ordinal {
                drained.extend(blocks.drain(..));
                false
            } else {
                true
            }
        });
        drained
    }

    /// Removes every cached block, grouped by the ordinal it belongs to.
    fn drain_all(&mut self) -> Vec<(usize, Vec<u64>)> {
        self.cached_bytes.clear();
        let mut drained: HashMap<usize, Vec<u64>> = HashMap::new();
        for ((ordinal, _), blocks) in self.blocks.drain() {
            drained.entry(ordinal).or_default().extend(blocks);
        }
        drained.into_iter().collect()
    }
}

static GPU_POOL: LazyLock<Mutex<GpuBlockPool>> = LazyLock::new(|| {
    Mutex::new(GpuBlockPool {
        blocks: HashMap::new(),
        cached_bytes: HashMap::new(),
    })
});

fn pool_lock() -> MutexGuard<'static, GpuBlockPool> {
    GPU_POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Releases `blocks` (allocated on `ordinal`) to the driver.
///
/// Called only after the pool lock is dropped: cudaFree synchronizes with
/// pending work and must never run under the pool mutex.
fn release_blocks(ordinal: usize, blocks: &[u64]) {
    if blocks.is_empty() {
        return;
    }
    // SAFETY: every pointer came from cudaMalloc and is owned by the pool, not
    // by any live storage. The current device is saved and restored so this
    // does not retarget the caller's subsequent work.
    unsafe {
        let mut previous: i32 = 0;
        let restore = cudaGetDevice(&mut previous) == cudaSuccess;
        let _ = cudaSetDevice(ordinal as i32);
        for &block in blocks {
            let _ = cudaFree(block as *mut c_void);
        }
        if restore {
            let _ = cudaSetDevice(previous);
        }
    }
}

/// Releases every block cached by the device memory pool, returning its VRAM
/// to the driver. Live tensors are unaffected; subsequent allocations start
/// from an empty cache.
pub fn trim_device_cache() {
    let drained = pool_lock().drain_all();
    for (ordinal, blocks) in drained {
        release_blocks(ordinal, &blocks);
    }
}

/// Bytes currently cached for `ordinal` (test-only introspection).
#[cfg(test)]
pub(crate) fn pooled_bytes(ordinal: usize) -> usize {
    pool_lock()
        .blocks
        .iter()
        .filter(|((o, _), _)| *o == ordinal)
        .map(|((_, bytes), blocks)| bytes * blocks.len())
        .sum()
}

/// Returns a device pointer for `bytes` on `ordinal`: a cached block of
/// exactly that size when one is free, otherwise a fresh `cudaMalloc`.
///
/// On malloc failure the ordinal's cache is released and the allocation is
/// retried once, so a caller that is holding the last blocks in the pool can
/// still make progress.
fn alloc_device_bytes(bytes: usize, ordinal: usize) -> Result<u64> {
    let cached = pool_lock().take(ordinal, bytes);
    if let Some(block) = cached {
        return Ok(block);
    }

    // SAFETY: `dev_ptr` is a valid out-pointer and cudaMalloc transfers
    // ownership of the returned allocation to us.
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let mut res = unsafe { cudaMalloc(&mut dev_ptr, bytes) };
    if res != cudaSuccess {
        unsafe {
            let _ = crate::device::handles::cudaDeviceSynchronize();
        }
        let released = pool_lock().drain_ordinal(ordinal);
        release_blocks(ordinal, &released);
        // SAFETY: as above; the retry runs after cached blocks were returned
        // to the driver.
        res = unsafe { cudaMalloc(&mut dev_ptr, bytes) };
    }
    if res != cudaSuccess {
        return Err(Error::Backend(format!(
            "cudaMalloc failed to allocate {} bytes with error {}",
            bytes, res
        )));
    }
    Ok(dev_ptr as u64)
}

/// Returns the byte size of a DType.
pub(crate) fn dtype_byte_size(dtype: &DType) -> usize {
    match dtype.arith {
        ArithType::F32 | ArithType::U32 => 4,
        ArithType::F16 | ArithType::BF16 => 2,
        ArithType::I64 => 8,
        ArithType::U8 => 1,
    }
}

/// Stages a CUDA-resident packed quantized buffer to a host `Vec<u8>` via `cudaMemcpy` (D→H).
pub(crate) fn stage_packed_bytes(packed: &CudaStorage) -> Result<Vec<u8>> {
    let dev_ptr = CudaDevice::dev_ptr_or_err("stage_packed_bytes", packed)? as *const c_void;
    let mut raw = vec![0u8; packed.bytes];
    let res = unsafe {
        cudaMemcpy(
            raw.as_mut_ptr() as *mut c_void,
            dev_ptr as *mut c_void,
            packed.bytes,
            cudaMemcpyDeviceToHost,
        )
    };
    if res != cudaSuccess {
        return Err(Error::Backend(format!(
            "stage_packed_bytes: cudaMemcpy D→H failed with error code {}",
            res
        )));
    }
    Ok(raw)
}

/// Reads a length-prefixed segment from `bytes` starting at `*cursor`.
pub(crate) fn read_length_prefixed(bytes: &[u8], cursor: &mut usize) -> Result<Vec<u8>> {
    let header_end = cursor
        .checked_add(8)
        .ok_or_else(|| Error::Backend("read_length_prefixed: header offset overflow".into()))?;
    if bytes.len() < header_end {
        return Err(Error::Backend(
            "read_length_prefixed: truncated segment length prefix".into(),
        ));
    }
    let len = u64::from_le_bytes(bytes[*cursor..header_end].try_into().unwrap()) as usize;
    *cursor = header_end;
    let seg_end = cursor
        .checked_add(len)
        .ok_or_else(|| Error::Backend("read_length_prefixed: segment length overflow".into()))?;
    if bytes.len() < seg_end {
        return Err(Error::Backend(format!(
            "read_length_prefixed: truncated segment (expected {len} bytes)"
        )));
    }
    let segment = bytes[*cursor..seg_end].to_vec();
    *cursor = seg_end;
    Ok(segment)
}

/// Host-side dequantization of CUDA-resident packed storage.
pub(crate) fn cuda_dequant_quantized_storage(
    b_bytes: &[u8],
    _b_scales: Option<&[f32]>,
    elem_count: usize,
    dtype: &DType,
) -> Result<Vec<f32>> {
    match &dtype.storage {
        DTypeStorage::KQuant(scheme) => match scheme {
            KQuantScheme::Q2K => grim_quant::dequant_q2k(b_bytes, elem_count),
            KQuantScheme::Q3K => grim_quant::dequant_q3k(b_bytes, elem_count),
            KQuantScheme::Q4K => grim_quant::dequant_q4k(b_bytes, elem_count),
            KQuantScheme::Q5K => grim_quant::dequant_q5k(b_bytes, elem_count),
            KQuantScheme::Q6K => grim_quant::dequant_q6k(b_bytes, elem_count),
            KQuantScheme::Q80 => grim_quant::dequant_q80(b_bytes, elem_count),
            KQuantScheme::IQ4NL => grim_quant::dequant_iq4nl(b_bytes, elem_count),
            KQuantScheme::IQ4XS => grim_quant::dequant_iq4xs(b_bytes, elem_count),
            KQuantScheme::IQ3XXS => grim_quant::dequant_iq3xxs(b_bytes, elem_count),
            KQuantScheme::IQ3S => grim_quant::dequant_iq3s(b_bytes, elem_count),
            KQuantScheme::IQ2XXS => grim_quant::dequant_iq2xxs(b_bytes, elem_count),
            KQuantScheme::IQ2XS => grim_quant::dequant_iq2xs(b_bytes, elem_count),
            KQuantScheme::IQ2S => grim_quant::dequant_iq2s(b_bytes, elem_count),
            // IQ1_S/IQ1_M (tags 19/29): the same host dequants the CPU and
            // Vulkan backends use. Added so the CUDA match is exhaustive after
            // the IQ1 variants landed; the dequant is host-side here, so no
            // CUDA kernel is implied.
            KQuantScheme::IQ1S => grim_quant::dequant_iq1s(b_bytes, elem_count),
            KQuantScheme::IQ1M => grim_quant::dequant_iq1_m(b_bytes, elem_count),
            // Upstream Q2_0 (tag 42). No CUDA dequant kernel exists; this path
            // runs on the host, so weights land back in VRAM as f32.
            KQuantScheme::Q2_0 => grim_quant::dequant_q2_0(b_bytes, elem_count),
            KQuantScheme::GsqRco3p5 => grim_quant::dequant_gsq_rco_3p5(b_bytes, elem_count),
        },
        DTypeStorage::FloatPack(scheme) => match scheme {
            FloatPackScheme::Fp4 => grim_quant::dequant_fp4(b_bytes, elem_count),
            FloatPackScheme::Nf4 => grim_quant::dequant_nf4(b_bytes, elem_count),
            FloatPackScheme::Fp8 => grim_quant::dequant_fp8(b_bytes, elem_count),
            FloatPackScheme::TreePie => {
                Ok(grim_quant::tree_pie::dequant_tree_pie_bytes(b_bytes, elem_count))
            }
            // Blocked WhiteRaven layout: CUDA has no WhiteRaven kernel and its
            // B convention is [K, N] while the blocked layout is defined over
            // [N, K] tiles, so unblocking here would need geometry this
            // function does not carry. Refuse loudly rather than serve
            // transposed weights (GreyRaven precedent two arms down).
            FloatPackScheme::Fp8Blocked16 => Err(Error::Unimplemented(
                "Fp8Blocked16 host dequant is not implemented on CUDA: the blocked layout is [N, K]-tiled and CUDA stores B as [K, N]".into(),
            )),
            FloatPackScheme::MxFp4 => grim_quant::dequant_mxfp4(b_bytes, elem_count),
            FloatPackScheme::MxFp8 => grim_quant::dequant_mxfp8(b_bytes, elem_count),
            FloatPackScheme::NvFp4 => grim_quant::dequant_nvfp4(b_bytes, elem_count),
            FloatPackScheme::NutFp4 => grim_quant::dequant_nutcracker(b_bytes, elem_count),
        },
        DTypeStorage::Block(bd) => match bd {
            BlockDtype::Fp4 | BlockDtype::Fp4Block16 => {
                grim_quant::dequant_fp4_block16(b_bytes, elem_count)
            }
            BlockDtype::Nf4 => grim_quant::dequant_nf4(b_bytes, elem_count),
            BlockDtype::Fp8 | BlockDtype::Fp8Block16 => {
                grim_quant::dequant_fp8_block16(b_bytes, elem_count)
            }
            // Self-describing blob: the 128x128 scale grid rides with the codes.
            BlockDtype::Fp8Block128 => grim_quant::dequant_fp8_block128(b_bytes),
            // Legacy GGUF Q4_0 (18 B blocks, w = (q - 8) * scale) — same
            // host decode the vulkan quant_ops arm uses.
            BlockDtype::Q4_0 => grim_quant::dequant_q4_0(b_bytes, elem_count),
            BlockDtype::Q4_1 => grim_quant::dequant_q4_1(b_bytes, elem_count),
            // GreyRaven 2:4: the packed form exists (`pack_grey_raven`) and the
            // host decodes it (`dequant_grey_raven`); what does not exist is a
            // CUDA kernel route. Unimplemented rather than a dense fallback:
            // compacted survivors plus packed metadata reinterpreted as a
            // dense code plane yields finite, plausible, wrong weights.
            BlockDtype::Fp8Sparse24 => Err(Error::Unimplemented(
                "GreyRaven 2:4 has no CUDA kernel route yet (host decode via dequant_grey_raven only)".to_string(),
            )),
            // GreyRaven-HW tiled: HW order + sidx words. Host-decodable
            // (`dequant_grey_raven_hw`); no CUDA kernel consumes it.
            BlockDtype::Fp8Sparse24Hw => Err(Error::Unimplemented(
                "GreyRaven-HW has no CUDA kernel route yet (host decode via dequant_grey_raven_hw only)".to_string(),
            )),
            // ForestRaven: per-row absmax INT8, framed blob. Host-decodable
            // (`dequant_forest`); no CUDA kernel consumes it yet.
            BlockDtype::Int8PerChannel => Err(Error::Unimplemented(
                "ForestRaven INT8 has no CUDA kernel route yet (host decode via dequant_forest only)".to_string(),
            )),
            BlockDtype::Pq2_0 => Err(Error::Unimplemented(
                "Prism PQ2_0 has no CUDA kernel route yet (host decode via dequant_pq2_0 only)".to_string(),
            )),
        },
        DTypeStorage::ResidualPacked(cfg) => Err(Error::Unimplemented(format!(
            "quantized_matmul_backward_dx: ResidualPacked (bpw {}) host dequant not implemented; \
             this layout requires a fused device kernel",
            cfg.bpw
        ))),
        DTypeStorage::GroupInt(_) => Err(Error::Unimplemented(
            "quantized_matmul_backward_dx: GroupInt storage is dequantized to F32 at load time \
             on CUDA and does not reach the fused path"
                .into(),
        )),
        DTypeStorage::Native => Err(Error::Backend(format!(
            "quantized_matmul_backward_dx: expected quantized b, got Native ({:?})",
            dtype
        ))),
        _ => Err(Error::Unimplemented(format!(
            "quantized_matmul_backward_dx: host dequant for storage {:?} not implemented",
            dtype.storage
        ))),
    }
}

/// CUDA tensor storage.
#[derive(Debug)]
pub struct CudaStorage {
    pub(crate) device_ptr: Option<u64>,
    pub(crate) bytes: usize,
    pub(crate) shape: Shape,
    pub(crate) dtype: DType,
    pub(crate) provenance: QuantProvenance,
    pub(crate) ordinal: usize,
}

impl CudaStorage {
    /// Allocates GPU memory sized to exactly `byte_len` bytes.
    pub fn alloc_gpu_bytes(
        shape: &Shape,
        dtype: DType,
        byte_len: usize,
        device_ordinal: usize,
    ) -> Result<Self> {
        let select_res = unsafe { cudaSetDevice(device_ordinal as i32) };
        if select_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaSetDevice failed for device {}",
                device_ordinal
            )));
        }

        let dev_ptr = alloc_device_bytes(byte_len, device_ordinal)?;

        Ok(Self {
            device_ptr: Some(dev_ptr),
            bytes: byte_len,
            shape: shape.clone(),
            dtype,
            provenance: QuantProvenance::GrimNative,
            ordinal: device_ordinal,
        })
    }

    /// Allocates GPU memory on a CUDA device.
    pub fn alloc_gpu(shape: &Shape, dtype: DType, device_ordinal: usize) -> Result<Self> {
        let bytes = shape
            .elem_count()
            .checked_mul(dtype_byte_size(&dtype))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "alloc_gpu: byte count overflow for shape {:?} dtype {:?}",
                    shape, dtype
                ))
            })?;

        let select_res = unsafe { cudaSetDevice(device_ordinal as i32) };
        if select_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaSetDevice failed for device {}",
                device_ordinal
            )));
        }

        let dev_ptr = alloc_device_bytes(bytes, device_ordinal)?;

        Ok(Self {
            device_ptr: Some(dev_ptr),
            bytes,
            shape: shape.clone(),
            dtype,
            provenance: QuantProvenance::GrimNative,
            ordinal: device_ordinal,
        })
    }

    /// Zeroes the backing GPU buffer.
    pub fn fill_zeroes(&self) -> Result<()> {
        let dev_ptr = match self.device_ptr {
            Some(p) => p as *mut c_void,
            None => return Ok(()),
        };
        if unsafe { cudaSetDevice(self.ordinal as i32) } != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaSetDevice failed for device {}",
                self.ordinal
            )));
        }
        let res = unsafe { cudaMemset(dev_ptr, 0, self.bytes) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaMemset failed to zero {} bytes (err {})",
                self.bytes, res
            )));
        }
        Ok(())
    }

    /// Copies host data to GPU via cudaMemcpy.
    pub fn copy_from_host(
        host_data: &[f32],
        shape: &Shape,
        dtype: DType,
        device_ordinal: usize,
    ) -> Result<Self> {
        let storage = Self::alloc_gpu(shape, dtype, device_ordinal)?;
        let dev_ptr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("CudaStorage::copy_from_host: allocation has no device pointer".into()))?
            as *mut c_void;

        let res = unsafe {
            cudaMemcpy(
                dev_ptr,
                host_data.as_ptr() as *const c_void,
                storage.bytes,
                cudaMemcpyHostToDevice,
            )
        };
        if res != cudaSuccess {
            // `storage` owns the block: its Drop returns it to the pool. A
            // manual cudaFree here would leave a dangling pointer in the pool.
            return Err(Error::Backend(format!(
                "cudaMemcpyHostToDevice failed with error code {}",
                res
            )));
        }

        Ok(storage)
    }

    /// Copies raw packed bytes from host memory to GPU.
    pub fn copy_from_host_raw_bytes(
        host_bytes: &[u8],
        shape: &Shape,
        dtype: DType,
        device_ordinal: usize,
    ) -> Result<Self> {
        let storage = Self::alloc_gpu_bytes(shape, dtype, host_bytes.len(), device_ordinal)?;
        let dev_ptr = storage.device_ptr.ok_or_else(|| {
            Error::Backend("copy_from_host_raw_bytes: device_ptr is null after alloc".into())
        })? as *mut c_void;

        let res = unsafe {
            cudaMemcpy(
                dev_ptr,
                host_bytes.as_ptr() as *const c_void,
                host_bytes.len(),
                cudaMemcpyHostToDevice,
            )
        };
        if res != cudaSuccess {
            // `storage` owns the block: its Drop returns it to the pool. A
            // manual cudaFree here would leave a dangling pointer in the pool.
            return Err(Error::Backend(format!(
                "cudaMemcpyHostToDevice (raw bytes) failed with error code {}",
                res
            )));
        }

        Ok(storage)
    }

    /// Returns the tensor shape.
    pub fn shape_metadata(&self) -> &Shape {
        &self.shape
    }

    /// Returns the device ordinal.
    pub fn device_ordinal(&self) -> usize {
        self.ordinal
    }

    /// Returns the device pointer if allocated.
    pub fn device_ptr(&self) -> Option<u64> {
        self.device_ptr
    }

    /// Returns the storage size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Download the raw packed bytes into a host `Vec<u8>`.
    pub fn copy_to_host_raw_bytes(&self) -> Result<Vec<u8>> {
        let dev_ptr = self
            .device_ptr
            .ok_or_else(|| Error::Backend("CudaStorage has no valid device pointer".into()))?
            as *const c_void;
        let mut host = vec![0u8; self.bytes];
        let res = unsafe {
            cudaMemcpy(
                host.as_mut_ptr() as *mut c_void,
                dev_ptr,
                self.bytes,
                cudaMemcpyDeviceToHost,
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaMemcpyDeviceToHost failed with error code {}",
                res
            )));
        }
        Ok(host)
    }
}

impl Drop for CudaStorage {
    fn drop(&mut self) {
        if let Some(ptr_val) = self.device_ptr.take() {
            if ptr_val != 0 {
                // Return the block to the reuse pool; only blocks evicted past
                // the cap (or rejected because they are too large) go back to
                // the driver.
                let released = pool_lock().recycle(self.ordinal, self.bytes, ptr_val);
                release_blocks(self.ordinal, &released);
            }
        }
    }
}

impl BackendStorage for CudaStorage {
    fn dtype(&self) -> DType {
        self.dtype.clone()
    }

    fn provenance(&self) -> QuantProvenance {
        self.provenance.clone()
    }

    fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Copies GPU buffer to host as F32 vector.
    fn to_cpu_vec_f32(&self) -> Result<Vec<f32>> {
        let dev_ptr = self
            .device_ptr
            .ok_or_else(|| Error::Backend("CudaStorage has no valid device pointer".into()))?
            as *mut c_void;

        let elem_count = self.shape.elem_count();

        if self.dtype.is_quantized() {
            if self.device_ptr.is_some() {
                if let Ok(dev) = CudaDevice::new(self.ordinal) {
                    if let Ok(f32_storage) = dev.dequantize_on_device(self) {
                        let mut host_data = vec![0.0f32; elem_count];
                        let res = unsafe {
                            cudaMemcpy(
                                host_data.as_mut_ptr() as *mut c_void,
                                CudaDevice::dev_ptr_or_err("to_cpu_vec_f32(gpu)", &f32_storage)?
                                    as *mut c_void,
                                f32_storage.bytes,
                                cudaMemcpyDeviceToHost,
                            )
                        };
                        if res == cudaSuccess {
                            drop(f32_storage);
                            return Ok(host_data);
                        }
                    }
                }
            }

            let mut raw = vec![0u8; self.bytes];
            let res = unsafe {
                cudaMemcpy(
                    raw.as_mut_ptr() as *mut c_void,
                    dev_ptr,
                    self.bytes,
                    cudaMemcpyDeviceToHost,
                )
            };
            if res != cudaSuccess {
                return Err(Error::Backend(format!(
                    "cudaMemcpyDeviceToHost (quantized) failed with error code {}",
                    res
                )));
            }
            let b_scales = <CudaStorage as BackendStorage>::quant_scales(self);
            return cuda_dequant_quantized_storage(&raw, b_scales, elem_count, &self.dtype);
        }

        let mut host_data = vec![0.0f32; elem_count];
        let res = unsafe {
            cudaMemcpy(
                host_data.as_mut_ptr() as *mut c_void,
                dev_ptr,
                self.bytes,
                cudaMemcpyDeviceToHost,
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaMemcpyDeviceToHost failed with error code {}",
                res
            )));
        }

        Ok(host_data)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn device_ordinal(&self) -> u32 {
        self.ordinal as u32
    }

    fn device_ptr(&self) -> Option<u64> {
        self.device_ptr
    }
}

impl grim_tensor::scythe::RingWrite for CudaStorage {
    fn write_bytes(&self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        let ptr = self
            .device_ptr
            .ok_or_else(|| Error::Backend("ring write: storage has no device pointer".into()))?;
        let dst = (ptr as usize + byte_offset) as *mut c_void;
        let res = unsafe {
            cudaMemcpy(
                dst,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                cudaMemcpyHostToDevice,
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "ring write: cudaMemcpy H2D failed with error code {res}"
            )));
        }
        Ok(())
    }

    fn write_u32(&self, elem_offset: usize, value: u32) -> Result<()> {
        self.write_bytes(elem_offset * 4, &value.to_le_bytes())
    }
}

