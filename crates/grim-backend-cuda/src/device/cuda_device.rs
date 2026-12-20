//! Primary `CudaDevice` struct and mathematical tensor trait implementations.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex};

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::DType;
use grim_tensor::error::{Error, Result};
pub use grim_tensor::{
    AttentionOps, AutogradOps, BackendDevice, BackendStorage, CollectiveOps, CoreTensorOps,
    ElementwiseOps, FusionOps, GraphCaptureOps, MemoryOps, OptimizerOps, QuantOps, RecurrentOps,
    SamplingOps, Shape,
};

use crate::autotune::{CudaAutotuner, CudaTileConfig, GemmOp};
use crate::caps::CudaCaps;
use crate::device::cublas::CublasHandle;
use crate::device::handles::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT,
    CUBLAS_STATUS_SUCCESS, CUfunction, CUstream, CudaHandle, cuFuncSetAttribute, cuLaunchKernel,
    cuModuleGetFunction, cublasCreate_v2, cublasDestroy_v2, cublasSetStream, cudaDeviceGetAttribute,
    cudaGetDevice, cudaGetDeviceCount, cudaMemGetInfo, cudaSetDevice, cudaStreamCreate,
    cudaStreamDestroy, cudaStreamIsCapturing, cudaSuccess,
};
use crate::device::jit_cache::compile_and_load_kernel;
use crate::device::parallel_comm::ParallelCommunicator;
use crate::graph_capture::GraphCaptureManager;
use crate::kernels::registry::KernelId;
use crate::memory::storage::CudaStorage;

/// Lazily-initialized pool of one `CudaDevice` per ordinal, so every caller - in particular `to_cpu_vec_f32` on quantized
/// weights - reuses a single cuBLAS handle per GPU instead of creating (and leaking) one per tensor.
static DEVICE_POOL: LazyLock<Mutex<HashMap<usize, CudaDevice>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Owns a device `CUstream` shared by every clone of a pooled `CudaDevice`.
/// The stream is destroyed exactly once, when the last `CudaDevice` clone
/// holding this `Arc` is dropped.
#[derive(Debug)]
pub(crate) struct OwnedStream(pub(crate) CUstream);

// SAFETY: a `CUstream` is an opaque handle to driver-owned state; the CUDA
// driver serializes work submitted to it from multiple threads.
unsafe impl Send for OwnedStream {}
unsafe impl Sync for OwnedStream {}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `cudaStreamCreate` and is destroyed
            // exactly once here, after all work on it has been ordered by the
            // blocking-stream semantics.
            unsafe {
                let _ = cudaStreamDestroy(self.0);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct CudaDevice {
    pub(crate) ordinal: usize,
    pub caps: CudaCaps,
    pub autotuner: CudaAutotuner,
    pub(crate) cublas_handle: Arc<Mutex<Option<CublasHandle>>>,
    /// The owned stream every kernel launch, cuBLAS call and captured copy on
    /// this device is issued on. Shared across clones of the pooled device.
    pub(crate) stream: Arc<OwnedStream>,
    /// Named graph capture sessions and their instantiated graphs, shared
    /// across clones of the pooled device.
    pub(crate) graph_capture: Arc<GraphCaptureManager>,
    /// Tensor-parallel communicator attached after construction
    /// (`set_parallel_comm`), shared across clones of the pooled device.
    pub(crate) parallel_comm: Arc<Mutex<Option<Arc<ParallelCommunicator>>>>,
}

// SAFETY: `CudaDevice` contains `usize`, `CudaCaps`, `CudaAutotuner` (Mutex-guarded HashMap), `Arc<Mutex<Option<CublasHandle>>>`, `Arc<OwnedStream>`, `Arc<GraphCaptureManager>` and `Arc<Mutex<Option<Arc<ParallelCommunicator>>>>`.
// All fields are `Send + Sync` by construction; the CUDA driver serializes concurrent use.
unsafe impl Send for CudaDevice {}
unsafe impl Sync for CudaDevice {}

impl CudaDevice {
    /// Returns a `CudaDevice` for the given ordinal, reusing a single pooled
    /// device (and its cuBLAS handle) per ordinal.
    pub fn new(ordinal: usize) -> Result<Self> {
        let mut pool = DEVICE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(dev) = pool.get(&ordinal) {
            return Ok(dev.clone());
        }
        let set_res = unsafe { cudaSetDevice(ordinal as i32) };
        if set_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaSetDevice failed for device {ordinal} (code {set_res})"
            )));
        }
        // One blocking (default-flag) stream per pooled device: blocking-stream
        // semantics keep ordering correct with legacy-default-stream work such
        // as synchronous cudaMemcpy calls elsewhere in the crate.
        let mut raw_stream: CUstream = std::ptr::null_mut();
        let stream_res = unsafe { cudaStreamCreate(&mut raw_stream) };
        if stream_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaStreamCreate failed for device {ordinal} (code {stream_res})"
            )));
        }
        let stream = Arc::new(OwnedStream(raw_stream));
        let mut handle_ptr: *mut c_void = std::ptr::null_mut();
        let cublas_handle = unsafe {
            if cublasCreate_v2(&mut handle_ptr) == CUBLAS_STATUS_SUCCESS {
                if cublasSetStream(handle_ptr, stream.0) == CUBLAS_STATUS_SUCCESS {
                    Some(CublasHandle(handle_ptr, ordinal))
                } else {
                    let _ = cublasDestroy_v2(handle_ptr);
                    None
                }
            } else {
                None
            }
        };
        let caps = unsafe {
            let mut major = 0i32;
            let mut minor = 0i32;
            let mut sm_count = 0i32;
            let mut shared_mem = 0i32;
            let mut max_threads = 0i32;
            let mut pitch = 0i32;

            if cudaDeviceGetAttribute(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                ordinal as i32,
            ) == cudaSuccess
                && cudaDeviceGetAttribute(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    ordinal as i32,
                ) == cudaSuccess
            {
                cudaDeviceGetAttribute(
                    &mut sm_count,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    ordinal as i32,
                );
                cudaDeviceGetAttribute(
                    &mut shared_mem,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    ordinal as i32,
                );
                cudaDeviceGetAttribute(
                    &mut max_threads,
                    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    ordinal as i32,
                );
                cudaDeviceGetAttribute(
                    &mut pitch,
                    CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT,
                    ordinal as i32,
                );

                let mut total_mem = 0usize;
                let mut free_mem = 0usize;
                cudaMemGetInfo(&mut free_mem, &mut total_mem);

                CudaCaps {
                    device_name: format!("CUDA Device {ordinal}"),
                    ordinal,
                    compute_major: major as u32,
                    compute_minor: minor as u32,
                    multi_processor_count: sm_count.max(1) as u32,
                    total_global_mem: total_mem as u64,
                    shared_mem_per_block: shared_mem.max(49152) as u32,
                    max_threads_per_block: max_threads.max(1024) as u32,
                    max_grid_dims: [2147483647, 65535, 65535],
                    mem_pitch: pitch.max(512) as u64,
                    epoch: CudaCaps::current_epoch(),
                }
            } else {
                CudaCaps::probe_default(ordinal, format!("CUDA Device {ordinal}"), 8, 9)
            }
        };
        let autotuner = CudaAutotuner::new();
        autotuner.load_cache(&caps);
        let dev = Self {
            ordinal,
            caps,
            autotuner,
            cublas_handle: Arc::new(Mutex::new(cublas_handle)),
            stream,
            graph_capture: Arc::new(GraphCaptureManager::default()),
            parallel_comm: Arc::new(Mutex::new(None)),
        };
        pool.insert(ordinal, dev.clone());
        Ok(dev)
    }

    /// Test-only: a device for `ordinal` whose stream is a private,
    /// non-blocking `CUstream` instead of the pooled one.
    ///
    /// Stream capture applies to the whole stream, so a test that captures
    /// must not share the pooled stream with tests running in parallel. A
    /// non-blocking stream also stays out of the legacy default stream's
    /// implicit synchronization, so concurrent synchronous copies elsewhere
    /// are unaffected while capture is active.
    #[cfg(test)]
    pub(crate) fn with_private_stream(ordinal: usize) -> Result<Self> {
        use crate::device::handles::{cudaStreamCreateWithFlags, cudaStreamNonBlocking};

        let base = Self::new(ordinal)?;
        let set_res = unsafe { cudaSetDevice(ordinal as i32) };
        if set_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaSetDevice failed for device {ordinal} (code {set_res})"
            )));
        }
        let mut raw_stream: CUstream = std::ptr::null_mut();
        let stream_res =
            unsafe { cudaStreamCreateWithFlags(&mut raw_stream, cudaStreamNonBlocking) };
        if stream_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaStreamCreateWithFlags failed for device {ordinal} (code {stream_res})"
            )));
        }
        Ok(Self {
            ordinal,
            caps: base.caps.clone(),
            autotuner: base.autotuner.clone(),
            cublas_handle: Arc::new(Mutex::new(None)),
            stream: Arc::new(OwnedStream(raw_stream)),
            graph_capture: Arc::new(GraphCaptureManager::default()),
            parallel_comm: Arc::new(Mutex::new(None)),
        })
    }

    pub fn caps(&self) -> &CudaCaps {
        &self.caps
    }

    pub fn hw_fingerprint(&self) -> u64 {
        self.caps.cache_key_hash()
    }

    /// Return the tile config for a (m,n,k) GEMM shape tagged by op-identity.
    /// cuBLAS (the current CUDA GEMM path) ignores this - the autotuner is the ROCm-parity dispatch.
    pub fn gemm_tile_config(&self, m: usize, n: usize, k: usize, op: GemmOp) -> CudaTileConfig {
        self.autotuner
            .search_tile_config(&self.caps, m, n, k, Some(op))
    }

    /// Persist the on-disk autotune cache for this device's hardware fingerprint.
    pub fn save_autotune_cache(&self) {
        self.autotuner.save_cache(&self.caps);
    }

    /// Probes for available CUDA GPUs and returns a device per instance.
    pub fn probe() -> Result<Vec<CudaDevice>> {
        if let Ok(s) = std::env::var("GRIM_CUDA_ORDINAL_OVERRIDE") {
            if let Ok(n) = s.parse::<usize>() {
                let dev = CudaDevice::new(n)?;
                return Ok(vec![dev]);
            }
        }

        let mut count: i32 = 0;
        // SAFETY: `cudaGetDeviceCount` reads the number of available CUDA devices
        // into `count`. The pointer is valid and initialized; this is a read-only query.
        let res = unsafe { cudaGetDeviceCount(&mut count) };
        if res != cudaSuccess {
            // Log the error so operators can diagnose CUDA init failures (e.g.
            // driver/runtime version mismatch, no GPU, exclusive mode).
            eprintln!(
                "[grim-backend-cuda] cudaGetDeviceCount failed (error code: {res}). \
                 Common causes: driver/runtime mismatch (code 35), no GPU (code 100), \
                 or GPU in exclusive mode."
            );
            return Ok(vec![]);
        }
        if count == 0 {
            eprintln!("[grim-backend-cuda] cudaGetDeviceCount returned 0 devices");
            return Ok(vec![]);
        }
        let mut devices = Vec::with_capacity(count as usize);
        for i in 0..count {
            match CudaDevice::new(i as usize) {
                Ok(dev) => devices.push(dev),
                Err(e) => eprintln!("[grim-backend-cuda] CudaDevice::new({i}) failed: {e}"),
            }
        }
        if devices.is_empty() {
            eprintln!(
                "[grim-backend-cuda] cudaGetDeviceCount={count} but CudaDevice::new() failed for all devices"
            );
        }
        Ok(devices)
    }

    /// Returns the raw cuBLAS handle pointer for this device, lazily initializing if needed.
    /// The caller must not free the handle — it is owned by the pooled `CudaDevice`.
    pub fn get_cublas_handle(&self) -> Result<*mut c_void> {
        let mut handle = self.cublas_handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = handle.as_ref() {
            return Ok(h.0);
        }
        let mut handle_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            cudaSetDevice(self.ordinal as i32);
        }
        let res = unsafe { cublasCreate_v2(&mut handle_ptr) };
        if res == CUBLAS_STATUS_SUCCESS {
            // Serialize cuBLAS work (GEMM, backward-dx) on the device stream.
            let set_res = unsafe { cublasSetStream(handle_ptr, self.stream()) };
            if set_res != CUBLAS_STATUS_SUCCESS {
                unsafe {
                    let _ = cublasDestroy_v2(handle_ptr);
                }
                return Err(Error::Backend(format!(
                    "cublasSetStream failed with status {set_res}"
                )));
            }
            *handle = Some(CublasHandle(handle_ptr, self.ordinal));
            Ok(handle_ptr)
        } else {
            Err(Error::Backend(format!(
                "cublasCreate failed with status {}",
                res
            )))
        }
    }

    /// Returns the device ordinal.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Returns the owned stream every launch, cuBLAS call and captured copy on
    /// this device is issued on.
    pub(crate) fn stream(&self) -> CUstream {
        self.stream.0
    }

    /// Attaches (or clears) the tensor-parallel communicator used by
    /// `CollectiveOps::all_reduce` and `CollectiveOps::comm_fuse_reduce`.
    /// The slot is shared across clones of the pooled device.
    pub fn set_parallel_comm(&self, comm: Option<Arc<ParallelCommunicator>>) {
        *self.parallel_comm.lock().unwrap_or_else(|e| e.into_inner()) = comm;
    }

    /// Returns the attached tensor-parallel communicator, if any.
    pub fn parallel_comm(&self) -> Option<Arc<ParallelCommunicator>> {
        self.parallel_comm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Rejects non-F32 input early; all kernels are float* and would silently miscompute on F16/BF16.
    pub(crate) fn ensure_f32_input(name: &str, storage: &CudaStorage) -> Result<()> {
        if storage.dtype != DType::F32 {
            return Err(Error::DTypeMismatch(format!(
                "{name}: CUDA kernel only supports F32 input (got {:?})",
                storage.dtype
            )));
        }
        Ok(())
    }

    /// Rejects an op that stages host memory (cudaMalloc, synchronous
    /// cudaMemcpy, device or stream synchronize) while `self.stream()` is
    /// being captured. None of those calls are legal in a capture, and the
    /// captured graph would reference staging buffers that are freed when the
    /// recording call returns.
    pub(crate) fn ensure_not_capturing(&self, op: &str) -> Result<()> {
        let mut status: i32 = 0;
        // SAFETY: `stream` is owned by this device; `status` is a valid out-param.
        let res = unsafe { cudaStreamIsCapturing(self.stream(), &mut status) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "{op}: cudaStreamIsCapturing failed: {res}"
            )));
        }
        if status != 0 {
            return Err(Error::Unimplemented(format!(
                "{op}: host-staged buffers are not supported during CUDA graph capture \
                 (cudaMalloc/cudaMemcpy/synchronize are illegal in a capture)"
            )));
        }
        Ok(())
    }

    /// Resolves a device pointer or returns Error; never panics across the FFI boundary.
    pub(crate) fn dev_ptr_or_err(name: &str, storage: &CudaStorage) -> Result<*mut c_void> {
        storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{name}: storage has no device pointer")))
            .map(|p| p as *mut c_void)
    }

    /// Opts a kernel into more than the 48 KB default dynamic shared memory.
    /// Exercised by `test_cuda_dynamic_shared_memory_over_48k` and by the
    /// LDS-heavy selective-scan launches.
    pub(crate) fn set_max_dynamic_shared_mem(&self, func: CUfunction, bytes: usize) -> Result<()> {
        // SAFETY: `func` was resolved from a loaded module; the attribute is a byte count.
        unsafe {
            let res = cuFuncSetAttribute(
                func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            );
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuFuncSetAttribute(max dynamic shared memory = {bytes}) failed: {res}"
                )));
            }
        }
        Ok(())
    }

    /// Resolves a registered kernel to a loaded-function handle, compiling the
    /// source unit that owns it on first use.
    pub(crate) fn resolve_kernel(&self, kid: KernelId) -> Result<CUfunction> {
        let module = compile_and_load_kernel(kid.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        // SAFETY: `cuModuleGetFunction` resolves a PTX kernel name to a callable function handle within the loaded module.
        // `func` is initialized to null and checked on error; the module was loaded for this.
        unsafe {
            let func_name = std::ffi::CString::new(kid.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name {:?}: {e}", kid.name())))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 || func.is_null() {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    kid.name()
                )));
            }
        }
        Ok(func)
    }

    /// Launches a 1-D grid kernel from the registry with signature (ptr*, int n).
    /// Args are *mut c_void slots in declaration order; grid = ceil(n/256), block = (256,1,1).
    pub(crate) fn launch_rank1_kernel(
        &self,
        kid: KernelId,
        args: &mut [*mut c_void],
        n: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        // Empty work is a no-op, not a zero-sized grid (an invalid launch).
        if n == 0 {
            return Ok(Box::new(CudaHandle::ready(self.ordinal)));
        }
        let func = self.resolve_kernel(kid)?;
        let block_size: usize = 256;
        let grid_size = (n + block_size - 1) / block_size;
        // SAFETY: `func` was resolved from a loaded module, `args` holds one pointer per kernel parameter
        // in declaration order, and the grid covers `n` elements.
        unsafe {
            let launch_res = cuLaunchKernel(
                func,
                grid_size as u32,
                1,
                1,
                block_size as u32,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    kid.name()
                )));
            }
        }
        Ok(Box::new(CudaHandle::new(self.stream(), self.ordinal)))
    }

    /// Launches a registered kernel with an explicit grid/block and a dynamic
    /// shared-memory request. Requests above the 48 KB static cap are opted in
    /// through `cuFuncSetAttribute` first (CP-0.2), so LDS-heavy scan kernels
    /// launch instead of failing with `CUDA_ERROR_INVALID_VALUE`.
    pub(crate) fn launch_kernel_config(
        &self,
        kid: KernelId,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: usize,
        args: &mut [*mut c_void],
    ) -> Result<Box<dyn ComputeHandle>> {
        // Empty grid: nothing to launch (cuLaunchKernel rejects 0-sized grids).
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(Box::new(CudaHandle::ready(self.ordinal)));
        }
        let func = self.resolve_kernel(kid)?;
        if shared_bytes > 48 * 1024 {
            self.set_max_dynamic_shared_mem(func, shared_bytes)?;
        }
        // SAFETY: `func` was resolved from a loaded module, `args` holds one
        // pointer per kernel parameter in declaration order, and the
        // grid/block/shared-memory geometry is the caller's launch contract.
        unsafe {
            let launch_res = cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_bytes as u32,
                self.stream(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    kid.name()
                )));
            }
        }
        Ok(Box::new(CudaHandle::new(self.stream(), self.ordinal)))
    }
}

///
/// Ties together all granular sub-traits to allow `Arc<dyn BackendDevice>` dispatch across the engine.
impl grim_tensor::BackendDevice for CudaDevice {
    /// CUDA target string from the probed compute capability, e.g. `"sm_89"`.
    fn gpu_target_str(&self) -> String {
        self.caps.arch_str()
    }

    /// The CUDA backend's declared capability surface, derived from the
    /// probed [`CudaCaps`] rather than hard-coded:
    ///
    /// - Element types: F32 is the compute type of every kernel; F16/BF16 are
    ///   served by storage and the collective/transport paths
    ///   (`CudaCaps::supported_arith_dtypes`). FP8 is a storage encoding, not
    ///   an arithmetic type, and is gated by `CudaCaps::supports_fp8_native`.
    /// - Quantized GEMM: a format is declared exactly when
    ///   `CudaCaps::supports_quant_format` accepts it, so FP8 (and its block
    ///   forms) appear only on devices with native FP8 `mma.sync` (`sm_89`+).
    /// - Not declared: Hopper `wgmma` and Blackwell block-scaled MXFP8 paths.
    ///   `CudaCaps::supports_wgmma` / `supports_block_scaled_mxfp8` are false
    ///   on Ada, and no capability entry claims those shapes.
    fn capabilities(&self) -> grim_tensor::CapabilitySet {
        use grim_tensor::{AttentionKind, OpCapability, RecurrentKind};
        let mut set = grim_tensor::CapabilitySet::none();
        for cap in [
            OpCapability::CoreTensor,
            OpCapability::Elementwise,
            OpCapability::Sampling,
            OpCapability::Fusion,
            OpCapability::Autograd,
            OpCapability::Optimizer,
            OpCapability::Collective,
            OpCapability::Memory,
            OpCapability::GraphCapture,
        ] {
            set.insert(cap);
        }
        for kind in [
            AttentionKind::Dense,
            AttentionKind::Flash,
            AttentionKind::Tree,
            AttentionKind::Cross,
            AttentionKind::MlaAbsorbed,
            AttentionKind::Sage,
            AttentionKind::Paged,
            AttentionKind::QuantizedKv,
        ] {
            set.insert(OpCapability::Attention(kind));
        }
        for kind in [
            RecurrentKind::ShortConv,
            RecurrentKind::Kda,
            RecurrentKind::SelectiveScan,
            RecurrentKind::SelectiveScanHeaded,
            RecurrentKind::RwkvTimeMix,
            RecurrentKind::RwkvChannelMix,
            RecurrentKind::DeltaRule,
        ] {
            set.insert(OpCapability::Recurrent(kind));
        }
        // Hardware-gated quant formats: `supports_quant_format` is the single
        // source of truth (FP8 only where `mma.sync` exists).
        for fmt in crate::caps::ALL_QUANT_FORMATS {
            if self.caps.supports_quant_format(*fmt) {
                set.insert(OpCapability::QuantGemm(*fmt));
            }
        }
        set
    }
}

/// Returns (free_bytes, total_bytes) VRAM via cudaMemGetInfo.
pub fn vram_info(ordinal: usize) -> Option<(u64, u64)> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    unsafe {
        // Save and restore the thread's current device: this is a query and
        // must not retarget the caller's subsequent launches.
        let mut previous: i32 = 0;
        let restore = cudaGetDevice(&mut previous) == cudaSuccess;
        let _ = cudaSetDevice(ordinal as i32);
        let status = cudaMemGetInfo(&mut free, &mut total);
        if restore {
            let _ = cudaSetDevice(previous);
        }
        if status != 0 {
            return None;
        }
    }
    Some((free as u64, total as u64))
}

/// WI-1: live compute utilization for `ordinal`.
/// Scope note (per WI-1): `grim-backend-cuda` does not link NVML, and adding NVML is out of.
pub fn compute_utilization(_ordinal: usize) -> Option<u32> {
    None
}

impl grim_tensor::scythe::ScytheRingOps for CudaDevice {
    fn launch_scythe_persistent_dispatch(
        &self,
        slots: &dyn BackendStorage,
        capacity: u32,
        tail: &dyn BackendStorage,
        head: &dyn BackendStorage,
        stop: &dyn BackendStorage,
        max_tasks: u32,
        resident: u32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let missing = || Error::Backend("scythe: argument is not CudaStorage".into());
        let ring_s = slots.as_any().downcast_ref::<CudaStorage>().ok_or_else(missing)?;
        let tail_s = tail.as_any().downcast_ref::<CudaStorage>().ok_or_else(missing)?;
        let head_s = head.as_any().downcast_ref::<CudaStorage>().ok_or_else(missing)?;
        let stop_s = stop.as_any().downcast_ref::<CudaStorage>().ok_or_else(missing)?;
        let mut ring_ptr = Self::dev_ptr_or_err("scythe ring", ring_s)?;
        let mut head_ptr = Self::dev_ptr_or_err("scythe head", head_s)?;
        let mut tail_ptr = Self::dev_ptr_or_err("scythe tail", tail_s)?;
        let mut stop_ptr = Self::dev_ptr_or_err("scythe stop", stop_s)?;
        let mut cap = capacity;
        let mut max_t = max_tasks;
        let mut res = resident;
        let mut args = [
            &mut ring_ptr as *mut *mut c_void as *mut c_void,
            &mut head_ptr as *mut *mut c_void as *mut c_void,
            &mut tail_ptr as *mut *mut c_void as *mut c_void,
            &mut cap as *mut u32 as *mut c_void,
            &mut stop_ptr as *mut *mut c_void as *mut c_void,
            &mut max_t as *mut u32 as *mut c_void,
            &mut res as *mut u32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::SCYTHE_PERSISTENT, &mut args, 128)
    }
}
