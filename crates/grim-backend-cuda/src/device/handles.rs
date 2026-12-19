//! CUDA FFI bindings, error codes, stream definitions, and execution handles.

use grim_tensor::backend::ComputeHandle;
use grim_tensor::error::{Error, Result};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

// ---------- CUDA FFI Root Error Codes & Constants ----------

#[allow(non_upper_case_globals)]
pub const cudaSuccess: i32 = 0;
#[allow(non_upper_case_globals)]
pub const cudaMemcpyHostToDevice: i32 = 1;
#[allow(non_upper_case_globals)]
pub const cudaMemcpyDeviceToHost: i32 = 2;
#[allow(non_upper_case_globals)]
pub const cudaMemcpyDeviceToDevice: i32 = 3;
/// `cudaStreamNonBlocking`: the stream does not synchronize with the legacy
/// default stream, so it can be put into capture mode without disturbing
/// legacy-stream work on other threads.
#[allow(non_upper_case_globals)]
pub const cudaStreamNonBlocking: u32 = 1;

pub const CUBLAS_STATUS_SUCCESS: i32 = 0;
pub const CUBLAS_OP_N: i32 = 0;
pub const CUBLAS_OP_T: i32 = 1;

#[allow(non_camel_case_types)]
pub type CUdevice = i32;
#[allow(non_camel_case_types)]
pub type CUcontext = *mut c_void;
#[allow(non_camel_case_types)]
pub type CUmodule = *mut c_void;
#[allow(non_camel_case_types)]
pub type CUfunction = *mut c_void;
#[allow(non_camel_case_types)]
pub type CUstream = *mut c_void;

pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT: i32 = 23;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
/// `CUfunction_attribute` value for the dynamic shared-memory opt-in.
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

unsafe extern "C" {
    pub fn cudaMalloc(devPtr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(devPtr: *mut c_void) -> i32;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: i32,
        stream: CUstream,
    ) -> i32;
    pub fn cudaMemcpyPeer(
        dst: *mut c_void,
        dstDevice: i32,
        src: *const c_void,
        srcDevice: i32,
        count: usize,
    ) -> i32;
    pub fn cudaDeviceSynchronize() -> i32;
    pub fn cudaGetDeviceCount(count: *mut i32) -> i32;
    pub fn cudaSetDevice(device: i32) -> i32;
    pub fn cudaGetDevice(device: *mut i32) -> i32;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    pub fn cudaMemset(devPtr: *mut c_void, value: i32, size: usize) -> i32;
    pub fn cudaDeviceGetAttribute(value: *mut i32, attr: i32, device: i32) -> i32;

    pub fn cublasCreate_v2(handle: *mut *mut c_void) -> i32;
    pub fn cublasDestroy_v2(handle: *mut c_void) -> i32;
    /// cuBLAS 13 exports only the versioned symbol; the unversioned name is a
    /// header macro, so the Rust name stays `cublasSetStream`.
    #[link_name = "cublasSetStream_v2"]
    pub fn cublasSetStream(handle: *mut c_void, streamId: CUstream) -> i32;
    pub fn cublasSgemm_v2(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        A: *const f32,
        lda: i32,
        B: *const f32,
        ldb: i32,
        beta: *const f32,
        C: *mut f32,
        ldc: i32,
    ) -> i32;

    pub fn cuInit(flags: u32) -> i32;
    pub fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> i32;
    pub fn cuModuleGetFunction(hfunc: *mut CUfunction, hmod: CUmodule, name: *const i8) -> i32;
    pub fn cuFuncSetAttribute(func: CUfunction, attrib: i32, value: i32) -> i32;
    pub fn cuLaunchKernel(
        f: CUfunction,
        gridDimX: u32,
        gridDimY: u32,
        gridDimZ: u32,
        blockDimX: u32,
        blockDimY: u32,
        blockDimZ: u32,
        sharedMemBytes: u32,
        hStream: CUstream,
        kernelParams: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;

    pub fn cudaStreamCreate(stream: *mut CUstream) -> i32;
    pub fn cudaStreamCreateWithFlags(stream: *mut CUstream, flags: u32) -> i32;
    pub fn cudaStreamDestroy(stream: CUstream) -> i32;
    pub fn cudaStreamSynchronize(stream: CUstream) -> i32;
    pub fn cudaStreamQuery(stream: CUstream) -> i32;
    pub fn cudaStreamIsCapturing(stream: CUstream, status: *mut i32) -> i32;
    pub fn cudaStreamBeginCapture(stream: CUstream, mode: i32) -> i32;
    pub fn cudaStreamEndCapture(stream: CUstream, graph: *mut *mut c_void) -> i32;
    pub fn cudaGraphCreate(graph: *mut *mut c_void, flags: u32) -> i32;
    pub fn cudaGraphInstantiate(
        graphExec: *mut *mut c_void,
        graph: *mut c_void,
        pErrorNode: *mut *mut c_void,
        pLogBuffer: *mut i8,
        bufferSize: usize,
    ) -> i32;
    pub fn cudaGraphLaunch(graphExec: *mut c_void, stream: CUstream) -> i32;
    pub fn cudaGraphDestroy(graph: *mut c_void) -> i32;
    pub fn cudaGraphExecDestroy(graphExec: *mut c_void) -> i32;
}

/// Handle to a queued CUDA operation.
///
/// Carries the stream the work was issued on and its device ordinal: a handle
/// may be synchronized from a thread whose current device is a different GPU,
/// so `synchronize` pins `ordinal` before waiting on `stream` and never relies
/// on the legacy-default-stream shortcut (which only covers blocking streams
/// on the *current* device).
#[derive(Debug)]
pub struct CudaHandle {
    pub completed: Arc<Mutex<bool>>,
    /// Stream the tracked work was issued on; null means "already complete or
    /// host-synchronous" and is only paired with `completed == true`.
    stream: CUstream,
    ordinal: usize,
}

impl CudaHandle {
    /// Handle for work queued (asynchronously) on `stream` of device `ordinal`.
    pub fn new(stream: CUstream, ordinal: usize) -> Self {
        Self {
            completed: Arc::new(Mutex::new(false)),
            stream,
            ordinal,
        }
    }

    /// Handle for work that is already complete, or that ran synchronously on
    /// the host before it was returned.
    pub fn ready(ordinal: usize) -> Self {
        Self {
            completed: Arc::new(Mutex::new(true)),
            stream: std::ptr::null_mut(),
            ordinal,
        }
    }
}

// SAFETY: `CUstream` is an opaque handle to driver-owned state; the CUDA
// driver serializes work submitted to it from multiple threads, and the
// handle is only used to synchronize/query, never dereferenced.
unsafe impl Send for CudaHandle {}
unsafe impl Sync for CudaHandle {}

impl ComputeHandle for CudaHandle {
    /// Blocks the host thread until the tracked work completes.
    ///
    /// Pins this handle's device ordinal first: the calling thread may be
    /// operating on a different GPU than the one that issued the work.
    /// Synchronizes the owning stream only - never the whole device - so it
    /// stays legal while another thread captures a stream.
    fn synchronize(&self) -> Result<()> {
        let mut completed = self.completed.lock().unwrap_or_else(|e| e.into_inner());
        if !*completed {
            // SAFETY: `ordinal` was valid when the handle was created; setting
            // it makes `stream` belong to the current context before waiting.
            unsafe {
                let _ = cudaSetDevice(self.ordinal as i32);
            }
            // SAFETY: `stream` was created by this backend and is still owned
            // by the (pooled or test) device that issued the work.
            let res = unsafe { cudaStreamSynchronize(self.stream) };
            if res != cudaSuccess {
                return Err(Error::Backend(format!(
                    "cudaStreamSynchronize(handle) failed with error code {res}"
                )));
            }
            *completed = true;
        }
        Ok(())
    }

    /// Returns whether the tracked work has finished. A failed query is
    /// reported as "not ready" - never as a false completion.
    fn is_ready(&self) -> bool {
        let mut completed = self.completed.lock().unwrap_or_else(|e| e.into_inner());
        if *completed {
            return true;
        }
        // SAFETY: `stream` is a live stream owned by this backend; querying it
        // is read-only. On a wrong current context it errors, which we treat
        // as not-ready.
        let res = unsafe { cudaStreamQuery(self.stream) };
        if res == cudaSuccess {
            *completed = true;
            return true;
        }
        false
    }
}
