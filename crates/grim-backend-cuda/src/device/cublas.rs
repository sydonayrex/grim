//! cuBLAS handle wrapper with safe thread serialization and RAII cleanup.

use crate::device::handles::{cublasDestroy_v2, cudaGetDevice, cudaSetDevice, cudaSuccess};
use std::ffi::c_void;

/// Wrapper making cuBLAS FFI types Send + Sync.
/// # Safety `CublasHandle` wraps a `*mut c_void` cuBLAS handle obtained from `cublasCreate_v2`,
/// plus the device ordinal it was created on (needed to destroy it in the right context).
#[derive(Debug)]
pub struct CublasHandle(pub *mut c_void, pub usize);

// SAFETY: `CublasHandle` wraps a raw CUDA driver handle.
// `Send` is safe because the handle is bound to a specific CUDA context on one.
unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid cuBLAS handle created via `cublasCreate_v2`.
        // It is destroyed exactly once, when the last `CudaDevice` clone sharing this `Arc<Mutex<Option<CublasHandle>>>` is dropped.
        if !self.0.is_null() {
            unsafe {
                // cuBLAS destroys against the current context: pin the device
                // that created the handle, then restore the caller's.
                let mut previous: i32 = 0;
                let restore = cudaGetDevice(&mut previous) == cudaSuccess;
                let _ = cudaSetDevice(self.1 as i32);
                let _ = cublasDestroy_v2(self.0);
                if restore {
                    let _ = cudaSetDevice(previous);
                }
            }
        }
    }
}
