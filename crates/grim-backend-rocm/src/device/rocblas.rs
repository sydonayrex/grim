//! rocBLAS FFI surface: handle type, enums (operation / datatype / algo), [see: `rocblas_create_handle`, `rocblas_set_stream`]

use std::ffi::c_void;

use grim_tensor::{ArithType, Error, Result};

/// rocBLAS status code (every function returns one).
pub type Rocblstatus = i32;

/// Success return code for rocBLAS FFI calls.
#[allow(non_upper_case_globals)]
pub const rocblas_status_success: Rocblstatus = 0;

/// rocBLAS atomics mode control.
pub type RocblasAtomicsMode = i32;
#[allow(non_upper_case_globals)]
pub const rocblas_atomics_not_allowed: RocblasAtomicsMode = 0;
#[allow(non_upper_case_globals)]
pub const rocblas_atomics_allowed: RocblasAtomicsMode = 1;

#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RocblasOperation {
    None = 111,               // rocblas_operation_none
    Transpose = 112,          // rocblas_operation_transpose
    ConjugateTranspose = 113, // rocblas_operation_conjugate_transpose
}

/// rocBLAS dim type (m/n/k/lda/ldb/etc.).
pub type RocblasInt = i32;

/// Opaque rocBLAS handle. rocBLAS handles are thread-safe per the lib docs.
#[repr(transparent)]
#[derive(Debug, Clone, Copy)]
pub struct RocblasHandle(pub *mut c_void);

// NOTE: RocblasHandle is Send (can be moved between threads) but NOT Sync - rocblas_set_stream mutates the handle's internal active-stream state, so concurrent rocblas_gemm_ex calls from multiple threads sharing a handle can execute a GEMM on the wrong stream.
// Callers must serialize access (e.g.
unsafe impl Send for RocblasHandle {}

#[cfg(not(target_vendor = "apple"))]
#[link(name = "rocblas", kind = "dylib")]
unsafe extern "C" {
    pub fn rocblas_create_handle(handle: *mut RocblasHandle) -> Rocblstatus;
    pub fn rocblas_destroy_handle(handle: RocblasHandle) -> Rocblstatus;
    pub fn rocblas_set_stream(handle: RocblasHandle, stream: *mut c_void) -> Rocblstatus;
    pub fn rocblas_set_atomics_mode(
        handle: RocblasHandle,
        atomics_mode: RocblasAtomicsMode,
    ) -> Rocblstatus;
    pub fn rocblas_get_atomics_mode(
        handle: RocblasHandle,
        atomics_mode: *mut RocblasAtomicsMode,
    ) -> Rocblstatus;

    /// Special-case FP32 GEMM (16 args). Used by the FP32-only [see: `RocmDevice::matmul`, `gemm_ex`]
    pub fn rocblas_sgemm(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: RocblasInt,
        n: RocblasInt,
        k: RocblasInt,
        alpha: *const f32,
        a: *const f32,
        lda: RocblasInt,
        b: *const f32,
        ldb: RocblasInt,
        beta: *const f32,
        c: *mut f32,
        ldc: RocblasInt,
    ) -> Rocblstatus;
}

/// rocBLAS data types. Discriminants match the official rocBLAS [see: `rocblas_datatype`]
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum rocblas_datatype {
    f16_r = 150,
    f32_r = 151,
    f64_r = 152,
    f16_c = 153,
    f32_c = 154,
    f64_c = 155,
    i8_r = 160,
    u8_r = 161,
    i32_r = 162,
    u32_r = 163,
    i8_c = 164,
    u8_c = 165,
    i32_c = 166,
    u32_c = 167,
    bf16_r = 168,
    bf16_c = 169,
    invalid = 255,
}

/// GEMM algorithm selector (rocblas_gemm_algo).
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum rocblas_gemm_algo {
    standard = 0x0,
    solution_index = 0x1,
}

/// GEMM control flags (rocblas_gemm_flags). Bitmask; 0x0 = none.
#[allow(non_camel_case_types)]
pub type rocblas_gemm_flags = u32;
pub const ROCBLAS_GEMM_FLAGS_NONE: rocblas_gemm_flags = 0x0;

#[cfg(not(target_vendor = "apple"))]
unsafe extern "C" {
    // gemm_ex — signature matches rocBLAS exactly (29 args). Used by
    pub fn rocblas_gemm_ex(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: RocblasInt,
        n: RocblasInt,
        k: RocblasInt,
        alpha: *const c_void,
        a: *const c_void,
        a_type: rocblas_datatype,
        lda: RocblasInt,
        b: *const c_void,
        b_type: rocblas_datatype,
        ldb: RocblasInt,
        beta: *const c_void,
        c: *const c_void,
        c_type: rocblas_datatype,
        ldc: RocblasInt,
        d: *mut c_void,
        d_type: rocblas_datatype,
        ldd: RocblasInt,
        compute_type: rocblas_datatype,
        algo: rocblas_gemm_algo,
        solution_index: RocblasInt,
        flags: rocblas_gemm_flags,
    ) -> Rocblstatus;

    // gemm_strided_batched_ex — 29 args, batch_count inserted before
    pub fn rocblas_gemm_strided_batched_ex(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: RocblasInt,
        n: RocblasInt,
        k: RocblasInt,
        alpha: *const c_void,
        a: *const c_void,
        a_type: rocblas_datatype,
        lda: RocblasInt,
        stride_a: i64,
        b: *const c_void,
        b_type: rocblas_datatype,
        ldb: RocblasInt,
        stride_b: i64,
        beta: *const c_void,
        c: *const c_void,
        c_type: rocblas_datatype,
        ldc: RocblasInt,
        stride_c: i64,
        d: *mut c_void,
        d_type: rocblas_datatype,
        ldd: RocblasInt,
        stride_d: i64,
        batch_count: RocblasInt,
        compute_type: rocblas_datatype,
        algo: rocblas_gemm_algo,
        solution_index: RocblasInt,
        flags: rocblas_gemm_flags,
    ) -> Rocblstatus;
}

#[cfg(target_vendor = "apple")]
mod apple {
    #![allow(non_snake_case)]
    use super::*;
    use crate::apple_dl::DlLib;

    static ROCBLAS: DlLib = DlLib::new(&["librocblas.dylib", "rocblas.dylib"]);
    const UNAVAILABLE: Rocblstatus = 1;

    macro_rules! wrapper {
        ($name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty) => {
            pub unsafe fn $name($($arg: $ty),*) -> $ret {
                type F = unsafe extern "C" fn($($ty),*) -> $ret;
                let sym = unsafe {
                    ROCBLAS.symbol::<F>(concat!(stringify!($name), "\0").as_bytes())
                };
                match sym {
                    Some(f) => {
                        // Native AQL work is not ordered by this stream: close
                        // the open AQL batch before enqueueing rocBLAS work it
                        // could race with (one atomic load when none is open).
                        // Closing is cheaper than waiting: the stream-value
                        // wait is enqueued and the host does not block.
                        crate::device::aql::bridge::flush_pending();
                        unsafe { f($($arg),*) }
                    }
                    None => UNAVAILABLE,
                }
            }
        };
    }

    wrapper!(rocblas_create_handle(handle: *mut RocblasHandle) -> Rocblstatus);
    wrapper!(rocblas_destroy_handle(handle: RocblasHandle) -> Rocblstatus);
    wrapper!(rocblas_set_stream(handle: RocblasHandle, stream: *mut c_void) -> Rocblstatus);
    wrapper!(rocblas_set_atomics_mode(handle: RocblasHandle, atomics_mode: RocblasAtomicsMode) -> Rocblstatus);
    wrapper!(rocblas_get_atomics_mode(handle: RocblasHandle, atomics_mode: *mut RocblasAtomicsMode) -> Rocblstatus);
    wrapper!(rocblas_sgemm(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: RocblasInt,
        n: RocblasInt,
        k: RocblasInt,
        alpha: *const f32,
        a: *const f32,
        lda: RocblasInt,
        b: *const f32,
        ldb: RocblasInt,
        beta: *const f32,
        c: *mut f32,
        ldc: RocblasInt,
    ) -> Rocblstatus);
    wrapper!(rocblas_gemm_ex(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: RocblasInt,
        n: RocblasInt,
        k: RocblasInt,
        alpha: *const c_void,
        a: *const c_void,
        a_type: rocblas_datatype,
        lda: RocblasInt,
        b: *const c_void,
        b_type: rocblas_datatype,
        ldb: RocblasInt,
        beta: *const c_void,
        c: *const c_void,
        c_type: rocblas_datatype,
        ldc: RocblasInt,
        d: *mut c_void,
        d_type: rocblas_datatype,
        ldd: RocblasInt,
        compute_type: rocblas_datatype,
        algo: rocblas_gemm_algo,
        solution_index: RocblasInt,
        flags: rocblas_gemm_flags,
    ) -> Rocblstatus);
    wrapper!(rocblas_gemm_strided_batched_ex(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: RocblasInt,
        n: RocblasInt,
        k: RocblasInt,
        alpha: *const c_void,
        a: *const c_void,
        a_type: rocblas_datatype,
        lda: RocblasInt,
        stride_a: i64,
        b: *const c_void,
        b_type: rocblas_datatype,
        ldb: RocblasInt,
        stride_b: i64,
        beta: *const c_void,
        c: *const c_void,
        c_type: rocblas_datatype,
        ldc: RocblasInt,
        stride_c: i64,
        d: *mut c_void,
        d_type: rocblas_datatype,
        ldd: RocblasInt,
        stride_d: i64,
        batch_count: RocblasInt,
        compute_type: rocblas_datatype,
        algo: rocblas_gemm_algo,
        solution_index: RocblasInt,
        flags: rocblas_gemm_flags,
    ) -> Rocblstatus);
}

#[cfg(target_vendor = "apple")]
pub use apple::*;

/// Maps Grim `ArithType` to the corresponding `rocblas_datatype` enum [see: `f32_r`]
pub fn arith_to_rocblas_dtype(arith: ArithType) -> rocblas_datatype {
    match arith {
        ArithType::F32 => rocblas_datatype::f32_r,
        ArithType::F16 => rocblas_datatype::f16_r,
        ArithType::BF16 => rocblas_datatype::bf16_r,
        ArithType::I64 | ArithType::U32 => rocblas_datatype::i32_r,
        ArithType::U8 => rocblas_datatype::u8_r,
    }
}

/// Maps Grim `ArithType` to the rocBLAS compute (accumulation) datatype.
pub fn arith_to_compute_dtype(_arith: ArithType) -> rocblas_datatype {
    rocblas_datatype::f32_r
}

/// Wrap a rocBLAS status code into the crate `Result` type.
pub fn status_to_result(status: Rocblstatus, op: &'static str) -> Result<()> {
    if status == rocblas_status_success {
        Ok(())
    } else {
        Err(Error::Backend(format!(
            "rocBLAS {op} failed with status {status}"
        )))
    }
}

/// Selects the appropriate rocBLAS GEMM algorithm mode based on the tuned solution index. [see: `rocblas_gemm_algo::solution_index`]
pub fn select_gemm_algo(solution_index: i32) -> rocblas_gemm_algo {
    if solution_index != 0 {
        rocblas_gemm_algo::solution_index
    } else {
        rocblas_gemm_algo::standard
    }
}

#[cfg(test)]
mod rocblas_self_tests {
    use super::*;

    #[test]
    fn arith_f32_maps_to_f32_r() {
        assert_eq!(
            arith_to_rocblas_dtype(ArithType::F32),
            rocblas_datatype::f32_r
        );
    }

    #[test]
    fn arith_f16_maps_to_f16_r() {
        assert_eq!(
            arith_to_rocblas_dtype(ArithType::F16),
            rocblas_datatype::f16_r
        );
    }

    #[test]
    fn arith_bf16_maps_to_bf16_r() {
        assert_eq!(
            arith_to_rocblas_dtype(ArithType::BF16),
            rocblas_datatype::bf16_r
        );
    }

    #[test]
    fn arith_u8_maps_to_u8_r() {
        assert_eq!(
            arith_to_rocblas_dtype(ArithType::U8),
            rocblas_datatype::u8_r
        );
    }

    #[test]
    fn rocblas_operation_none_value_is_111() {
        assert_eq!(RocblasOperation::None as i32, 111);
    }

    #[test]
    fn status_zero_is_success() {
        assert!(status_to_result(0, "test").is_ok());
    }

    #[test]
    fn status_nonzero_lifts_to_err() {
        assert!(status_to_result(-1, "test").is_err());
    }
}
