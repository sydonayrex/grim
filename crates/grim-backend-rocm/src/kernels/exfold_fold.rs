//! ExFold batch-level folding kernel (arXiv:2608.24938, Track B / B5).
//!
//! Folds excluded expert outputs into retained expert outputs using a
//! calibrated projector matrix:
//!
//! ```text
//! out[r, h] = retained[r, h] + sum_j projectors[r, j] * excluded[j, h]
//! ```
//!
//! `retained` is `[num_retained, hidden]`, `excluded` is
//! `[num_excluded, hidden]`, `projectors` is `[num_retained, num_excluded]`
//! (row-major scalar scales), and `out` is `[num_retained, hidden]`.
//! One workgroup per retained expert, threads striding over `hidden`.

use crate::device::util::arg;
use grim_tensor::backend::BackendStorage;

/// HIP-C source for `grim_exfold_fold`.
pub const KERNEL_SOURCE: &str = r#"
extern "C" __global__ void grim_exfold_fold(
    const float* __restrict__ retained,
    const float* __restrict__ excluded,
    const float* __restrict__ projectors,
    float* __restrict__ out,
    int num_retained,
    int num_excluded,
    int hidden
) {
    const int r = blockIdx.x;
    if (r >= num_retained || hidden <= 0) return;
    const float* __restrict__ r_row = retained + (long long)r * hidden;
    const float* __restrict__ p_row = projectors + (long long)r * num_excluded;
    float* __restrict__ o_row = out + (long long)r * hidden;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = r_row[h];
        for (int j = 0; j < num_excluded; ++j) {
            const float sc = p_row[j];
            if (sc != 0.0f) {
                acc += sc * excluded[(long long)j * hidden + h];
            }
        }
        o_row[h] = acc;
    }
}
"#;

/// Validate the buffer geometries the fold kernel will index against.
///
/// The kernel takes raw device pointers and strides by the dimensions passed
/// on the host, so this check is the safe wrapper's memory-safety boundary:
/// a shape mismatch here would become an out-of-bounds GPU read/write.
fn validate_exfold_fold_shapes(
    retained: &[usize],
    excluded: &[usize],
    projectors: &[usize],
    out: &[usize],
    num_retained: usize,
    num_excluded: usize,
    hidden: usize,
) -> Result<(), String> {
    let expect = |name: &str, got: &[usize], want: [usize; 2]| -> Result<(), String> {
        if got != want {
            return Err(format!(
                "exfold_fold: {name} shape {got:?} != expected {want:?}"
            ));
        }
        Ok(())
    };
    expect("retained", retained, [num_retained, hidden])?;
    expect("out", out, [num_retained, hidden])?;
    expect("excluded", excluded, [num_excluded, hidden])?;
    expect("projectors", projectors, [num_retained, num_excluded])?;
    Ok(())
}

/// Launch `grim_exfold_fold`.
///
/// Returns the launch handle (or null when there is nothing to fold).
///
/// # Panics / error contract
/// All four operands must be f32 device tensors with the exact shapes
/// `[R, H]`, `[E, H]`, `[R, E]`, `[R, H]`; violations return an `Error`
/// rather than launching a kernel that would index out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn launch_exfold_fold(
    dev: &crate::RocmDevice,
    retained: &dyn BackendStorage,
    excluded: &dyn BackendStorage,
    projectors: &dyn BackendStorage,
    out: &dyn BackendStorage,
    num_retained: u32,
    num_excluded: u32,
    hidden: u32,
) -> Result<*mut std::ffi::c_void, crate::Error> {
    if num_retained == 0 || hidden == 0 {
        return Ok(std::ptr::null_mut());
    }
    validate_exfold_fold_shapes(
        retained.shape().dims(),
        excluded.shape().dims(),
        projectors.shape().dims(),
        out.shape().dims(),
        num_retained as usize,
        num_excluded as usize,
        hidden as usize,
    )
    .map_err(crate::Error::Shape)?;

    fn storage<'a>(
        b: &'a dyn BackendStorage,
        what: &str,
    ) -> Result<&'a crate::memory::storage::RocmStorage, crate::Error> {
        let s = b
            .as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .ok_or_else(|| crate::Error::Backend(format!("exfold_fold: {what} must be RocmStorage")))?;
        if s.dtype.arith != grim_tensor::dtype::ArithType::F32 {
            return Err(crate::Error::Backend(format!(
                "exfold_fold: {what} must be f32, got {:?}",
                s.dtype
            )));
        }
        Ok(s)
    }
    fn dptr(s: &crate::memory::storage::RocmStorage, what: &str) -> Result<u64, crate::Error> {
        s.device_ptr
            .ok_or_else(|| crate::Error::Backend(format!("exfold_fold: {what} has no device ptr")))
    }
    let rs = storage(retained, "retained")?;
    let os = storage(out, "out")?;
    let mut rp = dptr(rs, "retained")?;
    let mut op = dptr(os, "out")?;
    // Zero excluded experts means nothing is folded; excluded/projectors are
    // never dereferenced by the kernel, so allow empty tensors here.
    let mut ep = 0u64;
    let mut pp = 0u64;
    if num_excluded > 0 {
        let es = storage(excluded, "excluded")?;
        let ps = storage(projectors, "projectors")?;
        ep = dptr(es, "excluded")?;
        pp = dptr(ps, "projectors")?;
    }
    let mut nr = num_retained as i32;
    let mut ne = num_excluded as i32;
    let mut hd = hidden as i32;
    dev.launch_compute_kernel(
        "grim_exfold_fold",
        crate::HipDim3::new(num_retained, 1, 1),
        crate::HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut rp),
            arg(&mut ep),
            arg(&mut pp),
            arg(&mut op),
            arg(&mut nr),
            arg(&mut ne),
            arg(&mut hd),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exfold_fold_source_declares_kernel_and_shape_args() {
        assert!(KERNEL_SOURCE.contains("grim_exfold_fold"));
        assert!(KERNEL_SOURCE.contains("num_retained"));
        assert!(KERNEL_SOURCE.contains("num_excluded"));
        assert!(KERNEL_SOURCE.contains("projectors"));
        // Folding must accumulate the retained row rather than overwrite it.
        assert!(KERNEL_SOURCE.contains("float acc = r_row[h];"));
    }

    #[test]
    fn exfold_fold_rejects_mismatched_shapes() {
        // Valid geometry passes.
        assert!(validate_exfold_fold_shapes(
            &[2, 8],
            &[3, 8],
            &[2, 3],
            &[2, 8],
            2,
            3,
            8,
        )
        .is_ok());
        // Every operand must match the host dimensions used as kernel strides.
        assert!(validate_exfold_fold_shapes(
            &[3, 8],
            &[3, 8],
            &[2, 3],
            &[2, 8],
            2,
            3,
            8,
        )
        .is_err());
        assert!(validate_exfold_fold_shapes(
            &[2, 8],
            &[3, 7],
            &[2, 3],
            &[2, 8],
            2,
            3,
            8,
        )
        .is_err());
        assert!(validate_exfold_fold_shapes(
            &[2, 8],
            &[3, 8],
            &[2, 4],
            &[2, 8],
            2,
            3,
            8,
        )
        .is_err());
        assert!(validate_exfold_fold_shapes(
            &[2, 8],
            &[3, 8],
            &[2, 3],
            &[1, 8],
            2,
            3,
            8,
        )
        .is_err());
    }

    #[test]
    fn exfold_fold_allows_zero_excluded_dimension() {
        assert!(validate_exfold_fold_shapes(
            &[2, 8],
            &[0, 8],
            &[2, 0],
            &[2, 8],
            2,
            0,
            8,
        )
        .is_ok());
    }
}
