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

/// Launch `grim_exfold_fold`.
///
/// Returns the launch handle (or null when there is nothing to fold).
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
    fn dptr(b: &dyn BackendStorage, what: &str) -> Result<u64, crate::Error> {
        b.as_any()
            .downcast_ref::<crate::memory::storage::RocmStorage>()
            .and_then(|s| s.device_ptr)
            .ok_or_else(|| crate::Error::Backend(format!("exfold_fold: {what} has no device ptr")))
    }
    let mut rp = dptr(retained, "retained")?;
    let mut ep = dptr(excluded, "excluded")?;
    let mut pp = dptr(projectors, "projectors")?;
    let mut op = dptr(out, "out")?;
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
}
