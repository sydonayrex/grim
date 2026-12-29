//! MTP row-invariant M-row GEMV arms (Lane D `GRIM_MTP_MROW_GEMV`).
//!
//! The verify window runs M rows in one launch while plain decode runs one row
//! per launch. Where the two use different kernels (or the same kernel with a
//! different reduction partition) the window rows are only ~1 ulp from the M=1
//! rows, but MTP commits state from them, so the difference compounds and can
//! flip a greedy argmax a few tokens later (`docs/mtp_p2_divergence.md`,
//! Finding 1).
//!
//! This module holds the opt-in shared-read M-row GEMV arm: one weight read
//! serves every row, and each row's accumulator keeps the M=1 kernel's exact
//! order, so the arm is bitwise per row BY CONSTRUCTION. Default is 0 (off):
//! every selection reads the env var per call (no `OnceLock` latch), matching
//! the resettable small-M policy so tests can toggle it between calls.

use std::ffi::c_void;

use grim_tensor::error::{Error, Result};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, arg};

/// Whether the shared-read M-row GEMV arm is enabled (`GRIM_MTP_MROW_GEMV`,
/// default 1; set `0|false|off|no` to disable). Read per call, never latched.
pub fn mtp_mrow_gemv_enabled() -> bool {
    match std::env::var("GRIM_MTP_MROW_GEMV") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

impl RocmDevice {
    /// Shared-read Q8_0 x f32-activation M-row GEMV
    /// (`grim_dot4_q80_f32act_gemv_mrow`) for M = 2..=4.
    ///
    /// Each row is bitwise equal to a one-row launch of
    /// `grim_dot4_q80_f32act_gemv_v2` (see the kernel's contract comment); the
    /// arm differs only in reading each weight block once for all rows.
    /// `m == 1` is rejected: there is no reuse to amortise and the caller
    /// should keep the M=1 entry.
    pub fn launch_dot4_q80_f32act_gemv_mrow_for_ab(
        &self,
        act_f32: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if !(2..=4).contains(&m) {
            return Err(Error::Backend(format!(
                "dot4_q80_f32act_gemv_mrow: m={m} outside the shared-read window 2..=4"
            )));
        }
        if k % 32 != 0 {
            return Err(Error::Backend(format!(
                "dot4_q80_f32act_gemv_mrow: k={k} is not a Q8_0 block multiple"
            )));
        }
        let a_ptr = act_f32.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_mrow: act_f32 has no device ptr".into())
        })?;
        let b_ptr = b_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_mrow: b has no device ptr".into())
        })?;
        let o_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("dot4_q80_f32act_gemv_mrow: out has no device ptr".into())
        })?;
        // One wave per 4 output columns; the row loop lives inside the wave.
        let grid_dim = HipDim3::new((n as u32).div_ceil(4), 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let (mut ap, mut bp, mut op) = (a_ptr, b_ptr, o_ptr);
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);
        self.launch_compute_kernel(
            "grim_dot4_q80_f32act_gemv_mrow",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut ap),
                arg(&mut bp),
                arg(&mut op),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }
}
