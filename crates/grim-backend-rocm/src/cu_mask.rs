//! hrx P1.2b: CU-subset compute queues (`hipExtStreamCreateWithCUMask`)
//! for prefill/decode QoS isolation on AMD GPUs.

use std::ffi::c_void;

/// Bitmask partitioning a GPU's Compute Units (CUs) into a dedicated stream subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuMask {
    /// 32-bit words of enabled CU bits (bit `i` = CU `i`).
    pub words: Vec<u32>,
}

impl CuMask {
    /// Build a CU mask enabling CUs in `[start_cu, start_cu + count)` out of `total_cus`.
    /// Clamps cleanly if `start_cu >= total_cus` or `count == 0`.
    pub fn range(total_cus: usize, start_cu: usize, count: usize) -> Self {
        let n_words = (total_cus.max(1) + 31) / 32;
        let mut words = vec![0u32; n_words];
        let end = start_cu.saturating_add(count).min(total_cus);
        for cu in start_cu..end {
            words[cu / 32] |= 1u32 << (cu % 32);
        }
        Self { words }
    }

    /// Split `total_cus` into two disjoint masks: `(decode_mask, prefill_mask)`
    /// where decode gets `decode_fraction` (clamped to `[0.1, 0.9]`, at least 1 CU each
    /// when `total_cus >= 2`).
    pub fn split_decode_prefill(total_cus: usize, decode_fraction: f32) -> (Self, Self) {
        if total_cus <= 1 {
            let all = Self::range(total_cus.max(1), 0, 1);
            return (all.clone(), all);
        }
        let frac = decode_fraction.clamp(0.1, 0.9);
        let decode_cus = ((total_cus as f32) * frac).round() as usize;
        let decode_cus = decode_cus.clamp(1, total_cus - 1);
        let prefill_cus = total_cus - decode_cus;
        (
            Self::range(total_cus, 0, decode_cus),
            Self::range(total_cus, decode_cus, prefill_cus),
        )
    }

    /// Number of enabled CUs in this mask.
    pub fn enabled_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// True if two masks share zero enabled CUs.
    pub fn is_disjoint(&self, other: &Self) -> bool {
        self.words
            .iter()
            .zip(other.words.iter())
            .all(|(&a, &b)| (a & b) == 0)
    }

    /// Create a HIP stream confined to this CU mask via `hipExtStreamCreateWithCUMask`.
    #[cfg(feature = "rocm")]
    pub fn create_hip_stream(&self) -> Result<*mut c_void, i32> {
        if self.enabled_count() == 0 {
            return Err(-1);
        }
        let mut stream: grim_hip_sys::hipStream_t = std::ptr::null_mut();
        let rc = unsafe {
            grim_hip_sys::hipExtStreamCreateWithCUMask(
                &mut stream,
                self.words.len() as u32,
                self.words.as_ptr(),
            )
        };
        if rc == 0 && !stream.is_null() {
            Ok(stream as *mut c_void)
        } else {
            Err(rc as i32)
        }
    }
}
