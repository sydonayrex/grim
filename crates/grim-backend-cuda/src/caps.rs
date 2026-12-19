//! `CudaCaps`: CUDA hardware capability probe, resource limits, capability gating, and cache key fingerprinting.

use grim_tensor::dtype::{ArithType, QuantFormat};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Every [`QuantFormat`] the CUDA backend can be asked to serve, in
/// `grim-tensor` declaration order. Kept next to the capability gate so the
/// declared capability set and the hardware probe iterate the same list.
pub const ALL_QUANT_FORMATS: &[QuantFormat] = &[
    QuantFormat::Q8_0,
    QuantFormat::Q2K,
    QuantFormat::Q3K,
    QuantFormat::TreePie,
    QuantFormat::Q4K,
    QuantFormat::Q5K,
    QuantFormat::Q6K,
    QuantFormat::Fp4,
    QuantFormat::Nf4,
    QuantFormat::Fp8,
    QuantFormat::Fp4Block16,
    QuantFormat::Fp8Block16,
    QuantFormat::Fp8Block128,
    QuantFormat::Fp8Sparse24,
    QuantFormat::Fp8Blocked16,
    QuantFormat::W4A4OstQuant,
    QuantFormat::W4A16,
    QuantFormat::Int8PerChannel,
    QuantFormat::Fp8Sparse24Hw,
    QuantFormat::Iq4Nl,
    QuantFormat::Iq4Xs,
    QuantFormat::Iq3Xxs,
    QuantFormat::Iq3S,
    QuantFormat::Iq2Xxs,
    QuantFormat::Iq2Xs,
    QuantFormat::Iq2S,
    QuantFormat::Q2_0,
    QuantFormat::GsqRco3p5,
    QuantFormat::Iq1S,
    QuantFormat::Iq1M,
    QuantFormat::NvFp4,
];

/// Every [`QuantFormat`] the CUDA backend serves, in `grim-tensor`
/// declaration order: the formats with a CUDA kernel or a CUDA host-dequant
/// path. `supports_quant_format` answers from this list, so a format added to
/// the enum upstream is unsupported here until it is deliberately listed -
/// the previous `_ => true` default claimed kernels that did not exist.
pub const SUPPORTED_QUANT_FORMATS: &[QuantFormat] = &[
    QuantFormat::Q8_0,
    QuantFormat::Q2K,
    QuantFormat::Q3K,
    QuantFormat::Q4K,
    QuantFormat::Q5K,
    QuantFormat::Q6K,
    QuantFormat::Fp4,
    QuantFormat::Nf4,
    QuantFormat::Fp8,
    QuantFormat::Fp4Block16,
    QuantFormat::Fp8Block16,
    QuantFormat::Fp8Block128,
    QuantFormat::Iq4Nl,
    QuantFormat::Iq4Xs,
    QuantFormat::Iq3Xxs,
    QuantFormat::Iq3S,
    QuantFormat::Iq2Xxs,
    QuantFormat::Iq2Xs,
    QuantFormat::Iq2S,
    QuantFormat::Q2_0,
    QuantFormat::NvFp4,
];

static CAP_EPOCH: AtomicU64 = AtomicU64::new(0);
static CACHED_FINGERPRINT: Mutex<Option<String>> = Mutex::new(None);

/// Hardware capabilities and resource ceilings for a CUDA device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CudaCaps {
    pub device_name: String,
    pub ordinal: usize,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub multi_processor_count: u32,
    pub total_global_mem: u64,
    pub shared_mem_per_block: u32,
    pub max_threads_per_block: u32,
    pub max_grid_dims: [u32; 3],
    pub mem_pitch: u64,
    pub epoch: u64,
}

impl CudaCaps {
    /// Probes default capabilities for a device ordinal and name.
    pub fn probe_default(ordinal: usize, device_name: String, major: u32, minor: u32) -> Self {
        let spec = Self {
            device_name,
            ordinal,
            compute_major: major,
            compute_minor: minor,
            multi_processor_count: 80,
            total_global_mem: 24 * 1024 * 1024 * 1024,
            shared_mem_per_block: 49152, // 48KB default per block ceiling
            max_threads_per_block: 1024,
            max_grid_dims: [2147483647, 65535, 65535],
            mem_pitch: 2147483647,
            epoch: 0,
        };

        let fp = spec.fingerprint_string();
        let mut cached = CACHED_FINGERPRINT.lock().unwrap_or_else(|e| e.into_inner());
        let changed = cached.as_ref() != Some(&fp);
        let epoch = if changed {
            let e = CAP_EPOCH.fetch_add(1, Ordering::SeqCst) + 1;
            *cached = Some(fp);
            e
        } else {
            CAP_EPOCH.load(Ordering::SeqCst)
        };
        Self { epoch, ..spec }
    }

    /// Current process-wide capability epoch.
    pub fn current_epoch() -> u64 {
        CAP_EPOCH.load(Ordering::SeqCst)
    }

    /// True if device hardware config has changed since this snapshot was probed.
    pub fn is_stale(&self) -> bool {
        self.epoch != Self::current_epoch()
    }

    /// Deterministic fingerprint string for caching and epoch invalidation.
    pub fn fingerprint_string(&self) -> String {
        format!(
            "{}:{}:{}.{}:{}:{}:{}:{}",
            self.device_name,
            self.ordinal,
            self.compute_major,
            self.compute_minor,
            self.multi_processor_count,
            self.shared_mem_per_block,
            self.max_threads_per_block,
            self.mem_pitch
        )
    }

    /// Compute 64-bit SeaHash fingerprint of CUDA device capabilities for cache keying.
    pub fn cache_key_hash(&self) -> u64 {
        let mut key_str = self.fingerprint_string();
        if self.supports_fp8_native() {
            key_str.push_str(":fp8");
        }
        seahash::hash(key_str.as_bytes())
    }

    /// Returns true if native FP8 matrix cores are supported (Compute Capability >= 8.9 / Ada/Hopper).
    pub fn supports_fp8_native(&self) -> bool {
        self.compute_major > 8 || (self.compute_major == 8 && self.compute_minor >= 9)
    }

    /// CUDA target architecture string, e.g. `"sm_89"` for Ada.
    pub fn arch_str(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }

    /// Hopper-class warpgroup MMA (`wgmma`, sm_90a). Ada (sm_89) does not
    /// have it - its FP8 path is `mma.sync` - so kernels shaped for `wgmma`
    /// must not be declared on this device.
    pub fn supports_wgmma(&self) -> bool {
        self.compute_major >= 9
    }

    /// Blackwell block-scaled tensor cores (MXFP8/MXFP4/NVFP4 with E8M0
    /// scale factors, sm_100+). Absent on Ada: its FP8 `mma.sync` takes a
    /// per-tensor or per-16 inline scale, not the block-scaled `mx` form.
    pub fn supports_block_scaled_mxfp8(&self) -> bool {
        self.compute_major >= 10
    }

    /// Arithmetic dtypes the CUDA backend accepts as storage/compute element
    /// types. F32 is the compute type of every kernel; F16/BF16 are served by
    /// the storage and collective/transport paths. FP8 is not an
    /// [`ArithType`] - it is a storage encoding gated by
    /// [`Self::supports_fp8_native`].
    pub fn supported_arith_dtypes(&self) -> &'static [ArithType] {
        &[ArithType::F32, ArithType::F16, ArithType::BF16]
    }

    /// Capability gate checking if a quantization format is supported on device.
    ///
    /// Answers from [`SUPPORTED_QUANT_FORMATS`] only: a format this backend has
    /// no path for is unsupported, not assumed supported. FP8 and its block
    /// form additionally require native FP8 `mma.sync`.
    pub fn supports_quant_format(&self, format: QuantFormat) -> bool {
        match format {
            QuantFormat::Fp8 | QuantFormat::Fp8Block16 => {
                self.supports_fp8_native() && SUPPORTED_QUANT_FORMATS.contains(&format)
            }
            other => SUPPORTED_QUANT_FORMATS.contains(&other),
        }
    }

    /// Resource limit validation: check if requested shared memory and block threads exceed device ceilings.
    pub fn validate_resource_limits(
        &self,
        requested_shared_mem_bytes: u32,
        threads_per_block: u32,
    ) -> bool {
        requested_shared_mem_bytes <= self.shared_mem_per_block
            && threads_per_block <= self.max_threads_per_block
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The enumerated list is the contract: a format with no CUDA path is
    /// unsupported instead of being assumed supported by a catch-all arm.
    #[test]
    fn unlisted_quant_format_is_unsupported() {
        let caps = CudaCaps::probe_default(0, "CUDA Test Device".into(), 8, 9);
        assert!(caps.supports_quant_format(QuantFormat::Q8_0));
        assert!(caps.supports_quant_format(QuantFormat::Q4K));
        assert!(!SUPPORTED_QUANT_FORMATS.contains(&QuantFormat::TreePie));
        assert!(!caps.supports_quant_format(QuantFormat::TreePie));
    }

    /// FP8 stays hardware-gated: listed, but only on devices with native FP8
    /// `mma.sync`.
    #[test]
    fn fp8_is_gated_by_hardware() {
        let ada = CudaCaps::probe_default(0, "Ada".into(), 8, 9);
        assert!(ada.supports_quant_format(QuantFormat::Fp8));
        let pascal = CudaCaps::probe_default(0, "Pascal".into(), 6, 1);
        assert!(!pascal.supports_quant_format(QuantFormat::Fp8));
    }
}
