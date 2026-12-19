//! `MetalCaps`: Apple Metal hardware capability probe, resource limits, capability gating, and cache key fingerprinting.

use grim_tensor::dtype::QuantFormat;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Every [`QuantFormat`] the Metal backend serves, in `grim-tensor`
/// declaration order: the formats with a Metal kernel or host-dequant path.
/// `supports_quant_format` answers from this list, so a format added to the
/// enum upstream is unsupported here until it is deliberately listed - the
/// previous `_ => true` default claimed kernels that did not exist.
pub const SUPPORTED_QUANT_FORMATS: &[QuantFormat] = &[
    QuantFormat::Q8_0,
    QuantFormat::Q4K,
    QuantFormat::Q5K,
    QuantFormat::Q6K,
    QuantFormat::Fp8,
    QuantFormat::Fp8Block16,
    QuantFormat::Iq4Nl,
    QuantFormat::Iq3Xxs,
    QuantFormat::Iq3S,
    QuantFormat::Iq2Xxs,
    QuantFormat::Iq2Xs,
    QuantFormat::Iq2S,
];

static CAP_EPOCH: AtomicU64 = AtomicU64::new(0);
static CACHED_FINGERPRINT: Mutex<Option<String>> = Mutex::new(None);

/// Hardware capabilities and resource ceilings for an Apple Metal GPU device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MetalCaps {
    pub device_name: String,
    pub registry_id: u64,
    pub gpu_family: u32,
    pub max_threadgroup_memory_length: u32,
    pub max_threads_per_threadgroup: u32,
    pub supports_fp16: bool,
    pub supports_bf16: bool,
    pub supports_fp8: bool,
    /// True on Apple Silicon with hardware SIMD-group matrix multiply (Apple GPU Family 7+ / M1+).
    pub supports_simdgroup_matrix: bool,
    /// Apple Silicon Unified Memory flag (zero-copy between CPU & GPU).
    pub unified_memory: bool,
    pub epoch: u64,
}

impl MetalCaps {
    /// Probes default capabilities for a device name and registry ID.
    pub fn probe_default(registry_id: u64, device_name: String, gpu_family: u32) -> Self {
        let spec = Self {
            device_name,
            registry_id,
            gpu_family,
            max_threadgroup_memory_length: 32768, // 32KB default Metal threadgroup memory ceiling
            max_threads_per_threadgroup: 1024,
            supports_fp16: true,
            supports_bf16: true,
            supports_fp8: gpu_family >= 8, // Apple M3/M4 / GPUFamily8+ supports FP8
            supports_simdgroup_matrix: gpu_family >= 7, // Apple M1+ supports simdgroup_matrix
            unified_memory: true,          // Apple Silicon unified memory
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
            "{}:{}:{}:{}:{}",
            self.device_name,
            self.registry_id,
            self.gpu_family,
            self.max_threadgroup_memory_length,
            self.max_threads_per_threadgroup
        )
    }

    /// Compute 64-bit SeaHash fingerprint of Metal device capabilities for cache keying.
    pub fn cache_key_hash(&self) -> u64 {
        let mut key_str = self.fingerprint_string();
        if self.supports_fp8 {
            key_str.push_str(":fp8");
        }
        seahash::hash(key_str.as_bytes())
    }

    /// Capability gate checking if a quantization format is supported on device.
    ///
    /// Answers from [`SUPPORTED_QUANT_FORMATS`] only: a format this backend has
    /// no path for is unsupported, not assumed supported. FP8 and its block
    /// form additionally require FP8 shader support.
    pub fn supports_quant_format(&self, format: QuantFormat) -> bool {
        match format {
            QuantFormat::Fp8 | QuantFormat::Fp8Block16 => {
                self.supports_fp8 && SUPPORTED_QUANT_FORMATS.contains(&format)
            }
            other => SUPPORTED_QUANT_FORMATS.contains(&other),
        }
    }

    /// Resource limit validation: check if requested threadgroup memory and thread count exceed device ceilings.
    pub fn validate_resource_limits(
        &self,
        requested_threadgroup_mem_bytes: u32,
        threads_per_threadgroup: u32,
    ) -> bool {
        requested_threadgroup_mem_bytes <= self.max_threadgroup_memory_length
            && threads_per_threadgroup <= self.max_threads_per_threadgroup
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The enumerated list is the contract: a format with no Metal path is
    /// unsupported instead of being assumed supported by a catch-all arm.
    #[test]
    fn unlisted_quant_format_is_unsupported() {
        let caps = MetalCaps::probe_default(1001, "Apple M3 Max GPU".into(), 8);
        assert!(caps.supports_quant_format(QuantFormat::Q8_0));
        assert!(caps.supports_quant_format(QuantFormat::Q4K));
        assert!(!SUPPORTED_QUANT_FORMATS.contains(&QuantFormat::W4A16));
        assert!(!caps.supports_quant_format(QuantFormat::W4A16));
    }

    /// FP8 stays hardware-gated: listed, but only on GPUs with FP8 support.
    #[test]
    fn fp8_is_gated_by_hardware() {
        let fp8 = MetalCaps::probe_default(1001, "Apple M3 Max GPU".into(), 8);
        assert!(fp8.supports_quant_format(QuantFormat::Fp8));
        let mut no_fp8 = fp8.clone();
        no_fp8.supports_fp8 = false;
        assert!(!no_fp8.supports_quant_format(QuantFormat::Fp8));
    }
}
