//! `VulkanCaps`: Physical device property probe, limits, capability gating, and cache key hashing.

use grim_tensor::dtype::QuantFormat;

/// Every [`QuantFormat`] the Vulkan backend serves, in `grim-tensor`
/// declaration order: the formats with a Vulkan kernel or a host-dequant
/// fallback in `quantized_matmul`. `supports_quant_format` answers from this
/// list, so a format added to the enum upstream is unsupported here until it
/// is deliberately listed - the previous `_ => true` default claimed kernels
/// that did not exist.
///
/// Deliberately absent are the formats the backend refuses by name:
/// `Fp8Sparse24`, `Fp8Sparse24Hw` and `Int8PerChannel` have no Vulkan route,
/// and `W4A4OstQuant` has neither a kernel nor a host decode here.
pub const SUPPORTED_QUANT_FORMATS: &[QuantFormat] = &[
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
    QuantFormat::Fp8Blocked16,
    QuantFormat::W4A16,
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

/// Hardware capabilities and resource ceilings for a Vulkan physical device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VulkanCaps {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub max_shared_memory_bytes: u32,
    pub max_workgroup_invocations: u32,
    pub max_workgroup_size: [u32; 3],
    pub supports_fp16: bool,
    pub supports_bf16: bool,
    pub supports_fp8: bool,
    /// True when the device supports `buffer_atomic_add_f32` / `OpAtomicFAdd` on SSBOs.
    /// Required by the MoE fused dispatch kernel.
    pub supports_fp32_atomic_add: bool,
    /// True when device supports `VK_KHR_shader_subgroup_arithmetic` (subgroupAdd, subgroupMax).
    pub supports_subgroup_arithmetic: bool,
    /// Subgroup/Wavefront size (e.g. 32 on RDNA/NVIDIA, 64 on GCN/CDNA/RDNA-wave64).
    pub subgroup_size: u32,
    /// True when device supports `VK_KHR_timeline_semaphore` for pipelined asynchronous queues.
    pub supports_timeline_semaphores: bool,
    /// True when device supports `VK_EXT_external_memory_host` for zero-copy mmap tensor loading.
    pub supports_external_memory_host: bool,
    /// True when device supports `VK_KHR_cooperative_matrix` for hardware matrix cores.
    pub supports_cooperative_matrix: bool,
}

impl VulkanCaps {
    /// Probes default capabilities for a device name and properties.
    pub fn probe_default(
        device_name: String,
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        supports_fp8: bool,
    ) -> Self {
        // AMD RDNA 3+ (gfx1100+, 0x1002) and NVIDIA Pascal+ (0x10de):
        // These support native FP32 atomic add on SSBOs via GL_EXT_shader_atomic_float / OpAtomicFAdd.
        let supports_fp32_atomic_add =
            (vendor_id == 0x1002 && (0x7440..=0x75ff).contains(&device_id)) || vendor_id == 0x10de;
        // Intel executes EU threads at SIMD16; AMD RDNA (wave32) and
        // NVIDIA (warp32) both dispatch 32-lane subgroups.
        let subgroup_size = if vendor_id == 0x8086 { 16 } else { 32 };
        Self {
            device_name,
            vendor_id,
            device_id,
            driver_version,
            max_shared_memory_bytes: 32768, // 32KB default VkPhysicalDeviceLimits ceiling
            max_workgroup_invocations: 1024,
            max_workgroup_size: [1024, 1024, 64],
            supports_fp16: true,
            supports_bf16: true,
            supports_fp8,
            supports_fp32_atomic_add,
            supports_subgroup_arithmetic: true,
            subgroup_size,
            supports_timeline_semaphores: true,
            supports_external_memory_host: true,
            supports_cooperative_matrix: vendor_id == 0x10de || vendor_id == 0x1002,
        }
    }

    /// Compute 64-bit SeaHash fingerprint of device capabilities for cache keying.
    pub fn cache_key_hash(&self) -> u64 {
        let mut key_str = format!(
            "{}:{}:{}:{}:{}:{}",
            self.device_name,
            self.vendor_id,
            self.device_id,
            self.driver_version,
            self.max_shared_memory_bytes,
            self.max_workgroup_invocations
        );
        if self.supports_fp16 {
            key_str.push_str(":fp16");
        }
        if self.supports_bf16 {
            key_str.push_str(":bf16");
        }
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

    /// Resource limit validation: check if requested shared memory and workgroup size exceed device ceilings.
    pub fn validate_resource_limits(
        &self,
        requested_shared_mem_bytes: u32,
        workgroup_invocations: u32,
    ) -> bool {
        requested_shared_mem_bytes <= self.max_shared_memory_bytes
            && workgroup_invocations <= self.max_workgroup_invocations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The enumerated list is the contract: a format the backend refuses by
    /// name is unsupported instead of being assumed supported by a catch-all.
    #[test]
    fn unlisted_quant_format_is_unsupported() {
        let caps = VulkanCaps::probe_default("Vulkan Test Device".into(), 0x1002, 0x744c, 1, true);
        assert!(caps.supports_quant_format(QuantFormat::Q8_0));
        assert!(caps.supports_quant_format(QuantFormat::Q4K));
        assert!(!SUPPORTED_QUANT_FORMATS.contains(&QuantFormat::Fp8Sparse24));
        assert!(!caps.supports_quant_format(QuantFormat::Fp8Sparse24));
    }

    /// FP8 stays shader-gated: listed, but only when the device reports it.
    #[test]
    fn fp8_is_gated_by_hardware() {
        let fp8 = VulkanCaps::probe_default("FP8 Device".into(), 0x1002, 0x744c, 1, true);
        assert!(fp8.supports_quant_format(QuantFormat::Fp8));
        let mut no_fp8 = fp8.clone();
        no_fp8.supports_fp8 = false;
        assert!(!no_fp8.supports_quant_format(QuantFormat::Fp8));
    }
}
