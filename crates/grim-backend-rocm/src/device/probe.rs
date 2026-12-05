//! Device-feature probes — small functions that ask HIP runtime a [see: `hipDeviceGetAttribute`, `unsafe`]

use crate::device::util::{DeviceGuard, detect_gpu_arch};
use grim_tensor::error::{Error, Result};
use std::fs;
use std::path::PathBuf;

use super::handles::{
    HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    HIP_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
    hipDeviceGetAttribute,
};

/// HIP attribute ID for maximum shared memory (LDS) per block.
/// ROCm 7.x enum value (the old CUDA-style `3` read CanMapHostMemory).
pub const HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 74;

/// Query maximum threads per block for a specific device ordinal.
pub fn max_threads_per_block(device_ordinal: usize) -> u32 {
    let mut val: i32 = 0;
    let _guard = DeviceGuard::set(device_ordinal as i32);
    unsafe {
        let status = hipDeviceGetAttribute(
            &mut val,
            HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            device_ordinal as i32,
        );
        if status == 0 && val > 0 {
            val as u32
        } else {
            1024
        }
    }
}

/// Query active compute unit (multiprocessor) count for a specific device ordinal.
pub fn active_cu_count(device_ordinal: usize) -> u32 {
    let mut val: i32 = 0;
    let _guard = DeviceGuard::set(device_ordinal as i32);
    unsafe {
        let status = hipDeviceGetAttribute(
            &mut val,
            HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device_ordinal as i32,
        );
        if status == 0 && val > 0 {
            val as u32
        } else {
            64
        }
    }
}

/// Query wavefront execution size (32 or 64) for a specific device ordinal.
pub fn wavefront_size(device_ordinal: usize) -> u32 {
    if let Ok(s) = std::env::var("GRIM_WAVEFRONT_SIZE") {
        if let Ok(val) = s.parse::<u32>() {
            return val;
        }
    }
    let arch = crate::device::util::detect_gpu_arch(device_ordinal as i32);
    match crate::quantization::gcn_arch(&arch) {
        crate::quantization::GcnArch::RDNA1
        | crate::quantization::GcnArch::RDNA2
        | crate::quantization::GcnArch::RDNA3
        | crate::quantization::GcnArch::RDNA4
        | crate::quantization::GcnArch::UDNA => 32,
        _ => {
            let mut val: i32 = 0;
            let _guard = DeviceGuard::set(device_ordinal as i32);
            unsafe {
                let status = hipDeviceGetAttribute(
                    &mut val,
                    HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
                    device_ordinal as i32,
                );
                if status == 0 && val == 64 && arch.starts_with("gfx9") {
                    64
                } else {
                    32
                }
            }
        }
    }
}

/// Query a device attribute, returning `None` when the runtime rejects it.
///
/// Unlike the `max_*` helpers this never substitutes a default: callers that
/// must record "the query failed" (occupancy inputs, capability snapshots)
/// can distinguish a real answer from a fallback.
pub fn try_device_attribute(device_ordinal: usize, attribute: i32) -> Option<u32> {
    let mut val: i32 = 0;
    let _guard = DeviceGuard::set(device_ordinal as i32);
    unsafe {
        let status = hipDeviceGetAttribute(&mut val, attribute, device_ordinal as i32);
        (status == 0 && val > 0).then_some(val as u32)
    }
}

/// Query maximum shared memory (LDS) in bytes per block for a specific device ordinal.
pub fn max_shared_mem(device_ordinal: usize) -> u32 {
    let mut val: i32 = 0;
    let _guard = DeviceGuard::set(device_ordinal as i32);
    unsafe {
        let status = hipDeviceGetAttribute(
            &mut val,
            HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            device_ordinal as i32,
        );
        if status == 0 && val > 0 {
            val as u32
        } else {
            384 * 1024
        }
    }
}

/// XNACK probe for unified memory availability. Returns true if the [see: `hipMemAdvise`]
pub fn probe_xnack(device_ordinal: usize) -> bool {
    let mut val: i32 = 0;
    let _guard = DeviceGuard::set(device_ordinal as i32);
    unsafe {
        let status = hipDeviceGetAttribute(
            &mut val,
            HIP_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
            device_ordinal as i32,
        );
        status == 0 && val == 1
    }
}

/// System ROCm installation info resolved dynamically.
#[derive(Debug, Clone)]
pub struct SystemRocmInfo {
    /// Resolved root path of the ROCm installation.
    pub path: PathBuf,
    /// Read version string (e.g. "6.1.0"), or "unknown".
    pub version: String,
}

/// Dynamic ROCm runtime discovery. Queries environment variables and fallbacks
pub fn probe_system_rocm() -> Result<SystemRocmInfo> {
    let paths_to_check = [
        std::env::var("ROCM_PATH").ok(),
        std::env::var("HIP_PATH").ok(),
        Some("/opt/rocm".to_string()),
        Some("/usr/local/rocm".to_string()),
    ];

    for path_str in paths_to_check.iter().flatten() {
        {
            let path = PathBuf::from(path_str);
            if path.exists() {
                // Try reading .info/version file
                let version_file = path.join(".info/version");
                let version = if version_file.exists() {
                    fs::read_to_string(&version_file)
                        .map(|s| s.trim().to_string())
                        .unwrap_or_else(|_| "unknown".to_string())
                } else {
                    "unknown".to_string();
                    // Try parsing version from bin/hipcc --version or fallback
                    "unknown".to_string()
                };

                return Ok(SystemRocmInfo { path, version });
            }
        }
    }

    Err(Error::Backend(
        "ROCm installation not found on the system. Ensure ROCM_PATH or HIP_PATH is set.".into(),
    ))
}

/// GPU hardware capability snapshot queried dynamically from the host active device.
#[derive(Debug, Clone)]
pub struct HostGpuCapabilities {
    /// Detected GCN target architecture (e.g., "gfx1100").
    pub gcn: String,
    /// Detected wavefront execution size (32 or 64).
    pub wavefront_size: u32,
    /// Maximum Local Data Share (LDS) shared memory size in bytes.
    pub lds_size_bytes: u32,
}

/// Query host GPU capabilities for a specific ordinal using the active system HIP FFI.
pub fn probe_host_gpu(device_ordinal: usize) -> Result<HostGpuCapabilities> {
    let gcn = detect_gpu_arch(device_ordinal as i32);
    let mut warp_val: i32 = 0;
    let mut lds_val: i32 = 0;

    let _guard = DeviceGuard::set(device_ordinal as i32);
    unsafe {
        let warp_status = hipDeviceGetAttribute(
            &mut warp_val,
            HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
            device_ordinal as i32,
        );
        if warp_status != 0 {
            return Err(Error::Backend(format!(
                "hipDeviceGetAttribute WARP_SIZE failed: error code {warp_status}"
            )));
        }

        let lds_status = hipDeviceGetAttribute(
            &mut lds_val,
            HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            device_ordinal as i32,
        );
        if lds_status != 0 {
            return Err(Error::Backend(format!(
                "hipDeviceGetAttribute MAX_SHARED_MEMORY failed: error code {lds_status}"
            )));
        }
    }

    Ok(HostGpuCapabilities {
        gcn,
        wavefront_size: warp_val as u32,
        lds_size_bytes: lds_val as u32,
    })
}

#[cfg(test)]
mod probe_self_tests {
    use super::*;

    #[test]
    fn probe_xnack_returns_bool() {
        let _: bool = probe_xnack(0);
    }
}

/// Returns `true` if a KFD `mem_banks/*/properties` text block declares
/// `heap_type 2` (`HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE`) with `size_in_bytes > 0`,
/// which indicates non-host-visible VRAM (Resizable BAR disabled).
pub fn parse_kfd_mem_bank_is_private_vram(props: &str) -> bool {
    let mut heap_type: Option<u64> = None;
    let mut size_in_bytes: u64 = 0;
    for line in props.lines() {
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next()) {
            (Some("heap_type"), Some(v)) => heap_type = v.parse::<u64>().ok(),
            (Some("size_in_bytes"), Some(v)) => size_in_bytes = v.parse::<u64>().unwrap_or(0),
            _ => {}
        }
    }
    heap_type == Some(2) && size_in_bytes > 0
}

/// Probe `/sys/class/kfd/kfd/topology/nodes/<kfd_node_id>/mem_banks/*/properties`
/// to check if all VRAM banks are host-writable (`HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC`, ReBAR enabled).
/// Returns `false` if any non-empty bank has `heap_type == 2` (`FRAME_BUFFER_PRIVATE`).
pub fn probe_rebar_host_writable(kfd_node_id: usize) -> bool {
    let banks_dir = std::path::PathBuf::from(format!(
        "/sys/class/kfd/kfd/topology/nodes/{kfd_node_id}/mem_banks"
    ));
    let Ok(entries) = std::fs::read_dir(banks_dir) else {
        return true;
    };
    for entry in entries.flatten() {
        let prop_path = entry.path().join("properties");
        if let Ok(contents) = std::fs::read_to_string(prop_path) {
            if parse_kfd_mem_bank_is_private_vram(&contents) {
                return false;
            }
        }
    }
    true
}
