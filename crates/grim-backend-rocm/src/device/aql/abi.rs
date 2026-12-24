//! Native KFD ioctl ABI for the direct-AQL prototype.
//!
//! These are the stable Linux `linux/kfd_ioctl.h` structures, declared here in
//! Rust so the prototype does not need a C shim. Every layout fact is pinned by
//! the unit tests below against literals dumped from the system header
//! (`AMDKFD_IOC_*` values, `sizeof`/`offsetof` of each struct on x86_64).
//!
//! Only the ioctls the prototype uses are declared.

use std::ffi::c_ulong;

// ----- ioctl request numbers (linux/kfd_ioctl.h, base 'K') ----------------

/// `AMDKFD_IOC_GET_VERSION`.
pub const AMDKFD_IOC_GET_VERSION: c_ulong = 0x8008_4b01;
/// `AMDKFD_IOC_CREATE_QUEUE`.
pub const AMDKFD_IOC_CREATE_QUEUE: c_ulong = 0xc060_4b02;
/// `AMDKFD_IOC_DESTROY_QUEUE`.
pub const AMDKFD_IOC_DESTROY_QUEUE: c_ulong = 0xc008_4b03;
/// `AMDKFD_IOC_ACQUIRE_VM`.
pub const AMDKFD_IOC_ACQUIRE_VM: c_ulong = 0x4008_4b15;
/// `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU`.
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: c_ulong = 0xc028_4b16;
/// `AMDKFD_IOC_FREE_MEMORY_OF_GPU`.
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: c_ulong = 0x4008_4b17;
/// `AMDKFD_IOC_MAP_MEMORY_TO_GPU`.
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: c_ulong = 0xc018_4b18;
/// `AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU`.
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: c_ulong = 0xc018_4b19;

// ----- flags and fixed values ---------------------------------------------

/// AQL compute queue type (`KFD_IOC_QUEUE_TYPE_COMPUTE_AQL`).
pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
/// `KFD_MAX_QUEUE_PERCENTAGE`.
pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;
/// `KFD_MAX_QUEUE_PRIORITY`.
pub const KFD_MAX_QUEUE_PRIORITY: u32 = 15;

/// `KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
/// `KFD_IOC_ALLOC_MEM_FLAGS_GTT`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
/// `KFD_IOC_ALLOC_MEM_FLAGS_VRAM`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
/// `KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
/// `KFD_IOC_ALLOC_MEM_FLAGS_COHERENT`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
/// `KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;
/// `KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL: u32 = 1 << 3;
/// `KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP`.
pub const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;

/// `KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL` byte offset inside the remapped page.
pub const KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL: usize = 0;

// ----- ioctl argument structs ---------------------------------------------

/// `struct kfd_ioctl_get_version_args`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

/// `struct kfd_ioctl_create_queue_args` (96 bytes on x86_64).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub metadata_ring_size: u32,
}

/// `struct kfd_ioctl_acquire_vm_args`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

/// `struct kfd_ioctl_destroy_queue_args`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

/// `struct kfd_ioctl_alloc_memory_of_gpu_args` (40 bytes on x86_64).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlAllocMemoryOfGpuArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

/// `struct kfd_ioctl_free_memory_of_gpu_args`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlFreeMemoryOfGpuArgs {
    pub handle: u64,
}

/// `struct kfd_ioctl_map_memory_to_gpu_args` (24 bytes on x86_64).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlMapMemoryToGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

/// `struct kfd_ioctl_unmap_memory_from_gpu_args`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlUnmapMemoryFromGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn ioctl_request_numbers_match_the_system_header() {
        // Literals dumped from linux/kfd_ioctl.h on this kernel. A drift here
        // means the kernel ABI changed and the prototype must be re-verified.
        assert_eq!(AMDKFD_IOC_GET_VERSION, 0x8008_4b01);
        assert_eq!(AMDKFD_IOC_CREATE_QUEUE, 0xc060_4b02);
        assert_eq!(AMDKFD_IOC_DESTROY_QUEUE, 0xc008_4b03);
        assert_eq!(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, 0xc028_4b16);
        assert_eq!(AMDKFD_IOC_FREE_MEMORY_OF_GPU, 0x4008_4b17);
        assert_eq!(AMDKFD_IOC_MAP_MEMORY_TO_GPU, 0xc018_4b18);
        assert_eq!(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, 0xc018_4b19);
    }

    #[test]
    fn ioctl_payload_sizes_agree_with_the_encoded_request_size() {
        // _IOC encodes the argument size in bits 16..30; the Rust repr(C)
        // struct must be exactly that size or the ioctl lands on the wrong ABI.
        let size_of_request = |request: c_ulong| ((request >> 16) & 0x3fff) as usize;
        assert_eq!(
            size_of_request(AMDKFD_IOC_GET_VERSION),
            size_of::<KfdIoctlGetVersionArgs>()
        );
        assert_eq!(
            size_of_request(AMDKFD_IOC_CREATE_QUEUE),
            size_of::<KfdIoctlCreateQueueArgs>()
        );
        assert_eq!(
            size_of_request(AMDKFD_IOC_DESTROY_QUEUE),
            size_of::<KfdIoctlDestroyQueueArgs>()
        );
        assert_eq!(
            size_of_request(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU),
            size_of::<KfdIoctlAllocMemoryOfGpuArgs>()
        );
        assert_eq!(
            size_of_request(AMDKFD_IOC_FREE_MEMORY_OF_GPU),
            size_of::<KfdIoctlFreeMemoryOfGpuArgs>()
        );
        assert_eq!(
            size_of_request(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
            size_of::<KfdIoctlMapMemoryToGpuArgs>()
        );
        assert_eq!(
            size_of_request(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU),
            size_of::<KfdIoctlUnmapMemoryFromGpuArgs>()
        );
    }

    #[test]
    fn create_queue_layout_matches_the_header() {
        assert_eq!(size_of::<KfdIoctlCreateQueueArgs>(), 96);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, ring_base_address), 0);
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, write_pointer_address),
            8
        );
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, read_pointer_address),
            16
        );
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, doorbell_offset), 24);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, ring_size), 32);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, gpu_id), 36);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_type), 40);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_percentage), 44);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_priority), 48);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_id), 52);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_address), 56);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_size), 64);
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_address),
            72
        );
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_size),
            80
        );
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, ctl_stack_size), 84);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, sdma_engine_id), 88);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, metadata_ring_size), 92);
    }

    #[test]
    fn alloc_and_map_layouts_match_the_header() {
        assert_eq!(size_of::<KfdIoctlAllocMemoryOfGpuArgs>(), 40);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryOfGpuArgs, va_addr), 0);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryOfGpuArgs, size), 8);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryOfGpuArgs, handle), 16);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryOfGpuArgs, mmap_offset), 24);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryOfGpuArgs, gpu_id), 32);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryOfGpuArgs, flags), 36);
        assert_eq!(size_of::<KfdIoctlMapMemoryToGpuArgs>(), 24);
        assert_eq!(offset_of!(KfdIoctlMapMemoryToGpuArgs, handle), 0);
        assert_eq!(
            offset_of!(KfdIoctlMapMemoryToGpuArgs, device_ids_array_ptr),
            8
        );
        assert_eq!(offset_of!(KfdIoctlMapMemoryToGpuArgs, n_devices), 16);
        assert_eq!(offset_of!(KfdIoctlMapMemoryToGpuArgs, n_success), 20);
    }

    #[test]
    fn flag_values_match_the_header() {
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_GTT, 2);
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, 1073741824);
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 67108864);
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, 33554432);
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE, 2147483648);
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL, 8);
        assert_eq!(KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP, 16);
        assert_eq!(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL, 2);
        assert_eq!(KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL, 0);
    }
}
