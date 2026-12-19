//! Path-A ROCm VMM physical slab backend for `ElasticSlabPool`.
//!
//! Reserves a stable GPU virtual address (`hipMemAddressReserve`) once and maps/unmaps
//! physical VRAM handles (`hipMemCreate` / `hipMemMap` / `hipMemUnmap` / `hipMemRelease`)
//! on demand without changing the device pointer baked into captured HIP graphs.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use grim_memory::elastic_slab::PhysicalSlabBackend;

struct VmmSlabState {
    va: *mut c_void,
    size: usize,
    device_id: i32,
    handle: Option<grim_hip_sys::hipMemGenericAllocationHandle_t>,
}

// SAFETY: GPU virtual addresses and HIP generic allocation handles are process-wide
// device resources synchronized by the enclosing `Mutex`.
unsafe impl Send for VmmSlabState {}

/// RAII ROCm VMM backend implementing `PhysicalSlabBackend` for `ElasticSlabPool`.
pub struct RocmVmmSlabBackend {
    slabs: Mutex<HashMap<u64, VmmSlabState>>,
}

impl Default for RocmVmmSlabBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl RocmVmmSlabBackend {
    pub fn new() -> Self {
        Self {
            slabs: Mutex::new(HashMap::new()),
        }
    }

    /// Reserve a stable GPU VA for `slab_id` and map its initial physical backing.
    /// Returns the stable GPU device pointer (`va`).
    pub fn reserve_and_map(
        &self,
        slab_id: u64,
        device_id: i32,
        requested_bytes: usize,
    ) -> Result<*mut c_void, String> {
        // Every raw HIP seam is pinned to its device: VMM calls bind to the
        // calling thread's current context.
        let _dev_guard = crate::device::util::DeviceGuard::set(device_id);
        let prop = Self::alloc_prop(device_id);
        let mut gran: usize = 0;
        let grc = unsafe {
            grim_hip_sys::hipMemGetAllocationGranularity(
                &mut gran,
                &prop,
                grim_hip_sys::hipMemAllocationGranularity_flags_hipMemAllocationGranularityMinimum,
            )
        };
        if grc != 0 || gran == 0 {
            return Err(format!("hipMemGetAllocationGranularity failed: rc={grc}"));
        }
        let size = ((requested_bytes.max(1) + gran - 1) / gran) * gran;

        let mut va: *mut c_void = std::ptr::null_mut();
        let rrc = unsafe {
            grim_hip_sys::hipMemAddressReserve(&mut va, size, gran, std::ptr::null_mut(), 0)
        };
        if rrc != 0 || va.is_null() {
            return Err(format!("hipMemAddressReserve failed: rc={rrc}"));
        }

        let handle = match Self::map_fresh_handle(va, size, device_id) {
            Ok(h) => h,
            Err(e) => {
                let _ = unsafe { grim_hip_sys::hipMemAddressFree(va, size) };
                return Err(e);
            }
        };

        self.slabs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                slab_id,
                VmmSlabState {
                    va,
                    size,
                    device_id,
                    handle: Some(handle),
                },
            );
        Ok(va)
    }

    /// Query the stable GPU VA for `slab_id`.
    pub fn device_ptr(&self, slab_id: u64) -> Option<*mut c_void> {
        self.slabs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slab_id)
            .map(|s| s.va)
    }

    /// True when `slab_id` currently has physical backing mapped.
    pub fn is_mapped(&self, slab_id: u64) -> bool {
        self.slabs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slab_id)
            .is_some_and(|s| s.handle.is_some())
    }

    fn alloc_prop(device_id: i32) -> grim_hip_sys::hipMemAllocationProp {
        let mut prop: grim_hip_sys::hipMemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = grim_hip_sys::hipMemAllocationType_hipMemAllocationTypePinned;
        prop.location = grim_hip_sys::hipMemLocation {
            type_: grim_hip_sys::hipMemLocationType_hipMemLocationTypeDevice,
            id: device_id,
        };
        prop
    }

    fn map_fresh_handle(
        va: *mut c_void,
        size: usize,
        device_id: i32,
    ) -> Result<grim_hip_sys::hipMemGenericAllocationHandle_t, String> {
        let _dev_guard = crate::device::util::DeviceGuard::set(device_id);
        let prop = Self::alloc_prop(device_id);
        let mut handle: grim_hip_sys::hipMemGenericAllocationHandle_t = std::ptr::null_mut();
        let crc = unsafe { grim_hip_sys::hipMemCreate(&mut handle, size, &prop, 0) };
        if crc != 0 || handle.is_null() {
            return Err(format!("hipMemCreate failed: rc={crc}"));
        }
        let mrc = unsafe { grim_hip_sys::hipMemMap(va, size, 0, handle, 0) };
        if mrc != 0 {
            let _ = unsafe { grim_hip_sys::hipMemRelease(handle) };
            return Err(format!("hipMemMap failed: rc={mrc}"));
        }
        let access = grim_hip_sys::hipMemAccessDesc {
            location: grim_hip_sys::hipMemLocation {
                type_: grim_hip_sys::hipMemLocationType_hipMemLocationTypeDevice,
                id: device_id,
            },
            flags: grim_hip_sys::hipMemAccessFlags_hipMemAccessFlagsProtReadWrite,
        };
        let arc = unsafe { grim_hip_sys::hipMemSetAccess(va, size, &access, 1) };
        if arc != 0 {
            let _ = unsafe { grim_hip_sys::hipMemUnmap(va, size) };
            let _ = unsafe { grim_hip_sys::hipMemRelease(handle) };
            return Err(format!("hipMemSetAccess failed: rc={arc}"));
        }
        Ok(handle)
    }
}

impl PhysicalSlabBackend for RocmVmmSlabBackend {
    fn detach_slab(&self, slab_id: u64) -> Result<(), String> {
        let mut guard = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = guard.get_mut(&slab_id) else {
            return Err(format!("VMM slab {slab_id} not registered"));
        };
        let _dev_guard = crate::device::util::DeviceGuard::set(state.device_id);
        if let Some(handle) = state.handle.take() {
            let urc = unsafe { grim_hip_sys::hipMemUnmap(state.va, state.size) };
            let rrc = unsafe { grim_hip_sys::hipMemRelease(handle) };
            if urc != 0 || rrc != 0 {
                return Err(format!("detach_slab failed: unmap={urc}, release={rrc}"));
            }
        }
        Ok(())
    }

    fn reattach_slab(&self, slab_id: u64) -> Result<(), String> {
        let mut guard = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = guard.get_mut(&slab_id) else {
            return Err(format!("VMM slab {slab_id} not registered"));
        };
        if state.handle.is_some() {
            return Ok(());
        }
        let handle = Self::map_fresh_handle(state.va, state.size, state.device_id)?;
        state.handle = Some(handle);
        Ok(())
    }
}

impl Drop for RocmVmmSlabBackend {
    fn drop(&mut self) {
        let mut guard = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        for (_, mut state) in guard.drain() {
            let _dev_guard = crate::device::util::DeviceGuard::set(state.device_id);
            if let Some(handle) = state.handle.take() {
                let _ = unsafe { grim_hip_sys::hipMemUnmap(state.va, state.size) };
                let _ = unsafe { grim_hip_sys::hipMemRelease(handle) };
            }
            let _ = unsafe { grim_hip_sys::hipMemAddressFree(state.va, state.size) };
        }
    }
}
