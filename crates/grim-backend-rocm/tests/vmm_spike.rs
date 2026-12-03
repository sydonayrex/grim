//! WS-5b Stage-0 Hardware VMM Spike:
//! Probes `hipMemAddressReserve` -> `hipMemCreate` -> `hipMemMap` -> `hipMemUnmap`
//! -> remap new physical slab at the same VA on the live AMD GPU.

#[cfg(feature = "rocm")]
#[test]
fn ws5b_stage0_vmm_stable_va_spike() {
    use grim_backend_rocm::device::handles::hipGetDeviceCount;
    use grim_hip_sys::{
        hipMemAccessDesc, hipMemAccessFlags_hipMemAccessFlagsProtReadWrite,
        hipMemAddressFree, hipMemAddressReserve, hipMemAllocationGranularity_flags_hipMemAllocationGranularityMinimum,
        hipMemAllocationProp, hipMemAllocationType_hipMemAllocationTypePinned, hipMemCreate,
        hipMemGenericAllocationHandle_t, hipMemGetAllocationGranularity, hipMemLocation,
        hipMemLocationType_hipMemLocationTypeDevice, hipMemMap, hipMemRelease, hipMemSetAccess,
        hipMemUnmap,
    };

    let mut count = 0i32;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    if rc != 0 || count <= 0 {
        eprintln!("[ws5b-vmm-spike] skipping: no ROCm GPU detected");
        return;
    }

    let mut prop: hipMemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = hipMemAllocationType_hipMemAllocationTypePinned;
    prop.location = hipMemLocation {
        type_: hipMemLocationType_hipMemLocationTypeDevice,
        id: 0,
    };

    let mut gran: usize = 0;
    let grc = unsafe {
        hipMemGetAllocationGranularity(
            &mut gran,
            &prop,
            hipMemAllocationGranularity_flags_hipMemAllocationGranularityMinimum,
        )
    };
    eprintln!("[ws5b-vmm-spike] granularity rc={grc:?}, gran={gran}");
    if grc != 0 || gran == 0 {
        eprintln!("[ws5b-vmm-spike] RESULT: PATH_B (VMM granularity unsupported on this driver)");
        return;
    }

    let size = gran.max(2 * 1024 * 1024);
    let mut va: *mut std::ffi::c_void = std::ptr::null_mut();
    let rrc = unsafe { hipMemAddressReserve(&mut va, size, gran, std::ptr::null_mut(), 0) };
    eprintln!("[ws5b-vmm-spike] hipMemAddressReserve rc={rrc:?}, va={va:?}");
    if rrc != 0 || va.is_null() {
        eprintln!("[ws5b-vmm-spike] RESULT: PATH_B (hipMemAddressReserve failed)");
        return;
    }

    let mut h1: hipMemGenericAllocationHandle_t = std::ptr::null_mut();
    let mut h2: hipMemGenericAllocationHandle_t = std::ptr::null_mut();
    let c1 = unsafe { hipMemCreate(&mut h1, size, &prop, 0) };
    let c2 = unsafe { hipMemCreate(&mut h2, size, &prop, 0) };
    eprintln!("[ws5b-vmm-spike] hipMemCreate c1={c1:?}, c2={c2:?}");

    let access = hipMemAccessDesc {
        location: hipMemLocation {
            type_: hipMemLocationType_hipMemLocationTypeDevice,
            id: 0,
        },
        flags: hipMemAccessFlags_hipMemAccessFlagsProtReadWrite,
    };

    let mut path_a_ok = false;
    if c1 == 0 && c2 == 0 {
        let m1 = unsafe { hipMemMap(va, size, 0, h1, 0) };
        let a1 = unsafe { hipMemSetAccess(va, size, &access, 1) };
        let u1 = unsafe { hipMemUnmap(va, size) };
        // Remap second physical slab at the EXACT same VA!
        let m2 = unsafe { hipMemMap(va, size, 0, h2, 0) };
        let a2 = unsafe { hipMemSetAccess(va, size, &access, 1) };
        let u2 = unsafe { hipMemUnmap(va, size) };
        eprintln!("[ws5b-vmm-spike] map1={m1:?} acc1={a1:?} unmap1={u1:?} map2={m2:?} acc2={a2:?} unmap2={u2:?}");
        path_a_ok = m1 == 0 && a1 == 0 && u1 == 0 && m2 == 0 && a2 == 0 && u2 == 0;
    }

    if !h1.is_null() {
        let _ = unsafe { hipMemRelease(h1) };
    }
    if !h2.is_null() {
        let _ = unsafe { hipMemRelease(h2) };
    }
    let _ = unsafe { hipMemAddressFree(va, size) };

    if path_a_ok {
        eprintln!("[ws5b-vmm-spike] RESULT: PATH_A_CONFIRMED (stable GPU VA physical slab swap works!)");
    } else {
        eprintln!("[ws5b-vmm-spike] RESULT: PATH_B (VMM remap failed; use graph-invalidation fallback)");
    }
}
