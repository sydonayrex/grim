//! Bitwise parity oracle for the L2-aware CTA swizzle in the WMMA GEMM kernels.
//!
//! The swizzle only reorders which CTA computes which output tile, so it must
//! not move a single value. The GPU case compiles the kernel aggregate twice -
//! `GRIM_SWIZZLE_GROUP_M` 1 (identity order) and 8 (grouped order) - launches
//! the same WMMA kernels with the same inputs on both, and compares the raw
//! f16 bit patterns of the outputs for BITWISE equality.
//!
//! The device-free cases mirror the C++ mapping in Rust and check it against
//! `kernels::tile_geometry::swizzle_tile`, and check that the kernel source
//! routes its block decode through the swizzle with an identity path.
//!
//! GPU run:
//!   GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test swizzle_gpu_parity -- --ignored

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::kernels::source_asm::compute_kernel_source;
use grim_backend_rocm::kernels::tile_geometry::swizzle_tile;
use grim_backend_rocm::kernels::wmma_gemm::KERNEL_SOURCE;
use std::ffi::{CString, c_void};

/// The compile-time toggle the kernel source exposes.
const GROUP_TOGGLE: &str = "GRIM_SWIZZLE_GROUP_M";
/// The shipped default: grouped order, matching `tile_picker::SWIZZLE_GROUP_M`.
const GROUP_DEFAULT: u32 = 64;
/// The identity order the launchers produced before the swizzle was wired.
const GROUP_OFF: u32 = 1;

/// Rust mirror of the C++ `grim_swizzle_tile` in `wmma_gemm.rs`.
///
/// Kept deliberately line-for-line so a drift between the kernel mapping and
/// the canonical helper fails `mirrored_swizzle_matches_tile_geometry_helper`.
fn mirrored_kernel_swizzle(pid: u32, grid_m: u32, grid_n: u32, group_m: u32) -> (u32, u32) {
    if group_m <= 1 || grid_m == 0 || grid_n == 0 {
        let n = if grid_n == 0 { 0 } else { pid % grid_n };
        let m = if grid_n == 0 { 0 } else { pid / grid_n };
        return (m, n);
    }
    let tiles_per_group = group_m * grid_n;
    let group = pid / tiles_per_group;
    let first_m = group * group_m;
    let remaining = grid_m - first_m;
    let group_rows = if remaining < group_m {
        remaining
    } else {
        group_m
    };
    let idx = pid % tiles_per_group;
    (first_m + idx % group_rows, idx / group_rows)
}

#[test]
fn mirrored_swizzle_matches_tile_geometry_helper() {
    for &(grid_m, grid_n) in &[(1u32, 1u32), (3, 5), (8, 8), (16, 4), (17, 13), (64, 64)] {
        for group_m in [1u32, 2, 8, 16] {
            for pid in 0..grid_m * grid_n {
                assert_eq!(
                    mirrored_kernel_swizzle(pid, grid_m, grid_n, group_m),
                    swizzle_tile(pid, grid_m, grid_n, group_m),
                    "C++ mirror diverges at pid={pid} grid=({grid_m},{grid_n}) group={group_m}"
                );
            }
        }
    }
}

#[test]
fn mirrored_swizzle_is_a_bijection_and_identity_at_group_one() {
    for &(grid_m, grid_n) in &[(8u32, 8u32), (17, 13), (16, 4)] {
        let mut seen = std::collections::HashSet::new();
        for pid in 0..grid_m * grid_n {
            let (m, n) = mirrored_kernel_swizzle(pid, grid_m, grid_n, GROUP_DEFAULT);
            assert!(m < grid_m && n < grid_n, "out of range: {m},{n}");
            assert!(seen.insert((m, n)), "duplicate tile: {m},{n}");
        }
        assert_eq!(seen.len(), (grid_m * grid_n) as usize);

        for pid in 0..grid_m * grid_n {
            assert_eq!(
                mirrored_kernel_swizzle(pid, grid_m, grid_n, GROUP_OFF),
                (pid / grid_n, pid % grid_n),
                "group_m <= 1 must be the identity order"
            );
        }
    }
}

#[test]
fn kernel_source_exposes_swizzle_toggle_and_routes_block_decode_through_it() {
    assert!(
        KERNEL_SOURCE.contains("#ifndef GRIM_SWIZZLE_GROUP_M"),
        "the toggle must be overridable at JIT time"
    );
    assert!(
        KERNEL_SOURCE.contains(&format!("{GROUP_TOGGLE} {GROUP_DEFAULT}")),
        "the shipped default must match tile_picker::SWIZZLE_GROUP_M"
    );
    assert!(
        KERNEL_SOURCE.contains("group_m <= 1"),
        "the identity path must be kept for group_m <= 1"
    );
    assert!(
        KERNEL_SOURCE.contains("grim_swizzle_tile("),
        "the kernels must decode through the swizzle helper"
    );
    // All three native WMMA kernels route their tile decode through the
    // swizzle now; the direct blockIdx mappings must be gone.
    for direct in [
        "const int tile_row = blockIdx.y;",
        "const int tile_col = blockIdx.x;",
        "const int tile_col_base = blockIdx.x * 2;",
        "const int tile_col_base = blockIdx.x * 4 + wave_id * 2;",
    ] {
        assert!(
            !KERNEL_SOURCE.contains(direct),
            "direct block decode still present: {direct}"
        );
    }
}

// ───────────────────────────── GPU portion ─────────────────────────────

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::device::util::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::device::util::require_gpu_device()
}

/// The aggregate JIT source with the swizzle group forced to `group`.
fn aggregate_with_group(group: u32) -> String {
    let src = compute_kernel_source();
    let needle = format!("{GROUP_TOGGLE} {GROUP_DEFAULT}");
    assert_eq!(
        src.matches(&needle).count(),
        1,
        "aggregate must define `{needle}` exactly once"
    );
    src.replacen(&needle, &format!("{GROUP_TOGGLE} {group}"), 1)
}

struct LoadedKernels {
    module: grim_hip_sys::hipModule_t,
    functions: Vec<grim_hip_sys::hipFunction_t>,
}

impl Drop for LoadedKernels {
    fn drop(&mut self) {
        unsafe {
            let _ = grim_hip_sys::hipModuleUnload(self.module);
        }
    }
}

fn load_kernels(dev: &RocmDevice, group: u32, entries: &[&str]) -> Result<LoadedKernels, String> {
    let src = aggregate_with_group(group);
    let (hsaco, _lowered) = dev
        .jit_compile_or_cache(&src, entries[0], None)
        .map_err(|e| format!("hiprtc compile (group={group}): {e}"))?;
    let c_path = CString::new(hsaco.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
    let mut module: grim_hip_sys::hipModule_t = std::ptr::null_mut();
    let status = unsafe { grim_hip_sys::hipModuleLoad(&mut module, c_path.as_ptr()) };
    if status != 0 {
        return Err(format!("hipModuleLoad({}): {status}", hsaco.display()));
    }
    let mut functions = Vec::with_capacity(entries.len());
    for entry in entries {
        let c_name = CString::new(*entry).map_err(|e| e.to_string())?;
        let mut f: grim_hip_sys::hipFunction_t = std::ptr::null_mut();
        let status = unsafe { grim_hip_sys::hipModuleGetFunction(&mut f, module, c_name.as_ptr()) };
        if status != 0 {
            return Err(format!("hipModuleGetFunction({entry}): {status}"));
        }
        functions.push(f);
    }
    Ok(LoadedKernels { module, functions })
}

/// Owned device allocation; freed on drop.
struct DeviceBuf(*mut c_void);

impl DeviceBuf {
    fn alloc(bytes: usize) -> Result<Self, String> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe { grim_hip_sys::hipMalloc(&mut ptr, bytes) };
        if status != 0 {
            return Err(format!("hipMalloc({bytes}): {status}"));
        }
        Ok(Self(ptr))
    }

    fn copy_in(&self, host: &[u8]) -> Result<(), String> {
        let status = unsafe {
            grim_hip_sys::hipMemcpy(
                self.0,
                host.as_ptr() as *const c_void,
                host.len(),
                grim_hip_sys::hipMemcpyKind_hipMemcpyHostToDevice,
            )
        };
        if status != 0 {
            return Err(format!("hipMemcpy H2D ({} bytes): {status}", host.len()));
        }
        Ok(())
    }

    fn zero(&self, bytes: usize) -> Result<(), String> {
        self.copy_in(&vec![0u8; bytes])
    }

    fn download_f16(&self, len: usize) -> Result<Vec<u16>, String> {
        let mut host = vec![0u16; len];
        let status = unsafe {
            grim_hip_sys::hipMemcpy(
                host.as_mut_ptr() as *mut c_void,
                self.0,
                len * 2,
                grim_hip_sys::hipMemcpyKind_hipMemcpyDeviceToHost,
            )
        };
        if status != 0 {
            return Err(format!("hipMemcpy D2H ({len} f16): {status}"));
        }
        Ok(host)
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = grim_hip_sys::hipFree(self.0);
        }
    }
}

fn launch(
    f: grim_hip_sys::hipFunction_t,
    grid: (u32, u32),
    block: u32,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    let status = unsafe {
        grim_hip_sys::hipModuleLaunchKernel(
            f,
            grid.0,
            grid.1,
            1,
            block,
            1,
            1,
            0,
            std::ptr::null_mut(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(format!("hipModuleLaunchKernel: {status}"));
    }
    let status = unsafe { grim_hip_sys::hipDeviceSynchronize() };
    if status != 0 {
        return Err(format!("hipDeviceSynchronize: {status}"));
    }
    Ok(())
}

fn f16_bits(len: usize, phase: f32, scale: f32) -> Vec<u16> {
    (0..len)
        .map(|i| half::f16::from_f32(((i as f32) * phase).sin() * scale).to_bits())
        .collect()
}

fn as_bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

/// One launch of a WMMA kernel; returns C as raw f16 bits.
fn run_case(
    kernels: &LoadedKernels,
    index: usize,
    a_buf: &DeviceBuf,
    b_buf: &DeviceBuf,
    m: usize,
    n: usize,
    k: usize,
    tiles_per_cta: u32,
    threads: u32,
    b_is_col_major: bool,
) -> Result<Vec<u16>, String> {
    let c_buf = DeviceBuf::alloc(m * n * 2)?;
    // Sentinel init: a tile the swizzle fails to visit keeps zeros and cannot
    // masquerade as a match.
    c_buf.zero(m * n * 2)?;

    let mut a_ptr = a_buf.0;
    let mut b_ptr = b_buf.0;
    let mut c_ptr = c_buf.0;
    let mut mm = m as i32;
    let mut nn = n as i32;
    let mut kk = k as i32;
    let mut stride_a = k as i32;
    let mut stride_b = if b_is_col_major { k as i32 } else { n as i32 };
    let mut stride_c = n as i32;
    let mut args: [*mut c_void; 9] = [
        &mut a_ptr as *mut _ as *mut c_void,
        &mut b_ptr as *mut _ as *mut c_void,
        &mut c_ptr as *mut _ as *mut c_void,
        &mut mm as *mut _ as *mut c_void,
        &mut nn as *mut _ as *mut c_void,
        &mut kk as *mut _ as *mut c_void,
        &mut stride_a as *mut _ as *mut c_void,
        &mut stride_b as *mut _ as *mut c_void,
        &mut stride_c as *mut _ as *mut c_void,
    ];
    let grid = (
        (n as u32).div_ceil(16 * tiles_per_cta),
        (m as u32).div_ceil(16),
    );
    launch(kernels.functions[index], grid, threads, &mut args)?;
    c_buf.download_f16(m * n)
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn wmma_gemm_swizzle_is_bitwise_identical() {
    let Some(dev) = gpu_device() else {
        return;
    };
    let _guard = grim_backend_rocm::device::util::gpu_test_lock();

    // Multiples of every tile width, with grid_m = 16 > group_m = 8 so the
    // second group exercises the `first_m` offset.
    let (m, n, k) = (256usize, 128usize, 64usize);
    let a_bits = f16_bits(m * k, 0.013, 0.5);
    let b_bits = f16_bits(n * k, 0.017, 0.5);

    let entries = [
        "grim_wmma_gemm",
        "grim_wmma_gemm_b_transposed",
        "grim_wmma_gemm_b_transposed_rdna4",
    ];
    let off = load_kernels(&dev, GROUP_OFF, &entries).expect("compile identity variant");
    let on = load_kernels(&dev, GROUP_DEFAULT, &entries).expect("compile swizzled variant");

    let a_buf = DeviceBuf::alloc(m * k * 2).expect("alloc A");
    let b_buf = DeviceBuf::alloc(n * k * 2).expect("alloc B");
    a_buf.copy_in(&as_bytes(&a_bits)).expect("upload A");
    b_buf.copy_in(&as_bytes(&b_bits)).expect("upload B");

    // (tiles of 16 along N per CTA, threads per block)
    let shapes = [(1u32, 32u32), (2, 32), (4, 64)];
    for (index, entry) in entries.iter().enumerate() {
        let (tiles_per_cta, threads) = shapes[index];
        let b_is_col_major = index > 0;
        let mut outputs = Vec::new();
        for kernels in [&off, &on] {
            outputs.push(
                run_case(
                    kernels,
                    index,
                    &a_buf,
                    &b_buf,
                    m,
                    n,
                    k,
                    tiles_per_cta,
                    threads,
                    b_is_col_major,
                )
                .unwrap_or_else(|e| panic!("{entry}: {e}")),
            );
        }
        let identity = &outputs[0];
        let swizzled = &outputs[1];
        assert!(
            identity.iter().any(|&b| b != 0),
            "{entry}: identity output is all zeros - the launch did not write C"
        );
        if let Some(pos) = (0..identity.len()).find(|&i| identity[i] != swizzled[i]) {
            panic!(
                "{entry}: swizzle changed a value at C[{},{}] (flat {pos}): off={:#06x} on={:#06x}",
                pos / n,
                pos % n,
                identity[pos],
                swizzled[pos]
            );
        }
        eprintln!(
            "[swizzle-parity] {entry}: {} f16 values bitwise identical",
            identity.len()
        );
    }
}
