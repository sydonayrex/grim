//! Controlled VGPR sweep: one kernel shape, forced live-register counts.
//!
//! The MMQ calibration found that HIP's wave limit is not a function of the
//! register counts it exposes (a 84-VGPR kernel gets 14 waves, a 91-VGPR one
//! 16). This test removes the format-specific confound: the SAME kernel body
//! is compiled with N values forced into VGPRs by inline asm, so the only
//! difference between runs is register pressure. For each step it records the
//! code-object VGPR count, HIP's `NUM_REGS` attribute, and HIP's occupancy.
//!
//! Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::device::handles::{
    hipFuncGetAttribute, hipModuleOccupancyMaxActiveBlocksPerMultiprocessor,
    HIP_FUNC_ATTRIBUTE_NUM_REGS,
};
use grim_backend_rocm::device::helpers::jit_compile_hsaco;
use grim_backend_rocm::{
    RocmDevice, as_rocm, hipModuleGetFunction, hipModuleLaunchKernel, hipModuleLoad,
    hipModuleUnload, hipSuccess,
};
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// A trivial kernel that keeps `n` floats live at once.
///
/// Each value is forced into a VGPR by an empty inline asm with a read-write
/// vector constraint (chunks of 32 to stay well inside operand limits), then
/// all values are consumed by the final sum. The peak pressure is `n` plus
/// the compiler's own bookkeeping - which the measured `NUM_REGS` reports, so
/// the sweep never guesses the actual count.
fn burn_source(n: usize) -> String {
    let mut decl = String::new();
    for i in 0..n {
        decl.push_str(&format!("    float v{i} = (float)(n + {i});\n"));
    }
    // ONE asm with every operand: an instruction's operands cannot live in
    // scratch, so all n values must occupy distinct VGPRs simultaneously.
    // Chunking the asm would let the allocator spill between chunks.
    let ops: Vec<String> = (0..n).map(|i| format!("\"+v\"(v{i})")).collect();
    let holds = format!("    asm volatile(\"\" : {} : : \"memory\");\n", ops.join(", "));
    let mut consume = String::new();
    for i in 0..n {
        consume.push_str(&format!("    acc += v{i} * (float)({i} + 1);\n"));
    }
    format!(
        r#"
extern "C" __global__ void __launch_bounds__(128, 1) burn(int n, float* out) {{
{decl}    float acc = 0.0f;
{holds}{consume}    out[threadIdx.x] = acc;
}}
"#
    )
}

/// One sweep point.
struct Point {
    requested: usize,
    metadata_vgpr: u32,
    hip_num_regs: u32,
    sgpr: u32,
    lds: u32,
    /// HIP max active workgroups at 128 threads (4 waves).
    blocks_128: i32,
}

fn measure_one(dev: &RocmDevice, requested: usize) -> Result<Point, String> {
    let src = burn_source(requested);
    let (code, _lowered) = jit_compile_hsaco(&src, "burn", dev.gpu_target_str())
        .map_err(|e| format!("n={requested}: hipRTC failed: {e}"))?;
    let res = grim_backend_rocm::kernels::code_object::entry_resources(&code, "burn")
        .ok_or_else(|| format!("n={requested}: no metadata for burn"))?;
    let metadata_vgpr = res.vgprs.unwrap_or(0);

    let path = std::env::temp_dir().join(format!(
        "grim_vgpr_sweep_{}_{}.hsaco",
        std::process::id(),
        requested
    ));
    std::fs::write(&path, &code).map_err(|e| format!("write hsaco: {e}"))?;
    let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let centry = std::ffi::CString::new("burn").unwrap();

    let out_st = MemoryOps::from_cpu_bytes(
        dev,
        &vec![0u8; 128 * 4],
        &Shape::new(vec![128]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("out: {e}"))?;
    let mut optr = as_rocm(out_st.as_ref()).unwrap().device_ptr().unwrap();
    let mut nn = 1i32;
    let mut args: [*mut std::ffi::c_void; 2] = [
        &mut nn as *mut _ as *mut std::ffi::c_void,
        &mut optr as *mut _ as *mut std::ffi::c_void,
    ];

    let mut module: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut func: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut regs: i32 = 0;
    let mut blocks: i32 = 0;
    unsafe {
        if hipModuleLoad(&mut module, cpath.as_ptr()) != hipSuccess {
            return Err(format!("n={requested}: hipModuleLoad"));
        }
        if hipModuleGetFunction(&mut func, module, centry.as_ptr()) != hipSuccess {
            let _ = hipModuleUnload(module);
            return Err(format!("n={requested}: hipModuleGetFunction"));
        }
        // Launch once so the function is real, then query.
        let launch = hipModuleLaunchKernel(
            func,
            4,
            1,
            1,
            128,
            1,
            1,
            0,
            std::ptr::null_mut(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        let reg_status = hipFuncGetAttribute(&mut regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, func);
        let occ_status =
            hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&mut blocks, func, 128, 0);
        let _ = hipModuleUnload(module);
        if launch != hipSuccess {
            return Err(format!("n={requested}: launch failed ({launch})"));
        }
        if reg_status != hipSuccess || occ_status != hipSuccess {
            return Err(format!(
                "n={requested}: attribute/occupancy query failed ({reg_status}/{occ_status})"
            ));
        }
    }
    dev.synchronize();
    let _ = std::fs::remove_file(&path);
    Ok(Point {
        requested,
        metadata_vgpr,
        hip_num_regs: regs as u32,
        sgpr: res.sgprs.unwrap_or(0),
        lds: res.lds_bytes.unwrap_or(0),
        blocks_128: blocks,
    })
}

#[test]
fn vgpr_sweep_maps_hip_wave_limit() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    // Dense around the 96-register occupancy threshold, sparse beyond it.
    let requested: Vec<usize> = (16..=144).step_by(4).collect();
    let mut points = Vec::new();
    for n in requested {
        points.push(measure_one(&dev, n)?);
    }
    println!("[sweep] requested | VGPR | SGPR | LDS | blocks@128thr");
    for p in &points {
        println!(
            "[sweep] {:>9} | {:>4} | {:>4} | {:>3} | {}",
            p.requested, p.hip_num_regs, p.sgpr, p.lds, p.blocks_128
        );
        assert_eq!(
            p.metadata_vgpr, p.hip_num_regs,
            "n={}: code-object VGPR count disagrees with HIP NUM_REGS",
            p.requested
        );
    }
    // Monotone in the ACTUAL register count (not the requested one).
    let mut report = Vec::new();
    for pair in points.windows(2) {
        if pair[0].hip_num_regs < pair[1].hip_num_regs && pair[0].blocks_128 < pair[1].blocks_128 {
            report.push(format!(
                "NON-MONOTONE: {} VGPR -> {} blocks, but {} VGPR -> {} blocks",
                pair[0].hip_num_regs,
                pair[0].blocks_128,
                pair[1].hip_num_regs,
                pair[1].blocks_128
            ));
        }
    }
    if report.is_empty() {
        println!("[sweep] monotone non-increasing in VGPR count");
    } else {
        for line in report {
            println!("[sweep] {line}");
        }
    }
    Ok(())
}
