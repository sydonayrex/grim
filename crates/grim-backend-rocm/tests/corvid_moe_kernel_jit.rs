//! JIT-compile gate for the corvid MoE kernels (CR lane): the aggregate
//! translation unit must compile with hipRTC for gfx12 with
//! `grim_moe_fused_dispatch_whiteraven` (rocWMMA FP8 WMMA) and
//! `grim_moe_fused_dispatch_forest_raven` (int8 dot4) present.
//!
//! This needs no GPU: hiprtc is a compiler. It is the gate that catches HIP
//! syntax, include-order and register-layout mistakes before any device run.
//! One compile covers both entries - they ride the same TU.

use grim_backend_rocm::device::helpers::jit_compile_hsaco;

#[test]
fn corvid_moe_kernels_compile_for_gfx12() {
    let src = grim_backend_rocm::kernels::source_asm::compute_kernel_source();
    for entry in [
        "grim_moe_fused_dispatch_whiteraven",
        "grim_moe_fused_dispatch_forest_raven",
    ] {
        assert!(
            src.contains(entry),
            "{entry} is not in the aggregate TU - the kernel source was not appended"
        );
    }
    // gfx1200 and gfx1201 share the ISA; compiling for one pins the rocWMMA
    // include order and the guard. (The kernel's own #if covers both.)
    let arch = "gfx1200";
    let (code, log) = jit_compile_hsaco(&src, "grim_moe_fused_dispatch_whiteraven", arch)
        .unwrap_or_else(|e| panic!("hiprtc failed for {arch}: {e}"));
    assert!(
        !code.is_empty(),
        "hiprtc returned an empty code object for {arch}"
    );
    eprintln!("[corvid-jit] {arch}: {} bytes ({log})", code.len());
}
