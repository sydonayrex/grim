//! B3: the persisted m_cut table is consumed by the PRODUCTION prefill entry.
//!
//! `time_matmul` drives `dev.quantized_matmul` (the same entry the model uses)
//! and returns the route the launch actually took. With a seeded table and
//! `GRIM_IQ_MMQ_PREFILL=1`, the route at m=64 (cut 64) must stay on the GEMV
//! arm and m=128 must take the MMQ engine arm - the table, not the static
//! window (Q4K: m >= 64) or the default cut (RDNA4: 4), decided that.
//!
//! Gated: GRIM_GPU_TEST=1 (asserts, never silently skips).

use grim_backend_rocm::device::compute::mcut_sweep::time_matmul;
use grim_tensor::dtype::KQuantScheme;

#[test]
fn persisted_mcut_drives_the_production_prefill_route() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU gate"
    );
    let dir = std::env::temp_dir().join(format!("grim-mcut-route-{}", std::process::id()));
    std::fs::create_dir_all(dir.join(".cache/grim")).unwrap();
    // Env-overridable so a mutation run can prove the route tracks the TABLE:
    // MCUT_TEST_CUT=4 (the RDNA4 default) must flip m=64 to the engine arm.
    let cut: usize = std::env::var("MCUT_TEST_CUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    std::fs::write(
        dir.join(".cache/grim/rocm_mcut_table.json"),
        format!(r#"{{"gfx1201|iq4nl|4096|4096": {cut}}}"#),
    )
    .unwrap();
    // HOME must precede the table's first (OnceLock-latched) access.
    unsafe {
        std::env::set_var("HOME", &dir);
        std::env::set_var("GRIM_IQ_MMQ_PREFILL", "1");
    }
    let dev = grim_backend_rocm::RocmDevice::shared(0);
    let (_t1, route_m1) =
        time_matmul(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, 1, 2).expect("m=1");
    let (_t64, route_m64) =
        time_matmul(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, 64, 2).expect("m=64");
    let (_t128, route_m128) =
        time_matmul(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, 128, 2).expect("m=128");
    eprintln!("[mcut-route] cut={cut} m1={route_m1} m64={route_m64} m128={route_m128}");
    // Read-back of the measured arm at the production entry with the seeded
    // cut: m=64 (== cut) is not engine-preferred and takes the WMMA-big arm,
    // m=128 is and takes the tn engine arm. Pinned strings are the point of a
    // read-back gate: they record which arm actually ran.
    // IQ4_NL is served by the MMQ engine at every m statically, so the table
    // is the only thing that can pull m=64 off it.
    assert_eq!(
        route_m64, "grim_cvt_f32_f16+grim_dequant_iq4nl_f16+grim_wmma_f16_tn_128x128x32",
        "seeded cut {cut} (>= 64) must keep m=64 off the MMQ engine arm"
    );
    assert!(
        route_m128.contains("grim_mmq_iq4nl_wmma_64x128"),
        "m=128 above the cut must take the MMQ engine arm, got {route_m128}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
