//! B2: read-back of the persisted m_cut table in a FRESH process.
//!
//! The table is `OnceLock`-latched, so this file holds exactly ONE test: it
//! seeds a temp `HOME` with a table and asserts the routes follow the seeded
//! values, overriding the static format window. Mutation: change a seeded cut
//! and the corresponding assertion flips.
//!
//! Not GPU-gated: the table lookup is pure host logic.

use grim_backend_rocm::kernels::mmq_rdna::{MmqFormat, mmq_auto_preferred_for_shape};

#[test]
fn persisted_mcut_table_is_read_in_a_fresh_process() {
    let dir = std::env::temp_dir().join(format!("grim-mcut-readback-{}", std::process::id()));
    std::fs::create_dir_all(dir.join(".cache/grim")).unwrap();
    // GEMV wins at m <= cut. Q4K static window: m >= 64 (MMQ), so a seeded
    // cut 64 forces GEMV at m=64. Q6K static window: m >= 32 (MMQ), so a
    // seeded cut 32 forces GEMV at m=32.
    // Env-overridable so a mutation run can prove the assertions track the
    // TABLE: MCUT_TEST_Q4K=32 must make the m=64 assertion fail.
    let q4k_cut: usize = std::env::var("MCUT_TEST_Q4K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let q6k_cut: usize = std::env::var("MCUT_TEST_Q6K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    std::fs::write(
        dir.join(".cache/grim/rocm_mcut_table.json"),
        format!(r#"{{"gfx1201|q4k|4096|4096": {q4k_cut}, "gfx1201|q6k|2048|2048": {q6k_cut}}}"#),
    )
    .unwrap();
    unsafe { std::env::set_var("HOME", &dir) };

    // The table wins over the static window in both directions.
    assert!(
        !mmq_auto_preferred_for_shape("gfx1201", MmqFormat::Q4K, 64, 4096, 4096),
        "seeded cut 64 must force GEMV at m=64 (static window says MMQ)"
    );
    assert!(
        !mmq_auto_preferred_for_shape("gfx1201", MmqFormat::Q6K, 32, 2048, 2048),
        "seeded cut 32 must force GEMV at m=32 (static window says MMQ)"
    );
    // And the cut is still a crossover: above it the engine wins.
    assert!(mmq_auto_preferred_for_shape(
        "gfx1201",
        MmqFormat::Q4K,
        128,
        4096,
        4096
    ));
    assert!(mmq_auto_preferred_for_shape(
        "gfx1201",
        MmqFormat::Q6K,
        256,
        2048,
        2048
    ));
    // An unseeded shape keeps the static window.
    assert!(
        mmq_auto_preferred_for_shape("gfx1201", MmqFormat::Q4K, 64, 1024, 1024),
        "unseeded shape must keep the static window"
    );
    // IQ4_NL static auto-rejection (2026-12-23): two of three measurements
    // (2026-12-17 production entry m=64 2.2x loss; 2026-12-19 bw-compute
    // Table 4 M=512 13.59 vs 23.97 TF/s) keep the default fused-dequant route.
    // The static table must reject the engine at EVERY m so a default AUTO
    // prefill never lands on it; only a seeded mcut crossover may pull it off
    // the default (see mcut_prefill_route.rs). Mutation: flipping the IQ4NL
    // arm in mmq_auto_preferred back to `true` must fail this assert.
    for m in [8usize, 16, 32, 64, 128, 512, 1024] {
        assert!(
            !grim_backend_rocm::kernels::mmq_rdna::mmq_auto_preferred(MmqFormat::IQ4NL, m),
            "IQ4_NL static auto table must reject the engine at m={m} (default route wins)"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
