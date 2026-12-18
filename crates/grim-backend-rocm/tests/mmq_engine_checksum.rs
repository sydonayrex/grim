//! T1.1 numeric gate: a bitwise checksum of the MMQ engine's output.
//!
//! The existing MMQ numeric tests (IQ4XS/IQ3XXS vs production) are blocked by
//! a pre-existing source-generation defect (the generated TU references
//! `grim_mmq_<fmt>_wmma_64x128` without emitting it), so this gate pins the
//! engine's output directly: run it with the engine arm and with the legacy
//! arm, and the printed FNV-1a hashes must be identical before and after a
//! kernel change.
//!
//! ```text
//! MCUT_TEST_CUT=4       GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_engine_checksum -- --nocapture
//! MCUT_TEST_CUT=1000000 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_engine_checksum -- --nocapture
//! ```
//!
//! The m_cut table is OnceLock-latched, so one process measures one arm.

use grim_backend_rocm::device::compute::mcut_sweep::matmul_output;
use grim_tensor::dtype::KQuantScheme;

#[test]
fn mmq_engine_output_checksum() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU gate"
    );
    let dir = std::env::temp_dir().join(format!("grim-mmq-sum-{}", std::process::id()));
    std::fs::create_dir_all(dir.join(".cache/grim")).unwrap();
    let cut: usize = std::env::var("MCUT_TEST_CUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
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
    for m in [64, 128] {
        let out =
            matmul_output(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, m).expect("matmul_output");
        // FNV-1a over the output bit patterns: order-sensitive and exact.
        let mut h: u64 = 0xcbf29ce484222325;
        for v in &out {
            h ^= v.to_bits() as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let sum: f64 = out.iter().map(|v| *v as f64).sum();
        println!(
            "[mmq-sum] cut={cut} m={m} len={} sum={sum:.6e} fnv={h:016x}",
            out.len()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
