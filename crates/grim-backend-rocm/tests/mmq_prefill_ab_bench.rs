//! T1.0: MMQ WMMA engine vs the legacy prefill arm at m=64/128.
//!
//! Reuses the production entry (`dev.quantized_matmul` via `time_matmul`) and
//! the persisted m_cut table, exactly like `mcut_prefill_route.rs`. The table
//! is OnceLock-latched on first access, so one process measures one cut:
//!
//! ```text
//! MCUT_TEST_CUT=4       GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_prefill_ab_bench -- --nocapture
//! MCUT_TEST_CUT=1000000 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mmq_prefill_ab_bench -- --nocapture
//! ```
//!
//! The printed route strings prove which arm actually ran; compare the times.

use grim_backend_rocm::device::compute::mcut_sweep::time_matmul;
use grim_tensor::dtype::KQuantScheme;

#[test]
fn bench_mmq_prefill_ab() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU bench"
    );
    let dir = std::env::temp_dir().join(format!("grim-mmq-ab-{}", std::process::id()));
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
    // time_matmul returns the median of `reps`; the card has a bimodal clock
    // state, so take the MINIMUM over several such medians (the protocol in
    // docs/benchmarks.md). The first launch per process pays kernel JIT, so
    // warm up once before recording.
    const REPS: usize = 7;
    const ROUNDS: usize = 5;
    for m in [64, 128] {
        let _ = time_matmul(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, m, 1).expect("warmup");
        let mut best = f64::INFINITY;
        let mut route = String::new();
        for _ in 0..ROUNDS {
            let (t, r) =
                time_matmul(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, m, REPS).expect("time_matmul");
            if t < best {
                best = t;
            }
            route = r;
        }
        println!("[mmq-ab] cut={cut} m={m} reps={REPS} rounds={ROUNDS} min_median_us={best:.1} route={route}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
