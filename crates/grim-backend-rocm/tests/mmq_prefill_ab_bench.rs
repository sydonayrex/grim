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
//!
//! T4 adds the Q2_K sweep. `bench_q2k_mmq_vs_default` interleaves the MMQ
//! route and the default Q2_K GEMM in one process (the `GRIM_IQ_MMQ_PREFILL`
//! gate is read per call, not latched), min-of-medians per arm. The M=1
//! column-tile A/B (`bench_q2k_col8`) cannot share a process - the tile flag
//! is OnceLock-latched - so the test re-executes itself once per arm:
//!
//! ```text
//! GRIM_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test mmq_prefill_ab_bench bench_q2k_mmq -- --nocapture
//! GRIM_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test mmq_prefill_ab_bench bench_q2k_col8 -- --nocapture
//! ```

use grim_backend_rocm::RocmDevice;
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
            let (t, r) = time_matmul(&dev, KQuantScheme::IQ4NL, 32, 18, 4096, 4096, m, REPS)
                .expect("time_matmul");
            if t < best {
                best = t;
            }
            route = r;
        }
        println!(
            "[mmq-ab] cut={cut} m={m} reps={REPS} rounds={ROUNDS} min_median_us={best:.1} route={route}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

const Q2K_N: usize = 4096;
const Q2K_K: usize = 4096;

/// Point HOME at a temp m_cut table that keeps the Q2_K MMQ arm reachable at
/// every M in the sweep (cut 4: MMQ above m=4), so a persisted table on the
/// machine cannot silently veto it and turn the A/B into MMQ-vs-MMQ.
fn q2k_bench_home() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("grim-q2k-ab-{}", std::process::id()));
    std::fs::create_dir_all(dir.join(".cache/grim")).unwrap();
    std::fs::write(
        dir.join(".cache/grim/rocm_mcut_table.json"),
        r#"{"gfx1200|q2k|4096|4096": 4, "gfx1201|q2k|4096|4096": 4}"#,
    )
    .unwrap();
    // HOME below is only for the m_cut table: keep the JIT cache where it was.
    if let Ok(home) = std::env::var("HOME") {
        if std::env::var_os("GRIM_JIT_CACHE_DIR").is_none() {
            unsafe {
                std::env::set_var(
                    "GRIM_JIT_CACHE_DIR",
                    format!("{home}/.cache/grim/rocm_code_objects"),
                );
            }
        }
    }
    dir
}

/// T4: Q2_K MMQ prefill vs the default Q2_K GEMM, interleaved in one process
/// (the GRIM_IQ_MMQ_PREFILL gate is read per call). Min of medians per arm.
#[test]
fn bench_q2k_mmq_vs_default() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU bench"
    );
    let dir = q2k_bench_home();
    // HOME must precede the m_cut table's first (OnceLock-latched) access.
    unsafe { std::env::set_var("HOME", &dir) };
    let dev = RocmDevice::shared(0);
    const REPS: usize = 7;
    const ROUNDS: usize = 5;
    for m in [64usize, 128, 256, 512] {
        // Warm both arms: the first launch per engine entry pays kernel JIT.
        for gate in ["0", "1"] {
            unsafe { std::env::set_var("GRIM_IQ_MMQ_PREFILL", gate) };
            let _ =
                time_matmul(&dev, KQuantScheme::Q2K, 256, 84, Q2K_N, Q2K_K, m, 1).expect("warmup");
        }
        let mut best_default = f64::INFINITY;
        let mut best_mmq = f64::INFINITY;
        let (mut route_default, mut route_mmq) = (String::new(), String::new());
        for _ in 0..ROUNDS {
            // Interleaved so both arms see the same clock state.
            unsafe { std::env::set_var("GRIM_IQ_MMQ_PREFILL", "0") };
            let (t, r) = time_matmul(&dev, KQuantScheme::Q2K, 256, 84, Q2K_N, Q2K_K, m, REPS)
                .expect("time_matmul default");
            best_default = best_default.min(t);
            route_default = r;
            unsafe { std::env::set_var("GRIM_IQ_MMQ_PREFILL", "1") };
            let (t, r) = time_matmul(&dev, KQuantScheme::Q2K, 256, 84, Q2K_N, Q2K_K, m, REPS)
                .expect("time_matmul mmq");
            best_mmq = best_mmq.min(t);
            route_mmq = r;
        }
        println!(
            "[q2k-ab] m={m} n={Q2K_N} k={Q2K_K} reps={REPS} rounds={ROUNDS} \
             default_min_median_us={best_default:.1} mmq_min_median_us={best_mmq:.1} \
             speedup={:.3} default_route={route_default} mmq_route={route_mmq}",
            best_default / best_mmq
        );
        assert!(
            route_default.contains("grim_wmma_fused_dequant_q2k"),
            "m={m}: default arm did not run the Q2_K WMMA GEMM: {route_default}"
        );
        assert!(
            route_mmq.contains("grim_mmq_q2k_wmma_"),
            "m={m}: MMQ arm did not run the MMQ Q2_K engine (run this test alone): {route_mmq}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// T4: M=1 column-tile A/B (`GRIM_Q2K_SUB_V6_COL8=0` vs default). The tile
/// flag is OnceLock-latched, so the parent re-executes this test binary once
/// per arm and takes the min of the children's min-of-medians.
#[test]
fn bench_q2k_col8() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU bench"
    );
    if let Ok(arm) = std::env::var("Q2K_COL8_ARM") {
        // Child: one arm, one process.
        let dev = RocmDevice::shared(0);
        const REPS: usize = 7;
        const ROUNDS: usize = 5;
        let _ = time_matmul(&dev, KQuantScheme::Q2K, 256, 84, Q2K_N, Q2K_K, 1, 1).expect("warmup");
        let mut best = f64::INFINITY;
        let mut route = String::new();
        for _ in 0..ROUNDS {
            let (t, r) = time_matmul(&dev, KQuantScheme::Q2K, 256, 84, Q2K_N, Q2K_K, 1, REPS)
                .expect("time_matmul");
            best = best.min(t);
            route = r;
        }
        println!(
            "[q2k-col8] arm={arm} m=1 n={Q2K_N} k={Q2K_K} min_median_us={best:.1} route={route}"
        );
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let (mut best_default, mut best_off) = (f64::INFINITY, f64::INFINITY);
    // Alternate the arms so both see the same clock conditions, and repeat the
    // pair so one noisy process cannot decide the A/B.
    for _ in 0..3 {
        for (arm, col8) in [("default", None), ("col8_off", Some("0"))] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args([
                "--exact",
                "bench_q2k_col8",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("Q2K_COL8_ARM", arm)
            .env("GRIM_GPU_TEST", "1");
            match col8 {
                Some(v) => cmd.env("GRIM_Q2K_SUB_V6_COL8", v),
                None => cmd.env_remove("GRIM_Q2K_SUB_V6_COL8"),
            };
            let out = cmd.output().expect("spawn column-tile arm");
            assert!(
                out.status.success(),
                "column-tile arm {arm} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                // --nocapture puts the print on the same line as libtest's
                // "test bench_q2k_col8 ..." prefix, so search, not strip.
                let Some(pos) = line.find(&format!("[q2k-col8] arm={arm} ")) else {
                    continue;
                };
                let line = &line[pos..];
                let rest = &line[format!("[q2k-col8] arm={arm} ").len()..];
                println!("{line}");
                let us = rest
                    .split("min_median_us=")
                    .nth(1)
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<f64>().ok())
                    .expect("child printed a min_median_us");
                if arm == "default" {
                    best_default = best_default.min(us);
                } else {
                    best_off = best_off.min(us);
                }
            }
        }
    }
    println!(
        "[q2k-col8] SUMMARY m=1 n={Q2K_N} k={Q2K_K} default_min_median_us={best_default:.1} \
         col8_off_min_median_us={best_off:.1} off_over_default={:.3}",
        best_off / best_default
    );
}
