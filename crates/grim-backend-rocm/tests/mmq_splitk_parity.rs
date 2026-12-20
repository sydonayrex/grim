//! Gate and paired A/B for split-K in the MMQ WMMA engine.
//!
//! Split-K partitions the K range of `grim_mmq_<tag>_wmma_<tm>x<tn>` across
//! `grid.z` (32-element Q8_1 block units) and reduces the per-split planes with
//! `grim_split_k_reduction_f32` (ascending, no atomics). `GRIM_MMQ_SPLITK=0|<n>`
//! pins the factor per launch, so every arm runs in ONE process:
//!
//! - route proof: a split arm shows both the MMQ entry and the reduction;
//! - exact arithmetic: d=1, dmin=0, scales=1 and integer activations with
//!   amax=127 make every sum an exact integer, so the split output must be
//!   bitwise equal to the unsplit one;
//! - determinism: the split arm twice, bitwise;
//! - tolerance: order-sensitive fixtures, rel-L2 across splits;
//! - heuristic: host-only properties of `mmq_split_k_for`;
//! - the paired, interleaved, min-of-medians A/B that decides whether the
//!   automatic route stays enabled.
//!
//! ```text
//! GRIM_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test mmq_splitk_parity -- --nocapture --test-threads=1
//! ```

use grim_backend_rocm::kernels::mmq_rdna::{mmq_split_k_for, mmq_split_k_vram_clamp};
use grim_backend_rocm::{
    RocmDevice, RocmStorage, as_rocm, kernel_route_snapshot, reset_kernel_route_counters,
};
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{QuantOps, Shape};

const Q2K_BLOCK_ELEMS: usize = 256;
const Q2K_BLOCK_BYTES: usize = 84;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Q2_K blocks whose arithmetic is exact by construction: `d = 1.0`
/// (f16 0x3C00), `dmin = 0`, every scales byte 0x11 (scale nibble 1, min
/// nibble 0 -> `sc = 1`, `mn = -0.0`) and 2-bit codes. The unpacker's codes are
/// `(qs >> sh) & 3`, so any payload is a small integer code.
fn exact_q2k_weight_bytes(n: usize, k: usize) -> Vec<u8> {
    let nb = k / Q2K_BLOCK_ELEMS;
    let mut buf = vec![0u8; n * nb * Q2K_BLOCK_BYTES];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * Q2K_BLOCK_BYTES;
            for i in 0..16 {
                buf[off + i] = 0x11;
            }
            for i in 0..64 {
                buf[off + 16 + i] = ((row * 3 + b * 5 + i * 7) & 0xFF) as u8;
            }
            buf[off + 80..off + 82].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
            buf[off + 82..off + 84].copy_from_slice(&0u16.to_le_bytes()); // dmin = 0
        }
    }
    buf
}

/// Structurally valid Q2_K blocks that differ per row, per super-block and per
/// byte (same generator as `q2k_mmq_parity.rs`, so a kernel reading the wrong
/// row or block cannot match by symmetry).
fn random_q2k_weight_bytes(n: usize, k: usize) -> Vec<u8> {
    let nb = k / Q2K_BLOCK_ELEMS;
    let mut buf = vec![0u8; n * nb * Q2K_BLOCK_BYTES];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * Q2K_BLOCK_BYTES;
            for i in 0..80 {
                buf[off + i] = ((row * 29 + b * 11 + i * 3) & 0xFF) as u8;
            }
            let d: u16 = 0x1000 + ((row * 37 + b * 3) % 0x1000) as u16;
            let dmin: u16 = 0x1000 + ((row * 13 + b * 41) % 0x0C00) as u16;
            buf[off + 80..off + 82].copy_from_slice(&d.to_le_bytes());
            buf[off + 82..off + 84].copy_from_slice(&dmin.to_le_bytes());
        }
    }
    buf
}

/// Integer activations in [-127, 127] with amax exactly 127 in every 32-block,
/// so `grim_quantize_q8_1` computes `d = 127/127 = 1.0` and `q = round(x)` is
/// exactly the integer input.
fn exact_activation(m: usize, k: usize) -> Vec<f32> {
    let mut v = vec![0f32; m * k];
    for row in 0..m {
        for blk in 0..k / 32 {
            for i in 0..32 {
                let x = ((i * 37 + row * 11 + blk * 13) % 255) as i32 - 127;
                v[row * k + blk * 32 + i] = x as f32;
            }
            v[row * k + blk * 32] = 127.0;
        }
    }
    v
}

/// Activation rows differ from each other in scale as well as phase, so a
/// kernel that reads the wrong row is caught (a pure phase shift would make
/// rows permutations of one multiset and hide a row swap).
fn random_activation(m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| {
            let row = i / k;
            let col = i % k;
            (((col * 7 + row * 13) % 19) as f32 - 9.0) * (0.005 + 0.002 * (row % 5) as f32)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// GPU harness
// ---------------------------------------------------------------------------

/// All GPU work in this binary is serialized: `GRIM_MMQ_SPLITK` and the route
/// counters are process-global.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// One HOME for every test in this binary, seeded with every m_cut key used
/// here: the table is OnceLock-latched on first access, so a per-test HOME
/// would race. The real JIT cache is kept via `GRIM_JIT_CACHE_DIR`.
fn test_home() -> &'static std::path::PathBuf {
    static HOME: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    HOME.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("grim-mmq-splitk-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(".cache/grim")).unwrap();
        let mut table = serde_json::Map::new();
        for gpu in ["gfx1200", "gfx1201"] {
            for (tag, n, k) in [
                ("q2k", 128usize, 256usize),
                ("q2k", 256, 1024),
                ("q2k", 4096, 4096),
                ("q2k", 512, 8192),
                ("q2k", 8192, 32768),
                ("iq4nl", 4096, 4096),
                ("iq4nl", 512, 8192),
                ("iq4nl", 8192, 32768),
            ] {
                table.insert(
                    format!("{gpu}|{tag}|{n}|{k}"),
                    serde_json::Value::from(4usize),
                );
            }
        }
        std::fs::write(
            dir.join(".cache/grim/rocm_mcut_table.json"),
            serde_json::to_string(&serde_json::Value::Object(table)).unwrap(),
        )
        .unwrap();
        if let Ok(real_home) = std::env::var("HOME") {
            if std::env::var_os("GRIM_JIT_CACHE_DIR").is_none() {
                unsafe {
                    std::env::set_var(
                        "GRIM_JIT_CACHE_DIR",
                        format!("{real_home}/.cache/grim/rocm_code_objects"),
                    );
                }
            }
        }
        dir
    })
}

fn init_gpu_env() {
    unsafe {
        std::env::set_var("HOME", test_home());
        std::env::set_var("GRIM_IQ_MMQ_PREFILL", "1");
    }
}

fn set_splits(splits: Option<usize>) {
    unsafe {
        match splits {
            Some(s) => std::env::set_var("GRIM_MMQ_SPLITK", s.to_string()),
            None => std::env::remove_var("GRIM_MMQ_SPLITK"),
        }
    }
}

fn upload_weights(dev: &RocmDevice, bytes: &[u8], n: usize, k: usize) -> RocmStorage {
    RocmStorage::copy_from_host_raw_bytes(
        bytes,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q2K),
        },
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("Q2_K weight upload")
}

fn upload_activations(dev: &RocmDevice, host: &[f32], m: usize, k: usize) -> RocmStorage {
    RocmStorage::copy_from_host(
        host,
        &Shape::new(vec![m, k]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("activation upload")
}

/// Run the production entry once with `splits` pinned and return
/// `(output, route names with count > 0)`.
fn run_mmq(
    dev: &RocmDevice,
    a: &RocmStorage,
    w: &RocmStorage,
    m: usize,
    n: usize,
    splits: Option<usize>,
) -> (Vec<f32>, Vec<String>) {
    set_splits(splits);
    reset_kernel_route_counters();
    let out_shape = Shape::new(vec![m, n]);
    let (out, _handle) = dev
        .quantized_matmul(a, w, &[], grim_tensor::QuantFormat::Q8_0, &out_shape)
        .expect("Q2_K quantized_matmul");
    dev.synchronize();
    let mut route: Vec<String> = kernel_route_snapshot()
        .into_iter()
        .filter(|(_, c)| *c > 0)
        .map(|(name, _)| name)
        .collect();
    route.sort();
    let bytes = as_rocm(&*out)
        .expect("rocm output")
        .copy_to_host()
        .expect("D2H");
    let values = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (values, route)
}

fn route_has(route: &[String], name: &str) -> bool {
    route.iter().any(|r| r.contains(name))
}

fn rel_l2_and_max_abs(reference: &[f32], other: &[f32]) -> (f64, f32) {
    assert_eq!(reference.len(), other.len());
    let mut max_abs = 0.0f32;
    let mut sum_d2 = 0.0f64;
    let mut sum_r2 = 0.0f64;
    for (r, e) in reference.iter().zip(other) {
        let diff = (r - e).abs();
        max_abs = max_abs.max(diff);
        sum_d2 += (*r as f64 - *e as f64).powi(2);
        sum_r2 += (*r as f64).powi(2);
    }
    ((sum_d2 / sum_r2).sqrt(), max_abs)
}

fn assert_bitwise_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: element {i} differs ({x} vs {y})"
        );
    }
}

// ---------------------------------------------------------------------------
// Heuristic (host-only)
// ---------------------------------------------------------------------------

#[test]
fn split_k_heuristic_properties() {
    // The grid already fills the device: no split.
    assert_eq!(mmq_split_k_for(64, 128, 64, 1), 1);
    assert_eq!(mmq_split_k_for(128, 128, 64, 1), 1);
    // 64x128 tile at m=64,n=4096 is 32 CTAs on 64 CUs: it must split.
    assert!(mmq_split_k_for(32, 128, 64, 1) >= 2);
    // K too short for a second 512-element split.
    assert_eq!(mmq_split_k_for(1, 8, 64, 1), 1);
    assert_eq!(mmq_split_k_for(0, 128, 64, 1), 1);
    assert_eq!(mmq_split_k_for(32, 0, 64, 1), 1);

    for grid in [1usize, 2, 3, 7, 32, 100] {
        for kb in [8usize, 16, 24, 32, 40, 64, 128, 136, 256, 544] {
            for cu in [0usize, 16, 64, 96] {
                for bpc in [1usize, 2, 4] {
                    let s = mmq_split_k_for(grid, kb, cu, bpc);
                    assert!(s <= 8, "grid={grid} kb={kb} cu={cu} bpc={bpc}: {s} > 8");
                    if s > 1 {
                        assert_eq!(kb % s, 0, "grid={grid} kb={kb} cu={cu} bpc={bpc}: {s}");
                        assert!(kb / s >= 16, "grid={grid} kb={kb} cu={cu} bpc={bpc}: {s}");
                        if kb % 8 == 0 {
                            assert_eq!(
                                (kb / s) % 8,
                                0,
                                "grid={grid} kb={kb} cu={cu} bpc={bpc}: {s} cuts a superblock"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn split_k_vram_clamp_properties() {
    // bytes(split) = splits * 4096 * 14336 * 4 ~= splits * 0.235 GB.
    // 16 GB free, budget 4 GB: 8 splits (1.88 GB) fit.
    assert_eq!(mmq_split_k_vram_clamp(8, 4096, 14336, 16 << 30), (8, false));
    // 4 GB free, budget 1 GB: 8 (1.88 GB) halve to 4 (0.94 GB).
    assert_eq!(mmq_split_k_vram_clamp(8, 4096, 14336, 4 << 30), (4, true));
    // 2 GB free, budget 0.5 GB: 4 (0.94 GB) halves to 2 (0.47 GB).
    assert_eq!(mmq_split_k_vram_clamp(8, 4096, 14336, 2 << 30), (2, true));
    // Never below one split, even with no free VRAM.
    assert_eq!(mmq_split_k_vram_clamp(8, 4096, 14336, 1), (1, true));
    assert_eq!(mmq_split_k_vram_clamp(1, 4096, 14336, 1), (1, false));
}

// ---------------------------------------------------------------------------
// GPU gate
// ---------------------------------------------------------------------------

#[test]
fn mmq_splitk_parity() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU gate"
    );
    let _guard = gpu_lock();
    init_gpu_env();
    let dev = RocmDevice::shared(0);
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!(
            "[mmq-splitk] skipped: {} is not gfx12",
            dev.gpu_target_str()
        );
        return;
    }

    // ---- 1. route proof ---------------------------------------------------
    {
        let (m, n, k) = (64usize, 256usize, 1024usize);
        let w = upload_weights(&dev, &exact_q2k_weight_bytes(n, k), n, k);
        let a = upload_activations(&dev, &exact_activation(m, k), m, k);
        let (_, unsplit_route) = run_mmq(&dev, &a, &w, m, n, Some(0));
        let (_, split_route) = run_mmq(&dev, &a, &w, m, n, Some(4));
        assert!(
            route_has(&unsplit_route, "grim_mmq_q2k_wmma_"),
            "unsplit arm did not run the MMQ WMMA engine: {unsplit_route:?}"
        );
        assert!(
            !route_has(&unsplit_route, "grim_split_k_reduction"),
            "unsplit arm ran a split-K reduction: {unsplit_route:?}"
        );
        assert!(
            route_has(&split_route, "grim_mmq_q2k_wmma_"),
            "split arm did not run the MMQ WMMA engine: {split_route:?}"
        );
        assert!(
            route_has(&split_route, "grim_split_k_reduction_f32"),
            "split arm did not run the f32 split-K reduction: {split_route:?}"
        );
        println!("[mmq-splitk] route proof unsplit={unsplit_route:?} split={split_route:?}");
    }

    // ---- 2. exact arithmetic: bitwise equality ---------------------------
    for &(m, n, k) in &[(64usize, 256usize, 1024usize), (64, 128, 256)] {
        let w = upload_weights(&dev, &exact_q2k_weight_bytes(n, k), n, k);
        let a = upload_activations(&dev, &exact_activation(m, k), m, k);
        let (base, _) = run_mmq(&dev, &a, &w, m, n, Some(0));
        // The premise: every output is an exact integer below 2^24.
        for (i, v) in base.iter().enumerate() {
            assert_eq!(
                v.fract(),
                0.0,
                "m={m} n={n} k={k}: output {i} = {v} not integral"
            );
            assert!(
                v.abs() < 16_777_216.0,
                "m={m} n={n} k={k}: output {i} = {v} >= 2^24"
            );
        }
        for splits in [2usize, 4, 8] {
            if splits > k / 32 {
                continue;
            }
            let (out, route) = run_mmq(&dev, &a, &w, m, n, Some(splits));
            assert!(
                route_has(&route, "grim_split_k_reduction_f32"),
                "m={m} n={n} k={k} splits={splits}: reduction did not run: {route:?}"
            );
            assert_bitwise_eq(&base, &out, &format!("m={m} n={n} k={k} splits={splits}"));
        }
        println!("[mmq-splitk] exact bitwise ok m={m} n={n} k={k}");
    }

    // ---- 3+4. determinism and tolerance on order-sensitive fixtures ------
    {
        let (m, n, k) = (64usize, 256usize, 1024usize);
        let w = upload_weights(&dev, &random_q2k_weight_bytes(n, k), n, k);
        let a = upload_activations(&dev, &random_activation(m, k), m, k);
        let (base, _) = run_mmq(&dev, &a, &w, m, n, Some(0));
        let mut arms: Vec<(usize, Vec<f32>)> = Vec::new();
        for splits in [2usize, 4, 8] {
            let (first, _) = run_mmq(&dev, &a, &w, m, n, Some(splits));
            let (second, _) = run_mmq(&dev, &a, &w, m, n, Some(splits));
            assert_bitwise_eq(&first, &second, &format!("determinism splits={splits}"));
            let (rel, max_abs) = rel_l2_and_max_abs(&base, &first);
            println!(
                "[mmq-splitk] tolerance splits={splits} vs 1: rel_l2={rel:.3e} max_abs={max_abs:.3e}"
            );
            assert!(
                rel <= 1e-5,
                "splits={splits} vs 1: rel-L2 {rel:.3e} exceeds 1e-5"
            );
            arms.push((splits, first));
        }
        for i in 0..arms.len() {
            for j in i + 1..arms.len() {
                let (rel, max_abs) = rel_l2_and_max_abs(&arms[i].1, &arms[j].1);
                println!(
                    "[mmq-splitk] tolerance splits={} vs {}: rel_l2={rel:.3e} max_abs={max_abs:.3e}",
                    arms[i].0, arms[j].0
                );
                assert!(
                    rel <= 1e-5,
                    "splits={} vs {}: rel-L2 {rel:.3e} exceeds 1e-5",
                    arms[i].0,
                    arms[j].0
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Paired A/B: does split-K pay?
// ---------------------------------------------------------------------------

const BENCH_SHAPES: &[(usize, usize, usize)] = &[
    (64, 4096, 4096),
    (64, 512, 8192),
    (64, 5120, 17408),
    (128, 4096, 4096),
    (256, 4096, 4096),
];
const BENCH_SPLITS: [usize; 4] = [1, 2, 4, 8];
const BENCH_REPS: usize = 7;
const BENCH_ROUNDS: usize = 5;
/// An arm must beat splits=1 by more than this to count as a win.
const WIN_MARGIN: f64 = 0.99;
/// The auto route may not be slower than splits=1 by more than this.
const REGRESSION_MARGIN: f64 = 1.02;

#[test]
fn bench_mmq_splitk_ab() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU bench"
    );
    let _guard = gpu_lock();
    init_gpu_env();
    let dev = RocmDevice::shared(0);
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!(
            "[mmq-splitk] bench skipped: {} is not gfx12",
            dev.gpu_target_str()
        );
        return;
    }
    use grim_backend_rocm::device::compute::mcut_sweep::time_matmul;

    let formats: [(KQuantScheme, usize, usize); 2] =
        [(KQuantScheme::Q2K, 256, 84), (KQuantScheme::IQ4NL, 32, 18)];
    let mut every_arm_wins = true;
    let mut auto_regressed = false;
    for (scheme, block_elems, block_bytes) in formats {
        for &(m, n, k) in BENCH_SHAPES {
            // Warm every arm: the first launch per engine entry pays JIT.
            for splits in BENCH_SPLITS {
                set_splits(Some(splits));
                let _ = time_matmul(&dev, scheme, block_elems, block_bytes, n, k, m, 1)
                    .expect("warmup");
            }
            set_splits(None);
            let _ =
                time_matmul(&dev, scheme, block_elems, block_bytes, n, k, m, 1).expect("warmup");

            // Min of medians, interleaved so every arm sees the same clock state.
            let mut best = [f64::INFINITY; 5];
            let mut routes: [String; 5] = std::array::from_fn(|_| String::new());
            for _ in 0..BENCH_ROUNDS {
                for (i, &splits) in BENCH_SPLITS.iter().enumerate() {
                    set_splits(Some(splits));
                    let (t, route) =
                        time_matmul(&dev, scheme, block_elems, block_bytes, n, k, m, BENCH_REPS)
                            .expect("time_matmul");
                    best[i] = best[i].min(t);
                    routes[i] = route;
                }
                set_splits(None);
                let (t, route) =
                    time_matmul(&dev, scheme, block_elems, block_bytes, n, k, m, BENCH_REPS)
                        .expect("time_matmul auto");
                best[4] = best[4].min(t);
                routes[4] = route;
            }
            println!(
                "[mmq-splitk-bench] {scheme:?} m={m} n={n} k={k} min_median_us \
                 s1={:.1} s2={:.1} s4={:.1} s8={:.1} auto={:.1}",
                best[0], best[1], best[2], best[3], best[4]
            );
            println!(
                "[mmq-splitk-bench] {scheme:?} m={m} n={n} k={k} routes \
                 s1={:?} s2={:?} s4={:?} s8={:?} auto={:?}",
                routes[0], routes[1], routes[2], routes[3], routes[4]
            );
            assert!(
                routes[0].contains("grim_mmq_"),
                "splits=1 did not run the MMQ engine: {:?}",
                routes[0]
            );
            for i in 1..4 {
                assert!(
                    routes[i].contains("grim_split_k_reduction_f32"),
                    "splits={} did not run the reduction: {:?}",
                    BENCH_SPLITS[i],
                    routes[i]
                );
            }
            for i in 1..4 {
                if best[i] >= best[0] * WIN_MARGIN {
                    every_arm_wins = false;
                    println!(
                        "[mmq-splitk-bench] NOT A WIN {scheme:?} m={m} n={n} k={k} \
                         splits={} {:.1} us vs splits=1 {:.1} us",
                        BENCH_SPLITS[i], best[i], best[0]
                    );
                }
            }
            if best[4] > best[0] * REGRESSION_MARGIN {
                auto_regressed = true;
                println!(
                    "[mmq-splitk-bench] AUTO REGRESSION {scheme:?} m={m} n={n} k={k} \
                     auto {:.1} us vs splits=1 {:.1} us",
                    best[4], best[0]
                );
            }
        }
    }
    println!(
        "[mmq-splitk] verdict: every_arm_wins={every_arm_wins} auto_regressed={auto_regressed} -> {}",
        if every_arm_wins && !auto_regressed {
            "ENABLED"
        } else {
            "DISABLED"
        }
    );
}
