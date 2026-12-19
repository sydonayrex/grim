//! T4 numeric gate: Q2_K prefill through the MMQ engine must match the
//! default Q2_K WMMA fused-dequant GEMM.
//!
//! Both arms run in ONE process: `try_mmq_prefill` reads
//! `GRIM_IQ_MMQ_PREFILL` per call (it is not `OnceLock`-latched), so the test
//! toggles it between calls. `HOME` is pointed at a temp dir carrying an
//! explicit Q2_K `m_cut` (4) so a table persisted on the machine cannot
//! silently veto the MMQ arm; the kernel ROUTE NAMES are asserted too, so a
//! veto fails loudly instead of comparing an arm against itself.
//!
//! The weight blocks vary by row, by super-block and inside the block. The
//! shared `mcut_sweep::weight_bytes` generator repeats one pattern on every
//! row, so a kernel that reads the wrong weight row still matches it - the
//! kind of bug a loose gate hides.
//!
//! ```text
//! GRIM_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test q2k_mmq_parity -- --nocapture
//! ```

use grim_backend_rocm::{
    RocmDevice, RocmStorage, as_rocm, kernel_route_snapshot, reset_kernel_route_counters,
};
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{QuantOps, Shape};

const N: usize = 4096;
const K: usize = 4096;
const Q2K_BLOCK_ELEMS: usize = 256;
const Q2K_BLOCK_BYTES: usize = 84;

/// Structurally valid Q2_K blocks (`scales[16] qs[64] d dmin`, llama.cpp
/// layout) that differ per row, per super-block, and per byte. `d`/`dmin`
/// are finite f16 bit patterns (0x1000..0x3000 is positive normal).
fn q2k_weight_bytes(n: usize, k: usize) -> Vec<u8> {
    let nb = k / Q2K_BLOCK_ELEMS;
    let mut buf = vec![0u8; n * nb * Q2K_BLOCK_BYTES];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * Q2K_BLOCK_BYTES;
            // scales[16] + qs[64]: every byte row- and block-dependent.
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

/// Activation rows differ from each other in scale as well as phase, so a
/// kernel that reads the wrong activation row is caught as well (a pure phase
/// shift would make rows permutations of one multiset and hide a row swap).
fn activation(m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| {
            let row = i / k;
            let col = i % k;
            (((col * 7 + row * 13) % 19) as f32 - 9.0) * (0.005 + 0.002 * (row % 5) as f32)
        })
        .collect()
}

fn route_names() -> String {
    let mut r: Vec<String> = kernel_route_snapshot()
        .into_iter()
        .filter(|(_, c)| *c > 0)
        .map(|(name, _)| name)
        .collect();
    r.sort();
    r.join("+")
}

fn run_arm(
    dev: &RocmDevice,
    a: &RocmStorage,
    w: &RocmStorage,
    m: usize,
    use_mmq: bool,
) -> (Vec<f32>, String) {
    unsafe {
        std::env::set_var("GRIM_IQ_MMQ_PREFILL", if use_mmq { "1" } else { "0" });
    }
    reset_kernel_route_counters();
    let out_shape = Shape::new(vec![m, N]);
    let (out, _handle) = dev
        .quantized_matmul(a, w, &[], grim_tensor::QuantFormat::Q8_0, &out_shape)
        .expect("Q2_K quantized_matmul");
    dev.synchronize();
    let route = route_names();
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

#[test]
fn q2k_mmq_matches_default_wmma_gemm() {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU gate"
    );
    let dir = std::env::temp_dir().join(format!("grim-q2k-mmq-parity-{}", std::process::id()));
    std::fs::create_dir_all(dir.join(".cache/grim")).unwrap();
    // mcut_key rounds N/K up to a power of two (4096 stays 4096) and keys on
    // the target string; seed both RDNA4 targets.
    std::fs::write(
        dir.join(".cache/grim/rocm_mcut_table.json"),
        r#"{"gfx1200|q2k|4096|4096": 4, "gfx1201|q2k|4096|4096": 4}"#,
    )
    .unwrap();
    // HOME below is only for the m_cut table: keep the JIT cache where it was
    // so this gate does not recompile the kernels.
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
    unsafe { std::env::set_var("HOME", &dir) };

    let dev = RocmDevice::shared(0);
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!(
            "[q2k-mmq-parity] skipped: {} is not gfx12",
            dev.gpu_target_str()
        );
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let w_host = q2k_weight_bytes(N, K);
    let mut worst_rel_l2 = 0.0f64;
    let mut worst_max_abs = 0.0f32;
    for m in [64usize, 128, 256, 512] {
        let alloc = dev.allocator_handle();
        let w = RocmStorage::copy_from_host_raw_bytes(
            &w_host,
            &Shape::new(vec![N, K]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::Q2K),
            },
            &alloc,
            dev.ordinal(),
        )
        .expect("Q2_K weight upload");
        let a_host = activation(m, K);
        let a = RocmStorage::copy_from_host(
            &a_host,
            &Shape::new(vec![m, K]),
            DType::F32,
            &alloc,
            dev.ordinal(),
        )
        .expect("activation upload");

        let (default_out, default_route) = run_arm(&dev, &a, &w, m, false);
        let (mmq_out, mmq_route) = run_arm(&dev, &a, &w, m, true);
        assert_eq!(default_out.len(), m * N);
        assert_eq!(mmq_out.len(), m * N);
        assert!(
            default_route.contains("grim_wmma_fused_dequant_q2k"),
            "m={m}: default arm did not run the Q2_K WMMA GEMM: {default_route}"
        );
        assert!(
            mmq_route.contains("grim_mmq_q2k_wmma_"),
            "m={m}: MMQ arm did not run the MMQ Q2_K WMMA engine: {mmq_route}"
        );

        let mut max_abs = 0.0f32;
        let mut sum_d2 = 0.0f64;
        let mut sum_r2 = 0.0f64;
        for (r, e) in default_out.iter().zip(&mmq_out) {
            let diff = (r - e).abs();
            max_abs = max_abs.max(diff);
            sum_d2 += (*r as f64 - *e as f64).powi(2);
            sum_r2 += (*r as f64).powi(2);
        }
        let rel_l2 = (sum_d2 / sum_r2).sqrt();
        worst_rel_l2 = worst_rel_l2.max(rel_l2);
        worst_max_abs = worst_max_abs.max(max_abs);
        println!(
            "[q2k-mmq-parity] m={m} n={N} k={K} max_abs={max_abs:.6e} rel_l2={rel_l2:.6e} \
             default_route={default_route} mmq_route={mmq_route}"
        );

        // The MMQ engine consumes Q8_1 activations (per-32-block int8) while
        // the default WMMA arm rounds A to f16, so the two are not bitwise
        // equal by construction. The bound is the measured worst case over
        // this sweep with a ~2x margin; TOLERANCE below is deliberately
        // orders of magnitude below the 0.5 that once hid a real bug.
        assert!(
            rel_l2 <= TOL_REL_L2,
            "m={m}: rel-L2 {rel_l2:.3e} exceeds {TOL_REL_L2:.1e}"
        );
        assert!(
            max_abs <= TOL_MAX_ABS,
            "m={m}: max|diff| {max_abs:.3e} exceeds {TOL_MAX_ABS:.1e}"
        );

        drop(a);
        drop(w);
    }
    println!("[q2k-mmq-parity] worst max_abs={worst_max_abs:.6e} worst rel_l2={worst_rel_l2:.6e}");
    let _ = std::fs::remove_dir_all(&dir);
}

// Measured on gfx1201 (n=k=4096, M=64/128/256/512): worst max|diff| 2.787e-3,
// worst rel-L2 5.256e-3. The residual is the Q8_1 activation quantization the
// MMQ route performs (the default arm rounds A to f16 instead), so it is an
// inherent arithmetic difference, not noise: both bounds carry a ~2x margin
// over the measured worst case. They are ~2 orders of magnitude tighter than
// the 0.5 tolerance that once hid a real bug.
const TOL_REL_L2: f64 = 1.1e-2;
const TOL_MAX_ABS: f32 = 6e-3;
