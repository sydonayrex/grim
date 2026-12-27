//! MTP draft sub-vocab parity gate for the Q6_K M=1 GEMV.
//!
//! `grim_dot4_q6k_q81_gemv_sub_v4` is the kernel the MTP draft head runs in
//! `crates/grim-models/transformer/src/qwen35.rs` (`forward_nextn`): when
//! `GRIM_MTP_DRAFT_VOCAB = n_draft` is set, the head launches this kernel on
//! the FULL Q6_K lm_head weights with `N = n_draft` and returns the first
//! `n_draft` logits.
//!
//! CONTRACT (kernel `kernels/dot_gemv.rs::grim_dot4_q6k_q81_gemv_sub_v4` +
//! launcher `device/compute/dot_gemv.rs::launch_dot4_q6k_q81_gemv_sub_v4`):
//! - Computes `C[row*N + col] = sum_k a[row,k] * w[col,k]` for `col in [0, N)`,
//!   `row in [0, M)`; `C` is f32 row-major `[M, N]`.
//! - The sub-vocab is NOT a kernel parameter and there is NO column offset:
//!   the caller passes the same `B_q6k` base pointer and sets `N =
//!   draft_vocab_n`, i.e. the sub-vocab is the PREFIX `[0, N)` of the head.
//! - `B` is column-major over GEMV columns: column `c` starts at
//!   `B + c * (K/256) * 210`. `A_q81` is `M` rows of `(K/32) * 36` bytes.
//! - 64 threads = 2 wave32s x 2 columns. The 8 lanes of a column group split
//!   the 8 x 32-weight sub-blocks of a super-block, so the kernel computes the
//!   SAME integer dot products and the SAME per-half-block float terms as the
//!   full 32-lane `grim_dot4_q6k_q81_gemv`, but groups and accumulates them in
//!   a different order. Bitwise equality is therefore NOT part of the
//!   contract (the `_sub` family is documented "Tolerance-gated vs the stock
//!   kernel").
//!
//! The gate:
//!  1. asserts the full GEMV is column-independent: running it at `N = n_sub`
//!     is bitwise the prefix of running it at `N = 256` -- the property that
//!     makes "sub-vocab = slice of the full head" meaningful;
//!  2. checks both kernels against an f64 CPU oracle built from the SAME
//!     q8_1 codes and the host Q6_K decoder;
//!  3. bounds `|sub - full|` by the f32 reassociation error. For each element
//!     `|fl(sum) - exact| <= gamma_n * sum|term|` with `gamma_n =
//!     n*u/(1-n*u)`, `u = 2^-24`; `n = 64` covers the <= ~28 roundings on
//!     either accumulation chain (16 sub-block terms + 5 tree adds per lane).
//!     The measured max|d| is printed, never hidden in a loose tolerance.
//!
//! RUN: GRIM_GPU_TEST=1 flock /tmp/grim-gpu.lock cargo test -p grim-backend-rocm \
//!      --release --test mtp_subvocab_parity -- --nocapture

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, KQuantScheme, MemoryOps, Shape, Storage};

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    Ok(as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy_to_host: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn f16_to_f32(bits: u16) -> f32 {
    let s = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((bits >> 10) & 0x1f) as i32;
    let m = (bits & 0x3ff) as f32;
    s * if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}

/// Decode the packed q8_1 activation layout actually produced on device: per
/// 32-value block an f16 scale, an f16 sum, then 32 i8 codes.
fn dequant_q81(packed: &[u8], len: usize) -> Vec<f32> {
    let mut out = vec![0f32; len];
    for (bi, chunk) in out.chunks_mut(32).enumerate() {
        let base = bi * 36;
        let scale = f16_to_f32(u16::from_le_bytes([packed[base], packed[base + 1]]));
        for (i, o) in chunk.iter_mut().enumerate() {
            *o = scale * (packed[base + 4 + i] as i8 as f32);
        }
    }
    out
}

fn alloc_f32(dev: &RocmDevice, len: usize) -> TestResult<Box<dyn BackendStorage>> {
    Ok(MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![len]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?)
}

/// gamma_64 = 64u / (1 - 64u), u = 2^-24 (the f32 unit roundoff).
const GAMMA: f64 = 3.814_711_8e-6;

#[test]
fn mtp_draft_subvocab_matches_full_q6k_head() -> TestResult {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_GPU_TEST=1 + GPU");
        return Ok(());
    };

    const K: usize = 5120; // multiple of 256: 20 Q6_K super-blocks
    const N_FULL: usize = 256; // small stand-in for the lm_head vocab
    const N_SUBS: [usize; 3] = [64, 100, 101]; // 4-aligned, non-aligned, odd tail
    const MAX_SUB: usize = 101;

    let mut rng = Lcg(0x6D54_5B0C);
    let w_f32: Vec<f32> = (0..N_FULL * K).map(|_| rng.next_f32()).collect();
    let w_q6k = grim_quant::quant_q6k(&w_f32).map_err(|e| format!("quant_q6k: {e}"))?;
    let row_bytes = (K / 256) * 210;
    assert_eq!(w_q6k.len(), N_FULL * row_bytes, "Q6_K packing size");

    // KQuant(Q6K) weight storage, [n, k] like the lm_head tensor.
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &w_q6k,
        &Shape::new(vec![N_FULL, K]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q6K),
        },
    )?;
    let w_r = as_rocm(w_st.as_ref()).unwrap();

    // Host Q6_K decode of the sub-vocab prefix, for the f64 oracle.
    let w_cols: Vec<Vec<f32>> = (0..MAX_SUB)
        .map(|c| {
            grim_quant::dequant_q6k(&w_q6k[c * row_bytes..(c + 1) * row_bytes], K)
                .expect("dequant_q6k")
        })
        .collect();

    println!(
        "[mtp-subvocab] Q6_K head n_full={N_FULL} k={K} ({} B/col), sub-vocab ranges {N_SUBS:?}",
        row_bytes
    );

    for m in [1usize, 2] {
        let a_vals: Vec<f32> = (0..m * K).map(|_| rng.next_f32()).collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&a_vals),
            &Shape::new(vec![m, K]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let q81_bytes = m * (K / 32) * 36;
        let q81_st = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![q81_bytes]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        dev.launch_quantize_q8_1(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(q81_st.as_ref()).unwrap(),
            m,
            K,
        )?;
        dev.synchronize();
        let q81_host = as_rocm(q81_st.as_ref())
            .unwrap()
            .copy_to_host()
            .map_err(|e| format!("q81 copy_to_host: {e}"))?;
        let a_deq = dequant_q81(&q81_host, m * K);
        let a_r = as_rocm(q81_st.as_ref()).unwrap();

        // Full head at N_FULL, and the sub-vocab kernel at N_FULL, so each
        // sub-vocab run can be checked as a bitwise prefix of the full one.
        let out_full_all = alloc_f32(&dev, m * N_FULL)?;
        let out_sub_all = alloc_f32(&dev, m * N_FULL)?;
        dev.launch_dot4_q6k_q81_gemv_for_ab(
            a_r,
            w_r,
            as_rocm(out_full_all.as_ref()).unwrap(),
            m,
            N_FULL,
            K,
        )?;
        dev.launch_dot4_q6k_q81_gemv_sub_v4(
            a_r,
            w_r,
            as_rocm(out_sub_all.as_ref()).unwrap(),
            m,
            N_FULL,
            K,
        )?;
        dev.synchronize();
        let full_all = f32_vec(&out_full_all)?;
        let sub_all = f32_vec(&out_sub_all)?;

        for &n_sub in &N_SUBS {
            let out_full = alloc_f32(&dev, m * n_sub)?;
            let out_sub = alloc_f32(&dev, m * n_sub)?;
            // Reference: the full 32-lane Q6_K dot4 GEMV on the same columns.
            dev.launch_dot4_q6k_q81_gemv_for_ab(
                a_r,
                w_r,
                as_rocm(out_full.as_ref()).unwrap(),
                m,
                n_sub,
                K,
            )?;
            // Candidate: the MTP draft sub-vocab kernel.
            dev.launch_dot4_q6k_q81_gemv_sub_v4(
                a_r,
                w_r,
                as_rocm(out_sub.as_ref()).unwrap(),
                m,
                n_sub,
                K,
            )?;
            dev.synchronize();
            let full = f32_vec(&out_full)?;
            let sub = f32_vec(&out_sub)?;

            // 1. Column independence: both kernels at N = n_sub must be the
            // bitwise prefix of the same kernel at N = N_FULL. This is what
            // makes "sub-vocab = [0, n_sub) of the head" a well-defined slice.
            for r in 0..m {
                for c in 0..n_sub {
                    assert_eq!(
                        full_all[r * N_FULL + c].to_bits(),
                        full[r * n_sub + c].to_bits(),
                        "full GEMV depends on N at (row {r}, col {c})"
                    );
                    assert_eq!(
                        sub_all[r * N_FULL + c].to_bits(),
                        sub[r * n_sub + c].to_bits(),
                        "sub-vocab GEMV depends on N at (row {r}, col {c})"
                    );
                }
            }

            // 2/3. f64 oracle + reassociation bound, per element.
            let mut bitwise_diff = 0usize;
            let mut max_abs = 0f32;
            let mut max_rel = 0f32;
            let mut max_norm_diff = 0f64; // |sub - full| / A
            let mut max_norm_full = 0f64; // |full - oracle| / A
            let mut max_norm_sub = 0f64; // |sub  - oracle| / A
            let mut worst = (0usize, 0f32, 0f32);
            for r in 0..m {
                for c in 0..n_sub {
                    let w = &w_cols[c];
                    let (mut s, mut a_abs) = (0f64, 0f64);
                    for i in 0..K {
                        let ai = a_deq[r * K + i] as f64;
                        let t = ai * w[i] as f64;
                        s += t;
                        a_abs += t.abs();
                    }
                    let a_abs = a_abs.max(1e-30);
                    let idx = r * n_sub + c;
                    let (f, b) = (full[idx] as f64, sub[idx] as f64);
                    let d = (b - f).abs();
                    if full[idx].to_bits() != sub[idx].to_bits() {
                        bitwise_diff += 1;
                    }
                    if d as f32 > max_abs {
                        max_abs = d as f32;
                        worst = (idx, sub[idx], full[idx]);
                    }
                    max_rel = max_rel.max((d / f.abs().max(1e-3)) as f32);
                    max_norm_diff = max_norm_diff.max(d / a_abs);
                    max_norm_full = max_norm_full.max((f - s).abs() / a_abs);
                    max_norm_sub = max_norm_sub.max((b - s).abs() / a_abs);
                }
            }

            println!(
                "[mtp-subvocab] m={m} n_sub={n_sub:<3} bitwise_diff={bitwise_diff}/{} \
                 max|d|={max_abs:.3e} max_rel={max_rel:.3e} |d|/A={max_norm_diff:.3e} \
                 (bound 2g={:.3e}) full/A={max_norm_full:.3e} sub/A={max_norm_sub:.3e} \
                 worst idx={} sub={} full={}",
                m * n_sub,
                2.0 * GAMMA,
                worst.0,
                worst.1,
                worst.2
            );

            assert!(full.iter().all(|x| x.is_finite()), "full GEMV non-finite");
            assert!(
                sub.iter().all(|x| x.is_finite()),
                "sub-vocab GEMV non-finite"
            );
            assert!(
                full.iter().any(|x| *x != 0.0) && sub.iter().any(|x| *x != 0.0),
                "all-zero output would make the parity comparison vacuous"
            );
            // Same terms, different accumulation order: each arm must stay
            // inside the f32 summation bound of the exact dot, and the two
            // arms within twice it. Not a loose tolerance: gamma is the
            // standard forward-error bound for <= 64 rounded additions.
            assert!(
                max_norm_full <= GAMMA,
                "m={m} n_sub={n_sub}: full GEMV vs oracle = {max_norm_full:.3e} * A > gamma = {GAMMA:.3e}"
            );
            assert!(
                max_norm_sub <= GAMMA,
                "m={m} n_sub={n_sub}: sub-vocab GEMV vs oracle = {max_norm_sub:.3e} * A > gamma = {GAMMA:.3e}"
            );
            assert!(
                max_norm_diff <= 2.0 * GAMMA,
                "m={m} n_sub={n_sub}: sub-vocab vs full GEMV = {max_norm_diff:.3e} * A > 2*gamma = {:.3e}",
                2.0 * GAMMA
            );
        }
    }

    Ok(())
}
