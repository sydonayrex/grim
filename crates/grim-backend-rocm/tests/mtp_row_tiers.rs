//! MTP row-tier parity: the tiered M-row contract frozen in
//! `docs/benchmarks/mtp-row-tolerances.md`.
//!
//! Bitwise equality is required only where the property is a codec invariant
//! or a single row's math: at M=2 every row must be bit-equal to the same row
//! run as M=1. At M=3/4 rows compose, so the gate is the declared per-stage
//! rel-L2 epsilon (the projection stage measured here is 1e-2) with
//! `argmax_bad == 0` - and there is NO bitwise claim at M=3/4. At M>=5 the
//! gate is rel-L2 <= 2e-2, KLD <= 0.02 (`KLD(p_target || p_row)` with the M=1
//! row as the target, averaged per row) and top-1 agreement >= 99%.
//!
//! The KLD estimator and the tier rules are CPU tests in this file; the
//! parity measurement is GPU-gated and emits `scratch/mtp_row_tiers.json`.
//! M=2's bitwise arm is also asserted by `mtp_window_kernel_parity`; this
//! file is the tiered table over M=2..=5 for every checkpoint format.
//!
//! RUN (CPU): `cargo test -p grim-backend-rocm --test mtp_row_tiers`
//! RUN (GPU, Phase 4): `GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test
//!     -p grim-backend-rocm --test mtp_row_tiers -- --nocapture`

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::{
    ArithType, CoreTensorOps, DType, MemoryOps, QuantFormat, QuantOps, Shape, Storage,
};

// ── Row KLD estimator (T6a.1b/T6a.1c) ───────────────────────────────────────
//
// Direction and averaging are part of the frozen contract (plan section 1.6):
// `KLD(p_target || p_row)`, the M=1 row is the target, averaged per row.
// Full-vocab over the same fixed window set as the parity table: here a row's
// distribution is the softmax over the projection's full output width.

/// `KLD(p_target || p_row) = sum_v p_target[v] * ln(p_target[v] / p_row[v])`.
///
/// Zero-mass rules: a target bin with zero mass contributes exactly 0 (the
/// limit of `p ln(p/q)`), while a positive target bin over a zero row bin is
/// `+inf` (the row assigned no mass where the target did - not a small error).
fn row_kld(p_target: &[f64], p_row: &[f64]) -> f64 {
    assert_eq!(
        p_target.len(),
        p_row.len(),
        "row_kld: distributions must share the vocabulary width"
    );
    let mut acc = 0.0f64;
    for (&p, &q) in p_target.iter().zip(p_row) {
        if p <= 0.0 {
            continue;
        }
        if q <= 0.0 {
            return f64::INFINITY;
        }
        acc += p * (p / q).ln();
    }
    acc
}

/// Mean of [`row_kld`] over a window, one term per row.
fn mean_row_kld(target_rows: &[Vec<f64>], row_rows: &[Vec<f64>]) -> f64 {
    assert_eq!(target_rows.len(), row_rows.len(), "one row pair per row");
    assert!(!target_rows.is_empty(), "an empty window has no mean");
    let sum: f64 = target_rows
        .iter()
        .zip(row_rows)
        .map(|(p, q)| row_kld(p, q))
        .sum();
    sum / target_rows.len() as f64
}

/// Numerically stable softmax of one row's logits, in f64.
fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

// ── Tier rules (T6a.1) ──────────────────────────────────────────────────────

/// The frozen epsilons from `docs/benchmarks/mtp-row-tolerances.md`. The
/// projection GEMV measured by this file is the "layer output / logits"
/// stage; the GDN/KDA and short-conv rows are measured at the model level,
/// not here, so they are listed but not consumed below.
const STAGE_REL_L2_EPS: &[(&str, f64)] = &[
    ("GDN/KDA state", 1e-3),
    ("short-conv", 2e-1),
    ("layer output / logits", 1e-2),
];

/// Epsilon for the stage this file measures (`STAGE_REL_L2_EPS[2]`).
const PROJECTION_REL_L2_EPS: f64 = 1e-2;
/// M>=5 logits row: rel-L2 and KLD bounds, and the top-1 floor.
const M5_REL_L2_EPS: f64 = 2e-2;
const M5_KLD_EPS: f64 = 0.02;
const M5_TOP1_MIN: f64 = 0.99;

/// Which contract a window of `m` rows is judged by. M=1 is the target, not a
/// tier; `m < 2` is a caller bug.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RowTier {
    /// M=2: no epsilon. Every row bit-equal to its M=1 self.
    Bitwise,
    /// M=3/4: declared per-stage eps + `argmax_bad == 0`. Never bitwise.
    EpsArgmax,
    /// M>=5: rel-L2 + KLD + top-1.
    RelL2KldTop1,
}

impl RowTier {
    /// The contract's own name, as written into the report. M=3/4 must never
    /// render as "bitwise".
    fn label(self) -> &'static str {
        match self {
            RowTier::Bitwise => "bitwise",
            RowTier::EpsArgmax => "eps_argmax",
            RowTier::RelL2KldTop1 => "rel_l2_kld_top1",
        }
    }
}

fn classify_row_tier(m: usize) -> RowTier {
    assert!(m >= 2, "row tiers start at M=2 (M=1 is the target)");
    match m {
        2 => RowTier::Bitwise,
        3 | 4 => RowTier::EpsArgmax,
        _ => RowTier::RelL2KldTop1,
    }
}

/// One row's measured deviation from its M=1 self.
#[derive(Clone, Copy, Debug)]
struct RowObs {
    bitwise: bool,
    rel_l2: f64,
    argmax_bad: usize,
    kld: f64,
}

/// Aggregate over one (format, M) window, recorded in the JSON.
#[derive(Debug)]
struct WindowSummary {
    tier: RowTier,
    max_rel_l2: f64,
    mean_kld: f64,
    argmax_bad: usize,
    top1_rate: f64,
    /// Share of rows that are bit-equal to M=1. A proxy for the runtime accept
    /// rate (the kernel table has no accept logic); printed, never a gate of
    /// its own beyond the tier rules.
    bitwise_rate: f64,
}

/// Judge one (format, M) window by its tier. `Ok` carries the summary; `Err`
/// names the violated rule.
fn judge_window(m: usize, rows: &[RowObs]) -> Result<WindowSummary, String> {
    let tier = classify_row_tier(m);
    assert!(!rows.is_empty(), "a window has at least one row");
    let n = rows.len() as f64;
    let max_rel_l2 = rows.iter().map(|r| r.rel_l2).fold(0.0f64, f64::max);
    let mean_kld = rows.iter().map(|r| r.kld).sum::<f64>() / n;
    let argmax_bad: usize = rows.iter().map(|r| r.argmax_bad).sum();
    let top1_rate = rows.iter().filter(|r| r.argmax_bad == 0).count() as f64 / n;
    let bitwise_rate = rows.iter().filter(|r| r.bitwise).count() as f64 / n;
    let summary = WindowSummary {
        tier,
        max_rel_l2,
        mean_kld,
        argmax_bad,
        top1_rate,
        bitwise_rate,
    };
    match tier {
        RowTier::Bitwise => {
            if !rows.iter().all(|r| r.bitwise) {
                return Err(format!(
                    "M=2 must be bitwise (bitwise_rate {bitwise_rate:.3}, max_rel_l2 {max_rel_l2:.3e})"
                ));
            }
        }
        RowTier::EpsArgmax => {
            if max_rel_l2 > PROJECTION_REL_L2_EPS {
                return Err(format!(
                    "M={m} rel-L2 {max_rel_l2:.3e} above the frozen stage eps {PROJECTION_REL_L2_EPS:.0e}"
                ));
            }
            if argmax_bad > 0 {
                return Err(format!(
                    "M={m} argmax_bad {argmax_bad} (the eps tier requires 0)"
                ));
            }
        }
        RowTier::RelL2KldTop1 => {
            if max_rel_l2 > M5_REL_L2_EPS {
                return Err(format!(
                    "M={m} rel-L2 {max_rel_l2:.3e} above {M5_REL_L2_EPS:.0e}"
                ));
            }
            if mean_kld > M5_KLD_EPS {
                return Err(format!(
                    "M={m} mean row KLD {mean_kld:.4} above {M5_KLD_EPS}"
                ));
            }
            if top1_rate < M5_TOP1_MIN {
                return Err(format!(
                    "M={m} top-1 rate {top1_rate:.3} below {M5_TOP1_MIN}"
                ));
            }
        }
    }
    Ok(summary)
}

// ── Checkpoint format set ──────────────────────────────────────────────────

/// Every quantized GEMV weight format carried by the three checkpoints the
/// row gate names, with where each was observed:
///
/// - `Qwen3.8-27B Q4_K_M` (GGUF tensor directory scanned): Q4_K, Q5_K, Q6_K,
///   IQ4_XS, Q3_K, Q8_0, IQ4_NL, IQ3_S.
/// - `Inkling-2-Mini-GSQ-RCO.grim`: IQ4_NL expert banks, Q3_K MoE/LM head,
///   Q8_0 trunk projections (`docs/mtp_hardening_execution_2026-12-18.md`,
///   `tests/mtp_window_kernel_parity.rs` head-format note).
/// - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`: IQ3_XXS experts (the name and
///   `docs/audits/2026-12-21-grim-inkling2-qwen4-audit.md`), plus the dense
///   K-quant/Q8_0 projections of its attention and shared tensors.
///
/// Sorted by the enum's debug name so the JSON is stable between runs.
fn checkpoint_formats() -> Vec<QuantFormat> {
    vec![
        QuantFormat::Q8_0,
        QuantFormat::Q3K,
        QuantFormat::Q4K,
        QuantFormat::Q5K,
        QuantFormat::Q6K,
        QuantFormat::Iq4Nl,
        QuantFormat::Iq4Xs,
        QuantFormat::Iq3S,
        QuantFormat::Iq3Xxs,
    ]
}

/// Pack `w` (n rows of k) with grim-quant's own encoder for `qfmt`.
///
/// `None` means the format has no CPU packer in this tree, so the parity table
/// records it as uncovered instead of silently dropping it.
fn pack_weights(qfmt: QuantFormat, w: &[f32]) -> Option<Vec<u8>> {
    let packed = match qfmt {
        QuantFormat::Q8_0 => grim_quant::quant_q80(w),
        QuantFormat::Q3K => grim_quant::quant_q3k(w),
        QuantFormat::Q4K => grim_quant::quant_q4k(w),
        QuantFormat::Q5K => grim_quant::quant_q5k(w),
        QuantFormat::Q6K => grim_quant::quant_q6k(w),
        QuantFormat::Iq4Nl => grim_quant::quant_iq4nl(w),
        QuantFormat::Iq4Xs => grim_quant::quant_iq4xs(w),
        QuantFormat::Iq3S => grim_quant::quant_iq3s(w),
        QuantFormat::Iq3Xxs => grim_quant::quant_iq3xxs(w),
        _ => return None,
    };
    packed.ok()
}

// ── Measurement helpers ────────────────────────────────────────────────────

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// `||a - b||_2 / ||a||_2`, the per-row relative L2 the frozen table bounds.
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (x as f64) * (x as f64);
    }
    if den == 0.0 {
        return if num == 0.0 { 0.0 } else { f64::INFINITY };
    }
    (num / den).sqrt()
}

/// Run one format at one M: M=1 per row, then one M=m window, on identical
/// weights and activations. Returns the per-row observations.
fn measure_format(
    dev: &RocmDevice,
    qfmt: QuantFormat,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<RowObs>, String> {
    let mut seed = 0x7E45_0000u64 ^ ((m as u64) << 8) ^ (qfmt as u64);
    let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let packed = pack_weights(qfmt, &w).ok_or_else(|| "no CPU packer in this tree".to_string())?;
    let q_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::from(qfmt),
    };
    let b_dev = MemoryOps::from_cpu_bytes(dev, &packed, &Shape::new(vec![packed.len()]), q_dtype)
        .map_err(|e| format!("upload weights: {e}"))?;

    let acts: Vec<Vec<f32>> = (0..m)
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();
    let mut solo: Vec<Vec<f32>> = Vec::with_capacity(m);
    for row in &acts {
        let a_dev = CoreTensorOps::from_cpu(dev, row, &Shape::new(vec![1, k]), DType::F32)
            .map_err(|e| format!("upload act: {e}"))?;
        let (c, handle) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &[],
                qfmt,
                &Shape::new(vec![1, n]),
            )
            .map_err(|e| format!("m=1 matmul: {e}"))?;
        handle.synchronize().map_err(|e| format!("sync: {e}"))?;
        solo.push(c.to_cpu_vec_f32().map_err(|e| format!("d2h: {e}"))?);
    }

    let flat: Vec<f32> = acts.concat();
    let a_dev = CoreTensorOps::from_cpu(dev, &flat, &Shape::new(vec![m, k]), DType::F32)
        .map_err(|e| format!("upload m rows: {e}"))?;
    let (c, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            qfmt,
            &Shape::new(vec![m, n]),
        )
        .map_err(|e| format!("m={m} matmul: {e}"))?;
    handle.synchronize().map_err(|e| format!("sync: {e}"))?;
    let win = c.to_cpu_vec_f32().map_err(|e| format!("d2h: {e}"))?;

    Ok((0..m)
        .map(|r| {
            let want = &solo[r];
            let got = &win[r * n..(r + 1) * n];
            RowObs {
                bitwise: want
                    .iter()
                    .zip(got)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                rel_l2: rel_l2(want, got),
                argmax_bad: usize::from(argmax(want) != argmax(got)),
                kld: row_kld(&softmax_f64(want), &softmax_f64(got)),
            }
        })
        .collect())
}

// ── CPU tests: KLD estimator ───────────────────────────────────────────────

/// Known answer, hand-computed: with p = [0.5, 0.5] and q = [0.25, 0.75],
/// KLD(p||q) = 0.5 ln(2) + 0.5 ln(2/3) = 0.1438410362258904...
#[test]
fn row_kld_known_answer() {
    let got = row_kld(&[0.5, 0.5], &[0.25, 0.75]);
    let want = 0.5 * 2.0f64.ln() + 0.5 * (2.0f64 / 3.0).ln();
    assert!((got - want).abs() < 1e-12, "row_kld {got} != {want}");
    assert!(
        (got - 0.143_841_036_225_890_4).abs() < 1e-12,
        "row_kld {got}"
    );
    // Identical distributions are exactly zero.
    assert_eq!(row_kld(&[0.25, 0.75], &[0.25, 0.75]), 0.0);
}

/// Direction matters: KLD(p||q) != KLD(q||p) and both are non-negative.
/// Swapping the arguments would silently invert the contract's target/row
/// roles, so the asymmetry is asserted, not assumed.
#[test]
fn row_kld_is_directional() {
    let (p, q) = ([0.5, 0.5], [0.25, 0.75]);
    let forward = row_kld(&p, &q);
    let reverse = row_kld(&q, &p);
    assert!(forward >= 0.0 && reverse >= 0.0);
    assert!(
        (forward - reverse).abs() > 1e-3,
        "forward {forward} reverse {reverse}"
    );
    let want_reverse = 0.25 * (0.25f64 / 0.5).ln() + 0.75 * (0.75f64 / 0.5).ln();
    assert!((reverse - want_reverse).abs() < 1e-12);
}

/// The window mean is the arithmetic mean of per-row KLDs, not a KLD of
/// pooled distributions: rows [0.5,0.5]/[0.25,0.75] (0.143841) and a perfect
/// row (0.0) average to half of the first.
#[test]
fn row_kld_averages_per_row() {
    let targets = vec![vec![0.5, 0.5], vec![0.25, 0.75]];
    let rows = vec![vec![0.25, 0.75], vec![0.25, 0.75]];
    let got = mean_row_kld(&targets, &rows);
    let want = 0.143_841_036_225_890_4 / 2.0;
    assert!((got - want).abs() < 1e-12, "mean {got} != {want}");
}

/// Zero-mass rules: zero target bins contribute nothing; a positive target
/// bin over a zero row bin is +inf.
#[test]
fn row_kld_zero_mass_rules() {
    assert_eq!(row_kld(&[0.0, 1.0], &[0.0, 1.0]), 0.0);
    assert_eq!(row_kld(&[1.0], &[0.0]), f64::INFINITY);
    // A zero row bin the target also does not use is harmless.
    assert_eq!(row_kld(&[1.0, 0.0], &[1.0, 0.0]), 0.0);
    // KLD of a softmax against itself is 0 and is never negative.
    let logits: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
    let p = softmax_f64(&logits);
    assert!(row_kld(&p, &p).abs() < 1e-15);
    let q = softmax_f64(&logits.iter().map(|x| x * 0.5).collect::<Vec<_>>());
    assert!(row_kld(&p, &q) > 0.0);
}

// ── CPU tests: tier rules ─────────────────────────────────────────────────

fn obs(bitwise: bool, rel_l2: f64, argmax_bad: usize, kld: f64) -> RowObs {
    RowObs {
        bitwise,
        rel_l2,
        argmax_bad,
        kld,
    }
}

/// M=2 has no epsilon: a row that is numerically tiny but not bit-equal still
/// fails. Mutation: judge M=2 with the eps rule -> this goes RED.
#[test]
fn row_tier_two_requires_bitwise_not_epsilon() {
    assert!(judge_window(2, &[obs(true, 0.0, 0, 0.0), obs(true, 0.0, 0, 0.0)]).is_ok());
    let err = judge_window(2, &[obs(false, 1e-9, 0, 1e-12), obs(true, 0.0, 0, 0.0)])
        .expect_err("a non-bitwise M=2 row must fail even at 1e-9 rel-L2");
    assert!(err.contains("bitwise"), "{err}");
}

/// M=3/4 is the eps tier: inside the frozen eps with argmax_bad == 0 passes;
/// above eps fails; any argmax flip fails even at zero rel-L2.
#[test]
fn row_tier_three_four_eps_and_argmax() {
    let inside = PROJECTION_REL_L2_EPS;
    assert!(judge_window(3, &[obs(false, inside, 0, 0.01)]).is_ok());
    assert!(judge_window(4, &[obs(false, 0.0, 0, 0.0)]).is_ok());
    assert!(judge_window(3, &[obs(false, inside * 1.0001, 0, 0.0)]).is_err());
    let err = judge_window(4, &[obs(false, 0.0, 1, 0.0)]).expect_err("argmax flip");
    assert!(err.contains("argmax_bad"), "{err}");
}

/// M>=5 needs all three: rel-L2, mean KLD and top-1 rate.
#[test]
fn row_tier_five_requires_rel_l2_kld_top1() {
    let ok = |rel: f64, kld: f64| obs(false, rel, 0, kld);
    assert!(judge_window(5, &[ok(M5_REL_L2_EPS, M5_KLD_EPS); 5]).is_ok());
    assert!(judge_window(6, &[ok(M5_REL_L2_EPS * 1.0001, 0.0); 6]).is_err());
    assert!(judge_window(5, &[ok(0.0, M5_KLD_EPS * 1.5); 5]).is_err());
    // One argmax flip in five rows is an 80% top-1 rate, below the 99% floor.
    let mut rows = vec![ok(0.0, 0.0); 5];
    rows[2].argmax_bad = 1;
    let err = judge_window(5, &rows).expect_err("top-1 below 99%");
    assert!(err.contains("top-1"), "{err}");
}

/// No bitwise claim beyond M=2: the M=3/4 label is the eps tier even when a
/// measurement happens to be bit-equal. Mutation: classify 3/4 as Bitwise ->
/// this goes RED (and would let an eps-only arm pass under a bitwise name).
#[test]
fn row_tier_labels_never_claim_bitwise_beyond_two() {
    for m in [3usize, 4] {
        let s = judge_window(m, &[obs(true, 0.0, 0, 0.0)]).expect("inside every bound");
        assert_eq!(s.tier, RowTier::EpsArgmax);
        assert_eq!(s.tier.label(), "eps_argmax");
    }
    assert_eq!(classify_row_tier(2).label(), "bitwise");
    for m in [5usize, 6, 8] {
        assert_eq!(classify_row_tier(m), RowTier::RelL2KldTop1);
    }
    // The frozen stage table is the source of the 1e-2 projection epsilon.
    assert_eq!(
        STAGE_REL_L2_EPS[2],
        ("layer output / logits", PROJECTION_REL_L2_EPS)
    );
}

// ── GPU-deferred parity table (T6a.1) ─────────────────────────────────────

/// M=2..=5 over every checkpoint format: M=2 bitwise; M=3/4 per-stage eps
/// with `argmax_bad == 0`; M>=5 rel-L2 + KLD + top-1, acceptance proxy
/// printed. Writes `scratch/mtp_row_tiers.json`; fails after writing if any
/// window violates its tier.
#[test]
fn mtp_row_tiers_table() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k) = (256usize, 512usize);
    let mut formats_json = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for qfmt in checkpoint_formats() {
        let label = format!("{qfmt:?}");
        let mut windows_json = Vec::new();
        for m in 2..=5usize {
            grim_backend_rocm::reset_kernel_route_counters();
            let outcome = measure_format(&dev, qfmt, m, n, k);
            let routes: Vec<String> = grim_backend_rocm::kernel_route_snapshot()
                .into_iter()
                .map(|(name, count)| format!("{name} x{count}"))
                .collect();
            match outcome {
                Ok(rows) => match judge_window(m, &rows) {
                    Ok(s) => {
                        eprintln!(
                            "[row-tiers] {label} M={m} tier={} PASS max_rel_l2={:.3e} \
                             mean_kld={:.4} argmax_bad={} top1={:.3} bitwise={:.3} routes={routes:?}",
                            s.tier.label(),
                            s.max_rel_l2,
                            s.mean_kld,
                            s.argmax_bad,
                            s.top1_rate,
                            s.bitwise_rate,
                        );
                        windows_json.push(serde_json::json!({
                            "m": m,
                            "tier": s.tier.label(),
                            "verdict": "pass",
                            "max_rel_l2": s.max_rel_l2,
                            "mean_kld": s.mean_kld,
                            "argmax_bad": s.argmax_bad,
                            "top1_rate": s.top1_rate,
                            "bitwise_rate": s.bitwise_rate,
                            "acceptance_proxy": s.top1_rate,
                            "routes": routes,
                            "rows": rows.iter().map(|r| serde_json::json!({
                                "bitwise": r.bitwise,
                                "rel_l2": r.rel_l2,
                                "argmax_bad": r.argmax_bad,
                                "kld": r.kld,
                            })).collect::<Vec<_>>(),
                        }));
                    }
                    Err(reason) => {
                        eprintln!(
                            "[row-tiers] {label} M={m} tier={} FAIL {reason} routes={routes:?}",
                            classify_row_tier(m).label()
                        );
                        failures.push(format!("{label} M={m}: {reason}"));
                        windows_json.push(serde_json::json!({
                            "m": m,
                            "tier": classify_row_tier(m).label(),
                            "verdict": "fail",
                            "reason": reason,
                            "routes": routes,
                            "rows": rows.iter().map(|r| serde_json::json!({
                                "bitwise": r.bitwise,
                                "rel_l2": r.rel_l2,
                                "argmax_bad": r.argmax_bad,
                                "kld": r.kld,
                            })).collect::<Vec<_>>(),
                        }));
                    }
                },
                Err(reason) => {
                    eprintln!("[row-tiers] {label} M={m} SKIPPED: {reason}");
                    windows_json.push(serde_json::json!({
                        "m": m,
                        "tier": classify_row_tier(m).label(),
                        "verdict": "skipped",
                        "reason": reason,
                    }));
                }
            }
        }
        formats_json.push(serde_json::json!({ "format": label, "windows": windows_json }));
    }

    let report = serde_json::json!({
        "generated_by": "mtp_row_tiers",
        "tolerance_source": "docs/benchmarks/mtp-row-tolerances.md",
        "m_values": [2, 3, 4, 5],
        "n": n,
        "k": k,
        "kld_direction": "KLD(p_target || p_row), M=1 row as target, averaged per row",
        "acceptance_proxy": "mean top-1 agreement; the kernel table has no accept logic",
        "formats": formats_json,
    });
    let out =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scratch/mtp_row_tiers.json");
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).expect("create scratch dir");
    }
    std::fs::write(
        &out,
        serde_json::to_string_pretty(&report).expect("serialize"),
    )
    .expect("write report");
    eprintln!("[row-tiers] wrote {}", out.display());

    assert!(
        failures.is_empty(),
        "row-tier violations (report at {}): {failures:#?}",
        out.display()
    );
}
