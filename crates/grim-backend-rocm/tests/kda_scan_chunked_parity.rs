//! WI-1 (PLAN-qwen35-decode-ttft): the CHUNKED GDN scan (`v4_wy32`) gated
//! against the same f64 oracle as v2/v3, at the 27B's real KDA geometry.
//!
//! Why a separate binary: the variant is selected from the process
//! environment (`GRIM_KDA_SCAN_CHUNKED=1`). Setting that per-test inside
//! `kda_scan_parity.rs` would leak into the v2/v3 gates that share one
//! dispatch, so this file owns a process where the chunked scan is the
//! expected variant and every test here wants it.
//!
//! What this file covers, in the plan's terms:
//! — item 1: v4 vs the f64 oracle at **27B geometry** (nv=48, nk=16, d=128),
//!   with remainder chunks (T % 32 != 0) and `z` on and off;
//! — item 2: **split invariance** — the same T fed as one chunk and as
//!   several chunks with the recurrent state threaded through, which is how
//!   scheduler chunked prefill and the T>=128 switch will actually call it.
//!
//! Deliberately NOT here: the plan's T = 4056 and 32768 oracle points. The
//! reference is O(T x nv x d^2) in f64 (T=32768 is ~2.6e10 multiply-adds and
//! ~800 MB of `z` alone), so those belong to the bench (`long_ctx_bench.rs`),
//! not to a gate that has to stay cheap. The long-oracle run at T=2048 is
//! present as an opt-in `--ignored` test.
//!
//! Gated: `GRIM_GPU_TEST=1` + a real ROCm device on gfx1200/1201 (the chunked
//! scan is arch-gated; on another arch the dispatch correctly falls to v3 and
//! the "v4 actually ran" assertion below fails loudly rather than passing
//! while measuring the wrong kernel).

use grim_backend_rocm::device::device_recurrent::kda_scan_choice;
use grim_backend_rocm::{RecurrentOps, RocmDevice};
use grim_tensor::CoreTensorOps;
use grim_tensor::{DType, Shape};
use std::sync::Arc;

const EPS: f32 = 1e-6;
/// 27B: `ssm_dt_rank` (value heads), `ssm_n_group` (key heads), `ssm_d_state`.
const NV: usize = 48;
const NK: usize = 16;
const D: usize = 128;

const CONV_DIM: usize = 2 * NK * D + NV * D;

fn gpu_device() -> Option<Arc<RocmDevice>> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return None;
    }
    let _lock = grim_backend_rocm::device::util::gpu_test_lock();
    Some(Arc::new(RocmDevice::try_new(0).expect(
        "GRIM_GPU_TEST=1 is set but RocmDevice::try_new(0) failed. Failing loudly rather \
         than swallowing init failure, which would turn this gate GREEN with zero \
         assertions run.",
    )))
}

/// Serializes environment mutation across the tests in this binary.
///
/// The dispatch reads `GRIM_KDA_SCAN_CHUNKED` at every scan call, so a test
/// that wants v4 and a test that wants the v3 control cannot overlap. Each
/// test takes this for its whole body; the guard restores the chunked scan on
/// acquisition so a control run cannot leave the process in v3 for the next
/// test.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn chunked_scan_guard() -> std::sync::MutexGuard<'static, ()> {
    let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the lock above is the only writer, and every reader in this
    // binary takes it before calling into the dispatch.
    unsafe {
        std::env::set_var("GRIM_KDA_SCAN_CHUNKED", "1");
        std::env::remove_var("GRIM_KDA_SCAN_REG");
    }
    guard
}

/// Flip to the v3 control while holding the lock (used by the control gate).
fn select_v3_control() {
    unsafe {
        std::env::set_var("GRIM_KDA_SCAN_CHUNKED", "0");
    }
}

/// Assert the dispatch actually picks v4 for this shape before measuring it.
/// Without this the gate can pass while silently comparing v3 to the oracle.
fn assert_v4_selected(dev: &Arc<RocmDevice>, seq_len: usize) {
    let choice = kda_scan_choice(
        D,
        seq_len,
        NV,
        dev.gpu_arch(),
        true,
        false,
    );
    assert_eq!(
        choice.variant, "v4_wy32",
        "the chunked scan must be selected at T={seq_len} on {} (got {}); \
         measuring it against the oracle otherwise proves nothing",
        dev.gpu_arch(), choice.variant,
    );
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f32> {
    if n == 1 {
        return vec![lo as f32];
    }
    (0..n)
        .map(|i| (lo + (hi - lo) * (i as f64) / ((n - 1) as f64)) as f32)
        .collect()
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

fn upload(
    dev: &Arc<RocmDevice>,
    data: &[f32],
    shape: Shape,
) -> Box<dyn grim_tensor::BackendStorage> {
    CoreTensorOps::from_cpu(dev.as_ref(), data, &shape, DType::F32).expect("from_cpu")
}

/// A whole prefill's worth of inputs. Generated once for the full T so a
/// split run sees exactly the same per-token values as a single-chunk run —
/// otherwise "split invariance" would compare two different sequences.
struct Inputs {
    conv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    z: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    norm_w: Vec<f32>,
    seed: Vec<f32>,
}

fn make_inputs(seq_len: usize) -> Inputs {
    let mut conv = Vec::with_capacity(seq_len * CONV_DIM);
    let mut alpha = Vec::with_capacity(seq_len * NV);
    let mut beta = Vec::with_capacity(seq_len * NV);
    let mut z = Vec::with_capacity(seq_len * NV * D);
    for t in 0..seq_len {
        // Each token carries its own stream (as the v3 gate does): a scan that
        // reorders or resets the recurrence diverges on the first mismatch.
        // Only `conv` and `z` vary with t — see `ssm_a` below for why alpha
        // must not drift upward.
        let s = t as f64;
        conv.extend(linspace(CONV_DIM, -1.5 + 0.3 * s, 2.0 - 0.4 * s));
        alpha.extend(linspace(NV, -0.8, 0.2));
        beta.extend(linspace(NV, -1.0, 1.0));
        z.extend(linspace(NV * D, -0.7 + 0.05 * s, 0.7));
    }
    Inputs {
        conv,
        alpha,
        beta,
        z,
        dt_bias: linspace(NV, -0.5, 0.5),
        // NEGATIVE, as in the checkpoint: the gate is
        // `softplus(alpha + dt_bias) * ssm_a`, so a positive `ssm_a` multiplies
        // the state by e^(+|gate|) every step. The existing v3 gate at this
        // geometry only survives its positive `ssm_a` because it runs T=5; at
        // T=128 the same numbers overflow f32 to inf and then NaN. A negative
        // `ssm_a` makes the recurrence contract, which is what the real model
        // does and what makes a long-sequence comparison mean anything.
        ssm_a: linspace(NV, -1.2, -0.4),
        norm_w: linspace(D, 0.8, 1.2),
        // Non-zero seed: with a zero state the decayed key dot and the carried
        // state are indistinguishable, so a stale-state variant survives.
        seed: linspace(NV * D * D, -0.3, 0.3),
    }
}

/// Run `inp[t0..t1]` as one scan call, threading `state` (host f32, layout
/// `[nv, d, d]`) in and out. Returns the chunk's output rows `[t, nv*d]`.
fn run_chunk(
    dev: &Arc<RocmDevice>,
    inp: &Inputs,
    t0: usize,
    t1: usize,
    state: &mut [f32],
    with_z: bool,
) -> Vec<f32> {
    let t = t1 - t0;
    assert!(t > 0, "empty chunk");

    let conv = &inp.conv[t0 * CONV_DIM..t1 * CONV_DIM];
    let alpha = &inp.alpha[t0 * NV..t1 * NV];
    let beta = &inp.beta[t0 * NV..t1 * NV];
    let z = &inp.z[t0 * NV * D..t1 * NV * D];

    let state_buf = upload(dev, state, Shape::new(vec![NV, D, D]));
    let z_buf = if with_z {
        Some(upload(dev, z, Shape::new(vec![t, NV * D])))
    } else {
        None
    };

    let (out, handle) = dev
        .kda_gated_delta_rule_scan(
            upload(dev, conv, Shape::new(vec![t, CONV_DIM])).as_ref(),
            upload(dev, alpha, Shape::new(vec![t, NV])).as_ref(),
            upload(dev, beta, Shape::new(vec![t, NV])).as_ref(),
            upload(dev, &inp.dt_bias, Shape::new(vec![NV])).as_ref(),
            upload(dev, &inp.ssm_a, Shape::new(vec![NV])).as_ref(),
            upload(dev, &inp.norm_w, Shape::new(vec![D])).as_ref(),
            z_buf.as_ref().map(|b| b.as_ref()),
            state_buf.as_ref(),
            t,
            NV,
            NK,
            D,
            EPS,
            &Shape::new(vec![t, NV * D]),
        )
        .expect("kda_gated_delta_rule_scan");
    handle.synchronize().expect("sync");

    let out_vec = out.to_cpu_vec_f32().expect("read output");
    assert_eq!(out_vec.len(), t * NV * D, "output must be [t, nv*d]");
    // The scan advances the state in place; a split run is only meaningful if
    // that write-back actually happened.
    let st = state_buf.to_cpu_vec_f32().expect("read state");
    assert_eq!(st.len(), NV * D * D, "state must be [nv, d, d]");
    state.copy_from_slice(&st);
    out_vec
}

/// Run the whole sequence as the given chunk split.
fn run_split(
    dev: &Arc<RocmDevice>,
    inp: &Inputs,
    split: &[usize],
    with_z: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut state = inp.seed.clone();
    let mut out = Vec::new();
    let mut at = 0usize;
    for &len in split {
        out.extend(run_chunk(dev, inp, at, at + len, &mut state, with_z));
        at += len;
    }
    assert_eq!(at, split.iter().sum::<usize>());
    (out, state)
}

/// f64 reference for the whole sequence, threading the state.
fn oracle(inp: &Inputs, seq_len: usize, with_z: bool) -> (Vec<f64>, Vec<f64>) {
    let mut state: Vec<f64> = inp.seed.iter().map(|&v| v as f64).collect();
    let mut out = vec![0.0f64; seq_len * NV * D];
    for t in 0..seq_len {
        let row = &inp.conv[t * CONV_DIM..(t + 1) * CONV_DIM];
        let z_row = &inp.z[t * NV * D..(t + 1) * NV * D];
        for h in 0..NV {
            let mut acc = vec![0.0f64; D];
            reference_step_head(
                row,
                inp.alpha[t * NV + h],
                inp.beta[t * NV + h],
                h,
                &inp.dt_bias,
                &inp.ssm_a,
                &inp.norm_w,
                if with_z { Some(z_row) } else { None },
                &mut state,
                &mut acc,
            );
            let base = t * NV * D + h * D;
            out[base..base + D].copy_from_slice(&acc);
        }
    }
    (out, state)
}

/// Worst relative error of `got` against the f64 reference, with the same
/// small-denominator floor the v3 gate uses.
fn worst_rel(got: &[f32], want: &[f64]) -> f32 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        let rel = ((*g as f64 - w) / w.abs().max(1e-3)) as f32;
        if rel.abs() > worst {
            worst = rel.abs();
        }
    }
    worst
}

/// Per-head reference step, from the published update (ICLR 2025 Eq. 10),
/// identical to `kda_scan_parity.rs` so both gates mean the same thing.
#[allow(clippy::too_many_arguments)]
fn reference_step_head(
    conv: &[f32],
    alpha: f32,
    beta: f32,
    h: usize,
    dt_bias: &[f32],
    ssm_a: &[f32],
    norm_w: &[f32],
    z: Option<&[f32]>,
    state: &mut [f64],
    acc_out: &mut [f64],
) {
    let conv: Vec<f64> = conv
        .iter()
        .map(|&x| {
            let x = x as f64;
            x / (1.0 + (-x).exp())
        })
        .collect();
    let key_dim = NK * D;
    let eps = EPS as f64;
    let l2 = |v: &[f64]| {
        let ss: f64 = v.iter().map(|x| x * x).sum();
        let den = (ss + eps).sqrt();
        if den <= 0.0 {
            v.to_vec()
        } else {
            v.iter().map(|x| x / den).collect()
        }
    };
    let gate = softplus(alpha as f64 + dt_bias[h] as f64) * ssm_a[h] as f64;
    let beta_val = 1.0 / (1.0 + (-(beta as f64)).exp());
    let decay = gate.exp();
    let q_raw: Vec<f64> = conv[(h % NK) * D..(h % NK) * D + D]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let k_raw: Vec<f64> = conv[key_dim + (h % NK) * D..key_dim + (h % NK) * D + D]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let qv: Vec<f64> = conv[2 * key_dim + h * D..2 * key_dim + h * D + D]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let k_l2 = l2(&k_raw);
    let q_l2 = l2(&q_raw);
    let head = &mut state[h * D * D..(h + 1) * D * D];
    let mut acc = vec![0.0f64; D];
    for j in 0..D {
        let row = &mut head[j * D..(j + 1) * D];
        let pred: f64 = k_l2
            .iter()
            .zip(row.iter())
            .map(|(k, s)| k * (decay * s))
            .sum();
        let delta = beta_val * (qv[j] - pred);
        for i in 0..D {
            row[i] = decay * row[i] + k_l2[i] * delta;
            acc[j] += q_l2[i] * row[i];
        }
        acc[j] *= 1.0 / (D as f64).sqrt();
    }
    let ss: f64 = acc.iter().map(|a| a * a).sum();
    let inv = 1.0 / (ss / D as f64 + eps).sqrt();
    for i in 0..D {
        let g = match z {
            Some(zz) => {
                let zv = zz[h * D + i] as f64;
                zv / (1.0 + (-zv).exp())
            }
            None => 1.0,
        };
        acc_out[i] = acc[i] * inv * norm_w[i] as f64 * g;
    }
}

/// Item 1: the chunked scan must match the f64 oracle at the 27B geometry,
/// including the T values that are NOT a multiple of the 32-token WY chunk
/// (129, 159, 161), with the output gate on and off.
///
/// The remainder path is the one that matters in production: the long-context
/// profile prefills in 512-token chunks, so the tail of every prompt is a
/// remainder chunk feeding a state that decode then seeds from.
#[test]
fn chunked_scan_matches_f64_oracle_at_27b_geometry() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };

    for &t in &[128usize, 129, 159, 161] {
        assert_v4_selected(&dev, t);
        let inp = make_inputs(t);
        for with_z in [true, false] {
            let mut state = inp.seed.clone();
            let got = run_chunk(&dev, &inp, 0, t, &mut state, with_z);
            let (want, want_state) = oracle(&inp, t, with_z);

            // Assert on NORMS, not on elementwise-relative. v4 stores the
            // W/Q operands and the state view in F16 — that is the kernel's
            // design — so an output element whose true value is below ~1e-3
            // carries ~50% relative error no matter how correct the kernel is.
            // Measured: one such element sits at 5.029e-1 at every T while the
            // norm error is 4e-5 and cos is 1.0. The elementwise figure is
            // printed, not asserted (see the file header).
            let out_l2 = rel_l2(&got, &want);
            let out_cos = cosine(&got, &want);
            let elem = worst_rel(&got, &want);
            eprintln!(
                "[kda-scan-v4] T={t} z={with_z}: out rel_L2 {out_l2:.3e} cos {out_cos:.8} \
                 | elem-worst {elem:.3e} (diagnostic, floors on near-zero elements)"
            );
            // Measured F16 floor: 4.1e-5 (z on) / 2.7e-4 (z off). The bar is
            // 1e-3 so the z-off mode has 3.6x headroom; the bar that actually
            // discriminates a defect is the STATE one below, because the state
            // is z-independent (mutation test, see the state assertion).
            assert!(
                out_l2 <= 1e-3,
                "v4_wy32 diverges from the f64 oracle at T={t} (z={with_z}): \
                 output rel_L2 {out_l2:.3e} > 1e-3 (F16 floor measures 4.1e-5 z-on / 2.7e-4 z-off)."
            );
            assert!(
                out_cos >= 0.99999,
                "v4_wy32 output direction is wrong at T={t} (z={with_z}): cos {out_cos:.8}"
            );

            // The carried state is what decode seeds from: gate it separately
            // so a correct output over a wrong state cannot pass.
            let state_l2 = rel_l2(&state, &want_state);
            let state_cos = cosine(&state, &want_state);
            eprintln!(
                "[kda-scan-v4] T={t} z={with_z}: state rel_L2 {state_l2:.3e} cos {state_cos:.8}"
            );
            // 6e-4 = 2.8x the measured F16 floor (2.15e-4). Calibrated by
            // MUTATION, not taste: changing `kh_off` from `(h % num_k)*128` to
            // `(h / num_k)*128` in the kernel moves this to 9.9e-4 (z on AND
            // off, since the state is z-independent) and must fail.
            assert!(
                state_l2 <= 6e-4,
                "v4_wy32 advanced the state wrongly at T={t} (z={with_z}): \
                 state rel_L2 {state_l2:.3e} > 6e-4 (F16 view measures 2.15e-4; \
                 a wrong key-head pairing measures 9.9e-4)"
            );
            assert!(state_cos >= 0.99999, "state cos {state_cos:.8} at T={t}");
        }
    }
}

/// Item 2: split invariance. The same 300 tokens fed as one call or as
/// several calls with the state threaded through must agree.
///
/// Tolerance is 2e-3, not 1e-3, and the reason is a real property of the
/// system, not slack: a split containing a chunk below 128 (`127 + 173`) runs
/// **v3** for that chunk and **v4** for the rest, so this compares two
/// kernels' summation orders. The plan's T6 makes that mixing the default
/// case under chunked prefill, which is exactly why it is gated here.
#[test]
fn chunked_scan_is_split_invariant_at_27b_geometry() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };

    let total = 300usize;
    let inp = make_inputs(total);
    let (base_out, base_state) = run_split(&dev, &inp, &[total], true);

    for split in [&[100usize, 200][..], &[128, 172][..], &[127, 173][..]] {
        let (out, state) = run_split(&dev, &inp, split, true);
        assert_eq!(out.len(), base_out.len());

        // Same metric rule as the oracle test: norms, because a split that
        // mixes v3 (F32) with v4 (F16 operands) floors near-zero elements.
        let base64: Vec<f64> = base_out.iter().map(|&v| v as f64).collect();
        let state64: Vec<f64> = base_state.iter().map(|&v| v as f64).collect();
        let worst = rel_l2(&out, &base64) as f32;
        let state_worst = rel_l2(&state, &state64) as f32;
        eprintln!(
            "[kda-scan-v4] split {split:?}: out rel_L2 {worst:.3e}, state rel_L2 {state_worst:.3e}"
        );
        assert!(
            worst <= 2e-3 && state_worst <= 2e-3,
            "split {split:?} does not agree with one 300-token call: \
             out {worst:.3e}, state {state_worst:.3e} (tolerance 2e-3). Chunked \
             prefill mixes v3/v4 inside one prompt; if the split changes the \
             answer, the state decode seeds from depends on scheduling."
        );
    }
}

/// Opt-in long oracle run (T=2048). The reference is O(T x nv x d^2) in f64,
/// so this takes minutes in a debug build; it is here for the first time the
/// default is about to flip, not for every CI pass.
#[test]
#[ignore = "long: f64 oracle at T=2048 (run with --ignored before flipping the default)"]
fn chunked_scan_matches_oracle_over_a_long_sequence() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };

    let t = 2048usize;
    assert_v4_selected(&dev, t);
    let inp = make_inputs(t);
    let mut state = inp.seed.clone();
    let got = run_chunk(&dev, &inp, 0, t, &mut state, true);
    let (want, want_state) = oracle(&inp, t, true);

    let out_l2 = rel_l2(&got, &want);
    let state_l2 = rel_l2(&state, &want_state);
    eprintln!(
        "[kda-scan-v4] T={t}: out rel_L2 {out_l2:.3e} cos {:.8} | state rel_L2 {state_l2:.3e}",
        cosine(&got, &want)
    );
    assert!(out_l2 <= 1e-3, "v4 drifts over 2048 tokens: out rel_L2 {out_l2:.3e}");
    assert!(state_l2 <= 6e-4, "v4 drifts the state over 2048: {state_l2:.3e}");
}

/// Diagnostic gate that pins the failure to a kernel rather than to the
/// harness: the SAME generated inputs and the SAME oracle, but with the
/// chunked scan off so the dispatch picks `v3_reg128`.
///
/// If this passes while the v4 test fails, the disagreement is v4's, not the
/// generator's or the reference's. That distinction is the whole reason the
/// v3 gate used T=5 at this geometry: nothing had ever compared either kernel
/// to the oracle at a real prefill length.
#[test]
fn v3_reference_kernel_matches_oracle_at_the_same_inputs() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };
    select_v3_control();
    let t = 128usize;
    let choice = kda_scan_choice(D, t, NV, dev.gpu_arch(), false, false);
    assert_eq!(choice.variant, "v3_reg128", "control must run v3");

    let inp = make_inputs(t);
    let mut state = inp.seed.clone();
    let got = run_chunk(&dev, &inp, 0, t, &mut state, true);
    let (want, want_state) = oracle(&inp, t, true);
    let worst = worst_rel(&got, &want);
    let got_state: Vec<f32> = state.clone();
    let state_worst = worst_rel(&got_state, &want_state);
    eprintln!("[kda-scan-v3] T={t}: worst out rel {worst:.3e}, state {state_worst:.3e}");
    assert!(worst < 1e-3, "v3 control diverges from the oracle: {worst:.3e}");
    assert!(state_worst < 1e-3, "v3 control drifts the state: {state_worst:.3e}");
}

/// f64 reference norms for a mixed-precision kernel.
fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = *g as f64 - w;
        num += d * d;
        den += w * w;
    }
    (num / den.max(1e-30)).sqrt()
}

fn cosine(got: &[f32], want: &[f64]) -> f64 {
    let mut dot = 0.0f64;
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let g = *g as f64;
        dot += g * w;
        a += g * g;
        b += w * w;
    }
    dot / ((a * b).sqrt().max(1e-30))
}

/// Localization probe (WI-1 report aid): elementwise worst-relative vs
/// norm-relative, so F16 operand rounding (which floors near-zero elements)
/// can be told apart from a structural defect.
#[test]
#[ignore = "diagnostic print, no assertions"]
fn v4_error_localization() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };
    for t in [128usize, 129, 161, 300] {
        let inp = make_inputs(t);
        let mut state = inp.seed.clone();
        let got = run_chunk(&dev, &inp, 0, t, &mut state, true);
        let (want, want_state) = oracle(&inp, t, true);
        eprintln!(
            "[v4-norm] T={t}: out rel_L2 {:.3e} cos {:.8} | state rel_L2 {:.3e} cos {:.8} | elem-worst {:.3e}",
            rel_l2(&got, &want),
            cosine(&got, &want),
            rel_l2(&state, &want_state),
            cosine(&state, &want_state),
            worst_rel(&got, &want),
        );
    }
}

/// The MTP verify window runs T=2 through the SCAN kernel, while a sequential
/// decode step runs the BATCHED step kernel. This compares them head to head at
/// the 27B's geometry, on the same token, from the same state — the comparison
/// nothing had made, and the one the MTP losslessness failure turns on.
///
/// At T=2 the scan dispatch takes `v2` (below both the 16-row v3 gate and the
/// 128-row chunked gate), so "same math, different kernel" is the whole claim.
#[test]
fn scan_two_tokens_agrees_with_one_batched_step() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };
    let t = 2usize;
    let inp = make_inputs(t);

    // Arm A: the verify shape — one scan call over two tokens.
    let mut state_scan = inp.seed.clone();
    let scan_out = run_chunk(&dev, &inp, 0, t, &mut state_scan, true);
    let scan_row0 = &scan_out[0..NV * D];

    // Arm B: the decode shape — one batched step, same token, same seed state.
    let state_buf = upload(&dev, &inp.seed, Shape::new(vec![NV, D, D]));
    let z_row = upload(&dev, &inp.z[0..NV * D], Shape::new(vec![1, NV * D]));
    let (step_out, h) = dev
        .kda_gated_delta_rule_batched(
            upload(&dev, &inp.conv[0..CONV_DIM], Shape::new(vec![1, CONV_DIM])).as_ref(),
            upload(&dev, &inp.alpha[0..NV], Shape::new(vec![1, NV])).as_ref(),
            upload(&dev, &inp.beta[0..NV], Shape::new(vec![1, NV])).as_ref(),
            upload(&dev, &inp.dt_bias, Shape::new(vec![NV])).as_ref(),
            upload(&dev, &inp.ssm_a, Shape::new(vec![NV])).as_ref(),
            upload(&dev, &inp.norm_w, Shape::new(vec![D])).as_ref(),
            Some(z_row.as_ref()),
            state_buf.as_ref(),
            NV,
            NK,
            D,
            EPS,
            &Shape::new(vec![1, NV * D]),
        )
        .expect("batched step");
    h.synchronize().expect("sync");
    let step_row0 = step_out.to_cpu_vec_f32().expect("read");

    // Both against the f64 oracle, and against each other.
    let (want, _) = oracle(&inp, t, true);
    let want0 = &want[0..NV * D];
    let scan_l2 = rel_l2(scan_row0, want0);
    let step_l2 = rel_l2(&step_row0, want0);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in scan_row0.iter().zip(step_row0.iter()) {
        let d = *a as f64 - *b as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
    }
    let cross = (num / den.max(1e-30)).sqrt();
    let flip = {
        let am = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv { (i, x) } else { (bi, bv) }
                })
                .0
        };
        am(scan_row0) != am(&step_row0)
    };
    eprintln!(
        "[scan-vs-step] T=2 first row: scan rel_L2 {scan_l2:.3e} | batched step rel_L2 {step_l2:.3e} \
         | scan-vs-step {cross:.3e} | argmax flips: {flip}"
    );
    assert!(
        cross < 1e-3,
        "the verify shape (scan, T=2) and the decode shape (batched, T=1) disagree by {cross:.3e} \
         on the same token; scan={scan_l2:.3e} step={step_l2:.3e} vs the f64 oracle"
    );
}

/// WI-2c acceptance gate (PLAN-qwen35-decode-ttft): the verify window must be
/// **bitwise** identical to sequential decode, not merely close.
///
/// Acceptance gate for WI-2c's `grim_kda_step_window`: one launch running the
/// decode kernel's own cores token-serially must be bit-identical to sequential
/// decode steps. The old scan-based window differed in ~8573/12288 elements
/// (max |diff| 4.8e-7), which is enough to flip greedy argmaxes.
#[test]
fn wi2c_verify_window_is_bitwise_identical_to_sequential_decode() {
    let _env = chunked_scan_guard();
    let Some(dev) = gpu_device() else { return };
    for t in [2usize, 3, 4] {
        let inp = make_inputs(t);
        // Window arm: ONE launch over t tokens, using the decode cores.
        let state_win = inp.seed.clone();
        let state_win_buf = upload(&dev, &state_win, Shape::new(vec![NV, D, D]));
        let acc = dev.zeros(&Shape::new(vec![NV * D]), DType::F32).expect("acc scratch");
        let out_win = dev.zeros(&Shape::new(vec![t, NV * D]), DType::F32).expect("window out");
        dev.kda_step_window_into(
            upload(&dev, &inp.conv[..t * CONV_DIM], Shape::new(vec![t, CONV_DIM])).as_ref(),
            upload(&dev, &inp.alpha[..t * NV], Shape::new(vec![t, NV])).as_ref(),
            upload(&dev, &inp.beta[..t * NV], Shape::new(vec![t, NV])).as_ref(),
            upload(&dev, &inp.dt_bias, Shape::new(vec![NV])).as_ref(),
            upload(&dev, &inp.ssm_a, Shape::new(vec![NV])).as_ref(),
            upload(&dev, &inp.norm_w, Shape::new(vec![D])).as_ref(),
            Some(upload(&dev, &inp.z[..t * NV * D], Shape::new(vec![t, NV * D])).as_ref()),
            state_win_buf.as_ref(),
            acc.as_ref(),
            out_win.as_ref(),
            t, NV, NK, D, EPS,
        ).expect("kda_step_window_into");
        dev.synchronize();
        let win_out = out_win.to_cpu_vec_f32().expect("read window out");

        // Sequential arm: one batched step per token, state threaded.
        let mut state_seq = inp.seed.clone();
        let mut seq_out: Vec<f32> = Vec::with_capacity(t * NV * D);
        for tok in 0..t {
            let state_buf = upload(&dev, &state_seq, Shape::new(vec![NV, D, D]));
            let z_row = upload(&dev, &inp.z[tok * NV * D..(tok + 1) * NV * D],
                               Shape::new(vec![1, NV * D]));
            let (out, h) = dev
                .kda_gated_delta_rule_batched(
                    upload(&dev, &inp.conv[tok * CONV_DIM..(tok + 1) * CONV_DIM],
                           Shape::new(vec![1, CONV_DIM])).as_ref(),
                    upload(&dev, &inp.alpha[tok * NV..(tok + 1) * NV], Shape::new(vec![1, NV])).as_ref(),
                    upload(&dev, &inp.beta[tok * NV..(tok + 1) * NV], Shape::new(vec![1, NV])).as_ref(),
                    upload(&dev, &inp.dt_bias, Shape::new(vec![NV])).as_ref(),
                    upload(&dev, &inp.ssm_a, Shape::new(vec![NV])).as_ref(),
                    upload(&dev, &inp.norm_w, Shape::new(vec![D])).as_ref(),
                    Some(z_row.as_ref()),
                    state_buf.as_ref(),
                    NV, NK, D, EPS,
                    &Shape::new(vec![1, NV * D]),
                )
                .expect("batched step");
            h.synchronize().expect("sync");
            seq_out.extend(out.to_cpu_vec_f32().expect("read"));
            state_seq.copy_from_slice(&state_buf.to_cpu_vec_f32().expect("state"));
        }

        let diff_bits = win_out.iter().zip(seq_out.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let max_abs = win_out.iter().zip(seq_out.iter())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!(
            "[wi2c] T={t}: differing elements {diff_bits}/{} (max |diff| {max_abs:.3e})",
            win_out.len()
        );
        assert_eq!(
            diff_bits, 0,
            "WI-2c: the verify window is not bitwise identical to sequential decode at T={t}: \
             {diff_bits}/{} elements differ (max |diff| {max_abs:.3e})",
            win_out.len()
        );
    }
}
