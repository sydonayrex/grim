//! Device sampling transforms for the M-row speculative verify chain.
//!
//! `grim_spec_transform_probs` mirrors the host chain of
//! `grim_core::sampler::logits_to_probs_with_params` (repeat penalty ->
//! temperature -> top-k -> softmax -> top-p, or the min-p pipeline with
//! temperature applied last) per verify row; `grim_spec_greedy_accept_penalized`
//! mirrors the host `greedy_accept_penalized` (penalty before argmax) so the
//! device verify route can serve non-identity sampling instead of demanding
//! `verify_transform_is_identity`.
//!
//! Determinism contract: fixed 256-thread (transform) / 32-thread (accept)
//! workgroups, fixed-stride shared-memory tree or serial-scan reductions, no
//! atomics in the numeric path -> run-to-run deterministic and independent of
//! the row width. Documented non-bitwise tolerance vs the host reference:
//! transformed probabilities match within fp32 reassociation of the
//! reduction trees plus expf/powf ulps (measured max, asserted <= 5e-6
//! absolute; the report lands in scratch/spec_sampling_report.txt).
//! Token-level decisions (argmax, accept count, emitted ids) are asserted
//! EXACTLY; the test logits are drawn from a 0.25-spaced grid so distinct
//! candidates sit far above the ulp tolerance while exact ties exercise the
//! lowest-index tie rule on both sides.
//!
//! CPU half (always on): mutation-proof unit tests for the pure geometry
//! helpers (sortable key mapping, first-occurrence dedup, tie-rank rule).
//! GPU half: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
//! --test spec_sampling_transforms` (pins GPU0 via require_gpu_device, the
//! repo's standard hip build). Dumps go to gitignored scratch/, never /tmp.

use grim_backend_rocm::device::device_serve::PackedAccept;
use grim_backend_rocm::device::spec_greedy::{
    SpecVerifyTransformParams, dedup_first_occurrence, launch_spec_greedy_accept_penalized,
    launch_spec_probs_argmax, launch_spec_verify_transform, spec_f32_sortable_key,
};
use grim_backend_rocm::device::util::{as_rocm, require_gpu_device};
use grim_backend_rocm::{CoreTensorOps, RocmDevice, Shape};
use grim_core::sampler::{SamplingParams, logits_to_probs_with_params};
use grim_tensor::DType;
use grim_tensor::backend::BackendStorage;

// ── CPU: pure geometry helpers (mutation-proof) ────────────────────────────

#[test]
fn sortable_key_is_order_preserving_and_invertible() {
    // Decode rule: a set high bit means a non-negative float whose bits are
    // the key itself; a clear high bit means a negative float whose bits are
    // the complement. Invertible on every finite/infinite input.
    for &f in &[
        0.0f32,
        -1.5,
        1.5,
        -1e-30,
        7.25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN,
        f32::MAX,
        -0.0f32,
    ] {
        let key = spec_f32_sortable_key(f);
        // Decode: high bit set -> non-negative float, bits are key & 0x7FFFFFFF;
        // high bit clear -> negative float, bits are the complement.
        let bits = if key & 0x8000_0000 != 0 {
            key & 0x7FFF_FFFF
        } else {
            !key
        };
        assert_eq!(bits, f.to_bits(), "key decode failed for {f}");
    }
    // Mutations: flipping the sign branch or the masks breaks one of these.
    assert_eq!(spec_f32_sortable_key(0.0f32), 0x8000_0000);
    assert_eq!(spec_f32_sortable_key(-1.0f32), !(-1.0f32).to_bits());
    assert_eq!(
        spec_f32_sortable_key(f32::NEG_INFINITY),
        !f32::NEG_INFINITY.to_bits()
    );
    assert_eq!(spec_f32_sortable_key(f32::INFINITY), 0xFF80_0000);
}

#[test]
fn sortable_key_order_matches_host_float_order() {
    // Sampled finite values across magnitudes + the infinities. -0.0 is
    // canonicalized to +0.0 first (as the kernel loader does) because the
    // host's partial_cmp treats them as equal.
    let mut vals: Vec<f32> = Vec::new();
    for i in 0..200u32 {
        let bits = i.wrapping_mul(0x9E3779B9) & 0x7FFF_FFFF;
        let v = f32::from_bits(bits);
        if v.is_nan() {
            continue; // NaN is excluded from the device domain (masked to -inf)
        }
        vals.push(v);
        vals.push(-v);
    }
    vals.push(f32::NEG_INFINITY);
    vals.push(f32::INFINITY);
    vals.push(0.0);
    // Canonicalize -0.0 -> +0.0 (the kernel loader does the same).
    for v in vals.iter_mut() {
        if *v == 0.0 {
            *v = 0.0;
        }
    }
    let mut sorted = vals.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap()); // host ordering
    let mut keyed = vals.clone();
    keyed.sort_by_key(|&f| spec_f32_sortable_key(f));
    for (a, b) in sorted.iter().zip(keyed.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "key order diverged from host order at {a} vs {b}"
        );
    }
    // -0.0 canonicalized must tie with +0.0 under the key as well.
    assert_eq!(
        spec_f32_sortable_key(0.0),
        spec_f32_sortable_key(0.0f32 * -1.0 + 0.0)
    );
}

#[test]
fn dedup_first_occurrence_keeps_first_only() {
    // Mutations: dedup-by-last, dedup-disabled or sort-based dedup all break
    // these pins (order matters only for reproducibility, membership for the
    // penalty).
    assert_eq!(dedup_first_occurrence(&[]), Vec::<u32>::new());
    assert_eq!(dedup_first_occurrence(&[7]), vec![7]);
    assert_eq!(dedup_first_occurrence(&[7, 7, 7]), vec![7]);
    assert_eq!(dedup_first_occurrence(&[3, 9, 3, 1, 9]), vec![3, 9, 1]);
    assert_eq!(
        dedup_first_occurrence(&[u32::MAX, 5, u32::MAX]),
        vec![u32::MAX, 5]
    );
}

/// The host tie-rank rule the kernel's top-k/top-p masks must reproduce:
/// stable-descending rank = #{greater} + #{equal with lower index}.
#[test]
fn tie_rank_rule_matches_stable_descending_order() {
    fn stable_rank(values: &[f32], i: usize) -> usize {
        let v = values[i];
        let mut rank = 0;
        for (j, &x) in values.iter().enumerate() {
            if x > v || (x == v && j < i) {
                rank += 1;
            }
        }
        rank
    }
    // Mutation probe: derive the top-k keep set from ranks and compare with a
    // reference stable sort for tie-heavy rows.
    let rows: Vec<Vec<f32>> = vec![
        vec![0.0, 9.0, 0.0, 9.0, 1.0],    // tie at the top
        vec![1.0; 8],                     // all tie
        vec![-1.0, -1.0, 3.0, -1.0, 3.0], // ties below the max
        vec![5.0, -0.0, 0.0, 5.0],        // zeros tie
    ];
    for row in &rows {
        let n = row.len();
        for k in 1..=n {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
            let ref_keep: std::collections::HashSet<usize> =
                order.iter().take(k).copied().collect();
            let rank_keep: std::collections::HashSet<usize> =
                (0..n).filter(|&i| stable_rank(row, i) < k).collect();
            assert_eq!(ref_keep, rank_keep, "k={k} row={row:?}");
        }
    }
}

// ── Host oracles ───────────────────────────────────────────────────────────

/// splitmix64 - deterministic, dependency-free.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn unit(&mut self) -> f32 {
        // uniform in (0, 1)
        (((self.next_u64() >> 40) as f32) + 0.5) / 16777216.0
    }
}

/// Logits on a 0.25-spaced grid in [-2, 2]: exact ties are frequent, distinct
/// values are ~28% apart after exp, far above the documented ulp tolerance.
fn grid_row(rng: &mut Rng, vocab: usize) -> Vec<f32> {
    (0..vocab)
        .map(|_| ((rng.below(17)) as f32) * 0.25 - 2.0)
        .collect()
}

fn host_params(t: f32, top_k: u32, top_p: f32, rp: f32, min_p: f32) -> SamplingParams {
    SamplingParams {
        temperature: t,
        top_p,
        top_k,
        repeat_penalty: rp,
        min_p,
        ..SamplingParams::default()
    }
}

/// Host argmax, lowest index on ties, NaN never selected (strict > from -inf).
fn host_argmax(row: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (j, &x) in row.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = j;
        }
    }
    bi
}

/// Host modified-rejection oracle over the transformed rows, mirroring the
/// rejection sampler body (uniform compare, residual max(0,p-q), bonus from
/// the last row).
fn host_rejection_oracle(
    target: &[Vec<f32>],  // [ndt + 1][vocab]
    draft_q: &[Vec<f32>], // [ndt][vocab]
    draft_tokens: &[u32],
    uniforms: &[f32],
) -> Vec<u32> {
    let ndt = draft_tokens.len();
    let mut emitted = Vec::new();
    for k in 0..ndt {
        let tok = draft_tokens[k] as usize;
        let p = target[k][tok];
        let q = draft_q[k][tok];
        let accept_prob = if q > 0.0 { 1.0f32.min(p / q) } else { 1.0 };
        if uniforms[k] <= accept_prob {
            emitted.push(draft_tokens[k]);
            continue;
        }
        // Residual distribution max(0, P - Q).
        let mut cum = 0.0f32;
        let mut pick = 0usize;
        let sample_r = uniforms[ndt] * {
            let mut s = 0.0f32;
            for v in 0..target[k].len() {
                s += (target[k][v] - draft_q[k][v]).max(0.0);
            }
            if s > 0.0 { s } else { 1.0 }
        };
        for v in 0..target[k].len() {
            cum += (target[k][v] - draft_q[k][v]).max(0.0);
            if cum >= sample_r {
                pick = v;
                break;
            }
        }
        emitted.push(pick as u32);
        return emitted;
    }
    // Bonus token from the last target row.
    let mut cum = 0.0f32;
    let mut pick = 0usize;
    for (v, &p) in target[ndt].iter().enumerate() {
        cum += p;
        if cum >= uniforms[ndt] {
            pick = v;
            break;
        }
    }
    emitted.push(pick as u32);
    emitted
}

fn gpu_device() -> Option<RocmDevice> {
    require_gpu_device()
}

/// Upload f32 data; keep the returned Box alive as long as the downcast
/// `&RocmStorage` (via `as_rocm(box.as_ref())`) is used.
fn upload_f32(dev: &RocmDevice, data: &[f32]) -> Box<dyn grim_tensor::backend::BackendStorage> {
    dev.from_cpu(data, &Shape::new(vec![data.len().max(1)]), DType::F32)
        .expect("upload f32")
}

/// Upload u32 words (bit-packed through f32, the repo's storage convention).
fn upload_u32(dev: &RocmDevice, data: &[u32]) -> Box<dyn grim_tensor::backend::BackendStorage> {
    let as_f32: Vec<f32> = data.iter().map(|&w| f32::from_bits(w)).collect();
    dev.from_cpu(&as_f32, &Shape::new(vec![data.len().max(1)]), DType::F32)
        .expect("upload u32")
}

// ── GPU: full transform matrix, device vs host reference ──────────────────

#[test]
fn device_transform_matches_host_over_matrix() {
    let Some(dev) = gpu_device() else {
        return;
    };
    let temps = [0.5f32, 0.7, 1.0];
    let top_ks = [0u32, 50];
    let top_ps = [1.0f32, 0.9];
    let rps = [1.0f32, 1.1];
    let min_ps = [0.0f32, 0.05];
    let widths = [1usize, 2, 4, 7];
    let vocab = 512usize;

    let mut max_diff_overall = 0.0f32;
    let mut cases = 0usize;
    let mut argmax_checks = 0usize;
    let mut point_mass_checks = 0usize;
    let mut rng = Rng::new(20261223);

    for &t in &temps {
        for &k in &top_ks {
            for &p in &top_ps {
                for &rp in &rps {
                    for &mp in &min_ps {
                        for &width in &widths {
                            let rows = width;
                            let ndt = width - 1;
                            for case in 0..2 {
                                // Random history + drafts; row i history =
                                // generated + [base] + drafts[..i] (the
                                // sampler's verify_row_history rule).
                                let gen_len = rng.below(6);
                                let generated: Vec<u32> =
                                    (0..gen_len).map(|_| rng.below(vocab) as u32).collect();
                                let base_tok = rng.below(vocab) as u32;
                                let target_logits: Vec<Vec<f32>> =
                                    (0..rows).map(|_| grid_row(&mut rng, vocab)).collect();
                                let draft_logits: Vec<Vec<f32>> = (0..width.saturating_sub(1))
                                    .map(|_| grid_row(&mut rng, vocab))
                                    .collect();
                                let mut drafts = Vec::new();
                                for d in draft_logits.iter() {
                                    let am = host_argmax(d) as u32;
                                    drafts.push(if rng.below(10) < 6 {
                                        am
                                    } else {
                                        rng.below(vocab) as u32
                                    });
                                }
                                let row_hist: Vec<Vec<u32>> = (0..rows)
                                    .map(|i| {
                                        let mut h = generated.clone();
                                        h.push(base_tok);
                                        for d in drafts.iter().take(i) {
                                            h.push(*d);
                                        }
                                        h
                                    })
                                    .collect();
                                let hist_refs: Vec<&[u32]> =
                                    row_hist.iter().map(|h| h.as_slice()).collect();

                                // Flatten the target window (+ poisoned rows
                                // before the window to catch offset bugs).
                                let row_off = if case == 1 { 2 } else { 0 };
                                let mut flat = vec![1000.0f32; row_off * vocab];
                                for r in &target_logits {
                                    flat.extend_from_slice(r);
                                }
                                let mut dflat = Vec::new();
                                for r in &draft_logits {
                                    dflat.extend_from_slice(r);
                                }

                                let params = host_params(t, k, p, rp, mp);
                                // Device transform.
                                let logits_dev = upload_f32(&dev, &flat);
                                let lst = as_rocm(logits_dev.as_ref()).expect("rocm");
                                let probs_dev = launch_spec_verify_transform(
                                    &dev,
                                    lst,
                                    row_off,
                                    rows,
                                    vocab,
                                    &hist_refs,
                                    &SpecVerifyTransformParams {
                                        temperature: t,
                                        top_k: k,
                                        top_p: p,
                                        min_p: mp,
                                        repeat_penalty: rp,
                                    },
                                )
                                .expect("transform");
                                let device_probs = probs_dev.to_cpu_vec_f32().expect("readback")
                                    [..rows * vocab]
                                    .to_vec();

                                // Host reference: the exact chain verify runs.
                                let mut host_probs = Vec::with_capacity(rows * vocab);
                                for i in 0..rows {
                                    host_probs.extend(logits_to_probs_with_params(
                                        &target_logits[i],
                                        &params,
                                        &row_hist[i],
                                    ));
                                }
                                cases += 1;
                                let mut case_max = 0.0f32;
                                for (a, b) in device_probs.iter().zip(host_probs.iter()) {
                                    let d = (a - b).abs();
                                    if d > case_max {
                                        case_max = d;
                                    }
                                }
                                assert!(
                                    case_max <= 5e-6,
                                    "probs diverged: t={t} k={k} p={p} rp={rp} min_p={mp} \
                                     width={width} case={case} max_abs_diff={case_max}"
                                );
                                if case_max > max_diff_overall {
                                    max_diff_overall = case_max;
                                }

                                // Greedy: argmax over transformed probs, lowest
                                // index on ties, exact on both sides.
                                let dev_am =
                                    launch_spec_probs_argmax(&dev, &probs_dev, rows, vocab)
                                        .expect("argmax");
                                for i in 0..rows {
                                    let host_row = &host_probs[i * vocab..(i + 1) * vocab];
                                    assert_eq!(
                                        dev_am[i] as usize,
                                        host_argmax(host_row),
                                        "argmax mismatch: t={t} k={k} p={p} rp={rp} min_p={mp} w={width} row={i}"
                                    );
                                    argmax_checks += 1;
                                }

                                // Point-mass sampling: q one-hot at the draft
                                // token, full modified-rejection window.
                                if width > 1 {
                                    let mut q_flat = Vec::new();
                                    for d in drafts.iter() {
                                        let mut q = vec![0.0f32; vocab];
                                        q[*d as usize] = 1.0;
                                        q_flat.extend_from_slice(&q);
                                    }
                                    let uniforms: Vec<f32> =
                                        (0..ndt + 1).map(|_| rng.unit()).collect();
                                    let dt_box = upload_u32(&dev, &drafts);
                                    let ur_box = upload_f32(&dev, &uniforms);
                                    let q_box = upload_f32(&dev, &q_flat);
                                    let dt_dev = as_rocm(dt_box.as_ref()).expect("rocm");
                                    let ur_dev = as_rocm(ur_box.as_ref()).expect("rocm");
                                    let q_dev = as_rocm(q_box.as_ref()).expect("rocm");
                                    let stride = PackedAccept::row_stride(ndt);
                                    let pk_box = upload_u32(&dev, &vec![0u32; stride]);
                                    let pk_dev = as_rocm(pk_box.as_ref()).expect("rocm");
                                    let out = dev
                                        .launch_speculative_rejection_sample_packed(
                                            &probs_dev, &q_dev, &dt_dev, &ur_dev, &pk_dev, 1, ndt,
                                            vocab,
                                        )
                                        .expect("rejection");
                                    let host_out = host_rejection_oracle(
                                        &(0..rows)
                                            .map(|i| {
                                                host_probs[i * vocab..(i + 1) * vocab].to_vec()
                                            })
                                            .collect::<Vec<_>>(),
                                        &(0..ndt)
                                            .map(|i| {
                                                let mut q = vec![0.0f32; vocab];
                                                q[drafts[i] as usize] = 1.0;
                                                q
                                            })
                                            .collect::<Vec<_>>(),
                                        &drafts,
                                        &uniforms,
                                    );
                                    assert_eq!(
                                        out[0].emitted_ids, host_out,
                                        "point-mass mismatch: t={t} k={k} p={p} rp={rp} \
                                         min_p={mp} w={width}"
                                    );
                                    point_mass_checks += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    assert!(cases > 300, "matrix too small: {cases}");
    assert!(argmax_checks > 1000, "argmax checks too few");
    assert!(point_mass_checks > 100, "point-mass checks too few");
    eprintln!(
        "spec_sampling_transforms: {cases} transform cases, max_abs_prob_diff={max_diff_overall:e}"
    );

    // Tolerance report -> gitignored scratch/ (never /tmp).
    let _ = std::fs::create_dir_all("scratch");
    let _ = std::fs::write(
        "scratch/spec_sampling_report.txt",
        format!(
            "spec_sampling_transforms report\n\
             transform cases: {cases}\n\
             argmax checks:   {argmax_checks}\n\
             point-mass:      {point_mass_checks}\n\
             max abs prob diff (device vs host): {max_diff_overall:e}\n\
             asserted bound: 5e-6 (fp32 reassociation + expf/powf ulps)\n"
        ),
    );
}

#[test]
fn device_transform_handles_wide_vocab_and_tie_extremes() {
    let Some(dev) = gpu_device() else {
        return;
    };
    // Wide row (exercises the 32-step bisection over a realistic vocab) and
    // degenerate rows (constant -> all-tie; +inf dominant; all -inf).
    let vocab = 4096usize;
    let mut rng = Rng::new(7);
    let mut flat = Vec::new();
    // row 0: wide random grid
    flat.extend(grid_row(&mut rng, vocab));
    // row 1: constant (every element ties)
    flat.extend(vec![1.0f32; vocab]);
    // row 2: +inf dominant with an inf tie
    let mut inf_row = grid_row(&mut rng, vocab);
    inf_row[10] = f32::INFINITY;
    inf_row[3000] = f32::INFINITY;
    flat.extend_from_slice(&inf_row);
    // row 3: all -inf
    flat.extend(vec![f32::NEG_INFINITY; vocab]);
    let rows = 4usize;
    let hist: Vec<Vec<u32>> = (0..rows).map(|i| vec![i as u32, (i * 7) as u32]).collect();
    let hist_refs: Vec<&[u32]> = hist.iter().map(|h| h.as_slice()).collect();
    let logits_dev = upload_f32(&dev, &flat);
    let lst = as_rocm(logits_dev.as_ref()).expect("rocm");
    for &(t, k, p, mp) in &[
        (1.0f32, 0u32, 1.0f32, 0.0f32),
        (0.7, 100, 0.9, 0.05),
        (0.5, 0, 1.0, 0.05),
    ] {
        let params = host_params(t, k, p, 1.0, mp);
        let probs_dev = launch_spec_verify_transform(
            &dev,
            lst,
            0,
            rows,
            vocab,
            &hist_refs,
            &SpecVerifyTransformParams {
                temperature: t,
                top_k: k,
                top_p: p,
                min_p: mp,
                repeat_penalty: 1.0,
            },
        )
        .expect("transform");
        let device_probs = probs_dev.to_cpu_vec_f32().expect("readback");
        let mut host_probs = Vec::new();
        for i in 0..rows {
            host_probs.extend(logits_to_probs_with_params(
                &flat[i * vocab..(i + 1) * vocab],
                &params,
                &hist[i],
            ));
        }
        let mut max_d = 0.0f32;
        for (a, b) in device_probs.iter().zip(host_probs.iter()) {
            max_d = max_d.max((a - b).abs());
        }
        assert!(max_d <= 5e-6, "wide/degenerate divergence {max_d:e}");
        let am = launch_spec_probs_argmax(&dev, &probs_dev, rows, vocab).expect("argmax");
        for i in 0..rows {
            let host_row = &host_probs[i * vocab..(i + 1) * vocab];
            assert_eq!(
                am[i] as usize,
                host_argmax(host_row),
                "wide argmax t={t} k={k} p={p} mp={mp} row={i}"
            );
        }
    }
}

// ── GPU: rp > 1.0 penalised greedy accept vs the host rule ────────────────

/// Host `greedy_accept_penalized` oracle: penalise (first-occurrence-deduped
/// history) then strict-> argmax, longest matching draft prefix wins, emitted
/// ids = accepted drafts + correcting argmax on reject.
fn host_penalized_accept(
    rows: &[f32],
    k: usize,
    vocab: usize,
    draft: &[u32],
    rp: f32,
    histories: &[Vec<u32>],
) -> (usize, Vec<u32>) {
    let mut argmaxes = Vec::with_capacity(k);
    for i in 0..k {
        let row = &rows[i * vocab..(i + 1) * vocab];
        let pen = grim_tensor::apply_repeat_penalty(row, rp, &histories[i]);
        argmaxes.push(host_argmax(&pen) as u32);
    }
    let mut accepted = 0usize;
    while accepted < k && argmaxes[accepted] == draft[accepted] {
        accepted += 1;
    }
    let mut emitted = draft[..accepted].to_vec();
    if accepted < k {
        emitted.push(argmaxes[accepted]);
    }
    (accepted, emitted)
}

#[test]
fn device_penalized_accept_matches_host_rule() {
    let Some(dev) = gpu_device() else {
        return;
    };
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!("skipping: penalized accept is RDNA4-only");
        return;
    }
    let mut rng = Rng::new(4242);
    let vocab = 1024usize;
    let tie_values = [-2.0f32, -1.0, 0.0, 1.0, 2.0, 4.0];
    let mut accepted_any = 0usize;
    let mut mid_reject = 0usize;
    for case in 0..600usize {
        let k = 1 + case % 7;
        let rp = if case % 3 == 0 { 1.0 } else { 1.1 };
        let row_off = if case % 4 == 0 { rng.below(3) } else { 0 };
        // Window rows: mix of grid values and tie-heavy small alphabets.
        let mut window = Vec::with_capacity(k * vocab);
        for _ in 0..k {
            let profile = rng.below(3);
            let row: Vec<f32> = match profile {
                0 => grid_row(&mut rng, vocab),
                1 => (0..vocab)
                    .map(|_| tie_values[rng.below(tie_values.len())])
                    .collect(),
                _ => {
                    let mut r = grid_row(&mut rng, vocab);
                    let a = rng.below(vocab);
                    r[a] = 8.0;
                    r
                }
            };
            window.extend_from_slice(&row);
        }
        // Histories that actually bite: include each draft token and the row
        // argmax neighborhoods, plus random tokens.
        let mut drafts = Vec::new();
        for i in 0..k {
            let row = &window[i * vocab..(i + 1) * vocab];
            let am = host_argmax(row) as u32;
            drafts.push(if rng.below(10) < 6 {
                am
            } else {
                rng.below(vocab) as u32
            });
        }
        let mut hist: Vec<Vec<u32>> = Vec::new();
        for i in 0..k {
            let mut h: Vec<u32> = (0..rng.below(8)).map(|_| rng.below(vocab) as u32).collect();
            h.push(rng.below(vocab) as u32); // base token
            for d in drafts.iter().take(i) {
                h.push(*d);
            }
            if rng.below(2) == 0 {
                h.push(drafts[i]); // penalise the draft itself: acceptance flips
            }
            hist.push(h);
        }
        let hist_refs: Vec<&[u32]> = hist.iter().map(|h| h.as_slice()).collect();
        let mut flat = vec![1000.0f32; row_off * vocab];
        flat.extend_from_slice(&window);

        let host = host_penalized_accept(&window, k, vocab, &drafts, rp, &hist);
        let logits_dev = upload_f32(&dev, &flat);
        let lst = as_rocm(logits_dev.as_ref()).expect("rocm");
        let device =
            launch_spec_greedy_accept_penalized(&dev, lst, row_off, vocab, &drafts, rp, &hist_refs)
                .expect("penalized accept");
        assert_eq!(
            host, device,
            "case {case} (k={k}, rp={rp}, row_off={row_off})"
        );
        if host.0 > 0 {
            accepted_any += 1;
        }
        if host.0 > 0 && host.0 < k {
            mid_reject += 1;
        }
    }
    assert!(
        accepted_any > 200,
        "generator too reject-heavy: {accepted_any}"
    );
    assert!(mid_reject > 50, "never rejects mid-window: {mid_reject}");
}

/// Mutation proof on the device side: at rp > 1.0 the penalised kernel must
/// DIFFER from the raw argmax when the penalty engages, and must agree with
/// the host's penalised argmax on a hand-pinned row.
#[test]
fn device_penalized_accept_penalty_engages() {
    let Some(dev) = gpu_device() else {
        return;
    };
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!("skipping: penalized accept is RDNA4-only");
        return;
    }
    let vocab = 8usize;
    #[rustfmt::skip]
    let rows: Vec<f32> = vec![
        // row 0: raw argmax is 3 (7.0); token 3 is in the history with a
        // positive logit, so rp=2.0 biases 7.0 -> 3.5 and the penalised
        // argmax flips to 1 (5.0). Draft says 3 -> reject at row 0 with
        // correction 1 (the penalty ENGAGED: raw argmax would have accepted).
        0., 5., 0., 7., 0., 0., 0., 0.,
        // row 1: negative history logit: -4.0 * 2.0 = -8.0 -> argmax stays 6 (2.0).
        0., 0., 0., 0., 0., 0., 2., -4.,
    ];
    let draft = [3u32, 6];
    let hist = vec![vec![3u32], vec![7u32]];
    let hist_refs: Vec<&[u32]> = hist.iter().map(|h| h.as_slice()).collect();
    let host = host_penalized_accept(&rows, 2, vocab, &draft, 2.0, &hist);
    assert_eq!(host, (0usize, vec![1]), "host oracle pin");
    let logits_dev = upload_f32(&dev, &rows);
    let lst = as_rocm(logits_dev.as_ref()).expect("rocm");
    let device = launch_spec_greedy_accept_penalized(&dev, lst, 0, vocab, &draft, 2.0, &hist_refs)
        .expect("penalized accept");
    assert_eq!(host, device);
    // And the same window at rp = 1.0 accepts row 0 (raw argmax 3 == draft).
    let host_raw = host_penalized_accept(&rows, 2, vocab, &draft, 1.0, &hist);
    assert_eq!(host_raw, (2usize, vec![3u32, 6]), "unpenalised pin");
}

/// Production-vocab parity for the parallel GhostRaven accept path:
/// k=3 verify rows over the 248320-wide Qwen4 logits row, rp > 1.0 with a
/// nonempty per-row history, compared against the host oracle.
#[test]
fn device_penalized_accept_par_production_vocab() {
    let Some(dev) = gpu_device() else {
        return;
    };
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!("skipping: penalized accept is RDNA4-only");
        return;
    }
    let vocab = 248_320usize;
    let k = 3usize;
    let row_off = 2usize;
    let rp = 1.1f32;
    let mut rng = Rng::new(0x51de_2026);
    let mut window = Vec::with_capacity(k * vocab);
    for _ in 0..k * vocab {
        window.push((rng.unit() * 12.0) - 6.0);
    }
    // Plant the draft token as the argmax of each row so rp > 1.0 and history
    // membership actually decide acceptance.
    let drafts: Vec<u32> = (0..k)
        .map(|r| {
            let best = (r * 7919 + 12345) as u32 % vocab as u32;
            window[r * vocab + best as usize] = 20.0 + r as f32;
            best
        })
        .collect();
    let hist: Vec<Vec<u32>> = (0..k)
        .map(|r| {
            let mut h = vec![drafts[r], (r as u32) * 13 + 7, vocab as u32 - 3];
            h.dedup();
            h
        })
        .collect();
    let hist_refs: Vec<&[u32]> = hist.iter().map(|h| h.as_slice()).collect();
    let host = host_penalized_accept(&window, k, vocab, &drafts, rp, &hist);
    let mut flat = vec![1000.0f32; row_off * vocab];
    flat.extend_from_slice(&window);
    let logits_dev = upload_f32(&dev, &flat);
    let lst = as_rocm(logits_dev.as_ref()).expect("rocm");
    let device =
        launch_spec_greedy_accept_penalized(&dev, lst, row_off, vocab, &drafts, rp, &hist_refs)
            .expect("parallel penalized accept");
    assert_eq!(host, device, "production-vocab parallel accept mismatch");
    // Mutation proof: legacy kernel must agree too.
    unsafe { std::env::set_var("GRIM_SPEC_ACCEPT_PARALLEL", "0") };
    let legacy =
        launch_spec_greedy_accept_penalized(&dev, lst, row_off, vocab, &drafts, rp, &hist_refs)
            .expect("legacy penalized accept");
    unsafe { std::env::remove_var("GRIM_SPEC_ACCEPT_PARALLEL") };
    assert_eq!(host, legacy, "production-vocab legacy accept mismatch");
}
