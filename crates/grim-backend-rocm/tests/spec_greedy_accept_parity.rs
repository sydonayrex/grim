//! Lane E Task 9: device-resident greedy accept parity.
//!
//! `grim_spec_greedy_accept` must reproduce the host accept rule exactly:
//! per-row argmax scanned with a strict `>` from index 0 (so ties pick the
//! LOWEST index and NaN never wins, i.e. NaN behaves as -inf), then the
//! longest matching draft prefix. The oracle below is the same scan
//! `greedy_accept_penalized` runs with `repeat_penalty == 1.0`.
//!
//! 2000 randomized cases over tie-heavy, NaN-laced rows (and every few
//! cases a non-zero row offset, with poisoned rows before the window).
//! Env-gated per house rule: run on hardware with `GRIM_GPU_TEST=1`.

use grim_backend_rocm::device::spec_greedy::launch_spec_greedy_accept;
use grim_backend_rocm::device::util::as_rocm;
use grim_backend_rocm::{CoreTensorOps, RocmDevice, Shape};
use grim_tensor::DType;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// The new kernel is RDNA4-only (wave32 reduction); other targets keep the
/// host path, so the parity check only claims anything on gfx12.
fn rdna4(dev: &RocmDevice) -> bool {
    dev.gpu_target_str().starts_with("gfx12")
}

/// splitmix64 - deterministic, dependency-free.
struct SimpleRng(u64);

impl SimpleRng {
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
    fn chance(&mut self, pct: u64) -> bool {
        self.next_u64() % 100 < pct
    }
}

/// Tie-heavy candidate values. +inf and -inf included so the ordering around
/// the extremes is exercised too.
const TIE_VALUES: [f32; 7] = [-2.0, -1.0, 0.0, 1.0, 2.0, f32::INFINITY, f32::NEG_INFINITY];

/// Mirrors the host scan exactly: strict `>` from index 0 with best = -inf.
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

/// Oracle: `greedy_accept_penalized` at repeat_penalty == 1.0 (penalty is the
/// identity there), returning (accepted prefix length, emitted ids), where
/// emitted ids are the accepted drafts plus the correcting argmax on reject.
fn host_greedy_accept_oracle(
    rows: &[f32],
    k: usize,
    vocab: usize,
    draft: &[u32],
) -> (usize, Vec<u32>) {
    assert!(rows.len() >= k * vocab);
    let mut argmaxes = Vec::with_capacity(k);
    for i in 0..k {
        argmaxes.push(host_argmax(&rows[i * vocab..(i + 1) * vocab]) as u32);
    }
    let mut accepted = 0usize;
    while accepted < k && argmaxes[accepted] == draft[accepted] {
        accepted += 1;
    }
    let mut emitted: Vec<u32> = draft[..accepted].to_vec();
    if accepted < k {
        emitted.push(argmaxes[accepted]);
    }
    (accepted, emitted)
}

/// Random rows: a mix of small-alphabet ties, constant rows, all-NaN-ish rows
/// and wide random values, with NaNs and infinities sprinkled in every case.
fn random_rows_with_ties_and_nan(
    rng: &mut SimpleRng,
    k: usize,
    vocab: usize,
) -> (Vec<f32>, Vec<u32>) {
    let mut rows = vec![0f32; k * vocab];
    for r in 0..k {
        let profile = rng.below(4);
        let row = &mut rows[r * vocab..(r + 1) * vocab];
        match profile {
            // Pure small-alphabet draws: many exact ties.
            0 => {
                for v in row.iter_mut() {
                    *v = TIE_VALUES[rng.below(TIE_VALUES.len())];
                }
            }
            // Constant row: every index ties.
            1 => {
                let c = TIE_VALUES[rng.below(5)];
                row.fill(c);
            }
            // Wide random values with a heavy NaN rate.
            2 => {
                for v in row.iter_mut() {
                    *v = if rng.chance(10) {
                        f32::NAN
                    } else {
                        (rng.next_u64() % 16) as f32 - 8.0
                    };
                }
            }
            // Mostly ties, occasional NaN.
            _ => {
                for v in row.iter_mut() {
                    *v = if rng.chance(3) {
                        f32::NAN
                    } else {
                        TIE_VALUES[rng.below(5)]
                    };
                }
            }
        }
        // Guarantee NaN and extreme coverage in every profile.
        if rng.chance(50) {
            let idx = rng.below(vocab);
            row[idx] = f32::NAN;
        }
        if rng.chance(10) {
            let idx = rng.below(vocab);
            row[idx] = f32::INFINITY;
        }
    }
    // Draft: mostly the row argmax so acceptance chains run past row 0;
    // sometimes a random token; rarely out of vocab.
    let mut draft = Vec::with_capacity(k);
    let mut chain = true;
    for r in 0..k {
        let am = host_argmax(&rows[r * vocab..(r + 1) * vocab]) as u32;
        let tok = if chain && rng.chance(70) {
            am
        } else if rng.chance(5) {
            vocab as u32 + rng.below(8) as u32
        } else {
            rng.below(vocab) as u32
        };
        chain = chain && tok == am;
        draft.push(tok);
    }
    (rows, draft)
}

fn device_greedy_accept(
    dev: &RocmDevice,
    rows: &[f32],
    total_rows: usize,
    vocab: usize,
    row_offset: usize,
    draft: &[u32],
) -> (usize, Vec<u32>) {
    let storage = dev
        .from_cpu(rows, &Shape::new(vec![total_rows, vocab]), DType::F32)
        .expect("upload rows");
    let st = as_rocm(storage.as_ref()).expect("rocm storage");
    launch_spec_greedy_accept(dev, st, row_offset, vocab, draft).expect("device greedy accept")
}

#[test]
fn device_greedy_accept_matches_host_oracle() {
    let Some(dev) = gpu_device() else {
        return;
    };
    if !rdna4(&dev) {
        eprintln!(
            "skipping: grim_spec_greedy_accept is RDNA4-only (target {})",
            dev.gpu_target_str()
        );
        return;
    }
    let mut rng = SimpleRng::new(99);
    let vocab = 4096usize;
    // Tallies so a degenerate generator (e.g. everything rejects at row 0)
    // cannot make the parity loop vacuous.
    let mut accepted_any = 0usize;
    let mut accepted_all = 0usize;
    let mut mid_reject = 0usize;
    for case in 0..2000usize {
        let k = 1 + case % 7;
        let row_offset = if case % 5 == 0 { rng.below(4) } else { 0 };
        let (window, draft) = random_rows_with_ties_and_nan(&mut rng, k, vocab);
        // Poison the rows before the verify window: a kernel that ignores the
        // offset reads these and cannot match the oracle.
        let total_rows = row_offset + k;
        let mut rows = vec![1000.0f32; row_offset * vocab];
        rows.extend_from_slice(&window);

        let host = host_greedy_accept_oracle(&window, k, vocab, &draft);
        let device = device_greedy_accept(&dev, &rows, total_rows, vocab, row_offset, &draft);
        assert_eq!(host, device, "case {case} (k={k}, row_offset={row_offset})");

        match host.0 {
            0 => {}
            n if n == k => accepted_all += 1,
            _ => mid_reject += 1,
        }
        if host.0 > 0 {
            accepted_any += 1;
        }
    }
    assert!(
        accepted_any > 500,
        "generator too reject-heavy: {accepted_any}"
    );
    assert!(
        accepted_all > 50,
        "generator never accepts a full window: {accepted_all}"
    );
    assert!(
        mid_reject > 100,
        "generator never rejects mid-window: {mid_reject}"
    );
}

/// Deterministic pin of the three row rules (ties, NaN, all-NaN) plus the
/// emitted-id contract.
#[test]
fn device_greedy_accept_rules() {
    let Some(dev) = gpu_device() else {
        return;
    };
    if !rdna4(&dev) {
        eprintln!(
            "skipping: grim_spec_greedy_accept is RDNA4-only (target {})",
            dev.gpu_target_str()
        );
        return;
    }
    let vocab = 8usize;
    #[rustfmt::skip]
    let rows: Vec<f32> = vec![
        // row 0: tie between index 3 and 6 -> lowest index 3.
        0., 0., 0., 9., 0., 0., 9., 0.,
        // row 1: NaN sits at index 6; the real max is index 5 -> 5.
        0., 0., 0., 0., 0., 2., f32::NAN, 0.,
        // row 2: all NaN -> falls back to index 0.
        f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN,
        // row 3: max at 4.
        0., 0., 0., 0., 7., 0., 0., 0.,
        // row 4: max at 4, draft says 5 -> reject with correction 4.
        0., 0., 0., 0., 7., 0., 0., 0.,
    ];
    let draft = [3u32, 5, 0, 4, 5];
    let host = host_greedy_accept_oracle(&rows, 5, vocab, &draft);
    assert_eq!(host, (4usize, vec![3u32, 5, 0, 4, 4]));
    let device = device_greedy_accept(&dev, &rows, 5, vocab, 0, &draft);
    assert_eq!(host, device);
}
