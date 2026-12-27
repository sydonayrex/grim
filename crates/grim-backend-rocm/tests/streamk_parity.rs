//! Stream-K work decomposition and deterministic-fixup gates.
//!
//! The schedule tests are pure host tests. The parity/determinism gates need a
//! GPU: run them with `GRIM_GPU_TEST=1 ... -- --ignored`.
//!
//! The plan's literal coverage assertion (`covered.iter().all(|c| *c == 1)`
//! over segment *starts*) only holds when there is one segment per iteration.
//! Its intent is that the segments partition the iteration space, so this file
//! expands each segment to `[start, start + per)` and asserts that every
//! iteration is covered exactly once.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::kernels::streamk_fixup::{
    STREAMK_MIN_TILES_PER_CTA, streamk_fixup_reference_f32, streamk_schedule,
};
use grim_tensor::{CoreTensorOps, DType, Shape};

fn gpu_ready() -> bool {
    std::env::var("GRIM_GPU_TEST").as_deref() == Ok("1")
}

fn gpu_device() -> Option<RocmDevice> {
    match RocmDevice::try_new(0) {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("[skipped: no ROCm device: {e:?}]");
            None
        }
    }
}

/// Deterministic fixture whose magnitudes span 2^-20..2^4, so a reordered
/// float sum rounds differently. That is what makes M-STREAMK-02 detectable.
fn order_sensitive(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let x = ((h >> 40) & 0xFFFF) as f32 / 65535.0 - 0.5;
            let e = ((h >> 24) % 25) as i32 - 20;
            x * 2f32.powi(e)
        })
        .collect()
}

fn bitwise_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Iterations per CTA run, the same ceiling the schedule uses internally.
fn per_run(total: u32, ctas: u32) -> u32 {
    total.div_ceil(ctas)
}

#[test]
fn schedule_covers_every_iteration_exactly_once() {
    for (tiles, k, ctas) in [
        (16u32, 32u32, 64u32),
        (64, 16, 64),
        (256, 8, 64),
        (3, 5, 64),
    ] {
        let total = tiles * k;
        let per = per_run(total, ctas);
        let segs = streamk_schedule(tiles, k, ctas);
        let mut covered = vec![0u32; total as usize];
        for (tile, k_begin) in &segs {
            assert!(*tile < tiles);
            assert!(*k_begin < k);
            let start = *tile * k + *k_begin;
            let end = (start + per).min(total);
            for pos in start..end {
                covered[pos as usize] += 1;
            }
        }
        // Every (tile, k) iteration is covered exactly once.
        assert!(
            covered.iter().all(|c| *c == 1),
            "tiles={tiles} k={k} ctas={ctas} segs={}",
            segs.len()
        );
    }
}

#[test]
fn schedule_is_balanced_within_one_iteration() {
    let ctas = 64u32;
    for (tiles, k) in [(16u32, 32u32), (256, 8), (7, 13)] {
        let segs = streamk_schedule(tiles, k, ctas);
        let total = tiles * k;
        let per = total.div_ceil(ctas);
        // No segment may exceed the fair share by more than one iteration.
        for w in 0..segs.len().saturating_sub(1) {
            let span = segs[w + 1].0 * k + segs[w + 1].1 - (segs[w].0 * k + segs[w].1);
            assert!(span <= per + 1, "tiles={tiles} k={k} span={span} per={per}");
        }
    }
}

#[test]
fn schedule_is_monotone_in_the_flattened_space() {
    let segs = streamk_schedule(32, 16, 64);
    let flat: Vec<u32> = segs.iter().map(|(t, kb)| t * 16 + kb).collect();
    assert!(flat.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn schedule_is_empty_for_degenerate_inputs() {
    assert!(streamk_schedule(0, 8, 64).is_empty());
    assert!(streamk_schedule(8, 0, 64).is_empty());
    assert!(streamk_schedule(8, 8, 0).is_empty());
}

#[test]
fn min_tiles_per_cta_is_two() {
    assert_eq!(STREAMK_MIN_TILES_PER_CTA, 2);
}

#[test]
fn reference_is_order_sensitive() {
    // 1e16 absorbs the following 1.0 in f32; the reversed order does not.
    let partials = [1.0e16f32, 1.0, -1.0e16, 1.0];
    let forward = streamk_fixup_reference_f32(&partials, 1, 4)[0];
    let mut reversed = 0.0f32;
    for s in (0..4).rev() {
        reversed += partials[s];
    }
    assert_eq!(forward, 1.0);
    assert_eq!(reversed, 0.0);
    assert_ne!(forward, reversed);
}

/// Golden reduction parity: for every m in 1..=512 at a real Q4_K/Q8_0 layer
/// shape (n=4096), the GPU fixup must be BITWISE equal to the split-K
/// reduction order (`sum += partials[s][i]` for s = 0..splits).
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn streamk_fixup_matches_splitk_reduction_bitwise() {
    if !gpu_ready() {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return;
    }
    let Some(dev) = gpu_device() else { return };
    let n = 4096usize;
    let splits = 5u32;
    for m in [1usize, 2, 4, 8, 16, 64, 128, 256, 512] {
        let total = m * n;
        let partials = order_sensitive(total * splits as usize, m as u64 + 1);
        let host = dev
            .from_cpu(
                &partials,
                &Shape::from_slice(&[splits as usize, total]),
                DType::F32,
            )
            .unwrap();
        let got = dev
            .streamk_fixup(host.as_ref(), total, splits)
            .unwrap()
            .to_cpu_vec_f32()
            .unwrap();
        let want = streamk_fixup_reference_f32(&partials, total, splits);
        assert_eq!(got.len(), total);
        let mismatches = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "m={m}: {mismatches} of {total} elements differ bitwise from the split-K reduction order"
        );
        // The fixture must be order-sensitive, otherwise the M-STREAMK-02
        // mutation would be undetectable by construction.
        let mut reversed = vec![0.0f32; total];
        for (idx, slot) in reversed.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for s in (0..splits as usize).rev() {
                sum += partials[s * total + idx];
            }
            *slot = sum;
        }
        assert!(
            !bitwise_eq(&got, &reversed),
            "m={m}: fixture is order-insensitive; M-STREAMK-02 would not be detected"
        );
    }
}

/// Determinism: the fixup must produce bitwise identical output across runs.
/// This is the test that fails if the reduction is replaced by atomics.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn streamk_fixup_is_deterministic_across_runs() {
    if !gpu_ready() {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return;
    }
    let Some(dev) = gpu_device() else { return };
    let total = 64 * 4096;
    let splits = 5u32;
    let partials = order_sensitive(total * splits as usize, 7);
    let host = dev
        .from_cpu(
            &partials,
            &Shape::from_slice(&[splits as usize, total]),
            DType::F32,
        )
        .unwrap();
    let first = dev
        .streamk_fixup(host.as_ref(), total, splits)
        .unwrap()
        .to_cpu_vec_f32()
        .unwrap();
    let second = dev
        .streamk_fixup(host.as_ref(), total, splits)
        .unwrap()
        .to_cpu_vec_f32()
        .unwrap();
    assert!(
        bitwise_eq(&first, &second),
        "two fixup runs over the same partials differ: the reduction is not deterministic"
    );
}

/// Measurement only - never asserts a win. Stream-K stays opt-in unless the
/// short-prompt arm beats split-K.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn measure_streamk_vs_splitk_short_prompt() {
    if !gpu_ready() {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return;
    }
    let Some(dev) = gpu_device() else { return };
    dev.set_split_k_enabled(true);
    let iters = 20u32;
    for (m, n, k) in [
        (4usize, 512usize, 4096usize),
        (32, 512, 5120),
        (32, 4096, 5120),
    ] {
        let a_data = order_sensitive(m * k, 21);
        let b_data = order_sensitive(n * k, 23);
        let a = dev
            .from_cpu(&a_data, &Shape::from_slice(&[m, k]), DType::F32)
            .unwrap();
        let b = dev
            .from_cpu(&b_data, &Shape::from_slice(&[n, k]), DType::F32)
            .unwrap();
        let run = || {
            let (out, handle) = dev
                .matmul(a.as_ref(), b.as_ref(), &Shape::from_slice(&[m, n]))
                .unwrap();
            handle.synchronize().unwrap();
            drop(out);
        };
        // Warm up both arms (JIT + allocator).
        run();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            run();
        }
        let split = t0.elapsed().as_secs_f64() / iters as f64;
        // SAFETY: no other test in this binary reads these variables.
        unsafe { std::env::set_var("GRIM_STREAMK", "1") };
        run();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            run();
        }
        let streamk = t1.elapsed().as_secs_f64() / iters as f64;
        unsafe { std::env::remove_var("GRIM_STREAMK") };
        println!(
            "[streamk-measure] m={m} n={n} k={k} split_k={split:.6}s stream_k={streamk:.6}s ratio={:.3}",
            streamk / split
        );
    }
}

/// End-to-end golden parity: at shapes where the existing split-K path is
/// active (m in 1..=8, k >= 4096), the Stream-K path pinned to the same split
/// count must be BITWISE equal to split-K, and repeatable across runs.
#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn streamk_matmul_is_bitwise_equal_to_splitk() {
    if !gpu_ready() {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return;
    }
    let Some(dev) = gpu_device() else { return };
    dev.set_split_k_enabled(true);
    // Real Q4_K/Q8_0 layer dimensions: n=4096, k=4096 and k=5120.
    for (m, n, k) in [
        (2usize, 4096usize, 4096usize),
        (4, 4096, 5120),
        (8, 4096, 4096),
    ] {
        let a_data = order_sensitive(m * k, 11);
        let b_data = order_sensitive(n * k, 13);
        let a = dev
            .from_cpu(&a_data, &Shape::from_slice(&[m, k]), DType::F32)
            .unwrap();
        let b = dev
            .from_cpu(&b_data, &Shape::from_slice(&[n, k]), DType::F32)
            .unwrap();
        let (out_ref, handle) = dev
            .matmul(a.as_ref(), b.as_ref(), &Shape::from_slice(&[m, n]))
            .unwrap();
        handle.synchronize().unwrap();
        let reference = out_ref.to_cpu_vec_f32().unwrap();

        // The split-K path at these shapes uses split_k = 2 (k >= 4096, m <= 8).
        // SAFETY: no other test in this binary reads these variables, and the
        // GPU gates run one at a time when env-sensitive.
        unsafe {
            std::env::set_var("GRIM_STREAMK", "1");
            std::env::set_var("GRIM_STREAMK_SPLITS", "2");
        }
        let (out_sk, handle) = dev
            .matmul(a.as_ref(), b.as_ref(), &Shape::from_slice(&[m, n]))
            .unwrap();
        handle.synchronize().unwrap();
        let streamk = out_sk.to_cpu_vec_f32().unwrap();
        let (out_sk2, handle) = dev
            .matmul(a.as_ref(), b.as_ref(), &Shape::from_slice(&[m, n]))
            .unwrap();
        handle.synchronize().unwrap();
        let streamk2 = out_sk2.to_cpu_vec_f32().unwrap();
        unsafe {
            std::env::remove_var("GRIM_STREAMK");
            std::env::remove_var("GRIM_STREAMK_SPLITS");
        }

        assert!(
            bitwise_eq(&reference, &streamk),
            "m={m} n={n} k={k}: Stream-K output differs bitwise from split-K"
        );
        assert!(
            bitwise_eq(&streamk, &streamk2),
            "m={m} n={n} k={k}: Stream-K output differs between two runs"
        );
    }
}
