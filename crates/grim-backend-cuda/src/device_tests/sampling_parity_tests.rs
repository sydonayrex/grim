//! GPU parity tests for `SamplingOps` on `CudaDevice`.
//!
//! The oracles below are independent CPU implementations of the documented
//! algorithms: the device sampler's splitmix32 RNG + top-k/top-p bisection +
//! Gumbel-max draw (mirroring the kernel line by line), the repeat-penalty
//! rule (`<0 ? *p : /p` over deduped, in-range ids), and the tree verifier's
//! longest-accepted-prefix rule. None of them calls the CUDA implementation.

use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::storage::CudaStorage;
    use grim_tensor::dtype::DType;
    use grim_tensor::{BackendStorage, CoreTensorOps, SamplingOps, Shape};

    /// Block dimension compiled into the sampler kernel.
    const SAMPLER_BLOCK: usize = 256;

    /// Deterministic pseudo-random f32 values in [-1, 1).
    fn pseudo_random(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    fn upload_f32(
        dev: &crate::device::cuda_device::CudaDevice,
        data: &[f32],
        dims: &[usize],
    ) -> Box<dyn BackendStorage> {
        dev.from_cpu(data, &Shape::new(dims.to_vec()), DType::F32)
            .expect("upload F32 storage")
    }

    fn upload_u32(
        dev: &crate::device::cuda_device::CudaDevice,
        data: &[u32],
        dims: &[usize],
    ) -> Box<dyn BackendStorage> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let storage = CudaStorage::copy_from_host_raw_bytes(
            &bytes,
            &Shape::new(dims.to_vec()),
            DType::U32,
            dev.ordinal,
        )
        .expect("upload U32 storage");
        Box::new(storage)
    }

    fn read_f32(s: &dyn BackendStorage) -> Vec<f32> {
        s.to_cpu_vec_f32().expect("read back F32 storage")
    }

    fn read_u32(s: &dyn BackendStorage) -> Vec<u32> {
        let storage = s
            .as_any()
            .downcast_ref::<CudaStorage>()
            .expect("expected CudaStorage");
        let bytes = storage
            .copy_to_host_raw_bytes()
            .expect("read back U32 storage");
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    // ── CPU reference: the sampler kernel, line for line ────────────────

    fn sampler_hash(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x
    }

    fn sampler_uniform(seed: u32, position: i32, tid: i32, step: i32) -> f32 {
        let h = sampler_hash(
            seed ^ (position as u32).wrapping_mul(0x9e37_79b9)
                ^ (tid as u32).wrapping_mul(0x85eb_ca6b)
                ^ (step as u32).wrapping_mul(0xc2b2_ae35),
        );
        ((h >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)
    }

    /// Returns `None` where the kernel reports a non-finite scaled maximum.
    fn cpu_sample_logits(
        logits: &[f32],
        temperature: f32,
        top_k: i32,
        top_p: f32,
        seed: u32,
        position: i32,
    ) -> Option<u32> {
        let block = SAMPLER_BLOCK;
        let vocab = logits.len();

        if temperature <= 0.0 {
            // Greedy branch, emulated exactly (tree reduction, strict `>`).
            let mut s_val = vec![f32::NEG_INFINITY; block];
            let mut s_idx = vec![-1i32; block];
            for tid in 0..block {
                let mut lmax = f32::NEG_INFINITY;
                let mut lidx = -1i32;
                let mut v = tid;
                while v < vocab {
                    if logits[v] > lmax {
                        lmax = logits[v];
                        lidx = v as i32;
                    }
                    v += block;
                }
                s_val[tid] = lmax;
                s_idx[tid] = lidx;
            }
            let mut stride = block / 2;
            while stride > 0 {
                for tid in 0..stride {
                    if s_val[tid + stride] > s_val[tid] {
                        s_val[tid] = s_val[tid + stride];
                        s_idx[tid] = s_idx[tid + stride];
                    }
                }
                stride /= 2;
            }
            return Some(if s_idx[0] >= 0 { s_idx[0] as u32 } else { 0 });
        }

        let inv_t = 1.0 / temperature;
        let mut lmax = f32::NEG_INFINITY;
        let mut lmin = f32::INFINITY;
        for &l in logits {
            let s = l * inv_t;
            if s > lmax {
                lmax = s;
            }
            if s < lmin {
                lmin = s;
            }
        }
        let s_max = lmax;
        if !s_max.is_finite() {
            return None;
        }
        let s_min = lmin;

        // top-k threshold: count bisection.
        let mut t_k = -1e30f32;
        if top_k > 0 && (top_k as usize) < vocab {
            let (mut lo, mut hi) = (s_min, s_max);
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                let cnt: f32 = logits
                    .iter()
                    .map(|&l| if l * inv_t >= mid { 1.0 } else { 0.0 })
                    .sum();
                if cnt >= top_k as f32 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            t_k = lo;
        }

        // top-p threshold: mass bisection.
        let mut t_p = -1e30f32;
        if top_p < 1.0 {
            let local_z: f32 = logits
                .iter()
                .map(|&l| l * inv_t)
                .filter(|&s| s >= t_k)
                .map(|s| (s - s_max).exp())
                .sum();
            let inv_z = 1.0 / local_z.max(1e-30);
            if inv_z >= top_p {
                t_p = s_max;
            } else {
                let (mut lo, mut hi) = (s_min, s_max);
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    let m: f32 = logits
                        .iter()
                        .map(|&l| l * inv_t)
                        .filter(|&s| s >= mid && s >= t_k)
                        .map(|s| (s - s_max).exp())
                        .sum();
                    if m * inv_z >= top_p {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                t_p = lo;
            }
        }

        // Gumbel-max draw over the filtered support. `step` is the per-thread
        // iteration index: the kernel increments it every stride, so it equals
        // v / block for v = tid + step * block.
        let mut best_key = -1e30f32;
        let mut best_v = -1i32;
        for (v, &l) in logits.iter().enumerate() {
            let s = l * inv_t;
            if s < t_k || s < t_p {
                continue;
            }
            let tid = (v % block) as i32;
            let step = (v / block) as i32;
            let u = sampler_uniform(seed, position, tid, step);
            let key = s - (-u.ln()).ln();
            if key > best_key {
                best_key = key;
                best_v = v as i32;
            }
        }
        Some(if best_v >= 0 { best_v as u32 } else { 0 })
    }

    fn cpu_argmax_last(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap()
    }

    // ── sample_on_device ────────────────────────────────────────────────

    #[test]
    fn test_cuda_sample_on_device_exact_seed_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let vocab = 777usize;
        let logits: Vec<f32> = pseudo_random(0x5EED, vocab).iter().map(|x| x * 3.0).collect();
        let logits_s = upload_f32(&dev, &logits, &[vocab]);

        let cases = [
            (1.0f32, 0u32, 1.0f32, 0xDEAD_BEEFu64),
            (0.7, 8, 1.0, 0x1234_5678),
            (1.3, 0, 0.9, 0x0BAD_F00D),
            (0.5, 16, 0.8, 0xFEED_FACE),
            (2.0, 100, 0.95, 7),
            // top_k = 1 with top_p in (0, 1) is NOT the greedy shortcut; it
            // runs the full kernel path.
            (1.0, 1, 0.5, 0xABCD_0001),
        ];
        for &(temperature, top_k, top_p, seed) in &cases {
            let gpu = dev
                .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, seed)
                .expect("device sample");
            let expected = cpu_sample_logits(
                &logits,
                temperature,
                top_k as i32,
                top_p,
                seed as u32,
                (seed >> 32) as i32,
            )
            .expect("finite logits must sample");
            assert_eq!(
                gpu, expected,
                "temp={temperature} top_k={top_k} top_p={top_p} seed={seed:#x}"
            );
        }

        // Same configuration, several seeds: the RNG stream must move with it.
        for seed in [0u64, 1, 42, 0xDEAD_BEEF_1234_5678] {
            let gpu = dev
                .sample_on_device(logits_s.as_ref(), 1.0, 1.0, 0, seed)
                .expect("device sample");
            let expected =
                cpu_sample_logits(&logits, 1.0, 0, 1.0, seed as u32, (seed >> 32) as i32)
                    .expect("finite logits must sample");
            assert_eq!(gpu, expected, "unfiltered seed={seed:#x}");
        }
    }

    #[test]
    fn test_cuda_sample_on_device_greedy_shortcut_matches_cpu_argmax() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let vocab = 513usize;
        let mut logits = pseudo_random(7, vocab);
        // Tied maximum: the CPU argmax (`max_by`) resolves ties to the LAST
        // index, and the shortcut delegates to that exact rule.
        logits[100] = 50.0;
        logits[400] = 50.0;
        let logits_s = upload_f32(&dev, &logits, &[vocab]);
        let expected = cpu_argmax_last(&logits);
        assert_eq!(expected, 400, "test premise: tied max resolves to the last index");

        assert_eq!(
            dev.sample_on_device(logits_s.as_ref(), 0.0, 1.0, 0, 123)
                .expect("greedy sample"),
            expected,
            "temperature <= 0 must be the greedy shortcut"
        );
        assert_eq!(
            dev.sample_on_device(logits_s.as_ref(), 1.0, 1.0, 1, 123)
                .expect("greedy sample"),
            expected,
            "top_k == 1 with top_p >= 1 must be the greedy shortcut"
        );
    }

    #[test]
    fn test_cuda_sample_on_device_refuses_empty_and_non_finite_logits() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // Zero-length vocabulary: shape [0] with a small backing allocation.
        let empty =
            CudaStorage::alloc_gpu_bytes(&Shape::new(vec![0]), DType::F32, 4, dev.ordinal)
                .expect("alloc empty logits");
        let err = dev
            .sample_on_device(&empty, 1.0, 1.0, 0, 0)
            .expect_err("empty logits must be refused");
        assert!(err.to_string().contains("empty logits"), "{err}");

        for (label, bad) in [
            ("+inf", vec![0.0f32, f32::INFINITY, 1.0]),
            ("all -inf", vec![f32::NEG_INFINITY; 4]),
            ("all NaN", vec![f32::NAN; 4]),
        ] {
            let s = upload_f32(&dev, &bad, &[bad.len()]);
            let err = dev
                .sample_on_device(s.as_ref(), 1.0, 1.0, 0, 5)
                .expect_err("non-finite maximum must be refused");
            assert!(err.to_string().contains("non-finite maximum"), "{label}: {err}");
        }

        // A NaN among finite logits leaves a finite maximum: the default
        // samples (NaN never wins), so the device path must agree exactly.
        let mixed = vec![f32::NAN, 0.0, 1.0, 2.0, -1.0];
        let s = upload_f32(&dev, &mixed, &[mixed.len()]);
        let gpu = dev
            .sample_on_device(s.as_ref(), 0.9, 1.0, 0, 99)
            .expect("finite maximum must sample");
        let expected = cpu_sample_logits(&mixed, 0.9, 0, 1.0, 99, 0).expect("finite max");
        assert_eq!(gpu, expected, "NaN among finite logits");
    }

    /// Characterization: ragged vocabularies (not a multiple of the 256-thread
    /// block, including the degenerate 1) must thread the strided scans, the
    /// block reductions and the Gumbel draw exactly as the CPU mirror does.
    #[test]
    fn test_cuda_sample_on_device_characterizes_ragged_vocab() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        for &vocab in &[1usize, 2, 255, 257, 1000, 4097] {
            let logits: Vec<f32> = pseudo_random(0x5A66_ED00 + vocab as u64, vocab);
            let logits_s = upload_f32(&dev, &logits, &[vocab]);
            for &(temperature, top_k, top_p, seed) in &[
                (1.0f32, 0u32, 1.0f32, 11u64),
                (0.7, 8, 0.9, 22),
                (1.5, 0, 0.5, 33),
                (1.0, 1, 0.5, 44),
            ] {
                let gpu = dev
                    .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, seed)
                    .expect("device sample");
                let expected = cpu_sample_logits(
                    &logits,
                    temperature,
                    top_k as i32,
                    top_p,
                    seed as u32,
                    (seed >> 32) as i32,
                )
                .expect("finite logits must sample");
                assert_eq!(
                    gpu, expected,
                    "vocab={vocab} temp={temperature} top_k={top_k} top_p={top_p} seed={seed}"
                );
            }
        }
    }

    /// Characterization: a single logical token samples as itself.
    #[test]
    fn test_cuda_sample_on_device_characterizes_vocab_one() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let logits_s = upload_f32(&dev, &[0.25], &[1]);
        for &(temperature, top_k, top_p, seed) in &[
            (1.0f32, 0u32, 1.0f32, 1u64),
            (1.0, 0, 0.5, 2),
            (2.0, 1, 1.0, 3),
        ] {
            let gpu = dev
                .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, seed)
                .expect("single-token sample");
            assert_eq!(gpu, 0, "temp={temperature} top_k={top_k} top_p={top_p}");
        }
    }

    /// Characterization: one finite logit and the rest -inf. The infinite
    /// minimum collapses the bisection intervals (`mid` never exceeds `lo`),
    /// and the -inf candidates can never win the Gumbel draw.
    #[test]
    fn test_cuda_sample_on_device_characterizes_single_finite_logit() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let vocab = 300usize; // ragged: one full stride plus 44 threads
        let mut logits = vec![f32::NEG_INFINITY; vocab];
        logits[123] = 2.5;
        let logits_s = upload_f32(&dev, &logits, &[vocab]);
        for &(temperature, top_k, top_p, seed) in &[
            (1.0f32, 0u32, 1.0f32, 7u64),
            (1.0, 0, 0.9, 8),
            (0.5, 16, 0.8, 9),
            (1.0, 1, 0.5, 10),
        ] {
            let gpu = dev
                .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, seed)
                .expect("single-finite sample");
            let expected = cpu_sample_logits(
                &logits,
                temperature,
                top_k as i32,
                top_p,
                seed as u32,
                (seed >> 32) as i32,
            )
            .expect("finite maximum must sample");
            assert_eq!(
                gpu, expected,
                "temp={temperature} top_k={top_k} top_p={top_p} seed={seed}"
            );
        }
    }

    /// Stress parity across random (vocab, temperature, top_k, top_p, seed)
    /// combinations. The survivor-cache bisection only engages when the top-k
    /// pass (or a peaked distribution) leaves few enough survivors, so the
    /// sweep covers disabled and enabled top_k with ragged vocabularies.
    #[test]
    fn test_cuda_sample_on_device_randomized_parity_sweep() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let mut state = 0xC0FF_EE00_1234_5678u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        for case in 0..24 {
            let vocab = 1 + (next() as usize) % 3000;
            let logits: Vec<f32> = pseudo_random(0xA5A5 + case, vocab)
                .iter()
                .map(|x| x * 5.0)
                .collect();
            let logits_s = upload_f32(&dev, &logits, &[vocab]);
            let temperature = 0.25 + (next() % 16) as f32 * 0.25;
            let top_k = (next() % 4) as u32 * 32; // 0, 32, 64, 96
            let top_p = [1.0f32, 0.95, 0.9, 0.8, 0.5][(next() % 5) as usize];
            let seed = next() as u64;

            let gpu = dev
                .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, seed)
                .expect("device sample");
            let expected = cpu_sample_logits(
                &logits,
                temperature,
                top_k as i32,
                top_p,
                seed as u32,
                (seed >> 32) as i32,
            )
            .expect("finite logits must sample");
            assert_eq!(
                gpu, expected,
                "case {case}: vocab={vocab} temp={temperature} top_k={top_k} top_p={top_p} seed={seed:#x}"
            );
        }
    }

    /// Characterization: NaN entries among finite logits are skipped by the
    /// mass filters (the ported `s >= t_k` / `s >= mid` rules never accept
    /// NaN), so strict top_p/top_k still matches the CPU mirror exactly.
    #[test]
    fn test_cuda_sample_on_device_characterizes_nan_with_strict_filters() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let mixed = vec![f32::NAN, 0.0, 1.0, 2.0, -1.0, 0.5, f32::NAN, -2.0];
        let s = upload_f32(&dev, &mixed, &[mixed.len()]);
        for &(temperature, top_p, top_k, seed) in &[
            (1.0f32, 0.9f32, 0u32, 3u64),
            (0.7, 0.8, 4, 4),
            (1.0, 0.5, 0, 5),
        ] {
            let gpu = dev
                .sample_on_device(s.as_ref(), temperature, top_p, top_k, seed)
                .expect("finite maximum must sample");
            let expected = cpu_sample_logits(
                &mixed,
                temperature,
                top_k as i32,
                top_p,
                seed as u32,
                (seed >> 32) as i32,
            )
            .expect("finite maximum must sample");
            assert_eq!(
                gpu, expected,
                "temp={temperature} top_p={top_p} top_k={top_k} seed={seed}"
            );
        }
    }

    /// Timing evidence for CM-10 (faster sampler selection). Not a gate:
    /// run with `cargo test -p grim-backend-cuda --lib sampler_timing -- --ignored --nocapture`.
    /// Reports the full API cost per sample (launch + D2H + sync) on a 128k
    /// vocabulary, the size the single-block kernel is built for.
    #[test]
    #[ignore = "timing evidence, not a correctness gate"]
    fn test_cuda_sampler_timing_large_vocab() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let vocab = 131_072usize;
        let logits = pseudo_random(0x71E, vocab);
        let logits_s = upload_f32(&dev, &logits, &[vocab]);
        for &(temperature, top_k, top_p, label) in &[
            (1.0f32, 40u32, 0.9f32, "top_k=40 top_p=0.9"),
            (1.0, 0, 0.9, "top_p=0.9"),
            (1.0, 0, 1.0, "unfiltered"),
        ] {
            // Warm-up: JIT compile plus a resident copy of the row in L2.
            let _ = dev
                .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, 1)
                .expect("warmup sample");
            let iters = 20u32;
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                let _ = dev
                    .sample_on_device(logits_s.as_ref(), temperature, top_p, top_k, i as u64)
                    .expect("timed sample");
            }
            let per = t0.elapsed() / iters;
            println!("[sampler timing] vocab={vocab} {label}: {per:?}/sample");
        }
    }

    // ── sample_on_device_with_penalty ──────────────────────────────────

    /// Independent CPU loop for the shared repeat-penalty rule.
    fn cpu_apply_penalty(logits: &[f32], penalty: f32, history: &[u32]) -> Vec<f32> {
        if penalty <= 1.0 || history.is_empty() {
            return logits.to_vec();
        }
        let mut out = logits.to_vec();
        let mut seen = std::collections::HashSet::new();
        for &tok in history {
            if !seen.insert(tok) {
                continue;
            }
            let i = tok as usize;
            if i < out.len() {
                if out[i] < 0.0 {
                    out[i] *= penalty;
                } else {
                    out[i] /= penalty;
                }
            }
        }
        out
    }

    #[test]
    fn test_cuda_sample_on_device_with_penalty_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let vocab = 512usize;
        let base: Vec<f32> = pseudo_random(0xB1, vocab).iter().map(|x| x * 4.0).collect();
        // Duplicates, an out-of-range id and u32::MAX: dedup + unsigned bound.
        let history = [3u32, 1, 3, 511, 0, 999_999, u32::MAX, 7, 7];

        for &penalty in &[1.0f32, 1.5, 2.0] {
            for &(temperature, top_p, top_k, seed) in &[
                (0.0f32, 1.0f32, 0u32, 0u64),
                (1.0, 1.0, 0, 0x5EED),
                (0.8, 0.9, 32, 0xCAFE),
            ] {
                // The pre-pass mutates in place; use a fresh copy per case.
                let s = upload_f32(&dev, &base, &[vocab]);
                let got = dev
                    .sample_on_device_with_penalty(
                        s.as_ref(),
                        temperature,
                        top_p,
                        top_k,
                        seed,
                        penalty,
                        &history,
                    )
                    .expect("penalty sample");

                let penalized = cpu_apply_penalty(&base, penalty, &history);
                // Penalty math is exact IEEE arithmetic on both sides: compare bits.
                let readback = read_f32(s.as_ref());
                assert_eq!(readback.len(), penalized.len());
                for (i, (g, e)) in readback.iter().zip(penalized.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "penalty logits[{i}] p={penalty} (got {g}, want {e})"
                    );
                }

                let expected = if temperature <= 0.0 {
                    cpu_argmax_last(&penalized)
                } else {
                    cpu_sample_logits(
                        &penalized,
                        temperature,
                        top_k as i32,
                        top_p,
                        seed as u32,
                        (seed >> 32) as i32,
                    )
                    .expect("finite logits must sample")
                };
                assert_eq!(
                    got, expected,
                    "p={penalty} temp={temperature} top_k={top_k} top_p={top_p} seed={seed:#x}"
                );
            }
        }
    }

    // ── speculative_tree_verify ────────────────────────────────────────

    /// Strict-`>` argmax from index 0, exactly the kernel's row scan.
    fn step_argmax(target: &[f32], step: usize, vocab: usize) -> u32 {
        let row = &target[step * vocab..(step + 1) * vocab];
        let mut best = 0usize;
        for v in 1..vocab {
            if row[v] > row[best] {
                best = v;
            }
        }
        best as u32
    }

    #[test]
    fn test_cuda_speculative_tree_verify_matches_cpu_reference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (num_paths, max_path_len, vocab) = (9usize, 6usize, 50usize);
        let target = pseudo_random(0x7EE, max_path_len * vocab);

        // Build paths that accept a prefix of varying length: a step matches
        // the target argmax unless (p + step) % 3 == 0.
        let mut paths = vec![0u32; num_paths * max_path_len];
        let mut lens = vec![0u32; num_paths];
        for p in 0..num_paths {
            let len = (p * 3 + 1) % (max_path_len + 1);
            lens[p] = len as u32;
            for step in 0..len {
                let arg = step_argmax(&target, step, vocab);
                paths[p * max_path_len + step] = if (p + step) % 3 != 0 {
                    arg
                } else {
                    (arg + 1) % vocab as u32
                };
            }
        }

        let cp = upload_u32(&dev, &paths, &[num_paths, max_path_len]);
        let tl = upload_f32(&dev, &target, &[max_path_len, vocab]);
        let pl = upload_u32(&dev, &lens, &[num_paths]);
        let bpi = upload_u32(&dev, &[0], &[1]);
        let bal = upload_u32(&dev, &[0], &[1]);

        dev.speculative_tree_verify(
            cp.as_ref(),
            tl.as_ref(),
            pl.as_ref(),
            bpi.as_ref(),
            bal.as_ref(),
            num_paths,
            max_path_len,
            vocab,
        )
        .expect("tree verify launch");

        // CPU reference: longest accepted prefix per path, ties to the lowest id.
        let mut best_len = 0usize;
        let mut best_idx = 0usize;
        for p in 0..num_paths {
            let mut accepted = 0usize;
            for step in 0..(lens[p] as usize).min(max_path_len) {
                if paths[p * max_path_len + step] == step_argmax(&target, step, vocab) {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if p == 0 || accepted > best_len {
                best_len = accepted;
                best_idx = p;
            }
        }

        assert_eq!(read_u32(bpi.as_ref())[0], best_idx as u32, "best path index");
        assert_eq!(read_u32(bal.as_ref())[0], best_len as u32, "best accepted length");
    }

    #[test]
    fn test_cuda_speculative_tree_verify_all_rejected_picks_path_zero() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (num_paths, max_path_len, vocab) = (4usize, 3usize, 16usize);
        let target = pseudo_random(0xABC, max_path_len * vocab);
        // Every path starts on a token that is not the target argmax.
        let mut paths = vec![0u32; num_paths * max_path_len];
        for p in 0..num_paths {
            paths[p * max_path_len] = (step_argmax(&target, 0, vocab) + 1) % vocab as u32;
        }
        let lens = vec![2u32; num_paths];

        let cp = upload_u32(&dev, &paths, &[num_paths, max_path_len]);
        let tl = upload_f32(&dev, &target, &[max_path_len, vocab]);
        let pl = upload_u32(&dev, &lens, &[num_paths]);
        let bpi = upload_u32(&dev, &[7], &[1]);
        let bal = upload_u32(&dev, &[7], &[1]);

        dev.speculative_tree_verify(
            cp.as_ref(),
            tl.as_ref(),
            pl.as_ref(),
            bpi.as_ref(),
            bal.as_ref(),
            num_paths,
            max_path_len,
            vocab,
        )
        .expect("tree verify launch");

        assert_eq!(read_u32(bpi.as_ref())[0], 0, "no accepted path -> path 0");
        assert_eq!(read_u32(bal.as_ref())[0], 0, "no accepted tokens");
    }

    #[test]
    fn test_cuda_speculative_tree_verify_rejects_oversized_path_sets() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let cp = upload_u32(&dev, &[0], &[1, 1]);
        let tl = upload_f32(&dev, &[0.0], &[1, 1]);
        let pl = upload_u32(&dev, &[0], &[1]);
        let bpi = upload_u32(&dev, &[0], &[1]);
        let bal = upload_u32(&dev, &[0], &[1]);
        let err = dev
            .speculative_tree_verify(
                cp.as_ref(),
                tl.as_ref(),
                pl.as_ref(),
                bpi.as_ref(),
                bal.as_ref(),
                257,
                1,
                1,
            )
            .expect_err("257 paths must not be silently truncated");
        assert!(err.to_string().contains("256"), "{err}");
    }
}
