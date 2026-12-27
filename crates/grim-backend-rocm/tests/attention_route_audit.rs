//! Route audit for the multi-row Q8_1 attention legs.
//!
//! A numeric parity run cannot tell the kernels apart, and the route counters are
//! the only evidence of which kernel served a shape. `grim_qkv_attention_dev_q81_gqa_splitk`
//! is the row-sharing kernel: one CTA holds up to `MAX_Q_PER_WAVE * waves` query
//! slots and reads each KV tile once for all of them. The per-row
//! `grim_qkv_attention_q81kv` reads the KV range once per row.
//!
//! The original row-sharing kernel was measured WRONG for the second verify
//! row (host-reference: row 0 exact, row 1 off by 0.0887 at m=2) because a
//! wave's invalid m slots poisoned its j-range with 0 and each wave walked a
//! different range over the CTA-shared tile. It is still gated to
//! `seq_len == 1`; verify widths now take the corrected multi-slot kernel
//! `grim_qkv_attention_dev_q81_gqa_splitk_mrows` (flash_decode.rs), whose
//! every row is bitwise equal to a one-row launch at that row's own KV length
//! (see `gqa_splitk_mrows_bitwise_matches_single_row`). The numeric test
//! judges both legs against a host reference so a failure names the wrong leg.
//!
//! Run: GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm \
//!      --test attention_route_audit -- --nocapture --test-threads=1

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Pack f32 activations into grim's Q8_1 block layout:
/// `fp16 d | fp16 sum | int8 qs[32]`, `d = amax/127`.
fn q8_1_pack(a: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(a.len() / 32 * 36);
    for ch in a.chunks(32) {
        let amax = ch.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = if amax > 1e-9 { amax / 127.0 } else { 0.0 };
        let hd = half::f16::from_f32(d);
        out.extend_from_slice(&hd.to_bits().to_le_bytes());
        let q: Vec<i8> = ch
            .iter()
            .map(|v| {
                if d > 0.0 {
                    (v / d).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                }
            })
            .collect();
        let sum: f32 = q.iter().map(|&x| x as f32).sum();
        let hs = half::f16::from_f32(sum * d);
        out.extend_from_slice(&hs.to_bits().to_le_bytes());
        out.extend(q.iter().map(|&x| x as u8));
    }
    out
}

/// Inverse of [`q8_1_pack`] for the host reference.
fn q8_1_unpack(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 36 * 32);
    for b in bytes.chunks_exact(36) {
        let d = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        for i in 0..32 {
            out.push(b[4 + i] as i8 as f32 * d);
        }
    }
    out
}

#[test]
fn verify_widths_reach_the_row_sharing_kernel()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads, head_dim, kv_seq_len) = (8usize, 2usize, 256usize, 64usize);
    let kv_elems = kv_seq_len * num_kv_heads * head_dim;
    let k_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.01).sin()).collect();
    let v_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.013).cos()).collect();
    let k_bytes = q8_1_pack(&k_host);
    let v_bytes = q8_1_pack(&v_host);

    for m in [2usize, 3, 4, 8] {
        let q_host: Vec<f32> = (0..m * num_heads * head_dim)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let q_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&q_host),
            &Shape::new(vec![m, num_heads * head_dim]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let k_st = MemoryOps::from_cpu_bytes(
            &dev,
            &k_bytes,
            &Shape::new(vec![k_bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        let v_st = MemoryOps::from_cpu_bytes(
            &dev,
            &v_bytes,
            &Shape::new(vec![v_bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;

        grim_backend_rocm::reset_kernel_route_counters();
        let (out, h) = dev.qkv_attention_q81(
            as_rocm(q_st.as_ref()).unwrap(),
            as_rocm(k_st.as_ref()).unwrap(),
            as_rocm(v_st.as_ref()).unwrap(),
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &Shape::new(vec![m, num_heads, head_dim]),
            false,
        )?;
        h.synchronize()?;

        let vals = as_rocm(out.as_ref()).unwrap().copy_to_host()?;
        let vals: Vec<f32> = vals
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| *v != 0.0),
            "m={m}: attention output is not finite and nonzero"
        );

        let gqa =
            grim_backend_rocm::rocm_kernel_route_counter("grim_qkv_attention_dev_q81_gqa_splitk");
        let gqa_mrows = grim_backend_rocm::rocm_kernel_route_counter(
            "grim_qkv_attention_dev_q81_gqa_splitk_mrows",
        );
        let per_row = grim_backend_rocm::rocm_kernel_route_counter("grim_qkv_attention_q81kv");
        let routes: Vec<String> = grim_backend_rocm::kernel_route_snapshot()
            .into_iter()
            .filter(|(_, c)| *c > 0)
            .map(|(k, c)| format!("{k}x{c}"))
            .collect();
        eprintln!(
            "[attn-route] m={m} gqa={gqa} gqa_mrows={gqa_mrows} per_row={per_row} routes={routes:?}"
        );
        assert_eq!(
            gqa, 0,
            "m={m}: the original split-K kernel is gated to seq_len==1"
        );
        if m == 1 {
            assert_eq!(
                gqa_mrows, 0,
                "m=1 keeps the established eager split-K kernel"
            );
        } else {
            assert!(
                gqa_mrows > 0,
                "m={m}: the corrected multi-slot split-K kernel must serve verify widths (routes={routes:?})"
            );
        }
    }
    Ok(())
}

/// Parity between the row-sharing kernel and the per-row oracle.
///
/// The two reduce in different orders (split-K tree vs per-row), so bit
/// equality is not the contract. The bound is the model-logit tolerance the
/// M-row graph test already uses (qwen35_m_row_parity.rs, `max_diff > 1e-2`),
/// reused here as a conservative UPPER bound for an attention-output
/// comparison - it is not a measured attention bound.
///
/// The case list covers both z-blocks of the corrected kernel (24 q-slots per
/// CTA, so m=8 with q_per_kv=4 = 32 slots needs grid.z=2) and a long KV (4096)
/// so the SPLIT_K=64 partition is long enough to exercise multi-tile ranges.
#[test]
fn gqa_splitk_matches_per_row_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads, head_dim) = (8usize, 2usize, 256usize);
    for (m, kv_seq_len) in [
        (1usize, 64usize),
        (2, 64),
        (3, 64),
        (4, 64),
        (8, 64),
        (8, 4096),
    ] {
        let kv_elems = kv_seq_len * num_kv_heads * head_dim;
        let k_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.01).sin()).collect();
        let v_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.013).cos()).collect();
        let k_bytes = q8_1_pack(&k_host);
        let v_bytes = q8_1_pack(&v_host);
        let q_host: Vec<f32> = (0..m * num_heads * head_dim)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let q_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&q_host),
            &Shape::new(vec![m, num_heads * head_dim]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let k_st = MemoryOps::from_cpu_bytes(
            &dev,
            &k_bytes,
            &Shape::new(vec![k_bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        let v_st = MemoryOps::from_cpu_bytes(
            &dev,
            &v_bytes,
            &Shape::new(vec![v_bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        let out_shape = Shape::new(vec![m, num_heads, head_dim]);
        let run = || -> Result<(Vec<f32>, u64, u64), Box<dyn std::error::Error + Send + Sync>> {
            grim_backend_rocm::reset_kernel_route_counters();
            let (out, h) = dev.qkv_attention_q81(
                as_rocm(q_st.as_ref()).unwrap(),
                as_rocm(k_st.as_ref()).unwrap(),
                as_rocm(v_st.as_ref()).unwrap(),
                // cache_offset is the already-cached prefix: the m query rows
                // occupy positions prefix..prefix+m-1, which is how the real
                // caller uses it (0 with kv_seq_len=64 makes the scalar leg's
                // causal limit abs_i+1 disagree with the gqa leg's by design).
                num_kv_heads,
                kv_seq_len,
                (kv_seq_len - m) as u32,
                None,
                &out_shape,
                false,
            )?;
            h.synchronize()?;
            let eager = grim_backend_rocm::rocm_kernel_route_counter(
                "grim_qkv_attention_dev_q81_gqa_splitk",
            );
            let mrows = grim_backend_rocm::rocm_kernel_route_counter(
                "grim_qkv_attention_dev_q81_gqa_splitk_mrows",
            );
            let vals = as_rocm(out.as_ref()).unwrap().copy_to_host()?;
            Ok((
                vals.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                eager,
                mrows,
            ))
        };

        // default: the row-sharing kernel (asserted by the route test above)
        let (got, got_eager, got_mrows) = run()?;
        // oracle: force the per-row leg (read per launch)
        let prev = std::env::var("GRIM_GQA_SPLITK").ok();
        unsafe { std::env::set_var("GRIM_GQA_SPLITK", "0") };
        let want = run();
        unsafe {
            match &prev {
                Some(v) => std::env::set_var("GRIM_GQA_SPLITK", v),
                None => std::env::remove_var("GRIM_GQA_SPLITK"),
            }
        }
        let (want, want_eager, want_mrows) = want?;
        // The ORIGINAL eager split-K kernel is correct for one row only, so it
        // stays gated off for verify widths; those widths are served by the
        // corrected multi-slot kernel instead. Count both entries so a failure
        // names the leg that served the shape.
        if m == 1 {
            assert!(
                got_eager > 0,
                "m=1 default must take the eager split-K kernel"
            );
        } else {
            assert_eq!(
                got_eager, 0,
                "m={m}: the original eager split-K kernel is gated off for verify rows"
            );
            assert!(
                got_mrows > 0,
                "m={m}: the corrected multi-slot split-K kernel must serve verify rows"
            );
        }
        assert_eq!(
            want_eager + want_mrows,
            0,
            "per-row oracle must never take split-K"
        );

        // Third reference: host attention over the DEQUANTIZED Q8_1 K/V, so a
        // disagreement tells us which leg is wrong instead of assuming.
        let k_deq = q8_1_unpack(&k_bytes);
        let v_deq = q8_1_unpack(&v_bytes);
        let q_per_kv = num_heads / num_kv_heads;
        let offset = kv_seq_len - m;
        let mut host_ref = vec![0.0f32; m * num_heads * head_dim];
        for row in 0..m {
            let pos = (offset + row).min(kv_seq_len - 1);
            for h in 0..num_heads {
                let kvh = h / q_per_kv;
                let mut mx = f64::NEG_INFINITY;
                let mut sum = 0.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for j in 0..=pos {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q_host[row * num_heads * head_dim + h * head_dim + d] as f64
                            * k_deq[j * num_kv_heads * head_dim + kvh * head_dim + d] as f64;
                    }
                    dot /= (head_dim as f64).sqrt();
                    let mn = mx.max(dot);
                    let alpha = (mx - mn).exp();
                    let p = (dot - mn).exp();
                    sum = sum * alpha + p;
                    mx = mn;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha
                            + p * v_deq[j * num_kv_heads * head_dim + kvh * head_dim + d] as f64;
                    }
                }
                for d in 0..head_dim {
                    host_ref[row * num_heads * head_dim + h * head_dim + d] = (acc[d] / sum) as f32;
                }
            }
        }
        let err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let got_vs_ref = err(&got, &host_ref);
        let want_vs_ref = err(&want, &host_ref);
        let row = |a: &[f32], b: &[f32], r: usize| -> f32 {
            let s = r * num_heads * head_dim..(r + 1) * num_heads * head_dim;
            a[s.clone()]
                .iter()
                .zip(b[s].iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let per_row: Vec<(f32, f32)> = (0..m)
            .map(|r| (row(&got, &host_ref, r), row(&want, &host_ref, r)))
            .collect();
        eprintln!(
            "[attn-parity] m={m} splitk_vs_host={got_vs_ref} perrow_vs_host={want_vs_ref} rows(splitk,perrow)={per_row:?}"
        );

        // Policy arm: the same per-row oracle through the small-M policy
        // handle (no env), proving the knob is policy-backed.
        let policy_off = std::sync::Arc::new(grim_core::small_m::SmallMPolicyCell::new({
            let mut p =
                grim_core::small_m::SmallMPolicy::seed(grim_core::small_m::ModelFlavor::Qwen4);
            p.family.attn_splitk = false;
            p
        }));
        let (policy_want, policy_eager, policy_mrows) =
            grim_core::small_m::with_small_m_policy(&policy_off, run)?;
        assert_eq!(
            policy_eager + policy_mrows,
            0,
            "m={m}: policy attn_splitk=false must not take split-K"
        );
        let policy_diff = policy_want
            .iter()
            .zip(want.iter())
            .map(|(p, w)| (p - w).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[attn-parity] m={m} policy_vs_env_oracle max_diff={policy_diff}");
        assert!(
            policy_diff <= 1e-4,
            "m={m}: policy arm diverged from the per-row oracle ({policy_diff})"
        );

        assert!(
            want.iter().all(|v| v.is_finite()) && want.iter().any(|v| *v != 0.0),
            "m={m}: per-row oracle is not finite and nonzero"
        );
        let max_diff = got
            .iter()
            .zip(want.iter())
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        let amax = want.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        eprintln!("[attn-parity] m={m} max_diff={max_diff} amax={amax}");
        // Both legs are judged against the host reference, so a failure names
        // the wrong leg instead of just "they disagree".
        assert!(
            want_vs_ref <= 1e-4,
            "m={m}: per-row oracle disagrees with the host reference ({want_vs_ref})"
        );
        assert!(
            got_vs_ref <= 1e-4,
            "m={m}: gqa_splitk disagrees with the host reference ({got_vs_ref})"
        );
        let _ = max_diff;
    }
    Ok(())
}

/// Row-sharing timing at a long-context decode shape: m=4, 32k KV rows.
/// Printed, not asserted - the A/B against the 12-slot mapping is the evidence.
#[test]
fn gqa_splitk_row_sharing_timing() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads, head_dim, kv_seq_len, m) =
        (8usize, 2usize, 256usize, 32768usize, 4usize);
    let kv_elems = kv_seq_len * num_kv_heads * head_dim;
    let k_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.01).sin()).collect();
    let v_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.013).cos()).collect();
    let k_bytes = q8_1_pack(&k_host);
    let v_bytes = q8_1_pack(&v_host);
    let q_host: Vec<f32> = (0..m * num_heads * head_dim)
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let q_st = MemoryOps::from_cpu_bytes(
        &dev,
        f32_bytes(&q_host),
        &Shape::new(vec![m, num_heads * head_dim]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    let k_st = MemoryOps::from_cpu_bytes(
        &dev,
        &k_bytes,
        &Shape::new(vec![k_bytes.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )?;
    let v_st = MemoryOps::from_cpu_bytes(
        &dev,
        &v_bytes,
        &Shape::new(vec![v_bytes.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )?;
    let out_shape = Shape::new(vec![m, num_heads, head_dim]);
    let time_leg = || -> Result<f64, Box<dyn std::error::Error + Send + Sync>> {
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                let (_o, h) = dev.qkv_attention_q81(
                    as_rocm(q_st.as_ref()).unwrap(),
                    as_rocm(k_st.as_ref()).unwrap(),
                    as_rocm(v_st.as_ref()).unwrap(),
                    num_kv_heads,
                    kv_seq_len,
                    (kv_seq_len - m) as u32,
                    None,
                    &out_shape,
                    false,
                )?;
                h.synchronize()?;
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 5.0);
        }
        Ok(best)
    };
    let shared = time_leg()?;
    // Per-row leg (split-K off): the same window read once per row.
    let prev = std::env::var("GRIM_GQA_SPLITK").ok();
    unsafe { std::env::set_var("GRIM_GQA_SPLITK", "0") };
    let per_row = time_leg();
    unsafe {
        match &prev {
            Some(v) => std::env::set_var("GRIM_GQA_SPLITK", v),
            None => std::env::remove_var("GRIM_GQA_SPLITK"),
        }
    }
    let per_row = per_row?;
    eprintln!(
        "[attn-timing] m={m} kv={kv_seq_len} shared={shared:.1} us per_row={per_row:.1} us speedup={:.2}x",
        per_row / shared
    );
    Ok(())
}

/// I5: the corrected multi-slot split-K path is bitwise per row.
///
/// For each verify width the production entry (`qkv_attention_q81`, default
/// policy) serves the whole window through
/// `grim_qkv_attention_dev_q81_gqa_splitk_mrows`; every row must equal a
/// one-row launch of the same kernel at that row's own KV length
/// (`kv_seq_len - m + 1 + r`), to the bit. This is the gate the old
/// row-sharing kernel could not pass (row 1 was off by 0.0887 at m=2), and it
/// is stronger than the 1e-4 oracle bound because the partition and the merge
/// order of each row are identical to the single-row launch.
#[test]
fn gqa_splitk_mrows_bitwise_matches_single_row()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads, head_dim, kv_seq_len) = (8usize, 2usize, 256usize, 768usize);
    let kv_elems = kv_seq_len * num_kv_heads * head_dim;
    let k_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.01).sin()).collect();
    let v_host: Vec<f32> = (0..kv_elems).map(|i| (i as f32 * 0.013).cos()).collect();
    let k_bytes = q8_1_pack(&k_host);
    let v_bytes = q8_1_pack(&v_host);
    let k_st = MemoryOps::from_cpu_bytes(
        &dev,
        &k_bytes,
        &Shape::new(vec![k_bytes.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )?;
    let v_st = MemoryOps::from_cpu_bytes(
        &dev,
        &v_bytes,
        &Shape::new(vec![v_bytes.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )?;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let k_ptr = as_rocm(k_st.as_ref())?.device_ptr_checked()?;
    let v_ptr = as_rocm(v_st.as_ref())?.device_ptr_checked()?;

    for m in [2usize, 3, 4, 8] {
        let q_host: Vec<f32> = (0..m * num_heads * head_dim)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let q_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&q_host),
            &Shape::new(vec![m, num_heads * head_dim]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        grim_backend_rocm::reset_kernel_route_counters();
        let (out, h) = dev.qkv_attention_q81(
            as_rocm(q_st.as_ref())?,
            as_rocm(k_st.as_ref())?,
            as_rocm(v_st.as_ref())?,
            num_kv_heads,
            kv_seq_len,
            (kv_seq_len - m) as u32,
            None,
            &Shape::new(vec![m, num_heads, head_dim]),
            false,
        )?;
        h.synchronize()?;
        let routed = grim_backend_rocm::rocm_kernel_route_counter(
            "grim_qkv_attention_dev_q81_gqa_splitk_mrows",
        );
        assert!(
            routed > 0,
            "m={m}: the corrected split-K kernel must serve the window"
        );
        let got_raw = as_rocm(out.as_ref())?.copy_to_host()?;
        let got: Vec<f32> = got_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let q_ptr = as_rocm(q_st.as_ref())?.device_ptr_checked()?;
        for r in 0..m {
            let kv_r = kv_seq_len - m + 1 + r;
            let row_q_ptr = q_ptr + (r * num_heads * head_dim * 4) as u64;
            let row_out = grim_tensor::CoreTensorOps::zeros(
                &dev,
                &Shape::new(vec![num_heads * head_dim]),
                DType::F32,
            )?;
            let row_out_ptr = as_rocm(row_out.as_ref())?.device_ptr_checked()?;
            dev.launch_qkv_attention_q81_gqa_splitk_mrows(
                row_q_ptr,
                k_ptr,
                v_ptr,
                row_out_ptr,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                1,
                kv_r as i32,
                inv_sqrt_d,
            )?;
            dev.synchronize();
            let want_raw = as_rocm(row_out.as_ref())?.copy_to_host()?;
            let want: Vec<f32> = want_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let got_row = &got[r * num_heads * head_dim..(r + 1) * num_heads * head_dim];
            let ndiff = got_row
                .iter()
                .zip(want.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let max_abs = got_row
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let amax = want.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            eprintln!(
                "[attn-mrows] m={m} row={r} kv={kv_r}: ndiff={ndiff}/{} max_abs={max_abs:.3e} amax={amax:.3e}",
                got_row.len()
            );
            assert!(
                amax > 0.0,
                "m={m} row={r}: oracle output is all zero - gate would be vacuous"
            );
            assert_eq!(
                ndiff, 0,
                "m={m} row={r} (kv {kv_r}) is not bitwise equal to the single-row launch \
                 (max_abs={max_abs:.3e})"
            );
        }
    }
    Ok(())
}
