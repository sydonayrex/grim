//! Route audit for the multi-row Q8_1 attention legs.
//!
//! A numeric parity run cannot tell the kernels apart, and the route counters are
//! the only evidence of which kernel served a shape. `grim_qkv_attention_dev_q81_gqa_splitk`
//! is the row-sharing kernel: one CTA holds up to `MAX_Q_PER_WAVE * waves` query
//! slots and reads each KV tile once for all of them. The per-row
//! `grim_qkv_attention_q81kv` reads the KV range once per row. Every verify
//! width the decode path can use (m=2..8) must reach the sharing kernel.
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

#[test]
fn verify_widths_reach_the_row_sharing_kernel(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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
            &dev, f32_bytes(&q_host), &Shape::new(vec![m, num_heads * head_dim]),
            DType { arith: ArithType::F32, storage: Storage::Native },
        )?;
        let k_st = MemoryOps::from_cpu_bytes(
            &dev, &k_bytes, &Shape::new(vec![k_bytes.len()]),
            DType { arith: ArithType::U8, storage: Storage::Native },
        )?;
        let v_st = MemoryOps::from_cpu_bytes(
            &dev, &v_bytes, &Shape::new(vec![v_bytes.len()]),
            DType { arith: ArithType::U8, storage: Storage::Native },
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

        let gqa = grim_backend_rocm::rocm_kernel_route_counter(
            "grim_qkv_attention_dev_q81_gqa_splitk",
        );
        let per_row = grim_backend_rocm::rocm_kernel_route_counter("grim_qkv_attention_q81kv");
        let routes: Vec<String> = grim_backend_rocm::kernel_route_snapshot()
            .into_iter()
            .filter(|(_, c)| *c > 0)
            .map(|(k, c)| format!("{k}x{c}"))
            .collect();
        eprintln!("[attn-route] m={m} gqa={gqa} per_row={per_row} routes={routes:?}");
        assert_eq!(
            gqa, 1,
            "m={m}: verify width must reach the row-sharing gqa_splitk kernel (per_row={per_row})"
        );
        assert_eq!(per_row, 0, "m={m}: the per-row kernel must not serve a verify width");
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
#[test]
fn gqa_splitk_matches_per_row_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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

    for m in [1usize, 2, 3, 4] {
        let q_host: Vec<f32> = (0..m * num_heads * head_dim)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let q_st = MemoryOps::from_cpu_bytes(
            &dev, f32_bytes(&q_host), &Shape::new(vec![m, num_heads * head_dim]),
            DType { arith: ArithType::F32, storage: Storage::Native },
        )?;
        let k_st = MemoryOps::from_cpu_bytes(
            &dev, &k_bytes, &Shape::new(vec![k_bytes.len()]),
            DType { arith: ArithType::U8, storage: Storage::Native },
        )?;
        let v_st = MemoryOps::from_cpu_bytes(
            &dev, &v_bytes, &Shape::new(vec![v_bytes.len()]),
            DType { arith: ArithType::U8, storage: Storage::Native },
        )?;
        let out_shape = Shape::new(vec![m, num_heads, head_dim]);
        let run = || -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
            let (out, h) = dev.qkv_attention_q81(
                as_rocm(q_st.as_ref()).unwrap(),
                as_rocm(k_st.as_ref()).unwrap(),
                as_rocm(v_st.as_ref()).unwrap(),
                // cache_offset is the already-cached prefix: the m query rows
                // occupy positions prefix..prefix+m-1, which is how the real
                // caller uses it (0 with kv_seq_len=64 makes the scalar leg's
                // causal limit abs_i+1 disagree with the gqa leg's by design).
                num_kv_heads, kv_seq_len, (kv_seq_len - m) as u32, None, &out_shape, false,
            )?;
            h.synchronize()?;
            let vals = as_rocm(out.as_ref()).unwrap().copy_to_host()?;
            Ok(vals.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };

        // default: the row-sharing kernel (asserted by the route test above)
        let got = run()?;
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
        let want = want?;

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
        // Measured ~1e-7; the bar is 1e-4 so a reduction-order change or a
        // dropped row cannot hide inside it.
        assert!(
            max_diff <= 1e-4,
            "m={m}: gqa_splitk diverges from the per-row oracle (max_diff={max_diff} amax={amax})"
        );
    }
    Ok(())
}

/// Row-sharing timing at a long-context decode shape: m=4, 32k KV rows.
/// Printed, not asserted - the A/B against the 12-slot mapping is the evidence.
#[test]
fn gqa_splitk_row_sharing_timing(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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
    let q_host: Vec<f32> = (0..m * num_heads * head_dim).map(|i| (i as f32 * 0.017).sin()).collect();
    let q_st = MemoryOps::from_cpu_bytes(
        &dev, f32_bytes(&q_host), &Shape::new(vec![m, num_heads * head_dim]),
        DType { arith: ArithType::F32, storage: Storage::Native },
    )?;
    let k_st = MemoryOps::from_cpu_bytes(
        &dev, &k_bytes, &Shape::new(vec![k_bytes.len()]),
        DType { arith: ArithType::U8, storage: Storage::Native },
    )?;
    let v_st = MemoryOps::from_cpu_bytes(
        &dev, &v_bytes, &Shape::new(vec![v_bytes.len()]),
        DType { arith: ArithType::U8, storage: Storage::Native },
    )?;
    let out_shape = Shape::new(vec![m, num_heads, head_dim]);
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            let (_o, h) = dev.qkv_attention_q81(
                as_rocm(q_st.as_ref()).unwrap(),
                as_rocm(k_st.as_ref()).unwrap(),
                as_rocm(v_st.as_ref()).unwrap(),
                num_kv_heads, kv_seq_len, (kv_seq_len - m) as u32, None, &out_shape, false,
            )?;
            h.synchronize()?;
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 5.0);
    }
    eprintln!("[attn-timing] m={m} kv={kv_seq_len} best={best:.1} us");
    Ok(())
}
