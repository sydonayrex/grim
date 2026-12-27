//! Q4 integration test & A/B benchmark: `qsa_device_gather_attention` vs host oracle
//! (`masked_gqa_attention`) at 1k and 19k context on ROCm Card 1.

use std::time::Instant;

use grim_backend_cpu::cpu_tensor;
use grim_core::error::Result as GrimResult;
use grim_tensor::{Device, Shape};

use grim_models_transformer::qwen4exp_flash_next::{
    qsa_device_gather_attention, qsa_device_gather_attention_arena,
    qsa_device_select_and_gather_k8v4, qsa_device_select_host_indices, Qwen38DevKvArena,
};
use grim_models_transformer::qwen4exp_qsa::{build_top_k_mask, masked_gqa_attention};

fn lcg_signed(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

#[ignore = "ROCm Card 1 QSA device gather parity (1k & 19k) + 12-layer decode A/B"]
#[test]
fn qsa_device_gather_matches_host_oracle_at_1k_and_19k() -> GrimResult<()> {
    let dev = Device::Rocm(0);
    // Exact Flash-Next full-attention geometry
    let num_heads = 24usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let q_stride = num_heads * head_dim; // 6144
    let kv_stride = num_kv_heads * head_dim; // 512

    let median3 = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    for (label, kv_len, n_ids) in [("1k", 1024usize, 256usize), ("19k", 19456usize, 2048usize)] {
        let q_vec = lcg_signed(101, q_stride, 0.25);
        let k_vec = lcg_signed(202, kv_len * kv_stride, 0.25);
        let v_vec = lcg_signed(303, kv_len * kv_stride, 0.25);

        // Deterministic top-k selection spread across [0, kv_len)
        let step = (kv_len / n_ids).max(1);
        let sel: Vec<usize> = (0..n_ids).map(|i| (i * step) % kv_len).collect();
        assert_eq!(sel.len(), n_ids);

        let mask = build_top_k_mask(kv_len, &sel, None)?;
        let host_out = masked_gqa_attention(
            &q_vec,
            &k_vec,
            &v_vec,
            num_heads,
            num_kv_heads,
            head_dim,
            1,
            kv_len,
            kv_len - 1,
            &mask,
        )?;

        let q_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(q_vec, Shape::new(vec![1, q_stride])),
            &dev,
        )?;
        let k_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(k_vec, Shape::new(vec![kv_len, kv_stride])),
            &dev,
        )?;
        let v_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(v_vec, Shape::new(vec![kv_len, kv_stride])),
            &dev,
        )?;

        let dev_out_t = qsa_device_gather_attention(
            &q_dev,
            &k_dev,
            &v_dev,
            &sel,
            num_heads,
            num_kv_heads,
            head_dim,
        )?;
        grim_backend_rocm::RocmDevice::shared(0).synchronize();
        let dev_out = dev_out_t.to_vec_f32()?;

        let max_diff = dev_out
            .iter()
            .zip(host_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[Q4-PARITY] ctx={label} (kv_len={kv_len}, n_ids={n_ids}): max_abs_diff={max_diff:.6e}");
        assert!(max_diff <= 1e-4, "ctx={label}: max_abs_diff={max_diff} > 1e-4");

        // 3-run A/B for 12 QSA layers (Flash-Next has 12 full-attention layers)
        let mut dev_runs = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..12 {
                let _ = qsa_device_gather_attention(
                    &q_dev,
                    &k_dev,
                    &v_dev,
                    &sel,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                )?;
            }
            grim_backend_rocm::RocmDevice::shared(0).synchronize();
            dev_runs.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut host_runs = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..12 {
                let qh = q_dev.to_vec_f32()?;
                let kh = k_dev.to_vec_f32()?;
                let vh = v_dev.to_vec_f32()?;
                let ho = masked_gqa_attention(
                    &qh,
                    &kh,
                    &vh,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    1,
                    kv_len,
                    kv_len - 1,
                    &mask,
                )?;
                let _ = grim_nn::modules::move_to_device(
                    &cpu_tensor(ho, Shape::new(vec![1, q_stride])),
                    &dev,
                )?;
            }
            grim_backend_rocm::RocmDevice::shared(0).synchronize();
            host_runs.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        eprintln!(
            "[Q4-BENCH] ctx={label} 12-layer QSA host_runs={host_runs:?} ms (median={:.3} ms), dev_runs={dev_runs:?} ms (median={:.3} ms)",
            median3(host_runs.clone()),
            median3(dev_runs.clone())
        );
    }
    Ok(())
}

/// Host replica of fp16 round-to-nearest-even, returned as f32 - what
/// `__float2half` + `__half2float` does to a block scale.
fn f16_rne(x: f32) -> f32 {
    let b = x.to_bits();
    let sign = b & 0x8000_0000;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return x;
    }
    if exp == 0 {
        return 0.0;
    }
    let e16 = exp - 127 + 15;
    if e16 <= 0 {
        // f16 subnormal (or zero): value = m * 2^-24, m in [0, 1024).
        let unit = 2f64.powi(-24);
        let m = ((x.abs() as f64) / unit).round_ties_even();
        let v = (m * unit) as f32;
        return if sign != 0 { -v } else { v };
    }
    let mut h = (sign >> 16) | ((e16 as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    let sgn = h & 0x8000;
    let e = (h >> 10) & 0x1F;
    let m = h & 0x3FF;
    f32::from_bits((sgn << 16) | (((e as i32) - 15 + 127) as u32) << 23 | (m << 13))
}

/// Host replica of `grim_kv_append_q81` + the K8 decode: per 32 elements,
/// `d = amax/127` (fp16-stored), `code = rn(v/d)` clamped to int8.
fn k8_round_trip(k: &[f32]) -> Vec<f32> {
    let mut out = k.to_vec();
    for chunk in out.chunks_mut(32) {
        let amax = chunk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = if amax / 127.0 > 1e-30 { amax / 127.0 } else { 1e-30 };
        let d16 = f16_rne(d);
        for x in chunk.iter_mut() {
            let q = (*x / d).round_ties_even().clamp(-127.0, 127.0);
            *x = d16 * q;
        }
    }
    out
}

/// Host replica of `grim_kv_append_q41` + the V4 decode: per 32 elements,
/// `d = (max-min)/15`, `m = min` (both fp16-stored), `code = rn((v-min)/d)`.
fn v4_round_trip(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    for chunk in out.chunks_mut(32) {
        let vmin = chunk.iter().copied().fold(f32::INFINITY, f32::min);
        let vmax = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let d = (vmax - vmin) / 15.0;
        let inv = if d > 1e-30 { 1.0 / d } else { 0.0 };
        let d16 = f16_rne(d);
        let m16 = f16_rne(vmin);
        for x in chunk.iter_mut() {
            let q = ((*x - vmin) * inv).round_ties_even().clamp(0.0, 15.0);
            *x = d16 * q + m16;
        }
    }
    out
}

/// Regression gate for the K8V4 arena past `indexer_top_k`: `append` writes
/// only the quantized `k_k8`/`v_v4` arenas (`arena.k`/`arena.v` are `[1,1]`
/// dummies by design), so the decode gather must dequantize from the k8v4
/// arenas - `qsa_device_gather_attention_arena` dispatches exactly that.
///
/// ORACLE: the host attention over the K8V4 ROUND-TRIPPED K/V (host replica of
/// the append kernels' quantize: per-32 block, fp16 scale with RNE rounding,
/// int8 K codes, 4-bit V codes with min). Comparing against the raw f32 K/V
/// would only measure the quantization error, not gather correctness.
/// Growth at the size where the 16.8k prefill failed: cap 8192 (initial clamp)
/// then appending past it. Guards the f32-mirror growth copy.
#[ignore = "ROCm K8V4 arena growth at the long-context size"]
#[test]
fn arena_growth_past_the_initial_clamp_is_copyable() -> GrimResult<()> {
    // Both cards: the long-context fault was observed on GPU index 1.
    for dev in [Device::Rocm(0), Device::Rocm(1)] {
    let (num_kv_heads, head_dim) = (2usize, 256usize);
    let kv_stride = num_kv_heads * head_dim;
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "8192") };
    let mut arena = Qwen38DevKvArena::new_empty(&dev, kv_stride, num_kv_heads, head_dim)?;
    unsafe { std::env::remove_var("GRIM_KV_CACHE_LEN") };
    assert_eq!(arena.cap, 8192);
    let up = |buf: Vec<f32>, n: usize| -> GrimResult<grim_tensor::Tensor> {
        Ok(grim_nn::modules::move_to_device(&cpu_tensor(buf, Shape::new(vec![n, kv_stride])), &dev)?)
    };
    let r1 = 6738usize;
    let k1 = lcg_signed(211, r1 * kv_stride, 0.25);
    let v1 = lcg_signed(212, r1 * kv_stride, 0.25);
    arena.append(&up(k1, r1)?, &up(v1, r1)?, r1)?;
    let r2 = 3369usize;
    let k2 = lcg_signed(213, r2 * kv_stride, 0.25);
    let v2 = lcg_signed(214, r2 * kv_stride, 0.25);
    arena.append(&up(k2, r2)?, &up(v2, r2)?, r2)?;
    grim_backend_rocm::RocmDevice::shared(0).synchronize();
    assert_eq!(arena.len, r1 + r2);
    } // for dev
    Ok(())
}

#[ignore = "ROCm QSA gather parity over the K8V4 device KV arena"]
#[test]
fn qsa_arena_gather_matches_host_past_2048_cells() -> GrimResult<()> {
    let dev = Device::Rocm(0);
    let num_heads = 24usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let kv_stride = num_kv_heads * head_dim;
    let q_stride = num_heads * head_dim;
    let rows = 2304usize; // past indexer_top_k = 2048
    unsafe { std::env::remove_var("GRIM_QSA_KV_F32") };
    // Force the smallest initial arena cap so the appends below GROW it: the
    // quantized K8/V4 arenas used to keep the initial allocation while `cap`
    // grew, writing out of bounds (HSA fault at long-context prefill). The
    // round-trip oracle over every row is what detects that. Env is read only
    // by `new_empty`; run with --test-threads=1.
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    let mut arena = Qwen38DevKvArena::new_empty(&dev, kv_stride, num_kv_heads, head_dim)?;
    unsafe { std::env::remove_var("GRIM_KV_CACHE_LEN") };
    assert_eq!(arena.cap, 512, "fixture must start at the smallest cap so appends grow it");
    assert!(
        arena.k_k8.is_some(),
        "this gate requires the K8V4 arena (default at head_dim 256)"
    );

    // Two appends so the second one writes at a non-zero mirror offset.
    let rows_a = 2000usize;
    let rows_b = rows - rows_a;
    let k_a = lcg_signed(202, rows_a * kv_stride, 0.25);
    let v_a = lcg_signed(303, rows_a * kv_stride, 0.25);
    let k_b = lcg_signed(204, rows_b * kv_stride, 0.25);
    let v_b = lcg_signed(305, rows_b * kv_stride, 0.25);
    let up = |buf: Vec<f32>, n: usize| -> GrimResult<grim_tensor::Tensor> {
        let t = cpu_tensor(buf, Shape::new(vec![n, kv_stride]));
        Ok(grim_nn::modules::move_to_device(&t, &dev)?)
    };
    arena.append(&up(k_a.clone(), rows_a)?, &up(v_a.clone(), rows_a)?, rows_a)?;
    arena.append(&up(k_b.clone(), rows_b)?, &up(v_b.clone(), rows_b)?, rows_b)?;
    grim_backend_rocm::RocmDevice::shared(0).synchronize();
    assert!(
        arena.cap >= rows,
        "the appends must have grown the arena past its initial cap (cap={})",
        arena.cap
    );

    let k_all: Vec<f32> = [k_a, k_b].concat();
    let v_all: Vec<f32> = [v_a, v_b].concat();

    // Unique top-k-style selection spread over the whole history, including
    // cells >= 2048 that only exist in the K8V4 arena (not the dummy mirror).
    let n_ids = 2048usize;
    let mut seen = std::collections::HashSet::new();
    let sel: Vec<usize> = (0..n_ids)
        .map(|i| (i * rows) / n_ids)
        .filter(|&x| seen.insert(x))
        .collect();
    assert!(
        sel.iter().any(|&x| x >= 2048),
        "selection must exercise cells past 2048"
    );

    let q_vec = lcg_signed(101, q_stride, 0.25);
    let mask = build_top_k_mask(rows, &sel, None)?;
    let k_dq = k8_round_trip(&k_all);
    let v_dq = v4_round_trip(&v_all);
    let host_out = masked_gqa_attention(
        &q_vec,
        &k_dq,
        &v_dq,
        num_heads,
        num_kv_heads,
        head_dim,
        1,
        rows,
        rows - 1,
        &mask,
    )?;

    let q_dev =
        grim_nn::modules::move_to_device(&cpu_tensor(q_vec, Shape::new(vec![1, q_stride])), &dev)?;
    let dev_out_t = qsa_device_gather_attention_arena(
        &q_dev,
        &arena,
        &sel,
        num_heads,
        num_kv_heads,
        head_dim,
    )?;
    grim_backend_rocm::RocmDevice::shared(0).synchronize();
    let dev_out = dev_out_t.to_vec_f32()?;

    let max_diff = dev_out
        .iter()
        .zip(host_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[Q4-ARENA-PARITY] rows={rows} n_ids={} max_abs_diff={max_diff:.6e}",
        sel.len()
    );
    assert!(
        max_diff <= 1e-4,
        "K8V4 arena gather diverged from host oracle: {max_diff}"
    );
    Ok(())
}

/// Device-side QSA topk selection + GhostRaven K8V4 devidx gather-attend
/// parity past `indexer_top_k` (2048). Runs only on a GPU host.
///
/// The device helper asserts that `grim_qsa_topk_select` produces the exact
/// same cell ids as `select_compression_indices`, then compares the gathered
/// attention output against `masked_gqa_attention`. The tolerance matches the
/// other K8V4 parity gates in this file: CPU libm `expf` and ROCm `__expf`
/// (plus warp-shuffle dot reduction order) are not bit-identical, so bitwise
/// equality against the host oracle is not achievable for the softmax path.
#[ignore = "ROCm QSA device-select + gather parity past indexer_top_k"]
#[test]
fn qsa_device_select_and_gather_matches_host_beyond_2048() -> GrimResult<()> {
    let Some(dev) = grim_backend_rocm::gpu_test_enabled()
        .then(|| grim_backend_rocm::RocmDevice::try_new(0).ok())
        .flatten()
    else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (heads, kv_heads, hd, top_k, r) = (16usize, 2usize, 256usize, 2048usize, 4usize);
    for n_kv in [2044usize, 2052, 4096] {
        let q = lcg_signed(0x51, heads * hd, 0.25);
        let k = lcg_signed(0x52, n_kv * kv_heads * hd, 0.25);
        let v = lcg_signed(0x53, n_kv * kv_heads * hd, 0.25);
        let sel =
            qsa_device_select_host_indices(&q, &k, n_kv, kv_heads, hd, 128, 4, top_k, r)?;
        let mask = build_top_k_mask(n_kv, &sel, None)?;
        let host = masked_gqa_attention(
            &q,
            &k,
            &v,
            heads,
            kv_heads,
            hd,
            1,
            n_kv,
            n_kv - 1,
            &mask,
        )?;
        let dev_out =
            qsa_device_select_and_gather_k8v4(&dev, &q, &k, &v, n_kv, heads, kv_heads, hd, top_k)?;
        assert_eq!(dev_out.len(), host.len());
        let max_diff = dev_out
            .iter()
            .zip(&host)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[Q4-DEV-SELECT-PARITY] n_kv={n_kv} sel={} max_abs_diff={max_diff:.6e}",
            sel.len()
        );
        assert!(
            max_diff <= 1e-4,
            "n_kv={n_kv}: device-select gather diverged from host oracle: {max_diff}"
        );
    }
    Ok(())
}
