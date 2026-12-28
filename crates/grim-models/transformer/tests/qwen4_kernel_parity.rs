//! Qwen4 kernel bitwise parity suite: QSA, GDN, attention, RMSNorm+Q8_1, logits.
//!
//! Five kernel gates that must agree bitwise (`f32::to_bits()` / raw q8_1 bytes)
//! with the host reference. Every GPU case is `#[ignore]`d and additionally
//! gated on `GRIM_GPU_TEST=1` plus a live ROCm ordinal 0, so non-GPU
//! `cargo test` stays green. The non-GPU cases pin the host oracle selections
//! and the fixed logits vector.
//!
//! RUN (GPU host, after the owner lifts the GPU-test deferral):
//!   GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --release \
//!     --test qwen4_kernel_parity -- --include-ignored --test-threads=1 --nocapture

use std::sync::Arc;

use grim_backend_cpu::cpu_tensor;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::{Error, Result as GrimResult};
use grim_nn::modules::short_conv1d;
use grim_tensor::{
    AttentionOps, BackendStorage, CoreTensorOps, DType, MemoryOps, QuantProvenance, Shape, Tensor,
};

use grim_models_transformer::qwen4exp_flash_next::{
    argmax_last_row_on_device, fp32_gemv_4rows_on_device, qsa_device_select_and_gather_k8v4,
    qsa_device_select_host_indices, qwen4_device_argmax_enabled, qwen4_fused_norm_enabled,
    rmsnorm_quant_q81,
};
use grim_models_transformer::qwen4exp_gdn::{
    gated_delta_net_forward, GdnParams, KdaHeadPairing, Qwen38GdnCache,
};
use grim_models_transformer::qwen4exp_gdn_device::{
    gdn_decode_step_on_device, gdn_sequence_on_device, Qwen38GdnDeviceCache,
};
use grim_models_transformer::qwen4exp_qsa::{
    build_top_k_mask, indexer_block_scores, masked_gqa_attention, select_compression_indices,
};

#[path = "common/qsa_k8v4_oracle.rs"]
mod qsa_k8v4_oracle;
use qsa_k8v4_oracle::{k8_round_trip, v4_round_trip};

fn lcg(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u);
    }
    out
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    // `shared(0)` registers the process-wide handle required by
    // `RocmDevice::shared_if_alive` in `argmax_last_row_on_device`.
    let _ = RocmDevice::shared(0);
    RocmDevice::try_new(0).ok()
}

fn dev_f32(dev: &RocmDevice, ord: usize, v: &[f32], shape: Vec<usize>) -> GrimResult<Tensor> {
    let st = RocmStorage::copy_from_host(
        v,
        &Shape::new(shape.clone()),
        DType::F32,
        &dev.allocator_handle(),
        ord,
    )?;
    Ok(Tensor::new(
        Arc::from(st),
        Shape::new(shape),
        DType::F32,
        QuantProvenance::default(),
        grim_tensor::Device::Rocm(ord),
    ))
}

fn storage_to_vec_f32(st: Box<dyn BackendStorage>) -> GrimResult<Vec<f32>> {
    Ok(st.to_cpu_vec_f32()?)
}

/// Strict bitwise check; count and report the first diverging element before
/// panicking. Never falls back to an epsilon.
fn assert_bitwise(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length {} vs {}", a.len(), b.len());
    let mismatches = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(
        mismatches, 0,
        "{ctx}: {mismatches}/{} non-bitwise elements (first bits: {:?})",
        a.len(),
        a.iter()
            .zip(b)
            .find(|(x, y)| x.to_bits() != y.to_bits())
            .map(|(x, y)| (x.to_bits(), y.to_bits()))
    );
}

/// Labelled diagnostic-only tolerance check (NOT a bitwise gate). Used where
/// host and HIP compute the same math through different transcendental or
/// reduction orders (e.g. host `1/sqrt` vs HIP `rsqrtf`); bitwise correctness
/// is gated separately against the device two-pass path.
fn assert_close_diagnostic(a: &[f32], b: &[f32], ctx: &str, tol: f32) {
    assert_eq!(a.len(), b.len(), "{ctx}: length {} vs {}", a.len(), b.len());
    let max_abs = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs <= tol,
        "DIAGNOSTIC tolerance (not a bitwise gate) {ctx}: max |a-b| = {max_abs} > {tol}"
    );
}

/// Host twin of the indexer pooled-key and query derivation used by
/// `qsa_device_select_host_indices` / `qsa_device_select_and_gather_k8v4`:
/// the first `idx_dim` channels of every `k` row pooled over `r` blocks, and
/// the first `n_idx_h * idx_dim` channels of `q`.
fn qsa_pool_and_query(
    q: &[f32],
    k: &[f32],
    n_kv: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_dim: usize,
    n_idx_h: usize,
    r: usize,
) -> (Vec<f32>, Vec<f32>) {
    let stride = kv_heads * head_dim;
    let n_blocks = n_kv / r;
    let mut pooled = vec![0.0f32; n_blocks * idx_dim];
    for b in 0..n_blocks {
        for t in b * r..(b + 1) * r {
            let src = &k[t * stride..t * stride + idx_dim];
            let dst = &mut pooled[b * idx_dim..(b + 1) * idx_dim];
            for i in 0..idx_dim {
                dst[i] += src[i];
            }
        }
        for v in &mut pooled[b * idx_dim..(b + 1) * idx_dim] {
            *v /= r as f32;
        }
    }
    (pooled, q[..n_idx_h * idx_dim].to_vec())
}

/// QSA host selection oracle: `indexer_block_scores` + `select_compression_indices`
/// fed with the exact derivation the device-select path uses.
fn qsa_host_selection(
    q: &[f32],
    k: &[f32],
    n_kv: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_dim: usize,
    n_idx_h: usize,
    r: usize,
    top_k: usize,
) -> GrimResult<Vec<usize>> {
    let (pooled, q_idx) = qsa_pool_and_query(q, k, n_kv, kv_heads, head_dim, idx_dim, n_idx_h, r);
    let scores = indexer_block_scores(&pooled, &q_idx, n_kv / r, n_idx_h, idx_dim, 1)?;
    let blk_of: Vec<i32> = (0..n_kv)
        .map(|c| if c / r < scores.len() { (c / r) as i32 } else { -1 })
        .collect();
    Ok(select_compression_indices(
        &scores, &blk_of, n_kv - 1, n_kv, n_kv, r, top_k,
    ))
}

/// Host twin of `grim_ghost_raven_rmsnorm_q8_1`'s sum-of-squares reduction:
/// 256 threads stride 256 -> butterfly warp xor -> sequential 8-wave sum ->
/// `rsqrtf(tot/dim + eps)` -> `x * inv_rms * w`.
fn rmsnorm_cpu(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        let xr = &x[row * dim..(row + 1) * dim];
        let mut lane_partials = [0.0f32; 256];
        for tid in 0..256usize {
            let mut ssq = 0.0f32;
            let mut i = tid;
            while i < dim {
                let v = xr[i];
                ssq += v * v;
                i += 256;
            }
            lane_partials[tid] = ssq;
        }
        for warp in 0..8usize {
            let mut arr = [0.0f32; 32];
            arr.copy_from_slice(&lane_partials[warp * 32..(warp + 1) * 32]);
            for off in [16usize, 8, 4, 2, 1] {
                for lane in 0..32usize {
                    arr[lane] += arr[lane ^ off];
                }
            }
            lane_partials[warp * 32] = arr[0];
        }
        let mut tot = 0.0f32;
        for j in 0..8usize {
            tot += lane_partials[j * 32];
        }
        let inv_rms = 1.0f32 / (tot / dim as f32 + eps).sqrt();
        let orow = &mut out[row * dim..(row + 1) * dim];
        for i in 0..dim {
            orow[i] = xr[i] * inv_rms * w[i];
        }
    }
    out
}

fn cpu_argmax_first_tie(v: &[f32]) -> u32 {
    let mut best: Option<(usize, f32)> = None;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            continue;
        }
        match best {
            Some((_, bv)) if x <= bv => {}
            _ => best = Some((i, x)),
        }
    }
    best.map(|(i, _)| i as u32).unwrap_or(0)
}

/// Fixed Qwen4-vocab logits vector with a unique spread max, an explicit tie
/// pair below it, and a last-index winner variant. Deterministic; no RNG.
fn fixed_logits_variant(label: &str) -> Vec<f32> {
    const VOCAB: usize = 248_320;
    let mut row = lcg(0x51a7_bee5, VOCAB);
    for v in &mut row {
        *v *= 0.25;
    }
    match label {
        "spread" => {
            row[123_456] = 9.5;
        }
        "ties_first_wins" => {
            row[500] = 12.0;
            row[200_000] = 12.0;
        }
        "uniform" => {
            row.fill(0.5);
        }
        "last_index_max" => {
            row.fill(-1.0);
            row[VOCAB - 1] = 4.25;
        }
        other => panic!("unknown fixed logits variant {other}"),
    }
    row
}

// ---------------------------------------------------------------------------
// Non-GPU oracle pinning
// ---------------------------------------------------------------------------

#[test]
fn qsa_host_selection_oracle_matches_device_select_host_indices() {
    let (idx_dim, r, top_k, heads, q_heads, hd, kv_heads) =
        (128usize, 4usize, 2048usize, 16usize, 4usize, 256usize, 2usize);
    for n_kv in [4usize, 2044, 2052, 4096] {
        let q = lcg(0xdef, heads * hd);
        let k = lcg(0x321, n_kv * kv_heads * hd);
        let want = qsa_device_select_host_indices(
            &q,
            &k,
            n_kv,
            kv_heads,
            hd,
            idx_dim,
            q_heads,
            top_k,
            r,
        )
        .expect("device-select host oracle");
        let got = qsa_host_selection(&q, &k, n_kv, kv_heads, hd, idx_dim, q_heads, r, top_k)
            .expect("qsa host selection");
        assert_eq!(got, want, "n_kv={n_kv}: host selection derivations diverged");
    }
}

#[test]
fn cpu_argmax_first_tie_pins_the_fixed_logits_vectors() {
    assert_eq!(cpu_argmax_first_tie(&fixed_logits_variant("spread")), 123_456);
    assert_eq!(
        cpu_argmax_first_tie(&fixed_logits_variant("ties_first_wins")),
        500
    );
    assert_eq!(cpu_argmax_first_tie(&fixed_logits_variant("uniform")), 0);
    assert_eq!(
        cpu_argmax_first_tie(&fixed_logits_variant("last_index_max")),
        248_319
    );
}

#[test]
fn device_argmax_flag_defaults_on() {
    // `qwen4_device_argmax_enabled()` is only a default-on env switch; the
    // value is read fresh on every call so this pins the default contract.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let key = "GRIM_QWEN4_DEVICE_ARGMAX";
    let prev = std::env::var(key).ok();
    unsafe { std::env::remove_var(key) };
    assert!(qwen4_device_argmax_enabled());
    for v in ["0", "false", "off", "no"] {
        unsafe { std::env::set_var(key, v) };
        assert!(!qwen4_device_argmax_enabled(), "value={v}");
    }
    unsafe {
        match prev {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }
}

// ---------------------------------------------------------------------------
// GPU bitwise parity gates
// ---------------------------------------------------------------------------

/// Gate 1: host QSA scores/selection/attention vs exact device-select +
/// GhostRaven K8V4 devidx gather-attend, at n_kv = 4, 2044, 2052, 4096.
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn qsa_host_and_device_selection_are_bitwise() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (idx_dim, r, top_k, heads, q_heads, hd, kv_heads) =
        (128usize, 4usize, 2048usize, 16usize, 4usize, 256usize, 2usize);
    for n_kv in [4usize, 2044, 2052, 4096] {
        let q = lcg(0xdef, heads * hd);
        let k = lcg(0x321, n_kv * kv_heads * hd);
        let v = lcg(0x654, n_kv * kv_heads * hd);
        let sel = qsa_host_selection(&q, &k, n_kv, kv_heads, hd, idx_dim, q_heads, r, top_k)?;
        let mask = build_top_k_mask(n_kv, &sel, None)?;
        // The device gather reads K8/V4-dequantized cells, so the host oracle
        // must use the same round-tripped K/V (never raw f32).
        let host = masked_gqa_attention(
            &q,
            &k8_round_trip(&k),
            &v4_round_trip(&v),
            heads,
            kv_heads,
            hd,
            1,
            n_kv,
            n_kv - 1,
            &mask,
        )?;
        let device = qsa_device_select_and_gather_k8v4(&dev, &q, &k, &v, n_kv, heads, kv_heads, hd, top_k)?;
        assert_eq!(device.len(), host.len(), "n_kv={n_kv}");
        for (a, b) in device.iter().zip(&host) {
            assert_eq!(a.to_bits(), b.to_bits(), "n_kv={n_kv}");
        }
    }
    Ok(())
}

/// Gate 2: device GDN step/sequence vs host `gated_delta_net_forward` oracle,
/// bitwise on output and recurrent state.
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn gdn_device_step_rows_match_host_bitwise() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let ord = dev.ordinal();
    let device = grim_tensor::Device::Rocm(ord);
    let (seq, n_v_heads, head_dim, key_dim, val_head_dim) =
        (3usize, 32usize, 128usize, 128usize, 128usize);
    // Brief geometry: conv_dim = 2*dk + dv*n_vh = 4352, with one key head of
    // width `key_dim = dk = head_dim`.
    let n_k_heads = key_dim / head_dim;
    let val_dim = val_head_dim * n_v_heads;
    let conv_dim = 2 * key_dim + val_dim;
    let taps = 4usize;
    let eps = 1e-6f32;

    let conv_w_vec = lcg(0x11, conv_dim * taps);
    let dt_bias_vec = lcg(0x22, n_v_heads);
    let ssm_a_vec: Vec<f32> = lcg(0x33, n_v_heads)
        .into_iter()
        .map(|v| -v.abs() - 0.1)
        .collect();
    let norm_w_vec: Vec<f32> = lcg(0x44, val_head_dim)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let x = lcg(0x77, seq * conv_dim);
    let alpha = lcg(0x88, seq * n_v_heads);
    let beta = lcg(0x99, seq * n_v_heads);
    let gate = lcg(0xaa, seq * val_dim);

    let conv_w = dev_f32(&dev, ord, &conv_w_vec, vec![conv_dim, taps])?;
    let dt_bias = dev_f32(&dev, ord, &dt_bias_vec, vec![n_v_heads])?;
    let ssm_a = dev_f32(&dev, ord, &ssm_a_vec, vec![n_v_heads])?;
    let norm_w = dev_f32(&dev, ord, &norm_w_vec, vec![val_head_dim])?;

    // Host oracle: one `short_conv1d` + `gated_delta_net_forward` per step,
    // then the output gate, matching `gdn_decode_step_on_device` exactly.
    let conv_w_cpu = cpu_tensor(conv_w_vec.clone(), Shape::new(vec![conv_dim, taps]));
    let mut host_cache = Qwen38GdnCache::new(n_v_heads, val_head_dim, val_head_dim, taps, conv_dim);
    let need = (taps - 1) * conv_dim;
    let mut host_out = Vec::with_capacity(seq * val_dim);
    for t in 0..seq {
        let mut state_t = cpu_tensor(
            host_cache.conv_state[..need].to_vec(),
            Shape::new(vec![1, taps - 1, conv_dim]),
        );
        let qkv_b1 = cpu_tensor(
            x[t * conv_dim..(t + 1) * conv_dim].to_vec(),
            Shape::new(vec![1, 1, conv_dim]),
        );
        let conv_out = short_conv1d(&qkv_b1, &conv_w_cpu, None, Some(&mut state_t))?.to_vec_f32()?;
        let hist = state_t.to_vec_f32()?;
        host_cache.conv_state[..need].copy_from_slice(&hist[..need]);
        let conv_mix: Vec<f32> = conv_out.iter().map(|v| v / (1.0 + (-v).exp())).collect();
        let mut gdn_out = vec![0.0f32; val_dim];
        gated_delta_net_forward(
            &GdnParams {
                conv_mix: &conv_mix,
                alpha: &alpha[t * n_v_heads..(t + 1) * n_v_heads],
                beta: &beta[t * n_v_heads..(t + 1) * n_v_heads],
                a: &ssm_a_vec,
                dt_bias: &dt_bias_vec,
                norm: &norm_w_vec,
                eps,
                n_v_heads,
                n_k_heads,
                head_dim,
                conv_dim,
                seq_len: 1,
                pairing: KdaHeadPairing::Interleaved,
            },
            &mut host_cache,
            &mut gdn_out,
        )?;
        for i in 0..val_dim {
            let s = gate[t * val_dim + i];
            host_out.push(gdn_out[i] / (1.0 + (-s).exp()));
        }
    }

    // Device sequence arm: one `gdn_sequence_on_device` over all `seq` rows.
    let x_dev = dev_f32(&dev, ord, &x, vec![seq, conv_dim])?;
    let alpha_dev = dev_f32(&dev, ord, &alpha, vec![seq, n_v_heads])?;
    let beta_dev = dev_f32(&dev, ord, &beta, vec![seq, n_v_heads])?;
    let gate_dev = dev_f32(&dev, ord, &gate, vec![seq, val_dim])?;
    let mut dev_cache = Qwen38GdnDeviceCache::new(&device, conv_dim, taps, n_v_heads, head_dim)?;
    let dev_seq_out = gdn_sequence_on_device(
        &x_dev,
        &conv_w,
        &alpha_dev,
        &beta_dev,
        &dt_bias,
        &ssm_a,
        &norm_w,
        &gate_dev,
        eps,
        n_v_heads,
        n_k_heads,
        head_dim,
        seq,
        &mut dev_cache,
    )?
    .to_vec_f32()?;
    assert_bitwise(&dev_seq_out, &host_out, "gdn_sequence_on_device output");
    let dev_ssm = dev_cache.ssm_state.to_vec_f32()?;
    assert_bitwise(&dev_ssm, &host_cache.ssm_state, "gdn_sequence_on_device ssm_state");

    // Device per-step arm: `seq` calls to `gdn_decode_step_on_device`.
    let mut step_cache = Qwen38GdnDeviceCache::new(&device, conv_dim, taps, n_v_heads, head_dim)?;
    let mut step_out = Vec::with_capacity(seq * val_dim);
    for t in 0..seq {
        let qkv = dev_f32(&dev, ord, &x[t * conv_dim..(t + 1) * conv_dim], vec![1, conv_dim])?;
        let a = dev_f32(&dev, ord, &alpha[t * n_v_heads..(t + 1) * n_v_heads], vec![1, n_v_heads])?;
        let b = dev_f32(&dev, ord, &beta[t * n_v_heads..(t + 1) * n_v_heads], vec![1, n_v_heads])?;
        let g = dev_f32(&dev, ord, &gate[t * val_dim..(t + 1) * val_dim], vec![1, val_dim])?;
        let o = gdn_decode_step_on_device(
            &qkv, &conv_w, &a, &b, &dt_bias, &ssm_a, &norm_w, &g, eps, n_v_heads, n_k_heads,
            head_dim, &mut step_cache,
        )?
        .to_vec_f32()?;
        step_out.extend_from_slice(&o);
    }
    assert_bitwise(&step_out, &host_out, "gdn_decode_step_on_device output");
    assert_bitwise(
        &step_cache.ssm_state.to_vec_f32()?,
        &host_cache.ssm_state,
        "gdn_decode_step_on_device ssm_state",
    );
    Ok(())
}

/// Gate 3: fused `inkling2_rmsnorm_quant_q8_1` vs host `rmsnorm_cpu` (and the
/// two-pass device RMSNorm+Q8_1 bytes) at Qwen4 width dim=2048.
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn fused_rmsnorm_q8_1_is_bitwise_for_qwen4_widths() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let ord = dev.ordinal();
    let eps = 1e-6f32;
    for rows in [1usize, 2, 3, 4, 8] {
        let dim = 2048usize;
        let x = lcg(0x42 + rows as u64, rows * dim);
        let w = lcg(0x99, dim);
        let x_t = dev_f32(&dev, ord, &x, vec![rows, dim])?;
        let w_t = dev_f32(&dev, ord, &w, vec![dim])?;
        let (f32_out, q81_out) = dev.inkling2_rmsnorm_quant_q8_1(
            x_t.storage().as_ref(),
            Some(w_t.storage().as_ref()),
            rows,
            dim,
            eps,
        )?;
        let ref_f32 = rmsnorm_cpu(&x, &w, rows, dim, eps);
        let got = storage_to_vec_f32(f32_out)?;
        // Host `1/sqrt` vs HIP `rsqrtf` are not guaranteed bit-identical; strict
        // bitwise parity is asserted below against the device two-pass oracle.
        assert_close_diagnostic(&got, &ref_f32, &format!("fused rmsnorm f32 rows={rows}"), 1e-5);

        let (ref_f32_dev, _) =
            dev.inkling2_rmsnorm(x_t.storage().as_ref(), Some(w_t.storage().as_ref()), rows, dim, eps)?;
        let ref_q81_dev = dev.inkling2_quantize_q8_1(ref_f32_dev.as_ref(), rows, dim)?;
        let got_bytes = q81_out
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("fused q81 is not RocmStorage".into()))?
            .copy_to_host()?;
        let want_bytes = ref_q81_dev
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("two-pass q81 is not RocmStorage".into()))?
            .copy_to_host()?;
        assert_eq!(
            got_bytes, want_bytes,
            "rows={rows}: fused q8_1 bytes != two-pass q8_1 bytes"
        );
    }
    Ok(())
}

/// Gate 4: multi-row `qkv_attention` (M=1..5) vs serial M=1 row launches,
/// bitwise per row. Qwen4 full-attention geometry (16 heads, 2 KV heads, 256).
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn qkv_attention_multi_row_matches_serial_rows_bitwise() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (heads, kv_heads, hd, kv_len) = (16usize, 2usize, 256usize, 32usize);
    let q_dim = heads * hd;
    let kv_stride = kv_heads * hd;
    let q = lcg(0x201, 5 * q_dim);
    let k = lcg(0x202, kv_len * kv_stride);
    let v = lcg(0x203, kv_len * kv_stride);
    let q_st = dev.from_cpu(&q, &Shape::new(vec![5, q_dim]), DType::F32)?;
    let k_st = dev.from_cpu(&k, &Shape::new(vec![kv_len, kv_stride]), DType::F32)?;
    let v_st = dev.from_cpu(&v, &Shape::new(vec![kv_len, kv_stride]), DType::F32)?;

    for m in 1usize..=5 {
        let co = (kv_len - m) as u32;
        let out_shape = Shape::new(vec![m, q_dim]);
        let (out_st, handle) = dev.qkv_attention(
            q_st.as_ref(),
            k_st.as_ref(),
            v_st.as_ref(),
            kv_heads,
            kv_len,
            co,
            None,
            &out_shape,
            None,
            None,
        )?;
        handle.synchronize()?;
        let got = storage_to_vec_f32(out_st)?;
        let mut want = Vec::with_capacity(m * q_dim);
        for r in 0..m {
            let qr_st = dev.from_cpu(
                &q[r * q_dim..(r + 1) * q_dim],
                &Shape::new(vec![1, q_dim]),
                DType::F32,
            )?;
            let out1 = Shape::new(vec![1, q_dim]);
            let (o1, h1) = dev.qkv_attention(
                qr_st.as_ref(),
                k_st.as_ref(),
                v_st.as_ref(),
                kv_heads,
                kv_len,
                co + r as u32,
                None,
                &out1,
                None,
                None,
            )?;
            h1.synchronize()?;
            want.extend_from_slice(&storage_to_vec_f32(o1)?);
        }
        assert_bitwise(&got, &want, &format!("qkv_attention M={m}"));
    }
    Ok(())
}

/// Gate 5: device argmax token and winning confidence vs full host readback
/// on fixed Qwen4-vocab logits (spread, ties, uniform, last-index max).
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn device_argmax_matches_host_bitwise_on_fixed_logits() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let ord = dev.ordinal();
    let vocab = 248_320usize;
    for label in ["spread", "ties_first_wins", "uniform", "last_index_max"] {
        let row = fixed_logits_variant(label);
        let want_tok = cpu_argmax_first_tie(&row);
        let t_dev = dev_f32(&dev, ord, &row, vec![1, vocab])?;
        let got_tok = argmax_last_row_on_device(&t_dev)?;
        assert_eq!(got_tok, want_tok, "{label}: argmax token mismatch");
        let host_readback = t_dev.to_vec_f32()?;
        assert_eq!(
            row[got_tok as usize].to_bits(),
            host_readback[got_tok as usize].to_bits(),
            "{label}: host upload changed the winning logit"
        );
        assert_eq!(
            host_readback[got_tok as usize].to_bits(),
            row[want_tok as usize].to_bits(),
            "{label}: winning confidence is not bitwise equal"
        );
    }
    // Multi-row `[rows, vocab]` must take the last row's argmax via
    // `slice_last_row_2d_on_device`.
    let first = fixed_logits_variant("ties_first_wins");
    let last = fixed_logits_variant("last_index_max");
    let mut stacked = Vec::with_capacity(3 * vocab);
    stacked.extend_from_slice(&first);
    stacked.extend_from_slice(&fixed_logits_variant("spread"));
    stacked.extend_from_slice(&last);
    let t_dev = dev_f32(&dev, ord, &stacked, vec![3, vocab])?;
    let got_tok = argmax_last_row_on_device(&t_dev)?;
    assert_eq!(got_tok, cpu_argmax_first_tie(&last), "multi-row last-row argmax");
    assert_eq!(
        t_dev.to_vec_f32()?[2 * vocab + got_tok as usize].to_bits(),
        last[got_tok as usize].to_bits(),
        "multi-row: winning confidence is not bitwise equal"
    );
    Ok(())
}

/// Host twin of `grim_fp32_gemv_4wave_4rows_mtp`'s exact reduction order:
/// 128 threads (4 waves x 32 lanes), stride-128 float4 loop with nested
/// `fmaf(av[0], wv[0], fmaf(av[1], wv[1], fmaf(av[2], wv[2],
/// fmaf(av[3], wv[3], sum))))`, warp xor-butterfly 16..1, lane-0 wave
/// partials, then `smem[0] + smem[1] + smem[2] + smem[3]`.
fn fp32_gemv_4rows_host(a: &[f32], w: &[f32], rows: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(k % 4, 0, "kernel requires K divisible by 4");
    let k4 = k / 4;
    let mut out = vec![0.0f32; rows * n];
    for col in 0..n {
        let wr = &w[col * k..(col + 1) * k];
        for row in 0..rows {
            let ar = &a[row * k..(row + 1) * k];
            let mut lane_sums = [[0.0f32; 32]; 4];
            for tid in 0..128usize {
                let mut sum = 0.0f32;
                let mut i = tid;
                while i < k4 {
                    let off = i * 4;
                    sum = ar[off + 3].mul_add(wr[off + 3], sum);
                    sum = ar[off + 2].mul_add(wr[off + 2], sum);
                    sum = ar[off + 1].mul_add(wr[off + 1], sum);
                    sum = ar[off + 0].mul_add(wr[off + 0], sum);
                    i += 128;
                }
                lane_sums[tid >> 5][tid & 31] = sum;
            }
            let mut wave_partials = [0.0f32; 4];
            for wv in 0..4usize {
                let mut arr = lane_sums[wv];
                // GPU `__shfl_xor` reads the pre-step value for every lane;
                // snapshotting each step reproduces the butterfly exactly.
                for sh in [16usize, 8, 4, 2, 1] {
                    let prev = arr;
                    for lane in 0..32usize {
                        arr[lane] = prev[lane] + prev[lane ^ sh];
                    }
                }
                wave_partials[wv] = arr[0];
            }
            out[row * n + col] =
                ((wave_partials[0] + wave_partials[1]) + wave_partials[2]) + wave_partials[3];
        }
    }
    out
}

/// Non-GPU: pin the host oracle of `grim_fp32_gemv_4wave_4rows_mtp` against an
/// explicit scalar fmaf/warp/smem computation for small K (one stride per thread).
#[test]
fn qwen4_router_4row_host_oracle_matches_kernel_order() {
    // k4 = 128, so every one of the 128 threads processes exactly one float4
    // and each of the 4 waves has 32 active lanes.
    let (rows, n, k) = (4usize, 3usize, 512usize);
    let a = lcg(0x41, rows * k);
    let w = lcg(0x42, n * k);
    let want = fp32_gemv_4rows_host(&a, &w, rows, n, k);
    for row in 0..rows {
        for col in 0..n {
            let mut lanes = [[0.0f32; 32]; 4];
            for tid in 0..128usize {
                let off = tid * 4;
                let sum = a[row * k + off + 3].mul_add(w[col * k + off + 3], 0.0f32);
                let sum = a[row * k + off + 2].mul_add(w[col * k + off + 2], sum);
                let sum = a[row * k + off + 1].mul_add(w[col * k + off + 1], sum);
                let sum = a[row * k + off + 0].mul_add(w[col * k + off + 0], sum);
                lanes[tid >> 5][tid & 31] = sum;
            }
            let mut wave = [0.0f32; 4];
            for wv in 0..4usize {
                for sh in [16usize, 8, 4, 2, 1] {
                    let prev = lanes[wv];
                    for lane in 0..32usize {
                        lanes[wv][lane] = prev[lane] + prev[lane ^ sh];
                    }
                }
                wave[wv] = lanes[wv][0];
            }
            assert_eq!(
                want[row * n + col].to_bits(),
                (((wave[0] + wave[1]) + wave[2]) + wave[3]).to_bits(),
                "host oracle diverged at row={row} col={col}"
            );
        }
    }
}

/// Non-GPU: independent sanity check that `fp32_gemv_4rows_host` computes the
/// same dot product as a naive sequential `acc += a[i] * w[i]` reduction.
/// Reduction order differs, so this is a labelled diagnostic tolerance only;
/// exact kernel-order parity stays gated by `assert_bitwise` above and on GPU.
#[test]
fn qwen4_router_4row_host_oracle_matches_naive_dot() {
    let (rows, n, k) = (4usize, 3usize, 512usize);
    let a = lcg(0x41, rows * k);
    let w = lcg(0x42, n * k);
    let got = fp32_gemv_4rows_host(&a, &w, rows, n, k);
    let mut naive = Vec::with_capacity(rows * n);
    for row in 0..rows {
        for col in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += a[row * k + i] * w[col * k + i];
            }
            naive.push(acc);
        }
    }
    assert_close_diagnostic(
        &got,
        &naive,
        "DIAGNOSTIC host kernel-order twin vs naive sequential dot (not a bitwise gate)",
        1e-3,
    );
}

/// Non-GPU: `GRIM_QWEN4_FUSED_NORM` is opt-in (`0` by default) until hardware
/// bitwise parity with legacy `grim_rms_norm_decode` is proven; `=1` is the A/B
/// arm, and `0|false|off|no` keeps the default legacy F32 bitwise path.
#[test]
fn qwen4_fused_norm_flag_defaults_off() {
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let key = "GRIM_QWEN4_FUSED_NORM";
    let prev = std::env::var(key).ok();
    unsafe { std::env::remove_var(key) };
    assert!(!qwen4_fused_norm_enabled(), "default must be legacy F32");
    for v in ["0", "false", "off", "no"] {
        unsafe { std::env::set_var(key, v) };
        assert!(!qwen4_fused_norm_enabled(), "value={v}");
    }
    for v in ["1", "true", "on"] {
        unsafe { std::env::set_var(key, v) };
        assert!(qwen4_fused_norm_enabled(), "value={v}");
    }
    unsafe {
        match prev {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }
}

/// Non-GPU: `fp32_gemv_4rows_on_device` must fail loudly (with a
/// `Linear::forward` hint) rather than silently taking a different reduction
/// order on non-ROCm storage.
#[test]
fn qwen4_router_4row_rejects_cpu_storage_loudly() {
    let (rows, n, k) = (2usize, 4usize, 16usize);
    let a = cpu_tensor(lcg(0x41, rows * k), Shape::new(vec![rows, k]));
    let w = cpu_tensor(lcg(0x42, n * k), Shape::new(vec![n, k]));
    let err = fp32_gemv_4rows_on_device(&a, &w, rows, n, k).unwrap_err();
    assert!(
        format!("{err}").contains("Linear::forward"),
        "expected a loud Linear::forward hint, got: {err}"
    );
}

/// Gate 6: batched verify-window router GEMV (`fp32_gemv_4rows_on_device` ->
/// `grim_fp32_gemv_4wave_4rows_mtp`) at the brief's router geometry
/// `(rows, k, n) = (4, 2048, 256)`, bitwise against both the exact host
/// reduction twin and M standalone `grim_fp32_gemv_4wave_1row` launches.
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn qwen4_router_4row_gemv_is_bitwise() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let ord = dev.ordinal();
    let (rows, k, n) = (4usize, 2048usize, 256usize);
    let a = lcg(0x41, rows * k);
    let w = lcg(0x42, n * k);
    let ref_rows = fp32_gemv_4rows_host(&a, &w, rows, n, k);
    let a_t = dev_f32(&dev, ord, &a, vec![rows, k])?;
    let w_t = dev_f32(&dev, ord, &w, vec![n, k])?;
    let got = fp32_gemv_4rows_on_device(&a_t, &w_t, rows, n, k)?.to_vec_f32()?;
    assert_bitwise(&got, &ref_rows, "qwen4_router_4row_gemv host oracle");

    // Standalone M=1 launches (`grim_fp32_gemv_4wave_1row`) are the legacy
    // per-row router reduction; the batched arm must equal them bit-for-bit.
    let a_st = a_t
        .storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend("a not RocmStorage".into()))?;
    let w_st = w_t
        .storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend("w not RocmStorage".into()))?;
    let alloc = dev.allocator_handle();
    let mut serial = Vec::with_capacity(rows * n);
    for r in 0..rows {
        let row_in = RocmStorage::alloc_gpu(&Shape::new(vec![1, k]), DType::F32, &alloc, ord)?;
        dev.copy_bytes_into(&row_in, 0, a_st, r * k * 4, k * 4)?;
        let row_out = RocmStorage::alloc_gpu(&Shape::new(vec![1, n]), DType::F32, &alloc, ord)?;
        dev.launch_fp32_gemv_proto_for_ab(
            "grim_fp32_gemv_4wave_1row",
            1,
            128,
            &row_in,
            w_st,
            &row_out,
            1,
            n,
            k,
        )?;
        serial.extend_from_slice(&row_out.to_cpu_vec_f32()?);
    }
    assert_bitwise(&got, &serial, "qwen4_router_4row_gemv vs M=1 launches");

    // The full verify-window arm range 2..=8, including the ragged tail (5, 8).
    for m in 2..=8usize {
        let am = lcg(0x41 + m as u64, m * k);
        let a_m_t = dev_f32(&dev, ord, &am, vec![m, k])?;
        let got_m = fp32_gemv_4rows_on_device(&a_m_t, &w_t, m, n, k)?.to_vec_f32()?;
        let want_m = fp32_gemv_4rows_host(&am, &w, m, n, k);
        assert_bitwise(&got_m, &want_m, &format!("qwen4_router_4row_gemv m={m}"));
    }
    Ok(())
}

/// Gate 7: `rmsnorm_quant_q81` (used at the Qwen4 `attn_norm` / `ffn_norm`
/// sites) is bitwise equal (`to_bits()` / exact Q8_1 bytes) to the two-pass
/// device `inkling2_rmsnorm` + `inkling2_quantize_q8_1` path for every row
/// count in the small-window arm (`1..=8`), including consecutive calls
/// reusing the cached scratch aliases. Host `1/sqrt` F32 is a labelled
/// diagnostic tolerance only (HIP uses `rsqrtf`), never a bitwise gate.
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn qwen4_fused_norm_q81_is_bitwise() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let ord = dev.ordinal();
    let (dim, eps) = (2048usize, 1e-6f32);
    let w = lcg(0x99, dim);
    let w_t = dev_f32(&dev, ord, &w, vec![dim])?;
    for rows in 1..=8usize {
        for seed in [0x42u64, 0x77u64] {
            let x = lcg(seed + rows as u64, rows * dim);
            let x_t = dev_f32(&dev, ord, &x, vec![rows, dim])?;
            let (f32_t, q81_t) = rmsnorm_quant_q81(&dev, &x_t, &w_t, rows, dim, eps)?;
            // Diagnostic only, NOT a bitwise gate: host `1/sqrt` differs by
            // up to 1 ULP from HIP `rsqrtf` in `grim_ghost_raven_rmsnorm_q8_1`.
            // Strict bitwise F32 parity is gated against the device two-pass
            // `inkling2_rmsnorm` output just below.
            let want_f32 = rmsnorm_cpu(&x, &w, rows, dim, eps);
            assert_close_diagnostic(
                &f32_t.to_vec_f32()?,
                &want_f32,
                &format!(
                    "DIAGNOSTIC host F32 (1/sqrt vs HIP rsqrtf; not a bitwise gate) rows={rows} seed={seed:#x}"
                ),
                1e-5,
            );
            let (two_pass_f32, _) = dev.inkling2_rmsnorm(
                x_t.storage().as_ref(),
                Some(w_t.storage().as_ref()),
                rows,
                dim,
                eps,
            )?;
            let two_pass_q81 = dev.inkling2_quantize_q8_1(two_pass_f32.as_ref(), rows, dim)?;
            assert_bitwise(
                &f32_t.to_vec_f32()?,
                &storage_to_vec_f32(two_pass_f32)?,
                &format!("qwen4 fused norm vs inkling2_rmsnorm rows={rows}"),
            );
            let got_bytes = q81_t
                .storage()
                .as_any()
                .downcast_ref::<RocmStorage>()
                .ok_or_else(|| Error::Backend("fused q81 not RocmStorage".into()))?
                .copy_to_host()?;
            let want_bytes = two_pass_q81
                .as_any()
                .downcast_ref::<RocmStorage>()
                .ok_or_else(|| Error::Backend("two-pass q81 not RocmStorage".into()))?
                .copy_to_host()?;
            assert_eq!(
                got_bytes, want_bytes,
                "qwen4 fused q8_1 bytes rows={rows} seed={seed:#x}"
            );
        }
    }
    Ok(())
}
