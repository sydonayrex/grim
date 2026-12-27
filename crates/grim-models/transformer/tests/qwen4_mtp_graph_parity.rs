//! Qwen4 MTP graph parity gate around the removed 2048 `indexer_top_k` cliff.
//!
//! Non-GPU tests pin the graph eligibility rule; the GPU parity case is
//! `#[ignore]`d and runs the device-select + K8V4 gather chain at arena lengths
//! past 2048 (the lengths where the old graph capture cliff fired).

use grim_core::error::Result as GrimResult;

use grim_models_transformer::qwen4exp_qsa::{
    build_top_k_mask, masked_gqa_attention,
};
use grim_models_transformer::qwen4exp_flash_next::{
    qsa_device_select_and_gather_k8v4, qsa_device_select_host_indices,
};
use grim_models_transformer::qwen4exp_qsa_blocks::qsa_graph_len_ok;

fn lcg_signed(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn device_select_removes_the_graph_cliff_at_2048_and_beyond() {
    // Qwen4 full-attention geometry: cap 4096, indexer_top_k 2048.
    let (cap, top_k) = (4096usize, 2048usize);
    assert!(qsa_graph_len_ok(2047, cap, top_k, true));
    assert!(qsa_graph_len_ok(2048, cap, top_k, true));
    assert!(qsa_graph_len_ok(2052, cap, top_k, true));
    assert!(qsa_graph_len_ok(4094, cap, top_k, true));
    // Host fallback still refuses past indexer_top_k.
    assert!(!qsa_graph_len_ok(2047, cap, top_k, false));
    assert!(qsa_graph_len_ok(100, cap, top_k, false));
    // Arena capacity is unconditional.
    assert!(!qsa_graph_len_ok(4095, cap, top_k, true));
}

#[ignore = "ROCm MTP graph parity past the 2048 QSA cliff; run with GRIM_GPU_TEST=1"]
#[test]
fn mtp_graph_device_select_parity_past_2048() -> GrimResult<()> {
    let Some(dev) = grim_backend_rocm::gpu_test_enabled()
        .then(|| grim_backend_rocm::RocmDevice::try_new(0).ok())
        .flatten()
    else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (heads, kv_heads, hd, top_k, r) = (24usize, 2usize, 256usize, 2048usize, 4usize);
    for n_kv in [2048usize, 2052, 4096] {
        assert!(qsa_graph_len_ok(n_kv, 8192, top_k, true));
        let q = lcg_signed(0x61, heads * hd, 0.25);
        let k = lcg_signed(0x62, n_kv * kv_heads * hd, 0.25);
        let v = lcg_signed(0x63, n_kv * kv_heads * hd, 0.25);
        let sel = qsa_device_select_host_indices(&q, &k, n_kv, kv_heads, hd, 128, 4, top_k, r)?;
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
        let dev_out = qsa_device_select_and_gather_k8v4(
            &dev,
            &q,
            &k,
            &v,
            n_kv,
            heads,
            kv_heads,
            hd,
            top_k,
        )?;
        assert_eq!(dev_out.len(), host.len());
        let max_diff = dev_out
            .iter()
            .zip(&host)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[MTP-GRAPH-PARITY] n_kv={n_kv} sel={} max_abs_diff={max_diff:.6e}",
            sel.len()
        );
        assert!(max_diff <= 1e-4, "n_kv={n_kv}: max_abs_diff={max_diff}");
    }
    Ok(())
}
