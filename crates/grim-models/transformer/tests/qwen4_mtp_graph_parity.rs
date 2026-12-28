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
    qsa_device_select_predicate,
};
use grim_models_transformer::qwen4exp_qsa_blocks::qsa_graph_len_ok;

#[path = "common/qsa_k8v4_oracle.rs"]
mod qsa_k8v4_oracle;
use qsa_k8v4_oracle::{k8_round_trip, v4_round_trip};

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
    assert!(qsa_graph_len_ok(2047, cap, top_k, true, 1));
    assert!(qsa_graph_len_ok(2048, cap, top_k, true, 1));
    assert!(qsa_graph_len_ok(2052, cap, top_k, true, 1));
    assert!(qsa_graph_len_ok(4094, cap, top_k, true, 1));
    // Host fallback still refuses past indexer_top_k.
    assert!(!qsa_graph_len_ok(2047, cap, top_k, false, 1));
    assert!(qsa_graph_len_ok(100, cap, top_k, false, 1));
    // Arena capacity is unconditional.
    assert!(!qsa_graph_len_ok(4095, cap, top_k, true, 1));
}

#[test]
fn block_level_selection_width_matches_host_block_budget_plus_tail() {
    // Exact block-level rule shared by `select_compression_indices` and
    // `grim_ghost_raven_qsa_block_topk_devlen`: only complete blocks compete
    // for `top_k / r`; the incomplete tail is appended outside that budget.
    let (top_k, r) = (2048usize, 4usize);
    let width = top_k + r - 1;
    for n_kv in [2044usize, 2052, 4096] {
        let complete = n_kv / r;
        let block_budget = top_k / r;
        let expected = complete.min(block_budget) * r + (n_kv - complete * r);
        assert!(expected <= width, "n_kv={n_kv}: expected {expected} > width {width}");
    }
    // At n_kv=2052 the old cell-level top-k emitted 2051 ids; the block-level
    // kernel emits the exact host count (512 blocks * 4 cells = 2048).
    assert_eq!((2052 / r).min(top_k / r) * r + (2052 - (2052 / r) * r), 2048);

    // Verify against the real host implementation on deterministic scores.
    let n_kv = 2052usize;
    let n_bid = n_kv / r;
    let scores: Vec<f32> = (0..n_bid).map(|b| ((b * 37) % n_bid) as f32).collect();
    let blk_of: Vec<i32> = (0..n_kv).map(|c| (c / r) as i32).collect();
    let sel = grim_models_transformer::qwen4exp_qsa::select_compression_indices(
        &scores, &blk_of, n_kv - 1, n_kv, n_kv, r, top_k,
    );
    assert_eq!(sel.len(), 2048);
    assert!(sel.windows(2).all(|w| w[0] < w[1]));
    // Selected blocks are exactly the 512 highest scores (deterministic
    // ascending-block tie break), expanded to their 4 cells each.
    let mut order: Vec<usize> = (0..n_bid).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut expected = Vec::new();
    let mut keep = order[..top_k / r].to_vec();
    keep.sort_unstable();
    for b in keep {
        for j in 0..r {
            expected.push(b * r + j);
        }
    }
    assert_eq!(sel, expected);
}

#[test]
fn graph_eligibility_requires_the_full_device_qsa_predicate() {
    // All prerequisites met (seq_len=1 and MTP seq_len=2).
    assert!(qsa_device_select_predicate(true, false, true, true, true, true, true, 1));
    assert!(qsa_device_select_predicate(true, false, true, true, true, true, true, 2));
    // Any missing prerequisite routes decode to host selection (blocking D2H),
    // so graph capture must refuse it.
    assert!(!qsa_device_select_predicate(false, false, true, true, true, true, true, 1));
    assert!(!qsa_device_select_predicate(true, true, true, true, true, true, true, 1));
    assert!(!qsa_device_select_predicate(true, false, false, true, true, true, true, 1));
    assert!(!qsa_device_select_predicate(true, false, true, false, true, true, true, 1));
    assert!(!qsa_device_select_predicate(true, false, true, true, false, true, true, 1));
    assert!(!qsa_device_select_predicate(true, false, true, true, true, false, true, 1));
    assert!(!qsa_device_select_predicate(true, false, true, true, true, true, false, 1));
    assert!(!qsa_device_select_predicate(true, false, true, true, true, true, true, 0));
    assert!(!qsa_device_select_predicate(true, false, true, true, true, true, true, 9));
}

#[path = "common/qsa_device_chain_oracle.rs"]
mod qsa_device_chain_oracle;

#[ignore = "ROCm MTP capture-safe chain parity (seq_len=2) past the 2048 QSA cliff"]
#[test]
fn mtp_capture_safe_chain_parity_past_2048() -> GrimResult<()> {
    let Some(dev) = grim_backend_rocm::gpu_test_enabled()
        .then(|| grim_backend_rocm::RocmDevice::try_new(0).ok())
        .flatten()
    else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (heads, kv_heads, hd, top_k, r, idx_dim, n_idx_h, rotary_dim, eps, theta) =
        (24usize, 2usize, 256usize, 2048usize, 4usize, 128usize, 4usize, 64usize, 1e-6f32, 10000.0f32);
    let norm_w: Vec<f32> = (0..idx_dim)
        .map(|i| 0.8f32 + 0.4f32 * (i as f32) / (idx_dim as f32))
        .collect();
    for (n_kv, seq_len) in [(2048usize, 2usize), (2052, 2), (4096, 2)] {
        assert!(qsa_graph_len_ok(n_kv, 8192, top_k, true, seq_len));
        let q = lcg_signed(0x81, seq_len * heads * hd, 0.25);
        let k = lcg_signed(0x82, n_kv * kv_heads * hd, 0.25);
        let v = lcg_signed(0x83, n_kv * kv_heads * hd, 0.25);
        let keys_idx = lcg_signed(0x84, n_kv * idx_dim, 0.125);
        let q_idx = lcg_signed(0x85, seq_len * n_idx_h * idx_dim, 0.125);
        qsa_device_chain_oracle::qsa_device_chain_parity(
            &dev,
            &q,
            &k,
            &v,
            &keys_idx,
            &q_idx,
            &norm_w,
            n_kv,
            seq_len,
            heads,
            kv_heads,
            hd,
            top_k,
            r,
            idx_dim,
            n_idx_h,
            rotary_dim,
            eps,
            theta,
        )?;
    }
    Ok(())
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
        assert!(qsa_graph_len_ok(n_kv, 8192, top_k, true, 1));
        let q = lcg_signed(0x61, heads * hd, 0.25);
        let k = lcg_signed(0x62, n_kv * kv_heads * hd, 0.25);
        let v = lcg_signed(0x63, n_kv * kv_heads * hd, 0.25);
        let sel = qsa_device_select_host_indices(&q, &k, n_kv, kv_heads, hd, 128, 4, top_k, r)?;
        let mask = build_top_k_mask(n_kv, &sel, None)?;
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
        let mismatches = dev_out
            .iter()
            .zip(&host)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "[MTP-GRAPH-PARITY] n_kv={n_kv} sel={} bitwise_mismatches={mismatches}/{}",
            sel.len(),
            host.len()
        );
        assert_eq!(
            mismatches, 0,
            "n_kv={n_kv}: device-select gather is not bitwise equal to host oracle"
        );
    }
    Ok(())
}
