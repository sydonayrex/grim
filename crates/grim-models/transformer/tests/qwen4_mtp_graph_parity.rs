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

// ── Fixed-shape M=2/M=3 MTP verify graph parity + captured rollback ──────────

use std::sync::Arc;

use grim_core::error::Result as CoreResult;
use grim_core::model::{AdapterHandle, CausalLm};
use grim_core::session::SessionT;
use grim_models_transformer::qwen4_mtp::{Qwen4MtpProvider, Qwen4MtpVerifyGraph};
use grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession;
use grim_speculative::{MtpProviderAdapter, SpeculativeCausalLm};
use grim_tensor::{Device, Shape, Tensor};

fn read_rocm_bytes(t: &Tensor) -> Vec<u8> {
    t.storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .expect("RocmStorage in GPU parity test")
        .copy_to_host()
        .expect("device state readback in test")
}

const QWEN4_MAIN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
);

fn with_env<T>(key: &str, value: &str, f: impl FnOnce() -> T) -> T {
    temp_env::with_var(key, Some(value), f)
}

fn gpu_device() -> Option<grim_backend_rocm::RocmDevice> {
    grim_backend_rocm::gpu_test_enabled()
        .then(|| grim_backend_rocm::RocmDevice::try_new(0).ok())
        .flatten()
}

fn fixed_prompt_ids(n: usize) -> Vec<u32> {
    [248045u32, 1156, 198, 814, 20139, 1204, 264, 94562]
        .iter()
        .cycle()
        .take(n)
        .copied()
        .collect()
}

fn scalar_row(v: u32) -> Tensor {
    grim_backend_cpu::cpu_tensor(vec![v as f32], Shape::new(vec![1]))
}

fn load_qwen4_mtp_provider() -> CoreResult<Option<Arc<Qwen4MtpProvider>>> {
    if !std::path::Path::new(QWEN4_MAIN).exists() {
        return Ok(None);
    }
    let model = grim_engine::model_loader::load_model_from_gguf(QWEN4_MAIN, Device::Rocm(0))?;
    let provider = *model
        .into_any()
        .downcast::<Qwen4MtpProvider>()
        .expect("Qwen4MtpProvider (GRIM_FLASH_MTP=1)");
    Ok(Some(Arc::new(provider)))
}

fn wrap_qwen4(provider: &Arc<Qwen4MtpProvider>) -> SpeculativeCausalLm {
    let adapter = Arc::new(MtpProviderAdapter::new(provider.clone()));
    let mut wrapped = SpeculativeCausalLm::with_native_mtp(
        Box::new(MtpProviderAdapter::new(provider.clone())),
        adapter,
    );
    wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
    wrapped
}

/// Greedy decode trace: `(accepted_count, emitted_token, emitted_logits_bits)`.
/// Bitwise `f32::to_bits()` comparison only - no epsilon.
fn run_mtp_tokens(
    provider: &Arc<Qwen4MtpProvider>,
    prompt: &[u32],
    steps: usize,
) -> CoreResult<Vec<(usize, u32, Vec<u32>)>> {
    let wrapped = wrap_qwen4(provider);
    let mut sess = wrapped.new_session();
    sess.set_sampling_greedy(true);
    let pre_ids = grim_backend_cpu::cpu_tensor(
        prompt.iter().map(|&t| t as f32).collect(),
        Shape::new(vec![prompt.len()]),
    );
    let pre_pos = grim_backend_cpu::cpu_tensor(
        (0..prompt.len()).map(|i| i as f32).collect(),
        Shape::new(vec![prompt.len()]),
    );
    wrapped.forward(sess.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle])?;

    let vocab = provider.cfg.vocab_size;
    let mut tok = prompt[prompt.len() - 1];
    let mut trace = Vec::with_capacity(steps);
    for _ in 0..steps {
        let pos = sess.current_pos() as u32;
        let out = wrapped
            .forward(
                sess.as_mut(),
                &scalar_row(tok),
                &scalar_row(pos),
                &[] as &[AdapterHandle],
            )?
            .to_vec_f32()?;
        let accepted = sess.last_accepted_tokens().max(1);
        let rows = (out.len() / vocab).max(1);
        let last = &out[(rows - 1) * vocab..rows * vocab];
        let emitted = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        trace.push((accepted, emitted, last.iter().map(|x| x.to_bits()).collect()));
        tok = emitted;
    }
    Ok(trace)
}

#[test]
fn qwen4_verify_graph_switch_is_opt_in() {
    assert!(!with_env("GRIM_MTP_VERIFY_GRAPH", "0", || {
        grim_models_transformer::qwen4_mtp::qwen4_mtp_verify_graph_enabled()
    }));
    assert!(with_env("GRIM_MTP_VERIFY_GRAPH", "1", || {
        grim_models_transformer::qwen4_mtp::qwen4_mtp_verify_graph_enabled()
    }));
}

#[ignore = "requires ROCm hardware and Qwen4MoE checkpoint; GRIM_GPU_TEST=1"]
#[test]
fn qwen4_mtp_graph_matches_eager_m2_and_m3() -> CoreResult<()> {
    let Some(_dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    if !std::path::Path::new(QWEN4_MAIN).exists() {
        eprintln!("[SKIP] Qwen4MoE checkpoint not present");
        return Ok(());
    }
    for m in [2usize, 3] {
        let depth = (m - 1).to_string();
        let provider = with_env("GRIM_MTP_DEPTH", &depth, load_qwen4_mtp_provider)?
            .expect("Qwen4MtpProvider loaded at the requested depth");
        let prompt = fixed_prompt_ids(24);
        // Pin the adaptive depth floor and disable the may-verify gate so a
        // timing difference between the eager and captured arms cannot send one
        // down a plain step and the other through an MTP verify window. This
        // gate compares model state and logits, not scheduler timing.
        let run_pinned = |graph: &str| {
            with_env("GRIM_MTP_VERIFY_GRAPH", graph, || {
                with_env("GRIM_SPEC_MIN_DEPTH", "1", || {
                    with_env("GRIM_SPEC_MAY_VERIFY", "0", || {
                        run_mtp_tokens(&provider, &prompt, 16)
                    })
                })
            })
        };
        let eager = run_pinned("0")?;
        let graph = run_pinned("1")?;
        assert_eq!(eager.len(), graph.len(), "M={m}: step count");
        for (step, (e, g)) in eager.iter().zip(&graph).enumerate() {
            assert_eq!(e.0, g.0, "M={m} step={step}: accepted count");
            assert_eq!(e.1, g.1, "M={m} step={step}: emitted token");
            assert_eq!(e.2, g.2, "M={m} step={step}: logits must be bitwise equal");
        }
    }
    Ok(())
}

/// M=3 verify where row 0 accepts and rows 1..2 reject: restored draft-slot
/// lengths and GDN conv/ssm state must equal the no-draft row-0 baseline
/// bitwise (`to_bits()`), with no epsilon.
#[ignore = "requires ROCm hardware and Qwen4MoE checkpoint; GRIM_GPU_TEST=1"]
#[test]
fn mid_window_reject_restores_base_row_state() -> CoreResult<()> {
    let Some(_dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    if !std::path::Path::new(QWEN4_MAIN).exists() {
        eprintln!("[SKIP] Qwen4MoE checkpoint not present");
        return Ok(());
    }
    // Keep the provider, prefill, baseline and captured window under the same
    // `GRIM_MTP_VERIFY_GRAPH=1` switch so every step sizes `device_caches` for
    // all 40 GDN trunk layers plus the full-attention MTP draft slot (41 total).
    with_env("GRIM_MTP_VERIFY_GRAPH", "1", || -> CoreResult<()> {
        let provider =
            with_env("GRIM_MTP_DEPTH", "2", load_qwen4_mtp_provider)?.expect("Qwen4MtpProvider loaded at depth 2");

        let wrapped = wrap_qwen4(&provider);
        let mut sess = wrapped.new_session();
        sess.set_sampling_greedy(true);
        let prompt = fixed_prompt_ids(24);
        let pre_ids = grim_backend_cpu::cpu_tensor(
            prompt.iter().map(|&t| t as f32).collect(),
            Shape::new(vec![prompt.len()]),
        );
        let pre_pos = grim_backend_cpu::cpu_tensor(
            (0..prompt.len()).map(|i| i as f32).collect(),
            Shape::new(vec![prompt.len()]),
        );
        wrapped.forward(sess.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle])?;

        let pos = sess.current_pos() as u32;
        let base_tok = prompt[prompt.len() - 1];
        let hooks = sess.recurrent_hooks().expect("Qwen38RecurrentHooks");
        let pre = hooks
            .snapshot_recurrent(sess.model_state().expect("model state"), pos as usize)?
            .expect("recurrent snapshot");

        // No-draft baseline: a single base row at `base_tok` with the draft-slot
        // device cache initialized (41 device_caches, matching the verify window).
        let _ = wrapped.forward(
            sess.as_mut(),
            &scalar_row(base_tok),
            &scalar_row(pos),
            &[] as &[AdapterHandle],
        )?;
        let snapshot_states = |sess: &dyn SessionT| -> CoreResult<(Vec<Vec<u32>>, Vec<usize>, Option<usize>, Option<u32>)> {
            let st = sess
                .model_state()
                .and_then(|s| s.downcast_ref::<Qwen38GdnSession>())
                .expect("Qwen38GdnSession");
            let mut states = Vec::new();
            for dc_opt in &st.device_caches {
                if let Some(dc) = dc_opt {
                    for t in [&dc.conv_state, &dc.ssm_state] {
                        let bytes = read_rocm_bytes(t);
                        let bits = bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        states.push(bits);
                    }
                }
            }
            let slot = provider.cfg.num_layers;
            let arena = st.dev_kv.get(slot).and_then(|a| a.as_ref());
            let kv_len = arena.map(|a| a.len);
            let len_dev = arena.map(|a| {
                let bytes = read_rocm_bytes(&a.len_dev);
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            });
            Ok((
                states,
                vec![
                    st.qsa_keys.get(slot).map_or(0, |v| v.len()),
                    st.kv_k.get(slot).map_or(0, |v| v.len()),
                    st.kv_v.get(slot).map_or(0, |v| v.len()),
                ],
                kv_len,
                len_dev,
            ))
        };
        let baseline = snapshot_states(sess.as_mut())?;
        let caches = &sess
            .model_state()
            .and_then(|s| s.downcast_ref::<Qwen38GdnSession>())
            .expect("Qwen38GdnSession")
            .device_caches;
        assert_eq!(
            caches.len(),
            provider.cfg.num_layers + 1,
            "baseline must size all trunk layers plus the MTP draft slot"
        );
        // Gated DeltaNet (`linear_attention`) trunk layers own device conv/ssm
        // caches; full-attention/QSA layers (3, 7, ..., 39) and the full-attention
        // MTP draft slot (`blk.40`) own a device KV arena and QSA key tail
        // instead, and have no GDN device cache to initialize.
        for (li, kind) in provider.cfg.layer_types.iter().enumerate() {
            assert_eq!(
                caches[li].is_some(),
                kind == "linear_attention",
                "layer {li} ({kind}) device cache presence"
            );
        }
        assert!(
            caches[provider.cfg.num_layers].is_none(),
            "full-attention draft slot has no GDN device cache"
        );

        // Rewind to pre-window, then run a captured M=3 verify and reject rows 1..2.
        hooks.restore_recurrent(sess.model_state_mut().expect("model state"), pre.as_ref())?;
        sess.set_pos(pos as usize);
        let mut graph_slot: Option<Box<dyn std::any::Any + Send>> = Some(Box::new(
            Qwen4MtpVerifyGraph::new(3, provider.cfg.num_layers),
        ));
        let window = [base_tok, 0u32, 0u32];
        let logits = provider
            .forward_verify_graph(&mut graph_slot, sess.as_mut(), &window, pos, 3)?
            .expect("M=3 verify graph logits");
        assert_eq!(logits.shape().dims(), &vec![3, provider.cfg.vocab_size]);

        let restored = provider.restore_verify_graph_row(&mut graph_slot, sess.as_mut(), 0)?;
        assert!(restored, "mid-window reject must restore row 0 checkpoint");
        let got = snapshot_states(sess.as_mut())?;
        assert_eq!(got.0, baseline.0, "GDN conv/ssm state must match the no-draft baseline bitwise");
        assert_eq!(got.1, baseline.1, "draft slot qsa/k/v lengths must match baseline");
        assert_eq!(got.2, baseline.2, "draft slot device KV length must match baseline");
        assert_eq!(got.3, baseline.3, "draft slot device KV length scalar must match baseline");

        // F1 regression: M=3 with accepted_count=1 must restore S1 (state
        // after draft token 1), not S2 (state after the LAST draft step).
        // Build an independent S1 baseline from an M=2 (depth 1) window.
        hooks.restore_recurrent(sess.model_state_mut().expect("model state"), pre.as_ref())?;
        sess.set_pos(pos as usize);
        let mut m2_graph: Option<Box<dyn std::any::Any + Send>> = Some(Box::new(
            Qwen4MtpVerifyGraph::new(2, provider.cfg.num_layers),
        ));
        let window2 = [base_tok, 0u32];
        let logits2 = provider
            .forward_verify_graph(&mut m2_graph, sess.as_mut(), &window2, pos, 2)?
            .expect("M=2 verify graph logits");
        assert_eq!(logits2.shape().dims(), &vec![2, provider.cfg.vocab_size]);
        // S1 is the state after the base row AND the first accepted draft:
        // commit exactly one draft step to the draft slot (the provider was
        // loaded at depth 2, so `predict_mtp_tokens_after_forward` would
        // commit two drafts and build S2 instead).
        let next_id =
            grim_models_transformer::qwen4exp_flash_next::argmax_last_row_on_device(&logits2)?;
        let wide = sess
            .get_last_wide_hidden_state()
            .expect("wide hidden state after M=2 forward");
        let hc_dim = provider.cfg.hc_count * provider.cfg.hidden_size;
        let rows = wide.shape().elem_count() / hc_dim;
        let wide_last = {
            let (storage, _) = grim_backend_rocm::RocmDevice::shared(0)
                .slice_rows_f32(wide.storage().as_ref(), rows - 1, 1, hc_dim)?;
            Tensor::new(
                std::sync::Arc::from(storage),
                Shape::new(vec![1, hc_dim]),
                wide.dtype(),
                wide.provenance().clone(),
                wide.device().clone(),
            )
        };
        let embed = provider.base.embed_single_token(next_id)?;
        let mut state: grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession =
            std::mem::take(
                sess.model_state_mut()
                    .expect("model state")
                    .downcast_mut()
                    .expect("Qwen38GdnSession"),
            );
        let slot = provider.cfg.num_layers;
        let draft_pos = sess.current_pos().saturating_sub(1) as u32;
        grim_models_transformer::qwen4exp_decode_graph::with_verify_gdn_role(
            grim_models_transformer::qwen4exp_decode_graph::VerifyGdnRole::DraftStep,
            || {
                provider
                    .head
                    .draft_step_graph(
                        &embed,
                        &wide_last,
                        &[draft_pos],
                        &provider.cfg,
                        &mut state.caches[slot],
                        state.device_caches.get_mut(slot),
                        Some(&mut state.decode_graph),
                        &mut state.qsa_keys[slot],
                        &mut state.kv_k[slot],
                        &mut state.kv_v[slot],
                        state.dev_kv.get_mut(slot),
                    )
                    .map(|_| ())
            },
        )?;
        sess.set_model_state(Box::new(state));
        let s1_baseline = snapshot_states(sess.as_mut())?;

        hooks.restore_recurrent(sess.model_state_mut().expect("model state"), pre.as_ref())?;
        sess.set_pos(pos as usize);
        let mut m3_graph: Option<Box<dyn std::any::Any + Send>> = Some(Box::new(
            Qwen4MtpVerifyGraph::new(3, provider.cfg.num_layers),
        ));
        let _ = provider
            .forward_verify_graph(&mut m3_graph, sess.as_mut(), &window, pos, 3)?
            .expect("M=3 verify graph logits");
        assert!(
            provider.restore_verify_graph_row(&mut m3_graph, sess.as_mut(), 1)?,
            "accepted_count=1 rollback must restore the S1 checkpoint"
        );
        let got_s1 = snapshot_states(sess.as_mut())?;
        assert_eq!(got_s1.0, s1_baseline.0, "M=3 accepted_count=1 GDN state must equal S1 bitwise");
        assert_eq!(got_s1.1, s1_baseline.1, "draft slot qsa/k/v lengths must equal S1");
        assert_eq!(got_s1.2, s1_baseline.2, "draft slot device KV length must equal S1");
        assert_eq!(got_s1.3, s1_baseline.3, "draft slot device KV scalar must equal S1");
        Ok(())
    })
}
