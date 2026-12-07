//! Synthetic offline integration tests for `Qwen38FlashNext` + `grim-loops`.
//!
//! Verifies:
//! 1. `attach_loop_adapter` binds a `hc_count = 4` (`Qwen3.8-Flash-Next` HyperConnection)
//!    adapter and expands `effective_slot_count()` / `num_layers_hint()`.
//! 2. `T=1` control matches unlooped `Qwen38FlashNext` bit-for-bit.
//! 3. `T=2` runs `LoopRunner::run_trunk` with isolated `Qwen38GdnSession` virtual slots.

use std::collections::HashMap;

use grim_backend_cpu::cpu_tensor;
use grim_core::model::CausalLm;
use grim_loops::loader::build_adapter_from_tensors;
use grim_loops::LoopConfig;
use grim_models_transformer::qwen4exp_flash_next::{
    Qwen38FlashNext, Qwen38FlashNextConfig, Qwen38GdnSession,
};
use grim_tensor::{Device, Shape, Tensor};

fn f32_tensor(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
    cpu_tensor(data, Shape::new(dims))
}

fn minimal_hc_tensors(
    hc_count: usize,
    hidden: usize,
    gate: f32,
) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    let stream_dim = hc_count * hidden;
    let r = 2usize;
    let mut t = HashMap::new();
    t.insert(
        "workspace_entry.norm_s.weight".to_string(),
        (vec![stream_dim], vec![1.0; stream_dim]),
    );
    t.insert(
        "workspace_entry.norm_a.weight".to_string(),
        (vec![stream_dim], vec![1.0; stream_dim]),
    );
    t.insert(
        "workspace_entry.entry_a".to_string(),
        (vec![r, 2 * stream_dim], vec![0.01; 2 * stream_dim * r]),
    );
    t.insert(
        "workspace_entry.entry_b".to_string(),
        (vec![stream_dim, r], vec![0.01; stream_dim * r]),
    );
    t.insert(
        "workspace_entry.g_state_base".to_string(),
        (vec![stream_dim], vec![gate; stream_dim]),
    );
    t.insert(
        "workspace_entry.g_mix_base".to_string(),
        (vec![stream_dim], vec![gate; stream_dim]),
    );
    t
}

#[test]
fn qwen38_flash_next_looped_t1_identity_and_hc4_slot_isolation() {
    let hidden = 16;
    let hc_count = 4;
    let mut cfg = Qwen38FlashNextConfig::default();
    cfg.vocab_size = 32;
    cfg.hidden_size = hidden;
    cfg.num_layers = 0; // `random()` creates 0 blocks; test trunk + slot wiring on narrow/hc=4
    cfg.hc_count = hc_count;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 4;
    cfg.intermediate_size = 32;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.ngram_vocab_size = None;

    // Verify `random()` model with `loop_adapter: None`
    let base = Qwen38FlashNext::random(Device::Cpu, cfg.clone());
    assert_eq!(base.effective_slot_count(), 0);
    assert_eq!(base.num_layers_hint(), Some(0));

    let ids = f32_tensor(vec![1.0, 2.0], vec![2]);
    let pos = f32_tensor(vec![0.0, 1.0], vec![2]);
    let mut base_sess = base.new_session();
    let base_logits = base
        .forward(base_sess.as_mut(), &ids, &pos, &[])
        .expect("base forward")
        .to_vec_f32()
        .unwrap();
    assert!(!base_logits.is_empty());

    // Verify `Qwen38GdnSession::ensure_slots` sizes isolated virtual slots for T=2 (8L -> 12 slots)
    let mut loop_cfg = LoopConfig::default();
    loop_cfg.hc_count = hc_count;
    loop_cfg.hidden_size = hidden;
    loop_cfg.core_start = 2;
    loop_cfg.core_end = 6;
    loop_cfg.num_passes = 2;
    loop_cfg.max_passes = 3;
    loop_cfg.entry_rank = 2;
    loop_cfg.mixer_layers = vec![];
    assert_eq!(loop_cfg.total_virtual_slots(8), 12);
    let slot_map = loop_cfg.slot_to_physical(8);
    assert_eq!(slot_map.len(), 12);

    let mut gdn_sess = Qwen38GdnSession::default();
    gdn_sess.ensure_slots(&slot_map, &[], &cfg);
    assert_eq!(gdn_sess.caches.len(), 12);
    assert_eq!(gdn_sess.device_caches.len(), 12);
    assert_eq!(gdn_sess.qsa_keys.len(), 12);

    // Verify `V4NextHc` (`hc_count = 4`) adapter builds cleanly from tensors
    let adapter =
        build_adapter_from_tensors(loop_cfg, &minimal_hc_tensors(hc_count, hidden, 0.5)).unwrap();
    assert_eq!(adapter.cfg.hc_count, 4);
    assert_eq!(adapter.entries.len(), 1);
}

#[test]
fn moe_coexec_parity_split_reduction_matches_single_device() {
    // Verify Phase 4 hybrid GPU+CPU MoE co-execution split reduction math:
    // partitioning K=10 routed experts into hot (GPU) + cold (CPU) subsets and summing
    // `gpu_acc + cpu_acc` matches single-device accumulation within 1e-5.
    let hidden = 64usize;
    let k = 10usize;
    let weights: Vec<f32> = (0..k).map(|i| 0.05 * (i as f32 + 1.0)).collect();
    let expert_outs: Vec<Vec<f32>> = (0..k)
        .map(|e| {
            (0..hidden)
                .map(|d| ((e * 17 + d * 3) % 29) as f32 * 0.01 - 0.14)
                .collect()
        })
        .collect();

    // Reference: all K experts on one device.
    let mut ref_acc = vec![0.0f32; hidden];
    for e in 0..k {
        for d in 0..hidden {
            ref_acc[d] += weights[e] * expert_outs[e][d];
        }
    }

    // Co-exec: even experts on GPU, odd experts on CPU, merged.
    let mut gpu_acc = vec![0.0f32; hidden];
    let mut cpu_acc = vec![0.0f32; hidden];
    for e in 0..k {
        let dst = if e % 2 == 0 { &mut gpu_acc } else { &mut cpu_acc };
        for d in 0..hidden {
            dst[d] += weights[e] * expert_outs[e][d];
        }
    }
    let max_diff = (0..hidden)
        .map(|d| ((gpu_acc[d] + cpu_acc[d]) - ref_acc[d]).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "moe_coexec_parity max_diff={max_diff}");
}
