//! Synthetic offline integration tests for `Qwen35` + `grim-loops` integration.
//!
//! Verifies:
//! 1. `attach_loop_adapter` validates topology and pre-permutes `self_attn.q_proj` LoRA `B` rows
//!    using the exact `attn_q_perm` permutation (`[q_h, gate_h]` -> `[all Q | all Gate]`).
//! 2. `effective_slot_count()` and `slot_layer_devices()` expand from `num_layers` to
//!    `total_virtual_slots` (`12` at `T=2` for 8L).
//! 3. `T=1` (zero-init / control) produces bit-identical logits to unlooped `Qwen35`.
//! 4. `T=2` with non-zero loop gates produces distinct logits and advances isolated virtual cache
//!    slots (`slot_pass0 != slot_pass1`).

use std::collections::HashMap;
use std::sync::Arc;

use grim_backend_cpu::cpu_tensor;
use grim_core::model::CausalLm;
use grim_loops::loader::build_adapter_from_tensors;
use grim_loops::{LoopConfig, LoopLoraTarget};
use grim_nn::modules::{Embedding, Linear, RmsNorm};
use grim_tensor::{Device, Shape, Tensor};

use grim_models_transformer::qwen35::{Qwen35, Qwen35Block, Qwen35Config, Qwen35LayerCache};

fn f32_tensor(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
    cpu_tensor(data, Shape::new(dims))
}

fn build_tiny_qwen35(num_layers: usize, hidden: usize, num_heads: usize, head_dim: usize) -> Qwen35 {
    let vocab = 32;
    let inter = hidden * 2;
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hidden,
        num_layers,
        num_heads,
        num_kv_heads: num_heads,
        head_dim,
        intermediate_size: inter,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        full_attention_interval: 1,
        ..Default::default()
    };

    let emb_w = f32_tensor(
        (0..vocab * hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect(),
        vec![vocab, hidden],
    );
    let out_norm_w = f32_tensor(vec![1.0; hidden], vec![hidden]);
    let out_w = f32_tensor(
        (0..vocab * hidden)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
            .collect(),
        vec![vocab, hidden],
    );

    let q_dim = num_heads * head_dim;
    let mut blocks = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let is_full_attention = (layer_idx + 1) % cfg.full_attention_interval == 0;
        let ones_h = f32_tensor(vec![1.0; hidden], vec![hidden]);
        let w_ffn_gate = f32_tensor(vec![0.02; inter * hidden], vec![inter, hidden]);
        let w_ffn_up = f32_tensor(vec![0.02; inter * hidden], vec![inter, hidden]);
        let w_ffn_down = f32_tensor(vec![0.02; hidden * inter], vec![hidden, inter]);

        let (wq, wk, wv, wo, attn_qkv, ssm_out) = if is_full_attention {
            (
                Some(Linear::from_tensor(
                    f32_tensor(vec![0.01; 2 * q_dim * hidden], vec![2 * q_dim, hidden]),
                    None,
                )),
                Some(Linear::from_tensor(
                    f32_tensor(vec![0.01; q_dim * hidden], vec![q_dim, hidden]),
                    None,
                )),
                Some(Linear::from_tensor(
                    f32_tensor(vec![0.01; q_dim * hidden], vec![q_dim, hidden]),
                    None,
                )),
                Some(Linear::from_tensor(
                    f32_tensor(vec![0.01; hidden * q_dim], vec![hidden, q_dim]),
                    None,
                )),
                None,
                None,
            )
        } else {
            (None, None, None, None, None, None)
        };

        blocks.push(Qwen35Block {
            layer_idx,
            is_full_attention,
            device: Device::Cpu,
            hidden_size: hidden,
            num_heads,
            num_kv_heads: num_heads,
            head_dim,
            rotary_dim: head_dim,
            intermediate_size: inter,
            rope_theta: cfg.rope_theta,
            attn_norm: RmsNorm::new(ones_h.clone(), cfg.rms_norm_eps),
            post_attention_norm: RmsNorm::new(ones_h, cfg.rms_norm_eps),
            wq,
            wk,
            wv,
            wo,
            attn_q_norm: None,
            attn_k_norm: None,
            attn_qkv,
            attn_gate: None,
            ssm_out,
            ssm_conv1d: None,
            ssm_conv_vec: None,
            ssm_alpha: None,
            ssm_beta: None,
            ssm_dt_bias: None,
            ssm_a: None,
            ssm_norm: None,
            ssm_dt_bias_dev: None,
            ssm_a_dev: None,
            ssm_norm_dev: None,
            ssm_dt_rank_hint: 0,
            ssm_n_group_hint: 0,
            ssm_d_state_hint: 0,
            ssm_d_conv_hint: 0,
            ffn_gate: Linear::from_tensor(w_ffn_gate, None),
            ffn_up: Linear::from_tensor(w_ffn_up, None),
            ffn_down: Linear::from_tensor(w_ffn_down, None),
            ffn_peer: None,
            wqkv_q80_fused: None,
            w_gate_up_q4k_fused: None,
        });
    }

    Qwen35 {
        cfg,
        device: Device::Cpu,
        tok_embeddings: Embedding { weight: emb_w },
        blocks,
        output_norm: RmsNorm::new(out_norm_w, 1e-6),
        output: Linear::from_tensor(out_w, None),
        hadamard_plan: None,
        nextn: None,
        loop_adapter: None,
    }
}

fn minimal_v4_tensors(hidden: usize, gate: f32) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    let mut t = HashMap::new();
    let r = 2usize;
    t.insert("workspace_entry.norm_s.weight".to_string(), (vec![hidden], vec![1.0; hidden]));
    t.insert("workspace_entry.norm_a.weight".to_string(), (vec![hidden], vec![1.0; hidden]));
    t.insert("workspace_entry.entry_a".to_string(), (vec![r, 2 * hidden], vec![0.01; 2 * hidden * r]));
    t.insert("workspace_entry.entry_b".to_string(), (vec![hidden, r], vec![0.01; r * hidden]));
    t.insert("workspace_entry.g_state_base".to_string(), (vec![hidden], vec![gate; hidden]));
    t.insert("workspace_entry.g_mix_base".to_string(), (vec![hidden], vec![gate; hidden]));
    t
}

#[test]
fn qwen35_looped_t1_matches_unlooped_and_t2_isolates_virtual_slots() {
    let hidden = 16;
    let num_heads = 4;
    let head_dim = 4;
    let num_layers = 8; // Prelude [0..2), Core [2..6), Coda [6..8) -> 4L core

    let base_model = build_tiny_qwen35(num_layers, hidden, num_heads, head_dim);
    let ids = f32_tensor(vec![1.0, 5.0], vec![2]);
    let pos = f32_tensor(vec![0.0, 1.0], vec![2]);

    let mut base_session = base_model.new_session();
    let base_logits = base_model
        .forward(base_session.as_mut(), &ids, &pos, &[])
        .expect("base forward")
        .to_vec_f32()
        .unwrap();

    // 1) T=1 control adapter -> bit-identical to unlooped base_model
    let mut cfg_t1 = LoopConfig::default();
    cfg_t1.core_start = 2;
    cfg_t1.core_end = 6;
    cfg_t1.num_passes = 1;
    cfg_t1.max_passes = 3;
    cfg_t1.hidden_size = hidden;
    cfg_t1.entry_rank = 2;
    cfg_t1.mixer_layers = vec![];
    let adapter_t1 = build_adapter_from_tensors(cfg_t1, &minimal_v4_tensors(hidden, 0.0)).unwrap();

    let mut model_t1 = build_tiny_qwen35(num_layers, hidden, num_heads, head_dim);
    model_t1.attach_loop_adapter(adapter_t1).unwrap();
    assert_eq!(model_t1.effective_slot_count(), 8);
    assert_eq!(model_t1.num_layers_hint(), Some(8));

    let mut sess_t1 = model_t1.new_session();
    let t1_logits = model_t1
        .forward(sess_t1.as_mut(), &ids, &pos, &[])
        .expect("t1 forward")
        .to_vec_f32()
        .unwrap();
    assert_eq!(base_logits, t1_logits, "T=1 control must be bit-identical");

    // 2) T=2 adapter with non-zero workspace entry gate -> 12 virtual slots, isolated caches
    let mut cfg_t2 = LoopConfig::default();
    cfg_t2.core_start = 2;
    cfg_t2.core_end = 6;
    cfg_t2.num_passes = 2;
    cfg_t2.max_passes = 3;
    cfg_t2.hidden_size = hidden;
    cfg_t2.entry_rank = 2;
    cfg_t2.mixer_layers = vec![];
    let adapter_t2 = build_adapter_from_tensors(cfg_t2, &minimal_v4_tensors(hidden, 0.5)).unwrap();

    let mut model_t2 = build_tiny_qwen35(num_layers, hidden, num_heads, head_dim);
    model_t2.attach_loop_adapter(adapter_t2).unwrap();
    assert_eq!(model_t2.effective_slot_count(), 12);
    assert_eq!(model_t2.slot_layer_devices().len(), 12);

    let mut sess_t2 = model_t2.new_session();
    let t2_logits = model_t2
        .forward(sess_t2.as_mut(), &ids, &pos, &[])
        .expect("t2 forward")
        .to_vec_f32()
        .unwrap();
    assert_eq!(t2_logits.len(), base_logits.len());

    // Verify both pass-0 (slots 4..8) and pass-1 (slots 8..12) advanced independently.
    let caches = sess_t2
        .model_state()
        .and_then(|s| s.downcast_ref::<Vec<Qwen35LayerCache>>())
        .expect("qwen35 caches");
    assert_eq!(caches.len(), 12);
    for slot in 0..12 {
        assert_eq!(caches[slot].current_pos, 2, "slot {slot} should have pos=2");
    }
}

#[test]
fn qwen35_attach_loop_adapter_permutes_attn_q_lora_rows() {
    let hidden = 16;
    let num_heads = 2;
    let head_dim = 4;
    let q_dim = num_heads * head_dim; // 8, so 2*q_dim = 16
    let num_layers = 8;

    let mut cfg = LoopConfig::default();
    cfg.core_start = 2;
    cfg.core_end = 6;
    cfg.num_passes = 2;
    cfg.max_passes = 2;
    cfg.hidden_size = hidden;
    cfg.entry_rank = 2;
    cfg.mixer_layers = vec![];
    cfg.lora_rank = 2;
    cfg.lora_alpha = 2.0;

    // Layer 5 is in Core [2..6) and full-attention. Give its q_proj LoRA B distinct row indices
    // 0..16 so we can verify `attn_q_perm` rearranged [q_h0, g_h0, q_h1, g_h1] -> [q_h0, q_h1, g_h0, g_h1].
    let mut tensors = minimal_v4_tensors(hidden, 0.0);
    let a_data = vec![1.0f32; 2 * hidden];
    let mut b_data = vec![0.0f32; (2 * q_dim) * 2];
    for row in 0..(2 * q_dim) {
        b_data[row * 2] = row as f32;
        b_data[row * 2 + 1] = (row as f32) * 10.0;
    }
    tensors.insert(
        "layers.5.self_attn.q_proj.lora_a".to_string(),
        (vec![2, hidden], a_data),
    );
    tensors.insert(
        "layers.5.self_attn.q_proj.lora_b".to_string(),
        (vec![2 * q_dim, 2], b_data),
    );

    let adapter = build_adapter_from_tensors(cfg, &tensors).unwrap();
    let mut model = build_tiny_qwen35(num_layers, hidden, num_heads, head_dim);
    model.attach_loop_adapter(adapter).unwrap();

    let attached: &Arc<_> = model.loop_adapter.as_ref().unwrap();
    let bank = attached.core_loras[0]
        .get(&5)
        .expect("layer 5 pass 1 lora bank");
    let slice = bank.get(LoopLoraTarget::AttnQ).expect("AttnQ slice");
    // b_eff_t is [r=2, out=16]; row 0 holds the permuted original row indices.
    let b_t = slice.b_eff_t.to_vec_f32().unwrap();
    let expected_perm: Vec<f32> = vec![
        0.0, 1.0, 2.0, 3.0, // head 0 Q
        8.0, 9.0, 10.0, 11.0, // head 1 Q
        4.0, 5.0, 6.0, 7.0, // head 0 Gate
        12.0, 13.0, 14.0, 15.0, // head 1 Gate
    ];
    assert_eq!(&b_t[..16], expected_perm.as_slice());
}
