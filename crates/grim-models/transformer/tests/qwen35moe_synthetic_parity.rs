//! Synthetic-weight parity for the Qwen 3.5 MoE trunk.
//!
//! This family has no checkpoint on the box, so the fixture IS the gate: a
//! tiny hand-built model runs the same deterministic weights on CPU and on
//! ROCm, and the multi-row forward must agree. Multi-row is the interesting
//! part - it engages the grouped MoE path.

use grim_backend_cpu::cpu_tensor;
use grim_core::model::CausalLm;
use grim_models_transformer::qwen35moe::{
    Qwen35Moe, Qwen35MoeBlock, Qwen35MoeConfig, Qwen35MoeLayer,
};
use grim_nn::moe::{ExpertBank, ExpertTriple, MoeFfn, MoeRouter, RouterKind};
use grim_nn::{Linear, RmsNorm, Rope};
use grim_tensor::{Device, Shape, Tensor};

fn lcg(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * scale
        })
        .collect()
}

fn lin(in_dim: usize, out_dim: usize, seed: u64, dev: &Device) -> Linear {
    let t = cpu_tensor(lcg(seed, out_dim * in_dim, 0.1), Shape::new(vec![out_dim, in_dim]));
    let t = grim_nn::modules::move_to_device(&t, dev).unwrap();
    Linear::from_tensor(t, None)
}

fn rms(dim: usize, seed: u64, dev: &Device) -> RmsNorm {
    let t = cpu_tensor(lcg(seed, dim, 0.1), Shape::new(vec![dim]));
    let t = grim_nn::modules::move_to_device(&t, dev).unwrap();
    RmsNorm::new(t, 1e-6)
}

fn cfg() -> Qwen35MoeConfig {
    Qwen35MoeConfig {
        vocab_size: 128,
        hidden_size: 64,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 16,
        num_layers: 1,
        intermediate_size: 32,
        num_experts: 4,
        num_experts_per_tok: 2,
        shared_expert_intermediate_size: Some(32),
        routed_scaling_factor: 1.0,
        layer_types: vec!["moe".into()],
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_seq_len: 128,
        ..Default::default()
    }
}

/// Deterministic tiny model: identical weights for every device.
fn build(dev: &Device) -> Qwen35Moe {
    build_with_shared_expert(dev, Some(32))
}

/// Same deterministic model, with the shared expert either declared (and
/// loaded) or absent, so the two can be compared.
fn build_with_shared_expert(dev: &Device, shared_dim: Option<usize>) -> Qwen35Moe {
    let mut model_cfg = cfg();
    model_cfg.shared_expert_intermediate_size = shared_dim;
    let h = model_cfg.hidden_size;
    let inter = model_cfg.intermediate_size;
    let q_dim = model_cfg.num_heads * model_cfg.head_dim;
    let kv_dim = model_cfg.num_kv_heads * model_cfg.head_dim;
    let n_exp = model_cfg.num_experts;

    let experts = ExpertBank {
        gate: (0..n_exp).map(|e| lin(h, inter, 100 + e as u64, dev)).collect(),
        up: (0..n_exp).map(|e| lin(h, inter, 200 + e as u64, dev)).collect(),
        down: (0..n_exp).map(|e| lin(inter, h, 300 + e as u64, dev)).collect(),
    };
    let router = MoeRouter::new(
        lin(h, n_exp, 400, dev),
        RouterKind::SoftmaxTopK,
        model_cfg.num_experts_per_tok,
        n_exp,
        None,
    );
    let shared = shared_dim.map(|dim| ExpertTriple {
        gate: lin(h, dim, 500, dev),
        up: lin(h, dim, 501, dev),
        down: lin(dim, h, 502, dev),
        inter: dim,
        hidden: h,
    });
    let ffn = MoeFfn::new(router, experts, shared, model_cfg.routed_scaling_factor);

    let block = Qwen35MoeBlock {
        wq: lin(h, q_dim, 10, dev),
        wk: lin(h, kv_dim, 11, dev),
        wv: lin(h, kv_dim, 12, dev),
        wo: lin(q_dim, h, 13, dev),
        attn_norm: rms(h, 14, dev),
        ffn_norm: rms(h, 15, dev),
        moe: Qwen35MoeLayer { ffn },
        rope: Rope::new(model_cfg.head_dim, model_cfg.rope_theta),
        num_heads: model_cfg.num_heads,
        num_kv_heads: model_cfg.num_kv_heads,
        head_dim: model_cfg.head_dim,
    };

    Qwen35Moe {
        tok_embeddings: lin(h, model_cfg.vocab_size, 20, dev),
        layers: vec![block],
        norm: rms(h, 21, dev),
        output: lin(h, model_cfg.vocab_size, 22, dev),
        cfg: model_cfg,
        device: dev.clone(),
    }
}

fn ids_tensor(ids: &[u32]) -> Tensor {
    cpu_tensor(
        ids.iter().map(|&x| x as f32).collect(),
        Shape::new(vec![1, ids.len()]),
    )
}

fn pos_tensor(start: usize, len: usize) -> Tensor {
    cpu_tensor(
        (start..start + len).map(|x| x as f32).collect(),
        Shape::new(vec![1, len]),
    )
}

#[test]
fn synthetic_multi_row_matches_cpu() {
    let Ok(_dev) = grim_backend_rocm::RocmDevice::try_new(0) else {
        eprintln!("[skipped: no ROCm device]");
        return;
    };
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return;
    }
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let cpu_model = build(&Device::Cpu);
    let gpu_model = build(&Device::Rocm(0));

    for rows in [1usize, 2, 4] {
        let ids: Vec<u32> = (0..rows as u32).map(|i| i % 7 + 1).collect();
        let mut sc = CausalLm::new_session(&cpu_model);
        let mut sg = CausalLm::new_session(&gpu_model);
        let out_c = CausalLm::forward(&cpu_model, &mut *sc, &ids_tensor(&ids), &pos_tensor(0, rows), &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let out_g = CausalLm::forward(&gpu_model, &mut *sg, &ids_tensor(&ids), &pos_tensor(0, rows), &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let maxd = out_c
            .iter()
            .zip(out_g.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rms = out_c.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!("[qwen35moe-synth] rows={rows} maxdiff={maxd:.3e} (cpu rms {rms:.3e})");
        assert!(maxd <= 1e-2, "rows={rows}: cpu vs gpu {maxd}");
    }
}

/// A checkpoint that declares a shared expert must actually run it. The same
/// routed weights, with and without the shared expert, must produce different
/// trunk output - proving the declared expert is applied rather than dropped.
/// CPU-only; the device parity stays in `synthetic_multi_row_matches_cpu`.
#[test]
fn shared_expert_is_applied_when_declared() {
    let with_shared = build_with_shared_expert(&Device::Cpu, Some(32));
    let without_shared = build_with_shared_expert(&Device::Cpu, None);

    let ids = [1u32, 2, 3];
    let run = |m: &Qwen35Moe| {
        let mut s = CausalLm::new_session(m);
        CausalLm::forward(
            m,
            &mut *s,
            &ids_tensor(&ids),
            &pos_tensor(0, ids.len()),
            &[],
        )
        .unwrap()
        .to_vec_f32()
        .unwrap()
    };
    let a = run(&with_shared);
    let b = run(&without_shared);
    let maxd = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        maxd > 1e-4,
        "a declared shared expert must change the output, maxdiff {maxd}"
    );
}
