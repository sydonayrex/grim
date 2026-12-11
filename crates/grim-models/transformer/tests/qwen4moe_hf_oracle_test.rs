//! Numerical oracle for the Qwen4 text trunk.
//!
//! `scripts/qwen4_tiny_oracle.py` runs the installed HF reference
//! (`transformers/models/qwen4_moe`) on a tiny random config and dumps every
//! parameter plus the final logits. This test re-keys those parameters into
//! the GGUF tensor names grim loads (applying the same fusions the GGUF
//! converter does) and compares the forward result - the first gate that
//! checks NUMBERS for the whole trunk, not just shapes.
//!
//! Regenerate the fixture with:
//!   python3 scripts/qwen4_tiny_oracle.py > crates/grim-models/transformer/tests/fixtures/qwen4_tiny_oracle.json

use std::collections::HashMap;
use std::path::Path;

use grim_core::model::CausalLm;
use grim_models_transformer::qwen4exp_flash_next::{Qwen38FlashNext, Qwen38FlashNextConfig};
use grim_nn::WeightSource;
use grim_tensor::provider::{RawTensor, TensorMeta, TensorProvider};
use grim_tensor::{DType, Device, QuantProvenance, Shape};

type T2 = (Vec<usize>, Vec<f32>);

fn fixture(name: &str) -> serde_json::Value {
    let p = match std::env::var("GRIM_QWEN4_ORACLE") {
        Ok(path) => std::path::PathBuf::from(path),
        Err(_) => Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    };
    serde_json::from_str(
        &std::fs::read_to_string(&p).expect("tiny oracle fixture must be checked in"),
    )
    .expect("fixture is valid json")
}

fn tensor(fx: &serde_json::Value, name: &str) -> T2 {
    let t = &fx["tensors"][name];
    assert!(!t.is_null(), "fixture is missing tensor {name}");
    let shape: Vec<usize> = t["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let data: Vec<f32> = t["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    (shape, data)
}

fn u64_array(fx: &serde_json::Value, section: &str, key: &str) -> Vec<u64> {
    fx[section][key]
        .as_array()
        .unwrap_or_else(|| panic!("fixture is missing {section}.{key}"))
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect()
}

/// `Qwen4MoeTextRMSNorm` is 0-centered and applies `(1 + w)`; the GGUF
/// converter folds that into the stored gamma (verified against the real
/// checkpoint). The fixture must fold identically to be comparable.
fn plus1(t: T2) -> T2 {
    (t.0, t.1.into_iter().map(|v| v + 1.0).collect())
}

/// Concatenates 2-D tensors along the output (row) dimension.
fn cat_rows(parts: &[T2]) -> T2 {
    let cols = parts[0].0[1];
    let mut shape = vec![0usize, cols];
    let mut data = Vec::new();
    for (s, d) in parts {
        assert_eq!(s.len(), 2);
        assert_eq!(s[1], cols, "row concat needs equal column counts");
        shape[0] += s[0];
        data.extend_from_slice(d);
    }
    (shape, data)
}

/// Slices rows `[a, part, c]` of dim 1 of a `[n, rows, c]` bank, keeping the
/// `[n, out, in]` order the GGUF expert tensors use.
fn expert_slice(shape: &[usize], data: &[f32], part: std::ops::Range<usize>) -> T2 {
    let (n, rows, h) = (shape[0], shape[1], shape[2]);
    let p = part.len();
    let inner = rows * h;
    let mut out = Vec::with_capacity(n * p * h);
    for e in 0..n {
        let base = e * inner + part.start * h;
        out.extend_from_slice(&data[base..base + p * h]);
    }
    (vec![n, p, h], out)
}

/// Builds the GGUF-named weight map from the HF fixture, applying exactly the
/// fusions the GGUF converter applies to this checkpoint family.
fn gguf_weights(fx: &serde_json::Value) -> HashMap<String, T2> {
    let cfg = &fx["config"];
    let n_layers = cfg["num_hidden_layers"].as_u64().unwrap() as usize;
    let inter = cfg["moe_intermediate_size"].as_u64().unwrap() as usize;
    let ple_layer = cfg["ple_layer_ids"]
        .as_array()
        .unwrap()
        .first()
        .map(|v| v.as_u64().unwrap() as usize - 1);
    let mut w: HashMap<String, T2> = HashMap::new();
    let mut put = |name: String, t: T2| {
        w.insert(name, t);
    };

    // Root. The embedding weight is [vocab, hidden] in both layouts.
    let (s, d) = tensor(fx, "model.embed_tokens.weight");
    put("token_embd.weight".into(), (s, d));
    let (s, d) = tensor(fx, "lm_head.weight");
    put("output.weight".into(), (s, d));
    let (s, d) = tensor(fx, "model.hyper_connection_mixer.hc_norm.weight");
    put("output_hc_norm.weight".into(), plus1((s, d)));
    let (s, d) = tensor(fx, "model.hyper_connection_mixer.input_mix_weight_down.weight");
    put("output_hc_down.weight".into(), (s, d));
    let (s, d) = tensor(fx, "model.hyper_connection_mixer.input_mix_weight_up.weight");
    put("output_hc_up.weight".into(), (s, d));

    for l in 0..n_layers {
        let p = format!("model.layers.{l}");
        let g = format!("blk.{l}");

        // Hyper-connections: GGUF fuses down+inject into one [hc_lr + hc, hc*hidden].
        for (hf, gguf) in [
            ("attn_hyper_connection", "hc_attn"),
            ("mlp_hyper_connection", "hc_ffn"),
        ] {
            let (s, d) = tensor(fx, &format!("{p}.{hf}.hc_norm.weight"));
            put(format!("{g}.{gguf}_norm.weight"), plus1((s, d)));
            let down = tensor(fx, &format!("{p}.{hf}.input_mix_weight_down.weight"));
            let inject = tensor(fx, &format!("{p}.{hf}.block_inject_weight.weight"));
            put(format!("{g}.{gguf}_down_inject.weight"), cat_rows(&[down, inject]));
            let (s, d) = tensor(fx, &format!("{p}.{hf}.input_mix_weight_up.weight"));
            put(format!("{g}.{gguf}_up.weight"), (s, d));
        }

        // MoE.
        let (s, d) = tensor(fx, &format!("{p}.mlp.gate.weight"));
        put(format!("{g}.ffn_gate_inp.weight"), (s, d));
        let (s, d) = tensor(fx, &format!("{p}.mlp.experts.gate_up_proj"));
        put(
            format!("{g}.ffn_gate_exps.weight"),
            expert_slice(&s, &d, 0..inter),
        );
        put(
            format!("{g}.ffn_up_exps.weight"),
            expert_slice(&s, &d, inter..2 * inter),
        );
        let (s, d) = tensor(fx, &format!("{p}.mlp.experts.down_proj"));
        put(
            format!("{g}.ffn_down_exps.weight"),
            expert_slice(&s, &d, 0..s[1]),
        );
        let (s, d) = tensor(fx, &format!("{p}.mlp.shared_expert.gate_proj.weight"));
        put(format!("{g}.ffn_gate_shexp.weight"), (s, d));
        let (s, d) = tensor(fx, &format!("{p}.mlp.shared_expert.up_proj.weight"));
        put(format!("{g}.ffn_up_shexp.weight"), (s, d));
        let (s, d) = tensor(fx, &format!("{p}.mlp.shared_expert.down_proj.weight"));
        put(format!("{g}.ffn_down_shexp.weight"), (s, d));
        let (s, d) = tensor(fx, &format!("{p}.mlp.shared_expert_gate.weight"));
        put(format!("{g}.ffn_gate_inp_shexp.weight"), (s, d));

        if fx["tensors"][format!("{p}.linear_attn.in_proj_qkv.weight")]
            .is_null()
        {
            // Full attention: `q_proj` already stores per-head interleaved
            // [q|gate]; the indexer stores one fused qk projection.
            let (s, d) = tensor(fx, &format!("{p}.self_attn.q_proj.weight"));
            put(format!("{g}.attn_q.weight"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.k_proj.weight"));
            put(format!("{g}.attn_k.weight"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.v_proj.weight"));
            put(format!("{g}.attn_v.weight"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.o_proj.weight"));
            put(format!("{g}.attn_output.weight"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.q_norm.weight"));
            put(format!("{g}.attn_q_norm.weight"), plus1((s, d)));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.k_norm.weight"));
            put(format!("{g}.attn_k_norm.weight"), plus1((s, d)));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.indexer.index_qk_proj.weight"));
            let q_rows = cfg["indexer_n_heads"].as_u64().unwrap() as usize
                * cfg["indexer_head_dim"].as_u64().unwrap() as usize;
            put(
                format!("{g}.indexer.q_proj.weight"),
                (vec![q_rows, s[1]], d[..q_rows * s[1]].to_vec()),
            );
            put(
                format!("{g}.indexer.k_proj.weight"),
                (
                    vec![s[0] - q_rows, s[1]],
                    d[q_rows * s[1]..].to_vec(),
                ),
            );
            let (s, d) = tensor(fx, &format!("{p}.self_attn.indexer.q_layernorm.weight"));
            put(format!("{g}.indexer.q_norm.weight"), plus1((s, d)));
            let (s, d) = tensor(fx, &format!("{p}.self_attn.indexer.k_layernorm.weight"));
            put(format!("{g}.indexer.k_norm.weight"), plus1((s, d)));
        } else {
            // GDN: fused [qkv | z] and [b | a]; A_log is stored as -exp(.) .
            let qkv = tensor(fx, &format!("{p}.linear_attn.in_proj_qkv.weight"));
            let z = tensor(fx, &format!("{p}.linear_attn.in_proj_z.weight"));
            put(format!("{g}.attn_qkv_gate.weight"), cat_rows(&[qkv, z]));
            let b = tensor(fx, &format!("{p}.linear_attn.in_proj_b.weight"));
            let a = tensor(fx, &format!("{p}.linear_attn.in_proj_a.weight"));
            put(format!("{g}.ssm_beta_alpha.weight"), cat_rows(&[b, a]));
            let (s, d) = tensor(fx, &format!("{p}.linear_attn.conv1d.weight"));
            put(
                format!("{g}.ssm_conv1d.weight"),
                (vec![s[0], s[2]], d),
            );
            let (s, d) = tensor(fx, &format!("{p}.linear_attn.dt_bias"));
            put(format!("{g}.ssm_dt.bias"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.linear_attn.A_log"));
            put(
                format!("{g}.ssm_a"),
                (s, d.into_iter().map(|v| -v.exp()).collect()),
            );
            let (s, d) = tensor(fx, &format!("{p}.linear_attn.norm.weight"));
            put(format!("{g}.ssm_norm.weight"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.linear_attn.out_proj.weight"));
            put(format!("{g}.ssm_out.weight"), (s, d));
        }

        if Some(l) == ple_layer {
            let (s, d) = tensor(
                fx,
                &format!("{p}.ple.ple_embedding.ngram_embedding.weight"),
            );
            put("per_layer_token_embd.weight".into(), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.ple.key_proj.weight"));
            put(format!("{g}.ple_key.weight"), (s, d));
            let (s, d) = tensor(fx, &format!("{p}.ple.value_proj.weight"));
            put(format!("{g}.ple_value.weight"), (s, d));
            for n in ["key", "query", "conv"] {
                let (s, d) = tensor(fx, &format!("{p}.ple.norm_{n}.weight"));
                put(format!("{g}.ple_norm_{n}.weight"), plus1((s, d)));
            }
            let (s, d) = tensor(fx, &format!("{p}.ple.conv1d.weight"));
            put(format!("{g}.ple_conv1d.weight"), (vec![s[0], s[2]], d));
        }
    }
    w
}

fn tiny_config(fx: &serde_json::Value) -> Qwen38FlashNextConfig {
    let c = &fx["config"];
    let g = |k: &str| c[k].as_u64().unwrap() as usize;
    let head_dim = g("head_dim");
    let rope_dim = ((head_dim as f32) * c["partial_rotary_factor"].as_f64().unwrap() as f32)
        .round() as usize;
    let mut layer_types = Vec::new();
    for i in 0..g("num_hidden_layers") {
        layer_types.push(
            if fx["tensors"][format!("model.layers.{i}.linear_attn.in_proj_qkv.weight")].is_null() {
                "full_attention".to_string()
            } else {
                "linear_attention".to_string()
            },
        );
    }
    let mrope = c["mrope_section"].as_array().unwrap();
    let qsa_enabled = c["qsa_enabled"].as_bool().unwrap_or(false);
    let compress_ratio = c["indexer_compress_ratio"].as_u64().unwrap() as usize;
    let compress_ratios: Vec<usize> = layer_types
        .iter()
        .map(|t| {
            if qsa_enabled && t == "full_attention" {
                compress_ratio
            } else {
                0
            }
        })
        .collect();
    let ple_ids: Vec<usize> = c["ple_layer_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize - 1)
        .collect();
    let (ngram_vocab, ngram_dim) = match ple_ids.first() {
        Some(l) => {
            let (table_shape, _) =
                tensor(fx, &format!("model.layers.{l}.ple.ple_embedding.ngram_embedding.weight"));
            (Some(table_shape[0]), Some(table_shape[1]))
        }
        None => (None, None),
    };
    Qwen38FlashNextConfig {
        vocab_size: g("vocab_size"),
        hidden_size: g("hidden_size"),
        num_heads: g("num_attention_heads"),
        num_kv_heads: g("num_key_value_heads"),
        head_dim,
        num_layers: g("num_hidden_layers"),
        nextn_layers: 0,
        intermediate_size: g("moe_intermediate_size"),
        num_experts: g("num_experts"),
        num_experts_per_tok: g("num_experts_per_tok"),
        shared_expert_intermediate_size: Some(g("shared_expert_intermediate_size")),
        routed_scaling_factor: 1.0,
        output_gate_type: c["output_gate_type"].as_str().unwrap_or("sigmoid").to_string(),
        norm_topk_prob: c["norm_topk_prob"].as_bool().unwrap_or(true),
        layer_types,
        linear_key_head_dim: g("linear_key_head_dim"),
        linear_num_key_heads: g("linear_num_key_heads"),
        linear_value_head_dim: g("linear_value_head_dim"),
        linear_num_value_heads: g("linear_num_value_heads"),
        linear_conv_kernel_dim: g("linear_conv_kernel_dim"),
        hc_count: g("hc_count"),
        hc_lowrank: g("hc_lowrank"),
        ngram_vocab_size: ngram_vocab,
        ngram_dim,
        ngram_size: g("ngram_size"),
        split_ngram_parts: 2,
        ple_layer_ids: ple_ids,
        ple_conv_kernel_size: g("ple_conv_kernel_size"),
        ple_layer_multipliers: u64_array(fx, "ple", "layer_multipliers"),
        ple_head_offsets: u64_array(fx, "ple", "head_offsets"),
        ple_head_vocab_sizes: u64_array(fx, "ple", "head_vocab_sizes"),
        ple_heads_per_ngram: g("heads_per_ngram"),
        ple_eos_token_id: g("eos_token_id") as u32,
        ple_image_token_id: None,
        mrope_section: [
            mrope[0].as_u64().unwrap() as usize,
            mrope[1].as_u64().unwrap() as usize,
            mrope[2].as_u64().unwrap() as usize,
            0,
        ],
        partial_rotary_factor: rope_dim as f32 / head_dim as f32,
        rms_norm_eps: c["rms_norm_eps"].as_f64().unwrap() as f32,
        rope_theta: c["rope_theta"].as_f64().unwrap() as f32,
        max_seq_len: 64,
        full_yarn: None,
        indexer_top_k: g("indexer_budget"),
        ssm_dt_rank: g("linear_num_value_heads"),
        ssm_n_group: g("linear_num_key_heads"),
        ssm_d_state: g("linear_key_head_dim"),
        ssm_d_inner: g("linear_value_head_dim") * g("linear_num_value_heads"),
        value_head_dim: head_dim,
        indexer_n_heads: g("indexer_n_heads"),
        indexer_key_length: g("indexer_head_dim"),
        // With `qsa_enabled` the fixture's budget is small enough that the
        // indexer really restricts the selection; otherwise a zero ratio
        // matches HF's effectively-dense mask at this length.
        attention_compress_ratios: compress_ratios,
    }
}

struct FixtureProvider {
    tensors: HashMap<String, T2>,
}

impl TensorProvider for FixtureProvider {
    fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
        let (shape, data) = self.tensors.get(name).ok_or_else(|| {
            grim_tensor::error::Error::Backend(format!("fixture has no tensor {name}"))
        })?;
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(RawTensor {
            bytes,
            shape: shape.clone(),
            dtype: DType::F32,
            provenance: QuantProvenance::GrimNative,
        })
    }

    fn meta(&self, name: &str) -> grim_tensor::error::Result<TensorMeta> {
        let t = self.get(name)?;
        Ok(TensorMeta {
            dtype: t.dtype,
            provenance: t.provenance,
            shape: t.shape,
            fusion_mask: 0,
        })
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

/// Full-attention-only tiny model: must match the HF reference exactly.
#[test]
fn tiny_hf_oracle_full_attention_is_exact() {
    run_oracle("qwen4_tiny_oracle_full_attn.json", 1e-5, 1e-5);
}

/// GDN-only tiny model (one linear-attention layer with PLE).
///
/// The recurrence accumulates float error, so this is a drift bound: it must
/// stay far below structural-bug magnitude while the recurrence remains f32.
#[test]
fn tiny_hf_oracle_gdn_only_matches_within_recurrence_tolerance() {
    run_oracle("qwen4_tiny_oracle_gdn.json", 2e-3, 5e-3);
}

/// Full-attention tiny model with the QSA indexer actually selecting a
/// subset: exercises indexer RoPE and the per-query mask.
///
/// Regenerate with `LAYERS=full QSA=1 SEQ_LEN=10 python3
/// scripts/qwen4_tiny_oracle.py` (the reference runs its deterministic
/// top-k path, so ties resolve reproducibly).
#[test]
fn tiny_hf_oracle_with_qsa_selection_matches() {
    run_oracle("qwen4_tiny_oracle_qsa.json", 1e-5, 1e-5);
}

/// Non-default GDN gate (`silu`) and MoE routing (`norm_topk_prob=false`):
/// regenerated with `GATE_SILU=1 NO_TOPK_RENORM=1 python3
/// scripts/qwen4_tiny_oracle.py`. A mis-plumbed knob is off by far more
/// than this tolerance.
#[test]
fn tiny_hf_oracle_honours_gate_and_renorm_config() {
    run_oracle("qwen4_tiny_oracle_gate_variant.json", 1e-4, 1e-4);
}

/// The 3-layer model (GDN + PLE + full attention).
///
/// Tolerances are calibrated, not aspirational: the full-attention-only
/// variant matches to float rounding, the GDN-only variant accumulates error
/// across the recurrence, and this model compounds both. The residual is the
/// GDN recurrence's float accumulation order, tracked as an open item - a
/// structural bug lands orders of magnitude above these bounds. The measured
/// per-variant numbers are printed by each run (`[hf-oracle]` lines).
#[test]
fn tiny_hf_oracle_with_gdn_matches_within_recurrence_tolerance() {
    run_oracle("qwen4_tiny_oracle.json", 2e-3, 5e-3);
}

fn run_oracle(name: &str, wide_tol: f32, logit_tol: f32) {
    let fx = fixture(name);
    let cfg = tiny_config(&fx);

    let provider = FixtureProvider {
        tensors: gguf_weights(&fx),
    };
    let ws = WeightSource::root(&provider, Device::Cpu);
    let model =
        Qwen38FlashNext::load(Device::Cpu, &ws, cfg.clone()).expect("tiny model must load");

    let ids: Vec<u32> = fx["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ids_t = grim_backend_cpu::cpu_tensor(
        ids.iter().map(|x| *x as f32).collect(),
        Shape::new(vec![ids.len()]),
    );
    let pos_t = grim_backend_cpu::cpu_tensor(
        (0..ids.len()).map(|i| i as f32).collect(),
        Shape::new(vec![ids.len()]),
    );
    let mut session = model.new_session();
    let logits = model
        .forward(session.as_mut(), &ids_t, &pos_t, &[])
        .expect("forward");
    let got = logits.to_vec_f32().expect("logits");

    // Intermediate checkpoint: the wide residual stream before the final mixer.
    if let Some(wide) = session.get_last_wide_hidden_state() {
        let wide_got = wide.to_vec_f32().expect("wide hidden");
        let wide_want: Vec<f32> = fx["wide_hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let wide_diff = wide_got
            .iter()
            .zip(wide_want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[hf-oracle] max |wide hidden diff| = {wide_diff}");
        // Tolerance is calibrated, not aspirational: the full-attention-only
        // variant matches exactly (wide 0.0, logits 7e-9), the GDN-only variant
        // accumulates 5.7e-4 across the recurrence, and the 3-layer model lands
        // at 1.17e-3. The residual is the GDN recurrence's float accumulation
        // order, tracked as an open item - a structural bug lands orders of
        // magnitude above this.
        assert!(
            wide_diff < wide_tol,
            "grim vs HF wide residual: max diff = {wide_diff}"
        );
    }

    let want: Vec<f32> = fx["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(got.len(), want.len(), "logit count");
    let max_diff = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[hf-oracle] max |logit diff| = {max_diff}");
    assert!(
        max_diff < logit_tol,
        "grim vs HF reference: max |logit diff| = {max_diff}"
    );
}

