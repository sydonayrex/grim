//! Qwen4-35B-A3B loads from its real split GGUF.
//!
//! The checkpoint uses the fused tensor names (`attn_qkv_gate`,
//! `ssm_beta_alpha`, `hc_*_down_inject`, a per-head interleaved `[q|gate]`
//! `attn_q`) and stores the n-gram/PLE table in the second split shard. This
//! loads a few real layers - layer 3 is a full-attention layer, layer 0 a GDN
//! one - so both mixer shapes are exercised against real weights.

use std::path::Path;

use grim_core::hyperparams::MetadataLookup;
use grim_format::tprov::SplitGgufProvider;
use grim_models_transformer::qwen4exp_flash_next::{Qwen38FlashNext, Qwen38FlashNextConfig};
use grim_nn::WeightSource;
use grim_tensor::provider::TensorProvider;
use grim_tensor::Device;

const MAIN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
);

struct ProviderLookup<'a>(&'a SplitGgufProvider);

impl MetadataLookup for ProviderLookup<'_> {
    fn get_str(&self, key: &str) -> Option<String> {
        self.0.metadata(key)?.as_str().map(|s| s.to_string())
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        self.0.metadata(key)?.as_u32()
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        self.0.metadata(key)?.as_f32()
    }
    fn get_array_len(&self, key: &str) -> Option<usize> {
        self.0.metadata(key)?.as_array().map(|a| a.len())
    }
    fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        self.0.metadata(key)?.as_u32_array()
    }
    fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        self.0.metadata(key)?.as_i32_array()
    }
    fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        // PLE hash multipliers are ~2e13, past u32: read the raw GGUF values.
        let arr = self.0.metadata(key)?.as_array()?;
        arr.iter()
            .map(|v| match v {
                grim_format::gguf::GgufValue::Uint64(x) => Some(*x),
                grim_format::gguf::GgufValue::Uint32(x) => Some(*x as u64),
                _ => None,
            })
            .collect()
    }
    fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let arr = self.0.metadata(key)?.as_array()?;
        arr.iter().map(|v| v.as_bool()).collect()
    }
}

fn real_config() -> Option<Qwen38FlashNextConfig> {
    if !Path::new(MAIN).exists() {
        return None;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    Some(Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup))
}

#[test]
fn qwen4moe_loads_real_layers_with_fused_tensor_names() {
    let Some(mut cfg) = real_config() else {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    };
    // Layers 0..4 include the GDN layer 0 and the full-attention layer 3.
    cfg.num_layers = 4;
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let ws = WeightSource::root(&provider, Device::Cpu);
    let model = Qwen38FlashNext::load(Device::Cpu, &ws, cfg);
    if let Err(e) = &model {
        eprintln!("load error: {e}");
    }
    assert!(
        model.is_ok(),
        "Model must load without missing tensor errors: {:?}",
        model.err()
    );
}

#[test]
fn offloaded_ple_table_reads_rows_from_the_second_split_shard() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    // The table is the only tensor in shard 2. Opening from shard 1's path must
    // still resolve it (OffloadedPleTable builds its own SplitGgufProvider).
    let table = grim_nn::OffloadedPleTable::open(MAIN, "per_layer_token_embd.weight", 128)
        .expect("offloaded table must open across the split");
    assert_eq!(table.num_rows(), 160_003_584);
    assert_eq!(table.ngram_dim(), 128);
    let row = table.get_row_f32(12_345).expect("row read must hit shard 2");
    assert_eq!(row.len(), 128);
    assert!(
        row.iter().any(|v| *v != 0.0),
        "a real n-gram row must not be all zeros"
    );
    assert!(row.iter().all(|v| v.is_finite()));
    // A second read is served from the row cache and must be identical.
    let again = table.get_row_f32(12_345).expect("cached row");
    assert_eq!(row, again);
}

#[test]
fn ple_table_resolves_from_the_second_split_shard() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    // The table is the only tensor of shard 2; the split provider must see it.
    let meta = provider
        .meta("per_layer_token_embd.weight")
        .expect("PLE table must resolve across splits");
    assert_eq!(
        meta.shape,
        vec![160_003_584, 128],
        "table is [rows, head width]"
    );
}

#[test]
fn qwen4_tokenizer_matches_hf_on_a_corpus() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    // Expected ids from the HF `tokenizers` graph in
    // models/Qwen4MoE/tokenizer-compat/tokenizer.json (add_special_tokens=False).
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let tok = provider.tokenizer().expect("tokenizer from GGUF");
    let cases: &[(&str, &[u32])] = &[
        ("Hello", &[9419]),
        ("The capital of France is", &[760, 6511, 314, 9338, 369]),
        (
            "def main():\n    return 1\n",
            &[727, 1822, 4406, 198, 262, 460, 220, 16, 198],
        ),
        ("naïve café", &[3267, 36328, 571, 50203]),
        ("日本語のテキスト", &[247359, 15303, 210342]),
        ("  spaced   words ", &[220, 61674, 256, 4105, 220]),
        ("don't stop", &[14572, 914, 2842]),
    ];
    for (text, want) in cases {
        assert_eq!(&tok.encode(text)[..], *want, "tokenization of {text:?}");
    }
}

#[test]
#[ignore = "GPU parity diagnostic: run with GRIM_GPU_TEST=1"]
fn qwen4moe_4layer_cpu_vs_gpu_parity() {
    let path = "/home/nelson/.grim/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    if !Path::new(path).exists() {
        eprintln!("skipping: {path} not present");
        return;
    }
    let provider = SplitGgufProvider::open(path).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let mut cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    cfg.num_layers = 4;

    use grim_core::CausalLm;
    let ids: Vec<u32> = vec![248045, 8678, 198, 24342];
    let ids_t = grim_backend_cpu::cpu_tensor(
        ids.iter().map(|&x| x as f32).collect(),
        grim_tensor::Shape::new(vec![ids.len()]),
    );
    let pos_t = grim_backend_cpu::cpu_tensor(
        (0..ids.len()).map(|i| i as f32).collect(),
        grim_tensor::Shape::new(vec![ids.len()]),
    );

    // GPU forward (4 layers on rocm:0)
    let ws_gpu = WeightSource::root(&provider, Device::Rocm(0));
    let gpu_model = Qwen38FlashNext::load(Device::Rocm(0), &ws_gpu, cfg.clone()).expect("gpu load");
    let mut gpu_sess = gpu_model.new_session();
    let gpu_logits = gpu_model
        .forward(gpu_sess.as_mut(), &ids_t, &pos_t, &[])
        .expect("gpu forward")
        .to_vec_f32()
        .expect("gpu logits");
    let gpu_wide = gpu_sess
        .get_last_wide_hidden_state()
        .expect("gpu wide")
        .to_vec_f32()
        .expect("gpu wide f32");
    drop(gpu_model);

    // CPU forward (4 layers on Cpu)
    let ws_cpu = WeightSource::root(&provider, Device::Cpu);
    let cpu_model = Qwen38FlashNext::load(Device::Cpu, &ws_cpu, cfg).expect("cpu load");
    let mut cpu_sess = cpu_model.new_session();
    let cpu_logits = cpu_model
        .forward(cpu_sess.as_mut(), &ids_t, &pos_t, &[])
        .expect("cpu forward")
        .to_vec_f32()
        .expect("cpu logits");
    let cpu_wide = cpu_sess
        .get_last_wide_hidden_state()
        .expect("cpu wide")
        .to_vec_f32()
        .expect("cpu wide f32");

    let diff_stats = |name: &str, a: &[f32], b: &[f32]| {
        let mut max_abs = 0.0f32;
        let mut sum_sq_diff = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_sq_diff += (d as f64) * (d as f64);
            sum_sq_ref += (y as f64) * (y as f64);
        }
        let rel_l2 = (sum_sq_diff / sum_sq_ref.max(1e-30)).sqrt();
        eprintln!("[4layer-parity] {name}: len={} max_abs={max_abs:.6} rel_l2={rel_l2:.6}", a.len());
        assert!(rel_l2 < 0.05, "{name} GPU vs CPU rel_l2={rel_l2:.6} exceeds 0.05");
    };
    diff_stats("wide_hidden", &gpu_wide, &cpu_wide);
    diff_stats("logits", &gpu_logits, &cpu_logits);
}
