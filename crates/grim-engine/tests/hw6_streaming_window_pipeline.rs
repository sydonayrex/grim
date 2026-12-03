//! HW-6 test: `StreamingBlockForward::with_window_slots` bounds `block_cache` residency
//! via `WindowPipeline` (`acquire_write` / `publish` / `release_read` eviction) while
//! maintaining 0-ULP output parity against unbounded `StreamingBlockForward`.

use grim_backend_cpu::cpu_tensor;
use grim_engine::streaming_forward::StreamingBlockForward;
use grim_models_transformer::LlamaConfig;
use grim_tensor::provider::{RawTensor, TensorMeta, TensorProvider};
use grim_tensor::{DType, Shape};
use std::collections::HashMap;

struct SyntheticProvider {
    tensors: HashMap<String, Vec<u8>>,
    shapes: HashMap<String, Vec<usize>>,
}

impl SyntheticProvider {
    fn new(cfg: &LlamaConfig) -> Self {
        let mut tensors = HashMap::new();
        let mut shapes = HashMap::new();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mut add = |name: String, dims: Vec<usize>, seed: f32| {
            let n: usize = dims.iter().product();
            let mut bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = ((i as f32 * 0.013 + seed).sin()) * 0.05;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            tensors.insert(name.clone(), bytes);
            shapes.insert(name, dims);
        };
        for l in 0..cfg.num_layers {
            let p = format!("layers.{l}");
            add(format!("{p}.attn_norm.weight"), vec![h], 1.0 + l as f32);
            add(format!("{p}.ffn_norm.weight"), vec![h], 2.0 + l as f32);
            add(format!("{p}.attn.wq.weight"), vec![q_dim, h], 3.0 + l as f32);
            add(format!("{p}.attn.wk.weight"), vec![kv_dim, h], 4.0 + l as f32);
            add(format!("{p}.attn.wv.weight"), vec![kv_dim, h], 5.0 + l as f32);
            add(format!("{p}.attn.wo.weight"), vec![h, q_dim], 6.0 + l as f32);
            add(format!("{p}.ffn.w_gate.weight"), vec![inter, h], 7.0 + l as f32);
            add(format!("{p}.ffn.w_down.weight"), vec![h, inter], 8.0 + l as f32);
            add(format!("{p}.ffn.w_up.weight"), vec![inter, h], 9.0 + l as f32);
        }
        Self { tensors, shapes }
    }
}

impl TensorProvider for SyntheticProvider {
    fn get(&self, name: &str) -> grim_tensor::Result<RawTensor> {
        let data = self
            .tensors
            .get(name)
            .ok_or_else(|| grim_tensor::Error::Backend(format!("missing {name}")))?;
        let dims = self.shapes.get(name).unwrap().clone();
        Ok(RawTensor {
            bytes: data.clone(),
            shape: dims,
            dtype: DType::F32,
            provenance: Default::default(),
        })
    }
    fn meta(&self, name: &str) -> grim_tensor::Result<TensorMeta> {
        let dims = self
            .shapes
            .get(name)
            .ok_or_else(|| grim_tensor::Error::Backend(format!("missing {name}")))?
            .clone();
        Ok(TensorMeta {
            shape: dims,
            dtype: DType::F32,
            provenance: Default::default(),
            fusion_mask: 0,
        })
    }
    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

#[test]
fn hw6_streaming_window_pipeline_bounds_cache_with_zero_ulp_parity() {
    let cfg = LlamaConfig {
        vocab_size: 32,
        hidden_size: 16,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        num_layers: 4,
        intermediate_size: 32,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_seq_len: 32,
        partial_rotary_factor: 1.0,
        yarn: None,
        norm_kind: Default::default(),
        has_norm_bias: false,
        has_attn_post_norm: false,
        has_output_bias: false,
        use_parallel_residual: false,
    };
    let prov = SyntheticProvider::new(&cfg);
    let x = cpu_tensor((0..32).map(|i| (i as f32) * 0.05).collect(), Shape::new(vec![1, 2, 16]));

    let mut unbounded = StreamingBlockForward::new(cfg.num_layers, cfg.hidden_size);
    let mut bounded = StreamingBlockForward::new(cfg.num_layers, cfg.hidden_size)
        .with_window_slots(2, 4096);

    let mut h_unb = x.clone();
    let mut h_bnd = x;
    for l in 0..cfg.num_layers {
        h_unb = unbounded
            .forward_block(&prov, &cfg, l, &h_unb, None)
            .expect("unbounded forward");
        h_bnd = bounded
            .forward_block(&prov, &cfg, l, &h_bnd, None)
            .expect("bounded forward");
        assert!(
            bounded.cached_block_count() <= 2,
            "bounded cache exceeded 2 slots: {}",
            bounded.cached_block_count()
        );
    }

    assert_eq!(unbounded.cached_block_count(), 4);
    assert_eq!(bounded.cached_block_count(), 2);

    let u = h_unb.to_vec_f32().unwrap();
    let b = h_bnd.to_vec_f32().unwrap();
    assert_eq!(u.len(), b.len());
    for (i, (&uv, &bv)) in u.iter().zip(b.iter()).enumerate() {
        assert_eq!(uv.to_bits(), bv.to_bits(), "0-ULP mismatch at idx {i}");
    }
}
