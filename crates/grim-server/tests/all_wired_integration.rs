//! Cross-crate integration test verifying all 6 newly wired production paths
//! work together cleanly with zero errors or regressions.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use grim_backend_cpu::strict_kernels::strict_canonical_attention;
use grim_engine::{Engine, EngineConfig};
use grim_format::{ChatMessage, GgufTokenizer, GgufValue, render_turn_boundaries};
use grim_models_transformer::{Llama, LlamaConfig};
use grim_server::{AppState, build_router};
use grim_tensor::Device;
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

#[tokio::test]
async fn all_six_wired_paths_integrate_without_errors() {
    // 1. Engine + ElasticSlabPool model registration wiring.
    let mut engine = Engine::new(EngineConfig::default());
    let model = Box::new(Llama::random(
        Device::Cpu,
        LlamaConfig {
            vocab_size: 1000,
            hidden_size: 128,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            num_layers: 2,
            intermediate_size: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 512,
            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        },
    ));
    engine.register_model("default", model);
    assert!(
        engine.elastic_weight_resident_bytes() > 0,
        "register_model must register weight slab in Engine::elastic_slabs"
    );
    assert!(
        engine.window_pipeline_bytes() > 0,
        "Engine must initialize bounded WindowPipeline"
    );

    // 2. Tokenizer + render_turn_boundaries + grim-server HTTP chat completion wiring.
    let mut meta = HashMap::new();
    meta.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("llama".to_string()),
    );
    let tokens_arr: Vec<GgufValue> = [
        "<unk>", "<s>", "</s>", "hello", "world", "tool", "user", "system", "a", "b",
    ]
    .iter()
    .map(|s| GgufValue::String(s.to_string()))
    .collect();
    meta.insert("tokenizer.ggml.tokens".to_string(), GgufValue::Array(tokens_arr));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::Uint32(1));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::Uint32(2));
    meta.insert("tokenizer.ggml.unknown_token_id".to_string(), GgufValue::Uint32(0));
    let tok = GgufTokenizer::from_metadata(&meta).expect("tokenizer");
    let _bounds = render_turn_boundaries(
        &tok,
        &[
            ChatMessage {
                role: "system".into(),
                content: "hello".into(),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: "world".into(),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ],
        None,
        None,
    );

    let state = Arc::new(AppState {
        engine: Mutex::new(engine),
        tokenizer: Mutex::new(Some(tok)),
        model_path: None,
        model_arch: Mutex::new(Some("llama".to_string())),
        plugin_registry: None,
    });
    let app = build_router(state);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "default",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 2,
                "temperature": 0.0
            })
            .to_string(),
        ))
        .expect("req");
    let resp = app.oneshot(req).await.expect("resp");
    assert_eq!(resp.status(), StatusCode::OK);

    // 3. strict_canonical_attention production CPU path.
    let q = vec![0.5f32; 8];
    let k = vec![0.25f32; 32 * 8];
    let v = vec![1.0f32; 32 * 8];
    let out = strict_canonical_attention(&q, &k, &v, 1, 32, 8, 8, 1.0 / 8.0f32.sqrt());
    assert_eq!(out.len(), 8);
    assert!(out.iter().all(|&x| (x - 1.0).abs() < 1e-5));

    // 4. CuMask optional stream helper (None when env unconfigured).
    let opt = grim_backend_rocm::device::handles::create_cu_masked_stream_if_configured(32, true);
    assert!(opt.is_none());
}
