//! WS-1 Server E2E reachability test: drives `/v1/chat/completions` through
//! `grim_server::build_router` -> `Engine` -> `SpeculativeCausalLm` (`AdaptiveDepthBandit`).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use grim_engine::{Engine, EngineConfig};
use grim_format::{GgufTokenizer, GgufValue};
use grim_models_transformer::{Llama, LlamaConfig};
use grim_server::{AppState, build_router};
use grim_tensor::Device;
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

fn build_e2e_state() -> Arc<AppState> {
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

    let mut meta = HashMap::new();
    meta.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("llama".to_string()),
    );
    let tokens_arr: Vec<GgufValue> = [
        "<unk>", "<s>", "</s>", "hello", "world", "grim", "test", "code", "json", "a", "b", "c",
    ]
    .iter()
    .map(|s| GgufValue::String(s.to_string()))
    .collect();
    meta.insert("tokenizer.ggml.tokens".to_string(), GgufValue::Array(tokens_arr));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::Uint32(1));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::Uint32(2));
    meta.insert(
        "tokenizer.ggml.unknown_token_id".to_string(),
        GgufValue::Uint32(0),
    );
    let tok = GgufTokenizer::from_metadata(&meta).expect("build test tokenizer");

    Arc::new(AppState {
        engine: Mutex::new(engine),
        tokenizer: Mutex::new(Some(tok)),
        model_path: None,
        model_arch: Mutex::new(Some("llama".to_string())),
        plugin_registry: None,
    })
}

#[tokio::test]
async fn ws1_server_e2e_reaches_speculative_telemetry() {
    let state = build_e2e_state();
    let app = build_router(state.clone());

    let body = json!({
        "model": "default",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("build request");

    let resp = app.oneshot(req).await.expect("router response");
    assert_eq!(resp.status(), StatusCode::OK);

    let telemetry = state
        .engine
        .lock()
        .expect("engine lock")
        .speculative_telemetry(Some("default"));
    assert!(
        telemetry.is_some(),
        "registered model must expose SpeculativeTelemetry through Engine"
    );
}
