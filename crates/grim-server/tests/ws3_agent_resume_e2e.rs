//! WS-3b + WS-2 Production E2E reachability test:
//! 1. Verifies `Engine::new` initializes `grim_backend_rocm::wait_mode::global_wait_mode()`.
//! 2. Verifies HTTP `/v1/chat/completions` reaches `Engine` resume telemetry + `DiskPrefixStore`.
//! 3. Verifies read-only `GRIM_PREFIX_DIR` fails closed without crashing.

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
        "<unk>", "<s>", "</s>", "hello", "world", "grim", "tool", "system", "reminder", "a", "b",
        "c",
    ]
    .iter()
    .map(|s| GgufValue::String(s.to_string()))
    .collect();
    meta.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens_arr),
    );
    meta.insert(
        "tokenizer.ggml.bos_token_id".to_string(),
        GgufValue::Uint32(1),
    );
    meta.insert(
        "tokenizer.ggml.eos_token_id".to_string(),
        GgufValue::Uint32(2),
    );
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
async fn ws3b_server_e2e_initializes_wait_mode_and_serves_agent_turns() {
    let state = build_e2e_state();
    // WS-2 production-complete gate: Engine::new must have initialized WaitMode
    // (no longer Legacy unless explicitly overridden via GRIM_WAIT_MODE=legacy).
    let mode = grim_backend_rocm::wait_mode::global_wait_mode();
    assert_ne!(
        mode,
        grim_backend_rocm::wait_mode::WaitMode::Legacy,
        "Engine::new must initialize WaitMode automatically"
    );

    let app = build_router(state.clone());
    for turn in 0..2 {
        let resp = app
            .clone()
            .oneshot(chat_turn_request(turn))
            .await
            .expect("router response");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    let (_conv_hits, _disk_hits, lora_bypasses, _sig_splits) = state
        .engine
        .lock()
        .expect("engine lock")
        .resume_telemetry();
    assert_eq!(lora_bypasses, 0, "base requests must not trip LoRA bypass");

    // Read-only `GRIM_PREFIX_DIR` (WS-3a Conflict #4): the server's construction
    // path must auto-disable the disk prefix store and keep serving instead of
    // panicking. The store-level `open_or_disable` behaviour is covered once by
    // grim-memory/tests/prefix_store_env_and_sandbox.rs; this asserts the
    // engine path the server actually builds.
    unsafe { std::env::set_var("GRIM_PREFIX_DIR", "/proc/grim_ro_sandbox_probe_dir") };
    let ro_state = build_e2e_state();
    unsafe { std::env::remove_var("GRIM_PREFIX_DIR") };
    assert!(
        ro_state
            .engine
            .lock()
            .expect("engine lock")
            .disk_prefix_store
            .is_none(),
        "read-only GRIM_PREFIX_DIR must auto-disable the disk prefix store"
    );
    let resp = build_router(ro_state)
        .oneshot(chat_turn_request(0))
        .await
        .expect("router response with read-only prefix dir");
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "server must keep serving with a read-only GRIM_PREFIX_DIR"
    );
}

fn chat_turn_request(turn: usize) -> Request<Body> {
    let body = json!({
        "model": "default",
        "messages": [
            {"role": "system", "content": "hello grim"},
            {"role": "user", "content": "world"},
            {"role": "tool", "content": format!("tool {turn}")}
        ],
        "max_tokens": 2,
        "temperature": 0.0
    });
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("build request")
}
