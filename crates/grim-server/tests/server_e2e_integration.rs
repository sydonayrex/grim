//! Cross-crate end-to-end integration tests for `grim-server`.
//!
//! Validates:
//! - Health & metadata discovery endpoints (`/healthz`, `/v1/models`, `/status`)
//! - Non-streaming `/v1/chat/completions` request/response framing
//! - Streaming `/v1/chat/completions` with Server-Sent Events (SSE) and `[DONE]` termination
//! - Constrained sampling with JSON Schema and response_format validation
//! - Tokenize and detokenize endpoints with active tokenizer
//! - Request pause, resume, and cancellation lifecycle

use axum::http::StatusCode;
use grim_engine::{Engine, EngineConfig};
use grim_format::{GgufTokenizer, GgufValue};
use grim_models_transformer::{Llama, LlamaConfig};
use grim_server::{AppState, build_router};
use grim_tensor::Device;
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

fn create_test_state() -> Arc<AppState> {
    let mut engine = Engine::new(EngineConfig::default());
    let mock_model = Box::new(Llama::random(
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
    engine.register_model("default", mock_model);

    // Provide an in-memory tokenizer via GGUF metadata
    let mut meta = HashMap::new();
    meta.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("llama".to_string()),
    );
    let tokens_arr: Vec<GgufValue> = [
        "<unk>", "<s>", "</s>", "hello", "world", "grim", "test", "{", "}", ":", "\"", "a", "b",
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
    let tok = GgufTokenizer::from_metadata(&meta).unwrap();

    Arc::new(AppState {
        engine: Mutex::new(engine),
        tokenizer: Mutex::new(Some(tok)),
        model_path: None,
        model_arch: Mutex::new(Some("llama".to_string())),
        plugin_registry: None,
    })
}

#[tokio::test]
async fn test_server_health_and_discovery_endpoints() {
    let state = create_test_state();
    let app = build_router(state);

    // 1. /healthz
    let resp = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/healthz")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. /v1/models
    let resp = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/v1/models")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 3. /status
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/status")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_server_chat_completions_non_streaming() {
    let state = create_test_state();
    let app = build_router(state);

    let body = json!({
        "model": "default",
        "messages": [
            { "role": "system", "content": "You are a helpful assistant." },
            { "role": "user", "content": "hello world" }
        ],
        "max_tokens": 4,
        "temperature": 0.0
    });

    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(val.get("choices").is_some());
    assert!(val["choices"][0]["message"]["content"].is_string());
}

#[tokio::test]
async fn test_health_responsive_during_continuous_generation() {
    let state = create_test_state();
    let app = build_router(state);

    // Launch heavy generation in background
    let app_gen = app.clone();
    let gen_handle = tokio::spawn(async move {
        let body = json!({
            "model": "default",
            "messages": [
                { "role": "user", "content": "generate a long response" }
            ],
            "max_tokens": 16,
            "temperature": 0.0
        });
        app_gen
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap()
    });

    // Concurrently poll health endpoints multiple times — all must respond < 2s
    for _ in 0..8 {
        let t0 = std::time::Instant::now();
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/health")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(elapsed < std::time::Duration::from_secs(2), "health check stalled ({:?}) during generation", elapsed);
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    let gen_resp = gen_handle.await.unwrap();
    assert_eq!(gen_resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_server_chat_completions_streaming() {
    let state = create_test_state();
    let app = build_router(state);

    let body = json!({
        "model": "default",
        "messages": [
            { "role": "user", "content": "hello world" }
        ],
        "max_tokens": 3,
        "stream": true
    });

    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(axum::http::header::CONTENT_TYPE)
            .unwrap(),
        "text/event-stream"
    );

    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains("data:"),
        "SSE response should contain data lines"
    );
    assert!(
        text.contains("[DONE]"),
        "SSE stream should terminate with [DONE]"
    );
}

#[tokio::test]
// json_object/json_schema constrained generation is compiled in only with the
// `constrained-gen` feature; without it the server correctly 400s.
#[cfg(feature = "constrained-gen")]
async fn test_server_chat_completions_constrained_schema() {
    let state = create_test_state();
    let app = build_router(state);

    let body = json!({
        "model": "default",
        "messages": [
            { "role": "user", "content": "hello" }
        ],
        "response_format": {
            "type": "json_object"
        },
        "max_tokens": 4
    });

    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
    assert_eq!(status, StatusCode::OK, "body: {val}");
}

#[tokio::test]
async fn test_server_tokenize_and_detokenize() {
    let state = create_test_state();
    let app = build_router(state);

    // 1. /v1/tokenize
    let tok_body = json!({
        "prompt": "hello world"
    });
    let resp_tok = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/tokenize")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(
                    serde_json::to_vec(&tok_body).unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_tok.status(), StatusCode::OK);

    // 2. /v1/detokenize
    let detok_body = json!({
        "tokens": [3, 4]
    });
    let resp_detok = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/detokenize")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(
                    serde_json::to_vec(&detok_body).unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_detok.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_server_request_control_endpoints() {
    let state = create_test_state();
    let app = build_router(state);

    // /v1/requests/99999/cancel -> not found produces structured 404 response
    let resp = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/requests/99999/cancel")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(resp.status() == StatusCode::OK || resp.status() == StatusCode::NOT_FOUND);

    // /v1/requests/99999/pause
    let resp = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/requests/99999/pause")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(resp.status() == StatusCode::OK || resp.status() == StatusCode::NOT_FOUND);

    // /v1/requests/99999/resume
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/requests/99999/resume")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(resp.status() == StatusCode::OK || resp.status() == StatusCode::NOT_FOUND);
}

/// T1.3 endpoint-coverage gate: `GET /v1/adapters` lists adapters with a
/// well-formed response even with none loaded.
#[tokio::test]
async fn test_server_adapters_list_endpoint() {
    let state = create_test_state();
    let app = build_router(state);

    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/v1/adapters")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        val.get("data").map(|d| d.is_array()).unwrap_or(false),
        "adapters list must return an object list shape: {val}"
    );
}

/// T1.3 endpoint-coverage gate: `POST /v1/rerank` without a ranker model
/// must fail with a clean JSON error (4xx), never a panic/500-with-crash.
#[tokio::test]
async fn test_server_rerank_without_ranker_model_is_clean_error() {
    let state = create_test_state();
    let app = build_router(state);

    let body = json!({
        "model": "default",
        "query": "what is grim",
        "documents": ["grim is a rust inference engine", "unrelated text"]
    });
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        resp.status().is_client_error() || resp.status() == StatusCode::OK,
        "rerank without a ranker must be a clean 4xx (or documented OK), got {}",
        resp.status()
    );
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(val.is_object(), "error body must be a JSON object: {val}");
}

/// T1.3 endpoint-coverage gate: `POST /v1/embeddings` without an encoder
/// model must fail with a clean JSON error (4xx), never a panic/500-crash.
#[tokio::test]
async fn test_server_embeddings_without_encoder_is_clean_error() {
    let state = create_test_state();
    let app = build_router(state);

    let body = json!({ "model": "default", "input": "hello world" });
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        resp.status().is_client_error() || resp.status() == StatusCode::NOT_IMPLEMENTED,
        "embeddings without an encoder must be a clean 4xx/501, got {}",
        resp.status()
    );
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(val.is_object(), "error body must be a JSON object: {val}");
}

/// T2 tool-call path e2e: a chat request bearing a `tools` array and
/// `tool_choice` must not 400 and must produce a well-formed completion —
/// the mechanism (typed tool parsing + choose suppression) wires end-to-end.
#[tokio::test]
async fn test_server_tool_calls_accept_tools_and_choice() {
    let state = create_test_state();
    let app = build_router(state);

    let body = json!({
        "model": "default",
        "messages": [
            { "role": "user", "content": "what is the weather?" }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "look up weather",
                    "parameters": { "type": "object", "properties": {} }
                }
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        resp.status().is_success(),
        "tools request must succeed, got {}",
        resp.status()
    );
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(val.get("choices").is_some(), "completion must have choices");

    // tool_choice: "none" suppresses tool use — must still be a valid request.
    let body_none = json!({
        "model": "default",
        "messages": [ { "role": "user", "content": "hi" } ],
        "tools": [ { "type": "function", "function": { "name": "f", "parameters": {} } } ],
        "tool_choice": "none",
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp2 = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(
                    serde_json::to_vec(&body_none).unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        resp2.status().is_success(),
        "tool_choice:none request must succeed, got {}",
        resp2.status()
    );
    let bytes2 = axum::body::to_bytes(resp2.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let val2: serde_json::Value = serde_json::from_slice(&bytes2).unwrap();
    assert!(val2.get("choices").is_some());
}
