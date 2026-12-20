//! L4 API-compat gates (T4.1, T4.2, T4.4, T4.5) exercised end-to-end through
//! `build_router` against an in-memory mock model + tokenizer.
//!
//! These run on CPU; the device-sampler half of T4.2 lives in the GPU matrix
//! (`grim-backend-rocm` `device_sampler_gpu`).

use axum::http::StatusCode;
use grim_engine::{Engine, EngineConfig};
use grim_format::{GgufTokenizer, GgufValue};
use grim_models_transformer::{Llama, LlamaConfig};
use grim_server::{AppState, build_router};
use grim_tensor::Device;
use serde_json::{Value, json};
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

async fn post_json(state: &Arc<AppState>, uri: &str, body: Value) -> (StatusCode, Value) {
    let app = build_router(state.clone());
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri(uri)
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
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

async fn post_chat(state: &Arc<AppState>, body: Value) -> (StatusCode, Value) {
    post_json(state, "/v1/chat/completions", body).await
}

fn base_body() -> Value {
    json!({
        "model": "default",
        "messages": [{ "role": "user", "content": "hello world" }],
        "max_tokens": 4,
        "temperature": 0.0
    })
}

fn with(mut body: Value, key: &str, value: Value) -> Value {
    body[key] = value;
    body
}

// --- T4.1 -----------------------------------------------------------------

/// T4.1: both the standard OpenAI wrapper `{name, schema}` and the bare schema
/// are accepted; an unsupported keyword inside the wrapper still 400s, proving
/// the wrapper is unwrapped rather than ignored.
#[tokio::test]
#[cfg(feature = "constrained-gen")]
async fn t41_json_schema_wrapper_and_bare_schema_accepted() {
    let state = create_test_state();
    let schema = json!({
        "type": "object",
        "properties": { "answer": { "type": "string" } },
        "required": ["answer"]
    });
    let bare = with(
        base_body(),
        "response_format",
        json!({ "type": "json_schema", "json_schema": schema.clone() }),
    );
    let (status, body) = post_chat(&state, bare).await;
    assert_eq!(status, StatusCode::OK, "bare schema must be accepted: {body}");

    let wrapped = with(
        base_body(),
        "response_format",
        json!({
            "type": "json_schema",
            "json_schema": { "name": "answer", "strict": true, "schema": schema }
        }),
    );
    let (status, body) = post_chat(&state, wrapped).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "OpenAI json_schema wrapper must be accepted: {body}"
    );

    let bad_inner = with(
        base_body(),
        "response_format",
        json!({
            "type": "json_schema",
            "json_schema": { "name": "bad", "schema": { "type": "object", "bogusKeyword": 1 } }
        }),
    );
    let (status, body) = post_chat(&state, bad_inner).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("unsupported json_schema keyword"),
        "the inner schema must actually be compiled: {body}"
    );
}

// --- T4.2 -----------------------------------------------------------------

/// T4.2: min_p is parsed end to end; out-of-range is a named 400.
/// Behavioral half: with min_p = 1.0 only the argmax survives each step, so the
/// completion must equal the greedy (temperature 0) one - dropping min_p from
/// `build_chat_sampling` makes the stochastic path diverge.
#[tokio::test]
async fn t42_min_p_accepted_and_out_of_range_400_with_param() {
    let state = create_test_state();
    let (status, body) = post_chat(&state, with(base_body(), "min_p", json!(0.05))).await;
    assert_eq!(status, StatusCode::OK, "min_p=0.05 must be accepted: {body}");

    let (status, body) = post_chat(&state, with(base_body(), "min_p", json!(1.5))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], json!("min_p"), "{body}");

    let (status, _) = post_chat(&state, with(base_body(), "min_p", json!(0))).await;
    assert_eq!(status, StatusCode::OK);

    let greedy = with(base_body(), "temperature", json!(0.0));
    let (g_status, g_body) = post_chat(&state, greedy.clone()).await;
    assert_eq!(g_status, StatusCode::OK);
    let min_p_one = with(
        with(greedy, "temperature", json!(0.8)),
        "min_p",
        json!(1.0),
    );
    let (m_status, m_body) = post_chat(&state, min_p_one).await;
    assert_eq!(m_status, StatusCode::OK);
    assert_eq!(
        m_body["choices"][0]["message"]["content"],
        g_body["choices"][0]["message"]["content"],
        "min_p=1.0 must reproduce the greedy completion"
    );
}

// --- T4.5 -----------------------------------------------------------------

/// T4.5: `n` is honoured only as 1; anything else is a 400 naming `n`.
#[tokio::test]
async fn t45_n_only_accepts_1() {
    let state = create_test_state();
    let (status, _) = post_chat(&state, with(base_body(), "n", json!(1))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = post_chat(&state, with(base_body(), "n", json!(2))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], json!("n"), "{body}");
}

/// T4.5: logprobs/top_logprobs requests are rejected with the parameter named;
/// the no-op defaults (false / 0) are accepted.
#[tokio::test]
async fn t45_logprobs_rejected_with_param() {
    let state = create_test_state();
    let (status, _) = post_chat(&state, with(base_body(), "logprobs", json!(false))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = post_chat(&state, with(base_body(), "logprobs", json!(true))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], json!("logprobs"), "{body}");

    let (status, _) = post_chat(&state, with(base_body(), "top_logprobs", json!(0))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = post_chat(&state, with(base_body(), "top_logprobs", json!(3))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], json!("top_logprobs"), "{body}");
}

/// T4.5: penalties are accepted at the no-op value 0 and 400 (with param) when nonzero.
#[tokio::test]
async fn t45_penalties_zero_ok_nonzero_400_with_param() {
    let state = create_test_state();
    for key in ["presence_penalty", "frequency_penalty"] {
        let (status, _) = post_chat(&state, with(base_body(), key, json!(0.0))).await;
        assert_eq!(status, StatusCode::OK, "{key}=0 must be accepted");
        let (status, body) = post_chat(&state, with(base_body(), key, json!(0.5))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{key}=0.5 must be rejected");
        assert_eq!(body["error"]["param"], json!(key), "{body}");
    }
}

/// T4.5: `user` is accepted as a documented no-op.
#[tokio::test]
async fn t45_user_accepted_as_noop() {
    let state = create_test_state();
    let (status, _) = post_chat(&state, with(base_body(), "user", json!("end-user-42"))).await;
    assert_eq!(status, StatusCode::OK);
}

/// T4.5: `seed` must be a non-negative integer - strings and fractions are a
/// named 400 instead of being silently ignored (null means "not set").
#[tokio::test]
async fn t45_seed_type_checked() {
    let state = create_test_state();
    for bad in [json!("42"), json!(1.5), json!(-1)] {
        let (status, body) = post_chat(&state, with(base_body(), "seed", bad.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "seed={bad} must be rejected");
        assert_eq!(body["error"]["param"], json!("seed"), "{body}");
    }
    let (status, _) = post_chat(&state, with(base_body(), "seed", json!(42))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = post_chat(&state, with(base_body(), "seed", Value::Null)).await;
    assert_eq!(status, StatusCode::OK, "null seed means unset");
}

/// T4.5 / minor 11: `/v1/completions` has no min_p pipeline - a nonzero min_p
/// is a named 400 there, while 0 stays a no-op.
#[tokio::test]
async fn t45_completions_rejects_nonzero_min_p() {
    let state = create_test_state();
    let body = json!({ "model": "default", "prompt": "hello", "max_tokens": 2 });
    let (status, _) = post_json(&state, "/v1/completions", with(body.clone(), "min_p", json!(0))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, val) =
        post_json(&state, "/v1/completions", with(body, "min_p", json!(0.5))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{val}");
    assert_eq!(val["error"]["param"], json!("min_p"), "{val}");
}

/// T4.5: a client `seed` drives the host sampler - identical seeded requests
/// produce identical completions (repeated 3x so a wall-clock seed cannot pass).
#[tokio::test]
async fn t45_seed_unifies_host_sampling() {
    let state = create_test_state();
    let body = json!({
        "model": "default",
        "messages": [{ "role": "user", "content": "hello world" }],
        "max_tokens": 5,
        "temperature": 0.8,
        "top_p": 1.0,
        "seed": 424242
    });
    let mut contents = Vec::new();
    for _ in 0..3 {
        let (status, val) = post_chat(&state, body.clone()).await;
        assert_eq!(status, StatusCode::OK);
        contents.push(val["choices"][0]["message"]["content"].clone());
    }
    assert_eq!(contents[0], contents[1], "same seed must be deterministic");
    assert_eq!(contents[1], contents[2], "same seed must be deterministic");
}

// --- T4.4 -----------------------------------------------------------------

/// T4.4: non-stream chat responses carry a usage block consistent with the prompt.
#[tokio::test]
async fn t44_nonstream_usage_present_and_consistent() {
    let state = create_test_state();
    let (status, body) = post_chat(&state, base_body()).await;
    assert_eq!(status, StatusCode::OK);
    let usage = &body["usage"];
    let prompt = usage["prompt_tokens"].as_u64().expect("prompt_tokens");
    let completion = usage["completion_tokens"].as_u64().expect("completion_tokens");
    let total = usage["total_tokens"].as_u64().expect("total_tokens");
    assert!(prompt > 0, "prompt must be counted: {body}");
    assert!(
        completion > 0,
        "at least one generated token must be counted: {body}"
    );
    assert!(completion <= 4, "completion cannot exceed max_tokens: {body}");
    assert_eq!(total, prompt + completion, "{body}");
}

/// T4.4: streams carry the usage chunk when `stream_options.include_usage` is
/// set (and only then), before [DONE].
#[tokio::test]
async fn t44_stream_usage_chunk_when_requested() {
    let state = create_test_state();
    async fn stream_chunks(state: &Arc<AppState>, body: Value) -> Vec<Value> {
        let app = build_router(state.clone());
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
        let text = String::from_utf8_lossy(&bytes);
        let mut out = Vec::new();
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" || data.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                out.push(v);
            }
        }
        out
    }

    let stream_body = with(
        with(base_body(), "stream", json!(true)),
        "stream_options",
        json!({ "include_usage": true }),
    );
    let chunks = stream_chunks(&state, stream_body).await;
    let usage_chunk = chunks
        .iter()
        .find(|c| c.get("usage").map(|u| !u.is_null()).unwrap_or(false))
        .expect("stream must carry a usage chunk when include_usage is set");
    assert_eq!(usage_chunk["choices"], json!([]), "usage chunk has no choices");
    assert!(
        usage_chunk["id"].as_str().is_some_and(|s| !s.is_empty()),
        "usage chunk must carry an id: {usage_chunk}"
    );
    assert!(
        usage_chunk["created"].as_u64().is_some(),
        "usage chunk must carry created: {usage_chunk}"
    );
    let prompt = usage_chunk["usage"]["prompt_tokens"].as_u64().unwrap();
    let completion = usage_chunk["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(prompt > 0);
    assert_eq!(
        usage_chunk["usage"]["total_tokens"].as_u64().unwrap(),
        prompt + completion
    );
    // Pin completion_tokens to what the stream actually emitted: the last
    // content chunk's grim_eval_count is the sampled-token count at that point
    // (no stop sequences in this request), so zeroing the counter is red.
    let max_eval = chunks
        .iter()
        .filter_map(|c| c.get("grim_eval_count").and_then(|v| v.as_u64()))
        .max()
        .expect("content chunks carry grim_eval_count");
    assert!(max_eval > 0);
    assert_eq!(completion, max_eval, "usage must count the emitted tokens");

    // Without stream_options no usage chunk is emitted.
    let plain = with(base_body(), "stream", json!(true));
    let chunks = stream_chunks(&state, plain).await;
    assert!(
        !chunks
            .iter()
            .any(|c| c.get("usage").map(|u| !u.is_null()).unwrap_or(false)),
        "no usage chunk without include_usage"
    );

    // Unknown stream_options key is a named 400.
    let bad = with(
        base_body(),
        "stream_options",
        json!({ "include_obfuscation": true }),
    );
    let (status, body) = post_chat(&state, bad).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], json!("stream_options"), "{body}");
}
