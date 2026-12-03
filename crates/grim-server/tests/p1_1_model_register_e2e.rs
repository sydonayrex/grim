//! hrx P1.1 E2E tests: `POST /v1/models/register` portable model card + `bind_unix_socket`.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use grim_engine::{Engine, EngineConfig};
use grim_server::{AppState, build_router};
use serde_json::json;
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

fn empty_state() -> Arc<AppState> {
    Arc::new(AppState {
        engine: Mutex::new(Engine::new(EngineConfig::default())),
        tokenizer: Mutex::new(None),
        model_path: None,
        model_arch: Mutex::new(None),
        plugin_registry: None,
    })
}

#[tokio::test]
async fn register_model_rejects_path_traversal_and_missing_model() {
    let app = build_router(empty_state());

    // 1. Path traversal -> 400 Bad Request
    let bad = Request::builder()
        .method("POST")
        .uri("/v1/models/register")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"name": "evil", "model": "../etc/passwd"}).to_string(),
        ))
        .expect("req");
    let resp = app.clone().oneshot(bad).await.expect("resp");
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 2. Non-existent model -> 404 Not Found
    let missing = Request::builder()
        .method("POST")
        .uri("/v1/models/register")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "name": "chat",
                "model": "definitely-nonexistent-model-xyz",
                "preset": "interactive",
                "max_sessions": 4,
                "context_capacity": 4096
            })
            .to_string(),
        ))
        .expect("req");
    let resp2 = app.oneshot(missing).await.expect("resp2");
    assert_eq!(resp2.status(), StatusCode::NOT_FOUND);
}

#[cfg(unix)]
#[tokio::test]
async fn bind_unix_socket_creates_socket_and_refuses_occupied_path() {
    let sock = std::env::temp_dir().join(format!("grim_p1_1_test_{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock);

    let listener = grim_server::bind_unix_socket(&sock).expect("bind fresh unix socket");
    assert!(sock.exists());

    // Occupied socket path must be rejected (never delete another server's socket).
    let err = grim_server::bind_unix_socket(&sock).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);

    drop(listener);
    let _ = std::fs::remove_file(&sock);
}
