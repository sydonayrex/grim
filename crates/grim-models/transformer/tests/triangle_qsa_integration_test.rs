//! Integration test: triangle attention wired into QSA indexer.
use grim_models_transformer::qwen4exp_qsa;

static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn triangle_reduces_qsa_blocks() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { std::env::set_var("GRIM_TRIANGLE_ATTENTION", "1") };
    let n_blocks = 32;
    let idx_dim = 4;
    let n_idx_h = 2;
    let n_tps = 1;
    let pooled_k = vec![1.0f32; n_blocks * idx_dim];
    let q = vec![1.0f32; n_tps * n_idx_h * idx_dim];
    let scores = qwen4exp_qsa::indexer_block_scores(&pooled_k, &q, n_blocks, n_idx_h, idx_dim, n_tps).unwrap();
    let masked = scores.iter().filter(|s| **s == f32::NEG_INFINITY).count();
    assert!(masked > 0, "triangle should mask blocks");
    unsafe { std::env::remove_var("GRIM_TRIANGLE_ATTENTION") };
}

#[test]
fn no_triangle_no_masking() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { std::env::remove_var("GRIM_TRIANGLE_ATTENTION") };
    let n_blocks = 8;
    let idx_dim = 4;
    let n_idx_h = 2;
    let n_tps = 1;
    let pooled_k = vec![1.0f32; n_blocks * idx_dim];
    let q = vec![1.0f32; n_tps * n_idx_h * idx_dim];
    let scores = qwen4exp_qsa::indexer_block_scores(&pooled_k, &q, n_blocks, n_idx_h, idx_dim, n_tps).unwrap();
    let masked = scores.iter().filter(|s| **s == f32::NEG_INFINITY).count();
    assert_eq!(masked, 0, "without triangle, no blocks should be masked");
}
