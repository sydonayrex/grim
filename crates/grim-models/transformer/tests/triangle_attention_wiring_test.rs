//! Verify triangle attention mask is wired into QSA indexer scores.
use grim_models_transformer::qwen4exp_qsa;

static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn triangle_mask_filters_qsa_blocks() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Set env var to enable triangle attention
    unsafe { std::env::set_var("GRIM_TRIANGLE_ATTENTION", "1") };
    
    // Create simple indexer scores
    let n_blocks = 32;
    let idx_dim = 4;
    let n_idx_h = 2;
    let n_tps = 1;
    let pooled_k = vec![1.0f32; n_blocks * idx_dim];
    let q = vec![1.0f32; n_tps * n_idx_h * idx_dim];
    
    let scores = qwen4exp_qsa::indexer_block_scores(&pooled_k, &q, n_blocks, n_idx_h, idx_dim, n_tps).unwrap();
    
    // With triangle attention, some blocks should be -inf
    let neg_inf_count = scores.iter().filter(|s| **s == f32::NEG_INFINITY).count();
    assert!(neg_inf_count > 0, "triangle attention should mask some blocks, got 0 masked");
    
    unsafe { std::env::remove_var("GRIM_TRIANGLE_ATTENTION") };
}

#[test]
fn triangle_mask_disabled_no_filtering() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { std::env::remove_var("GRIM_TRIANGLE_ATTENTION") };
    
    let n_blocks = 32;
    let idx_dim = 4;
    let n_idx_h = 2;
    let n_tps = 1;
    let pooled_k = vec![1.0f32; n_blocks * idx_dim];
    let q = vec![1.0f32; n_tps * n_idx_h * idx_dim];
    
    let scores = qwen4exp_qsa::indexer_block_scores(&pooled_k, &q, n_blocks, n_idx_h, idx_dim, n_tps).unwrap();
    
    // Without triangle attention, no blocks should be -inf
    let neg_inf_count = scores.iter().filter(|s| **s == f32::NEG_INFINITY).count();
    assert_eq!(neg_inf_count, 0, "without triangle attention, no blocks should be masked");
}
