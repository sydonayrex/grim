//! Task 2: greedy parity-soak divergence detection and classification.
//!
//! Included by path: `parity_soak` lives in the binary crate (`src/parity_soak.rs`),
//! which the library does not export; the test must not require editing `lib.rs`.

#[path = "../src/parity_soak.rs"]
mod parity_soak;

use parity_soak::{
    Divergence, DivergenceClass, ReferenceRun, SoakConfig, SoakSummary, Trace,
    apply_repeat_penalty, classify, divergence_of, first_divergence, top2_margin,
};

#[test]
fn first_divergence_finds_index_and_none_on_equal() {
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 9, 3]), Some(1));
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 2]), Some(2)); // short candidate = divergence
}

#[test]
fn classify_by_margin() {
    let mut d = Divergence::for_test();
    d.ref_top2_margin = 0.001;
    assert_eq!(classify(&d, 0.05), DivergenceClass::NearTie);
    d.ref_top2_margin = 1.5;
    assert_eq!(classify(&d, 0.05), DivergenceClass::Hard);
    // Exactly at the epsilon is not a near tie (strict <).
    d.ref_top2_margin = 0.05;
    assert_eq!(classify(&d, 0.05), DivergenceClass::Hard);
}

#[test]
fn top2_margin_is_top_minus_second() {
    assert_eq!(top2_margin(&[0.0, 3.0, 1.0, 2.0]), 1.0);
    // Ties: top and second are equal -> zero margin.
    assert_eq!(top2_margin(&[2.0, 2.0, 1.0]), 0.0);
    // Degenerate rows never panic.
    assert_eq!(top2_margin(&[]), 0.0);
    assert_eq!(top2_margin(&[5.0]), 0.0);
}

#[test]
fn repeat_penalty_scales_seen_tokens() {
    let mut row = vec![2.0f32, 4.0, -2.0, 1.0];
    apply_repeat_penalty(&mut row, &[0, 2], 2.0);
    // Positive logits divide, negative ones multiply (llama.cpp convention).
    assert_eq!(row, vec![1.0, 4.0, -4.0, 1.0]);
    let mut untouched = vec![1.0f32, 2.0];
    apply_repeat_penalty(&mut untouched, &[], 2.0);
    assert_eq!(untouched, vec![1.0, 2.0]);
}

#[test]
fn summary_line_lists_counts() {
    let s = SoakSummary {
        runs: 100,
        divergences: 3,
        near_tie: 2,
        hard: 1,
    };
    assert_eq!(s.line(), "runs=100 divergences=3 near_tie=2 hard=1");
}

#[test]
fn divergence_of_uses_candidate_step_context() {
    let r = ReferenceRun {
        run: 7,
        prompt: vec![10, 11],
        tokens: vec![1, 2, 3],
        margins: vec![0.5, 0.01, 0.9],
    };
    let mut c = Trace::default();
    c.tokens = vec![1, 9, 3];
    c.accepted_at_token = vec![0, 2, 1];
    c.kv_len_at_token = vec![2, 4, 5];
    let d = divergence_of(&r, &c).expect("token 2 differs");
    assert_eq!(d.run, 7);
    assert_eq!(d.token_index, 1);
    assert_eq!(d.pos, 3); // prompt len 2 + index 1
    assert_eq!(d.ref_token, 2);
    assert_eq!(d.mtp_token, 9);
    assert_eq!(d.ref_top2_margin, 0.01);
    assert_eq!(d.accepted_last, 2);
    assert_eq!(d.kv_len, 4);
    assert_eq!(classify(&d, 0.05), DivergenceClass::NearTie);
    // Equal traces have no divergence.
    let mut same = Trace::default();
    same.tokens = r.tokens.clone();
    same.accepted_at_token = vec![0; 3];
    same.kv_len_at_token = vec![2; 3];
    assert!(divergence_of(&r, &same).is_none());
}

/// End-to-end on CPU: same tiny model for both arms -> zero divergences and a
/// summary that counts every run.
#[test]
fn tiny_llama_soak_has_no_divergences() {
    use grim_tensor::Device;
    let cfg = grim_models_transformer::LlamaConfig {
        vocab_size: 256,
        hidden_size: 64,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 32,
        num_layers: 1,
        intermediate_size: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_seq_len: 256,
        partial_rotary_factor: 1.0,
        yarn: None,
        norm_kind: Default::default(),
        has_norm_bias: false,
        has_attn_post_norm: false,
        has_output_bias: false,
        use_parallel_residual: false,
    };
    let model = grim_models_transformer::Llama::random(Device::Cpu, cfg);
    let prompts = vec![vec![1, 2, 3, 4], vec![5, 6, 7]];
    let cfg = SoakConfig {
        max_new: 4,
        margin_eps: 0.05,
        stop_at_eos: None,
        repeat_penalty: None,
        temperature: None,
    };
    let mut out = Vec::new();
    let summary = parity_soak::run_parity_soak(&model, &model, &prompts, &cfg, &mut out).unwrap();
    assert_eq!(
        summary,
        SoakSummary {
            runs: 2,
            divergences: 0,
            near_tie: 0,
            hard: 0
        }
    );
    assert!(out.is_empty(), "no divergences -> no JSONL lines");
}

/// Reference-collect + compare round trip through JSONL, all on CPU.
#[test]
fn reference_jsonl_roundtrip_and_compare() {
    use grim_tensor::Device;
    let cfg = grim_models_transformer::LlamaConfig {
        vocab_size: 256,
        hidden_size: 64,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 32,
        num_layers: 1,
        intermediate_size: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_seq_len: 256,
        partial_rotary_factor: 1.0,
        yarn: None,
        norm_kind: Default::default(),
        has_norm_bias: false,
        has_attn_post_norm: false,
        has_output_bias: false,
        use_parallel_residual: false,
    };
    let model = grim_models_transformer::Llama::random(Device::Cpu, cfg);
    let prompts = vec![vec![1, 2, 3], vec![4, 5]];
    let cfg = SoakConfig {
        max_new: 3,
        margin_eps: 0.05,
        stop_at_eos: None,
        repeat_penalty: None,
        temperature: None,
    };
    let refs = parity_soak::collect_references(&model, &prompts, 5, &cfg).unwrap();
    assert_eq!(refs.len(), 5);
    assert_eq!(refs[0].prompt, prompts[0]);
    assert_eq!(refs[1].prompt, prompts[1]);
    assert_eq!(refs[2].prompt, prompts[0]);
    assert!(refs.iter().all(|r| r.tokens.len() == 3));
    // Same model as candidate -> no divergences, and the reference tokens replay.
    let mut out = Vec::new();
    let summary = parity_soak::compare_references(&model, &refs, &cfg, &mut out).unwrap();
    assert_eq!(summary.runs, 5);
    assert_eq!(summary.divergences, 0);
    // A tampered reference token is a divergence and lands in the JSONL.
    let mut tampered = refs.clone();
    tampered[2].tokens[1] = tampered[2].tokens[1].wrapping_add(1);
    let mut out = Vec::new();
    let summary = parity_soak::compare_references(&model, &tampered, &cfg, &mut out).unwrap();
    assert_eq!(summary.divergences, 1);
    let line = String::from_utf8(out).unwrap();
    let d: Divergence = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(d.run, 2);
    assert_eq!(d.token_index, 1);
}
