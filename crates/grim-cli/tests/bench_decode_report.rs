//! Task 1: decode-bench report round-trip, token hash, and spec-stats rates.
//!
//! The module is included by path because `bench_decode` lives in the binary
//! crate (`src/bench_decode.rs`, declared from `src/main.rs`); the library
//! crate does not export it and this test must not require editing `lib.rs`.

#[path = "../src/bench_decode.rs"]
mod bench_decode;

use bench_decode::DecodeBenchReport;
use grim_core::spec_stats::SpecStats;

#[test]
fn report_roundtrips_and_hash_is_stable() {
    let r = DecodeBenchReport::for_test(vec![1, 2, 3]);
    let j = serde_json::to_string(&r).unwrap();
    let back: DecodeBenchReport = serde_json::from_str(&j).unwrap();
    assert_eq!(back.output_sha256, r.output_sha256);
    assert_eq!(DecodeBenchReport::hash_tokens(&[1, 2, 3]), r.output_sha256);
    assert_ne!(DecodeBenchReport::hash_tokens(&[1, 2, 4]), r.output_sha256);
}

#[test]
fn spec_stats_per_position_rates() {
    let s = SpecStats {
        steps: 10,
        drafted: 10,
        accepted: 7,
        emitted: 17,
        drafted_at: [10, 0, 0, 0, 0, 0, 0, 0],
        accepted_at: [7, 0, 0, 0, 0, 0, 0, 0],
    };
    assert!((s.rate_at(0) - 0.7).abs() < 1e-9);
    assert_eq!(s.rate_at(1), 0.0); // no drafts at pos 1 -> 0, not NaN
}

#[test]
fn hash_is_sha256_hex_of_little_endian_u32_bytes() {
    // sha256 of the 12 LE bytes of [1, 2, 3] - pinned literal so a byte-order
    // regression (big-endian) fails loudly instead of silently changing the key.
    let h = DecodeBenchReport::hash_tokens(&[1, 2, 3]);
    assert_eq!(h.len(), 64);
    assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for t in [1u32, 2, 3] {
        hasher.update(t.to_le_bytes());
    }
    let expect = format!("{:x}", hasher.finalize());
    assert_eq!(h, expect);
}

#[test]
fn percentiles_are_nearest_rank() {
    let v: Vec<f64> = (1..=100).map(|i| i as f64).collect();
    let (p50, p95) = bench_decode::percentiles(v.clone());
    assert_eq!(p50, 50.0);
    assert_eq!(p95, 95.0);
    let (p50, p95) = bench_decode::percentiles(vec![7.0]);
    assert_eq!((p50, p95), (7.0, 7.0));
    let (p50, p95) = bench_decode::percentiles(Vec::new());
    assert_eq!((p50, p95), (0.0, 0.0));
}

#[test]
fn argmax_picks_first_max_of_last_row() {
    // Two rows of width 3; the last row wins and ties keep the first index.
    let flat = [0.0, 9.0, 1.0, 2.0, 2.0, 1.0];
    assert_eq!(bench_decode::argmax_last_row(&flat, 3), 0);
    let flat = [0.0, 9.0, 1.0, 2.0, 3.0, 1.0];
    assert_eq!(bench_decode::argmax_last_row(&flat, 3), 1);
    assert_eq!(bench_decode::argmax_last_row(&[], 3), 0);
}

#[test]
fn report_embeds_ledger_summary_and_old_json_still_parses() {
    let mut r = DecodeBenchReport::for_test(vec![1, 2, 3]);
    assert_eq!(r.ledger, None);
    r.ledger = Some(bench_decode::LedgerReport {
        steps: 2,
        wall_ms_mean: 22.25,
        verify_ms_mean: 17.0,
        covered_frac_p50: 30.0 / 30.5,
        base_pct: 0.5,
        draft_pct: 1.0,
        verify_pct: 2.0,
        accept_pct: 3.0,
        commit_pct: 4.0,
        sync_pct: 5.0,
    });
    let j = serde_json::to_string(&r).unwrap();
    let back: DecodeBenchReport = serde_json::from_str(&j).unwrap();
    assert_eq!(back, r);
    // Task-1-era JSON without the field still parses (serde default).
    let mut obj = serde_json::to_value(&r)
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    obj.remove("ledger");
    let back: DecodeBenchReport = serde_json::from_value(serde_json::Value::Object(obj)).unwrap();
    assert_eq!(back.ledger, None);
}

#[test]
fn ledger_report_mirrors_summary() {
    use grim_speculative::hooks::ledger::LedgerSummary;
    let s = LedgerSummary {
        steps: 3,
        wall_ms_mean: 10.0,
        verify_ms_mean: 6.0,
        covered_frac_p50: 0.95,
        base_pct: 8.0,
        draft_pct: 10.0,
        verify_pct: 60.0,
        accept_pct: 15.0,
        commit_pct: 5.0,
        sync_pct: 5.0,
    };
    let r = bench_decode::LedgerReport::from_summary(&s);
    assert_eq!(r.steps, 3);
    assert_eq!(r.verify_ms_mean, 6.0);
    assert_eq!(r.verify_pct, 60.0);
    assert_eq!(r.sync_pct, 5.0);
}

/// End-to-end on CPU: the tiny random Llama from `bench.rs` runs the real
/// prefill + greedy decode loop and produces deterministic, well-formed
/// reports. No GPU, no GGUF.
#[test]
fn tiny_llama_decode_bench_smoke() {
    use grim_tensor::Device;
    let cfg = grim_models_transformer::LlamaConfig {
        vocab_size: 512,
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
    let prompts = vec![vec![1, 2, 3, 4], vec![5, 6]];
    let reports = bench_decode::run_decode_bench(&model, &prompts, 5, None).unwrap();
    assert_eq!(reports.len(), 2);
    for (r, p) in reports.iter().zip(&prompts) {
        assert_eq!(r.ctx_tokens, p.len());
        assert_eq!(r.new_tokens, 5);
        assert!(r.ttft_ms > 0.0);
        assert!(r.step_ms_p50 > 0.0);
        assert!(r.step_ms_p95 >= r.step_ms_p50);
        assert!(r.decode_tok_s > 0.0);
        // Plain Llama reports no spec stats.
        assert_eq!(r.mean_accepted_per_step, None);
        assert!(r.accept_rate_at.is_empty());
        assert_eq!(r.output_sha256.len(), 64);
        assert_eq!(r.mtp_mode, "off");
        assert_eq!(r.depth, 0);
    }
    // Greedy decode is deterministic: repeating a prompt reproduces its hash.
    let again = bench_decode::run_decode_bench(&model, &[prompts[0].clone()], 5, None).unwrap();
    assert_eq!(again[0].output_sha256, reports[0].output_sha256);
    // max_new = 0 touches nothing and hashes the empty stream.
    let zero = bench_decode::run_decode_bench(&model, &[prompts[0].clone()], 0, None).unwrap();
    assert_eq!(zero[0].new_tokens, 0);
    assert_eq!(
        zero[0].output_sha256,
        bench_decode::DecodeBenchReport::hash_tokens(&[])
    );
}
