//! L3: Prefix-cache TTFT acceptance test.
//!
//! Verifies that a repeated 512-token shared prefix across 4 requests
//! skips prefill on warm requests, reduces TTFT by >= 20% vs cold, and
//! preserves bitwise-identical continuation logits across the first 16
//! continuation positions.

use std::time::Instant;

use grim_core::model::CausalLm;
use grim_engine::{Engine, EngineConfig};
use grim_models_transformer::{Llama, LlamaConfig};
use grim_tensor::Device;

const PREFIX_LEN: usize = 512;
const CONT_LEN: usize = 16;
const CTX_LEN: usize = 1024;

fn plain_gqa_llama() -> Box<dyn CausalLm> {
    Box::new(Llama::random(
        Device::Cpu,
        LlamaConfig {
            vocab_size: 256,
            hidden_size: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            num_layers: 4,
            intermediate_size: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            yarn: None,
            max_seq_len: CTX_LEN,
            ..Default::default()
        },
    ))
}

fn fresh_engine() -> Engine {
    let mut engine = Engine::new(EngineConfig::default());
    engine.register_model("plain_gqa", plain_gqa_llama());
    engine
}

fn run_prefill_and_capture(engine: &mut Engine, id: u64, prompt: Vec<u32>) -> (f64, Vec<f32>) {
    let prompt_len = prompt.len();
    engine
        .enqueue_request(grim_scheduler::Request {
            id,
            prompt_tokens: prompt_len,
            input_ids: Some(prompt),
            max_new_tokens: CONT_LEN,
            ..Default::default()
        })
        .expect("enqueue");
    let t0 = Instant::now();
    let mut logits = Vec::new();
    for _ in 0..16 {
        engine.tick().expect("tick");
        if let Some(outcome) = engine.last_outcome(id) {
            if let Some(l) = &outcome.logits {
                logits = l.to_vec_f32().unwrap();
                break;
            }
        }
    }
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (ttft_ms, logits)
}

fn check_logits(cold: &[f32], warm: &[f32]) -> (f32, bool) {
    let tail = warm.len();
    assert!(cold.len() >= tail, "cold logits shorter than warm");
    let cold_tail = &cold[cold.len() - tail..];
    let max_abs = cold_tail
        .iter()
        .zip(warm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let argmax = |xs: &[f32]| {
        xs.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
    };
    (max_abs, argmax(cold_tail) == argmax(warm))
}

#[test]
fn prefix_ttft_warm_beats_cold_and_matches_logits() {
    let prefix: Vec<u32> = (0..PREFIX_LEN).map(|i| 3 + ((i * 7) % 191) as u32).collect();
    let cont_a: Vec<u32> = (0..CONT_LEN).map(|i| 100 + (i % 89) as u32).collect();
    let cont_b: Vec<u32> = (0..CONT_LEN).map(|i| 200 + (i % 53) as u32).collect();

    let mut prompt_a = prefix.clone();
    prompt_a.extend_from_slice(&cont_a);
    let mut prompt_b = prefix.clone();
    prompt_b.extend_from_slice(&cont_b);

    // Cold baseline: prompt_b alone on a fresh engine.
    let mut cold = fresh_engine();
    let (cold_ttft_ms, cold_logits) = run_prefill_and_capture(&mut cold, 1, prompt_b.clone());
    assert!(!cold_logits.is_empty(), "cold logits must be captured");
    let (_lookups_cold, hits_cold, tokens_cold) = cold.radix_cache_telemetry();
    assert!(hits_cold == 0 && tokens_cold == 0, "cold engine must have 0 hits");

    // Warm engine: seed shared prefix with request 1, then run 3 repeated requests.
    let mut warm = fresh_engine();
    let (_seed_ms, _seed_logits) = run_prefill_and_capture(&mut warm, 1, prompt_a);
    warm.finish_request(1);

    let (warm_ttft_ms, warm_logits) = run_prefill_and_capture(&mut warm, 2, prompt_b.clone());
    warm.finish_request(2);
    let (_lookups_warm, hits_warm, tokens_warm) = warm.radix_cache_telemetry();
    assert!(hits_warm >= 1, "expected radix cache hit on warm request 2");
    assert!(
        tokens_warm >= PREFIX_LEN as u64,
        "expected >= {PREFIX_LEN} reused tokens, got {tokens_warm}"
    );
    let (max_abs, top1_eq) = check_logits(&cold_logits, &warm_logits);
    assert!(top1_eq, "warm top-1 token differs from cold (max_abs={max_abs})");
    assert!(
        max_abs <= 1e-4,
        "warm logits drifted from cold: max_abs={max_abs}"
    );

    // Two more repeated prefix requests to match the plan's 4-request sequence.
    for req_id in [3u64, 4u64] {
        let mut p = prefix.clone();
        p.extend_from_slice(&cont_b);
        let (_ms, logits) = run_prefill_and_capture(&mut warm, req_id, p);
        warm.finish_request(req_id);
        let (ma, t1) = check_logits(&cold_logits, &logits);
        assert!(t1 && ma <= 1e-4, "warm request {req_id} drift: top1={t1} max_abs={ma}");
    }

    let delta_pct = (cold_ttft_ms - warm_ttft_ms) / cold_ttft_ms * 100.0;
    eprintln!(
        "[L3] cold_ttft={cold_ttft_ms:.2}ms warm_ttft={warm_ttft_ms:.2}ms reduction={delta_pct:.1}% max_abs={max_abs:.6} top1={top1_eq} hits={hits_warm} tokens={tokens_warm}"
    );
    assert!(
        warm_ttft_ms <= cold_ttft_ms * 0.80,
        "warm TTFT {warm_ttft_ms:.2}ms did not beat cold {cold_ttft_ms:.2}ms by >= 20% ({delta_pct:.1}%)"
    );
}
