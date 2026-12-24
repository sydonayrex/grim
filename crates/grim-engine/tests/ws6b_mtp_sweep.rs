//! WS6b GPU sweep: Qwen4 MTP depth x block-draft, one cell per process.
//!
//! `grim bench --mode decode` never installs the speculative wrapper (its
//! `mean_accepted_per_step` is null even with `GRIM_MTP=on`: the bench loader
//! stops at the MTP provider), so acceptance cannot be measured there. This
//! test wraps the model exactly like `run.rs` does - `Qwen4MtpProvider` ->
//! `MtpProviderAdapter` -> `SpeculativeCausalLm::with_native_mtp` plus the
//! device verifier - decodes greedily, and prints one JSON cell with the
//! wrapper's own `SpecStats` (steps / accepted / per-position acceptance).
//!
//! `GRIM_MTP` and `GRIM_MTP_DEPTH` are read at load time, so each (depth,
//! block) cell is its own process:
//!
//! ```bash
//! for d in 1 2 3 4; do for b in 0 1; do
//!   HSA_COREDUMP_PATTERN=/dev/null GRIM_GPU_TEST=1 GRIM_KV_CACHE_LEN=512 \
//!   GRIM_MTP=on GRIM_FLASH_MTP=1 GRIM_KV_ARENA=k8v4 GRIM_MTP_DEPTH=$d \
//!   GRIM_MTP_BLOCK_DRAFT=$b GRIM_MTP_DEBUG=1 \
//!   cargo test -p grim-engine --release --test ws6b_mtp_sweep -- --nocapture
//! done; done
//! ```
//!
//! Resource rules: ctx 512 (`GRIM_KV_CACHE_LEN`), 64 generated tokens, never
//! 4k, never the default context.

use std::sync::Arc;
use std::time::Instant;

use grim_core::model::{AdapterHandle, CausalLm};
use grim_tensor::Device;

const DEFAULT_MODEL: &str =
    "models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
/// 64 generated tokens, greedy.
const TOKENS: usize = 64;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn row_tensor(v: &[f32]) -> grim_tensor::Tensor {
    grim_backend_cpu::cpu_tensor(v.to_vec(), grim_tensor::Shape::new(vec![1, v.len()]))
}

#[test]
fn qwen4_mtp_cell() {
    if std::env::var("GRIM_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1");
        return;
    }
    // cargo runs a test binary with the PACKAGE root as cwd; the model path is
    // workspace-relative, so anchor it at the manifest dir.
    let model_path = std::env::var("WS6B_MODEL").unwrap_or_else(|_| {
        format!("{}/../../{}", env!("CARGO_MANIFEST_DIR"), DEFAULT_MODEL)
    });
    if !std::path::Path::new(&model_path).exists() {
        eprintln!("[SKIP] no model at {model_path}");
        return;
    }
    let depth: usize = std::env::var("GRIM_MTP_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let block = std::env::var("GRIM_MTP_BLOCK_DRAFT").unwrap_or_else(|_| "0".into());

    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(&model_path, device)
        .expect("load Qwen4");
    let provider = *model
        .into_any()
        .downcast::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
        .expect("Qwen4MtpProvider (GRIM_FLASH_MTP=1)");
    let draft = Arc::new(provider);
    let adapter = Arc::new(grim_speculative::MtpProviderAdapter::new(draft.clone()));
    let mut wrapped = grim_speculative::SpeculativeCausalLm::with_native_mtp(
        Box::new(grim_speculative::MtpProviderAdapter::new(draft)),
        adapter,
    );
    wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));

    // Fixed 24-token prompt (token ids, no tokenizer in this test). Same
    // length as scratch/p4/prompts/short30.txt, fixed across every cell.
    let prompt: Vec<u32> = [248045u32, 1156, 198, 814, 20139, 1204, 264, 94562]
        .iter()
        .cycle()
        .take(24)
        .copied()
        .collect();
    let mut sess = wrapped.new_session();
    sess.set_sampling_greedy(true);
    let pre_ids = row_tensor(&prompt.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let pre_pos = row_tensor(&(0..prompt.len()).map(|i| i as f32).collect::<Vec<_>>());
    wrapped
        .forward(sess.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle])
        .expect("prefill");

    let mut tok = prompt[prompt.len() - 1];
    let mut emitted = 0usize;
    let mut steps = 0usize;
    // FNV-1a of the emitted ids: a cheap identity hash for the arm table
    // (sha256 is not a dependency of this crate).
    let mut tok_hash: u64 = 0xcbf29ce484222325;
    let hash_tok = |h: &mut u64, t: u32| {
        for b in t.to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    let t0 = Instant::now();
    while emitted < TOKENS {
        let pos = sess.current_pos();
        let out = wrapped
            .forward(
                sess.as_mut(),
                &row_tensor(&[tok as f32]),
                &row_tensor(&[pos as f32]),
                &[] as &[AdapterHandle],
            )
            .expect("decode step")
            .to_vec_f32()
            .expect("readback");
        let vocab = 248320usize;
        let rows = (out.len() / vocab).max(1);
        let emitted_now = sess.last_accepted_tokens().max(1);
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[cell-step] step={steps} pos_in={pos} pos_out={} rows={rows} emitted_now={emitted_now}",
                sess.current_pos()
            );
        }
        assert_eq!(rows, emitted_now, "step {steps}: rows == emitted");
        tok = argmax(&out[(rows - 1) * vocab..]) as u32;
        hash_tok(&mut tok_hash, tok);
        emitted += emitted_now;
        steps += 1;
    }
    let secs = t0.elapsed().as_secs_f64();
    let stats = wrapped.spec_stats().expect("speculative wrapper stats");
    let accepted_per_step = stats.accepted as f64 / stats.steps.max(1) as f64;
    let rate_at: Vec<f64> = (0..depth.min(8)).map(|i| stats.rate_at(i)).collect();
    eprintln!(
        "{{\"depth\":{depth},\"block\":\"{block}\",\"steps\":{},\"emitted\":{},\"accepted\":{},\
         \"accepted_per_step\":{accepted_per_step:.4},\"tokens_per_step\":{:.4},\
         \"tok_s\":{:.3},\"ms_per_step\":{:.3},\"tok_hash64\":{tok_hash:016x},\"accept_rate_at\":{:?}}}",
        stats.steps,
        emitted,
        stats.accepted,
        accepted_per_step + 1.0,
        emitted as f64 / secs,
        secs * 1e3 / steps as f64,
        rate_at,
    );
    assert!(stats.steps > 0, "no speculative steps recorded");
}
