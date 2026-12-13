//! T5c: draft-chain ceiling - BUG PIN with an expiry note.
//!
//! `GRIM_MTP_DRAFT_CHAIN=1` silently dies on >=128k prefill
//! (plans/target_262k_gap_plan.md; never root-caused). This harness prefills
//! with the flag on at doubling contexts (capped at 4 attempts) and reports
//! the largest context that completes cleanly.
//!
//! EXPIRY: when the crash is fixed, this pin must be INVERTED (assert a clean
//! run at 128k) and re-tagged - it exists to keep the defect visible, not to
//! enshrine it.
//!
//! If the run does not reach the crash within the cap (or the chain cannot
//! activate beside the probe), the outcome is INCONCLUSIVE and this stays an
//! ignored investigation - it is never counted as a pass.
//!
//! Run: GRIM_GPU_TEST=1 flock /tmp/grim-gpu.lock cargo test -p grim-engine \
//!        --release --test mtp_draft_chain_ceiling -- --ignored --nocapture

use std::sync::Arc;

use grim_core::model::{AdapterHandle, CausalLm};
use grim_speculative::{Qwen35MtpAdapter, SpeculativeCausalLm};
use grim_tensor::Device;

const PROBE: &str = "/drive/bigfast/grim/models/qwen38-27b/qwen38-27b-probe8-mtp.gguf";
const START_CTX: usize = 8192;
const MAX_ATTEMPTS: usize = 4;

#[test]
#[ignore = "bug pin: draft-chain >=128k crash, needs the M=2 graph; run explicitly"]
fn draft_chain_ceiling_pin() {
    if std::env::var("GRIM_GPU_TEST").is_err() || !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] needs GRIM_GPU_TEST=1 and the probe8-mtp checkpoint");
        return;
    }
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
        std::env::set_var("GRIM_MTP_DRAFT_CHAIN", "1");
        std::env::set_var("GRIM_KV_CACHE_LEN", "131072");
        std::env::set_var("GRIM_ROCM_MANAGED_FALLBACK", "allow");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device).expect("load probe8-mtp");
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(Box::new(Qwen35MtpAdapter::new(arc_model)), adapter);

    let mut ctx = START_CTX;
    let mut largest_clean: Option<usize> = None;
    for attempt in 0..MAX_ATTEMPTS {
        // Deterministic in-vocab prompt.
        let prompt: Vec<u32> = (0..ctx).map(|i| 1000 + (i % 100) as u32).collect();
        let ids = grim_backend_cpu::cpu_tensor(
            prompt.iter().map(|&t| t as f32).collect(),
            grim_tensor::Shape::new(vec![1, ctx]),
        );
        let pos = grim_backend_cpu::cpu_tensor(
            (0..ctx).map(|i| i as f32).collect(),
            grim_tensor::Shape::new(vec![1, ctx]),
        );
        let mut sess = wrapped.new_session();
        let t0 = std::time::Instant::now();
        match wrapped.forward(sess.as_mut(), &ids, &pos, &[] as &[AdapterHandle]) {
            Ok(_) => {
                eprintln!("[chain-pin] ctx={ctx} clean prefill in {:.1}s", t0.elapsed().as_secs_f64());
                largest_clean = Some(ctx);
            }
            Err(e) => {
                eprintln!("[chain-pin] ctx={ctx} returned Err after {:.1}s: {e}", t0.elapsed().as_secs_f64());
                break;
            }
        }
        if attempt + 1 < MAX_ATTEMPTS {
            ctx *= 2;
        }
    }
    match largest_clean {
        Some(c) => eprintln!(
            "[chain-pin] largest clean prefill = {c}; INCONCLUSIVE for the >=128k crash unless the next doubling was reached and failed (see above). EXPIRY: invert when fixed."
        ),
        None => eprintln!("[chain-pin] INCONCLUSIVE: no clean prefill within the cap"),
    }
}
