//! Inkling2Loop MTP committed-row gate (Lane C, C2).
//!
//! The DFlare drafter conditions on `committed` rows of the last MTP tap
//! window. That count must come from the session frontier
//! (`current_pos - base_pos`, contract X4), never from
//! `last_accepted_tokens`: the wrapper stores EMITTED = accepted + 1 there and
//! the value is stale on the reject path, so the old `1 + accepted` formula
//! over-counted by one and fed rejected draft rows back into the drafter.
//!
//! The pure test runs everywhere. The soak needs the real checkpoint and runs
//! only under GRIM_GPU_TEST=1:
//!
//! `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --release \
//!    --test inkling2_mtp_committed_rows -- --ignored --nocapture`

use grim_core::model::CausalLm;
use grim_models_transformer::inkling2_loop::{
    committed_context_rows, Inkling2Loop, INKLING2_DFLARE_COMMITTED_ROWS,
};
use grim_models_transformer::{Inkling2LoopConfig, MtpDepthProvider};
use grim_nn::WeightSource;
use grim_tensor::{Device, Shape, Tensor};

#[test]
fn committed_rows_are_the_session_delta() {
    // The normal re-draft: base + 1 + accepted rows since the window base.
    assert_eq!(committed_context_rows(21, 20, 8), 1);
    assert_eq!(committed_context_rows(23, 20, 8), 3);
    // The prefill window: every row of the prompt is committed.
    assert_eq!(committed_context_rows(20, 0, 20), 20);
    // Never more than the tap window.
    assert_eq!(committed_context_rows(40, 20, 8), 8);
    // Never zero: saturating behind the base still drafts from the base row.
    assert_eq!(committed_context_rows(19, 20, 8), 1);
    assert_eq!(committed_context_rows(0, 0, 8), 1);
    // Degenerate window.
    assert_eq!(committed_context_rows(5, 0, 0), 1);
}

fn load_model(device: Device) -> std::result::Result<Inkling2Loop, Box<dyn std::error::Error>> {
    let model_dir = std::path::Path::new("/drive/bigfast/grim/models/Inkling2mini");
    let grim_path = model_dir.join("Inkling-2-Mini-GSQ-RCO.grim");
    let provider = grim_format::GrimProvider::open(grim_path.to_str().unwrap())?;
    let ws = WeightSource::root(&provider, device.clone());
    let raw = std::fs::read_to_string(model_dir.join("config.json"))?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let cfg = Inkling2LoopConfig::from_hf(&v);
    Ok(Inkling2Loop::load(device, &ws, cfg)?)
}

fn ids_tensor(ids: &[u32]) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        ids.iter().map(|&i| i as f32).collect(),
        Shape::new(vec![ids.len()]),
    )
}

fn pos_tensor(start: usize, n: usize) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        (start..start + n).map(|i| i as f32).collect(),
        Shape::new(vec![n]),
    )
}

#[test]
#[ignore]
fn drafter_row_count_follows_the_session_not_last_accepted()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
        eprintln!("[skipped: set GRIM_GPU_TEST=1]");
        return Ok(());
    }
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    let device = Device::Rocm(0);
    let model = load_model(device)?;
    if MtpDepthProvider::mtp_depth(&model) == 0 {
        eprintln!("[skipped: checkpoint has no MTP head]");
        return Ok(());
    }

    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884,
    ];
    let ctx_seq = prompt.len();
    let mut session = model.new_session();
    let base_logits = CausalLm::forward(
        &model,
        session.as_mut(),
        &ids_tensor(&prompt),
        &pos_tensor(0, ctx_seq),
        &[],
    )?;

    // Prefill: base_pos = 0, window = the whole prompt, frontier = ctx_seq.
    let first = model.predict_mtp_tokens_after_forward(session.as_mut(), &base_logits)?;
    if first.is_empty() {
        eprintln!("[skipped: drafter produced no rows]");
        return Ok(());
    }
    assert_eq!(
        INKLING2_DFLARE_COMMITTED_ROWS.load(std::sync::atomic::Ordering::Relaxed),
        ctx_seq,
        "prefill must commit the whole prompt window"
    );

    // `last_accepted_tokens` must not move the row count: it is EMITTED, not
    // accepted, and stale on the reject path (X4).
    for stale in [0usize, 9] {
        session.set_last_accepted_tokens(stale);
        let again = model.predict_mtp_tokens_after_forward(session.as_mut(), &base_logits)?;
        assert_eq!(
            INKLING2_DFLARE_COMMITTED_ROWS.load(std::sync::atomic::Ordering::Relaxed),
            ctx_seq,
            "last_accepted_tokens={stale} changed the committed rows"
        );
        assert_eq!(again, first, "last_accepted_tokens={stale} changed the draft");
    }

    // Forced reject: the wrapper rewinds to base + 1 (one accepted row). The
    // tap must follow the frontier.
    session.set_pos(ctx_seq - 2);
    session.set_last_accepted_tokens(9);
    let _ = model.predict_mtp_tokens_after_forward(session.as_mut(), &base_logits)?;
    assert_eq!(
        INKLING2_DFLARE_COMMITTED_ROWS.load(std::sync::atomic::Ordering::Relaxed),
        ctx_seq - 2,
        "re-draft after a reject must commit only the rows the session kept"
    );
    Ok(())
}
