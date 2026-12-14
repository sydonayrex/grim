//! `GRIM_FLASH_MTP` wires the Qwen4 MTP draft provider into the engine.
//!
//! The provider owns the trunk and implements `CausalLm + MtpDepthProvider`,
//! which is what the speculative adapter in `run.rs` requires.

use std::path::Path;

use grim_engine::model_loader::load_model_from_gguf;
use grim_tensor::Device;

const MAIN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
);

#[test]
fn flash_mtp_flag_yields_the_qwen4_draft_provider() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    // This test binary holds a single test, so the process-wide environment is
    // safe to set here.
    unsafe { std::env::set_var("GRIM_FLASH_MTP", "1") };
    let model = load_model_from_gguf(MAIN, Device::Cpu);
    unsafe { std::env::remove_var("GRIM_FLASH_MTP") };
    let model = model.expect("the checkpoint loads with the draft enabled");
    let draft = model
        .as_any()
        .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>();
    assert!(
        draft.is_some(),
        "GRIM_FLASH_MTP must produce the Qwen4 draft provider, got a plain trunk"
    );
    assert_eq!(
        grim_models_transformer::MtpDepthProvider::mtp_depth(draft.unwrap()),
        1
    );
}
