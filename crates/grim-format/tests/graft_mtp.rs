//! Tests for openset P2.1 MTP sidecar grafting (`plan_mtp_graft` + `atomic_stage_write`).

use grim_format::graft_mtp::{GraftHeaderMeta, atomic_stage_write, plan_mtp_graft};

#[test]
fn graft_selects_only_next_layer_tensors_and_rejects_mismatches() {
    let base = GraftHeaderMeta {
        architecture: "qwen3".into(),
        embedding_length: 4096,
        block_count: 64,
        tensor_names: vec!["token_embd.weight".into(), "blk.63.attn_q.weight".into()],
    };
    let side = GraftHeaderMeta {
        architecture: "qwen3".into(),
        embedding_length: 4096,
        block_count: 65,
        tensor_names: vec![
            "token_embd.weight".into(), // must NOT be grafted
            "output.weight".into(),     // must NOT be grafted
            "blk.64.attn_q.weight".into(),
            "blk.64.ffn_gate.weight".into(),
        ],
    };
    let plan = plan_mtp_graft(&base, &side).expect("valid graft");
    assert_eq!(plan.new_block_count, 65);
    assert_eq!(plan.nextn_predict_layers, 1);
    assert_eq!(
        plan.grafted_tensors,
        vec!["blk.64.attn_q.weight", "blk.64.ffn_gate.weight"]
    );

    // Mismatched arch / embedding_length / missing blk.64.* must error.
    let mut bad_arch = side.clone();
    bad_arch.architecture = "llama".into();
    assert!(plan_mtp_graft(&base, &bad_arch).is_err());

    let mut bad_dim = side.clone();
    bad_dim.embedding_length = 2048;
    assert!(plan_mtp_graft(&base, &bad_dim).is_err());

    let mut no_blk = side.clone();
    no_blk.tensor_names = vec!["token_embd.weight".into()];
    assert!(plan_mtp_graft(&base, &no_blk).is_err());
}

#[test]
fn atomic_stage_write_replaces_target_cleanly() {
    let out = std::env::temp_dir().join(format!("grim_graft_test_{}.gguf", std::process::id()));
    atomic_stage_write(&out, b"v1").expect("stage v1");
    assert_eq!(std::fs::read(&out).expect("read v1"), b"v1");
    atomic_stage_write(&out, b"v2-updated").expect("stage v2");
    assert_eq!(std::fs::read(&out).expect("read v2"), b"v2-updated");
    let _ = std::fs::remove_file(&out);
}
