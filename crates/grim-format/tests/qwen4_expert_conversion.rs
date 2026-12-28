//! Task 5: Qwen4 MoE expert tensors can be pinned to GhostRaven-supported
//! `.grim` formats (`Q3_K` / `IQ4_NL`) via `--qwen4-expert-format`.
//!
//! The fixture is a tiny synthetic Qwen4 GGUF (2 layers / 2 experts) with the
//! real `qwen4exp` config metadata keys, so this test exercises the full
//! oxidizer conversion path on CPU without a checkpoint or GPU.

use std::path::{Path, PathBuf};

use grim_format::gguf::{GGUF_MAGIC, GGUF_VERSION, GgufDType, GgufValue};
use grim_format::tprov::GrimProvider;
use grim_tensor::dtype::{KQuantScheme, Storage};
use grim_tensor::provider::TensorProvider;

fn push_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_tiny_qwen4_gguf(dir: &Path, layers: u32, experts: u32, k: u64) -> PathBuf {
    let path = dir.join("qwen4_tiny.gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());

    let mut meta: Vec<(String, GgufValue)> = vec![
        ("general.architecture".into(), GgufValue::String("qwen4exp".into())),
        ("general.name".into(), GgufValue::String("qwen4-tiny-synthetic".into())),
        ("qwen4exp.embedding_length".into(), GgufValue::Uint32(256)),
        ("qwen4exp.block_count".into(), GgufValue::Uint32(layers)),
        ("qwen4exp.expert_count".into(), GgufValue::Uint32(experts)),
        ("qwen4exp.expert_used_count".into(), GgufValue::Uint32(1)),
        ("qwen4exp.expert_feed_forward_length".into(), GgufValue::Uint32(128)),
        ("qwen4exp.attention.head_count".into(), GgufValue::Uint32(4)),
        ("qwen4exp.attention.head_count_kv".into(), GgufValue::Uint32(1)),
        ("qwen4exp.attention.key_length".into(), GgufValue::Uint32(64)),
        ("qwen4exp.attention.value_length".into(), GgufValue::Uint32(64)),
        ("qwen4exp.context_length".into(), GgufValue::Uint32(4096)),
    ];
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for l in 0..layers {
        for leaf in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            // GGUF dims are fastest-first: [k, n].
            let n = 32u64;
            let vals: Vec<f32> = (0..(k * n))
                .map(|i| ((i * 37) % 101) as f32 * 0.001 - 0.05)
                .collect();
            tensors.push((format!("blk.{l}.{leaf}"), vec![k, n], vals));
        }
    }
    tensors.sort_by(|a, b| a.0.cmp(&b.0));

    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (key, val) in &meta {
        push_string(&mut buf, key);
        match val {
            GgufValue::Uint32(v) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufValue::String(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_string(&mut buf, s);
            }
            other => panic!("unsupported metadata value: {other:?}"),
        }
    }

    let mut rel_off: u64 = 0;
    for (name, dims, vals) in &tensors {
        push_string(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(GgufDType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
        rel_off = (rel_off + (vals.len() as u64) * 4).div_ceil(32) * 32;
    }

    let pad = (buf.len().div_ceil(32) * 32) - buf.len();
    buf.resize(buf.len() + pad, 0);
    for (_name, _dims, vals) in &tensors {
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let nbytes = (vals.len() as u64) * 4;
        let tpad = (nbytes.div_ceil(32) * 32 - nbytes) as usize;
        buf.resize(buf.len() + tpad, 0);
    }

    std::fs::write(&path, buf).unwrap();
    path
}

/// Read the native `.grim` metadata JSON (magic | u64 meta_len | u32 num_tensors | JSON).
fn read_grim_meta_json(path: &Path) -> serde_json::Value {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..5], b"GRIM\x01", "output must be a .grim v1 file");
    let meta_len = u64::from_le_bytes(bytes[5..13].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[17..17 + meta_len]).unwrap()
}

fn tensor_dtype(meta: &serde_json::Value, name: &str) -> Option<u64> {
    meta.get("quant_overrides")
        .and_then(|v| v.as_array())
        .and_then(|entries| {
            entries
                .iter()
                .find(|o| o.get("tensor_name").and_then(|v| v.as_str()) == Some(name))
        })
        .and_then(|o| o.get("override_dtype").and_then(|v| v.as_u64()))
}

#[test]
fn qwen4_convert_can_pin_expert_format() {
    let dir = tempfile::tempdir().unwrap();
    let input = write_tiny_qwen4_gguf(dir.path(), 2, 2, 256);
    let out = dir.path().join("qwen4.grim");
    let rc = grim_cli::oxidizer::cmd_oxidizer_convert_for_test(
        input.to_str().unwrap(),
        out.to_str().unwrap(),
        "q3k",
        true,
    );
    assert!(rc.is_ok(), "{rc:?}");
    let f = read_grim_meta_json(&out);
    for name in [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
    ] {
        assert_eq!(tensor_dtype(&f, name), Some(GgufDType::Q3K.tag() as u64), "{name}");
    }
    // The declared dtype must describe the actual packed payload.
    let gp = GrimProvider::open(out.to_str().unwrap()).unwrap();
    let raw = gp.get("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(raw.dtype.storage, Storage::KQuant(KQuantScheme::Q3K));
    assert_eq!(grim_quant::dequant_q3k(&raw.bytes, 256 * 32).unwrap().len(), 256 * 32);
    // Source config metadata must survive unchanged for from_qwen4exp_metadata.
    let gguf_meta = f.get("_gguf_metadata").expect("embedded GGUF metadata");
    assert_eq!(
        gguf_meta.get("qwen4exp.block_count").and_then(|v| v.as_u64()),
        Some(2)
    );
    assert_eq!(
        gguf_meta.get("qwen4exp.expert_count").and_then(|v| v.as_u64()),
        Some(2)
    );
    assert_eq!(
        gguf_meta
            .get("qwen4exp.expert_feed_forward_length")
            .and_then(|v| v.as_u64()),
        Some(128)
    );
}

#[test]
fn qwen4_convert_can_pin_iq4nl_expert_format() {
    let dir = tempfile::tempdir().unwrap();
    // k=128 (32-aligned, not 256-aligned) routes the 4.5-bpw tier to IQ4_NL.
    let input = write_tiny_qwen4_gguf(dir.path(), 2, 2, 128);
    let out = dir.path().join("qwen4_iq4nl.grim");
    let rc = grim_cli::oxidizer::cmd_oxidizer_convert_for_test(
        input.to_str().unwrap(),
        out.to_str().unwrap(),
        "iq4nl",
        true,
    );
    assert!(rc.is_ok(), "{rc:?}");
    let f = read_grim_meta_json(&out);
    for name in [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ] {
        assert_eq!(
            tensor_dtype(&f, name),
            Some(GgufDType::IQ4_NL.tag() as u64),
            "{name}"
        );
    }
    let gp = GrimProvider::open(out.to_str().unwrap()).unwrap();
    let raw = gp.get("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(raw.dtype.storage, Storage::KQuant(KQuantScheme::IQ4NL));
    assert_eq!(
        grim_quant::dequant_iq4nl(&raw.bytes, 128 * 32).unwrap().len(),
        128 * 32
    );
}

#[test]
fn qwen4_convert_can_pin_iq4nl_with_k_32() {
    // IQ4_NL has block 32: k=32 must be honored, not excluded by a 64-min check.
    let dir = tempfile::tempdir().unwrap();
    let input = write_tiny_qwen4_gguf(dir.path(), 1, 2, 32);
    let out = dir.path().join("qwen4_iq4nl_k32.grim");
    let rc = grim_cli::oxidizer::cmd_oxidizer_convert_for_test(
        input.to_str().unwrap(),
        out.to_str().unwrap(),
        "iq4nl",
        true,
    );
    assert!(rc.is_ok(), "{rc:?}");
    let f = read_grim_meta_json(&out);
    assert_eq!(
        tensor_dtype(&f, "blk.0.ffn_gate_exps.weight"),
        Some(GgufDType::IQ4_NL.tag() as u64)
    );
    let gp = GrimProvider::open(out.to_str().unwrap()).unwrap();
    let raw = gp.get("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(raw.dtype.storage, Storage::KQuant(KQuantScheme::IQ4NL));
    assert_eq!(grim_quant::dequant_iq4nl(&raw.bytes, 32 * 32).unwrap().len(), 32 * 32);
}

#[test]
fn qwen4_convert_rejects_misaligned_pinned_q3k() {
    // k=128 is IQ4_NL-aligned but not Q3_K-aligned (block 256): the pin must
    // fail loudly instead of falling through to the RCO tier.
    let dir = tempfile::tempdir().unwrap();
    let input = write_tiny_qwen4_gguf(dir.path(), 1, 2, 128);
    let out = dir.path().join("qwen4_misaligned_q3k.grim");
    let err = grim_cli::oxidizer::cmd_oxidizer_convert_for_test(
        input.to_str().unwrap(),
        out.to_str().unwrap(),
        "q3k",
        true,
    )
    .expect_err("misaligned pinned Q3K tensor must fail conversion");
    // Parallel packing may report any of the three pinned expert tensors first.
    assert!(
        [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight"
        ]
        .iter()
        .any(|n| err.contains(n)),
        "{err}"
    );
    assert!(err.contains("Q3K"), "{err}");
    assert!(err.contains("k=128"), "{err}");
    assert!(err.contains("[32, 128]"), "{err}");
    assert!(!out.exists(), "failed conversion must not write a .grim file");
}

#[test]
fn qwen4_convert_rejects_misaligned_pinned_iq4nl() {
    let dir = tempfile::tempdir().unwrap();
    let input = write_tiny_qwen4_gguf(dir.path(), 1, 2, 48);
    let out = dir.path().join("qwen4_misaligned_iq4nl.grim");
    let err = grim_cli::oxidizer::cmd_oxidizer_convert_for_test(
        input.to_str().unwrap(),
        out.to_str().unwrap(),
        "iq4nl",
        true,
    )
    .expect_err("misaligned pinned IQ4_NL tensor must fail conversion");
    assert!(
        [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight"
        ]
        .iter()
        .any(|n| err.contains(n)),
        "{err}"
    );
    assert!(err.contains("IQ4_NL"), "{err}");
    assert!(err.contains("k=48"), "{err}");
    assert!(!out.exists(), "failed conversion must not write a .grim file");
}

#[test]
fn qwen4_expert_overrides_cover_all_41_layers_including_mtp() {
    let names: Vec<String> = (0..=40u32)
        .flat_map(|l| {
            [
                format!("blk.{l}.ffn_gate_exps.weight"),
                format!("blk.{l}.ffn_up_exps.weight"),
                format!("blk.{l}.ffn_down_exps.weight"),
            ]
        })
        .chain(std::iter::once("blk.0.attn_q.weight".to_string()))
        .collect();
    let overrides = grim_cli::oxidizer::qwen4_expert_overrides(
        &names,
        grim_cli::oxidizer::Qwen4ExpertFormat::Iq4Nl,
    );
    assert_eq!(overrides.len(), 41 * 3);
    assert!(overrides.iter().all(|o| o.override_dtype == GgufDType::IQ4_NL));
    assert_eq!(overrides[0].tensor_name, "blk.0.ffn_gate_exps.weight");
    assert_eq!(overrides[39 * 3].tensor_name, "blk.39.ffn_gate_exps.weight");
    assert_eq!(overrides[40 * 3].tensor_name, "blk.40.ffn_gate_exps.weight");
    assert!(!overrides.iter().any(|o| o.tensor_name == "blk.0.attn_q.weight"));
}
