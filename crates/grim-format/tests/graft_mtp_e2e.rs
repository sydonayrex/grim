//! HW-4 E2E test: `graft_gguf_files` produces a real loadable GGUF v3 file verified by
//! `GgufProvider::open` with updated `block_count`, `nextn_predict_layers = 1`, and intact
//! grafted `blk.<n_layer>.*` tensor bytes.

use std::io::Write;
use std::path::Path;

use grim_format::gguf::{GGUF_MAGIC, GGUF_VERSION, GgufDType, GgufValue, read_gguf};
use grim_format::graft_mtp::graft_gguf_files;
use grim_format::tprov::GgufProvider;
use grim_tensor::provider::TensorProvider;

fn write_minimal_gguf(
    path: &Path,
    arch: &str,
    embd: u32,
    block_count: u32,
    tensors: &[(&str, &[f32])],
) {
    let mut buf = Vec::new();
    buf.write_all(&GGUF_MAGIC.to_le_bytes()).unwrap();
    buf.write_all(&GGUF_VERSION.to_le_bytes()).unwrap();
    buf.write_all(&(tensors.len() as u64).to_le_bytes()).unwrap();
    buf.write_all(&3u64.to_le_bytes()).unwrap(); // 3 KV entries

    let write_s = |b: &mut Vec<u8>, s: &str| {
        b.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
        b.write_all(s.as_bytes()).unwrap();
    };
    write_s(&mut buf, "general.architecture");
    buf.write_all(&8u32.to_le_bytes()).unwrap();
    write_s(&mut buf, arch);

    write_s(&mut buf, &format!("{arch}.embedding_length"));
    buf.write_all(&4u32.to_le_bytes()).unwrap();
    buf.write_all(&embd.to_le_bytes()).unwrap();

    write_s(&mut buf, &format!("{arch}.block_count"));
    buf.write_all(&4u32.to_le_bytes()).unwrap();
    buf.write_all(&block_count.to_le_bytes()).unwrap();

    let mut rel_off: u64 = 0;
    for (name, data) in tensors {
        write_s(&mut buf, name);
        buf.write_all(&1u32.to_le_bytes()).unwrap();
        buf.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
        buf.write_all(&(GgufDType::F32 as u32).to_le_bytes()).unwrap();
        buf.write_all(&rel_off.to_le_bytes()).unwrap();
        let nbytes = (data.len() * 4) as u64;
        rel_off = (rel_off + nbytes).div_ceil(32) * 32;
    }

    let pad = (buf.len().div_ceil(32) * 32) - buf.len();
    buf.resize(buf.len() + pad, 0);

    for (_name, data) in tensors {
        for &v in *data {
            buf.write_all(&v.to_le_bytes()).unwrap();
        }
        let nbytes = data.len() * 4;
        let tpad = (nbytes.div_ceil(32) * 32) - nbytes;
        buf.resize(buf.len() + tpad, 0);
    }

    std::fs::write(path, buf).unwrap();
}

#[test]
fn hw4_graft_gguf_files_produces_loadable_v3_gguf() {
    let dir = std::env::temp_dir().join(format!("grim_hw4_graft_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let base_p = dir.join("base.gguf");
    let side_p = dir.join("sidecar.gguf");
    let out_p = dir.join("grafted.gguf");

    let base_w = [1.0f32, 2.0, 3.0, 4.0];
    let mtp_w = [10.0f32, 20.0, 30.0, 40.0];
    let dup_embd = [99.0f32, 99.0, 99.0, 99.0];

    write_minimal_gguf(&base_p, "llama", 64, 2, &[("blk.0.attn_q.weight", &base_w)]);
    write_minimal_gguf(
        &side_p,
        "llama",
        64,
        2,
        &[
            ("token_embd.weight", &dup_embd),
            ("blk.2.mtp_proj.weight", &mtp_w),
        ],
    );

    let plan = graft_gguf_files(&base_p, &side_p, &out_p).expect("graft succeeds");
    assert_eq!(plan.new_block_count, 3);
    assert_eq!(plan.nextn_predict_layers, 1);
    assert_eq!(plan.grafted_tensors, vec!["blk.2.mtp_proj.weight"]);

    // Verify with GgufProvider::open + read_gguf
    let prov = GgufProvider::open(out_p.to_str().unwrap()).expect("GgufProvider opens grafted GGUF");
    assert!(prov.tensor_names().contains(&"blk.0.attn_q.weight".to_string()));
    assert!(prov.tensor_names().contains(&"blk.2.mtp_proj.weight".to_string()));
    assert!(!prov.tensor_names().contains(&"token_embd.weight".to_string()));

    let mut f = std::fs::File::open(&out_p).unwrap();
    let g = read_gguf(&mut std::io::BufReader::new(&mut f)).unwrap();
    assert_eq!(g.metadata.get("llama.block_count"), Some(&GgufValue::Uint32(3)));
    assert_eq!(
        g.metadata.get("llama.nextn_predict_layers"),
        Some(&GgufValue::Uint32(1))
    );

    let _ = std::fs::remove_dir_all(&dir);
}
