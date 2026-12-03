//! openset P2.1: MTP sidecar grafting validator & atomic staging planner.
//!
//! Validates base + MTP sidecar compatibility (`general.architecture`, `embedding_length`,
//! non-empty `blk.<n_layer>.*` tensors, distinct output path) and produces the exact
//! grafted tensor plan + updated metadata (`block_count -> n_layer + 1`, `nextn_predict_layers = 1`)
//! without duplicating the sidecar's F16 `token_embd`/`output` weights.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::gguf::{GGUF_MAGIC, GGUF_VERSION, GgufFile, GgufTensorInfo, GgufValue, read_gguf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraftHeaderMeta {
    pub architecture: String,
    pub embedding_length: u32,
    pub block_count: u32,
    pub tensor_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraftPlan {
    pub new_block_count: u32,
    pub nextn_predict_layers: u32,
    pub grafted_tensors: Vec<String>,
}

/// Validate base & sidecar compatibility and compute the exact grafted tensor list.
pub fn plan_mtp_graft(base: &GraftHeaderMeta, sidecar: &GraftHeaderMeta) -> Result<GraftPlan, String> {
    if base.architecture != sidecar.architecture {
        return Err(format!(
            "sidecar architecture '{}' does not match base '{}'",
            sidecar.architecture, base.architecture
        ));
    }
    if base.embedding_length != sidecar.embedding_length {
        return Err(format!(
            "sidecar embedding_length {} does not match base {}",
            sidecar.embedding_length, base.embedding_length
        ));
    }
    let prefix = format!("blk.{}.", base.block_count);
    let grafted_tensors: Vec<String> = sidecar
        .tensor_names
        .iter()
        .filter(|name| name.starts_with(&prefix))
        .cloned()
        .collect();
    if grafted_tensors.is_empty() {
        return Err(format!("sidecar has no '{prefix}*' tensors"));
    }
    Ok(GraftPlan {
        new_block_count: base
            .block_count
            .checked_add(1)
            .ok_or_else(|| "block_count overflow".to_string())?,
        nextn_predict_layers: 1,
        grafted_tensors,
    })
}

/// Atomically stage `payload` in a sibling temp file on the same filesystem and rename to `out`.
pub fn atomic_stage_write(out: &Path, payload: &[u8]) -> std::io::Result<()> {
    let parent = out.parent().unwrap_or_else(|| Path::new("."));
    let fname = out
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("graft.gguf");
    let tmp = parent.join(format!(".{fname}.tmp.{}", std::process::id()));
    std::fs::write(&tmp, payload)?;
    std::fs::rename(&tmp, out)?;
    Ok(())
}

fn gguf_val_tag(val: &GgufValue) -> u32 {
    match val {
        GgufValue::Uint8(_) => 0,
        GgufValue::Int8(_) => 1,
        GgufValue::Uint16(_) => 2,
        GgufValue::Int16(_) => 3,
        GgufValue::Uint32(_) => 4,
        GgufValue::Int32(_) => 5,
        GgufValue::Float32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::Uint64(_) => 10,
        GgufValue::Int64(_) => 11,
        GgufValue::Float64(_) => 12,
    }
}

fn write_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)
}

fn write_val_raw<W: Write>(w: &mut W, val: &GgufValue) -> std::io::Result<()> {
    match val {
        GgufValue::Uint8(v) => w.write_all(&[*v]),
        GgufValue::Int8(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Uint16(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Int16(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Uint32(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Int32(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Float32(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Bool(v) => w.write_all(&[u8::from(*v)]),
        GgufValue::String(s) => write_str(w, s),
        GgufValue::Array(arr) => {
            if arr.is_empty() {
                w.write_all(&8u32.to_le_bytes())?;
                w.write_all(&0u64.to_le_bytes())
            } else {
                w.write_all(&gguf_val_tag(&arr[0]).to_le_bytes())?;
                w.write_all(&(arr.len() as u64).to_le_bytes())?;
                for item in arr {
                    write_val_raw(w, item)?;
                }
                Ok(())
            }
        }
        GgufValue::Uint64(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Int64(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Float64(v) => w.write_all(&v.to_le_bytes()),
    }
}

fn write_val<W: Write>(w: &mut W, val: &GgufValue) -> std::io::Result<()> {
    w.write_all(&gguf_val_tag(val).to_le_bytes())?;
    write_val_raw(w, val)
}

fn meta_u32(g: &GgufFile, key: &str) -> Option<u32> {
    match g.metadata.get(key)? {
        GgufValue::Uint32(v) => Some(*v),
        GgufValue::Int32(v) if *v >= 0 => Some(*v as u32),
        GgufValue::Uint64(v) => u32::try_from(*v).ok(),
        _ => None,
    }
}

fn extract_meta(g: &GgufFile) -> Result<GraftHeaderMeta, String> {
    let architecture = match g.metadata.get("general.architecture") {
        Some(GgufValue::String(s)) => s.clone(),
        _ => return Err("missing general.architecture metadata".to_string()),
    };
    let embedding_length = meta_u32(g, &format!("{architecture}.embedding_length"))
        .ok_or_else(|| format!("missing {architecture}.embedding_length"))?;
    let block_count = meta_u32(g, &format!("{architecture}.block_count"))
        .ok_or_else(|| format!("missing {architecture}.block_count"))?;
    let tensor_names = g.tensors.iter().map(|t| t.name.clone()).collect();
    Ok(GraftHeaderMeta {
        architecture,
        embedding_length,
        block_count,
        tensor_names,
    })
}

fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

/// HW-4: Graft MTP sidecar `blk.<n_layer>.*` tensors onto `base_path` and atomically write a
/// loadable GGUF v3 file to `out_path` with updated `block_count` and `nextn_predict_layers = 1`.
pub fn graft_gguf_files(
    base_path: &Path,
    sidecar_path: &Path,
    out_path: &Path,
) -> Result<GraftPlan, String> {
    if out_path == base_path || out_path == sidecar_path {
        return Err("output path must be distinct from base and sidecar paths".to_string());
    }
    let mut base_f = File::open(base_path).map_err(|e| format!("open base: {e}"))?;
    let base = read_gguf(&mut BufReader::new(&mut base_f)).map_err(|e| format!("read base: {e}"))?;
    let mut side_f = File::open(sidecar_path).map_err(|e| format!("open sidecar: {e}"))?;
    let side =
        read_gguf(&mut BufReader::new(&mut side_f)).map_err(|e| format!("read sidecar: {e}"))?;

    let base_meta = extract_meta(&base)?;
    let side_meta = extract_meta(&side)?;
    let plan = plan_mtp_graft(&base_meta, &side_meta)?;

    let mut merged_meta = base.metadata.clone();
    let arch = &base_meta.architecture;
    merged_meta.insert(
        format!("{arch}.block_count"),
        GgufValue::Uint32(plan.new_block_count),
    );
    merged_meta.insert(
        format!("{arch}.nextn_predict_layers"),
        GgufValue::Uint32(plan.nextn_predict_layers),
    );

    let grafted_set: std::collections::HashSet<&str> =
        plan.grafted_tensors.iter().map(String::as_str).collect();
    let mut entries: Vec<(&GgufTensorInfo, bool)> = base.tensors.iter().map(|t| (t, false)).collect();
    for t in &side.tensors {
        if grafted_set.contains(t.name.as_str()) {
            entries.push((t, true));
        }
    }

    let alignment: u64 = 32;
    let mut buf: Vec<u8> = Vec::new();
    buf.write_all(&GGUF_MAGIC.to_le_bytes()).unwrap();
    buf.write_all(&GGUF_VERSION.to_le_bytes()).unwrap();
    buf.write_all(&(entries.len() as u64).to_le_bytes()).unwrap();
    buf.write_all(&(merged_meta.len() as u64).to_le_bytes()).unwrap();

    let mut meta_keys: Vec<&String> = merged_meta.keys().collect();
    meta_keys.sort();
    for k in meta_keys {
        write_str(&mut buf, k).map_err(|e| e.to_string())?;
        write_val(&mut buf, &merged_meta[k]).map_err(|e| e.to_string())?;
    }

    let mut rel_offset: u64 = 0;
    let mut plan_offsets: Vec<(u64, u64, bool, u64)> = Vec::with_capacity(entries.len());
    for (t, from_sidecar) in &entries {
        write_str(&mut buf, &t.name).map_err(|e| e.to_string())?;
        buf.write_all(&(t.dims.len() as u32).to_le_bytes()).unwrap();
        for &d in &t.dims {
            buf.write_all(&(d as u64).to_le_bytes()).unwrap();
        }
        buf.write_all(&(t.dtype as u32).to_le_bytes()).unwrap();
        buf.write_all(&rel_offset.to_le_bytes()).unwrap();
        let nbytes = t.size_bytes as u64;
        let src_off = if *from_sidecar {
            side.data_start + t.offset
        } else {
            base.data_start + t.offset
        };
        plan_offsets.push((src_off, nbytes, *from_sidecar, rel_offset));
        rel_offset = align_up(rel_offset + nbytes, alignment);
    }

    let pad = align_up(buf.len() as u64, alignment) as usize - buf.len();
    buf.resize(buf.len() + pad, 0);

    let data_base = buf.len();
    for (src_off, nbytes, from_sidecar, dst_rel) in plan_offsets {
        let target_len = data_base + dst_rel as usize;
        if buf.len() < target_len {
            buf.resize(target_len, 0);
        }
        let f = if from_sidecar { &mut side_f } else { &mut base_f };
        f.seek(SeekFrom::Start(src_off))
            .map_err(|e| format!("seek tensor: {e}"))?;
        let start = buf.len();
        buf.resize(start + nbytes as usize, 0);
        f.read_exact(&mut buf[start..])
            .map_err(|e| format!("read tensor bytes: {e}"))?;
    }

    atomic_stage_write(out_path, &buf).map_err(|e| format!("stage write: {e}"))?;
    Ok(plan)
}
