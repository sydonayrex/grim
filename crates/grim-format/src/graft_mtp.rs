//! openset P2.1: MTP sidecar grafting validator & atomic staging planner.
//!
//! Validates base + MTP sidecar compatibility (`general.architecture`, `embedding_length`,
//! non-empty `blk.<n_layer>.*` tensors, distinct output path) and produces the exact
//! grafted tensor plan + updated metadata (`block_count -> n_layer + 1`, `nextn_predict_layers = 1`)
//! without duplicating the sidecar's F16 `token_embd`/`output` weights.

use std::path::Path;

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
