//! Multi-schema `.safetensors` + `.json` loop adapter loader.
//!
//! Normalizes `loopedqwen` (`v1..v4.1`), `alesha_v3`, and `looped-qwen4-exp-v1` into a single
//! `LoadedLoopAdapter` with `1.0`-centered `GroupedRmsNorm` weights and pre-folded per-pass slots.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use grim_core::error::{Error, Result};
use grim_format::safetensors::{SafetensorInfo, read_safetensor_bytes, read_safetensors_header};
use grim_tensor::Device;

use crate::config::{LoopConfig, LoopOverrides, LoopSchema, clamp_pass_slot};
use crate::lora::{LayerLoraBank, LoopLoraTarget, PreFoldedLoraSlice};
use crate::math::{DEFAULT_RMS_EPS, GroupedRmsNorm, PreFoldedCrossPassMixer, PreFoldedWorkspaceEntry};

/// Fully pre-folded loop adapter ready for inference (and optional GPU device binding).
#[derive(Debug, Clone)]
pub struct LoadedLoopAdapter {
    pub cfg: LoopConfig,
    /// `entries[p_idx]` for extra pass `p = p_idx + 1` (`len = max(0, T - 1)`).
    pub entries: Vec<PreFoldedWorkspaceEntry>,
    /// `mixers[p_idx][phys_layer_id]` for extra pass `p = p_idx + 1`.
    pub mixers: Vec<HashMap<usize, PreFoldedCrossPassMixer>>,
    /// `core_loras[p_idx][phys_layer_id]` for extra pass `p = p_idx + 1` (or `p_idx = 0` for `control_t1`).
    pub core_loras: Vec<HashMap<usize, LayerLoraBank>>,
    /// `coda_loras[phys_layer_id]` for `core_end .. core_end + coda_lora_layers`.
    pub coda_loras: HashMap<usize, LayerLoraBank>,
}

impl LoadedLoopAdapter {
    /// Apply optional per-`(phys_layer, target)` output-row permutations (e.g. `Qwen35`'s `attn_q_perm`)
    /// and upload every LoRA slice onto its owning layer's `Device`.
    pub fn bind_to_devices<F>(&mut self, layer_devices: &[Device], row_perm: F) -> Result<()>
    where
        F: Fn(usize, LoopLoraTarget) -> Option<Vec<usize>>,
    {
        for pass_map in &mut self.core_loras {
            for (&lid, bank) in pass_map.iter_mut() {
                for (&target, slice) in bank.slices.iter_mut() {
                    if let Some(perm) = row_perm(lid, target) {
                        slice.permute_output_rows(&perm)?;
                    }
                }
                if let Some(dev) = layer_devices.get(lid) {
                    bank.move_to_device(dev)?;
                }
            }
        }
        for (&lid, bank) in &mut self.coda_loras {
            for (&target, slice) in bank.slices.iter_mut() {
                if let Some(perm) = row_perm(lid, target) {
                    slice.permute_output_rows(&perm)?;
                }
            }
            if let Some(dev) = layer_devices.get(lid) {
                bank.move_to_device(dev)?;
            }
        }
        Ok(())
    }
}

fn decode_f32(info: &SafetensorInfo, bytes: &[u8]) -> Result<Vec<f32>> {
    match info.dtype_tag.as_str() {
        "F32" => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(bytes
            .chunks_exact(2)
            .map(|c| {
                let bits = (u32::from(u16::from_le_bytes([c[0], c[1]]))) << 16;
                f32::from_bits(bits)
            })
            .collect()),
        "F16" => Ok(bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(Error::Backend(format!(
            "grim-loops loader: unsupported safetensors dtype '{other}' for '{}'",
            info.name
        ))),
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Read a loop sidecar from a `.grim` v2 file: the `LoopConfig` JSON plus
/// every tensor as `(shape, f32 data)`.
pub fn read_loop_sidecar(
    path: &Path,
) -> Result<(serde_json::Value, HashMap<String, (Vec<usize>, Vec<f32>)>)> {
    use grim_format::format_v2::{GrimFileV2, GrimSidecar, sidecar_kind};
    let mut r = File::open(path)
        .map_err(|e| Error::Backend(format!("open {}: {e}", path.display())))?;
    let v2 = GrimFileV2::read(&mut r)
        .map_err(|e| Error::Backend(format!("read {} as .grim v2: {e}", path.display())))?;
    let (_entry, blob) = v2
        .sidecars
        .iter()
        .zip(&v2.sidecar_blobs)
        .find(|(e, _)| e.kind == sidecar_kind::LOOP)
        .ok_or_else(|| {
            Error::Backend(format!("{} has no loop sidecar", path.display()))
        })?;
    let side = GrimSidecar::decode(blob)
        .map_err(|e| Error::Backend(format!("decode loop sidecar: {e}")))?;
    let mut tensors = HashMap::with_capacity(side.tensors.len());
    for t in &side.tensors {
        let start = t.payload_off as usize;
        let len = t.payload_size as usize;
        if start.checked_add(len).map(|e| e > side.payload.len()).unwrap_or(true) {
            return Err(Error::Backend(format!(
                "loop sidecar tensor {} payload out of bounds",
                t.name
            )));
        }
        let data: Vec<f32> = side.payload[start..start + len]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        tensors.insert(
            t.name.clone(),
            (t.shape.iter().map(|d| *d as usize).collect(), data),
        );
    }
    Ok((side.config, tensors))
}

/// Load a loop adapter `.safetensors` file (auto-reading sibling `.json` if present) and apply overrides.
pub fn load_loop_adapter(path: &Path, overrides: &LoopOverrides) -> Result<LoadedLoopAdapter> {
    // A `.grim` file carries the loop adapter as a v2 sidecar.
    if path.extension().and_then(|e| e.to_str()) == Some("grim") {
        let (meta_json, tensors) = read_loop_sidecar(path)?;
        let cfg = LoopConfig::from_metadata_json(&meta_json, overrides);
        return build_adapter_from_tensors(cfg, &tensors);
    }
    let meta_path = path.with_extension("json");
    let meta_json: serde_json::Value = if meta_path.is_file() {
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| Error::Backend(format!("read {}: {e}", meta_path.display())))?;
        serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("parse {}: {e}", meta_path.display())))?
    } else {
        serde_json::json!({})
    };

    let cfg = LoopConfig::from_metadata_json(&meta_json, overrides);

    let file = File::open(path)
        .map_err(|e| Error::Backend(format!("open {}: {e}", path.display())))?;
    let mut reader = BufReader::new(file);
    let (index, _hdr_meta, data_offset) = read_safetensors_header(&mut reader)?;

    let mut tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::with_capacity(index.len());
    for (name, info) in &index {
        let bytes = read_safetensor_bytes(&mut reader, info, data_offset)?;
        let data = decode_f32(info, &bytes)?;
        tensors.insert(name.clone(), (info.dims.clone(), data));
    }

    build_adapter_from_tensors(cfg, &tensors)
}

/// Build a `LoadedLoopAdapter` from an in-memory map of `(shape, f32_data)` tensors.
/// Public for unit tests and golden parity harnesses.
pub fn build_adapter_from_tensors(
    cfg: LoopConfig,
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<LoadedLoopAdapter> {
    let t_eff = cfg.effective_passes();
    let n_extra = t_eff.saturating_sub(1);
    let max_slot = cfg.max_trained_slot();
    let zero_centered_norms = cfg.schema == LoopSchema::LoopedQwen4ExpV1;

    let norm_w = |key: &str| -> Result<Vec<f32>> {
        let (_, v) = tensors
            .get(key)
            .ok_or_else(|| Error::Config(format!("grim-loops: missing tensor '{key}'")))?;
        if zero_centered_norms {
            Ok(v.iter().map(|&x| x + 1.0).collect())
        } else {
            Ok(v.clone())
        }
    };

    let add_pass_gate = |base_key: &str, pass_key: &str, rem_key: &str, p_idx: usize, rem_idx: usize| -> Result<Vec<f32>> {
        let (_, base) = tensors
            .get(base_key)
            .ok_or_else(|| Error::Config(format!("grim-loops: missing tensor '{base_key}'")))?;
        let mut acc = base.clone();
        if cfg.per_pass_conditioning {
            if let (Some((p_dims, p_v)), Some((r_dims, r_v))) = (tensors.get(pass_key), tensors.get(rem_key)) {
                let n_slots = p_dims.first().copied().unwrap_or(0);
                let pi = clamp_pass_slot(p_idx, n_slots, max_slot, cfg.clamp_pass_idx);
                let ri = clamp_pass_slot(rem_idx, r_dims.first().copied().unwrap_or(0), max_slot, cfg.clamp_pass_idx);
                let stride = base.len();
                let p_sl = &p_v[pi * stride..(pi + 1) * stride];
                let r_sl = &r_v[ri * stride..(ri + 1) * stride];
                for i in 0..stride {
                    acc[i] += p_sl[i] + r_sl[i];
                }
            }
        }
        Ok(acc)
    };

    let mut entries = Vec::with_capacity(n_extra);
    let mut mixers = Vec::with_capacity(n_extra);

    if n_extra > 0 {
        let ns_w = norm_w("workspace_entry.norm_s.weight")?;
        let na_w = norm_w("workspace_entry.norm_a.weight")?;
        let (ea_dims, ea_v) = tensors
            .get("workspace_entry.entry_a")
            .ok_or_else(|| Error::Config("grim-loops: missing workspace_entry.entry_a".into()))?;
        let (eb_dims, eb_v) = tensors
            .get("workspace_entry.entry_b")
            .ok_or_else(|| Error::Config("grim-loops: missing workspace_entry.entry_b".into()))?;
        let entry_rank = ea_dims[0];
        let entry_a_t = transpose_2d(ea_v, ea_dims[0], ea_dims[1]);
        let entry_b_t = transpose_2d(eb_v, eb_dims[0], eb_dims[1]);

        for p_idx in 0..n_extra {
            let rem_idx = n_extra - 1 - p_idx;
            let gs = add_pass_gate(
                "workspace_entry.g_state_base",
                "workspace_entry.g_state_pass",
                "workspace_entry.g_state_rem",
                p_idx,
                rem_idx,
            )?;
            let gm = add_pass_gate(
                "workspace_entry.g_mix_base",
                "workspace_entry.g_mix_pass",
                "workspace_entry.g_mix_rem",
                p_idx,
                rem_idx,
            )?;
            entries.push(PreFoldedWorkspaceEntry::new(
                cfg.hc_count,
                cfg.hidden_size,
                entry_rank,
                cfg.s_hat_mode,
                cfg.delta_rms_match,
                GroupedRmsNorm::new(cfg.hc_count, cfg.hidden_size, ns_w.clone(), DEFAULT_RMS_EPS)?,
                GroupedRmsNorm::new(cfg.hc_count, cfg.hidden_size, na_w.clone(), DEFAULT_RMS_EPS)?,
                entry_a_t.clone(),
                entry_b_t.clone(),
                &gs,
                &gm,
            )?);

            let mut pass_mixers = HashMap::new();
            for &lid in &cfg.mixer_layers {
                let offset = lid - cfg.core_start;
                let pfx_v1 = format!("cross_pass_mixers.{lid}.");
                let pfx_cs = format!("core_steps.{offset}.mixer.");
                let pfx = if tensors.contains_key(&format!("{pfx_v1}mix_a")) {
                    pfx_v1
                } else if tensors.contains_key(&format!("{pfx_cs}mix_a")) {
                    pfx_cs
                } else {
                    continue;
                };
                let mn = norm_w(&format!("{pfx}norm.weight"))?;
                let (ma_dims, ma_v) = &tensors[&format!("{pfx}mix_a")];
                let (mb_dims, mb_v) = &tensors[&format!("{pfx}mix_b")];
                let ma_t = transpose_2d(ma_v, ma_dims[0], ma_dims[1]);
                let mb_t = transpose_2d(mb_v, mb_dims[0], mb_dims[1]);
                let g = add_pass_gate(
                    &format!("{pfx}gamma"),
                    &format!("{pfx}gamma_pass"),
                    &format!("{pfx}gamma_rem"),
                    p_idx,
                    rem_idx,
                )?;
                let dk = add_pass_gate(
                    &format!("{pfx}delta_kappa"),
                    &format!("{pfx}dkappa_pass"),
                    &format!("{pfx}dkappa_rem"),
                    p_idx,
                    rem_idx,
                )?;
                pass_mixers.insert(
                    lid,
                    PreFoldedCrossPassMixer::new(
                        cfg.hc_count,
                        cfg.hidden_size,
                        ma_dims[0],
                        cfg.delta_rms_match,
                        GroupedRmsNorm::new(cfg.hc_count, cfg.hidden_size, mn, DEFAULT_RMS_EPS)?,
                        ma_t,
                        mb_t,
                        &g,
                        &dk,
                    )?,
                );
            }
            mixers.push(pass_mixers);
        }
    }

    // Collect Core LoRAs (for p_idx in 0..n_extra, or single slot 0 when control_t1 is active).
    let n_lora_passes = if cfg.control_t1 { 1 } else { n_extra };
    let mut core_loras = Vec::with_capacity(n_lora_passes);
    for p_idx in 0..n_lora_passes {
        let rem_idx = if cfg.control_t1 { 0 } else { n_extra - 1 - p_idx };
        let mut pass_map = HashMap::new();
        for lid in cfg.core_start..cfg.core_end {
            let offset = lid - cfg.core_start;
            let bank = extract_layer_loras(
                tensors,
                &[format!("layers.{lid}."), format!("core_steps.{offset}.layer.")],
                cfg.lora_alpha,
                Some((p_idx, rem_idx)),
                cfg.per_pass_conditioning,
                max_slot,
                cfg.clamp_pass_idx,
            )?;
            if !bank.is_empty() {
                pass_map.insert(lid, bank);
            }
        }
        core_loras.push(pass_map);
    }

    // Collect Coda LoRAs (unconditioned by pass).
    let mut coda_loras = HashMap::new();
    if t_eff > 1 || cfg.control_t1 {
        for k in 0..cfg.coda_lora_layers {
            let lid = cfg.core_end + k;
            let bank = extract_layer_loras(
                tensors,
                &[format!("layers.{lid}."), format!("coda.{k}.")],
                cfg.lora_alpha,
                None,
                false,
                max_slot,
                cfg.clamp_pass_idx,
            )?;
            if !bank.is_empty() {
                coda_loras.insert(lid, bank);
            }
        }
    }

    Ok(LoadedLoopAdapter {
        cfg,
        entries,
        mixers,
        core_loras,
        coda_loras,
    })
}

fn extract_layer_loras(
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    prefixes: &[String],
    lora_alpha: f32,
    pass_slot: Option<(usize, usize)>,
    per_pass: bool,
    max_slot: Option<usize>,
    env_clamp: Option<usize>,
) -> Result<LayerLoraBank> {
    let mut bank = LayerLoraBank::default();
    for (key, (a_dims, a_v)) in tensors {
        let Some(stem) = key.strip_suffix(".lora_a") else {
            continue;
        };
        let mut matched_sub: Option<&str> = None;
        for pfx in prefixes {
            if let Some(sub) = stem.strip_prefix(pfx.as_str()) {
                matched_sub = Some(sub);
                break;
            }
        }
        let Some(sub) = matched_sub else { continue };
        let Some(target) = LoopLoraTarget::from_subkey(sub) else {
            continue;
        };
        let b_key = format!("{stem}.lora_b");
        let Some((b_dims, b_v)) = tensors.get(&b_key) else {
            continue;
        };
        let rank = a_dims[0];
        let in_dim = a_dims[1];
        let out_dim = b_dims[0];
        let scale = if rank > 0 && lora_alpha > 0.0 {
            lora_alpha / rank as f32
        } else {
            1.0
        };
        let mut gate = vec![1.0f32; rank];
        if per_pass {
            if let Some((p_idx, rem_idx)) = pass_slot {
                let pk = format!("{stem}.pass_delta");
                let rk = format!("{stem}.rem_delta");
                if let (Some((pd, pv)), Some((rd, rv))) = (tensors.get(&pk), tensors.get(&rk)) {
                    let pi = clamp_pass_slot(p_idx, pd[0], max_slot, env_clamp);
                    let ri = clamp_pass_slot(rem_idx, rd[0], max_slot, env_clamp);
                    for r in 0..rank {
                        gate[r] += pv[pi * rank + r] + rv[ri * rank + r];
                    }
                }
            }
        }
        let slice = PreFoldedLoraSlice::from_raw_f32(a_v, b_v, rank, in_dim, out_dim, scale, Some(&gate))?;
        bank.insert(target, slice);
    }
    Ok(bank)
}
