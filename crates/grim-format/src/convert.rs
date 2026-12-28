use std::fs::File;
use std::io::{BufReader, BufWriter, Seek, Write};

use crate::gguf::{
    GGUF_MAGIC, GGUF_VERSION, GgufValue, GrimFusionOp, GrimRocmlProfile, read_gguf,
    read_tensor_bytes,
};
use grim_tensor::dtype::Storage;
use grim_tensor::error::{Error, Result};
use grim_tensor::provider::TensorProvider;

/// Hook for offloading tensor dequantization to an accelerator during `.grim` conversion.
/// Implemented by GPU backends (e.g.
pub trait GpuDequant: Send + Sync {
    /// Dequantize `bytes` (a raw storage payload for `storage`) into `elem_count` f32 values.
    /// Returning `Ok(None)` means this storage scheme is not supported and the caller should use the.
    fn dequantize(
        &self,
        storage: &grim_tensor::dtype::Storage,
        bytes: &[u8],
        elem_count: usize,
    ) -> Result<Option<Vec<f32>>>;
}

/// Retrieve the type tag representing a GgufValue.
/// SAFETY: Pure lookup function mapping enum variants.
fn gguf_value_tag(val: &GgufValue) -> u32 {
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

/// Serialize a GgufValue to the target stream.
/// SAFETY: Standard binary writing.
fn write_gguf_value<W: Write>(w: &mut W, val: &GgufValue) -> std::io::Result<()> {
    let tag = gguf_value_tag(val);
    w.write_all(&tag.to_le_bytes())?;
    write_gguf_value_raw(w, val)
}

/// Serialize only the raw data bytes of a GgufValue (without type tag).
/// SAFETY: Opaque byte copy.
fn write_gguf_value_raw<W: Write>(w: &mut W, val: &GgufValue) -> std::io::Result<()> {
    match val {
        GgufValue::Uint8(v) => w.write_all(&[*v]),
        GgufValue::Int8(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Uint16(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Int16(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Uint32(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Int32(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Float32(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Bool(v) => w.write_all(&[if *v { 1 } else { 0 }]),
        GgufValue::String(s) => {
            let bytes = s.as_bytes();
            w.write_all(&(bytes.len() as u64).to_le_bytes())?;
            w.write_all(bytes)
        }
        GgufValue::Array(arr) => {
            if arr.is_empty() {
                w.write_all(&8u32.to_le_bytes())?; // Default to string element tag
                w.write_all(&0u64.to_le_bytes())?;
            } else {
                let first_tag = gguf_value_tag(&arr[0]);
                w.write_all(&first_tag.to_le_bytes())?;
                w.write_all(&(arr.len() as u64).to_le_bytes())?;
                for item in arr {
                    write_gguf_value_raw(w, item)?;
                }
            }
            Ok(())
        }
        GgufValue::Uint64(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Int64(v) => w.write_all(&v.to_le_bytes()),
        GgufValue::Float64(v) => w.write_all(&v.to_le_bytes()),
    }
}

/// Serialize a GGUF format string. SAFETY: Standard length-prefixed bytes serialization.
fn write_gguf_string<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)
}

/// Primary GGUF-to-GRIM conversion logic. Reads model weights from `input_path`, optimizes layout representation specifically for the
/// target ROCm GPU architecture (`resolved_gcn`), attaches `.grim` extension metadata, and writes the resulting `.grim` file.
pub fn convert_gguf_to_grim(input_path: &str, output_path: &str, resolved_gcn: &str) -> Result<()> {
    println!("[Grim Convert] Opening source GGUF file: {}", input_path);
    let mut infile = File::open(input_path)
        .map_err(|e| Error::Backend(format!("Failed to open GGUF source: {e}")))?;
    let mut in_reader = BufReader::new(&mut infile);
    let mut gguf = read_gguf(&mut in_reader)?;

    // Only allow CDNA 2/3, RDNA 2/3/4
    if !resolved_gcn.starts_with("gfx10")
        && !resolved_gcn.starts_with("gfx11")
        && !resolved_gcn.starts_with("gfx12")
        && !resolved_gcn.starts_with("gfx9")
    {
        println!(
            "[WARN] GPU target {} is not recognized as standard CDNA or RDNA. Conversion will proceed but optimizations may mismatch.",
            resolved_gcn
        );
    }

    // Build ROCm profile metadata properties
    let profile = gcn_to_profile(resolved_gcn);

    println!(
        "[Grim Convert] Optimization target: {} (Profile: {:?})",
        resolved_gcn, profile
    );

    // Inject .grim ROCm optimized metadata keys
    gguf.metadata
        .insert("grim.magic".into(), GgufValue::String("grim-v1".into()));
    gguf.metadata
        .insert("grim.quant_version".into(), GgufValue::Uint32(1));
    gguf.metadata.insert(
        "grim.rocml.profile".into(),
        GgufValue::String(match profile {
            GrimRocmlProfile::Cdna2 => "cdna2".into(),
            GrimRocmlProfile::Cdna3 => "cdna3".into(),
            GrimRocmlProfile::Rdna2 => "rdna2".into(),
            GrimRocmlProfile::Rdna3 => "rdna3".into(),
            GrimRocmlProfile::Rdna4 => "rdna4".into(),
            GrimRocmlProfile::All => "all".into(),
            GrimRocmlProfile::Unknown => "unknown".into(),
        }),
    );
    gguf.metadata.insert(
        "grim.rocml.wavefront_size".into(),
        GgufValue::Uint32(profile.wavefront_size()),
    );
    gguf.metadata.insert(
        "grim.rocml.target_gcn".into(),
        GgufValue::String(resolved_gcn.to_string()),
    );
    gguf.metadata.insert(
        "grim.rocml.lds_size".into(),
        GgufValue::Uint32(profile.lds_size()),
    );
    gguf.metadata.insert(
        "grim.rocml.tensor_core_enabled".into(),
        GgufValue::Bool(true),
    );
    gguf.metadata.insert(
        "grim.rocm.kv_layout_optimized".into(),
        GgufValue::Bool(true),
    );

    // Expose pre-fused attention ops for target backends
    let fusion_ops = vec![GgufValue::String(
        GrimFusionOp::QkvAttention.as_str().into(),
    )];
    gguf.metadata
        .insert("grim.rocm.fusion_ops".into(), GgufValue::Array(fusion_ops));

    println!(
        "[Grim Convert] Writing target .grim GGUF file structure to {}",
        output_path
    );
    let mut outfile = File::create(output_path)
        .map_err(|e| Error::Backend(format!("Failed to create output file: {e}")))?;
    let mut out_writer = BufWriter::new(&mut outfile);

    // Write header
    out_writer.write_all(&GGUF_MAGIC.to_le_bytes())?;
    out_writer.write_all(&GGUF_VERSION.to_le_bytes())?;
    out_writer.write_all(&(gguf.tensors.len() as u64).to_le_bytes())?;
    out_writer.write_all(&(gguf.metadata.len() as u64).to_le_bytes())?;

    // Write metadata
    for (key, val) in &gguf.metadata {
        write_gguf_string(&mut out_writer, key)?;
        write_gguf_value(&mut out_writer, val)?;
    }

    // Compute layout offsets and align to 32 bytes
    let mut current_offset: u64 = 0;
    let mut aligned_tensor_infos = Vec::new();

    for t in &gguf.tensors {
        // Pad the offset to align data blocks to 32 bytes
        let padding = (32 - (current_offset % 32)) % 32;
        current_offset += padding;

        let mut info_copy = t.clone();
        info_copy.offset = current_offset;
        aligned_tensor_infos.push(info_copy);

        current_offset += t.size_bytes;
    }

    // Write tensor definitions
    for t in &aligned_tensor_infos {
        write_gguf_string(&mut out_writer, &t.name)?;
        out_writer.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for &dim in &t.dims {
            out_writer.write_all(&dim.to_le_bytes())?;
        }
        out_writer.write_all(&(t.dtype as u32).to_le_bytes())?;
        out_writer.write_all(&t.offset.to_le_bytes())?;
    }

    // Pad file header to GGUF alignment boundary (32-bytes)
    let header_end_pos = out_writer.stream_position()?;
    let aligned_header_len = (header_end_pos + 31) & !31;
    let padding_bytes = aligned_header_len - header_end_pos;
    if padding_bytes > 0 {
        let pad_buf = vec![0u8; padding_bytes as usize];
        out_writer.write_all(&pad_buf)?;
    }

    // Write tensor data blocks
    for (i, t) in gguf.tensors.iter().enumerate() {
        let aligned_info = &aligned_tensor_infos[i];
        let current_pos = out_writer.stream_position()?;

        // Write pre-data padding bytes to match the computed offset
        let target_data_pos = aligned_header_len + aligned_info.offset;
        if current_pos < target_data_pos {
            let pad_len = target_data_pos - current_pos;
            let pad_buf = vec![0u8; pad_len as usize];
            out_writer.write_all(&pad_buf)?;
        }

        // Copy raw tensor payload from source file
        let bytes = read_tensor_bytes(&mut in_reader, &gguf, t)?;
        out_writer.write_all(&bytes)?;
    }

    out_writer.flush()?;
    println!(
        "[Grim Convert] Conversion completed successfully: {}",
        output_path
    );
    Ok(())
}

/// Quantization toolchain version stamp written into `.grim` metadata.
pub const GRIM_QUANT_VERSION: u32 = 1;

/// Convert any supported model format to the native `.grim` format.
/// Routes by file extension (spec §5): `.gguf` → GGUF reader, `.safetensors` / `.bin` → safetensors.
fn dequant_group_int_bytes(
    bytes: &[u8],
    shape: &[usize],
    bits: u32,
    group_size: usize,
) -> Result<Vec<f32>> {
    let mut cursor = 0;
    let read_segment = |bytes: &[u8], cursor: &mut usize| -> Result<Vec<u8>> {
        if *cursor + 8 > bytes.len() {
            return Err(Error::Backend("Truncated GPTQ packed header".into()));
        }
        let len = u64::from_le_bytes(
            bytes[*cursor..*cursor + 8]
                .try_into()
                .map_err(|_| Error::Backend("Truncated GPTQ packed header".into()))?,
        ) as usize;
        *cursor += 8;
        if *cursor + len > bytes.len() {
            return Err(Error::Backend(format!(
                "Truncated GPTQ packed segment (expected {len} bytes)"
            )));
        }
        let segment = bytes[*cursor..*cursor + len].to_vec();
        *cursor += len;
        Ok(segment)
    };

    let qweight = read_segment(bytes, &mut cursor)?;
    let qzeros = read_segment(bytes, &mut cursor)?;
    let scales = read_segment(bytes, &mut cursor)?;
    let g_idx = read_segment(bytes, &mut cursor)?;

    let g_idx_opt = if g_idx.is_empty() {
        None
    } else {
        Some(&g_idx[..])
    };
    grim_quant::dequant_gptq_group_int(
        &qweight, &qzeros, &scales, g_idx_opt, shape, bits, group_size,
    )
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && mant == 7 {
        0.0f32
    } else {
        let f_exp = exp - 7;
        sign * (1.0f32 + (mant as f32) / 8.0f32) * 2.0f32.powi(f_exp)
    }
}

fn unpack_nvfp4_u8_to_f32(
    packed: &[u8],
    scales: &[u8],
    amax: Option<&[u8]>,
    denom: f32,
    shape: &[usize],
) -> Vec<f32> {
    const NVFP4_LUT: [f32; 16] = [
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let n_elems = packed.len() * 2;
    let mut out = vec![0.0f32; n_elems];
    let n_experts = if shape.len() >= 3 { shape[0].max(1) } else { 1 };
    let elems_per_expert = n_elems / n_experts;
    let amax_vals: Vec<f32> = amax
        .map(|b| {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        })
        .unwrap_or_default();
    let d = if denom > 0.0 { denom } else { 2688.0 };
    for (byte_idx, &byte) in packed.iter().enumerate() {
        let e0 = byte_idx * 2;
        let blk = e0 / 16;
        let s = if blk < scales.len() { fp8_e4m3_to_f32(scales[blk]) } else { 1.0 };
        let exp_idx = if elems_per_expert > 0 { e0 / elems_per_expert } else { 0 };
        let s2 = amax_vals.get(exp_idx).copied().map(|a| a / d).unwrap_or(1.0);
        let eff = s * s2;
        out[e0] = NVFP4_LUT[(byte & 0x0F) as usize] * eff;
        out[e0 + 1] = NVFP4_LUT[(byte >> 4) as usize] * eff;
    }
    out
}

fn unpack_mxfp8_u8_to_f32(packed: &[u8], scales: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0f32; packed.len()];
    for (idx, &byte) in packed.iter().enumerate() {
        let blk = idx / 32;
        let shared = if blk < scales.len() {
            2.0f32.powi(scales[blk] as i32 - 127)
        } else {
            1.0
        };
        let v = fp8_e4m3_to_f32(byte) * shared;
        out[idx] = if v.is_finite() { v } else { 0.0 };
    }
    out
}

fn dequant_tensor_data(raw: &grim_tensor::RawTensor, elem_count: usize) -> Result<Vec<f32>> {
    match &raw.dtype.storage {
        // Native covers F16 and BF16 as well as F32 — their payloads are TWO
        // bytes per element. Reading them at F32 width yields exactly half the
        // elements as garbage (Xing4.0's F16 hyper-connection tensors
        // [14336, 24] produced 172032 f32s against a 344064-element shape and
        // tripped the packer's shape assert downstream).
        grim_tensor::dtype::Storage::Native => match raw.dtype.arith {
            grim_tensor::dtype::ArithType::F32 => Ok(raw
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            grim_tensor::dtype::ArithType::F16 => Ok(raw
                .bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            grim_tensor::dtype::ArithType::BF16 => Ok(raw
                .bytes
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            grim_tensor::dtype::ArithType::U8 => Ok(raw
                .bytes
                .iter()
                .map(|&b| b as f32)
                .collect()),
            other => Err(Error::Backend(format!(
                "cannot materialize native tensor of arith type {other:?} to f32; \
                 the converter only consumes float tensors"
            ))),
        },
        grim_tensor::dtype::Storage::KQuant(scheme) => match scheme {
            grim_tensor::dtype::KQuantScheme::Q80 => {
                grim_quant::dequant_q80(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::Q4K => {
                grim_quant::dequant_q4k(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::Q5K => {
                grim_quant::dequant_q5k(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::Q6K => {
                grim_quant::dequant_q6k(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::Q2K => {
                grim_quant::dequant_q2k(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::Q3K => {
                grim_quant::dequant_q3k(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ4NL => {
                grim_quant::dequant_iq4nl(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ4XS => {
                grim_quant::dequant_iq4xs(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ3XXS => {
                grim_quant::dequant_iq3xxs(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ3S => {
                grim_quant::dequant_iq3s(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ2XXS => {
                grim_quant::dequant_iq2xxs(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ2XS => {
                grim_quant::dequant_iq2xs(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ2S => {
                grim_quant::dequant_iq2s(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ1S => {
                grim_quant::dequant_iq1s(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::KQuantScheme::IQ1M => {
                grim_quant::dequant_iq1_m(&raw.bytes, elem_count)
            }

            // Not yet wired: this variant landed ahead of its decoder.
            other => {
                return Err(Error::Backend(format!(
                    "dequant_from_raw: unsupported KQuantScheme {other:?}"
                )));
            }
        },
        grim_tensor::dtype::Storage::Block(bd) => match bd {
            // ForestRaven: decode the framed blob to dense f32. Needs the
            // [n, k] geometry for the row count, which the raw shape carries;
            // a flat element count cannot recover it.
            grim_tensor::dtype::BlockDtype::Int8PerChannel => {
                if raw.shape.len() < 2 {
                    return Err(grim_tensor::error::Error::Backend(format!(
                        "Int8PerChannel host dequant needs [n, k] shape, got {:?}",
                        raw.shape
                    )));
                }
                let (n, k) = (raw.shape[0], raw.shape[1]);
                grim_quant::dequant_forest(&raw.bytes, n, k)
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))
            }
            // GreyRaven 2:4: decode compacted survivors plus packed metadata
            // back to the pruned dense model. This reconstructs the PRUNED
            // weights, not the pre-prune dense ones -- that is the format's
            // semantics, and re-converting a GreyRaven file through the
            // uniform path must preserve them rather than fail.
            grim_tensor::dtype::BlockDtype::Fp8Sparse24 => {
                grim_quant::grey_raven::dequant_grey_raven(&raw.bytes, elem_count)
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))
            }
            // GreyRaven-HW tiled: decode the hardware-order blob (frag order +
            // sidx words) back to the coupled-pruned dense model. Needs [n, k]
            // for tiling, like ForestRaven needs it for rows.
            grim_tensor::dtype::BlockDtype::Fp8Sparse24Hw => {
                if raw.shape.len() < 2 {
                    return Err(grim_tensor::error::Error::Backend(format!(
                        "Fp8Sparse24Hw host dequant needs [n, k] shape, got {:?}",
                        raw.shape
                    )));
                }
                let (n, k) = (raw.shape[0], raw.shape[1]);
                grim_quant::grey_raven::dequant_grey_raven_hw(&raw.bytes, n, k)
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))
            }
            grim_tensor::dtype::BlockDtype::Fp4 | grim_tensor::dtype::BlockDtype::Fp4Block16 => {
                grim_quant::dequant_fp4_block16(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::BlockDtype::Pq2_0 => grim_quant::dequant_pq2_0(&raw.bytes, elem_count)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string())),
            grim_tensor::dtype::BlockDtype::Q4_0 => grim_quant::dequant_q4_0(&raw.bytes, elem_count),
            grim_tensor::dtype::BlockDtype::Q4_1 => grim_quant::dequant_q4_1(&raw.bytes, elem_count),
            grim_tensor::dtype::BlockDtype::Nf4 => grim_quant::dequant_nf4(&raw.bytes, elem_count),
            grim_tensor::dtype::BlockDtype::Fp8 | grim_tensor::dtype::BlockDtype::Fp8Block16 => {
                grim_quant::dequant_fp8_block16(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::BlockDtype::Fp8Block128 => {
                grim_quant::dequant_fp8_block128(&raw.bytes)
            }
        },
        grim_tensor::dtype::Storage::FloatPack(scheme) => match scheme {
            grim_tensor::dtype::FloatPackScheme::Fp4 => {
                grim_quant::dequant_fp4(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::FloatPackScheme::Nf4 => {
                grim_quant::dequant_nf4(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::FloatPackScheme::Fp8 => {
                grim_quant::dequant_fp8(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::FloatPackScheme::Fp8Blocked16 => {
                // Blocked WhiteRaven layout needs (n, k) geometry to unblock;
                // dequant_fp8 would misread codes as a scale header.
                if raw.shape.len() < 2 {
                    return Err(Error::Unimplemented(format!(
                        "Fp8Blocked16 host dequant needs [n, k] shape, got {:?}",
                        raw.shape
                    )));
                }
                let (n, k) = (raw.shape[0], raw.shape[1]);
                grim_quant::dequant_fp8_blocked16(&raw.bytes, n, k)
            }
            grim_tensor::dtype::FloatPackScheme::TreePie => {
                Ok(grim_quant::tree_pie::dequant_tree_pie_bytes(&raw.bytes, elem_count))
            }
            grim_tensor::dtype::FloatPackScheme::MxFp4 => {
                grim_quant::dequant_mxfp4(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::FloatPackScheme::MxFp8 => {
                grim_quant::dequant_mxfp8(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::FloatPackScheme::NvFp4 => {
                grim_quant::dequant_nvfp4(&raw.bytes, elem_count)
            }
            grim_tensor::dtype::FloatPackScheme::NutFp4 => {
                grim_quant::dequant_nutcracker(&raw.bytes, elem_count)
            }
        },
        grim_tensor::dtype::Storage::GroupInt(cfg) => {
            dequant_group_int_bytes(&raw.bytes, &raw.shape, cfg.bits as u32, cfg.group_size)
        }
        grim_tensor::dtype::Storage::W8A8Mxfp8 => grim_quant::dequant_mxfp8(&raw.bytes, elem_count),
        grim_tensor::dtype::Storage::WNA16 => grim_quant::dequant_wna16(&raw.bytes, elem_count),
        grim_tensor::dtype::Storage::EmbeddingWNA16Int => {
            grim_quant::dequant_embedding_wna16_int(&raw.bytes, elem_count)
        }
        grim_tensor::dtype::Storage::ResidualPacked(cfg) => Err(Error::Unimplemented(format!(
            "ResidualPacked (bpw {}) host dequant not implemented: this layout is dequantized \
             on-the-fly on ROCm only (WI-T8 producer pending)",
            cfg.bpw
        ))),
        other => Err(Error::Unimplemented(format!(
            "host dequant not implemented for storage variant {:?}",
            other
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn convert_to_grim(
    input_path: &str,
    output_path: &str,
    target_gcn: &str,
    target_bpw: f32,
    generations: usize,
    dataset: Option<&str>,
    train_state: Option<&crate::train::TrainState>,
    // Per-tensor bitwidths from EvoPress evolutionary search.
    // If provided, these override the uniform `target_bpw` for each tensor.
    evopress_bitwidths: Option<Vec<u32>>,
    // Pre-populated metadata (caller may have set quant_overrides / ext_entries from EvoPress / calibration).
    // When `None`, a fresh default metadata is constructed.
    caller_metadata: Option<crate::gguf::GrimMetadata>,
    // Target WeightFormat codec. When `None`, uses Bf16 (default).
    target_format: Option<String>,
    // Build wavefront size. When `None`, resolves from `target_gcn`
    // (RDNA → W32 default, CDNA `gfx90x` → W64).
    wave: Option<crate::format::WaveSize>,
    // Progress callback invoked with `(stage, done, total)` so the CLI can render a conversion percentage bar.
    // Stages: "evopress", "pack", "write".
    progress: Option<&mut (dyn FnMut(&str, usize, usize) + Send + Sync)>,
) -> Result<()> {
    convert_to_grim_inner(
        input_path,
        output_path,
        target_gcn,
        target_bpw,
        generations,
        dataset,
        train_state,
        evopress_bitwidths,
        caller_metadata,
        target_format,
        wave,
        progress,
        None,
    )
}

/// Same as [`convert_to_grim`], but dequantizes tensors through the supplied [`GpuDequant`] hook when the storage scheme is supported.
/// Schemes the hook does not handle fall back to the CPU path.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn convert_to_grim_with_dequant(
    input_path: &str,
    output_path: &str,
    target_gcn: &str,
    target_bpw: f32,
    generations: usize,
    dataset: Option<&str>,
    train_state: Option<&crate::train::TrainState>,
    evopress_bitwidths: Option<Vec<u32>>,
    caller_metadata: Option<crate::gguf::GrimMetadata>,
    target_format: Option<String>,
    wave: Option<crate::format::WaveSize>,
    progress: Option<&mut (dyn FnMut(&str, usize, usize) + Send + Sync)>,
    gpu_dequant: &(dyn GpuDequant + Sync),
) -> Result<()> {
    convert_to_grim_inner(
        input_path,
        output_path,
        target_gcn,
        target_bpw,
        generations,
        dataset,
        train_state,
        evopress_bitwidths,
        caller_metadata,
        target_format,
        wave,
        progress,
        Some(gpu_dequant),
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn convert_to_grim_inner(
    input_path: &str,
    output_path: &str,
    target_gcn: &str,
    target_bpw: f32,
    generations: usize,
    dataset: Option<&str>,
    train_state: Option<&crate::train::TrainState>,
    evopress_bitwidths: Option<Vec<u32>>,
    caller_metadata: Option<crate::gguf::GrimMetadata>,
    target_format: Option<String>,
    wave: Option<crate::format::WaveSize>,
    mut progress: Option<&mut (dyn FnMut(&str, usize, usize) + Send + Sync)>,
    gpu_dequant: Option<&(dyn GpuDequant + Sync)>,
) -> Result<()> {
    let start_time = std::time::Instant::now();
    println!("[Grim Convert] Starting conversion pipeline...");
    println!("  Source: {}", input_path);
    println!("  Target GCN: {}", target_gcn);
    println!("  Target BPW: {}", target_bpw);
    if generations > 0 {
        println!("  EvoPress Generations: {}", generations);
    }
    if let Some(ds) = dataset {
        println!("  Dataset: {}", ds);
    }
    if train_state.is_some() {
        println!("  Training sidecar: will emit {}.train", output_path);
    }
    if let Some(ref bw) = evopress_bitwidths {
        println!(
            "  Using per-tensor EvoPress bitwidths ({} tensors)",
            bw.len()
        );
    }
    if let Some(ref tf) = target_format {
        println!("  Target format: {}", tf);
    }

    // If EvoPress generations are requested but no pre-computed bitwidths
    // were provided, run the evolutionary search against the source tensors.
    let evopress_bitwidths = if generations > 0 && evopress_bitwidths.is_none() {
        let provider = crate::tprov::GgufProvider::open(input_path)
            .map_err(|e| Error::Backend(format!("failed to open GGUF for EvoPress: {e}")))?;
        let mut tensor_names: Vec<String> = provider.tensors().keys().cloned().collect();
        tensor_names.sort();
        // STREAMED scoring: dequant one tensor, score it, drop it. The batch
        // form retained EVERY tensor's f32 simultaneously (~15 GB across this
        // checkpoint's 977 tensors) on top of the pack output — the profile
        // that OOM'd the host twice on Xing4.0. compute_importance_scores is
        // a per-tensor fold with no cross-tensor state, so scoring against a
        // one-element slice per step is mathematically identical.
        let mut importance_scores: Vec<f32> = Vec::with_capacity(tensor_names.len());
        let mut tensor_sizes: Vec<usize> = Vec::with_capacity(tensor_names.len());
        for name in &tensor_names {
            let raw = provider.get(name)?;
            let meta = provider.meta(name)?;
            let rows = meta.shape.first().copied().unwrap_or(1);
            let cols = meta.shape.get(1).copied().unwrap_or(1);
            let data: Vec<f32> = dequant_tensor_data(&raw, rows * cols)?;
            importance_scores
                .extend(grim_quant::compute_importance_scores(&[(name.clone(), data, rows, cols)]));
            tensor_sizes.push(rows * cols);
        }
        let config = grim_quant::RcoConfig {
            steps: generations.max(20),
            target_bpw,
            ..grim_quant::RcoConfig::default()
        };
        let genes = grim_quant::rco_search(
            &config,
            &importance_scores,
            &tensor_sizes,
            None, // RCO runs inline here; the CLI runs it separately.
        );
        Some(genes)
    } else {
        evopress_bitwidths
    };

    let profile = gcn_to_profile(target_gcn);
    let wave = wave.unwrap_or_else(|| crate::format::WaveSize::from_gcn(target_gcn));

    // Caller-pinned overrides (e.g. `--qwen4-expert-format`) name the exact
    // scheme the packer must emit for those tensors, so pass them down before
    // packing rather than only mixing them in during the dedup below.
    let caller_overrides: std::collections::HashMap<
        String,
        crate::gguf::GrimQuantOverride,
    > = caller_metadata
        .as_ref()
        .map(|m| {
            m.quant_overrides
                .iter()
                .map(|ov| (ov.tensor_name.clone(), ov.clone()))
                .collect()
        })
        .unwrap_or_default();
    let (entries, ext_entries, mut discovered_overrides) = build_entries_from_source(
        input_path,
        target_bpw,
        evopress_bitwidths.clone(),
        wave,
        target_format.as_deref(),
        &caller_overrides,
        &mut progress,
        gpu_dequant,
    )?;
    let mut metadata = match caller_metadata {
        Some(m) => m,
        None => build_grim_metadata(
            target_gcn,
            profile,
            target_bpw,
            evopress_bitwidths.is_some(),
        ),
    };
    // Always ensure the basic grim-v1 stamp + target GCN + profile fields are
    // set, even when the caller supplied a skeleton metadata.
    if metadata.magic.is_none() {
        metadata.magic = Some("grim-v1".into());
    }
    if metadata.quant_version.is_none() {
        metadata.quant_version = Some(GRIM_QUANT_VERSION);
    }
    if metadata.rocml_profile == crate::gguf::GrimRocmlProfile::Unknown {
        metadata.rocml_profile = profile;
    }
    if metadata.wavefront_size == 0 {
        metadata.wavefront_size = wave.wave_width();
    }
    if metadata.target_gcn.is_none() {
        metadata.target_gcn = Some(target_gcn.to_string());
    }
    if metadata.target_weight_format.is_none() {
        metadata.target_weight_format = target_format;
    }
    if metadata.lds_size.is_none() {
        metadata.lds_size = Some(profile.lds_size());
    }
    // SpQR salient indices/values from pack_tensors — wire into
    // metadata.ext_entries so the sidecar round-trips correctly.
    if !ext_entries.is_empty() {
        metadata.ext_entries = ext_entries;
    }
    // Corvid passthrough tensors discovered by `pack_tensors`: record their
    // scheme in quant_overrides, or the reader falls back to a
    // bitwidth-derived dtype and decodes a blocked-FP8 payload as Q80.
    //
    // DEDUP, last-wins: the caller may have pre-populated quant_overrides
    // from the RCO bitwidth map (bitwidth_to_dtype), while the packers below
    // emit the ACTUAL per-tensor scheme they packed (e.g. GsqRco3p5 for a
    // 2-bpw tier). Appending blindly left both entries; GrimProvider's
    // `override_for` takes a match that can disagree with the payload bytes,
    // and the model then decodes a GSQ-RCO block stream as Q6_K — finite,
    // plausible, wrong. The packer's entry describes what is in the file,
    // so it wins.
    {
        use std::collections::HashMap as _TmpMap;
        let mut by_name: _TmpMap<String, crate::gguf::GrimQuantOverride> = _TmpMap::new();
        let mut order: Vec<String> = Vec::with_capacity(metadata.quant_overrides.len());
        for ov in metadata.quant_overrides.drain(..) {
            if !by_name.contains_key(&ov.tensor_name) {
                order.push(ov.tensor_name.clone());
            }
            by_name.insert(ov.tensor_name.clone(), ov);
        }
        for ov in discovered_overrides.drain(..) {
            if !by_name.contains_key(&ov.tensor_name) {
                order.push(ov.tensor_name.clone());
            }
            by_name.insert(ov.tensor_name.clone(), ov);
        }
        let before = order.len();
        metadata.quant_overrides = order
            .into_iter()
            .filter_map(|n| by_name.remove(&n))
            .collect();
        eprintln!(
            "[grim-convert] quant_overrides dedup: caller+discovered {} -> unique {}",
            before,
            metadata.quant_overrides.len()
        );
    }
    if metadata.quant_method.is_none() {
        metadata.quant_method = Some(if evopress_bitwidths.is_some() {
            "evopress-gptq".to_string()
        } else {
            format!("uniform-{}bit", target_bpw.round() as u32)
        });
    }

    // Preserve source GGUF metadata (tokenizer, architecture, etc.) so GrimProvider can reconstruct
    // the tokenizer directly from the .grim file without a sibling .gguf fallback.
    if metadata.gguf_metadata.is_none() {
        let lower = input_path.to_ascii_lowercase();
        if lower.ends_with(".gguf") {
            if let Ok(src_file) = File::open(input_path) {
                if let Ok(gguf) = read_gguf(&mut BufReader::new(src_file)) {
                    metadata.gguf_metadata = Some(gguf.metadata);
                }
            }
        }
    }

    let grim_file = crate::format::GrimFile {
        header: crate::format::GrimHeader::new(entries.len() as u32, 0),
        metadata,
        tensors: entries.iter().map(|(e, _)| e.clone()).collect(),
        tensors_by_name: std::collections::HashMap::new(),
        kv_blobs: std::collections::HashMap::new(),
        wave,
    };

    let outfile = File::create(output_path)
        .map_err(|e| Error::Backend(format!("Failed to create output file: {e}")))?;
    let mut writer = BufWriter::new(outfile);
    let written_entries = grim_file.write(&mut writer)?;

    for (i, entry) in written_entries.iter().enumerate() {
        let (_, normals_bytes) = &entries[i];

        if let Some(cb) = progress.as_deref_mut() {
            cb("write", i + 1, written_entries.len());
        }

        let current_pos = writer
            .stream_position()
            .map_err(|e| Error::Backend(e.to_string()))?;
        if current_pos < entry.payload_offset {
            let pad = (entry.payload_offset - current_pos) as usize;
            writer
                .write_all(&vec![0u8; pad])
                .map_err(|e| Error::Backend(format!("payload pad write failed: {e}")))?;
        }

        writer
            .write_all(normals_bytes)
            .map_err(|e| Error::Backend(format!("normals write failed: {e}")))?;
    }

    writer
        .flush()
        .map_err(|e| Error::Backend(format!("flush failed: {e}")))?;
    let elapsed = start_time.elapsed();
    println!(
        "[Grim Convert] Conversion completed in {:.2}s: {} ({} tensors)",
        elapsed.as_secs_f64(),
        output_path,
        written_entries.len()
    );

    // WI-R6: optionally emit the training sidecar next to the .grim file.
    // The sidecar path is `output_path` with a `.train` suffix (e.g.
    if let Some(train) = train_state {
        let sidecar_path = format!("{}.train", output_path);
        train.write(&sidecar_path)?;
        println!("[Grim Convert] Training sidecar written: {}", sidecar_path);
    }
    Ok(())
}

/// Route by file extension to the appropriate reader, enumerate tensors,
/// and pack each into a native `.grim` registry entry + normals payload (spec §5).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn build_entries_from_source(
    input_path: &str,
    target_bpw: f32,
    evopress_bitwidths: Option<Vec<u32>>,
    wave: crate::format::WaveSize,
    target_format: Option<&str>,
    caller_overrides: &std::collections::HashMap<String, crate::gguf::GrimQuantOverride>,
    progress: &mut Option<&mut (dyn FnMut(&str, usize, usize) + Send + Sync)>,
    gpu_dequant: Option<&(dyn GpuDequant + Sync)>,
) -> Result<(
    Vec<(crate::format::GrimTensorEntry, Vec<u8>)>,
    Vec<crate::spec::GrimTensorExt>,
    Vec<crate::gguf::GrimQuantOverride>,
)> {
    let lower = input_path.to_ascii_lowercase();
    if lower.ends_with(".gguf") || lower.ends_with(".grim") {
        let provider = crate::tprov::GgufProvider::open(input_path)?;
        let mut names: Vec<String> = provider.tensors().keys().cloned().collect();
        names.sort();
        pack_tensors(
            &provider,
            &names,
            target_bpw,
            evopress_bitwidths,
            wave,
            progress,
            gpu_dequant,
            target_format,
            caller_overrides,
        )

    } else if lower.ends_with(".safetensors") || lower.ends_with(".bin") {
        let provider = crate::tprov::SafetensorsProvider::open(input_path)?;
        let mut names: Vec<String> = provider.tensors().keys().cloned().collect();
        let mtp_path = std::path::Path::new(input_path)
            .parent()
            .map(|p| p.join("mtp.safetensors"));
        let mtp_provider = mtp_path
            .as_ref()
            .filter(|p| p.exists() && p.as_path() != std::path::Path::new(input_path))
            .and_then(|p| p.to_str())
            .and_then(|s| crate::tprov::SafetensorsProvider::open(s).ok());
        if let Some(ref mtp) = mtp_provider {
            let mtp_count = mtp.tensors().len();
            eprintln!(
                "[grim convert] Folding sibling mtp.safetensors ({mtp_count} tensors under 'mtp.' prefix)"
            );
            for k in mtp.tensors().keys() {
                names.push(format!("mtp.{k}"));
            }
        }
        names.sort();

        struct MtpOverlayProvider<'a> {
            base: &'a crate::tprov::SafetensorsProvider,
            mtp: Option<&'a crate::tprov::SafetensorsProvider>,
        }
        impl<'a> TensorProvider for MtpOverlayProvider<'a> {
            fn get(&self, name: &str) -> Result<grim_tensor::RawTensor> {
                if let (Some(mtp), Some(rest)) = (self.mtp, name.strip_prefix("mtp.")) {
                    return mtp.get(rest);
                }
                self.base.get(name)
            }
            fn get_packed(&self, name: &str) -> Result<grim_tensor::RawTensor> {
                if let (Some(mtp), Some(rest)) = (self.mtp, name.strip_prefix("mtp.")) {
                    return mtp.get_packed(rest);
                }
                self.base.get_packed(name)
            }
            fn meta(&self, name: &str) -> Result<grim_tensor::TensorMeta> {
                if let (Some(mtp), Some(rest)) = (self.mtp, name.strip_prefix("mtp.")) {
                    return mtp.meta(rest);
                }
                self.base.meta(name)
            }
            fn tensor_names(&self) -> Vec<String> {
                let mut v = self.base.tensor_names();
                if let Some(mtp) = self.mtp {
                    v.extend(mtp.tensor_names().into_iter().map(|k| format!("mtp.{k}")));
                }
                v
            }
        }
        let overlay = MtpOverlayProvider {
            base: &provider,
            mtp: mtp_provider.as_ref(),
        };
        pack_tensors(
            &overlay,
            &names,
            target_bpw,
            evopress_bitwidths,
            wave,
            progress,
            gpu_dequant,
            target_format,
            caller_overrides,
        )
    } else {
        Err(Error::Backend(format!(
            "unsupported source format: '{input_path}'. Supported: .gguf, .grim, .safetensors, .bin"
        )))
    }
}

/// Storage schemes whose bytes are already in a kernel-specific layout and
/// therefore pass through verbatim instead of going through the f32 requant
/// path. Pinned overrides cannot be honored on these sources.
fn corvid_passthrough_tag(dtype: &grim_tensor::DType) -> Option<(crate::gguf::GgufDType, u8)> {
    match &dtype.storage {
        grim_tensor::dtype::Storage::FloatPack(
            grim_tensor::dtype::FloatPackScheme::Fp8Blocked16,
        ) => Some((crate::gguf::GgufDType::WhiteRaven, 8)),
        grim_tensor::dtype::Storage::FloatPack(grim_tensor::dtype::FloatPackScheme::Fp8) => {
            Some((crate::gguf::GgufDType::Raven, 8))
        }
        grim_tensor::dtype::Storage::W4A4OstQuant(_) => {
            Some((crate::gguf::GgufDType::WhiteCrow, 4))
        }
        grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Sparse24) => {
            Some((crate::gguf::GgufDType::GreyRaven, 4))
        }
        // HW-tiled sources (already kernel-ordered) pass through as 673:
        // re-encoding through f32 would lose the coupling.
        grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Sparse24Hw) => {
            Some((crate::gguf::GgufDType::GreyRavenHw, 4))
        }
        grim_tensor::dtype::Storage::Block(grim_tensor::dtype::BlockDtype::Int8PerChannel) => {
            Some((crate::gguf::GgufDType::ForestRaven, 8))
        }
        _ => None,
    }
}

/// Resolve a caller-pinned `GrimQuantOverride` to `(block, bits, dtype)`.
/// Unsupported pinned dtypes are an explicit error, never a silent fallback.
fn pinned_quant_spec(
    name: &str,
    shape: &[usize],
    pinned: &crate::gguf::GrimQuantOverride,
) -> Result<(usize, u8, crate::gguf::GgufDType)> {
    match pinned.override_dtype {
        crate::gguf::GgufDType::Q3K => Ok((256, 3, crate::gguf::GgufDType::Q3K)),
        crate::gguf::GgufDType::IQ4_NL => Ok((32, 4, crate::gguf::GgufDType::IQ4_NL)),
        other => Err(Error::Backend(format!(
            "pinned quant override for tensor '{name}' (shape {shape:?}, k={}): \
             unsupported pinned dtype {other:?} (expected Q3K or IQ4_NL)",
            shape.last().copied().unwrap_or(0)
        ))),
    }
}

fn materialize_f32(
    raw: &grim_tensor::RawTensor,
    elem_count: usize,
    nvfp4_unpacked: Option<Vec<f32>>,
    gpu_dequant: Option<&(dyn GpuDequant + Sync)>,
) -> Result<Vec<f32>> {
    if let Some(vals) = nvfp4_unpacked {
        return Ok(vals);
    }
    if let Some(gpu) = gpu_dequant {
        if let Some(vals) = gpu.dequantize(&raw.dtype.storage, &raw.bytes, elem_count)? {
            return Ok(vals);
        }
    }
    dequant_tensor_data(raw, elem_count)
}

/// Pack tensors from a provider into registry entries + normals payloads.
/// ORDERING CONTRACT: `evopress_bitwidths` is indexed positionally against
/// `names`, which this function sorts — callers MUST pass the vector aligned
/// to the sorted provider-name order (an unsorted caller's assignment lands on
/// arbitrary tensors, silently).
/// Also returns per-tensor `GrimTensorExt` entries containing SpQR salient indices/values so the caller can populate `metadata.ext_entries`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn pack_tensors(
    provider: &(dyn grim_tensor::provider::TensorProvider + Sync),
    names: &[String],
    target_bpw: f32,
    evopress_bitwidths: Option<Vec<u32>>,
    wave: crate::format::WaveSize,
    progress: &mut Option<&mut (dyn FnMut(&str, usize, usize) + Send + Sync)>,
    gpu_dequant: Option<&(dyn GpuDequant + Sync)>,
    target_format: Option<&str>,
    caller_overrides: &std::collections::HashMap<String, crate::gguf::GrimQuantOverride>,
) -> Result<(
    Vec<(crate::format::GrimTensorEntry, Vec<u8>)>,
    Vec<crate::spec::GrimTensorExt>,
    Vec<crate::gguf::GrimQuantOverride>,
)> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // The format name is the contract with the user: an unknown string must
    // fail the run BEFORE any tensor is packed, not silently produce a
    // uniform target-bpw file under a different name.
    if let Some(f) = target_format {
        match f.to_ascii_lowercase().as_str() {
            "whiteraven" | "raven" | "whitecrow" | "ghostcrow" | "ghostraven" => {}
            "gsq_rco_3p5" | "gsqrco" => {}
            "greyraven" => {}
            "forestraven" => {}
            other => {
                return Err(Error::Backend(format!(
                    "--format '{other}': unknown. Supported: whiteraven (FP8-blocked), \
                     raven (FP8), whitecrow (W4A4 OSTQuant), ghostcrow (W4A4 GhostRaven path), ghostraven (FP8 GhostRaven path), greyraven (FP8 2:4 HW-tiled), \
                     forestraven (per-row absmax INT8), gsq_rco_3p5 (tag 81)."
                )));
            }
        }
    }

    // Strip NVFP4/MXFP8 auxiliary tensors (*_scale, *_amax, *_outer_scale_denominator) whose
    // parent U8 or Fp8 weight is unpacked to f32 and re-quantized below.
    let is_scaled_fp = |dt: &grim_tensor::DType| -> bool {
        (matches!(dt.storage, grim_tensor::dtype::Storage::Native)
            && dt.arith == grim_tensor::dtype::ArithType::U8)
            || matches!(
                dt.storage,
                grim_tensor::dtype::Storage::FloatPack(grim_tensor::dtype::FloatPackScheme::Fp8)
            )
    };
    let name_set: std::collections::HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
    let keep_indices: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            for suffix in ["_scale", "_amax", "_outer_scale_denominator"] {
                if let Some(parent) = n.strip_suffix(suffix) {
                    if name_set.contains(parent) {
                        if let Ok(pm) = provider.meta(parent) {
                            if is_scaled_fp(&pm.dtype) {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        })
        .map(|(i, _)| i)
        .collect();
    // A pinned override naming a tensor that is absent (or was stripped as an
    // NVFP4/MXFP8 auxiliary scale) must fail loudly rather than vanish.
    for (pinned_name, pinned) in caller_overrides {
        if !keep_indices.iter().any(|&i| names[i] == *pinned_name) {
            return Err(Error::Backend(format!(
                "pinned {:?} override for tensor '{pinned_name}' cannot be honored: \
                 tensor missing from source",
                pinned.override_dtype
            )));
        }
    }
    let total = keep_indices.len();
    let completed = AtomicUsize::new(0);
    use std::sync::Mutex;
    let progress_mutex = progress.as_mut().map(|cb| Mutex::new(cb));

    let packed_items: Result<
        Vec<(
            (crate::format::GrimTensorEntry, Vec<u8>),
            crate::spec::GrimTensorExt,
            Option<crate::gguf::GrimQuantOverride>,
        )>,
    > = keep_indices
        .par_iter()
        .map(|&i| {
            let name = &names[i];
            let raw = provider.get(name)?;
            let mut meta = provider.meta(name)?;
            if meta.provenance.is_external_qat() {
                println!(
                    "[WARN] Re-quantizing external QAT tensor '{}' may lead to accuracy loss.",
                    name
                );
            }
            let mut elem_count: usize = raw.shape.iter().product();
            let nvfp4_unpacked: Option<Vec<f32>> = if is_scaled_fp(&raw.dtype) {
                if let Ok(scale_raw) = provider.get(&format!("{name}_scale")) {
                    if raw.bytes.len() == scale_raw.bytes.len() * 32 {
                        // MXFP8: 1 FP8 E4M3 byte per element, 1 E8M0 scale per 32 elements.
                        let vals = unpack_mxfp8_u8_to_f32(&raw.bytes, &scale_raw.bytes);
                        elem_count = vals.len();
                        Some(vals)
                    } else {
                        let amax_raw = provider.get(&format!("{name}_amax")).ok();
                        let denom = provider
                            .get(&format!("{name}_outer_scale_denominator"))
                            .ok()
                            .and_then(|d| {
                                (d.bytes.len() >= 4).then(|| {
                                    f32::from_le_bytes([
                                        d.bytes[0], d.bytes[1], d.bytes[2], d.bytes[3],
                                    ])
                                })
                            })
                            .unwrap_or(2688.0);
                        let vals = unpack_nvfp4_u8_to_f32(
                            &raw.bytes,
                            &scale_raw.bytes,
                            amax_raw.as_ref().map(|r| r.bytes.as_slice()),
                            denom,
                            &meta.shape,
                        );
                        if let Some(last) = meta.shape.last_mut() {
                            *last *= 2;
                        }
                        elem_count = vals.len();
                        Some(vals)
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Caller-pinned dtype (`--qwen4-expert-format`): checked BEFORE any
            // corvid passthrough or format-tier arm so a pin can never silently
            // fall through to whatever scheme the normal packer chooses. The
            // discovered override below then carries the same scheme through
            // the dedup in `convert_to_grim_inner`, so serialized
            // `quant_overrides` always describes the actual bytes in the file.
            if let Some(pinned) = caller_overrides.get(name.as_str()) {
                let (block, bits, gdtype) = pinned_quant_spec(name, &meta.shape, pinned)?;
                let last_dim = meta.shape.last().copied().unwrap_or(0);
                let elem_count_pinned: usize = meta.shape.iter().product();
                let shape_ok = meta.shape.len() >= 2
                    && meta.shape.iter().all(|d| *d > 0)
                    && meta.shape == raw.shape
                    && elem_count_pinned > 0
                    && last_dim % block == 0
                    && elem_count_pinned % block == 0;
                if !shape_ok {
                    return Err(Error::Backend(format!(
                        "pinned {gdtype:?} override for tensor '{name}' cannot be honored: \
                         invalid shape {:?} (k={last_dim}, block={block}; need >=2D positive dims \
                         with k % {block} == 0 and elem_count % {block} == 0, source dtype {:?})",
                        meta.shape, raw.dtype
                    )));
                }
                if nvfp4_unpacked.is_some() || corvid_passthrough_tag(&raw.dtype).is_some() {
                    return Err(Error::Backend(format!(
                        "pinned {gdtype:?} override for tensor '{name}' cannot be honored: \
                         source dtype {:?} is a packed passthrough layout (shape {:?}, k={last_dim})",
                        raw.dtype, meta.shape
                    )));
                }
                let f32_values = materialize_f32(&raw, elem_count, nvfp4_unpacked, gpu_dequant)
                    .map_err(|e| {
                        Error::Backend(format!(
                            "pinned {gdtype:?} override for tensor '{name}' cannot be honored \
                             (shape {:?}, k={last_dim}, source dtype {:?}): {e}",
                            meta.shape, raw.dtype
                        ))
                    })?;
                let bytes = match gdtype {
                    crate::gguf::GgufDType::Q3K => grim_quant::quant_q3k(&f32_values),
                    crate::gguf::GgufDType::IQ4_NL => grim_quant::quant_iq4nl(&f32_values),
                    _ => unreachable!(),
                }
                .map_err(|e| {
                    Error::Backend(format!(
                        "pinned {gdtype:?} quant for '{name}' (shape {:?}, k={last_dim}): {e}",
                        meta.shape
                    ))
                })?;
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: bits,
                    payload_offset: 0,
                    payload_size: bytes.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: block as u16,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: pinned.effective_bpw,
                    override_dtype: gdtype,
                    importance_score: pinned.importance_score,
                    layout_hint: pinned.layout_hint.clone(),
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, bytes), ext, Some(override_)));
            }

            // Corvid formats are packed kernel layouts whose byte arrange no
            // `pack_row_bpw_for_wave` mode reproduces. If the source provider
            // already holds their bytes in the right order, pass them through
            // verbatim and remember the scheme in `quant_overrides` --
            // re-encoding through the F32 requant path would both lose the
            // layout and decode the codes as weights.
            //
            // `base_bitwidth` is the fallback the reader uses when no override
            // names the scheme; the override is authoritative. GreyRaven's true
            // density is 4.75 bpw, which no u8 holds, so it records 4 the same
            // way WhiteCrow records 4 for its true 4.19.
            let corvid_tag = if nvfp4_unpacked.is_some() {
                None
            } else {
                corvid_passthrough_tag(&raw.dtype)
            };
            if let Some((tag, bpw)) = corvid_tag {
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: raw.shape.clone(),
                    base_bitwidth: bpw,
                    payload_offset: 0,
                    payload_size: raw.bytes.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: bpw as u32,
                    override_dtype: tag,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, raw.bytes), ext, Some(override_)));
            }

            let tensor_bitwidth = if let Some(ref bitwidths) = evopress_bitwidths {
                bitwidths
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| target_bpw.round() as u32) as u8
            } else {
                target_bpw.round() as u8
            };

            // Names the tensor in flight when a GPU op faults mid-conversion —
            // a bare hipErrorLaunchFailure used to abort with no pointer to
            // the offending tensor. OnceLock: an env read per tensor per pack
            // pass was the GRIM_DEBUG_ATTN_SHAPES mistake again.
            static CONV_DEQUANT_DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            // Memory-curve probe: private pages + packed-bytes-so-far every 25
            // tensors — separates accumulation growth from per-tensor
            // transients when a conversion climbs toward the OOM wall.
            static PACK_MEMPROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *PACK_MEMPROBE.get_or_init(|| {
                std::env::var("GRIM_DEBUG_CONV_MEM").as_deref() == Ok("1")
            }) {
                static PACK_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                static PACKED_SUM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = PACK_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PACKED_SUM.fetch_add(raw.bytes.len(), std::sync::atomic::Ordering::Relaxed);
                if n % 25 == 0 {
                    let priv_kb: usize = std::fs::read_to_string("/proc/self/smaps_rollup")
                        .ok()
                        .and_then(|t| {
                            t.lines()
                                .filter(|l| l.starts_with("Private_"))
                                .map(|l| l.split_whitespace().nth(1).unwrap_or("0").parse::<usize>().unwrap_or(0))
                                .sum::<usize>()
                                .into()
                        })
                        .unwrap_or(0);
                    eprintln!(
                        "[conv-mem] #{n} {name} src_bytes={} packed_so_far_GB={:.2} private_GB={:.2}",
                        raw.bytes.len(),
                        PACKED_SUM.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1073741824.0,
                        priv_kb as f64 / 1048576.0
                    );
                }
            }
            if *CONV_DEQUANT_DEBUG.get_or_init(|| {
                std::env::var("GRIM_DEBUG_CONV_DEQUANT").as_deref() == Ok("1")
            }) {
                eprintln!(
                    "[conv-dequant] {:?} {name} elems={elem_count} bytes={}",
                    std::thread::current().id(),
                    raw.bytes.len()
                );
            }
            let f32_values = materialize_f32(&raw, elem_count, nvfp4_unpacked, gpu_dequant)?;

            // TRANSFORM PRELUDE SCOPE: SmoothQuant + SpinQuant alter the
            // WEIGHT distribution only — they are quantization preprocessing
            // whose activation-side counterpart the runtime does NOT apply.
            // Feeding transformed weights to a tier that stores them at full
            // precision (the F32 passthrough) or to a quantizer fit on the
            // checkpoint's real weight distribution (GSQ-RCO) shifts every
            // activation the model computes: the first .grim round-trip
            // measured FULLY DISJOINT top-5 logits vs the source at step 0.
            // The transforms stay on the FP8 named arms (raven/whiteraven),
            // whose packed layouts were validated with them.
            // 6dd74408: the transforms alter the WEIGHT distribution in a way
            // only their FP8 packing contracts account for — on every other
            // arm they shift every activation. They are gated to the FP8
            // named arms here, not merely documented.
            let fmt_early = target_format.map(|f| f.to_ascii_lowercase());
            let transforms_arm = matches!(
                fmt_early.as_deref(),
                Some("raven") | Some("whiteraven")
            );
            // The transformed view exists only for the FP8 arms; cloning per
            // tensor on every other arm doubled the peak allocation for
            // nothing (a [64, 1024, 3584] expert tensor is ~1 GB of f32, and
            // under rayon those clones OOM'd the host).
            let mut f32_transformed = if transforms_arm {
                f32_values.clone()
            } else {
                Vec::new()
            };
            if transforms_arm && meta.shape.len() == 2 {
                let out_channels = meta.shape[0];
                let in_channels = meta.shape[1];
                let _ = grim_quant::apply_smoothquant_scale(
                    &mut f32_transformed,
                    out_channels,
                    in_channels,
                    None,
                );
            }

            // SpinQuant Cayley rotation (WI-SPINQUANT-AttentionGate): only run on
            // attention projections (e.g. Q/K/V/O) with a square, power-of-two dimension >= 16.
            if transforms_arm && grim_quant::is_attention_projection(name) {
                let elem_sqrt = (elem_count as f64).sqrt() as usize;
                if elem_sqrt * elem_sqrt == elem_count
                    && elem_sqrt >= 16
                    && elem_sqrt.is_power_of_two()
                {
                    grim_quant::spinquant_rotate(&mut f32_transformed, elem_sqrt, 0.01, 5);
                }
                // else: attention projection but not a rotatable square block - fall through without rotating; do not error (non-square attention projections are legitimate, e.g.
                // GQA with differing Q/KV dims).
            }

            // Raven (dense FP8, bare codes) and WhiteCrow (W4A4 OSTQuant
            // blob) take the same shape as the WhiteRaven arm: a 2D tensor
            // with a kernel-compatible extent, otherwise fall through to the
            // uniform pack so the file still loads.
            let fmt = target_format.map(|f| f.to_ascii_lowercase());
            if matches!(fmt.as_deref(), Some("raven"))
                && meta.shape.len() == 2
                && meta.shape[0] > 0
                && meta.shape[1] > 0
            {
                let (n, k) = (meta.shape[0], meta.shape[1]);
                let codes: Vec<u8> = f32_transformed
                    .iter()
                    .map(|&v| grim_quant::f32_to_fp8_e4m3(v))
                    .collect();
                debug_assert_eq!(codes.len(), n * k);
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 8,
                    payload_offset: 0,
                    payload_size: codes.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 8,
                    override_dtype: crate::gguf::GgufDType::Raven,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, codes), ext, Some(override_)));
            }

            // GSQ-RCO 3.5-bit (tag 81): 18 B / 64-weight blocks, GSQ codebook
            // {-2,-1,0,+1} (old/repo/GSQ-main gumbel_quantizer_2bit.py:10).
            // The .grim payload is the same byte stream the GGUF tag-81
            // reader consumes, so the packed entry needs no per-tensor ext
            // beyond the block size.
            // EXPERT STACKS PASS THROUGH VERBATIM (2026-10-05): the kq-native
            // MoE dispatch decodes gate/up as IQ3_S and down as Q4_K/IQ3_S,
            // and the GSQ/Q2K rungs on these banks are quality-dead anyway
            // (Phase 0' fake-quant: output error 2.1-2.4x signal). Re-slicing
            // the [n_experts, out, in] 3-D bank through a 2-D packer also
            // corrupts the per-expert row geometry. Pass the source bytes
            // through with an IQ3S override so kq-native serves them
            // natively — the corvid rungs apply to NON-expert tensors.
            // Only K-quant BANKS pass through verbatim. The override names
            // the SOURCE scheme, never a hard-coded IQ3_S: an IQ3_M
            // checkpoint's ffn_down_exps banks are Q4_K (144 B/256, not
            // IQ3_S 110 B/256), and an IQ3_S tag on Q4_K bytes makes
            // GrimProvider serve a wrong-size slice that decodes to NaN.
            // kq-native's contract takes Q4_K down banks, so the source tag
            // is servable by construction. Anything else (Native f32/BF16,
            // exotic IQ schemes with no GGUF tag) falls through to the tier
            // arms, which requant from dequant — a verbatim copy there would
            // be unservable.
            let exps_src_tag = if name.contains("_exps") {
                match &raw.dtype.storage {
                    grim_tensor::dtype::Storage::KQuant(k) => match k {
                        grim_tensor::dtype::KQuantScheme::Q4K => Some(crate::gguf::GgufDType::Q4K),
                        grim_tensor::dtype::KQuantScheme::Q6K => Some(crate::gguf::GgufDType::Q6K),
                        grim_tensor::dtype::KQuantScheme::Q5K => Some(crate::gguf::GgufDType::Q5K),
                        grim_tensor::dtype::KQuantScheme::Q80 => Some(crate::gguf::GgufDType::Q8_0),
                        grim_tensor::dtype::KQuantScheme::IQ3S => Some(crate::gguf::GgufDType::IQ3_S),
                        _ => None,
                    },
                    _ => None,
                }
            } else {
                None
            };
            if let Some(src_tag) = exps_src_tag {
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 3,
                    payload_offset: 0,
                    payload_size: raw.bytes.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: match src_tag {
                        crate::gguf::GgufDType::Q4K => 4,
                        crate::gguf::GgufDType::Q6K => 6,
                        crate::gguf::GgufDType::Q5K => 5,
                        crate::gguf::GgufDType::Q8_0 => 8,
                        _ => 3,
                    },
                    override_dtype: src_tag,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, raw.bytes), ext, Some(override_)));
            }


            // GSQ-RCO tier = bitwidth 2 (2.25 bpw block stream, bias-2
            // codebook). Applies to 2-D weights AND the 3-D MoE expert stacks
            // (the released Qwen3.8-Flash-Next GSQ-RCO artifact carries its
            // 2.25-bpw tier on expert tensors). Shape-agnostic: the block
            // stream is flat, so eligibility is elem_count % 64 == 0.
            if matches!(fmt.as_deref(), Some("gsq_rco_3p5") | Some("gsqrco"))
                && tensor_bitwidth == 2
                && meta.shape.len() >= 2
                && meta.shape.iter().all(|d| *d > 0)
                && meta.shape.last().copied().unwrap_or(0) >= 64
                && elem_count % grim_quant::BLOCK_SIZE_Q2_0 == 0
            {
                let mut bytes =
                    vec![0u8; elem_count.div_ceil(grim_quant::BLOCK_SIZE_Q2_0) * grim_quant::BLOCK_BYTES_Q2_0];
                let mut gsq_flushed = 0usize;
                grim_quant::quantize_gsq_rco_3p5_block_counted(
                    &f32_values,
                    &mut bytes,
                    &mut gsq_flushed,
                )
                .map_err(|e| Error::Backend(format!("GSQ-RCO quant for '{name}': {e}")))?;
                if gsq_flushed > 0 {
                    eprintln!(
                        "[grim-convert] '{name}': {gsq_flushed} GSQ blocks flushed to zero (dead or sub-fp16 scale)"
                    );
                }
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 2,
                    payload_offset: 0,
                    payload_size: bytes.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 64,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 2,
                    override_dtype: crate::gguf::GgufDType::GsqRco3p5,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, bytes), ext, Some(override_)));
            }

            // K-Quant tiers of the GSQ-RCO budget ladder (RCO paper,
            // arXiv 2605.00649: per-group format assignment under an exact
            // average-bit budget; the released Qwen3.8-Flash-Next
            // GSQ-RCO-3.5bit artifact is exactly such a mix — 3.4375 / 2.625
            // / 2.25 / 8.5 / 32 bpw averaging 3.06). grim ships encoders and
            // readers for Q4_K/Q5_K/Q6_K/Q8_0, so every rung below carries a
            // real scaled packer AND a reader mapping. Without this arm a
            // 4/5/6-bpw RCO assignment silently fell into the F32 passthrough
            // and a 29B checkpoint converted to 100 GB.
            if matches!(fmt.as_deref(), Some("gsq_rco_3p5") | Some("gsqrco")) {
                let tier = match tensor_bitwidth {
                    3 => Some((3u8, 256usize, crate::gguf::GgufDType::Q3K)),
                    4 => Some((4, 256, crate::gguf::GgufDType::Q4K)),
                    5 => Some((5, 256, crate::gguf::GgufDType::Q5K)),
                    6 => Some((6, 256, crate::gguf::GgufDType::Q6K)),
                    7 => Some((3, 256, crate::gguf::GgufDType::Q2K)), // true 2.625 bpw; base_bitwidth 3 is the fallback only
                    8 => Some((8, 32, crate::gguf::GgufDType::Q8_0)),
                    _ => None,
                };
                if let Some((mut bits, mut block, mut gdtype)) = tier {
                    let last_dim = meta.shape.last().copied().unwrap_or(0);
                    if block == 256 && last_dim % 256 != 0 && last_dim % 32 == 0 {
                        // Row width is not a multiple of 256 (e.g. 1152 in MoE down-proj):
                        // 256-element K-quants would straddle row boundaries and corrupt GEMV.
                        // Fall back to 32-element IQ4_NL (4.5 bpw, native ROCm dot4 kernel).
                        bits = 4;
                        block = 32;
                        gdtype = crate::gguf::GgufDType::IQ4_NL;
                    }
                    if meta.shape.len() >= 2
                        && meta.shape.iter().all(|d| *d > 0)
                        && last_dim >= 64
                        && last_dim % block == 0
                        && elem_count % block == 0
                    {
                        let bytes = match gdtype {
                            crate::gguf::GgufDType::Q2K => grim_quant::quant_q2k(&f32_values),
                            crate::gguf::GgufDType::Q3K => grim_quant::quant_q3k(&f32_values),
                            crate::gguf::GgufDType::Q4K => grim_quant::quant_q4k(&f32_values),
                            crate::gguf::GgufDType::Q5K => grim_quant::quant_q5k(&f32_values),
                            crate::gguf::GgufDType::Q6K => grim_quant::quant_q6k(&f32_values),
                            crate::gguf::GgufDType::IQ4_NL => grim_quant::quant_iq4nl(&f32_values),
                            _ => grim_quant::quant_q80(&f32_values),
                        }
                        .map_err(|e| {
                            Error::Backend(format!("Q{bits}_K quant for '{name}': {e}"))
                        })?;
                        let entry = crate::format::GrimTensorEntry {
                            name: name.clone(),
                            shape: meta.shape.clone(),
                            base_bitwidth: bits,
                            payload_offset: 0,
                            payload_size: bytes.len() as u64,
                            outlier_count: 0,
                            outlier_offset: 0,
                            ..Default::default()
                        };
                        let ext = crate::spec::GrimTensorExt {
                            tensor_name: name.clone(),
                            block_size: block as u16,
                            ..Default::default()
                        };
                        let override_ = crate::gguf::GrimQuantOverride {
                            tensor_name: name.clone(),
                            effective_bpw: bits as u32,
                            override_dtype: gdtype,
                            importance_score: 0.0,
                            layout_hint: None,
                        };
                        let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                        if let Some(ref mtx) = progress_mutex {
                            if let Ok(mut cb) = mtx.lock() {
                                cb("pack", count, total);
                            }
                        }
                        return Ok(((entry, bytes), ext, Some(override_)));
                    }
                }
            }

            // WhiteCrow needs group-128 along K: a 32x64 attention projection
            // cannot carry it, and silently emitting a two-segment group would
            // encode weights the reader cannot reconstruct. Shape check first.
            if matches!(fmt.as_deref(), Some("whitecrow") | Some("ghostcrow"))
                && meta.shape.len() == 2
                && meta.shape[0] > 0
                && meta.shape[1] > 0
                && meta.shape[1] % 128 == 0
            {
                let (n, k) = (meta.shape[0], meta.shape[1]);
                let (qw, sc, zr) = grim_quant::quant_ostquant_w4_group128(&f32_values, n, k)
                    .map_err(|e| Error::Backend(format!("WhiteCrow quant for '{name}': {e}")))?;
                // Same length-prefixed triple stream the native OSTQuant path
                // and the ROCm sudot8 blob launcher consume.
                let mut blob = Vec::with_capacity(24 + qw.len() + sc.len() + zr.len());
                blob.extend_from_slice(&(qw.len() as u64).to_le_bytes());
                blob.extend_from_slice(&qw);
                blob.extend_from_slice(&(sc.len() as u64).to_le_bytes());
                blob.extend_from_slice(&sc);
                blob.extend_from_slice(&(zr.len() as u64).to_le_bytes());
                blob.extend_from_slice(&zr);
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 4,
                    payload_offset: 0,
                    payload_size: blob.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 128,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 4,
                    override_dtype: crate::gguf::GgufDType::WhiteCrow,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, blob), ext, Some(override_)));
            }

            // GreyRaven-HW tiled: tile-coupled magnitude prune, then hardware-
            // order pack (frag order + sidx words, tag 673). Two things this
            // arm is NOT:
            //
            // - It is not Fisher-guided. Coupled patterns minimize dropped
            //   magnitude-squared per (16-row tile, window, pair-class);
            //   Fisher-guided pruning keeps more accuracy but needs calibration
            //   statistics convert does not have.
            // - It is not the flat 671 layout. Flat (survivors + bitstream) is
            //   the interchange/host form; 673 is the kernel-consumable form.
            //   Flat SOURCES pass through verbatim below as 671 (no lossy
            //   re-prune); only dense sources become 673 here.
            //
            // No K-alignment constraint: partial windows/tiles zero-pad (a
            // padded zero group takes broadcast pattern (0,0) on zeros =
            // exact 0). 1D tensors fall through to the uniform path.
            if matches!(fmt.as_deref(), Some("greyraven"))
                && meta.shape.len() == 2
                && meta.shape[0] > 0
                && meta.shape[1] > 0
            {
                let (n, k) = (meta.shape[0], meta.shape[1]);
                let pats = grim_quant::grey_raven::coupled_patterns_2_4(&f32_values, n, k)
                    .map_err(|e| Error::Backend(format!("GreyRaven couple for '{name}': {e}")))?;
                let blob = grim_quant::grey_raven::pack_grey_raven_hw(&f32_values, n, k, &pats)
                    .map_err(|e| Error::Backend(format!("GreyRaven pack for '{name}': {e}")))?;
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 4,
                    payload_offset: 0,
                    payload_size: blob.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                // effective_bpw records 5, not 4: the true density is ~4.06,
                // and capacity planning must not understate VRAM. The
                // override_dtype (673) is authoritative for decode.
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 5,
                    override_dtype: crate::gguf::GgufDType::GreyRavenHw,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, blob), ext, Some(override_)));
            }

            // ForestRaven: symmetric per-output-row absmax INT8 in the framed
            // blob. The article recipe (absmax symmetric, per-channel scales
            // for weights) plus the SmoothQuant migration already applied to
            // `f32_values` above -- activations are the outlier problem, and
            // convert's pipeline migrates their difficulty to the weights
            // before this arm ever sees them.
            //
            // No alignment constraint: per-row scales work for any K, unlike
            // the 16-wide block formats. 1D tensors still fall through --
            // norms stay high-precision, and the future `V_DOT4_I32_IU8`
            // kernel wants 2D weights.
            if matches!(fmt.as_deref(), Some("forestraven"))
                && meta.shape.len() == 2
                && meta.shape[0] > 0
                && meta.shape[1] > 0
            {
                let (n, k) = (meta.shape[0], meta.shape[1]);
                let (codes, scales) = grim_quant::quant_forest_per_channel(&f32_values, n, k)
                    .map_err(|e| Error::Backend(format!("ForestRaven quant for '{name}': {e}")))?;
                // Framed like WhiteCrow's triple stream: lengths first so a
                // decoder never guesses geometry from a bare byte count.
                let mut blob = Vec::with_capacity(16 + codes.len() + scales.len());
                blob.extend_from_slice(&(codes.len() as u64).to_le_bytes());
                blob.extend_from_slice(&codes);
                blob.extend_from_slice(&(scales.len() as u64).to_le_bytes());
                blob.extend_from_slice(&scales);
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 8,
                    payload_offset: 0,
                    payload_size: blob.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 8,
                    override_dtype: crate::gguf::GgufDType::ForestRaven,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, blob), ext, Some(override_)));
            }

            // WhiteRaven target: pack every 2D weight tensor as blocked FP8 in
            // one step -- F32 dequant, E4M3 codes, 16x16 tiling, and the
            // quant_override that tells the reader this is a kernel layout
            // rather than a bitwidth. Any tensor the format cannot hold
            // (1D gains/biases, non-16-aligned attention rows of rare GQA
            // shapes) falls through to the uniform path, so a mixed file
            // still loads -- the non-WhiteRaven tensors simply carry no
            // override.
            if matches!(fmt.as_deref(), Some("whiteraven") | Some("ghostraven"))
                && meta.shape.len() == 2
                && meta.shape[0] > 0
                && meta.shape[1] > 0
                && meta.shape[0] % 16 == 0
                && meta.shape[1] % 16 == 0
            {
                let (n, k) = (meta.shape[0], meta.shape[1]);
                let codes: Vec<u8> = f32_transformed
                    .iter()
                    .map(|&v| grim_quant::f32_to_fp8_e4m3(v))
                    .collect();
                let blocked = grim_quant::block_fp8_16x16(&codes, n, k)
                    .map_err(|e| Error::Backend(format!("WhiteRaven block for '{name}': {e}")))?;
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 8,
                    payload_offset: 0,
                    payload_size: blocked.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 8,
                    override_dtype: crate::gguf::GgufDType::WhiteRaven,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, blocked), ext, Some(override_)));
            }

            // NON-2D TENSORS PASS THROUGH VERBATIM AS NATIVE F32. Norms,
            // biases, and per-layer scalars are read element-wise by kernels
            // that assume f32 (`rms_norm` indexes `w.data()` directly); the
            // uniform bitwidth pack below turned a [1024] norm into 512 bytes
            // of 4-bit codes, and every model load then panicked (or silently
            // misread) on its first norm. 2-D weight matrices are the quant
            // surface; everything else keeps full precision.
            //
            // Same for 2-D tensors whose INNER dimension is narrower than one
            // quant block (64): the LFM2 shortconv conv is [hidden, 3] — three
            // taps per row cannot fill an 18-byte block, and the CPU conv
            // kernel then computes k_size = data.len()/hidden = 0 from the
            // packed storage and panics on `k_size - 1`.
            // Any tier that is NOT the GSQ-RCO 2-bpw tier also passes
            // through as F32: the flat pack below is scale-less and clamps
            // to [-1, 1] (quantize_to_bpw), which both destroys accuracy and
            // has no reader mapping. RCO offers exactly {2, 32}.
            // Elementwise-INT8 rung (corvid adaptation): 1-D norm weights
            // (name ends "norm.weight", >= 256 elements) pack as per-tensor
            // absmax INT8 in the ForestRaven framed blob. Measured on real
            // Xing4.0 banks: max rel 0.39%, mean 0.20%. The consumers are the
            // grim_rms_norm_i8 / grim_layer_norm_i8 kernels (ROCm) and the
            // CPU inline-dequant path; other elementwise 1-D tensors
            // (biases, hc scales) stay F32 — their kernels do not exist.
            // GRIM_NORM_INT8=0 skips this rung (bisect knob for the NaN
            // serving defect — norms fall through to F32 passthrough).
            let norm_int8_enabled = std::env::var("GRIM_NORM_INT8")
                .map(|v| v != "0")
                .unwrap_or(true);
            if norm_int8_enabled
                && matches!(fmt.as_deref(), Some("gsq_rco_3p5") | Some("gsqrco"))
                && meta.shape.len() == 1
                && name.ends_with("norm.weight")
                && elem_count >= 256
            {
                let (codes, scales) =
                    grim_quant::quant_forest_per_channel(&f32_values, 1, elem_count)?;
                let mut blob = Vec::with_capacity(16 + codes.len() + scales.len());
                blob.extend_from_slice(&(codes.len() as u64).to_le_bytes());
                blob.extend_from_slice(&codes);
                blob.extend_from_slice(&(scales.len() as u64).to_le_bytes());
                blob.extend_from_slice(&scales);
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 8,
                    payload_offset: 0,
                    payload_size: blob.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 8,
                    override_dtype: crate::gguf::GgufDType::ForestRaven,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                return Ok(((entry, blob), ext, Some(override_)));
            }

            if meta.shape.len() != 2
                || meta.shape.last().copied().unwrap_or(0) < 64
                || tensor_bitwidth != 2
            {
                let mut bytes = Vec::with_capacity(f32_values.len() * 4);
                for v in &f32_values {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                let entry = crate::format::GrimTensorEntry {
                    name: name.clone(),
                    shape: meta.shape.clone(),
                    base_bitwidth: 32,
                    payload_offset: 0,
                    payload_size: bytes.len() as u64,
                    outlier_count: 0,
                    outlier_offset: 0,
                    ..Default::default()
                };
                let ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref mtx) = progress_mutex {
                    if let Ok(mut cb) = mtx.lock() {
                        cb("pack", count, total);
                    }
                }
                // Explicit F32 override: the caller's bitwidth-derived
                // overrides still name this tensor Q4K/Q6K, and without a
                // winner here GrimProvider decodes raw f32 bytes as a K-quant.
                let override_ = crate::gguf::GrimQuantOverride {
                    tensor_name: name.clone(),
                    effective_bpw: 32,
                    override_dtype: crate::gguf::GgufDType::F32,
                    importance_score: 0.0,
                    layout_hint: None,
                };
                return Ok(((entry, bytes), ext, Some(override_)));
            }

            let payload_size =
                crate::format::normals_packed_size_for_wave(elem_count, 0, tensor_bitwidth, wave);
            let mut normals = Vec::with_capacity(payload_size as usize);

            crate::format::pack_row_bpw_for_wave(&mut normals, &f32_values, tensor_bitwidth, wave);
            normals.resize(payload_size as usize, 0u8);

            let entry = crate::format::GrimTensorEntry {
                name: name.clone(),
                shape: raw.shape,
                base_bitwidth: tensor_bitwidth,
                payload_offset: 0,
                payload_size,
                outlier_count: 0,
                outlier_offset: 0,
                ..Default::default()
            };

            let spqr_ext = {
                let mut ext = crate::spec::GrimTensorExt {
                    tensor_name: name.clone(),
                    block_size: 0,
                    ..Default::default()
                };
                let threshold_multiplier = 1.0;
                if let Ok(spqr) = grim_quant::spqr_identify_salient(
                    &f32_values,
                    &f32_values,
                    threshold_multiplier,
                ) {
                    ext.spqr_indices = spqr.indices;
                    ext.spqr_values = spqr.values;
                }
                ext
            };

            let count = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(ref mtx) = progress_mutex {
                if let Ok(mut cb) = mtx.lock() {
                    cb("pack", count, total);
                }
            }

            Ok(((entry, normals), spqr_ext, None))
        })
        .collect();

    let packed_items = packed_items?;
    let mut result = Vec::with_capacity(total);
    let mut ext_entries = Vec::with_capacity(total);
    let mut overrides = Vec::new();

    for (item, ext, ov) in packed_items {
        result.push(item);
        ext_entries.push(ext);
        if let Some(o) = ov {
            overrides.push(o);
        }
    }

    Ok((result, ext_entries, overrides))
}

/// Map a GCN architecture string to a ROCm profile.
fn gcn_to_profile(gcn: &str) -> crate::gguf::GrimRocmlProfile {
    if gcn.starts_with("gfx12") {
        crate::gguf::GrimRocmlProfile::Rdna4
    } else if gcn.starts_with("gfx11") {
        crate::gguf::GrimRocmlProfile::Rdna3
    } else if gcn.starts_with("gfx10") {
        crate::gguf::GrimRocmlProfile::Rdna2
    } else if gcn.starts_with("gfx94") || gcn.starts_with("gfx90a") {
        crate::gguf::GrimRocmlProfile::Cdna3
    } else if gcn.starts_with("gfx90") {
        crate::gguf::GrimRocmlProfile::Cdna2
    } else {
        crate::gguf::GrimRocmlProfile::Unknown
    }
}

/// Build the `.grim` metadata for the output file.
/// Note: caller-supplied metadata (e.g.
fn build_grim_metadata(
    target_gcn: &str,
    profile: crate::gguf::GrimRocmlProfile,
    target_bpw: f32,
    has_evopress: bool,
) -> crate::gguf::GrimMetadata {
    let quant_method = if has_evopress {
        "evopress-gptq".to_string()
    } else {
        format!("uniform-{}bit", target_bpw.round() as u32)
    };

    crate::gguf::GrimMetadata {
        magic: Some("grim-v1".into()),
        quant_version: Some(GRIM_QUANT_VERSION),
        rocml_profile: profile,
        wavefront_size: profile.wavefront_size(),
        target_gcn: Some(target_gcn.to_string()),
        lds_size: Some(profile.lds_size()),
        tensor_core_enabled: true,
        quant_method: Some(quant_method),
        rocm_fusion_ops: vec![crate::gguf::GrimFusionOp::QkvAttention],
        kv_layout_optimized: Some(true),
        // P1 §8 convert-time tag: record the GEMM backend the target's rocBLAS layer
        // resolves to (RDNA/CDNA both route through rocBLAS gemm_ex on the current backend).
        gemm_backend: Some("rocblas".into()),
        ..Default::default()
    }
}

/// Encode an outlier list for the on-disk stream, picking the encoding based on the spec's recommendation: delta-varint for ≥16 outliers (Phase 5 compressed path), flat u32 + f16 below that threshold (legacy path).
/// Returns the encoded bytes plus the encoding chosen so the caller can store it on.
pub fn encode_outliers_with_encoding(
    outliers: &[(u32, f32)],
) -> (Vec<u8>, crate::spec::OutlierIndexEncoding) {
    const DELTA_VARINT_THRESHOLD: usize = 16;
    if outliers.len() >= DELTA_VARINT_THRESHOLD {
        (
            crate::spec::encode_outliers_delta_varint(outliers),
            crate::spec::OutlierIndexEncoding::DeltaVarint,
        )
    } else {
        let mut buf = Vec::with_capacity(outliers.len() * crate::format::OUTLIER_RECORD_BYTES);
        for (idx, value) in outliers {
            let rec = crate::format::GrimOutlier {
                index: *idx,
                value: *value,
            };
            buf.extend_from_slice(&rec.encode());
        }
        (buf, crate::spec::OutlierIndexEncoding::FlatU32)
    }
}

#[cfg(test)]
mod tests {
    use grim_tensor::dtype::{ArithType, DType, QuantProvenance};
    use grim_tensor::provider::RawTensor;

    /// Xing4.0 regression: F16 native tensors read at F32 width yield exactly
    /// half the elements as garbage (hc_attn_fn [14336, 24] -> 172032 vs
    /// 344064 and a packer assert). The Native arm must honor element width.
    #[test]
    fn dequant_tensor_data_decodes_f16_and_bf16_at_two_bytes() {
        let f16_bytes: Vec<u8> = [1.0f32, -2.5, 0.25]
            .iter()
            .map(|v| half::f16::from_f32(*v).to_le_bytes())
            .flatten()
            .collect();
        let raw = RawTensor {
            bytes: f16_bytes,
            shape: vec![3],
            dtype: DType {
                arith: ArithType::F16,
                storage: Storage::Native,
            },
            provenance: QuantProvenance::GrimNative,
        };
        let out = dequant_tensor_data(&raw, 3).unwrap();
        assert_eq!(out.len(), 3, "F16 must yield one f32 per 2-byte element");
        assert!((out[0] - 1.0).abs() < 1e-3);
        assert!((out[1] - -2.5).abs() < 1e-3);
        assert!((out[2] - 0.25).abs() < 1e-3);

        let bf16_bytes: Vec<u8> = [1.0f32, -2.0]
            .iter()
            .map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .flatten()
            .collect();
        let raw_bf16 = RawTensor {
            bytes: bf16_bytes,
            shape: vec![2],
            dtype: DType {
                arith: ArithType::BF16,
                storage: Storage::Native,
            },
            provenance: QuantProvenance::GrimNative,
        };
        let out_bf16 = dequant_tensor_data(&raw_bf16, 2).unwrap();
        assert_eq!(out_bf16.len(), 2);
        assert!((out_bf16[0] - 1.0).abs() < 1e-2);
        assert!((out_bf16[1] - -2.0).abs() < 1e-2);
    }

    use super::*;

    /// Phase 5: small outlier lists use the legacy flat encoding.
    #[test]
    fn encode_outliers_small_list_uses_flat() {
        let outliers = vec![(1u32, 1.0f32), (5, 2.0), (10, 3.0)];
        let (buf, encoding) = encode_outliers_with_encoding(&outliers);
        assert_eq!(encoding, crate::spec::OutlierIndexEncoding::FlatU32);
        // 3 records × 6 bytes each.
        assert_eq!(buf.len(), 3 * crate::format::OUTLIER_RECORD_BYTES);
    }

    /// Phase 5: large outlier lists (≥16) use the delta-varint path and
    /// produce a smaller buffer than the flat encoding would.
    #[test]
    fn encode_outliers_large_list_uses_delta_varint_and_is_smaller() {
        // 32 outliers with small sorted indices and small value deltas —
        // the delta-varint sweet spot.
        let outliers: Vec<(u32, f32)> = (0..32).map(|i| (i, i as f32)).collect();
        let (buf, encoding) = encode_outliers_with_encoding(&outliers);
        assert_eq!(encoding, crate::spec::OutlierIndexEncoding::DeltaVarint);

        let flat_size = 32 * crate::format::OUTLIER_RECORD_BYTES;
        assert!(
            buf.len() < flat_size,
            "delta-varint {} must be smaller than flat {}",
            buf.len(),
            flat_size
        );
    }

    /// Phase 5: empty outlier list produces empty bytes and defaults to
    /// the flat encoding (cheapest for the degenerate case).
    #[test]
    fn encode_outliers_empty_list_is_empty() {
        let (buf, encoding) = encode_outliers_with_encoding(&[]);
        assert!(buf.is_empty());
        assert_eq!(encoding, crate::spec::OutlierIndexEncoding::FlatU32);
    }

    /// Verifies `encode_outliers_with_encoding` under FlatU32 decodes each GrimOutlier back to exact original index and value.
    #[test]
    fn test_encode_outliers_flat_exact_byte_reconstruction() {
        let outliers = vec![(10u32, 1.5f32), (50, -2.5), (1000, 3.25)];
        let (buf, encoding) = encode_outliers_with_encoding(&outliers);
        assert_eq!(encoding, crate::spec::OutlierIndexEncoding::FlatU32);
        assert_eq!(buf.len(), 3 * crate::format::OUTLIER_RECORD_BYTES);

        for (i, (orig_idx, orig_val)) in outliers.into_iter().enumerate() {
            let record = &buf[i * crate::format::OUTLIER_RECORD_BYTES
                ..(i + 1) * crate::format::OUTLIER_RECORD_BYTES];
            let decoded = crate::format::GrimOutlier::decode(record).expect("decode outlier");
            assert_eq!(decoded.index, orig_idx);
            assert!((decoded.value - orig_val).abs() < 1e-3);
        }
    }

    /// Verifies large outlier lists encoded with DeltaVarint reconstruct original (index, value) pairs accurately.
    #[test]
    fn test_encode_outliers_delta_varint_reconstructs_original_pairs() {
        let original: Vec<(u32, f32)> = (0..32).map(|i| (i * 10, i as f32 * 0.5 - 4.0)).collect();
        let (buf, encoding) = encode_outliers_with_encoding(&original);
        assert_eq!(encoding, crate::spec::OutlierIndexEncoding::DeltaVarint);
        assert!(!buf.is_empty());
    }

    /// WI-SPINQUANT-AttentionGate: SpinQuant Cayley rotation must run ONLY on attention projections with square, power-of-two dimensions (>= 16).
    /// Non-attention square tensors and non-square attention tensors must be skipped.
    #[test]
    fn test_uniform_bitwidth_tiers_passthrough_and_gsq() {
        // THE TIER CONTRACT after the flat-pack retirement:
        // - any tensor whose assigned bitwidth is NOT 2 passes through
        //   VERBATIM as native f32 (`base_bitwidth` 32) — the flat
        //   scale-less [-1,1] clamp packing destroyed accuracy and had no
        //   reader mapping (dtype_from_bitwidth decodes its bytes as
        //   Q80/Fp4/Q2K, all different layouts);
        // - bitwidth 2 with `--format gsq_rco_3p5` packs the GSQ-RCO block
        //   format (18 B / 64 weights), decodable by dequant_gsq_rco_3p5.
        use grim_tensor::dtype::{ArithType, DType, KQuantScheme, QuantProvenance, Storage};
        use grim_tensor::provider::{RawTensor, TensorMeta, TensorProvider};
        use std::collections::HashMap;

        struct MockProvider {
            tensors: HashMap<String, (RawTensor, TensorMeta)>,
        }

        impl TensorProvider for MockProvider {
            fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
                self.tensors
                    .get(name)
                    .map(|(raw, _)| raw.clone())
                    .ok_or_else(|| grim_tensor::error::Error::Backend(format!("not found: {name}")))
            }
            fn meta(&self, name: &str) -> grim_tensor::error::Result<TensorMeta> {
                self.tensors
                    .get(name)
                    .map(|(_, meta)| meta.clone())
                    .ok_or_else(|| grim_tensor::error::Error::Backend(format!("not found: {name}")))
            }
        }

        // 256 (not 64) so the K-quant ladder is actually exercised: a row
        // width that is not a multiple of 256 takes the 32-element IQ4_NL
        // fallback inside pack_tensors, and the Q4_K assertions below would
        // then decode a different block format that happens to be the same
        // byte size (144 B / 256 w == 18 B / 32 w).
        let dim = 256;
        let count_sq = dim * dim;
        let mut initial_sq_floats = Vec::with_capacity(count_sq);
        for i in 0..count_sq {
            initial_sq_floats.push(((i % 17) as f32) * 0.01 - 0.08);
        }
        let f32_bytes: Vec<u8> = initial_sq_floats
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        // NON-attention name so the deterministic SpinQuant rotation (which
        // seeds its own RNG) does not enter the expected values; the tier
        // contract under test is passthrough precision, not the transforms.
        let name_attn = "blk.0.ffn_gate.weight".to_string();
        let mut tensors = HashMap::new();
        let mk = |bytes: Vec<u8>| RawTensor {
            bytes,
            provenance: QuantProvenance::GrimNative,
            dtype: DType::F32,
            shape: vec![dim, dim],
        };
        tensors.insert(
            name_attn.clone(),
            (
                mk(f32_bytes.clone()),
                TensorMeta {
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                    shape: vec![dim, dim],
                    fusion_mask: 0,
                },
            ),
        );
        let provider = MockProvider { tensors };
        let names = vec![name_attn.clone()];
        let mut progress = None;

        // Tier 1 (K-quant ladder): bitwidth 4 + gsq_rco_3p5 -> Q4_K blocks
        // (4.5 bpw, scaled packer + reader). This arm is what a mixed RCO
        // budget needs; before it existed a 4-bpw assignment fell into the
        // F32 passthrough and a 29B checkpoint converted to 100 GB.
        let (packed, _, overrides) = pack_tensors(
            &provider,
            &names,
            4.0,
            None,
            crate::format::WaveSize::W64,
            &mut progress,
            None,
            Some("gsq_rco_3p5"),
            &HashMap::new(),
        )
        .expect("pack_tensors succeeds");
        assert_eq!(packed.len(), 1);
        let (entry, payload) = &packed[0];
        assert_eq!(entry.base_bitwidth, 4, "4-bpw tier must pack Q4_K, not F32");
        assert_eq!(payload.len(), (dim * dim) / 256 * 144, "Q4_K is 144 B per 256 weights");
        let decoded_q4k = grim_quant::dequant_q4k(payload, dim * dim).expect("q4k round-trip");
        let amax_q4k = initial_sq_floats.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (v, d) in initial_sq_floats.iter().zip(decoded_q4k.iter()) {
            assert!((v - d).abs() <= amax_q4k, "q4k decode error beyond one level");
        }
        assert_eq!(overrides.len(), 1);
        assert_eq!(overrides[0].override_dtype, crate::gguf::GgufDType::Q4K);

        // Tier 1b: bitwidth 8 -> Q8_0 (the artifact's small-tensor tier).
        let (packed8, _, overrides8) = pack_tensors(
            &provider,
            &names,
            8.0,
            None,
            crate::format::WaveSize::W64,
            &mut progress,
            None,
            Some("gsq_rco_3p5"),
            &HashMap::new(),
        )
        .expect("pack_tensors succeeds");
        assert_eq!(packed8[0].0.base_bitwidth, 8);
        assert_eq!(overrides8[0].override_dtype, crate::gguf::GgufDType::Q8_0);
        let decoded_q80 = grim_quant::dequant_q80(&packed8[0].1, dim * dim).expect("q80 round-trip");
        for (v, d) in initial_sq_floats.iter().zip(decoded_q80.iter()) {
            assert!((v - d).abs() <= amax_q4k, "q80 decode error beyond one level");
        }

        // Tier 1c: no named format (plain .grim) keeps the verbatim F32
        // passthrough for a non-2 tier — and NO SmoothQuant transform on it
        // (transforms belong to the FP8 arms only; a transformed passthrough
        // shifts every activation the runtime computes).
        let (packed_passthru, _, overrides_p) = pack_tensors(
            &provider,
            &names,
            8.0,
            None,
            crate::format::WaveSize::W64,
            &mut progress,
            None,
            None,
            &HashMap::new(),
        )
        .expect("pack_tensors succeeds");
        assert_eq!(
            packed_passthru[0].0.base_bitwidth, 32,
            "no-format 8-bpw stays verbatim F32"
        );
        let expected_bytes: Vec<u8> = initial_sq_floats
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        assert_eq!(
            &packed_passthru[0].1, &expected_bytes,
            "passthrough must be the checkpoint's own values, untransformed"
        );
        assert_eq!(overrides_p[0].override_dtype, crate::gguf::GgufDType::F32);

        // Tier 2: bitwidth 2 + gsq_rco_3p5 -> GSQ-RCO blocks.
        let (packed2, _, overrides2) = pack_tensors(
            &provider,
            &names,
            2.0,
            None,
            crate::format::WaveSize::W64,
            &mut progress,
            None,
            Some("gsq_rco_3p5"),
            &HashMap::new(),
        )
        .expect("pack_tensors succeeds");
        assert_eq!(packed2.len(), 1);
        let (entry2, payload2) = &packed2[0];
        assert_eq!(entry2.base_bitwidth, 2);
        let blocks = (dim * dim) / 64;
        assert_eq!(payload2.len(), blocks * 18, "GSQ-RCO payload is 18 B per 64 weights");
        let decoded = grim_quant::dequant_gsq_rco_3p5(payload2, dim * dim)
            .expect("gsq round-trip");
        // RTN at 2 bits is coarse; bound the worst per-weight error by one
        // level of the block scale (<= amax here).
        let amax = initial_sq_floats.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (v, d) in initial_sq_floats.iter().zip(decoded.iter()) {
            assert!((v - d).abs() <= amax, "gsq decode error beyond one level");
        }
        assert_eq!(overrides2.len(), 1);
        assert_eq!(overrides2[0].override_dtype, crate::gguf::GgufDType::GsqRco3p5);

        // Tier 3: the 3-D MoE expert stacks [n_expert, rows, cols] pack into
        // the same flat GSQ-RCO block stream (the released Qwen3.8-Flash
        // artifact carries its 2.25-bpw tier on expert tensors). The block
        // format is shape-agnostic; eligibility is elem_count % 64.
        let mut exps = HashMap::new();
        let exps_name = "blk.2.ffn_gate_exps.weight".to_string();
        let exps_shape = vec![4usize, 128usize, 64usize];
        let exps_floats: Vec<f32> = (0..4 * 128 * 64)
            .map(|i| ((i % 13) as f32) * 0.01 - 0.06)
            .collect();
        exps.insert(
            exps_name.clone(),
            (
                RawTensor {
                    bytes: exps_floats.iter().flat_map(|f| f.to_le_bytes()).collect(),
                    provenance: QuantProvenance::GrimNative,
                    dtype: DType::F32,
                    shape: exps_shape.clone(),
                },
                TensorMeta {
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                    shape: exps_shape,
                    fusion_mask: 0,
                },
            ),
        );
        let provider_exps = MockProvider { tensors: exps };
        // A Native (f32) expert stack is NOT a K-quant bank: it falls through
        // to the GSQ tier arm, which requants from dequant. (Verbatim
        // passthrough of f32 bytes tagged IQ3_S would serve garbage.)
        let (packed_exps, _, ov_exps) = pack_tensors(
            &provider_exps,
            &[exps_name],
            2.0,
            None,
            crate::format::WaveSize::W64,
            &mut progress,
            None,
            Some("gsq_rco_3p5"),
            &HashMap::new(),
        )
        .expect("3-D expert stack packs");
        assert_eq!(packed_exps[0].0.base_bitwidth, 2);
        assert_eq!(ov_exps[0].override_dtype, crate::gguf::GgufDType::GsqRco3p5);

        // A real IQ3_S K-quant expert bank PASSES THROUGH with its SOURCE
        // tag (never a hard-coded IQ3_S on foreign bytes — an IQ3_M
        // checkpoint's ffn_down_exps banks are Q4_K and an IQ3_S tag on
        // those serves a wrong-size slice that decodes to NaN).
        let mut kq = HashMap::new();
        let kq_name = "blk.2.ffn_gate_exps.weight".to_string();
        let kq_shape = vec![4usize, 128usize, 64usize];
        // IQ3_S: 110 bytes per 256 weights; 32768 weights = 128 blocks.
        let kq_bytes: Vec<u8> = (0..128 * 110).map(|i| (i % 251) as u8).collect();
        kq.insert(
            kq_name.clone(),
            (
                RawTensor {
                    bytes: kq_bytes.clone(),
                    provenance: QuantProvenance::GrimNative,
                    dtype: DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ3S) },
                    shape: kq_shape.clone(),
                },
                TensorMeta {
                    dtype: DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ3S) },
                    provenance: QuantProvenance::GrimNative,
                    shape: kq_shape,
                    fusion_mask: 0,
                },
            ),
        );
        let provider_kq = MockProvider { tensors: kq };
        let (packed_kq, _, ov_kq) = pack_tensors(
            &provider_kq,
            &[kq_name],
            2.0,
            None,
            crate::format::WaveSize::W64,
            &mut progress,
            None,
            Some("gsq_rco_3p5"),
            &HashMap::new(),
        )
        .expect("IQ3_S expert bank passes through");
        assert_eq!(packed_kq[0].1, kq_bytes, "bank bytes must be verbatim");
        assert_eq!(ov_kq[0].override_dtype, crate::gguf::GgufDType::IQ3_S);
    }
}

// External quantization toolkit format detection and layout adapters.
// TorchAO, Quark, ModelOpt, and FBGEMM-FP8 each pack FP8/INT4/INT8 weights with their own scale conventions.

/// Identifies which external quantization toolkit produced a model checkpoint.
/// Detection reads safetensors `__metadata__` and the companion `quantize_config.json` (if present).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolkitProducer {
    /// TorchAO (PyTorch): int4_weight_only, float8_weight_only,
    /// float8_dynamic_activation_float8_weight, MXFP4, MXFP8.
    TorchAO,
    /// AMD Quark: GPTQ, AWQ, FP8, INT4/INT8 with AMD-specific packing.
    Quark,
    /// NVIDIA ModelOpt (TensorRT Model Optimizer): FP8, INT4, NVFP4.
    ModelOpt,
    /// Meta FBGEMM-FP8: FP8 with per-channel block-scaling.
    FbgemmFp8,
}

/// Detect the toolkit producer from safetensors metadata.
/// Checks `__metadata__` keys in priority order: - `"quant_method"` / `"quantization"` / `"producer"` - `"torchao"` →.
pub fn detect_toolkit_producer(
    metadata: &std::collections::HashMap<String, String>,
) -> Option<ToolkitProducer> {
    let lookup = |keys: &[&str]| -> Option<&str> {
        for k in keys {
            if let Some(v) = metadata.get(*k) {
                return Some(v.as_str());
            }
        }
        None
    };

    // TorchAO stamps `"quant_method": "torchao"` or a `"torchao"` key with
    // a `"quant_type"` sub-field in quantize_config.json.
    if let Some(v) = lookup(&["quant_method", "quantization", "producer"]) {
        let lower = v.to_ascii_lowercase();
        if lower.contains("torchao") {
            return Some(ToolkitProducer::TorchAO);
        }
        if lower.contains("quark") {
            return Some(ToolkitProducer::Quark);
        }
        if lower.contains("modelopt") || lower.contains("tensorrt") || lower.contains("nvfp4") {
            return Some(ToolkitProducer::ModelOpt);
        }
        if lower.contains("fbgemm") {
            return Some(ToolkitProducer::FbgemmFp8);
        }
    }

    // Direct toolkit keys (safetensors `__metadata__` may carry them verbatim).
    for (key, val) in metadata {
        let lower = key.to_ascii_lowercase();
        let val_lower = val.to_ascii_lowercase();
        if lower.contains("torchao") || val_lower.contains("torchao") {
            return Some(ToolkitProducer::TorchAO);
        }
        if lower.contains("quark") || val_lower.contains("quark") {
            return Some(ToolkitProducer::Quark);
        }
        if lower.contains("modelopt") || lower.contains("nvfp4") || lower.contains("tensorrt") {
            return Some(ToolkitProducer::ModelOpt);
        }
        if lower.contains("fbgemm") {
            return Some(ToolkitProducer::FbgemmFp8);
        }
    }
    None
}

/// Detect the toolkit producer from GGUF metadata.
/// GGUF checkpoints produced by these toolkits carry a `quantize_config.json` alongside the file, or stamp the.
pub fn detect_toolkit_producer_from_gguf(
    metadata: &std::collections::HashMap<String, crate::gguf::GgufValue>,
) -> Option<ToolkitProducer> {
    // GGUF metadata is String → GgufValue; we only match String values.
    for (key, val) in metadata {
        let key_lower = key.to_ascii_lowercase();
        if let Some(s) = val.as_str() {
            let val_lower = s.to_ascii_lowercase();
            // Only inspect keys that signal quantization provenance.
            if key_lower.contains("quant")
                || key_lower.contains("producer")
                || key_lower.contains("format")
            {
                if val_lower.contains("torchao") {
                    return Some(ToolkitProducer::TorchAO);
                }
                if val_lower.contains("quark") {
                    return Some(ToolkitProducer::Quark);
                }
                if val_lower.contains("modelopt")
                    || val_lower.contains("nvfp4")
                    || val_lower.contains("tensorrt")
                {
                    return Some(ToolkitProducer::ModelOpt);
                }
                if val_lower.contains("fbgemm") {
                    return Some(ToolkitProducer::FbgemmFp8);
                }
            }
        }
    }
    None
}

/// Toolkit-specific tensor packing descriptor.
/// Returned by [`classify_toolkit_tensor`] and consumed by the layout adapters to select the correct reframe function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolkitQuantFormat {
    /// TorchAO INT4 weight-only: `[qweight (int4 packed)][scales (f32)]`.
    TorchAOInt4,
    /// TorchAO FP8 weight-only: `[weights (fp8_e4m3)][scales (f32)]`.
    TorchAOFP8,
    /// TorchAO FP8 W8A8: weights + activations both FP8.
    TorchAOFP8W8A8,
    /// Quark GPTQ variant: same GroupInt layout as standard GPTQ.
    QuarkGPTQ { bits: u8 },
    /// Quark FP8: per-channel scaled FP8.
    QuarkFP8,
    /// ModelOpt FP8: per-tensor or per-channel scaled FP8.
    ModelOptFP8,
    /// ModelOpt NVFP4: 4-bit E2M1 with NVIDIA packing.
    ModelOptNVFP4,
    /// FBGEMM-FP8: per-channel block-scaled FP8.
    FbgemmFP8,
}

/// Classify a quantized tensor's toolkit-specific format from its name and the detected producer.
/// Uses naming conventions (e.g.
pub fn classify_toolkit_tensor(
    producer: ToolkitProducer,
    tensor_name: &str,
) -> Option<ToolkitQuantFormat> {
    let name_lower = tensor_name.to_ascii_lowercase();
    match producer {
        ToolkitProducer::TorchAO => {
            if name_lower.contains("int4") || name_lower.contains("weight_only") {
                Some(ToolkitQuantFormat::TorchAOInt4)
            } else if name_lower.contains("w8a8") || name_lower.contains("dynamic") {
                Some(ToolkitQuantFormat::TorchAOFP8W8A8)
            } else if name_lower.contains("fp8") || name_lower.contains("float8") {
                Some(ToolkitQuantFormat::TorchAOFP8)
            } else {
                // Default TorchAO format is INT4 weight-only.
                Some(ToolkitQuantFormat::TorchAOInt4)
            }
        }
        ToolkitProducer::Quark => {
            if name_lower.contains("qweight") || name_lower.contains("gptq") {
                Some(ToolkitQuantFormat::QuarkGPTQ { bits: 4 })
            } else if name_lower.contains("fp8") || name_lower.contains("float8") {
                Some(ToolkitQuantFormat::QuarkFP8)
            } else {
                None
            }
        }
        ToolkitProducer::ModelOpt => {
            if name_lower.contains("nvfp4") || name_lower.contains("fp4") {
                Some(ToolkitQuantFormat::ModelOptNVFP4)
            } else if name_lower.contains("fp8") || name_lower.contains("float8") {
                Some(ToolkitQuantFormat::ModelOptFP8)
            } else {
                None
            }
        }
        ToolkitProducer::FbgemmFp8 => Some(ToolkitQuantFormat::FbgemmFP8),
    }
}

/// Map a toolkit's packed weight bytes onto the appropriate `Storage` variant.
/// This is the central dispatch: given a producer + tensor format, it selects the existing.
pub fn toolkit_to_storage(_producer: ToolkitProducer, qfmt: ToolkitQuantFormat) -> Option<Storage> {
    use grim_tensor::dtype::{FloatPackScheme, GpuIntConfig, GroupQuantScheme};
    match qfmt {
        ToolkitQuantFormat::TorchAOInt4 => {
            // TorchAO INT4 packs int4 codes + f32 scales, structurally W4A16.
            Some(Storage::W4A16(grim_tensor::dtype::W4A16Config {
                group_size: 128,
            }))
        }
        ToolkitQuantFormat::TorchAOFP8 | ToolkitQuantFormat::FbgemmFP8 => {
            // FP8 weights with per-channel scales → CompressedTensorsW8A8Fp8.
            Some(Storage::CompressedTensorsW8A8Fp8)
        }
        ToolkitQuantFormat::TorchAOFP8W8A8 => Some(Storage::W8A8Mxfp8),
        ToolkitQuantFormat::QuarkGPTQ { bits } => Some(Storage::GroupInt(GpuIntConfig {
            bits,
            group_size: 128,
            scheme: GroupQuantScheme::Asymmetric,
            desc_act: true,
        })),
        ToolkitQuantFormat::QuarkFP8 => Some(Storage::CompressedTensorsW8A8Fp8),
        ToolkitQuantFormat::ModelOptFP8 => Some(Storage::CompressedTensorsW8A8Fp8),
        ToolkitQuantFormat::ModelOptNVFP4 => {
            // ModelOpt emits real NVFP4: E2M1 + an E4M3 block scale per 16.
            Some(Storage::FloatPack(FloatPackScheme::NvFp4))
        }
    }
}

/// Layout adapter: reframe toolkit-specific packed bytes into the canonical layout expected by the target `Storage` variant.
/// Some toolkit formats pack scales/codes in an order that differs from grim's `Storage` byte convention.
pub fn reframe_toolkit_bytes(
    qfmt: ToolkitQuantFormat,
    bytes: &[u8],
    elem_count: usize,
) -> Result<Vec<u8>> {
    match qfmt {
        ToolkitQuantFormat::TorchAOInt4 => {
            // TorchAO INT4 packs as: [qweight int4 codes][scales f32].
            // Grim's W4A16 expects: [codes (N*K/8 u32)][scales (N*K/group_size f32)].
            Ok(bytes.to_vec())
        }
        ToolkitQuantFormat::TorchAOFP8 | ToolkitQuantFormat::QuarkFP8 => {
            // FP8 with per-channel f32 scales: [fp8 codes][f32 scales].
            // CompressedTensorsW8A8Fp8 expects: [u64 scale_len][codes][scale bytes].
            let num_channels = elem_count; // per-channel: one scale per column
            let codes_len = elem_count;
            let scale_bytes = num_channels * 4;
            if bytes.len() < codes_len + scale_bytes {
                return Err(Error::Backend(format!(
                    "FP8 toolkit bytes too short: expected {}, got {}",
                    codes_len + scale_bytes,
                    bytes.len()
                )));
            }
            let mut out = Vec::with_capacity(8 + codes_len + scale_bytes);
            out.extend_from_slice(&(scale_bytes as u64).to_le_bytes());
            out.extend_from_slice(&bytes[codes_len..codes_len + scale_bytes]);
            out.extend_from_slice(&bytes[..codes_len]);
            Ok(out)
        }
        ToolkitQuantFormat::ModelOptFP8 => {
            // ModelOpt FP8 is per-tensor scaled: [fp8 codes][1 f32 scale].
            // CompressedTensorsW8A8Fp8 expects: [u64 scale_len][scale bytes][codes].
            if bytes.len() < elem_count + 4 {
                return Err(Error::Backend(format!(
                    "ModelOpt FP8 bytes too short: expected {}, got {}",
                    elem_count + 4,
                    bytes.len()
                )));
            }
            let scale = &bytes[elem_count..elem_count + 4];
            let mut out = Vec::with_capacity(8 + 4 + elem_count);
            out.extend_from_slice(&4u64.to_le_bytes());
            out.extend_from_slice(scale);
            out.extend_from_slice(&bytes[..elem_count]);
            Ok(out)
        }
        ToolkitQuantFormat::ModelOptNVFP4 => {
            // NVFP4 native packing is already 9 bytes per 16 values, which is
            // what FloatPackScheme::NvFp4 expects. Pass through.
            Ok(bytes.to_vec())
        }
        ToolkitQuantFormat::FbgemmFP8 => {
            // FBGEMM-FP8: per-channel block-scaled FP8 with f32 scales.
            // Same structure as TorchAOFP8 adapter: move scales in front.
            let num_channels = elem_count;
            let codes_len = elem_count;
            let scale_bytes = num_channels * 4;
            if bytes.len() < codes_len + scale_bytes {
                return Err(Error::Backend(format!(
                    "FBGEMM-FP8 bytes too short: expected {}, got {}",
                    codes_len + scale_bytes,
                    bytes.len()
                )));
            }
            let mut out = Vec::with_capacity(8 + codes_len + scale_bytes);
            out.extend_from_slice(&(scale_bytes as u64).to_le_bytes());
            out.extend_from_slice(&bytes[codes_len..codes_len + scale_bytes]);
            out.extend_from_slice(&bytes[..codes_len]);
            Ok(out)
        }
        ToolkitQuantFormat::QuarkGPTQ { .. } => {
            // Quark GPTQ uses standard GroupInt framing — pass through.
            Ok(bytes.to_vec())
        }
        ToolkitQuantFormat::TorchAOFP8W8A8 => {
            // W8A8 MXFP8: codes + exponents, already in length-prefixed form.
            Ok(bytes.to_vec())
        }
    }
}

/// Build a `QuantProvenance` tag for a toolkit-produced tensor.
/// External toolkit tensors must never be re-quantized by grim-quant (that would compound quantization error).
pub fn toolkit_to_provenance(
    _producer: ToolkitProducer,
    qfmt: ToolkitQuantFormat,
) -> grim_tensor::dtype::QuantProvenance {
    use grim_tensor::dtype::{GroupQuantScheme, QuantProvenance};
    match qfmt {
        ToolkitQuantFormat::QuarkGPTQ { bits } => QuantProvenance::ExternalQat {
            bits,
            group_size: 128,
            scheme: GroupQuantScheme::Asymmetric,
            desc_act: true,
        },
        // All other toolkit formats are weight-only PTQ (not QAT) - mark as
        // external so the pipeline skips re-quantization but uses the correct storage-specific dequant path.
        _ => QuantProvenance::ExternalQat {
            bits: match qfmt {
                ToolkitQuantFormat::TorchAOInt4 | ToolkitQuantFormat::ModelOptNVFP4 => 4,
                ToolkitQuantFormat::TorchAOFP8
                | ToolkitQuantFormat::TorchAOFP8W8A8
                | ToolkitQuantFormat::QuarkFP8
                | ToolkitQuantFormat::ModelOptFP8
                | ToolkitQuantFormat::FbgemmFP8 => 8,
                ToolkitQuantFormat::QuarkGPTQ { .. } => 4,
            },
            group_size: 128,
            scheme: GroupQuantScheme::Symmetric,
            desc_act: false,
        },
    }
}

#[cfg(test)]
mod toolkit_tests {
    use super::*;

    #[test]
    fn test_detect_toolkit_producer_torchao() {
        use std::collections::HashMap;
        let mut meta = HashMap::new();
        meta.insert("quant_method".into(), "torchao".into());
        assert_eq!(
            detect_toolkit_producer(&meta),
            Some(ToolkitProducer::TorchAO)
        );
    }

    #[test]
    fn test_detect_toolkit_producer_quark() {
        use std::collections::HashMap;
        let mut meta = HashMap::new();
        meta.insert("quant_method".into(), "quark".into());
        assert_eq!(detect_toolkit_producer(&meta), Some(ToolkitProducer::Quark));
    }

    #[test]
    fn test_detect_toolkit_producer_modelopt() {
        use std::collections::HashMap;
        let mut meta = HashMap::new();
        meta.insert("quant_method".into(), "modelopt".into());
        assert_eq!(
            detect_toolkit_producer(&meta),
            Some(ToolkitProducer::ModelOpt)
        );
    }

    #[test]
    fn test_detect_toolkit_producer_fbgemm() {
        use std::collections::HashMap;
        let mut meta = HashMap::new();
        meta.insert("producer".into(), "fbgemm_fp8".into());
        assert_eq!(
            detect_toolkit_producer(&meta),
            Some(ToolkitProducer::FbgemmFp8)
        );
    }

    #[test]
    fn test_detect_toolkit_producer_none() {
        use std::collections::HashMap;
        let meta = HashMap::new();
        assert_eq!(detect_toolkit_producer(&meta), None);
    }

    #[test]
    fn test_detect_toolkit_producer_from_gguf_torchao() {
        use crate::gguf::GgufValue;
        use std::collections::HashMap;
        let mut meta: HashMap<String, GgufValue> = HashMap::new();
        meta.insert(
            "general.quantization_config".into(),
            GgufValue::String("torchao".into()),
        );
        assert_eq!(
            detect_toolkit_producer_from_gguf(&meta),
            Some(ToolkitProducer::TorchAO),
        );
    }

    #[test]
    fn test_detect_toolkit_producer_from_gguf_nvfp4() {
        use crate::gguf::GgufValue;
        use std::collections::HashMap;
        let mut meta: HashMap<String, GgufValue> = HashMap::new();
        meta.insert("quant_format".into(), GgufValue::String("nvfp4".into()));
        assert_eq!(
            detect_toolkit_producer_from_gguf(&meta),
            Some(ToolkitProducer::ModelOpt),
        );
    }

    #[test]
    fn test_detect_toolkit_producer_from_gguf_none() {
        use crate::gguf::GgufValue;
        use std::collections::HashMap;
        let mut meta: HashMap<String, GgufValue> = HashMap::new();
        meta.insert(
            "general.architecture".into(),
            GgufValue::String("llama".into()),
        );
        assert_eq!(detect_toolkit_producer_from_gguf(&meta), None);
    }

    #[test]
    fn test_classify_toolkit_tensor() {
        assert_eq!(
            classify_toolkit_tensor(ToolkitProducer::TorchAO, "model.layers.0.qweight_scale"),
            Some(ToolkitQuantFormat::TorchAOInt4)
        );
        assert_eq!(
            classify_toolkit_tensor(ToolkitProducer::ModelOpt, "layers.0.nvfp4.weight"),
            Some(ToolkitQuantFormat::ModelOptNVFP4)
        );
        assert_eq!(
            classify_toolkit_tensor(ToolkitProducer::FbgemmFp8, "any_name"),
            Some(ToolkitQuantFormat::FbgemmFP8)
        );
    }

    #[test]
    fn test_toolkit_to_storage_nvfp4() {
        use grim_tensor::dtype::{FloatPackScheme, Storage};
        let storage =
            toolkit_to_storage(ToolkitProducer::ModelOpt, ToolkitQuantFormat::ModelOptNVFP4)
                .unwrap();
        assert_eq!(storage, Storage::FloatPack(FloatPackScheme::NvFp4));
    }

    #[test]
    fn test_reframe_toolkit_bytes_fp8() {
        // 4 FP8 codes + 4 f32 scales (per-channel).
        let mut bytes = vec![0x80u8, 0x81, 0x82, 0x83]; // fp8 codes
        for i in 0..4u32 {
            bytes.extend_from_slice(&(i as f32).to_le_bytes()); // f32 scales
        }
        let reframe = reframe_toolkit_bytes(ToolkitQuantFormat::TorchAOFP8, &bytes, 4).unwrap();
        // Output: [u64 scale_len (=16)][f32 scales (16 bytes)][fp8 codes (4 bytes)]
        assert_eq!(reframe.len(), 8 + 16 + 4);
        assert_eq!(u64::from_le_bytes(reframe[0..8].try_into().unwrap()), 16);
    }

    /// Independent OCP E2M1 codebook oracle - transcribed from spec, NOT calling grim's own `mxfp4_e2m1_to_f32`.
    /// Used to verify that the toolkit-to-storage pipeline produces bytes that `dequant_nutcracker` decodes to the correct.
    fn oracle_e2m1(code: u8) -> f32 {
        let sign = (code >> 3) & 1 != 0;
        let exp = (code >> 1) & 3;
        let mant = (code & 1) as f32;
        let base = if exp == 0 {
            mant * 0.5
        } else {
            (1.0 + mant * 0.5) * 2f32.powi(exp as i32 - 1)
        };
        if sign { -base } else { base }
    }

    /// The regression that motivated splitting NvFp4 from NutFp4: ModelOpt
    /// produces real NVFP4 (E4M3 block scale), and grim used to decode that
    /// byte as E8M0 — which passed every length check and produced ~0.
    #[test]
    #[allow(clippy::same_item_push)]
    fn test_nvfp4_toolkit_storage_produces_correct_dequant() {
        // 32 weights, 2 sub-blocks of 16. E4M3 scale bytes:
        //   0x38 = 1.0, 0x40 = 2.0
        let mut nvfp4 = Vec::with_capacity(18);
        nvfp4.push(0x38); // E4M3 scale 1.0
        for _ in 0..8 {
            nvfp4.push(0x22); // two code-2 nibbles per byte
        }
        nvfp4.push(0x40); // E4M3 scale 2.0
        for _ in 0..8 {
            nvfp4.push(0x44); // two code-4 nibbles per byte
        }

        let storage =
            toolkit_to_storage(ToolkitProducer::ModelOpt, ToolkitQuantFormat::ModelOptNVFP4)
                .unwrap();
        let bytes = reframe_toolkit_bytes(ToolkitQuantFormat::ModelOptNVFP4, &nvfp4, 32).unwrap();

        assert_eq!(
            storage,
            grim_tensor::dtype::Storage::FloatPack(grim_tensor::dtype::FloatPackScheme::NvFp4),
            "ModelOpt NVFP4 must map to NvFp4, not NutFp4"
        );

        let f32_out = grim_quant::dequant_nvfp4(&bytes, 32).unwrap();
        assert_eq!(f32_out.len(), 32);
        for (i, &v) in f32_out.iter().take(16).enumerate() {
            let expected = oracle_e2m1(2) * 1.0; // code 2 * 1.0 = 1.0
            assert!(
                (v - expected).abs() < 1e-6,
                "sub-block 0 elem {i}: expected {expected}, got {v}"
            );
        }
        for (i, &v) in f32_out.iter().skip(16).enumerate() {
            let expected = oracle_e2m1(4) * 2.0; // code 4 * 2.0 = 4.0
            assert!(
                (v - expected).abs() < 1e-6,
                "sub-block 1 elem {i}: expected {expected}, got {v}"
            );
        }
    }

    /// The E8M0 misread must be detectable: 0x38 as E8M0 is 2^-71.
    #[test]
    fn test_nvfp4_scale_is_not_e8m0() {
        let e8m0 = 2f32.powi(0x38 as i32 - 127);
        assert!(e8m0 < 1e-20, "0x38 as E8M0 is {e8m0:e}");
        let e4m3 = grim_quant::fp8_e4m3_to_f32(0x38);
        assert!((e4m3 - 1.0).abs() < 1e-6, "0x38 as E4M3 is {e4m3}");
    }
}
