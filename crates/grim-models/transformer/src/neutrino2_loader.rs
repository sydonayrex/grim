//! Neutrino-2 (`neutrino-2-packed.gguf`) loader and MoE dispatch helpers.
//!
//! Provides:
//! - `NeutrinoTbExpertBank`: GPU-resident `tb_data` / `tb_index` / `tb_scale`
//!   handles + rotation parameters (`rot_sign`, `rot_q`) for one layer's
//!   `gate_up` and `down` trellis-coded expert banks.
//! - `decode_nf_matrix_auto`: infers `(group_size, bits)` from tensor metadata,
//!   decodes 32-row interleaved `nf_data` blocks via
//!   `grim_quant::neutrino::decode_nf_data_block`, unrotates via `unrotate_row`,
//!   applies optional `corr_a @ corr_b`, and uploads directly as `Q8_0` `Linear`.
//! - `decode_neutrino_unembed`: decodes all 4 vocabulary tiers
//!   (`output.nf_q4`, `output.nf_q3`, `output.nf_tail`, `output.rest`),
//!   unrotates the first `200,000` rows, scatters via `output.nf_pos`, and
//!   uploads directly as `Q8_0` `Linear` (~0.49 GB VRAM, zero F32 GPU copy).
//! - `dispatch_neutrino_tb_moe`: launches
//!   `grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_on_stream`.

use grim_core::error::{Error, Result};
use grim_nn::{Linear, WeightSource};
use grim_quant::neutrino::{
    apply_nf_rot_sign, decode_nf_data_block, decode_tb_expert_rows, parse_tb_index,
    parse_trellis_codebook, unrotate_row, NfTable,
};
use grim_tensor::{
    ArithType, BackendStorage, CoreTensorOps, DType, Device, KQuantScheme, MemoryOps,
    QuantProvenance, Shape, Storage, Tensor,
};

/// GPU-resident trellis-coded expert bank for a single Neutrino-2 layer.
pub struct NeutrinoTbExpertBank {
    pub gu_tb_data: Box<dyn BackendStorage>,
    pub gu_tb_index: Box<dyn BackendStorage>,
    pub gu_tb_scale: Box<dyn BackendStorage>,
    pub gu_rot_sign_dev: Box<dyn BackendStorage>,
    pub gu_rot_q_dev: Box<dyn BackendStorage>,
    pub gu_q_dim: usize,
    pub dn_tb_data: Box<dyn BackendStorage>,
    pub dn_tb_index: Box<dyn BackendStorage>,
    pub dn_tb_scale: Box<dyn BackendStorage>,
    pub dn_rot_sign_dev: Box<dyn BackendStorage>,
    pub dn_rot_q_dev: Box<dyn BackendStorage>,
    pub dn_q_dim: usize,
    pub gu_rows: usize,
    pub gu_cols: usize,
    pub dn_rows: usize,
    pub dn_cols: usize,
}

/// Convert raw little-endian bytes to `Vec<f32>`.
pub fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(Error::Config(format!(
            "neutrino2: expected f32 byte length divisible by 4, got {}",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Convert IEEE-754 `f16` bits to `f32`.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let exp32 = ((e + 127) as u32) << 23;
        f32::from_bits(sign | exp32 | (m << 13))
    } else if exp == 31 {
        let exp32 = 0xffu32 << 23;
        f32::from_bits(sign | exp32 | (mant << 13))
    } else {
        let exp32 = ((exp + 112) as u32) << 23;
        f32::from_bits(sign | exp32 | (mant << 13))
    }
}

/// Convert `f32` to IEEE-754 `f16` little-endian bytes (round-to-nearest-even).
#[inline]
fn f32_to_f16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    let h: u16 = if exp == 0xff {
        sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 }
    } else {
        let e = exp - 127 + 15;
        if e >= 31 {
            sign | 0x7c00
        } else if e <= 0 {
            if e < -10 {
                sign
            } else {
                let m = (frac | 0x0080_0000) >> (14 - e);
                sign | (m as u16)
            }
        } else {
            let round = (frac >> 12) & 1;
            let h = sign | ((e as u16) << 10) | ((frac >> 13) as u16);
            h.wrapping_add(round as u16)
        }
    };
    h.to_le_bytes()
}

/// Quantize a contiguous `f32` slice (`len % 32 == 0`) to GGUF `Q8_0` bytes
/// (`34` bytes per 32-element block: `[f16 scale, 32 × i8]`).
pub fn quantize_f32_slice_to_q80(vals: &[f32]) -> Vec<u8> {
    let n_blocks = vals.len() / 32;
    let mut q80 = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let slice = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16_le(d);
        let dst = &mut q80[b * 34..(b + 1) * 34];
        dst[0] = d_f16[0];
        dst[1] = d_f16[1];
        for i in 0..32 {
            let q = (slice[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            dst[2 + i] = q as u8;
        }
    }
    q80
}

/// Dequantize GGUF `Q8_0` bytes (`34` bytes per 32 values) to `Vec<f32>`.
pub fn dequantize_q80_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 34 != 0 {
        return Err(Error::Config(format!(
            "neutrino2: Q8_0 byte length {} not divisible by 34",
            bytes.len()
        )));
    }
    let n_blocks = bytes.len() / 34;
    let mut out = Vec::with_capacity(n_blocks * 32);
    for b in 0..n_blocks {
        let blk = &bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..32 {
            out.push((blk[2 + i] as i8 as f32) * d);
        }
    }
    Ok(out)
}

/// Load a Neutrino-2 tensor that may be stored as `F32` or `Q8_0` into `Vec<f32>`.
pub fn load_neutrino_f32_or_q80(ws: &WeightSource<'_>, name: &str) -> Result<Vec<f32>> {
    let raw = ws.get_raw_packed(name)?;
    if matches!(raw.dtype.storage, Storage::KQuant(KQuantScheme::Q80)) {
        dequantize_q80_bytes(&raw.bytes)
    } else {
        bytes_to_f32_vec(&raw.bytes)
    }
}

/// Helper to load a raw F32 tensor directly as `Vec<f32>`.
pub fn load_neutrino_f32(ws: &WeightSource<'_>, name: &str) -> Result<Vec<f32>> {
    let raw = ws.get_raw_packed(name)?;
    bytes_to_f32_vec(&raw.bytes)
}

/// Rotate an input vector `x` into Neutrino-2 rotated space (`R^T x`), the
/// exact adjoint of `unrotate_row(w)` so `dot(unrotate_row(w), x) == dot(w, rotate_input_row(x))`.
pub fn rotate_input_row(
    row: &mut [f32],
    rot_sign: &[f32],
    rot_q: &[f32],
    q_dim: usize,
) -> Result<()> {
    if row.len() != rot_sign.len() || q_dim == 0 || row.len() % q_dim != 0 {
        return Err(Error::Config(format!(
            "neutrino2: rotate_input_row shape mismatch: len={}, sign={}, q_dim={q_dim}",
            row.len(),
            rot_sign.len()
        )));
    }
    let h_dim = row.len() / q_dim;
    apply_nf_rot_sign(row, rot_sign)
        .map_err(|e| Error::Config(format!("neutrino2: rotate_input_row sign: {e}")))?;
    for chunk in row.chunks_exact_mut(h_dim) {
        grim_quant::hadamard::fwht_f32(chunk);
    }
    // Apply Q across the q_dim outer blocks strided by h_dim (exact adjoint of apply_nf_rot_q's Q^T).
    let mut tmp = vec![0.0f32; q_dim];
    for j in 0..h_dim {
        for r in 0..q_dim {
            let mut acc = 0.0f32;
            for c in 0..q_dim {
                acc += rot_q[r * q_dim + c] * row[c * h_dim + j];
            }
            tmp[r] = acc;
        }
        for r in 0..q_dim {
            row[r * h_dim + j] = tmp[r];
        }
    }
    Ok(())
}

/// Helper to build a GPU-resident `Q8_0` `Linear` directly from row-major `f32`
/// (`in_features % 32 == 0`), never allocating an intermediate F32 GPU buffer.
/// Standard GGML `IQ4_NL` non-linear 4-bit codebook (`kvalues_iq4nl`).
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Quantize a flat `f32` slice (length multiple of 32) into GGML `IQ4_NL` blocks
/// (`18` bytes per 32 elements: `f16` scale + 16 packed nibble bytes).
pub fn quantize_f32_slice_to_q40(data: &[f32]) -> Vec<u8> {
    let n_blocks = data.len() / 32;
    let mut out = vec![0u8; n_blocks * 18];
    let nearest_iq4nl = |x: f32| -> u8 {
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &kv) in KVALUES_IQ4NL.iter().enumerate() {
            let d = (x - kv as f32).abs();
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        best
    };
    for b in 0..n_blocks {
        let src = &data[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_v = v;
            }
        }
        let d = if amax > 0.0f32 {
            if max_v < 0.0f32 { max_v / -127.0f32 } else { max_v / 113.0f32 }
        } else {
            0.0f32
        };
        let inv_d = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
        let dst = &mut out[b * 18..(b + 1) * 18];
        let bits = f32_to_f16_bits(d);
        dst[0] = (bits & 0xFF) as u8;
        dst[1] = (bits >> 8) as u8;
        for i in 0..16 {
            let q0 = nearest_iq4nl(src[i] * inv_d);
            let q1 = nearest_iq4nl(src[i + 16] * inv_d);
            dst[2 + i] = q0 | (q1 << 4);
        }
    }
    out
}

/// Convert `f32` to IEEE-754 `f16` bits.
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3FF;
    if exp <= 0 {
        sign << 15
    } else if exp >= 31 {
        (sign << 15) | (0x1F << 10)
    } else {
        (sign << 15) | ((exp as u16) << 10) | (mant as u16)
    }
}

/// Helper to build a GPU-resident `Q4_0` `Linear` from row-major `f32`.
pub fn linear_q40_from_f32(
    data: &[f32],
    out_features: usize,
    in_features: usize,
    device: &Device,
) -> Result<Linear> {
    if in_features % 32 != 0 {
        return linear_from_f32(data, out_features, in_features, device);
    }
    let q40 = quantize_f32_slice_to_q40(data);
    let shape = Shape::new(vec![out_features, in_features]);
    let q40_dt = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ4NL),
    };
    let ord = match *device {
        Device::Rocm(o) => o,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
    let storage: std::sync::Arc<dyn BackendStorage> = rocm
        .from_cpu_bytes(&q40, &shape, q40_dt.clone())
        .map_err(|e| Error::Config(format!("neutrino2: linear_q40_from_f32 failed: {e}")))?
        .into();
    let t = Tensor::new(
        storage,
        shape,
        q40_dt,
        QuantProvenance::default(),
        device.clone(),
    );
    let mut lin = Linear::from_tensor(t, None);
    lin.alias_transpose_to_weight();
    Ok(lin)
}

pub fn linear_q80_from_f32(
    data: &[f32],
    out_features: usize,
    in_features: usize,
    device: &Device,
) -> Result<Linear> {
    if in_features % 32 != 0 {
        return linear_from_f32(data, out_features, in_features, device);
    }
    let q80 = quantize_f32_slice_to_q80(data);
    let shape = Shape::new(vec![out_features, in_features]);
    let q80_dt = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    let ord = match *device {
        Device::Rocm(o) => o,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
    let storage: std::sync::Arc<dyn BackendStorage> = rocm
        .from_cpu_bytes(&q80, &shape, q80_dt.clone())
        .map_err(|e| Error::Config(format!("neutrino2: linear_q80_from_f32 failed: {e}")))?
        .into();
    let t = Tensor::new(
        storage,
        shape,
        q80_dt,
        QuantProvenance::default(),
        device.clone(),
    );
    let mut lin = Linear::from_tensor(t, None);
    lin.alias_transpose_to_weight();
    Ok(lin)
}

/// Helper to build a GPU-resident `F32` `Linear` from row-major `f32`.
pub fn linear_from_f32(
    data: &[f32],
    out_features: usize,
    in_features: usize,
    device: &Device,
) -> Result<Linear> {
    let shape = Shape::new(vec![out_features, in_features]);
    let ord = match *device {
        Device::Rocm(o) => o,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
    let storage: std::sync::Arc<dyn BackendStorage> = rocm
        .from_cpu(data, &shape, DType::F32)
        .map_err(|e| Error::Config(format!("neutrino2: linear_from_f32 failed: {e}")))?
        .into();
    let t = Tensor::new(
        storage,
        shape,
        DType::F32,
        QuantProvenance::default(),
        device.clone(),
    );
    let mut lin = Linear::from_tensor(t, None);
    lin.alias_transpose_to_weight();
    Ok(lin)
}

/// Decode a Neutrino-2 `nf_data` matrix tensor into row-major `f32 [rows * cols]`,
/// unrotate each row using `(rot_sign, rot_q)`, and optionally add `corr_a @ corr_b`.
#[allow(clippy::too_many_arguments)]
pub fn decode_nf_matrix(
    ws: &WeightSource<'_>,
    base_name: &str,
    nf_table: &NfTable,
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
    rot_sign: &[f32],
    rot_q: &[f32],
    q_dim: usize,
) -> Result<Vec<f32>> {
    let data_name = format!("{base_name}.nf_data");
    let raw = ws.get_raw_packed(&data_name)?;
    let n_row_blocks = rows / 32;
    let n_groups = cols / group_size;
    let words_per_block = 16 + group_size * bits;
    let mut out = vec![0.0f32; rows * cols];
    let mut block_buf = vec![0.0f32; 32 * group_size];

    for rb in 0..n_row_blocks {
        for gb in 0..n_groups {
            let block_idx = rb * n_groups + gb;
            let byte_off = block_idx * words_per_block * 4;
            let byte_end = byte_off + words_per_block * 4;
            if byte_end > raw.bytes.len() {
                return Err(Error::Config(format!(
                    "neutrino2: {data_name} block {block_idx} out of bounds ({byte_end} > {})",
                    raw.bytes.len()
                )));
            }
            let block_words: Vec<u32> = raw.bytes[byte_off..byte_end]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            decode_nf_data_block(
                &block_words,
                nf_table,
                group_size,
                bits as u32,
                &mut block_buf,
            )
            .map_err(|e| Error::Config(format!("neutrino2: decode_nf_data_block {data_name}: {e}")))?;
            for r in 0..32 {
                let dst_row = (rb * 32 + r) * cols + gb * group_size;
                let src_row = r * group_size;
                out[dst_row..dst_row + group_size]
                    .copy_from_slice(&block_buf[src_row..src_row + group_size]);
            }
        }
    }

    for r in 0..rows {
        let row_slice = &mut out[r * cols..(r + 1) * cols];
        unrotate_row(row_slice, rot_sign, rot_q, q_dim)
            .map_err(|e| Error::Config(format!("neutrino2: unrotate_row {data_name}: {e}")))?;
    }

    let corr_a_name = format!("{base_name}.corr_a");
    let corr_b_name = format!("{base_name}.corr_b");
    if ws.has_tensor(&corr_a_name) && ws.has_tensor(&corr_b_name) {
        let a_raw = ws.get_raw_packed(&corr_a_name)?;
        let b_raw = ws.get_raw_packed(&corr_b_name)?;
        let a_vals: Vec<f32> = a_raw
            .bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let b_vals: Vec<f32> = b_raw
            .bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        if rows > 0 && cols > 0 && a_vals.len() % rows == 0 && b_vals.len() % cols == 0 {
            let rank = a_vals.len() / rows;
            if b_vals.len() == rank * cols {
                for r in 0..rows {
                    for c in 0..cols {
                        let mut acc = 0.0f32;
                        for k in 0..rank {
                            acc += a_vals[r * rank + k] * b_vals[k * cols + c];
                        }
                        out[r * cols + c] += acc;
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Automatically infer `(group_size, bits)` from `{base_name}.nf_data` metadata,
/// decode + unrotate + add optional `corr_a @ corr_b`, and return a `Q8_0` `Linear`.
#[allow(clippy::too_many_arguments)]
pub fn decode_nf_matrix_q80(
    ws: &WeightSource<'_>,
    base_name: &str,
    nf_table: &NfTable,
    rows: usize,
    cols: usize,
    rot_sign: &[f32],
    rot_q: &[f32],
    q_dim: usize,
    device: &Device,
) -> Result<Linear> {
    let data_name = format!("{base_name}.nf_data");
    let meta = ws
        .meta(&data_name)
        .ok_or_else(|| Error::Config(format!("neutrino2: missing {data_name}")))?;
    // Shape in WeightSource is row-major [n_row_blocks, n_groups, words_per_block]
    // (reversed from GGUF's [words_per_block, n_groups, n_row_blocks]).
    let dims = &meta.shape;
    if dims.len() != 3 {
        return Err(Error::Config(format!(
            "neutrino2: {data_name} expected 3D shape, got {dims:?}"
        )));
    }
    let n_groups = dims[1];
    let words_per_block = dims[2];
    if n_groups == 0 || cols % n_groups != 0 {
        return Err(Error::Config(format!(
            "neutrino2: {data_name} cols={cols} not divisible by n_groups={n_groups} (dims={dims:?})"
        )));
    }
    let group_size = cols / n_groups;
    let bits = (words_per_block.saturating_sub(16)) / group_size;
    let vals = decode_nf_matrix(
        ws,
        base_name,
        nf_table,
        rows,
        cols,
        bits,
        group_size,
        rot_sign,
        rot_q,
        q_dim,
    )?;
    if matches!(
        std::env::var("GRIM_NEUTRINO_ATTN_QUANT").ok().as_deref(),
        Some("q8_0") | Some("Q8_0")
    ) {
        linear_q80_from_f32(&vals, rows, cols, device)
    } else {
        linear_q40_from_f32(&vals, rows, cols, device)
    }
}

/// Decode all 4 vocabulary tiers of `output.*` (`nf_q4`, `nf_q3`, `nf_tail`, `rest`),
/// unrotate the first `200,000` rows, scatter via `output.nf_pos`, and upload
/// directly as `Q8_0` `Linear` (~0.49 GB VRAM).
pub fn decode_neutrino_unembed(
    ws: &WeightSource<'_>,
    nf_table: &NfTable,
    vocab_size: usize,
    hidden: usize,
    device: &Device,
) -> Result<Linear> {
    let rot_sign = load_neutrino_f32(ws, "output.nf_rot_sign")?;
    let rot_q = load_neutrino_f32(ws, "output.nf_rot_q")?;
    let q_dim = (rot_q.len() as f64).sqrt().round() as usize;

    let pos_raw = ws.get_raw_packed("output.nf_pos")?;
    let nf_pos: Vec<usize> = pos_raw
        .bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();

    // Decode a contiguous NF tier tensor `[n_row_blocks, n_groups, words_per_block]`.
    let decode_nf_tier = |tensor_name: &str| -> Result<(usize, Vec<f32>)> {
        let meta = ws
            .meta(tensor_name)
            .ok_or_else(|| Error::Config(format!("neutrino2: missing {tensor_name}")))?;
        let dims = &meta.shape;
        let n_row_blocks = dims[0];
        let n_groups = dims[1];
        let words_per_block = dims[2];
        let rows = n_row_blocks * 32;
        let group_size = hidden / n_groups;
        let bits = (words_per_block - 16) / group_size;
        let raw = ws.get_raw_packed(tensor_name)?;
        let mut tier = vec![0.0f32; rows * hidden];
        let mut block_buf = vec![0.0f32; 32 * group_size];
        for rb in 0..n_row_blocks {
            for gb in 0..n_groups {
                let block_idx = rb * n_groups + gb;
                let byte_off = block_idx * words_per_block * 4;
                let block_words: Vec<u32> = raw.bytes[byte_off..byte_off + words_per_block * 4]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                decode_nf_data_block(
                    &block_words,
                    nf_table,
                    group_size,
                    bits as u32,
                    &mut block_buf,
                )
                .map_err(|e| Error::Config(format!("neutrino2: {tensor_name}: {e}")))?;
                for r in 0..32 {
                    let dst = (rb * 32 + r) * hidden + gb * group_size;
                    let src = r * group_size;
                    tier[dst..dst + group_size].copy_from_slice(&block_buf[src..src + group_size]);
                }
            }
        }
        Ok((rows, tier))
    };

    let (n_q4, q4_rows) = decode_nf_tier("output.nf_q4")?;
    let (n_q3, q3_rows) = decode_nf_tier("output.nf_q3")?;

    // Decode trellis-coded tail rows (`output.nf_tail`).
    let tail_scale = load_neutrino_f32(ws, "output.nf_tail_scale")?;
    let n_tail = tail_scale.len();
    let tail_cb_raw = ws.get_raw_packed("output.nf_tail_codebook")?;
    let tail_cb_vec = parse_trellis_codebook(&tail_cb_raw.bytes)
        .map_err(|e| Error::Config(format!("neutrino2: output.nf_tail_codebook: {e}")))?;
    let mut tail_cb = [[0i8; 4]; 1024];
    tail_cb.copy_from_slice(&tail_cb_vec[..1024]);
    let tail_idx_raw = ws.get_raw_packed("output.nf_tail_index")?;
    let tail_entries = parse_tb_index(&tail_idx_raw.bytes)
        .map_err(|e| Error::Config(format!("neutrino2: output.nf_tail_index: {e}")))?;
    let tail_entry = *tail_entries
        .first()
        .ok_or_else(|| Error::Config("neutrino2: empty output.nf_tail_index".into()))?;
    let tail_data_raw = ws.get_raw_packed("output.nf_tail")?;
    let tail_words: Vec<u32> = tail_data_raw
        .bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut tail_rows = vec![0.0f32; n_tail * hidden];
    decode_tb_expert_rows(
        &tail_words,
        tail_entry,
        &tail_scale,
        &tail_cb,
        n_tail,
        hidden,
        &mut tail_rows,
    )
    .map_err(|e| Error::Config(format!("neutrino2: output.nf_tail decode: {e}")))?;

    // Plain F32 `output.rest` (last 58 tokens, un-rotated).
    let rest_rows = load_neutrino_f32(ws, "output.rest")?;
    let n_rest = rest_rows.len() / hidden;

    // Scatter into `[vocab_size, hidden]` and quantize row-by-row to Q8_0 on CPU
    // so peak GPU allocation is only ~490 MB instead of 1.84 GB.
    let blocks_per_row = hidden / 32;
    let row_q80_bytes = blocks_per_row * 34;
    let mut q80_all = vec![0u8; vocab_size * row_q80_bytes];

    let off_q3 = n_q4;
    let off_tail = n_q4 + n_q3;
    let off_rest = n_q4 + n_q3 + n_tail;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);
    let n_toks = vocab_size.min(nf_pos.len());
    let chunk_toks = (n_toks + n_threads - 1) / n_threads;

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::new();
        for (ti, dst_chunk) in q80_all[..n_toks * row_q80_bytes]
            .chunks_mut(chunk_toks * row_q80_bytes)
            .enumerate()
        {
            let tok_start = ti * chunk_toks;
            let tok_count = dst_chunk.len() / row_q80_bytes;
            let nf_pos_ref = &nf_pos;
            let q4_ref = &q4_rows;
            let q3_ref = &q3_rows;
            let tail_ref = &tail_rows;
            let rest_ref = &rest_rows;
            let rot_sign_ref = &rot_sign;
            let rot_q_ref = &rot_q;
            handles.push(s.spawn(move || -> Result<()> {
                let mut row_buf = vec![0.0f32; hidden];
                for local_i in 0..tok_count {
                    let tok = tok_start + local_i;
                    let pos = nf_pos_ref[tok];
                    let is_rotated = if pos < off_q3 {
                        let st = pos * hidden;
                        row_buf.copy_from_slice(&q4_ref[st..st + hidden]);
                        true
                    } else if pos < off_tail {
                        let st = (pos - off_q3) * hidden;
                        row_buf.copy_from_slice(&q3_ref[st..st + hidden]);
                        true
                    } else if pos < off_rest {
                        let st = (pos - off_tail) * hidden;
                        row_buf.copy_from_slice(&tail_ref[st..st + hidden]);
                        true
                    } else {
                        let r = (pos - off_rest).min(n_rest.saturating_sub(1));
                        let st = r * hidden;
                        row_buf.copy_from_slice(&rest_ref[st..st + hidden]);
                        false
                    };
                    if is_rotated {
                        unrotate_row(&mut row_buf, rot_sign_ref, rot_q_ref, q_dim)
                            .map_err(|e| Error::Config(format!("neutrino2: unembed unrotate tok {tok}: {e}")))?;
                    }
                    let q_row = quantize_f32_slice_to_q80(&row_buf);
                    let dst = local_i * row_q80_bytes;
                    dst_chunk[dst..dst + row_q80_bytes].copy_from_slice(&q_row);
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| Error::Config("neutrino2: unembed thread panicked".into()))??;
        }
        Ok(())
    })?;

    let shape = Shape::new(vec![vocab_size, hidden]);
    let q80_dt = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    let ord = match *device {
        Device::Rocm(o) => o,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
    let storage: std::sync::Arc<dyn BackendStorage> = rocm
        .from_cpu_bytes(&q80_all, &shape, q80_dt.clone())
        .map_err(|e| Error::Config(format!("neutrino2: unembed Q8_0 upload failed: {e}")))?
        .into();
    let t = Tensor::new(
        storage,
        shape,
        q80_dt,
        QuantProvenance::default(),
        device.clone(),
    );
    let mut lin = Linear::from_tensor(t, None);
    lin.alias_transpose_to_weight();
    Ok(lin)
}

/// Upload raw little-endian bytes to `rocm` as a flat `F32` storage buffer.
fn upload_raw_bytes_as_f32_buf(
    rocm: &std::sync::Arc<grim_backend_rocm::RocmDevice>,
    bytes: &[u8],
) -> Result<Box<dyn BackendStorage>> {
    let vals = bytes_to_f32_vec(bytes)?;
    rocm.from_cpu(&vals, &Shape::new(vec![vals.len()]), DType::F32)
        .map_err(|e| Error::Config(format!("neutrino2: GPU upload failed: {e}")))
}

/// Upload the shared `trellis_codebook` (`I32 [1024]`) tensor to `rocm:ordinal`.
pub fn upload_trellis_codebook(
    ws: &WeightSource<'_>,
    ordinal: usize,
) -> Result<Box<dyn BackendStorage>> {
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let cb_raw = ws.get_raw_packed("trellis_codebook")?;
    upload_raw_bytes_as_f32_buf(&rocm, &cb_raw.bytes)
}

/// Load a layer's `tb_data` / `tb_index` / `tb_scale` buffers + rotation
/// parameters onto `rocm:ordinal`.
pub fn load_neutrino_tb_bank(
    ws: &WeightSource<'_>,
    layer_idx: usize,
    ordinal: usize,
    gu_rows: usize,
    gu_cols: usize,
    dn_rows: usize,
    dn_cols: usize,
) -> Result<NeutrinoTbExpertBank> {
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let pfx_gu = format!("blk.{layer_idx}.ffn_gate_up_exps");
    let pfx_dn = format!("blk.{layer_idx}.ffn_down_exps");

    let gu_data_raw = ws.get_raw_packed(&format!("{pfx_gu}.tb_data"))?;
    let gu_idx_raw = ws.get_raw_packed(&format!("{pfx_gu}.tb_index"))?;
    let gu_scale_raw = ws.get_raw_packed(&format!("{pfx_gu}.tb_scale"))?;
    let gu_rot_sign = load_neutrino_f32(ws, &format!("{pfx_gu}.tb_rot_sign"))?;
    let gu_rot_q = load_neutrino_f32(ws, &format!("{pfx_gu}.tb_rot_q"))?;
    let gu_q_dim = (gu_rot_q.len() as f64).sqrt().round() as usize;

    let dn_data_raw = ws.get_raw_packed(&format!("{pfx_dn}.tb_data"))?;
    let dn_idx_raw = ws.get_raw_packed(&format!("{pfx_dn}.tb_index"))?;
    let dn_scale_raw = ws.get_raw_packed(&format!("{pfx_dn}.tb_scale"))?;
    let dn_rot_sign = load_neutrino_f32(ws, &format!("{pfx_dn}.tb_rot_sign"))?;
    let dn_rot_q = load_neutrino_f32(ws, &format!("{pfx_dn}.tb_rot_q"))?;
    let dn_q_dim = (dn_rot_q.len() as f64).sqrt().round() as usize;

    let gu_rot_sign_dev = rocm
        .from_cpu(&gu_rot_sign, &Shape::new(vec![gu_rot_sign.len()]), DType::F32)
        .map_err(|e| Error::Config(format!("neutrino2: gu_rot_sign GPU upload: {e}")))?;
    let gu_rot_q_dev = rocm
        .from_cpu(&gu_rot_q, &Shape::new(vec![gu_rot_q.len()]), DType::F32)
        .map_err(|e| Error::Config(format!("neutrino2: gu_rot_q GPU upload: {e}")))?;
    let dn_rot_sign_dev = rocm
        .from_cpu(&dn_rot_sign, &Shape::new(vec![dn_rot_sign.len()]), DType::F32)
        .map_err(|e| Error::Config(format!("neutrino2: dn_rot_sign GPU upload: {e}")))?;
    let dn_rot_q_dev = rocm
        .from_cpu(&dn_rot_q, &Shape::new(vec![dn_rot_q.len()]), DType::F32)
        .map_err(|e| Error::Config(format!("neutrino2: dn_rot_q GPU upload: {e}")))?;

    Ok(NeutrinoTbExpertBank {
        gu_tb_data: upload_raw_bytes_as_f32_buf(&rocm, &gu_data_raw.bytes)?,
        gu_tb_index: upload_raw_bytes_as_f32_buf(&rocm, &gu_idx_raw.bytes)?,
        gu_tb_scale: upload_raw_bytes_as_f32_buf(&rocm, &gu_scale_raw.bytes)?,
        gu_rot_sign_dev,
        gu_rot_q_dev,
        gu_q_dim,
        dn_tb_data: upload_raw_bytes_as_f32_buf(&rocm, &dn_data_raw.bytes)?,
        dn_tb_index: upload_raw_bytes_as_f32_buf(&rocm, &dn_idx_raw.bytes)?,
        dn_tb_scale: upload_raw_bytes_as_f32_buf(&rocm, &dn_scale_raw.bytes)?,
        dn_rot_sign_dev,
        dn_rot_q_dev,
        dn_q_dim,
        gu_rows,
        gu_cols,
        dn_rows,
        dn_cols,
    })
}

/// Dispatch on-device Neutrino-2 `R^T x` rotation (`diag(s)` + Hadamard + `Q`)
/// with optional `repeat_k` broadcast. Zero host sync; HIP graph-capturable.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_rot_t(
    rocm: &grim_backend_rocm::RocmDevice,
    bank: &NeutrinoTbExpertBank,
    src: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    n_rows: i32,
    repeat_k: i32,
    is_down: bool,
) -> Result<()> {
    let (rot_sign, rot_q, cols, q_dim) = if is_down {
        (
            bank.dn_rot_sign_dev.as_ref(),
            bank.dn_rot_q_dev.as_ref(),
            bank.dn_cols as i32,
            bank.dn_q_dim as i32,
        )
    } else {
        (
            bank.gu_rot_sign_dev.as_ref(),
            bank.gu_rot_q_dev.as_ref(),
            bank.gu_cols as i32,
            bank.gu_q_dim as i32,
        )
    };
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_rot_t_on_stream(
        rocm,
        src.device_ptr().unwrap_or(0),
        rot_sign.device_ptr().unwrap_or(0),
        rot_q.device_ptr().unwrap_or(0),
        dst.device_ptr().unwrap_or(0),
        n_rows,
        cols,
        q_dim,
        repeat_k,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: rot_t launch failed: {e}")))
}

/// Dispatch Neutrino-2 `tb_data` grouped MoE GEMV on the active ROCm stream.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_tb_moe(
    rocm: &grim_backend_rocm::RocmDevice,
    bank: &NeutrinoTbExpertBank,
    codebook: &dyn BackendStorage,
    a_rot: &dyn BackendStorage,
    expert_ids: &dyn BackendStorage,
    out: &dyn BackendStorage,
    k_top: i32,
    is_down: bool,
) -> Result<()> {
    let (tb_data, tb_index, tb_scale, rows, cols) = if is_down {
        (
            bank.dn_tb_data.as_ref(),
            bank.dn_tb_index.as_ref(),
            bank.dn_tb_scale.as_ref(),
            bank.dn_rows as i32,
            bank.dn_cols as i32,
        )
    } else {
        (
            bank.gu_tb_data.as_ref(),
            bank.gu_tb_index.as_ref(),
            bank.gu_tb_scale.as_ref(),
            bank.gu_rows as i32,
            bank.gu_cols as i32,
        )
    };
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_on_stream(
        rocm,
        a_rot.device_ptr().unwrap_or(0),
        tb_data.device_ptr().unwrap_or(0),
        tb_index.device_ptr().unwrap_or(0),
        tb_scale.device_ptr().unwrap_or(0),
        codebook.device_ptr().unwrap_or(0),
        expert_ids.device_ptr().unwrap_or(0),
        out.device_ptr().unwrap_or(0),
        k_top,
        rows,
        cols,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: tb_moe launch failed: {e}")))
}

/// Dispatch on-device deterministic expert-slot grouper for `tb_moe_grouped_i8_dot4`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_tb_group_slots(
    rocm: &grim_backend_rocm::RocmDevice,
    expert_ids: &dyn BackendStorage,
    group_expert: &dyn BackendStorage,
    group_count: &dyn BackendStorage,
    group_slots: &dyn BackendStorage,
    group_n_active: &dyn BackendStorage,
    total_k: i32,
    n_experts: i32,
) -> Result<()> {
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_group_slots_on_stream(
        rocm,
        expert_ids.device_ptr().unwrap_or(0),
        group_expert.device_ptr().unwrap_or(0),
        group_count.device_ptr().unwrap_or(0),
        group_slots.device_ptr().unwrap_or(0),
        group_n_active.device_ptr().unwrap_or(0),
        total_k,
        n_experts,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: tb_group_slots launch failed: {e}")))
}

/// Dispatch on-device Neutrino-2 `R^T x` rotation + symmetric per-576-tile `int8` quantization.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_rot_t_tb_i8(
    rocm: &grim_backend_rocm::RocmDevice,
    bank: &NeutrinoTbExpertBank,
    src: &dyn BackendStorage,
    dst_i8: &dyn BackendStorage,
    dst_sc: &dyn BackendStorage,
    n_rows: i32,
    is_down: bool,
) -> Result<()> {
    let (rot_sign, rot_q, cols, q_dim) = if is_down {
        (
            bank.dn_rot_sign_dev.as_ref(),
            bank.dn_rot_q_dev.as_ref(),
            bank.dn_cols as i32,
            bank.dn_q_dim as i32,
        )
    } else {
        (
            bank.gu_rot_sign_dev.as_ref(),
            bank.gu_rot_q_dev.as_ref(),
            bank.gu_cols as i32,
            bank.gu_q_dim as i32,
        )
    };
    let res = if tb_moe_allrates_enabled() {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_rot_t_tb_i8_fast_on_stream(
            rocm,
            src.device_ptr().unwrap_or(0),
            rot_sign.device_ptr().unwrap_or(0),
            rot_q.device_ptr().unwrap_or(0),
            dst_i8.device_ptr().unwrap_or(0),
            dst_sc.device_ptr().unwrap_or(0),
            n_rows,
            cols,
            q_dim,
            rocm.active_stream().cast(),
        )
    } else {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream(
            rocm,
            src.device_ptr().unwrap_or(0),
            rot_sign.device_ptr().unwrap_or(0),
            rot_q.device_ptr().unwrap_or(0),
            dst_i8.device_ptr().unwrap_or(0),
            dst_sc.device_ptr().unwrap_or(0),
            n_rows,
            cols,
            q_dim,
            rocm.active_stream().cast(),
        )
    };
    res.map_err(|e| Error::Config(format!("neutrino2: rot_t_tb_i8 launch failed: {e}")))
}

/// Whether Lever G (`GRIM_TB_MOE_ALLRATES`: SWAR r=4..8 unroll + count=1..4 + wave-shuffle FWHT)
/// is enabled (default `1`; set `0|false|off|no` to disable).
pub fn tb_moe_allrates_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_TB_MOE_ALLRATES").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether Lever C (`GRIM_TB_MOE_OPT`: low-LDS rate-4 unroll + fused `swiglu_rot_t_tb_i8`)
/// is enabled (default `1`; set `0|false|off|no` to disable).
pub fn tb_moe_opt_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_TB_MOE_OPT").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Dispatch fused softcapped SwiGLU + Neutrino-2 `R^T x` rotation + symmetric `int8` quantization.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_swiglu_rot_t_tb_i8(
    rocm: &grim_backend_rocm::RocmDevice,
    bank: &NeutrinoTbExpertBank,
    gu_src: &dyn BackendStorage,
    dst_i8: &dyn BackendStorage,
    dst_sc: &dyn BackendStorage,
    n_rows: i32,
    gate_cap: f32,
    up_cap: f32,
) -> Result<()> {
    let res = if tb_moe_allrates_enabled() {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast_on_stream(
            rocm,
            gu_src.device_ptr().unwrap_or(0),
            bank.dn_rot_sign_dev.device_ptr().unwrap_or(0),
            bank.dn_rot_q_dev.device_ptr().unwrap_or(0),
            dst_i8.device_ptr().unwrap_or(0),
            dst_sc.device_ptr().unwrap_or(0),
            n_rows,
            gate_cap,
            up_cap,
            bank.dn_cols as i32,
            bank.dn_q_dim as i32,
            rocm.active_stream().cast(),
        )
    } else {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_swiglu_rot_t_tb_i8_on_stream(
            rocm,
            gu_src.device_ptr().unwrap_or(0),
            bank.dn_rot_sign_dev.device_ptr().unwrap_or(0),
            bank.dn_rot_q_dev.device_ptr().unwrap_or(0),
            dst_i8.device_ptr().unwrap_or(0),
            dst_sc.device_ptr().unwrap_or(0),
            n_rows,
            gate_cap,
            up_cap,
            bank.dn_cols as i32,
            bank.dn_q_dim as i32,
            rocm.active_stream().cast(),
        )
    };
    res.map_err(|e| Error::Config(format!("neutrino2: swiglu_rot_t_tb_i8 launch failed: {e}")))
}

/// Dispatch expert-grouped `int8` `grim_sdot4` trellis MoE GEMV on the active stream.
/// S3 (`GRIM_TB_MOE_DN_FUSED=1`): fused deterministic split-tile `dn` projection
/// + weighted `k_top` expert accumulation directly into `out [seq, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_tb_moe_i8_dn_fused(
    rocm: &grim_backend_rocm::RocmDevice,
    bank: &NeutrinoTbExpertBank,
    codebook: &dyn grim_tensor::BackendStorage,
    a_i8: &dyn grim_tensor::BackendStorage,
    a_sc: &dyn grim_tensor::BackendStorage,
    group_expert: &dyn grim_tensor::BackendStorage,
    group_count: &dyn grim_tensor::BackendStorage,
    group_slots: &dyn grim_tensor::BackendStorage,
    group_n_active: &dyn grim_tensor::BackendStorage,
    router_w: &dyn grim_tensor::BackendStorage,
    out: &dyn grim_tensor::BackendStorage,
    seq: i32,
    k_top: i32,
    total_k: i32,
) -> Result<()> {
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile_dn_fused_on_stream(
        rocm,
        a_i8.device_ptr().unwrap_or(0),
        a_sc.device_ptr().unwrap_or(0),
        bank.dn_tb_data.device_ptr().unwrap_or(0),
        bank.dn_tb_index.device_ptr().unwrap_or(0),
        bank.dn_tb_scale.device_ptr().unwrap_or(0),
        codebook.device_ptr().unwrap_or(0),
        group_expert.device_ptr().unwrap_or(0),
        group_count.device_ptr().unwrap_or(0),
        group_slots.device_ptr().unwrap_or(0),
        group_n_active.device_ptr().unwrap_or(0),
        router_w.device_ptr().unwrap_or(0),
        out.device_ptr().unwrap_or(0),
        seq,
        k_top,
        total_k,
        bank.dn_rows as i32,
        bank.dn_cols as i32,
        rocm.active_stream().cast(),
    )
    .map_err(|e| grim_core::error::Error::Config(format!("neutrino2: tb_moe_dn_fused launch failed: {e}")))
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_tb_moe_i8(
    rocm: &grim_backend_rocm::RocmDevice,
    bank: &NeutrinoTbExpertBank,
    codebook: &dyn BackendStorage,
    a_i8: &dyn BackendStorage,
    a_sc: &dyn BackendStorage,
    group_expert: &dyn BackendStorage,
    group_count: &dyn BackendStorage,
    group_slots: &dyn BackendStorage,
    group_n_active: &dyn BackendStorage,
    out: &dyn BackendStorage,
    k_top: i32,
    total_k: i32,
    is_down: bool,
) -> Result<()> {
    let (tb_data, tb_index, tb_scale, rows, cols, a_per_token) = if is_down {
        (
            bank.dn_tb_data.as_ref(),
            bank.dn_tb_index.as_ref(),
            bank.dn_tb_scale.as_ref(),
            bank.dn_rows as i32,
            bank.dn_cols as i32,
            0i32,
        )
    } else {
        (
            bank.gu_tb_data.as_ref(),
            bank.gu_tb_index.as_ref(),
            bank.gu_tb_scale.as_ref(),
            bank.gu_rows as i32,
            bank.gu_cols as i32,
            1i32,
        )
    };
    let use_wg256 = !matches!(
        std::env::var("GRIM_TB_MOE_WG256").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    );
    let use_splittile = !matches!(
        std::env::var("GRIM_TB_MOE_SPLITTILE").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    );
    let res = if use_wg256 && use_splittile {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile_on_stream(
            rocm,
            a_i8.device_ptr().unwrap_or(0),
            a_sc.device_ptr().unwrap_or(0),
            tb_data.device_ptr().unwrap_or(0),
            tb_index.device_ptr().unwrap_or(0),
            tb_scale.device_ptr().unwrap_or(0),
            codebook.device_ptr().unwrap_or(0),
            group_expert.device_ptr().unwrap_or(0),
            group_count.device_ptr().unwrap_or(0),
            group_slots.device_ptr().unwrap_or(0),
            group_n_active.device_ptr().unwrap_or(0),
            out.device_ptr().unwrap_or(0),
            k_top,
            total_k,
            rows,
            cols,
            a_per_token,
            rocm.active_stream().cast(),
        )
    } else if use_wg256 {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_on_stream(
            rocm,
            a_i8.device_ptr().unwrap_or(0),
            a_sc.device_ptr().unwrap_or(0),
            tb_data.device_ptr().unwrap_or(0),
            tb_index.device_ptr().unwrap_or(0),
            tb_scale.device_ptr().unwrap_or(0),
            codebook.device_ptr().unwrap_or(0),
            group_expert.device_ptr().unwrap_or(0),
            group_count.device_ptr().unwrap_or(0),
            group_slots.device_ptr().unwrap_or(0),
            group_n_active.device_ptr().unwrap_or(0),
            out.device_ptr().unwrap_or(0),
            k_top,
            total_k,
            rows,
            cols,
            a_per_token,
            rocm.active_stream().cast(),
        )
    } else if tb_moe_allrates_enabled() {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_allrates_on_stream(
            rocm,
            a_i8.device_ptr().unwrap_or(0),
            a_sc.device_ptr().unwrap_or(0),
            tb_data.device_ptr().unwrap_or(0),
            tb_index.device_ptr().unwrap_or(0),
            tb_scale.device_ptr().unwrap_or(0),
            codebook.device_ptr().unwrap_or(0),
            group_expert.device_ptr().unwrap_or(0),
            group_count.device_ptr().unwrap_or(0),
            group_slots.device_ptr().unwrap_or(0),
            group_n_active.device_ptr().unwrap_or(0),
            out.device_ptr().unwrap_or(0),
            k_top,
            total_k,
            rows,
            cols,
            a_per_token,
            rocm.active_stream().cast(),
        )
    } else if tb_moe_opt_enabled() {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_r4fast_on_stream(
            rocm,
            a_i8.device_ptr().unwrap_or(0),
            a_sc.device_ptr().unwrap_or(0),
            tb_data.device_ptr().unwrap_or(0),
            tb_index.device_ptr().unwrap_or(0),
            tb_scale.device_ptr().unwrap_or(0),
            codebook.device_ptr().unwrap_or(0),
            group_expert.device_ptr().unwrap_or(0),
            group_count.device_ptr().unwrap_or(0),
            group_slots.device_ptr().unwrap_or(0),
            group_n_active.device_ptr().unwrap_or(0),
            out.device_ptr().unwrap_or(0),
            k_top,
            total_k,
            rows,
            cols,
            a_per_token,
            rocm.active_stream().cast(),
        )
    } else {
        grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_on_stream(
            rocm,
            a_i8.device_ptr().unwrap_or(0),
            a_sc.device_ptr().unwrap_or(0),
            tb_data.device_ptr().unwrap_or(0),
            tb_index.device_ptr().unwrap_or(0),
            tb_scale.device_ptr().unwrap_or(0),
            codebook.device_ptr().unwrap_or(0),
            group_expert.device_ptr().unwrap_or(0),
            group_count.device_ptr().unwrap_or(0),
            group_slots.device_ptr().unwrap_or(0),
            group_n_active.device_ptr().unwrap_or(0),
            out.device_ptr().unwrap_or(0),
            k_top,
            total_k,
            rows,
            cols,
            a_per_token,
            rocm.active_stream().cast(),
        )
    };
    res.map_err(|e| Error::Config(format!("neutrino2: tb_moe_i8 launch failed: {e}")))
}

/// Device-resident Neutrino-2 `nf_data` matrix (NF3/NF4/NF5 bit-sliced blocks)
/// for direct GhostRaven GEMV without host-side dequant/re-quant to Q8_0.
pub struct NeutrinoNfLinear {
    pub w_nf_dev: std::sync::Arc<dyn BackendStorage>,
    pub rot_sign_dev: std::sync::Arc<dyn BackendStorage>,
    pub rot_q_dev: std::sync::Arc<dyn BackendStorage>,
    pub rows: usize,
    pub cols: usize,
    pub bits: usize,
    pub group_size: usize,
    pub q_dim: usize,
    /// Optional low-rank correction `corr_a [rows, rank]` and `corr_b [rank, cols]` (f32 on device).
    pub corr_a_dev: Option<std::sync::Arc<dyn BackendStorage>>,
    pub corr_b_dev: Option<std::sync::Arc<dyn BackendStorage>>,
    pub corr_a_lin: Option<Linear>,
    pub corr_b_lin: Option<Linear>,
    pub corr_rank: usize,
}

/// Upload the shared Neutrino-2 `nf_table` (`I32 [1347]`) to ROCm device memory once.
pub fn upload_nf_table(
    ws: &WeightSource<'_>,
    device_ordinal: usize,
) -> Result<std::sync::Arc<dyn BackendStorage>> {
    let raw = ws.get_raw_packed("nf_table")?;
    let rocm = grim_backend_rocm::RocmDevice::shared(device_ordinal);
    let words_f32: Vec<f32> = raw
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    let stor = grim_backend_rocm::RocmStorage::copy_from_host(
        &words_f32,
        &Shape::new(vec![words_f32.len()]),
        DType::F32,
        &rocm.allocator_handle(),
        rocm.ordinal(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: upload_nf_table failed: {e}")))?;
    Ok(std::sync::Arc::new(stor))
}

/// Load a Neutrino-2 `{base_name}.nf_data` matrix directly onto ROCm device memory
/// in its native NF3/NF4/NF5 bit-sliced layout (no host dequant/re-quant).
#[allow(clippy::too_many_arguments)]
pub fn load_neutrino_nf_linear(
    ws: &WeightSource<'_>,
    base_name: &str,
    rows: usize,
    cols: usize,
    rot_sign: &[f32],
    rot_q: &[f32],
    q_dim: usize,
    device_ordinal: usize,
) -> Result<NeutrinoNfLinear> {
    let data_name = format!("{base_name}.nf_data");
    let meta = ws
        .meta(&data_name)
        .ok_or_else(|| Error::Config(format!("neutrino2: missing {data_name}")))?;
    let dims = &meta.shape;
    if dims.len() != 3 {
        return Err(Error::Config(format!(
            "neutrino2: {data_name} expected 3D shape, got {dims:?}"
        )));
    }
    let n_groups = dims[1];
    let words_per_block = dims[2];
    if n_groups == 0 || cols % n_groups != 0 {
        return Err(Error::Config(format!(
            "neutrino2: {data_name} cols={cols} not divisible by n_groups={n_groups} (dims={dims:?})"
        )));
    }
    let group_size = cols / n_groups;
    let bits = (words_per_block.saturating_sub(16)) / group_size;

    let raw = ws.get_raw_packed(&data_name)?;
    let words_f32: Vec<f32> = raw
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();

    let rocm = grim_backend_rocm::RocmDevice::shared(device_ordinal);
    let w_nf_dev = grim_backend_rocm::RocmStorage::copy_from_host(
        &words_f32,
        &Shape::new(vec![words_f32.len()]),
        DType::F32,
        &rocm.allocator_handle(),
        rocm.ordinal(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: upload {data_name} failed: {e}")))?;

    let rot_sign_dev = grim_backend_rocm::RocmStorage::copy_from_host(
        rot_sign,
        &Shape::new(vec![rot_sign.len()]),
        DType::F32,
        &rocm.allocator_handle(),
        rocm.ordinal(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: upload {data_name} rot_sign failed: {e}")))?;

    let rot_q_dev = grim_backend_rocm::RocmStorage::copy_from_host(
        rot_q,
        &Shape::new(vec![rot_q.len()]),
        DType::F32,
        &rocm.allocator_handle(),
        rocm.ordinal(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: upload {data_name} rot_q failed: {e}")))?;

    let mut corr_a_dev: Option<std::sync::Arc<dyn BackendStorage>> = None;
    let mut corr_b_dev: Option<std::sync::Arc<dyn BackendStorage>> = None;
    let mut corr_a_lin: Option<Linear> = None;
    let mut corr_b_lin: Option<Linear> = None;
    let mut corr_rank = 0usize;
    let corr_a_name = format!("{base_name}.corr_a");
    let corr_b_name = format!("{base_name}.corr_b");
    if ws.has_tensor(&corr_a_name) && ws.has_tensor(&corr_b_name) {
        let a_raw = ws.get_raw_packed(&corr_a_name)?;
        let b_raw = ws.get_raw_packed(&corr_b_name)?;
        let a_vals: Vec<f32> = a_raw
            .bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let b_vals: Vec<f32> = b_raw
            .bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        if rows > 0 && cols > 0 && a_vals.len() % rows == 0 && b_vals.len() % cols == 0 {
            let rank = a_vals.len() / rows;
            if b_vals.len() == rank * cols {
                corr_rank = rank;
                let a_arc: std::sync::Arc<dyn BackendStorage> = std::sync::Arc::new(
                    grim_backend_rocm::RocmStorage::copy_from_host(
                        &a_vals,
                        &Shape::new(vec![rows, rank]),
                        DType::F32,
                        &rocm.allocator_handle(),
                        rocm.ordinal(),
                    )
                    .map_err(|e| Error::Config(format!("neutrino2: upload {corr_a_name}: {e}")))?,
                );
                let b_arc: std::sync::Arc<dyn BackendStorage> = std::sync::Arc::new(
                    grim_backend_rocm::RocmStorage::copy_from_host(
                        &b_vals,
                        &Shape::new(vec![rank, cols]),
                        DType::F32,
                        &rocm.allocator_handle(),
                        rocm.ordinal(),
                    )
                    .map_err(|e| Error::Config(format!("neutrino2: upload {corr_b_name}: {e}")))?,
                );
                let mut a_l = Linear::from_tensor(
                    Tensor::new(
                        a_arc.clone(),
                        Shape::new(vec![rows, rank]),
                        DType::F32,
                        QuantProvenance::default(),
                        Device::Rocm(rocm.ordinal()),
                    ),
                    None,
                );
                a_l.alias_transpose_to_weight();
                let mut b_l = Linear::from_tensor(
                    Tensor::new(
                        b_arc.clone(),
                        Shape::new(vec![rank, cols]),
                        DType::F32,
                        QuantProvenance::default(),
                        Device::Rocm(rocm.ordinal()),
                    ),
                    None,
                );
                b_l.alias_transpose_to_weight();
                corr_a_dev = Some(a_arc);
                corr_b_dev = Some(b_arc);
                corr_a_lin = Some(a_l);
                corr_b_lin = Some(b_l);
            }
        }
    }

    Ok(NeutrinoNfLinear {
        w_nf_dev: std::sync::Arc::new(w_nf_dev),
        rot_sign_dev: std::sync::Arc::new(rot_sign_dev),
        rot_q_dev: std::sync::Arc::new(rot_q_dev),
        rows,
        cols,
        bits,
        group_size,
        q_dim,
        corr_a_dev,
        corr_b_dev,
        corr_a_lin,
        corr_b_lin,
        corr_rank,
    })
}

/// Dispatch on-device `R^T x` rotation for a `NeutrinoNfLinear` input activation.
pub fn dispatch_neutrino_nf_rot_t(
    rocm: &grim_backend_rocm::RocmDevice,
    lin: &NeutrinoNfLinear,
    src: &dyn BackendStorage,
    dst: &dyn BackendStorage,
    n_rows: i32,
) -> Result<()> {
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_rot_t_on_stream(
        rocm,
        src.device_ptr().unwrap_or(0),
        lin.rot_sign_dev.device_ptr().unwrap_or(0),
        lin.rot_q_dev.device_ptr().unwrap_or(0),
        dst.device_ptr().unwrap_or(0),
        n_rows,
        lin.cols as i32,
        lin.q_dim as i32,
        1,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: nf rot_t launch failed: {e}")))
}

/// Dispatch `grim_ghost_raven_nf_gemv_f32` for a `NeutrinoNfLinear` on the active stream.
pub fn dispatch_neutrino_nf_gemv(
    rocm: &grim_backend_rocm::RocmDevice,
    lin: &NeutrinoNfLinear,
    nf_table_dev: &dyn BackendStorage,
    x_rot: &dyn BackendStorage,
    out: &dyn BackendStorage,
    seq: i32,
) -> Result<()> {
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_nf_gemv_f32_on_stream(
        rocm,
        lin.w_nf_dev.device_ptr().unwrap_or(0),
        nf_table_dev.device_ptr().unwrap_or(0),
        x_rot.device_ptr().unwrap_or(0),
        out.device_ptr().unwrap_or(0),
        lin.rows as i32,
        lin.cols as i32,
        lin.bits as i32,
        lin.group_size as i32,
        seq,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: nf gemv launch failed: {e}")))
}

/// Dispatch on-device `R^T x` rotation + symmetric per-64 int8 quantization.
pub fn dispatch_neutrino_nf_rot_t_i8(
    rocm: &grim_backend_rocm::RocmDevice,
    lin: &NeutrinoNfLinear,
    src: &dyn BackendStorage,
    dst_i8: &dyn BackendStorage,
    dst_sc: &dyn BackendStorage,
    n_rows: i32,
) -> Result<()> {
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_rot_t_i8_on_stream(
        rocm,
        src.device_ptr().unwrap_or(0),
        lin.rot_sign_dev.device_ptr().unwrap_or(0),
        lin.rot_q_dev.device_ptr().unwrap_or(0),
        dst_i8.device_ptr().unwrap_or(0),
        dst_sc.device_ptr().unwrap_or(0),
        n_rows,
        lin.cols as i32,
        lin.q_dim as i32,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: nf rot_t_i8 launch failed: {e}")))
}

/// Dispatch `grim_ghost_raven_nf_gemv_i8_dot4` on the active stream.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_neutrino_nf_gemv_i8(
    rocm: &grim_backend_rocm::RocmDevice,
    lin: &NeutrinoNfLinear,
    nf_table_dev: &dyn BackendStorage,
    x_i8: &dyn BackendStorage,
    x_sc: &dyn BackendStorage,
    out: &dyn BackendStorage,
    seq: i32,
) -> Result<()> {
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_nf_gemv_i8_dot4_on_stream(
        rocm,
        lin.w_nf_dev.device_ptr().unwrap_or(0),
        nf_table_dev.device_ptr().unwrap_or(0),
        x_i8.device_ptr().unwrap_or(0),
        x_sc.device_ptr().unwrap_or(0),
        out.device_ptr().unwrap_or(0),
        lin.rows as i32,
        lin.cols as i32,
        lin.bits as i32,
        lin.group_size as i32,
        seq,
        rocm.active_stream().cast(),
    )
    .map_err(|e| Error::Config(format!("neutrino2: nf gemv_i8_dot4 launch failed: {e}")))
}
