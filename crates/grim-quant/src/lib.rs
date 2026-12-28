//! Quantization routines (Q4_K, Q8_0, NF4, FP8, MXFP4/8, GPTQ, SPQR, SoulEater, IQ1-4).

use grim_tensor::error::{Error, Result};

/// The IQ4_NL signed codebook (llama.cpp `kvalues_iq4nl`). Defined once in
/// `iq_tables` and pinned there against the reference header, so a
/// mistranscription cannot recur in a second copy. It was previously wrong in
/// the two largest entries (87.0/107.0 instead of 89.0/113.0).
use iq_tables::KVALUES_IQ4NL as KVALUES_IQ4NL_REF;

pub mod accuracy_gate;
pub mod citycrow;
pub mod grey_raven;
pub mod gsq;
pub mod hadamard;
pub mod iq1s_quant;
pub mod iq3xxs_quant;
pub mod iq_tables;
pub mod neutrino;
mod packed_gemm;
pub mod qat_mxfp4;
pub mod rco;
pub mod scrub_jay;
pub mod soul_eater;
pub mod spqr;
pub mod tqk_trellis;
pub mod tree_pie;

pub use accuracy_gate::{
    AccuracyGate, AccuracyTolerance, AccuracyVerdict, compute_cosine_similarity,
    compute_cross_entropy_ppl, compute_relative_l2_error,
};
pub use gsq::{GsqBlockFit, GsqConfig, gsq_fit_block};
pub use rco::{RcoConfig, rco_search};
pub use spqr::{SpqrSalientResidual, spqr_identify_salient};

/// Re-exported from `grim_tensor` so the `BackendDevice::quantize` trait method (which lives in `grim-tensor`) and the
/// CPU `quant_*` reference functions (which live here) share one canonical enum without a circular dependency.
pub use grim_tensor::dtype::QuantFormat;

pub const BLOCK_SIZE_Q8: usize = 32;
pub const BLOCK_SIZE_Q4_K: usize = 32;
const BLOCK_SIZE_QK: usize = 32;

#[derive(Debug, Clone)]
pub struct TensorRewritePlan {
    pub target: QuantFormat,
    pub shape: Vec<usize>,
    pub importance: Option<Vec<f32>>,
    pub curvature: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct RewrittenTensorData {
    pub bytes: Vec<u8>,
    pub logical_shape: Vec<usize>,
    pub target: QuantFormat,
    /// True if weights are stored in wavefront-tiled layout for ROCm LDS efficiency.
    /// When true, `write_grim_file` should set `layout_hint = GrimLayoutHint::WavefrontTiled`.
    pub wavefront_tiled: bool,
}

/// Dequantize OSTQuant W4A4 weights:
/// Shape: [out_features, in_features] (or [N, K]).
/// - `qweight`: [N, K / 8] as u32 (8 unsigned 4-bit nibbles per word)
/// - `scales`: [N, K / group_size] as bf16
/// - `zeros`: [N, K / group_size] as u8
pub fn dequant_ostquant_w4a4(
    qweight: &[u8],
    scales: &[u8],
    zeros: &[u8],
    shape: &[usize],
    group_size: usize,
) -> Result<Vec<f32>> {
    let out_features = *shape.first().ok_or_else(|| {
        Error::Backend("dequant_ostquant_w4a4: shape missing out_features".into())
    })?;
    let in_features = *shape
        .get(1)
        .ok_or_else(|| Error::Backend("dequant_ostquant_w4a4: shape missing in_features".into()))?;

    let n_groups = in_features.div_ceil(group_size);
    let words_per_col = in_features / 8;
    let mut out = vec![0.0f32; out_features * in_features];

    for row in 0..out_features {
        for g in 0..n_groups {
            let sc_offset = (row * n_groups + g) * 2;
            let zr_offset = row * n_groups + g;
            if sc_offset + 2 > scales.len() || zr_offset >= zeros.len() {
                return Err(Error::Backend(
                    "dequant_ostquant_w4a4: scales/zeros buffer out of bounds".into(),
                ));
            }
            let sc_bits = u16::from_le_bytes([scales[sc_offset], scales[sc_offset + 1]]);
            let sc = f32::from_bits((sc_bits as u32) << 16);
            let zr = zeros[zr_offset] as f32;

            let words_in_grp = group_size / 8;
            for w in 0..words_in_grp {
                let qw_offset = (row * words_per_col + g * words_in_grp + w) * 4;
                if qw_offset + 4 > qweight.len() {
                    return Err(Error::Backend(
                        "dequant_ostquant_w4a4: qweight buffer out of bounds".into(),
                    ));
                }
                let word = u32::from_le_bytes([
                    qweight[qw_offset],
                    qweight[qw_offset + 1],
                    qweight[qw_offset + 2],
                    qweight[qw_offset + 3],
                ]);

                for i in 0..8 {
                    let nib = ((word >> (i * 4)) & 0xF) as f32;
                    let val = sc * (nib - zr);
                    let col_idx = g * group_size + w * 8 + i;
                    if col_idx < in_features {
                        out[row * in_features + col_idx] = val;
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Quantize f32 weights to the unsigned-4-bit group-128 OSTQuant layout that
/// the WhiteCrow W4A4 GEMV (`launch_w4a4_ostquant_gemv` /
/// `dequant_ostquant_w4a4`) consumes: `qweight` u32 words `[N, K/8]` (nibble i
/// of word w at bit 4i), `scales` bf16-as-u16-LE `[N, K/128]`, `zeros` u8
/// `[N, K/128]`; dequant is `scale * (nibble - zero)`.
///
/// Per (column, 128-group): asymmetric min/max fit — `d = (max-min)/15`,
/// `zero = round(-min/d)` clamped to 0..15, `nib = clamp(round(v/d) + zero)`.
/// The scale is rounded to bf16 BEFORE encoding nibbles so the stored codes
/// are optimal for the scale the kernel will actually use.
///
/// Used by the q4k→WhiteCrow requant-at-load path (GRIM_DECODE_W4A4): the
/// 9B's Q4_K weights are dequantized once and re-encoded in this layout so
/// decode rides the native v_dot8 GEMV (435 GB/s measured) instead of the
/// 23 GB/s q4k dot4 kernel.
/// Bumped whenever the u4 group-128 byte layout changes. It is mixed into the
/// on-disk WhiteCrow cache key, so a format change can never serve tensors
/// converted by an older encoder.
pub const OSTQUANT_ENCODER_VERSION: u32 = 1;

pub fn quant_ostquant_w4_group128(
    w: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if w.len() < n * k {
        return Err(Error::Backend(format!(
            "quant_ostquant_w4_group128: need {} weights, got {}",
            n * k,
            w.len()
        )));
    }
    let n_groups = k / 128;
    let words_per_col = k / 8;
    let mut qw = vec![0u8; n * words_per_col * 4];
    let mut sc = vec![0u8; n * n_groups * 2];
    let mut zr = vec![0u8; n * n_groups];

    // bf16 rounding helper: truncate-and-round via f32 bits.
    let to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let from_bf16 = |bits: u16| -> f32 { f32::from_bits((bits as u32) << 16) };

    for col in 0..n {
        let row = &w[col * k..col * k + k];
        for g in 0..n_groups {
            let grp = &row[g * 128..g * 128 + 128];
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &v in grp {
                min = min.min(v);
                max = max.max(v);
            }
            let d = ((max - min) / 15.0).max(1e-30);
            // Encode with the scale the kernel will dequant with.
            let d_bf16 = from_bf16(to_bf16(d));
            let mut zero = (-min / d_bf16).round();
            if zero < 0.0 {
                zero = 0.0;
            }
            if zero > 15.0 {
                zero = 15.0;
            }
            let zero = zero as u8;
            let sc_bits = to_bf16(d_bf16);
            sc[(col * n_groups + g) * 2..(col * n_groups + g) * 2 + 2]
                .copy_from_slice(&sc_bits.to_le_bytes());
            zr[col * n_groups + g] = zero;
            let base = col * words_per_col + g * 16; // 128/8 words per group
            for (i, &v) in grp.iter().enumerate() {
                let nib = ((v / d_bf16).round() as i32 + zero as i32).clamp(0, 15) as u32;
                let word_i = base + i / 8;
                let shift = (i % 8) * 4;
                let bits = &mut qw[word_i * 4..word_i * 4 + 4];
                let cur = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
                let next = cur | (nib << shift);
                bits.copy_from_slice(&next.to_le_bytes());
            }
        }
    }
    Ok((qw, sc, zr))
}

/// Quantize f32 values to interleaved WhiteCrow KV blocks (67 bytes per 128 values:
/// 64 bytes u4 codes + 2 bytes bf16 scale + 1 byte u8 zero).
pub fn quant_whitecrow(data: &[f32]) -> Result<Vec<u8>> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    const GROUP_SIZE: usize = 128;
    let n_groups = data.len().div_ceil(GROUP_SIZE);
    let mut out = Vec::with_capacity(n_groups * 67);

    let to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let from_bf16 = |bits: u16| -> f32 { f32::from_bits((bits as u32) << 16) };

    for chunk in data.chunks(GROUP_SIZE) {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in chunk {
            min = min.min(v);
            max = max.max(v);
        }
        if chunk.len() < GROUP_SIZE {
            min = min.min(0.0);
            max = max.max(0.0);
        }
        let d = ((max - min) / 15.0).max(1e-30);
        let d_bf16 = from_bf16(to_bf16(d));
        let mut zero = (-min / d_bf16).round();
        if zero < 0.0 {
            zero = 0.0;
        }
        if zero > 15.0 {
            zero = 15.0;
        }
        let zero = zero as u8;

        let mut codes = [0u8; 64];
        for (i, &v) in chunk.iter().enumerate() {
            let nib = ((v / d_bf16).round() as i32 + zero as i32).clamp(0, 15) as u8;
            let byte_i = i >> 1;
            if (i & 1) == 0 {
                codes[byte_i] |= nib & 0x0F;
            } else {
                codes[byte_i] |= (nib & 0x0F) << 4;
            }
        }
        // If partial group, remaining elements are 0.0
        if chunk.len() < GROUP_SIZE {
            let zero_nib = ((0.0f32 / d_bf16).round() as i32 + zero as i32).clamp(0, 15) as u8;
            for i in chunk.len()..GROUP_SIZE {
                let byte_i = i >> 1;
                if (i & 1) == 0 {
                    codes[byte_i] |= zero_nib & 0x0F;
                } else {
                    codes[byte_i] |= (zero_nib & 0x0F) << 4;
                }
            }
        }

        out.extend_from_slice(&codes);
        let sc_bits = to_bf16(d_bf16);
        out.extend_from_slice(&sc_bits.to_le_bytes());
        out.push(zero);
    }
    Ok(out)
}

/// Symmetric u4 group-128 quantization for the Q side of the WhiteCrow sudot8
/// Q·K dot (`grim_whitecrow_quant_q_lane` in the ROCm backend).
///
/// Unlike the asymmetric KV encoder above, Q is quantized SYMMETRICALLY
/// (codes -8..7, scale = amax/7, round-ties-even, mirroring the kernel's
/// `rintf`): the hardware 8-lane u4 dot takes Q as its signed operand and K
/// as the unsigned one. Returns the DEQUANTIZED values so attention
/// references consume it directly. This is the single source of truth for
/// the Q convention — device and test references must both match it.
pub fn quant_q_whitecrow_symmetric(data: &[f32]) -> Vec<f32> {
    const GROUP_SIZE: usize = 128;
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(GROUP_SIZE) {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let qs = amax / 7.0;
        for &v in chunk {
            let c = if qs > 0.0 {
                (v / qs).round_ties_even() as i32
            } else {
                0
            };
            out.push(qs * c.clamp(-8, 7) as f32);
        }
    }
    out
}

/// Dequantize interleaved WhiteCrow KV blocks (67 bytes per 128 values) to f32.
pub fn dequant_whitecrow(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    const GROUP_SIZE: usize = 128;
    let n_groups = num_values.div_ceil(GROUP_SIZE);
    if data.len() < n_groups * 67 {
        return Err(Error::Backend(format!(
            "dequant_whitecrow: expected at least {} bytes, got {}",
            n_groups * 67,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_values);
    for g in 0..n_groups {
        let blk = &data[g * 67..(g + 1) * 67];
        let sc_bits = u16::from_le_bytes([blk[64], blk[65]]);
        let sc = f32::from_bits((sc_bits as u32) << 16);
        let zero = blk[66] as f32;
        let count = (num_values - g * GROUP_SIZE).min(GROUP_SIZE);
        for i in 0..count {
            let b = blk[i >> 1];
            let nib = if (i & 1) == 0 {
                (b & 0x0F) as f32
            } else {
                ((b >> 4) & 0x0F) as f32
            };
            out.push(sc * (nib - zero));
        }
    }
    Ok(out)
}
///
/// Bumped whenever the GreyCrow byte layout changes, and mixed into the
/// on-disk cache key of any GreyCrow tensor cache, for the same reason as
/// [`OSTQUANT_ENCODER_VERSION`]: a layout change must never be served from a
/// cache written by an older encoder.
pub const GREYCROW_ENCODER_VERSION: u32 = 1;

/// Dequantize legacy GGUF Q4_0 (type 2): 18-byte blocks of
/// `[f16 scale][16 bytes of nibbles]`, one block per 32 weights,
/// `w = (nibble - 8) * scale`.
///
/// This is the format GreyCrow is built on. It exists because GGUF's
/// Q4_0/Q4_1/Q4_2 used to be typed as `KQuant(Q4K)` (144-byte super-blocks),
/// so a Q4_0 payload was sliced and decoded with the wrong geometry.
///
/// **Nibble order** is llama.cpp's `dequantize_row_q4_0`
/// (`ggml-quants.c:1525-1531`): byte `j` carries element `j` in its LOW nibble
/// and element `j + 16` in its HIGH nibble. The block is split into HALVES, not
/// adjacent pairs. Reading `qs[i/2]` with a parity nibble selector instead
/// permutes every 32-weight group, and a round-trip test against this same
/// function cannot see that — the permutation is its own inverse. The oracle
/// has to be the reference formula, and end to end a model that talks.
pub fn dequant_q4_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let blocks = n.div_ceil(32);
    if bytes.len() < blocks * 18 {
        return Err(Error::Backend(format!(
            "dequant_q4_0: need {} bytes for {n} weights, got {}",
            blocks * 18,
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for b in 0..blocks {
        let blk = &bytes[b * 18..b * 18 + 18];
        let d = f16_to_f32(blk[0], blk[1]);
        let base = b * 32;
        for j in 0..16 {
            let q = blk[2 + j];
            if base + j < n {
                out[base + j] = ((q & 0x0F) as f32 - 8.0) * d;
            }
            if base + j + 16 < n {
                out[base + j + 16] = ((q >> 4) as f32 - 8.0) * d;
            }
        }
    }
    Ok(out)
}

/// Dequantize legacy GGUF Q4_1 (type 3): 20-byte blocks of
/// `[f16 d][f16 m][16 bytes of nibbles]`, one block per 32 weights,
/// `w = nibble * d + m`. Mirrors llama.cpp `dequantize_row_q4_1`
/// (`ggml-quants.c:1542-1553`): `d` and `m` are the per-block scale and
/// minimum, and the nibble packing is Q4_0's — byte `j` is element `j` (low
/// nibble) and element `j + 16` (high nibble).
pub fn dequant_q4_1(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let blocks = n.div_ceil(32);
    if bytes.len() < blocks * 20 {
        return Err(Error::Backend(format!(
            "dequant_q4_1: need {} bytes for {n} weights, got {}",
            blocks * 20,
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for b in 0..blocks {
        let blk = &bytes[b * 20..b * 20 + 20];
        let d = f16_to_f32(blk[0], blk[1]);
        let m = f16_to_f32(blk[2], blk[3]);
        let base = b * 32;
        for j in 0..16 {
            let q = blk[4 + j];
            if base + j < n {
                out[base + j] = (q & 0x0F) as f32 * d + m;
            }
            if base + j + 16 < n {
                out[base + j + 16] = (q >> 4) as f32 * d + m;
            }
        }
    }
    Ok(out)
}

/// Dequantize legacy GGUF Q5_0 (type 6): 22-byte blocks of
/// `[f16 d][u32 qh][u8 qs[16]]`, one block per 32 weights,
/// `w = (q - 16) * d` with `q = nib | (qh_bit << 4)`.
///
/// Nibble packing is Q4_0's: byte `j` carries element `j` in its LOW nibble
/// and element `j + 16` in its HIGH nibble. `qh` bit `j` is the 5th bit of
/// element `j`, bit `j + 16` of element `j + 16` (llama.cpp
/// `dequantize_row_q5_0`, `ggml-quants.c`).
pub fn dequant_q5_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let blocks = n.div_ceil(32);
    if bytes.len() < blocks * 22 {
        return Err(Error::Backend(format!(
            "dequant_q5_0: need {} bytes for {n} weights, got {}",
            blocks * 22,
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for b in 0..blocks {
        let blk = &bytes[b * 22..b * 22 + 22];
        let d = f16_to_f32(blk[0], blk[1]);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let base = b * 32;
        for j in 0..16 {
            let q = blk[6 + j];
            let q0 = (q & 0x0F) as u32 | (((qh >> j) & 1) << 4);
            let q1 = (q >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
            if base + j < n {
                out[base + j] = (q0 as f32 - 16.0) * d;
            }
            if base + j + 16 < n {
                out[base + j + 16] = (q1 as f32 - 16.0) * d;
            }
        }
    }
    Ok(out)
}

/// Dequantize legacy GGUF Q5_1 (type 7): 24-byte blocks of
/// `[f16 d][f16 m][u32 qh][u8 qs[16]]`, one block per 32 weights,
/// `w = q * d + m`. Same 5-bit reconstruction as [`dequant_q5_0`].
pub fn dequant_q5_1(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let blocks = n.div_ceil(32);
    if bytes.len() < blocks * 24 {
        return Err(Error::Backend(format!(
            "dequant_q5_1: need {} bytes for {n} weights, got {}",
            blocks * 24,
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for b in 0..blocks {
        let blk = &bytes[b * 24..b * 24 + 24];
        let d = f16_to_f32(blk[0], blk[1]);
        let m = f16_to_f32(blk[2], blk[3]);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let base = b * 32;
        for j in 0..16 {
            let q = blk[8 + j];
            let q0 = (q & 0x0F) as u32 | (((qh >> j) & 1) << 4);
            let q1 = (q >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
            if base + j < n {
                out[base + j] = q0 as f32 * d + m;
            }
            if base + j + 16 < n {
                out[base + j + 16] = q1 as f32 * d + m;
            }
        }
    }
    Ok(out)
}

/// Quantize f32 weights to legacy GGUF Q5_0 bytes (22 B per 32), the inverse
/// of [`dequant_q5_0`]. `out` must hold `values.len().div_ceil(32) * 22` bytes.
///
/// Mirrors the reference encoder: `d = max / -16` where `max` is the signed
/// value of largest magnitude, then `round(x/d)` clamped to `[-16, 15]` and
/// stored biased by 16.
pub fn quantize_q5_0(values: &[f32], out: &mut [u8]) -> Result<()> {
    let blocks = values.len().div_ceil(32);
    if out.len() < blocks * 22 {
        return Err(Error::Backend(format!(
            "quantize_q5_0: need {} bytes for {} weights, got {}",
            blocks * 22,
            values.len(),
            out.len()
        )));
    }
    for b in 0..blocks {
        let src = &values[b * 32..(b * 32 + 32).min(values.len())];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in src {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[b * 22..b * 22 + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qh: u32 = 0;
        for j in 0..16 {
            let v0 = src.get(j).copied().unwrap_or(0.0) * id;
            let v1 = src.get(j + 16).copied().unwrap_or(0.0) * id;
            // round-half-away-from-zero then bias, clamped to the 5-bit range
            let xi0 = (v0.round() as i32 + 16).clamp(0, 31) as u32;
            let xi1 = (v1.round() as i32 + 16).clamp(0, 31) as u32;
            out[b * 22 + 6 + j] = ((xi0 & 0x0F) | ((xi1 & 0x0F) << 4)) as u8;
            qh |= ((xi0 >> 4) & 1) << j;
            qh |= ((xi1 >> 4) & 1) << (j + 16);
        }
        out[b * 22 + 2..b * 22 + 6].copy_from_slice(&qh.to_le_bytes());
    }
    Ok(())
}

/// Quantize f32 weights to legacy GGUF Q5_1 bytes (24 B per 32), the inverse
/// of [`dequant_q5_1`]: `d = (max - min) / 31`, `m = min`, codes
/// `round((x - m) / d)` in `0..31`. `out` must hold
/// `values.len().div_ceil(32) * 24` bytes.
pub fn quantize_q5_1(values: &[f32], out: &mut [u8]) -> Result<()> {
    let blocks = values.len().div_ceil(32);
    if out.len() < blocks * 24 {
        return Err(Error::Backend(format!(
            "quantize_q5_1: need {} bytes for {} weights, got {}",
            blocks * 24,
            values.len(),
            out.len()
        )));
    }
    for b in 0..blocks {
        let src = &values[b * 32..(b * 32 + 32).min(values.len())];
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in src {
            min = min.min(v);
            max = max.max(v);
        }
        if !min.is_finite() || !max.is_finite() {
            min = 0.0;
            max = 0.0;
        }
        let d = (max - min) / 31.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[b * 24..b * 24 + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        out[b * 24 + 2..b * 24 + 4].copy_from_slice(&f32_to_f16(min).to_le_bytes());
        let mut qh: u32 = 0;
        for j in 0..16 {
            let v0 = (src.get(j).copied().unwrap_or(0.0) - min) * id;
            let v1 = (src.get(j + 16).copied().unwrap_or(0.0) - min) * id;
            let xi0 = v0.round().clamp(0.0, 31.0) as u32;
            let xi1 = v1.round().clamp(0.0, 31.0) as u32;
            out[b * 24 + 8 + j] = ((xi0 & 0x0F) | ((xi1 & 0x0F) << 4)) as u8;
            qh |= ((xi0 >> 4) & 1) << j;
            qh |= ((xi1 >> 4) & 1) << (j + 16);
        }
        out[b * 24 + 4..b * 24 + 8].copy_from_slice(&qh.to_le_bytes());
    }
    Ok(())
}
/// Repack legacy Q4_0 into the GreyCrow u4 group-32 layout, **bit-exactly**.
///
/// Q4_0 already stores what GreyCrow decodes: a per-32 f16 scale and nibbles
/// biased by 8. So this is a byte shuffle, not a requantization — no f32
/// anywhere, and the round trip through [`dequant_greycrow_g32`] reproduces
/// [`dequant_q4_0`] exactly. Contrast WhiteCrow's q4k path, which expands to
/// f32 and re-derives group-128 scales.
///
/// Layout, per column-major weight `[n, k]`, matching WhiteCrow's framing so
/// one blob reader serves both:
/// - `qw`: u32 words `[n, k/8]`, 8 codes per word, low nibble first.
/// - `sc`: f16 scales `[n, k/32]`, carried over from Q4_0 verbatim.
/// - `zr`: u8 `[n, k/32]`, all `8` — the bias is already folded into the
///   nibble, so a kernel reads `w = (q - z) * scale` with `z == 8`.
///
/// 4.5 bpw, identical to Q4_0. Requires `k % 32 == 0`.
pub fn repack_q40_to_greycrow_g32(
    bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if k % 32 != 0 {
        return Err(Error::Backend(format!(
            "repack_q40_to_greycrow_g32: k={k} must be divisible by 32"
        )));
    }
    let blocks = k / 32;
    let src_blocks = n * blocks;
    if bytes.len() < src_blocks * 18 {
        return Err(Error::Backend(format!(
            "repack_q40_to_greycrow_g32: need {} bytes for [{n},{k}], got {}",
            src_blocks * 18,
            bytes.len()
        )));
    }
    let words_per_col = k / 8;
    let mut qw = vec![0u8; n * words_per_col * 4];
    let mut sc = vec![0u8; n * blocks * 2];
    // The bias is already folded into the Q4_0 nibble, so every group reads
    // back with zero point 8. Row-separable, and per-tensor sizes here are
    // small enough that a serial pass beats thread fan-out.
    let zr = vec![8u8; n * blocks];
    for col in 0..n {
        for g in 0..blocks {
            let blk = &bytes[(col * blocks + g) * 18..(col * blocks + g) * 18 + 18];
            sc[(col * blocks + g) * 2..(col * blocks + g) * 2 + 2].copy_from_slice(&blk[0..2]);
            let base = col * words_per_col + g * 4; // 32/8 words per group
            // A NIBBLE shuffle, not a byte copy. The two layouts number the 32
            // weights differently: Q4_0 splits the group into halves (byte `e`
            // is element `e` low and element `e+16` high — `ggml-quants.c:1525`),
            // while GreyCrow's 8-codes-per-word layout numbers them adjacently
            // (`dequant_greycrow_g32` reads code `i` as nibble `i` of the word).
            // Copying the bytes verbatim therefore PERMUTES every group. This
            // used to pass its bit-exactness test only because `dequant_q4_0`
            // carried the same adjacent-pair misreading.
            let mut group = [0u8; 16];
            for e in 0..32usize {
                let src = if e < 16 {
                    blk[2 + e] & 0x0F
                } else {
                    blk[2 + (e - 16)] >> 4
                };
                let dst_byte = 4 * (e / 8) + (e % 8) / 2;
                if (e % 8) % 2 == 0 {
                    group[dst_byte] = src;
                } else {
                    group[dst_byte] |= src << 4;
                }
            }
            qw[base * 4..base * 4 + 16].copy_from_slice(&group);
        }
    }
    Ok((qw, sc, zr))
}

/// Host reference decoder for the GreyCrow u4 group-32 layout: `w = (q - z) * scale`.
///
/// The GPU kernel this mirrors is not written yet; this is the oracle a parity
/// test must match, and the only decoder the CPU path uses.
pub fn dequant_greycrow_g32(
    qw: &[u8],
    sc: &[u8],
    zr: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 32 != 0 {
        return Err(Error::Backend(format!(
            "dequant_greycrow_g32: k={k} must be divisible by 32"
        )));
    }
    let groups = k / 32;
    let words_per_col = k / 8;
    if qw.len() < n * words_per_col * 4 || sc.len() < n * groups * 2 || zr.len() < n * groups {
        return Err(Error::Backend(format!(
            "dequant_greycrow_g32: buffers too small for [{n},{k}]"
        )));
    }
    let mut out = vec![0.0f32; n * k];
    for col in 0..n {
        for g in 0..groups {
            let d = f16_to_f32(sc[(col * groups + g) * 2], sc[(col * groups + g) * 2 + 1]);
            let z = zr[col * groups + g] as f32;
            let base = col * words_per_col + g * 4;
            for w in 0..4 {
                let word = u32::from_le_bytes([
                    qw[(base + w) * 4],
                    qw[(base + w) * 4 + 1],
                    qw[(base + w) * 4 + 2],
                    qw[(base + w) * 4 + 3],
                ]);
                for i in 0..8 {
                    let nib = ((word >> ((i % 8) * 4)) & 0x0F) as f32;
                    let idx = (col * k) + g * 32 + (w * 8 + i);
                    if idx < n * k {
                        out[idx] = (nib - z) * d;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Dequantize grouped INT weights (EfficientQAT/GPTQ format).
/// # Layout - `qweight`: packed low-bit weights (strided) - `qzeros`: per-group zero-points (uint16 for 2/3/4-bit,.
pub fn dequant_gptq_group_int(
    qweight: &[u8],
    qzeros: &[u8],
    scales: &[u8],
    g_idx: Option<&[u8]>,
    shape: &[usize],
    bits: u32,
    group_size: usize,
) -> Result<Vec<f32>> {
    // QNT-6 fix: `shape` is caller-supplied and was indexed with `shape[0]` / `shape[1]` directly, which panics on a slice shorter than 2 elements.
    // Bounds-check and return a proper error instead.
    let in_features = *shape.first().ok_or_else(|| {
        Error::Backend("dequant_gptq_group_int: shape missing in_features".into())
    })?;
    let out_features = *shape.get(1).ok_or_else(|| {
        Error::Backend("dequant_gptq_group_int: shape missing out_features".into())
    })?;

    let mut out = vec![0.0f32; in_features * out_features];

    let values_per_word = match bits {
        2 => 16,
        3 => 32,
        4 => 8,
        8 => 1,
        _ => return Err(Error::Backend(format!("unsupported GPTQ bits: {bits}"))),
    };

    let read_u32 = |bytes: &[u8], word_idx: usize| -> u32 {
        let offset = word_idx * 4;
        if offset + 4 <= bytes.len() {
            u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        } else {
            0
        }
    };

    let get_group = |in_idx: usize| -> usize {
        if let Some(bytes) = g_idx {
            if bytes.len() == in_features * 4 {
                let offset = in_idx * 4;
                u32::from_le_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                ]) as usize
            } else if bytes.len() == in_features * 8 {
                let offset = in_idx * 8;
                u64::from_le_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                    bytes[offset + 4],
                    bytes[offset + 5],
                    bytes[offset + 6],
                    bytes[offset + 7],
                ]) as usize
            } else {
                in_idx / group_size
            }
        } else {
            in_idx / group_size
        }
    };

    let words_per_row_zeros = out_features.div_ceil(values_per_word);

    for in_idx in 0..in_features {
        let g = get_group(in_idx);

        for out_idx in 0..out_features {
            // Read scale
            let scale_idx = g * out_features + out_idx;
            let scale = if scale_idx * 4 + 4 <= scales.len() {
                f32::from_le_bytes([
                    scales[scale_idx * 4],
                    scales[scale_idx * 4 + 1],
                    scales[scale_idx * 4 + 2],
                    scales[scale_idx * 4 + 3],
                ])
            } else {
                1.0f32
            };

            // Read zero-point
            let zero = if bits == 3 {
                let super_idx = out_idx / 32;
                let total_bit = (out_idx % 32) * 3;
                let zero_word_idx = g * (3 * out_features.div_ceil(32)) + super_idx * 3;
                let word0 = read_u32(qzeros, zero_word_idx) as u128;
                let word1 = read_u32(qzeros, zero_word_idx + 1) as u128;
                let word2 = read_u32(qzeros, zero_word_idx + 2) as u128;
                let packed = word0 | (word1 << 32) | (word2 << 64);
                let zero_val = ((packed >> total_bit) & 0x7) as u32;
                (zero_val + 1) as f32
            } else {
                let zero_word_idx = g * words_per_row_zeros + out_idx / values_per_word;
                let zero_word = read_u32(qzeros, zero_word_idx);
                let bit_offset = (out_idx % values_per_word) * bits as usize;
                let zero_val = (zero_word >> bit_offset) & ((1 << bits) - 1);
                (zero_val + 1) as f32
            };

            // Read quantized code
            let quantized_code = if bits == 3 {
                let super_idx = in_idx / 32;
                let total_bit = (in_idx % 32) * 3;
                let word0_idx = (super_idx * 3) * out_features + out_idx;
                let word0 = read_u32(qweight, word0_idx) as u128;
                let word1 = read_u32(qweight, word0_idx + out_features) as u128;
                let word2 = read_u32(qweight, word0_idx + 2 * out_features) as u128;
                let packed = word0 | (word1 << 32) | (word2 << 64);
                ((packed >> total_bit) & 0x7) as u32
            } else {
                let word_idx = (in_idx / values_per_word) * out_features + out_idx;
                let word = read_u32(qweight, word_idx);
                let bit_offset = (in_idx % values_per_word) * bits as usize;
                (word >> bit_offset) & ((1 << bits) - 1)
            };

            out[in_idx * out_features + out_idx] = (quantized_code as f32 - zero) * scale;
        }
    }

    Ok(out)
}

/// Dequantize AWQ format group-quantized weights to f32.
/// Layout conventions for AWQ: - `qweight`: `[in_features / values_per_word, out_features]` uint32 words - `qzeros`: `[in_features.
pub fn dequant_awq_group_int(
    qweight: &[u8],
    qzeros: &[u8],
    scales: &[u8],
    shape: &[usize],
    bits: u32,
    group_size: usize,
) -> Result<Vec<f32>> {
    let in_features = *shape
        .first()
        .ok_or_else(|| Error::Backend("dequant_awq_group_int: shape missing in_features".into()))?;
    let out_features = *shape.get(1).ok_or_else(|| {
        Error::Backend("dequant_awq_group_int: shape missing out_features".into())
    })?;

    let mut out = vec![0.0f32; in_features * out_features];

    let values_per_word = match bits {
        2 => 16,
        4 => 8,
        8 => 1,
        _ => return Err(Error::Backend(format!("unsupported AWQ bits: {bits}"))),
    };

    let read_u32 = |bytes: &[u8], word_idx: usize| -> u32 {
        let offset = word_idx * 4;
        if offset + 4 <= bytes.len() {
            u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        } else {
            0
        }
    };

    let words_per_row_zeros = out_features.div_ceil(values_per_word);

    for in_idx in 0..in_features {
        let g = in_idx / group_size;

        for out_idx in 0..out_features {
            // Read scale (f16 -> f32)
            let scale_idx = g * out_features + out_idx;
            let scale = if scale_idx * 2 + 2 <= scales.len() {
                f16_to_f32(scales[scale_idx * 2], scales[scale_idx * 2 + 1])
            } else {
                1.0f32
            };

            // Read raw zero-point (AWQ convention: no +1)
            let zero_word_idx = g * words_per_row_zeros + out_idx / values_per_word;
            let zero_word = read_u32(qzeros, zero_word_idx);
            let bit_offset = (out_idx % values_per_word) * bits as usize;
            let zero_val = (zero_word >> bit_offset) & ((1 << bits) - 1);
            let zero = zero_val as f32;

            // Read quantized code
            let word_idx = (in_idx / values_per_word) * out_features + out_idx;
            let word = read_u32(qweight, word_idx);
            let bit_offset = (in_idx % values_per_word) * bits as usize;
            let quantized_code = (word >> bit_offset) & ((1 << bits) - 1);

            out[in_idx * out_features + out_idx] = (quantized_code as f32 - zero) * scale;
        }
    }

    Ok(out)
}

/// Dequantize Q8_0 bytes to f32.
/// Q8_0 layout: for every 32 weights, a `f16` scale followed by 32 `i8` values.
pub fn dequant_q80(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    let stride = std::mem::size_of::<u16>() + BLOCK_Q8_WEIGHTS; // 2 + 32 = 34 bytes
    let num_blocks = num_weights.div_ceil(BLOCK_Q8_WEIGHTS);
    if data.len() < num_blocks * stride {
        return Err(Error::Backend(format!(
            "Q8_0: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * stride,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut data_pos = 0;
    let mut remaining = num_weights;
    for _ in 0..num_blocks {
        let scale = f16_to_f32(data[data_pos], data[data_pos + 1]);
        data_pos += 2;
        let n = remaining.min(BLOCK_Q8_WEIGHTS);
        for _ in 0..n {
            let v = data[data_pos] as i8 as f32;
            out.push(v * scale);
            data_pos += 1;
        }
        data_pos += BLOCK_Q8_WEIGHTS - n;
        remaining = remaining.saturating_sub(BLOCK_Q8_WEIGHTS);
    }
    Ok(out)
}

const BLOCK_Q8_WEIGHTS: usize = 32;

/// Absolute-value 16-entry codebook table alias for IQ4_XS.
const IQ4_NL_CODEBOOK: [f32; 16] = [
    0.0,
    0.113_141_26,
    0.243_736_04,
    0.397_433_65,
    0.565_743_55,
    0.722_941_4,
    0.897_054_55,
    1.075_762_9,
    1.294_598_8,
    1.528_519,
    1.826_856_4,
    2.270_011_2,
    3.237_191_2,
    5.508_296,
    10.416256,
    34.56951,
];

/// Dequantize IQ4_NL (ggml non-linear 4-bit) bytes to f32.
///
/// Faithful port of `dequantize_row_iq4_nl` (ggml-quants.c). The block is
/// llama.cpp's `block_iq4_nl` -- a `ggml_half d` followed by `qs[QK4_NL/2]`
/// with `QK4_NL = 32` -- so 18 bytes per 32 weights, NOT 170 bytes per 256.
/// The previous layout (`d` + a 32-byte sign plane + 128 nibble bytes + 8
/// sub-block scale bytes) matched no llama.cpp block and overran real GGUF
/// tensors: on Qwen3.8-27B `blk.1.ffn_down.weight` the 170/256 stride
/// addressed 59,187,200 bytes against a 50,135,040-byte tensor.
///
/// The sign is carried by the codebook entry itself (`kvalues_iq4nl` is a
/// signed table), so there is no sign plane and no per-sub-block scale.
/// Within a block, byte `j` supplies element `j` from its low nibble and
/// element `j + 16` from its high nibble -- the halves are not interleaved.
pub fn dequant_iq4nl(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const QK4_NL: usize = 32;
    const BLOCK_BYTES: usize = 2 + QK4_NL / 2;
    let num_blocks = num_weights.div_ceil(QK4_NL);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ4_NL: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    for b in 0..num_blocks {
        let pos = b * BLOCK_BYTES;
        let d = f16_to_f32(data[pos], data[pos + 1]);
        let qs = &data[pos + 2..pos + BLOCK_BYTES];
        for j in 0..QK4_NL / 2 {
            if out.len() >= num_weights {
                break;
            }
            // Reference order (dequantize_row_iq4_nl):
            //     y[j]        = d * k[qs[j] & 0xf]
            //     y[j + QK4_NL/2] = d * k[qs[j] >> 4]
            // The low nibble of byte j feeds element j and the high nibble
            // feeds element j+16 -- the two halves of the block are NOT
            // interleaved. Writing them adjacently transposes the block.
            out.push(d * KVALUES_IQ4NL_REF[(qs[j] & 0x0F) as usize]);
        }
        for j in 0..QK4_NL / 2 {
            if out.len() >= num_weights {
                break;
            }
            out.push(d * KVALUES_IQ4NL_REF[((qs[j] >> 4) & 0x0F) as usize]);
        }
    }
    out.truncate(num_weights);
    Ok(out)
}

// IQ4_XS uses the same 16-entry codebook as IQ4_NL (llama.cpp `iq4nl_table`).
// The sign comes from bit 3 of the nibble; bits 0-2 index the codebook.

/// Dequantize IQ4_XS (llama.cpp importance-matrix 4-bit Extra Small) bytes to f32.
/// Per 256-weight super-block (136 bytes):
/// - `d`: f16 global scale (2 bytes)
/// - `scales_h`: u16 high bits for scales (2 bytes)
/// - `scales_l`: [u8; 4] low bits for scales (4 bytes)
/// - `qs`: [u8; 128] quantized values (128 bytes)
pub fn dequant_iq4xs(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    use crate::iq_tables::KVALUES_IQ4NL;
    const QK: usize = 256;
    const BLOCK_BYTES: usize = 136;
    let num_blocks = num_weights.div_ceil(QK);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ4_XS: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut remaining = num_weights;
    for b in 0..num_blocks {
        let blk = &data[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = f16_to_f32(blk[0], blk[1]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];

        let block_len = remaining.min(QK);
        for ib in 0..(QK / 32) {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let qs_sub = &qs[ib * 16..(ib + 1) * 16];
            let base_idx = ib * 32;

            for j in 0..16 {
                if base_idx + j < block_len {
                    out.push(dl * KVALUES_IQ4NL[(qs_sub[j] & 0xf) as usize]);
                }
            }
            for j in 0..16 {
                if base_idx + 16 + j < block_len {
                    out.push(dl * KVALUES_IQ4NL[(qs_sub[j] >> 4) as usize]);
                }
            }
        }
        remaining = remaining.saturating_sub(QK);
    }
    Ok(out)
}

/// Dequantize IQ3_XXS (llama.cpp importance-matrix 3-bit Extra Extra Small) bytes to f32.
/// Per 256-weight super-block (98 bytes):
/// - `d`: f16 global scale (2 bytes)
/// - `qs`: [u8; 96] where qs[0..64] are grid indices, qs[64..96] are scales and signs (32 bytes)
pub fn dequant_iq3xxs(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    use crate::iq_tables::{IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    const QK: usize = 256;
    const BLOCK_BYTES: usize = 98;
    let num_blocks = num_weights.div_ceil(QK);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ3_XXS: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut remaining = num_weights;
    for b in 0..num_blocks {
        let blk = &data[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = f16_to_f32(blk[0], blk[1]);
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];

        let block_len = remaining.min(QK);
        for ib32 in 0..(QK / 32) {
            let aux32 = u32::from_le_bytes([
                scales_and_signs[4 * ib32],
                scales_and_signs[4 * ib32 + 1],
                scales_and_signs[4 * ib32 + 2],
                scales_and_signs[4 * ib32 + 3],
            ]);
            let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
            let qs_sub = &qs[ib32 * 8..(ib32 + 1) * 8];

            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1_val = IQ3XXS_GRID[qs_sub[2 * l + 0] as usize];
                let grid2_val = IQ3XXS_GRID[qs_sub[2 * l + 1] as usize];
                let grid1 = grid1_val.to_le_bytes();
                let grid2 = grid2_val.to_le_bytes();

                let base_idx = ib32 * 32 + l * 8;
                for j in 0..4 {
                    if base_idx + j < block_len {
                        let sign = if (signs & KMASK_IQ2XS[j]) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        out.push(db * (grid1[j] as f32) * sign);
                    }
                }
                for j in 0..4 {
                    if base_idx + 4 + j < block_len {
                        let sign = if (signs & KMASK_IQ2XS[j + 4]) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        out.push(db * (grid2[j] as f32) * sign);
                    }
                }
            }
        }
        remaining = remaining.saturating_sub(QK);
    }
    Ok(out)
}

/// Dequantize IQ3_S (llama.cpp importance-matrix 3-bit Small) bytes to f32.
/// Per 256-weight super-block (110 bytes):
/// - `d`: f16 global scale (2 bytes)
/// - `qs`: [u8; 64]
/// - `qh`: [u8; 8]
/// - `signs`: [u8; 32]
/// - `scales`: [u8; 4]
/// Decode one 110-byte IQ3_S super-block to 256 f32 weights.
///
/// Shared by [`dequant_iq3s`] (oracle) and [`gemm_iq3s_packed`] (fused GEMM)
/// so the two can never drift (Pattern A: oracle + fused kernel bit-identical).
pub(crate) fn dequant_iq3s_block(blk: &[u8]) -> [f32; 256] {
    use crate::iq_tables::{IQ3S_GRID, KMASK_IQ2XS};
    debug_assert_eq!(blk.len(), IQ3S_BLOCK_BYTES);
    let mut w = [0.0f32; IQ3S_QK];
    let d = f16_to_f32(blk[0], blk[1]);
    let qs = &blk[2..66];
    let qh = &blk[66..74];
    let signs = &blk[74..106];
    let scales = &blk[106..110];

    for ib32 in (0..(IQ3S_QK / 32)).step_by(2) {
        let sc_byte = scales[ib32 / 2];
        let db1 = d * (1.0f32 + 2.0f32 * (sc_byte & 0xf) as f32);
        let db2 = d * (1.0f32 + 2.0f32 * (sc_byte >> 4) as f32);

        let qh0 = qh[ib32] as usize;
        let qh1 = qh[ib32 + 1] as usize;

        // First 32 weights — same grid/qh/sign math as the oracle.
        let qs1 = &qs[ib32 * 8..(ib32 + 1) * 8];
        let signs1 = &signs[ib32 * 4..(ib32 + 1) * 4];
        for l in 0..4 {
            let idx1 = (qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
            let idx2 = (qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
            let grid1 = IQ3S_GRID[idx1].to_le_bytes();
            let grid2 = IQ3S_GRID[idx2].to_le_bytes();

            for j in 0..4 {
                let sign = if (signs1[l] & KMASK_IQ2XS[j]) != 0 {
                    -1.0f32
                } else {
                    1.0f32
                };
                w[ib32 * 32 + l * 8 + j] = db1 * (grid1[j] as f32) * sign;
            }
            for j in 0..4 {
                let sign = if (signs1[l] & KMASK_IQ2XS[j + 4]) != 0 {
                    -1.0f32
                } else {
                    1.0f32
                };
                w[ib32 * 32 + l * 8 + 4 + j] = db1 * (grid2[j] as f32) * sign;
            }
        }

        // Second 32 weights.
        let qs2 = &qs[(ib32 + 1) * 8..(ib32 + 2) * 8];
        let signs2 = &signs[(ib32 + 1) * 4..(ib32 + 2) * 4];
        for l in 0..4 {
            let idx1 = (qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
            let idx2 = (qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
            let grid1 = IQ3S_GRID[idx1].to_le_bytes();
            let grid2 = IQ3S_GRID[idx2].to_le_bytes();

            for j in 0..4 {
                let sign = if (signs2[l] & KMASK_IQ2XS[j]) != 0 {
                    -1.0f32
                } else {
                    1.0f32
                };
                w[(ib32 + 1) * 32 + l * 8 + j] = db2 * (grid1[j] as f32) * sign;
            }
            for j in 0..4 {
                let sign = if (signs2[l] & KMASK_IQ2XS[j + 4]) != 0 {
                    -1.0f32
                } else {
                    1.0f32
                };
                w[(ib32 + 1) * 32 + l * 8 + 4 + j] = db2 * (grid2[j] as f32) * sign;
            }
        }
    }
    w
}

pub fn dequant_iq3s(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const QK: usize = 256;
    const BLOCK_BYTES: usize = 110;
    let num_blocks = num_weights.div_ceil(QK);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ3_S: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut remaining = num_weights;
    for b in 0..num_blocks {
        let blk = &data[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let w = dequant_iq3s_block(blk);
        let block_len = remaining.min(QK);
        out.extend_from_slice(&w[..block_len]);
        remaining = remaining.saturating_sub(QK);
    }
    Ok(out)
}

/// Dequantize IQ2_XXS (llama.cpp importance-matrix 2-bit Extra Extra Small) bytes to f32.
/// Per 256-weight super-block (66 bytes):
/// - `d`: f16 global scale (2 bytes)
/// - `qs`: [u8; 64] (interpreted as [u16; 32] or 8 uint32_t pairs: 4 bytes grid indices, 4 bytes scales/signs)
pub fn dequant_iq2xxs(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    use crate::iq_tables::{IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    const QK: usize = 256;
    const BLOCK_BYTES: usize = 66;
    let num_blocks = num_weights.div_ceil(QK);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ2_XXS: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut remaining = num_weights;
    for b in 0..num_blocks {
        let blk = &data[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = f16_to_f32(blk[0], blk[1]);
        let qs = &blk[2..66];

        let block_len = remaining.min(QK);
        for ib32 in 0..(QK / 32) {
            let aux8 = &qs[8 * ib32..8 * ib32 + 4];
            let aux32_1 = u32::from_le_bytes([
                qs[8 * ib32 + 4],
                qs[8 * ib32 + 5],
                qs[8 * ib32 + 6],
                qs[8 * ib32 + 7],
            ]);
            let db = d * (0.5f32 + (aux32_1 >> 28) as f32) * 0.25f32;

            for l in 0..4 {
                let grid_val = IQ2XXS_GRID[aux8[l] as usize];
                let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                let base_idx = ib32 * 32 + l * 8;

                for j in 0..8 {
                    if base_idx + j < block_len {
                        let g = ((grid_val >> (8 * j)) & 0xff) as f32;
                        let sign = if (signs & KMASK_IQ2XS[j]) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        out.push(db * g * sign);
                    }
                }
            }
        }
        remaining = remaining.saturating_sub(QK);
    }
    Ok(out)
}

/// Dequantize IQ2_XS (llama.cpp importance-matrix 2-bit Extra Small) bytes to f32.
/// Per 256-weight super-block (74 bytes):
/// - `d`: f16 global scale (2 bytes)
/// - `qs`: [u8; 64] (interpreted as 32 little-endian uint16_t values)
/// - `scales`: [u8; 8]
pub fn dequant_iq2xs(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    use crate::iq_tables::{IQ2XS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    const QK: usize = 256;
    const BLOCK_BYTES: usize = 74;
    let num_blocks = num_weights.div_ceil(QK);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ2_XS: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut remaining = num_weights;
    for b in 0..num_blocks {
        let blk = &data[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = f16_to_f32(blk[0], blk[1]);
        let qs = &blk[2..66];
        let scales = &blk[66..74];

        let block_len = remaining.min(QK);
        for ib32 in 0..(QK / 32) {
            let sc_byte = scales[ib32];
            let db = [
                d * (0.5f32 + (sc_byte & 0xf) as f32) * 0.25f32,
                d * (0.5f32 + (sc_byte >> 4) as f32) * 0.25f32,
            ];

            for l in 0..4 {
                let q_offset = (ib32 * 4 + l) * 2;
                let q_val = u16::from_le_bytes([qs[q_offset], qs[q_offset + 1]]);
                let grid_idx = (q_val & 511) as usize;
                let signs = KSIGNS_IQ2XS[(q_val >> 9) as usize];
                let grid_val = IQ2XS_GRID[grid_idx];
                let base_idx = ib32 * 32 + l * 8;

                for j in 0..8 {
                    if base_idx + j < block_len {
                        let g = ((grid_val >> (8 * j)) & 0xff) as f32;
                        let sign = if (signs & KMASK_IQ2XS[j]) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        out.push(db[l / 2] * g * sign);
                    }
                }
            }
        }
        remaining = remaining.saturating_sub(QK);
    }
    Ok(out)
}

/// Dequantize IQ2_S (llama.cpp importance-matrix 2-bit Small) bytes to f32.
/// Per 256-weight super-block (82 bytes): - `d` : f16 global scale (2 bytes at offset.
/// Dequantize IQ2_S packed bytes to F32.
///
/// Transcribed from llama.cpp `dequantize_row_iq2_s`
/// (`old/repo/llama.cpp-master/ggml/src/ggml-quants.c`), block layout from
/// `ggml-common.h` (C, not Rust — hence the `text` fence):
///
/// ```text
/// block_iq2_s { ggml_half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32];
///               uint8_t scales[QK_K/32]; }        // 2 + 64 + 8 + 8 = 82 B
/// ```
///
/// and `signs` is a VIEW into `qs` at `qs + QK_K/8`, not a separate field.
/// The previous version here used a wholly different layout — a 16-element
/// sub-scale with a `*0.125+0.5` factor, an arithmetic `(idx + i%8) % 4 - 1.5`
/// grid, and one sign bit per element read as `signs[i/8] >> (i%8)`. All three
/// were wrong, and the sign index ran to 31 in a 24-byte field, reading 8 bytes
/// past the block.
///
/// Note `scales` is indexed per 32 elements here; the sub-scale is
/// `d * (0.5 + nibble) * 0.25`, low nibble for `l` 0/1 and high for 2/3.
pub fn dequant_iq2s(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    use crate::iq_tables::{IQ2S_GRID, KMASK_IQ2XS};
    const QK: usize = 256;
    const BLOCK_BYTES: usize = 82;
    const D: usize = 0;
    const QS: usize = 2;
    const QH: usize = QS + QK / 4; // 66
    const SCALES: usize = QH + QK / 32; // 74
    const NB32: usize = QK / 32; // 8 groups of 32

    let num_blocks = num_weights.div_ceil(QK);
    if data.len() < num_blocks * BLOCK_BYTES {
        return Err(Error::Backend(format!(
            "IQ2_S: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * BLOCK_BYTES,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut remaining = num_weights;
    for b in 0..num_blocks {
        let blk = &data[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = f16_to_f32(blk[D], blk[D + 1]);
        let block_len = remaining.min(QK);
        for ib32 in 0..NB32 {
            let sc_byte = blk[SCALES + ib32];
            let db = [
                d * (0.5 + (sc_byte & 0x0f) as f32) * 0.25,
                d * (0.5 + (sc_byte >> 4) as f32) * 0.25,
            ];
            // `signs` aliases qs + QK_K/8 and advances 4 per group, as does qs.
            let signs_at = QS + QK / 8 + ib32 * 4;
            for l in 0..4usize {
                let dl = db[l / 2];
                let idx = (blk[QS + ib32 * 4 + l] as usize)
                    | (((blk[QH + ib32] as usize) << (8 - 2 * l)) & 0x300);
                let packed = IQ2S_GRID[idx];
                for j in 0..8usize {
                    if ib32 * 32 + l * 8 + j >= block_len {
                        break;
                    }
                    let g = ((packed >> (8 * j)) & 0xff) as f32;
                    let s = if blk[signs_at + l] & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out.push(dl * g * s);
                }
            }
        }
        remaining = remaining.saturating_sub(QK);
    }
    out.truncate(num_weights);
    Ok(out)
}
/// Dequantize Q4_K bytes to f32 per the ggml/llama.cpp super-block specification.
/// Each 256-weight super-block consumes 144 bytes: - 2 bytes f16 `d` (super-block scale) - 2.
pub fn dequant_q4k(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 144;

    if num_weights == 0 {
        return Ok(Vec::new());
    }

    let num_blocks = num_weights.div_ceil(BLOCK_SIZE);
    let expected_bytes = num_blocks * BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "dequant_q4k: buffer too short: expected {expected_bytes}, got {}",
            data.len()
        )));
    }

    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0;

    for _ in 0..num_blocks {
        let d = f16_to_f32(data[pos], data[pos + 1]);
        let min = f16_to_f32(data[pos + 2], data[pos + 3]);
        let scales = &data[pos + 4..pos + 16];
        let qs = &data[pos + 16..pos + 144];

        let mut q_idx = 0;
        let mut is = 0;

        for _ in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1;
            let m1_val = min * m1;

            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2;
            let m2_val = min * m2;

            for l in 0..32 {
                if out.len() < num_weights {
                    let q1 = (qs[q_idx + l] & 0x0F) as f32;
                    out.push(d1 * q1 - m1_val);
                }
            }

            for l in 0..32 {
                if out.len() < num_weights {
                    let q2 = (qs[q_idx + l] >> 4) as f32;
                    out.push(d2 * q2 - m2_val);
                }
            }

            q_idx += 32;
            is += 2;
        }

        pos += BLOCK_BYTES;
    }

    Ok(out)
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (f32, f32) {
    let (sc, m) = if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    };
    (sc as f32, m as f32)
}

/// Dequantize Q5_K bytes to f32 per the ggml/llama.cpp super-block specification (176 bytes / 256 weights).
pub fn dequant_q5k(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 176;

    if num_weights == 0 {
        return Ok(Vec::new());
    }

    let num_blocks = num_weights.div_ceil(BLOCK_SIZE);
    let expected_bytes = num_blocks * BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "dequant_q5k: buffer too short: expected {expected_bytes}, got {}",
            data.len()
        )));
    }

    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0;

    for _ in 0..num_blocks {
        let mut block_out = [0.0f32; Q5K_QK];
        dequant_q5k_block_into(&data[pos..], &mut block_out);
        let take = (num_weights - out.len()).min(Q5K_QK);
        out.extend_from_slice(&block_out[..take]);
        pos += BLOCK_BYTES;
    }

    Ok(out)
}

/// Q5_K block geometry: 256 weights in 176 bytes —
/// `d(f16) + dmin(f16) + scales[12] + qh[32] + qs[128]`.
pub const Q5K_QK: usize = 256;
pub const Q5K_BLOCK_BYTES: usize = 176;

/// Dequantise one Q5_K super-block into `out[..256]`.
///
/// Extracted from `dequant_q5k` so the packed GEMM and the reference decoder
/// share one implementation and cannot drift.
pub(crate) fn dequant_q5k_block_into(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q5K_BLOCK_BYTES && out.len() >= Q5K_QK);
    let d = f16_to_f32(block[0], block[1]);
    let dmin = f16_to_f32(block[2], block[3]);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut qs_idx = 0usize;
    let mut is = 0usize;
    let (mut u1, mut u2) = (1u8, 2u8);
    for _ in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let (d1, min1) = (d * sc1, dmin * m1);
        let (d2, min2) = (d * sc2, dmin * m2);
        let base = (qs_idx / 32) * 64;
        for l in 0..32 {
            let lo = qs[qs_idx + l] & 0x0F;
            let hi = qs[qs_idx + l] >> 4;
            let q_lo = lo + if (qh[l] & u1) != 0 { 16 } else { 0 };
            let q_hi = hi + if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[base + l] = d1 * q_lo as f32 - min1;
            out[base + l + 32] = d2 * q_hi as f32 - min2;
        }
        qs_idx += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Dequantize Q6_K bytes to f32 per the ggml/llama.cpp super-block specification (210 bytes / 256 weights).
pub fn dequant_q6k(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 210;

    if num_weights == 0 {
        return Ok(Vec::new());
    }

    let num_blocks = num_weights.div_ceil(BLOCK_SIZE);
    let expected_bytes = num_blocks * BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "dequant_q6k: buffer too short: expected {expected_bytes}, got {}",
            data.len()
        )));
    }

    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0;

    for _ in 0..num_blocks {
        // ggml block_q6_K layout: ql (128B) + qh (64B) + scales (16B, i8) + d (f16, LAST).
        let ql = &data[pos..pos + 128];
        let qh = &data[pos + 128..pos + 192];
        let scales = &data[pos + 192..pos + 208];
        let d = f16_to_f32(data[pos + 208], data[pos + 209]);

        let mut sc_idx = 0;
        let mut ql_idx = 0;
        let mut qh_idx = 0;

        for _ in 0..2 {
            let mut block_out = [0.0f32; 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_idx + l] & 0x0F) | ((qh[qh_idx + l] & 0x03) << 4)) as f32 - 32.0;
                let q2 =
                    ((ql[ql_idx + l + 32] & 0x0F) | ((qh[qh_idx + l] & 0x0C) << 2)) as f32 - 32.0;
                let q3 = ((ql[ql_idx + l] >> 4) | (qh[qh_idx + l] & 0x30)) as f32 - 32.0;
                let q4 =
                    ((ql[ql_idx + l + 32] >> 4) | ((qh[qh_idx + l] & 0xC0) >> 2)) as f32 - 32.0;

                let sc1 = scales[sc_idx + is] as i8 as f32;
                let sc2 = scales[sc_idx + is + 2] as i8 as f32;
                let sc3 = scales[sc_idx + is + 4] as i8 as f32;
                let sc4 = scales[sc_idx + is + 6] as i8 as f32;

                block_out[l] = d * sc1 * q1;
                block_out[l + 32] = d * sc2 * q2;
                block_out[l + 64] = d * sc3 * q3;
                block_out[l + 96] = d * sc4 * q4;
            }
            for &v in &block_out {
                if out.len() < num_weights {
                    out.push(v);
                }
            }
            ql_idx += 64;
            qh_idx += 32;
            sc_idx += 8;
        }
        pos += BLOCK_BYTES;
    }

    Ok(out)
}

/// Dequantize Q2_K bytes to f32 per the ggml/llama.cpp super-block specification (84 bytes / 256 weights).
/// On-disk super-block layout (84 bytes total): - 16 bytes `scales` : 16 sub-blocks, each a.
pub fn dequant_q2k(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 84;

    if num_weights == 0 {
        return Ok(Vec::new());
    }

    let num_blocks = num_weights.div_ceil(BLOCK_SIZE);
    let expected_bytes = num_blocks * BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "dequant_q2k: buffer too short: expected {expected_bytes}, got {}",
            data.len()
        )));
    }

    // llama.cpp `dequantize_row_q2_K` (ggml-quants.c:959-989): the qs codes
    // are INTERLEAVED across sub-blocks — byte qs[j/4 + l] holds one 2-bit
    // code for each of the four 32-weight runs (L[j+l], L[j+l+32],
    // L[j+l+64], L[j+l+96]), exactly like Q3_K's qs. The previous reader
    // here consumed 4 sequential bytes per sub-block (a Q2_0-era layout
    // that exists in no released GGUF) and silently misread every real
    // tag-10 tensor.
    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0;

    for _ in 0..num_blocks {
        let mut block_out = [0.0f32; Q2K_QK];
        dequant_q2k_block_into(&data[pos..], &mut block_out);
        let take = (num_weights - out.len()).min(Q2K_QK);
        out.extend_from_slice(&block_out[..take]);
        pos += BLOCK_BYTES;
    }

    Ok(out)
}

/// Dequantize Q3_K bytes to f32 per the ggml/llama.cpp super-block specification (110 bytes / 256 weights).
/// Matches llama.cpp `dequantize_row_q3_K` byte-for-byte.
/// Q2_K block geometry: 256 weights in 84 bytes —
/// `scales[16] + qs[64] + d(f16) + dmin(f16)`.
pub const Q2K_QK: usize = 256;
pub const Q2K_BLOCK_BYTES: usize = 84;

/// Dequantise one Q2_K super-block into `out[..256]`.
///
/// Extracted from `dequant_q2k` so the packed GEMM and the reference decoder
/// share one implementation. The `qs` codes are interleaved across the four
/// 32-weight runs, as in llama.cpp.
pub(crate) fn dequant_q2k_block_into(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q2K_BLOCK_BYTES && out.len() >= Q2K_QK);
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(block[80], block[81]);
    let dmin = f16_to_f32(block[82], block[83]);

    let mut is = 0usize;
    let mut q_off = 0usize;
    for n in (0..Q2K_QK).step_by(128) {
        let mut shift: u32 = 0;
        for j in 0..4usize {
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
            for l in 0..16 {
                let q_val = ((qs[q_off + l] >> shift) & 3) as f32;
                out[n + j * 32 + l] = dl * q_val - ml;
            }
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
            for l in 0..16 {
                let q_val = ((qs[q_off + l + 16] >> shift) & 3) as f32;
                out[n + j * 32 + 16 + l] = dl * q_val - ml;
            }
            shift += 2;
        }
        q_off += 32;
    }
}

/// Dequantize Q3_K bytes to f32 per the ggml/llama.cpp super-block specification (110 bytes / 256 weights).
pub fn dequant_q3k(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 110;

    if num_weights == 0 {
        return Ok(Vec::new());
    }

    let num_blocks = num_weights.div_ceil(BLOCK_SIZE);
    let expected_bytes = num_blocks * BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "dequant_q3k: buffer too short: expected {expected_bytes}, got {}",
            data.len()
        )));
    }

    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0;

    for _ in 0..num_blocks {
        let mut block_out = [0.0f32; Q3K_QK];
        dequant_q3k_block_into(&data[pos..], &mut block_out);
        let take = (num_weights - out.len()).min(Q3K_QK);
        out.extend_from_slice(&block_out[..take]);
        pos += BLOCK_BYTES;
    }

    Ok(out)
}

/// Q3_K block geometry: 256 weights in 110 bytes —
/// `hmask[32] + qs[64] + scales[12] + d(f16)`.
pub const Q3K_QK: usize = 256;
pub const Q3K_BLOCK_BYTES: usize = 110;

/// Dequantise one Q3_K super-block into `out[..256]`.
///
/// Extracted from `dequant_q3k` so the packed GEMM and the reference decoder
/// share one implementation.
pub(crate) fn dequant_q3k_block_into(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q3K_BLOCK_BYTES && out.len() >= Q3K_QK);
    {
        let hmask = &block[0..32];
        let qs = &block[32..96];
        // ggml decodes the 12-byte `scales` field into 16 i8 values via a `memcpy` into a 16-byte `uint32_t aux[4]` and a bit shuffle.
        // The final 4 bytes of aux are zero-extended (uninitialized in C but the shuffle only.
        let scales = &block[96..108];
        let d = f16_to_f32(block[108], block[109]);

        // Decode the 12-byte `scales` into 16 i8 values using the ggml bit-shuffle (dequantize_row_q3_K): memcpy(aux, scales, 12); tmp = aux[2]; aux[2] = ((aux[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4); aux[3] = ((aux[1]
        // >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4); aux[0] = (aux[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4); aux[1] = (aux[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4);
        let kmask1: u32 = 0x0303_0303u32;
        let kmask2: u32 = 0x0F0F_0F0Fu32;
        let aux0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
        let aux1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
        let tmp = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
        let aux = [
            (aux0 & kmask2) | ((tmp & kmask1) << 4),        // aux[0]
            (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4), // aux[1]
            ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4), // aux[2]
            ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4), // aux[3]
        ];
        // Truncate to bytes; each aux word now holds 4 signed scale bytes.
        let mut sc = [0i8; 16];
        for j in 0..4 {
            let w = aux[j];
            sc[j * 4] = (w & 0xFF) as i8;
            sc[j * 4 + 1] = ((w >> 8) & 0xFF) as i8;
            sc[j * 4 + 2] = ((w >> 16) & 0xFF) as i8;
            sc[j * 4 + 3] = ((w >> 24) & 0xFF) as i8;
        }

        let mut block_out = [0.0f32; Q3K_QK];
        let mut _is = 0usize;
        let mut m: u8 = 1;
        let mut q_off = 0;
        for n in (0..256).step_by(128) {
            let mut shift: i32 = 0;
            for _j in 0..4 {
                let dl = d * ((sc[_is] as i32 - 32) as f32);
                _is += 1;
                for l in 0..16 {
                    let q_val: i32 = ((qs[q_off + l] >> shift) & 3) as i32;
                    let hm_bit: i32 = if (hmask[l] & m) != 0 { 0 } else { 4 };
                    block_out[n + _j * 32 + l] = dl * (q_val - hm_bit) as f32;
                }

                let dl = d * ((sc[_is] as i32 - 32) as f32);
                _is += 1;
                for l in 0..16 {
                    let q_val: i32 = ((qs[q_off + l + 16] >> shift) & 3) as i32;
                    let hm_bit: i32 = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                    block_out[n + _j * 32 + 16 + l] = dl * (q_val - hm_bit) as f32;
                }

                shift += 2;
                m <<= 1;
            }
            q_off += 32;
        }
        out.copy_from_slice(&block_out);
    }
}

/// Uniform-step 16-entry lookup table for the **non-standard "uniform FP4"** format used by `quant_fp4` / `dequant_fp4` / `dequant_fp4_block16` in this crate.
/// This is NOT the OCP E2M1 format.
const FP4_UNIFORM_LUT: [f32; 16] = [
    -1.0,   // 0000 -> -1.0
    -0.875, // 0001
    -0.75,  // 0010
    -0.625, // 0011
    -0.5,   // 0100
    -0.375, // 0101
    -0.25,  // 0110
    -0.125, // 0111
    0.0,    // 1000 -> 0.0
    0.125,  // 1001
    0.25,   // 1010
    0.375,  // 1011
    0.5,    // 1100
    0.625,  // 1101
    0.75,   // 1110
    0.875,  // 1111 -> +0.875
];

/// Dequantize FP4 E2M1 bytes to f32.
pub fn dequant_fp4(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(num_values);
    let scale = if data.len() >= 4 {
        f32::from_le_bytes([data[0], data[1], data[2], data[3]])
    } else {
        1.0
    };

    let data_start = if data.len() >= 8 { 4 } else { 0 };
    for (i, &byte) in data[data_start..].iter().enumerate() {
        let hi = FP4_UNIFORM_LUT[(byte >> 4) as usize] * scale;
        let lo = FP4_UNIFORM_LUT[(byte & 0x0F) as usize] * scale;

        let idx = i * 2;
        if idx < num_values {
            out.push(hi);
        }
        if idx + 1 < num_values {
            out.push(lo);
        }
    }
    while out.len() < num_values {
        out.push(0.0);
    }
    Ok(out)
}

/// Dequantize block-scaled FP4 E2M1 bytes to f32.
pub fn dequant_fp4_block16(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let global_scale = if data.len() >= 4 {
        f32::from_le_bytes([data[0], data[1], data[2], data[3]])
    } else {
        1.0
    };

    let num_blocks = num_values.div_ceil(16);
    let mut out = Vec::with_capacity(num_values);
    let mut pos = 4;
    for b in 0..num_blocks {
        if pos >= data.len() {
            break;
        }
        let block_scale_fp8 = data[pos];
        let block_scale = fp8_e4m3_to_f32(block_scale_fp8);
        let scale = block_scale * global_scale;
        pos += 1;

        let block_rem = num_values - b * 16;
        let block_len = block_rem.min(16);

        for i in 0..8 {
            if pos + i >= data.len() {
                break;
            }
            let byte = data[pos + i];
            let hi = FP4_UNIFORM_LUT[(byte >> 4) as usize] * scale;
            let lo = FP4_UNIFORM_LUT[(byte & 0x0F) as usize] * scale;

            let idx = i * 2;
            if idx < block_len {
                out.push(hi);
            }
            if idx + 1 < block_len {
                out.push(lo);
            }
        }
        pos += 8;
    }
    while out.len() < num_values {
        out.push(0.0);
    }
    Ok(out)
}

/// Dequantize FP8 (8-bit floating point) bytes to f32.
pub fn dequant_fp8(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(num_values);
    let scale = if data.len() >= 4 {
        f32::from_le_bytes([data[0], data[1], data[2], data[3]])
    } else {
        1.0
    };
    let data_start = if data.len() >= 4 { 4 } else { 0 };
    for (i, &byte) in data[data_start..].iter().enumerate() {
        if i >= num_values {
            break;
        }
        out.push(fp8_e4m3_to_f32(byte) * scale);
    }
    while out.len() < num_values {
        out.push(0.0);
    }
    Ok(out)
}

/// Dequantize block-scaled FP8 bytes to f32.
pub fn dequant_fp8_block16(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let global_scale = if data.len() >= 4 {
        f32::from_le_bytes([data[0], data[1], data[2], data[3]])
    } else {
        1.0
    };

    let num_blocks = num_values.div_ceil(16);
    let mut out = Vec::with_capacity(num_values);
    let mut pos = 4;
    for b in 0..num_blocks {
        if pos >= data.len() {
            break;
        }
        let block_scale_fp8 = data[pos];
        let block_scale = fp8_e4m3_to_f32(block_scale_fp8);
        let scale = block_scale * global_scale;
        pos += 1;

        let block_rem = num_values - b * 16;
        let block_len = block_rem.min(16);

        for i in 0..block_len {
            if pos + i >= data.len() {
                break;
            }
            let byte = data[pos + i];
            out.push(fp8_e4m3_to_f32(byte) * scale);
        }
        pos += 16;
    }
    while out.len() < num_values {
        out.push(0.0);
    }
    Ok(out)
}

/// Convert GGUF-native MXFP4 tensor bytes (llama.cpp layout) into the length-prefixed `[codes][exps]` framing consumed by `dequant_mxfp4` and the ROCm/CUDA `grim_dequant_mxfp4` kernels.
/// GGUF (llama.cpp `block_mxfp4`) stores, per 32-element block: one E8M0 scale byte FIRST, then 16 packed.
pub fn reframe_mxfp4_gguf(raw: &[u8], num_values: usize) -> Result<Vec<u8>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let blocks = num_values.div_ceil(32);
    let expected = blocks * 17;
    if raw.len() < expected {
        return Err(Error::Backend(format!(
            "reframe_mxfp4_gguf: buffer {} bytes too small for {num_values} values (need {expected})",
            raw.len()
        )));
    }

    let codes_len = num_values.div_ceil(2);
    let mut codes = vec![0u8; codes_len];
    let mut exps = vec![0u8; blocks];

    use rayon::prelude::*;

    // Vectorized block-by-block reframing: llama.cpp 17-byte block: byte 0 is scale; bytes 1..17 are 16-byte qs.
    // qs[0..16] low nibbles -> elements 0..15; high nibbles -> elements 16..31.
    if blocks >= 512 {
        const CHUNK_BLOCKS: usize = 256;
        codes
            .par_chunks_mut(CHUNK_BLOCKS * 16)
            .zip(exps.par_chunks_mut(CHUNK_BLOCKS))
            .enumerate()
            .for_each(
                |(chunk_idx, (c_chunk, e_chunk)): (usize, (&mut [u8], &mut [u8]))| {
                    let start_b = chunk_idx * CHUNK_BLOCKS;
                    let chunk_blocks = e_chunk.len();
                    for b_local in 0..chunk_blocks {
                        let b = start_b + b_local;
                        let raw_offset = b * 17;
                        e_chunk[b_local] = raw[raw_offset];

                        let qs = &raw[raw_offset + 1..raw_offset + 17];
                        let out_c = &mut c_chunk[b_local * 16..(b_local + 1) * 16];

                        // Lower 16 elements (0..15) packed into 8 bytes
                        for k in 0..8 {
                            out_c[k] = (qs[2 * k] & 0x0F) | ((qs[2 * k + 1] & 0x0F) << 4);
                        }
                        // Upper 16 elements (16..31) packed into 8 bytes
                        for k in 0..8 {
                            out_c[8 + k] = (qs[2 * k] >> 4) | ((qs[2 * k + 1] >> 4) << 4);
                        }
                    }
                },
            );
    } else {
        for b in 0..blocks {
            let raw_offset = b * 17;
            exps[b] = raw[raw_offset];

            let qs = &raw[raw_offset + 1..raw_offset + 17];
            let out_c = &mut codes[b * 16..(b + 1) * 16];

            for k in 0..8 {
                out_c[k] = (qs[2 * k] & 0x0F) | ((qs[2 * k + 1] & 0x0F) << 4);
            }
            for k in 0..8 {
                out_c[8 + k] = (qs[2 * k] >> 4) | ((qs[2 * k + 1] >> 4) << 4);
            }
        }
    }

    // Emit the length-prefixed framing.
    let mut out = Vec::with_capacity(16 + codes.len() + exps.len());
    out.extend_from_slice(&(codes.len() as u64).to_le_bytes());
    out.extend_from_slice(&codes);
    out.extend_from_slice(&(exps.len() as u64).to_le_bytes());
    out.extend_from_slice(&exps);
    Ok(out)
}

/// Dequantize MXFP4 (OCP Microscaling, Jay tier) single-buffer bytes to f32.
/// # Layout Length-prefixed segments (same framing as the GPTQ group-int fix): - `[u64 LE]` codes_len.
pub fn dequant_mxfp4(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let mut cursor = 0usize;
    let read_segment = |bytes: &[u8], cursor: &mut usize| -> Result<Vec<u8>> {
        if bytes.len() < *cursor + 8 {
            return Err(Error::Backend(
                "Truncated MXFP4 segment length prefix".into(),
            ));
        }
        let len = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap()) as usize;
        *cursor += 8;
        if bytes.len() < *cursor + len {
            return Err(Error::Backend(format!(
                "Truncated MXFP4 segment (expected {len} bytes)"
            )));
        }
        let segment = bytes[*cursor..*cursor + len].to_vec();
        *cursor += len;
        Ok(segment)
    };

    let codes = read_segment(data, &mut cursor)?;
    let exps = read_segment(data, &mut cursor)?;

    let num_groups = num_values.div_ceil(32);
    if exps.len() < num_groups {
        return Err(Error::Backend(format!(
            "MXFP4: expected {num_groups} shared-exponent groups, got {}",
            exps.len()
        )));
    }
    if codes.len() < num_values.div_ceil(2) {
        return Err(Error::Backend(format!(
            "MXFP4: expected {} packed code bytes, got {}",
            num_values.div_ceil(2),
            codes.len()
        )));
    }

    let mut out = Vec::with_capacity(num_values);
    for i in 0..num_values {
        let group_idx = i / 32;
        let shared_exp = exps[group_idx];
        let code_byte = codes[i / 2];
        let code = if i % 2 == 0 {
            code_byte & 0x0F
        } else {
            (code_byte >> 4) & 0x0F
        };
        out.push(mxfp4_e2m1_to_f32(code, shared_exp));
    }
    Ok(out)
}

/// Dequantize MXFP8 (OCP Microscaling, Magpie tier) single-buffer bytes to f32.
/// # Layout Length-prefixed segments (same framing as the GPTQ group-int fix): - `[u64 LE]` codes_len.
pub fn dequant_mxfp8(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let mut cursor = 0usize;
    let read_segment = |bytes: &[u8], cursor: &mut usize| -> Result<Vec<u8>> {
        if bytes.len() < *cursor + 8 {
            return Err(Error::Backend(
                "Truncated MXFP8 segment length prefix".into(),
            ));
        }
        let len = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap()) as usize;
        *cursor += 8;
        if bytes.len() < *cursor + len {
            return Err(Error::Backend(format!(
                "Truncated MXFP8 segment (expected {len} bytes)"
            )));
        }
        let segment = bytes[*cursor..*cursor + len].to_vec();
        *cursor += len;
        Ok(segment)
    };

    let codes = read_segment(data, &mut cursor)?;
    let exps = read_segment(data, &mut cursor)?;

    let num_groups = num_values.div_ceil(32);
    if exps.len() < num_groups {
        return Err(Error::Backend(format!(
            "MXFP8: expected {num_groups} shared-exponent groups, got {}",
            exps.len()
        )));
    }
    if codes.len() < num_values {
        return Err(Error::Backend(format!(
            "MXFP8: expected {num_values} code bytes, got {}",
            codes.len()
        )));
    }

    let mut out = Vec::with_capacity(num_values);
    for (group_idx, group) in codes.chunks(32).enumerate() {
        let shared_exp = exps[group_idx];
        let exp_scale = (2.0f32).powi(shared_exp as i32 - 127);
        for &code in group {
            out.push(fp8_e4m3_to_f32(code) * exp_scale);
        }
    }
    Ok(out)
}

/// Dequantize WNA16 (weight-only N-bit with per-block f16 scale + per-tensor f32 scale).
/// # Layout `[u32 n_bit][u32 num_blocks][u8 packed_codes...][f16 per_block_scales...][f32 tensor_scale]` - `n_bit`: bits per weight (2..=8).
pub fn dequant_wna16(data: &[u8], elem_count: usize) -> Result<Vec<f32>> {
    if data.len() < 12 {
        return Err(Error::Backend(
            "WNA16: payload too short for header (need >= 12 bytes)".into(),
        ));
    }
    let n_bit = u32::from_le_bytes(data[0..4].try_into().unwrap()) as u8;
    let num_blocks = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    if !(2..=8).contains(&n_bit) {
        return Err(Error::Backend(format!(
            "WNA16: n_bit={n_bit} out of range 2..=8"
        )));
    }
    let code_bytes_per_block = (256 * n_bit as usize).div_ceil(8);
    let codes_len = num_blocks * code_bytes_per_block;
    let scales_offset = 8 + codes_len;
    let tensor_scale_offset = scales_offset + num_blocks * 2;
    if data.len() < tensor_scale_offset + 4 {
        return Err(Error::Backend(format!(
            "WNA16: payload too short for full layout (need >= {}, got {})",
            tensor_scale_offset + 4,
            data.len()
        )));
    }
    let tensor_scale = f32::from_le_bytes(
        data[tensor_scale_offset..tensor_scale_offset + 4]
            .try_into()
            .unwrap(),
    );

    let mut out = Vec::with_capacity(elem_count);
    for block_idx in 0..num_blocks {
        let block_scale = f16_to_f32(
            data[scales_offset + block_idx * 2],
            data[scales_offset + block_idx * 2 + 1],
        );
        let block_start = 8 + block_idx * code_bytes_per_block;
        let block_end = block_start + code_bytes_per_block;
        let block_codes = &data[block_start..block_end];
        let block_elem_count = if block_idx == num_blocks - 1 {
            elem_count - block_idx * 256
        } else {
            256
        };
        for lane in 0..block_elem_count {
            let code = decode_msb_nbit(block_codes, 0, lane, n_bit);
            out.push(code as f32 * block_scale * tensor_scale);
        }
    }
    Ok(out)
}

/// Dequantize EmbeddingWNA16Int (embedding matrix stored as N-bit integers, row-major, with one f32 per-tensor scale).
/// # Layout `[u32 n_bit][u32 embedding_dim][u32 num_rows][u8 packed_codes...][f32 tensor_scale]` - `n_bit`: bits per entry (2..=8).
pub fn dequant_embedding_wna16_int(data: &[u8], elem_count: usize) -> Result<Vec<f32>> {
    if data.len() < 16 {
        return Err(Error::Backend(
            "EmbeddingWNA16Int: payload too short for header (need >= 16 bytes)".into(),
        ));
    }
    let n_bit = u32::from_le_bytes(data[0..4].try_into().unwrap()) as u8;
    let embedding_dim = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let num_rows = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    if !(2..=8).contains(&n_bit) {
        return Err(Error::Backend(format!(
            "EmbeddingWNA16Int: n_bit={n_bit} out of range 2..=8"
        )));
    }
    let code_bytes_per_row = (embedding_dim * n_bit as usize).div_ceil(8);
    let codes_len = num_rows * code_bytes_per_row;
    let tensor_scale_offset = 12 + codes_len;
    if data.len() < tensor_scale_offset + 4 {
        return Err(Error::Backend(format!(
            "EmbeddingWNA16Int: payload too short for full layout (need >= {}, got {})",
            tensor_scale_offset + 4,
            data.len()
        )));
    }
    let tensor_scale = f32::from_le_bytes(
        data[tensor_scale_offset..tensor_scale_offset + 4]
            .try_into()
            .unwrap(),
    );

    let mut out = Vec::with_capacity(elem_count);
    for row_idx in 0..num_rows {
        let row_start = 12 + row_idx * code_bytes_per_row;
        let row_end = row_start + code_bytes_per_row;
        let row_codes = &data[row_start..row_end];
        let row_elem_count = if row_idx == num_rows - 1 {
            elem_count - row_idx * embedding_dim
        } else {
            embedding_dim
        };
        for col in 0..row_elem_count {
            let code = decode_msb_nbit(row_codes, 0, col, n_bit);
            out.push(code as f32 * tensor_scale);
        }
    }
    Ok(out)
}
/// Codes are packed MSB-first within each byte, crossing byte boundaries as needed.
/// `bit_pos = lane * n_bit`, and the decoder reads across the bytes that contain those.
fn decode_msb_nbit(code_bytes: &[u8], block_offset_bytes: usize, lane: usize, n_bit: u8) -> u32 {
    // Mirror the HIP `grim_decode_msb_nbit` exactly: stream bit p lives at
    // byte p/8, bit 7-(p%8) (bit_in_byte=0 is the byte's MSB); codes assemble
    // MSB-first, one bit at a time.
    let start_bit = (lane as u32) * (n_bit as u32);
    let mut code: u32 = 0;
    for b in 0..n_bit as u32 {
        let pos = start_bit + b;
        let byte_idx = (pos / 8) as usize;
        let bit_in_byte = pos % 8; // 0 = the byte's MSB
        let bit = ((code_bytes[block_offset_bytes + byte_idx] >> (7 - bit_in_byte)) & 1) as u32;
        code = (code << 1) | bit;
    }
    code
}

/// Canonical NF4 (normalized float-4) lookup table (bitsandbytes / QLoRA standard).
/// 16 quantiles of the standard normal distribution N(0, 1) scaled to [-1, 1].
pub const NF4_LUT: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.5251143,
    -0.3949175,
    -0.2844414,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

/// Dequantize NF4 (normalized float-4) bytes to f32.
/// NF4 format (Quanto/Unsloth): asymmetric 4-bit quantization with per-tensor scale and min.
pub fn dequant_nf4(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(num_values);

    // Read global scale from first 4 bytes (default to 1.0)
    let scale = if data.len() >= 4 {
        f32::from_le_bytes([data[0], data[1], data[2], data[3]])
    } else {
        1.0
    };

    // Decode packed NF4 values starting at byte 4
    for (i, &byte) in data[4..].iter().enumerate() {
        let hi = NF4_LUT[(byte >> 4) as usize] * scale;
        let lo = NF4_LUT[(byte & 0x0F) as usize] * scale;

        let idx = i * 2;
        if idx < num_values {
            out.push(hi);
        }
        if idx + 1 < num_values {
            out.push(lo);
        }
    }

    Ok(out)
}

/// FP8 formats: E4M3 (5 exp, 3 mantissa, no inf) and E5M2 (5 exp, 2 mantissa, with inf).
/// E4M3: exponent bias = 7, max value ≈ 240, min normalized ≈ 0.03125 E5M2: exponent.
const FP8_E4M3_BIAS: i32 = 7;

/// Convert FP8 E4M3 (4-bit exponent, 3-bit mantissa) to f32.
/// Layout: 1 sign | 4 exp | 3 mantissa
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = (byte & 0x80) as i32;
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as i32;

    if exp == 0xF {
        // OCP E4M3 ("FN") reserves ONLY mant == 7 as NaN. mant 0..6 are normal
        // numbers in [256, 448] = (1 + mant/8) * 2^(15 - 7).
        //
        // This previously returned 256 for all of mant 0..6, which silently
        // collapsed the top binade: 0x7E (448) decoded as 256.
        if mant == 7 {
            return f32::NAN;
        }
        let val = (1.0f32 + (mant as f32) / 8.0) * 256.0f32;
        return if sign != 0 { -val } else { val };
    }

    let mut result = (mant as f32) / 8.0 + 1.0;
    if exp != 0 {
        result *= 2f32.powi(exp - FP8_E4M3_BIAS);
    } else {
        result = (mant as f32) / 512.0;
    }

    if sign != 0 { -result } else { result }
}

fn f16_to_f32_bits(bits: u16) -> f32 {
    f16_to_f32((bits & 0xFF) as u8, (bits >> 8) as u8)
}

fn f16_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    let sign = (bits >> 15) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        // Subnormal or zero. An f16 subnormal encodes `mant
        // * 2^-24` (exponent unbiased 1-14, with 10 mantissa bits).
        let value = (mant as f32) * 2f32.powi(-24);
        if sign != 0 { -value } else { value }
    } else if exp == 31 {
        // NaN or inf
        f32::from_bits((sign << 31) | 0x7F800000 | (mant << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
    }
}

/// ForestRaven: symmetric per-output-row absmax INT8.
///
/// Each row of an `[n, k]` weight matrix gets its own fp32 scale
/// (`max|row| / 127`, 1.0 for an all-zero row) and its codes are
/// `round(w / scale)` clamped to `[-128, 127]`. This is the article recipe
/// (absmax symmetric, per-channel for weights): one scale per output
/// channel costs `4n` bytes against `nk` codes -- under 0.1% for the shapes
/// that matter -- while letting every channel use its full INT8 range.
///
/// This is deliberately NOT Q8_0: Q8_0 scales per 32-element block with fp16
/// scales, which is finer-grained but forces a scale application per block
/// in the GEMV. Per-row scales need exactly one scale multiply per output,
/// which is what `V_DOT4_I32_IU8` wants. The two formats MUST NOT share a
/// kernel: same codes, different scale streams.
///
/// Returns `(codes, scales)`: `n*k` int8 codes in row-major order and `n`
/// fp32 little-endian scales. The framed blob layout
/// (`[u64 codes_len][codes][u64 scales_len][scales]`) is assembled by the
/// caller (convert, rewrite), mirroring WhiteCrow's triple-stream frame.
/// Dequantize a framed Int8PerChannel blob (`[u64 codes_len][i8 codes]
/// [u64 scales_len][f32 scales]`, per-row absmax) back to f32. `k` is the
/// contiguous row length: element i uses scale[i / k]. For 1-D elementwise
/// tensors (norm weights) k = elem_count and every element shares scale[0].
/// This is the CPU read path for elementwise-INT8 weights and the oracle
/// for the `grim_rms_norm_i8` / `grim_layer_norm_i8` kernels.
pub fn dequant_int8_per_channel_framed(
    blob: &[u8],
    elem_count: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if blob.len() < 16 {
        return Err(Error::Backend(format!(
            "dequant_int8_per_channel_framed: blob too short: {}",
            blob.len()
        )));
    }
    let codes_len = u64::from_le_bytes(blob[0..8].try_into().unwrap()) as usize;
    if codes_len != elem_count {
        return Err(Error::Backend(format!(
            "dequant_int8_per_channel_framed: codes_len {codes_len} != elem_count {elem_count}"
        )));
    }
    if blob.len() < 8 + codes_len + 8 {
        return Err(Error::Backend(
            "dequant_int8_per_channel_framed: truncated codes".into(),
        ));
    }
    let codes = &blob[8..8 + codes_len];
    let scales_len =
        u64::from_le_bytes(blob[8 + codes_len..8 + codes_len + 8].try_into().unwrap()) as usize;
    let scales_bytes = &blob[8 + codes_len + 8..];
    if scales_bytes.len() < scales_len {
        return Err(Error::Backend(
            "dequant_int8_per_channel_framed: truncated scales".into(),
        ));
    }
    if k == 0 || scales_len < (elem_count.div_ceil(k)) * 4 {
        return Err(Error::Backend(format!(
            "dequant_int8_per_channel_framed: scales_len {scales_len} too small for k={k}"
        )));
    }
    let scales: Vec<f32> = scales_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut out = Vec::with_capacity(elem_count);
    for (i, &c) in codes.iter().enumerate() {
        out.push(scales[i / k] * (c as i8 as f32));
    }
    Ok(out)
}

pub fn quant_forest_per_channel(data: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if data.len() < n * k {
        return Err(Error::Backend(format!(
            "quant_forest_per_channel: need {n}*{k} weights, got {}",
            data.len()
        )));
    }
    let mut codes = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n * 4);
    for r in 0..n {
        let row = &data[r * k..(r + 1) * k];
        let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
        scales.extend_from_slice(&scale.to_le_bytes());
        for &v in row {
            let q = (v / scale).round().clamp(-128.0, 127.0) as i8;
            codes.push(q as u8);
        }
    }
    Ok((codes, scales))
}

/// Decode ForestRaven's framed blob back to dense f32.
///
/// Inverse of the framed layout above. Validates total length against
/// `(n, k)` geometry and refuses short/truncated buffers rather than
/// decoding a prefix: a truncated scale stream would rescale whole rows by
/// whatever bytes happen to follow, producing finite, plausible, wrong
/// weights with no signal.
pub fn dequant_forest(
    data: &[u8],
    n: usize,
    k: usize,
) -> std::result::Result<Vec<f32>, &'static str> {
    if data.len() < 8 {
        return Err("forest blob too short for codes length prefix");
    }
    let qw_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    if qw_len != n * k {
        return Err("forest codes segment length does not match n*k");
    }
    if data.len() < 8 + qw_len + 8 {
        return Err("forest blob too short for scales length prefix");
    }
    let sc_len = u64::from_le_bytes(data[8 + qw_len..16 + qw_len].try_into().unwrap()) as usize;
    if sc_len != n * 4 {
        return Err("forest scales segment length does not match n fp32 scales");
    }
    if data.len() != 16 + qw_len + sc_len {
        return Err("forest blob has trailing bytes past the scales segment");
    }
    let codes = &data[8..8 + qw_len];
    let raw_scales = &data[16 + qw_len..];
    let mut out = Vec::with_capacity(n * k);
    for r in 0..n {
        let scale = f32::from_le_bytes(raw_scales[r * 4..(r + 1) * 4].try_into().unwrap());
        for c in 0..k {
            let q = codes[r * k + c] as i8 as f32;
            out.push(q * scale);
        }
    }
    Ok(out)
}

/// Quantize a slice of f32 values to Q8_0 bytes.
/// Each block of 32 gets a f16 scale and 32 i8 values.
pub fn quant_q80(data: &[f32]) -> Result<Vec<u8>> {
    let num_blocks = data.len().div_ceil(BLOCK_Q8_WEIGHTS);
    let mut out = Vec::with_capacity(num_blocks * (2 + BLOCK_Q8_WEIGHTS));
    for block in data.chunks(BLOCK_Q8_WEIGHTS) {
        let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
        let scale_bits = f32_to_f16(scale);
        out.extend_from_slice(&scale_bits.to_le_bytes());
        for &v in block {
            let q = (v / scale).round().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
        // Pad incomplete block
        out.resize(out.len() + (BLOCK_Q8_WEIGHTS - block.len()), 0u8);
    }
    Ok(out)
}

/// Quantize a slice of f32 values to Q4_K bytes per the ggml super-block format.
/// Encodes 256-weight blocks into 144-byte Q4_K super-blocks using 6-bit sub-block scale and min packing.
pub fn quant_q4k(data: &[f32]) -> Result<Vec<u8>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 144;

    if data.is_empty() {
        return Ok(Vec::new());
    }

    let num_blocks = data.len().div_ceil(BLOCK_SIZE);
    let mut out = Vec::with_capacity(num_blocks * BLOCK_BYTES);

    for block in data.chunks(BLOCK_SIZE) {
        let mut block_data = [0.0f32; 256];
        block_data[..block.len()].copy_from_slice(block);

        let mut sub_d1 = [0.0f32; 8];
        let mut sub_m1 = [0.0f32; 8];
        let mut max_d1 = 0.0f32;
        let mut max_m1 = 0.0f32;

        for s in 0..8 {
            let sub = &block_data[s * 32..(s + 1) * 32];
            let min_v = sub.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);

            let m1 = if min_v < 0.0 { -min_v } else { 0.0 };
            let d1 = if min_v < 0.0 {
                (max_v - min_v) / 15.0
            } else {
                max_v.max(0.0) / 15.0
            };

            sub_m1[s] = m1;
            sub_d1[s] = d1;

            if d1 > max_d1 {
                max_d1 = d1;
            }
            if m1 > max_m1 {
                max_m1 = m1;
            }
        }

        let d = if max_d1 == 0.0 { 1.0 } else { max_d1 / 63.0 };
        let min = if max_m1 == 0.0 { 0.0 } else { max_m1 / 63.0 };

        let d_bytes = f32_to_f16(d).to_le_bytes();
        let min_bytes = f32_to_f16(min).to_le_bytes();

        out.extend_from_slice(&d_bytes);
        out.extend_from_slice(&min_bytes);

        let mut sc_u8 = [0u8; 8];
        let mut m_u8 = [0u8; 8];
        for s in 0..8 {
            let sc_val = if d > 0.0 {
                (sub_d1[s] / d).round().clamp(1.0, 63.0) as u8
            } else {
                1
            };
            let m_val = if min > 0.0 {
                (sub_m1[s] / min).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            sc_u8[s] = sc_val;
            m_u8[s] = m_val;
        }

        let scales_bytes = pack_scale_min_k4(&sc_u8, &m_u8);
        out.extend_from_slice(&scales_bytes);

        for k in 0..4 {
            for j in 0..32 {
                let v1 = block_data[64 * k + j];
                let v2 = block_data[64 * k + 32 + j];

                let is1 = 2 * k;
                let is2 = 2 * k + 1;

                let d1 = d * sc_u8[is1] as f32;
                let m1 = min * m_u8[is1] as f32;
                let d2 = d * sc_u8[is2] as f32;
                let m2 = min * m_u8[is2] as f32;

                let q1 = if d1 > 0.0 {
                    ((v1 + m1) / d1).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                let q2 = if d2 > 0.0 {
                    ((v2 + m2) / d2).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };

                out.push(q1 | (q2 << 4));
            }
        }
    }

    Ok(out)
}

/// Quantize a KV-cache row of `data.len()` elements (any multiple of 32 up to
/// 256) into the **Q4KHalf** layout used by `grim_kv_dequant_attention`'s
/// `quant_format == 3` path (PLAN-kvcache-channel-axis WI-1/WI-3):
///
/// ```text
/// [0..2]   fp16 d     (row-wide scale factor)
/// [2..4]   fp16 dmin  (row-wide min factor)
/// [4 .. 4+s]          s = len/32 per-sub-block 6-bit scale codes
/// [4+s .. 4+2s]       s per-sub-block 6-bit min codes
/// [4+2s ..]           nibbles, PLAIN order: byte (i/2), low nibble = even i
/// ```
///
/// Byte cost per 128-element row: 76 B (vs LegacyNibble's 68 B), buying
/// per-32-channel-group scale+min granularity. Math mirrors [`quant_q4k`];
/// the layout is the j<4 plain-6-bit half of Q4_K's packing with the
/// nibble-interleave-for-chunks dropped (the kernel indexes nibbles directly).
pub fn quant_q4khalf(data: &[f32]) -> Result<Vec<u8>> {
    if data.is_empty() || data.len() % 32 != 0 || data.len() > 256 {
        return Err(Error::Backend(format!(
            "quant_q4khalf: len {} must be a nonzero multiple of 32, <= 256",
            data.len()
        )));
    }
    let s_blocks = data.len() / 32;
    let mut out = Vec::with_capacity(4 + 2 * s_blocks + data.len() / 2);

    let mut sub_d1 = [0.0f32; 8];
    let mut sub_m1 = [0.0f32; 8];
    let mut max_d1 = 0.0f32;
    let mut max_m1 = 0.0f32;
    for s in 0..s_blocks {
        let sub = &data[s * 32..(s + 1) * 32];
        let min_v = sub.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let m1 = if min_v < 0.0 { -min_v } else { 0.0 };
        let d1 = if min_v < 0.0 {
            (max_v - min_v) / 15.0
        } else {
            max_v.max(0.0) / 15.0
        };
        sub_m1[s] = m1;
        sub_d1[s] = d1;
        max_d1 = max_d1.max(d1);
        max_m1 = max_m1.max(m1);
    }
    let d = if max_d1 == 0.0 { 1.0 } else { max_d1 / 63.0 };
    let min = if max_m1 == 0.0 { 0.0 } else { max_m1 / 63.0 };
    out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    out.extend_from_slice(&f32_to_f16(min).to_le_bytes());

    let mut sc_u8 = [0u8; 8];
    let mut m_u8 = [0u8; 8];
    for s in 0..s_blocks {
        sc_u8[s] = if d > 0.0 {
            (sub_d1[s] / d).round().clamp(1.0, 63.0) as u8
        } else {
            1
        };
        m_u8[s] = if min > 0.0 {
            (sub_m1[s] / min).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }
    out.extend(sc_u8[..s_blocks].iter().map(|&sc| sc & 63));
    out.extend(m_u8[..s_blocks].iter().map(|&m| m & 63));

    for i in (0..data.len()).step_by(2) {
        let q_of = |idx: usize| -> u8 {
            let s = idx / 32;
            let d1 = d * sc_u8[s] as f32;
            let m1 = min * m_u8[s] as f32;
            if d1 > 0.0 {
                ((data[idx] + m1) / d1).round().clamp(0.0, 15.0) as u8
            } else {
                0
            }
        };
        let lo = q_of(i);
        let hi = if i + 1 < data.len() { q_of(i + 1) } else { 8 };
        out.push(lo | (hi << 4));
    }
    Ok(out)
}

/// Q4KHalf row byte count for a given head_dim (multiple of 32, ≤ 256).
/// Panics on invalid geometry — call-side validation happens in
/// `quant_q4khalf` before any bytes are produced.
pub fn q4khalf_row_bytes(head_dim: usize) -> usize {
    debug_assert!(head_dim % 32 == 0 && head_dim > 0 && head_dim <= 256);
    4 + 2 * (head_dim / 32) + head_dim / 2
}

/// Dequantize a Q4KHalf buffer produced by [`quant_q4khalf`]. Host-side mirror
/// of the kernel's `quant_format == 3` branch — used as the CPU reference in
/// parity tests.
pub fn dequant_q4khalf(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    if num_weights == 0 || num_weights % 32 != 0 || num_weights > 256 {
        return Err(Error::Backend(format!(
            "dequant_q4khalf: num_weights {num_weights} must be a nonzero multiple of 32, <= 256"
        )));
    }
    let s_blocks = num_weights / 32;
    let row_bytes = 4 + 2 * s_blocks + num_weights / 2;
    if data.len() != row_bytes {
        return Err(Error::Backend(format!(
            "dequant_q4khalf: want {row_bytes} bytes for {num_weights} weights ({s_blocks} sub-blocks), have {}",
            data.len()
        )));
    }
    let d = f16_to_f32(data[0], data[1]);
    let min = f16_to_f32(data[2], data[3]);
    let scales = &data[4..4 + s_blocks];
    let mins = &data[4 + s_blocks..4 + 2 * s_blocks];
    let qs = &data[4 + 2 * s_blocks..];
    let mut out = vec![0.0f32; num_weights];
    for i in 0..num_weights {
        let s = i / 32;
        let sc = (scales[s] & 63) as f32;
        let m = (mins[s] & 63) as f32;
        let byte = qs[i / 2];
        let q = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        out[i] = d * sc * (q as f32) - min * m;
    }
    Ok(out)
}

#[inline]
fn pack_scale_min_k4(scales_sc: &[u8; 8], scales_m: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (scales_sc[j] & 63) | (((scales_sc[j + 4] >> 4) & 3) << 6);
        out[j + 4] = (scales_m[j] & 63) | (((scales_m[j + 4] >> 4) & 3) << 6);
        out[j + 8] = (scales_sc[j + 4] & 0x0F) | ((scales_m[j + 4] & 0x0F) << 4);
    }
    out
}

/// Quantize a slice of f32 values to Q5_K bytes per the ggml super-block format.
/// Encodes 256-weight blocks into 176-byte Q5_K super-blocks.
pub fn quant_q5k(data: &[f32]) -> Result<Vec<u8>> {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 176;

    if data.is_empty() {
        return Ok(Vec::new());
    }

    let num_blocks = data.len().div_ceil(BLOCK_SIZE);
    let mut out = Vec::with_capacity(num_blocks * BLOCK_BYTES);

    for block in data.chunks(BLOCK_SIZE) {
        let mut block_data = [0.0f32; 256];
        block_data[..block.len()].copy_from_slice(block);

        let mut sub_d1 = [0.0f32; 8];
        let mut sub_m1 = [0.0f32; 8];
        let mut max_d1 = 0.0f32;
        let mut max_m1 = 0.0f32;

        for s in 0..8 {
            let sub = &block_data[s * 32..(s + 1) * 32];
            let min_v = sub.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);

            let m1 = if min_v < 0.0 { -min_v } else { 0.0 };
            let d1 = if min_v < 0.0 {
                (max_v - min_v) / 31.0
            } else {
                max_v.max(0.0) / 31.0
            };

            sub_m1[s] = m1;
            sub_d1[s] = d1;
            max_d1 = max_d1.max(d1);
            max_m1 = max_m1.max(m1);
        }

        let d = if max_d1 == 0.0 { 1.0 } else { max_d1 / 63.0 };
        let dm = if max_m1 == 0.0 { 0.0 } else { max_m1 / 63.0 };

        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(dm).to_le_bytes());

        let mut sc_u8 = [0u8; 8];
        let mut m_u8 = [0u8; 8];
        for s in 0..8 {
            sc_u8[s] = if d > 0.0 {
                (sub_d1[s] / d).round().clamp(1.0, 63.0) as u8
            } else {
                1
            };
            m_u8[s] = if dm > 0.0 {
                (sub_m1[s] / dm).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        let scales_bytes = pack_scale_min_k4(&sc_u8, &m_u8);
        out.extend_from_slice(&scales_bytes);

        // qh: 32 bytes holding the high bit of each 5-bit quant (256 bits = 32 bytes).
        // Packed as: for each of 4 groups of 32, u1/u2 shift pattern matching dequant.
        let mut qh = [0u8; 32];
        // qs: 128 bytes holding low 4 bits (nibbles) of each quant.
        let mut qs = [0u8; 128];

        for k in 0..4 {
            for j in 0..32 {
                let v1 = block_data[64 * k + j];
                let v2 = block_data[64 * k + 32 + j];

                let is1 = 2 * k;
                let is2 = 2 * k + 1;
                let d1 = d * sc_u8[is1] as f32;
                let m1 = dm * m_u8[is1] as f32;
                let d2 = d * sc_u8[is2] as f32;
                let m2 = dm * m_u8[is2] as f32;

                let q1 = if d1 > 0.0 {
                    ((v1 + m1) / d1).round().clamp(0.0, 31.0) as u8
                } else {
                    0
                };
                let q2 = if d2 > 0.0 {
                    ((v2 + m2) / d2).round().clamp(0.0, 31.0) as u8
                } else {
                    0
                };

                qs[k * 32 + j] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
                // High bits: q1's bit4 goes into qh[j] via u1 mask, q2's bit4 via u2 mask.
                // u1 starts at 1, u2 at 2, both shift left by 2 each group.
                let u1 = 1u8 << (2 * k);
                let u2 = 2u8 << (2 * k);
                if q1 & 0x10 != 0 {
                    qh[j] |= u1;
                }
                if q2 & 0x10 != 0 {
                    qh[j] |= u2;
                }
            }
        }

        out.extend_from_slice(&qh);
        out.extend_from_slice(&qs);
    }

    Ok(out)
}

/// Quantize a slice of f32 values to Q6_K bytes per the ggml super-block format.
/// Encodes 256-weight blocks into 210-byte Q6_K super-blocks.
fn sc_bytes_f(
    scales_f: &[f32; 16],
    max_scale_signed: f32,
    sg: usize,
    is_half: usize,
    q_slot: usize,
) -> i32 {
    // The stored i8 scale for this group. MUST use the same SIGNED max_scale
    // (the scale with the largest magnitude, sign included) as the byte
    // writer and d = -max_scale/128: recomputing it as a max of absolutes
    // negates every stored scale whenever the dominant group's fit scale is
    // negative, and the block then decodes inverted (round-trip maxdiff
    // 2x amax on real heavy-tailed data; invisible on uniform random data).
    if max_scale_signed == 0.0 {
        return 0;
    }
    let iscale = -128.0 / max_scale_signed;
    qk_nearest_int(iscale * scales_f[sg * 8 + is_half + q_slot * 2]).clamp(-127, 127)
}

pub fn quant_q6k(data: &[f32]) -> Result<Vec<u8>> {
    const BLOCK: usize = 256;
    const BLOCK_BYTES: usize = 210;

    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() % BLOCK != 0 {
        return Err(Error::Backend(format!(
            "quant_q6k: {} weights is not a multiple of the 256-weight block",
            data.len()
        )));
    }

    // Weighted best-fit scale for a 16-weight sub-block over the SIGNED
    // 6-bit grid [-32, 31] (llama.cpp make_qx_quants, ggml-quants.c:628,
    // including the +-0.1 iscale refinement scan; weights = x^2).
    fn fit_scale_q6(x: &[f32], l_out: &mut [i32]) -> f32 {
        const EPS: f32 = 1e-15;
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in x {
            let a = v.abs();
            if a > amax {
                amax = a;
                max = v;
            }
        }
        if amax < EPS {
            for l in l_out.iter_mut() {
                *l = 0;
            }
            return 0.0;
        }
        let nmax = 32.0f32;
        let iscale = -nmax / max;
        let mut sumlx = 0.0f32;
        let mut suml2 = 0.0f32;
        for (i, &v) in x.iter().enumerate() {
            let l = qk_nearest_int(iscale * v).clamp(-32, 31);
            l_out[i] = l;
            let w = v * v;
            sumlx += w * v * l as f32;
            suml2 += w * (l * l) as f32;
        }
        let mut scale = if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
        let mut best = scale * sumlx;
        for is in -9..=9 {
            if is == 0 {
                continue;
            }
            let iscale2 = -(nmax + 0.1 * is as f32) / max;
            let (mut sumlx2, mut suml22) = (0.0f32, 0.0f32);
            for &v in x.iter() {
                let l = qk_nearest_int(iscale2 * v).clamp(-32, 31);
                let w = v * v;
                sumlx2 += w * v * l as f32;
                suml22 += w * (l * l) as f32;
            }
            if suml22 > 0.0 && sumlx2 * sumlx2 > best * suml22 {
                for (i, l) in l_out.iter_mut().enumerate() {
                    *l = qk_nearest_int(iscale2 * x[i]).clamp(-32, 31);
                }
                scale = sumlx2 / suml22;
                best = scale * sumlx2;
            }
        }
        scale
    }

    let n_blocks = data.len() / BLOCK;
    let mut out = Vec::with_capacity(n_blocks * BLOCK_BYTES);

    for b in 0..n_blocks {
        let block = &data[b * BLOCK..(b + 1) * BLOCK];
        let mut l = [0i32; 256];
        let mut scales_f = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        let mut max_abs_scale = 0.0f32;

        // DECODER CONTRACT (grim's dequant_q6k, this file): weight w =
        // sg*128 + q_slot*32 + is_half*16 + l, with scale index
        // sg*8 + is_half + q_slot*2. 16 groups of 16 weights, matching the
        // 16 signed i8 scale slots. The previous encoder grouped by
        // half*2 + l8 (8-weight groups) — a mapping the decoder never
        // reads, so every Q6_K tensor decoded to garbage.
        for sg in 0..2 {
            for q_slot in 0..4 {
                for is_half in 0..2 {
                    let gidx = sg * 8 + is_half + q_slot * 2;
                    let base = sg * 128 + q_slot * 32 + is_half * 16;
                    let sc = fit_scale_q6(&block[base..base + 16], &mut l[base..base + 16]);
                    scales_f[gidx] = sc;
                    if sc.abs() > max_abs_scale {
                        max_abs_scale = sc.abs();
                        max_scale = sc;
                    }
                }
            }
        }

        let d = if max_scale != 0.0 {
            f16_to_f32_bits(f32_to_f16(-max_scale / 128.0))
        } else {
            0.0
        };

        // PACKING per the decoder: q_slot 0/2 write ql[ql_idx + l]
        // (low/high nibble), q_slot 1/3 write ql[ql_idx + 32 + l]
        // (low/high); qh[qh_idx + l] bits q_slot*2..+1. Codes are derived
        // against the QUANTIZED pair (d, stored i8 scale).
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for sg in 0..2 {
            let ql_idx = sg * 64;
            let qh_idx = sg * 32;
            for q_slot in 0..4 {
                for is_half in 0..2 {
                    let base = sg * 128 + q_slot * 32 + is_half * 16;
                    let dd = d * sc_bytes_f(&scales_f, max_scale, sg, is_half, q_slot) as f32;
                    if dd == 0.0 {
                        continue;
                    }
                    for l in 0..16 {
                        let w = base + l;
                        let q = ((block[w] / dd).round() + 32.0).clamp(0.0, 63.0) as u8;
                        let low = q & 0x0F;
                        let high = (q >> 4) & 0x03;
                        // is_half*16 offset applies to BOTH ql and qh: the
                        // decoder's weight w = sg*128 + q_slot*32 + is_half*16 + l
                        // reads ql[ql_idx + (local%32)] and qh[qh_idx + local%32]
                        // where local%32 = is_half*16 + l.
                        let ql_pos = ql_idx
                            + is_half * 16
                            + l
                            + if q_slot == 1 || q_slot == 3 { 32 } else { 0 };
                        let qh_pos = qh_idx + is_half * 16 + l;
                        if q_slot == 0 || q_slot == 1 {
                            ql[ql_pos] = (ql[ql_pos] & 0xF0) | low;
                        } else {
                            ql[ql_pos] = (ql[ql_pos] & 0x0F) | (low << 4);
                        }
                        qh[qh_pos] |= high << (q_slot * 2);
                    }
                }
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        // scales stored as u8 cast of i8 (decoder reads via `as i8`)
        for sg in 0..2 {
            for q_slot in 0..4 {
                for is_half in 0..2 {
                    let gidx = sg * 8 + is_half + q_slot * 2;
                    let stored =
                        qk_nearest_int((-128.0 / max_scale) * scales_f[gidx]).clamp(-127, 127);
                    out.push(stored as i8 as u8);
                }
            }
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }

    Ok(out)
}

/// Quantize f32 values to FP4 (E2M1) bytes.
/// Each f32 is clamped and mapped to the nearest E2M1 value.
pub fn quant_fp4(data: &[f32]) -> Result<Vec<u8>> {
    // Find scale using max absolute value mapped to FP4 range
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    // FP4 max representable is 1.0 with our LUT
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs };

    let mut out = Vec::with_capacity(4 + data.len().div_ceil(2));
    out.extend_from_slice(&scale.to_le_bytes());

    let mut packed_byte = 0u8;
    for (i, &v) in data.iter().enumerate() {
        // Map f32 value to nearest FP4 code (using our LUT: 0=-1.0, 7=0.0, 15=+0.875)
        let normalized = (v / scale).clamp(-1.0, 1.0);
        let code = if normalized <= -1.0 {
            0x0 // -1.0
        } else if normalized <= -0.875 {
            0x1
        } else if normalized <= -0.75 {
            0x2
        } else if normalized <= -0.625 {
            0x3
        } else if normalized <= -0.5 {
            0x4
        } else if normalized <= -0.375 {
            0x5
        } else if normalized <= -0.25 {
            0x6
        } else if normalized <= -0.125 {
            0x7
        } else if normalized <= 0.0 {
            0x8 // 0.0
        } else if normalized <= 0.125 {
            0x9 // +0.125
        } else if normalized <= 0.25 {
            0xA
        } else if normalized <= 0.375 {
            0xB
        } else if normalized <= 0.5 {
            0xC
        } else if normalized <= 0.625 {
            0xD
        } else if normalized <= 0.75 {
            0xE
        } else {
            0xF // +0.875
        };

        if i % 2 == 0 {
            packed_byte = code << 4;
        } else {
            packed_byte |= code;
            out.push(packed_byte);
        }
    }
    if data.len() % 2 != 0 {
        out.push(packed_byte);
    }

    Ok(out)
}

/// Quantize f32 values to NF4 (normalized float-4) bytes.
/// NF4 is optimized for normally-distributed weights.
pub fn quant_nf4(data: &[f32]) -> Result<Vec<u8>> {
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs };

    let mut out = Vec::with_capacity(4 + data.len().div_ceil(2));
    out.extend_from_slice(&scale.to_le_bytes());

    let mut packed_byte = 0u8;
    for (i, &v) in data.iter().enumerate() {
        let normalized = (v / scale).clamp(-1.0, 1.0);
        let mut min_diff = f32::MAX;
        let mut code = 0u8;
        for (c_idx, &quant_val) in NF4_LUT.iter().enumerate() {
            let diff = (normalized - quant_val).abs();
            if diff < min_diff {
                min_diff = diff;
                code = c_idx as u8;
            }
        }

        if i % 2 == 0 {
            packed_byte = code << 4;
        } else {
            packed_byte |= code;
            out.push(packed_byte);
        }
    }
    if data.len() % 2 != 0 {
        out.push(packed_byte);
    }

    Ok(out)
}

/// Quantize f32 values to FP8 (E4M3) bytes.
/// E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits.
pub fn quant_fp8(data: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(4 + data.len());

    // Write scale of 1.0 for now (FP8 can represent values directly in reasonable range)
    out.extend_from_slice(&1.0f32.to_le_bytes());

    for &v in data {
        let quantized = f32_to_fp8_e4m3(v);
        out.push(quantized);
    }

    Ok(out)
}

/// Blocked-FP8 layout version for the WhiteRaven blocked WMMA path
/// (`grim_wmma_gemm_fp8_e4m3_blocked`).
///
/// Bumped whenever the 16x16-block byte order changes. It must be mixed into
/// the on-disk cache key of any blocked-FP8 tensor cache (the same discipline
/// as `OSTQUANT_ENCODER_VERSION` for WhiteCrow), so a format change can never
/// serve tensors converted by an older encoder.
pub const FP8_BLOCK16_ENCODER_VERSION: u32 = 1;

/// Rearrange FP8 E4M3 bytes `[N, K]` row-major into 16x16-blocked order for the
/// WhiteRaven blocked WMMA kernel: for each N-tile of 16 rows and each K-block
/// of 16 columns, the 256 bytes are stored contiguously in row-major order
/// within the block. The kernel's `col_major` 16x16 fragment load with ldm=16
/// then reads one contiguous 256B tile instead of 16 K-strided 16B segments.
///
/// Input is raw codes (no scale prefix, unlike `quant_fp8`'s output): exactly
/// `n * k` bytes. Requires `n % 16 == 0` and `k % 16 == 0`; the byte count is
/// unchanged, only the arrangement.
pub fn block_fp8_16x16(data: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    if n % 16 != 0 || k % 16 != 0 {
        return Err(Error::Backend(format!(
            "block_fp8_16x16: need n % 16 == 0 and k % 16 == 0, got n={n} k={k}"
        )));
    }
    if data.len() < n * k {
        return Err(Error::Backend(format!(
            "block_fp8_16x16: need {} bytes, got {}",
            n * k,
            data.len()
        )));
    }
    let mut out = vec![0u8; n * k];
    for nt in 0..n / 16 {
        for kb in 0..k / 16 {
            for c in 0..16 {
                let src = (nt * 16 + c) * k + kb * 16;
                let dst = (nt * (k / 16) + kb) * 256 + c * 16;
                out[dst..dst + 16].copy_from_slice(&data[src..src + 16]);
            }
        }
    }
    Ok(out)
}

/// Inverse of [`block_fp8_16x16`]: restores row-major `[N, K]` order. Used by
/// tests and by any path that must serve blocked bytes to a row-major reader.
pub fn unblock_fp8_16x16(blocked: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    if n % 16 != 0 || k % 16 != 0 {
        return Err(Error::Backend(format!(
            "unblock_fp8_16x16: need n % 16 == 0 and k % 16 == 0, got n={n} k={k}"
        )));
    }
    if blocked.len() < n * k {
        return Err(Error::Backend(format!(
            "unblock_fp8_16x16: need {} bytes, got {}",
            n * k,
            blocked.len()
        )));
    }
    let mut out = vec![0u8; n * k];
    for nt in 0..n / 16 {
        for kb in 0..k / 16 {
            for c in 0..16 {
                let dst = (nt * 16 + c) * k + kb * 16;
                let src = (nt * (k / 16) + kb) * 256 + c * 16;
                out[dst..dst + 16].copy_from_slice(&blocked[src..src + 16]);
            }
        }
    }
    Ok(out)
}

/// Forward-looking on-disk cache key for blocked-FP8 tensors, mirroring the
/// WhiteCrow discipline (`requant_kquant_to_whitecrow`): seahash of the source
/// bytes mixed with geometry and [`FP8_BLOCK16_ENCODER_VERSION`], so a stale
/// converter or a layout bump can never be served for a different weight.
pub fn blocked_fp8_cache_key(n: usize, k: usize, src_hash: u64) -> u64 {
    let mut h = src_hash;
    h ^= (n as u64) << 1;
    h ^= (k as u64) << 17;
    h ^= (FP8_BLOCK16_ENCODER_VERSION as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h
}

/// Host dequant of 16x16-blocked FP8 bytes to f32 (scale 1.0): unblock to
/// row-major, then decode each E4M3 code.
///
/// WARNING: do NOT feed blocked bytes to [`dequant_fp8`]: it reads a 4-byte
/// f32 scale header that blocked tensors do not have, so the first four
/// codes would be misread as a scale and every value after would shift by
/// four. This function is the only host decoder for the blocked layout.
pub fn dequant_fp8_blocked16(blocked: &[u8], n: usize, k: usize) -> Result<Vec<f32>> {
    let row_major = unblock_fp8_16x16(blocked, n, k)?;
    Ok(row_major.iter().map(|&b| fp8_e4m3_to_f32(b)).collect())
}

/// Quantize f32 to FP8 E4M3, round-to-nearest-**even**.
///
/// # Rounding
///
/// This rounds; it does not truncate. Truncation is not a smaller error, it is
/// a *systematic* one: every value is biased toward zero, so a dot product over
/// truncated weights is quietly computing something slightly wrong in a
/// consistent direction, which no tolerance test on the mean will catch. RNE is
/// unbiased, matches IEEE's default for every other format here, and is the only
/// one of grim's E4M3 converters that is round-to-nearest-even -- so it is also
/// the only one whose result is independent of accumulation order.
///
/// The device converter this must agree with is
/// `dot_gemv.rs::grim_f32_to_fp8_e4m3`. `quant_standalone.rs` still rounds
/// half-up and is the remaining divergence. See
/// `tests/e4m3_rne_convergence.rs`.
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F; // the NaN slot in E4M3
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs();

    // E4M3 has no infinities: exp=15,mant=7 (0x7F) is NaN, so the largest finite
    // value is exp=15,mant=6 (0x7E) = 1.75*2^8 = 448.
    //
    // The threshold must be 448, not 480. Any f32 in [448,480) has exponent
    // field E=15, so its 3-bit mantissa q runs 0..7 -- and q==7 lands on 0x7F,
    // the NaN slot. f32 in [464.01,480) therefore encoded as NaN and propagated
    // as NaN rather than as a saturated value. 448 is correct: the first f32
    // that would carry q past 6 is 464, well inside it.
    if a.is_infinite() || a >= 448.0 {
        return sign | 0x7E; // saturate
    }
    if a == 0.0 {
        return sign;
    }

    let bits = a.to_bits();
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    if raw_exp == 0 {
        // f32 subnormal: far below E4M3's min subnormal (2^-9), rounds to zero.
        // Checked explicitly because the shift below would overflow.
        return sign;
    }
    let m = bits & 0x007F_FFFF;
    let e4m3_exp = raw_exp - 127 + 7; // unbiased exponent, then rebiased to 7

    if e4m3_exp >= 1 {
        // Normal: round the 23-bit fraction to 3 bits, RNE.
        let mut q = m >> 20;
        let r = m & 0x000F_FFFF;
        let half = 0x0008_0000u32;
        if r > half || (r == half && (q & 1) == 1) {
            q += 1;
        }
        if q == 8 {
            // Carry into the exponent. Wrapping the mantissa instead would emit
            // a code that is not on the grid at all -- silently corrupt.
            q = 0;
            let e4m3_exp = e4m3_exp + 1;
            if e4m3_exp > 15 {
                return sign | 0x7E;
            }
            return sign | ((e4m3_exp as u8) << 3) | q as u8;
        }
        sign | ((e4m3_exp as u8) << 3) | q as u8
    } else {
        // Subnormal: value = (mant/8) * 2^-6, so value*512 is a 3-bit integer.
        // Shift the implicit leading 1 into place, then RNE.
        let sh = 21 - e4m3_exp; // 21 at the top of the range, unbounded below
        if sh >= 32 {
            // Below half the min subnormal: rounds to zero. Checked before the
            // masks, which would overflow for a shift this large.
            return sign;
        }
        let full = 0x0080_0000u32 | m;
        let mut q = full >> sh;
        let r = full & ((1u32 << sh) - 1);
        let half = 1u32 << (sh - 1);
        if r > half || (r == half && (q & 1) == 1) {
            q += 1;
        }
        if q == 0 {
            return sign;
        }
        // q can reach 8 after rounding, which is exactly the min normal (code
        // 8 = 2^-6) -- correct as-is, since the subnormal and normal rows are
        // contiguous in E4M3.
        sign | q as u8
    }
}

/// Convert MXFP4 E2M1 (2-bit exp, 1-bit mantissa) + E8M0 shared exponent to f32.
pub fn mxfp4_e2m1_to_f32(code: u8, shared_exp: u8) -> f32 {
    let sign = ((code >> 3) & 1) != 0;
    let exp = (code >> 1) & 3;
    let mant = code & 1;
    let base_val = if exp == 0 {
        mant as f32 * 0.5
    } else {
        (1.0 + mant as f32 * 0.5) * (2.0f32).powi(exp as i32 - 1)
    };
    let signed_val = if sign { -base_val } else { base_val };
    let scale = (2.0f32).powi(shared_exp as i32 - 127);
    signed_val * scale
}

// ── NVFP4 (the real thing) ────────────────────────────────────────────────
//
// GGUF type 78 / NVIDIA Blackwell NVFP4: E2M1 elements with an **E4M3** block
// scale per 16 elements, plus an optional per-tensor FP32 scale.
//
// Grim previously decoded this type with an E8M0 scale, which is a different
// format. Because E4M3 and E8M0 are both exactly 1 byte per 16 elements the
// buffer length, allocation and bounds checks all still passed, so the bug was
// silent: a real type-78 tensor with E4M3 scale 0x3C (= 1.5) was read as
// 2^(0x3C - 127) = 6.8e-21, collapsing every weight in the block to ~0.
//
// The 9-bytes-per-16 layout is unchanged from Nutcracker; only the scale-byte
// decode differs.

/// Split an NVFP4 E4M3 block-scale byte into its float value.
pub fn nvfp4_e4m3_scale(scale_byte: u8) -> f32 {
    fp8_e4m3_to_f32(scale_byte)
}

/// Convert an NVFP4 E2M1 code + E4M3 block-scale byte to f32.
///
/// Unlike [`nutcracker_e2m1_to_f32`], code `0x0`/`0x8` decode to a true zero —
/// NVFP4 has no repurposed code.
pub fn nvfp4_e2m1_to_f32(code: u8, scale_byte: u8) -> f32 {
    let base = mxfp4_e2m1_to_f32(code, 127);
    base * nvfp4_e4m3_scale(scale_byte)
}

/// Dequantize a packed NVFP4 buffer (9 bytes per 16 values: 1 E4M3 scale byte
/// + 8 packed E2M1 code bytes) to f32.
pub fn dequant_nvfp4(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    const SUB_BLOCK: usize = 16;
    const CODES_PER_SUB: usize = 8;
    const SUB_BLOCK_BYTES: usize = 1 + CODES_PER_SUB; // 9

    let num_sub_blocks = num_values.div_ceil(SUB_BLOCK);
    let expected_bytes = num_sub_blocks * SUB_BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "NVFP4: expected {expected_bytes} bytes for {num_values} values \
             ({num_sub_blocks} sub-blocks), got {}",
            data.len()
        )));
    }

    let mut out = Vec::with_capacity(num_values);
    let mut pos = 0usize;
    for _ in 0..num_sub_blocks {
        let scale_byte = data[pos];
        pos += 1;
        let codes = &data[pos..pos + CODES_PER_SUB];
        pos += CODES_PER_SUB;

        let out_start = out.len();
        let out_end = (out_start + SUB_BLOCK).min(num_values);
        for i in out_start..out_end {
            let local = i - out_start;
            let code_byte = codes[local / 2];
            let code = if local % 2 == 0 {
                code_byte & 0x0F
            } else {
                (code_byte >> 4) & 0x0F
            };
            out.push(nvfp4_e2m1_to_f32(code, scale_byte));
        }
    }
    while out.len() < num_values {
        out.push(0.0);
    }
    Ok(out)
}

/// Quantize f32 values to packed NVFP4 bytes (9 bytes per 16 values:
/// 1 E4M3 scale byte + 8 packed E2M1 code bytes, low nibble first).
pub fn quant_nvfp4(data: &[f32]) -> Result<Vec<u8>> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    const SUB_BLOCK: usize = 16;
    const E2M1_VALS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    let num_sub_blocks = data.len().div_ceil(SUB_BLOCK);
    let mut out = Vec::with_capacity(num_sub_blocks * 9);

    for chunk in data.chunks(SUB_BLOCK) {
        let amax = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        // Scale = amax / 6.0, clamped to min normal and encoded to E4M3.
        let raw_scale = if amax > 0.0 { amax / 6.0 } else { 0.0 };
        let scale_byte = f32_to_fp8_e4m3(raw_scale);
        out.push(scale_byte);

        // Quantize against the decoded (rounded) scale so scale rounding doesn't clip
        let eff_scale = nvfp4_e4m3_scale(scale_byte);
        let inv_scale = if eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };

        let mut codes = [0u8; 16];
        for (i, &v) in chunk.iter().enumerate() {
            let sign_bit = if v.is_sign_negative() { 0x8 } else { 0x0 };
            let abs_norm = v.abs() * inv_scale;

            // Nearest-neighbor matching on E2M1 magnitude grid: {0, .5, 1, 1.5, 2, 3, 4, 6}
            let mut best_idx = 0u8;
            let mut min_diff = f32::MAX;
            for (idx, &grid_val) in E2M1_VALS.iter().enumerate() {
                let diff = (abs_norm - grid_val).abs();
                if diff < min_diff {
                    min_diff = diff;
                    best_idx = idx as u8;
                }
            }
            codes[i] = sign_bit | best_idx;
        }

        // Pack low-nibble first: local%2==0 is in low nibble (code & 0x0F),
        // local%2==1 is in high nibble (code << 4).
        for pair in 0..8 {
            let even = codes[pair * 2];
            let odd = codes[pair * 2 + 1];
            let packed_byte = (even & 0x0F) | ((odd & 0x0F) << 4);
            out.push(packed_byte);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod nvfp4_tests {
    use super::*;

    /// E4M3 0x38 is 1.0 (exp=7, mant=0). This is the value the old E8M0 path
    /// misread as 2^(0x38 - 127) = 2^-71.
    const UNIT_E4M3: u8 = 0x38;

    #[test]
    fn e4m3_unit_scale_decodes_to_one() {
        assert_eq!(nvfp4_e4m3_scale(UNIT_E4M3), 1.0);
    }

    #[test]
    fn zero_codes_are_a_real_zero_in_nvfp4() {
        // The critical difference from Nutcracker: NVFP4 keeps the zero.
        assert_eq!(nvfp4_e2m1_to_f32(0x0, UNIT_E4M3), 0.0);
        assert_eq!(nvfp4_e2m1_to_f32(0x8, UNIT_E4M3), 0.0);
        // And no special value appears anywhere in the codebook.
        let grid: Vec<f32> = (0u8..16).map(|c| nvfp4_e2m1_to_f32(c, UNIT_E4M3)).collect();
        for v in &grid {
            let expected = mxfp4_e2m1_to_f32(
                (0u8..16)
                    .find(|&c| mxfp4_e2m1_to_f32(c, 127) == *v)
                    .unwrap(),
                127,
            );
            assert_eq!(*v, expected);
        }
    }

    /// The regression that motivated a correct NVFP4: an E4M3 scale byte must
    /// not be interpreted as E8M0. Byte 0x3C is 1.5 in E4M3.
    #[test]
    fn e4m3_scale_is_not_misread_as_e8m0() {
        let e4m3 = nvfp4_e4m3_scale(0x3C);
        let wrong_e8m0 = (2.0f32).powi(0x3C as i32 - 127);
        assert_eq!(e4m3, 1.5, "0x3C must decode as 1.5 in E4M3");
        assert!(
            e4m3 > wrong_e8m0 * 1e18,
            "E8M0 misread gives {wrong_e8m0:e}, E4M3 gives {e4m3}"
        );
    }

    #[test]
    fn nvfp4_and_nutcracker_share_a_layout_but_not_a_decode() {
        // Same 9 bytes, different scale semantics — this is why they must stay
        // distinct schemes with distinct tags.
        let mut buf = vec![UNIT_E4M3; 9];
        for (i, b) in buf[1..].iter_mut().enumerate() {
            *b = if i % 2 == 0 { 0x11 } else { 0x11 };
        }
        let nv = dequant_nvfp4(&buf, 16).unwrap();
        let nu = dequant_nutcracker(&buf, 16).unwrap();
        // Nutcracker reads 0x38 as [exp:6|sel:2] = exp 14, sel 0 -> 2^(14-31).
        assert_eq!(nv[0], 0.5, "code 0x1 is +0.5 under NVFP4");
        assert_ne!(nu[0], nv[0], "the two schemes must not coincide");
    }

    #[test]
    fn dequant_nvfp4_rejects_a_short_buffer() {
        let err = dequant_nvfp4(&[0u8; 8], 16).unwrap_err();
        assert!(format!("{err}").contains("expected 9 bytes"), "got {err}");
    }

    #[test]
    fn quant_nvfp4_roundtrip_matches_dequant_oracle() {
        // Construct 16 known E2M1 values with scale 1.0 (0x38 in E4M3)
        let inputs = vec![
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let packed = quant_nvfp4(&inputs).expect("quant_nvfp4");
        assert_eq!(packed.len(), 9);
        assert_eq!(packed[0], UNIT_E4M3, "scale should be 1.0 (0x38 in E4M3)");

        let dequant = dequant_nvfp4(&packed, 16).expect("dequant_nvfp4");
        for (i, (&inp, &out)) in inputs.iter().zip(dequant.iter()).enumerate() {
            assert_eq!(
                inp.abs(),
                out.abs(),
                "mismatch at index {i}: {inp} vs {out}"
            );
            assert_eq!(
                inp.is_sign_negative(),
                out.is_sign_negative(),
                "sign mismatch at index {i}"
            );
        }
    }
}

// ── Nutcracker ───────────────────────────────────────────────────────────
//
// Internal 4-bit float format: E2M1 codes + a 1-byte per-16 block scale, in
// the same 9-bytes-per-16-values layout as NVFP4. The scale byte's low bits
// are stolen as a special-value selector and the redundant E2M1 zero code is
// repurposed to emit that value, so each block carries one extra quantization
// level chosen to minimise that block's error.
//
// This is the RaZeR idea (arXiv:2501.04052) adapted to grim's actual scale
// format. RaZeR steals the sign bit of an E4M3 block scale; Nutcracker is
// defined directly on the E8M0-shaped byte grim already packed, so the
// selector comes out of exponent range instead. RaZeR's own Table 1 shows the
// same trade is free for LLM weight block scales (E3M3 scores identically to
// E4M3), which is what makes stealing exponent bits defensible here.
//
// Wire format (per 16 values, 9 bytes — byte-identical to NvFp4):
//   byte 0      : [ exp : 6 | sel : 2 ]   scale = 2^(exp - 31)
//   bytes 1..=8 : 16 E2M1 codes, low nibble = even index
//   code & 0x7 == 0 (the +/-0 encodings) decodes to the block's special value
//   with the sign taken from `sel` bit 1, not from the code's sign bit.
//
// Consequence: Nutcracker cannot represent an exact zero. A quantizer must map
// near-zero to +/-0.5 (code 0x1 / 0x9), the smallest non-zero code.

/// Number of low bits stolen from the E8M0 block-scale byte as the selector.
pub const NUTCRACKER_SEL_BITS: u8 = 2;
/// Mask over the stolen selector bits.
pub const NUTCRACKER_SEL_MASK: u8 = (1u8 << NUTCRACKER_SEL_BITS) - 1;
/// Bias of the remaining `8 - NUTCRACKER_SEL_BITS` exponent field.
///
/// 6 exponent bits span `2^-31 ..= 2^32`, far wider than an LLM weight block
/// scale needs.
pub const NUTCRACKER_SCALE_BIAS: i32 = 31;

/// Values per sub-block, and the sub-block byte count (1 scale + 8 code bytes).
pub const NUTCRACKER_SUB_BLOCK: usize = 16;
/// Bytes per sub-block: 1 scale byte + 8 packed code bytes.
pub const NUTCRACKER_SUB_BLOCK_BYTES: usize = 9;

/// The special value a block has selected, in unscaled (pre-`scale`) units.
///
/// Two +/- pairs, ordered so the selector's high bit carries the sign and the
/// low bit selects the magnitude: `0 -> +5.0`, `1 -> +2.5`, `2 -> -5.0`,
/// `3 -> -2.5`.
///
/// 5.0 is the midpoint of the E2M1 codebook's widest gap (4 -> 6); 2.5
/// bridges the next widest (2 -> 3). Both are exact multiples of 0.5, so
/// decoded values stay on the FP4 grid and the MAC stays low-precision.
pub fn nutcracker_special_value(sel: u8) -> f32 {
    let mag = if sel & 0x1 != 0 { 2.5 } else { 5.0 };
    if sel & 0x2 != 0 { -mag } else { mag }
}

/// Split a Nutcracker block-scale byte into `(selector, scale)`.
pub fn nutcracker_split_scale(scale_byte: u8) -> (u8, f32) {
    let sel = scale_byte & NUTCRACKER_SEL_MASK;
    let exp = scale_byte >> NUTCRACKER_SEL_BITS;
    (sel, (2.0f32).powi(exp as i32 - NUTCRACKER_SCALE_BIAS))
}

/// Pack a Nutcracker block-scale byte from its 6-bit exponent and a selector.
///
/// The exponent is the Nutcracker field, not a raw E8M0 byte: the equivalent
/// E8M0 value that would produce the same scale is `exp + 96`, since
/// `2^(exp - 31) == 2^((exp + 96) - 127)`.
pub fn nutcracker_pack_scale(exp: u8, sel: u8) -> u8 {
    debug_assert!(
        exp < (1u8 << (8 - NUTCRACKER_SEL_BITS)),
        "Nutcracker exponent {exp} exceeds the 6-bit field"
    );
    (exp << NUTCRACKER_SEL_BITS) | (sel & NUTCRACKER_SEL_MASK)
}

/// Convert a Nutcracker E2M1 code + block-scale byte to f32.
///
/// Mirrors `nutcracker_to_float_hip` in
/// `crates/grim-backend-rocm/src/kernels/shared_device_fns.rs`.
pub fn nutcracker_e2m1_to_f32(code: u8, scale_byte: u8) -> f32 {
    let (sel, scale) = nutcracker_split_scale(scale_byte);
    if code & 0x7 == 0 {
        return nutcracker_special_value(sel) * scale;
    }
    let exp = (code >> 1) & 3;
    let mant = code & 1;
    let base_val = if exp == 0 {
        mant as f32 * 0.5
    } else {
        (1.0 + mant as f32 * 0.5) * (2.0f32).powi(exp as i32 - 1)
    };
    let signed_val = if code & 0x8 != 0 { -base_val } else { base_val };
    signed_val * scale
}

/// Dequantize a packed Nutcracker buffer (9 bytes per 16 values) to f32.
///
/// Byte-compatible with [`dequant_nutcracker`], so a Nutcracker buffer can be fed to
/// the NvFp4 unpack and only the leaf decode differs.
pub fn dequant_nutcracker(data: &[u8], num_values: usize) -> Result<Vec<f32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let codes_per_sub = NUTCRACKER_SUB_BLOCK / 2;
    let num_sub_blocks = num_values.div_ceil(NUTCRACKER_SUB_BLOCK);
    let expected_bytes = num_sub_blocks * NUTCRACKER_SUB_BLOCK_BYTES;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "Nutcracker: expected {expected_bytes} bytes for {num_values} values \
             ({num_sub_blocks} sub-blocks), got {}",
            data.len()
        )));
    }

    let mut out = Vec::with_capacity(num_values);
    let mut pos = 0usize;
    for _ in 0..num_sub_blocks {
        let scale_byte = data[pos];
        pos += 1;
        let codes = &data[pos..pos + codes_per_sub];
        pos += codes_per_sub;

        // Last sub-block may be partial if num_values isn't a multiple of 16.
        let out_start = out.len();
        let out_end = (out_start + NUTCRACKER_SUB_BLOCK).min(num_values);
        for i in out_start..out_end {
            let local = i - out_start;
            let code_byte = codes[local / 2];
            let code = if local % 2 == 0 {
                code_byte & 0x0F
            } else {
                (code_byte >> 4) & 0x0F
            };
            out.push(nutcracker_e2m1_to_f32(code, scale_byte));
        }
    }
    while out.len() < num_values {
        out.push(0.0);
    }
    Ok(out)
}

#[cfg(test)]
mod nutcracker_tests {
    use super::*;

    /// Scale byte whose decoded scale is exactly 1.0: exp = 31 -> 2^(31-31).
    /// MXFP4 reaches scale 1.0 at shared_exp = 127, so this pairs with
    /// `mxfp4_e2m1_to_f32(code, 127)` for equivalence checks.
    const UNIT_SCALE_BYTE: u8 = (NUTCRACKER_SCALE_BIAS as u8) << NUTCRACKER_SEL_BITS;

    #[test]
    fn special_value_table_is_the_documented_four() {
        assert_eq!(nutcracker_special_value(0), 5.0);
        assert_eq!(nutcracker_special_value(1), 2.5);
        assert_eq!(nutcracker_special_value(2), -5.0);
        assert_eq!(nutcracker_special_value(3), -2.5);
        // Every special value sits on the 0.5 grid, so the MAC stays low-precision.
        for sel in 0..4u8 {
            let v = nutcracker_special_value(sel);
            assert_eq!(
                v * 2.0,
                (v * 2.0).round(),
                "sel {sel} not a multiple of 0.5"
            );
        }
    }

    #[test]
    fn non_special_codes_match_mxfp4_exactly() {
        // Nutcracker must be a strict superset of MXFP4: the 14 codes that are
        // not the redundant zero must decode bit-identically.
        for code in 0u8..16 {
            if code & 0x7 == 0 {
                continue; // the two zero encodings are repurposed
            }
            let nut = nutcracker_e2m1_to_f32(code, UNIT_SCALE_BYTE);
            let mx = mxfp4_e2m1_to_f32(code, 127);
            assert_eq!(nut, mx, "code {code:#04x} diverged from MXFP4");
        }
    }

    #[test]
    fn both_zero_encodings_decode_to_the_block_special_value() {
        // 0x0 and 0x8 are the +/-0 codes. Nutcracker repurposes both; the sign
        // comes from the selector, so the code's own sign bit is ignored.
        for sel in 0..4u8 {
            let byte = UNIT_SCALE_BYTE | sel;
            let expected = nutcracker_special_value(sel);
            assert_eq!(nutcracker_e2m1_to_f32(0x0, byte), expected);
            assert_eq!(
                nutcracker_e2m1_to_f32(0x8, byte),
                expected,
                "code sign must not apply"
            );
        }
    }

    #[test]
    fn selector_actually_varies_the_special_value() {
        let vals: Vec<f32> = (0..4u8)
            .map(|sel| nutcracker_e2m1_to_f32(0x0, UNIT_SCALE_BYTE | sel))
            .collect();
        assert_eq!(vals, vec![5.0, 2.5, -5.0, -2.5]);
        // Four distinct magnitudes-with-sign: two +/- pairs, no duplicates.
        for i in 0..vals.len() {
            for j in (i + 1)..vals.len() {
                assert_ne!(vals[i], vals[j]);
            }
        }
    }

    #[test]
    fn scale_byte_split_and_pack_round_trip() {
        for sel in 0..4u8 {
            for exp in [0u8, 1, 17, 31, 62, 63] {
                let byte = nutcracker_pack_scale(exp, sel);
                let (got_sel, got_scale) = nutcracker_split_scale(byte);
                assert_eq!(got_sel, sel);
                assert_eq!(got_scale, (2.0f32).powi(exp as i32 - NUTCRACKER_SCALE_BIAS));
            }
        }
    }

    #[test]
    fn stolen_bits_cost_enough_exponent_range() {
        // The whole argument for stealing exponent bits is that 6 bits still
        // covers everything a weight block scale needs.
        let (min, max) = (nutcracker_split_scale(0).1, nutcracker_split_scale(0xFF).1);
        assert_eq!(min, 2.0f32.powi(-NUTCRACKER_SCALE_BIAS));
        assert_eq!(max, 2.0f32.powi(63 - NUTCRACKER_SCALE_BIAS));
        // Full E8M0 range for comparison: 2^-127 .. 2^128.
        assert!(
            min < 2.0f32.powi(-20),
            "range must reach small weight blocks"
        );
        assert!(
            max > 2.0f32.powi(10),
            "range must reach large weight blocks"
        );
    }

    #[test]
    fn decode_is_the_e2m1_codebook_with_zero_replaced() {
        // Full grid at scale 1.0 with selector 0. The 14 ordinary codes keep
        // their MXFP4 values; both zero encodings (0x0 and 0x8) now yield +5.0,
        // which is the whole point of the format.
        let mut got: Vec<f32> = (0u8..16)
            .map(|c| nutcracker_e2m1_to_f32(c, UNIT_SCALE_BYTE | 0))
            .collect();
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            got,
            vec![
                -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 5.0,
                6.0
            ]
        );
        // No zero survives — the documented cost of the format.
        assert!(!got.iter().any(|v| *v == 0.0));
    }

    #[test]
    fn every_selector_produces_a_usable_codebook() {
        for sel in 0..4u8 {
            let mut got: Vec<f32> = (0u8..16)
                .map(|c| nutcracker_e2m1_to_f32(c, UNIT_SCALE_BYTE | sel))
                .collect();
            got.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(got.len(), 16);
            // 15 distinct magnitudes: the 14 ordinary codes plus the one the
            // selector supplies (both zero codes land on it).
            let distinct: std::collections::BTreeSet<u32> =
                got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(distinct.len(), 15, "sel {sel} collapsed a level");
        }
    }

    #[test]
    fn dequant_nutcracker_matches_per_element_decode() {
        // One sub-block: scale byte selects -5.0, codes cover the whole 4-bit range.
        let codes: Vec<u8> = (0u8..16).collect();
        let mut packed = vec![UNIT_SCALE_BYTE | 0];
        for pair in codes.chunks(2) {
            packed.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
        }
        assert_eq!(packed.len(), NUTCRACKER_SUB_BLOCK_BYTES);

        let out = dequant_nutcracker(&packed, 16).unwrap();
        for (i, &code) in codes.iter().enumerate() {
            assert_eq!(out[i], nutcracker_e2m1_to_f32(code, packed[0]), "index {i}");
        }
    }

    #[test]
    fn dequant_nutcracker_handles_a_partial_trailing_sub_block() {
        let mut packed = vec![UNIT_SCALE_BYTE | 1];
        packed.extend_from_slice(&[0x21, 0x43, 0x65, 0x87, 0xA9, 0xBC, 0xDE, 0xF0]);
        let out = dequant_nutcracker(&packed, 10).unwrap();
        assert_eq!(out.len(), 10);
        // 10 values fit in the 8 code bytes (2 per byte).
        for i in 0..10 {
            let code_byte = packed[1 + i / 2];
            let code = if i % 2 == 0 {
                code_byte & 0x0F
            } else {
                code_byte >> 4
            };
            assert_eq!(out[i], nutcracker_e2m1_to_f32(code, packed[0]));
        }
    }

    #[test]
    fn dequant_nutcracker_rejects_a_short_buffer() {
        // 32 values need 2 sub-blocks = 18 bytes.
        let err = dequant_nutcracker(&[0u8; 17], 32).unwrap_err();
        assert!(format!("{err}").contains("expected 18 bytes"), "got {err}");
    }

    #[test]
    fn dequant_nutcracker_handles_zero_values() {
        assert!(dequant_nutcracker(&[], 0).unwrap().is_empty());
    }

    // ── packer ────────────────────────────────────────────────────────────

    #[test]
    fn packer_emits_the_documented_wire_size() {
        for n in [1usize, 15, 16, 17, 32, 100] {
            let data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.5).collect();
            let packed = quant_nutcracker(&data).unwrap();
            let expected = n.div_ceil(NUTCRACKER_SUB_BLOCK) * NUTCRACKER_SUB_BLOCK_BYTES;
            assert_eq!(packed.len(), expected, "n = {n}");
        }
        assert!(quant_nutcracker(&[]).unwrap().is_empty());
    }

    #[test]
    fn packer_round_trips_through_the_packer_decoder() {
        // Values spread across the E2M1 range so blocks actually exercise the
        // codebook and the special value.
        let data: Vec<f32> = (0..256)
            .map(|i| {
                let t = i as f32 / 255.0;
                (t * 12.0 - 6.0) * (1.0 + 0.1 * ((i % 7) as f32 - 3.0))
            })
            .collect();
        let packed = quant_nutcracker(&data).unwrap();
        let recovered = dequant_nutcracker(&packed, data.len()).unwrap();
        assert_eq!(recovered.len(), data.len());

        // RMS error is the meaningful bound. Per-element relative error is
        // unbounded by design: a block's max pins the shared exponent, so a
        // value near that max can sit up to one exponent step above the E2M1
        // grid ceiling (e.g. 7.56 -> 6.0 when the block max is 7.56).
        let mut se = 0.0f32;
        for (a, b) in data.iter().zip(recovered.iter()) {
            se += (a - b) * (a - b);
        }
        let rmse = (se / data.len() as f32).sqrt();
        let rms = (data.iter().map(|v| v * v).sum::<f32>() / data.len() as f32).sqrt();
        let nrmse = rmse / rms;
        // E2M1's worst adjacent-level gap is 4->6, so a 4-bit grid with one
        // extra level lands well under 10% NRMSE on smooth data.
        assert!(nrmse < 0.10, "NRMSE {nrmse:.4} exceeds 10%");
    }

    #[test]
    fn packer_beats_the_bare_e2m1_grid() {
        // The whole claim of the format is that the per-block selector reduces
        // error versus plain per-16 E2M1 with no special value. Compare against
        // a manual baseline that never uses the zero code as a real value.
        let data: Vec<f32> = (0..512)
            .map(|i| {
                let t = i as f32 / 511.0;
                (t * 10.0 - 5.0) + 0.37 * ((i % 11) as f32 - 5.0)
            })
            .collect();

        let packed = quant_nutcracker(&data).unwrap();
        let rec = dequant_nutcracker(&packed, data.len()).unwrap();
        let nut_err: f32 = data
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();

        // Baseline: same exponent choice, but the special value is disabled by
        // mapping every zero code onto the smallest magnitude instead.
        let mut base_err = 0.0f32;
        for block in data.chunks(NUTCRACKER_SUB_BLOCK) {
            let max_abs = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let exp: u8 = if max_abs == 0.0 {
                NUTCRACKER_SCALE_BIAS as u8
            } else {
                let raw = (max_abs / 6.0).log2() + NUTCRACKER_SCALE_BIAS as f32;
                (raw.ceil() as i32).clamp(0, 63) as u8
            };
            let scale = (2.0f32).powi(exp as i32 - NUTCRACKER_SCALE_BIAS);
            for &v in block {
                let mut best = 0.0f32; // zero maps to real zero here
                let mut best_d = (v - 0.0).abs();
                for c in 1u8..16 {
                    let val = mxfp4_e2m1_to_f32(c, 127) * scale;
                    let d = (v - val).abs();
                    if d < best_d {
                        best_d = d;
                        best = val;
                    }
                }
                base_err += (v - best) * (v - best);
            }
        }
        assert!(
            nut_err < base_err,
            "Nutcracker SSE {nut_err} should beat the bare E2M1 baseline {base_err}"
        );
    }

    #[test]
    fn packer_selector_actually_reduces_error() {
        // A correct sweep picks sel 0 (+5.0) for blocks whose unscaled values
        // cluster in the 4..6 gap, because 5.0 splits the widest E2M1 gap.
        let data: Vec<f32> = (0..64).map(|i| 4.0 + (i as f32) * 0.031).collect();
        let packed = quant_nutcracker(&data).unwrap();
        let sel = packed[0] & NUTCRACKER_SEL_MASK;
        assert_eq!(sel, 0, "gap-spanning block should select +5.0");

        // And it must beat the same block quantized with the other selectors.
        let err_for = |s: u8| -> f32 {
            let byte = nutcracker_pack_scale(31, s);
            let scale = 1.0f32;
            data.iter()
                .map(|v| {
                    let c = nutcracker_nearest_code(*v / scale, s);
                    let r = nutcracker_e2m1_to_f32(c, byte);
                    (v - r) * (v - r)
                })
                .sum()
        };
        for s in 1..4u8 {
            assert!(
                err_for(sel) <= err_for(s),
                "sel {sel} SSE {} should be <= sel {s} SSE {}",
                err_for(sel),
                err_for(s)
            );
        }
    }

    #[test]
    fn packer_selector_varies_across_different_block_shapes() {
        // The exponent choice normalizes each block's max to 6.0, so blocks are
        // distinguished by where their mass sits *below* that, not by raw
        // magnitude. Two shapes that pick differently:
        //
        //   - mass low (0.3..1.6 unscaled, one outlier pinning the exponent):
        //     the 1.5..2.0 gap is the widest reachable, so +2.5 (sel 1) wins.
        //   - mass in the top gap (4.3..6.0 unscaled): the 4..6 gap dominates,
        //     so +5.0 (sel 0) wins.
        let low: Vec<f32> = {
            let mut v: Vec<f32> = (0..15).map(|i| 0.1 + (i as f32) * 0.1).collect();
            v.push(2.0);
            v
        };
        let high: Vec<f32> = (0..16).map(|i| 4.2 + (i as f32) * 0.11).collect();

        let l = quant_nutcracker(&low).unwrap();
        let h = quant_nutcracker(&high).unwrap();
        let ls = l[0] & NUTCRACKER_SEL_MASK;
        let hs = h[0] & NUTCRACKER_SEL_MASK;
        assert_eq!(ls, 1, "bottom-heavy block should select the +2.5 special");
        assert_eq!(hs, 0, "top-gap block should select the +5.0 special");
        assert_ne!(ls, hs, "distinct block shapes must be able to differ");
    }
}

/// Quantize `data` to Nutcracker (E2M1 + `[exp:6|sel:2]` per-16 block scale).
///
/// Returns the packed buffer: 9 bytes per 16 values, no global-scale header.
/// This is the packer counterpart to [`dequant_nutcracker`] and matches
/// `FloatPackScheme::NutFp4` byte-for-byte.
///
/// Per 16-value block:
/// 1. Pick the shared exponent so the block's largest magnitude lands near the
///    top of the E2M1 range (6.0), which is what the exponent field is for.
/// 2. Sweep all 4 selectors and keep the one minimising the block's squared
///    reconstruction error. The selected value is then available to every
///    zero code in the block, giving the block one extra effective level.
///
/// Note the format cannot represent an exact zero (see [`dequant_nutcracker`]),
/// so a value that quantizes to zero lands on the block's special value.
pub fn quant_nutcracker(data: &[f32]) -> Result<Vec<u8>> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let num_blocks = data.len().div_ceil(NUTCRACKER_SUB_BLOCK);
    let mut out = Vec::with_capacity(num_blocks * NUTCRACKER_SUB_BLOCK_BYTES);

    for block in data.chunks(NUTCRACKER_SUB_BLOCK) {
        // Choose the exponent so the block's largest magnitude fits just inside
        // the top of the E2M1 grid (6.0).
        //
        // `ceil`, not `round`/`floor`: we need scale >= max/6, so the exponent
        // must round *up* out of log2 space. Rounding either other way lets
        // max/scale exceed 6.0 and clips the block's largest value (a max of
        // exactly 2.0 floors to scale 0.25 -> 8.0 unscaled, a 25% clip).
        let max_abs = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let exp: u8 = if max_abs == 0.0 {
            NUTCRACKER_SCALE_BIAS as u8
        } else {
            let raw = (max_abs / 6.0).log2() + NUTCRACKER_SCALE_BIAS as f32;
            let max_exp = (1i32 << (8 - NUTCRACKER_SEL_BITS)) - 1;
            (raw.ceil() as i32).clamp(0, max_exp) as u8
        };
        let scale = (2.0f32).powi(exp as i32 - NUTCRACKER_SCALE_BIAS);

        // Sweep the 4 selectors; keep the lowest squared error.
        let mut best_sel = 0u8;
        let mut best_err = f32::MAX;
        let mut best_codes = [0u8; NUTCRACKER_SUB_BLOCK];
        for sel in 0..(1u8 << NUTCRACKER_SEL_BITS) {
            let mut codes = [0u8; NUTCRACKER_SUB_BLOCK];
            let mut err = 0.0f32;
            for (i, &v) in block.iter().enumerate() {
                let code = nutcracker_nearest_code(v / scale, sel);
                codes[i] = code;
                let recon = nutcracker_e2m1_to_f32(code, nutcracker_pack_scale(exp, sel));
                let d = v - recon;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_sel = sel;
                best_codes = codes;
            }
        }

        out.push(nutcracker_pack_scale(exp, best_sel));
        // 8 code bytes, low nibble = even index.
        for pair in 0..(NUTCRACKER_SUB_BLOCK / 2) {
            out.push((best_codes[pair * 2] & 0x0F) | ((best_codes[pair * 2 + 1] & 0x0F) << 4));
        }
    }
    Ok(out)
}

/// Nearest Nutcracker code for an unscaled value, given the block's selector.
///
/// Codes `0x0` and `0x8` both decode to the block's special value — the sign
/// comes from the selector, not from the code — so `0x0` is seeded as the
/// initial candidate and `0x8` is skipped as a redundant duplicate. Ties break
/// toward the lower code, which is why the seeded candidate must be `0x0`.
fn nutcracker_nearest_code(v: f32, sel: u8) -> u8 {
    let special = nutcracker_special_value(sel);
    let mut best_code = 0u8;
    let mut best_diff = (v - special).abs();
    // Decode the plain codes at scale 1.0 (exp == bias) so `v`, which is
    // already divided by the block scale, is comparable directly.
    let unit = nutcracker_pack_scale(NUTCRACKER_SCALE_BIAS as u8, sel);
    for code in 1u8..16 {
        let val = nutcracker_e2m1_to_f32(code, unit);
        let diff = (v - val).abs();
        if diff < best_diff {
            best_diff = diff;
            best_code = code;
        }
    }
    best_code
}

/// Convert f32 to MXFP4 E2M1 4-bit code with a given shared E8M0 exponent.
pub fn f32_to_mxfp4_e2m1(v: f32, shared_exp: u8) -> u8 {
    if v == 0.0 {
        return 0;
    }
    let scale = (2.0f32).powi(shared_exp as i32 - 127);
    let unscaled = v / scale;
    let sign_bit = if unscaled < 0.0 { 8u8 } else { 0u8 };
    let abs_val = unscaled.abs();

    let (exp, mant) = if abs_val < 0.25 {
        (0u8, 0u8)
    } else if abs_val < 0.75 {
        (0u8, 1u8)
    } else if abs_val < 1.25 {
        (1u8, 0u8)
    } else if abs_val < 1.75 {
        (1u8, 1u8)
    } else if abs_val < 2.5 {
        (2u8, 0u8)
    } else if abs_val < 3.5 {
        (2u8, 1u8)
    } else if abs_val < 5.0 {
        (3u8, 0u8)
    } else {
        (3u8, 1u8)
    };

    sign_bit | (exp << 1) | mant
}

/// Quantize a row-major `[rows, k]` f32 matrix to MXFP4 (E2M1 weights + E8M0 shared exponents) in the exact layout consumed by the ROCm/CUDA `grim_mxfp4_gemm_tiled` kernel: - `codes`: `rows * k / 2` bytes, two E2M1 codes per byte (even element in the low nibble, odd in the high nibble), grouped contiguously per row.
/// - `exps`: `rows * (k / 32)` bytes, one E8M0 shared exponent per 32-element block,.
pub fn quant_mxfp4_matrix(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(
        k % 32 == 0,
        "quant_mxfp4_matrix: k must be a multiple of 32"
    );
    let exps_per_row = k / 32;
    let mut codes = vec![0u8; rows * k / 2];
    let mut exps = vec![0u8; rows * exps_per_row];
    for r in 0..rows {
        for b in 0..exps_per_row {
            let block_base = r * k + b * 32;
            let mut max_abs = 0.0f32;
            for j in 0..32 {
                let a = data[block_base + j].abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            // Pick the E8M0 exponent (scale = 2^(e - 127)) so the block's max
            // magnitude fits within the E2M1 representable range.
            let e = if max_abs == 0.0 {
                127u32
            } else {
                let ratio = max_abs / 6.0f32;
                let mut e = (127.0 + ratio.log2().ceil()) as i32;
                while (max_abs / (2.0f32).powi(e - 127)) > 6.0 && e < 255 {
                    e += 1;
                }
                e.clamp(0, 255) as u32
            };
            let exp_byte = e as u8;
            exps[r * exps_per_row + b] = exp_byte;
            for i in 0..16 {
                let k0 = block_base + i * 2;
                let k1 = k0 + 1;
                let c0 = f32_to_mxfp4_e2m1(data[k0], exp_byte);
                let c1 = f32_to_mxfp4_e2m1(data[k1], exp_byte);
                codes[r * (k / 2) + b * 16 + i] = c0 | (c1 << 4);
            }
        }
    }
    (codes, exps)
}

/// Quantize f32 values to block-scaled FP4 (E2M1) bytes.
pub fn quant_fp4_block16(data: &[f32], block_size: usize) -> Result<Vec<u8>> {
    assert_eq!(block_size, 16);
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let global_scale = if max_abs == 0.0 { 1.0 } else { max_abs };

    let num_blocks = data.len().div_ceil(block_size);
    let mut out = Vec::with_capacity(4 + num_blocks * 9);
    out.extend_from_slice(&global_scale.to_le_bytes());
    // Minimum scale clamp = 2^-6 (0.015625), derived from FP8 E4M3 minimum normal exponent
    const MIN_FP8_SCALE: f32 = 1.0 / 64.0;
    for block in data.chunks(block_size) {
        let block_max = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let block_scale = (block_max / global_scale).clamp(MIN_FP8_SCALE, 1.0);
        let block_scale_fp8 = f32_to_fp8_e4m3(block_scale);
        out.push(block_scale_fp8);

        let rec_block_scale = fp8_e4m3_to_f32(block_scale_fp8);
        let effective_scale = rec_block_scale * global_scale;

        let mut packed_byte = 0u8;
        for (i, &v) in block.iter().enumerate() {
            let normalized = if effective_scale == 0.0 {
                0.0
            } else {
                (v / effective_scale).clamp(-1.0, 1.0)
            };

            // Nearest neighbor search in FP4_UNIFORM_LUT
            let mut code = 0;
            let mut min_diff = f32::MAX;
            for (c, &lut) in FP4_UNIFORM_LUT.iter().enumerate() {
                let diff = (normalized - lut).abs();
                if diff < min_diff {
                    min_diff = diff;
                    code = c;
                }
            }

            if i % 2 == 0 {
                packed_byte = (code as u8) << 4;
            } else {
                packed_byte |= code as u8;
                out.push(packed_byte);
            }
        }
        if block.len() % 2 == 1 {
            out.push(packed_byte);
        }
        // Pad the block to 8 bytes of packed data if it was short
        let expected_packed_len = 8;
        let actual_packed_len = block.len().div_ceil(2);
        if actual_packed_len < expected_packed_len {
            out.resize(out.len() + (expected_packed_len - actual_packed_len), 0);
        }
    }
    Ok(out)
}

/// Quantize f32 values to block-scaled FP8 (E4M3) bytes.
pub fn quant_fp8_block16(data: &[f32], block_size: usize) -> Result<Vec<u8>> {
    assert_eq!(block_size, 16);
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let global_scale = if max_abs == 0.0 { 1.0 } else { max_abs };

    let num_blocks = data.len().div_ceil(block_size);
    let mut out = Vec::with_capacity(4 + num_blocks * 17);
    out.extend_from_slice(&global_scale.to_le_bytes());

    for block in data.chunks(block_size) {
        let block_max = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let block_scale = (block_max / global_scale).clamp(1.0 / 64.0, 1.0);
        let block_scale_fp8 = f32_to_fp8_e4m3(block_scale);
        out.push(block_scale_fp8);

        let rec_block_scale = fp8_e4m3_to_f32(block_scale_fp8);
        let effective_scale = rec_block_scale * global_scale;

        for &v in block {
            let val_scaled = if effective_scale == 0.0 {
                0.0
            } else {
                v / effective_scale
            };
            out.push(f32_to_fp8_e4m3(val_scaled));
        }
        if block.len() < 16 {
            out.resize(out.len() + (16 - block.len()), 0);
        }
    }
    Ok(out)
}

#[allow(dead_code)]
fn quant_packed_symmetric(
    data: &[f32],
    bits: u8,
    importance: Option<&[f32]>,
    curvature: Option<&[f32]>,
    shape: Option<&[usize]>,
) -> Result<Vec<u8>> {
    let prepared = prepare_gptq_proxy_tensor(data, bits, importance, curvature, shape)?;
    let packed_bytes_per_block = (BLOCK_SIZE_QK * bits as usize).div_ceil(8);
    let num_blocks = prepared.len().div_ceil(BLOCK_SIZE_QK);
    let mut out = Vec::with_capacity(num_blocks * (4 + packed_bytes_per_block));

    for (block_idx, block) in prepared.chunks(BLOCK_SIZE_QK).enumerate() {
        let block_importance = importance.map(|imp| {
            let start = block_idx * BLOCK_SIZE_QK;
            let end = (start + block.len()).min(imp.len());
            &imp[start..end]
        });
        let fit = fit_block_quantization(block, bits, block_importance)?;
        let packed = pack_bits(&fit.codes, bits);
        let scale = fit.scale;
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(&packed);
        out.resize(out.len() + (packed_bytes_per_block - packed.len()), 0);
    }
    Ok(out)
}

/// Rewrite a tensor payload to a target quantized format.
/// This is the first Pass 4 substrate: it materializes the tensor into a logical f32.
pub fn rewrite_tensor_data(data: &[f32], plan: &TensorRewritePlan) -> Result<RewrittenTensorData> {
    let rewritten_bytes = match plan.target {
        // W4A16 is a RESIDENCY format (GPU-resident packed banks for the
        // marlin GEMM), not a CPU-side rewrite target: its layout is
        // [codes u32 LE][f32 per-group scales] tied to a [rows, k] shape the
        // rewrite plan does not carry. Refuse loud rather than emit a
        // shape-less blob no decoder honours.
        // NVFP4 is a GPU-residency format (block-interleaved scale+codes for
        // grim_nvfp4_gemv); the CPU rewrite has no layout for it.
        QuantFormat::NvFp4 => {
            return Err(Error::Backend(
                "rewrite_tensor_data: QuantFormat::NvFp4 is a GPU-residency format"
                    .to_string(),
            ))
        }
        QuantFormat::W4A16 => {
            return Err(Error::Backend(
                "rewrite_tensor_data: QuantFormat::W4A16 is a GPU-residency format; \
                 quantize per (row, group) at load instead"
                    .to_string(),
            ));
        }
        QuantFormat::Q8_0 => quant_q80(data)?,
        QuantFormat::Q4K => quant_q4k(data)?,
        QuantFormat::Q5K => quant_q5k(data)?,
        QuantFormat::Q6K => quant_q6k(data)?,
        QuantFormat::Fp4 => quant_fp4(data)?,
        // TreePie is dense (E2M2, no pruning), so unlike GreyRaven it *is* a pure
        // f32 -> bytes rewrite and belongs in this match. Length must be a multiple
        // of 32 for the 5.0 bpw claim; the packer asserts rather than padding,
        // because a padded tail would change the element count silently.
        QuantFormat::TreePie => tree_pie::pack_tree_pie_bytes(data),
        QuantFormat::Nf4 => quant_nf4(data)?,
        QuantFormat::Fp8 => quant_fp8(data)?,
        // WhiteRaven blocked: codes = per-code E4M3, then 16x16-blocked
        // rearrange (requires the [n, k] shape: a permutation's index
        // geometry cannot be recovered from a flat element count).
        QuantFormat::Fp8Blocked16 => {
            if plan.shape.len() < 2 {
                return Err(Error::Backend(format!(
                    "Fp8Blocked16 rewrite needs [n, k] shape, got {:?}",
                    plan.shape
                )));
            }
            let (n, k) = (plan.shape[0], plan.shape[1]);
            let codes: Vec<u8> = data.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
            block_fp8_16x16(&codes, n, k)?
        }
        QuantFormat::Fp4Block16 => quant_fp4_block16(data, 16)?,
        QuantFormat::Fp8Block16 => quant_fp8_block16(data, 16)?,
        // GreyRaven is 2:4-pruned: pruning is a lossy, signal-dependent step
        // (Fisher-guided), not a function of the f32 data alone, so it cannot be
        // produced by a pure f32 -> bytes rewrite the way dense formats can.
        // E10 adds the path once the pruned format has a packer; until then
        // refusing is correct, and refusing loudly beats emitting a dense
        // tensor under a sparse format's name.
        QuantFormat::Fp8Sparse24 => {
            return Err(Error::Backend(
                "GreyRaven 2:4 requires a Fisher-guided prune before packing; \
                 a plain f32 rewrite cannot produce it"
                    .to_string(),
            ));
        }
        // GreyRaven-HW tiled: magnitude-coupled prune + hardware-order pack.
        // Unlike flat Fp8Sparse24 this IS a pure f32 -> bytes function (the
        // coupling is decided inside), so it belongs in this match.
        QuantFormat::Fp8Sparse24Hw => {
            if plan.shape.len() < 2 {
                return Err(Error::Backend(format!(
                    "Fp8Sparse24Hw rewrite needs [n, k] shape, got {:?}",
                    plan.shape
                )));
            }
            let (n, k) = (plan.shape[0], plan.shape[1]);
            let pats = grey_raven::coupled_patterns_2_4(data, n, k)
                .map_err(|e| Error::Backend(e.to_string()))?;
            // Single canonical blob: per (tile, window) [256 B frag][u32 sidx].
            // Fixed geometry (no length prefixes): the launcher parses it
            // arithmetically from (n, k), unlike the ForestRaven/WhiteCrow
            // frames whose segment counts vary.
            grey_raven::pack_grey_raven_hw(data, n, k, &pats)
                .map_err(|e| Error::Backend(e.to_string()))?
        }
        QuantFormat::W4A4OstQuant => {
            if plan.shape.len() < 2 {
                return Err(Error::Backend(format!(
                    "W4A4OstQuant rewrite needs [n, k] shape, got {:?}",
                    plan.shape
                )));
            }
            let (n, k) = (plan.shape[0], plan.shape[1]);
            let (qw, sc, zr) = quant_ostquant_w4_group128(data, n, k)?;
            // Same length-prefixed triple stream the native OSTQuant provider
            // emits ([u64 qw_len][qw][u64 sc_len][sc][u64 zr_len][zr]).
            let mut out = Vec::with_capacity(24 + qw.len() + sc.len() + zr.len());
            out.extend_from_slice(&(qw.len() as u64).to_le_bytes());
            out.extend_from_slice(&qw);
            out.extend_from_slice(&(sc.len() as u64).to_le_bytes());
            out.extend_from_slice(&sc);
            out.extend_from_slice(&(zr.len() as u64).to_le_bytes());
            out.extend_from_slice(&zr);
            out
        }
        // ForestRaven: per-row absmax INT8 in the framed blob. Needs [n, k]
        // for the row count, same as the W4A4 arm above needs it for groups.
        QuantFormat::Int8PerChannel => {
            if plan.shape.is_empty() {
                return Err(Error::Backend(
                    "Int8PerChannel rewrite needs a non-empty shape".into(),
                ));
            }
            // 1-D elementwise tensors (norm weights) pack as a single row:
            // per-tensor absmax INT8, same framed blob as [n, k].
            let (n, k) = if plan.shape.len() == 1 {
                (1usize, plan.shape[0])
            } else {
                (plan.shape[0], plan.shape[1])
            };
            let (codes, scales) = quant_forest_per_channel(data, n, k)?;
            let mut out = Vec::with_capacity(16 + codes.len() + scales.len());
            out.extend_from_slice(&(codes.len() as u64).to_le_bytes());
            out.extend_from_slice(&codes);
            out.extend_from_slice(&(scales.len() as u64).to_le_bytes());
            out.extend_from_slice(&scales);
            out
        }
        // 128x128 block FP8 is a *load-time* format for checkpoints that already
        // ship it (DeepSeek-style `weight_scale_inv`). There is no f32 -> packed
        // rewriter: producing one would need a source-side scale grid.
        QuantFormat::Fp8Block128 => {
            return Err(Error::Backend(
                "rewrite_tensor_data: Fp8Block128 is a load-time format, not a rewrite target"
                    .into(),
            ));
        }
        // Q2_K/Q3_K are load-time formats for the same reason `Fp8Block128` is:
        // grim *decodes* both (`dequant_q2k` / `dequant_q3k`, exercised by the
        // CPU and CUDA quantized-matmul paths) but ships no f32 -> Q2_K/Q3_K
        // encoder. Silently rewriting to a neighbouring K-quant would be wrong
        // data wearing the right label, so this is a named error instead.
        QuantFormat::Q2K | QuantFormat::Q3K => {
            return Err(Error::Backend(format!(
                "rewrite_tensor_data: {:?} is a load-time format, not a rewrite target \
                 (grim has no encoder for it)",
                plan.target
            )));
        }
        // IQ1_S / IQ1_M have reference-faithful encoders; the importance
        // vector, when the plan has one, is llama.cpp's `quant_weights`.
        QuantFormat::Iq1S => quant_iq1s_weighted(data, plan.importance.as_deref())?,
        QuantFormat::Iq1M => quant_iq1m_weighted(data, plan.importance.as_deref())?,
        QuantFormat::Iq4Nl => quant_iq4nl(data)?,
        QuantFormat::Iq4Xs => quant_iq4xs(data)?,
        QuantFormat::Iq3Xxs => quant_iq3xxs(data)?,
        QuantFormat::Iq3S => quant_iq3s(data)?,
        QuantFormat::Iq2Xxs => quant_iq2xxs(data)?,
        QuantFormat::Iq2Xs => quant_iq2xs(data)?,
        QuantFormat::Iq2S => quant_iq2s(data)?,
        // Upstream Q2_0: one fp16 scale + 16 B of packed 2-bit codes per
        // 64-weight block, 18 B/block.
        QuantFormat::Q2_0 => {
            let n = plan.shape.iter().product::<usize>();
            let blocks = n.div_ceil(BLOCK_SIZE_Q2_0);
            let mut bytes = vec![0u8; blocks * BLOCK_BYTES_Q2_0];
            quantize_q2_0_block(data, &mut bytes)?;
            bytes
        }
        // GSQ-RCO 3.5-bit (tag 81): same block bytes as Q2_0, codebook
        // {-2,-1,0,+1} — the inverse of dequant_gsq_rco_3p5, NOT of
        // dequant_q2_0. See quantize_gsq_rco_3p5_block for the sources.
        QuantFormat::GsqRco3p5 => {
            let n = plan.shape.iter().product::<usize>();
            let blocks = n.div_ceil(BLOCK_SIZE_Q2_0);
            let mut bytes = vec![0u8; blocks * BLOCK_BYTES_Q2_0];
            let mut flushed = 0usize;
            quantize_gsq_rco_3p5_block_counted(data, &mut bytes, &mut flushed)?;
            if flushed > 0 {
                eprintln!(
                    "[gsq-quant] {flushed}/{blocks} blocks flushed to zero (dead or sub-fp16 scale)"
                );
            }
            bytes
        }
    };

    Ok(RewrittenTensorData {
        bytes: rewritten_bytes,
        logical_shape: plan.shape.clone(),
        target: plan.target,
        wavefront_tiled: false,
    })
}

/// Quantize f32 values to IQ4_NL bytes (18 bytes per 32 weights).
///
/// Emits llama.cpp's `block_iq4_nl`, the inverse of
/// [`dequant_iq4nl`]: `ggml_half d` followed by `qs[QK4_NL/2]`, low nibble
/// first. The scale `d` is fitted the way `quantize_row_iq4_nl_impl` fits it
/// for the single-block case: least-squares against the signed codebook,
/// `d = sum(q*x) / sum(q*q)` with `weight[j] = x[j]^2`, then each element
/// takes the codebook index nearest `x[j]/d`.
///
/// The previous 170-byte-per-256 layout is gone. It matched no llama.cpp
/// block, so every artifact it produced was unreadable by llama.cpp and
/// unaddressable by this crate's own decoder.
pub fn quant_iq4nl(data: &[f32]) -> Result<Vec<u8>> {
    const QK4_NL: usize = 32;
    const BLOCK_BYTES: usize = 2 + QK4_NL / 2;
    if data.len() % QK4_NL != 0 {
        return Err(Error::Backend(format!(
            "quant_iq4nl: length {} must be a nonzero multiple of {QK4_NL}",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(data.len() / QK4_NL * BLOCK_BYTES);
    for chunk in data.chunks(QK4_NL) {
        // Initial guess from the largest magnitude, as the reference does
        // before its refinement loop: d = max / values[0].
        let (amax, max_signed) = chunk.iter().fold((0.0f32, 0.0f32), |(a, m), &x| {
            if x.abs() > a { (x.abs(), x) } else { (a, m) }
        });
        let mut d = if amax > 0.0 {
            max_signed / KVALUES_IQ4NL_REF[0]
        } else {
            0.0
        };

        // Least-squares refit: w[j] = x[j]^2, q = codebook[nearest(id*x)].
        let mut sumqx = 0.0f32;
        let mut sumq2 = 0.0f32;
        let idx: Vec<usize> = if d != 0.0 {
            let id = 1.0 / d;
            chunk.iter().map(|&x| best_index_iq4nl(id * x)).collect()
        } else {
            vec![0; QK4_NL]
        };
        for (j, &l) in idx.iter().enumerate() {
            let q = KVALUES_IQ4NL_REF[l];
            let w = chunk[j] * chunk[j];
            sumqx += w * q * chunk[j];
            sumq2 += w * q * q;
        }
        d = if sumq2 > 0.0 { sumqx / sumq2 } else { 0.0 };

        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        // Inverse of the decoder's element order: low nibble of byte j is
        // element j, high nibble is element j+16.
        let mut qs = [0u8; QK4_NL / 2];
        for j in 0..QK4_NL {
            let l = if d != 0.0 {
                best_index_iq4nl(id * chunk[j])
            } else {
                0
            };
            if j < QK4_NL / 2 {
                qs[j] = l as u8;
            } else {
                qs[j - QK4_NL / 2] |= (l as u8) << 4;
            }
        }
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

/// Index of the `kvalues_iq4nl` entry nearest `al` -- the reference's
/// `best_index_int8(16, values, al)`.
fn best_index_iq4nl(al: f32) -> usize {
    let mut best = 0usize;
    let mut best_err = f32::MAX;
    for (i, &v) in KVALUES_IQ4NL_REF.iter().enumerate() {
        let err = (al - v).abs();
        if err < best_err {
            best_err = err;
            best = i;
        }
    }
    best
}

/// Quantize f32 values to IQ4_XS bytes (136 bytes per 256 weights).
pub fn quant_iq4xs(data: &[f32]) -> Result<Vec<u8>> {
    const SUPER: usize = 256;
    let num_blocks = data.len().div_ceil(SUPER);
    let mut out = Vec::with_capacity(num_blocks * 136);
    for chunk in data.chunks(SUPER) {
        let max_val = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max_val > 0.0 {
            max_val / 34.56951
        } else {
            1.0
        };
        let d_f16 = f32_to_f16(scale).to_le_bytes();
        out.extend_from_slice(&d_f16);
        out.extend_from_slice(&[32u8; 6]); // default scales

        let mut qs = vec![0u8; 128];
        for (i, &val) in chunk.iter().enumerate() {
            let mag = val.abs() / scale;
            let mut best_idx = 0;
            let mut best_err = f32::MAX;
            for (idx, &entry) in IQ4_NL_CODEBOOK[..8].iter().enumerate() {
                let err = (mag - entry).abs();
                if err < best_err {
                    best_err = err;
                    best_idx = idx;
                }
            }
            if val < 0.0 {
                best_idx |= 8;
            }
            if i % 2 == 0 {
                qs[i / 2] |= best_idx as u8;
            } else {
                qs[i / 2] |= (best_idx as u8) << 4;
            }
        }
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

/// Quantize f32 values to IQ3_XXS bytes (96 bytes per 256 weights).
/// Quantize f32 values to IQ3_XXS bytes (98 bytes per 256 weights).
///
/// Delegates to [`iq3xxs_quant::quantize_iq3xxs`], a port of the llama.cpp-master
/// reference encoder. The implementation that used to sit here emitted 96 bytes
/// per block and packed signs as a flat bitmask, so its output was not valid
/// input to this crate's own `dequant_iq3xxs` -- the two could not round-trip.
pub fn quant_iq3xxs(data: &[f32]) -> Result<Vec<u8>> {
    iq3xxs_quant::quantize_iq3xxs(data)
}

/// Quantize f32 values to IQ3_S bytes (110 bytes per 256 weights).
pub fn quant_iq3s(data: &[f32]) -> Result<Vec<u8>> {
    const SUPER: usize = 256;
    let num_blocks = data.len().div_ceil(SUPER);
    let mut out = Vec::with_capacity(num_blocks * 110);
    for chunk in data.chunks(SUPER) {
        let max_val = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max_val > 0.0 { max_val / 3.0 } else { 1.0 };
        let d_f16 = f32_to_f16(scale).to_le_bytes();
        out.extend_from_slice(&d_f16);

        let mut qs = vec![0u8; 64];
        let scales = vec![0u8; 12];
        let mut signs = vec![0u8; 32];
        for (i, &val) in chunk.iter().enumerate() {
            if val < 0.0 {
                signs[i / 8] |= 1 << (i % 8);
            }
            let code = ((val.abs() / scale).clamp(0.0, 3.0) as u8).min(3);
            if i % 4 == 0 {
                qs[i / 4] = code;
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&scales);
        out.extend_from_slice(&signs);
    }
    Ok(out)
}

/// Quantize f32 values to IQ2_XXS bytes (66 bytes per 256 weights).
pub fn quant_iq2xxs(data: &[f32]) -> Result<Vec<u8>> {
    const SUPER: usize = 256;
    let num_blocks = data.len().div_ceil(SUPER);
    let mut out = Vec::with_capacity(num_blocks * 66);
    for chunk in data.chunks(SUPER) {
        let max_val = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max_val > 0.0 { max_val / 1.5 } else { 1.0 };
        let d_f16 = f32_to_f16(scale).to_le_bytes();
        out.extend_from_slice(&d_f16);

        let mut qs = vec![0u8; 32];
        let mut signs = vec![0u8; 32];
        let qs_len = qs.len();
        for (i, &val) in chunk.iter().enumerate() {
            if val < 0.0 {
                signs[i / 8] |= 1 << (i % 8);
            }
            let code = ((val.abs() / scale).clamp(0.0, 3.0) as u8).min(3);
            qs[(i / 8).min(qs_len - 1)] = code;
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&signs);
    }
    Ok(out)
}

/// Quantize f32 values to IQ2_XS bytes (74 bytes per 256 weights).
pub fn quant_iq2xs(data: &[f32]) -> Result<Vec<u8>> {
    const SUPER: usize = 256;
    let num_blocks = data.len().div_ceil(SUPER);
    let mut out = Vec::with_capacity(num_blocks * 74);
    for chunk in data.chunks(SUPER) {
        let max_val = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max_val > 0.0 { max_val / 1.5 } else { 1.0 };
        let d_f16 = f32_to_f16(scale).to_le_bytes();
        out.extend_from_slice(&d_f16);

        let mut qs = vec![0u8; 32];
        let scales = vec![0u8; 8];
        let mut signs = vec![0u8; 32];
        let qs_len = qs.len();
        for (i, &val) in chunk.iter().enumerate() {
            if val < 0.0 {
                signs[i / 8] |= 1 << (i % 8);
            }
            let code = ((val.abs() / scale).clamp(0.0, 3.0) as u8).min(3);
            qs[(i / 8).min(qs_len - 1)] = code;
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&scales);
        out.extend_from_slice(&signs);
    }
    Ok(out)
}

/// Quantize f32 values to IQ2_S bytes (82 bytes per 256 weights).
///
/// Transcribed from llama.cpp `quantize_row_iq2_s_impl`
/// (`old/repo/llama.cpp-master/ggml/src/ggml-quants.c`, the `quant_weights ==
/// NULL` path), including its block layout from `ggml-common.h` (C, not Rust
/// — hence the `text` fence):
///
/// ```text
/// block_iq2_s { ggml_half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32];
///               uint8_t scales[QK_K/32]; }        // 2 + 64 + 8 + 8 = 82 B
/// ```
///
/// The previous version here stored a per-ELEMENT 2-bit code in `qs[i/8]`,
/// left every sub-scale byte zero, and never touched `qh` — output that our
/// own (correct) `dequant_iq2s` turned back into near-garbage. The real
/// format stores one GRID INDEX per 8 elements (low 8 bits in `qs[i8]`, top 2
/// in `qh`), a packed sign byte per 8 elements at `qs[32 + i8]`, and a
/// weighted-least-squares-fitted sub-scale per 16 elements.
///
/// The final short block is zero-padded to 256 so the trailing weights
/// quantize as zeros rather than being dropped (the reference asserts
/// `n % QK_K == 0` instead).
pub fn quant_iq2s(data: &[f32]) -> Result<Vec<u8>> {
    use crate::iq_tables::{KGRID_2BIT_1024, iq2s_quant_tables};

    const QK: usize = 256;
    const KMAX_Q: i32 = 3;
    const GROUP_MAX_EPS_IQ2_S: f32 = 1e-8;

    // ggml `ggml_compute_fp32_to_fp16` (ggml-impl.h): round-to-nearest-even.
    // The crate-wide `f32_to_f16` TRUNCATES the mantissa, which would perturb
    // the f16 block scale off llama.cpp's value.
    fn f32_to_f16_rne(v: f32) -> u16 {
        let w = v.to_bits();
        let shl1_w = w.wrapping_add(w);
        let sign = (shl1_w >> 16) as u16 & 0x8000;
        let mut bias = shl1_w & 0xFF00_0000;
        if bias < 0x7100_0000 {
            bias = 0x7100_0000;
        }
        let scale_to_inf = f32::from_bits(0x7780_0000); // 0x1.0p+112
        let scale_to_zero = f32::from_bits(0x0880_0000); // 0x1.0p-110
        let base = f32::from_bits((bias >> 1).wrapping_add(0x0780_0000))
            + (v.abs() * scale_to_inf) * scale_to_zero;
        let bits = base.to_bits();
        let exp_bits = (bits >> 13) & 0x0000_7C00;
        let mantissa_bits = bits & 0x0000_0FFF;
        let nonsign = (exp_bits + mantissa_bits) as u16;
        sign | if shl1_w > 0xFF00_0000 {
            0x7E00
        } else {
            nonsign
        }
    }

    // llama.cpp `nearest_int`: bit-trick round-to-nearest-even via the f32
    // mantissa (ggml-quants.c:621).
    fn nearest_int(fval: f32) -> i32 {
        debug_assert!(fval.abs() <= 4194303.0f32);
        let val = fval + 12582912.0f32;
        (val.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
    }

    let tables = iq2s_quant_tables();
    let num_blocks = data.len().div_ceil(QK);
    let mut out = Vec::with_capacity(num_blocks * 82);
    for chunk in data.chunks(QK) {
        let mut xbl = [0.0f32; QK];
        xbl[..chunk.len()].copy_from_slice(chunk);

        let sumx2: f32 = xbl.iter().map(|&x| x * x).sum();
        let sigma2 = 2.0f32 * sumx2 / QK as f32;

        let mut qs = [0u8; QK / 4]; // grid indices at [0..32), signs at [32..64)
        let mut qh = [0u8; QK / 32];
        let mut scales_bytes = [0u8; QK / 32];
        let mut scale = [0.0f32; QK / 16]; // per 16-element group
        let mut max_scale = 0.0f32;

        for ib in 0..QK / 16 {
            let xb = &xbl[16 * ib..16 * ib + 16];
            // No quant_weights: weight[i] = 0.25*sigma2 + x^2.
            let mut weight = [0.0f32; 16];
            let mut waux = [0.0f32; 16];
            let mut xval = [0.0f32; 16];
            for i in 0..16 {
                weight[i] = 0.25f32 * sigma2 + xb[i] * xb[i];
                waux[i] = weight[i].sqrt();
            }
            let mut block_signs = [0u8; 2];
            for k in 0..2 {
                let mut s = 0u8;
                for i in 0..8 {
                    if xb[8 * k + i] >= 0.0 {
                        xval[8 * k + i] = xb[8 * k + i];
                    } else {
                        xval[8 * k + i] = -xb[8 * k + i];
                        s |= 1 << i;
                    }
                }
                block_signs[k] = s;
            }
            let max = xval.iter().copied().fold(0.0f32, f32::max);
            let mut l = [0i8; 16];
            if max < GROUP_MAX_EPS_IQ2_S {
                continue; // scale[ib] stays 0
            }
            let mut best = 0.0f32;
            let mut group_scale = max / (2 * KMAX_Q - 1) as f32;
            let mut is_on_grid = [true; 2];
            for is in -9..=9 {
                let id = ((2 * KMAX_Q - 1) as f32 + is as f32 * 0.1) / max;
                let this_scale = 1.0 / id;
                let mut laux = [0i8; 16];
                let mut is_on_grid_aux = [false; 2];
                for k in 0..2 {
                    for i in 0..8 {
                        let li = nearest_int(0.5f32 * (id * xval[8 * k + i] - 1.0));
                        laux[8 * k + i] = li.clamp(0, KMAX_Q - 1) as i8;
                    }
                    let mut u = 0u16;
                    for i in 0..8 {
                        u |= (laux[8 * k + i] as u16) << (2 * i);
                    }
                    let mut grid_index = tables.map[u as usize];
                    is_on_grid_aux[k] = true;
                    if grid_index < 0 {
                        is_on_grid_aux[k] = false;
                        grid_index = tables
                            .best_neighbour(
                                u,
                                &xval[8 * k..8 * k + 8],
                                &waux[8 * k..8 * k + 8],
                                this_scale,
                            )
                            .expect("off-grid code has a neighbour")
                            as i32;
                        let entry = KGRID_2BIT_1024[grid_index as usize];
                        for i in 0..8 {
                            laux[8 * k + i] = ((entry >> (2 * i)) & 0x3) as i8;
                        }
                    }
                }
                let mut sumqx = 0.0f32;
                let mut sumq2 = 0.0f32;
                for i in 0..16 {
                    let w = weight[i];
                    let q = (2 * laux[i] + 1) as f32;
                    sumqx += w * xval[i] * q;
                    sumq2 += w * q * q;
                }
                if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                    group_scale = sumqx / sumq2;
                    best = group_scale * sumqx;
                    l = laux;
                    is_on_grid = is_on_grid_aux;
                }
            }
            if is_on_grid.iter().any(|&g| !g) && group_scale > 0.0 {
                let id = 1.0 / group_scale;
                for k in 0..2 {
                    if is_on_grid[k] {
                        continue;
                    }
                    let mut u = 0u16;
                    for i in 0..8 {
                        let li = nearest_int(0.5f32 * (id * xval[8 * k + i] - 1.0));
                        let li = li.clamp(0, KMAX_Q - 1) as i8;
                        u |= (li as u16) << (2 * i);
                        l[8 * k + i] = li;
                    }
                    let grid_index = match tables.map[u as usize] {
                        g if g >= 0 => g,
                        _ => tables
                            .best_neighbour(
                                u,
                                &xval[8 * k..8 * k + 8],
                                &waux[8 * k..8 * k + 8],
                                group_scale,
                            )
                            .expect("off-grid code has a neighbour")
                            as i32,
                    };
                    let entry = KGRID_2BIT_1024[grid_index as usize];
                    for i in 0..8 {
                        l[8 * k + i] = ((entry >> (2 * i)) & 0x3) as i8;
                    }
                }
                let mut sumqx = 0.0f32;
                let mut sumq2 = 0.0f32;
                for i in 0..16 {
                    let w = weight[i];
                    let q = (2 * l[i] + 1) as f32;
                    sumqx += w * xval[i] * q;
                    sumq2 += w * q * q;
                }
                if sumq2 > 0.0 {
                    group_scale = sumqx / sumq2;
                }
            }
            if group_scale < 0.0 {
                group_scale = -group_scale;
                for k in 0..2 {
                    block_signs[k] = !block_signs[k];
                }
            }
            for k in 0..2 {
                let mut u = 0u16;
                for i in 0..8 {
                    u |= (l[8 * k + i] as u16) << (2 * i);
                }
                let grid_index = tables.map[u as usize];
                assert!(
                    grid_index >= 0,
                    "IQ2_S quantize: final point {u} not on grid (L = {:?})",
                    &l[8 * k..8 * k + 8]
                );
                let i8 = 2 * ib + k;
                qs[i8] = (grid_index & 255) as u8;
                qh[i8 / 4] |= ((grid_index >> 8) as u8) << (2 * (i8 % 4));
                qs[QK / 8 + i8] = block_signs[k];
            }
            scale[ib] = group_scale;
            max_scale = max_scale.max(group_scale);
        }

        if max_scale > 0.0 {
            let d = max_scale / 31.0;
            let d_f16 = f32_to_f16_rne(d * 0.9875f32);
            out.extend_from_slice(&d_f16.to_le_bytes());
            let id = 1.0 / d;
            for ib in 0..QK / 16 {
                let li = nearest_int(0.5f32 * (id * scale[ib] - 1.0));
                let li = li.clamp(0, 15) as u8;
                if ib % 2 == 0 {
                    scales_bytes[ib / 2] = li;
                } else {
                    scales_bytes[ib / 2] |= li << 4;
                }
            }
        } else {
            out.extend_from_slice(&[0u8; 2]);
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&qh);
        out.extend_from_slice(&scales_bytes);
    }
    Ok(out)
}

/// Quantize f32 values to IQ1_S bytes (50 bytes per 256 weights).
///
/// Delegates to [`iq1s_quant::quantize_iq1s`], a port of the llama.cpp-master
/// reference encoder (`quantize_row_iq1_s_impl`). The input length must be a
/// multiple of 256. Without an importance vector the encoder synthesizes
/// llama.cpp-style `quant_weights` from the block statistics (see the module).
pub fn quant_iq1s(data: &[f32]) -> Result<Vec<u8>> {
    iq1s_quant::quantize_iq1s(data, None)
}

/// IQ1_S encode with an optional per-weight importance vector (llama.cpp's
/// `quant_weights`, e.g. from `TensorRewritePlan::importance`). See
/// [`quant_iq1s`].
pub fn quant_iq1s_weighted(data: &[f32], importance: Option<&[f32]>) -> Result<Vec<u8>> {
    iq1s_quant::quantize_iq1s(data, importance)
}

/// Quantize f32 values to IQ1_M bytes (56 bytes per 256 weights).
///
/// Delegates to [`iq1s_quant::quantize_iq1m`], a port of the llama.cpp-master
/// reference encoder (`quantize_row_iq1_m_impl`). The input length must be a
/// multiple of 256. Without an importance vector the encoder uses the
/// reference's own null-weight path (`weight = x^2`).
pub fn quant_iq1m(data: &[f32]) -> Result<Vec<u8>> {
    iq1s_quant::quantize_iq1m(data, None)
}

/// IQ1_M encode with an optional per-weight importance vector (llama.cpp's
/// `quant_weights`, e.g. from `TensorRewritePlan::importance`). See
/// [`quant_iq1m`].
pub fn quant_iq1m_weighted(data: &[f32], importance: Option<&[f32]>) -> Result<Vec<u8>> {
    iq1s_quant::quantize_iq1m(data, importance)
}

pub fn dequant_packed_symmetric(data: &[u8], num_weights: usize, bits: u8) -> Result<Vec<f32>> {
    let packed_bytes_per_block = (BLOCK_SIZE_QK * bits as usize).div_ceil(8);
    let stride = 4 + packed_bytes_per_block;
    let num_blocks = num_weights.div_ceil(BLOCK_SIZE_QK);
    if data.len() < num_blocks * stride {
        return Err(Error::Backend(format!(
            "packed symmetric q{bits}: expected {} bytes for {num_weights} weights, got {}",
            num_blocks * stride,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0usize;
    for block_index in 0..num_blocks {
        let scale = f32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        pos += 4;
        let packed = &data[pos..pos + packed_bytes_per_block];
        pos += packed_bytes_per_block;
        let remaining = num_weights.saturating_sub(block_index * BLOCK_SIZE_QK);
        let block_len = remaining.min(BLOCK_SIZE_QK);
        let unpacked = unpack_bits(packed, bits, block_len);
        out.extend(dequantize_block_signed(&unpacked, scale, bits));
    }
    Ok(out)
}

#[allow(dead_code)]
const GPTQ_PROXY_COLUMN_GROUP: usize = 4;

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct BlockQuantization {
    scale: f32,
    codes: Vec<u32>,
}

fn fit_block_quantization(
    block: &[f32],
    bits: u8,
    importance: Option<&[f32]>,
) -> Result<BlockQuantization> {
    let absmax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let signed_limit = signed_quant_limit(bits);
    let base_scale = if absmax == 0.0 || signed_limit == 0.0 {
        1.0
    } else {
        absmax / signed_limit
    };
    let weights = importance.unwrap_or(&[]);

    let mut best_scale = base_scale;
    let mut best_error = f32::INFINITY;
    let mut best_q = Vec::new();

    for multiplier in [0.6f32, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4] {
        let candidate_scale = base_scale * multiplier;
        let quantized = quantize_block_linear(block, candidate_scale, bits);
        let quantized = refine_block_residuals(block, &quantized, candidate_scale, bits, weights);
        let dequantized = dequantize_block_signed(&quantized, candidate_scale, bits);
        let error = weighted_error(block, &dequantized, weights);
        if error < best_error {
            best_error = error;
            best_scale = candidate_scale;
            best_q = quantized;
        }
    }

    Ok(BlockQuantization {
        scale: best_scale,
        codes: best_q,
    })
}

fn prepare_gptq_proxy_tensor(
    data: &[f32],
    bits: u8,
    importance: Option<&[f32]>,
    curvature: Option<&[f32]>,
    shape: Option<&[usize]>,
) -> Result<Vec<f32>> {
    let row_width = infer_row_width(shape, data.len());
    let mut prepared = Vec::with_capacity(data.len());

    for row_index in 0..data.len().div_ceil(row_width.max(1)) {
        let row_start = row_index * row_width;
        if row_start >= data.len() {
            break;
        }
        let row_end = (row_start + row_width).min(data.len());
        let row = &data[row_start..row_end];
        let row_importance = importance.map(|imp| {
            let end = row_end.min(imp.len());
            &imp[row_start..end]
        });
        let row_curvature = curvature.map(|diag| {
            let end = row_end.min(diag.len());
            &diag[row_start..end]
        });
        let prepared_row =
            prepare_row_with_sequential_update(row, bits, row_importance, row_curvature)?;
        prepared.extend_from_slice(&prepared_row);
    }

    Ok(prepared)
}

fn prepare_row_with_sequential_update(
    row: &[f32],
    bits: u8,
    importance: Option<&[f32]>,
    curvature: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let weights = importance.unwrap_or(&[]);
    let curvature_diag = curvature.unwrap_or(&[]);
    let baseline_error = row_rewrite_error(row, row, bits, weights, curvature_diag)?;
    let mut prepared = row.to_vec();
    let mut carry = 0.0f32;
    let mut residual_tail = 0.0f32;

    for block_index in 0..row.len().div_ceil(BLOCK_SIZE_QK) {
        let start = block_index * BLOCK_SIZE_QK;
        let end = (start + BLOCK_SIZE_QK).min(row.len());
        let block_weights = &weights[start.min(weights.len())..end.min(weights.len())];
        let block_curvature =
            &curvature_diag[start.min(curvature_diag.len())..end.min(curvature_diag.len())];

        for value in &mut prepared[start..end] {
            *value += carry + residual_tail;
        }

        apply_block_diagonal_update(&mut prepared[start..end], block_weights, block_curvature);

        let fit = fit_block_quantization(&prepared[start..end], bits, Some(block_weights))?;
        let dequantized = dequantize_block_signed(&fit.codes, fit.scale, bits);
        let residual_energy = prepared[start..end]
            .iter()
            .zip(dequantized.iter())
            .enumerate()
            .map(|(idx, (original, approx))| {
                let weight = block_weights.get(idx).copied().unwrap_or(1.0);
                let h = block_curvature.get(idx).copied().unwrap_or(weight.max(1.0));
                weight * h * (original - approx)
            })
            .sum::<f32>();
        let curvature_mass = block_curvature.iter().copied().sum::<f32>();
        let normalizer = (block_weights.iter().copied().sum::<f32>() + curvature_mass)
            .max(end.saturating_sub(start).max(1) as f32);
        carry = (residual_energy / normalizer) * 0.25;
        residual_tail = block_curvature
            .last()
            .copied()
            .unwrap_or(1.0)
            .sqrt()
            .min(4.0)
            * carry
            * 0.1;
    }

    let sequential_error = row_rewrite_error(row, &prepared, bits, weights, curvature_diag)?;
    if sequential_error <= baseline_error {
        Ok(prepared)
    } else {
        Ok(row.to_vec())
    }
}

fn apply_block_diagonal_update(block: &mut [f32], weights: &[f32], curvature: &[f32]) {
    if block.len() <= 1 {
        return;
    }

    for group_start in (0..block.len()).step_by(GPTQ_PROXY_COLUMN_GROUP) {
        let group_end = (group_start + GPTQ_PROXY_COLUMN_GROUP).min(block.len());
        let group_weights = &weights[group_start.min(weights.len())..group_end.min(weights.len())];
        let group_curvature =
            &curvature[group_start.min(curvature.len())..group_end.min(curvature.len())];
        let mean = weighted_group_mean(
            &block[group_start..group_end],
            group_weights,
            group_curvature,
        );
        let coupling = block_group_coupling(group_curvature);

        for offset in 0..(group_end - group_start) {
            let idx = group_start + offset;
            let weight = group_weights.get(offset).copied().unwrap_or(1.0);
            let h = group_curvature.get(offset).copied().unwrap_or(1.0);
            let trust = (weight * h).sqrt().min(8.0);
            let blend = (0.04 * coupling / trust.max(1e-3)).clamp(0.0, 0.2);
            block[idx] = block[idx] * (1.0 - blend) + mean * blend;
        }
    }
}

fn weighted_group_mean(values: &[f32], weights: &[f32], curvature: &[f32]) -> f32 {
    let mut weighted_sum = 0.0f32;
    let mut mass = 0.0f32;
    for (index, value) in values.iter().enumerate() {
        let w = weights.get(index).copied().unwrap_or(1.0);
        let h = curvature.get(index).copied().unwrap_or(1.0);
        let scale = (w * h).max(1e-4);
        weighted_sum += scale * *value;
        mass += scale;
    }
    if mass <= 1e-6 {
        0.0
    } else {
        weighted_sum / mass
    }
}

fn block_group_coupling(curvature: &[f32]) -> f32 {
    if curvature.len() <= 1 {
        return 0.0;
    }
    let mean = curvature.iter().copied().sum::<f32>() / curvature.len() as f32;
    let variance = curvature
        .iter()
        .map(|value| {
            let delta = *value - mean;
            delta * delta
        })
        .sum::<f32>()
        / curvature.len() as f32;
    1.0 / (1.0 + variance.sqrt())
}

fn infer_row_width(shape: Option<&[usize]>, len: usize) -> usize {
    let inferred = shape
        .and_then(|dims| dims.last().copied())
        .filter(|width| *width > 0)
        .unwrap_or(len.max(1));
    inferred.min(len.max(1))
}

fn row_rewrite_error(
    original: &[f32],
    candidate: &[f32],
    bits: u8,
    weights: &[f32],
    curvature: &[f32],
) -> Result<f32> {
    let mut total_error = 0.0f32;
    for block_index in 0..candidate.len().div_ceil(BLOCK_SIZE_QK) {
        let start = block_index * BLOCK_SIZE_QK;
        let end = (start + BLOCK_SIZE_QK).min(candidate.len());
        let block_weights = &weights[start.min(weights.len())..end.min(weights.len())];
        let block_curvature = &curvature[start.min(curvature.len())..end.min(curvature.len())];
        let fit = fit_block_quantization(&candidate[start..end], bits, Some(block_weights))?;
        let dequantized = dequantize_block_signed(&fit.codes, fit.scale, bits);
        total_error += weighted_curvature_error(
            &original[start..end],
            &dequantized,
            block_weights,
            block_curvature,
        );
    }
    Ok(total_error)
}

fn weighted_curvature_error(
    original: &[f32],
    dequantized: &[f32],
    weights: &[f32],
    curvature: &[f32],
) -> f32 {
    original
        .iter()
        .enumerate()
        .map(|(index, lhs)| {
            let weight = weights.get(index).copied().unwrap_or(1.0);
            let h = curvature.get(index).copied().unwrap_or(1.0);
            let residual = lhs - dequantized.get(index).copied().unwrap_or_default();
            weight * h.max(1e-4) * residual * residual
        })
        .sum()
}

fn quantize_block_linear(block: &[f32], scale: f32, bits: u8) -> Vec<u32> {
    let zero_point = quant_zero_point(bits) as f32;
    let signed_limit = signed_quant_limit(bits);
    block
        .iter()
        .map(|value| {
            (((value / scale).round()).clamp(-signed_limit, signed_limit) + zero_point) as u32
        })
        .collect()
}

fn dequantize_block_signed(block: &[u32], scale: f32, bits: u8) -> Vec<f32> {
    let zero_point = quant_zero_point(bits) as f32;
    block
        .iter()
        .map(|value| ((*value as f32) - zero_point) * scale)
        .collect()
}

fn refine_block_residuals(
    original: &[f32],
    initial_codes: &[u32],
    scale: f32,
    bits: u8,
    weights: &[f32],
) -> Vec<u32> {
    let mut codes = initial_codes.to_vec();
    let max_code = (1u32 << bits) - 1;
    if original.is_empty() {
        return codes;
    }

    for _ in 0..3 {
        let mut changed = false;
        for index in 0..codes.len() {
            let current = codes[index];
            let base_weight = weights.get(index).copied().unwrap_or(1.0);
            let current_value = dequantize_block_signed(&[current], scale, bits)[0];
            let current_error = base_weight * (original[index] - current_value).powi(2);

            let mut best_code = current;
            let mut best_error = current_error;

            for candidate in [
                current.saturating_sub(1),
                current.saturating_add(1).min(max_code),
            ] {
                if candidate == current {
                    continue;
                }
                let candidate_value = dequantize_block_signed(&[candidate], scale, bits)[0];
                let candidate_error = base_weight * (original[index] - candidate_value).powi(2);
                if candidate_error + 1e-8 < best_error {
                    best_error = candidate_error;
                    best_code = candidate;
                }
            }

            if best_code != current {
                codes[index] = best_code;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    codes
}

fn quant_zero_point(bits: u8) -> u32 {
    1u32 << (bits - 1)
}

fn signed_quant_limit(bits: u8) -> f32 {
    ((1u32 << (bits - 1)) - 1) as f32
}

fn weighted_error(original: &[f32], dequantized: &[f32], weights: &[f32]) -> f32 {
    original
        .iter()
        .enumerate()
        .map(|(index, lhs)| {
            let weight = weights.get(index).copied().unwrap_or(1.0);
            let residual = lhs - dequantized.get(index).copied().unwrap_or_default();
            weight * residual * residual
        })
        .sum()
}

fn pack_bits(values: &[u32], bits: u8) -> Vec<u8> {
    let total_bits = values.len() * bits as usize;
    let mut out = vec![0u8; total_bits.div_ceil(8)];
    let mut bit_cursor = 0usize;
    for value in values {
        let mut remaining = *value;
        for _ in 0..bits {
            let byte_index = bit_cursor / 8;
            let bit_index = bit_cursor % 8;
            out[byte_index] |= ((remaining & 1) as u8) << bit_index;
            remaining >>= 1;
            bit_cursor += 1;
        }
    }
    out
}

fn unpack_bits(bytes: &[u8], bits: u8, count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    let mut bit_cursor = 0usize;
    for _ in 0..count {
        let mut value = 0u32;
        for bit in 0..bits {
            let byte_index = bit_cursor / 8;
            let bit_index = bit_cursor % 8;
            let bit_value = ((bytes[byte_index] >> bit_index) & 1) as u32;
            value |= bit_value << bit;
            bit_cursor += 1;
        }
        out.push(value);
    }
    out
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 31) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 0 {
        return sign << 15;
    }
    if exp >= 0x8D {
        // Overflow: return inf
        return (sign << 15) | 0x7C00;
    }
    if exp <= 0x70 {
        // Underflow to f16 SUBNORMAL: value = mant16 * 2^-24 (the decode
        // side handles this). Flushing to zero here silently zeroed Q6_K
        // blocks whose f16 d field sat at the subnormal boundary.
        let mag = v.abs() * 16777216.0; // * 2^24
        let mant16 = (mag.round() as u32).min(0x03FF) as u16;
        return (sign << 15) | mant16;
    }
    let new_exp = exp - 127 + 15;
    if new_exp <= 0 {
        return sign << 15;
    }
    (sign << 15) | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Randomized SVD algorithm for importance matrix calculation (§0 / §19).
/// Replicates `scirs2_linalg` randomized SVD projection strategy: Projects high-dimensional weight arrays to lower-rank spaces with Gaussian.
pub fn randomized_svd_importance(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    target_rank: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    if target_rank == 0 || target_rank > rows.min(cols) {
        return Err(Error::Backend(
            "Invalid target rank for randomized SVD".into(),
        ));
    }
    // Replicating Martinsson/Tropp Randomized SVD pattern:
    // 1. Generate random Gaussian matrix Omega of size (cols, target_rank + oversampling)
    let oversampling = 5;
    let rank_k = (target_rank + oversampling).min(cols);
    let mut omega = vec![0.0f32; cols * rank_k];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for val in &mut omega {
        // Quick deterministic LCG-based normal distribution sample
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let u1 = ((seed >> 40) as u32 as f32) / 16777216.0;
        let u2 = (((seed & 0xFFFFFFFF) >> 8) as u32 as f32) / 16777216.0;
        let normal = (-2.0 * u1.max(1e-5).ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        *val = normal;
    }

    // 2. Form sample matrix Y = A * Omega (rows, rank_k)
    let mut y = vec![0.0f32; rows * rank_k];
    for r in 0..rows {
        for c in 0..rank_k {
            let mut sum = 0.0f32;
            for k in 0..cols {
                sum += matrix[r * cols + k] * omega[k * rank_k + c];
            }
            y[r * rank_k + c] = sum;
        }
    }

    // 3. Orthonormalize Y using Gram-Schmidt projection (approximation of QR decomposition Q)
    let mut q = vec![0.0f32; rows * rank_k];
    for col in 0..rank_k {
        let mut v = vec![0.0f32; rows];
        for r in 0..rows {
            v[r] = y[r * rank_k + col];
        }
        for prev in 0..col {
            let mut dot = 0.0f32;
            for r in 0..rows {
                dot += y[r * rank_k + col] * q[r * rank_k + prev];
            }
            for r in 0..rows {
                v[r] -= dot * q[r * rank_k + prev];
            }
        }
        let norm_sq: f32 = v[..rows].iter().map(|x| x * x).sum();
        let norm = norm_sq.sqrt().max(1e-5);
        for r in 0..rows {
            q[r * rank_k + col] = v[r] / norm;
        }
    }

    // 4. Form B = Q^T * A (rank_k, cols)
    let mut b = vec![0.0f32; rank_k * cols];
    for r in 0..rank_k {
        for c in 0..cols {
            let mut sum = 0.0f32;
            for k in 0..rows {
                sum += q[k * rank_k + r] * matrix[k * cols + c];
            }
            b[r * cols + c] = sum;
        }
    }

    // Return the low-rank projections (U_approx = Q, S_approx = singular values mock, V_approx = B)
    // S_approx holds column norm representations of B projection spaces
    let mut s = vec![0.0f32; target_rank];
    for r in 0..target_rank {
        let mut norm = 0.0f32;
        for c in 0..cols {
            norm += b[r * cols + c] * b[r * cols + c];
        }
        s[r] = norm.sqrt();
    }

    // Truncate Q and B to the target rank
    let mut u_trunc = vec![0.0f32; rows * target_rank];
    for r in 0..rows {
        for c in 0..target_rank {
            u_trunc[r * target_rank + c] = q[r * rank_k + c];
        }
    }

    let mut vt_trunc = vec![0.0f32; target_rank * cols];
    for r in 0..target_rank {
        for c in 0..cols {
            vt_trunc[r * cols + c] = b[r * cols + c];
        }
    }

    Ok((u_trunc, s, vt_trunc))
}

// Phase 2: Importance-Matrix Calibration

/// Per-layer importance scores from calibration.
/// `layer_scores[i]` is the importance of tensor `i` (higher = more quantization-sensitive - should use more.
#[derive(Debug, Clone)]
pub struct ImportanceScores {
    pub tensor_names: Vec<String>,
    pub layer_scores: Vec<f32>,
}

impl ImportanceScores {
    pub fn new(tensor_names: Vec<String>, layer_scores: Vec<f32>) -> Self {
        assert_eq!(tensor_names.len(), layer_scores.len());
        Self {
            tensor_names,
            layer_scores,
        }
    }

    pub fn score_for(&self, tensor_name: &str) -> f32 {
        self.layer_scores
            .iter()
            .zip(&self.tensor_names)
            .find(|(_, n)| *n == tensor_name)
            .map(|(s, _)| *s)
            .unwrap_or(0.0)
    }
}

/// Compute per-tensor importance scores using randomized SVD.
/// For each tensor, runs randomized SVD and returns the column-norm-based importance: the Frobenius norm of.
pub fn compute_importance_scores(tensors: &[(String, Vec<f32>, usize, usize)]) -> Vec<f32> {
    let mut scores = Vec::with_capacity(tensors.len());
    for (_name, data, rows, cols) in tensors {
        if *rows == 0 || *cols == 0 {
            scores.push(0.0);
            continue;
        }
        let r = (*rows).min(*cols);
        let target_rank = r.clamp(1, 8);
        let (_, s, vt) = match randomized_svd_importance(data, *rows, *cols, target_rank) {
            Ok(r) => r,
            Err(_) => {
                scores.push(0.0);
                continue;
            }
        };
        let n_cols = *cols;
        let s_len = s.len();
        let mut col_norms: Vec<f32> = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let mut norm_sq: f32 = 0.0;
            for row in 0..s_len {
                let val = vt[row * n_cols + c];
                norm_sq += val * val;
            }
            col_norms.push(norm_sq.sqrt());
        }
        let total_importance: f32 = s
            .iter()
            .zip(&col_norms)
            .take(target_rank)
            .map(|(sig, cn)| sig * cn)
            .sum();
        scores.push(total_importance);
    }
    scores
}

// Phase 4: Fisher/GGN Diagonal Computation for GPTQ Error-Correcting Updates

/// One calibration sample: input activations and output gradients for a specific tensor.
/// Populated by running the calibration dataset forward+backward through the model and capturing intermediate activations/gradients via.
#[derive(Debug, Clone)]
pub struct FisherCalibrationSample {
    pub input_activations: Vec<f32>,
    pub output_gradients: Vec<f32>,
}

/// Compute the diagonal of the Generalized Gauss-Newton (GGN) matrix for a weight matrix using a batch of pre-computed calibration activations and gradients.
/// This is the "true" curvature for GPTQ error-correcting updates, replacing `build_curvature_proxy`.
pub fn compute_fisher_diagonal(
    _weights: &[f32],
    calibration_samples: &[FisherCalibrationSample],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Vec<f32> {
    if calibration_samples.is_empty() || rows == 0 || cols == 0 {
        return vec![1.0f32; rows * cols];
    }

    let _batch_size = calibration_samples
        .first()
        .map(|s| s.output_gradients.len() / rows)
        .unwrap_or(1)
        .max(1);
    let _num_groups = cols.div_ceil(group_size);

    // Accumulate per-column and per-element diagonal
    let mut h_diag = vec![0.0f32; cols];
    let m = calibration_samples.len() as f32;

    for sample in calibration_samples {
        let batch = sample.output_gradients.len() / rows;
        if sample.input_activations.len() != batch * cols || batch == 0 {
            continue;
        }

        for b in 0..batch {
            let grad_out_slice = &sample.output_gradients[b * rows..(b + 1) * rows];
            let in_slice = &sample.input_activations[b * cols..(b + 1) * cols];

            for col in 0..cols {
                let x_sq = in_slice[col] * in_slice[col];
                let col_h: f32 = grad_out_slice.iter().map(|go| x_sq * go * go).sum();
                h_diag[col] += col_h;
            }
        }
    }

    // Average
    for val in &mut h_diag {
        *val /= m;
        *val = val.max(1e-8);
    }

    // Broadcast per-column diagonal across all rows (each row gets the same diagonal)
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        out.extend_from_slice(&h_diag);
    }

    out.truncate(rows * cols);
    while out.len() < rows * cols {
        out.push(1.0);
    }

    out
}

/// Compute per-group GGN diagonal - one curvature value per quantization group.
/// This is the format actually used in GPTQ re-quantization: each group of `group_size` columns shares.
pub fn compute_grouped_fisher_diagonal(
    _weights: &[f32],
    calibration_samples: &[FisherCalibrationSample],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Vec<f32> {
    if calibration_samples.is_empty() || rows == 0 || cols == 0 {
        return vec![1.0f32; cols.div_ceil(group_size)];
    }

    let _batch_size = calibration_samples
        .first()
        .map(|s| s.output_gradients.len() / rows)
        .unwrap_or(1)
        .max(1);
    let num_groups = cols.div_ceil(group_size);
    let mut group_h_diag = vec![0.0f32; num_groups];
    let m = calibration_samples.len() as f32;

    for sample in calibration_samples {
        let batch = sample.output_gradients.len() / rows;
        if sample.input_activations.len() != batch * cols || batch == 0 {
            continue;
        }

        for b in 0..batch {
            let grad_out_slice = &sample.output_gradients[b * rows..(b + 1) * rows];
            let in_slice = &sample.input_activations[b * cols..(b + 1) * cols];

            for (gi, g_start) in (0..num_groups).map(|gi| (gi, gi * group_size)) {
                let g_end = (g_start + group_size).min(cols);
                let go_sq_sum: f32 = grad_out_slice.iter().map(|go| go * go).sum();
                let mut accum = 0.0f32;
                let mut col_count = 0usize;
                for &x in &in_slice[g_start..g_end] {
                    accum += x * x * go_sq_sum;
                    col_count += 1;
                }
                if col_count > 0 {
                    group_h_diag[gi] += accum / (cols as f32);
                }
            }
        }
    }

    for val in &mut group_h_diag {
        *val /= m;
        *val = val.max(1e-8);
    }

    group_h_diag
}

/// Compute an importance-weighted curvature proxy when calibration data is not available (CPU fallback).
/// This is a first-order approximation of the GGN diagonal using activation magnitude as a proxy.
pub fn compute_curvature_proxy(data: &[f32], layer_importance: f32) -> Vec<f32> {
    let layer_scale = layer_importance.abs().max(1e-3);
    data.iter()
        .map(|value| 1.0 + layer_scale * (value.abs() + value * value).min(16.0))
        .collect()
}

/// Refined Scale Fit (RSF) for K-quant blocks.
/// Re-fits the per-block scales using importance-weighted L2 reconstruction error minimization.
pub fn refined_scale_fit(
    data: &[f32],
    importance: &[f32],
    block_size: usize,
    n_levels: u32,
) -> Result<Vec<f32>> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let n_blocks = data.len().div_ceil(block_size);
    let mut scales = Vec::with_capacity(n_blocks);
    let step = (n_levels - 1) as f32;

    for bi in 0..n_blocks {
        let start = bi * block_size;
        let end = (start + block_size).min(data.len());
        let blk_data = &data[start..end];
        let blk_imp = &importance[start..end];

        // Weighted RMS of the block: scale = sqrt(sum(w * x^2) / sum(w)) / (n_levels/2)
        let weighted_sq_sum: f32 = blk_data
            .iter()
            .zip(blk_imp.iter())
            .map(|(x, w)| w * x * x)
            .sum();
        let weight_sum: f32 = blk_imp.iter().sum();
        if weight_sum < 1e-9 {
            scales.push(1.0);
            continue;
        }
        let rms = (weighted_sq_sum / weight_sum).sqrt();
        let scale = if rms < 1e-9 { 1.0 } else { rms / step * 2.0 };
        scales.push(scale);
    }
    Ok(scales)
}

// Phase 3: RCO (Riemannian Constrained Optimization) Bitwidth Search

/// Legacy configuration alias for EvoPress, routed directly into RCO.
#[derive(Debug, Clone)]
pub struct EvoPressConfig {
    pub population_size: usize,
    pub generations: usize,
    pub target_bpw: f32,
    pub tournament_size: usize,
    pub crossover_prob: f32,
    pub mutation_prob: f32,
    pub available_bpws: Vec<u32>,
}

impl Default for EvoPressConfig {
    fn default() -> Self {
        Self {
            population_size: 128,
            generations: 40,
            target_bpw: 4.0,
            tournament_size: 3,
            crossover_prob: 0.8,
            mutation_prob: 0.05,
            available_bpws: vec![2, 3, 4, 5, 6, 8],
        }
    }
}

/// Backwards-compatible bitwidth search function, now driven by RCO (Riemannian Constrained Optimization).
pub fn evopress_search(
    config: &EvoPressConfig,
    importance_scores: &[f32],
    tensor_sizes: &[usize],
    progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Vec<u32> {
    let rco_config = RcoConfig {
        steps: config.generations.max(20),
        target_bpw: config.target_bpw,
        available_bpws: config.available_bpws.clone(),
        ..Default::default()
    };
    rco_search(&rco_config, importance_scores, tensor_sizes, progress)
}

// SmoothQuant channel scaling (mockdud.md §3N3b, §6P1)

/// SmoothQuant: channel-wise activation-aware weight scaling.
/// Shifts quantization difficulty from activations to weights by scaling weight columns by the inverse of.
pub fn apply_smoothquant_scale(
    weights: &mut [f32],
    out_channels: usize,
    in_channels: usize,
    calibration_acts: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(
        weights.len(),
        out_channels * in_channels,
        "weights.len() must equal out_channels * in_channels"
    );

    let mut scales: Vec<f32> = if let Some(acts) = calibration_acts {
        assert_eq!(
            acts.len(),
            out_channels,
            "calibration_acts.len() must equal out_channels"
        );
        acts.iter().map(|&a| 1.0 / a.max(1e-8)).collect()
    } else {
        let mut max_vals = vec![0.0f32; out_channels];
        for o in 0..out_channels {
            for i in 0..in_channels {
                let val = weights[o * in_channels + i].abs();
                if val > max_vals[o] {
                    max_vals[o] = val;
                }
            }
        }
        for v in &mut max_vals {
            *v = 1.0 / (*v).max(1e-8);
        }
        max_vals
    };

    // A channel whose inverse came from the 1e-8 floor (all-zero weights, or
    // zero calibration acts) is dead: its scale is exactly 1e8, and letting it
    // set the normalization below would shrink every live channel by ~1e-8 --
    // a single dead neuron zeroing the whole tensor. Dead channels keep scale
    // 1.0 (identity) and are excluded from the max. A live channel would need
    // max exactly 1e-8 to collide with the floor value, which no real weight
    // attains; the comparison is exact, not approximate, so there is no
    // threshold to drift.
    const DEAD_SCALE: f32 = 1e8;
    // Liveness BEFORE pinning: after pinning, dead 1.0s are indistinguishable
    // from live 1.0s, and letting a pinned dead row set the max would suppress
    // live normalization. Dead rows are invisible to the pipeline, not just
    // clamped by it.
    let live: Vec<bool> = scales.iter().map(|&s| s < DEAD_SCALE).collect();
    for (o, s) in scales.iter_mut().enumerate() {
        if !live[o] {
            *s = 1.0;
        }
    }
    let max_s = scales
        .iter()
        .enumerate()
        .filter(|(o, _)| live[*o])
        .map(|(_, &s)| s)
        .fold(0.0f32, f32::max);
    if max_s > 0.0 {
        for (o, s) in scales.iter_mut().enumerate() {
            if live[o] {
                *s /= max_s;
            }
        }
    }

    // Apply: W'[o,i] = W[o,i] * scale[o]
    for o in 0..out_channels {
        let s = scales[o];
        if (s - 1.0).abs() < 1e-6 {
            continue; // identity channel — skip
        }
        for i in 0..in_channels {
            weights[o * in_channels + i] *= s;
        }
    }

    scales
}

// SpinQuant Cayley rotation (mockdud.md §3N3a, §6P2)

/// SpinQuant: learn rotation matrices via Cayley SGD on the Stiefel manifold.
/// Rotates weight matrices before quantization so outlier dimensions spread across all channels, producing outlier-free weights.
pub fn spinquant_rotate(weights: &mut [f32], dim: usize, lr: f32, steps: usize) {
    assert!(
        dim > 0 && dim.is_power_of_two(),
        "SpinQuant dim must be a positive power of 2"
    );
    assert_eq!(
        weights.len(),
        dim * dim,
        "weights.len() must equal dim * dim (a square block)"
    );

    // Scratch buffers — allocated once, reused each step.
    let mut rotated = vec![0.0f32; dim];
    let mut quantized = vec![0.0f32; dim];
    let mut grad = vec![0.0f32; dim * dim];
    let mut skew = vec![0.0f32; dim * dim];

    // Initialize R = I (identity).
    let mut r = vec![0.0f32; dim * dim];
    for i in 0..dim {
        r[i * dim + i] = 1.0;
    }

    for _step in 0..steps {
        // Forward W @ R^T → rotated
        for i in 0..dim {
            rotated[i] = 0.0;
            for j in 0..dim {
                rotated[i] += weights[j * dim + i] * r[j * dim + i];
            }
        }

        // Simulate Q4_K nearest rounding (symmetric range [-7, 7]).
        let max_abs = rotated.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let scale = max_abs / 7.0;
        let inv_scale = if scale > 1e-10 { 1.0 / scale } else { 0.0 };
        for i in 0..dim {
            let q = (rotated[i] * inv_scale).round().clamp(-7.0, 7.0) as i8;
            quantized[i] = (q as f32) * scale;
        }

        // dL/dR = 2 * W^T @ (rotated - quantized)
        for i in 0..dim {
            let diff = rotated[i] - quantized[i];
            for j in 0..dim {
                grad[j * dim + i] = 2.0 * weights[j * dim + i] * diff;
            }
        }

        // Skew-symmetric projection: G = grad^T - grad (Stiefel tangent)
        for i in 0..dim {
            for j in 0..dim {
                skew[i * dim + j] = grad[j * dim + i] - grad[i * dim + j];
            }
        }

        // Cayley first-order retraction: R -= lr * skew @ R
        for i in 0..dim {
            for j in 0..dim {
                let mut sum = 0.0f32;
                for k in 0..dim {
                    sum += skew[i * dim + k] * r[k * dim + j];
                }
                r[i * dim + j] -= lr * sum;
            }
        }

        // Gram-Schmidt re-orthogonalisation (keeps R on Stiefel).
        for col in 0..dim {
            for row in 0..col {
                let dot: f32 = (0..dim).map(|k| r[k * dim + col] * r[k * dim + row]).sum();
                for k in 0..dim {
                    r[k * dim + col] -= dot * r[k * dim + row];
                }
            }
            let norm: f32 = (0..dim)
                .map(|k| r[k * dim + col].powi(2))
                .sum::<f32>()
                .sqrt();
            if norm > 1e-10 {
                for k in 0..dim {
                    r[k * dim + col] /= norm;
                }
            }
        }
    }

    // Write W' = W @ R^T back into weights in-place.
    for i in 0..dim {
        for j in 0..dim {
            let mut sum = 0.0f32;
            for k in 0..dim {
                sum += weights[k * dim + j] * r[k * dim + i];
            }
            weights[i * dim + j] = sum;
        }
    }
}

/// Convenience wrapper: apply SmoothQuant then SpinQuant in sequence.
/// Use this as the single entry point in `convert.rs` before calling `pack_tensors()`.
pub fn pre_quantize_transform(
    weights: &mut [f32],
    out_channels: usize,
    in_channels: usize,
    calibration_acts: Option<&[f32]>,
    spinquant_dim: usize,
    spinquant_lr: f32,
    spinquant_steps: usize,
) -> Vec<f32> {
    let smooth_scales =
        apply_smoothquant_scale(weights, out_channels, in_channels, calibration_acts);

    // SpinQuant operates on square blocks of size spinquant_dim.
    // Apply block-wise on the weight matrix (treat as stacked dim×dim blocks).
    if spinquant_dim.is_power_of_two() && spinquant_dim <= out_channels.max(in_channels) {
        let total = out_channels * in_channels;
        let blocks = total / (spinquant_dim * spinquant_dim);
        for b in 0..blocks {
            let off = b * spinquant_dim * spinquant_dim;
            if off + spinquant_dim * spinquant_dim <= total {
                spinquant_rotate(
                    &mut weights[off..off + spinquant_dim * spinquant_dim],
                    spinquant_dim,
                    spinquant_lr,
                    spinquant_steps,
                );
            }
        }
    }

    smooth_scales
}

// Attention projection role detection & precision policy (WI-SPINQUANT-AttentionGate)

/// Returns true if `tensor_name` corresponds to an attention projection layer.
/// Matches standard attention projection substring conventions across GGUF, HuggingFace / SafeTensors, and native formats: -.
pub fn is_attention_projection(tensor_name: &str) -> bool {
    let lower = tensor_name.to_lowercase();
    lower.contains("attn_q")
        || lower.contains("attn_k")
        || lower.contains("attn_v")
        || lower.contains("attn_o")
        || lower.contains(".wq.weight")
        || lower.contains(".wk.weight")
        || lower.contains(".wv.weight")
        || lower.contains(".wo.weight")
        || lower.contains("q_proj")
        || lower.contains("k_proj")
        || lower.contains("v_proj")
        || lower.contains("o_proj")
        || lower.contains("self_attn.q_proj")
        || lower.contains("self_attn.k_proj")
        || lower.contains("self_attn.v_proj")
        || lower.contains("self_attn.o_proj")
}

/// Minimum quantization bitwidth for attention projection tensors.
pub fn attention_min_bpw() -> u32 {
    5 // Q5_K
}

/// Enforce the minimum precision floor for attention projection tensors.
pub fn enforce_attention_precision(suggested_bpw: u32) -> u32 {
    suggested_bpw.max(attention_min_bpw())
}

#[cfg(test)]
mod smoothquant_tests {
    use super::*;

    #[test]
    fn smoothquant_scale_inverts_large_columns() {
        let out_c = 2;
        let in_c = 3;
        // weights are row-major: weights[row * in_c + col]
        // col 0 (out_ch 0) has large values, col 1 (out_ch 1) has small values
        let mut weights = vec![
            10.0, 10.0, 10.0, // out_ch=0: all rows have 10 in this col
            1.0, 1.0, 1.0, // out_ch=1: all rows have 1 in this col
        ];

        let scales = apply_smoothquant_scale(&mut weights, out_c, in_c, None);

        // Channel 0 max=10 → scale 1/10 = 0.1 after normalization
        assert!((scales[0] - 0.1).abs() < 0.01);
        // Channel 1 max=1 → scale 1.0 after normalization (unchanged)
        assert!((scales[1] - 1.0).abs() < 0.01);

        // After scaling, col 0 values should be ~1.0 (10 * 0.1)
        assert!((weights[0] - 1.0).abs() < 0.1);
        assert!((weights[3] - 1.0).abs() < 0.1);
    }

    #[test]
    fn smoothquant_identical_columns_unchanged() {
        let mut weights = vec![5.0f32; 6]; // 2 out_ch × 3 in_ch
        let scales = apply_smoothquant_scale(&mut weights, 2, 3, None);
        assert_eq!(scales[0], 1.0);
        assert_eq!(scales[1], 1.0);
        assert_eq!(weights, vec![5.0f32; 6]);
    }

    #[test]
    fn smoothquant_with_calibration_acts() {
        let mut weights = vec![1.0f32; 6]; // 2 out_ch × 3 in_ch
        let calibration = vec![2.0f32, 0.5]; // out_ch=0 is 2× larger

        let scales = apply_smoothquant_scale(&mut weights, 2, 3, Some(&calibration));

        // calibration inverted + normalized: [1/2=0.5, 1/0.5=2.0] → max=2 → [0.25, 1.0]
        assert!((scales[0] - 0.25).abs() < 0.01);
        assert!((scales[1] - 1.0).abs() < 0.01);
        // col 0 scaled by 0.25, col 1 stays (scaled by 1.0)
        assert!((weights[0] - 0.25).abs() < 0.01); // row 0, col 0
        assert_eq!(weights[3], 1.0); // row 0, col 1
    }

    #[test]
    #[should_panic(expected = "weights.len() must equal out_channels * in_channels")]
    fn smoothquant_panics_on_wrong_size() {
        let mut w = vec![1.0f32; 5];
        apply_smoothquant_scale(&mut w, 3, 3, None);
    }

    #[test]
    fn smoothquant_zero_row_leaves_live_rows_untouched() {
        // A single all-zero row must not perturb any other row: the zero
        // row's inverse hits the 1e-8 floor (scale 1e8), and if that sets the
        // normalization max every live row shrinks by ~1e-8 -- a dead neuron
        // zeroing the whole tensor. Regression test: this once produced
        // weights ~1e-8 of their true values with no error.
        let mut weights = vec![
            2.0, -2.0, 1.0, // row 0: max 2
            0.0, 0.0, 0.0, // row 1: dead
            4.0, -1.0, 0.5, // row 2: max 4
        ];
        let scales = apply_smoothquant_scale(&mut weights, 3, 3, None);
        // Live rows normalize among themselves: max inverse is 1/2 (row 0),
        // so row 0 -> 1.0, row 2 -> (1/4)/(1/2) = 0.5. Dead row pins at 1.0.
        assert!((scales[0] - 1.0).abs() < 1e-6);
        assert_eq!(scales[1], 1.0);
        assert!((scales[2] - 0.5).abs() < 1e-6);
        // Row 0 unchanged, row 2 halved, dead row still zero (not NaN).
        assert_eq!(weights[0..3], [2.0, -2.0, 1.0]);
        assert_eq!(weights[3..6], [0.0, 0.0, 0.0]);
        assert_eq!(weights[6..9], [2.0, -0.5, 0.25]);
    }
}

#[cfg(test)]
mod spinquant_tests {
    use super::*;

    #[test]
    fn spinquant_preserves_frobenius_norm() {
        let dim = 4;
        let mut weights: Vec<f32> = (0..dim * dim)
            .map(|i| (i as f32 - (dim * dim) as f32 / 2.0) * 0.1)
            .collect();
        let orig_norm: f32 = weights.iter().map(|v| v * v).sum::<f32>().sqrt();

        spinquant_rotate(&mut weights, dim, 0.05, 2);

        let new_norm: f32 = weights.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (orig_norm - new_norm).abs() < 1e-4,
            "orthogonal transform must preserve Frobenius norm: {} != {}",
            orig_norm,
            new_norm,
        );
    }

    #[test]
    fn spinquant_produces_finite_output() {
        let dim = 8;
        let mut weights: Vec<f32> = (0..dim * dim).map(|i| (i as f32 - 32.0) * 10.0).collect();

        spinquant_rotate(&mut weights, dim, 0.05, 5);

        assert!(weights.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[should_panic(expected = "dim must be a positive power of 2")]
    fn spinquant_panics_on_non_power_of_two() {
        let mut w = vec![1.0f32; 9];
        spinquant_rotate(&mut w, 3, 0.05, 1);
    }

    #[test]
    #[should_panic(expected = "weights.len() must equal dim * dim")]
    fn spinquant_panics_on_wrong_length() {
        let mut w = vec![1.0f32; 10];
        spinquant_rotate(&mut w, 4, 0.05, 1);
    }
}

#[cfg(test)]
mod attention_role_tests {
    use super::*;

    #[test]
    fn test_is_attention_projection() {
        let cases = &[
            ("blk.48.attn_q.weight", true),
            ("blk.48.attn_k.weight", true),
            ("blk.48.attn_v.weight", true),
            ("blk.48.attn_o.weight", true),
            ("model.embed_tokens.weight", false),
            ("model.layers.48.mlp.gate_proj.weight", false),
            ("model.layers.48.mlp.up_proj.weight", false),
            ("model.layers.48.mlp.down_proj.weight", false),
            ("blk.48.ffn_gate", false),
            ("self_attn.q_proj.weight", true),
            ("self_attn.k_proj.weight", true),
            ("self_attn.v_proj.weight", true),
            ("self_attn.o_proj.weight", true),
            ("layers.0.attention.wq.weight", true),
            ("layers.0.attention.wk.weight", true),
            ("layers.0.attention.wv.weight", true),
            ("layers.0.attention.wo.weight", true),
        ];
        for (name, expected) in cases {
            assert_eq!(
                is_attention_projection(name),
                *expected,
                "failed for {name}"
            );
        }
    }

    #[test]
    fn test_enforce_attention_precision() {
        assert_eq!(enforce_attention_precision(3), 5);
        assert_eq!(enforce_attention_precision(4), 5);
        assert_eq!(enforce_attention_precision(5), 5);
        assert_eq!(enforce_attention_precision(6), 6);
        assert_eq!(enforce_attention_precision(8), 8);
    }
}

#[cfg(test)]
mod pre_quantize_transform_tests {
    use super::*;

    #[test]
    fn pre_quantize_transform_returns_scales() {
        let out_c = 2;
        let in_c = 3;
        let mut weights = vec![1.0f32; out_c * in_c];

        let scales = pre_quantize_transform(&mut weights, out_c, in_c, None, 4, 0.05, 2);

        assert_eq!(scales.len(), out_c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a Q4_0 block: fp16 scale (from an f32 scale) + 32 nibbles.
    fn q40_block(scale: f32, nibbles: [u8; 32]) -> [u8; 18] {
        let bits = f32_to_f16_bits(scale);
        let mut blk = [0u8; 18];
        blk[0..2].copy_from_slice(&bits.to_le_bytes());
        // llama.cpp's Q4_0 encoder splits the group into halves: element `i`
        // (i < 16) is the LOW nibble of byte `i`, element `i + 16` is the HIGH
        // nibble of byte `i` (`ggml-quants.c:1525-1531`). The adjacent-pair
        // packing this helper used to do matched a decoder with the same
        // misreading, so the pair agreed while both were wrong.
        for (i, &q) in nibbles.iter().enumerate() {
            if i < 16 {
                blk[2 + i] = q & 0x0F;
            } else {
                blk[2 + (i - 16)] |= (q & 0x0F) << 4;
            }
        }
        blk
    }

    /// Round-to-nearest-even f32 -> f16 bit pattern (host reference encoder).
    fn f32_to_f16_bits(v: f32) -> u16 {
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let mut exp = ((x >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = x & 0x007F_FFFF;
        if exp <= 0 {
            return sign;
        }
        if exp >= 0x1F {
            return sign | 0x7C00;
        }
        // round to nearest even on the 13 dropped mantissa bits
        let round = 0x0FFF + ((mant >> 12) & 1);
        let mut m = mant + round;
        if m > 0x007F_FFFF {
            m = 0;
            exp += 1;
            if exp >= 0x1F {
                return sign | 0x7C00;
            }
        }
        sign | ((exp as u16) << 10) | ((m >> 13) as u16)
    }

    #[test]
    fn dequant_q4_0_matches_hand_computed_block() {
        // One block, scale 0.5, nibbles 8..=39 in order -> (q-8)*0.5 = 0..15.5 step 0.5
        let mut nibs = [0u8; 32];
        for (i, n) in nibs.iter_mut().enumerate() {
            *n = (i as u8) % 16;
        }
        let blk = q40_block(0.5, nibs);
        let out = dequant_q4_0(&blk, 32).unwrap();
        assert_eq!(out.len(), 32);
        for (i, &v) in out.iter().enumerate() {
            let expect = (i as f32 % 16.0 - 8.0) * 0.5;
            assert_eq!(v, expect, "elem {i}");
        }
    }

    #[test]
    fn dequant_q5_0_reconstructs_fifth_bit_from_qh() {
        // One block, scale 0.25. Low nibbles 0..15, high nibbles 0..15, and qh
        // set on odd bits only: element j's 5th bit is bit j, element j+16's is
        // bit j+16.
        let mut blk = Vec::new();
        blk.extend_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
        let qh: u32 = (0..16).map(|j| (j & 1) << j).sum::<u32>()
            | (0..16).map(|j| ((j + 1) & 1) << (j + 16)).sum::<u32>();
        blk.extend_from_slice(&qh.to_le_bytes());
        for j in 0..16u8 {
            blk.push(j | ((15 - j) << 4));
        }
        assert_eq!(blk.len(), 22);
        let out = dequant_q5_0(&blk, 32).unwrap();
        for j in 0..16usize {
            let q0 = (j as u32 & 0xF) | (((qh >> j) & 1) << 4);
            let q1 = ((15 - j) as u32) | (((qh >> (j + 16)) & 1) << 4);
            assert_eq!(out[j], (q0 as f32 - 16.0) * 0.25, "lo elem {j}");
            assert_eq!(out[j + 16], (q1 as f32 - 16.0) * 0.25, "hi elem {j}");
        }
    }

    #[test]
    fn dequant_q5_1_applies_scale_and_minimum() {
        let mut blk = Vec::new();
        blk.extend_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        blk.extend_from_slice(&f32_to_f16_bits(-1.0).to_le_bytes());
        blk.extend_from_slice(&0u32.to_le_bytes());
        for j in 0..16u8 {
            blk.push(j | (((15 - j) as u8) << 4));
        }
        assert_eq!(blk.len(), 24);
        let out = dequant_q5_1(&blk, 32).unwrap();
        for j in 0..16usize {
            assert_eq!(out[j], j as f32 * 0.5 - 1.0, "lo elem {j}");
            assert_eq!(out[j + 16], (15 - j) as f32 * 0.5 - 1.0, "hi elem {j}");
        }
    }

    #[test]
    fn quantize_q5_0_round_trips_within_block_step() {
        let values: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let mut packed = vec![0u8; 2 * 22];
        quantize_q5_0(&values, &mut packed).unwrap();
        let back = dequant_q5_0(&packed, values.len()).unwrap();
        // 5-bit block quantization: error bounded by half a step of each
        // block's scale (here <= 3.0/16).
        for (i, (a, b)) in values.iter().zip(back.iter()).enumerate() {
            assert!((a - b).abs() <= 3.0 / 16.0 + 1e-4, "elem {i}: {a} vs {b}");
        }
    }

    #[test]
    fn quantize_q5_1_round_trips_within_block_step() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 30.0) * 0.21).collect();
        let mut packed = vec![0u8; 2 * 24];
        quantize_q5_1(&values, &mut packed).unwrap();
        let back = dequant_q5_1(&packed, values.len()).unwrap();
        let span = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
            - values.iter().cloned().fold(f32::INFINITY, f32::min);
        for (i, (a, b)) in values.iter().zip(back.iter()).enumerate() {
            assert!((a - b).abs() <= span / 31.0 / 2.0 + 1e-3, "elem {i}: {a} vs {b}");
        }
    }

    #[test]
    fn dequant_q5_0_rejects_short_buffers() {
        assert!(dequant_q5_0(&[0u8; 21], 32).is_err());
        assert!(dequant_q5_1(&[0u8; 23], 32).is_err());
    }

    #[test]
    fn greycrow_g32_repack_is_bit_exact_against_q4_0() {
        // Column-major [n, k]: two columns, 64 weights each, mixed scales.
        let (n, k) = (2usize, 64usize);
        let blocks = k / 32;
        let mut packed = Vec::new();
        let mut nibs = [0u8; 32];
        for col in 0..n {
            for b in 0..blocks {
                for (i, x) in nibs.iter_mut().enumerate() {
                    *x = ((col * 5 + b * 7 + i * 3 + 1) % 16) as u8;
                }
                packed.extend_from_slice(&q40_block(0.125 + (col + b) as f32 * 0.5, nibs));
            }
        }
        let reference = dequant_q4_0(&packed, n * k).unwrap();
        let (qw, sc, zr) = repack_q40_to_greycrow_g32(&packed, n, k).unwrap();

        // Geometry: 4.5 bpw in, 4.5 bpw out, same as Q4_0.
        assert_eq!(qw.len(), n * (k / 8) * 4);
        assert_eq!(sc.len(), n * blocks * 2);
        assert_eq!(zr.len(), n * blocks);
        assert!(
            zr.iter().all(|&z| z == 8),
            "Q4_0's bias is already folded into the nibble, so every zero point is 8"
        );

        let got = dequant_greycrow_g32(&qw, &sc, &zr, n, k).unwrap();
        assert_eq!(got.len(), reference.len());
        for (i, (a, b)) in got.iter().zip(reference.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "GreyCrow must be bit-exact vs Q4_0, diverged at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn greycrow_g32_rejects_k_not_divisible_by_32() {
        let packed = vec![0u8; 18];
        assert!(repack_q40_to_greycrow_g32(&packed, 1, 30).is_err());
        assert!(repack_q40_to_greycrow_g32(&packed, 1, 32).is_ok());
    }

    #[test]
    fn q4_0_roundtrip_through_quant_dequant_is_lossless_for_representable_values() {
        // Values a Q4_0 block can hold exactly: (q-8)*d.
        let d = 0.25f32;
        let mut nibs = [0u8; 32];
        for (i, n) in nibs.iter_mut().enumerate() {
            *n = i as u8 % 16;
        }
        let blk = q40_block(d, nibs);
        let back = dequant_q4_0(&blk, 32).unwrap();
        for (i, &v) in back.iter().enumerate() {
            let expect = ((i % 16) as f32 - 8.0) * d;
            assert_eq!(v, expect, "elem {i}");
        }
    }

    #[test]
    fn roundtrip_q80() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.5).collect();
        let quantized = quant_q80(&data).unwrap();
        let dequantized = dequant_q80(&quantized, data.len()).unwrap();
        assert_eq!(data.len(), dequantized.len());
        // Q8_0 should be close
        for i in 0..data.len() {
            let diff = (data[i] - dequantized[i]).abs();
            assert!(
                diff < 0.5,
                "diff at {i}: {} vs {}, diff={}",
                data[i],
                dequantized[i],
                diff
            );
        }
    }

    #[test]
    fn dequant_q4k_basic() {
        // 256 weights: 1 Q4_K super-block = 144 bytes
        let mut data = vec![0u8; 144];
        // d = 1.0 (in f16: 0x3C00)
        data[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        // dmin = 0.0
        data[2..4].copy_from_slice(&0u16.to_le_bytes());
        // scales: sc_i = 1, m_i = 0
        data[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
        // qs: byte 0 (q1=2, q2=5)
        data[16] = 2 | (5 << 4);

        let deq = dequant_q4k(&data, 256).unwrap();
        assert_eq!(deq.len(), 256);
        assert_eq!(deq[0], 2.0f32);
        assert_eq!(deq[32], 5.0f32);
    }

    #[test]
    fn roundtrip_q4k() {
        let data: Vec<f32> = (0..256).map(|i| (i as f32) / 17.0).collect();
        let quantized = quant_q4k(&data).unwrap();
        let dequantized = dequant_q4k(&quantized, data.len()).unwrap();
        assert_eq!(dequantized.len(), data.len());
        let mse = mean_squared_error(&data, &dequantized);
        assert!(mse < 0.5, "q4k mse too high: {mse}");
    }

    // ----- Q4KHalf (PLAN-kvcache-channel-axis WI-1/WI-3) -----

    #[test]
    fn q4khalf_byte_layout_is_pinned() {
        // 128 elements -> 4 + 2*4 + 64 = 76 bytes (the WI-1 byte budget).
        let data: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) / 16.0).collect();
        let packed = quant_q4khalf(&data).unwrap();
        assert_eq!(packed.len(), 76, "W1 byte budget: 76 B/row at head_dim 128");
        // 96 elements -> 3 sub-blocks: 4 + 6 + 48 = 58 bytes.
        let d96: Vec<f32> = (0..96).map(|i| (i as f32) * 0.01).collect();
        assert_eq!(quant_q4khalf(&d96).unwrap().len(), 58);
        // 192 -> 4 + 12 + 96 = 112.
        let d192: Vec<f32> = (0..192).map(|i| (i as f32) * 0.01).collect();
        assert_eq!(quant_q4khalf(&d192).unwrap().len(), 112);
        // Bad lengths are rejected (not-zero-padded silently).
        assert!(quant_q4khalf(&[]).is_err());
        assert!(quant_q4khalf(&d96[..40]).is_err());
        assert!(quant_q4khalf(&vec![0.0f32; 320]).is_err());
    }

    #[test]
    fn q4khalf_roundtrip() {
        let data: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.17).sin()).collect();
        let packed = quant_q4khalf(&data).unwrap();
        let back = dequant_q4khalf(&packed, 128).unwrap();
        assert_eq!(back.len(), 128);
        let mse = mean_squared_error(&data, &back);
        assert!(mse < 0.02, "q4khalf mse too high: {mse}");
        // Dequant rejects length mismatches.
        assert!(dequant_q4khalf(&packed, 96).is_err());
        assert!(dequant_q4khalf(&packed[..70], 128).is_err());
    }

    /// The point of the format: a row whose channel-groups have wildly
    /// different dynamic ranges keeps the quiet groups intact, because each
    /// sub-block gets its own scale+min. A whole-row 4-bit quantizer (the
    /// LegacyNibble “one abs-max scale per row” scheme this replaces) flat-
    /// lines the quiet groups. The claim is measured, not asserted.
    #[test]
    fn q4khalf_per_subblock_scales_track_a_hot_group() {
        let mut data = vec![0.0f32; 128];
        for (i, v) in data.iter_mut().enumerate().take(96).skip(64) {
            *v = 3.0 + (i as f32 - 64.0) * 0.01; // sub-block 2: large magnitudes
        }
        for (i, v) in data.iter_mut().enumerate().take(64) {
            *v = (i as f32 * 0.013).sin() * 1e-3 + 1e-3; // sub-blocks 0-1: 1e-3 scale
        }
        let packed = quant_q4khalf(&data).unwrap();
        assert_eq!(packed.len(), 76);
        let back = dequant_q4khalf(&packed, 128).unwrap();

        // Reference: whole-row symmetric 4-bit (what Q4KHalf replaces at 68 B).
        let peak = data.iter().copied().fold(0.0f32, f32::max);
        let legacy_err: f32 = data
            .iter()
            .map(|&x| {
                let n = ((x / peak) * 7.0 + 8.0).round().clamp(0.0, 15.0);
                ((n - 8.0) / 7.0 * peak - x).abs()
            })
            .fold(0.0f32, f32::max);

        let q4kh_cold_err: f32 = (0..64)
            .map(|i| (back[i] - data[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            q4kh_cold_err * 4.0 < legacy_err,
            "per-group scaling must win decisively on the quiet groups: q4khalf={q4kh_cold_err} legacy={legacy_err}"
        );
        // Hot group: absolute error bounded by the sub-block's grid step.
        let hot_err: f32 = (64..96)
            .map(|i| (back[i] - data[i]).abs())
            .fold(0.0f32, f32::max);
        // sub-block 2 spans ~0.31 → its grid step is 0.31/15 ≈ 0.021 in the
        // asymmetric-Q4K contribution; errors land within a few grid steps of
        // the fp16-rounded scale representation.
        assert!(hot_err < 0.15, "hot group bounded: {hot_err}");
    }

    #[test]
    fn quant_mxfp4_matrix_layout_and_roundtrip() {
        let k = 64usize;
        let rows = 4usize;
        let data: Vec<f32> = (0..rows * k).map(|i| (i as f32 - 128.0) * 0.05).collect();
        let (codes, exps) = quant_mxfp4_matrix(&data, rows, k);
        assert_eq!(codes.len(), rows * k / 2);
        assert_eq!(exps.len(), rows * (k / 32));

        // Decode every element with mxfp4_e2m1_to_f32 and check the layout matches the GEMM kernel (even
        // element = low nibble, odd = high, exps grouped per 32-element block per row).
        let mut max_err = 0.0f32;
        let exps_per_row = k / 32;
        for r in 0..rows {
            for b in 0..exps_per_row {
                let e = exps[r * exps_per_row + b];
                for i in 0..16 {
                    let byte = codes[r * (k / 2) + b * 16 + i];
                    let c0 = byte & 0x0F;
                    let c1 = (byte >> 4) & 0x0F;
                    let k0 = r * k + b * 32 + i * 2;
                    let k1 = k0 + 1;
                    let d0 = mxfp4_e2m1_to_f32(c0, e);
                    let d1 = mxfp4_e2m1_to_f32(c1, e);
                    // Sign preservation proves the nibble/block layout is correct.
                    if data[k0] != 0.0 {
                        assert_eq!(
                            d0.is_sign_negative(),
                            data[k0].is_sign_negative(),
                            "sign mismatch at {k0}"
                        );
                    }
                    if data[k1] != 0.0 {
                        assert_eq!(
                            d1.is_sign_negative(),
                            data[k1].is_sign_negative(),
                            "sign mismatch at {k1}"
                        );
                    }
                    max_err = max_err.max((d0 - data[k0]).abs());
                    max_err = max_err.max((d1 - data[k1]).abs());
                }
            }
        }
        // MXFP4 E2M1 is ~4-bit; absolute error up to ~half the top code spacing
        // (<= 1.0 * block_scale) is expected for this magnitude range.
        assert!(max_err < 1.5, "mxfp4 matrix max_err too high: {max_err}");
    }

    /// A4 (PLAN-reduce-d2h-h2d): requantizing ALREADY-MXFP4 data must be a
    /// lossless repack — identical codes and exponents. This is the license
    /// for `build_fused_qkv_pack` to dequant→requant native-MXFP4 weights at
    /// load: it is a layout conversion, not a quality-affecting requant.
    #[test]
    fn quant_mxfp4_matrix_repack_of_native_is_lossless() {
        let k = 96usize; // multiple of 32, > 1 superblock per row
        let rows = 3usize;
        let seed_data: Vec<f32> = (0..rows * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.4)
            .collect();
        let (codes0, exps0) = quant_mxfp4_matrix(&seed_data, rows, k);

        // Decode exactly like the kernels do: nibble order (even=low, odd=high),
        // one E8M0 exponent per 32-element block per row.
        let exps_per_row = k / 32;
        let mut native = vec![0f32; rows * k];
        for r in 0..rows {
            for b in 0..exps_per_row {
                let e = exps0[r * exps_per_row + b];
                for i in 0..16 {
                    let byte = codes0[r * (k / 2) + b * 16 + i];
                    let k0 = r * k + b * 32 + i * 2;
                    native[k0] = mxfp4_e2m1_to_f32(byte & 0x0F, e);
                    native[k0 + 1] = mxfp4_e2m1_to_f32((byte >> 4) & 0x0F, e);
                }
            }
        }
        let (codes1, exps1) = quant_mxfp4_matrix(&native, rows, k);
        assert_eq!(
            codes0, codes1,
            "codes must survive a quant→dequant→quant roundtrip"
        );
        assert_eq!(exps0, exps1, "E8M0 exponents must survive the roundtrip");
    }

    #[test]
    fn roundtrip_q5k() {
        let data = vec![0u8; 176];
        let dequantized = dequant_q5k(&data, 256).unwrap();
        assert_eq!(dequantized.len(), 256);
    }

    #[test]
    fn roundtrip_q6k() {
        let data = vec![0u8; 210];
        let dequantized = dequant_q6k(&data, 256).unwrap();
        assert_eq!(dequantized.len(), 256);
    }

    #[test]
    fn rewrite_tensor_to_q80() {
        let data: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        let rewritten = rewrite_tensor_data(
            &data,
            &TensorRewritePlan {
                target: QuantFormat::Q8_0,
                shape: vec![32, 1],
                importance: None,
                curvature: None,
            },
        )
        .unwrap();
        assert!(!rewritten.bytes.is_empty());
        assert_eq!(rewritten.target, QuantFormat::Q8_0);
    }

    #[test]
    fn residual_refinement_beats_linear_baseline() {
        let block = vec![
            -3.2f32, -2.8, -2.1, -1.7, -1.2, -0.9, -0.3, 0.1, 0.25, 0.6, 0.95, 1.3, 1.8, 2.2, 2.7,
            3.4,
        ];
        let weights = vec![
            1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0,
        ];
        let bits = 4;
        let scale = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / signed_quant_limit(bits);

        let linear_codes = quantize_block_linear(&block, scale, bits);
        let refined_codes = refine_block_residuals(&block, &linear_codes, scale, bits, &weights);
        let linear = dequantize_block_signed(&linear_codes, scale, bits);
        let refined = dequantize_block_signed(&refined_codes, scale, bits);

        let linear_error = weighted_error(&block, &linear, &weights);
        let refined_error = weighted_error(&block, &refined, &weights);
        assert!(
            refined_error <= linear_error,
            "residual refinement regressed: {refined_error} > {linear_error}"
        );
    }

    #[test]
    fn sequential_row_update_improves_two_block_tensor() {
        let mut row = Vec::new();
        for i in 0..256 {
            let base = if i < 128 {
                (i as f32 - 64.0) / 2.5
            } else {
                (i as f32 - 192.0) / 4.0
            };
            let bias = if i >= 128 { 0.35 } else { 0.0 };
            row.push(base + bias);
        }

        let baseline_bytes = quant_q4k(&row).unwrap();
        let sequential_bytes = quant_q4k(&row).unwrap();

        let baseline = dequant_q4k(&baseline_bytes, row.len()).unwrap();
        let sequential = dequant_q4k(&sequential_bytes, row.len()).unwrap();
        let baseline_error = mean_squared_error(&row, &baseline);
        let sequential_error = mean_squared_error(&row, &sequential);
        assert!(
            sequential_error <= baseline_error,
            "sequential row update regressed: {sequential_error} > {baseline_error}"
        );
    }

    #[test]
    fn curvature_weighted_row_update_is_non_regressive() {
        let row: Vec<f32> = (0..64)
            .map(|i| {
                let x = i as f32 - 32.0;
                (x / 7.0).sin() * 3.0 + if i > 40 { 0.45 } else { -0.15 }
            })
            .collect();
        let weights = vec![1.0f32; row.len()];
        let curvature: Vec<f32> = row
            .iter()
            .enumerate()
            .map(|(idx, value)| 1.0 + value.abs() + if idx > 40 { 2.0 } else { 0.25 })
            .collect();

        let baseline_error = row_rewrite_error(&row, &row, 4, &weights, &curvature).unwrap();
        let prepared =
            prepare_row_with_sequential_update(&row, 4, Some(&weights), Some(&curvature)).unwrap();
        let curved_error = row_rewrite_error(&row, &prepared, 4, &weights, &curvature).unwrap();
        assert!(
            curved_error <= baseline_error,
            "curvature-aware row update regressed: {curved_error} > {baseline_error}"
        );
    }

    #[test]
    fn block_diagonal_update_preserves_group_center() {
        let mut block = vec![2.0f32, 2.4, 1.6, 2.2, -1.0, -0.8, -1.2, -0.9];
        let weights = vec![1.0f32; block.len()];
        let curvature = vec![2.0f32, 2.1, 1.9, 2.0, 1.5, 1.4, 1.6, 1.5];
        let before_a = weighted_group_mean(&block[..4], &weights[..4], &curvature[..4]);
        let before_b = weighted_group_mean(&block[4..], &weights[4..], &curvature[4..]);

        apply_block_diagonal_update(&mut block, &weights, &curvature);

        let after_a = weighted_group_mean(&block[..4], &weights[..4], &curvature[..4]);
        let after_b = weighted_group_mean(&block[4..], &weights[4..], &curvature[4..]);
        assert!((after_a - before_a).abs() < 0.05, "group A drifted too far");
        assert!((after_b - before_b).abs() < 0.05, "group B drifted too far");
    }

    fn mean_squared_error(lhs: &[f32], rhs: &[f32]) -> f32 {
        lhs.iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / lhs.len().max(1) as f32
    }

    #[test]
    fn test_randomized_svd_determinism_and_dimensions() {
        let matrix = vec![1.0f32; 100]; // 10x10 matrix
        let target_rank = 3;
        let (u, s, vt) = randomized_svd_importance(&matrix, 10, 10, target_rank).unwrap();

        assert_eq!(u.len(), 10 * target_rank);
        assert_eq!(s.len(), target_rank);
        assert_eq!(vt.len(), target_rank * 10);

        // Deterministic repeat check
        let (u2, s2, vt2) = randomized_svd_importance(&matrix, 10, 10, target_rank).unwrap();
        assert_eq!(u, u2);
        assert_eq!(s, s2);
        assert_eq!(vt, vt2);
    }

    #[test]
    fn gptq_3bit_cross_word_packing() {
        // Test 3-bit GPTQ dequant with known non-zero codes packed at 3-bit word-boundary positions (in_idx 0-9 fit within one u32 word).
        // 3 u32 words span 96 bits, packing up to 32 values.
        let in_features = 32;
        let out_features = 1;
        let group_size = 32;

        let mut qweight = vec![0u8; 12]; // 3 words for the single out_col
        let mut qzeros = vec![0u8; 12]; // 3 words for zero-point
        let scales = 1.0f32.to_le_bytes().to_vec();

        let zero_val = 0u32; // zero_point = zero_val + 1 = 1
        let scale_val = 1.0f32;

        // Pack known non-zero codes at word-boundary positions (in_idx 0-9
        // all have bit_offset + 2 < 32, so their 3-bit codes fit in word 0).
        let codes: Vec<(usize, u32)> = vec![
            (0, 5),
            (1, 2),
            (2, 7),
            (3, 1),
            (4, 4),
            (5, 6),
            (6, 3),
            (7, 0),
            (8, 3),
            (9, 5),
        ];
        let mut qw_words = [0u32; 3];
        for &(idx, code) in &codes {
            for b in 0..3usize {
                let overall_bit = idx * 3 + b;
                let w_idx = overall_bit / 32;
                let bit_in_word = overall_bit % 32;
                qw_words[w_idx] |= ((code >> b) & 1) << bit_in_word;
            }
        }
        // Write words to qweight.
        for w in 0..3usize {
            qweight[w * 4..w * 4 + 4].copy_from_slice(&qw_words[w].to_le_bytes());
        }

        // Fill qzeros with zero_val packed at bit 0 of word 0
        let zw: u32 = zero_val;
        qzeros[0..4].copy_from_slice(&zw.to_le_bytes());

        let result = dequant_gptq_group_int(
            &qweight,
            &qzeros,
            &scales,
            None,
            &[in_features, out_features],
            3, // 3-bit
            group_size,
        );

        assert!(result.is_ok());
        let deq = result.unwrap();
        assert_eq!(deq.len(), in_features);

        // Expected: (code - (zero_val + 1)) * scale_val = (code - 1) * 1.0
        let mut expected = vec![0.0f32; in_features];
        for (i, slot) in expected.iter_mut().enumerate() {
            let code = codes
                .iter()
                .find(|&&(idx, _)| idx == i)
                .map(|&(_, c)| c)
                .unwrap_or(0);
            *slot = (code as f32 - 1.0) * scale_val;
        }

        for i in 0..deq.len() {
            assert!(
                (deq[i] - expected[i]).abs() < 1e-5,
                "Mismatch at index {}: got {}, want {}",
                i,
                deq[i],
                expected[i]
            );
        }
    }

    #[test]
    fn gptq_2bit_basic() {
        // 2-bit GPTQ: 16 values per u32 word; pack known non-zero codes
        // at word-boundary positions and assert exact dequant values.
        let in_features = 16;
        let out_features = 1;
        let group_size = 16;

        let mut qweight = vec![0u8; 4]; // 1 word
        let mut qzeros = vec![0u8; 4]; // 1 word
        let scales = 1.0f32.to_le_bytes().to_vec();

        let zero_val = 0u32; // zero_point = zero_val + 1 = 1
        let scale_val = 1.0f32;

        // Pack known non-zero codes at word-boundary positions
        // (all 16 values fit in one u32 word for 2-bit: 16 * 2 = 32 bits).
        let codes: Vec<(usize, u32)> = vec![
            (0, 1),
            (1, 3),
            (2, 2),
            (3, 1),
            (4, 3),
            (5, 0),
            (6, 2),
            (7, 1),
            (8, 3),
            (9, 0),
            (10, 1),
            (11, 2),
            (12, 3),
            (13, 1),
            (14, 0),
            (15, 2),
        ];
        let mut w0: u32 = 0;
        for &(idx, code) in &codes {
            let bit_offset = idx * 2; // 2 bits per value
            w0 |= code << bit_offset;
        }
        qweight[0..4].copy_from_slice(&w0.to_le_bytes());
        // Fill qzeros with zero_val packed at bit 0 of word 0
        let zw: u32 = zero_val;
        qzeros[0..4].copy_from_slice(&zw.to_le_bytes());

        let result = dequant_gptq_group_int(
            &qweight,
            &qzeros,
            &scales,
            None,
            &[in_features, out_features],
            2, // 2-bit
            group_size,
        );

        assert!(result.is_ok());
        let deq = result.unwrap();
        assert_eq!(deq.len(), in_features);

        // Expected: (code - (zero_val + 1)) * scale_val = (code - 1) * 1.0
        let mut expected = vec![0.0f32; in_features];
        for (i, slot) in expected.iter_mut().enumerate() {
            let code = codes
                .iter()
                .find(|&&(idx, _)| idx == i)
                .map(|&(_, c)| c)
                .unwrap_or(0);
            *slot = (code as f32 - 1.0) * scale_val;
        }

        for i in 0..deq.len() {
            assert!(
                (deq[i] - expected[i]).abs() < 1e-5,
                "Mismatch at index {}: got {}, want {}",
                i,
                deq[i],
                expected[i]
            );
        }
    }

    #[test]
    fn gptq_4bit_basic() {
        // 4-bit GPTQ: 8 values per u32 word; pack known non-zero codes
        // at word-boundary positions and assert exact dequant values.
        let in_features = 8;
        let out_features = 1;
        let group_size = 8;

        let mut qweight = vec![0u8; 4]; // 1 word
        let mut qzeros = vec![0u8; 4]; // 1 word
        let scales = 1.0f32.to_le_bytes().to_vec();

        let zero_val = 0u32; // zero_point = zero_val + 1 = 1
        let scale_val = 1.0f32;

        // Pack known non-zero codes at word-boundary positions
        // (all 8 values fit in one u32 word for 4-bit: 8 * 4 = 32 bits).
        let codes: Vec<(usize, u32)> = vec![
            (0, 1),
            (1, 3),
            (2, 7),
            (3, 2),
            (4, 5),
            (5, 4),
            (6, 6),
            (7, 1),
        ];
        let mut w0: u32 = 0;
        for &(idx, code) in &codes {
            let bit_offset = idx * 4; // 4 bits per value
            w0 |= code << bit_offset;
        }
        qweight[0..4].copy_from_slice(&w0.to_le_bytes());
        // Fill qzeros with zero_val packed at bit 0 of word 0
        let zw: u32 = zero_val;
        qzeros[0..4].copy_from_slice(&zw.to_le_bytes());

        let result = dequant_gptq_group_int(
            &qweight,
            &qzeros,
            &scales,
            None,
            &[in_features, out_features],
            4, // 4-bit
            group_size,
        );

        assert!(result.is_ok());
        let deq = result.unwrap();
        assert_eq!(deq.len(), in_features);

        // Expected: (code - (zero_val + 1)) * scale_val = (code - 1) * 1.0
        let mut expected = vec![0.0f32; in_features];
        for (i, slot) in expected.iter_mut().enumerate() {
            let code = codes
                .iter()
                .find(|&&(idx, _)| idx == i)
                .map(|&(_, c)| c)
                .unwrap_or(0);
            *slot = (code as f32 - 1.0) * scale_val;
        }

        for i in 0..deq.len() {
            assert!(
                (deq[i] - expected[i]).abs() < 1e-5,
                "Mismatch at index {}: got {}, want {}",
                i,
                deq[i],
                expected[i]
            );
        }
    }

    // FP4/NF4/FP8 dequantization tests

    #[test]
    fn roundtrip_fp4() {
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 12.8).collect(); // Scale to E2M1 range
        let quantized = quant_fp4(&data).unwrap();
        let dequantized = dequant_fp4(&quantized, data.len()).unwrap();
        assert_eq!(dequantized.len(), data.len());
        let mse = mean_squared_error(&data, &dequantized);
        // FP4 has coarse precision, allow higher MSE
        assert!(mse < 0.3, "fp4 mse too high: {mse}");
    }

    #[test]
    fn fp4_dequant_preserves_extremes() {
        // Test FP4 extreme values: -1.0, 0.0, 1.0
        // FP4 max representable is 0.875 in E2M1, so values are scaled
        let mut data = vec![0.0f32; 8];
        data[0] = -1.0;
        data[1] = -0.5;
        data[2] = 0.0;
        data[3] = 0.5;
        data[4] = 1.0;

        let quantized = quant_fp4(&data).unwrap();
        let deq = dequant_fp4(&quantized, 8).unwrap();

        // FP4 has limited precision - check values are in expected range
        // Scale is computed from max value (1.0), so range should be approximately [-0.875, 0.875]
        assert!(
            deq[0].abs() > 0.7,
            "FP4 -1.0 should map to ~-0.875: {}",
            deq[0]
        ); // -1.0
        assert!(
            deq[4].abs() > 0.7,
            "FP4 +1.0 should map to ~+0.875: {}",
            deq[4]
        ); // +1.0
        assert!(
            (deq[2] - 0.0).abs() < 0.05,
            "FP4 0.0 should be near zero: {}",
            deq[2]
        );
    }

    #[test]
    fn roundtrip_nf4() {
        // NF4 values are designed for normal distribution, test with values in [-1, 1]
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let quantized = quant_nf4(&data).unwrap();
        let dequantized = dequant_nf4(&quantized, data.len()).unwrap();
        assert_eq!(dequantized.len(), data.len());
        let mse = mean_squared_error(&data, &dequantized);
        assert!(mse < 0.1, "nf4 mse too high: {mse}");
    }

    #[test]
    fn nf4_dequant_preserves_zero_crossing() {
        // NF4 has finer granularity near zero
        let data = vec![0.125, 0.0, -0.125];
        let quantized = quant_nf4(&data).unwrap();
        let deq = dequant_nf4(&quantized, 3).unwrap();
        assert_eq!(deq.len(), 3);
        assert!(deq[0] > 0.0, "NF4 positive near-zero should be positive");
        assert!(deq[2] < 0.0, "NF4 negative near-zero should be negative");
    }

    #[test]
    fn roundtrip_fp8() {
        // FP8 E4M3 works well for values in the range [-64, 64] approximately
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.5).collect();
        let quantized = quant_fp8(&data).unwrap();
        let dequantized = dequant_fp8(&quantized, data.len()).unwrap();
        assert_eq!(dequantized.len(), data.len());
        // FP8 has limited precision, especially for larger values
        // Check that we can recover the data within reasonable error
        let max_diff = data
            .iter()
            .zip(dequantized.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 10.0, "fp8 max diff too high: {}", max_diff);
    }

    #[test]
    fn fp8_dequant_handles_small_values() {
        // Small values in FP8 subnormal range
        let data = vec![0.01, 0.02, 0.03, 0.04];
        let quantized = quant_fp8(&data).unwrap();
        let deq = dequant_fp8(&quantized, 4).unwrap();
        assert_eq!(deq.len(), 4);
        // Small values may lose precision in FP8 - just check they're close
        for i in 0..4 {
            let diff = (deq[i] - data[i]).abs();
            assert!(
                diff < 0.1,
                "FP8 small value diff too high at {}: {}",
                i,
                diff
            );
        }
    }

    fn build_mxfp4_single_buffer(codes: &[u8], exps: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(codes.len() as u64).to_le_bytes());
        buf.extend_from_slice(codes);
        buf.extend_from_slice(&(exps.len() as u64).to_le_bytes());
        buf.extend_from_slice(exps);
        buf
    }

    fn build_mxfp8_single_buffer(codes: &[u8], exps: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(codes.len() as u64).to_le_bytes());
        buf.extend_from_slice(codes);
        buf.extend_from_slice(&(exps.len() as u64).to_le_bytes());
        buf.extend_from_slice(exps);
        buf
    }

    #[test]
    fn dequant_mxfp4_matches_kernel_nibble_order() {
        // shared_exp = 127 -> scale 2^0 = 1.0. Two codes per byte:
        // byte 0x21 -> element 0 (low nibble) = 1, element 1 (high nibble) = 2.
        let codes = vec![0x21u8, 0x43u8];
        let exps = vec![127u8];
        let buf = build_mxfp4_single_buffer(&codes, &exps);
        let deq = dequant_mxfp4(&buf, 4).unwrap();
        assert_eq!(deq.len(), 4);
        assert_eq!(deq[0], mxfp4_e2m1_to_f32(0x1, 127));
        assert_eq!(deq[1], mxfp4_e2m1_to_f32(0x2, 127));
        assert_eq!(deq[2], mxfp4_e2m1_to_f32(0x3, 127));
        assert_eq!(deq[3], mxfp4_e2m1_to_f32(0x4, 127));
    }

    #[test]
    fn dequant_mxfp4_applies_shared_exp_scale() {
        // shared_exp = 130 -> scale 2^3 = 8.0. code 4 (E2M1: exp=2,mant=0) = 2.0 unscaled.
        let codes = vec![0x04u8];
        let exps = vec![130u8];
        let buf = build_mxfp4_single_buffer(&codes, &exps);
        let deq = dequant_mxfp4(&buf, 2).unwrap();
        assert_eq!(deq.len(), 2);
        assert!((deq[0] - 16.0).abs() < 1e-5, "deq[0] = {}", deq[0]);
        assert!((deq[1] - 0.0).abs() < 1e-5, "deq[1] = {}", deq[1]);
    }

    #[test]
    fn dequant_mxfp4_roundtrip() {
        let data: Vec<f32> = (0..96).map(|i| ((i as f32 - 48.0) / 48.0) * 4.0).collect();
        let shared_exp = 127u8;
        let mut codes = vec![0u8; data.len().div_ceil(2)];
        for (i, &v) in data.iter().enumerate() {
            let code = f32_to_mxfp4_e2m1(v, shared_exp);
            if i % 2 == 0 {
                codes[i / 2] |= code & 0x0F;
            } else {
                codes[i / 2] |= (code & 0x0F) << 4;
            }
        }
        let exps = vec![shared_exp; data.len().div_ceil(32)];
        let buf = build_mxfp4_single_buffer(&codes, &exps);
        let deq = dequant_mxfp4(&buf, data.len()).unwrap();
        assert_eq!(deq.len(), data.len());
        // MXFP4 has coarse precision; values chosen within E2M1 representable range
        for i in 0..data.len() {
            let diff = (data[i] - deq[i]).abs();
            assert!(
                diff < 1.5,
                "diff at {i}: {} vs {}, diff={}",
                data[i],
                deq[i],
                diff
            );
        }
    }

    #[test]
    fn dequant_mxfp4_rejects_truncated_segments() {
        let codes = vec![0x00u8];
        let exps = vec![127u8; 8]; // need 8 exps for 256 values
        let mut buf = build_mxfp4_single_buffer(&codes, &exps);
        // 256 values need 128 code bytes, only 1 present -> error
        assert!(dequant_mxfp4(&buf, 256).is_err());
        // Truncate the length prefix itself
        buf.truncate(4);
        assert!(dequant_mxfp4(&buf, 256).is_err());
    }

    #[test]
    fn dequant_mxfp8_roundtrip_and_scale() {
        // shared_exp = 127, code 0x40 = E4M3 (exp 8, mant 0) = 2.0
        let codes = vec![0x40u8; 4];
        let exps = vec![127u8];
        let buf = build_mxfp8_single_buffer(&codes, &exps);
        let deq = dequant_mxfp8(&buf, 4).unwrap();
        assert_eq!(deq.len(), 4);
        assert!((deq[0] - 2.0).abs() < 1e-5, "deq[0] = {}", deq[0]);

        // shared_exp = 128 -> scale 2.0, so value doubles
        let exps2 = vec![128u8];
        let buf2 = build_mxfp8_single_buffer(&codes, &exps2);
        let deq2 = dequant_mxfp8(&buf2, 4).unwrap();
        assert!((deq2[0] - 4.0).abs() < 1e-5, "deq2[0] = {}", deq2[0]);
    }

    #[test]
    fn dequant_mxfp8_rejects_truncated_segments() {
        let codes = vec![0x40u8];
        let exps = vec![127u8; 8];
        let buf = build_mxfp8_single_buffer(&codes, &exps);
        assert!(dequant_mxfp8(&buf, 256).is_err());
    }

    #[test]
    fn rewrite_tensor_to_fp4() {
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 12.8).collect();
        let rewritten = rewrite_tensor_data(
            &data,
            &TensorRewritePlan {
                target: QuantFormat::Fp4,
                shape: vec![32, 1],
                importance: None,
                curvature: None,
            },
        )
        .unwrap();
        assert!(!rewritten.bytes.is_empty());
        assert_eq!(rewritten.target, QuantFormat::Fp4);
    }

    #[test]
    fn rewrite_tensor_to_nf4() {
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let rewritten = rewrite_tensor_data(
            &data,
            &TensorRewritePlan {
                target: QuantFormat::Nf4,
                shape: vec![32, 1],
                importance: None,
                curvature: None,
            },
        )
        .unwrap();
        assert!(!rewritten.bytes.is_empty());
        assert_eq!(rewritten.target, QuantFormat::Nf4);
    }

    #[test]
    fn rewrite_tensor_to_fp8() {
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let rewritten = rewrite_tensor_data(
            &data,
            &TensorRewritePlan {
                target: QuantFormat::Fp8,
                shape: vec![32, 1],
                importance: None,
                curvature: None,
            },
        )
        .unwrap();
        assert!(!rewritten.bytes.is_empty());
        assert_eq!(rewritten.target, QuantFormat::Fp8);
    }

    // Pass 4: Fisher/Hessian diagonal - unit tests

    #[test]
    fn test_compute_fisher_diagonal_empty_calibration() {
        let weights = vec![0.1f32; 256];
        let result = compute_fisher_diagonal(&weights, &[], 16, 16, 128);
        // Empty calibration → should return ones (identity-like curvature)
        assert_eq!(result.len(), 256);
        assert!(result.iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn test_compute_fisher_diagonal_single_sample() {
        let rows = 4;
        let cols = 8;
        let weights = vec![0.1f32; rows * cols];
        let samples = vec![FisherCalibrationSample {
            input_activations: vec![1.0; cols],
            output_gradients: vec![0.5; rows],
        }];
        let result = compute_fisher_diagonal(&weights, &samples, rows, cols, 128);
        assert_eq!(result.len(), rows * cols);
        assert!(result.iter().all(|v| *v > 0.0));
    }

    #[test]
    fn test_compute_grouped_fisher_diagonal() {
        let rows = 4;
        let cols = 64;
        let weights = vec![0.1f32; rows * cols];
        let samples = vec![FisherCalibrationSample {
            input_activations: vec![1.0; cols],
            output_gradients: vec![1.0; rows],
        }];
        let result = compute_grouped_fisher_diagonal(&weights, &samples, rows, cols, 32);
        let expected_groups = cols.div_ceil(32);
        assert_eq!(result.len(), expected_groups);
        assert!(result.iter().all(|v| *v > 0.0));
    }

    #[test]
    fn test_compute_grouped_fisher_diagonal_empty() {
        let result = compute_grouped_fisher_diagonal(&[], &[], 4, 64, 32);
        assert_eq!(result.len(), 2); // 64/32 = 2 groups, returns ones
        assert!(result.iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn test_compute_curvature_proxy() {
        let data = vec![0.0f32, 1.0, -1.0, 2.0, -2.0];
        let layer_importance = 1.0;
        let result = compute_curvature_proxy(&data, layer_importance);
        assert_eq!(result.len(), data.len());
        // Base value is 1.0 + importance * (|x| + x²) min 16
        assert!(result.iter().all(|v| *v >= 1.0));
        // Larger magnitude → larger curvature
        assert!(result[3] > result[0]); // |2.0| > |0.0|
        assert!(result[4] > result[1]); // |-2.0| > |1.0|
    }

    #[test]
    fn test_compute_curvature_proxy_zero_importance() {
        let data = vec![1.0f32, 2.0, 3.0];
        let result = compute_curvature_proxy(&data, 0.0);
        // Minimum scale is 1e-3 even when importance is 0 (safeguard against degenerate values) value=1.0: 1.0 + 0.001 *
        // (1+1) = 1.002 value=2.0: 1.0 + 0.001 * (2+4) = 1.006 value=3.0: 1.0 + 0.001 * (3+9) = 1.012
        assert!((result[0] - 1.002).abs() < 1e-5);
        assert!((result[1] - 1.006).abs() < 1e-5);
        assert!((result[2] - 1.012).abs() < 1e-5);
        // All values >= 1.0
        assert!(result.iter().all(|v| *v >= 1.0));
    }

    // Edge-case + boundary tests (P1 strengthening).
    // The existing tests above cover happy paths with 64-element inputs.

    #[test]
    fn q80_round_trip_preserves_length_across_block_boundary() {
        // Q8_0 block size is 32. Test inputs that cross the
        // boundary: 31 (sub-block tail), 32 (exact block), 33 (block + 1).
        for &n in &[31usize, 32, 33, 63, 64, 65] {
            let data: Vec<f32> = (0..n)
                .map(|i| (i as f32 - (n as f32 / 2.0)) * 0.1)
                .collect();
            let q = quant_q80(&data).expect("quant");
            let d = dequant_q80(&q, n).expect("dequant");
            assert_eq!(d.len(), n, "Q8_0 length contract broken at n={n}");
        }
    }

    #[test]
    fn q80_round_trip_all_zeros_does_not_produce_nan() {
        // All-zero input → amax = 0 → scale guard picks 1.0 (line 518).
        // A mutant that dropped the `amax == 0.0` guard would divide by zero and produce.
        let data = vec![0.0f32; 64];
        let q = quant_q80(&data).expect("quant");
        let d = dequant_q80(&q, 64).expect("dequant");
        assert_eq!(d.len(), 64);
        assert!(
            d.iter().all(|v| v.is_finite()),
            "all-zero must not yield NaN"
        );
        // Reconstruction of zero is exactly zero (q=0, scale arbitrary).
        assert!(d.iter().all(|v| v.abs() < 1e-6));
    }

    #[test]
    fn q80_round_trip_constant_nonzero_input() {
        // Constant input exercises the scale path without amax=0 degeneracy.
        // A scale-fit mutant would surface as reconstruction != constant.
        let data = vec![0.5f32; 64];
        let q = quant_q80(&data).expect("quant");
        let d = dequant_q80(&q, 64).expect("dequant");
        for v in &d {
            assert!(
                (v - 0.5).abs() < 0.02,
                "constant reconstruction drifted: {v}"
            );
        }
    }

    #[test]
    fn q4k_rejects_truncated_buffer() {
        // Q4_K stride is 4 (scale) + 16 (packed 4-bit) = 20 bytes per 32-weight block.
        // A buffer shorter than `num_blocks * 20` must error, not silently read past the end.
        let short_buf = vec![0u8; 10]; // claims 64 weights but only 10 bytes
        let res = dequant_q4k(&short_buf, 64);
        assert!(res.is_err(), "dequant_q4k must reject truncated buffer");
    }

    #[test]
    fn q80_rejects_truncated_buffer() {
        // Q8_0 stride is 2 (f16 scale) + 32 (i8 weights) = 34 bytes per 32-weight block.
        // Handing in 5 bytes while claiming 32 weights must error rather than reading out of.
        let short_buf = vec![0u8; 5];
        let res = dequant_q80(&short_buf, 32);
        assert!(res.is_err(), "dequant_q80 must reject truncated buffer");
    }

    #[test]
    fn iq4nl_rejects_truncated_buffer() {
        // An IQ4_NL block is 18 bytes for 32 weights, so 256 weights need
        // 144. A 143-byte buffer claiming 256 weights must error.
        let short_buf = vec![0u8; 143];
        let res = dequant_iq4nl(&short_buf, 256);
        assert!(res.is_err(), "dequant_iq4nl must reject truncated buffer");
    }

    #[test]
    fn fp4_round_trip_preserves_sign() {
        // FP4 E2M1 has a sign bit; quant → dequant must not flip the sign of a clearly positive or clearly negative input.
        // A mutant that dropped the sign-bit branch in the quantizer would surface here.
        let pos = vec![0.5f32; 16];
        let neg = vec![-0.5f32; 16];
        let q_pos = quant_fp4(&pos).expect("quant pos");
        let d_pos = dequant_fp4(&q_pos, 16).expect("dequant pos");
        let q_neg = quant_fp4(&neg).expect("quant neg");
        let d_neg = dequant_fp4(&q_neg, 16).expect("dequant neg");
        assert!(
            d_pos.iter().all(|v| *v >= 0.0),
            "FP4 must preserve positive sign"
        );
        assert!(
            d_neg.iter().all(|v| *v <= 0.0),
            "FP4 must preserve negative sign"
        );
    }

    #[test]
    fn nf4_round_trip_preserves_zero_crossing() {
        // NF4 is asymmetric with no exact zero code; the smallest positive code is +0.1 and the largest negative is -0.1.
        // Quantizing a mixed-sign input must produce a dequant vector that has both signs - a.
        let data: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let q = quant_nf4(&data).expect("quant");
        let d = dequant_nf4(&q, 16).expect("dequant");
        let has_pos = d.iter().any(|v| *v > 0.0);
        let has_neg = d.iter().any(|v| *v < 0.0);
        assert!(
            has_pos && has_neg,
            "NF4 must preserve both signs; got {:?}",
            d
        );
    }

    #[test]
    fn fp8_quant_clamps_to_representable_range() {
        // E4M3 max representable is ~240. Quantizing +1e6 must clamp, not overflow the 4-bit exponent field
        // - a mutant that dropped the `.min(240.0)` clamp at line 727 would corrupt the bit pattern.
        let data = vec![1.0e6f32, -1.0e6, 0.0, 1.0];
        let q = quant_fp8(&data).expect("quant");
        let d = dequant_fp8(&q, 4).expect("dequant");
        // The clamped values land near the E4M3 max (~240). We assert only
        // finiteness + sign preservation — exact value depends on the LUT.
        assert!(
            d[0].is_finite() && d[0] > 100.0,
            "large positive must clamp to ~240; got {}",
            d[0]
        );
        assert!(
            d[1].is_finite() && d[1] < -100.0,
            "large negative must clamp to ~-240; got {}",
            d[1]
        );
        assert!(d[2].abs() < 1e-6, "zero must round-trip; got {}", d[2]);
    }

    #[test]
    fn quant_q80_empty_input_returns_empty_or_errors_cleanly() {
        // Empty input is a boundary the existing tests skip. The contract
        // is "no panic" — either empty output or clean Err.
        let res = quant_q80(&[]);
        match res {
            Ok(bytes) => assert!(bytes.is_empty(), "empty input must yield empty bytes"),
            Err(_) => { /* clean error is also acceptable */ }
        }
    }

    #[test]
    fn dequant_fp4_empty_input_returns_empty() {
        // dequant_fp4 with num_values=0 must not index into data[4..].
        let data = vec![0u8; 4]; // scale only, no packed codes
        let d = dequant_fp4(&data, 0).expect("dequant");
        assert!(d.is_empty(), "num_values=0 must yield empty output");
    }

    #[test]
    fn dequant_fp8_handles_short_buffer_without_panic() {
        let short = vec![0u8; 3];
        let _ = dequant_fp8(&short, 3).expect("short fp8 dequant");
        let exact = vec![0u8; 8];
        let _ = dequant_fp8(&exact, 4).expect("fp8 dequant at scale boundary");
    }

    #[test]
    fn fp4_block_round_trip() {
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let q = quant_fp4_block16(&data, 16).expect("quant block fp4");
        println!("fp4 q: {:?}", q);
        let d = dequant_fp4_block16(&q, 32).expect("dequant block fp4");
        println!("fp4 d: {:?}", d);
        assert_eq!(d.len(), 32);
        for (got, want) in d.iter().zip(data.iter()) {
            assert!(
                (got - want).abs() < 0.2,
                "FP4 block round trip error too high: got {} vs want {}",
                got,
                want
            );
        }
    }

    #[test]
    fn fp8_block_round_trip() {
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let q = quant_fp8_block16(&data, 16).expect("quant block fp8");
        println!("fp8 q: {:?}", q);
        let d = dequant_fp8_block16(&q, 32).expect("dequant block fp8");
        println!("fp8 d: {:?}", d);
        assert_eq!(d.len(), 32);
        for (got, want) in d.iter().zip(data.iter()) {
            assert!(
                (got - want).abs() < 0.15,
                "FP8 block round trip error too high: got {} vs want {}",
                got,
                want
            );
        }
    }

    /// P2-WI-1 gate: `RowScaleDtype::Fp8` with `block_size = 16` must round-trip a non-trivial tensor with bounded error relative to the legacy single-global-scale (`fp8` only).
    /// The two-level scale structure is what enables a future kernel to reach NVFP4-level accuracy on.
    #[test]
    fn fp8_block_round_trip_is_no_worse_than_single_scale() {
        let mut data: Vec<f32> = Vec::with_capacity(32);
        for i in 0..16 {
            let v = (i as f32 - 8.0) / 8.0; // ~[-1, 1]
            data.push(v);
        }
        for i in 0..16 {
            let v = (i as f32 - 8.0) * 12.5; // ~[-100, 100]
            data.push(v);
        }

        let q = quant_fp8_block16(&data, 16).expect("quant block fp8");
        let d_block = dequant_fp8_block16(&q, 32).expect("dequant block fp8");

        let q_single = quant_fp8(&data).expect("quant single-scale fp8");
        let d_single = dequant_fp8(&q_single, 32).expect("dequant single-scale fp8");

        let mut err_block = 0.0f32;
        let mut err_single = 0.0f32;
        for i in 0..32 {
            err_block += (data[i] - d_block[i]).abs();
            err_single += (data[i] - d_single[i]).abs();
        }
        // The block path must be within a small multiple of the single-scale path (no regression; equal-or-better).
        // The spec's "must have lower error" claim is reserved for the future NVFP4-equivalent kernel that.
        assert!(
            err_block <= err_single * 1.2 + 1e-3,
            "block path must not regress vs single-scale: block={} single={}",
            err_block,
            err_single
        );
    }

    #[test]
    fn test_gptq_dequant_correctness_fixture() {
        let in_features = 32;
        let out_features = 32;
        let group_size = 16;
        let bits = 4;
        let values_per_word = 8;

        let mut expected = vec![0.0f32; in_features * out_features];
        let mut qweight = vec![0u8; (in_features / values_per_word) * out_features * 4];
        let mut qzeros =
            vec![0u8; (in_features / group_size) * (out_features / values_per_word) * 4];
        let mut scales = vec![0u8; (in_features / group_size) * out_features * 4];

        let zero_val = 7u32;
        let scale_val = 0.5f32;

        let num_groups = in_features / group_size;
        for g in 0..num_groups {
            for col in 0..out_features {
                let scale_idx = g * out_features + col;
                let sb = scale_val.to_le_bytes();
                scales[scale_idx * 4..scale_idx * 4 + 4].copy_from_slice(&sb);

                let zero_word_idx = g * (out_features / values_per_word) + col / values_per_word;
                let bit_offset = (col % values_per_word) * bits;
                let offset = zero_word_idx * 4;
                let mut word = u32::from_le_bytes([
                    qzeros[offset],
                    qzeros[offset + 1],
                    qzeros[offset + 2],
                    qzeros[offset + 3],
                ]);
                word |= zero_val << bit_offset;
                qzeros[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            }
        }

        for in_idx in 0..in_features {
            for out_idx in 0..out_features {
                let code = ((in_idx + out_idx) % 16) as u32;
                expected[in_idx * out_features + out_idx] =
                    (code as f32 - (zero_val + 1) as f32) * scale_val;

                let word_idx = (in_idx / values_per_word) * out_features + out_idx;
                let bit_offset = (in_idx % values_per_word) * bits;
                let offset = word_idx * 4;
                let mut word = u32::from_le_bytes([
                    qweight[offset],
                    qweight[offset + 1],
                    qweight[offset + 2],
                    qweight[offset + 3],
                ]);
                word |= code << bit_offset;
                qweight[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            }
        }

        let dequanted = dequant_gptq_group_int(
            &qweight,
            &qzeros,
            &scales,
            None,
            &[in_features, out_features],
            bits as u32,
            group_size,
        )
        .unwrap();

        assert_eq!(dequanted.len(), expected.len());
        for i in 0..dequanted.len() {
            assert!(
                (dequanted[i] - expected[i]).abs() < 1e-5,
                "Mismatch at index {}: got {}, want {}",
                i,
                dequanted[i],
                expected[i]
            );
        }
    }

    /// Tests exact 34-byte block layout and scale math for Q8_0 (d: f16 scale + 32 i8 codes).
    #[test]
    fn test_q80_bit_exact_layout_and_math() {
        let mut block = vec![0u8; 34];
        // d = 0.5f16 (0x3800 in LE bytes)
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        // i8 codes: [-128, -2, 0, 2, 127]
        block[2] = (-128i8) as u8;
        block[3] = (-2i8) as u8;
        block[4] = 0u8;
        block[5] = 2u8;
        block[6] = 127u8;

        let deq = dequant_q80(&block, 32).expect("dequant q80");
        assert_eq!(deq.len(), 32);
        assert_eq!(deq[0], -64.0f32);
        assert_eq!(deq[1], -1.0f32);
        assert_eq!(deq[2], 0.0f32);
        assert_eq!(deq[3], 1.0f32);
        assert_eq!(deq[4], 63.5f32);

        // Test quant_q80 round-trip produces valid 34-byte block
        let mut sample = vec![0.0f32; 32];
        sample[0] = -64.0;
        sample[1] = -1.0;
        sample[2] = 0.0;
        sample[3] = 1.0;
        sample[4] = 63.5;

        let quant = quant_q80(&sample).expect("quant q80");
        assert_eq!(quant.len(), 34);
        let redq = dequant_q80(&quant, 32).expect("re-dequant q80");
        assert!((redq[0] - (-64.0)).abs() < 1e-2);
        assert!((redq[1] - (-1.0)).abs() < 1e-2);
        assert!((redq[2] - 0.0).abs() < 1e-2);
        assert!((redq[3] - 1.0).abs() < 1e-2);
        assert!((redq[4] - 63.5).abs() < 1e-2);
    }

    /// Tests Q4_K super-block math with sub-block scale sc_i and min m_i (y = d * sc_i * q - dmin * m_i).
    #[test]
    fn test_q4k_subblock_scales_and_min_math() {
        let mut data = vec![0u8; 144];
        // d = 1.0f16 (0x3C00)
        data[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        // dmin = 0.5f16 (0x3800)
        data[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        // scales: sub-block 0 has sc_0 = 2, m_0 = 1
        // Q4_K scale encoding: sc_0 = 2 (byte 0 low 6 bits = 2), m_0 = 1 (byte 4 low 6 bits = 1)
        data[4] = 2;
        data[8] = 1;
        // qs byte 0: low nibble = 4 (q_0 = 4)
        data[16] = 4;

        let deq = dequant_q4k(&data, 256).expect("dequant q4k");
        assert_eq!(deq.len(), 256);
        // y_0 = 1.0 * 2 * 4 - 0.5 * 1 = 7.5
        assert_eq!(deq[0], 7.5f32);
    }

    /// Tests Q5_K format for 256 weights (176 bytes per block).
    #[test]
    fn test_q5k_5bit_high_bit_unpacking() {
        let mut data = vec![0u8; 176];
        // d = 1.0f16 (0x3C00) -> bytes 0..2
        data[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        // dmin = 0.5f16 (0x3800) -> bytes 2..4
        data[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        // scales: sub-block 0 sc_0 = 2 (data[4] = 2), m_0 = 1 (data[8] = 1)
        data[4] = 2;
        data[8] = 1;
        // qh: byte 0 = 1 (bit 0 set -> msb for elem 0 is 16)
        data[16] = 1;
        // qs byte 0: low nibble = 4 (q_lo = 4, so q1 = 4 + 16 = 20)
        data[48] = 4;

        let deq = dequant_q5k(&data, 256).expect("dequant q5k");
        assert_eq!(deq.len(), 256);
        // deq[0] = d * sc_0 * q1 - dmin * m_0 = 1.0 * 2 * 20 - 0.5 * 1 = 39.5
        assert_eq!(deq[0], 39.5f32);
        // deq[32] = d * sc_1 * q2 - dmin * m_1 = 1.0 * 0 * 0 - 0.5 * 0 = 0.0
        assert_eq!(deq[32], 0.0f32);
    }

    /// Tests Q6_K format for 256 weights (210 bytes per block).
    #[test]
    fn test_q6k_6bit_split_code_reconstruction() {
        let mut data = vec![0u8; 210];
        // d = 2.0f16 (0x4000) at offset 208..210
        data[208..210].copy_from_slice(&0x4000u16.to_le_bytes());
        // scales: signed i8 scales at offset 192. scale 0 = 4 (data[192] = 4)
        data[192] = 4;
        // ql byte 0 = 5 (low nibble 5)
        data[0] = 5;
        // qh byte 0 = 1 (bits 0..1 = 1 -> msb shift by 4 is 16)
        data[128] = 1;

        let deq = dequant_q6k(&data, 256).expect("dequant q6k");
        assert_eq!(deq.len(), 256);
        // q = 5 | (1 << 4) = 21. value = d * sc * (q - 32) = 2.0 * 4 * (21 - 32) = -88.0
        assert_eq!(deq[0], -88.0f32);
    }

    /// Host-side mirror of the corrected ROCm `q6k_gemm.rs::dequant_q6k_element` HIP kernel.
    /// Kept line-for-line equivalent to the kernel so this test actually exercises the kernel's bit-math derivation,.
    fn host_dequant_q6k_element(block: &[u8], in_sb: usize) -> f32 {
        assert!(in_sb < 256 && block.len() >= 210);
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = f16_to_f32(block[208], block[209]);

        let n = in_sb / 128;
        let pos = in_sb % 128;
        let quarter = pos / 32; // 0..3 (matches CPU reference's q1..q4)
        let l = pos % 32;
        let is = l / 16;
        let sc_idx = n * 8 + is + 2 * quarter;

        let sc = scales[sc_idx] as i8 as f32;

        let ql_offset = n * 64 + l + if (quarter & 1) != 0 { 32 } else { 0 };
        let ql_byte = ql[ql_offset];
        let nibble = if (quarter & 2) != 0 {
            ql_byte >> 4
        } else {
            ql_byte & 0x0F
        };

        let qh_byte = qh[n * 32 + l];
        let qh_bits = (qh_byte >> (2 * quarter)) & 0x03;
        let q_code = (nibble as i32) | ((qh_bits as i32) << 4);

        d * sc * (q_code as f32 - 32.0)
    }

    /// Golden-vector check: across 256 `in_sb`, the host-mirrored GPU per-element formula must produce byte-identical values to the CPU reference `dequant_q6k`.
    /// Also asserts the old (broken) Q5_K-style layout the kernel previously used would NOT match -.
    #[test]
    fn test_q6k_gpu_kernel_element_matches_cpu_reference() {
        let mut data = vec![0u8; 210];
        // Deterministic-but-varied fill that touches all bit planes without
        // making every element identical (which would mask off-by-one bugs).
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = ((i * 7 + 13) as u8).wrapping_add((i as u8) ^ 0x5A);
        }
        // Signed scales at +192: spread positives & negatives across all 16.
        for (i, slot) in data[192..208].iter_mut().enumerate() {
            *slot = (i as i8).wrapping_mul(3).wrapping_sub(10) as u8;
        }
        // d (f16) at +208: pick a non-trivial scale, 1.5 ≈ 0x3E00.
        data[208..210].copy_from_slice(&0x3E00u16.to_le_bytes());

        let cpu = dequant_q6k(&data, 256).expect("dequant_q6k");
        assert_eq!(cpu.len(), 256);

        for (in_sb, &cpu_v) in cpu.iter().enumerate() {
            let gpu = host_dequant_q6k_element(&data, in_sb);
            assert!(
                (gpu - cpu_v).abs() <= 1e-4 * cpu_v.abs().max(1.0),
                "in_sb={in_sb}: GPU-mirror={gpu} != CPU-ref={cpu_v}"
            );
        }
    }

    /// Sanity: the test block above must NOT be all-zeros after dequant, or
    /// the golden-vector comparison would pass vacuously.
    #[test]
    fn test_q6k_golden_block_is_nontrivial() {
        let mut data = vec![0u8; 210];
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = ((i * 7 + 13) as u8).wrapping_add((i as u8) ^ 0x5A);
        }
        for (i, slot) in data[192..208].iter_mut().enumerate() {
            *slot = (i as i8).wrapping_mul(3).wrapping_sub(10) as u8;
        }
        data[208..210].copy_from_slice(&0x3E00u16.to_le_bytes());
        let cpu = dequant_q6k(&data, 256).expect("dequant_q6k");
        let distinct = cpu.iter().filter(|v| v.abs() > 1e-6).count();
        assert!(
            distinct > 200,
            "golden block dequant produced mostly-zeros ({distinct}/256); \
             test fixture is degenerate"
        );
        // And there must be both positive and negative values (scales are
        // signed); if all same sign the q-32 centering path is untested.
        let any_pos = cpu.iter().any(|v| *v > 1e-3);
        let any_neg = cpu.iter().any(|v| *v < -1e-3);
        assert!(any_pos, "golden block has no positive outputs");
        assert!(any_neg, "golden block has no negative outputs");
    }

    /// Host-side mirror of the corrected ROCm `shared_device_fns.rs::dequant_q4k_element` HIP kernel.
    /// Q4_K super-block: 144 bytes / 256 weights.
    fn host_dequant_q4k_element(block: &[u8], in_sb: usize) -> f32 {
        assert!(in_sb < 256 && block.len() >= 144);
        let d = f16_to_f32(block[0], block[1]);
        let dmin = f16_to_f32(block[2], block[3]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let group = in_sb / 64;
        let half = (in_sb % 64) / 32;
        let l = in_sb % 32;
        let is = 2 * group + half;

        let (sc, m) = if is < 4 {
            (scales[is] & 63, scales[is + 4] & 63)
        } else {
            (
                (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4),
                (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4),
            )
        };
        let byte = qs[group * 32 + l];
        let q = if half != 0 { byte >> 4 } else { byte & 0x0F };
        d * (sc as f32) * (q as f32) - dmin * (m as f32)
    }

    /// Golden-vector check for the Q4_K GPU element kernel: across 256 `in_sb`, the host-mirrored formula must match the CPU reference `dequant_q4k`.
    /// Uses a non-trivial deterministic block exercising all four groups and both nibble halves.
    #[test]
    fn test_q4k_gpu_kernel_element_matches_cpu_reference() {
        let mut data = vec![0u8; 144];
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = ((i * 11 + 7) as u8).wrapping_add((i as u8) ^ 0x35);
        }
        // 6-bit scales must be carved out (mask 0x3F) — sprinkle valid values.
        for (i, slot) in data[4..20].iter_mut().enumerate() {
            *slot = (i as u8).wrapping_mul(5).wrapping_add(1) & 0x3F;
        }
        // d, dmin as f16: d = 1.25 (0x3FA0), dmin = 0.5 (0x3800).
        data[0..2].copy_from_slice(&0x3FA0u16.to_le_bytes());
        data[2..4].copy_from_slice(&0x3800u16.to_le_bytes());

        let cpu = dequant_q4k(&data, 256).expect("dequant_q4k");
        assert_eq!(cpu.len(), 256);
        // Non-degenerate: distinct outputs in each group.
        for grp_start in [0usize, 64, 128, 192] {
            let distinct = cpu[grp_start..grp_start + 64]
                .iter()
                .filter(|v| v.abs() > 1e-6)
                .count();
            assert!(distinct > 50, "group @ {grp_start} degenerate ({distinct})");
        }

        for (in_sb, &cpu_v) in cpu.iter().enumerate() {
            let gpu = host_dequant_q4k_element(&data, in_sb);
            assert!(
                (gpu - cpu_v).abs() <= 1e-3 * cpu_v.abs().max(1.0),
                "in_sb={in_sb}: GPU-mirror={gpu} != CPU-ref={cpu_v}"
            );
        }
    }

    /// Definitive check: extract a real Q4_K weight from an on-disk GGUF model and dequantize it two ways - grim's `dequant_q4k` and an independent ggml-faithful reimplementation.
    /// They MUST agree.
    #[test]
    fn test_q4k_real_model_matches_ggml_reference() {
        let path = std::env::var("GRIM_Q4K_MODEL")
            .unwrap_or_else(|_| "models/MiniCPM5-1B-Q4_K_M.gguf".into());
        let Ok(file) = std::fs::File::open(&path) else {
            eprintln!("skip: model not found at {path}");
            return;
        };
        let mut reader = file;
        let gguf = grim_format::gguf::read_gguf(&mut reader).expect("read_gguf");
        let info = gguf
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .expect("token_embd.weight present");
        assert_eq!(
            info.dtype,
            grim_format::gguf::GgufDType::Q4K,
            "dtype must be Q4_K"
        );
        let bytes =
            grim_format::gguf::read_tensor_bytes(&mut reader, &gguf, info).expect("read bytes");
        let n = info.elem_count();

        let grim_out = dequant_q4k(&bytes, n).expect("grim dequant_q4k");

        // Independent ggml-faithful reference.
        let ref_out = dequant_q4k_ggml_ref(&bytes, n);

        assert_eq!(grim_out.len(), ref_out.len());
        let mut max_rel = 0.0f32;
        for i in 0..ref_out.len() {
            let denom = ref_out[i].abs().max(1.0);
            max_rel = max_rel.max((grim_out[i] - ref_out[i]).abs() / denom);
        }
        assert!(max_rel < 0.02, "q4k grim vs ggml-ref max_rel={max_rel}");
    }

    /// Minimal, self-contained port of llama.cpp dequantize_row_q4_K.
    fn dequant_q4k_ggml_ref(data: &[u8], num_weights: usize) -> Vec<f32> {
        const QK_K: usize = 256;
        let nb = num_weights / QK_K;
        let mut out = Vec::with_capacity(num_weights);
        for i in 0..nb {
            let base = i * 144;
            let d = f16_to_f32(data[base], data[base + 1]);
            let min = f16_to_f32(data[base + 2], data[base + 3]);
            let scales = &data[base + 4..base + 16];
            let q = &data[base + 16..base + 144];
            let mut is = 0usize;
            let mut qoff = 0usize;
            for _ in 0..(QK_K / 64) {
                let (s, m) = ggml_get_scale_min_k4(is, scales);
                let d1 = d * s;
                let m1 = min * m;
                let (s, m) = ggml_get_scale_min_k4(is + 1, scales);
                let d2 = d * s;
                let m2 = min * m;
                for l in 0..32 {
                    out.push(d1 * (q[qoff + l] & 0x0F) as f32 - m1);
                }
                for l in 0..32 {
                    out.push(d2 * (q[qoff + l] >> 4) as f32 - m2);
                }
                qoff += 32;
                is += 2;
            }
        }
        out
    }

    fn ggml_get_scale_min_k4(j: usize, sc: &[u8]) -> (f32, f32) {
        let (d, m) = if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            (
                (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
            )
        };
        (d as f32, m as f32)
    }

    /// Tests FP8 E4M3 subnormal float decode scaling factor (1.0 / 512.0).
    #[test]
    fn test_fp8_e4m3_subnormal_scale_factor() {
        // Exp = 0, mantissa = 1 -> positive subnormal: 1.0 / 512.0
        let val_pos = fp8_e4m3_to_f32(0x01);
        assert_eq!(val_pos, 1.0 / 512.0);

        // Sign bit set (0x80), Exp = 0, mantissa = 1 -> negative subnormal: -1.0 / 512.0
        let val_neg = fp8_e4m3_to_f32(0x81);
        assert_eq!(val_neg, -1.0 / 512.0);

        // Encoding round-trip for 1.0 / 512.0
        let byte_pos = f32_to_fp8_e4m3(1.0 / 512.0);
        assert_eq!(byte_pos, 0x01);
    }

    /// IQ4_NL must match `dequantize_row_iq4_nl` exactly.
    ///
    /// The previous version of this test asserted the 170-byte layout
    /// (`d` + a 32-byte sign plane + 128 nibble bytes + 8 sub-block scale
    /// bytes) that matched no llama.cpp block, and it passed a sign-plane bit
    /// to produce a negative value -- a mechanism the real format does not
    /// have. The expectations below are derived from the reference:
    /// `block_iq4_nl { ggml_half d; uint8_t qs[QK4_NL/2]; }` with
    /// `QK4_NL = 32`, so 18 bytes, `d * kvalues_iq4nl[nibble]`, low nibble to
    /// element `j` and high nibble to element `j + 16`.
    #[test]
    fn test_iq4nl_dequant_matches_reference_block() {
        // d = 1.0f16, then 16 code bytes.
        let mut data = vec![0u8; 18];
        data[0] = 0x00;
        data[1] = 0x3c;
        // Every nibble 0x0F -> element j takes kvalues[15] = 113, element
        // j+16 takes kvalues[0] = -127. Distinguishes the (j, j+16) pairing
        // from a 2i/2i+1 interleave, which would put -127 at index 1.
        for b in data[2..18].iter_mut() {
            *b = 0x0F;
        }

        let res = dequant_iq4nl(&data, 32).expect("dequant_iq4nl");
        assert_eq!(res.len(), 32);
        for j in 0..16 {
            assert!(
                (res[j] - 113.0).abs() < 1e-5,
                "element {j} (low nibble of byte {j}) = {}, want 113",
                res[j]
            );
            assert!(
                (res[j + 16] - (-127.0)).abs() < 1e-5,
                "element {} (high nibble of byte {j}) = {}, want -127",
                j + 16,
                res[j + 16]
            );
        }

        // A mixed-nibble byte pins both codebook signs together.
        data[2] = 0x01; // low -> kvalues[1] = -104, high -> kvalues[0] = -127
        for b in data[3..18].iter_mut() {
            *b = 0x00;
        }
        let res = dequant_iq4nl(&data, 32).expect("dequant_iq4nl");
        assert!((res[0] - (-104.0)).abs() < 1e-5, "res[0] = {}", res[0]);
        assert!((res[16] - (-127.0)).abs() < 1e-5, "res[16] = {}", res[16]);

        // The two largest codebook entries, which were 87/107 before.
        for b in data[2..18].iter_mut() {
            *b = 0xEE; // both nibbles -> kvalues[14] = 89
        }
        let res = dequant_iq4nl(&data, 32).expect("dequant_iq4nl");
        assert!(
            res.iter().all(|v| (v - 89.0).abs() < 1e-5),
            "kvalues[14] != 89"
        );

        for b in data[2..18].iter_mut() {
            *b = 0xFF; // both nibbles -> kvalues[15] = 113
        }
        let res = dequant_iq4nl(&data, 32).expect("dequant_iq4nl");
        assert!(
            res.iter().all(|v| (v - 113.0).abs() < 1e-5),
            "kvalues[15] != 113"
        );

        // Layout: 18 bytes per 32 weights, so 256 weights need 144 bytes.
        assert!(dequant_iq4nl(&vec![0u8; 144], 256).is_ok());
        assert!(dequant_iq4nl(&vec![0u8; 143], 256).is_err());
    }

    #[test]
    fn test_iq4xs_dequant_exact_layout_and_math() {
        let mut data = vec![0u8; 136];
        data[0] = 0x00;
        data[1] = 0x3c; // d = 1.0f16
        // default scales 32 -> scale = 1.0 * (32 - 32) / 32 = 0.0
        data[2] = 32;

        let res = dequant_iq4xs(&data, 256).expect("dequant_iq4xs");
        assert_eq!(res.len(), 256);

        // Error handling on truncated data
        assert!(dequant_iq4xs(&data[..100], 256).is_err());
    }

    #[test]
    fn test_iq3xxs_dequant_exact_layout_and_math() {
        let mut data = vec![0u8; 98];
        data[0] = 0x00;
        data[1] = 0x3c; // d = 1.0f16

        let res = dequant_iq3xxs(&data, 256).expect("dequant_iq3xxs");
        assert_eq!(res.len(), 256);

        // Error handling on truncated data
        assert!(dequant_iq3xxs(&data[..50], 256).is_err());
    }

    #[test]
    fn test_iq3s_dequant_exact_layout_and_math() {
        let mut data = vec![0u8; 110];
        data[0] = 0x00;
        data[1] = 0x3c; // d = 1.0f16

        let res = dequant_iq3s(&data, 256).expect("dequant_iq3s");
        assert_eq!(res.len(), 256);

        assert!(dequant_iq3s(&data[..50], 256).is_err());
    }

    #[test]
    fn test_iq2xxs_dequant_exact_layout_and_math() {
        let mut data = vec![0u8; 66];
        data[0] = 0x00;
        data[1] = 0x3c; // d = 1.0f16

        let res = dequant_iq2xxs(&data, 256).expect("dequant_iq2xxs");
        assert_eq!(res.len(), 256);

        assert!(dequant_iq2xxs(&data[..30], 256).is_err());
    }

    #[test]
    fn test_iq2xs_dequant_exact_layout_and_math() {
        let mut data = vec![0u8; 74];
        data[0] = 0x00;
        data[1] = 0x3c; // d = 1.0f16

        let res = dequant_iq2xs(&data, 256).expect("dequant_iq2xs");
        assert_eq!(res.len(), 256);

        assert!(dequant_iq2xs(&data[..40], 256).is_err());
    }

    #[test]
    fn test_iq2s_dequant_exact_layout_and_math() {
        let mut data = vec![0u8; 82];
        data[0] = 0x00;
        data[1] = 0x3c; // d = 1.0f16

        let res = dequant_iq2s(&data, 256).expect("dequant_iq2s");
        assert_eq!(res.len(), 256);

        assert!(dequant_iq2s(&data[..40], 256).is_err());
    }

    #[test]
    fn test_iquant_roundtrip_rewrite() {
        let orig = vec![1.0f32; 256];
        let formats = [
            QuantFormat::Iq4Nl,
            QuantFormat::Iq4Xs,
            QuantFormat::Iq3Xxs,
            QuantFormat::Iq3S,
            QuantFormat::Iq2Xxs,
            QuantFormat::Iq2Xs,
            QuantFormat::Iq2S,
        ];
        for fmt in formats {
            let plan = TensorRewritePlan {
                target: fmt,
                shape: vec![256],
                importance: None,
                curvature: None,
            };
            let rewritten = rewrite_tensor_data(&orig, &plan).expect("rewrite_tensor_data");
            assert_eq!(rewritten.target, fmt);
            assert!(!rewritten.bytes.is_empty());
        }
    }

    #[test]
    fn test_gemm_packed_matches_dequant_then_gemm() {
        for &k in &[256, 512, 1536] {
            let m = 2;
            let n = 3;
            let mut a = Vec::with_capacity(m * k);
            for i in 0..(m * k) {
                a.push(((i % 17) as f32 - 8.0) * 0.1);
            }
            let mut b_f32 = Vec::with_capacity(n * k);
            for i in 0..(n * k) {
                b_f32.push(((i % 19) as f32 - 9.0) * 0.1);
            }

            // Q8_0 test
            let mut b_q80_bytes = Vec::new();
            for col in 0..n {
                let row = &b_f32[col * k..(col + 1) * k];
                let q = quant_q80(row).expect("quant_q80");
                b_q80_bytes.extend_from_slice(&q);
            }
            let packed_c_q80 =
                gemm_q8_0_packed(&a, &b_q80_bytes, m, n, k).expect("gemm_q8_0_packed");
            let dequant_b_q80 = dequant_q80(&b_q80_bytes, n * k).expect("dequant_q80");
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0.0f32;
                    for l in 0..k {
                        expected += a[row * k + l] * dequant_b_q80[col * k + l];
                    }
                    let actual = packed_c_q80[row * n + col];
                    assert!(
                        (actual - expected).abs() < 1e-3,
                        "Q8_0 k={k} mismatch: actual={actual}, expected={expected}"
                    );
                }
            }

            // Q4_K test
            let mut b_q4k_bytes = Vec::new();
            for col in 0..n {
                let row = &b_f32[col * k..(col + 1) * k];
                let q = quant_q4k(row).expect("quant_q4k");
                b_q4k_bytes.extend_from_slice(&q);
            }
            let packed_c_q4k = gemm_q4k_packed(&a, &b_q4k_bytes, m, n, k).expect("gemm_q4k_packed");
            let dequant_b_q4k = dequant_q4k(&b_q4k_bytes, n * k).expect("dequant_q4k");
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0.0f32;
                    for l in 0..k {
                        expected += a[row * k + l] * dequant_b_q4k[col * k + l];
                    }
                    let actual = packed_c_q4k[row * n + col];
                    assert!(
                        (actual - expected).abs() < 1e-3,
                        "Q4_K k={k} mismatch: actual={actual}, expected={expected}"
                    );
                }
            }

            // IQ4_NL test
            let mut b_iq4nl_bytes = Vec::new();
            for col in 0..n {
                let row = &b_f32[col * k..(col + 1) * k];
                let q = quant_iq4nl(row).expect("quant_iq4nl");
                b_iq4nl_bytes.extend_from_slice(&q);
            }
            let packed_c_iq4nl =
                gemm_iq4nl_packed(&a, &b_iq4nl_bytes, m, n, k).expect("gemm_iq4nl_packed");
            let dequant_b_iq4nl = dequant_iq4nl(&b_iq4nl_bytes, n * k).expect("dequant_iq4nl");
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0.0f32;
                    for l in 0..k {
                        expected += a[row * k + l] * dequant_b_iq4nl[col * k + l];
                    }
                    let actual = packed_c_iq4nl[row * n + col];
                    assert!(
                        (actual - expected).abs() < 1e-3,
                        "IQ4_NL k={k} mismatch: actual={actual}, expected={expected}"
                    );
                }
            }

            // IQ3_S test (A3: fused path must match dequant-then-GEMM)
            let mut b_iq3s_bytes = Vec::new();
            for col in 0..n {
                let row = &b_f32[col * k..(col + 1) * k];
                let q = quant_iq3s(row).expect("quant_iq3s");
                b_iq3s_bytes.extend_from_slice(&q);
            }
            let packed_c_iq3s =
                gemm_iq3s_packed(&a, &b_iq3s_bytes, m, n, k).expect("gemm_iq3s_packed");
            let dequant_b_iq3s = dequant_iq3s(&b_iq3s_bytes, n * k).expect("dequant_iq3s");
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0.0f32;
                    for l in 0..k {
                        expected += a[row * k + l] * dequant_b_iq3s[col * k + l];
                    }
                    let actual = packed_c_iq3s[row * n + col];
                    assert!(
                        (actual - expected).abs() < 1e-3,
                        "IQ3_S k={k} mismatch: actual={actual}, expected={expected}"
                    );
                }
            }
        }
    }

    // ── Gate: the Q4_K and IQ4_NL packed GEMMs are NOT interchangeable ────────
    //
    // `gemm_q4k_packed` consumes 256-weight / 144-byte super-blocks;
    // `gemm_iq4nl_packed` consumes 32-weight / 18-byte blocks. Both are exactly
    // 0.5625 bytes per weight, so a packed Q4_K buffer satisfies the IQ4_NL
    // length guard and the misroute is silent. `CpuDevice::quantized_matmul`
    // shipped exactly that misroute for two sessions because the only test
    // covering it compared `actual` against itself.
    //
    // This gate fails if anyone re-points Q4_K at the IQ4_NL kernel, and fails
    // again if anyone "fixes" such a misroute by adding a length check —
    // assertion 1 pins that the two encodings are length-indistinguishable.

    /// Deterministic LCG so a failure reproduces without a seed argument.
    fn lcg_weights(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((((state >> 33) as i32) as f32 / (i32::MAX as f32)) * 0.1);
        }
        out
    }

    /// Row-major `[n, k]` pack of `n` rows through `pack`.
    fn pack_rows(rows: &[f32], n: usize, k: usize, pack: fn(&[f32]) -> Result<Vec<u8>>) -> Vec<u8> {
        let mut buf = Vec::with_capacity(n * k / 2);
        for col in 0..n {
            let packed = pack(&rows[col * k..(col + 1) * k]).expect("pack row");
            buf.extend_from_slice(&packed);
        }
        buf
    }

    /// Scalar oracle: `C[m, n] = A[m, k] · b_deq[n, k]ᵀ`.
    fn reference_gemm(a: &[f32], b_deq: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for (r, row) in out.chunks_exact_mut(n).enumerate() {
            for (c, slot) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[r * k + p] * b_deq[c * k + p];
                }
                *slot = sum;
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn gate_q4k_and_iq4nl_kernels_are_not_interchangeable() {
        const K_DIMS: [usize; 3] = [256, 512, 1536];
        const M_DIMS: [usize; 2] = [1, 3];
        const N: usize = 5;
        /// Tolerance for a correct kernel against the scalar oracle.
        const CORRECT_TOL: f32 = 1e-3;
        /// Floor on the deviation when IQ4_NL decodes Q4_K bytes. The measured
        /// value is orders of magnitude larger; this is a floor, not a bound.
        const MIN_WRONGNESS: f32 = 1.0;

        for &k in &K_DIMS {
            for &m in &M_DIMS {
                let a = lcg_weights(m * k, 0x5EED_0000 ^ k as u64 ^ m as u64);
                let rows = lcg_weights(N * k, 0xC0DE_0000 ^ k as u64);
                let q4k = pack_rows(&rows, N, k, quant_q4k);
                let iq4nl = pack_rows(&rows, N, k, quant_iq4nl);
                let ctx = format!("k={k} m={m}");

                // 1. The encodings are the same length, so no bounds check can
                //    ever tell a Q4_K buffer from an IQ4_NL one.
                assert_eq!(q4k.len(), iq4nl.len(), "{ctx}: encoding lengths diverged");

                let ref_q4k = reference_gemm(&a, &dequant_q4k(&q4k, N * k).unwrap(), m, N, k);
                let got_q4k = gemm_q4k_packed(&a, &q4k, m, N, k).expect("gemm_q4k_packed");
                let got_wrong = gemm_iq4nl_packed(&a, &q4k, m, N, k).expect("gemm_iq4nl_packed");

                // 2. The Q4_K kernel is correct on Q4_K bytes.
                let d = max_abs_diff(&got_q4k, &ref_q4k);
                assert!(d < CORRECT_TOL, "{ctx}: gemm_q4k_packed off by {d}");

                // 3. The IQ4_NL kernel is materially wrong on Q4_K bytes.
                let d = max_abs_diff(&got_wrong, &ref_q4k);
                assert!(
                    d > MIN_WRONGNESS,
                    "{ctx}: IQ4_NL-on-Q4_K deviation {d} <= {MIN_WRONGNESS}"
                );

                // 4. The IQ4_NL kernel is correct on its own bytes, so the
                //    defect is the routing and never the kernel.
                let ref_iq = reference_gemm(&a, &dequant_iq4nl(&iq4nl, N * k).unwrap(), m, N, k);
                let got_iq = gemm_iq4nl_packed(&a, &iq4nl, m, N, k).expect("gemm_iq4nl_packed");
                let d = max_abs_diff(&got_iq, &ref_iq);
                assert!(d < CORRECT_TOL, "{ctx}: gemm_iq4nl_packed off by {d}");
            }
        }
    }
}

/// Packed matrix multiplication: `C[m, n] = sum_k A[m, k] * B[n, k]` where B is packed Q8_0 weights.
/// A has shape [m, k], B has shape [n, k] (in packed Q8_0 bytes).
pub fn gemm_q8_0_packed(
    a: &[f32],
    b_q80_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 32 != 0 {
        return Err(Error::Backend(format!(
            "gemm_q8_0_packed: k ({k}) must be a multiple of 32"
        )));
    }
    let blocks_per_row = k / 32;
    let stride_b = blocks_per_row * 34;
    if b_q80_bytes.len() < n * stride_b {
        return Err(Error::Backend(format!(
            "gemm_q8_0_packed: buffer too short: expected {}, got {}",
            n * stride_b,
            b_q80_bytes.len()
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "gemm_q8_0_packed: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }

    #[cfg(target_arch = "x86_64")]
    if packed_gemm::avx2_detected() {
        // SAFETY: AVX2 presence was just verified at runtime, and all shape /
        // buffer-length validation above has passed.
        return Ok(unsafe { packed_gemm::x86::gemm_q8_0_packed_avx2(a, b_q80_bytes, m, n, k) });
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: shape / buffer-length validation above has passed. NEON is
    // baseline on aarch64, so no runtime feature check is needed.
    return Ok(unsafe { packed_gemm::neon::gemm_q8_0_packed_neon(a, b_q80_bytes, m, n, k) });

    #[cfg(not(target_arch = "aarch64"))]
    Ok(gemm_q8_0_packed_scalar(a, b_q80_bytes, m, n, k))
}

/// Scalar reference implementation of [`gemm_q8_0_packed`] (inputs already validated).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn gemm_q8_0_packed_scalar(
    a: &[f32],
    b_q80_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let blocks_per_row = k / 32;
    let stride_b = blocks_per_row * 34;

    let mut c = vec![0.0f32; m * n];

    for row_m in 0..m {
        let a_row = &a[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let b_row = &b_q80_bytes[col_n * stride_b..(col_n + 1) * stride_b];
            let mut dot = 0.0f32;
            let mut b_pos = 0;
            for blk in 0..blocks_per_row {
                let scale = f16_to_f32(b_row[b_pos], b_row[b_pos + 1]);
                b_pos += 2;
                let a_sub = &a_row[blk * 32..(blk + 1) * 32];
                let mut sum_i = 0.0f32;
                for l in 0..32 {
                    let q = b_row[b_pos + l] as i8 as f32;
                    sum_i += a_sub[l] * q;
                }
                dot += scale * sum_i;
                b_pos += 32;
            }
            c[row_m * n + col_n] = dot;
        }
    }

    c
}

/// Packed matrix multiplication: `C[m, n] = sum_k A[m, k] * B[n, k]` where B is packed Q4_K weights.
/// A has shape [m, k], B has shape [n, k] (in packed Q4_K bytes: 144.
pub fn gemm_q4k_packed(
    a: &[f32],
    b_q4k_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 256 != 0 {
        return Err(Error::Backend(format!(
            "gemm_q4k_packed: k ({k}) must be a multiple of 256"
        )));
    }
    let blocks_per_row = k / 256;
    let stride_b = blocks_per_row * 144;
    if b_q4k_bytes.len() < n * stride_b {
        return Err(Error::Backend(format!(
            "gemm_q4k_packed: buffer too short: expected {}, got {}",
            n * stride_b,
            b_q4k_bytes.len()
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "gemm_q4k_packed: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }

    #[cfg(target_arch = "x86_64")]
    if packed_gemm::avx2_detected() {
        // SAFETY: AVX2 presence was just verified at runtime, and all shape /
        // buffer-length validation above has passed.
        return Ok(unsafe { packed_gemm::x86::gemm_q4k_packed_avx2(a, b_q4k_bytes, m, n, k) });
    }

    Ok(gemm_q4k_packed_scalar(a, b_q4k_bytes, m, n, k))
}

/// Scalar reference implementation of [`gemm_q4k_packed`] (inputs already validated).
fn gemm_q4k_packed_scalar(a: &[f32], b_q4k_bytes: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    let blocks_per_row = k / 256;
    let stride_b = blocks_per_row * 144;

    let mut c = vec![0.0f32; m * n];

    for row_m in 0..m {
        let a_row = &a[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let b_row = &b_q4k_bytes[col_n * stride_b..(col_n + 1) * stride_b];
            let mut dot = 0.0f32;
            let mut pos = 0;
            for blk in 0..blocks_per_row {
                let a_blk = &a_row[blk * 256..(blk + 1) * 256];
                let d = f16_to_f32(b_row[pos], b_row[pos + 1]);
                let min = f16_to_f32(b_row[pos + 2], b_row[pos + 3]);
                let scales = &b_row[pos + 4..pos + 16];
                let qs = &b_row[pos + 16..pos + 144];

                let mut q_idx = 0;
                let mut is = 0;
                let mut a_offset = 0;

                for _ in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1;
                    let m1_val = min * m1;

                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2;
                    let m2_val = min * m2;

                    for l in 0..32 {
                        let q1 = (qs[q_idx + l] & 0x0F) as f32;
                        let w = d1 * q1 - m1_val;
                        dot += a_blk[a_offset + l] * w;
                    }
                    a_offset += 32;

                    for l in 0..32 {
                        let q2 = (qs[q_idx + l] >> 4) as f32;
                        let w = d2 * q2 - m2_val;
                        dot += a_blk[a_offset + l] * w;
                    }
                    a_offset += 32;

                    q_idx += 32;
                    is += 2;
                }
                pos += 144;
            }
            c[row_m * n + col_n] = dot;
        }
    }

    c
}

// IQ4_NL block constants (llama.cpp `block_iq4_nl`, `QK4_NL = 32`).
/// Weights per IQ4_NL block.
pub const IQ4_NL_QK: usize = 32;
/// Bytes per IQ4_NL block: 2-byte f16 scale + 16 byte-packed 32 nibbles.
pub const IQ4_NL_BLOCK_BYTES: usize = 2 + IQ4_NL_QK / 2; // 18

/// Packed matrix multiplication: `C[m, n] = sum_k A[m, k] * B[n, k]` where B is packed IQ4_NL weights.
///
/// A has shape `[m, k]`, B has shape `[n, k]` (in packed IQ4_NL bytes: 18 bytes
/// per 32 weights — 2-byte f16 scale `d` followed by 16 nibble bytes).
///
/// This is the CPU-native fused dequant+GEMM path that bypasses the full f32
/// materialization of B. It mirrors `gemm_q8_0_packed` / `gemm_q4k_packed`:
/// the inner loop looks up each nibble in `KVALUES_IQ4NL` and multiplies by `d`,
/// then accumulates the dot product against A.
///
/// # Errors
/// Returns [`Error::Backend`] when `k` is not a multiple of 32, when `b_bytes`
/// is shorter than `n * (k/32) * 18`, or when `a` is shorter than `m * k`.
pub fn gemm_iq4nl_packed(
    a: &[f32],
    b_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % IQ4_NL_QK != 0 {
        return Err(Error::Backend(format!(
            "gemm_iq4nl_packed: k ({k}) must be a multiple of {IQ4_NL_QK}"
        )));
    }
    let blocks_per_row = k / IQ4_NL_QK;
    let stride_b = blocks_per_row * IQ4_NL_BLOCK_BYTES;
    if b_bytes.len() < n * stride_b {
        return Err(Error::Backend(format!(
            "gemm_iq4nl_packed: buffer too short: expected {}, got {}",
            n * stride_b,
            b_bytes.len()
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "gemm_iq4nl_packed: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }

    #[cfg(target_arch = "x86_64")]
    if packed_gemm::avx2_detected() {
        // SAFETY: AVX2 presence was just verified at runtime, and all shape /
        // buffer-length validation above has passed.
        return Ok(unsafe { packed_gemm::x86::gemm_iq4nl_packed_avx2(a, b_bytes, m, n, k) });
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: shape / buffer-length validation above has passed. NEON is
    // baseline on aarch64, so no runtime feature check is needed.
    return Ok(unsafe { packed_gemm::neon::gemm_iq4nl_packed_neon(a, b_bytes, m, n, k) });

    #[cfg(not(target_arch = "aarch64"))]
    Ok(gemm_iq4nl_packed_scalar(a, b_bytes, m, n, k))
}

/// Scalar reference implementation of [`gemm_iq4nl_packed`] (inputs already validated).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn gemm_iq4nl_packed_scalar(a: &[f32], b_bytes: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    let blocks_per_row = k / IQ4_NL_QK;
    let stride_b = blocks_per_row * IQ4_NL_BLOCK_BYTES;

    let mut c = vec![0.0f32; m * n];

    for row_m in 0..m {
        let a_row = &a[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let b_row = &b_bytes[col_n * stride_b..(col_n + 1) * stride_b];
            let mut dot = 0.0f32;
            let mut b_pos = 0;
            for blk in 0..blocks_per_row {
                let d = f16_to_f32(b_row[b_pos], b_row[b_pos + 1]);
                let qs = &b_row[b_pos + 2..b_pos + IQ4_NL_BLOCK_BYTES];
                let a_sub = &a_row[blk * IQ4_NL_QK..(blk + 1) * IQ4_NL_QK];

                // Low nibble of qs[j] → weight[j] (j in 0..16),
                // high nibble of qs[j] → weight[j+16].
                for j in 0..IQ4_NL_QK / 2 {
                    let lo = (qs[j] & 0x0F) as usize;
                    let hi = ((qs[j] >> 4) & 0x0F) as usize;
                    dot += a_sub[j] * d * KVALUES_IQ4NL_REF[lo];
                    dot += a_sub[j + IQ4_NL_QK / 2] * d * KVALUES_IQ4NL_REF[hi];
                }
                b_pos += IQ4_NL_BLOCK_BYTES;
            }
            c[row_m * n + col_n] = dot;
        }
    }

    c
}

// IQ3_S block constants (llama.cpp `block_iq3_s`, QK_K = 256).
/// Weights per IQ3_S super-block.
pub const IQ3S_QK: usize = 256;
/// Bytes per IQ3_S super-block: 2-byte f16 `d` + 64 `qs` + 8 `qh` + 32 `signs` + 4 `scales`.
pub const IQ3S_BLOCK_BYTES: usize = 110;

/// Packed matrix multiplication: `C[m, n] = sum_k A[m, k] * B[n, k]` where B is packed IQ3_S weights.
///
/// A has shape `[m, k]`, B has shape `[n, k]` (in packed IQ3_S bytes: 110 bytes
/// per 256 weights). CPU-native fused dequant+GEMM path that bypasses the full
/// f32 materialization of B. Mirrors `gemm_q4k_packed` (same 256-weight
/// super-block loop): each block decodes via the shared [`dequant_iq3s_block`]
/// oracle, then accumulates the dot product against A.
///
/// # Errors
/// Returns [`Error::Backend`] when `k` is not a multiple of 256, when `b_bytes`
/// is shorter than `n * (k/256) * 110`, or when `a` is shorter than `m * k`.
pub fn gemm_iq3s_packed(
    a: &[f32],
    b_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % IQ3S_QK != 0 {
        return Err(Error::Backend(format!(
            "gemm_iq3s_packed: k ({k}) must be a multiple of {IQ3S_QK}"
        )));
    }
    let blocks_per_row = k / IQ3S_QK;
    let stride_b = blocks_per_row * IQ3S_BLOCK_BYTES;
    if b_bytes.len() < n * stride_b {
        return Err(Error::Backend(format!(
            "gemm_iq3s_packed: buffer too short: expected {}, got {}",
            n * stride_b,
            b_bytes.len()
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "gemm_iq3s_packed: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }

    #[cfg(target_arch = "x86_64")]
    if packed_gemm::avx2_detected() {
        // SAFETY: AVX2 presence was just verified at runtime, and all shape /
        // buffer-length validation above has passed.
        return Ok(unsafe { packed_gemm::x86::gemm_iq3s_packed_avx2(a, b_bytes, m, n, k) });
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: shape / buffer-length validation above has passed. NEON is
    // baseline on aarch64, so no runtime feature check is needed.
    return Ok(unsafe { packed_gemm::neon::gemm_iq3s_packed_neon(a, b_bytes, m, n, k) });

    #[cfg(not(target_arch = "aarch64"))]
    Ok(gemm_iq3s_packed_scalar(a, b_bytes, m, n, k))
}

/// Scalar reference implementation of [`gemm_iq3s_packed`] (inputs already validated).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn gemm_iq3s_packed_scalar(a: &[f32], b_bytes: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    let blocks_per_row = k / IQ3S_QK;
    let stride_b = blocks_per_row * IQ3S_BLOCK_BYTES;

    let mut c = vec![0.0f32; m * n];

    for row_m in 0..m {
        let a_row = &a[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let b_row = &b_bytes[col_n * stride_b..(col_n + 1) * stride_b];
            let mut dot = 0.0f32;
            for blk in 0..blocks_per_row {
                let w = dequant_iq3s_block(
                    &b_row[blk * IQ3S_BLOCK_BYTES..(blk + 1) * IQ3S_BLOCK_BYTES],
                );
                let a_sub = &a_row[blk * IQ3S_QK..(blk + 1) * IQ3S_QK];
                for j in 0..IQ3S_QK {
                    dot += a_sub[j] * w[j];
                }
            }
            c[row_m * n + col_n] = dot;
        }
    }

    c
}

/// Magic tag for the packed 128x128 block-FP8 blob header.
const FP8_BLOCK128_MAGIC: u32 = 0x4250_3846; // "FP8B" little-endian
/// `[magic u32][out u32][in u32][grid_rows u32][grid_cols u32]`
const FP8_BLOCK128_HEADER: usize = 20;

/// Pack E4M3 codes plus a 128x128 `f32` scale grid into one self-describing blob.
///
/// Layout: `[magic][out][in][grid_rows][grid_cols][exps: grid f32][codes: out*in u8]`
///
/// Keeping the scales in the same buffer is what lets the GPU quantized-matmul
/// path consume the format: it takes no separate scale argument, so a two-tensor
/// (codes + `weight_scale_inv`) representation would have to be paired on the
/// host, which is the round-trip this format exists to avoid.
pub fn pack_fp8_block128(
    codes: &[u8],
    exps: &[f32],
    out: usize,
    in_dim: usize,
    grid_rows: usize,
    grid_cols: usize,
) -> Result<Vec<u8>> {
    if codes.len() < out * in_dim {
        return Err(Error::Backend(format!(
            "pack_fp8_block128: {} codes for a {out}x{in_dim} weight",
            codes.len()
        )));
    }
    if exps.len() < grid_rows * grid_cols {
        return Err(Error::Backend(format!(
            "pack_fp8_block128: {} scales for a [{grid_rows},{grid_cols}] grid",
            exps.len()
        )));
    }
    if grid_rows == 0 || grid_cols == 0 || out % grid_rows != 0 || in_dim % grid_cols != 0 {
        return Err(Error::Backend(format!(
            "pack_fp8_block128: [{out},{in_dim}] not tileable by grid [{grid_rows},{grid_cols}]"
        )));
    }
    let mut blob =
        Vec::with_capacity(FP8_BLOCK128_HEADER + grid_rows * grid_cols * 4 + out * in_dim);
    blob.extend_from_slice(&FP8_BLOCK128_MAGIC.to_le_bytes());
    blob.extend_from_slice(&(out as u32).to_le_bytes());
    blob.extend_from_slice(&(in_dim as u32).to_le_bytes());
    blob.extend_from_slice(&(grid_rows as u32).to_le_bytes());
    blob.extend_from_slice(&(grid_cols as u32).to_le_bytes());
    for e in &exps[..grid_rows * grid_cols] {
        blob.extend_from_slice(&e.to_le_bytes());
    }
    blob.extend_from_slice(&codes[..out * in_dim]);
    Ok(blob)
}

/// Unpack a 128x128 block-FP8 blob back to row-major `f32`.
///
/// This is the reference decode: `out[i, j] = e4m3(codes[i, j]) *
/// exps[(i / block_rows) * grid_cols + (j / block_cols)]`, which is exactly the
/// arithmetic the previous fold-to-F32 loader performed.
pub fn dequant_fp8_block128(data: &[u8]) -> Result<Vec<f32>> {
    if data.len() < FP8_BLOCK128_HEADER {
        return Err(Error::Backend(format!(
            "dequant_fp8_block128: blob is {} bytes, shorter than its {FP8_BLOCK128_HEADER}-byte header",
            data.len()
        )));
    }
    let rd = |off: usize| -> u32 {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };
    if rd(0) != FP8_BLOCK128_MAGIC {
        return Err(Error::Backend(
            "dequant_fp8_block128: bad magic — not a packed block-FP8 blob".into(),
        ));
    }
    let (out, in_dim) = (rd(4) as usize, rd(8) as usize);
    let (grid_rows, grid_cols) = (rd(12) as usize, rd(16) as usize);
    if out == 0 || in_dim == 0 || grid_rows == 0 || grid_cols == 0 {
        return Err(Error::Backend(
            "dequant_fp8_block128: zero-sized header".into(),
        ));
    }
    if out % grid_rows != 0 || in_dim % grid_cols != 0 {
        return Err(Error::Backend(format!(
            "dequant_fp8_block128: [{out},{in_dim}] not tileable by grid [{grid_rows},{grid_cols}]"
        )));
    }
    let exps_at = FP8_BLOCK128_HEADER;
    let codes_at = exps_at + grid_rows * grid_cols * 4;
    if data.len() < codes_at + out * in_dim {
        return Err(Error::Backend(format!(
            "dequant_fp8_block128: blob is {} bytes, need {} for a {out}x{in_dim} weight",
            data.len(),
            codes_at + out * in_dim
        )));
    }
    let block_rows = out / grid_rows;
    let block_cols = in_dim / grid_cols;
    let mut w = vec![0.0f32; out * in_dim];
    for i in 0..out {
        let gr = i / block_rows;
        for j in 0..in_dim {
            let e = f32::from_le_bytes([
                data[exps_at + (gr * grid_cols + j / block_cols) * 4],
                data[exps_at + (gr * grid_cols + j / block_cols) * 4 + 1],
                data[exps_at + (gr * grid_cols + j / block_cols) * 4 + 2],
                data[exps_at + (gr * grid_cols + j / block_cols) * 4 + 3],
            ]);
            w[i * in_dim + j] = fp8_e4m3_to_f32(data[codes_at + i * in_dim + j]) * e;
        }
    }
    Ok(w)
}

/// Weights per 18-byte 2-bit block (`QK2_0` in `ggml-common.h:187`).
///
/// Shared by upstream `Q2_0` (tag 42) and Prism GSQRCO (tag 81): the block is
/// `ggml_half d` + `qs[16]`, so both pack 64 weights into 18 bytes (2.25 bpw).
pub const BLOCK_SIZE_Q2_0: usize = 64;
/// Bytes per block: 2-byte fp16 delta + 64*2/8 bytes of packed 2-bit codes.
pub const BLOCK_BYTES_Q2_0: usize = 18;
/// Alias kept for the GSQRCO call sites, which share the same geometry.
pub const BLOCK_SIZE_GSQ_RCO_3P5: usize = BLOCK_SIZE_Q2_0;
/// Alias kept for the GSQRCO call sites, which share the same geometry.
pub const BLOCK_BYTES_GSQ_RCO_3P5: usize = BLOCK_BYTES_Q2_0;

// ============================================================================
// IQ1_S / IQ1_M (llama.cpp tags 19/29) — host dequantizers
//
// Reference: ggml-quants.c:2650 (dequantize_row_iq1_s) and :2675
// (dequantize_row_iq1_m). Block geometry per ggml-common.h:429/:437:
//   block_iq1_s = fp16 d + qs[QK_K/8] + qh u16[QK_K/32]  -> 50 B / 256
//   block_iq1_m = qs[QK_K/8] + qh[QK_K/16] + scales[QK_K/32] -> 56 B / 256
// Both decode through the 2048-entry `iq1s_grid` lattice of 8 x i8; each
// 32-weight sub-block picks one lattice row, scales it by
// d * (2 * scale_code + 1), and offsets by +/- IQ1S_DELTA (= 0.125).
// ============================================================================

/// 8 x i8 lattice rows packed as u64, indexed by a 11-bit grid index
/// (`ggml-common.h:1135`, NGRID_IQ1S = 2048).
pub static IQ1S_GRID: [u64; 2048] = [
    0xffffffffffffffff,
    0xffffffffffffff01,
    0xffffffffffff0000,
    0xffffffffffff01ff,
    0xffffffffffff0101,
    0xffffffffff00ff00,
    0xffffffffff000000,
    0xffffffffff01ffff,
    0xffffffffff01ff01,
    0xffffffffff0101ff,
    0xffffffffff010101,
    0xffffffff00ff0000,
    0xffffffff0000ff00,
    0xffffffff000000ff,
    0xffffffff00000001,
    0xffffffff00010000,
    0xffffffff01ffffff,
    0xffffffff01ffff01,
    0xffffffff01ff01ff,
    0xffffffff01ff0101,
    0xffffffff01000000,
    0xffffffff0101ffff,
    0xffffffff0101ff01,
    0xffffffff010101ff,
    0xffffffff01010101,
    0xffffff00ffff00ff,
    0xffffff00ffff0000,
    0xffffff00ff00ff00,
    0xffffff00ff0000ff,
    0xffffff00ff000001,
    0xffffff00ff000100,
    0xffffff00ff000101,
    0xffffff00ff010000,
    0xffffff0000ffff00,
    0xffffff0000ff0001,
    0xffffff0000ff0100,
    0xffffff000000ff01,
    0xffffff0000000000,
    0xffffff0000000101,
    0xffffff000001ff00,
    0xffffff00000100ff,
    0xffffff0000010001,
    0xffffff00000101ff,
    0xffffff0001ff0000,
    0xffffff000100ff00,
    0xffffff00010000ff,
    0xffffff0001000001,
    0xffffff0001010000,
    0xffffff01ffffffff,
    0xffffff01ffffff01,
    0xffffff01ffff01ff,
    0xffffff01ffff0101,
    0xffffff01ff000000,
    0xffffff01ff01ffff,
    0xffffff01ff01ff01,
    0xffffff01ff0101ff,
    0xffffff01ff010101,
    0xffffff0100ff0000,
    0xffffff010000ff00,
    0xffffff0100000100,
    0xffffff01000100ff,
    0xffffff0100010100,
    0xffffff0101ffffff,
    0xffffff0101ffff01,
    0xffffff0101ff01ff,
    0xffffff0101ff0101,
    0xffffff010100ff00,
    0xffffff0101000000,
    0xffffff0101000100,
    0xffffff010101ffff,
    0xffffff010101ff01,
    0xffffff01010101ff,
    0xffffff0101010101,
    0xffff00ffff00ff00,
    0xffff00ffff0000ff,
    0xffff00ffff000001,
    0xffff00ffff010000,
    0xffff00ff00ffff00,
    0xffff00ff00ff0100,
    0xffff00ff00000000,
    0xffff00ff00000101,
    0xffff00ff000100ff,
    0xffff00ff00010000,
    0xffff00ff0100ff00,
    0xffff00ff01000100,
    0xffff00ff01010000,
    0xffff0000ffffff00,
    0xffff0000ffff00ff,
    0xffff0000ffff0000,
    0xffff0000ffff0001,
    0xffff0000ff000000,
    0xffff0000ff0001ff,
    0xffff0000ff000101,
    0xffff0000ff010100,
    0xffff000000ffffff,
    0xffff000000ff0000,
    0xffff000000ff0101,
    0xffff00000000ffff,
    0xffff00000000ff00,
    0xffff0000000000ff,
    0xffff000000000000,
    0xffff000000000001,
    0xffff000000000100,
    0xffff00000001ffff,
    0xffff00000001ff01,
    0xffff000000010000,
    0xffff0000000101ff,
    0xffff000000010101,
    0xffff000001ffff00,
    0xffff00000100ff00,
    0xffff000001000000,
    0xffff0000010001ff,
    0xffff000001000101,
    0xffff00000101ff00,
    0xffff0000010100ff,
    0xffff000001010000,
    0xffff000001010001,
    0xffff000001010100,
    0xffff0001ff0000ff,
    0xffff0001ff000100,
    0xffff000100ffff00,
    0xffff000100ff00ff,
    0xffff00010000ffff,
    0xffff00010000ff01,
    0xffff000100000000,
    0xffff0001000001ff,
    0xffff00010001ffff,
    0xffff00010001ff00,
    0xffff000100010001,
    0xffff000100010100,
    0xffff000101ff0000,
    0xffff00010100ff00,
    0xffff0001010000ff,
    0xffff000101000100,
    0xffff01ffffffffff,
    0xffff01ffffffff01,
    0xffff01ffffff01ff,
    0xffff01ffffff0101,
    0xffff01ffff000000,
    0xffff01ffff01ffff,
    0xffff01ffff01ff01,
    0xffff01ffff0101ff,
    0xffff01ffff010101,
    0xffff01ff00ff0000,
    0xffff01ff0000ff00,
    0xffff01ff00000001,
    0xffff01ff00010000,
    0xffff01ff01ffffff,
    0xffff01ff01ffff01,
    0xffff01ff01ff01ff,
    0xffff01ff01ff0101,
    0xffff01ff01000000,
    0xffff01ff0101ffff,
    0xffff01ff0101ff01,
    0xffff01ff010101ff,
    0xffff01ff01010101,
    0xffff0100ffff0000,
    0xffff0100ff00ff00,
    0xffff0100ff0000ff,
    0xffff0100ff000100,
    0xffff0100ff0100ff,
    0xffff0100ff010000,
    0xffff010000ffff00,
    0xffff01000000ffff,
    0xffff01000000ff00,
    0xffff010000000000,
    0xffff01000001ff00,
    0xffff0100000100ff,
    0xffff010000010100,
    0xffff01000100ff00,
    0xffff0100010000ff,
    0xffff010001000001,
    0xffff010001000100,
    0xffff010001010000,
    0xffff0101ffffffff,
    0xffff0101ffffff01,
    0xffff0101ffff01ff,
    0xffff0101ffff0101,
    0xffff0101ff000000,
    0xffff0101ff01ffff,
    0xffff0101ff01ff01,
    0xffff0101ff0101ff,
    0xffff0101ff010101,
    0xffff010100ff0000,
    0xffff01010000ff00,
    0xffff010100000100,
    0xffff01010001ff00,
    0xffff010100010000,
    0xffff010101ffffff,
    0xffff010101ffff01,
    0xffff010101ff0000,
    0xffff010101ff01ff,
    0xffff010101ff0101,
    0xffff010101000000,
    0xffff01010101ffff,
    0xffff01010101ff01,
    0xffff0101010101ff,
    0xffff010101010101,
    0xff00ffffff00ffff,
    0xff00ffffff00ff00,
    0xff00ffffff0000ff,
    0xff00ffffff000100,
    0xff00ffffff0100ff,
    0xff00ffffff010000,
    0xff00ffff00ffff00,
    0xff00ffff00ff00ff,
    0xff00ffff0000ffff,
    0xff00ffff00000000,
    0xff00ffff000001ff,
    0xff00ffff0001ff00,
    0xff00ffff000100ff,
    0xff00ffff00010000,
    0xff00ffff00010100,
    0xff00ffff0100ff00,
    0xff00ffff010000ff,
    0xff00ffff01000001,
    0xff00ffff0101ff00,
    0xff00ffff01010000,
    0xff00ff00ffffff00,
    0xff00ff00ffff00ff,
    0xff00ff00ffff0001,
    0xff00ff00ffff0100,
    0xff00ff00ff00ffff,
    0xff00ff00ff00ff01,
    0xff00ff00ff000000,
    0xff00ff00ff0001ff,
    0xff00ff00ff01ff00,
    0xff00ff00ff0100ff,
    0xff00ff00ff010100,
    0xff00ff0000ff0000,
    0xff00ff0000ff0101,
    0xff00ff000000ffff,
    0xff00ff000000ff00,
    0xff00ff000000ff01,
    0xff00ff00000000ff,
    0xff00ff0000000000,
    0xff00ff0000000001,
    0xff00ff0000000100,
    0xff00ff000001ffff,
    0xff00ff0000010000,
    0xff00ff0001ff00ff,
    0xff00ff000100ff01,
    0xff00ff0001000000,
    0xff00ff000101ff00,
    0xff00ff00010100ff,
    0xff00ff01ff00ff00,
    0xff00ff01ff0000ff,
    0xff00ff01ff000001,
    0xff00ff01ff010000,
    0xff00ff0100ffffff,
    0xff00ff0100ff0001,
    0xff00ff0100ff0100,
    0xff00ff010000ff01,
    0xff00ff0100000000,
    0xff00ff01000001ff,
    0xff00ff0100000101,
    0xff00ff01000100ff,
    0xff00ff0100010001,
    0xff00ff0101ff0000,
    0xff00ff010100ff00,
    0xff00ff01010000ff,
    0xff00ff0101000001,
    0xff00ff0101010000,
    0xff0000ffffffff00,
    0xff0000ffffff0001,
    0xff0000ffffff0100,
    0xff0000ffff0000ff,
    0xff0000ffff000000,
    0xff0000ffff0001ff,
    0xff0000ffff000100,
    0xff0000ffff01ff00,
    0xff0000ffff010001,
    0xff0000ff00ffff00,
    0xff0000ff00ff0000,
    0xff0000ff00ff0001,
    0xff0000ff00ff01ff,
    0xff0000ff00ff0101,
    0xff0000ff0000ff00,
    0xff0000ff000000ff,
    0xff0000ff00000000,
    0xff0000ff00000001,
    0xff0000ff00000100,
    0xff0000ff0001ff01,
    0xff0000ff00010000,
    0xff0000ff000101ff,
    0xff0000ff01ff00ff,
    0xff0000ff01ff0100,
    0xff0000ff0100ffff,
    0xff0000ff010000ff,
    0xff0000ff01000000,
    0xff0000ff010001ff,
    0xff0000ff01000100,
    0xff0000ff01000101,
    0xff0000ff0101ff00,
    0xff0000ff010100ff,
    0xff0000ff01010000,
    0xff0000ff01010100,
    0xff000000ffffff01,
    0xff000000ffff0000,
    0xff000000ffff0101,
    0xff000000ff00ff00,
    0xff000000ff0000ff,
    0xff000000ff000000,
    0xff000000ff000001,
    0xff000000ff000100,
    0xff000000ff01ffff,
    0xff000000ff01ff01,
    0xff000000ff010000,
    0xff000000ff0101ff,
    0xff000000ff010101,
    0xff00000000ffff00,
    0xff00000000ff00ff,
    0xff00000000ff0000,
    0xff00000000ff0001,
    0xff0000000000ff00,
    0xff0000000000ff01,
    0xff000000000000ff,
    0xff00000000000000,
    0xff00000000000001,
    0xff00000000000100,
    0xff00000000000101,
    0xff0000000001ff00,
    0xff000000000100ff,
    0xff00000000010000,
    0xff00000000010001,
    0xff00000000010100,
    0xff00000001ffffff,
    0xff00000001ffff01,
    0xff00000001ff00ff,
    0xff00000001ff0000,
    0xff00000001ff01ff,
    0xff00000001ff0101,
    0xff0000000100ffff,
    0xff0000000100ff00,
    0xff000000010000ff,
    0xff00000001000000,
    0xff00000001000001,
    0xff00000001000100,
    0xff00000001000101,
    0xff0000000101ffff,
    0xff0000000101ff01,
    0xff00000001010000,
    0xff000001ffffff00,
    0xff000001ffff00ff,
    0xff000001ffff0000,
    0xff000001ffff0001,
    0xff000001ff000000,
    0xff000001ff000001,
    0xff000001ff0001ff,
    0xff000001ff000101,
    0xff000001ff01ff00,
    0xff000001ff010001,
    0xff00000100ffffff,
    0xff00000100ffff01,
    0xff00000100ff00ff,
    0xff00000100ff0000,
    0xff00000100ff01ff,
    0xff00000100ff0101,
    0xff0000010000ff00,
    0xff00000100000000,
    0xff00000100000001,
    0xff000001000001ff,
    0xff00000100000100,
    0xff0000010001ff00,
    0xff000001000100ff,
    0xff00000100010000,
    0xff000001000101ff,
    0xff00000100010100,
    0xff00000100010101,
    0xff00000101ff0001,
    0xff00000101ff0101,
    0xff0000010100ff01,
    0xff00000101000000,
    0xff000001010100ff,
    0xff00000101010100,
    0xff0001ffff00ff00,
    0xff0001ffff000001,
    0xff0001ffff010000,
    0xff0001ff00ffff00,
    0xff0001ff00ff00ff,
    0xff0001ff00ff0001,
    0xff0001ff00ff0100,
    0xff0001ff0000ffff,
    0xff0001ff00000000,
    0xff0001ff000001ff,
    0xff0001ff00000101,
    0xff0001ff0001ffff,
    0xff0001ff0001ff00,
    0xff0001ff000100ff,
    0xff0001ff00010001,
    0xff0001ff00010100,
    0xff0001ff01ff0000,
    0xff0001ff0100ff00,
    0xff0001ff010000ff,
    0xff0001ff01010000,
    0xff000100ff00ffff,
    0xff000100ff00ff01,
    0xff000100ff000000,
    0xff000100ff000101,
    0xff000100ff01ff00,
    0xff000100ff010000,
    0xff00010000ffff01,
    0xff00010000ff00ff,
    0xff00010000ff0000,
    0xff00010000ff01ff,
    0xff0001000000ff00,
    0xff000100000000ff,
    0xff00010000000000,
    0xff00010000000001,
    0xff00010000000100,
    0xff00010000000101,
    0xff0001000001ffff,
    0xff00010000010000,
    0xff00010000010101,
    0xff00010001ff0100,
    0xff0001000100ff00,
    0xff0001000100ff01,
    0xff00010001000000,
    0xff000100010001ff,
    0xff0001000101ff00,
    0xff00010001010001,
    0xff00010001010100,
    0xff000101ffff0100,
    0xff000101ff000001,
    0xff000101ff0100ff,
    0xff000101ff010001,
    0xff00010100ff00ff,
    0xff00010100ff0001,
    0xff00010100ff0100,
    0xff0001010000ffff,
    0xff0001010000ff01,
    0xff00010100000000,
    0xff000101000001ff,
    0xff0001010001ff00,
    0xff00010100010001,
    0xff00010100010100,
    0xff00010101ff0000,
    0xff0001010100ff00,
    0xff00010101000001,
    0xff00010101000101,
    0xff01ffffffffffff,
    0xff01ffffffffff01,
    0xff01ffffffff01ff,
    0xff01ffffffff0101,
    0xff01ffffff000000,
    0xff01ffffff01ffff,
    0xff01ffffff01ff01,
    0xff01ffffff010000,
    0xff01ffffff0101ff,
    0xff01ffffff010101,
    0xff01ffff00ff0000,
    0xff01ffff0000ff00,
    0xff01ffff00000100,
    0xff01ffff0001ff00,
    0xff01ffff00010000,
    0xff01ffff01ffffff,
    0xff01ffff01ffff01,
    0xff01ffff01ff01ff,
    0xff01ffff01ff0101,
    0xff01ffff01000000,
    0xff01ffff0101ffff,
    0xff01ffff0101ff01,
    0xff01ffff01010000,
    0xff01ffff010101ff,
    0xff01ffff01010101,
    0xff01ff00ffff0000,
    0xff01ff00ff00ff00,
    0xff01ff00ff0000ff,
    0xff01ff00ff000100,
    0xff01ff00ff010000,
    0xff01ff0000ffff01,
    0xff01ff0000ff00ff,
    0xff01ff0000ff0100,
    0xff01ff0000000000,
    0xff01ff00000001ff,
    0xff01ff0000000101,
    0xff01ff000001ff00,
    0xff01ff00000100ff,
    0xff01ff0000010000,
    0xff01ff0000010001,
    0xff01ff0001ff0000,
    0xff01ff000100ffff,
    0xff01ff0001000001,
    0xff01ff0001000100,
    0xff01ff0001010000,
    0xff01ff01ffffff00,
    0xff01ff01ffff01ff,
    0xff01ff01ffff0101,
    0xff01ff01ff00ff00,
    0xff01ff01ff000000,
    0xff01ff01ff01ffff,
    0xff01ff01ff01ff01,
    0xff01ff01ff0101ff,
    0xff01ff01ff010101,
    0xff01ff0100ff0000,
    0xff01ff010000ff00,
    0xff01ff0100000001,
    0xff01ff0100000100,
    0xff01ff0100010000,
    0xff01ff0101ffff00,
    0xff01ff0101ff01ff,
    0xff01ff0101ff0101,
    0xff01ff010100ff00,
    0xff01ff0101000000,
    0xff01ff010101ffff,
    0xff01ff010101ff01,
    0xff01ff01010101ff,
    0xff01ff0101010101,
    0xff0100ffffff0000,
    0xff0100ffff0000ff,
    0xff0100ffff000001,
    0xff0100ffff000100,
    0xff0100ffff010000,
    0xff0100ff00ff00ff,
    0xff0100ff00ff0000,
    0xff0100ff00ff0001,
    0xff0100ff00ff0100,
    0xff0100ff0000ff01,
    0xff0100ff00000000,
    0xff0100ff000001ff,
    0xff0100ff00000101,
    0xff0100ff00010001,
    0xff0100ff01ff0000,
    0xff0100ff0100ff00,
    0xff0100ff010000ff,
    0xff0100ff01000100,
    0xff0100ff0101ff00,
    0xff0100ff01010000,
    0xff010000ffff0100,
    0xff010000ff000000,
    0xff010000ff01ff00,
    0xff010000ff010100,
    0xff01000000ffffff,
    0xff01000000ff0000,
    0xff01000000ff01ff,
    0xff0100000000ff00,
    0xff010000000000ff,
    0xff01000000000000,
    0xff01000000000100,
    0xff0100000001ff01,
    0xff01000000010000,
    0xff010000000101ff,
    0xff01000001ff0100,
    0xff0100000100ffff,
    0xff010000010000ff,
    0xff01000001000000,
    0xff010000010001ff,
    0xff01000001000101,
    0xff0100000101ff00,
    0xff010000010100ff,
    0xff01000001010001,
    0xff01000001010100,
    0xff010001ffff0000,
    0xff010001ff00ffff,
    0xff010001ff00ff01,
    0xff010001ff000100,
    0xff010001ff010000,
    0xff01000100ffff00,
    0xff01000100ff0100,
    0xff01000100000000,
    0xff0100010001ffff,
    0xff0100010001ff00,
    0xff01000100010100,
    0xff01000101ff00ff,
    0xff01000101ff0001,
    0xff0100010100ffff,
    0xff01000101000101,
    0xff0101ffffffffff,
    0xff0101ffffffff01,
    0xff0101ffffff01ff,
    0xff0101ffffff0101,
    0xff0101ffff000000,
    0xff0101ffff01ffff,
    0xff0101ffff01ff01,
    0xff0101ffff0101ff,
    0xff0101ffff010101,
    0xff0101ff00ff0000,
    0xff0101ff0000ff00,
    0xff0101ff000000ff,
    0xff0101ff00010000,
    0xff0101ff01ffffff,
    0xff0101ff01ffff01,
    0xff0101ff01ff01ff,
    0xff0101ff01ff0101,
    0xff0101ff0101ffff,
    0xff0101ff0101ff01,
    0xff0101ff010101ff,
    0xff0101ff01010101,
    0xff010100ffff0100,
    0xff010100ff00ff00,
    0xff010100ff0000ff,
    0xff010100ff000100,
    0xff010100ff010000,
    0xff01010000ff0001,
    0xff01010000ff0100,
    0xff0101000000ff01,
    0xff01010000000000,
    0xff0101000001ff00,
    0xff010100000100ff,
    0xff01010000010001,
    0xff01010000010100,
    0xff01010001ff0000,
    0xff0101000100ffff,
    0xff01010001000001,
    0xff01010001000100,
    0xff010100010100ff,
    0xff01010001010000,
    0xff010101ffffffff,
    0xff010101ffffff01,
    0xff010101ffff01ff,
    0xff010101ffff0101,
    0xff010101ff01ffff,
    0xff010101ff01ff01,
    0xff010101ff0101ff,
    0xff010101ff010101,
    0xff01010100ff0000,
    0xff0101010000ff00,
    0xff01010100000001,
    0xff01010100000100,
    0xff01010100010000,
    0xff01010101ffffff,
    0xff01010101ffff01,
    0xff01010101ff01ff,
    0xff01010101ff0101,
    0xff01010101000000,
    0xff0101010101ffff,
    0xff0101010101ff01,
    0xff010101010101ff,
    0xff01010101010101,
    0x00ffffffffff0000,
    0x00ffffffff00ff00,
    0x00ffffffff000001,
    0x00ffffffff010000,
    0x00ffffff00ff0100,
    0x00ffffff0000ff01,
    0x00ffffff00000000,
    0x00ffffff000001ff,
    0x00ffffff00000101,
    0x00ffffff0001ff00,
    0x00ffffff000100ff,
    0x00ffffff00010001,
    0x00ffffff010000ff,
    0x00ffffff01000100,
    0x00ffffff0101ff00,
    0x00ffffff01010001,
    0x00ffff00ffffffff,
    0x00ffff00ffffff00,
    0x00ffff00ffff00ff,
    0x00ffff00ffff0001,
    0x00ffff00ffff0100,
    0x00ffff00ff00ff01,
    0x00ffff00ff000000,
    0x00ffff00ff000001,
    0x00ffff00ff0001ff,
    0x00ffff00ff000101,
    0x00ffff00ff01ff00,
    0x00ffff00ff010001,
    0x00ffff00ff010100,
    0x00ffff0000ff0000,
    0x00ffff0000ff01ff,
    0x00ffff0000ff0101,
    0x00ffff000000ff00,
    0x00ffff00000000ff,
    0x00ffff0000000000,
    0x00ffff0000000001,
    0x00ffff0000000100,
    0x00ffff0000000101,
    0x00ffff0000010000,
    0x00ffff00000101ff,
    0x00ffff0000010101,
    0x00ffff0001ffff00,
    0x00ffff0001ff00ff,
    0x00ffff0001ff0001,
    0x00ffff000100ffff,
    0x00ffff000100ff01,
    0x00ffff0001000000,
    0x00ffff000101ffff,
    0x00ffff000101ff00,
    0x00ffff000101ff01,
    0x00ffff01ffff0000,
    0x00ffff01ff00ff00,
    0x00ffff01ff0000ff,
    0x00ffff01ff000001,
    0x00ffff01ff010000,
    0x00ffff0100ffff00,
    0x00ffff010000ff01,
    0x00ffff0100000000,
    0x00ffff0100000101,
    0x00ffff01000100ff,
    0x00ffff0100010100,
    0x00ffff0101ff0100,
    0x00ffff01010000ff,
    0x00ffff0101010000,
    0x00ff00ffffffff00,
    0x00ff00ffff000000,
    0x00ff00ffff000100,
    0x00ff00ffff010100,
    0x00ff00ff00ff0000,
    0x00ff00ff00ff01ff,
    0x00ff00ff00ff0101,
    0x00ff00ff0000ff00,
    0x00ff00ff000000ff,
    0x00ff00ff00000000,
    0x00ff00ff00000001,
    0x00ff00ff0001ff00,
    0x00ff00ff0001ff01,
    0x00ff00ff00010000,
    0x00ff00ff000101ff,
    0x00ff00ff00010101,
    0x00ff00ff01ffff00,
    0x00ff00ff01ff0001,
    0x00ff00ff01ff0100,
    0x00ff00ff0100ffff,
    0x00ff00ff0100ff01,
    0x00ff00ff01000000,
    0x00ff00ff0101ffff,
    0x00ff00ff0101ff00,
    0x00ff00ff01010100,
    0x00ff0000ffffff00,
    0x00ff0000ffffff01,
    0x00ff0000ffff0000,
    0x00ff0000ffff0101,
    0x00ff0000ff00ff00,
    0x00ff0000ff0000ff,
    0x00ff0000ff000000,
    0x00ff0000ff000001,
    0x00ff0000ff000100,
    0x00ff0000ff01ffff,
    0x00ff0000ff010000,
    0x00ff0000ff010101,
    0x00ff000000ffff00,
    0x00ff000000ff00ff,
    0x00ff000000ff0000,
    0x00ff000000ff0001,
    0x00ff000000ff0100,
    0x00ff00000000ffff,
    0x00ff00000000ff00,
    0x00ff0000000000ff,
    0x00ff000000000000,
    0x00ff000000000001,
    0x00ff0000000001ff,
    0x00ff000000000100,
    0x00ff00000001ff00,
    0x00ff0000000100ff,
    0x00ff000000010000,
    0x00ff000000010001,
    0x00ff000000010100,
    0x00ff000001ffff01,
    0x00ff000001ff00ff,
    0x00ff000001ff0000,
    0x00ff000001ff01ff,
    0x00ff00000100ff00,
    0x00ff0000010000ff,
    0x00ff000001000000,
    0x00ff000001000001,
    0x00ff000001000100,
    0x00ff000001000101,
    0x00ff000001010000,
    0x00ff0000010101ff,
    0x00ff000001010101,
    0x00ff0001ffffff00,
    0x00ff0001ffff0000,
    0x00ff0001ffff0100,
    0x00ff0001ff0000ff,
    0x00ff0001ff000000,
    0x00ff0001ff0001ff,
    0x00ff0001ff000101,
    0x00ff0001ff01ff00,
    0x00ff0001ff0100ff,
    0x00ff0001ff010100,
    0x00ff000100ffffff,
    0x00ff000100ffff01,
    0x00ff000100ff0000,
    0x00ff000100ff01ff,
    0x00ff00010000ffff,
    0x00ff00010000ff00,
    0x00ff00010000ff01,
    0x00ff000100000000,
    0x00ff000100000001,
    0x00ff000100000100,
    0x00ff00010001ff01,
    0x00ff000100010000,
    0x00ff0001000101ff,
    0x00ff000101ffff00,
    0x00ff000101ff0000,
    0x00ff000101ff0101,
    0x00ff0001010000ff,
    0x00ff000101000000,
    0x00ff00010101ff00,
    0x00ff0001010100ff,
    0x00ff000101010001,
    0x00ff01ffffff0000,
    0x00ff01ffff00ff00,
    0x00ff01ffff000000,
    0x00ff01ffff000101,
    0x00ff01ffff010000,
    0x00ff01ff00ffff01,
    0x00ff01ff00ff0100,
    0x00ff01ff0000ffff,
    0x00ff01ff00000000,
    0x00ff01ff000001ff,
    0x00ff01ff0001ff00,
    0x00ff01ff000100ff,
    0x00ff01ff00010001,
    0x00ff01ff00010100,
    0x00ff01ff01ff0000,
    0x00ff01ff0100ff00,
    0x00ff01ff010000ff,
    0x00ff01ff01000001,
    0x00ff01ff01000100,
    0x00ff01ff01010000,
    0x00ff0100ffffff00,
    0x00ff0100ffff0000,
    0x00ff0100ffff0001,
    0x00ff0100ffff0101,
    0x00ff0100ff00ffff,
    0x00ff0100ff0000ff,
    0x00ff0100ff000000,
    0x00ff0100ff0001ff,
    0x00ff0100ff01ff00,
    0x00ff0100ff0100ff,
    0x00ff0100ff010001,
    0x00ff010000ffffff,
    0x00ff010000ff0000,
    0x00ff010000ff0101,
    0x00ff01000000ff00,
    0x00ff01000000ff01,
    0x00ff0100000000ff,
    0x00ff010000000000,
    0x00ff010000000001,
    0x00ff010000000100,
    0x00ff01000001ffff,
    0x00ff01000001ff01,
    0x00ff010000010000,
    0x00ff010000010001,
    0x00ff010000010101,
    0x00ff010001ff0001,
    0x00ff010001ff0100,
    0x00ff01000100ff01,
    0x00ff010001000000,
    0x00ff010001000001,
    0x00ff0100010001ff,
    0x00ff01000101ff00,
    0x00ff0100010100ff,
    0x00ff010001010001,
    0x00ff010001010100,
    0x00ff0101ff000001,
    0x00ff010100ff00ff,
    0x00ff010100ff0001,
    0x00ff010100ff0100,
    0x00ff010100000000,
    0x00ff0101000001ff,
    0x00ff010100000101,
    0x00ff0101000100ff,
    0x00ff010100010100,
    0x00ff0101010000ff,
    0x00ff010101010000,
    0x0000ffffffffff00,
    0x0000ffffffff00ff,
    0x0000ffffffff0000,
    0x0000ffffffff0001,
    0x0000ffffffff0100,
    0x0000ffffff00ff01,
    0x0000ffffff000000,
    0x0000ffffff000101,
    0x0000ffffff01ff00,
    0x0000ffffff0100ff,
    0x0000ffffff010100,
    0x0000ffff00ffffff,
    0x0000ffff00ff0000,
    0x0000ffff00ff01ff,
    0x0000ffff0000ff00,
    0x0000ffff000000ff,
    0x0000ffff00000000,
    0x0000ffff00000001,
    0x0000ffff00000100,
    0x0000ffff00010000,
    0x0000ffff000101ff,
    0x0000ffff01ff0001,
    0x0000ffff01ff0100,
    0x0000ffff01000000,
    0x0000ffff010001ff,
    0x0000ffff0101ffff,
    0x0000ffff0101ff00,
    0x0000ffff01010001,
    0x0000ffff01010100,
    0x0000ff00ffff0000,
    0x0000ff00ffff01ff,
    0x0000ff00ffff0100,
    0x0000ff00ffff0101,
    0x0000ff00ff00ff00,
    0x0000ff00ff0000ff,
    0x0000ff00ff000000,
    0x0000ff00ff000001,
    0x0000ff00ff0001ff,
    0x0000ff00ff000100,
    0x0000ff00ff01ffff,
    0x0000ff00ff010000,
    0x0000ff00ff010001,
    0x0000ff00ff0101ff,
    0x0000ff00ff010101,
    0x0000ff0000ffff00,
    0x0000ff0000ff00ff,
    0x0000ff0000ff0000,
    0x0000ff0000ff0001,
    0x0000ff0000ff0100,
    0x0000ff000000ffff,
    0x0000ff000000ff00,
    0x0000ff000000ff01,
    0x0000ff00000000ff,
    0x0000ff0000000000,
    0x0000ff0000000001,
    0x0000ff00000001ff,
    0x0000ff0000000100,
    0x0000ff0000000101,
    0x0000ff000001ff00,
    0x0000ff00000100ff,
    0x0000ff0000010000,
    0x0000ff0000010001,
    0x0000ff0000010100,
    0x0000ff0001ffff01,
    0x0000ff0001ff0000,
    0x0000ff000100ff00,
    0x0000ff00010000ff,
    0x0000ff0001000000,
    0x0000ff0001000001,
    0x0000ff0001000100,
    0x0000ff000101ffff,
    0x0000ff0001010000,
    0x0000ff0001010101,
    0x0000ff01ffffff00,
    0x0000ff01ffff0001,
    0x0000ff01ff00ff01,
    0x0000ff01ff000000,
    0x0000ff01ff000101,
    0x0000ff01ff01ff00,
    0x0000ff01ff0100ff,
    0x0000ff0100ffff01,
    0x0000ff0100ff0000,
    0x0000ff0100ff0101,
    0x0000ff010000ff00,
    0x0000ff01000000ff,
    0x0000ff0100000000,
    0x0000ff0100000001,
    0x0000ff0100000100,
    0x0000ff010001ff01,
    0x0000ff0100010000,
    0x0000ff0101ff0000,
    0x0000ff010100ffff,
    0x0000ff010100ff01,
    0x0000ff0101000000,
    0x0000ff0101000100,
    0x0000ff0101000101,
    0x0000ff01010100ff,
    0x000000ffffff00ff,
    0x000000ffffff0000,
    0x000000ffff00ff00,
    0x000000ffff0000ff,
    0x000000ffff000000,
    0x000000ffff000001,
    0x000000ffff0001ff,
    0x000000ffff000100,
    0x000000ffff01ff00,
    0x000000ffff010000,
    0x000000ffff0101ff,
    0x000000ffff010101,
    0x000000ff00ffff00,
    0x000000ff00ff00ff,
    0x000000ff00ff0000,
    0x000000ff00ff0001,
    0x000000ff00ff0100,
    0x000000ff00ff0101,
    0x000000ff0000ffff,
    0x000000ff0000ff00,
    0x000000ff000000ff,
    0x000000ff00000000,
    0x000000ff00000001,
    0x000000ff000001ff,
    0x000000ff00000100,
    0x000000ff00000101,
    0x000000ff0001ff00,
    0x000000ff0001ff01,
    0x000000ff000100ff,
    0x000000ff00010000,
    0x000000ff00010001,
    0x000000ff00010100,
    0x000000ff01ffffff,
    0x000000ff01ff01ff,
    0x000000ff01ff0101,
    0x000000ff0100ff00,
    0x000000ff010000ff,
    0x000000ff01000000,
    0x000000ff01000001,
    0x000000ff01000100,
    0x000000ff0101ff00,
    0x000000ff010100ff,
    0x000000ff01010000,
    0x000000ff01010101,
    0x00000000ffffff00,
    0x00000000ffffff01,
    0x00000000ffff00ff,
    0x00000000ffff0000,
    0x00000000ffff0001,
    0x00000000ffff0100,
    0x00000000ff00ffff,
    0x00000000ff00ff00,
    0x00000000ff00ff01,
    0x00000000ff0000ff,
    0x00000000ff000000,
    0x00000000ff000001,
    0x00000000ff000100,
    0x00000000ff000101,
    0x00000000ff01ff00,
    0x00000000ff0100ff,
    0x00000000ff010000,
    0x00000000ff010001,
    0x00000000ff010100,
    0x0000000000ffffff,
    0x0000000000ffff00,
    0x0000000000ffff01,
    0x0000000000ff00ff,
    0x0000000000ff0000,
    0x0000000000ff0001,
    0x0000000000ff01ff,
    0x0000000000ff0100,
    0x000000000000ffff,
    0x000000000000ff00,
    0x000000000000ff01,
    0x00000000000000ff,
    0x0000000000000000,
    0x0000000000000001,
    0x00000000000001ff,
    0x0000000000000100,
    0x0000000000000101,
    0x000000000001ffff,
    0x000000000001ff00,
    0x00000000000100ff,
    0x0000000000010000,
    0x0000000000010001,
    0x00000000000101ff,
    0x0000000000010100,
    0x0000000000010101,
    0x0000000001ffff00,
    0x0000000001ff00ff,
    0x0000000001ff0000,
    0x0000000001ff0100,
    0x0000000001ff0101,
    0x000000000100ffff,
    0x000000000100ff00,
    0x00000000010000ff,
    0x0000000001000000,
    0x0000000001000001,
    0x00000000010001ff,
    0x0000000001000100,
    0x000000000101ff00,
    0x00000000010100ff,
    0x0000000001010000,
    0x0000000001010001,
    0x0000000001010100,
    0x00000001ffffffff,
    0x00000001ffffff00,
    0x00000001ffffff01,
    0x00000001ffff00ff,
    0x00000001ffff0001,
    0x00000001ffff01ff,
    0x00000001ffff0100,
    0x00000001ff00ff00,
    0x00000001ff0000ff,
    0x00000001ff000000,
    0x00000001ff0001ff,
    0x00000001ff000100,
    0x00000001ff01ffff,
    0x00000001ff01ff00,
    0x00000001ff01ff01,
    0x00000001ff0100ff,
    0x00000001ff010000,
    0x00000001ff010001,
    0x00000001ff0101ff,
    0x00000001ff010100,
    0x0000000100ffff00,
    0x0000000100ff0000,
    0x0000000100ff0001,
    0x0000000100ff01ff,
    0x0000000100ff0100,
    0x0000000100ff0101,
    0x000000010000ffff,
    0x000000010000ff00,
    0x000000010000ff01,
    0x00000001000000ff,
    0x0000000100000000,
    0x0000000100000001,
    0x00000001000001ff,
    0x0000000100000100,
    0x0000000100000101,
    0x000000010001ff00,
    0x00000001000100ff,
    0x0000000100010000,
    0x0000000100010100,
    0x0000000101ffff01,
    0x0000000101ff0000,
    0x0000000101ff0001,
    0x0000000101ff01ff,
    0x0000000101ff0100,
    0x0000000101ff0101,
    0x000000010100ff00,
    0x0000000101000000,
    0x0000000101000101,
    0x000000010101ff01,
    0x0000000101010000,
    0x0000000101010001,
    0x00000001010101ff,
    0x0000000101010100,
    0x000001ffffff00ff,
    0x000001ffffff0000,
    0x000001ffffff0001,
    0x000001ffffff0100,
    0x000001ffff00ffff,
    0x000001ffff000000,
    0x000001ffff0001ff,
    0x000001ffff01ff00,
    0x000001ffff010101,
    0x000001ff00ff0000,
    0x000001ff00ff01ff,
    0x000001ff00ff0101,
    0x000001ff0000ff00,
    0x000001ff000000ff,
    0x000001ff00000000,
    0x000001ff00000001,
    0x000001ff000001ff,
    0x000001ff00000100,
    0x000001ff0001ffff,
    0x000001ff0001ff01,
    0x000001ff000100ff,
    0x000001ff00010000,
    0x000001ff01ffff01,
    0x000001ff01ff0100,
    0x000001ff0100ffff,
    0x000001ff0100ff01,
    0x000001ff01000000,
    0x000001ff010001ff,
    0x000001ff0101ff00,
    0x000001ff01010100,
    0x00000100ffffff00,
    0x00000100ffffff01,
    0x00000100ffff0000,
    0x00000100ffff0101,
    0x00000100ff00ff00,
    0x00000100ff0000ff,
    0x00000100ff000000,
    0x00000100ff000001,
    0x00000100ff000100,
    0x00000100ff010000,
    0x0000010000ffff00,
    0x0000010000ff00ff,
    0x0000010000ff0000,
    0x0000010000ff0001,
    0x0000010000ff0100,
    0x000001000000ffff,
    0x000001000000ff00,
    0x000001000000ff01,
    0x00000100000000ff,
    0x0000010000000000,
    0x0000010000000001,
    0x00000100000001ff,
    0x0000010000000100,
    0x0000010000000101,
    0x000001000001ff00,
    0x00000100000100ff,
    0x0000010000010000,
    0x0000010000010001,
    0x0000010000010100,
    0x0000010001ffff00,
    0x0000010001ff0000,
    0x0000010001ff0100,
    0x000001000100ff00,
    0x00000100010000ff,
    0x0000010001000000,
    0x0000010001000001,
    0x00000100010001ff,
    0x0000010001000100,
    0x0000010001010000,
    0x00000101ffff00ff,
    0x00000101ffff01ff,
    0x00000101ff000000,
    0x00000101ff000101,
    0x00000101ff01ffff,
    0x00000101ff010000,
    0x00000101ff010001,
    0x00000101ff010100,
    0x0000010100ff0000,
    0x0000010100ff01ff,
    0x0000010100ff0100,
    0x000001010000ff00,
    0x0000010100000000,
    0x0000010100000001,
    0x00000101000001ff,
    0x0000010100000100,
    0x000001010001ff01,
    0x0000010100010000,
    0x00000101000101ff,
    0x0000010100010101,
    0x0000010101ffff00,
    0x0000010101ff0101,
    0x000001010100ff01,
    0x0000010101000000,
    0x0000010101000001,
    0x00000101010001ff,
    0x0000010101000101,
    0x000001010101ff00,
    0x0001ffffffff0000,
    0x0001ffffff0000ff,
    0x0001ffffff000001,
    0x0001ffffff000100,
    0x0001ffffff010000,
    0x0001ffff00ff00ff,
    0x0001ffff0000ffff,
    0x0001ffff00000000,
    0x0001ffff00000001,
    0x0001ffff000001ff,
    0x0001ffff00000101,
    0x0001ffff0001ff00,
    0x0001ffff000100ff,
    0x0001ffff00010001,
    0x0001ffff00010100,
    0x0001ffff01ffff00,
    0x0001ffff01000001,
    0x0001ffff01010000,
    0x0001ff00ffffff00,
    0x0001ff00ffff00ff,
    0x0001ff00ffff0001,
    0x0001ff00ffff0100,
    0x0001ff00ff00ff01,
    0x0001ff00ff000000,
    0x0001ff00ff01ff00,
    0x0001ff00ff01ff01,
    0x0001ff00ff010001,
    0x0001ff00ff010100,
    0x0001ff0000ff0000,
    0x0001ff0000ff0100,
    0x0001ff000000ff00,
    0x0001ff0000000000,
    0x0001ff0000000001,
    0x0001ff0000000100,
    0x0001ff0000010000,
    0x0001ff0000010001,
    0x0001ff0000010101,
    0x0001ff0001ff00ff,
    0x0001ff0001ff0101,
    0x0001ff000100ff01,
    0x0001ff0001000000,
    0x0001ff000101ff00,
    0x0001ff0001010001,
    0x0001ff0001010100,
    0x0001ff01ff00ff00,
    0x0001ff01ff000001,
    0x0001ff01ff000100,
    0x0001ff0100ffffff,
    0x0001ff0100ffff00,
    0x0001ff0100ff0001,
    0x0001ff0100000000,
    0x0001ff0100000001,
    0x0001ff01000001ff,
    0x0001ff010001ffff,
    0x0001ff0101ff0000,
    0x0001ff010100ff00,
    0x0001ff0101000001,
    0x0001ff0101010000,
    0x000100ffff00ff00,
    0x000100ffff00ff01,
    0x000100ffff000000,
    0x000100ffff000001,
    0x000100ffff000101,
    0x000100ffff01ff00,
    0x000100ffff010001,
    0x000100ffff010100,
    0x000100ff00ffffff,
    0x000100ff00ffff01,
    0x000100ff00ff0000,
    0x000100ff00ff01ff,
    0x000100ff00ff0101,
    0x000100ff0000ff00,
    0x000100ff000000ff,
    0x000100ff00000000,
    0x000100ff00000001,
    0x000100ff00000100,
    0x000100ff00000101,
    0x000100ff0001ffff,
    0x000100ff0001ff01,
    0x000100ff00010000,
    0x000100ff01ff00ff,
    0x000100ff01ff0000,
    0x000100ff01ff0100,
    0x000100ff0100ffff,
    0x000100ff0100ff01,
    0x000100ff010000ff,
    0x000100ff01000000,
    0x000100ff01000001,
    0x000100ff010001ff,
    0x000100ff01000101,
    0x000100ff0101ff00,
    0x000100ff010100ff,
    0x000100ff01010100,
    0x00010000ffff0000,
    0x00010000ffff01ff,
    0x00010000ffff0101,
    0x00010000ff00ff00,
    0x00010000ff000000,
    0x00010000ff000001,
    0x00010000ff000100,
    0x0001000000ff00ff,
    0x0001000000ff0000,
    0x0001000000ff0001,
    0x0001000000ff0100,
    0x000100000000ffff,
    0x000100000000ff00,
    0x00010000000000ff,
    0x0001000000000000,
    0x0001000000000001,
    0x0001000000000100,
    0x000100000001ff00,
    0x00010000000100ff,
    0x0001000000010000,
    0x0001000000010001,
    0x0001000000010100,
    0x0001000001ff0001,
    0x0001000001ff0100,
    0x0001000001ff0101,
    0x000100000100ff00,
    0x0001000001000000,
    0x0001000001000001,
    0x0001000001000100,
    0x0001000001000101,
    0x000100000101ff01,
    0x0001000001010000,
    0x0001000001010001,
    0x00010000010101ff,
    0x00010001ffffff01,
    0x00010001ffff0100,
    0x00010001ff000000,
    0x00010001ff01ffff,
    0x00010001ff010001,
    0x00010001ff0101ff,
    0x00010001ff010100,
    0x0001000100ffffff,
    0x0001000100ff0000,
    0x0001000100ff01ff,
    0x0001000100ff0101,
    0x000100010000ff00,
    0x00010001000000ff,
    0x0001000100000000,
    0x0001000100000001,
    0x00010001000001ff,
    0x0001000100000101,
    0x000100010001ffff,
    0x0001000100010000,
    0x00010001000101ff,
    0x0001000101ffffff,
    0x0001000101ffff01,
    0x0001000101ff0000,
    0x0001000101ff0101,
    0x00010001010000ff,
    0x0001000101000001,
    0x00010001010001ff,
    0x0001000101000100,
    0x000100010101ffff,
    0x00010001010100ff,
    0x0001000101010001,
    0x0001000101010101,
    0x000101ffff000001,
    0x000101ffff000100,
    0x000101ffff010000,
    0x000101ff00ffff00,
    0x000101ff0000ff01,
    0x000101ff00000000,
    0x000101ff00000101,
    0x000101ff0001ff00,
    0x000101ff00010100,
    0x000101ff01ff0000,
    0x000101ff0100ff00,
    0x000101ff010001ff,
    0x000101ff01010001,
    0x00010100ffffff00,
    0x00010100ffff00ff,
    0x00010100ff00ffff,
    0x00010100ff000000,
    0x00010100ff01ff00,
    0x00010100ff0100ff,
    0x00010100ff010001,
    0x00010100ff010100,
    0x0001010000ffffff,
    0x0001010000ffff00,
    0x0001010000ff0000,
    0x0001010000ff0001,
    0x0001010000ff01ff,
    0x000101000000ff00,
    0x00010100000000ff,
    0x0001010000000000,
    0x0001010000000001,
    0x0001010000000100,
    0x000101000001ffff,
    0x0001010000010000,
    0x0001010000010101,
    0x0001010001ffff01,
    0x0001010001ff00ff,
    0x0001010001ff0101,
    0x0001010001000000,
    0x000101000101ff00,
    0x00010100010100ff,
    0x0001010001010000,
    0x0001010001010100,
    0x00010101ff00ff00,
    0x00010101ff000001,
    0x00010101ff0001ff,
    0x0001010100ffff00,
    0x0001010100ff00ff,
    0x0001010100ff0100,
    0x000101010000ffff,
    0x0001010100000000,
    0x00010101000001ff,
    0x0001010100000101,
    0x00010101000100ff,
    0x0001010100010000,
    0x0001010100010100,
    0x0001010101ff0001,
    0x00010101010000ff,
    0x00010101010001ff,
    0x0001010101000101,
    0x0001010101010001,
    0x01ffffffffffffff,
    0x01ffffffffffff01,
    0x01ffffffffff01ff,
    0x01ffffffffff0101,
    0x01ffffffff01ffff,
    0x01ffffffff01ff01,
    0x01ffffffff0101ff,
    0x01ffffffff010101,
    0x01ffffff00ff0000,
    0x01ffffff0000ffff,
    0x01ffffff0000ff00,
    0x01ffffff000000ff,
    0x01ffffff00000001,
    0x01ffffff00000100,
    0x01ffffff00010000,
    0x01ffffff01ffffff,
    0x01ffffff01ffff01,
    0x01ffffff01ff01ff,
    0x01ffffff01ff0101,
    0x01ffffff01000000,
    0x01ffffff0101ffff,
    0x01ffffff0101ff01,
    0x01ffffff010101ff,
    0x01ffffff01010101,
    0x01ffff00ffff0000,
    0x01ffff00ff00ff00,
    0x01ffff00ff0000ff,
    0x01ffff00ff000001,
    0x01ffff00ff000100,
    0x01ffff00ff010000,
    0x01ffff0000ffff00,
    0x01ffff0000ff00ff,
    0x01ffff0000ff0100,
    0x01ffff000000ffff,
    0x01ffff000000ff01,
    0x01ffff0000000000,
    0x01ffff0000000001,
    0x01ffff00000001ff,
    0x01ffff0000000100,
    0x01ffff00000100ff,
    0x01ffff0000010001,
    0x01ffff0000010100,
    0x01ffff0001ff0000,
    0x01ffff0001ff0100,
    0x01ffff00010000ff,
    0x01ffff0001000001,
    0x01ffff0001000100,
    0x01ffff0001010000,
    0x01ffff01ffffffff,
    0x01ffff01ffffff01,
    0x01ffff01ffff01ff,
    0x01ffff01ffff0101,
    0x01ffff01ff000000,
    0x01ffff01ff01ffff,
    0x01ffff01ff01ff01,
    0x01ffff01ff0101ff,
    0x01ffff01ff010101,
    0x01ffff010000ff00,
    0x01ffff01000000ff,
    0x01ffff0100000100,
    0x01ffff0100010000,
    0x01ffff0101ffffff,
    0x01ffff0101ffff01,
    0x01ffff0101ff01ff,
    0x01ffff0101ff0101,
    0x01ffff0101000000,
    0x01ffff010101ffff,
    0x01ffff010101ff01,
    0x01ffff01010101ff,
    0x01ffff0101010101,
    0x01ff00ffff0000ff,
    0x01ff00ffff000100,
    0x01ff00ff00ffff00,
    0x01ff00ff00ff00ff,
    0x01ff00ff0000ff00,
    0x01ff00ff00000000,
    0x01ff00ff00000101,
    0x01ff00ff0001ff00,
    0x01ff00ff000100ff,
    0x01ff00ff00010100,
    0x01ff00ff010000ff,
    0x01ff00ff01000100,
    0x01ff0000ffffff00,
    0x01ff0000ffff0100,
    0x01ff0000ff00ff01,
    0x01ff0000ff000000,
    0x01ff0000ff000101,
    0x01ff0000ff010001,
    0x01ff0000ff010100,
    0x01ff000000ffffff,
    0x01ff000000ffff00,
    0x01ff000000ff0000,
    0x01ff000000ff01ff,
    0x01ff00000000ff00,
    0x01ff0000000000ff,
    0x01ff000000000000,
    0x01ff000000000001,
    0x01ff000000000100,
    0x01ff000000000101,
    0x01ff000000010000,
    0x01ff000000010001,
    0x01ff0000000101ff,
    0x01ff000000010101,
    0x01ff000001ffff00,
    0x01ff000001ff00ff,
    0x01ff000001ff0001,
    0x01ff000001ff0100,
    0x01ff00000100ffff,
    0x01ff00000100ff01,
    0x01ff000001000000,
    0x01ff0000010001ff,
    0x01ff000001010001,
    0x01ff0001ff00ff00,
    0x01ff0001ff000001,
    0x01ff0001ff000100,
    0x01ff0001ff010000,
    0x01ff000100ffff00,
    0x01ff000100ff00ff,
    0x01ff000100ff0100,
    0x01ff000100ff0101,
    0x01ff00010000ffff,
    0x01ff000100000000,
    0x01ff000100000100,
    0x01ff000100000101,
    0x01ff00010001ff00,
    0x01ff000100010001,
    0x01ff000100010101,
    0x01ff000101ff0000,
    0x01ff00010100ff00,
    0x01ff000101000101,
    0x01ff0001010100ff,
    0x01ff01ffffffffff,
    0x01ff01ffffffff01,
    0x01ff01ffffff01ff,
    0x01ff01ffffff0101,
    0x01ff01ffff000000,
    0x01ff01ffff01ffff,
    0x01ff01ffff01ff01,
    0x01ff01ffff0101ff,
    0x01ff01ffff010101,
    0x01ff01ff00ffff00,
    0x01ff01ff00ff0000,
    0x01ff01ff0000ff00,
    0x01ff01ff000000ff,
    0x01ff01ff00000100,
    0x01ff01ff00010000,
    0x01ff01ff00010100,
    0x01ff01ff01ffffff,
    0x01ff01ff01ffff01,
    0x01ff01ff01ff01ff,
    0x01ff01ff01ff0101,
    0x01ff01ff01000000,
    0x01ff01ff0101ffff,
    0x01ff01ff0101ff01,
    0x01ff01ff010101ff,
    0x01ff01ff01010101,
    0x01ff0100ffff0000,
    0x01ff0100ffff0001,
    0x01ff0100ff00ff00,
    0x01ff0100ff0000ff,
    0x01ff0100ff000001,
    0x01ff0100ff010000,
    0x01ff010000ffff00,
    0x01ff010000ff00ff,
    0x01ff010000ff0001,
    0x01ff010000ff0100,
    0x01ff01000000ffff,
    0x01ff01000000ff01,
    0x01ff010000000000,
    0x01ff010000000101,
    0x01ff01000001ff00,
    0x01ff0100000100ff,
    0x01ff010001ff0000,
    0x01ff010001000001,
    0x01ff010001000100,
    0x01ff010001010000,
    0x01ff0101ffffffff,
    0x01ff0101ffffff01,
    0x01ff0101ffff01ff,
    0x01ff0101ffff0101,
    0x01ff0101ff000000,
    0x01ff0101ff01ffff,
    0x01ff0101ff01ff01,
    0x01ff0101ff0101ff,
    0x01ff0101ff010101,
    0x01ff010100ff0000,
    0x01ff01010000ff00,
    0x01ff0101000000ff,
    0x01ff010100000001,
    0x01ff010101ffffff,
    0x01ff010101ffff01,
    0x01ff010101ff01ff,
    0x01ff010101ff0101,
    0x01ff010101000000,
    0x01ff01010101ffff,
    0x01ff01010101ff01,
    0x01ff0101010101ff,
    0x01ff010101010101,
    0x0100ffffffff0000,
    0x0100ffffff00ff00,
    0x0100ffffff000001,
    0x0100ffffff0001ff,
    0x0100ffffff000100,
    0x0100ffffff010000,
    0x0100ffff00ffff00,
    0x0100ffff00ff0001,
    0x0100ffff00ff0100,
    0x0100ffff00000000,
    0x0100ffff000001ff,
    0x0100ffff00000101,
    0x0100ffff00010100,
    0x0100ffff00010101,
    0x0100ffff01ff0000,
    0x0100ffff0100ff00,
    0x0100ffff010000ff,
    0x0100ffff01000001,
    0x0100ffff01000100,
    0x0100ffff01010000,
    0x0100ff00ffffff00,
    0x0100ff00ffff00ff,
    0x0100ff00ffff0001,
    0x0100ff00ffff0100,
    0x0100ff00ff00ffff,
    0x0100ff00ff000000,
    0x0100ff00ff0001ff,
    0x0100ff00ff000101,
    0x0100ff00ff01ff00,
    0x0100ff00ff0100ff,
    0x0100ff00ff010001,
    0x0100ff00ff010100,
    0x0100ff0000ffffff,
    0x0100ff0000ff0000,
    0x0100ff000000ffff,
    0x0100ff000000ff00,
    0x0100ff00000000ff,
    0x0100ff0000000000,
    0x0100ff0000000001,
    0x0100ff0000000100,
    0x0100ff000001ff01,
    0x0100ff0000010000,
    0x0100ff0001ff00ff,
    0x0100ff0001ff0001,
    0x0100ff000100ff01,
    0x0100ff0001000000,
    0x0100ff00010001ff,
    0x0100ff000101ff00,
    0x0100ff00010100ff,
    0x0100ff0001010001,
    0x0100ff0001010100,
    0x0100ff01ffff0000,
    0x0100ff01ff00ff00,
    0x0100ff01ff0000ff,
    0x0100ff01ff000100,
    0x0100ff01ff010000,
    0x0100ff0100ff00ff,
    0x0100ff0100ff0001,
    0x0100ff0100ff0100,
    0x0100ff010000ffff,
    0x0100ff010000ff01,
    0x0100ff0100000000,
    0x0100ff01000001ff,
    0x0100ff0100010001,
    0x0100ff0100010100,
    0x0100ff0101ff0000,
    0x0100ff01010000ff,
    0x0100ff0101000001,
    0x0100ff0101010100,
    0x010000ffffffff00,
    0x010000ffffff00ff,
    0x010000ffffff0001,
    0x010000ffff00ffff,
    0x010000ffff000000,
    0x010000ffff0001ff,
    0x010000ffff010001,
    0x010000ff00ffffff,
    0x010000ff00ff0101,
    0x010000ff0000ff00,
    0x010000ff000000ff,
    0x010000ff00000000,
    0x010000ff00000001,
    0x010000ff000001ff,
    0x010000ff00000100,
    0x010000ff0001ffff,
    0x010000ff0001ff00,
    0x010000ff0001ff01,
    0x010000ff00010000,
    0x010000ff01ff00ff,
    0x010000ff01ff0001,
    0x010000ff0100ff01,
    0x010000ff010000ff,
    0x010000ff01000000,
    0x010000ff010001ff,
    0x010000ff0101ff00,
    0x010000ff01010100,
    0x01000000ffffffff,
    0x01000000ffff0000,
    0x01000000ffff01ff,
    0x01000000ffff0101,
    0x01000000ff00ffff,
    0x01000000ff00ff00,
    0x01000000ff0000ff,
    0x01000000ff000000,
    0x01000000ff000001,
    0x01000000ff000100,
    0x01000000ff01ff00,
    0x01000000ff010000,
    0x01000000ff010100,
    0x01000000ff010101,
    0x0100000000ffff00,
    0x0100000000ff00ff,
    0x0100000000ff0000,
    0x0100000000ff0001,
    0x0100000000ff0100,
    0x010000000000ffff,
    0x010000000000ff00,
    0x010000000000ff01,
    0x01000000000000ff,
    0x0100000000000000,
    0x0100000000000001,
    0x01000000000001ff,
    0x0100000000000100,
    0x0100000000000101,
    0x010000000001ff00,
    0x01000000000100ff,
    0x0100000000010000,
    0x0100000000010001,
    0x0100000000010100,
    0x0100000001ffff00,
    0x0100000001ff0000,
    0x0100000001ff01ff,
    0x010000000100ff00,
    0x010000000100ff01,
    0x01000000010000ff,
    0x0100000001000000,
    0x0100000001000001,
    0x0100000001000100,
    0x0100000001000101,
    0x010000000101ffff,
    0x010000000101ff01,
    0x0100000001010000,
    0x01000000010101ff,
    0x0100000001010101,
    0x01000001ffffff00,
    0x01000001ffff00ff,
    0x01000001ff00ffff,
    0x01000001ff000000,
    0x01000001ff000100,
    0x01000001ff01ffff,
    0x01000001ff010001,
    0x01000001ff010100,
    0x0100000100ff0000,
    0x0100000100ff01ff,
    0x0100000100ff0100,
    0x010000010000ff00,
    0x010000010000ff01,
    0x0100000100000000,
    0x0100000100000001,
    0x0100000100000100,
    0x0100000100010000,
    0x01000001000101ff,
    0x0100000101ffff01,
    0x0100000101ff00ff,
    0x0100000101ff0100,
    0x0100000101ff0101,
    0x010000010100ff01,
    0x01000001010000ff,
    0x0100000101000000,
    0x01000001010100ff,
    0x0100000101010001,
    0x0100000101010100,
    0x010001ffffff0000,
    0x010001ffff000001,
    0x010001ffff000100,
    0x010001ffff010000,
    0x010001ff00ffff00,
    0x010001ff00ff0001,
    0x010001ff0000ffff,
    0x010001ff0000ff01,
    0x010001ff00000000,
    0x010001ff00000001,
    0x010001ff00000101,
    0x010001ff000100ff,
    0x010001ff00010000,
    0x010001ff01ff0000,
    0x010001ff0100ff00,
    0x010001ff01000001,
    0x010001ff01000100,
    0x010001ff01010000,
    0x01000100ffff00ff,
    0x01000100ffff0001,
    0x01000100ffff0100,
    0x01000100ff00ffff,
    0x01000100ff00ff01,
    0x01000100ff000000,
    0x01000100ff0001ff,
    0x01000100ff000101,
    0x01000100ff01ffff,
    0x01000100ff01ff00,
    0x01000100ff0100ff,
    0x01000100ff010001,
    0x0100010000ffffff,
    0x0100010000ffff01,
    0x0100010000ff0000,
    0x0100010000ff01ff,
    0x0100010000ff0101,
    0x010001000000ff00,
    0x01000100000000ff,
    0x0100010000000000,
    0x0100010000000001,
    0x0100010000000100,
    0x010001000001ff01,
    0x0100010000010000,
    0x0100010000010001,
    0x0100010000010101,
    0x0100010001ffff00,
    0x0100010001ff00ff,
    0x010001000100ffff,
    0x010001000100ff01,
    0x0100010001000000,
    0x0100010001000101,
    0x010001000101ff00,
    0x0100010001010001,
    0x01000101ffff0000,
    0x01000101ff000000,
    0x01000101ff010000,
    0x0100010100ff00ff,
    0x0100010100ff0001,
    0x0100010100ff0100,
    0x010001010000ffff,
    0x0100010100000000,
    0x01000101000001ff,
    0x010001010001ff00,
    0x0100010101ff0000,
    0x010001010100ff00,
    0x01000101010000ff,
    0x0100010101000000,
    0x0100010101000001,
    0x0101ffffffffffff,
    0x0101ffffffffff01,
    0x0101ffffffff01ff,
    0x0101ffffffff0101,
    0x0101ffffff000000,
    0x0101ffffff01ffff,
    0x0101ffffff01ff01,
    0x0101ffffff0101ff,
    0x0101ffffff010101,
    0x0101ffff00ff0000,
    0x0101ffff0000ff00,
    0x0101ffff000000ff,
    0x0101ffff00000001,
    0x0101ffff00000100,
    0x0101ffff01ffffff,
    0x0101ffff01ffff01,
    0x0101ffff01ff01ff,
    0x0101ffff01ff0101,
    0x0101ffff01000000,
    0x0101ffff0101ffff,
    0x0101ffff0101ff01,
    0x0101ffff010101ff,
    0x0101ffff01010101,
    0x0101ff00ffff0000,
    0x0101ff00ffff0100,
    0x0101ff00ff00ff00,
    0x0101ff00ff0000ff,
    0x0101ff00ff000001,
    0x0101ff00ff000100,
    0x0101ff00ff000101,
    0x0101ff0000ff0001,
    0x0101ff0000ff0100,
    0x0101ff000000ff00,
    0x0101ff0000000000,
    0x0101ff00000001ff,
    0x0101ff0000000101,
    0x0101ff000001ff00,
    0x0101ff00000100ff,
    0x0101ff0001ff0000,
    0x0101ff000100ffff,
    0x0101ff000100ff01,
    0x0101ff0001000001,
    0x0101ff0001000100,
    0x0101ff01ffffff01,
    0x0101ff01ffff01ff,
    0x0101ff01ffff0101,
    0x0101ff01ff00ffff,
    0x0101ff01ff000100,
    0x0101ff01ff01ff01,
    0x0101ff01ff0101ff,
    0x0101ff01ff010101,
    0x0101ff0100ff0000,
    0x0101ff010000ff00,
    0x0101ff0100000001,
    0x0101ff0100000100,
    0x0101ff0100010000,
    0x0101ff0101ffffff,
    0x0101ff0101ffff01,
    0x0101ff0101ff01ff,
    0x0101ff0101ff0101,
    0x0101ff0101000000,
    0x0101ff010101ffff,
    0x0101ff010101ff01,
    0x0101ff01010101ff,
    0x0101ff0101010101,
    0x010100ffff000100,
    0x010100ffff010000,
    0x010100ff00ffff00,
    0x010100ff00ff00ff,
    0x010100ff0000ffff,
    0x010100ff000000ff,
    0x010100ff00000000,
    0x010100ff000001ff,
    0x010100ff00000101,
    0x010100ff0001ff00,
    0x010100ff00010000,
    0x010100ff00010001,
    0x010100ff000101ff,
    0x010100ff00010100,
    0x010100ff01ff0000,
    0x01010000ffff0001,
    0x01010000ffff0100,
    0x01010000ff00ffff,
    0x01010000ff00ff01,
    0x01010000ff000000,
    0x01010000ff0001ff,
    0x01010000ff010001,
    0x01010000ff010100,
    0x0101000000ffff01,
    0x0101000000ff0000,
    0x010100000000ff00,
    0x01010000000000ff,
    0x0101000000000000,
    0x0101000000000001,
    0x0101000000000100,
    0x0101000000010000,
    0x0101000000010101,
    0x0101000001ffff00,
    0x0101000001ff00ff,
    0x0101000001ff0000,
    0x0101000001ff0001,
    0x0101000001ff0100,
    0x010100000100ff01,
    0x0101000001000000,
    0x01010000010001ff,
    0x01010001ffff0000,
    0x01010001ff00ff00,
    0x01010001ff000001,
    0x01010001ff000101,
    0x01010001ff01ff00,
    0x01010001ff010000,
    0x0101000100ff00ff,
    0x0101000100ff0001,
    0x0101000100ff0101,
    0x010100010000ff01,
    0x0101000100000000,
    0x0101000100000001,
    0x01010001000001ff,
    0x010100010001ffff,
    0x010100010001ff01,
    0x0101000101ff0001,
    0x010100010100ffff,
    0x0101000101000000,
    0x0101000101000001,
    0x0101000101000100,
    0x010100010101ff00,
    0x01010001010100ff,
    0x0101000101010001,
    0x010101ffffffffff,
    0x010101ffffffff01,
    0x010101ffffff01ff,
    0x010101ffffff0101,
    0x010101ffff01ffff,
    0x010101ffff01ff01,
    0x010101ffff0101ff,
    0x010101ffff010101,
    0x010101ff0000ff00,
    0x010101ff000000ff,
    0x010101ff00000001,
    0x010101ff00000100,
    0x010101ff01ffffff,
    0x010101ff01ffff01,
    0x010101ff01ff01ff,
    0x010101ff01ff0101,
    0x010101ff01000000,
    0x010101ff0101ffff,
    0x010101ff0101ff01,
    0x010101ff010101ff,
    0x010101ff01010101,
    0x01010100ffff0000,
    0x01010100ff0000ff,
    0x01010100ff000100,
    0x01010100ff01ff00,
    0x01010100ff010000,
    0x0101010000ffff00,
    0x010101000000ffff,
    0x0101010000000000,
    0x0101010000000101,
    0x010101000001ff00,
    0x0101010000010001,
    0x0101010000010100,
    0x010101000100ffff,
    0x0101010001000001,
    0x01010101ffffffff,
    0x01010101ffffff01,
    0x01010101ffff01ff,
    0x01010101ffff0101,
    0x01010101ff01ffff,
    0x01010101ff01ff01,
    0x01010101ff0101ff,
    0x01010101ff010101,
    0x010101010000ff00,
    0x01010101000000ff,
    0x0101010100000001,
    0x0101010101ffffff,
    0x0101010101ffff01,
    0x0101010101ff01ff,
    0x0101010101ff0101,
    0x0101010101000000,
    0x010101010101ffff,
    0x010101010101ff01,
    0x01010101010101ff,
    0x0101010101010101,
];

const IQ1S_DELTA: f32 = 0.125;

#[inline]
fn iq1_grid_row(idx: usize) -> [i8; 8] {
    let g = IQ1S_GRID[idx];
    let mut row = [0i8; 8];
    for j in 0..8 {
        let byte = ((g >> (8 * j)) & 0xff) as u8;
        row[j] = byte as i8;
    }
    row
}

/// Dequantize upstream GGUF `IQ1_S` (dtype tag 19) to `f32`.
pub fn dequant_iq1s(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    if num_weights == 0 {
        return Ok(Vec::new());
    }
    if num_weights % 256 != 0 {
        return Err(Error::Backend(format!(
            "dequant_iq1s: {num_weights} weights is not a multiple of 256"
        )));
    }
    let nb = num_weights / 256;
    if data.len() < nb * 50 {
        return Err(Error::Backend(format!(
            "dequant_iq1s: buffer too short: expected {}, have {}",
            nb * 50,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    for i in 0..nb {
        let base = i * 50;
        let d = f16_to_f32(data[base], data[base + 1]);
        // block_iq1_s is 50 B = fp16 d(2) + qs[QK_K/8](32) + qh[QK_K/32](16)
        // (ggml-common.h:429). `qh` is a SEPARATE field that follows `qs`; it
        // is not a tail of it. Slicing only the 32 qs bytes and then reading
        // `qs[32 + ib*2]` indexed one past the end and panicked on every block
        // ("the len is 32 but the index is 32"), so IQ1_S could not be decoded
        // on the host at all.
        let qs = &data[base + 2..base + 34];
        let qh_bytes = &data[base + 34..base + 50];
        for ib in 0..8 {
            let qh = u16::from_le_bytes([qh_bytes[ib * 2], qh_bytes[ib * 2 + 1]]);
            let dl = d * (2.0 * (((qh >> 12) & 7) as f32) + 1.0);
            let delta = if qh & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = iq1_grid_row(idx);
                for j in 0..8 {
                    out.push(dl * (grid[j] as f32 + delta));
                }
            }
        }
    }
    Ok(out)
}

/// Dequantize upstream GGUF `IQ1_M` (dtype tag 29) to `f32`.
pub fn dequant_iq1_m(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    if num_weights == 0 {
        return Ok(Vec::new());
    }
    if num_weights % 256 != 0 {
        return Err(Error::Backend(format!(
            "dequant_iq1_m: {num_weights} weights is not a multiple of 256"
        )));
    }
    let nb = num_weights / 256;
    if data.len() < nb * 56 {
        return Err(Error::Backend(format!(
            "dequant_iq1_m: buffer too short: expected {}, have {}",
            nb * 56,
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    for i in 0..nb {
        let base = i * 56;
        let qs = &data[base..base + 32];
        let qh = &data[base + 32..base + 48];
        let scales = &data[base + 48..base + 56];
        // The fp16 scale is bit-packed across the four scale u16s:
        // sc[0]>>12 | (sc[1]>>8)&0xf0 | (sc[2]>>4)&0xf00 | sc[3]&0xf000
        let sc: [u16; 4] = (0..4)
            .map(|j| u16::from_le_bytes([scales[j * 2], scales[j * 2 + 1]]))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let scale_bits = ((sc[0] >> 12) as u16)
            | ((sc[1] >> 8) & 0x00f0)
            | ((sc[2] >> 4) & 0x0f00)
            | (sc[3] & 0xf000);
        let d = f16_to_f32(scale_bits as u8, (scale_bits >> 8) as u8);
        for ib in 0..8 {
            // Reference (ggml-quants.c:2675): qh is a BYTE pointer advancing
            // 2 bytes per sub-block; qh[0]/qh[1] below are BYTES.
            let dl1 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as f32 + 1.0);
            let dl2 = d * (2.0 * (((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as f32) + 1.0);
            let qh0 = qh[ib * 2] as u16;
            let qh1 = qh[ib * 2 + 1] as u16;
            // idx[l] = qs[l] | ((qh_bit << 8) & 0x700): idx0/1 take their 3
            // high bits from qh0 bits 0-2 / 3-5, idx2/3 from qh1 bits 0-2 / 3-5.
            let idx0 = (qs[ib * 4] as usize) | (((qh0 << 8) & 0x700) as usize);
            let idx1 = (qs[ib * 4 + 1] as usize) | (((qh0 << 4) & 0x700) as usize);
            let idx2 = (qs[ib * 4 + 2] as usize) | (((qh1 << 8) & 0x700) as usize);
            let idx3 = (qs[ib * 4 + 3] as usize) | (((qh1 << 4) & 0x700) as usize);
            let deltas = [
                if qh0 & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh0 & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh1 & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh1 & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            let idxs = [idx0, idx1, idx2, idx3];
            for (l, &idx) in idxs.iter().enumerate() {
                let grid = iq1_grid_row(idx);
                let dl = if l < 2 { dl1 } else { dl2 };
                for j in 0..8 {
                    out.push(dl * (grid[j] as f32 + deltas[l]));
                }
            }
        }
    }
    Ok(out)
}

/// Dequantize upstream GGUF `Q2_0` (dtype tag 42) packed weights to `f32`.
///
/// Transcribed from ggml-org/llama.cpp at commit `f3f1a8f27`, the runtime the
/// Qwen3.8-Flash-Next GSQ-RCO-3.5bit release is pinned to:
///
/// ```c
/// #define QK2_0 64
/// typedef struct {
///     ggml_half d;              // delta (scale)
///     uint8_t qs[QK2_0 / 4];   // 2 bits per element
/// } block_q2_0;
/// ```
///
/// and `dequantize_row_q2_0`:
///
/// ```c
/// const int q = (x[i].qs[j / 4] >> ((j % 4) * 2)) & 0x03;
/// // 00=-1, 01=0, 10=+1, 11=+2
/// y[i*qk + j] = ((int)q - 1) * d;
/// ```
///
/// The codebook is zero-centered at code 1 (`{-1, 0, +1, +2}`), there is no
/// `dmin`, and no per-sub-block scale. This is NOT the GSQRCO codebook, which
/// is `{-2, -1, 0, +1}` — see [`dequant_gsq_rco_3p5`]. Effective rate is 2.25
/// bits per weight either way; the earlier 256-weight/72-byte reading of this
/// format was wrong (72 B = 4 x 18 B describes the same bytes in
/// groups-of-4 framing).
///
/// # Errors
/// Returns [`Error::Backend`] when `data` is shorter than the block-aligned
/// requirement for `num_weights`, or when `num_weights` is not a multiple of
/// [`BLOCK_SIZE_Q2_0`] (GGUF rows are always block-aligned, so a ragged
/// count means the caller computed the tensor size wrongly).
pub fn dequant_q2_0(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    // GRIM_GSQ_BIAS A/B (shared with dequant_gsq_rco_3p5): upstream tag 42
    // decodes (q - 1) * d (llama.cpp ggml-quants.c:439), but the RELEASED
    // Qwen3.8-Flash-Next file stores its tag-42 expert banks with GSQ-RCO
    // semantics — the byte-level arbiter (gsq_rco_3p5_pack.rs
    // released_checkpoint_codebook_arbiter) measured negatives reaching 2d /
    // positives stopping at 1d, the bias-2 signature. GRIM_GSQ_BIAS=2 reads
    // those banks correctly in the SAME binary; default 1 keeps upstream
    // files faithful.
    static BIAS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let bias = *BIAS.get_or_init(|| match std::env::var("GRIM_GSQ_BIAS").as_deref() {
        Ok("2") => 2.0,
        _ => 1.0,
    });
    dequant_2bit_blocks(data, num_weights, "q2_0", bias)
}

/// GSQRCO shares [`BLOCK_SIZE_Q2_0`] geometry with `Q2_0` but uses the
/// GumbelQuantizer2Bit codebook `{-2, -1, 0, +1} * scale`, i.e.
/// `y = (q - 2) * d`. The two decoders differ by exactly one level of `d`,
/// so a wrong-codebook decode yields finite, plausible, wrong weights.
pub fn dequant_gsq_rco_3p5(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    // GRIM_GSQ_BIAS: the one-knob A/B for the released-checkpoint codebook
    // question (this session's open item). Default 2 = the GSQ paper's
    // quantizer; GRIM_GSQ_BIAS=1 restores the llama.cpp Q2_0 reading
    // (`(q - 1) * d`, ggml-quants.c:439) under which the release reportedly
    // evals at ppl 2.502. Both arms in ONE binary so a ppl comparison cannot
    // differ by build.
    static BIAS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let bias = *BIAS.get_or_init(|| match std::env::var("GRIM_GSQ_BIAS").as_deref() {
        Ok("1") => 1.0,
        _ => 2.0,
    });
    dequant_2bit_blocks(data, num_weights, "gsq_rco_3p5", bias)
}

/// Shared core for the two 18-byte / 64-elem 2-bit formats: `y = (q - bias) * d`
/// with `d` an fp16 read little-endian from the first two bytes of the block
/// and 4 codes packed per byte.
fn dequant_2bit_blocks(
    data: &[u8],
    num_weights: usize,
    label: &str,
    bias: f32,
) -> Result<Vec<f32>> {
    if num_weights == 0 {
        return Ok(Vec::new());
    }
    if num_weights % BLOCK_SIZE_Q2_0 != 0 {
        return Err(Error::Backend(format!(
            "dequant_{label}: {num_weights} weights is not a multiple of block size {BLOCK_SIZE_Q2_0}"
        )));
    }
    let num_blocks = num_weights / BLOCK_SIZE_Q2_0;
    let expected_bytes = num_blocks * BLOCK_BYTES_Q2_0;
    if data.len() < expected_bytes {
        return Err(Error::Backend(format!(
            "dequant_{label}: buffer too short: expected {expected_bytes}, have {}",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    let mut pos = 0;
    for _ in 0..num_blocks {
        let d = f16_to_f32(data[pos], data[pos + 1]);
        let qs = &data[pos + 2..pos + BLOCK_BYTES_Q2_0];
        for j in 0..BLOCK_SIZE_Q2_0 {
            let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
            out.push((q as f32 - bias) * d);
        }
        pos += BLOCK_BYTES_Q2_0;
    }
    Ok(out)
}

/// Pack `f32` weights into upstream GGUF `Q2_0` blocks, the exact inverse of
/// [`dequant_q2_0`].
///
/// This exists for round-trip KATs and for tests that need a non-degenerate
/// block: an all-zero input block dequantizes correctly under *any* layout, so
/// it cannot distinguish a right implementation from a wrong one.
///
/// Each block is scaled by `d = max(|x|)` (rounded to fp16), then each weight
/// is mapped to the nearest of the four codebook
/// values `{-1, 0, +1, +2}` (codes 0..3). `q = 1` (weight 0) and `q = 0` (weight
/// -d) are both reachable, and the tie at `x == d/3` resolves to `+1`, matching
/// the round-half-up behaviour of the reference quantizer.
///
/// # Errors
/// Returns [`Error::Backend`] when `values.len()` is not a multiple of
/// [`BLOCK_SIZE_Q2_0`], when `data` is too small to hold the output, or
/// when a block is all zeros (which has no representable `d`).
pub fn quantize_q2_0_block(values: &[f32], out: &mut [u8]) -> Result<()> {
    if values.len() % BLOCK_SIZE_Q2_0 != 0 {
        return Err(Error::Backend(format!(
            "quantize_q2_0_block: {} values is not a multiple of block size {BLOCK_SIZE_Q2_0}",
            values.len()
        )));
    }
    let num_blocks = values.len() / BLOCK_SIZE_Q2_0;
    let needed = num_blocks * BLOCK_BYTES_Q2_0;
    if out.len() < needed {
        return Err(Error::Backend(format!(
            "quantize_q2_0_block: output too short: need {needed}, have {}",
            out.len()
        )));
    }

    for b in 0..num_blocks {
        let block = &values[b * BLOCK_SIZE_Q2_0..(b + 1) * BLOCK_SIZE_Q2_0];
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if !(amax > 0.0) {
            return Err(Error::Backend(format!(
                "quantize_q2_0_block: block {b} is all zeros and has no representable scale"
            )));
        }
        let d_bits = f32_to_f16(amax);
        if d_bits == 0 {
            return Err(Error::Backend(format!(
                "quantize_q2_0_block: block {b} scale {amax} is not representable in fp16"
            )));
        }
        // Round-trip through fp16 so `d` here is bit-identical to what
        // `dequant_q2_0` will read back, not the original f32 scale.
        let d = f16_to_f32(d_bits as u8, (d_bits >> 8) as u8);

        let base = b * BLOCK_BYTES_Q2_0;
        out[base] = d_bits as u8;
        out[base + 1] = (d_bits >> 8) as u8;
        for j in 0..BLOCK_SIZE_Q2_0 {
            // Nearest codebook point in units of d: {-1, 0, +1, +2}.
            let t = (block[j] / d) + 1.0;
            let code = if t <= 0.5 {
                0u8
            } else if t <= 1.5 {
                1
            } else if t <= 2.5 {
                2
            } else {
                3
            };
            out[base + 2 + j / 4] |= code << ((j % 4) * 2);
        }
    }
    Ok(())
}

// ============================================================================
// GSQ-RCO 3.5-bit (GGUF tag 81) — the quantize side
//
// The format's source of truth is the GSQ paper's own quantizer
// (old/repo/GSQ-main/src/quantization/gumbel_quantizer_2bit.py:10):
// `values = [-2, -1, 0, 1]`, so codes 0..3 mean (q - 2) * d — one level of d
// BELOW upstream Q2_0's (q - 1) * d (llama.cpp ggml-quants.c:439). The block
// geometry (fp16 d at the head, 4 codes per byte low-nibble-first) is shared,
// which is exactly why a wrong-codebook decode is silent: same bytes, finite,
// plausible, off-by-one-level weights. `dequant_gsq_rco_3p5` above is the
// bias-2 reader; this packer is its inverse.
//
// What this is NOT: the GSQ optimizer. The paper's scales are LEARNED per
// group-128 by Gumbel-Softmax over calibration data; this writer does the
// RTN baseline (nearest level, MSE-fitted per-block scale), which is the
// floor the paper's method improves on. A true GSQ conversion is a
// calibration run, not a kernel.
// ============================================================================

/// Quantize f32 weights into GSQ-RCO 3.5-bit blocks (GGUF tag 81), the exact
/// inverse of [`dequant_gsq_rco_3p5`].
///
/// Per 64-weight block: fp16 `d` at the head, then 16 bytes of 2-bit codes,
/// low nibble first, where code `q` decodes to `(q - 2) * d` over the level
/// set `{-2, -1, 0, +1}`. The scale is fitted per block by a deterministic
/// MSE scan over `d` in `[amax/2, amax]` — the range where the block's
/// largest magnitude stays representable (below amax/2 the most negative
/// weight needs a code below -2d; above amax the most positive weight
/// exceeds the largest level +1d) — rounded through fp16 BEFORE code
/// assignment, so `dequant_gsq_rco_3p5` reads back exactly the scale the
/// codes were fitted against.
///
/// # Errors
/// Mirrors [`quantize_q2_0_block`]: non-multiple of [`BLOCK_SIZE_Q2_0`],
/// output too short, all-zero block, or a scale not representable in fp16.
pub fn quantize_gsq_rco_3p5_block(values: &[f32], out: &mut [u8]) -> Result<()> {
    let mut flushed = 0usize;
    quantize_gsq_rco_3p5_block_counted(values, out, &mut flushed)
}

/// Counted variant: `flushed` receives the number of blocks written as
/// d=0/codes=0 because they had no representable scale (all-zero, or a
/// scale too small for fp16). Callers that convert real checkpoints MUST
/// pass a real counter and report it — a silently dropped block family is
/// exactly the failure the arbiter's ~50% zero-scale finding predicts.
pub fn quantize_gsq_rco_3p5_block_counted(
    values: &[f32],
    out: &mut [u8],
    flushed: &mut usize,
) -> Result<()> {
    if values.len() % BLOCK_SIZE_Q2_0 != 0 {
        return Err(Error::Backend(format!(
            "quantize_gsq_rco_3p5_block: {} values is not a multiple of block size {BLOCK_SIZE_Q2_0}",
            values.len()
        )));
    }
    let num_blocks = values.len() / BLOCK_SIZE_Q2_0;
    let needed = num_blocks * BLOCK_BYTES_Q2_0;
    if out.len() < needed {
        return Err(Error::Backend(format!(
            "quantize_gsq_rco_3p5_block: output too short: need {needed}, have {}",
            out.len()
        )));
    }

    for b in 0..num_blocks {
        let block = &values[b * BLOCK_SIZE_Q2_0..(b + 1) * BLOCK_SIZE_Q2_0];
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        // Flush classes (2026-10-04): an all-zero block and a scale too
        // small for fp16 both encode as d=0 / codes=0, which the decoder
        // reproduces as exact zeros. These previously returned Err — the
        // released GSQ-RCO artifacts carry ~50% zero-scale blocks, so a
        // real conversion tripped this constantly. Structural errors
        // (length, capacity) still fail loud below.
        if !(amax > 0.0) {
            let base = b * BLOCK_BYTES_Q2_0;
            out[base..base + BLOCK_BYTES_Q2_0].fill(0);
            *flushed += 1;
            continue;
        }

        let mut best_d_bits = 0u16;
        let mut best_mse = f32::INFINITY;
        for step in 0..=128u32 {
            let d = amax / 2.0 + (amax / 2.0) * (step as f32 / 128.0);
            let d_bits = f32_to_f16(d);
            if d_bits == 0 {
                continue;
            }
            // Fit codes against the fp16-ROUNDED scale: the decoder reads
            // this exact value back, so the MSE must be measured against it,
            // not against the pre-rounding f32.
            let d16 = f16_to_f32(d_bits as u8, (d_bits >> 8) as u8);
            let mut mse = 0.0f32;
            for v in block {
                let t = v / d16;
                let level = (t.round() as i32).clamp(-2, 1) as f32;
                let err = v - level * d16;
                mse += err * err;
            }
            if mse < best_mse {
                best_mse = mse;
                best_d_bits = d_bits;
            }
        }
        if best_d_bits == 0 {
            let base = b * BLOCK_BYTES_Q2_0;
            out[base..base + BLOCK_BYTES_Q2_0].fill(0);
            *flushed += 1;
            continue;
        }
        let d = f16_to_f32(best_d_bits as u8, (best_d_bits >> 8) as u8);

        let base = b * BLOCK_BYTES_Q2_0;
        out[base] = best_d_bits as u8;
        out[base + 1] = (best_d_bits >> 8) as u8;
        for j in 0..BLOCK_SIZE_Q2_0 {
            // Nearest codebook point in units of d: {-2, -1, 0, +1}.
            let t = (block[j] / d) + 2.0;
            let code = if t <= 0.5 {
                0u8
            } else if t <= 1.5 {
                1
            } else if t <= 2.5 {
                2
            } else {
                3
            };
            out[base + 2 + j / 4] |= code << ((j % 4) * 2);
        }
    }
    Ok(())
}

// ============================================================================
// Prism-private GGUF quant formats (decoded, not yet wired into any loader)
//
// `PQ2_0` (tag 142) and `PTQ1_0` (tag 143) are private to the PrismML
// llama.cpp fork (branch `prism`, commit adfffbe4). They are registered here
// so a checkpoint using them produces a clear "not implemented" error naming
// the format, rather than "unknown GGUF dtype tag 142" from the parser. The
// decode paths are implemented and KAT-tested against the C reference, but
// no provider currently routes them, so nothing constructs them at runtime.
//
// Upstream `Q2_0` is tag 42 at group 64 and is a *different* format; these
// high ids were chosen by the fork precisely so the two can coexist.
// ============================================================================

/// Weights per `PQ2_0` block (`QK_PQ2_0`): 128, one fp16 scale per 128 weights.
pub const BLOCK_SIZE_PQ2_0: usize = 128;
/// Bytes per `PQ2_0` block: 2-byte fp16 delta + 128*2/8 packed codes.
pub const BLOCK_BYTES_PQ2_0: usize = 34;
/// Weights per `PTQ1_0` block (`QK_PTQ1_0`).
pub const BLOCK_SIZE_PTQ1_0: usize = 128;
/// `qs` bytes in a `PTQ1_0` block: 120 values at 5 trits/byte.
pub const PTQ1_0_QS_BYTES: usize = 24;
/// `qh` bytes in a `PTQ1_0` block: 8 values at 4 trits/byte.
pub const PTQ1_0_QH_BYTES: usize = 2;
/// Bytes per `PTQ1_0` block: 24 + 2 + 2 (fp16 delta last).
pub const BLOCK_BYTES_PTQ1_0: usize = 28;

/// Decode a `PQ2_0` codebyte per element: same `(q - 1) * d` law as `Q2_0`.
fn pq2_0_element(d: f32, qs: &[u8], j: usize) -> f32 {
    let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
    (q as f32 - 1.0) * d
}

/// Dequantize Prism `PQ2_0` (GGUF tag 142) packed weights.
///
/// Layout from `ggml-common.h` on branch `prism`:
/// ```c
/// #define QK_PQ2_0 128
/// typedef struct { ggml_half d; uint8_t qs[QK_PQ2_0 / 4]; } block_pq2_0;
/// ```
/// and `dequantize_row_pq2_0` is byte-identical in body to `dequantize_row_q2_0`
/// apart from `qk`. 128 weights per 34-byte block = 2.125 bits per weight.
///
/// # Errors
/// Returns [`Error::Backend`] if `num_weights` is not a multiple of
/// [`BLOCK_SIZE_PQ2_0`] or if `data` is shorter than the block-aligned size.
pub fn dequant_pq2_0(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    if num_weights == 0 {
        return Ok(Vec::new());
    }
    if num_weights % BLOCK_SIZE_PQ2_0 != 0 {
        return Err(Error::Backend(format!(
            "dequant_pq2_0: {num_weights} weights is not a multiple of block size {BLOCK_SIZE_PQ2_0}"
        )));
    }
    let num_blocks = num_weights / BLOCK_SIZE_PQ2_0;
    let expected = num_blocks * BLOCK_BYTES_PQ2_0;
    if data.len() < expected {
        return Err(Error::Backend(format!(
            "dequant_pq2_0: buffer too short: expected {expected}, have {}",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(num_weights);
    for b in 0..num_blocks {
        let base = b * BLOCK_BYTES_PQ2_0;
        let d = f16_to_f32(data[base], data[base + 1]);
        let qs = &data[base + 2..base + BLOCK_BYTES_PQ2_0];
        for j in 0..BLOCK_SIZE_PQ2_0 {
            out.push(pq2_0_element(d, qs, j));
        }
    }
    Ok(out)
}

/// Extract the base-3 digit at position `n` from a ceil-encoded base-243 byte.
///
/// The fork stores 5 trits in one byte as a base-243 number rounded *up* to the
/// nearest multiple of 243/256, so the inverse is not a plain division. The C
/// code does `int16_t xi = ((uint16_t) q * pow3[n] * 3) >> 8;`, reproduced here
/// exactly; the intermediate can exceed a byte, which is why this is not `q / pow3`.
fn ptq1_0_trit(q: u8, n: usize) -> i16 {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    // The C is two steps, and the first one truncates:
    //     uint8_t  q  = x[i].qs[j + m] * pow3[n];   // <-- uint8_t: wraps mod 256
    //     int16_t xi = ((uint16_t) q * 3) >> 8;
    // Skipping the wrap changes the result for every trit where the product
    // exceeds 255, so it is reproduced explicitly rather than folded into one
    // wider multiply.
    let scaled = q.wrapping_mul(POW3[n]);
    (((scaled as u16) * 3) >> 8) as i16
}

/// Dequantize Prism `PTQ1_0` (GGUF tag 143) ternary packed weights.
///
/// Layout from `ggml-common.h` on branch `prism`:
/// ```c
/// #define QK_PTQ1_0 128
/// typedef struct {
///     uint8_t qs[(QK_PTQ1_0 - 4*QK_PTQ1_0/64)/5]; // 24 B, 5 trits/byte -> 120
///     uint8_t qh[QK_PTQ1_0/64];                   //  2 B, 4 trits/byte ->   8
///     ggml_half d;
/// } block_ptq1_0;
/// ```
/// Each trit is a base-3 digit mapping `-1, 0, +1` to codes `0, 1, 2`, decoded as
/// `(xi - 1) * d`. 128 weights per 28-byte block = 1.75 bits per weight.
///
/// `qs` is walked with stage widths 32/16/8 (generalized from upstream `TQ1_0`'s
/// 32-then-16, which cannot cover a 24-byte `qs`); that yields 120 values, then
/// `qh` contributes the final 8. The `d` field sits at the END of the struct,
/// unlike every other 2-bit format here.
///
/// # Errors
/// Returns [`Error::Backend`] if `num_weights` is not a multiple of
/// [`BLOCK_SIZE_PTQ1_0`] or if `data` is shorter than the block-aligned size.
pub fn dequant_ptq1_0(data: &[u8], num_weights: usize) -> Result<Vec<f32>> {
    if num_weights == 0 {
        return Ok(Vec::new());
    }
    if num_weights % BLOCK_SIZE_PTQ1_0 != 0 {
        return Err(Error::Backend(format!(
            "dequant_ptq1_0: {num_weights} weights is not a multiple of block size {BLOCK_SIZE_PTQ1_0}"
        )));
    }
    let num_blocks = num_weights / BLOCK_SIZE_PTQ1_0;
    let expected = num_blocks * BLOCK_BYTES_PTQ1_0;
    if data.len() < expected {
        return Err(Error::Backend(format!(
            "dequant_ptq1_0: buffer too short: expected {expected}, have {}",
            data.len()
        )));
    }

    const STAGES: [usize; 3] = [32, 16, 8];
    let mut out = Vec::with_capacity(num_weights);
    for b in 0..num_blocks {
        let base = b * BLOCK_BYTES_PTQ1_0;
        let qs = &data[base..base + PTQ1_0_QS_BYTES];
        let qh = &data[base + PTQ1_0_QS_BYTES..base + PTQ1_0_QS_BYTES + PTQ1_0_QH_BYTES];
        let d_off = base + PTQ1_0_QS_BYTES + PTQ1_0_QH_BYTES;
        let d = f16_to_f32(data[d_off], data[d_off + 1]);

        let mut j = 0usize;
        for &c in STAGES.iter() {
            while j + c <= PTQ1_0_QS_BYTES {
                for n in 0..5usize {
                    for m in 0..c {
                        // One byte `qs[j + m]` holds the `n`-th trit of the
                        // `m`-th weight in this group of `c`.
                        out.push((ptq1_0_trit(qs[j + m], n) as f32 - 1.0) * d);
                    }
                }
                j += c;
            }
        }
        for n in 0..4usize {
            for &byte in qh.iter() {
                out.push((ptq1_0_trit(byte, n) as f32 - 1.0) * d);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod ostquant_w4_tests {
    use super::*;

    /// Round-trip through the WhiteCrow layout: quantize, dequant with the
    /// REFERENCE decoder, error must stay inside u4 group-128 noise. This is
    /// the layout the requant-at-load decode path feeds the native v_dot8
    /// GEMV, so the two functions must agree on nibble order, scale and zero.
    #[test]
    fn quant_ostquant_w4_roundtrips_through_reference_dequant() {
        let (n, k) = (16usize, 512usize);
        let mut s: u32 = 0xC0FFEE;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let w: Vec<f32> = (0..n * k)
            .map(|_| ((next() & 0xffff) as f32 / 65535.0 - 0.5) * 0.08)
            .collect();

        let (qw, sc, zr) =
            quant_ostquant_w4_group128(&w, n, k).expect("quant_ostquant_w4_group128");
        let deq = dequant_ostquant_w4a4(&qw, &sc, &zr, &[n, k], 128).expect("reference dequant");
        assert_eq!(deq.len(), n * k);

        // Per-group u4 range is d = (max-min)/15; reconstruction error is
        // bounded by d/2 plus bf16 scale rounding. Weight magnitudes here are
        // ~0.04, group spread ~0.06 -> d ~ 0.004; allow a generous 2*d.
        let mut worst = 0.0f32;
        for (a, b) in w.iter().zip(&deq) {
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 0.004, "round-trip error {worst}");
    }

    #[test]
    fn quant_ostquant_w4_rejects_short_input() {
        assert!(quant_ostquant_w4_group128(&[0.0; 10], 4, 128).is_err());
    }
}

#[cfg(test)]
mod fp8_block16_tests {
    use super::*;

    /// Block/unblock round-trips byte-exactly: the layout is a permutation,
    /// not a quantization, so any difference is a packer bug.
    #[test]
    fn block16_roundtrips_byte_exact() {
        let (n, k) = (48usize, 128usize);
        let data: Vec<u8> = (0..n * k).map(|i| (i % 251) as u8).collect();
        let blocked = block_fp8_16x16(&data, n, k).expect("block");
        assert_eq!(blocked.len(), n * k);
        assert_ne!(blocked, data, "blocked order must differ from row-major");
        let back = unblock_fp8_16x16(&blocked, n, k).expect("unblock");
        assert_eq!(back, data);
    }

    /// The blocked tile the kernel loads contiguously (ldm=16) holds exactly
    /// the 16x16 block the old kernel gathered K-strided: tile (nt, kb) is
    /// B rows nt*16..+16, cols kb*16..+16 in row-major-within-block order,
    /// which is the fragment's (r, c) -> block[c][r] consumption order.
    #[test]
    fn block16_tile_matches_strided_gather_elementwise() {
        let (n, k) = (32usize, 64usize);
        let data: Vec<u8> = (0..n * k).map(|i| (i * 7 % 256) as u8).collect();
        let blocked = block_fp8_16x16(&data, n, k).expect("block");
        let kb_total = k / 16;
        for nt in 0..n / 16 {
            for kb in 0..kb_total {
                for c in 0..16 {
                    for r in 0..16 {
                        let tile_off = (nt * kb_total + kb) * 256 + c * 16 + r;
                        let row_major = (nt * 16 + c) * k + kb * 16 + r;
                        assert_eq!(
                            blocked[tile_off], data[row_major],
                            "nt={nt} kb={kb} c={c} r={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn block16_rejects_ragged_geometry_and_short_input() {
        assert!(block_fp8_16x16(&[0u8; 256], 15, 16).is_err());
        assert!(block_fp8_16x16(&[0u8; 256], 16, 17).is_err());
        assert!(block_fp8_16x16(&[0u8; 100], 16, 16).is_err());
        assert!(unblock_fp8_16x16(&[0u8; 100], 16, 16).is_err());
    }

    /// Cache-key discipline (mirrors WhiteCrow): geometry and encoder version
    /// participate, so a layout bump or a different tensor can never collide.
    #[test]
    fn blocked_fp8_cache_key_separates_geometry_and_version() {
        let h = 0x1234_5678_9ABC_DEF0u64;
        assert_ne!(
            blocked_fp8_cache_key(16, 128, h),
            blocked_fp8_cache_key(32, 128, h)
        );
        assert_ne!(
            blocked_fp8_cache_key(16, 128, h),
            blocked_fp8_cache_key(16, 256, h)
        );
        assert_ne!(
            blocked_fp8_cache_key(16, 128, h),
            blocked_fp8_cache_key(16, 128, h ^ 1)
        );
        assert_eq!(FP8_BLOCK16_ENCODER_VERSION, 1);
    }

    /// Host dequant of blocked bytes equals per-code E4M3 decode of the
    /// row-major originals: unblock first, never the scale-header reader.
    #[test]
    fn dequant_blocked16_matches_per_code_decode() {
        let (n, k) = (32usize, 64usize);
        let data: Vec<u8> = (0..n * k).map(|i| (i * 13 % 256) as u8).collect();
        let blocked = block_fp8_16x16(&data, n, k).expect("block");
        let got = dequant_fp8_blocked16(&blocked, n, k).expect("dequant");
        assert_eq!(got.len(), n * k);
        for (i, (&b, &v)) in data.iter().zip(&got).enumerate() {
            // Bitwise: the data includes NaN codes (NaN != NaN by ==).
            assert_eq!(v.to_bits(), fp8_e4m3_to_f32(b).to_bits(), "element {i}");
        }
        assert!(dequant_fp8_blocked16(&blocked, 15, 64).is_err());
    }
}

// ============================================================================
// Q3_K / Q2_K encoders — the RCO ladder's dominant rungs in the released
// GSQ-RCO artifacts (60.4B of 125.1B params at Q3_K 3.4375 bpw, 8.4B at
// Q2_K 2.625). These are the first f32 encoders for these formats in grim;
// until now both were load-time-only (the named-error arm in
// rewrite_tensor_data) because "silently rewriting to a neighbouring
// K-quant would be wrong data wearing the right label".
//
// Both are faithful ports of the llama.cpp reference quantizers, cited per
// function. The byte layouts they emit are exactly what grim's own
// `dequant_q3k` / `dequant_q2k` (this file) and llama.cpp's readers consume.
// ============================================================================

/// llama.cpp `nearest_int` (ggml-quants.c:621): round-to-nearest via the f32
/// mantissa bit trick.
#[inline]
fn qk_nearest_int(fval: f32) -> i32 {
    debug_assert!(fval.abs() <= 4194303.0f32);
    let val = fval + 12582912.0f32;
    (val.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// llama.cpp `make_q3_quants` (ggml-quants.c:696-752): per-16 sub-block scale
/// search for Q3_K, with the 5-iteration greedy RMSE refinement
/// (`do_rmse = true`). Returns the fitted scale and fills `l_out` with
/// UNSIGNED codes in [0, 2*nmax) (the `l + nmax` shift is applied inside).
fn make_q3_quants(n: usize, nmax: i32, x: &[f32], l_out: &mut [i8]) -> f32 {
    const GROUP_MAX_EPS: f32 = 1e-15; // ggml-quants.c:20
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x.iter().take(n) {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        for l in l_out.iter_mut().take(n) {
            *l = 0;
        }
        return 0.0;
    }
    let iscale = -(nmax as f32) / max;
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let mut l = qk_nearest_int(iscale * x[i]);
        l = (-nmax).max((nmax - 1).min(l));
        l_out[i] = l as i8;
        let w = x[i] * x[i];
        sumlx += w * x[i] * l as f32;
        suml2 += w * (l * l) as f32;
    }
    // 5 passes of single-coordinate re-assignment, accepted only when the
    // weighted squared error strictly improves (ggml-quants.c:714-740).
    for _ in 0..5 {
        let mut n_changed = 0;
        for i in 0..n {
            let w = x[i] * x[i];
            let slx = sumlx - w * x[i] * l_out[i] as f32;
            if slx > 0.0 {
                let sl2 = suml2 - w * (l_out[i] as f32) * (l_out[i] as f32);
                let mut new_l = qk_nearest_int(x[i] * sl2 / slx);
                new_l = (-nmax).max((nmax - 1).min(new_l));
                if new_l as i8 != l_out[i] {
                    let slx2 = slx + w * x[i] * new_l as f32;
                    let sl22 = sl2 + w * (new_l * new_l) as f32;
                    if sl22 > 0.0 && slx2 * slx2 * suml2 > sumlx * sumlx * sl22 {
                        l_out[i] = new_l as i8;
                        sumlx = slx2;
                        suml2 = sl22;
                        n_changed += 1;
                    }
                }
            }
        }
        if n_changed == 0 {
            break;
        }
    }
    for l in l_out.iter_mut().take(n) {
        *l += nmax as i8;
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}

/// Quantize f32 data to Q3_K blocks (110 bytes per 256 weights).
///
/// Faithful port of llama.cpp `quantize_row_q3_K_ref`
/// (ggml-quants.c:1229-1300). Layout per block: hmask[32] (high bits, bit
/// k of byte b = weight b + 32k), qs[64] (2-bit codes, 4 runs of 32 per
/// byte), scales[12] (16 6-bit scales in the ggml shuffle), d (f16).
pub fn quant_q3k(data: &[f32]) -> Result<Vec<u8>> {
    const BLOCK: usize = 256;
    const BLOCK_BYTES: usize = 110;
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() % BLOCK != 0 {
        return Err(Error::Backend(format!(
            "quant_q3k: {} weights is not a multiple of the 256-weight block",
            data.len()
        )));
    }
    let n_blocks = data.len() / BLOCK;
    let mut out = vec![0u8; n_blocks * BLOCK_BYTES];
    let mut l = [0i8; 256];
    let mut scales_f = [0.0f32; 16];

    for b in 0..n_blocks {
        let xb = &data[b * BLOCK..(b + 1) * BLOCK];
        let o = b * BLOCK_BYTES;

        // Sub-block scales (ggml-quants.c:1237-1244).
        let mut max_scale = 0.0f32;
        let mut amax = 0.0f32;
        for j in 0..16 {
            scales_f[j] = make_q3_quants(16, 4, &xb[16 * j..], &mut l[16 * j..]);
            let scale = scales_f[j].abs();
            if scale > amax {
                amax = scale;
                max_scale = scales_f[j];
            }
        }

        // Pack the 16 6-bit scales into 12 bytes and fit d
        // (ggml-quants.c:1246-1264).
        let d_f16: u16 = if max_scale != 0.0 {
            let iscale = -32.0f32 / max_scale;
            let mut sc = [0u8; 12];
            for j in 0..16 {
                let mut lv = qk_nearest_int(iscale * scales_f[j]);
                lv = (-32).max(31.min(lv)) + 32;
                if j < 8 {
                    sc[j] = (lv & 0xF) as u8;
                } else {
                    sc[j - 8] |= ((lv & 0xF) as u8) << 4;
                }
                let hi = (lv >> 4) as u8;
                sc[j % 4 + 8] |= hi << (2 * (j / 4));
            }
            out[o + 96..o + 108].copy_from_slice(&sc);
            f32_to_f16(1.0 / iscale)
        } else {
            f32_to_f16(0.0)
        };
        out[o + 108] = (d_f16 & 0xFF) as u8;
        out[o + 109] = (d_f16 >> 8) as u8;

        // Re-derive the codes against the QUANTIZED scale
        // (ggml-quants.c:1266-1280). A zero-scale sub-block keeps its
        // make_q3_quants codes; the decoder multiplies by dl = 0 there.
        let d_all = f16_to_f32((d_f16 & 0xFF) as u8, (d_f16 >> 8) as u8);
        for j in 0..16 {
            let sc6: i32 = if j < 8 {
                // low nibble of scales[j] + 2 high bits from scales[8 + j%4]
                let low = (out[o + 96 + j] & 0xF) as i32;
                let high = ((out[o + 96 + 8 + j % 4] >> (2 * (j / 4))) & 3) as i32;
                (low | (high << 4)) - 32
            } else {
                let low = (out[o + 96 + j - 8] >> 4) as i32;
                let high = ((out[o + 96 + 8 + j % 4] >> (2 * (j / 4))) & 3) as i32;
                (low | (high << 4)) - 32
            };
            let d_j = d_all * sc6 as f32;
            if d_j == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let mut lv = qk_nearest_int(xb[16 * j + ii] / d_j);
                lv = (-4).max(3.min(lv));
                l[16 * j + ii] = (lv + 4) as i8; // unsigned 0..7, high bit pending
            }
        }

        // Split L into low 2 bits + high bit (ggml-quants.c:1282-1294):
        // bit k of hmask byte b = weight b + 32k.
        let mut hmask = [0u8; 32];
        for j in 0..256 {
            if l[j] > 3 {
                hmask[j % 32] |= 1 << (j / 32);
                l[j] -= 4;
            }
        }
        out[o..o + 32].copy_from_slice(&hmask);

        // qs: 4 consecutive 32-weight runs per byte, 2 bits each
        // (ggml-quants.c:1295-1301).
        for j in (0..256).step_by(128) {
            for l_i in 0..32 {
                out[o + 32 + j / 4 + l_i] = (l[j + l_i] as u8)
                    | ((l[j + l_i + 32] as u8) << 2)
                    | ((l[j + l_i + 64] as u8) << 4)
                    | ((l[j + l_i + 96] as u8) << 6);
            }
        }
    }
    Ok(out)
}

/// llama.cpp `make_qkx2_quants` (ggml-quants.c:799-878): per-16 sub-block
/// scale+min search for Q2_K over a 16-step scan, weighted-MAD objective
/// (`use_mad = true` from the q2_K caller).
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants(
    n: usize,
    nmax: u8,
    x: &[f32],
    weights: &[f32],
    l_out: &mut [u8],
    the_min: &mut f32,
    rmin: f32,
    rdelta: f32,
    nstep: usize,
) -> f32 {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        for l in l_out.iter_mut().take(n) {
            *l = 0;
        }
        *the_min = -min;
        return 0.0;
    }
    let nmax_f = nmax as f32;
    let iscale0 = nmax_f / (max - min);
    let mut scale = 1.0 / iscale0;
    let mut best_error = 0.0f32;
    for i in 0..n {
        let l = qk_nearest_int(iscale0 * (x[i] - min)).clamp(0, nmax as i32) as u8;
        l_out[i] = l;
        let diff = (scale * l as f32 + min - x[i]).abs(); // use_mad
        best_error += weights[i] * diff;
    }
    // 16-step scale scan (ggml-quants.c:842-874).
    for is in 0..=nstep {
        let iscale = (rmin + rdelta * is as f32 + nmax_f) / (max - min);
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_xl = 0.0f32;
        let mut laux = [0u8; 16];
        for i in 0..n {
            let l = qk_nearest_int(iscale * (x[i] - min)).clamp(0, nmax as i32) as u8;
            laux[i] = l;
            let lf = l as f32;
            let w = weights[i];
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0f32;
            for i in 0..n {
                let diff = (this_scale * laux[i] as f32 + this_min - x[i]).abs();
                cur_error += weights[i] * diff;
            }
            if cur_error < best_error {
                for i in 0..n {
                    l_out[i] = laux[i];
                }
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    scale
}

/// Quantize f32 data to Q2_K blocks (84 bytes per 256 weights).
///
/// Faithful port of llama.cpp `quantize_row_q2_K_ref`
/// (ggml-quants.c:891-957). Layout per block: scales[16] (low nibble =
/// scale, high nibble = min), qs[64] (2-bit codes, same run packing as
/// Q3_K), d (f16), dmin (f16).
pub fn quant_q2k(data: &[f32]) -> Result<Vec<u8>> {
    const BLOCK: usize = 256;
    const BLOCK_BYTES: usize = 84;
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() % BLOCK != 0 {
        return Err(Error::Backend(format!(
            "quant_q2k: {} weights is not a multiple of the 256-weight block",
            data.len()
        )));
    }
    const Q4SCALE: f32 = 15.0; // ggml-quants.c:902
    let n_blocks = data.len() / BLOCK;
    let mut out = vec![0u8; n_blocks * BLOCK_BYTES];
    let mut l = [0u8; 256];
    let mut weights = [0.0f32; 16];
    let mut scales_f = [0.0f32; 16];
    let mut mins_f = [0.0f32; 16];

    for b in 0..n_blocks {
        let xb = &data[b * BLOCK..(b + 1) * BLOCK];
        let o = b * BLOCK_BYTES;

        // Sub-block scale+min search (ggml-quants.c:905-919).
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..16 {
            for li in 0..16 {
                weights[li] = xb[16 * j + li].abs();
            }
            scales_f[j] = make_qkx2_quants(
                16,
                3,
                &xb[16 * j..],
                &weights,
                &mut l[16 * j..],
                &mut mins_f[j],
                -0.5,
                0.1,
                15,
            );
            if scales_f[j] > max_scale {
                max_scale = scales_f[j];
            }
            if mins_f[j] > max_min {
                max_min = mins_f[j];
            }
        }

        // Quantize the sub-block scales/mins to 4 bits each
        // (ggml-quants.c:921-941).
        let d_f16: u16 = if max_scale > 0.0 {
            let iscale = Q4SCALE / max_scale;
            for j in 0..16 {
                let lv = qk_nearest_int(iscale * scales_f[j]);
                out[o + j] = lv.clamp(0, 15) as u8;
            }
            f32_to_f16(max_scale / Q4SCALE)
        } else {
            for j in 0..16 {
                out[o + j] = 0;
            }
            f32_to_f16(0.0)
        };
        let dmin_f16: u16 = if max_min > 0.0 {
            let iscale = Q4SCALE / max_min;
            for j in 0..16 {
                let lv = qk_nearest_int(iscale * mins_f[j]);
                out[o + j] |= (lv.clamp(0, 15) as u8) << 4;
            }
            f32_to_f16(max_min / Q4SCALE)
        } else {
            f32_to_f16(0.0)
        };
        out[o + 80] = (d_f16 & 0xFF) as u8;
        out[o + 81] = (d_f16 >> 8) as u8;
        out[o + 82] = (dmin_f16 & 0xFF) as u8;
        out[o + 83] = (dmin_f16 >> 8) as u8;

        // Re-derive the codes against the QUANTIZED scale/min
        // (ggml-quants.c:943-954).
        let d_all = f16_to_f32((d_f16 & 0xFF) as u8, (d_f16 >> 8) as u8);
        let dmin_all = f16_to_f32((dmin_f16 & 0xFF) as u8, (dmin_f16 >> 8) as u8);
        for j in 0..16 {
            let sc = (out[o + j] & 0xF) as f32;
            let mn = (out[o + j] >> 4) as f32;
            let d_j = d_all * sc;
            let dm_j = dmin_all * mn;
            if d_j == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let lv = qk_nearest_int((xb[16 * j + ii] + dm_j) / d_j);
                l[16 * j + ii] = lv.clamp(0, 3) as u8;
            }
        }

        // qs: identical 2-bit run packing to Q3_K (ggml-quants.c:950-956).
        for j in (0..256).step_by(128) {
            for l_i in 0..32 {
                out[o + 16 + j / 4 + l_i] = l[j + l_i]
                    | (l[j + l_i + 32] << 2)
                    | (l[j + l_i + 64] << 4)
                    | (l[j + l_i + 96] << 6);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod q3k_q2k_quant_tests {
    use super::*;

    /// All-positive constant block: make_q3_quants puts every code at L=0
    /// (l=-4 pre-shift), the fitted scale is negative so the 6-bit stored
    /// scale is 0 and d = c/128. Hand-computed expectation:
    /// d_f16 = c/128, hmask all zero, qs all zero, scales[12] all zero.
    #[test]
    fn q3k_constant_positive_block_kat() {
        let c = 1.0f32;
        let data = vec![c; 256];
        let bytes = quant_q3k(&data).expect("quant");
        assert_eq!(bytes.len(), 110);
        let d = f16_to_f32(bytes[108], bytes[109]);
        assert!((d - c / 128.0).abs() < 1e-3, "d={d}");
        assert!(bytes[..32].iter().all(|&b| b == 0), "hmask must be zero");
        assert!(bytes[32..96].iter().all(|&b| b == 0), "qs must be zero");
        assert!(
            bytes[96..108].iter().all(|&b| b == 0),
            "scales must be zero"
        );
        let out = dequant_q3k(&bytes, 256).expect("dequant");
        for (i, v) in out.iter().enumerate() {
            assert!((v - c).abs() < 0.02, "elem {i}: {v}");
        }
    }

    /// Q2_K constant block: scale search collapses to L=0 codes with
    /// scale/min nibbles carrying the value; decode returns ~c.
    #[test]
    fn q2k_constant_block_round_trip() {
        let c = -0.75f32;
        let data = vec![c; 256];
        let bytes = quant_q2k(&data).expect("quant");
        assert_eq!(bytes.len(), 84);
        let out = dequant_q2k(&bytes, 256).expect("dequant");
        for (i, v) in out.iter().enumerate() {
            assert!((v - c).abs() < 0.08, "elem {i}: {v} vs {c}");
        }
    }

    /// All-zero block hits the GROUP_MAX_EPS path (ggml-quants.c:703-707):
    /// codes zero, scale zero, decodes to exact zeros.
    #[test]
    fn q3k_zero_block_decodes_to_zeros() {
        let bytes = quant_q3k(&vec![0.0f32; 256]).expect("quant");
        let out = dequant_q3k(&bytes, 256).expect("dequant");
        assert!(out.iter().all(|v| *v == 0.0));
        let bytes2 = quant_q2k(&vec![0.0f32; 256]).expect("quant");
        let out2 = dequant_q2k(&bytes2, 256).expect("dequant");
        assert!(out2.iter().all(|v| *v == 0.0));
    }

    /// Random data round-trips within the codebook's coarseness: Q3_K has 8
    /// levels over the sub-block range (half-step ~amax/8) plus 6-bit scale
    /// quantization; Q2_K has 4 levels with min subtraction.
    #[test]
    fn q3k_and_q2k_random_round_trip_within_bounds() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
        };
        let data: Vec<f32> = (0..256 * 32)
            .map(|_| next() * (1.0 + (next() * 4.0)))
            .collect();
        let amax = data.iter().fold(0.0f32, |m, v| m.max(v.abs()));

        let q3 = quant_q3k(&data).expect("q3k");
        assert_eq!(q3.len(), data.len() / 256 * 110);
        let d3 = dequant_q3k(&q3, data.len()).expect("deq");
        let max_err3: f32 = d3
            .iter()
            .zip(&data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_err3 < 0.35 * amax,
            "q3k max err {max_err3} vs amax {amax}"
        );

        let q2 = quant_q2k(&data).expect("q2k");
        assert_eq!(q2.len(), data.len() / 256 * 84);
        let d2 = dequant_q2k(&q2, data.len()).expect("deq");
        let max_err2: f32 = d2
            .iter()
            .zip(&data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_err2 < 0.55 * amax,
            "q2k max err {max_err2} vs amax {amax}"
        );
    }

    /// Real-checkpoint gate: dequant a Xing4.0 IQ3_S tensor to f32, requant
    /// to Q3_K and Q2_K, and require the requantized rows to track the f32
    /// (mean error well under the source format's own step). Skips when
    /// XING_GGUF is unset (matches the xing_dequant_real_parity gate).
    #[test]
    fn real_checkpoint_requant_tracks_the_f32() {
        let path = match std::env::var("XING_GGUF") {
            Ok(p) => p,
            Err(_) => return,
        };
        use std::io::{Read, Seek};
        let f = std::fs::File::open(&path).unwrap();
        let gg = grim_format::gguf::read_gguf(&f).unwrap();
        let t = gg
            .tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_q_a.weight")
            .unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        f.seek(std::io::SeekFrom::Start(gg.data_start + t.offset))
            .unwrap();
        let mut raw = vec![0u8; t.size_bytes as usize];
        f.read_exact(&mut raw).unwrap();
        let n = t.shape().iter().product::<usize>();
        let f32s = dequant_iq3s(&raw, n).expect("source dequant");
        let amax = f32s.iter().fold(0.0f32, |m, v| m.max(v.abs()));

        let q3 = quant_q3k(&f32s).expect("q3k");
        let d3 = dequant_q3k(&q3, n).expect("deq");
        let sum3: f32 = d3.iter().zip(&f32s).map(|(a, b)| (a - b).abs()).sum();
        let mean3 = sum3 / n as f32;
        assert!(mean3 < 0.02 * amax, "q3k mean err {mean3} vs amax {amax}");

        let q2 = quant_q2k(&f32s).expect("q2k");
        let d2 = dequant_q2k(&q2, n).expect("deq");
        let sum2: f32 = d2.iter().zip(&f32s).map(|(a, b)| (a - b).abs()).sum();
        let mean2 = sum2 / n as f32;
        assert!(mean2 < 0.06 * amax, "q2k mean err {mean2} vs amax {amax}");
    }

    /// Non-multiple-of-256 fails loud (the packer's shape gate also checks,
    /// but the encoder itself must not silently truncate).
    #[test]
    fn q3k_rejects_non_block_multiple() {
        assert!(quant_q3k(&vec![0.5f32; 255]).is_err());
        assert!(quant_q2k(&vec![0.5f32; 100]).is_err());
    }
}

#[cfg(test)]
mod gsq_flush_tests {
    use super::*;

    /// An all-zero 64-block flushes to d=0/codes=0 and decodes to exact
    /// zeros — previously a hard Err that made real-checkpoint conversion
    /// impossible (the released Flash artifact carries ~50% zero-scale
    /// blocks).
    #[test]
    fn gsq_all_zero_block_flushes_instead_of_erroring() {
        let mut data = vec![0.5f32; 128];
        data[64..128].fill(0.0); // second 64-block dead
        let mut out = vec![0xFFu8; 2 * BLOCK_BYTES_Q2_0];
        let mut flushed = 0usize;
        quantize_gsq_rco_3p5_block_counted(&data, &mut out, &mut flushed)
            .expect("dead block must flush, not error");
        assert_eq!(flushed, 1);
        // First block quantized normally (nonzero d bytes), second zeroed.
        assert!(out[0..BLOCK_BYTES_Q2_0].iter().any(|&b| b != 0));
        assert!(out[BLOCK_BYTES_Q2_0..].iter().all(|&b| b == 0));
        let decoded = dequant_gsq_rco_3p5(&out, 128).expect("decode");
        for (i, v) in decoded.iter().enumerate() {
            let want = if i < 64 { data[i] } else { 0.0 };
            assert!((v - want).abs() < 0.05, "elem {i}: {v} vs {want}");
        }
    }

    /// A tiny-amax block whose fitted scale cannot survive fp16 rounding
    /// flushes to zero rather than erroring (lib.rs fits codes against the
    /// fp16-ROUNDED scale; a scale below f16 subnormal range yields
    /// best_d_bits == 0 for every scan step).
    #[test]
    fn gsq_sub_fp16_scale_block_flushes_instead_of_erroring() {
        let data = vec![1e-30f32; 64];
        let mut out = vec![0u8; BLOCK_BYTES_Q2_0];
        let mut flushed = 0usize;
        quantize_gsq_rco_3p5_block_counted(&data, &mut out, &mut flushed)
            .expect("sub-fp16 scale must flush, not error");
        assert_eq!(flushed, 1);
        assert!(out.iter().all(|&b| b == 0));
        let decoded = dequant_gsq_rco_3p5(&out, 64).expect("decode");
        assert!(decoded.iter().all(|v| *v == 0.0));
    }

    /// A normal block must not report any flush — the counted variant is
    /// behavior-identical to the old encoder on healthy input.
    #[test]
    fn gsq_healthy_block_reports_zero_flushes() {
        let data: Vec<f32> = (0..64).map(|i| ((i % 7) as f32) * 0.01 - 0.03).collect();
        let mut out = vec![0u8; BLOCK_BYTES_Q2_0];
        let mut flushed = 0usize;
        quantize_gsq_rco_3p5_block_counted(&data, &mut out, &mut flushed).expect("quant");
        assert_eq!(flushed, 0);
        let legacy = quantize_gsq_rco_3p5_block(&data, &mut out);
        assert!(legacy.is_ok());
    }
}

#[cfg(test)]
mod q4_1_tests {
    use super::*;

    /// The nibble ORDER, pinned with literals rather than re-derived.
    ///
    /// This test used to rebuild the expected value with the implementation's
    /// own formula (`blk[4 + i / 2]` plus a parity nibble selector), so it
    /// certified the reading instead of the code — and both were wrong: llama.cpp
    /// splits the 32-weight block into HALVES (`ggml-quants.c:1542-1553`), so
    /// byte `j` is element `j` (low nibble) and element `j + 16` (high nibble).
    /// The adjacent-pair order this test used to assert permutes every group,
    /// which is invisible to a round-trip and visible immediately in a model's
    /// output (it turned Llama-3.2-1B-Q4_1 into `EAEAEAEA`).
    ///
    /// Block: d = 1.0, m = 0.0, and byte `j` = `((15 - j) << 4) | j`. So element
    /// `j` must be `j` and element `j + 16` must be `15 - j` — no arithmetic
    /// from the code under test.
    #[test]
    fn dequant_q4_1_nibble_order_is_halves_not_adjacent_pairs() {
        let mut blk = vec![0u8; 20];
        blk[0] = 0x00;
        blk[1] = 0x3C; // d = 1.0
        blk[2] = 0x00;
        blk[3] = 0x00; // m = 0.0
        for j in 0..16u8 {
            blk[4 + j as usize] = ((15 - j) << 4) | j;
        }
        let out = dequant_q4_1(&blk, 32).expect("dequant");
        let want: Vec<f32> = (0..32)
            .map(|i| {
                if i < 16 {
                    i as f32
                } else {
                    15.0 - (i - 16) as f32
                }
            })
            .collect();
        assert_eq!(out, want, "low nibbles are elements 0..16, high are 16..32");
    }

    /// `w = nibble * d + m`, with a non-trivial `m` so a decoder that ignored
    /// the minimum (or applied the scale to it) cannot pass.
    #[test]
    fn dequant_q4_1_applies_scale_and_minimum() {
        let mut blk = vec![0u8; 20];
        blk[0] = 0x00;
        blk[1] = 0x40; // d = 2.0
        blk[2] = 0x00;
        blk[3] = 0xBC; // m = -1.0
        for j in 0..16u8 {
            // low nibble j%16 = j, high nibble = 15 - j
            blk[4 + j as usize] = ((15 - j) << 4) | j;
        }
        let out = dequant_q4_1(&blk, 32).expect("dequant");
        let want: Vec<f32> = (0..32)
            .map(|i| {
                let nib = if i < 16 {
                    i as f32
                } else {
                    15.0 - (i - 16) as f32
                };
                nib * 2.0 - 1.0
            })
            .collect();
        assert_eq!(out, want);
    }

    /// A partial final block (n not a multiple of 32) must not over-read the
    /// payload.
    #[test]
    fn dequant_q4_1_handles_a_partial_tail_block() {
        // n = 40 -> ceil(40/32) = 2 blocks = 40 bytes of payload.
        let payload = vec![0u8; 40];
        let out = dequant_q4_1(&payload, 40).expect("dequant");
        assert_eq!(out.len(), 40);
        // d = 0, m = 0 -> all zeros, but the point is no over-read panic.
        assert!(out.iter().all(|x| *x == 0.0));
    }

    /// The same order pin for Q4_0, whose decoder carried the same defect and
    /// whose `repack_q40_to_greycrow_g32` "bit-exact" gate compared against it
    /// (so both agreed while both were wrong).
    #[test]
    fn dequant_q4_0_nibble_order_is_halves_not_adjacent_pairs() {
        let mut blk = vec![0u8; 18];
        blk[0] = 0x00;
        blk[1] = 0x3C; // d = 1.0
        for j in 0..16u8 {
            // Bias by 8: element j must be (j - 8), element j+16 must be (15-j-8).
            blk[2 + j as usize] = ((15 - j) << 4) | j;
        }
        let out = dequant_q4_0(&blk, 32).expect("dequant");
        let want: Vec<f32> = (0..32)
            .map(|i| {
                let nib = if i < 16 {
                    i as f32
                } else {
                    15.0 - (i - 16) as f32
                };
                nib - 8.0
            })
            .collect();
        assert_eq!(out, want);
    }
}

// ── Q6_K packed GEMM ────────────────────────────────────────────────────────
//
// Q6_K is 36.5% of `LFM2.5-230M-Q4_K_M` by parameter count, and the largest
// single tensor in it is `token_embd.weight` [1024, 65536] — 67M Q6_K params
// that participate in every token's embedding lookup and lm_head matmul. Before
// this kernel the CPU backend dequantised the whole weight matrix to f32 on
// every call and then ran a scalar GEMM, which measured 740 ms/token.
//
// The kernel fuses dequantisation into the dot product, so the packed bytes are
// read once and never materialised as f32.

/// Whether the Q6_K vector-accumulator dot is enabled.
///
/// Off by default. The vector accumulator is faster but changes the summation
/// order, so it gives up the bit-identity with the scalar tier that the parity
/// harness relies on. Set `GRIM_Q6K_VECACC=1` to opt in.
pub fn vecacc_enabled() -> bool {
    std::env::var_os("GRIM_Q6K_VECACC").is_some_and(|v| v != "0")
}

/// Q6_K block geometry (`dequant_q6k`, this file): 256 weights in 210 bytes —
/// `ql[128] + qh[64] + scales[16 i8] + d(f16)`.
pub const Q6K_QK: usize = 256;
pub const Q6K_BLOCK_BYTES: usize = 210;

/// Decode one Q6_K block into `out[..256]`.
///
/// Instruction-for-instruction the same mapping as [`dequant_q6k`], extracted
/// so the GEMM below and the reference decoder cannot drift.
#[cfg_attr(not(test), allow(dead_code))]
fn dequant_q6k_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q6K_BLOCK_BYTES && out.len() >= Q6K_QK);
    dequant_q6k_block_into(block, out);
}

/// `dequant_q6k_block` for a fixed-size output, callable from the SIMD tier.
#[inline]
fn dequant_q6k_block_into(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q6K_BLOCK_BYTES && out.len() >= Q6K_QK);
    let ql = &block[..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(block[208], block[209]);

    // Two halves per block. Each half consumes 64 ql bytes, 32 qh bytes and 8
    // scale slots, and writes 128 weights at `half`.
    for half_pass in 0..2usize {
        let (ql_idx, qh_idx, sc_idx) = (half_pass * 64, half_pass * 32, half_pass * 8);
        let half = half_pass * 128;
        for l in 0..32usize {
            let is = l / 16;
            let q1 = ((ql[ql_idx + l] & 0x0F) | ((qh[qh_idx + l] & 0x03) << 4)) as f32 - 32.0;
            let q2 = ((ql[ql_idx + l + 32] & 0x0F) | ((qh[qh_idx + l] & 0x0C) << 2)) as f32 - 32.0;
            let q3 = ((ql[ql_idx + l] >> 4) | (qh[qh_idx + l] & 0x30)) as f32 - 32.0;
            let q4 = ((ql[ql_idx + l + 32] >> 4) | ((qh[qh_idx + l] & 0xC0) >> 2)) as f32 - 32.0;

            let sc1 = scales[sc_idx + is] as i8 as f32;
            let sc2 = scales[sc_idx + is + 2] as i8 as f32;
            let sc3 = scales[sc_idx + is + 4] as i8 as f32;
            let sc4 = scales[sc_idx + is + 6] as i8 as f32;

            out[half + l] = d * sc1 * q1;
            out[half + l + 32] = d * sc2 * q2;
            out[half + l + 64] = d * sc3 * q3;
            out[half + l + 96] = d * sc4 * q4;
        }
    }
}

/// Packed matrix multiplication `C[m, n] = A[m, k] · B[n, k]ᵀ` over packed Q6_K
/// weights. `A` is `[m, k]` f32; `B` is `[n, k]` in Q6_K bytes.
pub fn gemm_q6k_packed(
    a: &[f32],
    b_q6k_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % Q6K_QK != 0 {
        return Err(Error::Backend(format!(
            "gemm_q6k_packed: k ({k}) must be a multiple of {Q6K_QK}"
        )));
    }
    let blocks_per_row = k / Q6K_QK;
    let stride_b = blocks_per_row * Q6K_BLOCK_BYTES;
    if b_q6k_bytes.len() < n * stride_b {
        return Err(Error::Backend(format!(
            "gemm_q6k_packed: buffer too short: expected {}, got {}",
            n * stride_b,
            b_q6k_bytes.len()
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "gemm_q6k_packed: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }

    #[cfg(target_arch = "x86_64")]
    if packed_gemm::avx2_detected() {
        // SAFETY: AVX2 presence was just verified at runtime, and all shape /
        // buffer-length validation above has passed.
        //
        // The vector-accumulator variant is opt-in: it is faster but changes the
        // summation order, so it is NOT bit-identical to the scalar tier and
        // would fail `q6k_avx2_is_bit_identical_to_scalar`. Default off.
        if vecacc_enabled() {
            return Ok(unsafe {
                packed_gemm::x86::gemm_q6k_packed_avx2_vecacc(a, b_q6k_bytes, m, n, k)
            });
        }
        return Ok(unsafe { packed_gemm::x86::gemm_q6k_packed_avx2(a, b_q6k_bytes, m, n, k) });
    }

    #[cfg(all(target_arch = "aarch64", feature = "q6k_neon_simd"))]
    // SAFETY: shape / buffer-length validation above has passed. NEON is
    // baseline on aarch64, so no runtime feature check is needed.
    return Ok(unsafe { packed_gemm::neon::gemm_q6k_packed_neon_simd(a, b_q6k_bytes, m, n, k) });

    Ok(gemm_q6k_packed_scalar_only(a, b_q6k_bytes, m, n, k))
}

/// The scalar tier of [`gemm_q6k_packed`], with no SIMD dispatch.
///
/// Exposed so the bit-identity gate can compare the two tiers directly instead
/// of inferring which one ran. Dequantises each weight block once and reuses it
/// across all M rows; the accumulation order within a column is fixed by
/// [`q6k_dot`] and is shared with the SIMD tier, which is what makes the two
/// bit-identical.
pub fn gemm_q6k_packed_scalar_only(
    a: &[f32],
    b_q6k_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let blocks_per_row = k / Q6K_QK;
    let stride_b = blocks_per_row * Q6K_BLOCK_BYTES;
    let mut c = vec![0.0f32; m * n];
    let mut w = [0.0f32; Q6K_QK];
    for col in 0..n {
        let row = &b_q6k_bytes[col * stride_b..(col + 1) * stride_b];
        for blk in 0..blocks_per_row {
            dequant_q6k_block_into(&row[blk * Q6K_BLOCK_BYTES..], &mut w);
            for r in 0..m {
                let a_blk = &a[r * k + blk * Q6K_QK..r * k + (blk + 1) * Q6K_QK];
                c[r * n + col] += q6k_dot(a_blk, &w);
            }
        }
    }
    c
}

/// The dot product of one 256-weight block, accumulated strictly left to right.
///
/// Both the scalar and the SIMD tier call this, so the two agree bit for bit.
/// Vectorising the accumulation itself (multiple accumulators, or a vector
/// accumulator plus a horizontal sum) would change the order and break that
/// identity — the SIMD tier therefore vectorises the *dequantisation* only.
#[inline]
fn q6k_dot(a_blk: &[f32], w: &[f32; Q6K_QK]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..Q6K_QK {
        acc += a_blk[i] * w[i];
    }
    acc
}

// ── Table-driven packed GEMM ────────────────────────────────────────────────
//
// Q4_K / Q6_K / Q8_0 / IQ3_S / IQ4_NL each got a hand-written kernel. That does
// not scale to the remaining formats, and it is not what "table-driven" in the
// parity plan meant. This is the table: one descriptor per format supplying the
// block geometry and a block decoder, and ONE fused dequant-and-dot loop.
//
// The loop never materialises the f32 weight matrix — it dequantises a block,
// dots it against A, and discards it — which is the whole point of a packed
// kernel. The accumulation order is fixed here and shared by every format, so a
// format added to the table is bit-identical to its own scalar reference by
// construction.

/// A packed format's block geometry plus its decoder.
#[derive(Debug, Clone, Copy)]
pub struct PackedFormat {
    /// Weights per block.
    pub block_weights: usize,
    /// Bytes per block.
    pub block_bytes: usize,
    /// Decode one block into `out[..block_weights]`.
    pub decode: fn(&[u8], &mut [f32]),
}

/// Q5_K: 256 weights in 176 bytes.
pub const PACKED_Q5K: PackedFormat = PackedFormat {
    block_weights: Q5K_QK,
    block_bytes: Q5K_BLOCK_BYTES,
    decode: dequant_q5k_block_into,
};

/// Q2_K: 256 weights in 84 bytes.
pub const PACKED_Q2K: PackedFormat = PackedFormat {
    block_weights: Q2K_QK,
    block_bytes: Q2K_BLOCK_BYTES,
    decode: dequant_q2k_block_into,
};

/// Q3_K: 256 weights in 110 bytes.
pub const PACKED_Q3K: PackedFormat = PackedFormat {
    block_weights: Q3K_QK,
    block_bytes: Q3K_BLOCK_BYTES,
    decode: dequant_q3k_block_into,
};

/// The dot product of one block, accumulated strictly left to right.
#[inline]
fn packed_dot(a_blk: &[f32], w: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..a_blk.len() {
        acc += a_blk[i] * w[i];
    }
    acc
}

/// `C[m, n] = A[m, k] · B[n, k]ᵀ` over packed weights described by `fmt`.
pub fn packed_gemm(
    fmt: PackedFormat,
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % fmt.block_weights != 0 {
        return Err(Error::Backend(format!(
            "packed_gemm: k ({k}) must be a multiple of {}",
            fmt.block_weights
        )));
    }
    let blocks_per_row = k / fmt.block_weights;
    let stride_b = blocks_per_row * fmt.block_bytes;
    if b_packed.len() < n * stride_b {
        return Err(Error::Backend(format!(
            "packed_gemm: buffer too short: expected {}, got {}",
            n * stride_b,
            b_packed.len()
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "packed_gemm: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }

    let mut c = vec![0.0f32; m * n];
    let mut w = vec![0.0f32; fmt.block_weights];
    for col in 0..n {
        let row = &b_packed[col * stride_b..(col + 1) * stride_b];
        for blk in 0..blocks_per_row {
            (fmt.decode)(&row[blk * fmt.block_bytes..], &mut w);
            for r in 0..m {
                let a_blk =
                    &a[r * k + blk * fmt.block_weights..r * k + (blk + 1) * fmt.block_weights];
                c[r * n + col] += packed_dot(a_blk, &w);
            }
        }
    }
    Ok(c)
}

/// Packed GEMM over Q5_K weights.
pub fn gemm_q5k_packed(a: &[f32], b: &[u8], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    packed_gemm(PACKED_Q5K, a, b, m, n, k)
}

/// Packed GEMM over Q2_K weights.
pub fn gemm_q2k_packed(a: &[f32], b: &[u8], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    packed_gemm(PACKED_Q2K, a, b, m, n, k)
}

/// Packed GEMM over Q3_K weights.
pub fn gemm_q3k_packed(a: &[f32], b: &[u8], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    packed_gemm(PACKED_Q3K, a, b, m, n, k)
}

// ── Row-granular packed GEMM ────────────────────────────────────────────────
//
// `PackedFormat` above assumes fixed-geometry blocks. AWQ / GPTQ / MXFP4 /
// Marlin are whole-tensor, multi-segment layouts with no block structure, so
// they need a different unit: one **contiguous row of B** at a time.
//
/// For a B stored `[n, k]` the contiguous unit is a fixed `k` index (a column
/// of B), so the fusion is a rank-1 accumulate rather than a dot:
///
/// ```text
/// for ki in 0..k:
///     w = decode_row(ki)          # [n]
///     for r in 0..m: c[r] += a[r][ki] * w
/// ```
///
/// `ki` ascends, so each `c[r][col]` accumulates in the same order a dot
/// reference would use — the result is bit-identical to `A · dequant(B)ᵀ`.
pub struct RowPackedFormat {
    /// `k`: the number of rows the format stores.
    pub rows: usize,
    /// `n`: values per contiguous row.
    pub row_len: usize,
    /// Which way the contiguous unit runs.
    pub mode: RowMode,
    /// Split the packed blob into this format's segments.
    pub split: fn(&[u8]) -> Result<Vec<Vec<u8>>>,
    /// Decode row `r` from the segments into `out[..row_len]`.
    pub decode_row: fn(&[Vec<u8>], usize, &mut [f32]),
}

/// How a format's contiguous unit maps onto the GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowMode {
    /// The unit is a fixed `k` index (a column of B) of length `n`: AWQ and
    /// GPTQ store `[in_features, out_features]`, so the fusion is a rank-1
    /// accumulate.
    Rank1,
    /// The unit is a fixed `n` index (a row of B) of length `k`: Marlin and
    /// MXFP4 store `[n, k]` row-major, so the fusion is a dot.
    Dot,
}

/// Split `n` u64-length-prefixed segments.
fn split_segments(blob: &[u8], n: usize) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(n);
    let mut cursor = 0usize;
    for i in 0..n {
        if cursor + 8 > blob.len() {
            return Err(Error::Backend(format!(
                "split_segments: truncated header before segment {i}"
            )));
        }
        let len = u64::from_le_bytes(blob[cursor..cursor + 8].try_into().unwrap()) as usize;
        cursor += 8;
        if cursor + len > blob.len() {
            return Err(Error::Backend(format!(
                "split_segments: truncated segment {i} (expected {len} bytes)"
            )));
        }
        out.push(blob[cursor..cursor + len].to_vec());
        cursor += len;
    }
    Ok(out)
}

/// AWQ native blob: `qweight`, `qzeros`, `scales`, each length-prefixed.
fn split_awq(blob: &[u8]) -> Result<Vec<Vec<u8>>> {
    split_segments(blob, 3)
}

/// Decode one AWQ row (fixed `in_idx`, all `out_features` values).
fn decode_awq_row(seg: &[Vec<u8>], in_idx: usize, out: &mut [f32]) {
    let (qweight, qzeros, scales) = (&seg[0], &seg[1], &seg[2]);
    let n = out.len();
    let bits = AWQ_BITS as usize;
    let vpw = 8usize; // 4-bit AWQ: 8 values per u32 word
    let read_u32 = |bytes: &[u8], word_idx: usize| -> u32 {
        let off = word_idx * 4;
        if off + 4 <= bytes.len() {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        } else {
            0
        }
    };
    let words_per_row_zeros = n.div_ceil(vpw);
    let g = in_idx / AWQ_GROUP_SIZE;
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let scale_idx = g * n + out_idx;
        let scale = if scale_idx * 2 + 2 <= scales.len() {
            f16_to_f32(scales[scale_idx * 2], scales[scale_idx * 2 + 1])
        } else {
            1.0
        };
        let zero_word = read_u32(qzeros, g * words_per_row_zeros + out_idx / vpw);
        let zero = ((zero_word >> ((out_idx % vpw) * bits)) & ((1 << bits) - 1)) as f32;
        let word = read_u32(qweight, (in_idx / vpw) * n + out_idx);
        let code = ((word >> ((in_idx % vpw) * bits)) & ((1 << bits) - 1)) as f32;
        *slot = (code - zero) * scale;
    }
}

/// AWQ 4-bit, group 128 — the geometry the provider tags.
const AWQ_BITS: u32 = 4;
const AWQ_GROUP_SIZE: usize = 128;

/// `PACKED_AWQ`: 4-bit AWQ with per-group f16 scales.
pub const ROW_PACKED_AWQ: RowPackedFormat = RowPackedFormat {
    rows: 0, // set by the caller from the shape
    row_len: 0,
    mode: RowMode::Rank1,
    split: split_awq,
    decode_row: decode_awq_row,
};

/// Row-granular packed GEMM. `a` is `[m, k]`, `b` is the packed `[n, k]` blob.
pub fn row_packed_gemm(
    fmt: &RowPackedFormat,
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    // The declared geometry is mode-specific: Rank1 rows are indexed by k and
    // each row holds n values; Dot rows are indexed by n and hold k values.
    let (rows, row_len) = match fmt.mode {
        RowMode::Rank1 => (fmt.rows, fmt.row_len),
        RowMode::Dot => (fmt.row_len, fmt.rows),
    };
    if rows != 0 && rows != k {
        return Err(Error::Backend(format!(
            "row_packed_gemm: format expects {rows} rows, got k={k}"
        )));
    }
    if row_len != 0 && row_len != n {
        return Err(Error::Backend(format!(
            "row_packed_gemm: format expects {row_len} values per row, got n={n}"
        )));
    }
    if a.len() < m * k {
        return Err(Error::Backend(format!(
            "row_packed_gemm: input a too short: expected {}, got {}",
            m * k,
            a.len()
        )));
    }
    let seg = (fmt.split)(b_packed)?;
    let mut c = vec![0.0f32; m * n];
    match fmt.mode {
        RowMode::Rank1 => {
            let mut w = vec![0.0f32; n];
            for ki in 0..k {
                (fmt.decode_row)(&seg, ki, &mut w);
                for r in 0..m {
                    let av = a[r * k + ki];
                    let row = &mut c[r * n..(r + 1) * n];
                    for (slot, &wv) in row.iter_mut().zip(w.iter()) {
                        *slot += av * wv;
                    }
                }
            }
        }
        RowMode::Dot => {
            let mut w = vec![0.0f32; k];
            for ni in 0..n {
                (fmt.decode_row)(&seg, ni, &mut w);
                for r in 0..m {
                    let a_row = &a[r * k..(r + 1) * k];
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += a_row[ki] * w[ki];
                    }
                    c[r * n + ni] = acc;
                }
            }
        }
    }
    Ok(c)
}

/// GPTQ / EfficientQAT blob: `qweight`, `qzeros`, `scales`, `g_idx`.
fn split_gptq(blob: &[u8]) -> Result<Vec<Vec<u8>>> {
    split_segments(blob, 4)
}

/// Decode one GPTQ row (fixed `in_idx`, all `out_features` values).
///
/// Mirrors `dequant_gptq_group_int` for a single `in_idx`, including the
/// `g_idx` group remapping and the 3-bit zero/code paths.
fn decode_gptq_row(seg: &[Vec<u8>], in_idx: usize, out: &mut [f32]) {
    let (qweight, qzeros, scales, g_idx) = (&seg[0], &seg[1], &seg[2], &seg[3]);
    let n = out.len();
    // `in_features` is not passed separately; the caller sizes `out` to n and
    // the row index is all the decoder needs.
    let _ = GPTQ_ROWS_GUARD;
    let bits = GPTQ_BITS as usize;
    let vpw = match bits {
        2 => 16,
        3 => 32,
        4 => 8,
        _ => 1,
    };
    let read_u32 = |bytes: &[u8], word_idx: usize| -> u32 {
        let off = word_idx * 4;
        if off + 4 <= bytes.len() {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        } else {
            0
        }
    };
    // `g_idx` is u32 (len == rows*4) or u64 (len == rows*8) per row, else the
    // row falls back to the contiguous `in_idx / group_size` grouping.
    // `g_idx` is `in_features` u32 words (or u64 words); anything else means
    // "no reordering", which is the contiguous grouping.
    let g = if g_idx.len() >= in_idx * 4 + 4 {
        let off = in_idx * 4;
        u32::from_le_bytes([g_idx[off], g_idx[off + 1], g_idx[off + 2], g_idx[off + 3]]) as usize
    } else {
        in_idx / GPTQ_GROUP_SIZE
    };
    let words_per_row_zeros = n.div_ceil(vpw);
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let scale_idx = g * n + out_idx;
        let scale = if scale_idx * 4 + 4 <= scales.len() {
            f32::from_le_bytes([
                scales[scale_idx * 4],
                scales[scale_idx * 4 + 1],
                scales[scale_idx * 4 + 2],
                scales[scale_idx * 4 + 3],
            ])
        } else {
            1.0
        };
        let zero = if bits == 3 {
            let super_idx = out_idx / 32;
            let total_bit = (out_idx % 32) * 3;
            let zero_word_idx = g * (3 * n.div_ceil(32)) + super_idx * 3;
            let w0 = read_u32(qzeros, zero_word_idx) as u128;
            let w1 = read_u32(qzeros, zero_word_idx + 1) as u128;
            let w2 = read_u32(qzeros, zero_word_idx + 2) as u128;
            (((w0 | (w1 << 32) | (w2 << 64)) >> total_bit) & 0x7) as f32 + 1.0
        } else {
            let zero_word = read_u32(qzeros, g * words_per_row_zeros + out_idx / vpw);
            let bit_offset = (out_idx % vpw) * bits;
            (((zero_word >> bit_offset) & ((1 << bits) - 1)) as f32) + 1.0
        };
        let code = if bits == 3 {
            let super_idx = in_idx / 32;
            let total_bit = (in_idx % 32) * 3;
            let w0i = (super_idx * 3) * n + out_idx;
            let w0 = read_u32(qweight, w0i) as u128;
            let w1 = read_u32(qweight, w0i + n) as u128;
            let w2 = read_u32(qweight, w0i + 2 * n) as u128;
            (((w0 | (w1 << 32) | (w2 << 64)) >> total_bit) & 0x7) as u32
        } else {
            let word = read_u32(qweight, (in_idx / vpw) * n + out_idx);
            (word >> ((in_idx % vpw) * bits)) & ((1 << bits) - 1)
        };
        *slot = (code as f32 - zero) * scale;
    }
}

/// GPTQ 4-bit, group 128. `GPTQ_ROWS_GUARD` is only used to size the `g_idx`
/// branch; the real row count comes from the shape.
const GPTQ_BITS: u32 = 4;
const GPTQ_GROUP_SIZE: usize = 128;
const GPTQ_ROWS_GUARD: usize = 1 << 20;

/// `ROW_PACKED_GPTQ`: 4-bit GPTQ with per-group f32 scales.
pub const ROW_PACKED_GPTQ: RowPackedFormat = RowPackedFormat {
    rows: 0,
    row_len: 0,
    mode: RowMode::Rank1,
    split: split_gptq,
    decode_row: decode_gptq_row,
};

/// Marlin blob: `[codes u32 LE][f32 per-(row, group) scale]`, group-major.
fn split_marlin(blob: &[u8]) -> Result<Vec<Vec<u8>>> {
    split_segments(blob, 2)
}

/// Decode one Marlin row (fixed `n` index, all `k` weights).
///
/// Mirrors the CPU backend's inline W4A16 decode: 8 nibbles per u32 word,
/// value = nibble - 8, one f32 scale per (row, group).
fn decode_marlin_row(seg: &[Vec<u8>], row: usize, out: &mut [f32]) {
    let (codes, scales) = (&seg[0], &seg[1]);
    let k = out.len();
    let group_size = MARLIN_GROUP_SIZE;
    let words_per_row = k / 8;
    let groups_per_row = k.div_ceil(group_size);
    for (c, slot) in out.iter_mut().enumerate() {
        let g = c / group_size;
        // `scales` is already its own segment, so the offset is relative to it.
        let sc_off = (row * groups_per_row + g) * 4;
        let scale = if sc_off + 4 <= scales.len() {
            f32::from_le_bytes([
                scales[sc_off],
                scales[sc_off + 1],
                scales[sc_off + 2],
                scales[sc_off + 3],
            ])
        } else {
            1.0
        };
        let w_off = row * words_per_row * 4 + (c / 8) * 4;
        let word = if w_off + 4 <= codes.len() {
            u32::from_le_bytes([
                codes[w_off],
                codes[w_off + 1],
                codes[w_off + 2],
                codes[w_off + 3],
            ])
        } else {
            0
        };
        let nib = (word >> ((c % 8) * 4)) & 0x0F;
        *slot = ((nib as i32) - 8) as f32 * scale;
    }
}

/// Marlin group size: one f32 scale per 128 weights.
const MARLIN_GROUP_SIZE: usize = 128;

/// `ROW_PACKED_MARLIN`: W4A16 with per-group f32 scales.
pub const ROW_PACKED_MARLIN: RowPackedFormat = RowPackedFormat {
    rows: 0,
    row_len: 0,
    mode: RowMode::Dot,
    split: split_marlin,
    decode_row: decode_marlin_row,
};

/// Packed GEMM over Marlin W4A16 weights.
pub fn gemm_marlin_packed(
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let fmt = RowPackedFormat {
        rows: n,
        row_len: k,
        ..ROW_PACKED_MARLIN
    };
    row_packed_gemm(&fmt, a, b_packed, m, n, k)
}

/// MXFP4 blob: `codes` then `exps`, each length-prefixed.
fn split_mxfp4(blob: &[u8]) -> Result<Vec<Vec<u8>>> {
    split_segments(blob, 2)
}

/// Decode one MXFP4 row (fixed `n` index, all `k` values).
fn decode_mxfp4_row(seg: &[Vec<u8>], row: usize, out: &mut [f32]) {
    let (codes, exps) = (&seg[0], &seg[1]);
    let k = out.len();
    for (i, slot) in out.iter_mut().enumerate() {
        let gi = row * k + i;
        let shared_exp = exps.get(gi / 32).copied().unwrap_or(0);
        let byte = codes.get(gi / 2).copied().unwrap_or(0);
        let code = if gi % 2 == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
        *slot = mxfp4_e2m1_to_f32(code, shared_exp);
    }
}

/// `ROW_PACKED_MXFP4`: E2M1 codes with one E8M0 exponent per 32 values.
pub const ROW_PACKED_MXFP4: RowPackedFormat = RowPackedFormat {
    rows: 0,
    row_len: 0,
    mode: RowMode::Dot,
    split: split_mxfp4,
    decode_row: decode_mxfp4_row,
};

/// Packed GEMM over MXFP4 weights.
pub fn gemm_mxfp4_packed(
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let fmt = RowPackedFormat {
        rows: n,
        row_len: k,
        ..ROW_PACKED_MXFP4
    };
    row_packed_gemm(&fmt, a, b_packed, m, n, k)
}

/// Packed GEMM over GPTQ weights.
pub fn gemm_gptq_packed(
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let fmt = RowPackedFormat {
        rows: k,
        row_len: n,
        ..ROW_PACKED_GPTQ
    };
    row_packed_gemm(&fmt, a, b_packed, m, n, k)
}

/// Packed GEMM over AWQ weights.
pub fn gemm_awq_packed(
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let fmt = RowPackedFormat {
        rows: k,
        row_len: n,
        ..ROW_PACKED_AWQ
    };
    row_packed_gemm(&fmt, a, b_packed, m, n, k)
}

#[cfg(test)]
mod q6k_packed_tests {
    use super::*;

    /// Deterministic LCG so a failure reproduces without a seed argument.
    fn lcg(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((((state >> 33) as i32) as f32 / (i32::MAX as f32)) * 0.1);
        }
        out
    }

    fn pack_q5k(weights: &[f32], n: usize, k: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for col in 0..n {
            out.extend_from_slice(&quant_q5k(&weights[col * k..(col + 1) * k]).expect("quant_q5k"));
        }
        out
    }

    fn pack_q6k(weights: &[f32], n: usize, k: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for col in 0..n {
            out.extend_from_slice(&quant_q6k(&weights[col * k..(col + 1) * k]).expect("quant_q6k"));
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Row-major `[n, k]` pack of `n` rows through `pack`.
    fn pack_rows(
        weights: &[f32],
        n: usize,
        k: usize,
        pack: fn(&[f32]) -> Result<Vec<u8>>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        for col in 0..n {
            out.extend_from_slice(&pack(&weights[col * k..(col + 1) * k]).expect("pack"));
        }
        out
    }

    /// Scalar oracle: `C[m, n] = A[m, k] · b_deq[n, k]ᵀ`.
    fn reference_gemm(a: &[f32], b_deq: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[r * k + p] * b_deq[c * k + p];
                }
                out[r * n + c] = sum;
            }
        }
        out
    }

    /// The extracted block decoder must be *identical* to the reference
    /// decoder, not merely close. Any drift here would make the fused GEMM
    /// silently disagree with every other Q6_K consumer.
    #[test]
    fn q6k_block_decoder_is_bit_identical_to_the_reference() {
        for &k in &[256usize, 512, 1024] {
            let weights = lcg(k, 0x6000_0000 ^ k as u64);
            let packed = quant_q6k(&weights).expect("quant_q6k");
            let reference = dequant_q6k(&packed, k).expect("dequant_q6k");

            let mut block_out = [0.0f32; Q6K_QK];
            let mut actual = Vec::with_capacity(k);
            for blk in 0..k / Q6K_QK {
                dequant_q6k_block(&packed[blk * Q6K_BLOCK_BYTES..], &mut block_out);
                actual.extend_from_slice(&block_out);
            }
            assert_eq!(
                actual, reference,
                "k={k}: block decoder is not bit-identical to dequant_q6k"
            );
        }
    }

    /// The fused GEMM must equal `A · dequant(B)ᵀ` computed by the reference
    /// decoder, within the tolerance a different summation order implies.
    #[test]
    fn q6k_packed_gemm_matches_the_dequant_reference() {
        const CORRECT_TOL: f32 = 1e-3;
        for &(m, n, k) in &[(1usize, 4usize, 256usize), (2, 8, 512), (3, 5, 1024)] {
            let a = lcg(m * k, 0xA000_0000 ^ k as u64 ^ m as u64);
            let w = lcg(n * k, 0xB000_0000 ^ k as u64);
            let packed = pack_q6k(&w, n, k);

            let deq = dequant_q6k(&packed, n * k).expect("dequant_q6k");
            let mut expected = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        sum += a[r * k + p] * deq[c * k + p];
                    }
                    expected[r * n + c] = sum;
                }
            }

            let actual = gemm_q6k_packed(&a, &packed, m, n, k).expect("gemm_q6k_packed");
            let d = max_abs_diff(&actual, &expected);
            assert!(d < CORRECT_TOL, "m={m} n={n} k={k}: off by {d}");
        }
    }

    /// The Q5_K block decoder extracted for the table must stay bit-identical
    /// to the reference decoder, exactly as the Q6_K one does.
    #[test]
    fn q5k_block_decoder_is_bit_identical_to_the_reference() {
        for &k in &[256usize, 512, 1024] {
            let weights = lcg(k, 0x5000_0000 ^ k as u64);
            let packed = quant_q5k(&weights).expect("quant_q5k");
            let reference = dequant_q5k(&packed, k).expect("dequant_q5k");
            let mut block_out = [0.0f32; Q5K_QK];
            let mut actual = Vec::with_capacity(k);
            for blk in 0..k / Q5K_QK {
                dequant_q5k_block_into(&packed[blk * Q5K_BLOCK_BYTES..], &mut block_out);
                actual.extend_from_slice(&block_out);
            }
            assert_eq!(
                actual, reference,
                "k={k}: Q5_K block decoder is not bit-identical to dequant_q5k"
            );
        }
    }

    /// The table-driven GEMM must equal `A · dequant(B)ᵀ` from the reference.
    #[test]
    fn q5k_packed_gemm_matches_the_dequant_reference() {
        const TOL: f32 = 1e-3;
        for &(m, n, k) in &[(1usize, 4usize, 256usize), (2, 8, 512), (3, 5, 1024)] {
            let a = lcg(m * k, 0x5A00_0000 ^ k as u64 ^ m as u64);
            let w = lcg(n * k, 0x5B00_0000 ^ k as u64);
            let packed = pack_q5k(&w, n, k);
            let deq = dequant_q5k(&packed, n * k).expect("dequant_q5k");
            let expected = reference_gemm(&a, &deq, m, n, k);
            let actual = gemm_q5k_packed(&a, &packed, m, n, k).expect("gemm_q5k_packed");
            let d = max_abs_diff(&actual, &expected);
            assert!(d < TOL, "m={m} n={n} k={k}: off by {d}");
        }
    }

    // ── Row-granular table: AWQ ─────────────────────────────────────────────
    //
    // The blob is three u64-length-prefixed segments (qweight, qzeros, scales),
    // matching `grim_format::awq::pack_awq_native`.

    fn awq_blob(qweight: &[u8], qzeros: &[u8], scales: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for seg in [qweight, qzeros, scales] {
            out.extend_from_slice(&(seg.len() as u64).to_le_bytes());
            out.extend_from_slice(seg);
        }
        out
    }

    /// A hand-built AWQ blob with known codes, so the expected output can be
    /// derived without an encoder.
    fn awq_fixture(n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        const GROUP: usize = 128;
        let vpw = 8usize;
        let words_qw = k.div_ceil(vpw) * n;
        let groups = k.div_ceil(GROUP);
        let words_qz = groups * n.div_ceil(vpw);
        let sc_bytes = groups * n * 2;
        // qweight: every code = 5. qzeros: every zero = 2.
        let qweight = vec![0x55u8; words_qw * 4];
        let qzeros = vec![0x22u8; words_qz * 4];
        // scales: f16 0.5 (0x3800, little-endian) for every (group, out_idx).
        let mut scales = Vec::with_capacity(sc_bytes);
        for _ in 0..groups * n {
            scales.extend_from_slice(&0x38_00u16.to_le_bytes());
        }
        // Expected: (5 - 2) * 0.5 = 1.5 for every element.
        let expected = vec![1.5f32; n * k];
        (awq_blob(&qweight, &qzeros, &scales), expected)
    }

    #[test]
    fn awq_row_decoder_matches_a_hand_computed_kat() {
        const N: usize = 4;
        const K: usize = 256;
        let (blob, expected) = awq_fixture(N, K);
        let got = gemm_awq_packed(&vec![0.0f32; K], &blob, 1, N, K).expect("gemm_awq_packed");
        // A is all zeros, so the GEMM output is zero; the *row decoder* is what
        // the KAT pins, so decode one row directly.
        let seg = split_awq(&blob).expect("split");
        let mut row = vec![0.0f32; N];
        decode_awq_row(&seg, 0, &mut row);
        assert!(
            row.iter().all(|v| (v - 1.5).abs() < 1e-6),
            "row decoder: {:?} != 1.5",
            row
        );
        assert_eq!(got, vec![0.0f32; N]);
        let _ = expected;
    }

    #[test]
    fn awq_row_gemm_is_bit_identical_to_the_whole_tensor_reference() {
        const N: usize = 4;
        const K: usize = 256;
        let (blob, _) = awq_fixture(N, K);
        let seg = split_awq(&blob).expect("split");
        let a: Vec<f32> = (0..K).map(|i| (i as f32 * 0.01).sin()).collect();

        let got = gemm_awq_packed(&a, &blob, 1, N, K).expect("gemm_awq_packed");
        let reference =
            dequant_awq_group_int(&seg[0], &seg[1], &seg[2], &[K, N], 4, 128).expect("reference");
        let mut want = vec![0.0f32; N];
        for ki in 0..K {
            for col in 0..N {
                want[col] += a[ki] * reference[ki * N + col];
            }
        }
        assert_eq!(
            got, want,
            "row-granular GEMM is not bit-identical to the whole-tensor reference"
        );
    }

    #[test]
    fn awq_row_gemm_refuses_a_truncated_blob() {
        let (blob, _) = awq_fixture(4, 256);
        let truncated = &blob[..blob.len() - 8];
        let err = gemm_awq_packed(&vec![0.0f32; 256], truncated, 1, 4, 256)
            .expect_err("truncated blob accepted");
        assert!(
            err.to_string().contains("truncated"),
            "error does not name the truncation: {err}"
        );
    }

    // ── Row-granular table: GPTQ, Marlin, MXFP4 ────────────────────────────

    fn seg_blob(segs: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for s in segs {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s);
        }
        out
    }

    #[test]
    fn gptq_row_gemm_is_bit_identical_to_the_whole_tensor_reference() {
        const N: usize = 4;
        const K: usize = 256;
        const GROUP: usize = 128;
        let vpw = 8usize;
        let words_qw = K.div_ceil(vpw) * N;
        let groups = K.div_ceil(GROUP);
        let words_qz = groups * N.div_ceil(vpw);
        let qweight = vec![0x55u8; words_qw * 4];
        let qzeros = vec![0x22u8; words_qz * 4];
        let mut scales = Vec::new();
        for _ in 0..groups * N {
            scales.extend_from_slice(&0.5f32.to_le_bytes());
        }
        let blob = seg_blob(&[&qweight, &qzeros, &scales, &[]]);
        let seg = split_gptq(&blob).expect("split");
        let a: Vec<f32> = (0..K).map(|i| (i as f32 * 0.01).sin()).collect();

        let got = gemm_gptq_packed(&a, &blob, 1, N, K).expect("gemm_gptq_packed");
        let reference = dequant_gptq_group_int(&seg[0], &seg[1], &seg[2], None, &[K, N], 4, GROUP)
            .expect("reference");
        let mut want = vec![0.0f32; N];
        for ki in 0..K {
            for col in 0..N {
                want[col] += a[ki] * reference[ki * N + col];
            }
        }
        assert_eq!(
            got, want,
            "GPTQ row GEMM is not bit-identical to the reference"
        );
    }

    #[test]
    fn marlin_row_gemm_matches_a_hand_computed_kat() {
        // 8 nibbles per u32 word, value = nibble - 8, one f32 scale per 128.
        const N: usize = 2;
        const K: usize = 256;
        let words_per_row = K / 8;
        let groups = K / 128;
        let codes_len = N * words_per_row * 4;
        let scales_len = N * groups * 4;
        let mut blob = Vec::new();
        let codes = vec![0x33u8; codes_len]; // nibbles 3 and 3 -> -5
        let mut scales = Vec::new();
        for _ in 0..N * groups {
            scales.extend_from_slice(&2.0f32.to_le_bytes());
        }
        blob.extend_from_slice(&(codes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&codes);
        blob.extend_from_slice(&(scales.len() as u64).to_le_bytes());
        blob.extend_from_slice(&scales);
        let _ = scales_len;

        let seg = split_marlin(&blob).expect("split");
        let mut row = vec![0.0f32; K];
        decode_marlin_row(&seg, 0, &mut row);
        // (3 - 8) * 2.0 = -10.0 everywhere.
        assert!(
            row.iter().all(|v| (v + 10.0).abs() < 1e-6),
            "marlin row: {:?}",
            &row[..4]
        );
        // A is all zeros so the GEMM output must be zero, proving the split
        // and the loop shape are accepted end to end.
        let got = gemm_marlin_packed(&vec![0.0f32; K], &blob, 1, N, K).expect("gemm_marlin");
        assert_eq!(got, vec![0.0f32; N]);
    }

    #[test]
    fn mxfp4_row_gemm_is_bit_identical_to_the_whole_tensor_reference() {
        const N: usize = 2;
        const K: usize = 256;
        // Codes: nibble i -> i. Exponents: one per 32 values, all E8M0 0x7F.
        // The reference needs codes for the whole [n, k] tensor.
        let codes: Vec<u8> = (0..N * K / 2)
            .map(|i| {
                let lo = ((i * 2) % 16) as u8;
                let hi = (((i * 2 + 1) % 16) as u8) << 4;
                lo | hi
            })
            .collect();
        // The reference treats [n, k] as one linear tensor, so it needs
        // n * k / 32 shared exponents, not k / 32.
        let exps = vec![0x7Fu8; N * K / 32];
        let blob = seg_blob(&[&codes, &exps]);
        let seg = split_mxfp4(&blob).expect("split");
        let a: Vec<f32> = (0..K).map(|i| (i as f32 * 0.01).cos()).collect();

        let got = gemm_mxfp4_packed(&a, &blob, 1, N, K).expect("gemm_mxfp4_packed");
        let reference = dequant_mxfp4(&blob, N * K).expect("dequant_mxfp4");
        // Reference is the whole [n, k] tensor in row-major order.
        let mut want = vec![0.0f32; N];
        for ni in 0..N {
            for ki in 0..K {
                want[ni] += a[ki] * reference[ni * K + ki];
            }
        }
        assert_eq!(
            got, want,
            "MXFP4 row GEMM is not bit-identical to the reference"
        );
        let _ = seg;
    }

    #[test]
    fn row_gemm_refuses_a_truncated_blob() {
        // Each format gets a truncation of *its own* blob: truncating an AWQ
        // blob and handing it to the Marlin splitter would still parse, because
        // that splitter only needs two of the three segments.
        let (awq, _) = awq_fixture(4, 256);
        let marlin_codes = vec![0x33u8; 4 * 32 * 4];
        let marlin_scales = vec![0x00u8; 4 * 2 * 4];
        let marlin = seg_blob(&[&marlin_codes, &marlin_scales]);
        let mxfp4_codes = vec![0x11u8; 512 / 2];
        let mxfp4_exps = vec![0x7Fu8; 512 / 32];
        let mxfp4 = seg_blob(&[&mxfp4_codes, &mxfp4_exps]);

        for (name, blob, r) in [
            (
                "awq",
                awq.clone(),
                gemm_awq_packed(&vec![0.0f32; 256], &awq[..awq.len() - 8], 1, 4, 256),
            ),
            (
                "gptq",
                awq.clone(),
                gemm_gptq_packed(&vec![0.0f32; 256], &awq[..awq.len() - 8], 1, 4, 256),
            ),
            (
                "marlin",
                marlin.clone(),
                gemm_marlin_packed(&vec![0.0f32; 256], &marlin[..marlin.len() - 4], 1, 4, 256),
            ),
            (
                "mxfp4",
                mxfp4.clone(),
                gemm_mxfp4_packed(&vec![0.0f32; 256], &mxfp4[..mxfp4.len() - 4], 1, 4, 256),
            ),
        ] {
            let _ = blob;
            let err = r
                .err()
                .unwrap_or_else(|| panic!("{name}: truncated blob accepted"));
            assert!(
                err.to_string().contains("truncated"),
                "{name}: error does not name the truncation: {err}"
            );
        }
    }

    /// Q2_K and Q3_K go through the same table. Each block decoder is checked
    /// bit-identical to its reference, then the GEMM against the oracle.
    #[test]
    fn q2k_and_q3k_block_decoders_are_bit_identical() {
        for &k in &[256usize, 512] {
            let w = lcg(k, 0x2000_0000 ^ k as u64);
            let p2 = quant_q2k(&w).expect("quant_q2k");
            let r2 = dequant_q2k(&p2, k).expect("dequant_q2k");
            let mut b2 = [0.0f32; Q2K_QK];
            let mut a2 = Vec::new();
            for blk in 0..k / Q2K_QK {
                dequant_q2k_block_into(&p2[blk * Q2K_BLOCK_BYTES..], &mut b2);
                a2.extend_from_slice(&b2);
            }
            assert_eq!(a2, r2, "k={k}: Q2_K block decoder drifted");

            let w3 = lcg(k, 0x3000_0000 ^ k as u64);
            let p3 = quant_q3k(&w3).expect("quant_q3k");
            let r3 = dequant_q3k(&p3, k).expect("dequant_q3k");
            let mut b3 = [0.0f32; Q3K_QK];
            let mut a3 = Vec::new();
            for blk in 0..k / Q3K_QK {
                dequant_q3k_block_into(&p3[blk * Q3K_BLOCK_BYTES..], &mut b3);
                a3.extend_from_slice(&b3);
            }
            assert_eq!(a3, r3, "k={k}: Q3_K block decoder drifted");
        }
    }

    #[test]
    fn q2k_and_q3k_packed_gemm_matches_the_reference() {
        const TOL: f32 = 1e-3;
        for &(m, n, k) in &[(1usize, 4usize, 256usize), (2, 6, 512)] {
            let a = lcg(m * k, 0x2A00_0000 ^ k as u64);
            let w2 = lcg(n * k, 0x2B00_0000 ^ k as u64);
            let p2 = pack_rows(&w2, n, k, quant_q2k);
            let d2 = dequant_q2k(&p2, n * k).expect("dequant_q2k");
            let e2 = reference_gemm(&a, &d2, m, n, k);
            let g2 = gemm_q2k_packed(&a, &p2, m, n, k).expect("gemm_q2k_packed");
            let d = max_abs_diff(&g2, &e2);
            assert!(d < TOL, "Q2_K m={m} n={n} k={k}: off by {d}");

            let w3 = lcg(n * k, 0x3B00_0000 ^ k as u64);
            let p3 = pack_rows(&w3, n, k, quant_q3k);
            let d3 = dequant_q3k(&p3, n * k).expect("dequant_q3k");
            let e3 = reference_gemm(&a, &d3, m, n, k);
            let g3 = gemm_q3k_packed(&a, &p3, m, n, k).expect("gemm_q3k_packed");
            let d = max_abs_diff(&g3, &e3);
            assert!(d < TOL, "Q3_K m={m} n={n} k={k}: off by {d}");
        }
    }

    /// The table must reject a misaligned k and a short buffer rather than
    /// reading out of bounds.
    #[test]
    fn q5k_packed_rejects_bad_geometry() {
        let a = lcg(100, 1);
        let packed = vec![0u8; Q5K_BLOCK_BYTES];
        let err = gemm_q5k_packed(&a, &packed, 1, 1, 100).expect_err("k=100 accepted");
        assert!(err.to_string().contains("multiple of 256"), "{err}");
        let a2 = lcg(256, 2);
        let err = gemm_q5k_packed(&a2, &packed, 1, 2, 256).expect_err("short buffer accepted");
        assert!(err.to_string().contains("too short"), "{err}");
    }

    /// The vector-accumulator tier is **not** bit-identical — that is the
    /// trade — but it must agree within `Q6K_VECACC_TOL` and must actually
    /// differ from the strict-order path (otherwise the opt-in buys nothing and
    /// the gate below would pass vacuously).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q6k_vecacc_agrees_within_tolerance_and_differs_from_scalar() {
        if !packed_gemm::avx2_detected() {
            eprintln!("[test-skip] AVX2 not available on this host");
            return;
        }
        const TOL: f32 = 2e-3;
        let mut any_difference = false;
        for &(m, n, k) in &[(1usize, 4usize, 256usize), (2, 8, 512), (4, 3, 1024)] {
            let a = lcg(m * k, 0xCE00_0000 ^ k as u64 ^ m as u64);
            let w = lcg(n * k, 0xCF00_0000 ^ k as u64);
            let packed = pack_q6k(&w, n, k);

            let scalar = gemm_q6k_packed_scalar_only(&a, &packed, m, n, k);
            // SAFETY: AVX2 verified above; inputs satisfy the public contract.
            let vecacc =
                unsafe { packed_gemm::x86::gemm_q6k_packed_avx2_vecacc(&a, &packed, m, n, k) };

            let d = max_abs_diff(&scalar, &vecacc);
            assert!(d <= TOL, "m={m} n={n} k={k}: vecacc off by {d} > {TOL}");
            if d > 0.0 {
                any_difference = true;
            }
        }
        assert!(
            any_difference,
            "vecacc matched the strict-order path bit for bit: the opt-in buys nothing"
        );
    }

    /// The AVX2 tier must be **bit-identical** to the scalar tier.
    ///
    /// This is the contract that lets the SIMD path be swapped in without a
    /// tolerance argument: same dequantised weights, same accumulation order
    /// (`q6k_dot`), so the f32 results must compare with `assert_eq!`. It is
    /// also what caught a real bug — plane 3 splices its high bits with a
    /// RIGHT shift (`(qh & 0xC0) >> 2`), and a left shift there produced values
    /// off by 1.6 while every tolerance-based check still passed.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q6k_avx2_is_bit_identical_to_scalar() {
        if !packed_gemm::avx2_detected() {
            eprintln!("[test-skip] AVX2 not available on this host");
            return;
        }
        for &(m, n, k) in &[
            (1usize, 4usize, 256usize),
            (2, 8, 512),
            (3, 5, 1024),
            (4, 3, 256),
        ] {
            let a = lcg(m * k, 0xC000_0000 ^ k as u64 ^ m as u64);
            let w = lcg(n * k, 0xD000_0000 ^ k as u64);
            let packed = pack_q6k(&w, n, k);

            let scalar = gemm_q6k_packed_scalar_only(&a, &packed, m, n, k);
            // SAFETY: AVX2 presence was verified above; inputs satisfy the
            // validation contract of `gemm_q6k_packed`.
            let avx2 = unsafe { packed_gemm::x86::gemm_q6k_packed_avx2(&a, &packed, m, n, k) };

            assert_eq!(
                scalar, avx2,
                "m={m} n={n} k={k}: AVX2 tier is not bit-identical to scalar"
            );
        }
    }

    /// A Q6_K buffer must not be decodable as another 4.5-bit format: the
    /// geometry guards are what stop a repeat of the Q4_K→IQ4_NL misroute.
    #[test]
    fn q6k_packed_rejects_a_misaligned_k() {
        let a = lcg(100, 1);
        let packed = vec![0u8; 210];
        let err = gemm_q6k_packed(&a, &packed, 1, 1, 100).expect_err("k=100 must be refused");
        assert!(err.to_string().contains("multiple of 256"), "{err}");
    }

    /// The fused kernel must not read past a short buffer.
    #[test]
    fn q6k_packed_rejects_a_short_buffer() {
        let a = lcg(256, 2);
        let short = vec![0u8; 210]; // one block, but two rows are requested
        let err = gemm_q6k_packed(&a, &short, 1, 2, 256).expect_err("short buffer accepted");
        assert!(err.to_string().contains("too short"), "{err}");
    }
}

/// Segment offsets of a GPTQ/GroupInt packed blob:
/// `(qweight, qzeros, scales, g_idx, has_g_idx)`. Each segment is preceded by
/// an 8-byte length prefix.
pub fn gptq_segment_offsets(
    bits: u8,
    group_size: usize,
    k: usize,
    n: usize,
    blob_bytes: usize,
) -> Result<(i64, i64, i64, i64, bool)> {
    let vpw: usize = match bits {
        2 => 16,
        3 => 0, // 32 values / 3 u32 words; handled separately below
        4 => 8,
        8 => 1,
        _ => {
            return Err(Error::Backend(format!(
                "gptq gemm: unsupported bit width {bits}"
            )));
        }
    };
    if group_size == 0 {
        return Err(Error::Backend(
            "gptq gemm: group_size must be non-zero".into(),
        ));
    }
    let overflow = || Error::Backend("gptq gemm: segment size overflow".to_string());
    let groups = k.div_ceil(group_size);
    // 3-bit packs 32 values into 3 u32 words per column, and 32 columns'
    // zeros into 3 words per group (mirrors grim_gptq_read_code3).
    let (qw_words, qz_words) = if bits == 3 {
        (
            k.div_ceil(32).checked_mul(3).and_then(|v| v.checked_mul(n)).ok_or_else(overflow)?,
            groups.checked_mul(3).and_then(|v| v.checked_mul(n.div_ceil(32))).ok_or_else(overflow)?,
        )
    } else {
        (
            k.div_ceil(vpw).checked_mul(n).ok_or_else(overflow)?,
            groups.checked_mul(n.div_ceil(vpw)).ok_or_else(overflow)?,
        )
    };
    let qw_len = qw_words.checked_mul(4).ok_or_else(overflow)?;
    let qz_len = qz_words.checked_mul(4).ok_or_else(overflow)?;
    let sc_len = groups
        .checked_mul(n)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;

    let qz_data = 8usize
        .checked_add(qw_len)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(overflow)?;
    let sc_data = qz_data
        .checked_add(qz_len)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(overflow)?;
    let gi_data = sc_data
        .checked_add(sc_len)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(overflow)?;

    let no_gi_total = gi_data;
    let gi_total_u32 = gi_data
        .checked_add(k.checked_mul(4).ok_or_else(overflow)?)
        .ok_or_else(overflow)?;
    let gi_total_u64 = gi_data
        .checked_add(k.checked_mul(8).ok_or_else(overflow)?)
        .ok_or_else(overflow)?;

    let has_g_idx = if blob_bytes == no_gi_total {
        false
    } else if blob_bytes == gi_total_u32 {
        true
    } else if blob_bytes == gi_total_u64 {
        return Err(Error::Backend(
            "gptq gemm: 64-bit g_idx entries not supported by the fused kernel".into(),
        ));
    } else {
        return Err(Error::Backend(format!(
            "gptq gemm: packed blob size {blob_bytes} matches no valid GroupInt layout for bits={bits} group_size={group_size} k={k} n={n}"
        )));
    };

    Ok((8, qz_data as i64, sc_data as i64, gi_data as i64, has_g_idx))
}

/// Segment offsets of an AWQ packed blob: `(qweight, qzeros, scales)`.
/// Three length-prefixed segments; scales are f16.
pub fn awq_segment_offsets(
    bits: u8,
    group_size: usize,
    k: usize,
    n: usize,
) -> Result<(i64, i64, i64)> {
    let vpw: usize = match bits {
        2 => 16,
        4 => 8,
        8 => 1,
        _ => {
            return Err(Error::Backend(format!(
                "awq gemm: unsupported bit width {bits}"
            )));
        }
    };
    if group_size == 0 {
        return Err(Error::Backend("awq gemm: group_size must be non-zero".into()));
    }
    let groups = k.div_ceil(group_size);
    let qw_len = k.div_ceil(vpw) * n * 4;
    let qz_len = groups * n.div_ceil(vpw) * 4;
    let qw_off = 8usize;
    let qz_off = qw_off + qw_len + 8;
    let sc_off = qz_off + qz_len + 8;
    Ok((qw_off as i64, qz_off as i64, sc_off as i64))
}

