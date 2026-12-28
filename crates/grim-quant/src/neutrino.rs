//! Neutrino-2 (`inkling2_loop`) NF3/NF4/NF5 + TCQ1..TCQ2 format metadata and
//! CPU reference helpers.
//!
//! `models/neutrino/neutrino-2-packed.gguf` stores `Inkling2ForCausalLM` weights
//! with Fermion Research's packed normal-float format (`nf_table`, `nf_q3`,
//! `nf_q4`, `nf_rot_sign`, `nf_rot_q`, `nf_tail*`) and trellis-coded MoE
//! experts (`tcq1_row_fp16` .. `tcq2_row_fp16`).

use grim_tensor::error::{Error, Result};

/// Expected element count of the global `nf_table` (`I32 [1347]`) tensor in
/// `neutrino-2-packed.gguf`.
pub const NEUTRINO_NF_TABLE_LEN: usize = 1347;

/// Quantization format tags appearing in `Neutrino-2-ninferall-v4.conversion.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NeutrinoFormat {
    Fp32,
    Fp16,
    Bf16,
    Int8,
    Int32,
    GgufQ8_0,
    Nf3G128Fp16,
    Nf4G128Fp16,
    Nf5G64Fp16,
    Tcq1RowFp16,
    Tcq1_25RowFp16,
    Tcq1_5RowFp16,
    Tcq1_75RowFp16,
    Tcq2RowFp16,
}

impl NeutrinoFormat {
    /// Parse a format string from the Neutrino-2 conversion manifest.
    pub fn from_manifest_name(name: &str) -> Option<Self> {
        match name {
            "fp32" => Some(Self::Fp32),
            "fp16" => Some(Self::Fp16),
            "bf16" => Some(Self::Bf16),
            "int8" => Some(Self::Int8),
            "int32" => Some(Self::Int32),
            "gguf_q8_0" => Some(Self::GgufQ8_0),
            "nf3_g128_fp16" => Some(Self::Nf3G128Fp16),
            "nf4_g128_fp16" => Some(Self::Nf4G128Fp16),
            "nf5_g64_fp16" => Some(Self::Nf5G64Fp16),
            "tcq1_row_fp16" => Some(Self::Tcq1RowFp16),
            "tcq1_25_row_fp16" => Some(Self::Tcq1_25RowFp16),
            "tcq1_5_row_fp16" => Some(Self::Tcq1_5RowFp16),
            "tcq1_75_row_fp16" => Some(Self::Tcq1_75RowFp16),
            "tcq2_row_fp16" => Some(Self::Tcq2RowFp16),
            _ => None,
        }
    }

    /// True for trellis-coded MoE expert formats (`tcq1..tcq2`).
    pub fn is_tcq(self) -> bool {
        matches!(
            self,
            Self::Tcq1RowFp16
                | Self::Tcq1_25RowFp16
                | Self::Tcq1_5RowFp16
                | Self::Tcq1_75RowFp16
                | Self::Tcq2RowFp16
        )
    }

    /// True for NormalFloat group-scaled formats (`nf3/nf4/nf5`).
    pub fn is_nf(self) -> bool {
        matches!(
            self,
            Self::Nf3G128Fp16 | Self::Nf4G128Fp16 | Self::Nf5G64Fp16
        )
    }

    /// Nominal bits per weight for the format.
    pub fn bits_per_weight(self) -> f32 {
        match self {
            Self::Fp32 | Self::Int32 => 32.0,
            Self::Fp16 | Self::Bf16 => 16.0,
            Self::Int8 | Self::GgufQ8_0 => 8.0,
            Self::Nf5G64Fp16 => 5.0,
            Self::Nf4G128Fp16 => 4.0,
            Self::Nf3G128Fp16 => 3.0,
            Self::Tcq2RowFp16 => 2.0,
            Self::Tcq1_75RowFp16 => 1.75,
            Self::Tcq1_5RowFp16 => 1.5,
            Self::Tcq1_25RowFp16 => 1.25,
            Self::Tcq1RowFp16 => 1.0,
        }
    }
}

/// Global centroid lookup table (`nf_table`, `I32 [1347]`, ~5.4 KB — fits in
/// LDS/constant memory on RDNA4 GPUs for GhostRaven on-the-fly dequant).
#[derive(Debug, Clone)]
pub struct NfTable {
    entries: Vec<u32>,
}

impl NfTable {
    /// Parse little-endian `I32` bytes into an [`NfTable`], checking the
    /// expected length (`1347` entries = `5388` bytes).
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        let expect_bytes = NEUTRINO_NF_TABLE_LEN * 4;
        if bytes.len() != expect_bytes {
            return Err(Error::Backend(format!(
                "neutrino nf_table: expected {expect_bytes} bytes ({NEUTRINO_NF_TABLE_LEN} i32), got {}",
                bytes.len()
            )));
        }
        let entries = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn raw(&self, idx: usize) -> Option<u32> {
        self.entries.get(idx).copied()
    }

    /// Interpret the low 16 bits of entry `idx` as an IEEE-754 `f16` centroid
    /// (matches `neutrino-2-packed.gguf`'s `nf_table` storage).
    pub fn centroid_f16(&self, idx: usize) -> Option<f32> {
        self.entries.get(idx).map(|&bits| {
            let h = (bits & 0xFFFF) as u16;
            let sign = ((h >> 15) as u32) << 31;
            let exp = ((h >> 10) & 0x1F) as i32;
            let mant = (h & 0x03FF) as u32;
            let f_bits = if exp == 0 {
                if mant == 0 {
                    sign
                } else {
                    let mut m = mant;
                    let mut e = -14i32;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    sign | (((e + 127) as u32) << 23) | ((m & 0x03FF) << 13)
                }
            } else if exp == 31 {
                sign | (0xFF << 23) | (mant << 13)
            } else {
                sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
            };
            f32::from_bits(f_bits)
        })
    }

    /// Interpret the entry at `idx` as an IEEE-754 f32 centroid bit pattern.
    pub fn centroid_f32(&self, idx: usize) -> Option<f32> {
        self.entries.get(idx).map(|&bits| f32::from_bits(bits))
    }

    /// Decode a single NormalFloat centroid for `bits` in `3..=5` and `code` in `0..(1<<bits)`
    /// from the canonical 1347-entry Neutrino-2 `nf_table` (`64 + 256 + 1024 + 3`):
    /// - `[0..64)`: NF3 centroid pairs (`i8` in byte 0 & byte 1), factor at `[1344]` (`f32`)
    /// - `[64..320)`: NF4 centroid pairs, factor at `[1345]` (`f32`)
    /// - `[320..1344)`: NF5 centroid pairs, factor at `[1346]` (`f32`)
    pub fn centroid_nf(&self, bits: u32, code: usize) -> Option<f32> {
        if self.entries.len() < 1347 {
            return self.centroid_f16(code % self.entries.len().max(1));
        }
        let (base, factor_idx) = match bits {
            3 => (0usize, 1344usize),
            4 => (64usize, 1345usize),
            5 => (320usize, 1346usize),
            _ => return None,
        };
        let w = *self.entries.get(base + code)?;
        let q = (w & 0xFF) as u8 as i8 as f32;
        let factor = f32::from_bits(*self.entries.get(factor_idx)?);
        Some(q * factor)
    }
}

/// Per-expert `(word_offset, rate_bits)` entry from `tb_index` / `nf_tail_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TbIndexEntry {
    pub word_offset: usize,
    pub bits: u32,
}

/// Parse little-endian `I32 [2, count]` bytes from `tb_index` or `nf_tail_index`.
pub fn parse_tb_index(bytes: &[u8]) -> Result<Vec<TbIndexEntry>> {
    if bytes.len() % 8 != 0 {
        return Err(Error::Backend(format!(
            "parse_tb_index: byte length {} is not a multiple of 8",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for pair in bytes.chunks_exact(8) {
        let off = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]) as usize;
        let bits = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
        out.push(TbIndexEntry {
            word_offset: off,
            bits,
        });
    }
    Ok(out)
}

/// Apply the transposed block-orthogonal rotation matrix `rot_q^T` (`[q_dim, q_dim]`
/// row-major) across `row` viewed as `[q_dim, h_dim]` (`(Q^T ⊗ I_{h_dim})`, matching
/// right-multiplication of a row vector by `R^T = (Q ⊗ H) diag(s)`).
pub fn apply_nf_rot_q(row: &mut [f32], rot_q: &[f32], q_dim: usize) -> Result<()> {
    if q_dim == 0 || rot_q.len() != q_dim * q_dim {
        return Err(Error::Backend(format!(
            "apply_nf_rot_q: expected rot_q len {} for q_dim={q_dim}, got {}",
            q_dim * q_dim,
            rot_q.len()
        )));
    }
    if row.len() % q_dim != 0 {
        return Err(Error::Backend(format!(
            "apply_nf_rot_q: row len {} is not divisible by q_dim={q_dim}",
            row.len()
        )));
    }
    let h_dim = row.len() / q_dim;
    let mut tmp = vec![0.0f32; q_dim];
    for j in 0..h_dim {
        for r in 0..q_dim {
            let mut acc = 0.0f32;
            for c in 0..q_dim {
                acc += rot_q[c * q_dim + r] * row[c * h_dim + j];
            }
            tmp[r] = acc;
        }
        for r in 0..q_dim {
            row[r * h_dim + j] = tmp[r];
        }
    }
    Ok(())
}

/// Number of weights in one Neutrino-2 trellis tile (`144` steps × `4` weights).
pub const NEUTRINO_TILE_WEIGHTS: usize = 576;

/// Number of steps in one Neutrino-2 trellis tile.
pub const NEUTRINO_TILE_STEPS: usize = 144;

/// Number of 32-bit words per trellis tile for rate `r in 4..=8`.
/// Odd rates repeat their last 16 bits in front (`18, 23, 27, 32, 36`).
pub fn trellis_words_per_tile(rate: u32) -> Option<usize> {
    match rate {
        4 => Some(18),
        5 => Some(23),
        6 => Some(27),
        7 => Some(32),
        8 => Some(36),
        _ => None,
    }
}

/// Exact 16-bit state scramble for Neutrino-2 trellis-coded experts.
#[inline]
pub fn trellis_scramble(state: u16) -> u16 {
    let mut m = state;
    m ^= m >> 8;
    m = m.wrapping_mul(0x88B5);
    m ^= m >> 7;
    m = m.wrapping_mul(0xDB2D);
    m ^= m >> 9;
    m
}

/// Decode one 16-bit trellis state into 4 weights using `exp_lut_i8`
/// (`[1024, 4]` signed bytes). `scale` should already include `/ 36.0` when
/// coming from `tb_scale`.
#[inline]
pub fn trellis_decode_step(state: u16, lut_i8: &[[i8; 4]; 1024], scale: f32) -> [f32; 4] {
    let m = trellis_scramble(state);
    let entry = lut_i8[(m & 0x03FF) as usize];
    let rot = ((m >> 14) & 0x03) as usize;
    let signs = (m >> 10) & 0x0F;
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let raw = entry[(i + rot) & 3] as f32;
        let signed = if ((signs >> i) & 1) != 0 { -raw } else { raw };
        out[i] = signed * scale;
    }
    out
}

/// Read the 16-bit circular bit window ending at bit `end_bit` (exclusive,
/// MSB-first) from `bits` (`total_bits = 144 * rate`).
#[inline]
fn read_circular_u16_msb(tile_bytes: &[u8], total_bits: usize, end_bit: usize) -> u16 {
    let mut state = 0u16;
    for k in 0..16 {
        let pos = (end_bit + total_bits - 16 + k) % total_bits;
        let byte = tile_bytes[pos >> 3];
        let bit = (byte >> (7 - (pos & 7))) & 1;
        state = (state << 1) | (bit as u16);
    }
    state
}

/// Decode one circular MSB-first trellis tile (`18 * rate` bytes) into `576`
/// rotated-space weights.
pub fn decode_trellis_tile(
    tile_bytes: &[u8],
    rate: u32,
    lut_i8: &[[i8; 4]; 1024],
    scale: f32,
    out: &mut [f32; NEUTRINO_TILE_WEIGHTS],
) -> Result<()> {
    if !(4..=8).contains(&rate) {
        return Err(Error::Backend(format!(
            "decode_trellis_tile: unsupported rate {rate} (expected 4..=8)"
        )));
    }
    if !scale.is_finite() {
        return Err(Error::Backend("decode_trellis_tile: non-finite scale".into()));
    }
    let need_bytes = (18 * rate) as usize;
    if tile_bytes.len() < need_bytes {
        return Err(Error::Backend(format!(
            "decode_trellis_tile: expected at least {need_bytes} bytes for rate {rate}, got {}",
            tile_bytes.len()
        )));
    }
    let total_bits = NEUTRINO_TILE_STEPS * rate as usize;
    for t in 0..NEUTRINO_TILE_STEPS {
        let end_bit = (t + 1) * rate as usize;
        let state = read_circular_u16_msb(tile_bytes, total_bits, end_bit);
        let vals = trellis_decode_step(state, lut_i8, scale);
        out[t * 4..(t + 1) * 4].copy_from_slice(&vals);
    }
    Ok(())
}

/// Parse a `trellis_codebook` (`I32 [1024]`) tensor into `[[i8; 4]; 1024]`.
pub fn parse_trellis_codebook(bytes: &[u8]) -> Result<Vec<[i8; 4]>> {
    if bytes.len() != 1024 * 4 {
        return Err(Error::Backend(format!(
            "parse_trellis_codebook: expected 4096 bytes (1024 i32), got {}",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| [c[0] as i8, c[1] as i8, c[2] as i8, c[3] as i8])
        .collect())
}

/// Un-rotate a row stored in Neutrino-2 rotated space (`W * R` where
/// `R = diag(s) * (Q^T ⊗ H)`). Applies `Q`, normalized Sylvester-Hadamard `H`
/// in chunks of `h_dim = row.len() / q_dim`, and per-element sign flip `s`.
pub fn unrotate_row(row: &mut [f32], rot_sign: &[f32], rot_q: &[f32], q_dim: usize) -> Result<()> {
    if row.len() != rot_sign.len() {
        return Err(Error::Backend(format!(
            "unrotate_row: row len {} != rot_sign len {}",
            row.len(),
            rot_sign.len()
        )));
    }
    if q_dim == 0 || row.len() % q_dim != 0 {
        return Err(Error::Backend(format!(
            "unrotate_row: row len {} not divisible by q_dim={q_dim}",
            row.len()
        )));
    }
    let h_dim = row.len() / q_dim;
    if !h_dim.is_power_of_two() {
        return Err(Error::Backend(format!(
            "unrotate_row: h_dim={h_dim} (row_len/q_dim) must be a power of two"
        )));
    }
    apply_nf_rot_q(row, rot_q, q_dim)?;
    for chunk in row.chunks_exact_mut(h_dim) {
        crate::hadamard::fwht_f32(chunk);
    }
    apply_nf_rot_sign(row, rot_sign)?;
    Ok(())
}

/// Extract a single tile's raw `18 * rate` MSB-first bytes from the 32-row
/// interleaved GPU `tb_data` word layout.
///
/// For odd rates (`5`, `7`), the first word repeats the last 16 bits in front
/// (`words_per_tile = 18, 23, 27, 32, 36`).
pub fn extract_interleaved_tb_tile_bytes(
    tb_data: &[u32],
    expert_word_offset: usize,
    rate: u32,
    row_in_expert: usize,
    tile_in_row: usize,
    tiles_per_row: usize,
    out_bytes: &mut Vec<u8>,
) -> Result<()> {
    let wpt = trellis_words_per_tile(rate)
        .ok_or_else(|| Error::Backend(format!("unsupported trellis rate {rate}")))?;
    let row_group = row_in_expert / 32;
    let row_in_group = row_in_expert % 32;
    let group_stride_words = 32 * tiles_per_row * wpt;
    let tile_group_base = expert_word_offset + row_group * group_stride_words;
    let need_bytes = (18 * rate) as usize;
    out_bytes.clear();
    out_bytes.reserve(need_bytes);
    let is_odd = (rate & 1) != 0;
    for w in 0..wpt {
        let word_idx = tile_group_base + (tile_in_row * wpt + w) * 32 + row_in_group;
        let word = *tb_data.get(word_idx).ok_or_else(|| {
            Error::Backend(format!(
                "extract_interleaved_tb_tile_bytes: word_idx {word_idx} out of bounds (len={})",
                tb_data.len()
            ))
        })?;
        let be = word.to_be_bytes();
        if is_odd && w == 0 {
            out_bytes.extend_from_slice(&be[2..4]);
        } else {
            out_bytes.extend_from_slice(&be);
        }
    }
    out_bytes.truncate(need_bytes);
    Ok(())
}

/// Decode one expert's `[rows, cols]` matrix from 32-row interleaved `tb_data`
/// into rotated-space `f32` values (`cols` must be a multiple of `576`).
pub fn decode_tb_expert_rows(
    tb_data: &[u32],
    entry: TbIndexEntry,
    row_scales: &[f32],
    lut_i8: &[[i8; 4]; 1024],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<()> {
    if cols % NEUTRINO_TILE_WEIGHTS != 0 {
        return Err(Error::Backend(format!(
            "decode_tb_expert_rows: cols={cols} must be a multiple of {NEUTRINO_TILE_WEIGHTS}"
        )));
    }
    let need = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::Backend("decode_tb_expert_rows: size overflow".into()))?;
    if out.len() < need {
        return Err(Error::Backend(format!(
            "decode_tb_expert_rows: out len {} < need {need}",
            out.len()
        )));
    }
    if row_scales.len() < rows {
        return Err(Error::Backend(format!(
            "decode_tb_expert_rows: row_scales len {} < rows {rows}",
            row_scales.len()
        )));
    }
    let tiles_per_row = cols / NEUTRINO_TILE_WEIGHTS;
    let mut tile_bytes = Vec::with_capacity((18 * entry.bits) as usize);
    let mut tile_out = [0.0f32; NEUTRINO_TILE_WEIGHTS];
    for r in 0..rows {
        let sc = row_scales[r];
        for t in 0..tiles_per_row {
            extract_interleaved_tb_tile_bytes(
                tb_data,
                entry.word_offset,
                entry.bits,
                r,
                t,
                tiles_per_row,
                &mut tile_bytes,
            )?;
            decode_trellis_tile(&tile_bytes, entry.bits, lut_i8, sc, &mut tile_out)?;
            let dst_off = r * cols + t * NEUTRINO_TILE_WEIGHTS;
            out[dst_off..dst_off + NEUTRINO_TILE_WEIGHTS].copy_from_slice(&tile_out);
        }
    }
    Ok(())
}

/// Decode one 32-row × `group` column block of `nf_data` (`I32 [16 + group * bits]`)
/// into `f32` values using `nf_table` centroids (`16` f16-pair scale words followed
/// by 32-row interleaved packed code words, `bits` in `3..=5`).
pub fn decode_nf_data_block(
    words: &[u32],
    nf_table: &NfTable,
    group: usize,
    bits: u32,
    out: &mut [f32],
) -> Result<()> {
    if !(3..=5).contains(&bits) {
        return Err(Error::Backend(format!(
            "decode_nf_data_block: unsupported bits={bits} (expected 3..=5)"
        )));
    }
    let words_per_32 = bits as usize;
    let groups_of_32 = group / 32;
    let need_words = 16 + groups_of_32 * words_per_32 * 32;
    if words.len() < need_words {
        return Err(Error::Backend(format!(
            "decode_nf_data_block: need {need_words} words, got {}",
            words.len()
        )));
    }
    let need_out = 32usize
        .checked_mul(group)
        .ok_or_else(|| Error::Backend("decode_nf_data_block: size overflow".into()))?;
    if out.len() < need_out {
        return Err(Error::Backend(format!(
            "decode_nf_data_block: out len {} < need {need_out}",
            out.len()
        )));
    }
    // First 16 u32 words hold 32 f16 scales (2 per word, low then high).
    let f16_to_f32 = |h: u16| -> f32 {
        let sign = ((h >> 15) as u32) << 31;
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = (h & 0x03FF) as u32;
        let fb = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = -14i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (((e + 127) as u32) << 23) | ((m & 0x03FF) << 13)
            }
        } else if exp == 31 {
            sign | (0xFF << 23) | (mant << 13)
        } else {
            sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
        };
        f32::from_bits(fb)
    };
    let mut scales = [0.0f32; 32];
    for i in 0..16 {
        let w = words[i];
        scales[i * 2] = f16_to_f32((w & 0xFFFF) as u16);
        scales[i * 2 + 1] = f16_to_f32((w >> 16) as u16);
    }
    let mask = (1u32 << bits) - 1;
    let codes_base = 16usize;
    for r in 0..32 {
        let sc = scales[r];
        for g32 in 0..groups_of_32 {
            let mut bit_acc = 0u64;
            let mut bit_cnt = 0u32;
            let mut w_pos = 0usize;
            for c in 0..32 {
                while bit_cnt < bits && w_pos < words_per_32 {
                    let wi = codes_base + (g32 * words_per_32 + w_pos) * 32 + r;
                    bit_acc |= (words[wi] as u64) << bit_cnt;
                    bit_cnt += 32;
                    w_pos += 1;
                }
                let code = (bit_acc & mask as u64) as usize;
                bit_acc >>= bits;
                bit_cnt = bit_cnt.saturating_sub(bits);
                let centroid = nf_table.centroid_nf(bits, code).unwrap_or(0.0);
                out[r * group + g32 * 32 + c] = centroid * sc;
            }
        }
    }
    Ok(())
}

/// Returns true if a GGUF tensor-name list belongs to a Neutrino-2 packed
/// checkpoint (`nf_table` plus at least one `nf_q3`/`nf_q4` tensor).
pub fn is_neutrino_packed_gguf<'a>(tensor_names: impl IntoIterator<Item = &'a str>) -> bool {
    let mut has_table = false;
    let mut has_nf = false;
    for name in tensor_names {
        if name == "nf_table" {
            has_table = true;
        } else if name.ends_with(".nf_q4")
            || name.ends_with(".nf_q3")
            || name.ends_with(".nf_data")
            || name.ends_with(".tb_data")
        {
            has_nf = true;
        }
        if has_table && has_nf {
            return true;
        }
    }
    false
}

/// Unpack a group of 4-bit codes from packed `u32` words (8 nibbles per word,
/// little-endian) and scale by `scale` using a 16-entry centroid slice.
pub fn decode_nf4_group(words: &[u32], codebook16: &[f32; 16], scale: f32, out: &mut [f32]) -> Result<()> {
    if !scale.is_finite() {
        return Err(Error::Backend("decode_nf4_group: non-finite scale".into()));
    }
    let need = words
        .len()
        .checked_mul(8)
        .ok_or_else(|| Error::Backend("decode_nf4_group: length overflow".into()))?;
    if out.len() < need {
        return Err(Error::Backend(format!(
            "decode_nf4_group: output buffer too small (need {need}, got {})",
            out.len()
        )));
    }
    for (wi, &word) in words.iter().enumerate() {
        for nib in 0..8 {
            let code = ((word >> (nib * 4)) & 0x0F) as usize;
            out[wi * 8 + nib] = codebook16[code] * scale;
        }
    }
    Ok(())
}

/// Unpack a group of 3-bit codes from packed `u32` words (10 codes per 32-bit
/// word; top 2 bits ignored) and scale by `scale` using an 8-entry centroid slice.
pub fn decode_nf3_group(words: &[u32], codebook8: &[f32; 8], scale: f32, out: &mut [f32]) -> Result<()> {
    if !scale.is_finite() {
        return Err(Error::Backend("decode_nf3_group: non-finite scale".into()));
    }
    let need = words
        .len()
        .checked_mul(10)
        .ok_or_else(|| Error::Backend("decode_nf3_group: length overflow".into()))?;
    if out.len() < need {
        return Err(Error::Backend(format!(
            "decode_nf3_group: output buffer too small (need {need}, got {})",
            out.len()
        )));
    }
    for (wi, &word) in words.iter().enumerate() {
        for k in 0..10 {
            let code = ((word >> (k * 3)) & 0x07) as usize;
            out[wi * 10 + k] = codebook8[code] * scale;
        }
    }
    Ok(())
}

/// Apply the per-element sign flip (`rot_sign`) to a row in place.
pub fn apply_nf_rot_sign(row: &mut [f32], rot_sign: &[f32]) -> Result<()> {
    if row.len() != rot_sign.len() {
        return Err(Error::Backend(format!(
            "apply_nf_rot_sign: length mismatch (row={}, rot_sign={})",
            row.len(),
            rot_sign.len()
        )));
    }
    for (v, &s) in row.iter_mut().zip(rot_sign.iter()) {
        *v *= s;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_formats_roundtrip() {
        assert_eq!(
            NeutrinoFormat::from_manifest_name("nf4_g128_fp16"),
            Some(NeutrinoFormat::Nf4G128Fp16)
        );
        assert!(NeutrinoFormat::Nf4G128Fp16.is_nf());
        assert!(!NeutrinoFormat::Nf4G128Fp16.is_tcq());
        assert_eq!(
            NeutrinoFormat::from_manifest_name("tcq1_25_row_fp16"),
            Some(NeutrinoFormat::Tcq1_25RowFp16)
        );
        assert!(NeutrinoFormat::Tcq1_25RowFp16.is_tcq());
        assert!((NeutrinoFormat::Tcq1_25RowFp16.bits_per_weight() - 1.25).abs() < 1e-6);
        assert_eq!(NeutrinoFormat::from_manifest_name("unknown_fmt"), None);
    }

    #[test]
    fn nf_table_parses_exact_len_and_rejects_wrong_len() {
        let mut bytes = Vec::with_capacity(NEUTRINO_NF_TABLE_LEN * 4);
        for i in 0..NEUTRINO_NF_TABLE_LEN {
            bytes.extend_from_slice(&(i as f32).to_bits().to_le_bytes());
        }
        let tbl = NfTable::from_le_bytes(&bytes).expect("valid nf_table");
        assert_eq!(tbl.len(), NEUTRINO_NF_TABLE_LEN);
        assert_eq!(tbl.centroid_f32(42), Some(42.0));
        assert!(NfTable::from_le_bytes(&bytes[..bytes.len() - 4]).is_err());
    }

    #[test]
    fn detects_neutrino_packed_gguf() {
        assert!(is_neutrino_packed_gguf(["nf_table", "output.nf_q4", "token_embd.weight"]));
        assert!(is_neutrino_packed_gguf(["nf_table", "output.nf_q3"]));
        assert!(!is_neutrino_packed_gguf(["token_embd.weight", "output.weight"]));
        assert!(!is_neutrino_packed_gguf(["nf_table"]));
    }

    #[test]
    fn decode_nf4_and_nf3_groups_and_rot_sign() {
        let cb16: [f32; 16] = std::array::from_fn(|i| i as f32 - 7.5);
        let word4: u32 = 0x7654_3210;
        let mut out4 = [0.0f32; 8];
        decode_nf4_group(&[word4], &cb16, 2.0, &mut out4).expect("nf4 decode");
        for i in 0..8 {
            assert!((out4[i] - cb16[i] * 2.0).abs() < 1e-6);
        }

        let cb8: [f32; 8] = std::array::from_fn(|i| i as f32 - 3.5);
        let mut word3: u32 = 0;
        for k in 0..10 {
            word3 |= ((k % 8) as u32) << (k * 3);
        }
        let mut out3 = [0.0f32; 10];
        decode_nf3_group(&[word3], &cb8, 0.5, &mut out3).expect("nf3 decode");
        for k in 0..10 {
            assert!((out3[k] - cb8[k % 8] * 0.5).abs() < 1e-6);
        }

        let signs = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let mut row = out4;
        let orig_norm: f32 = row.iter().map(|v| v * v).sum();
        apply_nf_rot_sign(&mut row, &signs).expect("rot sign");
        let new_norm: f32 = row.iter().map(|v| v * v).sum();
        assert!((orig_norm - new_norm).abs() < 1e-4);
    }

    #[test]
    fn error_paths_and_extended_detection() {
        assert!(is_neutrino_packed_gguf(["nf_table", "blk.0.attn_q.nf_data"]));
        assert!(is_neutrino_packed_gguf(["nf_table", "blk.0.ffn_down_exps.tb_data"]));
        assert!(!is_neutrino_packed_gguf(["output.nf_q4", "output.nf_q3"]));

        let too_long = vec![0u8; (NEUTRINO_NF_TABLE_LEN + 1) * 4];
        assert!(NfTable::from_le_bytes(&too_long).is_err());

        let cb16 = [0.0f32; 16];
        let mut small4 = [0.0f32; 7];
        assert!(decode_nf4_group(&[0], &cb16, 1.0, &mut small4).is_err());
        let mut ok4 = [0.0f32; 8];
        assert!(decode_nf4_group(&[0], &cb16, f32::NAN, &mut ok4).is_err());

        let cb8 = [0.0f32; 8];
        let mut small3 = [0.0f32; 9];
        assert!(decode_nf3_group(&[0], &cb8, 1.0, &mut small3).is_err());
        let mut ok3 = [0.0f32; 10];
        assert!(decode_nf3_group(&[0], &cb8, f32::INFINITY, &mut ok3).is_err());

        let mut row = [1.0f32; 4];
        assert!(apply_nf_rot_sign(&mut row, &[1.0, -1.0]).is_err());

        // Real fp16 table entry from neutrino-2-packed.gguf: 43176 (0xA8A8)
        let mut tbl_bytes = vec![0u8; NEUTRINO_NF_TABLE_LEN * 4];
        tbl_bytes[0..4].copy_from_slice(&43176u32.to_le_bytes());
        let tbl = NfTable::from_le_bytes(&tbl_bytes).expect("valid");
        let c0 = tbl.centroid_f16(0).expect("f16 centroid");
        assert!(c0.is_finite() && c0 < 0.0, "expected finite negative f16, got {c0}");

        // tb_index parsing
        let mut idx_bytes = Vec::new();
        for (o, b) in [(0u32, 4u32), (165888u32, 6u32)] {
            idx_bytes.extend_from_slice(&o.to_le_bytes());
            idx_bytes.extend_from_slice(&b.to_le_bytes());
        }
        let entries = parse_tb_index(&idx_bytes).expect("tb_index");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0], TbIndexEntry { word_offset: 0, bits: 4 });
        assert_eq!(entries[1], TbIndexEntry { word_offset: 165888, bits: 6 });

        // apply_nf_rot_q applies Q^T across 3 blocks of h_dim=2:
        // Q = [[0,1,0],[-1,0,0],[0,0,1]] -> Q^T = [[0,-1,0],[1,0,0],[0,0,1]]
        // blocks [1,2], [3,4], [5,6] -> [-3,-4], [1,2], [5,6]
        let q3 = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let mut r6 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        apply_nf_rot_q(&mut r6, &q3, 3).expect("rot_q");
        assert!((r6[0] + 3.0).abs() < 1e-6);
        assert!((r6[1] + 4.0).abs() < 1e-6);
        assert!((r6[2] - 1.0).abs() < 1e-6);
        assert!((r6[3] - 2.0).abs() < 1e-6);
        assert!((r6[4] - 5.0).abs() < 1e-6);
        assert!((r6[5] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn trellis_words_scramble_and_tile_decode() {
        assert_eq!(trellis_words_per_tile(4), Some(18));
        assert_eq!(trellis_words_per_tile(5), Some(23));
        assert_eq!(trellis_words_per_tile(6), Some(27));
        assert_eq!(trellis_words_per_tile(7), Some(32));
        assert_eq!(trellis_words_per_tile(8), Some(36));
        assert_eq!(trellis_words_per_tile(3), None);

        // Exact scramble sanity check (non-identity, deterministic 16-bit mix)
        let s0 = trellis_scramble(0);
        assert_eq!(s0, 0);
        let s1 = trellis_scramble(1);
        assert_ne!(s1, 1);

        // Parse 1024-entry codebook and decode a rate-4 tile
        let mut cb_bytes = vec![0u8; 4096];
        for i in 0..1024 {
            cb_bytes[i * 4] = 10;
            cb_bytes[i * 4 + 1] = (-10i8) as u8;
            cb_bytes[i * 4 + 2] = 20;
            cb_bytes[i * 4 + 3] = (-20i8) as u8;
        }
        let cb_vec = parse_trellis_codebook(&cb_bytes).expect("codebook");
        let cb_arr: &[[i8; 4]; 1024] = cb_vec.as_slice().try_into().unwrap();
        let tile = vec![0xA5u8; 18 * 4];
        let mut out = [0.0f32; NEUTRINO_TILE_WEIGHTS];
        decode_trellis_tile(&tile, 4, cb_arr, 1.0 / 36.0, &mut out).expect("decode tile");
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
        assert!(decode_trellis_tile(&tile, 9, cb_arr, 1.0, &mut out).is_err());

        // unrotate_row preserves norm for orthogonal Q + normalized Hadamard + ±1 signs
        let mut ur = [1.0, -2.0, 3.0, -4.0, 0.5, -1.5, 2.5, -0.5];
        let signs = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0];
        let q2 = [1.0, 0.0, 0.0, 1.0];
        let n0: f32 = ur.iter().map(|v| v * v).sum();
        unrotate_row(&mut ur, &signs, &q2, 2).expect("unrotate_row");
        let n1: f32 = ur.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-3, "norm drifted: {n0} vs {n1}");

        // decode_tb_expert_rows over 32-row interleaved rate-4 buffer (1 tile/row)
        let tb_data = vec![0x1234_5678u32; 32 * 18];
        let scales = vec![1.0f32 / 36.0; 2];
        let mut mat = vec![0.0f32; 2 * NEUTRINO_TILE_WEIGHTS];
        decode_tb_expert_rows(
            &tb_data,
            TbIndexEntry { word_offset: 0, bits: 4 },
            &scales,
            cb_arr,
            2,
            NEUTRINO_TILE_WEIGHTS,
            &mut mat,
        )
        .expect("decode_tb_expert_rows");
        assert!(mat.iter().all(|v| v.is_finite()));
        assert_eq!(&mat[..NEUTRINO_TILE_WEIGHTS], &mat[NEUTRINO_TILE_WEIGHTS..]);

        // decode_nf_data_block (32 rows x 32 cols, 4-bit = 16 + 4*32 = 144 words)
        let mut nf_words = vec![0u32; 16 + 4 * 32];
        for i in 0..16 {
            // f16 1.0 = 0x3C00
            nf_words[i] = 0x3C00_3C00;
        }
        let mut tbl_bytes = vec![0u8; NEUTRINO_NF_TABLE_LEN * 4];
        // NF4 entry 0 lives at index 64 (low byte = signed i8 = 100), factor at index 1345 = 0.01f32 -> 1.0
        tbl_bytes[64 * 4..64 * 4 + 4].copy_from_slice(&100u32.to_le_bytes());
        tbl_bytes[1345 * 4..1345 * 4 + 4].copy_from_slice(&0.01f32.to_le_bytes());
        let tbl = NfTable::from_le_bytes(&tbl_bytes).expect("nf_table");
        let mut nf_out = vec![0.0f32; 32 * 32];
        decode_nf_data_block(&nf_words, &tbl, 32, 4, &mut nf_out).expect("nf_data block");
        assert!(nf_out.iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(decode_nf_data_block(&nf_words, &tbl, 32, 6, &mut nf_out).is_err());
    }
}
