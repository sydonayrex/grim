//! Host reference for the decode-time KV arena: block layouts, per-token
//! sizing, and the logical-to-physical page table.
//!
//! The device arenas (`Qwen38DevKvArena`, the paged attention paths) store K/V
//! in packed blocks. This module is the CPU twin: it mirrors the device block
//! layouts exactly so the sizing math and the page-table gather can be tested
//! without a GPU, and so there is one definition of "how many bytes does a KV
//! token cost" instead of a formula copied at every allocation site.
//!
//! Two layouts are modelled:
//!
//! * [`KvArenaFormat::DenseF32`] - plain `[rows, num_kv_heads * head_dim]` f32
//!   K and V.
//! * [`KvArenaFormat::K8V4`] - key rows as q8_0 blocks
//!   `[f16 d][f16 pad][32 x i8]` (36 B per 32 elements), value rows as q4_1
//!   blocks `[f16 d][f16 m][16 packed nibbles]` (20 B per 32 elements). The
//!   layout is the one `grim_kv_append_q81` / `grim_kv_append_q41` write and
//!   `grim_qkv_attention_dev_k8v4_gqa_splitk` reads.
//!
//! The quantizers here are the arena's round-to-nearest-even device semantics
//! (`__float2int_rn`, `__float2half`), not the spill compressor's
//! (`grim-kvquant`), which is a different, host-only pipeline.

use grim_core::error::{Error, Result};

/// Elements per packed KV block (one quantized block covers 32 values).
pub const KVQ_HEAD_BLOCK: usize = 32;

/// Bytes of one K8 key block: `[f16 d][f16 pad][32 x i8]`.
pub const K8_BLOCK_BYTES: usize = 36;

/// Bytes of one V4 value block: `[f16 d][f16 m][16 packed nibbles]`.
pub const V4_BLOCK_BYTES: usize = 20;

/// The KV arena layouts the decode paths can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvArenaFormat {
    /// Dense f32 K and V rows.
    DenseF32,
    /// Asymmetric K8 (q8_0 keys) / V4 (q4_1 values).
    K8V4,
    /// Symmetric K4/V4 (20 B K + 20 B V per 32 elements).
    Kv4,
}

impl KvArenaFormat {
    /// The arena layout for a head geometry.
    ///
    /// K8V4 is only defined for the 256-wide head the split-K kernel is
    /// specialised for (`constexpr int HD = 256`); every other width stays
    /// dense. `dense_f32_override` is the debug escape hatch
    /// (`GRIM_QSA_KV_F32=1`) that forces the dense layout at 256 too.
    pub fn for_head_dim(head_dim: usize, dense_f32_override: bool) -> Self {
        if head_dim == 256 && !dense_f32_override {
            Self::K8V4
        } else {
            Self::DenseF32
        }
    }

    /// Whether this is the packed K8V4 layout.
    pub fn is_k8v4(self) -> bool {
        matches!(self, Self::K8V4)
    }

    /// Resolve the canonical KV arena format from `GRIM_KV_ARENA`.
    pub fn from_env() -> Option<Self> {
        match std::env::var("GRIM_KV_ARENA").ok().as_deref() {
            Some("k8v4" | "K8V4") => Some(Self::K8V4),
            Some("kv4" | "KV4") => Some(Self::Kv4),
            Some("f32" | "F32") => Some(Self::DenseF32),
            _ => None,
        }
    }

    /// Bytes of one K and one V block (32 elements each) in this layout.
    pub fn block_bytes(self) -> (usize, usize) {
        match self {
            Self::DenseF32 => (
                KVQ_HEAD_BLOCK * std::mem::size_of::<f32>(),
                KVQ_HEAD_BLOCK * std::mem::size_of::<f32>(),
            ),
            Self::K8V4 => (K8_BLOCK_BYTES, V4_BLOCK_BYTES),
            Self::Kv4 => (V4_BLOCK_BYTES, V4_BLOCK_BYTES),
        }
    }

    /// Bytes of one K row and one V row: `[num_kv_heads * head_dim]` f32
    /// values.
    pub fn row_bytes(self, num_kv_heads: usize, head_dim: usize) -> (usize, usize) {
        match self {
            Self::DenseF32 => {
                let row = num_kv_heads * head_dim * std::mem::size_of::<f32>();
                (row, row)
            }
            Self::K8V4 => {
                let blocks = num_kv_heads * (head_dim / KVQ_HEAD_BLOCK);
                (blocks * K8_BLOCK_BYTES, blocks * V4_BLOCK_BYTES)
            }
            Self::Kv4 => {
                let blocks = num_kv_heads * (head_dim / KVQ_HEAD_BLOCK);
                (blocks * V4_BLOCK_BYTES, blocks * V4_BLOCK_BYTES)
            }
        }
    }

    /// Total KV bytes one token costs (K row + V row).
    pub fn bytes_per_token(self, num_kv_heads: usize, head_dim: usize) -> usize {
        let (k, v) = self.row_bytes(num_kv_heads, head_dim);
        k + v
    }
}

/// What one arena allocation actually holds, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaAllocation {
    /// Key arena bytes (`cap` rows).
    pub k_bytes: usize,
    /// Value arena bytes (`cap` rows).
    pub v_bytes: usize,
    /// Dense f32 mirror bytes. `[1, 1]` dummies when the mirror is not kept
    /// (the packed layout is the only maintained store), `[cap, row_dim]`
    /// pairs when it is (dense layout, or the `GRIM_QSA_KV_F32` debug path).
    pub dense_mirror_bytes: usize,
}

impl ArenaAllocation {
    /// Sum of every arena buffer.
    pub fn total_bytes(&self) -> usize {
        self.k_bytes + self.v_bytes + self.dense_mirror_bytes
    }
}

/// Plan one arena allocation for `cap` rows of `[num_kv_heads * head_dim]`.
///
/// `keep_dense_mirror` selects whether the f32 mirror is a real `[cap,
/// row_dim]` pair or the `[1, 1]` dummy the packed layout keeps for call sites
/// that still hand `arena.k`/`arena.v` to an f32-only kernel.
pub fn plan_arena(
    format: KvArenaFormat,
    cap: usize,
    num_kv_heads: usize,
    head_dim: usize,
    keep_dense_mirror: bool,
) -> ArenaAllocation {
    let row_dim = num_kv_heads * head_dim;
    let (k_row, v_row) = format.row_bytes(num_kv_heads, head_dim);
    match format {
        // The dense layout has no separate mirror: k/v *are* the f32 rows.
        KvArenaFormat::DenseF32 => ArenaAllocation {
            k_bytes: cap * k_row,
            v_bytes: cap * v_row,
            dense_mirror_bytes: 0,
        },
        // The packed layout keeps a 1-row dummy (or the full mirror behind the
        // debug flag) for call sites that still hand `arena.k` to an
        // f32-only kernel.
        KvArenaFormat::K8V4 | KvArenaFormat::Kv4 => {
            let mirror_rows = if keep_dense_mirror { cap } else { 1 };
            ArenaAllocation {
                k_bytes: cap * k_row,
                v_bytes: cap * v_row,
                dense_mirror_bytes: 2 * mirror_rows * row_dim * std::mem::size_of::<f32>(),
            }
        }
    }
}

/// Round an f32 to the nearest f16 bit pattern, ties to even - the semantics
/// of the device `__float2half` the arena kernels store their scales with.
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7F_FFFF;
    if v.is_nan() {
        return sign | 0x7E00;
    }
    if exp >= 0x1F {
        return sign | 0x7C00;
    }
    let sig = mant | 0x80_0000; // 24-bit significand
    if exp <= 0 {
        // f16 subnormal or zero: field value is sig >> (14 - exp).
        if exp < -10 {
            return sign;
        }
        let shift = (14 - exp) as u32;
        let mut m = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        // A carry out of the subnormal field lands exactly on the smallest
        // normal, which the same bit pattern encodes.
        return sign | (m as u16);
    }
    let mut e = exp as u32;
    let mut m = (sig >> 13) & 0x3FF;
    let rem = sig & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    if m == 0x400 {
        m = 0;
        e += 1;
    }
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    sign | ((e as u16) << 10) | (m as u16)
}

/// Decode an f16 bit pattern to f32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    let mag = if exp == 0 {
        (mant as f32) * 2f32.powi(-24)
    } else if exp == 31 {
        f32::from_bits(0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(((exp + 127 - 15) << 23) | (mant << 13))
    };
    if sign != 0 { -mag } else { mag }
}

/// Quantize 32 key values into one K8 arena block, exactly as
/// `grim_kv_append_q81` writes it: `d = max(amax / 127, 1e-30)` stored as f16,
/// codes `round(v / d)` clamped to `[-127, 127]`.
pub fn pack_k8_block(vals: &[f32]) -> [u8; K8_BLOCK_BYTES] {
    assert_eq!(vals.len(), KVQ_HEAD_BLOCK, "K8 block is 32 values");
    let amax = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = if amax / 127.0 > 1e-30 {
        amax / 127.0
    } else {
        1e-30
    };
    let mut out = [0u8; K8_BLOCK_BYTES];
    out[..2].copy_from_slice(&f32_to_f16_rne(d).to_le_bytes());
    // Bytes 2..4 stay zero: the kernel stores a zero f16 sum ("pad").
    for (i, &v) in vals.iter().enumerate() {
        let q = (v / d).round_ties_even().clamp(-127.0, 127.0) as i8;
        out[4 + i] = q as u8;
    }
    out
}

/// Dequantize one K8 arena block: `q * d` with the stored f16 scale.
pub fn unpack_k8_block(block: &[u8]) -> [f32; KVQ_HEAD_BLOCK] {
    assert_eq!(block.len(), K8_BLOCK_BYTES, "K8 block is 36 bytes");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; KVQ_HEAD_BLOCK];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (block[4 + i] as i8) as f32 * d;
    }
    out
}

/// Quantize 32 value values into one V4 arena block, exactly as
/// `grim_kv_append_q41` writes it: affine min/max, `d = (max - min) / 15`,
/// codes `round((v - min) / d)` clamped to `[0, 15]`, low nibble = element
/// `j`, high nibble = element `j + 16`.
pub fn pack_v4_block(vals: &[f32]) -> [u8; V4_BLOCK_BYTES] {
    assert_eq!(vals.len(), KVQ_HEAD_BLOCK, "V4 block is 32 values");
    let vmin = vals.iter().fold(f32::INFINITY, |m, v| m.min(*v));
    let vmax = vals.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let d = (vmax - vmin) / 15.0;
    let inv_d = if d > 1e-30 { 1.0 / d } else { 0.0 };
    let mut codes = [0u8; KVQ_HEAD_BLOCK];
    for (i, &v) in vals.iter().enumerate() {
        codes[i] = ((v - vmin) * inv_d).round_ties_even().clamp(0.0, 15.0) as u8;
    }
    let mut out = [0u8; V4_BLOCK_BYTES];
    out[..2].copy_from_slice(&f32_to_f16_rne(d).to_le_bytes());
    out[2..4].copy_from_slice(&f32_to_f16_rne(vmin).to_le_bytes());
    for j in 0..16 {
        out[4 + j] = codes[j] | (codes[j + 16] << 4);
    }
    out
}

/// Dequantize one V4 arena block: `code * d + min` with the stored f16
/// scale and offset.
pub fn unpack_v4_block(block: &[u8]) -> [f32; KVQ_HEAD_BLOCK] {
    assert_eq!(block.len(), V4_BLOCK_BYTES, "V4 block is 20 bytes");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut out = [0.0f32; KVQ_HEAD_BLOCK];
    for j in 0..16 {
        let b = block[4 + j];
        out[j] = (b & 0x0F) as f32 * d + m;
        out[j + 16] = (b >> 4) as f32 * d + m;
    }
    out
}

/// Pack one full K row (`head_dim * num_kv_heads`, multiple of 32).
pub fn pack_k8_row(row: &[f32]) -> Result<Vec<u8>> {
    if row.len() % KVQ_HEAD_BLOCK != 0 {
        return Err(Error::Shape(format!(
            "pack_k8_row: {}-element row is not a multiple of {KVQ_HEAD_BLOCK}",
            row.len()
        )));
    }
    let mut out = Vec::with_capacity(row.len() / KVQ_HEAD_BLOCK * K8_BLOCK_BYTES);
    for chunk in row.chunks_exact(KVQ_HEAD_BLOCK) {
        out.extend_from_slice(&pack_k8_block(chunk));
    }
    Ok(out)
}

/// Unpack one full K row.
pub fn unpack_k8_row(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % K8_BLOCK_BYTES != 0 {
        return Err(Error::Shape(format!(
            "unpack_k8_row: {} bytes is not a multiple of {K8_BLOCK_BYTES}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / K8_BLOCK_BYTES * KVQ_HEAD_BLOCK);
    for block in bytes.chunks_exact(K8_BLOCK_BYTES) {
        out.extend_from_slice(&unpack_k8_block(block));
    }
    Ok(out)
}

/// Pack one full V row (`head_dim * num_kv_heads`, multiple of 32).
pub fn pack_v4_row(row: &[f32]) -> Result<Vec<u8>> {
    if row.len() % KVQ_HEAD_BLOCK != 0 {
        return Err(Error::Shape(format!(
            "pack_v4_row: {}-element row is not a multiple of {KVQ_HEAD_BLOCK}",
            row.len()
        )));
    }
    let mut out = Vec::with_capacity(row.len() / KVQ_HEAD_BLOCK * V4_BLOCK_BYTES);
    for chunk in row.chunks_exact(KVQ_HEAD_BLOCK) {
        out.extend_from_slice(&pack_v4_block(chunk));
    }
    Ok(out)
}

/// Unpack one full V row.
pub fn unpack_v4_row(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % V4_BLOCK_BYTES != 0 {
        return Err(Error::Shape(format!(
            "unpack_v4_row: {} bytes is not a multiple of {V4_BLOCK_BYTES}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / V4_BLOCK_BYTES * KVQ_HEAD_BLOCK);
    for block in bytes.chunks_exact(V4_BLOCK_BYTES) {
        out.extend_from_slice(&unpack_v4_block(block));
    }
    Ok(out)
}

/// Pack one dense f32 row (little-endian, the dense arena's layout).
pub fn pack_dense_f32_row(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Unpack one dense f32 row.
pub fn unpack_dense_f32_row(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % std::mem::size_of::<f32>() != 0 {
        return Err(Error::Shape(format!(
            "unpack_dense_f32_row: {} bytes is not f32-aligned",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Block-granular logical-to-physical row map, the arena's page table.
///
/// Logical row `r` lives in logical page `r / page_size`; `pages[p]` is the
/// physical page that holds it, so the physical row is
/// `pages[p] * page_size + r % page_size`. This is the same indirection the
/// paged KV pool uses, applied to a flat arena buffer so a gather can be
/// tested without a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPageTable {
    page_size: usize,
    pages: Vec<usize>,
}

impl KvPageTable {
    /// A page table mapping logical page `p` to physical page `p`.
    pub fn identity(rows: usize, page_size: usize) -> Self {
        assert!(page_size > 0, "page_size must be positive");
        Self {
            page_size,
            pages: (0..rows.div_ceil(page_size)).collect(),
        }
    }

    /// A page table with an explicit logical-to-physical page map.
    pub fn from_pages(page_size: usize, pages: Vec<usize>) -> Self {
        assert!(page_size > 0, "page_size must be positive");
        Self { page_size, pages }
    }

    /// Rows per page.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Logical-to-physical page map.
    pub fn pages(&self) -> &[usize] {
        &self.pages
    }

    /// Physical row holding `logical_row`, or `None` past the table.
    pub fn physical_row(&self, logical_row: usize) -> Option<usize> {
        let page = logical_row / self.page_size;
        let phys = *self.pages.get(page)?;
        Some(phys * self.page_size + logical_row % self.page_size)
    }

    /// Reorder the logical pages by `perm`: new logical page `p` maps to the
    /// physical page old logical page `perm[p]` mapped to.
    pub fn permuted(&self, perm: &[usize]) -> Self {
        let pages = perm.iter().map(|&p| self.pages[p]).collect();
        Self {
            page_size: self.page_size,
            pages,
        }
    }

    /// Gather `rows` logical rows of `row_bytes` each out of `arena`, whose
    /// physical rows are laid out contiguously.
    pub fn gather(&self, arena: &[u8], row_bytes: usize, rows: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(rows * row_bytes);
        for r in 0..rows {
            let phys = self.physical_row(r).ok_or_else(|| {
                Error::KvCache(format!("KvPageTable: logical row {r} has no physical page"))
            })?;
            let start = phys * row_bytes;
            let end = start + row_bytes;
            if end > arena.len() {
                return Err(Error::KvCache(format!(
                    "KvPageTable: physical row {phys} (bytes {start}..{end}) is outside a {}-byte arena",
                    arena.len()
                )));
            }
            out.extend_from_slice(&arena[start..end]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4 geometry from the recorded config (`attention.head_count_kv` 2,
    /// `key_length` 256) - the arena O6 measures.
    const QWEN4_N_KV: usize = 2;
    const QWEN4_HEAD_DIM: usize = 256;

    fn lcg_rows(seed: u64, rows: usize, row: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..rows * row)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 33) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Round-trip every supported format: dense is exact; K8V4 is within half
    /// a quantization step, and re-encoding the dequantized row reproduces the
    /// same bytes (the codec is a fixed point, so a permuted page table can
    /// never change the decoded values).
    #[test]
    fn every_supported_kv_format_round_trips() {
        for format in [KvArenaFormat::DenseF32, KvArenaFormat::K8V4] {
            let rows = 3;
            let row_dim = QWEN4_N_KV * QWEN4_HEAD_DIM;
            let k = lcg_rows(1, rows, row_dim);
            let v = lcg_rows(2, rows, row_dim);
            for r in 0..rows {
                let kr = &k[r * row_dim..(r + 1) * row_dim];
                let vr = &v[r * row_dim..(r + 1) * row_dim];
                match format {
                    KvArenaFormat::DenseF32 => {
                        let kb = pack_dense_f32_row(kr);
                        let vb = pack_dense_f32_row(vr);
                        assert_eq!(unpack_dense_f32_row(&kb).unwrap(), kr, "dense K is exact");
                        assert_eq!(unpack_dense_f32_row(&vb).unwrap(), vr, "dense V is exact");
                    }
                    KvArenaFormat::K8V4 | KvArenaFormat::Kv4 => {
                        let kb = pack_k8_row(kr).unwrap();
                        let vb = pack_v4_row(vr).unwrap();
                        assert_eq!(
                            kb.len(),
                            QWEN4_N_KV * (QWEN4_HEAD_DIM / 32) * K8_BLOCK_BYTES
                        );
                        assert_eq!(
                            vb.len(),
                            QWEN4_N_KV * (QWEN4_HEAD_DIM / 32) * V4_BLOCK_BYTES
                        );
                        let kd = unpack_k8_row(&kb).unwrap();
                        let vd = unpack_v4_row(&vb).unwrap();
                        // Rounding costs half a step; the f16 scale costs up
                        // to `levels * step * 2^-11` (and the f16 offset one
                        // more half-ulp of its own magnitude).
                        let tol = |step: f32, levels: f32, off: f32| {
                            step / 2.0 + levels * step / 2048.0 + off.abs() / 2048.0 + 1e-6
                        };
                        for (chunk, orig) in kd.chunks_exact(32).zip(kr.chunks_exact(32)) {
                            let amax = orig.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                            let d = f16_to_f32(f32_to_f16_rne(amax / 127.0));
                            let step = d.max(1e-30);
                            for (a, b) in orig.iter().zip(chunk) {
                                assert!(
                                    (a - b).abs() <= tol(step, 127.0, 0.0),
                                    "K8 round trip {a} -> {b} exceeds the codec bound (step {step})"
                                );
                            }
                        }
                        for (chunk, orig) in vd.chunks_exact(32).zip(vr.chunks_exact(32)) {
                            let vmin = orig.iter().fold(f32::INFINITY, |m, x| m.min(*x));
                            let vmax = orig.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x));
                            let step = f16_to_f32(f32_to_f16_rne((vmax - vmin) / 15.0));
                            for (a, b) in orig.iter().zip(chunk) {
                                assert!(
                                    (a - b).abs() <= tol(step, 15.0, vmin),
                                    "V4 round trip {a} -> {b} exceeds the codec bound (step {step})"
                                );
                            }
                        }
                        // Bit-exact repack: the codec is idempotent.
                        assert_eq!(pack_k8_row(&kd).unwrap(), kb, "K8 repack is bit-exact");
                        assert_eq!(pack_v4_row(&vd).unwrap(), vb, "V4 repack is bit-exact");
                    }
                }
            }
        }
    }

    /// A permuted page table must produce the identical gathered output: the
    /// arena stores logical row `r` at whatever physical row the table says,
    /// and the gather reads it back unchanged.
    #[test]
    fn permuted_page_table_produces_identical_output() {
        let row_dim = 64usize;
        let rows = 8usize;
        let row_bytes = row_dim * 4;
        let logical: Vec<Vec<u8>> = (0..rows)
            .map(|r| pack_dense_f32_row(&lcg_rows(10 + r as u64, 1, row_dim)))
            .collect();
        let identity = KvPageTable::identity(rows, 2);
        // Store logical row r at its identity physical row.
        let mut arena = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let phys = identity.physical_row(r).unwrap();
            arena[phys * row_bytes..(phys + 1) * row_bytes].copy_from_slice(&logical[r]);
        }
        let base = identity.gather(&arena, row_bytes, rows).unwrap();

        // Permute the logical pages and re-store each logical row at the new
        // physical location; the gather must return the same bytes.
        let perm = [1usize, 0, 3, 2];
        let permuted = identity.permuted(&perm);
        let mut arena_perm = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let phys = permuted.physical_row(r).unwrap();
            arena_perm[phys * row_bytes..(phys + 1) * row_bytes].copy_from_slice(&logical[r]);
        }
        assert_eq!(permuted.gather(&arena_perm, row_bytes, rows).unwrap(), base);

        // The rows really moved: the two arenas differ.
        assert_ne!(
            arena, arena_perm,
            "fixture is vacuous: permutation changed nothing"
        );
    }

    /// Page-size independence: whatever page size the table uses, gathering
    /// the same logical rows returns the same logical content.
    #[test]
    fn gather_is_page_size_independent() {
        let row_dim = 8usize;
        let rows = 16usize;
        let row_bytes = row_dim * 4;
        let logical: Vec<Vec<u8>> = (0..rows)
            .map(|r| pack_dense_f32_row(&lcg_rows(100 + r as u64, 1, row_dim)))
            .collect();
        let mut arenas = Vec::new();
        let mut outputs = Vec::new();
        for page_size in [1usize, 2, 4, 16] {
            let n_pages = rows.div_ceil(page_size);
            // Reverse the physical page order: a different placement per size.
            let pages: Vec<usize> = (0..n_pages).map(|p| n_pages - 1 - p).collect();
            let table = KvPageTable::from_pages(page_size, pages);
            let mut arena = vec![0u8; rows * row_bytes];
            for (r, row) in logical.iter().enumerate() {
                let p = table.physical_row(r).unwrap();
                arena[p * row_bytes..(p + 1) * row_bytes].copy_from_slice(row);
            }
            let mut flat = Vec::with_capacity(rows * row_bytes);
            for row in &logical {
                flat.extend_from_slice(row);
            }
            assert_eq!(table.gather(&arena, row_bytes, rows).unwrap(), flat);
            arenas.push(arena);
            outputs.push(page_size);
        }
        assert!(
            outputs.len() >= 2,
            "at least two page sizes must be expressible"
        );
        // Non-vacuous: the physical placement really differs by page size.
        assert_ne!(&arenas[0], arenas.last().unwrap());
    }

    /// Sizing: K8V4 is 56 B per 32 elements per KV head, the dense mirror is
    /// 2 * 4 B per element, and at Qwen4 geometry K8V4 is far under the O6
    /// 0.6x ceiling.
    #[test]
    fn k8v4_and_dense_mirror_accounting() {
        let (nkv, hd, cap) = (QWEN4_N_KV, QWEN4_HEAD_DIM, 4096usize);
        let k8 = KvArenaFormat::K8V4;
        assert_eq!(k8.bytes_per_token(nkv, hd), nkv * (hd / 32) * (36 + 20));
        assert_eq!(
            k8.bytes_per_token(nkv, hd),
            896,
            "Qwen4 K8V4 is 896 B/token"
        );

        let f32fmt = KvArenaFormat::DenseF32;
        assert_eq!(f32fmt.bytes_per_token(nkv, hd), 2 * nkv * hd * 4);
        assert_eq!(
            f32fmt.bytes_per_token(nkv, hd),
            4096,
            "Qwen4 dense is 4 KiB/token"
        );

        // O6: KV bytes/token <= 0.6x the dense baseline.
        let ratio = k8.bytes_per_token(nkv, hd) as f64 / f32fmt.bytes_per_token(nkv, hd) as f64;
        assert!(
            ratio <= 0.6,
            "K8V4/dense = {ratio} exceeds the O6 0.6x ceiling"
        );

        // With the mirror kept, the dense pair dominates the allocation.
        let packed = plan_arena(k8, cap, nkv, hd, false);
        assert_eq!(packed.k_bytes, cap * nkv * (hd / 32) * 36);
        assert_eq!(packed.v_bytes, cap * nkv * (hd / 32) * 20);
        assert_eq!(packed.dense_mirror_bytes, 2 * nkv * hd * 4, "1-row dummy");
        let mirrored = plan_arena(k8, cap, nkv, hd, true);
        assert_eq!(mirrored.dense_mirror_bytes, 2 * cap * nkv * hd * 4);
        assert!(
            mirrored.dense_mirror_bytes > 4 * (packed.k_bytes + packed.v_bytes),
            "the f32 mirror is the memory, not a rounding error"
        );
        // Dense format: the mirror IS the arena.
        let dense = plan_arena(f32fmt, cap, nkv, hd, true);
        assert_eq!(dense.total_bytes(), 2 * cap * nkv * hd * 4);
    }

    /// Format selection is geometry-driven, and the debug override wins.
    #[test]
    fn format_selection_is_geometry_driven() {
        assert_eq!(KvArenaFormat::for_head_dim(256, false), KvArenaFormat::K8V4);
        assert_eq!(
            KvArenaFormat::for_head_dim(256, true),
            KvArenaFormat::DenseF32
        );
        for hd in [64usize, 128, 192, 512] {
            assert_eq!(
                KvArenaFormat::for_head_dim(hd, false),
                KvArenaFormat::DenseF32,
                "head_dim {hd} has no K8V4 kernel"
            );
        }
    }

    #[test]
    fn f16_conversion_matches_known_bit_patterns() {
        for (v, bits) in [
            (0.0f32, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (0.5, 0x3800),
            (65504.0, 0x7BFF),
            (1e-8, 0x0000), // rounds to zero below the subnormal floor
        ] {
            assert_eq!(f32_to_f16_rne(v), bits, "encode {v}");
        }
        // Every pattern above is exactly representable, so decode is exact.
        for (v, bits) in [
            (0.0f32, 0x0000u16),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (0.5, 0x3800),
            (65504.0, 0x7BFF),
        ] {
            assert_eq!(f16_to_f32(bits), v, "decode {v}");
        }
        // Round trip through f16 stays within one f16 ulp.
        for v in [0.1f32, 1.0 / 127.0, 1e-5, 1234.5] {
            let back = f16_to_f32(f32_to_f16_rne(v));
            assert!(
                (back - v).abs() <= v.abs() * 2f32.powi(-10) + 1e-7,
                "{v} -> {back}"
            );
        }
    }
}
