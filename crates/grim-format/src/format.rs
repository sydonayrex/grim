//! Custom `.grim` (Outlier-Aware Streams & Wave-aware) Format representation.
//! Defines the binary layout for native `.grim` model files: a header, a JSON metadata layer,.

use grim_tensor::error::{Error, Result};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};

/// Magic bytes for `.grim` format: `b"GRIM\x01"`.
pub const FUCKING_SORCERY: [u8; 5] = [0x47, 0x52, 0x49, 0x4d, 0x01];

/// The 4-byte magic prefix shared by every `.grim` container version; the
/// fifth byte is the container version.
pub const GRIM_MAGIC_PREFIX: [u8; 4] = [0x47, 0x52, 0x49, 0x4d]; // "GRIM"

/// Container version 1: the legacy layout (17-byte header, JSON metadata,
/// fixed tensor registry, payloads, optional `GRIMATT` trailer).
pub const GRIM_VERSION_V1: u8 = 1;

/// Container version 2: the self-describing layout (fixed header with section
/// offsets, tagged tensor descriptors, TLV extensions, sidecar directory).
pub const GRIM_VERSION_V2: u8 = 2;

/// Deprecated alias for [`FUCKING_SORCERY`].
#[deprecated(note = "renamed to FUCKING_SORCERY")]
pub const GRIM_MAGIC: [u8; 5] = FUCKING_SORCERY;

/// Wave64 coalesced memory segment size in bytes.
/// Normals streams are aligned to a wavefront segment boundary (256 B for Wave64, 128 B.
pub const WAVE64_SEGMENT_BYTES: usize = 256;

/// Coalesced memory segment size (bytes) of a **Wave32** wavefront's load.
/// RDNA2 (gfx103x) and later discrete ADIS parts run 32-wide wavefronts, so their nominal coalesced segment.
pub const WAVE32_SEGMENT_BYTES: usize = 128;

/// Which wavefront size a `.grim` payload was packed and offset-aligned for.
/// The wave is a *build-time* property: the conversion process dictates it (RDNA → [`WaveSize::W32`] -.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WaveSize {
    /// 64-lane wavefront (CDNA), 256-byte coalesced segment. Opt-in.
    W64,
    /// 32-lane wavefront (RDNA / default), 128-byte coalesced segment.
    #[default]
    W32,
}

impl WaveSize {
    /// The coalesced segment size (in bytes) this wave packs against.
    pub fn segment_bytes(self) -> usize {
        match self {
            WaveSize::W64 => WAVE64_SEGMENT_BYTES,
            WaveSize::W32 => WAVE32_SEGMENT_BYTES,
        }
    }

    /// The wavefront width in lanes (64 for Wave64, 32 for Wave32).
    pub fn wave_width(self) -> u32 {
        match self {
            WaveSize::W64 => 64,
            WaveSize::W32 => 32,
        }
    }

    /// Map a GCN architecture string to the wave it should be built for.
    /// This project is RDNA-first: RDNA (`gfx103x`, `gfx11x`, `gfx12x`) is Wave32 and is the default for.
    pub fn from_gcn(gcn: &str) -> Self {
        let g = gcn.trim().to_ascii_lowercase();
        if g.starts_with("gfx9") {
            WaveSize::W64
        } else {
            WaveSize::W32
        }
    }

    /// Map a stored wavefront width (from metadata) to a `WaveSize`.
    /// 64 → Wave64; anything else (32 or unset) → Wave32 (default).
    pub fn from_width(width: u32) -> Self {
        match width {
            64 => WaveSize::W64,
            _ => WaveSize::W32,
        }
    }
}

/// Round `n` up to the next multiple of `segment`.
pub fn align_to_segment(n: u64, segment: usize) -> u64 {
    n.div_ceil(segment as u64) * segment as u64
}

/// Header of `.grim` model format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrimHeader {
    pub magic: [u8; 5],
    pub metadata_len: u64,
    pub num_tensors: u32,
}

impl GrimHeader {
    pub fn new(num_tensors: u32, metadata_len: u64) -> Self {
        Self {
            magic: FUCKING_SORCERY,
            metadata_len,
            num_tensors,
        }
    }

    /// Container version carried by the fifth magic byte.
    pub fn version(&self) -> u8 {
        self.magic[4]
    }

    pub fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        w.write_all(&self.magic)
            .map_err(|e| Error::Backend(format!("Header write failed: {e}")))?;
        w.write_all(&self.metadata_len.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Header write failed: {e}")))?;
        w.write_all(&self.num_tensors.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Header write failed: {e}")))?;
        Ok(())
    }

    /// Read and validate the 5-byte magic, returning it. The prefix is checked
    /// before the version so a non-grim file and a future version get distinct
    /// diagnostics; the version itself is validated by the caller's layout
    /// dispatch.
    pub fn read_magic<R: Read>(r: &mut R) -> Result<[u8; 5]> {
        let mut magic = [0u8; 5];
        r.read_exact(&mut magic)
            .map_err(|e| Error::Backend(format!("Header read failed: {e}")))?;
        if magic[..4] != GRIM_MAGIC_PREFIX {
            return Err(Error::Backend(format!(
                "Invalid Header: FuckingSorcery magic mismatched. Expected {:?}, got {:?}",
                FUCKING_SORCERY, magic
            )));
        }
        match magic[4] {
            GRIM_VERSION_V1 | GRIM_VERSION_V2 => Ok(magic),
            v => Err(Error::Backend(format!(
                "Invalid Header: unsupported .grim container version {v} \
                 (this build reads v{GRIM_VERSION_V1} and v{GRIM_VERSION_V2})"
            ))),
        }
    }

    /// Read the **v1** header body. A v2 container must go through the
    /// version-dispatching reader, not this path.
    pub fn read<R: Read>(r: &mut R) -> Result<Self> {
        let magic = Self::read_magic(r)?;
        if magic[4] != GRIM_VERSION_V1 {
            return Err(Error::Backend(format!(
                "grim container v{}: read through the version-dispatching entry, \
                 not GrimHeader::read",
                magic[4]
            )));
        }

        let mut metadata_len_bytes = [0u8; 8];
        r.read_exact(&mut metadata_len_bytes)
            .map_err(|e| Error::Backend(format!("Header read failed: {e}")))?;
        let metadata_len = u64::from_le_bytes(metadata_len_bytes);

        let mut num_tensors_bytes = [0u8; 4];
        r.read_exact(&mut num_tensors_bytes)
            .map_err(|e| Error::Backend(format!("Header read failed: {e}")))?;
        let num_tensors = u32::from_le_bytes(num_tensors_bytes);

        Ok(Self {
            magic,
            metadata_len,
            num_tensors,
        })
    }
}

/// Registry entry for a single tensor inside `.grim` file format.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrimTensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub base_bitwidth: u8,
    pub payload_offset: u64,
    pub payload_size: u64,
    pub outlier_count: u32,
    pub outlier_offset: u64,

    // Persistent KV layout fields (WI-R4)
    pub kv_present: u8,
    pub kv_rotated: u8,
    pub kv_bits_k: u8,
    pub kv_bits_v: u8,
    pub kv_head_bits_table_offset: u64,
    pub kv_eviction_map_offset: u64,
    pub kv_eviction_map_size: u64,
    pub kv_sink_fp16: u8,
    pub kv_compressed_offset: u64,
    pub kv_compressed_size: u64,
}

impl GrimTensorEntry {
    pub fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        let name_bytes = self.name.as_bytes();
        w.write_all(&(name_bytes.len() as u16).to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(name_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;

        w.write_all(&(self.shape.len() as u8).to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        for dim in &self.shape {
            w.write_all(&(*dim as u32).to_le_bytes())
                .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        }

        w.write_all(&[self.base_bitwidth])
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.payload_offset.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.payload_size.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.outlier_count.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.outlier_offset.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;

        // Write KV fields
        w.write_all(&[self.kv_present])
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&[self.kv_rotated])
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&[self.kv_bits_k])
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&[self.kv_bits_v])
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.kv_head_bits_table_offset.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.kv_eviction_map_offset.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.kv_eviction_map_size.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&[self.kv_sink_fp16])
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.kv_compressed_offset.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;
        w.write_all(&self.kv_compressed_size.to_le_bytes())
            .map_err(|e| Error::Backend(format!("Tensor entry write failed: {e}")))?;

        Ok(())
    }

    pub fn read<R: Read>(r: &mut R) -> Result<Self> {
        let mut name_len_bytes = [0u8; 2];
        r.read_exact(&mut name_len_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let name_len = u16::from_le_bytes(name_len_bytes) as usize;
        let mut name_bytes = vec![0u8; name_len];
        r.read_exact(&mut name_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let name = String::from_utf8(name_bytes)
            .map_err(|e| Error::Backend(format!("Invalid UTF-8 in tensor name: {e}")))?;

        let mut num_dims_bytes = [0u8; 1];
        r.read_exact(&mut num_dims_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let num_dims = num_dims_bytes[0] as usize;
        let mut shape = Vec::with_capacity(num_dims);
        for _ in 0..num_dims {
            let mut dim_bytes = [0u8; 4];
            r.read_exact(&mut dim_bytes)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            shape.push(u32::from_le_bytes(dim_bytes) as usize);
        }

        let mut base_bw_bytes = [0u8; 1];
        r.read_exact(&mut base_bw_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let base_bitwidth = base_bw_bytes[0];

        let mut offset_bytes = [0u8; 8];
        r.read_exact(&mut offset_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let payload_offset = u64::from_le_bytes(offset_bytes);

        let mut size_bytes = [0u8; 8];
        r.read_exact(&mut size_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let payload_size = u64::from_le_bytes(size_bytes);

        let mut o_count_bytes = [0u8; 4];
        r.read_exact(&mut o_count_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let outlier_count = u32::from_le_bytes(o_count_bytes);

        let mut o_offset_bytes = [0u8; 8];
        r.read_exact(&mut o_offset_bytes)
            .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
        let outlier_offset = u64::from_le_bytes(o_offset_bytes);

        // FMT-15 fix (cont.): the KV fields are now always read below, so the initializers are dead - declare without an initializer to avoid "value assigned is never read" warnings (the workspace denies warnings).
        // Each is assigned exactly once in the read block.
        let kv_present: u8;
        let kv_rotated: u8;
        let kv_bits_k: u8;
        let kv_bits_v: u8;
        let kv_head_bits_table_offset: u64;
        let kv_eviction_map_offset: u64;
        let kv_eviction_map_size: u64;
        let kv_sink_fp16: u8;
        let kv_compressed_offset: u64;
        let kv_compressed_size: u64;

        // FMT-15 fix: the writer (`GrimTensorEntry::write`) and the byte-size accounting (`registry_entry_size`, used to lay out payload offsets) ALWAYS emit/charge the 45-byte KV field block per entry, so the reader must always consume it too.
        // The previous `has_kv`-gated read desynced the stream whenever a file was read with `has_kv ==.
        {
            let mut buf_u8 = [0u8; 1];
            r.read_exact(&mut buf_u8)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_present = buf_u8[0];

            r.read_exact(&mut buf_u8)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_rotated = buf_u8[0];

            r.read_exact(&mut buf_u8)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_bits_k = buf_u8[0];

            r.read_exact(&mut buf_u8)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_bits_v = buf_u8[0];

            let mut buf_u64 = [0u8; 8];
            r.read_exact(&mut buf_u64)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_head_bits_table_offset = u64::from_le_bytes(buf_u64);

            r.read_exact(&mut buf_u64)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_eviction_map_offset = u64::from_le_bytes(buf_u64);

            r.read_exact(&mut buf_u64)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_eviction_map_size = u64::from_le_bytes(buf_u64);

            r.read_exact(&mut buf_u8)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_sink_fp16 = buf_u8[0];

            r.read_exact(&mut buf_u64)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_compressed_offset = u64::from_le_bytes(buf_u64);

            r.read_exact(&mut buf_u64)
                .map_err(|e| Error::Backend(format!("Tensor entry read failed: {e}")))?;
            kv_compressed_size = u64::from_le_bytes(buf_u64);
        }

        Ok(Self {
            name,
            shape,
            base_bitwidth,
            payload_offset,
            payload_size,
            outlier_count,
            outlier_offset,
            kv_present,
            kv_rotated,
            kv_bits_k,
            kv_bits_v,
            kv_head_bits_table_offset,
            kv_eviction_map_offset,
            kv_eviction_map_size,
            kv_sink_fp16,
            kv_compressed_offset,
            kv_compressed_size,
        })
    }
}

// Outlier stream layout (spec §1: "Outliers Stream - Indices + float outliers")

/// Byte-level record for one outlier in the outliers stream.
/// Layout: `[ index: u32 LE | value: f16 LE ]` = 6 bytes per outlier.
pub const OUTLIER_RECORD_BYTES: usize = 6;

/// One decoded outlier: position + correction value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrimOutlier {
    /// Flat index into the dequantized tensor element array.
    pub index: u32,
    /// FP16 correction value (stored as f32 after decode).
    pub value: f32,
}

impl GrimOutlier {
    /// Encode to the 6-byte on-disk layout: `[u32 index | f16 value ]`.
    pub fn encode(&self) -> [u8; OUTLIER_RECORD_BYTES] {
        let mut buf = [0u8; OUTLIER_RECORD_BYTES];
        buf[..4].copy_from_slice(&self.index.to_le_bytes());
        let f16_val = half::f16::from_f32(self.value);
        buf[4..].copy_from_slice(&f16_val.to_le_bytes());
        buf
    }

    /// Decode one outlier from a 6-byte slice.
    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() < OUTLIER_RECORD_BYTES {
            return Err(Error::Backend(format!(
                "outlier record too short: {} bytes, need {}",
                buf.len(),
                OUTLIER_RECORD_BYTES
            )));
        }
        let index = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let f16_val = half::f16::from_le_bytes([buf[4], buf[5]]);
        Ok(Self {
            index,
            value: f16_val.to_f32(),
        })
    }
}

/// Read and decode the outliers stream for one tensor.
/// Defaults to the legacy flat `OUTLIER_RECORD_BYTES` (6-byte) encoding.
pub fn read_outliers<R: Read + Seek>(
    reader: &mut R,
    entry: &GrimTensorEntry,
) -> Result<Vec<GrimOutlier>> {
    if entry.outlier_count == 0 {
        return Ok(Vec::new());
    }
    if entry.outlier_count > 10_000_000 {
        return Err(Error::Backend(format!(
            "outlier_count {} exceeds safety limit",
            entry.outlier_count
        )));
    }
    let alloc_bytes = (entry.outlier_count as usize)
        .checked_mul(OUTLIER_RECORD_BYTES)
        .ok_or_else(|| Error::Backend("outlier buffer size overflow".into()))?;
    reader.seek(SeekFrom::Start(entry.outlier_offset))?;
    let mut buf = vec![0u8; alloc_bytes];
    reader.read_exact(&mut buf)?;
    let mut outliers = Vec::with_capacity((entry.outlier_count as usize).min(100_000));
    for chunk in buf.chunks_exact(OUTLIER_RECORD_BYTES) {
        outliers.push(GrimOutlier::decode(chunk)?);
    }
    Ok(outliers)
}

/// Read outliers, dispatching on the encoding declared in the tensor's capability extension.
/// Returns a `Vec<GrimOutlier>` of length `entry.outlier_count` regardless of the on-disk encoding.
pub fn read_outliers_with_encoding<R: Read + Seek>(
    reader: &mut R,
    entry: &GrimTensorEntry,
    encoding: crate::spec::OutlierIndexEncoding,
) -> Result<Vec<GrimOutlier>> {
    if entry.outlier_count == 0 {
        return Ok(Vec::new());
    }
    if encoding == crate::spec::OutlierIndexEncoding::FlatU32 {
        return read_outliers(reader, entry);
    }
    // DeltaVarint path: read the entire varint stream from outlier_offset.
    // Bound reading for DeltaVarint: each outlier consumes at most ~10 varint bytes
    let max_read_len = (entry.outlier_count as usize)
        .saturating_mul(10)
        .min(100_000_000);
    reader.seek(SeekFrom::Start(entry.outlier_offset))?;
    let mut buf = vec![0u8; max_read_len];
    let n = reader.read(&mut buf)?;
    buf.truncate(n);
    let (decoded, _bytes_consumed) =
        crate::spec::decode_outliers_delta_varint(&buf).map_err(Error::Backend)?;
    Ok(decoded
        .into_iter()
        .take(entry.outlier_count as usize)
        .map(|(index, value)| GrimOutlier { index, value })
        .collect())
}

// Normals stream layout (spec §1, §4: Wave64-aligned packed blocks)

/// Compute the packed byte size of a normals stream for one tensor.
/// The normals stream holds the low-bit-weight majority, packed at `base_bitwidth` bits per weight and aligned.
pub fn normals_packed_size(total_elements: usize, outlier_count: u32, base_bitwidth: u8) -> u64 {
    normals_packed_size_for_wave(total_elements, outlier_count, base_bitwidth, WaveSize::W64)
}

/// Wave-aware variant of [`normals_packed_size`].
pub fn normals_packed_size_for_wave(
    total_elements: usize,
    outlier_count: u32,
    base_bitwidth: u8,
    wave: WaveSize,
) -> u64 {
    let normal_elements = total_elements.saturating_sub(outlier_count as usize);
    let bits = normal_elements as u64 * base_bitwidth as u64;
    let bytes = bits.div_ceil(8);
    align_to_segment(bytes, wave.segment_bytes())
}

/// Layout of a single tensor's normals stream, used by the Phase 2 codes+scales readers/writers.
/// `Legacy` (default) is codes-only - matches the original V1 layout where the per-tensor entry has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalsLayout {
    /// Total dequantized element count of the tensor (rows × row_stride).
    pub total_elements: usize,
    /// Number of elements moved to the outliers stream.
    pub outlier_count: u32,
    /// Bits per weight for the codes region (used when `row_bpw_table`
    /// is empty — uniform-bitwidth mode).
    pub base_bitwidth: u8,
    /// Number of rows (shape[:-1] product, 1 if 1-D). Zero means "no
    /// scale region" (legacy codes-only layout).
    pub row_count: u64,
    /// Elements per row (shape[-1]). Used to size each row's packed
    /// segment in mixed-bpw mode.
    pub row_stride: u64,
    /// Per-row bitwidth table. Empty = uniform at `base_bitwidth`.
    /// Each entry must be in 2..=8.
    pub row_bpw_table: Vec<u8>,
    /// Wavefront the packed region is aligned for. Build-time property,
    /// defaults to [`WaveSize::W64`].
    pub wave: WaveSize,
}

impl NormalsLayout {
    /// Legacy codes-only layout (no per-row scales). Matches the V1
    /// on-disk format bit-for-bit.
    pub fn legacy(total_elements: usize, outlier_count: u32, base_bitwidth: u8) -> Self {
        Self {
            total_elements,
            outlier_count,
            base_bitwidth,
            row_count: 0,
            row_stride: 0,
            row_bpw_table: Vec::new(),
            wave: WaveSize::W64,
        }
    }

    /// Phase 2 layout with a per-row u8 scale region.
    pub fn with_scales(
        total_elements: usize,
        outlier_count: u32,
        base_bitwidth: u8,
        row_count: u64,
    ) -> Self {
        Self {
            total_elements,
            outlier_count,
            base_bitwidth,
            row_count,
            row_stride: u64::try_from(total_elements)
                .ok()
                .and_then(|t| t.checked_div(row_count))
                .unwrap_or(0),
            row_bpw_table: Vec::new(),
            wave: WaveSize::W64,
        }
    }

    /// Phase 3 layout: per-row mixed bitwidths plus an optional per-row scale region.
    /// `row_bpw_table` length must equal `row_count` (when scales are present) or zero (uniform mode).
    pub fn with_mixed_bpw(
        total_elements: usize,
        outlier_count: u32,
        row_count: u64,
        row_stride: u64,
        row_bpw_table: Vec<u8>,
    ) -> Self {
        let base_bitwidth = row_bpw_table.first().copied().unwrap_or(4);
        Self {
            total_elements,
            outlier_count,
            base_bitwidth,
            row_count,
            row_stride,
            row_bpw_table,
            wave: WaveSize::W64,
        }
    }

    /// Rebuild this layout for a different wavefront segment.
    pub fn with_wave(mut self, wave: WaveSize) -> Self {
        self.wave = wave;
        self
    }

    /// `true` if this layout has a per-row scale region.
    pub fn has_scales(&self) -> bool {
        self.row_count > 0
    }

    /// `true` if this layout uses per-row mixed bitwidths.
    pub fn is_mixed_bpw(&self) -> bool {
        !self.row_bpw_table.is_empty()
    }

    /// Byte size of the codes region, aligned to the layout's wave segment.
    /// In uniform mode this is the total packed-bit size aligned to one wave segment.
    pub fn codes_size(&self) -> u64 {
        let seg = self.wave.segment_bytes();
        if self.is_mixed_bpw() {
            self.row_bpw_table
                .iter()
                .map(|&bpw| align_to_segment(row_codes_bytes(self.row_stride, bpw), seg))
                .sum()
        } else {
            let normal_elements = self
                .total_elements
                .saturating_sub(self.outlier_count as usize);
            let bits = normal_elements as u64 * self.base_bitwidth as u64;
            let bytes = bits.div_ceil(8);
            align_to_segment(bytes, seg)
        }
    }

    /// Per-row codes byte sizes (mixed-bpw mode only). Empty in uniform mode.
    pub fn row_codes_sizes(&self) -> Vec<u64> {
        let seg = self.wave.segment_bytes();
        self.row_bpw_table
            .iter()
            .map(|&bpw| align_to_segment(row_codes_bytes(self.row_stride, bpw), seg))
            .collect()
    }

    /// Byte size of the per-row scale region, aligned to the layout's wave
    /// segment. Zero when `has_scales()` is false.
    pub fn scale_size(&self) -> u64 {
        if !self.has_scales() {
            return 0;
        }
        align_to_segment(self.row_count, self.wave.segment_bytes())
    }

    /// Total normals payload size: codes + scales.
    pub fn payload_size(&self) -> u64 {
        self.codes_size() + self.scale_size()
    }
}

/// Bytes needed to pack `row_stride` elements at `bpw` bits, unaligned.
fn row_codes_bytes(row_stride: u64, bpw: u8) -> u64 {
    let bits = row_stride * bpw as u64;
    bits.div_ceil(8)
}

/// Round `n` up to the next multiple of [`WAVE64_SEGMENT_BYTES`].
fn align_wave64(n: u64) -> u64 {
    align_to_segment(n, WAVE64_SEGMENT_BYTES)
}

// Backup (residual) stream layout - spec Phase 4 (D4, D5)

/// Layout of one backup (residual) stream for a tensor.
/// A backup stream is an additive correction applied at dequant time after the codes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackupLayout {
    /// Number of elements the backup covers (= the tensor's element count).
    pub total_elements: usize,
    /// Bits per code in the backup's packed codes region.
    pub bpw: u8,
    /// Number of rows for the per-row scale region. Zero = no scales.
    pub row_count: u64,
}

impl BackupLayout {
    /// Construct a backup layout. `bpw == 0` means "absent".
    pub fn new(total_elements: usize, bpw: u8, row_count: u64) -> Self {
        Self {
            total_elements,
            bpw,
            row_count,
        }
    }

    /// `true` when this backup is present on disk.
    pub fn is_present(&self) -> bool {
        self.bpw > 0
    }

    /// Byte size of the codes region, Wave64-aligned. Zero when absent.
    pub fn codes_size(&self) -> u64 {
        if !self.is_present() {
            return 0;
        }
        let bits = self.total_elements as u64 * self.bpw as u64;
        align_wave64(bits.div_ceil(8))
    }

    /// Byte size of the per-row scale region, Wave64-aligned. Zero when
    /// `row_count == 0` or the backup is absent.
    pub fn scale_size(&self) -> u64 {
        if !self.is_present() || self.row_count == 0 {
            return 0;
        }
        align_wave64(self.row_count)
    }

    /// Total backup payload size: codes + scales.
    pub fn payload_size(&self) -> u64 {
        self.codes_size() + self.scale_size()
    }
}

/// Write a backup stream: codes first (Wave64-aligned), then the per-row u8 scale region (Wave64-aligned).
/// Mirrors [`write_normals`] but for the additive residual layer.
pub fn write_backup<W: Write>(
    w: &mut W,
    layout: &BackupLayout,
    codes_in: &[u8],
    scales_in: &[u8],
) -> Result<()> {
    if !layout.is_present() {
        return Ok(());
    }
    let codes_size = layout.codes_size() as usize;
    if codes_in.len() > codes_size {
        return Err(Error::Backend(format!(
            "backup codes buffer {} exceeds region {}",
            codes_in.len(),
            codes_size
        )));
    }
    w.write_all(codes_in)
        .map_err(|e| Error::Backend(format!("backup codes write failed: {e}")))?;
    let codes_pad = codes_size - codes_in.len();
    if codes_pad > 0 {
        w.write_all(&vec![0u8; codes_pad])
            .map_err(|e| Error::Backend(format!("backup codes pad failed: {e}")))?;
    }

    if layout.row_count > 0 {
        let want = layout.row_count as usize;
        let scale_size = layout.scale_size() as usize;
        if scales_in.len() != want {
            return Err(Error::Backend(format!(
                "backup scales length {} does not match row_count {}",
                scales_in.len(),
                want
            )));
        }
        w.write_all(scales_in)
            .map_err(|e| Error::Backend(format!("backup scales write failed: {e}")))?;
        let scale_pad = scale_size - want;
        if scale_pad > 0 {
            w.write_all(&vec![0u8; scale_pad])
                .map_err(|e| Error::Backend(format!("backup scales pad failed: {e}")))?;
        }
    }
    Ok(())
}

/// Read a backup stream previously written by [`write_backup`].
/// Returns the codes bytes (always `layout.codes_size()` long when present) and the per-row scale bytes (trimmed.
pub fn read_backup<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    layout: &BackupLayout,
) -> Result<NormalsPayload> {
    if !layout.is_present() {
        return Ok(NormalsPayload {
            codes: Vec::new(),
            scales: Vec::new(),
        });
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut codes = vec![0u8; layout.codes_size() as usize];
    reader.read_exact(&mut codes)?;

    let scales = if layout.row_count > 0 {
        let mut buf = vec![0u8; layout.scale_size() as usize];
        reader.read_exact(&mut buf)?;
        buf.truncate(layout.row_count as usize);
        buf
    } else {
        Vec::new()
    };

    Ok(NormalsPayload { codes, scales })
}

/// Result of reading a normals stream that may contain a scale region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalsPayload {
    /// Packed codes bytes (still bit-packed at `base_bitwidth`).
    pub codes: Vec<u8>,
    /// Per-row u8 scale bytes. Empty when the layout has no scales.
    pub scales: Vec<u8>,
}

/// Write a normals stream: codes first, then (if the layout has scales) the per-row u8 scale bytes.
/// Both regions are Wave64-aligned.
pub fn write_normals<W: Write>(
    w: &mut W,
    layout: &NormalsLayout,
    codes_in: &[u8],
    scales_in: &[u8],
) -> Result<()> {
    let codes_size = layout.codes_size() as usize;
    if codes_in.len() > codes_size {
        return Err(Error::Backend(format!(
            "codes buffer {} bytes exceeds allocated codes region {}",
            codes_in.len(),
            codes_size
        )));
    }
    w.write_all(codes_in)
        .map_err(|e| Error::Backend(format!("codes write failed: {e}")))?;
    let codes_pad = codes_size - codes_in.len();
    if codes_pad > 0 {
        w.write_all(&vec![0u8; codes_pad])
            .map_err(|e| Error::Backend(format!("codes pad write failed: {e}")))?;
    }

    if layout.has_scales() {
        let scale_size = layout.scale_size() as usize;
        let want_scales_len = layout.row_count as usize;
        if scales_in.len() != want_scales_len {
            return Err(Error::Backend(format!(
                "scales buffer length {} does not match row_count {}",
                scales_in.len(),
                want_scales_len
            )));
        }
        w.write_all(scales_in)
            .map_err(|e| Error::Backend(format!("scales write failed: {e}")))?;
        let scale_pad = scale_size - scales_in.len();
        if scale_pad > 0 {
            w.write_all(&vec![0u8; scale_pad])
                .map_err(|e| Error::Backend(format!("scales pad write failed: {e}")))?;
        }
    }
    Ok(())
}

/// Pack one row's elements at `bpw` bits and append with Wave64 padding.
/// Helper for mixed-bpw writers: given `row_values` as f32 and the row's bitwidth, pack to `bpw`.
pub fn pack_row_bpw(out: &mut Vec<u8>, row_values: &[f32], bpw: u8) {
    let bits = row_values.len() as u64 * bpw as u64;
    let bytes_needed = bits.div_ceil(8) as usize;
    let start = out.len();
    out.resize(start + bytes_needed, 0u8);

    // Big-endian-bit, little-endian-byte packing.
    // Each value occupies `bpw` bits; the first value lives in the high bits of byte.
    for (i, &v) in row_values.iter().enumerate() {
        let code = quantize_to_bpw(v, bpw) as u32;
        let bit_offset = i * bpw as usize;
        let byte_offset = bit_offset / 8;
        let in_byte_offset = bit_offset % 8;
        let bits_left_in_byte = 8 - in_byte_offset;

        if bits_left_in_byte >= bpw as usize {
            // Code fits entirely in the current byte.
            let shift = bits_left_in_byte - bpw as usize;
            out[start + byte_offset] |= (code << shift) as u8;
        } else {
            // Straddle: high bits go in the current byte, low bits in the next.
            let high_bits = bits_left_in_byte;
            let low_bits = bpw as usize - high_bits;
            out[start + byte_offset] |= (code >> low_bits) as u8;
            if byte_offset + 1 < bytes_needed {
                let low_shift = 8 - low_bits;
                out[start + byte_offset + 1] |= (code << low_shift) as u8;
            }
        }
    }

    // Wave64-align the row segment.
    let aligned = align_wave64(out.len() as u64) as usize;
    out.resize(aligned, 0u8);
}

/// Wave-aware variant of [`pack_row_bpw`]; aligns each row to `wave`'s
/// segment so the on-disk layout matches the target host's wavefront.
pub fn pack_row_bpw_for_wave(out: &mut Vec<u8>, row_values: &[f32], bpw: u8, wave: WaveSize) {
    let bits = row_values.len() as u64 * bpw as u64;
    let bytes_needed = bits.div_ceil(8) as usize;
    let start = out.len();
    out.resize(start + bytes_needed, 0u8);

    for (i, &v) in row_values.iter().enumerate() {
        let code = quantize_to_bpw(v, bpw) as u32;
        let bit_offset = i * bpw as usize;
        let byte_offset = bit_offset / 8;
        let in_byte_offset = bit_offset % 8;
        let bits_left_in_byte = 8 - in_byte_offset;

        if bits_left_in_byte >= bpw as usize {
            let shift = bits_left_in_byte - bpw as usize;
            out[start + byte_offset] |= (code << shift) as u8;
        } else {
            let high_bits = bits_left_in_byte;
            let low_bits = bpw as usize - high_bits;
            out[start + byte_offset] |= (code >> low_bits) as u8;
            if byte_offset + 1 < bytes_needed {
                let low_shift = 8 - low_bits;
                out[start + byte_offset + 1] |= (code << low_shift) as u8;
            }
        }
    }

    let aligned = align_to_segment(out.len() as u64, wave.segment_bytes()) as usize;
    out.resize(aligned, 0u8);
}

// ============================================================================
// Embedded sidecar attachments (mmproj / imatrix / MTP-draft GGUFs)
//
// Written as a TRAILER at end-of-file so nothing about the existing header /
// metadata / registry / payload layout changes, and readers compiled before
// attachments existed still work. Layout:
//
//   "GRIMATT"                         (7 bytes)
//   u32 count
//   count x { u16 kind_len, kind bytes, u64 offset, u64 size, sha256[32] }
//   u64 trailer_start (points at the "GRIMATT" magic, for EOF discovery)
//
// `offset` is absolute within the .grim file. Kinds in use: "mmproj"
// (multimodal projector; REQUIRED for multimodal models, absent on
// text-only), "imatrix" (importance-matrix GGUF; present only for
// imatrix-derived formats), "mtp" (MTP / speculative-draft GGUF carrying
// tensors beyond the main checkpoint).
// ============================================================================

pub const ATTACHMENT_MAGIC: &[u8; 7] = b"GRIMATT";

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedAttachment {
    pub kind: String,
    /// Absolute file offset of the blob.
    pub offset: u64,
    pub size: u64,
    pub sha256: [u8; 32],
}

/// Append attachments + the index trailer at the current end of `w`.
/// Returns the number of attachments written. Call AFTER all tensor
/// payloads are final — offsets are absolute file positions.
pub fn write_attachments<W: Write + Seek>(
    w: &mut W,
    attachments: &[(String, Vec<u8>)],
) -> Result<usize> {
    // 1) Blob payloads first — appended at the current end of file. There is
    //    no per-blob length prefix; the index's `offset`/`size` are the only
    //    length truth, so the reader can slice without any implicit framing.
    let mut written: Vec<EmbeddedAttachment> = Vec::with_capacity(attachments.len());
    for (kind, bytes) in attachments {
        let offset = w.seek(std::io::SeekFrom::End(0))?;
        w.write_all(bytes)?;
        let mut sha = [0u8; 32];
        sha.copy_from_slice(&sha256_bytes(bytes));
        written.push(EmbeddedAttachment {
            kind: kind.clone(),
            offset,
            size: bytes.len() as u64,
            sha256: sha,
        });
    }
    // 2) The trailer itself: [magic][count][entries...][trailer_start]. The
    //    reader parses entries immediately after `count`, so the blobs must
    //    already be in place and out of the way.
    let trailer_start = w.seek(std::io::SeekFrom::End(0))?;
    w.write_all(ATTACHMENT_MAGIC)?;
    w.write_all(&(attachments.len() as u32).to_le_bytes())?;
    for a in &written {
        w.write_all(&(a.kind.len() as u16).to_le_bytes())?;
        w.write_all(a.kind.as_bytes())?;
        w.write_all(&a.offset.to_le_bytes())?;
        w.write_all(&a.size.to_le_bytes())?;
        w.write_all(&a.sha256)?;
    }
    w.write_all(&trailer_start.to_le_bytes())?;
    Ok(written.len())
}

fn sha256_bytes(data: &[u8]) -> Vec<u8> {
    // Same primitive the provenance checksum uses (grim-cli/src/verify.rs).
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().to_vec()
}

/// Parse the attachment index from a byte buffer that is a SUFFIX of the
/// `.grim` file, starting at absolute file offset `base` — either the whole
/// file (mmap, `base = 0`) or just the trailer tail (streamed reader,
/// `base = trailer_start`). The final 8 bytes store the absolute offset of
/// the `GRIMATT` magic; attachment offsets are absolute file offsets and are
/// NOT validated here (this slice may not contain the blobs) — the byte
/// extraction paths bounds-check and SHA-gate every read. Returns an empty
/// index when no trailer is present.
pub fn parse_attachment_index(buf: &[u8], base: u64) -> Result<Vec<EmbeddedAttachment>> {
    let buf_len = buf.len() as u64;
    if buf_len < 15 {
        return Ok(Vec::new()); // too small for any trailer; no attachments
    }
    let stored = match buf[(buf_len - 8) as usize..].try_into() {
        Ok(b) => u64::from_le_bytes(b),
        Err(_) => return Ok(Vec::new()),
    };
    if stored < base || stored + 15 > base + buf_len {
        return Ok(Vec::new()); // trailer not inside this slice / absent
    }
    let ts = (stored - base) as usize;
    if &buf[ts..ts + 7] != ATTACHMENT_MAGIC {
        return Ok(Vec::new());
    }
    let mut pos = ts + 7;
    if pos + 4 > buf.len() {
        return Err(Error::Backend("truncated attachment index: no count".into()));
    }
    let count = match buf[pos..pos + 4].try_into() {
        Ok(b) => u32::from_le_bytes(b) as usize,
        Err(_) => return Err(Error::Backend("truncated attachment count".into())),
    };
    pos += 4;
    // The trailer indexes one sidecar per known kind — a count beyond that is
    // corruption, not a big attachment set; refuse before sizing anything.
    if count > 16 {
        return Err(Error::Backend(format!(
            "attachment index declares {count} entries; more than 16 is corruption"
        )));
    }
    fn need(buf: &[u8], pos: usize, n: usize, what: &str) -> Result<()> {
        if pos + n > buf.len() {
            return Err(Error::Backend(format!(
                "truncated attachment index while reading {what}"
            )));
        }
        Ok(())
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        need(buf, pos, 2, "kind length")?;
        let kind_len = match buf[pos..pos + 2].try_into() {
            Ok(b) => u16::from_le_bytes(b) as usize,
            Err(_) => return Err(Error::Backend("invalid kind length".into())),
        };
        pos += 2;
        need(buf, pos, kind_len, "kind name")?;
        let kind = String::from_utf8_lossy(&buf[pos..pos + kind_len]).into_owned();
        pos += kind_len;
        need(buf, pos, 16, "offset/size")?;
        let offset = match buf[pos..pos + 8].try_into() {
            Ok(b) => u64::from_le_bytes(b),
            Err(_) => return Err(Error::Backend("invalid offset".into())),
        };
        pos += 8;
        let size = match buf[pos..pos + 8].try_into() {
            Ok(b) => u64::from_le_bytes(b),
            Err(_) => return Err(Error::Backend("invalid size".into())),
        };
        pos += 8;
        need(buf, pos, 32, "sha256")?;
        let sha256 = match buf[pos..pos + 32].try_into() {
            Ok(b) => b,
            Err(_) => return Err(Error::Backend("invalid sha256".into())),
        };
        pos += 32;
        out.push(EmbeddedAttachment {
            kind,
            offset,
            size,
            sha256,
        });
    }
    Ok(out)
}

/// Discover the attachment index from any reader positioned anywhere in a
/// .grim file (the trailer start is stored in the final 8 bytes).
pub fn read_attachment_index<R: Read + Seek>(r: &mut R) -> Result<Vec<EmbeddedAttachment>> {
    let end = r.seek(SeekFrom::End(0))?;
    if end < 15 {
        return Ok(Vec::new());
    }
    r.seek(SeekFrom::Start(end - 8))?;
    let mut tb = [0u8; 8];
    r.read_exact(&mut tb)?;
    let trailer_start = u64::from_le_bytes(tb);
    if trailer_start >= end {
        return Ok(Vec::new());
    }
    r.seek(SeekFrom::Start(trailer_start))?;
    let mut buf = vec![0u8; (end - trailer_start) as usize];
    r.read_exact(&mut buf)?;
    parse_attachment_index(&buf, trailer_start)
}

/// Read the attachment index from a file on disk (tail read only — O(1) in
/// the file size). Works on any `.grim` carrier: the native GRIM container
/// and the GGUF-layout oxidizer output both leave the EOF trailer untouched.
pub fn attachment_index_from_file<P: AsRef<std::path::Path>>(
    path: P,
) -> Result<Vec<EmbeddedAttachment>> {
    let mut f = std::fs::File::open(path.as_ref()).map_err(|e| {
        Error::Backend(format!(
            "cannot open '{}' for attachment index: {e}",
            path.as_ref().display()
        ))
    })?;
    read_attachment_index(&mut f)
}

/// Extract one attachment from a file on disk to `dest`, SHA-verified, with
/// the same reuse rule as [`GrimProvider::extract_attachment`] (an existing
/// `dest` is kept only when it still hashes to the trailer's digest).
pub fn extract_attachment_from_file<P: AsRef<std::path::Path>, Q: AsRef<std::path::Path>>(
    path: P,
    kind: &str,
    dest: Q,
) -> Result<Option<std::path::PathBuf>> {
    let att = match attachment_index_from_file(path.as_ref())?
        .into_iter()
        .find(|a| a.kind == kind)
    {
        Some(a) => a,
        None => return Ok(None),
    };
    let dest = dest.as_ref();
    let reuse = std::fs::read(dest)
        .ok()
        .is_some_and(|existing| attachment_matches(&existing, &att));
    if !reuse {
        let mut f = std::fs::File::open(path.as_ref()).map_err(|e| {
            Error::Backend(format!(
                "cannot open '{}' for attachment extraction: {e}",
                path.as_ref().display()
            ))
        })?;
        let bytes = read_attachment_bytes(&mut f, &att)?;
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::Backend(format!("cannot create {}: {e}", parent.display()))
            })?;
        }
        std::fs::write(dest, &bytes)
            .map_err(|e| Error::Backend(format!("cannot write {}: {e}", dest.display())))?;
    }
    Ok(Some(dest.to_path_buf()))
}

/// SHA-256 gate shared by every attachment read path.
fn verify_attachment_sha(bytes: &[u8], att: &EmbeddedAttachment) -> Result<()> {
    if sha256_bytes(bytes) != att.sha256 {
        return Err(Error::Backend(format!(
            "attachment '{}' failed SHA-256 verification",
            att.kind
        )));
    }
    Ok(())
}

/// Whether `bytes` hash to the digest recorded in the trailer for `att` —
/// the reuse check for previously extracted attachments.
pub fn attachment_matches(bytes: &[u8], att: &EmbeddedAttachment) -> bool {
    sha256_bytes(bytes) == att.sha256
}

/// Read one attachment's bytes out of a FULL-file buffer (e.g. an mmap),
/// verifying SHA-256. Attachment offsets are absolute file offsets.
pub fn attachment_bytes_from_buf(buf: &[u8], att: &EmbeddedAttachment) -> Result<Vec<u8>> {
    let start = att.offset as usize;
    let end = start + att.size as usize;
    if end > buf.len() || start > end {
        return Err(Error::Backend(format!(
            "attachment '{}' range {start}..{end} exceeds file length {}",
            att.kind,
            buf.len()
        )));
    }
    let bytes = &buf[start..end];
    verify_attachment_sha(bytes, att)?;
    Ok(bytes.to_vec())
}

/// Read one attachment's bytes by kind, verifying SHA-256.
pub fn read_attachment_bytes<R: Read + Seek>(
    r: &mut R,
    att: &EmbeddedAttachment,
) -> Result<Vec<u8>> {
    r.seek(SeekFrom::Start(att.offset))?;
    let mut buf = vec![0u8; att.size as usize];
    r.read_exact(&mut buf)?;
    verify_attachment_sha(&buf, att)?;
    Ok(buf)
}

/// Symmetric uniform quantization of a single f32 value to `bpw` bits.
/// Returns a code in `[0, 2^bpw - 1]`. Used by [`pack_row_bpw`].
fn quantize_to_bpw(value: f32, bpw: u8) -> u8 {
    let bpw = bpw.clamp(1, 16);
    let levels = (1u32 << bpw) as f32;
    // Map [-1, 1] to [0, levels-1]; clamp outside.
    let normalized = (value.clamp(-1.0, 1.0) + 1.0) * 0.5;
    (normalized * (levels - 1.0)).round() as u8
}

/// Read a normals stream previously written by [`write_normals`].
/// Splits the payload at `codes_size()` and returns the codes and scales regions separately.
pub fn read_normals_split<R: Read + Seek>(
    reader: &mut R,
    payload_offset: u64,
    layout: &NormalsLayout,
) -> Result<NormalsPayload> {
    let codes_size = layout.codes_size();
    reader.seek(SeekFrom::Start(payload_offset))?;
    let mut codes = vec![0u8; codes_size as usize];
    reader.read_exact(&mut codes)?;

    let scales = if layout.has_scales() {
        let scale_size = layout.scale_size();
        let mut buf = vec![0u8; scale_size as usize];
        reader.read_exact(&mut buf)?;
        // Trim padding so callers see exactly row_count bytes.
        buf.truncate(layout.row_count as usize);
        buf
    } else {
        Vec::new()
    };

    Ok(NormalsPayload { codes, scales })
}

/// Read the raw (still-packed) normals bytes for one tensor.
/// The caller is responsible for dequantizing the packed bits according to `entry.base_bitwidth`.
pub fn read_normals<R: Read + Seek>(reader: &mut R, entry: &GrimTensorEntry) -> Result<Vec<u8>> {
    if entry.payload_size == 0 {
        return Ok(Vec::new());
    }
    reader.seek(SeekFrom::Start(entry.payload_offset))?;
    let mut buf = vec![0u8; entry.payload_size as usize];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

/// Read normals bytes, decompressing if the tensor's capability extension declares `PayloadCompression::Zstd`.
/// Phase 6 (spec D13).
pub fn read_normals_decompressing<R: Read + Seek>(
    reader: &mut R,
    entry: &GrimTensorEntry,
    compression: crate::spec::PayloadCompression,
) -> Result<Vec<u8>> {
    let raw = read_normals(reader, entry)?;
    if raw.is_empty() {
        return Ok(raw);
    }
    match compression {
        crate::spec::PayloadCompression::Raw => Ok(raw),
        crate::spec::PayloadCompression::Zstd => {
            #[cfg(not(target_vendor = "apple"))]
            {
                zstd::decode_all(raw.as_slice())
                    .map_err(|e| Error::Backend(format!("zstd decompress failed: {e}")))
            }
            #[cfg(target_vendor = "apple")]
            {
                let _ = raw;
                Err(Error::Backend(
                    "zstd-compressed payloads are not supported on macOS builds".into(),
                ))
            }
        }
    }
}

// Persistent KV-cache layout (WI-R4) - extends `GrimTensorEntry`

/// Wave64-aligned byte blob encoding for a compressed KV cache.
/// The on-disk KV region is a single Wave64-aligned byte blob pointed at by `GrimTensorEntry::kv_compressed_offset` /.
pub fn write_kv_block<W: Write>(w: &mut W, blob: &[u8]) -> Result<()> {
    w.write_all(blob)
        .map_err(|e| Error::Backend(format!("kv block write failed: {e}")))?;
    // Pad the KV blob to the next Wave64 segment boundary so
    // the next tensor's payload region stays Wave64-aligned (consistency with the normals/outlier payloads).
    let pad = align_wave64(blob.len() as u64) as usize - blob.len();
    if pad > 0 {
        w.write_all(&vec![0u8; pad])
            .map_err(|e| Error::Backend(format!("kv block pad failed: {e}")))?;
    }
    Ok(())
}

/// Read a previously-written KV blob back from the payload region.
/// Returns exactly `entry.kv_compressed_size` bytes starting at `entry.kv_compressed_offset`.
pub fn read_kv_block<R: Read + Seek>(reader: &mut R, entry: &GrimTensorEntry) -> Result<Vec<u8>> {
    if entry.kv_compressed_size == 0 {
        return Ok(Vec::new());
    }
    reader.seek(SeekFrom::Start(entry.kv_compressed_offset))?;
    let mut buf = vec![0u8; entry.kv_compressed_size as usize];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

impl GrimTensorEntry {
    /// Record the persistent-KV layout fields from a compressed KV block's shape, leaving the byte blob (`kv_compressed_offset`/`size`) to be set by the writer after payload offsets are computed.
    /// `rotated` reflects RotateKV-style pre-rotation; `bits_k`/`bits_v` are the per-head bit-widths (0 = inherit default).
    #[allow(clippy::too_many_arguments)]
    pub fn set_kv_layout(
        &mut self,
        present: bool,
        rotated: bool,
        bits_k: u8,
        bits_v: u8,
        eviction_map_offset: u64,
        eviction_map_size: u64,
        sink_fp16: bool,
        compressed_size: u64,
    ) {
        self.kv_present = u8::from(present);
        self.kv_rotated = u8::from(rotated);
        self.kv_bits_k = bits_k;
        self.kv_bits_v = bits_v;
        self.kv_eviction_map_offset = eviction_map_offset;
        self.kv_eviction_map_size = eviction_map_size;
        self.kv_sink_fp16 = u8::from(sink_fp16);
        self.kv_compressed_size = compressed_size;
        // `kv_compressed_offset` is computed during `GrimFile::write`.
    }
}

// Parsed file assembly + reader

/// Fully parsed native `.grim` file: header, metadata, tensor registry.
/// Raw payload bytes are not held in memory - use [`read_normals`] / [`read_outliers`] to lazily.
pub struct GrimFile {
    pub header: GrimHeader,
    pub metadata: crate::gguf::GrimMetadata,
    pub tensors: Vec<GrimTensorEntry>,
    /// Wavefront segment this file's payload offsets are aligned to (build-time
    /// property; derived from metadata on read, RDNA-first [`WaveSize::W32`] when unset).
    pub wave: WaveSize,
    pub tensors_by_name: HashMap<String, usize>,
    /// Optional per-tensor serialized KV-cache blobs (WI-R4).
    /// Keyed by tensor name; only present when a writer attached a compressed KV block via.
    pub kv_blobs: HashMap<String, Vec<u8>>,
}

impl GrimFile {
    /// Attach a serialized KV-cache blob for `tensor_name` (WI-R4).
    /// The blob is written into the payload region at `GrimFile::write` time; `entry.kv_compressed_offset` is assigned then.
    pub fn add_kv_blob(&mut self, tensor_name: impl Into<String>, blob: Vec<u8>) {
        self.kv_blobs.insert(tensor_name.into(), blob);
    }
}

impl GrimFile {
    /// Parse the header + JSON metadata + tensor registry from a reader.
    /// The reader's position after this call is at the start of the raw payload region.
    ///
    /// Version dispatch: a v2 container is parsed by
    /// [`crate::format_v2::GrimFileV2`] and projected onto this v1
    /// representation, so every existing provider and consumer keeps working.
    pub fn read<R: Read + Seek>(reader: &mut R) -> Result<Self> {
        // Peek the 5-byte magic, then rewind so each branch reads from a clean
        // stream. The prefix is validated before the version, as in
        // `GrimHeader::read_magic`.
        let start = reader
            .stream_position()
            .map_err(|e| Error::Backend(format!("Header read failed: {e}")))?;
        let mut peek = [0u8; 5];
        reader
            .read_exact(&mut peek)
            .map_err(|e| Error::Backend(format!("Header read failed: {e}")))?;
        reader
            .seek(SeekFrom::Start(start))
            .map_err(|e| Error::Backend(format!("Header read failed: {e}")))?;
        if peek[..4] == GRIM_MAGIC_PREFIX && peek[4] == GRIM_VERSION_V2 {
            let v2 = crate::format_v2::GrimFileV2::read(reader)?;
            return crate::format_v2::project_v2_to_v1(&v2);
        }

        let header = GrimHeader::read(reader)?;

        // Metadata JSON layer.
        let metadata = if header.metadata_len > 0 {
            if header.metadata_len > 100_000_000 {
                return Err(Error::Backend(format!(
                    "metadata_len {} exceeds safety cap",
                    header.metadata_len
                )));
            }
            let mut meta_buf = vec![0u8; header.metadata_len as usize];
            reader.read_exact(&mut meta_buf)?;
            let json: serde_json::Value = serde_json::from_slice(&meta_buf)
                .map_err(|e| Error::Backend(format!("invalid .grim metadata JSON: {e}")))?;
            crate::gguf::GrimMetadata::from_json(&json)
        } else {
            crate::gguf::GrimMetadata::default()
        };

        // Tensor registry.
        if header.num_tensors > 1_000_000 {
            return Err(Error::Backend(format!(
                ".grim header num_tensors {} exceeds safety limit",
                header.num_tensors
            )));
        }
        let mut tensors = Vec::with_capacity((header.num_tensors as usize).min(10_000));
        for _ in 0..header.num_tensors {
            tensors.push(GrimTensorEntry::read(reader)?);
        }
        let mut tensors_by_name = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            tensors_by_name.insert(t.name.clone(), i);
        }

        let wave = match metadata.wavefront_size {
            32 => WaveSize::W32,
            64 => WaveSize::W64,
            // Unset / unknown: RDNA-first default.
            _ => WaveSize::W32,
        };

        Ok(Self {
            header,
            metadata,
            tensors,
            tensors_by_name,
            kv_blobs: HashMap::new(),
            wave,
        })
    }

    /// Write the complete `.grim` file: header + JSON metadata + registry + payloads.
    /// Payload offsets (`payload_offset`, `outlier_offset`) in `tensors` are recomputed relative to the start of the payload.
    pub fn write<W: Write + Seek>(&self, w: &mut W) -> Result<Vec<GrimTensorEntry>> {
        let mut metadata = self.metadata.clone();
        metadata.has_kv_registry = Some(true);
        let metadata_json = metadata.to_json();
        let metadata_bytes = serde_json::to_vec(&metadata_json)
            .map_err(|e| Error::Backend(format!("metadata JSON serialize failed: {e}")))?;
        let metadata_len = metadata_bytes.len() as u64;

        let header = GrimHeader::new(self.tensors.len() as u32, metadata_len);
        header.write(w)?;
        w.write_all(&metadata_bytes)
            .map_err(|e| Error::Backend(format!("metadata write failed: {e}")))?;

        // Compute payload offsets relative to payload region start.
        let registry_byte_size: u64 = self.tensors.iter().map(registry_entry_size).sum();
        let payload_region_start = w
            .stream_position()
            .map_err(|e| Error::Backend(e.to_string()))?
            + registry_byte_size;

        let directio_align = std::env::var("GRIM_DIRECTIO_ALIGN").ok().as_deref() == Some("1");
        let mut offset = if directio_align {
            align_to_thp_pool(payload_region_start)
        } else {
            payload_region_start
        };
        let mut written_entries = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let mut entry = t.clone();
            entry.payload_offset = offset;
            offset += entry.payload_size;
            entry.outlier_offset = offset;
            offset += entry.outlier_count as u64 * OUTLIER_RECORD_BYTES as u64;
            // KV blob (WI-R4): appended after the outlier stream, then Wave64-aligned.
            // `kv_compressed_offset` is assigned here; `kv_compressed_size` was set by the caller via `GrimTensorEntry::set_kv_layout`.
            if entry.kv_present != 0 && entry.kv_compressed_size > 0 {
                entry.kv_compressed_offset = offset;
                offset += entry.kv_compressed_size;
                offset = align_to_segment(offset, self.wave.segment_bytes());
            }
            // Align next tensor to a wave segment boundary (or 4 KiB O_DIRECT unit).
            offset = if directio_align {
                align_to_directio_unit(offset)
            } else {
                align_to_segment(offset, self.wave.segment_bytes())
            };
            written_entries.push(entry);
        }

        for entry in &written_entries {
            entry.write(w)?;
        }

        // KV blobs (WI-R4) are emitted by the caller after `write`, using the assigned `kv_compressed_offset`.
        // This matches the existing pattern where the caller writes the normals payload at `payload_offset` using.

        Ok(written_entries)
    }

    /// Look up a tensor entry by name.
    pub fn tensor(&self, name: &str) -> Option<&GrimTensorEntry> {
        self.tensors_by_name.get(name).map(|&i| &self.tensors[i])
    }
}

/// Rewrite a `.grim` file's JSON metadata in place, preserving every payload byte (P1 §8: `preferred_dtype`, `gemm_backend`, `fp8`, `multi_gpu.strategy`, … tags written at train/save time).
/// The metadata region length changes shift every payload offset, so the file is rebuilt into.
pub fn rewrite_metadata<P: AsRef<std::path::Path>>(
    path: P,
    mutate: impl FnOnce(&mut crate::gguf::GrimMetadata),
) -> Result<()> {
    let path = path.as_ref();
    // A v2 file carries a sidecar directory that this v1 rebuild cannot
    // re-emit: delegate to the v2-native rewrite, which preserves it.
    {
        let mut probe = std::fs::File::open(path)
            .map_err(|e| Error::Backend(format!("rewrite_metadata open failed: {e}")))?;
        let mut magic = [0u8; 5];
        probe
            .read_exact(&mut magic)
            .map_err(|e| Error::Backend(format!("rewrite_metadata read failed: {e}")))?;
        if magic[..4] == GRIM_MAGIC_PREFIX && magic[4] == GRIM_VERSION_V2 {
            return crate::format_v2::rewrite_metadata_v2(path, mutate);
        }
    }
    let mut old_file = std::fs::File::open(path)
        .map_err(|e| Error::Backend(format!("rewrite_metadata open failed: {e}")))?;
    let mut grim = GrimFile::read(&mut old_file)?;
    let old_entries = grim.tensors.clone();
    mutate(&mut grim.metadata);

    let tmp_path = path.with_extension("grim.tmp");
    {
        let mut out = std::fs::File::create(&tmp_path)
            .map_err(|e| Error::Backend(format!("rewrite_metadata temp create failed: {e}")))?;
        let new_entries = grim.write(&mut out)?;

        for (old, new) in old_entries.iter().zip(new_entries.iter()) {
            let extents = [
                (old.payload_offset, new.payload_offset, old.payload_size),
                (
                    old.outlier_offset,
                    new.outlier_offset,
                    old.outlier_count as u64 * OUTLIER_RECORD_BYTES as u64,
                ),
                (
                    old.kv_compressed_offset,
                    new.kv_compressed_offset,
                    old.kv_compressed_size,
                ),
            ];
            for (old_off, new_off, len) in extents {
                if len == 0 || old_off == 0 {
                    continue;
                }
                old_file
                    .seek(std::io::SeekFrom::Start(old_off))
                    .map_err(|e| Error::Backend(e.to_string()))?;
                out.seek(std::io::SeekFrom::Start(new_off))
                    .map_err(|e| Error::Backend(e.to_string()))?;
                std::io::copy(&mut (&mut old_file).take(len), &mut out)
                    .map_err(|e| Error::Backend(format!("rewrite_metadata payload copy: {e}")))?;
            }
        }
        out.sync_all()
            .map_err(|e| Error::Backend(format!("rewrite_metadata sync: {e}")))?;
    }
    std::fs::rename(&tmp_path, path)
        .map_err(|e| Error::Backend(format!("rewrite_metadata rename: {e}")))?;
    Ok(())
}

/// On-disk byte size of one tensor registry entry (for offset computation).
fn registry_entry_size(entry: &GrimTensorEntry) -> u64 {
    let name_len = 2 + entry.name.len() as u64;
    let shape_len = 1 + entry.shape.len() as u64 * 4;
    let fixed = 1 + 8 + 8 + 4 + 8; // base_bitwidth + offsets + count + offset
    let kv_fields = 1 + 1 + 1 + 1 + 8 + 8 + 8 + 1 + 8 + 8; // 45 bytes
    name_len + shape_len + fixed + kv_fields
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_header_serialization() {
        let header = GrimHeader::new(42, 1024);
        let mut buf = Vec::new();
        header.write(&mut buf).unwrap();

        let mut reader = &buf[..];
        let decoded = GrimHeader::read(&mut reader).unwrap();
        assert_eq!(header, decoded);
    }

    #[test]
    fn test_tensor_entry_serialization() {
        let entry = GrimTensorEntry {
            name: "model.layers.0.self_attn.q_proj.weight".to_string(),
            shape: vec![4096, 4096],
            base_bitwidth: 3,
            payload_offset: 2048,
            payload_size: 1572864,
            outlier_count: 512,
            outlier_offset: 1574912,
            ..Default::default()
        };
        let mut buf = Vec::new();
        entry.write(&mut buf).unwrap();

        let mut reader = &buf[..];
        let decoded = GrimTensorEntry::read(&mut reader).unwrap();
        assert_eq!(entry, decoded);
    }

    #[test]
    fn outlier_encode_decode_round_trip() {
        let o = GrimOutlier {
            index: 12345,
            value: std::f32::consts::PI,
        };
        let encoded = o.encode();
        assert_eq!(encoded.len(), OUTLIER_RECORD_BYTES);
        let decoded = GrimOutlier::decode(&encoded).unwrap();
        assert_eq!(decoded.index, o.index);
        assert!(
            (decoded.value - o.value).abs() < 1e-2,
            "f16 round-trip: {} vs {}",
            decoded.value,
            o.value
        );
    }

    #[test]
    fn outlier_decode_rejects_short_buffer() {
        let short = [0u8; 3];
        assert!(GrimOutlier::decode(&short).is_err());
    }

    #[test]
    fn normals_packed_size_aligns_to_wave64_segment() {
        // 1000 elements at 4 bits = 500 bytes → rounds up to 1 segment (256 bytes is too small, so 2 segments = 512).
        let size = normals_packed_size(1000, 0, 4);
        assert_eq!(size, 512);
        assert_eq!(size % WAVE64_SEGMENT_BYTES as u64, 0);
    }

    #[test]
    fn normals_packed_size_for_wave_uses_half_segment_on_wave32() {
        // Same 1000 elements at 4 bits = 500 bytes, but a Wave32 segment is 128 bytes →
        // ceiling is 4 segments = 512 (identical); pick a payload that differs so the Wave64/Wave32 delineation is observable.
        let w64 = normals_packed_size(128, 0, 4); // 64 bytes → up to 256
        let w32 = normals_packed_size_for_wave(128, 0, 4, WaveSize::W32); // → up to 128
        assert_eq!(w64, WAVE64_SEGMENT_BYTES as u64);
        assert_eq!(w32, WAVE32_SEGMENT_BYTES as u64);
        assert_eq!(w32 * 2, w64);
        // Default normals_packed_size stays Wave64.
        assert_eq!(w64, normals_packed_size(128, 0, 4));
    }

    #[test]
    fn wave_size_from_gcn_picks_wave32_default_and_wave64_only_for_cdna() {
        // RDNA2/3/4 → Wave32 (the project default).
        let w32 = WaveSize::from_gcn("gfx1036");
        let w32b = WaveSize::from_gcn("gfx1100");
        let w32c = WaveSize::from_gcn("gfx1201");
        // CDNA → Wave64 (opt-in via GCN).
        let w64 = WaveSize::from_gcn("gfx90a");
        // Unknown / "all" / "auto" → Wave32 by default.
        let w32d = WaveSize::from_gcn("all");
        let w32e = WaveSize::from_gcn("auto");
        let w32f = WaveSize::from_gcn("nonexistent-arch");
        assert_eq!(w32, WaveSize::W32);
        assert_eq!(w32b, WaveSize::W32);
        assert_eq!(w32c, WaveSize::W32);
        assert_eq!(w64, WaveSize::W64);
        assert_eq!(w32d, WaveSize::W32);
        assert_eq!(w32e, WaveSize::W32);
        assert_eq!(w32f, WaveSize::W32);
        // Wave32 maps to double the lanes of Wave64 (64 vs 32) and half the segment.
        assert_eq!(WaveSize::W64.wave_width(), 64);
        assert_eq!(WaveSize::W32.wave_width(), 32);
        assert_eq!(
            WaveSize::W32.segment_bytes() * 2,
            WaveSize::W64.segment_bytes()
        );
    }

    #[test]
    fn normals_packed_size_subtracts_outliers() {
        let without = normals_packed_size(1000, 0, 4);
        let with = normals_packed_size(1000, 200, 4);
        // 200 fewer elements → fewer bits → same or smaller packed size.
        assert!(with <= without);
    }

    /// Phase 2: a legacy layout (no scales) computes the same payload
    /// size as the original `normals_packed_size` function.
    #[test]
    fn normals_layout_legacy_matches_packed_size() {
        let legacy = NormalsLayout::legacy(1000, 0, 4);
        assert_eq!(legacy.codes_size(), normals_packed_size(1000, 0, 4));
        assert_eq!(legacy.scale_size(), 0);
        assert_eq!(legacy.payload_size(), normals_packed_size(1000, 0, 4));
        assert!(!legacy.has_scales());
    }

    /// Phase 2: a with-scales layout adds a Wave64-aligned scale region
    /// on top of the codes region.
    #[test]
    fn normals_layout_with_scales_adds_aligned_scale_region() {
        let layout = NormalsLayout::with_scales(1000, 0, 4, 30);
        // 30 rows → 30 bytes of scale, rounded up to one 256-byte segment.
        assert_eq!(layout.scale_size(), 256);
        assert_eq!(layout.payload_size(), layout.codes_size() + 256);
        assert!(layout.has_scales());
    }

    /// Phase 2: write_normals + read_normals_split round-trip a codes +
    /// scales payload through an in-memory buffer.
    #[test]
    fn write_then_read_normals_split_round_trips() {
        let layout = NormalsLayout::with_scales(256, 0, 4, 4);
        let codes = vec![0xABu8; layout.codes_size() as usize];
        let scales = vec![0x12u8, 0x34, 0x56, 0x78];

        let mut buf = Vec::new();
        write_normals(&mut buf, &layout, &codes, &scales).expect("write");

        let mut cursor = std::io::Cursor::new(&buf[..]);
        let payload = read_normals_split(&mut cursor, 0, &layout).expect("read");
        assert_eq!(payload.codes, codes);
        assert_eq!(payload.scales, scales);
    }

    /// Phase 2: write_normals rejects a scales buffer whose length does
    /// not match the declared row_count.
    #[test]
    fn write_normals_rejects_wrong_scales_length() {
        let layout = NormalsLayout::with_scales(256, 0, 4, 4);
        let codes = vec![0u8; layout.codes_size() as usize];
        let wrong_scales = vec![0u8; 3]; // expected 4
        let mut buf = Vec::new();
        let res = write_normals(&mut buf, &layout, &codes, &wrong_scales);
        assert!(res.is_err());
    }

    /// Phase 2: a legacy layout has no scales region -
    /// write_normals accepts an empty scales buffer and read_normals_split returns empty scales.
    #[test]
    fn write_then_read_normals_legacy_has_no_scales() {
        let layout = NormalsLayout::legacy(256, 0, 4);
        let codes = vec![0xCDu8; layout.codes_size() as usize];

        let mut buf = Vec::new();
        write_normals(&mut buf, &layout, &codes, &[]).expect("write");

        let mut cursor = std::io::Cursor::new(&buf[..]);
        let payload = read_normals_split(&mut cursor, 0, &layout).expect("read");
        assert_eq!(payload.codes, codes);
        assert!(payload.scales.is_empty());
    }

    /// Phase 3: a mixed-bpw layout computes codes_size as the sum of
    /// per-row Wave64-aligned segments, each at its own bpw.
    #[test]
    fn normals_layout_mixed_bpw_sums_per_row_segments() {
        // Two rows: 8 elements each, bpw 2 and 6.
        let layout = NormalsLayout::with_mixed_bpw(16, 0, 2, 8, vec![2, 6]);
        assert!(layout.is_mixed_bpw());

        // Row 0: 8 elem × 2 bits = 16 bits = 2 bytes → align_wave64(2) = 256.
        // Row 1: 8 elem × 6 bits = 48 bits = 6 bytes → align_wave64(6) = 256.
        let row_sizes = layout.row_codes_sizes();
        assert_eq!(row_sizes, vec![256, 256]);
        assert_eq!(layout.codes_size(), 512);
    }

    /// Phase 3: mixed-bpw layout's total size is between uniform-min and uniform-max at
    /// the same element count, for realistic tensor sizes where Wave64 padding is negligible.
    #[test]
    fn normals_layout_mixed_bpw_size_between_uniform_bounds() {
        // 2 rows × 4096 elements each = 8192 total.
        // Wave64 alignment is negligible here, so the mixed size sits between uniform-2 and uniform-6 as.
        let total = 8192;
        let row_stride = 4096u64;
        let uniform_2 = NormalsLayout::legacy(total, 0, 2).codes_size();
        let uniform_6 = NormalsLayout::legacy(total, 0, 6).codes_size();
        let mixed = NormalsLayout::with_mixed_bpw(total, 0, 2, row_stride, vec![2, 6]).codes_size();
        assert!(
            uniform_2 <= mixed && mixed <= uniform_6,
            "mixed {} should be between uniform-2 {} and uniform-6 {}",
            mixed,
            uniform_2,
            uniform_6
        );
    }

    /// Phase 3: pack_row_bpw lays out a single row of 8 f32 values at 4
    /// bits each, producing exactly 4 bytes of packed codes followed by Wave64 alignment padding.
    #[test]
    fn pack_row_bpw_packs_eight_values_at_4_bits() {
        let values = vec![-1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, -0.25, 0.75];
        let mut out = Vec::new();
        pack_row_bpw(&mut out, &values, 4);

        // 8 values × 4 bits = 32 bits = 4 bytes of packed codes, then
        // aligned up to 256.
        assert!(out.len() >= 4);
        assert_eq!(out.len() % WAVE64_SEGMENT_BYTES, 0);

        // First value -1.0 maps to code 0; second -0.5 to code 5 (in a 16-level grid: (-0.5+1)*0.5*15 = 3.75 → 4).
        // High nibble of byte 0 should be 0, low nibble should be the second code.
        assert_eq!(out[0] >> 4, 0, "first code must be 0 for value -1.0");
    }

    /// Phase 3: pack_row_bpw handles the straddle case where bpw doesn't
    /// evenly divide 8 bits (e.g. bpw=3 with 5 values spans 2 bytes).
    #[test]
    fn pack_row_bpw_handles_3bit_straddle() {
        let values = vec![1.0f32; 5]; // all-ones input → max code
        let mut out = Vec::new();
        pack_row_bpw(&mut out, &values, 3);
        // 5 values × 3 bits = 15 bits = 2 bytes.
        assert!(out.len() >= 2);
    }

    /// Phase 4: an absent backup (bpw=0) has zero size and writes nothing.
    #[test]
    fn backup_layout_absent_has_zero_size() {
        let absent = BackupLayout::new(1024, 0, 0);
        assert!(!absent.is_present());
        assert_eq!(absent.codes_size(), 0);
        assert_eq!(absent.scale_size(), 0);
        assert_eq!(absent.payload_size(), 0);
    }

    /// Phase 4: a present 8-bit backup with per-row scales computes
    /// Wave64-aligned codes + scales regions.
    #[test]
    fn backup_layout_present_computes_aligned_sizes() {
        let layout = BackupLayout::new(4096, 8, 16);
        assert!(layout.is_present());
        // 4096 × 8 bits = 4096 bytes → already Wave64-aligned.
        assert_eq!(layout.codes_size(), 4096);
        // 16 rows × 1 byte = 16 bytes → aligned to 256.
        assert_eq!(layout.scale_size(), 256);
    }

    /// Phase 4: write_backup + read_backup round-trip a codes + scales
    /// payload through an in-memory buffer.
    #[test]
    fn write_then_read_backup_round_trips() {
        let layout = BackupLayout::new(256, 8, 4);
        let codes = vec![0x77u8; layout.codes_size() as usize];
        let scales = vec![0x11, 0x22, 0x33, 0x44];

        let mut buf = Vec::new();
        write_backup(&mut buf, &layout, &codes, &scales).expect("write");

        let mut cursor = std::io::Cursor::new(&buf[..]);
        let payload = read_backup(&mut cursor, 0, &layout).expect("read");
        assert_eq!(payload.codes, codes);
        assert_eq!(payload.scales, scales);
    }

    /// Phase 4: write_backup accepts an absent layout (bpw=0) and writes
    /// nothing; read_backup on an absent layout returns empty payload.
    #[test]
    fn write_then_read_backup_absent_is_noop() {
        let absent = BackupLayout::new(0, 0, 0);
        let mut buf = Vec::new();
        write_backup(&mut buf, &absent, &[], &[]).expect("write");
        assert!(buf.is_empty());

        let mut cursor = std::io::Cursor::new(&buf[..]);
        let payload = read_backup(&mut cursor, 0, &absent).expect("read");
        assert!(payload.codes.is_empty());
        assert!(payload.scales.is_empty());
    }

    /// Phase 6 (D13): when compression == Raw, the decompressing reader
    /// returns the bytes verbatim — same as `read_normals`.
    #[test]
    fn read_normals_decompressing_raw_passes_through() {
        use crate::spec::PayloadCompression;
        let original = vec![0xABu8; 512];
        let entry = GrimTensorEntry {
            name: "x".into(),
            shape: vec![128],
            base_bitwidth: 4,
            payload_offset: 0,
            payload_size: original.len() as u64,
            outlier_count: 0,
            outlier_offset: 0,
            ..Default::default()
        };
        let mut cursor = std::io::Cursor::new(&original[..]);
        let out = read_normals_decompressing(&mut cursor, &entry, PayloadCompression::Raw)
            .expect("read raw");
        assert_eq!(out, original);
    }

    /// Phase 6 (D13): when compression == Zstd, the decompressing reader
    /// returns the original payload bytes after zstd round-trip.
    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn read_normals_decompressing_zstd_round_trips() {
        use crate::spec::PayloadCompression;
        // Highly compressible payload so zstd shrinks it.
        let original = vec![0xCDu8; 4096];
        let compressed = zstd::encode_all(original.as_slice(), 3).expect("compress");

        let entry = GrimTensorEntry {
            name: "x".into(),
            shape: vec![1024],
            base_bitwidth: 4,
            payload_offset: 0,
            payload_size: compressed.len() as u64,
            outlier_count: 0,
            outlier_offset: 0,
            ..Default::default()
        };
        let mut cursor = std::io::Cursor::new(&compressed[..]);
        let out = read_normals_decompressing(&mut cursor, &entry, PayloadCompression::Zstd)
            .expect("decompress");
        assert_eq!(out, original);
    }

    #[test]
    fn grim_file_round_trip_with_metadata_and_tensors() {
        use crate::gguf::{GrimMetadata, GrimRocmlProfile};
        use std::io::Cursor;

        let metadata = GrimMetadata {
            magic: Some("grim-v1".into()),
            quant_version: Some(1),
            rocml_profile: GrimRocmlProfile::Rdna3,
            wavefront_size: 64,
            target_gcn: Some("gfx1100".into()),
            ..Default::default()
        };

        let tensor = GrimTensorEntry {
            name: "layer.0.weight".into(),
            shape: vec![128, 128],
            base_bitwidth: 4,
            payload_offset: 0,
            payload_size: 512,
            outlier_count: 2,
            outlier_offset: 0,
            ..Default::default()
        };

        let file = GrimFile {
            header: GrimHeader::new(1, 0),
            metadata,
            tensors: vec![tensor],
            tensors_by_name: HashMap::new(),
            kv_blobs: HashMap::new(),
            wave: WaveSize::W64,
        };

        let mut buf = Vec::new();
        let mut cursor = Cursor::new(&mut buf);
        let written = file.write(&mut cursor).unwrap();

        // Now read back.
        let mut reader = Cursor::new(&buf[..]);
        let restored = GrimFile::read(&mut reader).unwrap();
        assert_eq!(restored.header.num_tensors, 1);
        assert_eq!(restored.metadata.magic.as_deref(), Some("grim-v1"));
        assert_eq!(restored.metadata.target_gcn.as_deref(), Some("gfx1100"));
        assert_eq!(restored.tensors.len(), 1);
        assert_eq!(restored.tensors[0].name, "layer.0.weight");
        assert_eq!(restored.tensors[0].base_bitwidth, 4);

        // Offsets should have been recomputed and be non-zero.
        assert!(written[0].payload_offset > 0);
        assert!(written[0].outlier_offset >= written[0].payload_offset + written[0].payload_size);

        // tensor() lookup works.
        assert!(restored.tensor("layer.0.weight").is_some());
        assert!(restored.tensor("nonexistent").is_none());
    }

    /// P1 §8: `rewrite_metadata` splices new tags into an on-disk `.grim`
    /// file while preserving every payload/outlier byte at the recomputed offsets.
    #[test]
    fn rewrite_metadata_updates_tags_and_preserves_payloads() {
        use crate::gguf::{GrimMetadata, GrimRocmlProfile};
        use std::io::{Cursor, Seek, SeekFrom, Write};

        let metadata = GrimMetadata {
            magic: Some("grim-v1".into()),
            rocml_profile: GrimRocmlProfile::Rdna3,
            ..Default::default()
        };
        let tensor = GrimTensorEntry {
            name: "layer.0.weight".into(),
            shape: vec![64, 64],
            base_bitwidth: 4,
            payload_size: 256,
            outlier_count: 4,
            ..Default::default()
        };
        let file = GrimFile {
            header: GrimHeader::new(1, 0),
            metadata,
            tensors: vec![tensor],
            tensors_by_name: HashMap::new(),
            kv_blobs: HashMap::new(),
            wave: WaveSize::W64,
        };

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.grim");
        {
            let mut out = std::fs::File::create(&path).unwrap();
            let written = file.write(&mut out).unwrap();
            let e = &written[0];
            let payload: Vec<u8> = (0u8..255).cycle().take(256).collect();
            let outliers: Vec<u8> = (200u8..=255)
                .cycle()
                .take(4 * OUTLIER_RECORD_BYTES)
                .collect();
            out.seek(SeekFrom::Start(e.payload_offset)).unwrap();
            out.write_all(&payload).unwrap();
            out.seek(SeekFrom::Start(e.outlier_offset)).unwrap();
            out.write_all(&outliers).unwrap();
            let _ = Cursor::new(&payload);
        }

        // Grow the metadata (longer than the original) so offsets must shift.
        grim_test_rewrite(&path);

        let mut f = std::fs::File::open(&path).unwrap();
        let restored = GrimFile::read(&mut f).unwrap();
        assert_eq!(restored.metadata.preferred_dtype.as_deref(), Some("bf16"));
        assert_eq!(restored.metadata.gemm_backend.as_deref(), Some("rocblas"));
        assert_eq!(restored.metadata.fp8, Some(false));
        assert_eq!(
            restored.metadata.multi_gpu_strategy.as_deref(),
            Some("replica-dp")
        );

        use std::io::Read;
        let e = &restored.tensors[0];
        let mut payload = vec![0u8; e.payload_size as usize];
        f.seek(SeekFrom::Start(e.payload_offset)).unwrap();
        f.read_exact(&mut payload).unwrap();
        assert_eq!(payload, (0u8..255).cycle().take(256).collect::<Vec<_>>());
        let mut outliers = vec![0u8; e.outlier_count as usize * OUTLIER_RECORD_BYTES];
        f.seek(SeekFrom::Start(e.outlier_offset)).unwrap();
        f.read_exact(&mut outliers).unwrap();
        assert_eq!(
            outliers,
            (200u8..=255)
                .cycle()
                .take(4 * OUTLIER_RECORD_BYTES)
                .collect::<Vec<_>>()
        );
    }

    // Helper kept separate so the test body stays readable.
    fn grim_test_rewrite(path: &std::path::Path) {
        rewrite_metadata(path, |m| {
            m.preferred_dtype = Some("bf16".into());
            m.gemm_backend = Some("rocblas".into());
            m.fp8 = Some(false);
            m.multi_gpu_strategy = Some("replica-dp".into());
        })
        .unwrap();
    }

    /// WI-R4: a compressed KV block written via `GrimFile::add_kv_blob` + `set_kv_layout` round-trips byte-identically,
    /// and a reloaded session sees `kv_present == 1` with the same blob.
    #[test]
    fn kv_block_round_trips_byte_identical() {
        use crate::gguf::GrimMetadata;
        use std::io::Cursor;

        let blob: Vec<u8> = (0u8..=255).cycle().take(1024).collect();

        let mut tensor = GrimTensorEntry {
            name: "model.layers.0.self_attn.k_proj.weight".into(),
            shape: vec![32, 128, 128],
            base_bitwidth: 4,
            payload_offset: 0,
            payload_size: 512,
            outlier_count: 0,
            outlier_offset: 0,
            ..Default::default()
        };
        tensor.set_kv_layout(
            true,  // present
            true,  // rotated (RotateKV-style)
            3,     // bits_k
            4,     // bits_v
            0,     // eviction_map_offset
            0,     // eviction_map_size
            false, // sink_fp16
            blob.len() as u64,
        );

        let mut file = GrimFile {
            header: GrimHeader::new(1, 0),
            metadata: GrimMetadata {
                magic: Some("grim-v1".into()),
                kv_layout_optimized: Some(true),
                ..Default::default()
            },
            tensors: vec![tensor],
            tensors_by_name: HashMap::new(),
            kv_blobs: HashMap::new(),
            wave: WaveSize::W64,
        };
        file.add_kv_blob("model.layers.0.self_attn.k_proj.weight", blob.clone());

        let mut buf = Vec::new();
        let mut cursor = Cursor::new(&mut buf);
        let written = file.write(&mut cursor).unwrap();

        // The caller (matching the normals-payload pattern) writes the KV
        // blob at the assigned offset.
        let e = &written[0];
        cursor
            .seek(SeekFrom::Start(e.kv_compressed_offset))
            .unwrap();
        write_kv_block(&mut cursor, &blob).unwrap();

        // Read back.
        let mut reader = Cursor::new(&buf[..]);
        let restored = GrimFile::read(&mut reader).unwrap();
        let e = &restored.tensors[0];
        assert_eq!(e.kv_present, 1);
        assert_eq!(e.kv_rotated, 1);
        assert_eq!(e.kv_bits_k, 3);
        assert_eq!(e.kv_bits_v, 4);
        assert_eq!(e.kv_compressed_size, blob.len() as u64);
        assert!(e.kv_compressed_offset > 0);

        // The blob must be byte-identical to what we wrote.
        let mut rb = Cursor::new(&buf[..]);
        let read_back = read_kv_block(&mut rb, e).unwrap();
        // `read_kv_block` returns exactly kv_compressed_size bytes; the
        // trailing Wave64 padding is included, so compare the prefix.
        assert_eq!(&read_back[..blob.len()], &blob[..]);
    }

    /// WI-R4: a legacy V2 file (no KV region) reads back with `kv_present == 0`
    /// and an empty KV blob — back-compat invariant.
    #[test]
    fn legacy_file_reads_kv_present_zero() {
        use crate::gguf::GrimMetadata;
        use std::io::Cursor;

        let tensor = GrimTensorEntry {
            name: "legacy.weight".into(),
            shape: vec![128, 128],
            base_bitwidth: 4,
            payload_offset: 0,
            payload_size: 512,
            ..Default::default()
        };
        let file = GrimFile {
            header: GrimHeader::new(1, 0),
            metadata: GrimMetadata::default(),
            tensors: vec![tensor],
            tensors_by_name: HashMap::new(),
            kv_blobs: HashMap::new(),
            wave: WaveSize::W64,
        };
        let mut buf = Vec::new();
        let mut cursor = Cursor::new(&mut buf);
        file.write(&mut cursor).unwrap();

        let mut reader = Cursor::new(&buf[..]);
        let restored = GrimFile::read(&mut reader).unwrap();
        assert_eq!(restored.tensors[0].kv_present, 0);
        assert_eq!(restored.tensors[0].kv_compressed_size, 0);
    }

    /// Asserts exact binary byte layout for `GrimHeader::write` (magic 'GRIM', LE version, LE num_tensors, LE metadata_len).
    #[test]
    fn test_header_exact_binary_layout() {
        let header = GrimHeader::new(3, 100);
        let mut buf = Vec::new();
        header.write(&mut buf).unwrap();
        assert_eq!(
            buf,
            vec![
                b'G', b'R', b'I', b'M', 1, // Magic (5 bytes: FUCKING_SORCERY)
                100, 0, 0, 0, 0, 0, 0, 0, // metadata_len = 100 (u64 LE)
                3, 0, 0, 0, // num_tensors = 3 (u32 LE)
            ]
        );
    }

    /// Verifies `GrimHeader::read` rejects invalid magic bytes.
    #[test]
    fn test_header_read_rejects_bad_magic() {
        let bad_buf = vec![b'B', b'A', b'D', b'M', 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
        let mut reader = &bad_buf[..];
        let err = GrimHeader::read(&mut reader);
        assert!(err.is_err(), "Header read must reject invalid magic bytes");
    }

    /// Verifies `GrimHeader::read` rejects unsupported format versions.
    #[test]
    fn test_header_read_rejects_unsupported_version() {
        let bad_ver_buf = vec![
            b'G', b'R', b'I', b'M', 99, 0, 0, 0, // Unsupported version 99
            1, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut reader = &bad_ver_buf[..];
        let err = GrimHeader::read(&mut reader);
        assert!(
            err.is_err(),
            "Header read must reject unsupported format version"
        );
    }

    /// The 4-byte prefix identifies a grim container even when the version is
    /// one this reader path cannot parse: v2 is recognized by `read_magic`,
    /// then `read` routes it to the version-dispatching entry instead of
    /// reporting a magic mismatch.
    #[test]
    fn test_header_read_recognizes_v2_and_routes_it() {
        let v2 = [
            b'G', b'R', b'I', b'M', GRIM_VERSION_V2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut r = &v2[..];
        assert_eq!(GrimHeader::read_magic(&mut r).unwrap()[4], GRIM_VERSION_V2);

        let mut r = &v2[..];
        let err = GrimHeader::read(&mut r).unwrap_err().to_string();
        assert!(err.contains("version-dispatching"), "{err}");
    }

    /// An unknown version is named as such - never misreported as bad magic.
    #[test]
    fn test_header_read_names_an_unknown_version() {
        let v99 = [
            b'G', b'R', b'I', b'M', 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut r = &v99[..];
        let err = GrimHeader::read_magic(&mut r).unwrap_err().to_string();
        assert!(err.contains("container version 99"), "{err}");
    }

    /// Tests bit-exact F16 conversion in `GrimOutlier::encode` and `decode` across extreme floats.
    #[test]
    fn test_outlier_f16_bit_exact_encoding() {
        let test_cases = vec![
            (0u32, 0.0f32),
            (100, -0.0f32),
            (1024, 1.0f32),
            (4096, -1.0f32),
            (65535, 65504.0f32),             // Max finite F16
            (100000, 0.000_061_035_156_f32), // Min positive normalized F16 (2^-14)
        ];

        for (index, val) in test_cases {
            let outlier = GrimOutlier { index, value: val };
            let encoded = outlier.encode();
            assert_eq!(encoded.len(), 6);
            let idx_read = u32::from_le_bytes(encoded[0..4].try_into().unwrap());
            assert_eq!(idx_read, index);

            let decoded = GrimOutlier::decode(&encoded).expect("decode outlier");
            assert_eq!(decoded.index, index);
            if val == 0.0 {
                assert_eq!(decoded.value, 0.0);
            } else {
                let rel_err = (decoded.value - val).abs() / val.abs();
                assert!(
                    rel_err < 1e-3,
                    "Outlier F16 round-trip error too large for {}: got {} vs want {}",
                    val,
                    decoded.value,
                    val
                );
            }
        }
    }

    // --- embedded sidecar attachments (GRIMATT trailer) ---

    #[test]
    fn attachment_trailer_round_trips_three_kinds() {
        use std::io::Write as _;
        let blobs: Vec<(String, Vec<u8>)> = vec![
            ("mmproj".into(), vec![0xAA; 1000]),
            ("imatrix".into(), b"gguf-imatrix-payload".to_vec()),
            ("mtp".into(), vec![0x55; 77]),
        ];
        let mut cur = std::io::Cursor::new(Vec::<u8>::new());
        // Leading bytes so attachment offsets must be absolute, not relative.
        cur.write_all(&[0u8; 123]).unwrap();
        let n = write_attachments(&mut cur, &blobs).unwrap();
        assert_eq!(n, 3);

        cur.set_position(0);
        let idx = read_attachment_index(&mut cur).unwrap();
        assert_eq!(idx.len(), 3);
        for (i, (kind, bytes)) in blobs.iter().enumerate() {
            assert_eq!(&idx[i].kind, kind);
            assert_eq!(idx[i].size, bytes.len() as u64);
            cur.set_position(0);
            let got = read_attachment_bytes(&mut cur, &idx[i]).unwrap();
            assert_eq!(&got, bytes);
        }
    }

    #[test]
    fn attachment_corruption_fails_sha_verification() {
        use std::io::Write as _;
        let mut cur = std::io::Cursor::new(Vec::<u8>::new());
        cur.write_all(&[0u8; 10]).unwrap();
        write_attachments(&mut cur, &[("mtp".to_string(), vec![1u8; 64])]).unwrap();
        cur.set_position(0);
        let idx = read_attachment_index(&mut cur).unwrap();
        assert_eq!(idx.len(), 1);

        let mut data = cur.into_inner();
        let off = idx[0].offset as usize;
        data[off + 3] ^= 0xFF; // flip one payload byte in place
        let mut cur2 = std::io::Cursor::new(data);
        let err = read_attachment_bytes(&mut cur2, &idx[0])
            .err()
            .expect("corrupted attachment must fail SHA verification");
        let msg = format!("{err}");
        assert!(msg.contains("SHA-256"), "error should name the gate: {msg}");
        assert!(msg.contains("mtp"), "error should name the kind: {msg}");
    }

    #[test]
    fn attachment_index_empty_for_trailerless_file() {
        let mut plain = std::io::Cursor::new(vec![7u8; 64]);
        assert!(read_attachment_index(&mut plain).unwrap().is_empty());
        let mut tiny = std::io::Cursor::new(vec![1u8; 8]);
        assert!(read_attachment_index(&mut tiny).unwrap().is_empty());
    }
}

/// 4 KiB (`4096 B`) movement-unit alignment required for zero-bounce Linux `O_DIRECT`
/// NVMe reads of MoE experts and paged KV blocks (derived from Radiance `RAD_ALIGN_UNIT`).
pub const GRIM_ALIGN_DIRECTIO_UNIT: u64 = 4096;

/// 2 MiB (`2_097_152 B`) data-section pool alignment so `mmap` and pinned host pools
/// back weights with 2 MiB Transparent Huge Pages (THP), cutting TLB misses by 512× (`RAD_ALIGN_POOL`).
pub const GRIM_ALIGN_THP_POOL: u64 = 2 * 1024 * 1024;

/// Round `offset` up to a 4 KiB (`O_DIRECT`) movement-unit boundary.
#[inline]
pub const fn align_to_directio_unit(offset: u64) -> u64 {
    offset.div_ceil(GRIM_ALIGN_DIRECTIO_UNIT) * GRIM_ALIGN_DIRECTIO_UNIT
}

/// Round `offset` up to a 2 MiB (`THP`) data-pool boundary.
#[inline]
pub const fn align_to_thp_pool(offset: u64) -> u64 {
    offset.div_ceil(GRIM_ALIGN_THP_POOL) * GRIM_ALIGN_THP_POOL
}

/// Calibration-derived MoE expert activation share (`(layer, expert, share)`),
/// stored in the `"expert_priors"` `.grim` trailer attachment to warm-start `MoeResidentBudget`
/// before token 0 is decoded (derived from Radiance `RadFileProfile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertPriorEntry {
    pub layer: u32,
    pub expert: u32,
    pub share: f32,
}

/// Encode a slice of [`ExpertPriorEntry`] into little-endian binary (`12 bytes` per entry).
pub fn encode_expert_priors(priors: &[ExpertPriorEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(priors.len() * 12);
    for p in priors {
        out.extend_from_slice(&p.layer.to_le_bytes());
        out.extend_from_slice(&p.expert.to_le_bytes());
        out.extend_from_slice(&p.share.to_le_bytes());
    }
    out
}

/// Decode a slice of [`ExpertPriorEntry`] from little-endian binary (`12 bytes` per entry).
pub fn decode_expert_priors(bytes: &[u8]) -> Result<Vec<ExpertPriorEntry>> {
    if bytes.len() % 12 != 0 {
        return Err(Error::Backend(format!(
            "expert_priors payload length {} is not a multiple of 12",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 12);
    for chunk in bytes.chunks_exact(12) {
        let layer = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let expert = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let share = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        out.push(ExpertPriorEntry {
            layer,
            expert,
            share,
        });
    }
    Ok(out)
}

/// Read and decode the optional `"expert_priors"` trailer attachment from a `.grim` file.
pub fn read_expert_priors_from_file<P: AsRef<std::path::Path>>(
    path: P,
) -> Result<Option<Vec<ExpertPriorEntry>>> {
    let atts = attachment_index_from_file(&path)?;
    let Some(att) = atts.iter().find(|a| a.kind == "expert_priors") else {
        return Ok(None);
    };
    let buf = std::fs::read(path.as_ref())?;
    let bytes = attachment_bytes_from_buf(&buf, att)?;
    Ok(Some(decode_expert_priors(&bytes)?))
}
