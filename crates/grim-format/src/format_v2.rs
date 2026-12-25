//! `.grim` container **v2**: self-describing layout.
//!
//! The v1 container is a 17-byte header, a JSON metadata layer, a fixed tensor
//! registry and raw payloads. v2 keeps the JSON metadata and the payload model
//! but makes each tensor self-describing:
//!
//! - a fixed 128-byte header with section offsets and a CRC-32;
//! - a tagged tensor descriptor (`form_id`, `layout_id`, flags) instead of a
//!   single `base_bitwidth` byte;
//! - a length-prefixed TLV extension record per tensor;
//! - a sidecar directory (four kinds: vision, mtp, loop, lora).
//!
//! Readers project a v2 file onto the v1 in-memory [`GrimFile`] so that every
//! existing provider and consumer keeps working during the transition.

use grim_tensor::error::{Error, Result};
use std::io::{Read, Seek, SeekFrom, Write};

use crate::format::{
    align_to_segment, GrimHeader, GrimTensorEntry, WaveSize, GRIM_MAGIC_PREFIX, GRIM_VERSION_V2,
};

/// Fixed size of the v2 header, in bytes.
pub const GRIM_V2_HEADER_SIZE: u32 = 128;

/// v2 header flags.
pub mod header_flags {
    /// The file carries at least one sidecar (directory is non-empty).
    pub const SIDECARS_PRESENT: u16 = 1 << 0;
    /// Payload offsets use 2 MiB / 4 KiB direct-I/O alignment.
    pub const DIRECTIO_ALIGNED: u16 = 1 << 1;
}

/// Fixed 128-byte v2 header.
///
/// Wire layout (all little-endian):
///
/// | off | size | field |
/// |----:|-----:|-------|
/// | 0 | 4 | magic `"GRIM"` |
/// | 4 | 2 | version = 2 |
/// | 6 | 2 | flags |
/// | 8 | 4 | header_size = 128 |
/// | 12 | 4 | CRC-32 over the 128-byte header with this field zeroed |
/// | 16 | 8 | metadata_off |
/// | 24 | 8 | metadata_len |
/// | 32 | 8 | tensor_dir_off |
/// | 40 | 8 | tensor_dir_len |
/// | 48 | 8 | ext_table_off |
/// | 56 | 8 | ext_table_len |
/// | 64 | 8 | sidecar_dir_off |
/// | 72 | 8 | sidecar_dir_len |
/// | 80 | 8 | payload_off |
/// | 88 | 8 | payload_len |
/// | 96 | 4 | tensor_count |
/// | 100 | 4 | ext_count |
/// | 104 | 1 | sidecar_count (0..=4) |
/// | 105 | 1 | align_log2 |
/// | 106 | 2 | reserved (must be 0) |
/// | 108 | 4 | index_off (0 = none) |
/// | 112 | 16 | content uuid |
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrimHeaderV2 {
    pub flags: u16,
    pub metadata_off: u64,
    pub metadata_len: u64,
    pub tensor_dir_off: u64,
    pub tensor_dir_len: u64,
    pub ext_table_off: u64,
    pub ext_table_len: u64,
    pub sidecar_dir_off: u64,
    pub sidecar_dir_len: u64,
    pub payload_off: u64,
    pub payload_len: u64,
    pub tensor_count: u32,
    pub ext_count: u32,
    pub sidecar_count: u8,
    pub align_log2: u8,
    pub index_off: u32,
    pub uuid: [u8; 16],
}

impl Default for GrimHeaderV2 {
    fn default() -> Self {
        Self {
            flags: 0,
            metadata_off: GRIM_V2_HEADER_SIZE as u64,
            metadata_len: 0,
            tensor_dir_off: GRIM_V2_HEADER_SIZE as u64,
            tensor_dir_len: 0,
            ext_table_off: GRIM_V2_HEADER_SIZE as u64,
            ext_table_len: 0,
            sidecar_dir_off: GRIM_V2_HEADER_SIZE as u64,
            sidecar_dir_len: 0,
            payload_off: GRIM_V2_HEADER_SIZE as u64,
            payload_len: 0,
            tensor_count: 0,
            ext_count: 0,
            sidecar_count: 0,
            align_log2: 7, // 128-byte wave32 segment
            index_off: 0,
            uuid: [0u8; 16],
        }
    }
}

impl GrimHeaderV2 {
    /// Serialize the header. The CRC field is computed last over the finished
    /// 128-byte record with the CRC field zeroed.
    pub fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        if self.sidecar_count > 4 {
            return Err(Error::Backend(format!(
                "grim v2: sidecar_count {} exceeds the four-kind limit",
                self.sidecar_count
            )));
        }
        let mut b = [0u8; GRIM_V2_HEADER_SIZE as usize];
        b[0..4].copy_from_slice(&GRIM_MAGIC_PREFIX);
        b[4..6].copy_from_slice(&(GRIM_VERSION_V2 as u16).to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..12].copy_from_slice(&GRIM_V2_HEADER_SIZE.to_le_bytes());
        // 12..16 = CRC placeholder
        b[16..24].copy_from_slice(&self.metadata_off.to_le_bytes());
        b[24..32].copy_from_slice(&self.metadata_len.to_le_bytes());
        b[32..40].copy_from_slice(&self.tensor_dir_off.to_le_bytes());
        b[40..48].copy_from_slice(&self.tensor_dir_len.to_le_bytes());
        b[48..56].copy_from_slice(&self.ext_table_off.to_le_bytes());
        b[56..64].copy_from_slice(&self.ext_table_len.to_le_bytes());
        b[64..72].copy_from_slice(&self.sidecar_dir_off.to_le_bytes());
        b[72..80].copy_from_slice(&self.sidecar_dir_len.to_le_bytes());
        b[80..88].copy_from_slice(&self.payload_off.to_le_bytes());
        b[88..96].copy_from_slice(&self.payload_len.to_le_bytes());
        b[96..100].copy_from_slice(&self.tensor_count.to_le_bytes());
        b[100..104].copy_from_slice(&self.ext_count.to_le_bytes());
        b[104] = self.sidecar_count;
        b[105] = self.align_log2;
        // 106..108 reserved
        b[108..112].copy_from_slice(&self.index_off.to_le_bytes());
        b[112..128].copy_from_slice(&self.uuid);
        let crc = crc32fast::hash(&b);
        b[12..16].copy_from_slice(&crc.to_le_bytes());
        w.write_all(&b)
            .map_err(|e| Error::Backend(format!("v2 header write failed: {e}")))
    }

    /// Parse and validate the header. A bad CRC is rejected before any offset
    /// is trusted.
    pub fn read<R: Read>(r: &mut R) -> Result<Self> {
        let mut b = [0u8; GRIM_V2_HEADER_SIZE as usize];
        r.read_exact(&mut b)
            .map_err(|e| Error::Backend(format!("v2 header read failed: {e}")))?;
        let mut magic_slice = &b[..5];
        let magic = GrimHeader::read_magic(&mut magic_slice)?;
        if magic[4] != GRIM_VERSION_V2 {
            return Err(Error::Backend(format!(
                "grim v2 header: version {} is not v2",
                magic[4]
            )));
        }
        let stored_crc = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        let mut check = b;
        check[12..16].fill(0);
        let actual = crc32fast::hash(&check);
        if actual != stored_crc {
            return Err(Error::Backend(format!(
                "grim v2 header: CRC mismatch (stored {stored_crc:#010x}, computed {actual:#010x})"
            )));
        }
        // Fixed 128-byte header: every offset below is a constant inside the
        // buffer, but the helpers return Result so a future offset change
        // cannot turn into an indexing panic.
        fn header_field(check: &[u8], start: usize, len: usize) -> Result<&[u8]> {
            check
                .get(start..start + len)
                .ok_or_else(|| Error::Backend("v2 header field out of bounds".into()))
        }
        let u64_at = |o: usize| -> Result<u64> {
            Ok(u64::from_le_bytes(
                header_field(&check, o, 8)?
                    .try_into()
                    .map_err(|_| Error::Backend("v2 header u64 width".into()))?,
            ))
        };
        let u32_at = |o: usize| -> Result<u32> {
            Ok(u32::from_le_bytes(
                header_field(&check, o, 4)?
                    .try_into()
                    .map_err(|_| Error::Backend("v2 header u32 width".into()))?,
            ))
        };
        let header_size = u32_at(8)?;
        if header_size != GRIM_V2_HEADER_SIZE {
            return Err(Error::Backend(format!(
                "grim v2 header: header_size {header_size} != {GRIM_V2_HEADER_SIZE}"
            )));
        }
        let sidecar_count = check[104];
        if sidecar_count > 4 {
            return Err(Error::Backend(format!(
                "grim v2 header: sidecar_count {sidecar_count} exceeds 4"
            )));
        }
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&check[112..128]);
        Ok(Self {
            flags: u16::from_le_bytes([check[6], check[7]]),
            metadata_off: u64_at(16)?,
            metadata_len: u64_at(24)?,
            tensor_dir_off: u64_at(32)?,
            tensor_dir_len: u64_at(40)?,
            ext_table_off: u64_at(48)?,
            ext_table_len: u64_at(56)?,
            sidecar_dir_off: u64_at(64)?,
            sidecar_dir_len: u64_at(72)?,
            payload_off: u64_at(80)?,
            payload_len: u64_at(88)?,
            tensor_count: u32_at(96)?,
            ext_count: u32_at(100)?,
            sidecar_count,
            align_log2: check[105],
            index_off: u32_at(108)?,
            uuid,
        })
    }
}

/// Safety caps for untrusted v2 input (mirrors the v1 reader's).
pub const V2_MAX_METADATA: u64 = 100_000_000;
pub const V2_MAX_TENSORS: u32 = 1_000_000;
pub const V2_MAX_EXT_BLOB: u64 = 16 * 1024 * 1024;
/// Maximum sidecar payload size (one sidecar may hold a full draft model).
pub const V2_MAX_SIDECAR: u64 = 8 * 1024 * 1024 * 1024;

/// Tagged v2 tensor descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrimTensorEntryV2 {
    pub name: String,
    pub shape: Vec<u32>,
    /// GQ form family id (see the GQ form table in docs).
    pub form_id: u16,
    /// Weight memory contract the payload obeys.
    pub layout_id: u16,
    pub flags: u16,
    /// Index into the extension table, or [`Self::NO_EXT`].
    pub ext_index: u16,
    pub payload_off: u64,
    pub payload_size: u64,
    pub aux_off: u64,
    pub aux_size: u64,
    pub outlier_off: u64,
    pub outlier_count: u32,
    pub crc32: u32,
}

impl GrimTensorEntryV2 {
    pub const NO_EXT: u16 = u16::MAX;

    pub fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        let name_len: u16 = self
            .name
            .len()
            .try_into()
            .map_err(|_| Error::Backend("v2 tensor name exceeds u16".into()))?;
        w.write_all(&name_len.to_le_bytes())?;
        w.write_all(self.name.as_bytes())?;
        let ndim: u8 = self
            .shape
            .len()
            .try_into()
            .map_err(|_| Error::Backend("v2 tensor ndim exceeds u8".into()))?;
        w.write_all(&[ndim])?;
        for d in &self.shape {
            w.write_all(&d.to_le_bytes())?;
        }
        w.write_all(&self.form_id.to_le_bytes())?;
        w.write_all(&self.layout_id.to_le_bytes())?;
        w.write_all(&self.flags.to_le_bytes())?;
        w.write_all(&self.ext_index.to_le_bytes())?;
        w.write_all(&self.payload_off.to_le_bytes())?;
        w.write_all(&self.payload_size.to_le_bytes())?;
        w.write_all(&self.aux_off.to_le_bytes())?;
        w.write_all(&self.aux_size.to_le_bytes())?;
        w.write_all(&self.outlier_off.to_le_bytes())?;
        w.write_all(&self.outlier_count.to_le_bytes())?;
        w.write_all(&self.crc32.to_le_bytes())?;
        Ok(())
    }

    pub fn read<R: Read>(r: &mut R) -> Result<Self> {
        let mut u16b = [0u8; 2];
        r.read_exact(&mut u16b)?;
        let name_len = u16::from_le_bytes(u16b) as usize;
        if name_len > 4096 {
            return Err(Error::Backend(format!(
                "v2 tensor name length {name_len} exceeds cap"
            )));
        }
        let mut name = vec![0u8; name_len];
        r.read_exact(&mut name)?;
        let name = String::from_utf8(name)
            .map_err(|e| Error::Backend(format!("v2 tensor name not UTF-8: {e}")))?;
        let mut nd = [0u8; 1];
        r.read_exact(&mut nd)?;
        if nd[0] > 8 {
            return Err(Error::Backend(format!(
                "v2 tensor ndim {} exceeds cap",
                nd[0]
            )));
        }
        let mut shape = Vec::with_capacity(nd[0] as usize);
        for _ in 0..nd[0] {
            let mut d = [0u8; 4];
            r.read_exact(&mut d)?;
            shape.push(u32::from_le_bytes(d));
        }
        let mut rd16 = || -> Result<u16> {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(u16::from_le_bytes(b))
        };
        let form_id = rd16()?;
        let layout_id = rd16()?;
        let flags = rd16()?;
        let ext_index = rd16()?;
        let mut rd64 = || -> Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let payload_off = rd64()?;
        let payload_size = rd64()?;
        let aux_off = rd64()?;
        let aux_size = rd64()?;
        let outlier_off = rd64()?;
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let outlier_count = u32::from_le_bytes(b4);
        r.read_exact(&mut b4)?;
        let crc32 = u32::from_le_bytes(b4);
        Ok(Self {
            name,
            shape,
            form_id,
            layout_id,
            flags,
            ext_index,
            payload_off,
            payload_size,
            aux_off,
            aux_size,
            outlier_off,
            outlier_count,
            crc32,
        })
    }
}

/// Sidecar kinds carried by the v2 directory.
pub mod sidecar_kind {
    pub const VISION: u8 = 1;
    pub const MTP: u8 = 2;
    pub const LOOP: u8 = 3;
    pub const LORA: u8 = 4;
    /// Highest defined kind.
    pub const MAX: u8 = LORA;
    /// Display name for diagnostics.
    pub fn name(kind: u8) -> &'static str {
        match kind {
            VISION => "vision",
            MTP => "mtp",
            LOOP => "loop",
            LORA => "lora",
            _ => "unknown",
        }
    }
}

/// One 64-byte sidecar directory entry.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SidecarEntryV2 {
    pub kind: u8,
    pub version: u8,
    pub flags: u16,
    pub inner_magic: u32,
    pub offset: u64,
    pub size: u64,
    pub tensor_count: u64,
    pub sha256: [u8; 32],
}

impl SidecarEntryV2 {
    pub const SIZE: u64 = 64;

    pub fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        w.write_all(&[self.kind, self.version])?;
        w.write_all(&self.flags.to_le_bytes())?;
        w.write_all(&self.inner_magic.to_le_bytes())?;
        w.write_all(&self.offset.to_le_bytes())?;
        w.write_all(&self.size.to_le_bytes())?;
        w.write_all(&self.tensor_count.to_le_bytes())?;
        w.write_all(&self.sha256)?;
        Ok(())
    }

    pub fn read<R: Read>(r: &mut R) -> Result<Self> {
        let mut b = [0u8; Self::SIZE as usize];
        r.read_exact(&mut b)?;
        let mut sha = [0u8; 32];
        sha.copy_from_slice(&b[32..64]);
        Ok(Self {
            kind: b[0],
            version: b[1],
            flags: u16::from_le_bytes([b[2], b[3]]),
            inner_magic: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            offset: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            size: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            tensor_count: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            sha256: sha,
        })
    }
}

/// A fully parsed v2 container.
#[derive(Debug, Clone, Default)]
pub struct GrimFileV2 {
    pub header: GrimHeaderV2,
    pub metadata: crate::gguf::GrimMetadata,
    pub tensors: Vec<GrimTensorEntryV2>,
    /// TLV extension blobs, indexed by `ext_index`.
    pub exts: Vec<Vec<u8>>,
    /// Sidecar directory entries (at most one per kind).
    pub sidecars: Vec<SidecarEntryV2>,
    /// Sidecar payloads, parallel to `sidecars`.
    pub sidecar_blobs: Vec<Vec<u8>>,
}

/// Self-describing sidecar payload: the `GRIMSIDE` sub-container.
///
/// Wire layout:
///
/// ```text
/// "GRIMSIDE" (8) | u16 kind | u16 version | u32 json_len | u32 tensor_count
///                | u32 crc32 | u32 reserved
/// JSON config (json_len) | TensorDesc[] | payload
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GrimSidecar {
    pub kind: u8,
    pub version: u16,
    pub config: serde_json::Value,
    pub tensors: Vec<GrimTensorEntryV2>,
    /// Raw payload; tensor descriptors address it with payload offsets
    /// relative to this buffer.
    pub payload: Vec<u8>,
}

impl GrimSidecar {
    pub const MAGIC: [u8; 8] = *b"GRIMSIDE";
    pub const HEADER_SIZE: usize = 28;

    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.kind == 0 || self.kind > sidecar_kind::MAX {
            return Err(Error::Backend(format!(
                "sidecar kind {} is not one of the four defined kinds",
                self.kind
            )));
        }
        let json = serde_json::to_vec(&self.config)
            .map_err(|e| Error::Backend(format!("sidecar config JSON: {e}")))?;
        let mut tensor_dir = Vec::new();
        for t in &self.tensors {
            t.write(&mut tensor_dir)?;
        }
        let mut out = Vec::with_capacity(
            Self::HEADER_SIZE + json.len() + tensor_dir.len() + self.payload.len(),
        );
        out.extend_from_slice(&Self::MAGIC);
        out.extend_from_slice(&(self.kind as u16).to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved
        out.extend_from_slice(&json);
        out.extend_from_slice(&tensor_dir);
        out.extend_from_slice(&self.payload);
        let crc = crc32fast::hash(&out);
        out[20..24].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < Self::HEADER_SIZE {
            return Err(Error::Backend(format!(
                "sidecar blob {} B is shorter than its header",
                bytes.len()
            )));
        }
        if bytes[..8] != Self::MAGIC {
            return Err(Error::Backend("sidecar blob: bad GRIMSIDE magic".into()));
        }
        let kind16 = u16::from_le_bytes([bytes[8], bytes[9]]);
        let kind = u8::try_from(kind16).unwrap_or(0);
        if kind == 0 || kind > sidecar_kind::MAX {
            return Err(Error::Backend(format!("sidecar blob: invalid kind {kind16}")));
        }
        let version = u16::from_le_bytes([bytes[10], bytes[11]]);
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let tensor_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let stored_crc = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let mut check = bytes.to_vec();
        check[20..24].fill(0);
        if crc32fast::hash(&check) != stored_crc {
            return Err(Error::Backend("sidecar blob: CRC mismatch".into()));
        }
        let mut p = Self::HEADER_SIZE;
        if p + json_len > bytes.len() {
            return Err(Error::Backend("sidecar blob: JSON region out of bounds".into()));
        }
        let config = serde_json::from_slice(&bytes[p..p + json_len])
            .map_err(|e| Error::Backend(format!("sidecar config JSON: {e}")))?;
        p += json_len;
        if tensor_count > V2_MAX_TENSORS as usize {
            return Err(Error::Backend("sidecar blob: tensor_count exceeds cap".into()));
        }
        let mut cur = std::io::Cursor::new(&bytes[p..]);
        let mut tensors = Vec::with_capacity(tensor_count.min(10_000));
        for _ in 0..tensor_count {
            tensors.push(GrimTensorEntryV2::read(&mut cur)?);
        }
        p += cur.position() as usize;
        Ok(Self {
            kind,
            version,
            config,
            tensors,
            payload: bytes[p..].to_vec(),
        })
    }
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

impl GrimFileV2 {
    /// Parse a v2 container. All section extents are bounds-checked before use.
    pub fn read<R: Read + Seek>(r: &mut R) -> Result<Self> {
        let header = GrimHeaderV2::read(r)?;

        if header.metadata_len > V2_MAX_METADATA {
            return Err(Error::Backend(format!(
                "v2 metadata_len {} exceeds safety cap",
                header.metadata_len
            )));
        }
        if header.tensor_count > V2_MAX_TENSORS {
            return Err(Error::Backend(format!(
                "v2 tensor_count {} exceeds safety limit",
                header.tensor_count
            )));
        }
        if header.ext_count > V2_MAX_TENSORS {
            return Err(Error::Backend(format!(
                "v2 ext_count {} exceeds safety limit",
                header.ext_count
            )));
        }

        let metadata = if header.metadata_len > 0 {
            r.seek(SeekFrom::Start(header.metadata_off))?;
            let mut buf = vec![0u8; header.metadata_len as usize];
            r.read_exact(&mut buf)?;
            let json: serde_json::Value = serde_json::from_slice(&buf)
                .map_err(|e| Error::Backend(format!("invalid .grim metadata JSON: {e}")))?;
            crate::gguf::GrimMetadata::from_json(&json)
        } else {
            crate::gguf::GrimMetadata::default()
        };

        r.seek(SeekFrom::Start(header.tensor_dir_off))?;
        let mut tensors = Vec::with_capacity((header.tensor_count as usize).min(10_000));
        for _ in 0..header.tensor_count {
            tensors.push(GrimTensorEntryV2::read(r)?);
        }

        r.seek(SeekFrom::Start(header.ext_table_off))?;
        let mut exts = Vec::with_capacity((header.ext_count as usize).min(10_000));
        for _ in 0..header.ext_count {
            let mut b4 = [0u8; 4];
            r.read_exact(&mut b4)?;
            let len = u32::from_le_bytes(b4) as u64;
            if len > V2_MAX_EXT_BLOB {
                return Err(Error::Backend(format!(
                    "v2 extension blob length {len} exceeds cap"
                )));
            }
            let mut blob = vec![0u8; len as usize];
            r.read_exact(&mut blob)?;
            exts.push(blob);
        }

        let mut sidecars = Vec::new();
        if header.sidecar_count > 0 {
            r.seek(SeekFrom::Start(header.sidecar_dir_off))?;
            for _ in 0..header.sidecar_count {
                sidecars.push(SidecarEntryV2::read(r)?);
            }
        }
        // Sidecar payloads are SHA-256 verified against the directory.
        let mut sidecar_blobs = Vec::with_capacity(sidecars.len());
        for s in &sidecars {
            if s.size > V2_MAX_SIDECAR {
                return Err(Error::Backend(format!(
                    "v2 sidecar {} size {} exceeds cap",
                    sidecar_kind::name(s.kind),
                    s.size
                )));
            }
            r.seek(SeekFrom::Start(s.offset))?;
            let mut blob = vec![0u8; s.size as usize];
            r.read_exact(&mut blob)?;
            let digest = sha256_bytes(&blob);
            if digest != s.sha256 {
                return Err(Error::Backend(format!(
                    "v2 sidecar {}: SHA-256 mismatch - the blob is corrupt or was tampered with",
                    sidecar_kind::name(s.kind)
                )));
            }
            sidecar_blobs.push(blob);
        }

        Ok(Self {
            header,
            metadata,
            tensors,
            exts,
            sidecars,
            sidecar_blobs,
        })
    }

    /// Write the v2 container's metadata sections and assign payload offsets.
    ///
    /// Payload bytes are the caller's responsibility (as in v1): the returned
    /// descriptors carry the assigned `payload_off` / `outlier_off` and the
    /// header carries `payload_off`, so the caller seeks and writes each
    /// tensor's bytes.
    pub fn write<W: Write + Seek>(&self, w: &mut W) -> Result<(GrimHeaderV2, Vec<GrimTensorEntryV2>)> {
        if self.sidecars.len() > 4 {
            return Err(Error::Backend(format!(
                "v2 write: {} sidecars exceeds the four-kind limit",
                self.sidecars.len()
            )));
        }
        // Duplicate-kind rejection: at most one entry per kind.
        let mut seen = [false; 5];
        for s in &self.sidecars {
            if s.kind == 0 || s.kind > sidecar_kind::MAX {
                return Err(Error::Backend(format!(
                    "v2 write: invalid sidecar kind {}",
                    s.kind
                )));
            }
            if seen[s.kind as usize] {
                return Err(Error::Backend(format!(
                    "v2 write: duplicate sidecar kind {} ({})",
                    s.kind,
                    sidecar_kind::name(s.kind)
                )));
            }
            seen[s.kind as usize] = true;
        }

        let metadata_bytes = serde_json::to_vec(&self.metadata.to_json())
            .map_err(|e| Error::Backend(format!("metadata JSON serialize failed: {e}")))?;

        // Descriptor lengths are independent of the offset values (all fields
        // are fixed width), so a probe pass gives the directory size.
        let mut probe = Vec::new();
        for t in &self.tensors {
            t.write(&mut probe)?;
        }
        let mut ext_table = Vec::new();
        for e in &self.exts {
            ext_table.extend_from_slice(&(e.len() as u32).to_le_bytes());
            ext_table.extend_from_slice(e);
        }
        let sidecar_bytes = self.sidecars.len() as u64 * SidecarEntryV2::SIZE;

        let mut header = self.header.clone();
        header.metadata_off = GRIM_V2_HEADER_SIZE as u64;
        header.metadata_len = metadata_bytes.len() as u64;
        header.tensor_dir_off = header.metadata_off + header.metadata_len;
        header.tensor_dir_len = probe.len() as u64;
        header.ext_table_off = header.tensor_dir_off + header.tensor_dir_len;
        header.ext_table_len = ext_table.len() as u64;
        header.sidecar_dir_off = header.ext_table_off + header.ext_table_len;
        header.sidecar_dir_len = sidecar_bytes;
        header.sidecar_count = self.sidecars.len() as u8;
        header.tensor_count = self.tensors.len() as u32;
        header.ext_count = self.exts.len() as u32;
        if !self.sidecars.is_empty() {
            header.flags |= header_flags::SIDECARS_PRESENT;
        }

        let seg = 1usize << header.align_log2;
        header.payload_off = align_to_segment(header.sidecar_dir_off + header.sidecar_dir_len, seg);

        // Assign each tensor's payload and outlier extents.
        let mut assigned = self.tensors.clone();
        let mut cursor = header.payload_off;
        for t in &mut assigned {
            t.payload_off = cursor;
            cursor += t.payload_size;
            t.outlier_off = cursor;
            cursor += t.outlier_count as u64 * 6;
            cursor = align_to_segment(cursor, seg);
        }
        header.payload_len = cursor - header.payload_off;

        // Sidecar payloads follow the tensor payload region, aligned, with
        // their identities filled into the directory.
        let mut assigned_sidecars = self.sidecars.clone();
        for (entry, blob) in assigned_sidecars.iter_mut().zip(self.sidecar_blobs.iter()) {
            cursor = align_to_segment(cursor, seg);
            entry.offset = cursor;
            entry.size = blob.len() as u64;
            entry.sha256 = sha256_bytes(blob);
            cursor += blob.len() as u64;
        }

        let mut tensor_dir = Vec::new();
        for t in &assigned {
            t.write(&mut tensor_dir)?;
        }
        debug_assert_eq!(tensor_dir.len() as u64, header.tensor_dir_len);

        header.write(w)?;
        w.write_all(&metadata_bytes)?;
        w.write_all(&tensor_dir)?;
        w.write_all(&ext_table)?;
        for s in &assigned_sidecars {
            s.write(w)?;
        }
        // The writer owns the sidecar bytes; tensor payloads stay the caller's
        // responsibility (holes are zero-filled by the filesystem).
        for (entry, blob) in assigned_sidecars.iter().zip(self.sidecar_blobs.iter()) {
            w.seek(SeekFrom::Start(entry.offset))?;
            w.write_all(blob)?;
        }
        Ok((header, assigned))
    }
}

/// Project a parsed v2 container onto the v1 in-memory representation so that
/// existing providers and consumers keep working during the transition.
///
/// The v1 `base_bitwidth` is recovered from the TLV extension field
/// [`ext_tag::LEGACY_BASE_BITWIDTH`] (written by migration); a v2 tensor
/// without it reports bitwidth 0, which v1 consumers already treat as the
/// "unsupported, fall through to F32" default rather than a wrong guess.
pub fn project_v2_to_v1(v2: &GrimFileV2) -> Result<crate::format::GrimFile> {
    let wave = match v2.metadata.wavefront_size {
        64 => WaveSize::W64,
        _ => WaveSize::W32,
    };
    let mut tensors = Vec::with_capacity(v2.tensors.len());
    for t in &v2.tensors {
        let ext = if t.ext_index == GrimTensorEntryV2::NO_EXT {
            None
        } else {
            v2.exts.get(t.ext_index as usize)
        };
        let bitwidth = ext
            .and_then(|e| ext::find_field(e, ext_tag::LEGACY_BASE_BITWIDTH))
            .and_then(|f| f.first().copied())
            .unwrap_or(0);
        tensors.push(GrimTensorEntry {
            name: t.name.clone(),
            shape: t.shape.iter().map(|d| *d as usize).collect(),
            base_bitwidth: bitwidth,
            payload_offset: t.payload_off,
            payload_size: t.payload_size,
            outlier_count: t.outlier_count,
            outlier_offset: t.outlier_off,
            ..Default::default()
        });
    }
    let mut tensors_by_name = std::collections::HashMap::with_capacity(tensors.len());
    for (i, t) in tensors.iter().enumerate() {
        tensors_by_name.insert(t.name.clone(), i);
    }
    Ok(crate::format::GrimFile {
        header: GrimHeader::new(tensors.len() as u32, v2.header.metadata_len),
        metadata: v2.metadata.clone(),
        tensors,
        wave,
        tensors_by_name,
        kv_blobs: std::collections::HashMap::new(),
    })
}

/// TLV extension field tags (see [`ext`]).
pub mod ext_tag {
    /// `u8` - the v1 `base_bitwidth`, for the v1 projection.
    pub const LEGACY_BASE_BITWIDTH: u16 = 1;
    /// `u32` - the GQ form word.
    pub const FORM_WORD: u16 = 2;
    /// `u32 id, u32 plane_off, u32 plane_len` - codebook identity and plane.
    pub const CODEBOOK: u16 = 3;
    /// `u8 scale_dtype, u8 level2_kind, u16 group, u16 sub_width, u16 wmma_k`
    pub const SCALE: u16 = 4;
    /// `u16 on_disk_layout, u16 device_count, u16 device_layout[device_count]`
    pub const LAYOUT: u16 = 5;
    /// `u32 table_off, u32 rows` - per-row bitwidth table.
    pub const BPW_TABLE: u16 = 6;
    /// `u16 count, u64 table_off` - residual/backup layers.
    pub const BACKUPS: u16 = 7;
    /// `u16 bpw_x100` - effective bits per weight the kernel pays.
    pub const SERVED_BPW: u16 = 8;
    /// `u16 id` - pre-quantization rotation.
    pub const ROTATION: u16 = 9;
    /// `u16 id` - K-order permutation.
    pub const PERMUTATION: u16 = 10;
}

/// TLV extension record codec.
///
/// Record layout: `u16 tag, u16 len, u8 value[len]`, repeated. The blob header
/// is `u16 version, u16 flags`; `flags` bit 0 is the **critical** bit: a reader
/// must reject an unknown critical tag and may skip an unknown non-critical one.
pub mod ext {
    use grim_tensor::error::{Error, Result};

    pub const VERSION: u16 = 1;
    /// This record set is critical by default (unknown tags are an error).
    pub const FLAG_CRITICAL: u16 = 1 << 0;

    /// Build a blob from `(tag, value)` records.
    pub fn encode(records: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&FLAG_CRITICAL.to_le_bytes());
        for (tag, value) in records {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(value.len() as u16).to_le_bytes());
            out.extend_from_slice(value);
        }
        out
    }

    /// Parse a blob into `(tag, value)` records.
    pub fn decode(blob: &[u8]) -> Result<Vec<(u16, Vec<u8>)>> {
        if blob.len() < 4 {
            return Err(Error::Backend("ext blob shorter than its header".into()));
        }
        let version = u16::from_le_bytes([blob[0], blob[1]]);
        if version != VERSION {
            return Err(Error::Backend(format!(
                "ext blob version {version} != {VERSION}"
            )));
        }
        let flags = u16::from_le_bytes([blob[2], blob[3]]);
        let critical = flags & FLAG_CRITICAL != 0;
        let mut out = Vec::new();
        let mut p = 4usize;
        while p < blob.len() {
            if p + 4 > blob.len() {
                return Err(Error::Backend("ext record header truncated".into()));
            }
            let tag = u16::from_le_bytes([blob[p], blob[p + 1]]);
            let len = u16::from_le_bytes([blob[p + 2], blob[p + 3]]) as usize;
            p += 4;
            if p + len > blob.len() {
                return Err(Error::Backend("ext record value truncated".into()));
            }
            let known = matches!(tag, 1..=10);
            if !known && critical {
                return Err(Error::Backend(format!(
                    "ext record tag {tag} is unknown and the blob is critical"
                )));
            }
            out.push((tag, blob[p..p + len].to_vec()));
            p += len;
        }
        Ok(out)
    }

    /// The value of the first record with `tag`, if present.
    pub fn find_field(blob: &[u8], tag: u16) -> Option<Vec<u8>> {
        decode(blob)
            .ok()?
            .into_iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, v)| v)
    }
}

/// Immutable id registry for v2 forms and layouts.
///
/// An id is immutable once any file can be written with it; **reserved ids are
/// never written**. Only ids in [`ids::PRODUCTION_FORMS`] may appear in a file
/// the converter produces, and an id enters that list only when its kernel
/// gate passes.
pub mod ids {
    /// GQ form family ids.
    pub mod form {
        /// Compatibility form: the legacy GGUF/Storage scheme named by the
        /// extension's codebook id.
        pub const COMPAT: u16 = 0x0000;
        pub const GQ8_L: u16 = 0x0100;
        pub const GQ6_L: u16 = 0x0200;
        pub const GQ4_L: u16 = 0x0300;
        pub const GQ4_C: u16 = 0x0301;
        pub const GQ4_XFP8: u16 = 0x0302;
        pub const GQ3_T: u16 = 0x0400;
        pub const GQ2_T: u16 = 0x0500;
        pub const GQ_T158: u16 = 0x0600;
        /// Reserved: MX-style compat, not yet kernel-backed.
        pub const RESERVED_MXFP4: u16 = 0x0700;
        pub const RESERVED_NVFP4: u16 = 0x0701;
    }

    /// Layout ids: the weight memory contract a payload obeys.
    pub mod layout {
        /// Row-major K ascending, codes packed LSB-first.
        pub const LINEAR_K: u16 = 0;
        /// 16x16x16 int8 WMMA operand order.
        pub const WMMA_IU8_16: u16 = 1;
        /// 16x16x32 int4 WMMA operand order (the highest-throughput kernel).
        pub const WMMA_IU4_32: u16 = 2;
        /// 16x16x16 int4 WMMA operand order.
        pub const WMMA_IU4_16: u16 = 3;
        /// 16-row x 128-K lane segments.
        pub const BLOCK_INTERLEAVED: u16 = 4;
        /// SWMMAC (2:4 sparse) lane order.
        pub const SWMMAC_LANE: u16 = 5;
        /// Split-half nibble order (low nibble = element j, high = j+16).
        pub const SPLIT_HALF: u16 = 6;
        /// Reserved until the gather-vs-contiguous re-measurement above 64 MB
        /// says a pre-permuted layout pays.
        pub const RESERVED_WMMA_IU4_32_PREPERMUTED: u16 = 7;
    }

    /// Forms a converter may emit as the **default**: every entry is
    /// kernel-backed and passed its gate. Adding an id here is the only way to
    /// make it default-eligible.
    pub const PRODUCTION_FORMS: &[u16] = &[
        form::COMPAT,
        form::GQ8_L,
        form::GQ6_L,
        form::GQ3_T,
        form::GQ2_T,
        form::GQ_T158,
    ];

    /// Forms a converter may emit only with the experimental flag ("no
    /// compatibility promise"); `grim migrate` repacks them. `GQ4_L` moves to
    /// [`PRODUCTION_FORMS`] only after the IU4 default gate passes on both
    /// cards in both regimes.
    pub const EXPERIMENTAL_FORMS: &[u16] = &[form::GQ4_L, form::GQ4_C, form::GQ4_XFP8];

    /// A form is writable iff it is production or experimental.
    pub fn form_is_writable(id: u16) -> bool {
        PRODUCTION_FORMS.contains(&id) || EXPERIMENTAL_FORMS.contains(&id)
    }

    /// Only production forms may be a converter default.
    pub fn form_is_default_eligible(id: u16) -> bool {
        PRODUCTION_FORMS.contains(&id)
    }
}

/// Copy `len` bytes from absolute offset `off` of `r` to the current position
/// of `w`.
fn copy_range<R: Read + Seek, W: Write>(r: &mut R, w: &mut W, off: u64, len: u64) -> Result<()> {
    r.seek(SeekFrom::Start(off))?;
    let mut buf = vec![0u8; 1 << 20];
    let mut left = len;
    while left > 0 {
        let n = (left as usize).min(buf.len());
        r.read_exact(&mut buf[..n])?;
        w.write_all(&buf[..n])?;
        left -= n as u64;
    }
    Ok(())
}

/// Migrate a v1 native container to v2, copying payloads and outlier streams.
///
/// Each tensor becomes a `COMPAT` form with a `LEGACY_BASE_BITWIDTH` extension
/// field, so [`project_v2_to_v1`] can reconstruct the v1 entry bit-for-bit.
pub fn migrate_v1_to_v2<R: Read + Seek, W: Write + Seek>(
    r: &mut R,
    w: &mut W,
) -> Result<GrimHeaderV2> {
    let v1 = crate::format::GrimFile::read(r)?;
    let mut exts = Vec::with_capacity(v1.tensors.len());
    let mut tensors = Vec::with_capacity(v1.tensors.len());
    for t in &v1.tensors {
        let shape: std::result::Result<Vec<u32>, _> = t.shape.iter().map(|d| u32::try_from(*d)).collect();
        let shape = shape
            .map_err(|_| Error::Backend(format!("tensor {} shape dim exceeds u32", t.name)))?;
        tensors.push(GrimTensorEntryV2 {
            name: t.name.clone(),
            shape,
            form_id: ids::form::COMPAT,
            layout_id: ids::layout::LINEAR_K,
            ext_index: exts.len() as u16,
            payload_size: t.payload_size,
            outlier_count: t.outlier_count,
            ..Default::default()
        });
        exts.push(ext::encode(&[(
            ext_tag::LEGACY_BASE_BITWIDTH,
            vec![t.base_bitwidth],
        )]));
    }
    let v2 = GrimFileV2 {
        header: GrimHeaderV2::default(),
        metadata: v1.metadata.clone(),
        tensors,
        exts,
        sidecars: Vec::new(),
        sidecar_blobs: Vec::new(),
    };
    let (header, assigned) = v2.write(w)?;
    for (src, dst) in v1.tensors.iter().zip(&assigned) {
        w.seek(SeekFrom::Start(dst.payload_off))?;
        copy_range(r, w, src.payload_offset, src.payload_size)?;
        if src.outlier_count > 0 {
            w.seek(SeekFrom::Start(dst.outlier_off))?;
            copy_range(r, w, src.outlier_offset, src.outlier_count as u64 * 6)?;
        }
    }
    Ok(header)
}

/// Export a v2 container back to the v1 layout (the `export-legacy` path).
///
/// Only fields the v1 container can express survive; the caller is expected to
/// have checked the projection first. Payloads and outlier streams are copied.
pub fn export_v2_to_v1<R: Read + Seek, W: Write + Seek>(r: &mut R, w: &mut W) -> Result<()> {
    let v2 = GrimFileV2::read(r)?;
    let v1 = project_v2_to_v1(&v2)?;
    let entries = v1.write(w)?;
    for (src, dst) in v2.tensors.iter().zip(&entries) {
        w.seek(SeekFrom::Start(dst.payload_offset))?;
        copy_range(r, w, src.payload_off, src.payload_size)?;
        if src.outlier_count > 0 {
            w.seek(SeekFrom::Start(dst.outlier_offset))?;
            copy_range(r, w, src.outlier_off, src.outlier_count as u64 * 6)?;
        }
    }
    Ok(())
}

/// Rewrite a v2 file's metadata **in place**, preserving its tensors, payloads
/// and sidecar directory (the v2 counterpart of `GrimFile::rewrite_metadata`,
/// which cannot carry sidecars).
///
/// Writes to a unique temp file, fsyncs and renames, so a crash never leaves a
/// half-rewritten model.
pub fn rewrite_metadata_v2(
    path: impl AsRef<std::path::Path>,
    mutate: impl FnOnce(&mut crate::gguf::GrimMetadata),
) -> Result<()> {
    let path = path.as_ref();
    let mut src = std::fs::File::open(path).map_err(Error::Io)?;
    let v2 = GrimFileV2::read(&mut src)?;
    let mut metadata = v2.metadata.clone();
    mutate(&mut metadata);
    let out = GrimFileV2 {
        metadata,
        ..v2
    };

    let tmp = path.with_extension(format!("grim.tmp2.{}", std::process::id()));
    {
        let file = std::fs::File::create(&tmp).map_err(Error::Io)?;
        let mut w = std::io::BufWriter::new(file);
        let (_header, assigned) = out.write(&mut w)?;
        for (old, new) in out.tensors.iter().zip(&assigned) {
            w.seek(SeekFrom::Start(new.payload_off))?;
            copy_range(&mut src, &mut w, old.payload_off, old.payload_size)?;
            if old.outlier_count > 0 {
                w.seek(SeekFrom::Start(new.outlier_off))?;
                copy_range(&mut src, &mut w, old.outlier_off, old.outlier_count as u64 * 6)?;
            }
        }
        // The writer already placed every sidecar blob at its assigned
        // offset; just drain the buffer and make it durable.
        w.flush().map_err(Error::Io)?;
        w.get_ref().sync_all().map_err(Error::Io)?;
    }
    std::fs::rename(&tmp, path).map_err(Error::Io)?;
    Ok(())
}

/// Insert or replace one sidecar in a v2 file by kind (one entry per kind).
///
/// The whole container is rewritten (payloads copied) so the directory offsets
/// stay valid; the result is re-read and its SHA identity re-verified before
/// the rename.
pub fn put_sidecar(
    path: impl AsRef<std::path::Path>,
    entry: SidecarEntryV2,
    blob: Vec<u8>,
) -> Result<()> {
    let path = path.as_ref();
    let mut src = std::fs::File::open(path).map_err(Error::Io)?;
    let v2 = GrimFileV2::read(&mut src)?;
    let mut out = v2;
    if let Some(i) = out.sidecars.iter().position(|s| s.kind == entry.kind) {
        out.sidecars[i] = entry;
        out.sidecar_blobs[i] = blob;
    } else {
        out.sidecars.push(entry);
        out.sidecar_blobs.push(blob);
    }

    let tmp = path.with_extension(format!("grim.tmp2.{}", std::process::id()));
    {
        let file = std::fs::File::create(&tmp).map_err(Error::Io)?;
        let mut w = std::io::BufWriter::new(file);
        let (_header, assigned) = out.write(&mut w)?;
        for (old, new) in out.tensors.iter().zip(&assigned) {
            w.seek(SeekFrom::Start(new.payload_off))?;
            copy_range(&mut src, &mut w, old.payload_off, old.payload_size)?;
            if old.outlier_count > 0 {
                w.seek(SeekFrom::Start(new.outlier_off))?;
                copy_range(&mut src, &mut w, old.outlier_off, old.outlier_count as u64 * 6)?;
            }
        }
        // The writer already placed every sidecar blob at its assigned
        // offset; just drain the buffer and make it durable.
        w.flush().map_err(Error::Io)?;
        w.get_ref().sync_all().map_err(Error::Io)?;
    }
    // Re-verify the written file before replacing the original.
    {
        let mut check = std::fs::File::open(&tmp).map_err(Error::Io)?;
        let written = GrimFileV2::read(&mut check)?;
        if written.sidecars.len() != out.sidecars.len() {
            return Err(Error::Backend("sidecar write-back verification failed".into()));
        }
    }
    std::fs::rename(&tmp, path).map_err(Error::Io)?;
    Ok(())
}

/// Sunset marker for the v1 trailer shim: it is removed when v2-only
/// conversion ships.
pub const V1_TRAILER_SHIM_SUNSET: &str = "removed when v2-only conversion ships";

/// Attachments imported from a v1 `GRIMATT` trailer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportedTrailer {
    /// Attachments that map onto the four sidecar kinds:
    /// `(v2 kind, inner magic, blob)`.
    pub sidecars: Vec<(u8, u32, Vec<u8>)>,
    /// Attachments kept as auxiliary blobs: `(v1 kind, blob)`.
    pub aux: Vec<(String, Vec<u8>)>,
}

/// Read a v1 `GRIMATT` trailer and classify its attachments for v2:
/// `mmproj` -> vision, `mtp` -> mtp; everything else (`imatrix`,
/// `expert_priors`, ...) stays an auxiliary attachment.
///
/// Returns `Ok(None)` when the file has no trailer.
pub fn import_v1_trailer(path: impl AsRef<std::path::Path>) -> Result<Option<ImportedTrailer>> {
    let path = path.as_ref();
    let index = crate::format::attachment_index_from_file(path)?;
    if index.is_empty() {
        return Ok(None);
    }
    let mut f = std::fs::File::open(path).map_err(Error::Io)?;
    let mut out = ImportedTrailer::default();
    for att in &index {
        let bytes = crate::format::read_attachment_bytes(&mut f, att)?;
        match att.kind.as_str() {
            "mmproj" => out
                .sidecars
                .push((sidecar_kind::VISION, u32::from_le_bytes(*b"GSVS"), bytes)),
            "mtp" => out
                .sidecars
                .push((sidecar_kind::MTP, u32::from_le_bytes(*b"GSMT"), bytes)),
            other => out.aux.push((other.to_string(), bytes)),
        }
    }
    Ok(Some(out))
}

/// Rebuild a v1 `GRIMATT` trailer for a v2 file: directory sidecars become
/// `mmproj` / `mtp` attachments and auxiliary attachments already present are
/// preserved. The previous trailer bytes stay in the file as dead data - the
/// last trailer wins on read.
///
/// Sunset: [`V1_TRAILER_SHIM_SUNSET`].
pub fn export_v1_trailer(path: impl AsRef<std::path::Path>) -> Result<usize> {
    let path = path.as_ref();
    let mut attachments: Vec<(String, Vec<u8>)> = Vec::new();
    let index = crate::format::attachment_index_from_file(path)?;
    let mut f = std::fs::File::open(path).map_err(Error::Io)?;
    for att in &index {
        // mmproj/mtp are superseded by the sidecar directory.
        if att.kind == "mmproj" || att.kind == "mtp" {
            continue;
        }
        attachments.push((
            att.kind.clone(),
            crate::format::read_attachment_bytes(&mut f, att)?,
        ));
    }
    let v2 = {
        let mut r = std::fs::File::open(path).map_err(Error::Io)?;
        GrimFileV2::read(&mut r)?
    };
    for (entry, blob) in v2.sidecars.iter().zip(&v2.sidecar_blobs) {
        let kind = match entry.kind {
            sidecar_kind::VISION => "mmproj",
            sidecar_kind::MTP => "mtp",
            // loop/lora have no v1 trailer kind.
            _ => continue,
        };
        attachments.push((kind.to_string(), blob.clone()));
    }
    let mut w = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(Error::Io)?;
    crate::format::write_attachments(&mut w, &attachments)
}

/// Migrate a v1 file to v2 and carry its `GRIMATT` trailer across: sidecar
/// kinds go into the directory, auxiliary attachments stay as a trailer on
/// the v2 file. Returns the number of sidecars imported.
pub fn migrate_file(input: impl AsRef<std::path::Path>, output: impl AsRef<std::path::Path>) -> Result<usize> {
    let input = input.as_ref();
    let output = output.as_ref();
    {
        let mut r = std::fs::File::open(input).map_err(Error::Io)?;
        let mut w = std::io::BufWriter::new(std::fs::File::create(output).map_err(Error::Io)?);
        migrate_v1_to_v2(&mut r, &mut w)?;
        w.flush().map_err(Error::Io)?;
    }

    let Some(trailer) = import_v1_trailer(input)? else {
        return Ok(0);
    };
    for (kind, magic, blob) in &trailer.sidecars {
        put_sidecar(
            output,
            SidecarEntryV2 {
                kind: *kind,
                version: 1,
                inner_magic: *magic,
                ..Default::default()
            },
            blob.clone(),
        )?;
    }
    if !trailer.aux.is_empty() {
        let mut w = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(output)
            .map_err(Error::Io)?;
        crate::format::write_attachments(&mut w, &trailer.aux)?;
    }
    Ok(trailer.sidecars.len())
}

/// Pack f32 tensors little-endian into `(descriptors, payload)`.
fn pack_f32_tensors(tensors: &[(String, Vec<u32>, Vec<f32>)]) -> (Vec<GrimTensorEntryV2>, Vec<u8>) {
    let mut payload = Vec::new();
    let mut descs = Vec::with_capacity(tensors.len());
    for (name, shape, data) in tensors {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        descs.push(GrimTensorEntryV2 {
            name: name.clone(),
            shape: shape.clone(),
            payload_off: payload.len() as u64,
            payload_size: bytes.len() as u64,
            ..Default::default()
        });
        payload.extend_from_slice(&bytes);
    }
    (descs, payload)
}

/// Pack a **loop** sidecar: a `LoopConfig` JSON object plus f32 tensors packed
/// little-endian into the payload, with descriptors addressing it.
pub fn loop_sidecar(
    config: serde_json::Value,
    tensors: &[(String, Vec<u32>, Vec<f32>)],
) -> Result<GrimSidecar> {
    let (descs, payload) = pack_f32_tensors(tensors);
    Ok(GrimSidecar {
        kind: sidecar_kind::LOOP,
        version: 1,
        config,
        tensors: descs,
        payload,
    })
}

/// One named adapter inside the `lora` sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterSpec {
    pub name: String,
    pub rank: u32,
    pub alpha: f32,
    /// Module names this adapter targets (e.g. `q_proj`, `v_proj`).
    pub targets: Vec<String>,
}

/// Pack a **lora** sidecar: a set of named adapters plus their f32 tensors.
///
/// Adapter names must be unique and every tensor name must be prefixed by a
/// declared adapter name (`<adapter>.<...>`), so the set is self-consistent.
pub fn lora_sidecar(
    adapters: &[LoraAdapterSpec],
    tensors: &[(String, Vec<u32>, Vec<f32>)],
) -> Result<GrimSidecar> {
    if adapters.is_empty() {
        return Err(Error::Backend(
            "lora sidecar: at least one adapter is required".into(),
        ));
    }
    let mut names = std::collections::HashSet::new();
    for a in adapters {
        if a.name.is_empty() {
            return Err(Error::Backend("lora sidecar: empty adapter name".into()));
        }
        if !names.insert(a.name.as_str()) {
            return Err(Error::Backend(format!(
                "lora sidecar: duplicate adapter name '{}'",
                a.name
            )));
        }
        if a.rank == 0 {
            return Err(Error::Backend(format!(
                "lora sidecar: adapter '{}' has rank 0",
                a.name
            )));
        }
    }
    for (name, _, _) in tensors {
        let owner = name.split('.').next().unwrap_or("");
        if !names.contains(owner) {
            return Err(Error::Backend(format!(
                "lora sidecar: tensor '{name}' does not belong to a declared adapter"
            )));
        }
    }
    let config = serde_json::json!({
        "adapters": adapters
            .iter()
            .map(|a| serde_json::json!({
                "name": a.name,
                "rank": a.rank,
                "alpha": a.alpha,
                "targets": a.targets,
            }))
            .collect::<Vec<_>>(),
    });
    let (descs, payload) = pack_f32_tensors(tensors);
    Ok(GrimSidecar {
        kind: sidecar_kind::LORA,
        version: 1,
        config,
        tensors: descs,
        payload,
    })
}

/// Parse a sidecar kind from its CLI/HTTP name (`vision`, `mtp`, `loop`, `lora`).
pub fn sidecar_kind_from_str(s: &str) -> Result<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "vision" | "mmproj" => Ok(sidecar_kind::VISION),
        "mtp" | "draft" => Ok(sidecar_kind::MTP),
        "loop" => Ok(sidecar_kind::LOOP),
        "lora" => Ok(sidecar_kind::LORA),
        other => Err(Error::Backend(format!(
            "unknown sidecar kind '{other}' (expected vision, mtp, loop or lora)"
        ))),
    }
}

/// Remove one sidecar kind from a v2 file (no-op when absent). Rewrites the
/// container like [`put_sidecar`].
pub fn remove_sidecar(path: impl AsRef<std::path::Path>, kind: u8) -> Result<bool> {
    let path = path.as_ref();
    let mut src = std::fs::File::open(path).map_err(Error::Io)?;
    let mut out = GrimFileV2::read(&mut src)?;
    let Some(i) = out.sidecars.iter().position(|s| s.kind == kind) else {
        return Ok(false);
    };
    out.sidecars.remove(i);
    out.sidecar_blobs.remove(i);

    let tmp = path.with_extension(format!("grim.tmp2.{}", std::process::id()));
    {
        let file = std::fs::File::create(&tmp).map_err(Error::Io)?;
        let mut w = std::io::BufWriter::new(file);
        let (_header, assigned) = out.write(&mut w)?;
        for (old, new) in out.tensors.iter().zip(&assigned) {
            w.seek(SeekFrom::Start(new.payload_off))?;
            copy_range(&mut src, &mut w, old.payload_off, old.payload_size)?;
            if old.outlier_count > 0 {
                w.seek(SeekFrom::Start(new.outlier_off))?;
                copy_range(&mut src, &mut w, old.outlier_off, old.outlier_count as u64 * 6)?;
            }
        }
        // The writer already placed every sidecar blob at its assigned
        // offset; just drain the buffer and make it durable.
        w.flush().map_err(Error::Io)?;
        w.get_ref().sync_all().map_err(Error::Io)?;
    }
    std::fs::rename(&tmp, path).map_err(Error::Io)?;
    Ok(true)
}

/// Inner magic a sidecar kind carries in the directory.
pub fn sidecar_inner_magic(kind: u8) -> u32 {
    match kind {
        sidecar_kind::VISION => u32::from_le_bytes(*b"GSVS"),
        sidecar_kind::MTP => u32::from_le_bytes(*b"GSMT"),
        sidecar_kind::LOOP => u32::from_le_bytes(*b"GSLP"),
        sidecar_kind::LORA => u32::from_le_bytes(*b"GSLR"),
        _ => 0,
    }
}

/// Bytes to bolt on for `kind` from `path`: when the file is a v2 container that
/// already carries that kind, its verified blob; otherwise the raw file bytes
/// (an mmproj GGUF for vision, an MTP GGUF for mtp, ...).
pub fn sidecar_source_bytes(path: impl AsRef<std::path::Path>, kind: u8) -> Result<Vec<u8>> {
    let path = path.as_ref();
    let raw = std::fs::read(path).map_err(Error::Io)?;
    if raw.len() >= 5
        && raw[..4] == GRIM_MAGIC_PREFIX
        && raw[4] == GRIM_VERSION_V2
    {
        let mut r = std::io::Cursor::new(&raw);
        let v2 = GrimFileV2::read(&mut r)?;
        if let Some(i) = v2.sidecars.iter().position(|s| s.kind == kind) {
            return Ok(v2.sidecar_blobs[i].clone());
        }
    }
    Ok(raw)
}

/// One sidecar as reported by [`list_sidecars`].
#[derive(Debug, Clone, PartialEq)]
pub struct SidecarInfo {
    pub name: String,
    pub version: u8,
    pub size: u64,
    pub sha256: Option<[u8; 32]>,
}

/// List a container's sidecars: the v2 directory, or the v1 `GRIMATT` trailer
/// (whose kinds are reported by their v1 names, version 0).
pub fn list_sidecars(path: impl AsRef<std::path::Path>) -> Result<Vec<SidecarInfo>> {
    let path = path.as_ref();
    let mut f = std::fs::File::open(path).map_err(Error::Io)?;
    let mut magic = [0u8; 5];
    f.read_exact(&mut magic).map_err(Error::Io)?;
    if magic[..4] == GRIM_MAGIC_PREFIX && magic[4] == GRIM_VERSION_V2 {
        let mut r = std::fs::File::open(path).map_err(Error::Io)?;
        let v2 = GrimFileV2::read(&mut r)?;
        return Ok(v2
            .sidecars
            .iter()
            .map(|s| SidecarInfo {
                name: sidecar_kind::name(s.kind).to_string(),
                version: s.version,
                size: s.size,
                sha256: Some(s.sha256),
            })
            .collect());
    }
    let index = crate::format::attachment_index_from_file(path)?;
    Ok(index
        .iter()
        .map(|a| SidecarInfo {
            name: a.kind.clone(),
            version: 0,
            size: a.size,
            sha256: Some(a.sha256),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The v2 header round-trips byte-identically and rejects a CRC flip.
    #[test]
    fn v2_header_round_trips_and_rejects_crc_flip() {
        let h = GrimHeaderV2 {
            flags: header_flags::SIDECARS_PRESENT,
            metadata_off: 128,
            metadata_len: 42,
            tensor_dir_off: 170,
            tensor_dir_len: 7,
            ext_table_off: 177,
            ext_table_len: 9,
            sidecar_dir_off: 186,
            sidecar_dir_len: 64,
            payload_off: 256,
            payload_len: 4096,
            tensor_count: 2,
            ext_count: 1,
            sidecar_count: 1,
            align_log2: 7,
            index_off: 0,
            uuid: [7u8; 16],
        };
        let mut buf = Vec::new();
        h.write(&mut buf).unwrap();
        assert_eq!(buf.len(), GRIM_V2_HEADER_SIZE as usize);
        let back = GrimHeaderV2::read(&mut &buf[..]).unwrap();
        assert_eq!(back, h);

        // A one-bit flip anywhere in the header must be rejected by the CRC.
        let mut bad = buf.clone();
        bad[40] ^= 1;
        assert!(GrimHeaderV2::read(&mut &bad[..]).is_err());
    }

    /// Every truncation of a valid header is a typed error, never a panic.
    #[test]
    fn v2_header_totality_on_truncation() {
        let h = GrimHeaderV2::default();
        let mut buf = Vec::new();
        h.write(&mut buf).unwrap();
        for cut in 0..buf.len() {
            let res = GrimHeaderV2::read(&mut &buf[..cut]);
            assert!(res.is_err(), "prefix of {cut} bytes must be rejected");
        }
    }

    /// Tensor descriptor round-trips.
    #[test]
    fn v2_tensor_descriptor_round_trips() {
        let t = GrimTensorEntryV2 {
            name: "blk.0.attn_q.weight".into(),
            shape: vec![4096, 4096],
            form_id: 0x0300,
            layout_id: 2,
            flags: 1,
            ext_index: 3,
            payload_off: 512,
            payload_size: 1024,
            aux_off: 1536,
            aux_size: 64,
            outlier_off: 1600,
            outlier_count: 4,
            crc32: 0xdead_beef,
        };
        let mut buf = Vec::new();
        t.write(&mut buf).unwrap();
        assert_eq!(GrimTensorEntryV2::read(&mut &buf[..]).unwrap(), t);
    }

    /// The critical bit decides whether an unknown tag is fatal or skippable.
    #[test]
    fn ext_critical_bit_governs_unknown_tags() {
        let mut blob = ext::encode(&[(ext_tag::LEGACY_BASE_BITWIDTH, vec![4])]);
        blob.extend_from_slice(&999u16.to_le_bytes());
        blob.extend_from_slice(&1u16.to_le_bytes());
        blob.push(0xAB);
        // Critical (the default): unknown tag is an error.
        assert!(ext::decode(&blob).is_err());
        // Non-critical: the unknown tag is skipped and known ones survive.
        blob[2] &= !(ext::FLAG_CRITICAL as u8);
        blob[3] = 0;
        let recs = ext::decode(&blob).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(ext::find_field(&blob, ext_tag::LEGACY_BASE_BITWIDTH), Some(vec![4]));
    }

    /// A v2 file written and read back yields the same metadata, descriptors
    /// and extensions, and projects to a v1 file with the recorded bitwidth.
    #[test]
    fn v2_container_round_trips_and_projects_to_v1() {
        let mut meta = crate::gguf::GrimMetadata::default();
        meta.wavefront_size = 32;
        let f = GrimFileV2 {
            header: GrimHeaderV2::default(),
            metadata: meta,
            tensors: vec![GrimTensorEntryV2 {
                name: "w".into(),
                shape: vec![32, 32],
                form_id: 0x0300,
                layout_id: 2,
                ext_index: 0,
                payload_off: 0,
                payload_size: 512,
                ..Default::default()
            }],
            exts: vec![ext::encode(&[(ext_tag::LEGACY_BASE_BITWIDTH, vec![4])])],
            sidecars: vec![],
            sidecar_blobs: vec![],
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        let (header, entries) = f.write(&mut buf).unwrap();
        assert_eq!(header.sidecar_count, 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].payload_off, header.payload_off);
        buf.set_position(0);
        let back = GrimFileV2::read(&mut buf).unwrap();
        assert_eq!(back.tensors.len(), 1);
        assert_eq!(back.tensors[0].form_id, 0x0300);
        assert_eq!(back.exts.len(), 1);
        let v1 = project_v2_to_v1(&back).unwrap();
        assert_eq!(v1.tensors[0].base_bitwidth, 4);
        assert_eq!(v1.tensors[0].payload_size, 512);
    }

    /// Duplicate sidecar kinds are rejected at write time.
    #[test]
    fn v2_rejects_duplicate_sidecar_kinds() {
        let s = SidecarEntryV2 {
            kind: sidecar_kind::LORA,
            ..Default::default()
        };
        let f = GrimFileV2 {
            sidecars: vec![s.clone(), s],
            ..Default::default()
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        let err = f.write(&mut buf).unwrap_err().to_string();
        assert!(err.contains("duplicate sidecar kind"), "{err}");
    }

    /// Sidecar sub-containers round-trip for every kind, and a tampered byte
    /// is rejected by the CRC.
    #[test]
    fn sidecar_sub_container_round_trips_and_rejects_tamper() {
        use super::sidecar_kind;
        for kind in [
            sidecar_kind::VISION,
            sidecar_kind::MTP,
            sidecar_kind::LOOP,
            sidecar_kind::LORA,
        ] {
            let s = GrimSidecar {
                kind,
                version: 1,
                config: serde_json::json!({"schema": "test", "passes": 2}),
                tensors: vec![GrimTensorEntryV2 {
                    name: "w".into(),
                    shape: vec![4, 4],
                    payload_off: 0,
                    payload_size: 8,
                    ..Default::default()
                }],
                payload: vec![1, 2, 3, 4, 5, 6, 7, 8],
            };
            let enc = s.encode().unwrap();
            assert_eq!(GrimSidecar::decode(&enc).unwrap(), s, "kind {kind}");

            let mut bad = enc.clone();
            bad[GrimSidecar::HEADER_SIZE] ^= 1; // inside the JSON region
            assert!(
                GrimSidecar::decode(&bad).is_err(),
                "kind {kind}: a tampered byte must be rejected"
            );
        }

        // An undefined kind is refused on both sides.
        let bad_kind = GrimSidecar {
            kind: 9,
            ..Default::default()
        };
        assert!(bad_kind.encode().is_err());
    }

    /// A sidecar payload survives the v2 container round trip with its SHA
    /// identity, and a corrupted blob is rejected on read.
    #[test]
    fn v2_container_carries_sidecar_blobs_with_sha_identity() {
        let blob = GrimSidecar {
            kind: sidecar_kind::LOOP,
            version: 1,
            config: serde_json::json!({"prelude": [0, 10], "core": [10, 30], "coda": [30, 40], "passes": 2}),
            tensors: vec![],
            payload: vec![0xAB; 64],
        }
        .encode()
        .unwrap();
        let f = GrimFileV2 {
            sidecars: vec![SidecarEntryV2 {
                kind: sidecar_kind::LOOP,
                version: 1,
                inner_magic: u32::from_le_bytes(*b"GSLP"),
                ..Default::default()
            }],
            sidecar_blobs: vec![blob.clone()],
            ..Default::default()
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        f.write(&mut buf).unwrap();
        buf.set_position(0);
        let back = GrimFileV2::read(&mut buf).unwrap();
        assert_eq!(back.sidecars.len(), 1);
        assert_eq!(back.sidecar_blobs[0], blob);
        assert_ne!(back.sidecars[0].sha256, [0u8; 32]);

        // Corrupt one payload byte in the file: the SHA gate must refuse it.
        let pos = back.sidecars[0].offset as usize;
        let mut raw = buf.into_inner();
        raw[pos] ^= 0xFF;
        let mut c = std::io::Cursor::new(raw);
        let err = GrimFileV2::read(&mut c).unwrap_err().to_string();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
    }

    /// A small v2 file on disk: one tensor payload (0x5A) and one MTP sidecar.
    fn v2_fixture(tag: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "grim-v2-{tag}-{}.grim",
            std::process::id()
        ));
        let blob = GrimSidecar {
            kind: sidecar_kind::MTP,
            version: 1,
            config: serde_json::json!({"drafter": "nextn"}),
            tensors: vec![],
            payload: vec![7u8; 32],
        }
        .encode()
        .unwrap();
        let mut meta = crate::gguf::GrimMetadata::default();
        meta.wavefront_size = 32;
        let f = GrimFileV2 {
            metadata: meta,
            tensors: vec![GrimTensorEntryV2 {
                name: "w".into(),
                shape: vec![4, 4],
                payload_size: 64,
                ..Default::default()
            }],
            sidecars: vec![SidecarEntryV2 {
                kind: sidecar_kind::MTP,
                version: 1,
                inner_magic: u32::from_le_bytes(*b"GSMT"),
                ..Default::default()
            }],
            sidecar_blobs: vec![blob],
            ..Default::default()
        };
        let file = std::fs::File::create(&path).unwrap();
        let mut w = std::io::BufWriter::new(file);
        let (_h, assigned) = f.write(&mut w).unwrap();
        w.seek(SeekFrom::Start(assigned[0].payload_off)).unwrap();
        w.write_all(&vec![0x5Au8; 64]).unwrap();
        w.flush().unwrap();
        path
    }

    /// The v2 metadata rewrite must preserve the sidecar directory, its blobs
    /// and every tensor payload - the exact failure v1's rewrite has.
    #[test]
    fn v2_rewrite_metadata_preserves_sidecars_and_payloads() {
        let path = v2_fixture("rewrite");
        let before = {
            let mut r = std::fs::File::open(&path).unwrap();
            GrimFileV2::read(&mut r).unwrap()
        };
        // Drive the v1 entry point on purpose: it must delegate to the v2
        // rewrite for a v2 file (the training path calls this one).
        crate::format::rewrite_metadata(&path, |m| m.wavefront_size = 64).unwrap();
        let after = {
            let mut r = std::fs::File::open(&path).unwrap();
            GrimFileV2::read(&mut r).unwrap()
        };
        assert_eq!(after.metadata.wavefront_size, 64, "metadata must change");
        assert_eq!(
            after.sidecars, before.sidecars,
            "sidecar directory must survive a metadata rewrite"
        );
        assert_eq!(after.sidecar_blobs, before.sidecar_blobs);
        let mut raw = std::fs::File::open(&path).unwrap();
        raw.seek(SeekFrom::Start(after.tensors[0].payload_off)).unwrap();
        let mut b = [0u8; 64];
        raw.read_exact(&mut b).unwrap();
        assert!(b.iter().all(|x| *x == 0x5A), "payload must survive");
        std::fs::remove_file(&path).ok();
    }

    /// `put_sidecar` adds a new kind, replaces an existing one in place, and
    /// never grows the directory past one entry per kind.
    #[test]
    fn v2_put_sidecar_adds_and_replaces_by_kind() {
        let path = v2_fixture("put");
        let lora = GrimSidecar {
            kind: sidecar_kind::LORA,
            version: 1,
            config: serde_json::json!({"rank": 16}),
            tensors: vec![],
            payload: vec![1, 2, 3],
        }
        .encode()
        .unwrap();
        put_sidecar(
            &path,
            SidecarEntryV2 {
                kind: sidecar_kind::LORA,
                version: 1,
                inner_magic: u32::from_le_bytes(*b"GSLR"),
                ..Default::default()
            },
            lora.clone(),
        )
        .unwrap();
        let f = {
            let mut r = std::fs::File::open(&path).unwrap();
            GrimFileV2::read(&mut r).unwrap()
        };
        assert_eq!(f.sidecars.len(), 2, "mtp from the fixture plus lora");
        assert!(f.sidecar_blobs.contains(&lora));

        // Replacing the same kind must not add an entry.
        let lora2 = GrimSidecar {
            kind: sidecar_kind::LORA,
            version: 1,
            config: serde_json::json!({"rank": 32}),
            tensors: vec![],
            payload: vec![9],
        }
        .encode()
        .unwrap();
        put_sidecar(
            &path,
            SidecarEntryV2 {
                kind: sidecar_kind::LORA,
                version: 1,
                inner_magic: u32::from_le_bytes(*b"GSLR"),
                ..Default::default()
            },
            lora2.clone(),
        )
        .unwrap();
        let f2 = {
            let mut r = std::fs::File::open(&path).unwrap();
            GrimFileV2::read(&mut r).unwrap()
        };
        assert_eq!(f2.sidecars.len(), 2);
        assert_eq!(f2.sidecar_blobs.iter().filter(|b| **b == lora2).count(), 1);
        assert!(!f2.sidecar_blobs.contains(&lora), "old blob replaced");
        std::fs::remove_file(&path).ok();
    }

    /// v1 trailer shim: `mmproj`/`mtp` move into the v2 directory, `imatrix`
    /// stays an auxiliary attachment, and exporting rebuilds one trailer with
    /// all three - with their bytes intact.
    #[test]
    fn v1_trailer_shim_round_trips_through_v2() {
        let dir = std::env::temp_dir();
        let src = dir.join(format!("grim-shim-src-{}.grim", std::process::id()));
        let dst = dir.join(format!("grim-shim-dst-{}.grim", std::process::id()));
        {
            let mut meta = crate::gguf::GrimMetadata::default();
            meta.wavefront_size = 32;
            let v1 = crate::format::GrimFile {
                header: GrimHeader::new(1, 0),
                metadata: meta,
                tensors: vec![GrimTensorEntry {
                    name: "w".into(),
                    shape: vec![8, 8],
                    base_bitwidth: 4,
                    payload_size: 32,
                    ..Default::default()
                }],
                wave: WaveSize::W32,
                tensors_by_name: Default::default(),
                kv_blobs: Default::default(),
            };
            let f = std::fs::File::create(&src).unwrap();
            let mut w = std::io::BufWriter::new(f);
            let entries = v1.write(&mut w).unwrap();
            w.seek(SeekFrom::Start(entries[0].payload_offset)).unwrap();
            w.write_all(&[0x5Au8; 32]).unwrap();
            w.flush().unwrap();
            crate::format::write_attachments(
                &mut w,
                &[
                    ("mmproj".into(), vec![1u8; 8]),
                    ("mtp".into(), vec![2u8; 8]),
                    ("imatrix".into(), vec![3u8; 8]),
                ],
            )
            .unwrap();
        }

        // Migrate: two sidecars into the directory, imatrix kept as a trailer.
        let n = migrate_file(&src, &dst).unwrap();
        assert_eq!(n, 2, "mmproj and mtp import as sidecars");
        let v2 = {
            let mut r = std::fs::File::open(&dst).unwrap();
            GrimFileV2::read(&mut r).unwrap()
        };
        assert_eq!(v2.sidecars.len(), 2);
        assert!(v2.sidecars.iter().any(|s| s.kind == sidecar_kind::VISION));
        assert!(v2.sidecars.iter().any(|s| s.kind == sidecar_kind::MTP));

        // Export rebuilds one trailer carrying all three attachments.
        export_v1_trailer(&dst).unwrap();
        let imported = import_v1_trailer(&dst).unwrap().unwrap();
        assert_eq!(imported.sidecars.len(), 2);
        assert_eq!(imported.aux.len(), 1);
        assert_eq!(imported.aux[0].0, "imatrix");
        assert_eq!(imported.aux[0].1, vec![3u8; 8], "aux blob intact");
        let mmproj = imported
            .sidecars
            .iter()
            .find(|(k, _, _)| *k == sidecar_kind::VISION)
            .unwrap();
        assert_eq!(mmproj.2, vec![1u8; 8], "vision blob intact");

        std::fs::remove_file(&src).ok();
        std::fs::remove_file(&dst).ok();
    }

    /// The lora sidecar carries a named adapter set, validates it, and
    /// round-trips through a container with exact tensor bytes.
    #[test]
    fn lora_sidecar_round_trips_a_named_adapter_set() {
        let adapters = vec![
            LoraAdapterSpec {
                name: "sql".into(),
                rank: 16,
                alpha: 32.0,
                targets: vec!["q_proj".into(), "v_proj".into()],
            },
            LoraAdapterSpec {
                name: "style".into(),
                rank: 8,
                alpha: 16.0,
                targets: vec!["o_proj".into()],
            },
        ];
        let tensors = vec![
            (
                "sql.layers.0.q_proj.lora_a".to_string(),
                vec![2u32, 2],
                vec![0.5f32, -1.0, 2.0, 3.5],
            ),
            (
                "sql.layers.0.q_proj.lora_b".to_string(),
                vec![1u32, 2],
                vec![7.0f32, -0.5],
            ),
            (
                "style.layers.3.o_proj.lora_a".to_string(),
                vec![1u32, 1],
                vec![9.0f32],
            ),
        ];
        let side = lora_sidecar(&adapters, &tensors).unwrap();
        assert_eq!(side.kind, sidecar_kind::LORA);

        let f = GrimFileV2 {
            sidecars: vec![SidecarEntryV2 {
                kind: sidecar_kind::LORA,
                version: 1,
                inner_magic: u32::from_le_bytes(*b"GSLR"),
                ..Default::default()
            }],
            sidecar_blobs: vec![side.encode().unwrap()],
            ..Default::default()
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        f.write(&mut buf).unwrap();
        buf.set_position(0);
        let back = GrimFileV2::read(&mut buf).unwrap();
        let decoded = GrimSidecar::decode(&back.sidecar_blobs[0]).unwrap();

        let list = decoded.config["adapters"].as_array().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0]["name"], "sql");
        assert_eq!(list[0]["rank"], 16);
        assert_eq!(list[0]["targets"][1], "v_proj");
        assert_eq!(list[1]["name"], "style");

        for (desc, (name, shape, data)) in decoded.tensors.iter().zip(&tensors) {
            assert_eq!(&desc.name, name);
            assert_eq!(&desc.shape, shape);
            let s = desc.payload_off as usize;
            let e = s + desc.payload_size as usize;
            let got: Vec<f32> = decoded.payload[s..e]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(&got, data, "tensor {name} payload");
        }

        // Validation: a duplicate adapter name, and a tensor with no owner.
        let dup = vec![adapters[0].clone(), adapters[0].clone()];
        let err = lora_sidecar(&dup, &tensors).unwrap_err().to_string();
        assert!(err.contains("duplicate adapter name"), "{err}");
        let orphan = vec![("ghost.x.lora_a".to_string(), vec![1u32], vec![1.0f32])];
        let err = lora_sidecar(&adapters, &orphan).unwrap_err().to_string();
        assert!(err.contains("does not belong"), "{err}");
    }

    /// A loop sidecar packs config + f32 tensors and survives the container.
    #[test]
    fn loop_sidecar_round_trips_through_a_v2_file() {
        let cfg = serde_json::json!({
            "schema": "loopedqwen", "version": 4,
            "core_start": 10, "core_end": 30, "num_passes": 2
        });
        let tensors = vec![
            ("pass0.lora_a".to_string(), vec![2u32, 3], vec![0.5f32, -1.0, 2.0, 3.5, -4.0, 0.25]),
            ("pass1.lora_b".to_string(), vec![1u32, 2], vec![7.0f32, -0.5]),
        ];
        let side = loop_sidecar(cfg.clone(), &tensors).unwrap();
        assert_eq!(side.kind, sidecar_kind::LOOP);

        let blob = side.encode().unwrap();
        let f = GrimFileV2 {
            sidecars: vec![SidecarEntryV2 {
                kind: sidecar_kind::LOOP,
                version: 1,
                inner_magic: u32::from_le_bytes(*b"GSLP"),
                ..Default::default()
            }],
            sidecar_blobs: vec![blob],
            ..Default::default()
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        f.write(&mut buf).unwrap();
        buf.set_position(0);
        let back = GrimFileV2::read(&mut buf).unwrap();
        let decoded = GrimSidecar::decode(&back.sidecar_blobs[0]).unwrap();
        assert_eq!(decoded.config, cfg);

        // Per-pass tensors come back with their shape and exact f32 payload.
        assert_eq!(decoded.tensors.len(), 2);
        for (desc, (name, shape, data)) in decoded.tensors.iter().zip(&tensors) {
            assert_eq!(&desc.name, name);
            assert_eq!(&desc.shape, shape);
            let s = desc.payload_off as usize;
            let e = s + desc.payload_size as usize;
            let got: Vec<f32> = decoded.payload[s..e]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(&got, data, "tensor {name} payload");
        }
    }

    /// v1 -> v2 -> v1 keeps metadata, tensor identity, bitwidth and payload
    /// bytes intact (the M0 migration gate).
    #[test]
    fn v1_migrates_to_v2_and_back_with_payloads_intact() {
        use crate::format::GrimFile;
        let entry = |name: &str, shape: Vec<usize>, bw: u8, size: u64| GrimTensorEntry {
            name: name.into(),
            shape,
            base_bitwidth: bw,
            payload_size: size,
            ..Default::default()
        };
        let mut meta = crate::gguf::GrimMetadata::default();
        meta.wavefront_size = 32;
        let v1 = GrimFile {
            header: GrimHeader::new(2, 0),
            metadata: meta,
            tensors: vec![
                entry("a", vec![16, 16], 4, 128),
                entry("b", vec![8, 8], 8, 256),
            ],
            wave: WaveSize::W32,
            tensors_by_name: Default::default(),
            kv_blobs: Default::default(),
        };

        // Write v1 and fill each payload with a recognisable pattern.
        let mut file = std::io::Cursor::new(Vec::new());
        let entries = v1.write(&mut file).unwrap();
        for (i, e) in entries.iter().enumerate() {
            file.seek(SeekFrom::Start(e.payload_offset)).unwrap();
            file.write_all(&vec![0xA0 + i as u8; e.payload_size as usize])
                .unwrap();
        }

        // Migrate to v2.
        file.set_position(0);
        let v1_len = file.get_ref().len() as u64;
        let mut v2buf = std::io::Cursor::new(Vec::new());
        migrate_v1_to_v2(&mut file, &mut v2buf).unwrap();

        // M0 size bound: v2 may add a larger header (128 vs 17 B), one TLV
        // extension per tensor and payload alignment, but nothing more.
        let v2_len = v2buf.get_ref().len() as u64;
        assert!(
            v2_len <= v1_len + 2048,
            "v2 ({v2_len} B) grew beyond the v1 file ({v1_len} B) plus header/extension overhead"
        );

        // A v2 container is read through the same GrimFile entry (version
        // dispatch) and projects to the v1 representation.
        v2buf.set_position(0);
        let projected = GrimFile::read(&mut v2buf).unwrap();
        assert_eq!(projected.tensors.len(), 2);
        assert_eq!(projected.tensors[0].name, "a");
        assert_eq!(projected.tensors[0].base_bitwidth, 4);
        assert_eq!(projected.tensors[1].base_bitwidth, 8);
        assert_eq!(projected.metadata.wavefront_size, 32);

        // Payload bytes survive at the v2-assigned offsets.
        for (i, e) in projected.tensors.iter().enumerate() {
            v2buf.seek(SeekFrom::Start(e.payload_offset)).unwrap();
            let mut b = vec![0u8; e.payload_size as usize];
            v2buf.read_exact(&mut b).unwrap();
            assert!(
                b.iter().all(|x| *x == 0xA0 + i as u8),
                "payload {i} corrupted by migration"
            );
        }

        // And back to v1.
        v2buf.set_position(0);
        let mut v1buf = std::io::Cursor::new(Vec::new());
        export_v2_to_v1(&mut v2buf, &mut v1buf).unwrap();
        v1buf.set_position(0);
        let back = GrimFile::read(&mut v1buf).unwrap();
        assert_eq!(back.tensors.len(), 2);
        assert_eq!(back.tensors[1].name, "b");
        assert_eq!(back.tensors[1].base_bitwidth, 8);
    }

    /// Id-registry invariants: reserved ids are never writable, no id appears
    /// twice, and GQ4_L is experimental (not default-eligible) until its gate
    /// passes.
    #[test]
    fn id_registry_is_immutable_and_reserved_ids_are_never_written() {
        use super::ids::{self, form, layout};
        for reserved in [form::RESERVED_MXFP4, form::RESERVED_NVFP4] {
            assert!(
                !ids::form_is_writable(reserved),
                "reserved form id {reserved:#06x} must not be writable"
            );
        }
        // The pre-permuted layout is reserved (never written) until T5.1.
        assert_eq!(layout::RESERVED_WMMA_IU4_32_PREPERMUTED, 7);

        let mut all: Vec<u16> = ids::PRODUCTION_FORMS.iter().copied().collect();
        all.extend_from_slice(ids::EXPERIMENTAL_FORMS);
        let mut sorted = all.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len(), "an id appears in both lists");

        // The judge's rule, pinned: GQ4_L is emitted only experimentally until
        // the IU4 default gate passes in both regimes on both cards.
        assert!(ids::form_is_writable(form::GQ4_L));
        assert!(!ids::form_is_default_eligible(form::GQ4_L));
        assert!(ids::form_is_default_eligible(form::COMPAT));
    }

    /// A truncated sidecar prefix must be rejected, not indexed: the reader
    /// validates the 28-byte header and the JSON region before trusting any
    /// offset, so a short or payload-less blob returns an error.
    #[test]
    fn sidecar_decode_rejects_truncated_blobs() {
        let side = GrimSidecar {
            kind: sidecar_kind::MTP,
            version: 1,
            config: serde_json::json!({"a": 1}),
            tensors: Vec::new(),
            payload: vec![0x5A; 8],
        };
        let good = side.encode().expect("encode sidecar");
        for cut in 0..=GrimSidecar::HEADER_SIZE {
            assert!(
                GrimSidecar::decode(&good[..cut]).is_err(),
                "truncating to {cut} bytes must be rejected"
            );
        }
    }
}
