//! Minimal ELF64 note reader for AMDGPU code objects.
//!
//! Extracts per-kernel resource usage (VGPRs, SGPRs, LDS bytes) from the
//! `NT_AMDGPU_METADATA` note: a MessagePack document, prefixed with the
//! `MSGPACK` magic, that `llvm-readelf -n` renders as YAML.
//!
//! No external dependency: the ELF note walk and the MessagePack subset the
//! metadata uses are implemented here. Every failure path returns `None` so a
//! caller falls back to a heuristic instead of acting on half-parsed metadata.

use std::path::Path;

/// Per-entry resources from one metadata record.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryResources {
    /// Kernel entry symbol (`.name`).
    pub name: String,
    /// `.vgpr_count` - vector registers per thread.
    pub vgprs: Option<u32>,
    /// `.sgpr_count` - scalar registers per wave.
    pub sgprs: Option<u32>,
    /// `.group_segment_fixed_size` - static LDS bytes per workgroup.
    pub lds_bytes: Option<u32>,
}

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const SHT_NOTE: u32 = 7;
const NT_AMDGPU_METADATA: u32 = 32;
const MSGPACK_MAGIC: &[u8] = b"MSGPACK";

/// Read one u16/u32/u64 little-endian field from `buf` at `off`.
fn le_u16(buf: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(buf.get(off..off + 2)?.try_into().ok()?))
}
fn le_u32(buf: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(buf.get(off..off + 4)?.try_into().ok()?))
}
fn le_u64(buf: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
}

/// All notes `(name, type, desc)` in the ELF's `SHT_NOTE` sections.
fn elf_notes(bytes: &[u8]) -> Option<Vec<(&[u8], u32, &[u8])>> {
    if bytes.get(0..4)? != ELF_MAGIC {
        return None;
    }
    if *bytes.get(4)? != ELFCLASS64 || *bytes.get(5)? != ELFDATA2LSB {
        return None;
    }
    let e_shoff = le_u64(bytes, 0x28)? as usize;
    let e_shentsize = le_u16(bytes, 0x3a)? as usize;
    let e_shnum = le_u16(bytes, 0x3c)? as usize;
    if e_shnum == 0 {
        return None;
    }
    let mut notes = Vec::new();
    for i in 0..e_shnum {
        let sh = e_shoff.checked_add(i.checked_mul(e_shentsize)?)?;
        let sh_type = le_u32(bytes, sh + 4)?;
        if sh_type != SHT_NOTE {
            continue;
        }
        let sh_offset = le_u64(bytes, sh + 0x18)? as usize;
        let sh_size = le_u64(bytes, sh + 0x20)? as usize;
        let section = bytes.get(sh_offset..sh_offset.checked_add(sh_size)?)?;
        let mut pos = 0usize;
        while pos + 12 <= section.len() {
            let namesz = le_u32(section, pos)? as usize;
            let descsz = le_u32(section, pos + 4)? as usize;
            let ntype = le_u32(section, pos + 8)?;
            pos += 12;
            let name = section.get(pos..pos.checked_add(namesz)?)?;
            pos = pos.checked_add(namesz)?.next_multiple_of(4);
            let desc = section.get(pos..pos.checked_add(descsz)?)?;
            pos = pos.checked_add(descsz)?.next_multiple_of(4);
            // Names are NUL-padded fixed-size fields; keep the text before
            // the first NUL.
            let name = name.split(|&b| b == 0).next().unwrap_or(name);
            notes.push((name, ntype, desc));
        }
    }
    Some(notes)
}

/// MessagePack value subset used by the metadata document.
#[derive(Debug, Clone, PartialEq)]
enum MpValue {
    Nil,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<MpValue>),
    Map(Vec<(MpValue, MpValue)>),
}

impl MpValue {
    fn as_u32(&self) -> Option<u32> {
        match *self {
            MpValue::Uint(v) => u32::try_from(v).ok(),
            MpValue::Int(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            MpValue::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// Bounds-checked MessagePack decoder with a nesting cap.
struct MpDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

const MP_MAX_DEPTH: u32 = 64;

impl<'a> MpDecoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let out = self.buf.get(self.pos..self.pos.checked_add(n)?)?;
        self.pos += n;
        Some(out)
    }

    fn be(&mut self, n: usize) -> Option<u64> {
        let bytes = self.take(n)?;
        let mut v = 0u64;
        for &b in bytes {
            v = (v << 8) | b as u64;
        }
        Some(v)
    }

    fn str_bytes(&mut self, len: usize) -> Option<String> {
        String::from_utf8(self.take(len)?.to_vec()).ok()
    }

    fn value(&mut self, depth: u32) -> Option<MpValue> {
        if depth > MP_MAX_DEPTH {
            return None;
        }
        let marker = *self.take(1)?.first()?;
        Some(match marker {
            0x00..=0x7f => MpValue::Uint(marker as u64),
            0x80..=0x8f => self.map((marker & 0x0f) as usize, depth)?,
            0x90..=0x9f => self.array((marker & 0x0f) as usize, depth)?,
            0xa0..=0xbf => MpValue::Str(self.str_bytes((marker & 0x1f) as usize)?),
            0xc0 => MpValue::Nil,
            0xc2 => MpValue::Bool(false),
            0xc3 => MpValue::Bool(true),
            0xc4 => {
                let n = self.be(1)? as usize;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            0xc5 => {
                let n = self.be(2)? as usize;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            0xc6 => {
                let n = self.be(4)? as usize;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            // ext family: keep the payload as opaque bytes (type tag dropped).
            0xc7 => {
                let n = self.be(1)? as usize;
                self.take(1)?;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            0xc8 => {
                let n = self.be(2)? as usize;
                self.take(1)?;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            0xc9 => {
                let n = self.be(4)? as usize;
                self.take(1)?;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            0xca => MpValue::Float(f32::from_bits(self.be(4)? as u32) as f64),
            0xcb => MpValue::Float(f64::from_bits(self.be(8)?)),
            0xcc => MpValue::Uint(self.be(1)?),
            0xcd => MpValue::Uint(self.be(2)?),
            0xce => MpValue::Uint(self.be(4)?),
            0xcf => MpValue::Uint(self.be(8)?),
            0xd0 => MpValue::Int(self.be(1)? as u8 as i8 as i64),
            0xd1 => MpValue::Int(self.be(2)? as u16 as i16 as i64),
            0xd2 => MpValue::Int(self.be(4)? as u32 as i32 as i64),
            0xd3 => MpValue::Int(self.be(8)? as i64),
            0xd4..=0xd8 => {
                let n = match marker {
                    0xd4 => 1,
                    0xd5 => 2,
                    0xd6 => 4,
                    0xd7 => 8,
                    _ => 16,
                };
                self.take(1)?;
                MpValue::Bin(self.take(n)?.to_vec())
            }
            0xd9 => {
                let n = self.be(1)? as usize;
                MpValue::Str(self.str_bytes(n)?)
            }
            0xda => {
                let n = self.be(2)? as usize;
                MpValue::Str(self.str_bytes(n)?)
            }
            0xdb => {
                let n = self.be(4)? as usize;
                MpValue::Str(self.str_bytes(n)?)
            }
            0xdc => {
                let n = self.be(2)? as usize;
                self.array(n, depth)?
            }
            0xdd => {
                let n = self.be(4)? as usize;
                self.array(n, depth)?
            }
            0xde => {
                let n = self.be(2)? as usize;
                self.map(n, depth)?
            }
            0xdf => {
                let n = self.be(4)? as usize;
                self.map(n, depth)?
            }
            0xe0..=0xff => MpValue::Int(marker as i8 as i64),
            // 0xc1 is never used by a valid encoder.
            _ => return None,
        })
    }

    fn array(&mut self, n: usize, depth: u32) -> Option<MpValue> {
        // Each element costs at least one byte: reject a count the buffer
        // cannot possibly satisfy before allocating.
        if n > self.buf.len().saturating_sub(self.pos) {
            return None;
        }
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            items.push(self.value(depth + 1)?);
        }
        Some(MpValue::Array(items))
    }

    fn map(&mut self, n: usize, depth: u32) -> Option<MpValue> {
        if n > self.buf.len().saturating_sub(self.pos) {
            return None;
        }
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            let k = self.value(depth + 1)?;
            let v = self.value(depth + 1)?;
            items.push((k, v));
        }
        Some(MpValue::Map(items))
    }
}

/// Recursively collect every map that has a string `.name` into an entry.
fn collect_entries(v: &MpValue, out: &mut Vec<EntryResources>) {
    match v {
        MpValue::Map(items) => {
            let name = items
                .iter()
                .find(|(k, _)| k.as_str() == Some(".name"))
                .and_then(|(_, v)| v.as_str());
            if let Some(name) = name {
                let field = |key: &str| {
                    items
                        .iter()
                        .find(|(k, _)| k.as_str() == Some(key))
                        .and_then(|(_, v)| v.as_u32())
                };
                out.push(EntryResources {
                    name: name.to_string(),
                    vgprs: field(".vgpr_count"),
                    sgprs: field(".sgpr_count"),
                    lds_bytes: field(".group_segment_fixed_size"),
                });
            }
            for (_, v) in items {
                collect_entries(v, out);
            }
        }
        MpValue::Array(items) => {
            for item in items {
                collect_entries(item, out);
            }
        }
        _ => {}
    }
}

/// Decode one `NT_AMDGPU_METADATA` note descriptor.
///
/// `None` on any decode failure or when the document holds no kernel entry.
pub fn entries_from_metadata_note(desc: &[u8]) -> Option<Vec<EntryResources>> {
    let payload = desc.strip_prefix(MSGPACK_MAGIC).unwrap_or(desc);
    let mut decoder = MpDecoder::new(payload);
    let doc = decoder.value(0)?;
    let mut entries = Vec::new();
    collect_entries(&doc, &mut entries);
    if entries.is_empty() {
        None
    } else {
        Some(entries)
    }
}

/// Per-entry resources of every kernel in a code object.
///
/// `None` when the object has no AMDGPU metadata note or it cannot be decoded.
pub fn entries_from_code_object(bytes: &[u8]) -> Option<Vec<EntryResources>> {
    let notes = elf_notes(bytes)?;
    for (name, ntype, desc) in notes {
        if ntype == NT_AMDGPU_METADATA && (name.is_empty() || name == b"AMDGPU") {
            if let Some(entries) = entries_from_metadata_note(desc) {
                return Some(entries);
            }
        }
    }
    None
}

/// [`entries_from_code_object`] for a file (e.g. a cached `.hsaco`).
pub fn entries_from_hsaco(path: impl AsRef<Path>) -> Option<Vec<EntryResources>> {
    entries_from_code_object(&std::fs::read(path).ok()?)
}

/// One entry's resources by exact name.
pub fn entry_resources(bytes: &[u8], entry: &str) -> Option<EntryResources> {
    entries_from_code_object(bytes)?
        .into_iter()
        .find(|e| e.name == entry)
}

/// Compile the MMQ translation unit once for `arch` and index every entry's
/// resources by name.
///
/// The whole TU is compiled regardless of which entry is requested, so one
/// compile yields the metadata of every format and WMMA tile. `None` when
/// hipRTC or the metadata is unavailable - callers fall back to heuristics.
pub fn mmq_tu_resources(arch: &str) -> Option<std::collections::HashMap<String, EntryResources>> {
    use crate::kernels::{charon, iq_gemm, mmq_rdna, shared_device_fns};
    let mut src = String::new();
    src.push_str(shared_device_fns::KERNEL_SOURCE);
    src.push_str(charon::KERNEL_SOURCE);
    src.push_str(iq_gemm::KERNEL_SOURCE);
    src.push_str(&mmq_rdna::mmq_rdna_source());
    let probe_entry = mmq_rdna::MmqFormat::Q4_0.wmma_entry(64, 64);
    let (code, _) = crate::device::helpers::jit_compile_hsaco(&src, &probe_entry, arch).ok()?;
    let entries = entries_from_code_object(&code)?;
    Some(entries.into_iter().map(|e| (e.name.clone(), e)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny MessagePack encoder for the shapes the tests need.
    fn mp_map(pairs: &[(&str, Mp)]) -> Vec<u8> {
        assert!(pairs.len() < 16);
        let mut out = vec![0x80 | pairs.len() as u8];
        for (k, v) in pairs {
            out.push(0xa0 | k.len() as u8);
            out.extend_from_slice(k.as_bytes());
            out.extend(v.0.clone());
        }
        out
    }
    fn mp_array(items: &[Mp]) -> Vec<u8> {
        assert!(items.len() < 16);
        let mut out = vec![0x90 | items.len() as u8];
        for item in items {
            out.extend_from_slice(&item.0);
        }
        out
    }
    fn mp_str(s: &str) -> Mp {
        assert!(s.len() < 32);
        let mut out = vec![0xa0 | s.len() as u8];
        out.extend_from_slice(s.as_bytes());
        Mp(out)
    }
    fn mp_u32(v: u32) -> Mp {
        if v < 128 {
            Mp(vec![v as u8])
        } else {
            let mut out = vec![0xce];
            out.extend_from_slice(&v.to_be_bytes());
            Mp(out)
        }
    }
    struct Mp(Vec<u8>);

    fn sample_metadata() -> Vec<u8> {
        let k1 = mp_map(&[
            (".name", mp_str("grim_mmq_wmma_q4_0_64x64")),
            (".vgpr_count", mp_u32(120)),
            (".sgpr_count", mp_u32(96)),
            (".group_segment_fixed_size", mp_u32(5632)),
        ]);
        let k2 = mp_map(&[
            (".name", mp_str("grim_mmq_wmma_q4_0_128x128")),
            (".vgpr_count", mp_u32(168)),
            (".group_segment_fixed_size", mp_u32(11264)),
        ]);
        mp_map(&[("amdhsa.kernels", Mp(mp_array(&[Mp(k1), Mp(k2)])))])
    }

    #[test]
    fn metadata_note_decodes_every_kernel_entry() {
        let mut desc = MSGPACK_MAGIC.to_vec();
        desc.extend(sample_metadata());
        let entries = entries_from_metadata_note(&desc).expect("decode");
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0],
            EntryResources {
                name: "grim_mmq_wmma_q4_0_64x64".into(),
                vgprs: Some(120),
                sgprs: Some(96),
                lds_bytes: Some(5632),
            }
        );
        assert_eq!(entries[1].vgprs, Some(168));
        assert_eq!(entries[1].sgprs, None);
    }

    #[test]
    fn magic_prefix_is_optional_but_required_keys_are_not() {
        // Without the magic the document still decodes from offset 0.
        assert!(entries_from_metadata_note(&sample_metadata()).is_some());
        // A document with no `.name` yields None, not an empty list.
        let no_name = mp_map(&[(".vgpr_count", mp_u32(64))]);
        assert_eq!(entries_from_metadata_note(&no_name), None);
    }

    #[test]
    fn truncated_and_garbage_inputs_are_none() {
        let mut desc = MSGPACK_MAGIC.to_vec();
        desc.extend(sample_metadata());
        for cut in 0..desc.len() {
            assert_eq!(
                entries_from_metadata_note(&desc[..cut]),
                None,
                "truncated at {cut} must not half-parse"
            );
        }
        assert_eq!(entries_from_metadata_note(&[0xc1]), None);
        assert_eq!(
            entries_from_metadata_note(&[0xdf, 0xff, 0xff, 0xff, 0xff]),
            None
        );
    }

    #[test]
    fn nesting_depth_is_capped() {
        // 200 nested single-element arrays: must be rejected, not recurse.
        let mut deep = vec![0u8; 200];
        for (i, b) in deep.iter_mut().enumerate() {
            *b = if i < 199 { 0x91 } else { 0x00 };
        }
        assert_eq!(entries_from_metadata_note(&deep), None);
    }

    /// Build a minimal little-endian ELF64 with one SHT_NOTE section.
    fn elf_with_note(desc: &[u8]) -> Vec<u8> {
        let note_name = b"AMDGPU\0\0";
        let mut note = Vec::new();
        note.extend_from_slice(&(note_name.len() as u32).to_le_bytes());
        note.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        note.extend_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
        note.extend_from_slice(note_name);
        note.extend_from_slice(desc);
        while note.len() % 4 != 0 {
            note.push(0);
        }

        let ehsize = 64usize;
        let shentsize = 64usize;
        let note_off = ehsize + shentsize;
        let mut elf = vec![0u8; note_off];
        elf[0..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = ELFCLASS64;
        elf[5] = ELFDATA2LSB;
        elf[6] = 1;
        // e_shoff = 64, e_shentsize = 64, e_shnum = 1
        elf[0x28..0x30].copy_from_slice(&(ehsize as u64).to_le_bytes());
        elf[0x3a..0x3c].copy_from_slice(&(shentsize as u16).to_le_bytes());
        elf[0x3c..0x3e].copy_from_slice(&1u16.to_le_bytes());
        // section header: sh_type = SHT_NOTE, sh_offset, sh_size
        let sh = ehsize;
        elf[sh + 4..sh + 8].copy_from_slice(&SHT_NOTE.to_le_bytes());
        elf[sh + 0x18..sh + 0x20].copy_from_slice(&(note_off as u64).to_le_bytes());
        elf[sh + 0x20..sh + 0x28].copy_from_slice(&(note.len() as u64).to_le_bytes());
        elf.extend_from_slice(&note);
        elf
    }

    #[test]
    fn elf_note_walker_finds_the_metadata_note() {
        let mut desc = MSGPACK_MAGIC.to_vec();
        desc.extend(sample_metadata());
        let elf = elf_with_note(&desc);
        let entries = entries_from_code_object(&elf).expect("walk");
        assert_eq!(entries.len(), 2);

        // A non-ELF blob and an ELF without notes are both None.
        assert_eq!(entries_from_code_object(b"not an elf"), None);
        let mut no_notes = elf_with_note(&desc);
        no_notes[64 + 4..64 + 8].copy_from_slice(&1u32.to_le_bytes()); // SHT_PROGBITS
        assert_eq!(entries_from_code_object(&no_notes), None);
    }
}
