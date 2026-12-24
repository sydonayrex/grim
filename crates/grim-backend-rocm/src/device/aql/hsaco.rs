//! Minimal HSACO (AMD GPU code object ELF) reader for the AQL prototype.
//!
//! Only what the prototype needs: PT_LOAD segments for loading, the symbol
//! table for the kernel descriptor address, and the AMDGPU metadata note
//! (code object v3+ msgpack) for kernarg layout and resource sizes.
//! No dependencies; malformed input is rejected, never guessed.

/// Program header segment (PT_LOAD).
#[derive(Debug, Clone, Copy)]
pub struct Segment {
    pub offset: u64,
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub flags: u32,
}

/// One ELF symbol.
#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub value: u64,
    pub size: u64,
}

/// One explicit kernel argument from the metadata.
#[derive(Debug, Clone)]
pub struct KernelArg {
    /// Byte offset in the kernarg segment.
    pub offset: u32,
    /// Byte size in the kernarg segment.
    pub size: u32,
    /// `value_kind` (e.g. "global_buffer", "by_value").
    pub value_kind: String,
}

/// Per-kernel facts the dispatcher needs.
#[derive(Debug, Clone)]
pub struct KernelInfo {
    /// Demangled kernel name.
    pub name: String,
    /// Symbol name of the kernel descriptor in the ELF.
    pub symbol: String,
    /// Address of the kernel descriptor relative to the ELF image base.
    pub descriptor_vaddr: u64,
    /// Kernarg segment size in bytes.
    pub kernarg_size: u32,
    /// Kernarg segment alignment.
    pub kernarg_align: u32,
    /// Static LDS bytes.
    pub group_segment_size: u32,
    /// Static scratch bytes per wave.
    pub private_segment_size: u32,
    /// Whether the kernel uses the scratch ring for its stack at run time.
    pub uses_dynamic_stack: bool,
    /// Explicit arguments in signature order.
    pub args: Vec<KernelArg>,
    /// Implicit arguments the dispatcher fills from the launch geometry.
    pub hidden_args: Vec<KernelArg>,
}

/// Parsed HSACO image.
#[derive(Debug, Clone)]
pub struct HsacoImage {
    pub segments: Vec<Segment>,
    pub symbols: Vec<Symbol>,
    /// Raw metadata note payload (msgpack for code object v3+).
    pub metadata: Vec<u8>,
}

/// HSACO parse failure.
#[derive(Debug)]
pub enum HsacoError {
    Truncated(&'static str),
    BadMagic,
    NotElf64,
    Unsupported(&'static str),
    Missing(&'static str),
}

impl std::fmt::Display for HsacoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HsacoError::Truncated(what) => write!(f, "truncated {what}"),
            HsacoError::BadMagic => write!(f, "not an ELF64 little-endian object"),
            HsacoError::NotElf64 => write!(f, "unsupported ELF class"),
            HsacoError::Unsupported(what) => write!(f, "unsupported {what}"),
            HsacoError::Missing(what) => write!(f, "missing {what}"),
        }
    }
}

impl std::error::Error for HsacoError {}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, HsacoError> {
    bytes
        .get(offset..offset + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or(HsacoError::Truncated("u16"))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, HsacoError> {
    bytes
        .get(offset..offset + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or(HsacoError::Truncated("u32"))
}

fn read_be_u16(bytes: &[u8], offset: usize) -> Result<u16, HsacoError> {
    bytes
        .get(offset..offset + 2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
        .ok_or(HsacoError::Truncated("be u16"))
}

fn read_be_u64(bytes: &[u8], offset: usize) -> Result<u64, HsacoError> {
    bytes
        .get(offset..offset + 8)
        .map(|b| u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .ok_or(HsacoError::Truncated("be u64"))
}

fn read_be_u32(bytes: &[u8], offset: usize) -> Result<u32, HsacoError> {
    bytes
        .get(offset..offset + 4)
        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or(HsacoError::Truncated("be u32"))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, HsacoError> {
    bytes
        .get(offset..offset + 8)
        .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .ok_or(HsacoError::Truncated("u64"))
}

/// `NT_AMDGPU_METADATA` note type (code object v3+).
const NT_AMDGPU_METADATA: u32 = 32;
/// `NT_AMD_HSA_CODE_OBJECT_VERSION`-era YAML metadata type (code object v2).
const NT_AMDGPU_HSA_CODE_OBJECT_METADATA_V2: u32 = 10;

impl HsacoImage {
    /// Parse an HSACO ELF image.
    pub fn parse(bytes: &[u8]) -> Result<Self, HsacoError> {
        if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
            return Err(HsacoError::BadMagic);
        }
        if bytes[4] != 2 || bytes[5] != 1 {
            return Err(HsacoError::NotElf64);
        }
        let e_phoff = read_u64(bytes, 32)? as usize;
        let e_shoff = read_u64(bytes, 40)? as usize;
        let e_phentsize = read_u16(bytes, 54)? as usize;
        let e_phnum = read_u16(bytes, 56)? as usize;
        let e_shentsize = read_u16(bytes, 58)? as usize;
        let e_shnum = read_u16(bytes, 60)? as usize;

        let mut segments = Vec::new();
        for i in 0..e_phnum {
            let base = e_phoff + i * e_phentsize;
            let p_type = read_u32(bytes, base)?;
            if p_type != 1 {
                continue; // PT_LOAD only
            }
            segments.push(Segment {
                offset: read_u64(bytes, base + 8)?,
                vaddr: read_u64(bytes, base + 16)?,
                filesz: read_u64(bytes, base + 32)?,
                memsz: read_u64(bytes, base + 40)?,
                flags: read_u32(bytes, base + 4)?,
            });
        }
        if segments.is_empty() {
            return Err(HsacoError::Missing("PT_LOAD segment"));
        }

        // Section table: collect the symbol table and the metadata note.
        let mut symbols = Vec::new();
        let mut metadata = Vec::new();
        for i in 0..e_shnum {
            let base = e_shoff + i * e_shentsize;
            let sh_type = read_u32(bytes, base + 4)?;
            let sh_offset = read_u64(bytes, base + 24)? as usize;
            let sh_size = read_u64(bytes, base + 32)? as usize;
            let sh_link = read_u32(bytes, base + 40)? as usize;
            match sh_type {
                2 => {
                    // SHT_SYMTAB, sh_link = string table section index.
                    let str_base = e_shoff + sh_link * e_shentsize;
                    let str_offset = read_u64(bytes, str_base + 24)? as usize;
                    let str_size = read_u64(bytes, str_base + 32)? as usize;
                    let strings = bytes
                        .get(str_offset..str_offset + str_size)
                        .ok_or(HsacoError::Truncated("strtab"))?;
                    let entry_size = 24usize;
                    let count = sh_size / entry_size;
                    for j in 0..count {
                        let entry = sh_offset + j * entry_size;
                        let st_name = read_u32(bytes, entry)? as usize;
                        let st_value = read_u64(bytes, entry + 8)?;
                        let st_size = read_u64(bytes, entry + 16)?;
                        let name = strings
                            .get(st_name..)
                            .map(|rest| {
                                let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                                String::from_utf8_lossy(&rest[..end]).into_owned()
                            })
                            .unwrap_or_default();
                        if !name.is_empty() {
                            symbols.push(Symbol {
                                name,
                                value: st_value,
                                size: st_size,
                            });
                        }
                    }
                }
                7 => {
                    // SHT_NOTE: walk note entries.
                    let notes = bytes
                        .get(sh_offset..sh_offset + sh_size)
                        .ok_or(HsacoError::Truncated("note section"))?;
                    let mut pos = 0usize;
                    while pos + 12 <= notes.len() {
                        let namesz = read_u32(notes, pos)? as usize;
                        let descsz = read_u32(notes, pos + 4)? as usize;
                        let note_type = read_u32(notes, pos + 8)?;
                        let name_start = pos + 12;
                        let desc_start = name_start + ((namesz + 3) & !3);
                        let desc_end = desc_start + descsz;
                        if desc_end > notes.len() {
                            return Err(HsacoError::Truncated("note entry"));
                        }
                        let owner = &notes[name_start..name_start + namesz];
                        let is_amdgpu = owner.starts_with(b"AMDGPU");
                        if is_amdgpu && note_type == NT_AMDGPU_METADATA {
                            metadata = notes[desc_start..desc_end].to_vec();
                        } else if is_amdgpu && note_type == NT_AMDGPU_HSA_CODE_OBJECT_METADATA_V2 {
                            return Err(HsacoError::Unsupported("code object v2 YAML metadata"));
                        }
                        pos = desc_end + ((descsz + 3) & !3);
                    }
                }
                _ => {}
            }
        }
        if metadata.is_empty() {
            return Err(HsacoError::Missing("AMDGPU metadata note"));
        }
        Ok(HsacoImage {
            segments,
            symbols,
            metadata,
        })
    }

    /// Highest `vaddr + memsz` over the loadable segments.
    pub fn image_size(&self) -> u64 {
        self.segments
            .iter()
            .map(|s| s.vaddr + s.memsz)
            .max()
            .unwrap_or(0)
    }

    /// Look up a kernel by its demangled name in the metadata.
    pub fn kernel(&self, name: &str) -> Result<KernelInfo, HsacoError> {
        let kernels = Metadata::parse(&self.metadata)?;
        let kernel = kernels
            .kernels()
            .into_iter()
            .find(|k| k.name == name)
            .ok_or(HsacoError::Missing("kernel in metadata"))?;
        let symbol = self
            .symbols
            .iter()
            .find(|s| s.name == kernel.symbol)
            .ok_or(HsacoError::Missing("kernel descriptor symbol"))?;
        Ok(KernelInfo {
            name: kernel.name,
            symbol: kernel.symbol,
            descriptor_vaddr: symbol.value,
            kernarg_size: kernel.kernarg_size,
            kernarg_align: kernel.kernarg_align,
            group_segment_size: kernel.group_segment_size,
            private_segment_size: kernel.private_segment_size,
            uses_dynamic_stack: kernel.uses_dynamic_stack,
            args: kernel.args,
            hidden_args: kernel.hidden_args,
        })
    }
}

// ----- msgpack metadata ----------------------------------------------------

/// A parsed msgpack value (subset used by AMDGPU metadata).
#[derive(Debug, Clone, PartialEq)]
pub enum MpValue {
    Nil,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Str(String),
    Array(Vec<MpValue>),
    Map(Vec<(String, MpValue)>),
}

impl MpValue {
    fn get(&self, key: &str) -> Option<&MpValue> {
        match self {
            MpValue::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            MpValue::UInt(v) => Some(*v),
            MpValue::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            MpValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[MpValue]> {
        match self {
            MpValue::Array(items) => Some(items),
            _ => None,
        }
    }
}

/// Maximum nesting the metadata needs is a handful of levels; a deeper stream
/// is corrupt and must fail instead of exhausting the stack.
const MP_MAX_DEPTH: usize = 32;

fn mp_read(bytes: &[u8], pos: &mut usize) -> Result<MpValue, HsacoError> {
    mp_read_depth(bytes, pos, 0)
}

fn mp_read_depth(bytes: &[u8], pos: &mut usize, depth: usize) -> Result<MpValue, HsacoError> {
    #[cfg(test)]
    tests::note_depth(depth);
    if depth > MP_MAX_DEPTH {
        return Err(HsacoError::Unsupported("msgpack nesting depth"));
    }
    let tag = *bytes
        .get(*pos)
        .ok_or(HsacoError::Truncated("msgpack tag"))?;
    *pos += 1;
    match tag {
        0x00..=0x7f => Ok(MpValue::UInt(tag as u64)),
        0x80..=0x8f => mp_read_map(bytes, pos, (tag & 0x0f) as usize, depth),
        0x90..=0x9f => mp_read_array(bytes, pos, (tag & 0x0f) as usize, depth),
        0xa0..=0xbf => mp_read_str(bytes, pos, (tag & 0x1f) as usize),
        0xc0 => Ok(MpValue::Nil),
        0xc2 => Ok(MpValue::Bool(false)),
        0xc3 => Ok(MpValue::Bool(true)),
        0xcc => {
            let v = *bytes.get(*pos).ok_or(HsacoError::Truncated("msgpack u8"))?;
            *pos += 1;
            Ok(MpValue::UInt(v as u64))
        }
        0xcd => {
            let v = read_be_u16(bytes, *pos)?;
            *pos += 2;
            Ok(MpValue::UInt(v as u64))
        }
        0xce => {
            let v = read_be_u32(bytes, *pos)?;
            *pos += 4;
            Ok(MpValue::UInt(v as u64))
        }
        0xcf => {
            let v = read_be_u64(bytes, *pos)?;
            *pos += 8;
            Ok(MpValue::UInt(v))
        }
        0xd0 => {
            let v = *bytes.get(*pos).ok_or(HsacoError::Truncated("msgpack i8"))?;
            *pos += 1;
            Ok(MpValue::Int(v as i8 as i64))
        }
        0xd1 => {
            let v = read_be_u16(bytes, *pos)?;
            *pos += 2;
            Ok(MpValue::Int(v as i16 as i64))
        }
        0xd2 => {
            let v = read_be_u32(bytes, *pos)?;
            *pos += 4;
            Ok(MpValue::Int(v as i32 as i64))
        }
        0xd3 => {
            let v = read_be_u64(bytes, *pos)?;
            *pos += 8;
            Ok(MpValue::Int(v as i64))
        }
        0xd9 => {
            let len = *bytes
                .get(*pos)
                .ok_or(HsacoError::Truncated("msgpack str8"))? as usize;
            *pos += 1;
            mp_read_str(bytes, pos, len)
        }
        0xda => {
            let len = read_be_u16(bytes, *pos)? as usize;
            *pos += 2;
            mp_read_str(bytes, pos, len)
        }
        0xdb => {
            let len = read_be_u32(bytes, *pos)? as usize;
            *pos += 4;
            mp_read_str(bytes, pos, len)
        }
        0xdc => {
            let len = read_be_u16(bytes, *pos)? as usize;
            *pos += 2;
            mp_read_array(bytes, pos, len, depth)
        }
        0xdd => {
            let len = read_be_u32(bytes, *pos)? as usize;
            *pos += 4;
            mp_read_array(bytes, pos, len, depth)
        }
        0xde => {
            let len = read_be_u16(bytes, *pos)? as usize;
            *pos += 2;
            mp_read_map(bytes, pos, len, depth)
        }
        0xdf => {
            let len = read_be_u32(bytes, *pos)? as usize;
            *pos += 4;
            mp_read_map(bytes, pos, len, depth)
        }
        _ => Err(HsacoError::Unsupported("msgpack tag")),
    }
}

fn mp_read_str(bytes: &[u8], pos: &mut usize, len: usize) -> Result<MpValue, HsacoError> {
    if len > bytes.len().saturating_sub(*pos) {
        return Err(HsacoError::Truncated("msgpack str length"));
    }
    let slice = bytes
        .get(*pos..*pos + len)
        .ok_or(HsacoError::Truncated("msgpack str"))?;
    *pos += len;
    Ok(MpValue::Str(String::from_utf8_lossy(slice).into_owned()))
}

fn mp_read_array(
    bytes: &[u8],
    pos: &mut usize,
    len: usize,
    depth: usize,
) -> Result<MpValue, HsacoError> {
    // Every element occupies at least one byte: a length beyond the remaining
    // input is corrupt, and must not drive allocation or recursion.
    if len > bytes.len().saturating_sub(*pos) {
        return Err(HsacoError::Truncated("msgpack array length"));
    }
    let mut items = Vec::with_capacity(len);
    for _ in 0..len {
        items.push(mp_read_depth(bytes, pos, depth + 1)?);
    }
    Ok(MpValue::Array(items))
}

fn mp_read_map(
    bytes: &[u8],
    pos: &mut usize,
    len: usize,
    depth: usize,
) -> Result<MpValue, HsacoError> {
    // Each entry is at least two bytes (key and value tags).
    if len > bytes.len().saturating_sub(*pos) / 2 {
        return Err(HsacoError::Truncated("msgpack map length"));
    }
    let mut entries = Vec::with_capacity(len);
    for _ in 0..len {
        let key = mp_read_depth(bytes, pos, depth + 1)?;
        let value = mp_read_depth(bytes, pos, depth + 1)?;
        let key = match key {
            MpValue::Str(s) => s,
            _ => return Err(HsacoError::Unsupported("non-string msgpack map key")),
        };
        entries.push((key, value));
    }
    Ok(MpValue::Map(entries))
}

/// Parsed `amdhsa.kernels` metadata view.
pub struct Metadata {
    root: MpValue,
}

/// One kernel entry in the metadata.
pub struct MetadataKernel {
    pub name: String,
    pub symbol: String,
    pub kernarg_size: u32,
    pub kernarg_align: u32,
    pub group_segment_size: u32,
    pub private_segment_size: u32,
    pub uses_dynamic_stack: bool,
    pub args: Vec<KernelArg>,
    pub hidden_args: Vec<KernelArg>,
}

impl Metadata {
    /// Parse the msgpack metadata payload.
    pub fn parse(bytes: &[u8]) -> Result<Self, HsacoError> {
        let mut pos = 0usize;
        let root = mp_read(bytes, &mut pos)?;
        Ok(Metadata { root })
    }

    /// All kernel entries.
    pub fn kernels(&self) -> Vec<MetadataKernel> {
        let Some(kernels) = self.root.get("amdhsa.kernels").and_then(MpValue::as_array) else {
            return Vec::new();
        };
        kernels
            .iter()
            .filter_map(|kernel| {
                let name = kernel.get(".name")?.as_str()?.to_string();
                let symbol = kernel.get(".symbol")?.as_str()?.to_string();
                let kernarg_size = kernel.get(".kernarg_segment_size")?.as_u64()? as u32;
                let kernarg_align = kernel
                    .get(".kernarg_segment_align")
                    .and_then(MpValue::as_u64)
                    .unwrap_or(8) as u32;
                let group_segment_size = kernel
                    .get(".group_segment_fixed_size")
                    .and_then(MpValue::as_u64)
                    .unwrap_or(0) as u32;
                let private_segment_size = kernel
                    .get(".private_segment_fixed_size")
                    .and_then(MpValue::as_u64)
                    .unwrap_or(0) as u32;
                let uses_dynamic_stack =
                    matches!(kernel.get(".uses_dynamic_stack"), Some(MpValue::Bool(true)));
                let args: Vec<KernelArg> = kernel
                    .get(".args")
                    .and_then(MpValue::as_array)
                    .map(|args| {
                        args.iter()
                            .map(|arg| KernelArg {
                                offset: arg.get(".offset").and_then(MpValue::as_u64).unwrap_or(0)
                                    as u32,
                                size: arg.get(".size").and_then(MpValue::as_u64).unwrap_or(0)
                                    as u32,
                                value_kind: arg
                                    .get(".value_kind")
                                    .and_then(MpValue::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                // Hidden arguments (grid geometry, global offsets, queues)
                // are supplied by the dispatcher, not the launch call site.
                let (hidden_args, explicit_args): (Vec<KernelArg>, Vec<KernelArg>) = args
                    .into_iter()
                    .partition(|arg| arg.value_kind.starts_with("hidden_"));
                Some(MetadataKernel {
                    name,
                    symbol,
                    kernarg_size,
                    kernarg_align,
                    group_segment_size,
                    private_segment_size,
                    uses_dynamic_stack,
                    args: explicit_args,
                    hidden_args,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static MAX_DEPTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    pub(super) fn note_depth(depth: usize) {
        MAX_DEPTH.fetch_max(depth, std::sync::atomic::Ordering::Relaxed);
    }

    fn take_max_depth() -> usize {
        MAX_DEPTH.swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    /// Encode one non-negative integer as msgpack (fixint / uint8 / uint16).
    fn push_uint(out: &mut Vec<u8>, value: u64) {
        if value < 0x80 {
            out.push(value as u8);
        } else if value <= 0xff {
            out.push(0xcc);
            out.push(value as u8);
        } else if value <= 0xffff {
            out.push(0xcd);
            out.extend_from_slice(&(value as u16).to_be_bytes());
        } else {
            out.push(0xce);
            out.extend_from_slice(&(value as u32).to_be_bytes());
        }
    }

    /// Append one kernel map with a two-entry args array to `out`.
    fn push_kernel(out: &mut Vec<u8>, name: &str) {
        out.push(0x85); // fixmap(5)
        out.push(0xa5);
        out.extend_from_slice(b".name");
        out.push(0xa0 + name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        out.push(0xa7);
        out.extend_from_slice(b".symbol");
        out.push(0xa0 + name.len() as u8 + 3);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b".kd");
        out.push(0xa5);
        out.extend_from_slice(b".args");
        out.push(0x91); // fixarray(1)
        out.push(0x82); // fixmap(2)
        out.push(0xa7);
        out.extend_from_slice(b".offset");
        out.push(0x00);
        out.push(0xa5);
        out.extend_from_slice(b".size");
        out.push(0x08);
        out.push(0xb5);
        out.extend_from_slice(b".kernarg_segment_size");
        out.push(0x10);
        out.push(0xb9);
        out.extend_from_slice(b".group_segment_fixed_size");
        out.push(0x00);
    }

    #[test]
    fn depth_does_not_grow_with_kernel_count() {
        // Three kernels in sequence: the nesting depth of the last must equal
        // the first. A parser that leaves a container open reports 2 levels
        // deeper per kernel.
        let mut out = Vec::new();
        out.push(0x81);
        out.push(0xae);
        out.extend_from_slice(b"amdhsa.kernels");
        out.push(0x93); // fixarray(3)
        push_kernel(&mut out, "a");
        push_kernel(&mut out, "b");
        push_kernel(&mut out, "c");
        take_max_depth();
        let metadata = Metadata::parse(&out).expect("metadata parses");
        assert_eq!(metadata.kernels().len(), 3);
        let max_depth = take_max_depth();
        assert!(
            max_depth <= 6,
            "max depth {max_depth} indicates leaked nesting"
        );
    }

    /// A hand-built msgpack payload with one kernel entry.
    fn sample_metadata() -> Vec<u8> {
        // {"amdhsa.kernels": [{"kernarg_segment_size": 24,
        //   "kernarg_segment_align": 8, "symbol": "k.kd", "name": "k",
        //   "group_segment_fixed_size": 16,
        //   "private_segment_fixed_size": 8,
        //   "args": [{".offset": 0, ".size": 8}, {".offset": 8, ".size": 16}]}]}
        let mut out = Vec::new();
        out.push(0x81); // fixmap(1)
        out.push(0xae); // fixstr(14)
        out.extend_from_slice(b"amdhsa.kernels");
        out.push(0x91); // fixarray(1)
        out.push(0x87); // fixmap(7)
        // One value above 255 so a little-endian scalar read would fail.
        for (key, value) in [
            (".kernarg_segment_size", 288u64),
            (".kernarg_segment_align", 8),
            (".group_segment_fixed_size", 16),
            (".private_segment_fixed_size", 8),
        ] {
            out.push(0xa0 + key.len() as u8);
            out.extend_from_slice(key.as_bytes());
            push_uint(&mut out, value);
        }
        out.push(0xa7); // ".symbol"
        out.extend_from_slice(b".symbol");
        out.push(0xa4); // "k.kd"
        out.extend_from_slice(b"k.kd");
        out.push(0xa5); // ".name"
        out.extend_from_slice(b".name");
        out.push(0xa1); // "k"
        out.extend_from_slice(b"k");
        out.push(0xa5); // ".args"
        out.extend_from_slice(b".args");
        out.push(0x92); // fixarray(2)
        for (offset, size) in [(0u8, 8u8), (8, 16)] {
            out.push(0x82); // fixmap(2)
            out.push(0xa7); // ".offset"
            out.extend_from_slice(b".offset");
            out.push(offset);
            out.push(0xa5); // ".size"
            out.extend_from_slice(b".size");
            out.push(size);
        }
        out
    }

    #[test]
    fn metadata_parses_kernel_fields() {
        let metadata = Metadata::parse(&sample_metadata()).expect("metadata parses");
        let kernels = metadata.kernels();
        assert_eq!(kernels.len(), 1);
        let kernel = &kernels[0];
        assert_eq!(kernel.name, "k");
        assert_eq!(kernel.symbol, "k.kd");
        assert_eq!(kernel.kernarg_size, 288);
        assert_eq!(kernel.group_segment_size, 16);
        assert_eq!(kernel.private_segment_size, 8);
        assert_eq!(kernel.args.len(), 2);
        assert_eq!(kernel.args[0].offset, 0);
        assert_eq!(kernel.args[0].size, 8);
        assert_eq!(kernel.args[1].offset, 8);
        assert_eq!(kernel.args[1].size, 16);
    }

    #[test]
    fn metadata_rejects_truncated_payload() {
        let bytes = sample_metadata();
        assert!(Metadata::parse(&bytes[..bytes.len() - 5]).is_err());
    }

    #[test]
    fn debug_real_hsaco_metadata() {
        if let Ok(path) = std::env::var("GRIM_META_DEBUG_PATH") {
            let bytes = std::fs::read(&path).expect("read metadata");
            take_max_depth();
            match Metadata::parse(&bytes) {
                Ok(metadata) => println!(
                    "metadata ok: {} kernels max_depth {}",
                    metadata.kernels().len(),
                    take_max_depth()
                ),
                Err(e) => println!("metadata error: {e} max_depth {}", take_max_depth()),
            }
            return;
        }
        let Ok(path) = std::env::var("GRIM_HSACO_DEBUG_PATH") else {
            return;
        };
        let bytes = std::fs::read(&path).expect("read hsaco");
        let image = HsaoImageAlias::parse(&bytes).expect("parse elf");
        let mut pos = 0usize;
        match mp_read(&image.metadata, &mut pos) {
            Ok(root) => {
                let kernels = Metadata { root }.kernels();
                println!("metadata ok: {} kernels at pos {}", kernels.len(), pos);
            }
            Err(e) => {
                println!("metadata error at pos {pos}/{}: {e}", image.metadata.len());
                let start = pos.saturating_sub(8);
                let end = (pos + 8).min(image.metadata.len());
                println!("bytes around: {:02x?}", &image.metadata[start..end]);
            }
        }
    }

    type HsaoImageAlias = HsacoImage;

    #[test]
    fn elf_parse_rejects_non_elf() {
        assert!(matches!(
            HsacoImage::parse(b"not elf"),
            Err(HsacoError::BadMagic)
        ));
    }
}
