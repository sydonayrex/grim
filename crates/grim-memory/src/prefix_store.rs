//! Phase E: NVMe disk persistence for cross-process hybrid prefix checkpoints
//! (KV blocks + GDN/ShortConv recurrent state snapshots).
//!
//! File layout (`<model_fp_hex>_<token_hash_hex>.grimkv`):
//!   - 8 B  magic: `b"GRIMKV01"`
//!   - 4 B  version: `u32` LE (`1`)
//!   - 8 B  model_fingerprint: `u64` LE
//!   - 4 B  kv_dtype_tag: `u32` LE (`1=F32, 2=F16, 3=Q8_1, 4=INT8`)
//!   - 8 B  prefix_len: `u64` LE
//!   - 4 B  num_attn_layers: `u32` LE
//!   - 4 B  num_gdn_layers: `u32` LE
//!   - 8 B  kv_bytes_len: `u64` LE
//!   - 8 B  recurrent_bytes_len: `u64` LE
//!   - 4 B  crc32: `u32` LE (IEEE CRC32 over `kv_bytes || recurrent_bytes`)
//!   - [kv_bytes]
//!   - [recurrent_bytes]
//!
//! Writes are atomic (`tmp -> fsync -> rename`). Loads validate magic, version,
//! `model_fingerprint`, `kv_dtype_tag`, and CRC32; any corruption unlinks the
//! bad file and returns `Ok(None)` so the caller fails closed to cold prefill.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const MAGIC: &[u8; 8] = b"GRIMKV01";
const FORMAT_VERSION: u32 = 2;
const HEADER_BYTES: usize = 68;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PrefixKvDtype {
    F32 = 1,
    F16 = 2,
    Q8_1 = 3,
    Int8 = 4,
}

impl PrefixKvDtype {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::F32),
            2 => Some(Self::F16),
            3 => Some(Self::Q8_1),
            4 => Some(Self::Int8),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCheckpointMeta {
    pub model_fingerprint: u64,
    /// Per-model runtime environment fingerprint (WS-3a Conflict #1 resolution).
    pub env_hash: u64,
    pub kv_dtype: PrefixKvDtype,
    pub prefix_len: usize,
    pub num_attn_layers: u32,
    pub num_gdn_layers: u32,
}

/// Per-model runtime environment fingerprint (`env_hash`) so binary rebuilds,
/// kernel/KV flag changes, or hot-swapped presets never load stale disk state.
pub struct ModelEnvFingerprint;

impl ModelEnvFingerprint {
    pub fn compute(
        model_path: Option<&Path>,
        kv_dtype: PrefixKvDtype,
        fa_mode: u32,
        has_draft: bool,
        extra_tag: &str,
    ) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        if let Some(p) = model_path {
            mix(p.to_string_lossy().as_bytes());
            if let Ok(md) = fs::metadata(p) {
                mix(&md.len().to_le_bytes());
                if let Ok(mt) = md.modified() {
                    if let Ok(d) = mt.duration_since(SystemTime::UNIX_EPOCH) {
                        mix(&d.as_nanos().to_le_bytes());
                    }
                }
            }
            if let Ok(mut f) = File::open(p) {
                let mut head = vec![0u8; 1 << 20];
                if let Ok(n) = f.read(&mut head) {
                    mix(&head[..n]);
                }
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Ok(md) = fs::metadata(&exe) {
                mix(&md.len().to_le_bytes());
                if let Ok(mt) = md.modified() {
                    if let Ok(d) = mt.duration_since(SystemTime::UNIX_EPOCH) {
                        mix(&d.as_nanos().to_le_bytes());
                    }
                }
            }
        }
        mix(&(kv_dtype as u32).to_le_bytes());
        mix(&fa_mode.to_le_bytes());
        mix(&[has_draft as u8]);
        mix(extra_tag.as_bytes());

        let mut env_pairs: Vec<(String, String)> = std::env::vars()
            .filter(|(k, _)| k.starts_with("GRIM_") && !k.starts_with("GRIM_PREFIX_DIR"))
            .collect();
        env_pairs.sort();
        for (k, v) in env_pairs {
            mix(k.as_bytes());
            mix(b"=");
            mix(v.as_bytes());
            mix(b"\0");
        }
        h
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCheckpoint {
    pub meta: PrefixCheckpointMeta,
    pub kv_bytes: Vec<u8>,
    pub recurrent_bytes: Vec<u8>,
}

/// Reflected IEEE CRC32 lookup table (same polynomial as before, so every
/// previously written file keeps its CRC).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc32_step(crc: u32, byte: u8) -> u32 {
    (crc >> 8) ^ CRC32_TABLE[((crc ^ byte as u32) & 0xFF) as usize]
}

/// IEEE CRC32 over an f32 slice (little-endian) followed by extra bytes,
/// computed without materializing the f32 payload as a byte buffer.
fn crc32_ieee_f32(kv: &[f32], extra: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &v in kv {
        for b in v.to_le_bytes() {
            crc = crc32_step(crc, b);
        }
    }
    for &b in extra {
        crc = crc32_step(crc, b);
    }
    !crc
}

/// Simple deterministic IEEE CRC32 (no external crate needed).
fn crc32_ieee(a: &[u8], b: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in a.iter().chain(b.iter()) {
        crc = crc32_step(crc, byte);
    }
    !crc
}

/// FNV-1a 64-bit token sequence hash for checkpoint filenames.
pub fn hash_tokens_u64(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

pub struct DiskPrefixStore {
    dir: PathBuf,
    budget_bytes: u64,
    /// Lazily spawned background writer so a save never stalls the decode
    /// loop. Interior mutability keeps the store's public shape unchanged.
    bg_writer: std::sync::Mutex<Option<std::sync::Arc<BackgroundPrefixWriter>>>,
    /// Explicit writer-queue byte budget; `None` reads `GRIM_PREFIX_QUEUE_BYTES`.
    queue_bytes: Option<usize>,
}

impl DiskPrefixStore {
    pub fn new(dir: impl AsRef<Path>, budget_bytes: u64) -> std::io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            budget_bytes,
            bg_writer: std::sync::Mutex::new(None),
            queue_bytes: None,
        })
    }

    /// Override the writer-queue byte budget (default `GRIM_PREFIX_QUEUE_BYTES`
    /// or 512 MiB). Must be set before the first background save.
    pub fn with_queue_bytes(mut self, bytes: usize) -> Self {
        self.queue_bytes = Some(bytes);
        self
    }

    /// Open `DiskPrefixStore` after probing directory writability (Conflict #4 resolution).
    /// Returns `None` (fail-closed to in-RAM only) if `dir` is read-only or unwritable.
    pub fn open_or_disable(dir: impl AsRef<Path>, budget_bytes: u64) -> Option<Self> {
        let dir = dir.as_ref().to_path_buf();
        if fs::create_dir_all(&dir).is_err() {
            return None;
        }
        let probe = dir.join(format!(".grim_probe_{}", std::process::id()));
        match File::create(&probe) {
            Ok(mut f) => {
                let ok = f.write_all(b"ok").is_ok();
                drop(f);
                let _ = fs::remove_file(&probe);
                if ok {
                    Some(Self {
                        dir,
                        budget_bytes,
                        bg_writer: std::sync::Mutex::new(None),
                        queue_bytes: None,
                    })
                } else {
                    None
                }
            }
            Err(_) => None,
        }
    }

    pub fn checkpoint_path(&self, model_fingerprint: u64, token_hash: u64) -> PathBuf {
        self.dir
            .join(format!("{model_fingerprint:016x}_{token_hash:016x}.grimkv"))
    }

    /// v3 checkpoint path. The env hash is part of the name so a load under a
    /// different environment can never unlink (or race) another environment's
    /// record - the legacy v2 path has no env component.
    pub fn checkpoint_path_v3(
        &self,
        model_fingerprint: u64,
        env_hash: u64,
        token_hash: u64,
    ) -> PathBuf {
        self.dir.join(format!(
            "{model_fingerprint:016x}_{env_hash:016x}_{token_hash:016x}.grimkv"
        ))
    }

    /// Atomically write checkpoint (`tmp -> fsync -> rename`) and enforce LRU disk budget.
    pub fn save(&self, token_hash: u64, ckpt: &PrefixCheckpoint) -> std::io::Result<PathBuf> {
        let final_path = self.checkpoint_path(ckpt.meta.model_fingerprint, token_hash);
        let tmp_path = final_path.with_extension("grimkv.tmp");
        let crc = crc32_ieee(&ckpt.kv_bytes, &ckpt.recurrent_bytes);

        let mut hdr = Vec::with_capacity(HEADER_BYTES);
        hdr.extend_from_slice(MAGIC);
        hdr.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.model_fingerprint.to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.env_hash.to_le_bytes());
        hdr.extend_from_slice(&(ckpt.meta.kv_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(ckpt.meta.prefix_len as u64).to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.num_attn_layers.to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.num_gdn_layers.to_le_bytes());
        hdr.extend_from_slice(&(ckpt.kv_bytes.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(ckpt.recurrent_bytes.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(hdr.len(), HEADER_BYTES);

        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&hdr)?;
            f.write_all(&ckpt.kv_bytes)?;
            f.write_all(&ckpt.recurrent_bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        self.enforce_budget(&final_path)?;
        Ok(final_path)
    }

    /// Load and validate a v2 checkpoint, checking `env_hash` (unlinks stale v1/mismatched files).
    pub fn load_with_env(
        &self,
        expected_model_fingerprint: u64,
        expected_env_hash: u64,
        token_hash: u64,
    ) -> std::io::Result<Option<PrefixCheckpoint>> {
        let path = self.checkpoint_path(expected_model_fingerprint, token_hash);
        if !path.exists() {
            return Ok(None);
        }
        let mut f = File::open(&path)?;
        let mut hdr = [0u8; HEADER_BYTES];
        if f.read_exact(&mut hdr).is_err() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        if &hdr[0..8] != MAGIC {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let model_fp = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
        let env_hash = u64::from_le_bytes(hdr[20..28].try_into().unwrap());
        let dtype_raw = u32::from_le_bytes(hdr[28..32].try_into().unwrap());
        let prefix_len = u64::from_le_bytes(hdr[32..40].try_into().unwrap()) as usize;
        let num_attn = u32::from_le_bytes(hdr[40..44].try_into().unwrap());
        let num_gdn = u32::from_le_bytes(hdr[44..48].try_into().unwrap());
        let kv_len = u64::from_le_bytes(hdr[48..56].try_into().unwrap()) as usize;
        let rec_len = u64::from_le_bytes(hdr[56..64].try_into().unwrap()) as usize;
        let stored_crc = u32::from_le_bytes(hdr[64..68].try_into().unwrap());

        if version != FORMAT_VERSION || env_hash != expected_env_hash {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let Some(kv_dtype) = PrefixKvDtype::from_u32(dtype_raw) else {
            let _ = fs::remove_file(&path);
            return Ok(None);
        };
        if model_fp != expected_model_fingerprint {
            return Ok(None);
        }

        let mut kv_bytes = vec![0u8; kv_len];
        let mut recurrent_bytes = vec![0u8; rec_len];
        if f.read_exact(&mut kv_bytes).is_err() || f.read_exact(&mut recurrent_bytes).is_err() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        if crc32_ieee(&kv_bytes, &recurrent_bytes) != stored_crc {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }

        Ok(Some(PrefixCheckpoint {
            meta: PrefixCheckpointMeta {
                model_fingerprint: model_fp,
                env_hash,
                kv_dtype,
                prefix_len,
                num_attn_layers: num_attn,
                num_gdn_layers: num_gdn,
            },
            kv_bytes,
            recurrent_bytes,
        }))
    }

    /// Load and validate a checkpoint (legacy signature checking `kv_dtype` with `env_hash == 0`).
    pub fn load(
        &self,
        expected_model_fingerprint: u64,
        expected_kv_dtype: PrefixKvDtype,
        token_hash: u64,
    ) -> std::io::Result<Option<PrefixCheckpoint>> {
        let Some(ckpt) = self.load_with_env(expected_model_fingerprint, 0, token_hash)? else {
            return Ok(None);
        };
        if ckpt.meta.kv_dtype != expected_kv_dtype {
            return Ok(None);
        }
        Ok(Some(ckpt))
    }

    fn enforce_budget(&self, keep: &Path) -> std::io::Result<()> {
        self.enforce_budget_protecting(std::slice::from_ref(&keep.to_path_buf()))
    }

    /// One directory scan for a whole batch: every path in `keep` survives,
    /// oldest-first eviction reclaims the rest. Called once per save/save_chain
    /// so a long prompt cannot turn the budget into O(blocks x files) I/O.
    fn enforce_budget_protecting(&self, keep: &[PathBuf]) -> std::io::Result<()> {
        if self.budget_bytes == 0 {
            return Ok(());
        }
        let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total: u64 = 0;
        for ent in fs::read_dir(&self.dir)? {
            let ent = ent?;
            let p = ent.path();
            // One budget covers both tiers: whole-prefix checkpoints and
            // content-addressed blocks share the directory.
            match p.extension().and_then(|e| e.to_str()) {
                Some("grimkv") | Some("grimblk") => {}
                _ => continue,
            }
            if let Ok(md) = ent.metadata() {
                let sz = md.len();
                total = total.saturating_add(sz);
                let mtime = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                entries.push((p, sz, mtime));
            }
        }
        if total <= self.budget_bytes {
            return Ok(());
        }
        entries.sort_by_key(|(_, _, t)| *t);
        for (p, sz, _) in entries {
            if total <= self.budget_bytes {
                break;
            }
            if keep.iter().any(|k| *k == p) {
                continue;
            }
            if fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(sz);
            }
        }
        // Hard bound for a batch larger than the whole budget: shed its newest
        // entries, but NEVER the chain root (`keep[0]`) - a chain without its
        // root can never load, so deleting it would defeat the point.
        if keep.len() > 1 && total > self.budget_bytes {
            for (idx, p) in keep.iter().enumerate().rev() {
                if idx == 0 || total <= self.budget_bytes {
                    break;
                }
                if let Ok(md) = fs::metadata(p) {
                    let sz = md.len();
                    if fs::remove_file(p).is_ok() {
                        total = total.saturating_sub(sz);
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// v3: truthful metadata, per-layer/block payload, and real install.
//
// The v2 header above is kept for compatibility, but it cannot describe a
// checkpoint truthfully: it records no page size, block count or tail, and its
// dtype field is whatever the caller claims rather than what the payload is.
// A v3 checkpoint carries the exact geometry next to the payload, validates
// the payload length against it, and can be installed back into a paged cache.
// ---------------------------------------------------------------------------

const FORMAT_VERSION_V3: u32 = 3;
/// v2 header (68 B) + geometry (5 * u32 = 20 B) with the CRC moved after it.
const V3_HEADER_BYTES: usize = 88;

/// Truthful geometry of a v3 KV payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixKvGeometry {
    /// Attention layers with KV in the payload.
    pub num_layers: u32,
    /// Tokens per physical block (the paged store's page size).
    pub page_size: u32,
    /// Floats per token per layer (`num_kv_heads * head_dim`).
    pub stride: u32,
    /// Full blocks carried by the payload.
    pub num_blocks: u32,
    /// Prompt tokens after the last full block. They are recorded for
    /// honesty but NOT restorable (a seeded prefix is block-aligned), so a
    /// resume re-prefills them.
    pub tail_valid_tokens: u32,
}

impl PrefixKvGeometry {
    /// Floats in the payload: layers * blocks * page * stride * 2 (K and V).
    pub fn payload_f32_len(&self) -> Option<usize> {
        (self.num_layers as usize)
            .checked_mul(self.num_blocks as usize)?
            .checked_mul(self.page_size as usize)?
            .checked_mul(self.stride as usize)?
            .checked_mul(2)
    }

    /// Tokens a successful install restores (always block-aligned).
    pub fn restored_tokens(&self) -> usize {
        self.num_blocks as usize * self.page_size as usize
    }
}

/// A v3 checkpoint: the legacy meta (now with a truthful dtype), the exact
/// geometry, and the raw f32 K/V payload laid out layer-major, block-major,
/// K page then V page.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixCheckpointV3 {
    pub meta: PrefixCheckpointMeta,
    pub geometry: PrefixKvGeometry,
    pub kv: Vec<f32>,
    pub recurrent_bytes: Vec<u8>,
}

impl PrefixCheckpointV3 {
    /// K/V for one (layer, block) as slices into the payload.
    pub fn block_kv(&self, layer: usize, block: usize) -> Option<(&[f32], &[f32])> {
        let g = &self.geometry;
        if layer >= g.num_layers as usize || block >= g.num_blocks as usize {
            return None;
        }
        let elems = g.page_size as usize * g.stride as usize;
        let base = (layer * g.num_blocks as usize + block) * elems * 2;
        if base + 2 * elems > self.kv.len() {
            return None;
        }
        Some((
            &self.kv[base..base + elems],
            &self.kv[base + elems..base + 2 * elems],
        ))
    }

    /// Assemble a full-prefix checkpoint from content-addressed blocks
    /// (layer-major payload, same layout as [`Self::block_kv`]). Returns
    /// `None` when the chain is empty or mixes geometries.
    pub fn from_chain(
        chain: &[(u64, PrefixBlockRecord)],
        model_fp: u64,
        env_hash: u64,
        prefix_len: usize,
        tail_valid_tokens: u32,
    ) -> Option<Self> {
        let first = chain.first()?.1.geometry;
        if chain.iter().any(|(_, b)| {
            b.geometry.num_layers != first.num_layers
                || b.geometry.page_size != first.page_size
                || b.geometry.stride != first.stride
        }) {
            return None;
        }
        let mut kv = Vec::with_capacity(first.payload_f32_len()?.saturating_mul(chain.len()));
        for layer in 0..first.num_layers as usize {
            for (_, block) in chain {
                let (k, v) = block.layer_kv(layer)?;
                kv.extend_from_slice(k);
                kv.extend_from_slice(v);
            }
        }
        let ckpt = Self {
            meta: PrefixCheckpointMeta {
                model_fingerprint: model_fp,
                env_hash,
                kv_dtype: PrefixKvDtype::F32,
                prefix_len,
                num_attn_layers: first.num_layers,
                num_gdn_layers: 0,
            },
            geometry: PrefixKvGeometry {
                num_layers: first.num_layers,
                page_size: first.page_size,
                stride: first.stride,
                num_blocks: chain.len() as u32,
                tail_valid_tokens,
            },
            kv,
            recurrent_bytes: Vec::new(),
        };
        if ckpt.validate() { Some(ckpt) } else { None }
    }

    /// Metadata, geometry and payload must agree before this is ever written
    /// or installed. The payload is raw f32, so a non-F32 dtype is a lie; and
    /// this tier restores paged KV only, so a record that claims recurrent
    /// layers or carries recurrent bytes must fail closed instead of being
    /// installed as if the recurrence were restored.
    pub fn validate(&self) -> bool {
        let g = &self.geometry;
        if self.meta.kv_dtype != PrefixKvDtype::F32 {
            return false;
        }
        if self.meta.num_gdn_layers != 0 || !self.recurrent_bytes.is_empty() {
            return false;
        }
        if g.num_layers != self.meta.num_attn_layers {
            return false;
        }
        if g.page_size == 0 || g.stride == 0 {
            return false;
        }
        if g.tail_valid_tokens as usize >= g.page_size as usize {
            return false;
        }
        let Some(expected) = g.payload_f32_len() else {
            return false;
        };
        if self.kv.len() != expected {
            return false;
        }
        self.meta.prefix_len == g.restored_tokens() + g.tail_valid_tokens as usize
    }
}

/// What a loader will accept. Every geometry field is checked when present;
/// a mismatch fails closed (`Ok(None)`) instead of installing wrong-shape KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixLoadExpectation {
    pub kv_dtype: PrefixKvDtype,
    pub num_layers: Option<u32>,
    pub page_size: Option<u32>,
    pub stride: Option<u32>,
    pub max_prefix_tokens: Option<usize>,
}

impl PrefixLoadExpectation {
    pub fn new(kv_dtype: PrefixKvDtype) -> Self {
        Self {
            kv_dtype,
            num_layers: None,
            page_size: None,
            stride: None,
            max_prefix_tokens: None,
        }
    }

    /// Exact geometry expectation for a known session shape.
    pub fn matching_geometry(
        kv_dtype: PrefixKvDtype,
        num_layers: u32,
        page_size: u32,
        stride: u32,
    ) -> Self {
        Self {
            kv_dtype,
            num_layers: Some(num_layers),
            page_size: Some(page_size),
            stride: Some(stride),
            max_prefix_tokens: None,
        }
    }

    fn accepts(&self, ckpt: &PrefixCheckpointV3) -> bool {
        let g = &ckpt.geometry;
        ckpt.meta.kv_dtype == self.kv_dtype
            && self.num_layers.map_or(true, |v| v == g.num_layers)
            && self.page_size.map_or(true, |v| v == g.page_size)
            && self.stride.map_or(true, |v| v == g.stride)
            && self
                .max_prefix_tokens
                .map_or(true, |v| g.restored_tokens() <= v)
    }

    /// Block files always carry raw f32 K/V, so a non-F32 expectation can
    /// never match them.
    fn accepts_block(&self, block: &PrefixBlockRecord) -> bool {
        let g = &block.geometry;
        self.kv_dtype == PrefixKvDtype::F32
            && self.num_layers.map_or(true, |v| v == g.num_layers)
            && self.page_size.map_or(true, |v| v == g.page_size)
            && self.stride.map_or(true, |v| v == g.stride)
            && self
                .max_prefix_tokens
                .map_or(true, |v| g.page_size as usize <= v)
    }
}

/// Content-derived model identity for the disk tier. When the model file is
/// resolvable it mixes the path, size, mtime and leading bytes; in every case
/// it mixes the caller's config identity (arch/name/context/device), so two
/// different models can never share a fingerprint by accident of a bare id.
pub fn model_identity_fingerprint(model_path: Option<&Path>, config_identity: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    if let Some(p) = model_path {
        mix(p.to_string_lossy().as_bytes());
        if let Ok(md) = fs::metadata(p) {
            mix(&md.len().to_le_bytes());
            if let Ok(mt) = md.modified() {
                if let Ok(d) = mt.duration_since(SystemTime::UNIX_EPOCH) {
                    mix(&d.as_nanos().to_le_bytes());
                }
            }
            if let Ok(mut f) = File::open(p) {
                let mut head = vec![0u8; 64 * 1024];
                if let Ok(n) = f.read(&mut head) {
                    mix(&head[..n]);
                }
            }
        }
    }
    mix(config_identity.as_bytes());
    h
}

impl DiskPrefixStore {
    /// Write a v3 checkpoint atomically, rejecting dishonest metadata.
    ///
    /// The payload is raw f32 K/V, so the header's dtype must say `F32` and the
    /// geometry must account for every float. A checkpoint that fails that
    /// check is a bug in the caller, never something to persist.
    pub fn save_v3(&self, token_hash: u64, ckpt: &PrefixCheckpointV3) -> std::io::Result<PathBuf> {
        if !ckpt.validate() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "prefix checkpoint v3: metadata/geometry/payload disagree (dtype must describe the payload)",
            ));
        }
        let final_path =
            self.checkpoint_path_v3(ckpt.meta.model_fingerprint, ckpt.meta.env_hash, token_hash);
        let tmp_path = final_path.with_extension("grimkv.tmp");
        // The payload is streamed, never materialized as one more full-size
        // byte copy: a saved prompt is already megabytes held by the caller.
        let crc = crc32_ieee_f32(&ckpt.kv, &ckpt.recurrent_bytes);
        let kv_bytes_len = ckpt.kv.len() * std::mem::size_of::<f32>();
        let g = &ckpt.geometry;

        let mut hdr = Vec::with_capacity(V3_HEADER_BYTES);
        hdr.extend_from_slice(MAGIC);
        hdr.extend_from_slice(&FORMAT_VERSION_V3.to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.model_fingerprint.to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.env_hash.to_le_bytes());
        hdr.extend_from_slice(&(ckpt.meta.kv_dtype as u32).to_le_bytes());
        hdr.extend_from_slice(&(ckpt.meta.prefix_len as u64).to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.num_attn_layers.to_le_bytes());
        hdr.extend_from_slice(&ckpt.meta.num_gdn_layers.to_le_bytes());
        hdr.extend_from_slice(&(kv_bytes_len as u64).to_le_bytes());
        hdr.extend_from_slice(&(ckpt.recurrent_bytes.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&g.num_layers.to_le_bytes());
        hdr.extend_from_slice(&g.page_size.to_le_bytes());
        hdr.extend_from_slice(&g.stride.to_le_bytes());
        hdr.extend_from_slice(&g.num_blocks.to_le_bytes());
        hdr.extend_from_slice(&g.tail_valid_tokens.to_le_bytes());
        hdr.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(hdr.len(), V3_HEADER_BYTES);

        {
            // Buffered: one syscall per ~64 KiB, not per float.
            let f = File::create(&tmp_path)?;
            let mut w = std::io::BufWriter::with_capacity(64 * 1024, f);
            w.write_all(&hdr)?;
            // Stage in 16 KiB batches so even the byte conversion is batched.
            let mut stage = [0u8; 16 * 1024];
            let mut n = 0usize;
            for &v in &ckpt.kv {
                stage[n..n + 4].copy_from_slice(&v.to_le_bytes());
                n += 4;
                if n == stage.len() {
                    w.write_all(&stage)?;
                    n = 0;
                }
            }
            w.write_all(&stage[..n])?;
            w.write_all(&ckpt.recurrent_bytes)?;
            w.flush()?;
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        self.enforce_budget(&final_path)?;
        Ok(final_path)
    }

    /// Load a v3 checkpoint, failing closed on dtype/geometry mismatch.
    ///
    /// Self-inconsistent or corrupt records are unlinked; a record that is
    /// merely incompatible with `expect` (another dtype/geometry) is left on
    /// disk for the configuration that can use it.
    pub fn load_v3(
        &self,
        expected_model_fingerprint: u64,
        expected_env_hash: u64,
        token_hash: u64,
        expect: &PrefixLoadExpectation,
    ) -> std::io::Result<Option<PrefixCheckpointV3>> {
        let path =
            self.checkpoint_path_v3(expected_model_fingerprint, expected_env_hash, token_hash);
        if !path.exists() {
            return Ok(None);
        }
        let file_len = fs::metadata(&path)?.len() as usize;
        let mut f = File::open(&path)?;
        let mut hdr = [0u8; V3_HEADER_BYTES];
        if f.read_exact(&mut hdr).is_err() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        if &hdr[0..8] != MAGIC {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let u32_at = |r: std::ops::Range<usize>| u32::from_le_bytes(hdr[r].try_into().unwrap());
        let u64_at = |r: std::ops::Range<usize>| u64::from_le_bytes(hdr[r].try_into().unwrap());
        let version = u32_at(8..12);
        if version != FORMAT_VERSION_V3 {
            // A v2 record under the v3 path cannot describe this payload.
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let model_fp = u64_at(12..20);
        let env_hash = u64_at(20..28);
        let dtype_raw = u32_at(28..32);
        let prefix_len = u64_at(32..40) as usize;
        let num_attn = u32_at(40..44);
        let num_gdn = u32_at(44..48);
        let kv_len = u64_at(48..56) as usize;
        let rec_len = u64_at(56..64) as usize;
        let geometry = PrefixKvGeometry {
            num_layers: u32_at(64..68),
            page_size: u32_at(68..72),
            stride: u32_at(72..76),
            num_blocks: u32_at(76..80),
            tail_valid_tokens: u32_at(80..84),
        };
        let stored_crc = u32_at(84..88);

        if env_hash != expected_env_hash {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        if model_fp != expected_model_fingerprint {
            return Ok(None);
        }
        let Some(kv_dtype) = PrefixKvDtype::from_u32(dtype_raw) else {
            let _ = fs::remove_file(&path);
            return Ok(None);
        };
        if kv_dtype != expect.kv_dtype {
            return Ok(None);
        }
        // The record must account for itself exactly: geometry * dtype width
        // == payload length, and the file must hold no more and no less.
        let expected_kv_len = geometry.payload_f32_len().and_then(|n| n.checked_mul(4));
        let expected_file_len = expected_kv_len
            .and_then(|kv| kv.checked_add(rec_len))
            .and_then(|n| n.checked_add(V3_HEADER_BYTES));
        if expected_kv_len != Some(kv_len)
            || expected_file_len != Some(file_len)
            || geometry.tail_valid_tokens as usize >= geometry.page_size as usize
            || prefix_len != geometry.restored_tokens() + geometry.tail_valid_tokens as usize
        {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }

        let mut kv_bytes = vec![0u8; kv_len];
        let mut recurrent_bytes = vec![0u8; rec_len];
        if f.read_exact(&mut kv_bytes).is_err() || f.read_exact(&mut recurrent_bytes).is_err() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        if crc32_ieee(&kv_bytes, &recurrent_bytes) != stored_crc {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let kv: Vec<f32> = kv_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ckpt = PrefixCheckpointV3 {
            meta: PrefixCheckpointMeta {
                model_fingerprint: model_fp,
                env_hash,
                kv_dtype,
                prefix_len,
                num_attn_layers: num_attn,
                num_gdn_layers: num_gdn,
            },
            geometry,
            kv,
            recurrent_bytes,
        };
        if !ckpt.validate() || !expect.accepts(&ckpt) {
            return Ok(None);
        }
        Ok(Some(ckpt))
    }
}

/// Install a v3 checkpoint into `cache`: allocate the payload's blocks from
/// `pool`, publish their K/V per layer, seed the cache's block table, then
/// optionally hydrate the requested `(layer, stride)` pairs before the first
/// append. At most `max_tokens` prompt tokens are restored (block-aligned; the
/// caller keeps at least one token unprefilled so the final logits exist).
/// Returns the number of block-aligned tokens restored.
///
/// `hydrate_layers` is only for callers that want eager staging: pass an EMPTY
/// slice when the model hydrates its own private KV arena at first append -
/// which every model does, lazily through `append_kv_layer`, or explicitly
/// through `SessionT::hydrate_seeded_prefix` (Qwen35).
///
/// `pool` must be the pool backing `cache`; it is locked only while blocks are
/// allocated and filled, because `seed_prefix`/`hydrate_seeded_prefix` lock it
/// again themselves.
pub fn install_prefix_kv(
    ckpt: &PrefixCheckpointV3,
    cache: &mut dyn grim_core::kv_cache::KvCache,
    pool: &std::sync::Arc<std::sync::Mutex<crate::KvBlockPool>>,
    hydrate_layers: &[(usize, usize)],
    max_tokens: usize,
) -> grim_core::error::Result<usize> {
    use grim_core::error::Error;

    if !ckpt.validate() {
        return Err(Error::KvCache(
            "disk prefix checkpoint failed metadata/geometry/payload validation".into(),
        ));
    }
    let g = ckpt.geometry;
    let blocks = (max_tokens / g.page_size as usize).min(g.num_blocks as usize);
    if blocks == 0 {
        return Ok(0);
    }
    let ids: Vec<usize> = {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids: Vec<usize> = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            match guard.alloc() {
                Ok(id) => ids.push(id),
                Err(e) => {
                    for id in ids.drain(..) {
                        guard.free(id);
                    }
                    return Err(e);
                }
            }
        }
        for layer in 0..g.num_layers as usize {
            for (b, &bid) in ids.iter().enumerate() {
                let Some((k, v)) = ckpt.block_kv(layer, b) else {
                    for id in ids.drain(..) {
                        guard.free(id);
                    }
                    return Err(Error::KvCache(format!(
                        "disk prefix payload is missing layer {layer} block {b}"
                    )));
                };
                if let Err(e) = guard
                    .try_write_layer_keys(bid, layer, k, g.page_size as usize)
                    .and_then(|()| guard.try_write_layer_values(bid, layer, v))
                {
                    for id in ids.drain(..) {
                        guard.free(id);
                    }
                    return Err(e);
                }
            }
        }
        ids
    };
    // Publish the block table only after every byte landed: a seeded table
    // without its K/V is exactly the defect this path replaces.
    cache.seed_prefix(&ids);
    for &(layer, stride) in hydrate_layers {
        cache.hydrate_seeded_prefix(layer, stride);
    }
    Ok(ids.len() * g.page_size as usize)
}

// ---------------------------------------------------------------------------
// Content-addressed block chain + background writes.
//
// A block is keyed by the CUMULATIVE hash of the prefix ending at it, so a
// continuation turn shares every earlier block's file and writes only the
// blocks it added. Writes are handed to a background thread: a cache write is
// never worth stalling a decode step, and a full queue drops instead.
// ---------------------------------------------------------------------------

const BLOCK_MAGIC: &[u8; 8] = b"GRIMBLK1";
const BLOCK_VERSION: u32 = 1;
/// magic 8 + version 4 + model 8 + env 8 + cumulative 8 + geometry 20 + kv_len 8 + crc 4.
const BLOCK_HEADER_BYTES: usize = 68;

/// One content-addressed KV block: every layer's K/V page for a single block.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixBlockRecord {
    /// `num_blocks` is always 1; `tail_valid_tokens` is the valid token count.
    pub geometry: PrefixKvGeometry,
    /// Layer-major: for each layer, K page then V page.
    pub kv: Vec<f32>,
}

impl PrefixBlockRecord {
    /// K/V for one layer as slices into the payload.
    pub fn layer_kv(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        let g = &self.geometry;
        if layer >= g.num_layers as usize || g.num_blocks != 1 {
            return None;
        }
        let elems = g.page_size as usize * g.stride as usize;
        let base = layer * elems * 2;
        if base + 2 * elems > self.kv.len() {
            return None;
        }
        Some((
            &self.kv[base..base + elems],
            &self.kv[base + elems..base + 2 * elems],
        ))
    }

    pub fn validate(&self) -> bool {
        let g = &self.geometry;
        g.num_blocks == 1
            && g.page_size > 0
            && g.stride > 0
            && g.tail_valid_tokens as usize <= g.page_size as usize
            && g.payload_f32_len() == Some(self.kv.len())
    }

    /// Capture one block of a session's KV, layer by layer.
    pub fn from_kv_block(
        kv: &dyn grim_core::kv_cache::KvCache,
        block_id: usize,
        page_size: usize,
        num_layers: usize,
        tail_valid_tokens: u32,
    ) -> Option<Self> {
        if page_size == 0 || num_layers == 0 {
            return None;
        }
        let mut payload = Vec::new();
        let mut stride = None;
        for layer in 0..num_layers {
            let (k, v) = kv.layer_block_slice(layer, block_id)?;
            if k.len() != v.len() || k.len() % page_size != 0 {
                return None;
            }
            let s = k.len() / page_size;
            if s == 0 || *stride.get_or_insert(s) != s {
                return None;
            }
            payload.extend_from_slice(k);
            payload.extend_from_slice(v);
        }
        Some(Self {
            geometry: PrefixKvGeometry {
                num_layers: num_layers as u32,
                page_size: page_size as u32,
                stride: stride? as u32,
                num_blocks: 1,
                tail_valid_tokens,
            },
            kv: payload,
        })
    }
}

/// Cumulative FNV-1a hash at every full block boundary: entry i is the hash of
/// `tokens[..(i+1)*page_size]`, i.e. exactly what [`hash_tokens_u64`] returns
/// for that prefix. A continuation reuses every earlier entry.
pub fn cumulative_block_hashes(tokens: &[u32], page_size: usize) -> Vec<u64> {
    let page = page_size.max(1);
    let mut out = Vec::with_capacity(tokens.len() / page);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, &t) in tokens.iter().enumerate() {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        if (i + 1) % page == 0 {
            out.push(h);
        }
    }
    out
}

/// Exact-checkpoint request carried by a chain job: the background thread
/// assembles the full-prefix record from the same block payloads, so the
/// prefill thread never copies the prompt KV twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactFromChain {
    pub token_hash: u64,
    pub prefix_len: usize,
    pub tail_valid_tokens: u32,
}

enum BackgroundSaveJob {
    Save {
        token_hash: u64,
        ckpt: PrefixCheckpointV3,
    },
    Chain {
        model_fp: u64,
        env_hash: u64,
        exact: Option<ExactFromChain>,
        chain: Vec<(u64, PrefixBlockRecord)>,
    },
    Barrier(std::sync::mpsc::Sender<()>),
}

impl BackgroundSaveJob {
    /// Resident bytes this job holds until the writer consumes it. Used to
    /// bound queue residency (a saved prompt is megabytes, slots are not the
    /// right unit).
    fn bytes(&self) -> usize {
        match self {
            Self::Save { ckpt, .. } => {
                ckpt.kv.len() * std::mem::size_of::<f32>() + ckpt.recurrent_bytes.len()
            }
            Self::Chain { exact, chain, .. } => {
                let blocks: usize = chain
                    .iter()
                    .map(|(_, b)| b.kv.len() * std::mem::size_of::<f32>())
                    .sum();
                if exact.is_some() {
                    blocks.saturating_mul(2)
                } else {
                    blocks
                }
            }
            Self::Barrier(_) => 0,
        }
    }
}

/// Why a background save was not accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitOutcome {
    Accepted,
    /// Every queue slot is occupied.
    QueueFull,
    /// The queue's byte budget would be exceeded (residency bound).
    OverBudget,
    /// The writer thread is gone; nothing will ever be written.
    WriterGone,
}

impl SubmitOutcome {
    pub fn accepted(self) -> bool {
        self == Self::Accepted
    }
}

/// Serialized background writer for disk prefix saves. Submission never
/// blocks: a save is dropped when the slots or the resident-byte budget are
/// exhausted (a cache write is never worth stalling a decode step), and the
/// caller is told why so it can log it.
pub struct BackgroundPrefixWriter {
    tx: std::sync::mpsc::SyncSender<BackgroundSaveJob>,
    queued_bytes: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    byte_budget: usize,
    /// Cleared by the writer thread on exit (including unwind) so the owner
    /// can respawn instead of reporting `WriterGone` forever.
    alive: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// Sets the writer's liveness flag on any exit path.
struct AliveGuard(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

impl BackgroundPrefixWriter {
    /// `byte_budget` bounds the resident bytes of queued jobs; `queue` bounds
    /// the number of jobs. Both are enforced on submission.
    pub fn spawn(
        dir: PathBuf,
        disk_budget_bytes: u64,
        queue: usize,
        byte_budget: usize,
    ) -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<BackgroundSaveJob>(queue.max(1));
        let queued_bytes = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let queued_in_thread = queued_bytes.clone();
        let alive = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let alive_in_thread = alive.clone();
        std::thread::Builder::new()
            .name("grim-prefix-writer".into())
            .spawn(move || {
                let _alive = AliveGuard(alive_in_thread);
                // This store has no background writer of its own, so the
                // writes below stay synchronous on this thread.
                let store = DiskPrefixStore::new(&dir, disk_budget_bytes);
                if let Err(e) = &store {
                    log_warn(&format!(
                        "background prefix writer cannot open its store ({e}); dropping queued saves"
                    ));
                }
                // Drain to the end even on failure: every queued job's byte
                // reservation must be released.
                while let Ok(job) = rx.recv() {
                    let bytes = job.bytes();
                    if let Ok(store) = &store {
                        match job {
                            BackgroundSaveJob::Save { token_hash, ckpt } => {
                                if let Err(e) = store.save_v3(token_hash, &ckpt) {
                                    log_warn(&format!("background prefix save failed: {e}"));
                                }
                            }
                            BackgroundSaveJob::Chain { model_fp, env_hash, exact, chain } => {
                                match store.save_chain(model_fp, env_hash, &chain) {
                                    Ok(_) => {
                                        if let Some(req) = exact {
                                            match PrefixCheckpointV3::from_chain(
                                                &chain,
                                                model_fp,
                                                env_hash,
                                                req.prefix_len,
                                                req.tail_valid_tokens,
                                            ) {
                                                Some(ckpt) => {
                                                    if let Err(e) =
                                                        store.save_v3(req.token_hash, &ckpt)
                                                    {
                                                        log_warn(&format!(
                                                            "background exact-from-chain save failed: {e}"
                                                        ));
                                                    }
                                                }
                                                None => log_warn(
                                                    "background exact-from-chain skipped: mixed geometry",
                                                ),
                                            }
                                        }
                                    }
                                    Err(e) => log_warn(&format!(
                                        "background prefix chain save failed: {e}"
                                    )),
                                }
                            }
                            BackgroundSaveJob::Barrier(ack) => {
                                let _ = ack.send(());
                            }
                        }
                    }
                    queued_in_thread.fetch_sub(bytes, std::sync::atomic::Ordering::AcqRel);
                }
            })
            .ok()?;
        Some(Self {
            tx,
            queued_bytes,
            byte_budget,
            alive,
        })
    }

    /// False once the writer thread has exited (the owner then respawns).
    pub fn is_alive(&self) -> bool {
        self.alive.load(std::sync::atomic::Ordering::Acquire)
    }

    fn submit(&self, job: BackgroundSaveJob) -> SubmitOutcome {
        use std::sync::atomic::Ordering;
        let bytes = job.bytes();
        // Reserve resident bytes first; a rejected reservation is a drop, not
        // a wait.
        let reserved = self
            .queued_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur.saturating_add(bytes) <= self.byte_budget {
                    Some(cur + bytes)
                } else {
                    None
                }
            });
        if reserved.is_err() {
            return SubmitOutcome::OverBudget;
        }
        match self.tx.try_send(job) {
            Ok(()) => SubmitOutcome::Accepted,
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                self.queued_bytes.fetch_sub(bytes, Ordering::AcqRel);
                SubmitOutcome::QueueFull
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                self.queued_bytes.fetch_sub(bytes, Ordering::AcqRel);
                SubmitOutcome::WriterGone
            }
        }
    }

    pub fn try_submit(&self, token_hash: u64, ckpt: PrefixCheckpointV3) -> SubmitOutcome {
        self.submit(BackgroundSaveJob::Save { token_hash, ckpt })
    }

    /// Queue a chain write. `exact` asks the writer to also persist the
    /// full-prefix checkpoint, assembled from the chain (no second copy on the
    /// caller's thread).
    pub fn try_submit_chain(
        &self,
        model_fp: u64,
        env_hash: u64,
        exact: Option<ExactFromChain>,
        chain: Vec<(u64, PrefixBlockRecord)>,
    ) -> SubmitOutcome {
        self.submit(BackgroundSaveJob::Chain {
            model_fp,
            env_hash,
            exact,
            chain,
        })
    }

    /// Block until every queued job has been processed (tests/shutdown).
    pub fn drain(&self) {
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        if self.tx.send(BackgroundSaveJob::Barrier(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

fn log_warn(msg: &str) {
    // grim-memory has no logging dependency; keep the failure visible on stderr
    // without pulling one in.
    eprintln!("[grim-memory] {msg}");
}

/// Split a chain into jobs of at most `half` payload bytes, preserving order.
/// A single block larger than `half` is refused: it would never fit the
/// resident-byte budget and a holey chain cannot load.
fn split_chain_for_budget(
    chain: Vec<(u64, PrefixBlockRecord)>,
    half: usize,
) -> std::result::Result<Vec<Vec<(u64, PrefixBlockRecord)>>, SubmitOutcome> {
    let half = half.max(1);
    let mut chunks = Vec::new();
    let mut cur: Vec<(u64, PrefixBlockRecord)> = Vec::new();
    let mut cur_bytes = 0usize;
    for (h, block) in chain {
        let bb = block.kv.len() * std::mem::size_of::<f32>();
        if bb > half {
            return Err(SubmitOutcome::OverBudget);
        }
        if cur_bytes + bb > half && !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
            cur_bytes = 0;
        }
        cur_bytes += bb;
        cur.push((h, block));
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    Ok(chunks)
}

/// Resident-byte budget for queued prefix writes (override
/// `GRIM_PREFIX_QUEUE_BYTES`, default 512 MiB).
///
/// IMPORTANT: this caps the transient host memory held by the writer queue.
/// A chain job carries the prompt's KV (doubled when it also asks for the
/// exact checkpoint), so [`DiskPrefixStore::save_chain_async`] splits long
/// chains into jobs that fit - a large prompt still populates the disk tier.
/// Only the exact checkpoint needs one whole-prompt job; it is dropped (with a
/// log line) when the prompt does not fit.
fn prefix_queue_bytes() -> usize {
    std::env::var("GRIM_PREFIX_QUEUE_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(512 * 1024 * 1024)
}

impl DiskPrefixStore {
    fn writer(&self) -> Option<std::sync::Arc<BackgroundPrefixWriter>> {
        let mut slot = self.bg_writer.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|w| !w.is_alive()) {
            // The writer died (panic or a failed store open): respawn instead
            // of reporting WriterGone for the rest of the process lifetime.
            *slot = None;
        }
        if slot.is_none() {
            *slot = BackgroundPrefixWriter::spawn(
                self.dir.clone(),
                self.budget_bytes,
                8,
                self.queue_bytes.unwrap_or_else(prefix_queue_bytes),
            )
            .map(std::sync::Arc::new);
        }
        slot.clone()
    }

    /// Background-write a v3 checkpoint. Never blocks; the outcome says
    /// whether it was accepted or why it was dropped.
    pub fn save_v3_async(&self, token_hash: u64, ckpt: PrefixCheckpointV3) -> SubmitOutcome {
        match self.writer() {
            Some(w) => w.try_submit(token_hash, ckpt),
            None => SubmitOutcome::WriterGone,
        }
    }

    /// Background-write a content-addressed block chain (only new blocks are
    /// written) and, when `exact` is set, the full-prefix checkpoint assembled
    /// from the same blocks by the writer thread. Never blocks.
    pub fn save_chain_async(
        &self,
        model_fp: u64,
        env_hash: u64,
        exact: Option<ExactFromChain>,
        chain: Vec<(u64, PrefixBlockRecord)>,
    ) -> SubmitOutcome {
        let Some(w) = self.writer() else {
            return SubmitOutcome::WriterGone;
        };
        // Split so each job fits the resident-byte budget: a prompt-sized job
        // would be refused outright and the disk tier would never populate.
        // The FIFO queue keeps the chain contiguous across jobs.
        let half = (w.byte_budget / 2).max(1);
        let chunks = match split_chain_for_budget(chain, half) {
            Ok(chunks) => chunks,
            Err(outcome) => {
                log_warn("prefix chain block exceeds the writer queue budget; save dropped");
                return outcome;
            }
        };
        let mut exact = exact;
        if chunks.len() > 1 && exact.is_some() {
            // The exact checkpoint is assembled from the whole chain, so it
            // can only ride a single-job save.
            log_warn("exact-from-chain dropped: chain is split across queue jobs");
            exact = None;
        }
        for (i, chunk) in chunks.into_iter().enumerate() {
            let ex = if i == 0 { exact } else { None };
            let outcome = w.try_submit_chain(model_fp, env_hash, ex, chunk);
            if !outcome.accepted() {
                return outcome;
            }
        }
        SubmitOutcome::Accepted
    }

    /// Wait for every queued background write.
    pub fn flush_background_writes(&self) {
        let writer = self
            .bg_writer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(w) = writer {
            w.drain();
        }
    }

    pub fn block_path(&self, model_fp: u64, env_hash: u64, cumulative_hash: u64) -> PathBuf {
        self.dir.join(format!(
            "{model_fp:016x}_{env_hash:016x}_{cumulative_hash:016x}.grimblk"
        ))
    }

    pub fn has_block(&self, model_fp: u64, env_hash: u64, cumulative_hash: u64) -> bool {
        self.block_path(model_fp, env_hash, cumulative_hash)
            .exists()
    }

    /// Serialize one block file: (final path, full file bytes).
    fn encode_block(
        &self,
        model_fp: u64,
        env_hash: u64,
        cumulative_hash: u64,
        block: &PrefixBlockRecord,
    ) -> std::io::Result<(PathBuf, Vec<u8>)> {
        if !block.validate() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "prefix block: geometry/payload mismatch",
            ));
        }
        let final_path = self.block_path(model_fp, env_hash, cumulative_hash);
        let kv_bytes: Vec<u8> = block.kv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let crc = crc32_ieee(&kv_bytes, &[]);
        let g = &block.geometry;
        let mut out = Vec::with_capacity(BLOCK_HEADER_BYTES + kv_bytes.len());
        out.extend_from_slice(BLOCK_MAGIC);
        out.extend_from_slice(&BLOCK_VERSION.to_le_bytes());
        out.extend_from_slice(&model_fp.to_le_bytes());
        out.extend_from_slice(&env_hash.to_le_bytes());
        out.extend_from_slice(&cumulative_hash.to_le_bytes());
        out.extend_from_slice(&g.num_layers.to_le_bytes());
        out.extend_from_slice(&g.page_size.to_le_bytes());
        out.extend_from_slice(&g.stride.to_le_bytes());
        out.extend_from_slice(&g.num_blocks.to_le_bytes());
        out.extend_from_slice(&g.tail_valid_tokens.to_le_bytes());
        out.extend_from_slice(&(kv_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), BLOCK_HEADER_BYTES);
        out.extend_from_slice(&kv_bytes);
        Ok((final_path, out))
    }

    /// Write one content-addressed block. Returns `Ok(false)` when the block
    /// already exists (same key = same content), which is what makes a
    /// continuation write only its new blocks.
    pub fn save_block(
        &self,
        model_fp: u64,
        env_hash: u64,
        cumulative_hash: u64,
        block: &PrefixBlockRecord,
    ) -> std::io::Result<bool> {
        let (final_path, bytes) = self.encode_block(model_fp, env_hash, cumulative_hash, block)?;
        if final_path.exists() {
            return Ok(false);
        }
        let tmp_path = final_path.with_extension("grimblk.tmp");
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        self.enforce_budget(&final_path)?;
        Ok(true)
    }

    /// Load one block, validating every header field, the payload length and
    /// the CRC against `expect`. Mismatches fail closed (`Ok(None)`).
    pub fn load_block(
        &self,
        model_fp: u64,
        env_hash: u64,
        cumulative_hash: u64,
        expect: &PrefixLoadExpectation,
    ) -> std::io::Result<Option<PrefixBlockRecord>> {
        let path = self.block_path(model_fp, env_hash, cumulative_hash);
        if !path.exists() {
            return Ok(None);
        }
        let file_len = fs::metadata(&path)?.len() as usize;
        let mut f = File::open(&path)?;
        let mut hdr = [0u8; BLOCK_HEADER_BYTES];
        if f.read_exact(&mut hdr).is_err() || &hdr[0..8] != BLOCK_MAGIC {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let u32_at = |r: std::ops::Range<usize>| u32::from_le_bytes(hdr[r].try_into().unwrap());
        let u64_at = |r: std::ops::Range<usize>| u64::from_le_bytes(hdr[r].try_into().unwrap());
        if u32_at(8..12) != BLOCK_VERSION
            || u64_at(12..20) != model_fp
            || u64_at(20..28) != env_hash
            || u64_at(28..36) != cumulative_hash
        {
            return Ok(None);
        }
        let geometry = PrefixKvGeometry {
            num_layers: u32_at(36..40),
            page_size: u32_at(40..44),
            stride: u32_at(44..48),
            num_blocks: u32_at(48..52),
            tail_valid_tokens: u32_at(52..56),
        };
        let kv_len = u64_at(56..64) as usize;
        let stored_crc = u32_at(64..68);
        let expected_kv_len = geometry.payload_f32_len().and_then(|n| n.checked_mul(4));
        let expected_file_len = expected_kv_len.and_then(|kv| kv.checked_add(BLOCK_HEADER_BYTES));
        if expected_kv_len != Some(kv_len) || expected_file_len != Some(file_len) {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let mut kv_bytes = vec![0u8; kv_len];
        if f.read_exact(&mut kv_bytes).is_err() || crc32_ieee(&kv_bytes, &[]) != stored_crc {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let block = PrefixBlockRecord {
            geometry,
            kv: kv_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        };
        if !block.validate() || !expect.accepts_block(&block) {
            return Ok(None);
        }
        Ok(Some(block))
    }

    /// Write a chain of blocks. Existing content-addressed blocks are skipped,
    /// so a continuation writes only what it added. Returns (written, skipped).
    ///
    /// The whole chain costs ONE directory fsync and ONE budget scan, not one
    /// per block: a long prompt must not turn a save into O(blocks x files)
    /// I/O that occupies the writer queue for minutes. Durability is
    /// best-effort for a cache - every block carries a CRC and a torn file is
    /// unlinked on load.
    pub fn save_chain(
        &self,
        model_fp: u64,
        env_hash: u64,
        chain: &[(u64, PrefixBlockRecord)],
    ) -> std::io::Result<(usize, usize)> {
        let mut written = 0;
        let mut skipped = 0;
        let mut new_paths: Vec<PathBuf> = Vec::new();
        for (h, block) in chain {
            let (final_path, bytes) = self.encode_block(model_fp, env_hash, *h, block)?;
            if final_path.exists() {
                skipped += 1;
                continue;
            }
            let tmp_path = final_path.with_extension("grimblk.tmp");
            let mut f = File::create(&tmp_path)?;
            f.write_all(&bytes)?;
            // No per-file fsync: the batch is synced once below.
            f.flush()?;
            drop(f);
            fs::rename(&tmp_path, &final_path)?;
            new_paths.push(final_path);
            written += 1;
        }
        if !new_paths.is_empty() {
            if let Ok(dir) = File::open(&self.dir) {
                let _ = dir.sync_all();
            }
            self.enforce_budget_protecting(&new_paths)?;
        }
        Ok((written, skipped))
    }

    /// Number of leading full blocks of `cumulative_hashes` already stored.
    /// Zero means this prefix family has never been saved.
    pub fn chain_covered_blocks(&self, model_fp: u64, env_hash: u64, hashes: &[u64]) -> usize {
        hashes
            .iter()
            .take_while(|&&h| self.has_block(model_fp, env_hash, h))
            .count()
    }

    /// The full-prefix exact checkpoint is worth writing only when the chain
    /// has not seen this prefix yet; afterwards a continuation is covered by
    /// the chain and rewriting the whole prompt every turn is pure waste.
    pub fn should_write_exact(&self, model_fp: u64, env_hash: u64, hashes: &[u64]) -> bool {
        self.chain_covered_blocks(model_fp, env_hash, hashes) == 0
    }

    /// Longest block chain present from the start of `cumulative_hashes`.
    pub fn load_chain(
        &self,
        model_fp: u64,
        env_hash: u64,
        cumulative_hashes: &[u64],
        expect: &PrefixLoadExpectation,
    ) -> std::io::Result<Vec<PrefixBlockRecord>> {
        let mut out: Vec<PrefixBlockRecord> = Vec::new();
        for &h in cumulative_hashes {
            let Some(block) = self.load_block(model_fp, env_hash, h, expect)? else {
                break;
            };
            if let Some(max) = expect.max_prefix_tokens {
                let page = block.geometry.page_size as usize;
                if (out.len() + 1) * page > max {
                    break;
                }
            }
            out.push(block);
        }
        Ok(out)
    }
}

/// Install a block chain (as returned by [`DiskPrefixStore::load_chain`]) into
/// a session cache, mirroring [`install_prefix_kv`]: fill pool blocks, seed the
/// table, hydrate. Returns the number of block-aligned tokens restored.
pub fn install_block_chain(
    chain: &[PrefixBlockRecord],
    cache: &mut dyn grim_core::kv_cache::KvCache,
    pool: &std::sync::Arc<std::sync::Mutex<crate::KvBlockPool>>,
    hydrate_layers: &[(usize, usize)],
    max_tokens: usize,
) -> grim_core::error::Result<usize> {
    use grim_core::error::Error;

    let Some(first) = chain.first() else {
        return Ok(0);
    };
    let g = first.geometry;
    let blocks = (max_tokens / g.page_size as usize).min(chain.len());
    if blocks == 0 {
        return Ok(0);
    }
    if chain[..blocks].iter().any(|b| {
        b.geometry.num_layers != g.num_layers
            || b.geometry.page_size != g.page_size
            || b.geometry.stride != g.stride
    }) {
        return Err(Error::KvCache(
            "block chain mixes geometries; refusing to install".into(),
        ));
    }
    let ids: Vec<usize> = {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids: Vec<usize> = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            match guard.alloc() {
                Ok(id) => ids.push(id),
                Err(e) => {
                    for id in ids.drain(..) {
                        guard.free(id);
                    }
                    return Err(e);
                }
            }
        }
        for (b, &bid) in ids.iter().enumerate() {
            for layer in 0..g.num_layers as usize {
                let Some((k, v)) = chain[b].layer_kv(layer) else {
                    for id in ids.drain(..) {
                        guard.free(id);
                    }
                    return Err(Error::KvCache(format!(
                        "block chain payload missing block {b} layer {layer}"
                    )));
                };
                if let Err(e) = guard
                    .try_write_layer_keys(bid, layer, k, g.page_size as usize)
                    .and_then(|()| guard.try_write_layer_values(bid, layer, v))
                {
                    for id in ids.drain(..) {
                        guard.free(id);
                    }
                    return Err(e);
                }
            }
        }
        ids
    };
    cache.seed_prefix(&ids);
    for &(layer, stride) in hydrate_layers {
        cache.hydrate_seeded_prefix(layer, stride);
    }
    Ok(ids.len() * g.page_size as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ckpt(fp: u64, dtype: PrefixKvDtype) -> PrefixCheckpoint {
        PrefixCheckpoint {
            meta: PrefixCheckpointMeta {
                model_fingerprint: fp,
                env_hash: 0,
                kv_dtype: dtype,
                prefix_len: 28_000,
                num_attn_layers: 16,
                num_gdn_layers: 48,
            },
            kv_bytes: vec![0xAB; 256],
            recurrent_bytes: vec![0xCD; 128],
        }
    }

    #[test]
    fn roundtrip_and_negative_gates() {
        let dir =
            std::env::temp_dir().join(format!("grim_prefix_store_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = DiskPrefixStore::new(&dir, 4096).unwrap();
        let th = hash_tokens_u64(&[1, 2, 3, 4]);
        let ckpt = sample_ckpt(0x1111, PrefixKvDtype::Q8_1);

        // 1. Atomic save + exact load
        let path = store.save(th, &ckpt).unwrap();
        let loaded = store
            .load(0x1111, PrefixKvDtype::Q8_1, th)
            .unwrap()
            .unwrap();
        assert_eq!(loaded, ckpt);

        // 2. Negative gate: model fingerprint mismatch -> fail-closed None
        assert!(
            store
                .load(0x2222, PrefixKvDtype::Q8_1, th)
                .unwrap()
                .is_none()
        );

        // 3. Negative gate: KV dtype mismatch -> fail-closed None
        assert!(
            store
                .load(0x1111, PrefixKvDtype::F16, th)
                .unwrap()
                .is_none()
        );

        // 4. Negative gate: CRC32 corruption -> unlinks & returns None
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(
            store
                .load(0x1111, PrefixKvDtype::Q8_1, th)
                .unwrap()
                .is_none()
        );
        assert!(!path.exists(), "corrupted checkpoint must be unlinked");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_budget_evicts_oldest_file() {
        let dir =
            std::env::temp_dir().join(format!("grim_prefix_store_lru_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // Budget fits 1 checkpoint (~444 B) but not 2 (~888 B)
        let store = DiskPrefixStore::new(&dir, 600).unwrap();
        let p1 = store
            .save(
                hash_tokens_u64(&[1]),
                &sample_ckpt(0x1, PrefixKvDtype::Q8_1),
            )
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let p2 = store
            .save(
                hash_tokens_u64(&[2]),
                &sample_ckpt(0x1, PrefixKvDtype::Q8_1),
            )
            .unwrap();
        assert!(
            !p1.exists(),
            "oldest checkpoint should be evicted under disk budget"
        );
        assert!(p2.exists(), "newest checkpoint must be retained");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Deterministic (no writer thread): slot bound, byte bound, dead writer.
    #[test]
    fn background_writer_bounds_residency_and_reports_outcomes() {
        use std::sync::atomic::AtomicUsize;
        let ckpt = |blocks: usize| PrefixCheckpointV3 {
            meta: PrefixCheckpointMeta {
                model_fingerprint: 1,
                env_hash: 2,
                kv_dtype: PrefixKvDtype::F32,
                prefix_len: blocks * 16,
                num_attn_layers: 1,
                num_gdn_layers: 0,
            },
            geometry: PrefixKvGeometry {
                num_layers: 1,
                page_size: 16,
                stride: 16,
                num_blocks: blocks as u32,
                tail_valid_tokens: 0,
            },
            // 16*16*2 floats per block = 2048 B.
            kv: vec![0.5; blocks * 16 * 16 * 2],
            recurrent_bytes: Vec::new(),
        };
        let writer = |slots: usize, byte_budget: usize| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<BackgroundSaveJob>(slots);
            (
                BackgroundPrefixWriter {
                    tx,
                    queued_bytes: std::sync::Arc::new(AtomicUsize::new(0)),
                    byte_budget,
                    alive: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
                },
                rx,
            )
        };

        // Slot bound: nothing consumes, so the second job finds the slot full.
        let (w, _rx) = writer(1, 1 << 20);
        assert_eq!(w.try_submit(1, ckpt(1)), SubmitOutcome::Accepted);
        assert_eq!(w.try_submit(2, ckpt(1)), SubmitOutcome::QueueFull);
        assert_eq!(
            w.queued_bytes.load(std::sync::atomic::Ordering::Acquire),
            2048,
            "a rejected job must not keep its reservation"
        );

        // Byte bound: a job larger than the whole budget is refused up front.
        let (w, _rx) = writer(4, 1000);
        assert_eq!(w.try_submit(1, ckpt(1)), SubmitOutcome::OverBudget);

        // Dead writer is reported as such, not as a full queue.
        let (w, rx) = writer(4, 1 << 20);
        drop(rx);
        assert_eq!(w.try_submit(1, ckpt(1)), SubmitOutcome::WriterGone);
    }

    #[test]
    fn table_crc_matches_the_standard_check_value() {
        // IEEE CRC32("123456789") check value.
        assert_eq!(crc32_ieee(b"123456789", &[]), 0xCBF4_3926);
        // The f32 path and the byte path agree for the same bytes.
        let vals = [1.5f32, -2.25, 0.0, f32::MIN];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(crc32_ieee_f32(&vals, b"tail"), crc32_ieee(&bytes, b"tail"));
    }

    /// The writer thread assembles the exact full-prefix checkpoint from the
    /// chain it just wrote (no second copy on the prefill thread).
    #[test]
    fn writer_assembles_exact_checkpoint_from_chain() {
        let dir =
            std::env::temp_dir().join(format!("grim_prefix_writer_exact_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = DiskPrefixStore::new(&dir, 1 << 20).unwrap();
        let writer = BackgroundPrefixWriter::spawn(dir.clone(), 1 << 20, 4, 1 << 20).unwrap();
        let record = |seed: f32| PrefixBlockRecord {
            geometry: PrefixKvGeometry {
                num_layers: 1,
                page_size: 16,
                stride: 16,
                num_blocks: 1,
                tail_valid_tokens: 16,
            },
            kv: vec![seed; 16 * 16 * 2],
        };
        let chain = vec![
            (hash_tokens_u64(&[1]), record(0.25)),
            (hash_tokens_u64(&[1, 2]), record(0.75)),
        ];
        assert_eq!(
            writer.try_submit_chain(
                0xAA,
                0xBB,
                Some(ExactFromChain {
                    token_hash: 0xCC,
                    prefix_len: 32,
                    tail_valid_tokens: 0,
                }),
                chain.clone(),
            ),
            SubmitOutcome::Accepted
        );
        writer.drain();
        let expect = PrefixLoadExpectation::matching_geometry(PrefixKvDtype::F32, 1, 16, 16);
        let loaded = store
            .load_v3(0xAA, 0xBB, 0xCC, &expect)
            .unwrap()
            .expect("exact checkpoint assembled in the background");
        assert_eq!(loaded.geometry.num_blocks, 2);
        assert_eq!(loaded.meta.prefix_len, 32);
        // Layer-major across blocks: block 0 first, block 1 after it.
        assert_eq!(loaded.kv[0], 0.25);
        assert_eq!(loaded.kv[16 * 16 * 2], 0.75);
        for (h, _) in &chain {
            assert!(
                store.block_path(0xAA, 0xBB, *h).exists(),
                "chain block landed"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    fn test_record(seed: f32) -> PrefixBlockRecord {
        PrefixBlockRecord {
            geometry: PrefixKvGeometry {
                num_layers: 1,
                page_size: 16,
                stride: 16,
                num_blocks: 1,
                tail_valid_tokens: 16,
            },
            kv: vec![seed; 16 * 16 * 2], // 2048 B
        }
    }

    #[test]
    fn chain_is_split_to_fit_the_writer_queue_budget() {
        let chain: Vec<(u64, PrefixBlockRecord)> =
            (0..4).map(|i| (i as u64, test_record(i as f32))).collect();
        // Half-budget fits all 4 blocks -> one job.
        assert_eq!(
            split_chain_for_budget(chain.clone(), 8192).unwrap().len(),
            1
        );
        // Fits 2 per job -> 2 jobs, order preserved.
        let chunks = split_chain_for_budget(chain.clone(), 4096).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 2);
        assert_eq!(chunks[0].first().unwrap().0, 0);
        assert_eq!(chunks[1].first().unwrap().0, 2);
        // A block larger than the half-budget is refused, never silently dropped.
        assert_eq!(
            split_chain_for_budget(chain, 1024).unwrap_err(),
            SubmitOutcome::OverBudget
        );
    }

    #[test]
    fn dead_writer_slot_is_respawned() {
        let dir =
            std::env::temp_dir().join(format!("grim_prefix_writer_respawn_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = DiskPrefixStore::new(&dir, 1 << 20).unwrap();
        let (tx, _rx) = std::sync::mpsc::sync_channel::<BackgroundSaveJob>(1);
        let dead = BackgroundPrefixWriter {
            tx,
            queued_bytes: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            byte_budget: 1 << 20,
            alive: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        *store.bg_writer.lock().unwrap() = Some(std::sync::Arc::new(dead));
        let respawned = store.writer().expect("respawn after writer death");
        assert!(respawned.is_alive());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn budget_hard_bound_never_deletes_the_chain_root() {
        let dir =
            std::env::temp_dir().join(format!("grim_prefix_budget_root_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // Two 2048-byte blocks (4096 B); even ONE block exceeds the budget.
        let store = DiskPrefixStore::new(&dir, 1000).unwrap();
        let chain = vec![(1u64, test_record(0.1)), (2u64, test_record(0.2))];
        assert_eq!(store.save_chain(0x1, 0x2, &chain).unwrap(), (2, 0));
        assert!(
            store.block_path(0x1, 0x2, 1).exists(),
            "chain root must survive the hard bound"
        );
        assert!(
            !store.block_path(0x1, 0x2, 2).exists(),
            "newest block is shed to meet the budget"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

/// Why a checkpoint cannot be restored by the hybrid-free prefix path.
///
/// The hybrid-free path replays attention KV pages only. A checkpoint that
/// carries recurrent state - or a KV encoding other than the F32 pages the
/// session cache stores - would restore an incomplete model state, so it is
/// rejected up front instead of being partially applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixCheckpointReject {
    /// The checkpoint carries no KV payload at all.
    EmptyKv,
    /// A zero-length prefix can never be seeded.
    EmptyPrefix,
    /// A checkpoint must carry at least one attention layer's KV.
    NoAttentionLayers,
    /// The hybrid-free path restores F32 KV pages only.
    KvNotF32(PrefixKvDtype),
    /// Recurrent (GDN / ShortConv) layers keep state outside the paged KV.
    RecurrentLayers(u32),
    /// A recurrent-state payload was attached; the KV-only path cannot apply it.
    RecurrentBytes(usize),
    /// F32 KV is 4 bytes per element; a non-multiple payload is truncated.
    KvBytesNotF32Aligned(usize),
}

impl std::fmt::Display for PrefixCheckpointReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyKv => write!(f, "checkpoint carries no KV bytes"),
            Self::EmptyPrefix => write!(f, "checkpoint prefix_len is 0"),
            Self::NoAttentionLayers => write!(f, "checkpoint carries no attention layers"),
            Self::KvNotF32(d) => write!(
                f,
                "checkpoint KV dtype is {d:?}, but the hybrid-free restore path requires F32"
            ),
            Self::RecurrentLayers(n) => write!(
                f,
                "checkpoint reports {n} recurrent layer(s); the hybrid-free restore path has zero"
            ),
            Self::RecurrentBytes(n) => write!(
                f,
                "checkpoint carries {n} B of recurrent state; the hybrid-free restore path cannot apply it"
            ),
            Self::KvBytesNotF32Aligned(n) => write!(
                f,
                "checkpoint KV payload is {n} B, not a whole number of F32 elements"
            ),
        }
    }
}

impl PrefixCheckpoint {
    /// Gate for the hybrid-free (plain attention) prefix-reuse path.
    ///
    /// The checkpoint is restorable only when every byte it carries is F32 KV
    /// for attention layers and nothing else: recurrent layers keep state
    /// outside the paged KV (GDN matrices, short-conv rings), so a KV-only
    /// restore would silently corrupt them. Callers must refuse a checkpoint
    /// that fails this instead of falling back to a partial restore.
    pub fn validate(&self) -> Result<(), PrefixCheckpointReject> {
        if self.meta.prefix_len == 0 {
            return Err(PrefixCheckpointReject::EmptyPrefix);
        }
        if self.kv_bytes.is_empty() {
            return Err(PrefixCheckpointReject::EmptyKv);
        }
        if self.meta.kv_dtype != PrefixKvDtype::F32 {
            return Err(PrefixCheckpointReject::KvNotF32(self.meta.kv_dtype));
        }
        if self.meta.num_attn_layers == 0 {
            return Err(PrefixCheckpointReject::NoAttentionLayers);
        }
        if self.meta.num_gdn_layers != 0 {
            return Err(PrefixCheckpointReject::RecurrentLayers(
                self.meta.num_gdn_layers,
            ));
        }
        if !self.recurrent_bytes.is_empty() {
            return Err(PrefixCheckpointReject::RecurrentBytes(
                self.recurrent_bytes.len(),
            ));
        }
        if self.kv_bytes.len() % 4 != 0 {
            return Err(PrefixCheckpointReject::KvBytesNotF32Aligned(
                self.kv_bytes.len(),
            ));
        }
        Ok(())
    }
}
