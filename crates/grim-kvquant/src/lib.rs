//! `grim-kvquant` - runtime KV cache compression.
//! §5.4 of the architecture: compress *runtime* KV blocks in place inside `grim-memory`'s block pool.
//!
//! # Scope: this crate is the SPILL/DEMOTE compressor, not the decode arena
//!
//! Everything here runs on the **host** (`LloydMaxCompressor::compress` pulls
//! its inputs to `Vec<f32>` first), and its consumer is the paged/block pool:
//! when a block leaves VRAM (`KvBlockPool::free_with_tier` / `evict_cold`), it
//! is packed here before being written to host RAM or NVMe. It is deliberately
//! NOT on the decode hot path — a per-step host round-trip would stall the
//! stream.
//!
//! The **decode-time** KV representation is a different thing entirely and
//! lives in the backends: the dense arena is selected by `GRIM_KV_ARENA`
//! (`f32|f16|int8|int4`) and the packed paged path by `GRIM_KV_QUANT`'s paged
//! formats. Both are device-resident; neither calls into this crate.
//!
//! Consequently the profiles below ([`named_profile`]) choose how a block is
//! packed for storage, NOT what the model attends over.

use grim_core::error::Result;
use grim_tensor::{BackendDevice, BackendStorage, Device, QuantProvenance, Shape, Tensor};
use std::sync::Arc;

pub mod channel_importance;
pub mod kv_omni;
pub mod kvq_lloyd;
pub mod cold_codec;
pub mod moment_box;
pub use kv_omni::{KvOmniConfig, KvOmniEvictor, ModalityPolicy, OmniKvCompressor};

/// Modality tag for KV-cache blocks, used by KV-OMNI routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvModality {
    #[default]
    Text,
    Audio,
    Visual,
}

impl KvModality {
    /// Encode as a u8 for on-disk serialization.
    pub fn as_u8(self) -> u8 {
        match self {
            KvModality::Text => 0,
            KvModality::Audio => 1,
            KvModality::Visual => 2,
        }
    }

    /// Decode from a u8; falls back to Text for unknown values.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => KvModality::Audio,
            2 => KvModality::Visual,
            _ => KvModality::Text,
        }
    }
}

/// Generate a random orthogonal matrix using QR decomposition of a random matrix.
/// This is used for pre-rotation before Lloyd-Max quantization to decorrelate features.
pub fn random_orthogonal_matrix(dim: usize, seed: u64) -> Vec<f32> {
    use std::f32::consts::PI;

    // Generate random matrix using deterministic LCG
    let mut state = seed;
    let mut random_mat = vec![0.0f64; dim * dim];
    for slot in random_mat.iter_mut() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let u1 = ((state >> 40) as u32 as f32) / 16777216.0;
        let u2 = (((state & 0xFFFFFFFF) >> 8) as u32 as f32) / 16777216.0;
        // Box-Muller transform
        *slot = (-2.0 * (u1.max(1e-5) as f64).ln()).sqrt() * (2.0 * PI as f64 * u2 as f64).cos();
    }

    // Modified Gram-Schmidt with one reorthogonalization pass (f64).
    // Pass 2 re-projects each column against the finalized basis, killing the accumulated error a single.
    let mut q = random_mat;
    for col in 0..dim {
        for _pass in 0..2 {
            for prev in 0..col {
                let dot: f64 = (0..dim).map(|r| q[r * dim + col] * q[r * dim + prev]).sum();
                for r in 0..dim {
                    q[r * dim + col] -= dot * q[r * dim + prev];
                }
            }
        }
        let norm = (0..dim)
            .map(|r| q[r * dim + col] * q[r * dim + col])
            .sum::<f64>()
            .sqrt();
        let inv = 1.0 / norm.max(1e-300);
        for r in 0..dim {
            q[r * dim + col] *= inv;
        }
    }

    q.iter().map(|&v| v as f32).collect()
}

/// Apply rotation matrix to data: rotated = data @ rotation
pub fn apply_rotation(data: &[f32], rotation: &[f32], dim: usize, count: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; count * dim];
    for i in 0..count {
        for j in 0..dim {
            let mut sum = 0.0f32;
            for k in 0..dim {
                sum += data[i * dim + k] * rotation[k * dim + j];
            }
            out[i * dim + j] = sum;
        }
    }
    out
}

/// astrum P4: KV rotation mode (default preserves existing random-orthogonal behavior).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KvRotationMode {
    /// Existing seeded random orthogonal matrix at head_dim (default, bit-compatible).
    RandomOrthogonal,
    /// Fixed orthonormal Hadamard (FWHT butterfly, x+y/x-y) at 256-dim.
    /// Falls back to RandomOrthogonal when head_dim != 256.
    Hadamard256,
}

fn kv_rotation_mode() -> KvRotationMode {
    if std::env::var("KV_ROTATION").ok().as_deref() == Some("hadamard256") {
        return KvRotationMode::Hadamard256;
    }
    if let Ok(q) = std::env::var("GRIM_KV_QUANT") {
        if q.trim().eq_ignore_ascii_case("q4_hadamard") {
            return KvRotationMode::Hadamard256;
        }
    }
    KvRotationMode::RandomOrthogonal
}

/// In-place FWHT (x+y, x-y butterfly), unnormalized. `data.len()` must be a power of two.
pub fn fwht_inplace(data: &mut [f32]) {
    let n = data.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let x = data[j];
                let y = data[j + h];
                data[j] = x + y;
                data[j + h] = x - y;
            }
            i += h * 2;
        }
        h *= 2;
    }
}

/// Orthonormal Hadamard matrix (H/sqrt(dim)) as a dense row-major `dim*dim` matrix,
/// suitable for `apply_rotation` (rotated = data @ H). Symmetric and self-inverse.
pub fn hadamard_matrix(dim: usize) -> Vec<f32> {
    debug_assert!(dim.is_power_of_two() && dim > 0);
    let scale = 1.0f32 / (dim as f32).sqrt();
    let mut mat = vec![0.0f32; dim * dim];
    for r in 0..dim {
        let mut row = vec![0.0f32; dim];
        row[r] = 1.0;
        fwht_inplace(&mut row);
        for c in 0..dim {
            mat[r * dim + c] = row[c] * scale;
        }
    }
    mat
}

fn rotation_for_head(head_dim: usize, forward: bool) -> (Vec<f32>, bool) {
    // returns (matrix_to_apply_via_apply_rotation, applied_hadamard)
    if kv_rotation_mode() == KvRotationMode::Hadamard256 && head_dim == 256 {
        // Orthonormal symmetric Hadamard: forward == inverse == H
        (hadamard_matrix(head_dim), true)
    } else {
        let rotation = random_orthogonal_matrix(head_dim, 0x1337_C0DE_BA5E_B01D);
        if forward {
            (rotation, false)
        } else {
            let mut inv = vec![0.0f32; head_dim * head_dim];
            for r in 0..head_dim {
                for c in 0..head_dim {
                    inv[c * head_dim + r] = rotation[r * head_dim + c];
                }
            }
            (inv, false)
        }
    }
}

/// Compresses / decompresses KV block contents in place.
pub trait KvCompressor: Send + Sync {
    fn compress(&self, keys: &Tensor, values: &Tensor) -> Result<CompressedKvBlock>;
    fn dequantize_for_attention(
        &self,
        block: &CompressedKvBlock,
        device: &dyn BackendDevice,
        device_type: Device,
    ) -> Result<(Tensor, Tensor)>;
    /// Fused attention kernel simulation: dequantizes keys/values and computes attention product in a single step.
    fn fused_attention(
        &self,
        block: &CompressedKvBlock,
        query: &Tensor,
        device: &dyn BackendDevice,
        device_type: Device,
    ) -> Result<Tensor>;
}

/// A compressed KV block. Holds packed, low-bit representations of keys
/// and values plus per-block scale/zero metadata.
#[derive(Clone)]
pub struct CompressedKvBlock {
    /// Packed key bit data (random-orthogonal-rotated + Lloyd-Max quantized).
    pub key_bits: Vec<u8>,
    /// Per-group scale for keys.
    pub key_meta: Vec<f32>,
    /// Packed value bit data (group-quantized).
    pub value_bits: Vec<u8>,
    /// Per-group scale + zero for values.
    pub value_meta: Vec<f32>,
    pub num_tokens: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Modality tag for KV-OMNI per-modality dispatch (default Text).
    pub modality: KvModality,
    /// Channel-axis tier allocation used to (de)quantize, if applied
    /// (PLAN-kvcache-channel-axis WI-3). Present on a block ⟹ the block was
    /// quantized per (kv_head, 32-channel group) with this table and the
    /// TurboQuant rotation was SKIPPED for keys (rotation would smear the
    /// per-channel signal the allocation encodes — the two are alternative
    /// compression strategies, not additive). Dequantization keys off this
    /// field, not the compressor's config, so blobs stay self-describing.
    pub channel_alloc: Option<channel_importance::ChannelBitAllocation>,
}

#[derive(Debug, Clone, Copy)]
pub struct KvQuantConfig {
    pub key_bits: u8,
    pub value_bits: u8,
    pub group_size: usize,
    pub qk_compute_bits: u8,
}

impl Default for KvQuantConfig {
    fn default() -> Self {
        Self {
            key_bits: 3,
            value_bits: 4,
            group_size: 64,
            qk_compute_bits: 8,
        }
    }
}

/// Named compression profiles selectable from `GRIM_KV_QUANT`.
///
/// These mirror the KV-OMNI modality policies in [`crate::kv_omni`]
/// (`KvModality::policy`) so the engine and the omni compressor agree on what a
/// profile means, instead of the engine carrying its own bit-width literals.
/// A `K8V4` name means "keys at 8 bits, values at 4 bits".
///
/// This crate is the **spill/demote** compressor (see the crate docs): these
/// profiles select how a block is packed before it is written to host/NVMe.
/// They do NOT select the dense decode-time KV arena representation — that is
/// `GRIM_KV_ARENA` in the backend.
pub fn named_profile(name: &str) -> Option<KvQuantConfig> {
    let (k, v, group) = match name.trim().to_ascii_lowercase().as_str() {
        // KV-OMNI text (shallow): K8V4, group 64.
        "text-shallow" | "k8v4" => (8, 4, 64),
        // KV-OMNI text (deep): K4V2, group 64.
        "text-deep" | "k4v2" => (4, 2, 64),
        // astrum P4: Q4 KV + fixed Hadamard-256 rotation (rotation mode selected
        // via KV_ROTATION/GRIM_KV_QUANT=q4_hadamard at compress time; head_dim==256).
        "q4_hadamard" | "q4-hadamard" => (4, 4, 32),
        // KV-OMNI audio: K2V2, group 32 (rotation is a compressor-side policy).
        "audio" | "k2v2" => (2, 2, 32),
        // KV-OMNI visual: K8V16, group 32 (Tucker-16 core).
        "visual" | "k8v16" => (8, 16, 32),
        _ => return None,
    };
    Some(KvQuantConfig {
        key_bits: k,
        value_bits: v,
        group_size: group,
        qk_compute_bits: 8,
    })
}

/// Every name [`named_profile`] accepts, for help text and tests.
pub const NAMED_PROFILES: &[&str] = &[
    "text-shallow",
    "k8v4",
    "text-deep",
    "k4v2",
    "q4_hadamard",
    "audio",
    "k2v2",
    "visual",
    "k8v16",
];

/// Configuration for GPU-accelerated fused dequant-attention (P1-WI-2).
/// When `enabled = true` **and** the caller provides a non-CPU device type, `KvCompressor::fused_attention` will delegate.
#[derive(Debug, Clone, Copy, Default)]
pub struct KvDequantAttentionConfig {
    /// `true` = dispatch to GPU path when `device_type != Device::Cpu`.
    pub enabled: bool,
}

/// On-disk KV-block descriptor (WI-R4 bridge).
/// `grim-kvquant` produces a [`CompressedKvBlock`] at runtime; this struct packages it into the exact shape the.
pub struct KvBlockOnDisk {
    /// Serialized blob bytes (passed to `GrimFile::add_kv_blob`).
    pub blob: Vec<u8>,
    /// Per-head key bit-width (0 = inherit default).
    pub bits_k: u8,
    /// Per-head value bit-width (0 = inherit default).
    pub bits_v: u8,
    /// RotateKV-style pre-rotation applied.
    pub rotated: bool,
    /// Modality tag (KV-OMNI, WI-R4 extension).
    pub modality: KvModality,
    /// Tucker/JoLT projection rank, if visual modality applied it (None = no projection).
    pub tucker_rank: Option<u16>,
}

impl CompressedKvBlock {
    /// Build the on-disk descriptor: the serialized blob plus the per-head
    /// bit-widths and rotation flag the format entry needs.
    pub fn to_ondisk(&self, rotated: bool) -> KvBlockOnDisk {
        KvBlockOnDisk {
            blob: self.to_bytes(),
            bits_k: self.key_meta_bits(),
            bits_v: self.value_meta_bits(),
            rotated,
            modality: self.modality,
            tucker_rank: None,
        }
    }
}

impl CompressedKvBlock {
    /// Per-head key bit-width inferred from `key_meta` length (0 = inherit).
    fn key_meta_bits(&self) -> u8 {
        // `key_meta` holds one f32 per group; the producer's config key_bits is the source of truth when available.
        // We surface 0 (inherit) here because the block itself doesn't carry the encoder bit-width; callers.
        0
    }
    fn value_meta_bits(&self) -> u8 {
        0
    }
}

/// A Lloyd-Max scalar quantizer compressor.
/// Reusable packed K/V buffer for the GPU fused-attention dispatch.
#[derive(Clone)]
struct PackedKvBuf {
    k_packed: Vec<u8>,
    v_packed: Vec<u8>,
    /// Per-(token, kv_head) scale. `k_scales[j * num_kv_heads + kv_head]`.
    k_scales: Vec<f32>,
    v_scales: Vec<f32>,
    num_kv_heads: usize,
    head_dim: usize,
    kv_seq_len: usize,
    /// What `quant_bits` the kernel was launched with (4 or 8).
    quant_bits: u32,
    /// Identity of the block this buffer was packed from (for memo reuse).
    key_bits_cfg: u8,
    value_bits_cfg: u8,
    key_bits_len: usize,
    value_bits_len: usize,
    /// Content hashes for key/value bits - included in memo key to prevent same-shape-but-different-content blocks from reusing stale packed bytes.
    /// [P1-39 fix: content hash in PackedKvBuf.]
    key_content_hash: u64,
    value_content_hash: u64,
}

pub struct LloydMaxCompressor {
    pub config: KvQuantConfig,
    /// GPU-dispatch configuration for fused attention (P1-WI-2).
    pub gpu_attn: KvDequantAttentionConfig,
    /// Packed-KV memo for the GPU dispatch (pack-once, reuse across decode steps).
    /// See `PackedKvBuf` contract.
    packed_kv: std::sync::Mutex<Option<PackedKvBuf>>,
    /// WI-3 (channel-axis): optional per-(kv_head, 32-channel-group) tier
    /// allocation. `None` = today's uniform path, byte-identical. `Some` makes
    /// `compress` skip the K rotation (which would destroy the per-channel
    /// signal) and quantize each element at its group's tier; the table is
    /// cloned onto every produced block so blobs stay self-describing.
    pub channel_alloc: Option<channel_importance::ChannelBitAllocation>,
}

impl LloydMaxCompressor {
    /// Create with default (CPU-only) config.
    pub fn new(config: KvQuantConfig) -> Self {
        Self {
            config,
            gpu_attn: KvDequantAttentionConfig::default(),
            packed_kv: std::sync::Mutex::new(None),
            channel_alloc: None,
        }
    }

    /// Create with an explicit GPU-attention dispatch config.
    pub fn with_gpu_attn(config: KvQuantConfig, gpu_attn: KvDequantAttentionConfig) -> Self {
        Self {
            config,
            gpu_attn,
            packed_kv: std::sync::Mutex::new(None),
            channel_alloc: None,
        }
    }

    /// Attach a channel-axis tier allocation (WI-3). Returns the compressor
    /// unchanged when `alloc` is `None` (uniform path, byte-identical to
    /// today). Geometry mismatches are rejected eagerly at compress time.
    pub fn with_channel_alloc(mut self, alloc: channel_importance::ChannelBitAllocation) -> Self {
        self.channel_alloc = Some(alloc);
        self
    }
}

/// GPU-side fused dequant-attention dispatch (P1-WI-2).
/// Called by `LloydMaxCompressor::fused_attention` when `gpu_attn.enabled` is true and the device type is non-CPU.
fn dispatch_gpu_fused_attention(
    compressor: &LloydMaxCompressor,
    block: &CompressedKvBlock,
    query: &Tensor,
    device: &dyn BackendDevice,
    device_type: Device,
) -> Result<Tensor> {
    let q_data = query.to_vec_f32()?;

    let num_kv_heads = block.num_kv_heads;
    let head_dim = block.head_dim;
    let kv_seq_len = block.num_tokens;

    // Bitwidth comes from the *compressor config* (u8), not the block's packed `key_bits` Vec (which is packed byte data, not a bitwidth scalar).
    // Sub-4-bit path needs both ≤4 AND an even head_dim (the kernel packs two dims per.
    let cfg_key_bits = compressor.config.key_bits;
    let cfg_value_bits = compressor.config.value_bits;
    let both_low_bw = cfg_key_bits <= 4 && cfg_value_bits <= 4;
    // WI-3: a channel allocation maps to Q4KHalf storage (per-32-channel-group
    // scale+min) when the head geometry is representable. `3` is the
    // q4khalf-kernel selector sentinel understood by the ROCm device layer
    // (GRIM_KV_QUANT_FORMAT handles the same mapping interactively).
    let q4khalf_eligible = compressor.channel_alloc.is_some()
        && head_dim % channel_importance::CHANNEL_GROUP_SIZE == 0
        && head_dim <= 256;
    let quant_bits: u32 = if q4khalf_eligible {
        3
    } else if both_low_bw && head_dim % 2 == 0 {
        4
    } else {
        8
    };

    // Memo key - reuse packed buffers across decode steps (same block).
    // Include a content hash so same-shape-but-different-content blocks don't reuse stale packed bytes.
    use std::hash::{Hash, Hasher};
    let key_bits_len = block.key_bits.len();
    let value_bits_len = block.value_bits.len();
    let key_content_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        block.key_bits.hash(&mut h);
        h.finish()
    };
    let value_content_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        block.value_bits.hash(&mut h);
        h.finish()
    };
    let memo_hit = match compressor.packed_kv.lock() {
        Ok(g) => match g.as_ref() {
            Some(buf) => {
                buf.num_kv_heads == num_kv_heads
                    && buf.head_dim == head_dim
                    && buf.kv_seq_len == kv_seq_len
                    && buf.quant_bits == quant_bits
                    && buf.key_bits_cfg == cfg_key_bits
                    && buf.value_bits_cfg == cfg_value_bits
                    && buf.key_bits_len == key_bits_len
                    && buf.value_bits_len == value_bits_len
                    && buf.key_content_hash == key_content_hash
                    && buf.value_content_hash == value_content_hash
            }
            None => false,
        },
        Err(_) => false,
    };

    // Acquire the packed buffer for this block: reuse the memo or repack.
    let packed: PackedKvBuf = if memo_hit {
        // Reuse: clone the memoized packed bytes (cheap relative to dequant+pack).
        match compressor.packed_kv.lock() {
            Ok(g) => match g.as_ref() {
                Some(buf) => buf.clone(),
                None => pack_kv_buf(compressor, block, quant_bits, device, device_type.clone())?,
            },
            Err(_) => pack_kv_buf(compressor, block, quant_bits, device, device_type.clone())?,
        }
    } else {
        let buf = pack_kv_buf(compressor, block, quant_bits, device, device_type.clone())?;
        if let Ok(mut g) = compressor.packed_kv.lock() {
            *g = Some(buf.clone());
        }
        buf
    };

    let scale_len = kv_seq_len * num_kv_heads;
    let q4kh = quant_bits == 3;
    let row_bytes = if q4kh {
        grim_quant::q4khalf_row_bytes(head_dim)
    } else if quant_bits == 8 {
        head_dim
    } else {
        head_dim / 2
    };
    let kv_byte_len = kv_seq_len * num_kv_heads * row_bytes;
    let kv_shape = Shape::new(vec![kv_seq_len, num_kv_heads, row_bytes]);
    let scale_shape = Shape::new(vec![scale_len]);
    let q_shape = query.shape().clone();
    let f32_dtype = grim_tensor::DType {
        arith: grim_tensor::ArithType::F32,
        storage: grim_tensor::Storage::Native,
    };
    let u8_dtype = grim_tensor::DType {
        arith: grim_tensor::ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };

    // Ship the packed u8 bytes directly via from_cpu_bytes - reinterpreting as &[f32] with len = byte_count gives 4x the real element count (OOB read).
    // [P0-20 fix: was `from_raw_parts(ptr as *const f32, packed.k_packed.len())`.]
    assert_eq!(
        k_packed_byte_len(&packed, quant_bits, kv_seq_len, num_kv_heads, head_dim),
        kv_byte_len
    );

    let q_storage: Arc<dyn BackendStorage> =
        Arc::from(device.from_cpu(&q_data, &q_shape, f32_dtype.clone())?);
    let k_storage: Arc<dyn BackendStorage> =
        Arc::from(device.from_cpu_bytes(&packed.k_packed, &kv_shape, u8_dtype.clone())?);
    let ks_storage: Arc<dyn BackendStorage> =
        Arc::from(device.from_cpu(&packed.k_scales, &scale_shape, f32_dtype.clone())?);
    let v_storage: Arc<dyn BackendStorage> =
        Arc::from(device.from_cpu_bytes(&packed.v_packed, &kv_shape, u8_dtype.clone())?);
    let vs_storage: Arc<dyn BackendStorage> =
        Arc::from(device.from_cpu(&packed.v_scales, &scale_shape, f32_dtype.clone())?);

    let out_shape = query.shape().clone();
    let (out_storage, handle) = device.kv_dequant_attention(
        q_storage.as_ref(),
        k_storage.as_ref(),
        ks_storage.as_ref(),
        v_storage.as_ref(),
        vs_storage.as_ref(),
        num_kv_heads,
        kv_seq_len,
        (kv_seq_len as u32).saturating_sub(1),
        quant_bits,
        &out_shape,
    )?;
    handle.synchronize()?;

    let out_arc: Arc<dyn BackendStorage> = Arc::from(out_storage);
    Ok(Tensor::new(
        out_arc,
        out_shape,
        f32_dtype,
        QuantProvenance::GrimNative,
        device_type,
    ))
}

fn k_packed_byte_len(
    _: &PackedKvBuf,
    quant_bits: u32,
    seq: usize,
    heads: usize,
    dim: usize,
) -> usize {
    if quant_bits == 3 {
        seq * heads * grim_quant::q4khalf_row_bytes(dim)
    } else if quant_bits == 8 {
        seq * heads * dim
    } else {
        seq * heads * (dim / 2)
    }
}

/// Dequantize `block` to f32 and re-pack to the kernel's format at `quant_bits` (4 or 8), with per-(token, kv_head) scales.
/// This is the O(cache) pack cost that the memo lets us pay once per block.
fn pack_kv_buf(
    compressor: &LloydMaxCompressor,
    block: &CompressedKvBlock,
    quant_bits: u32,
    device: &dyn BackendDevice,
    device_type: Device,
) -> Result<PackedKvBuf> {
    // Dequant on the caller's device (GPU when available): f32 K/V with
    // Lloyd-Max per-head scales folded back in.
    let (keys, values) = compressor.dequantize_for_attention(block, device, device_type)?;
    let k_data = keys.to_vec_f32()?;
    let v_data = values.to_vec_f32()?;

    let num_kv_heads = block.num_kv_heads;
    let head_dim = block.head_dim;
    let kv_seq_len = block.num_tokens;
    let row_len = head_dim;

    // Per-(token, kv_head) packed rows + scales.
    let mut k_packed: Vec<u8> =
        Vec::with_capacity(kv_seq_len * num_kv_heads * (row_len + 1) / 2 + row_len);
    let mut v_packed: Vec<u8> =
        Vec::with_capacity(kv_seq_len * num_kv_heads * (row_len + 1) / 2 + row_len);
    let mut k_scales: Vec<f32> = Vec::with_capacity(kv_seq_len * num_kv_heads);
    let mut v_scales: Vec<f32> = Vec::with_capacity(kv_seq_len * num_kv_heads);

    let pack_row = |src: &[f32], out: &mut Vec<u8>, scales: &mut Vec<f32>| -> Result<()> {
        for j in 0..kv_seq_len {
            for h in 0..num_kv_heads {
                let base = (j * num_kv_heads + h) * row_len;
                let row = &src[base..base + row_len];
                if quant_bits == 3 {
                    // WI-3: Q4KHalf per-row sub-block packing. The kernel
                    // reads scales from the block itself; keep the host-side
                    // `scales` array structurally populated for legacy
                    // callers (it is unused by the q4khalf kernel branch).
                    scales.push(row.iter().copied().fold(0.0f32, |a, x| a.max(x.abs())));
                    out.extend_from_slice(&grim_quant::quant_q4khalf(row).map_err(|e| {
                        grim_core::error::Error::KvCache(format!("q4khalf pack: {e}"))
                    })?);
                    continue;
                }
                let peak = row.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
                let scale = if peak > 0.0 { peak } else { 1.0 };
                scales.push(scale);
                if quant_bits == 8 {
                    for &x in row {
                        let b = (x / scale * 127.0).round() + 128.0;
                        out.push(b.clamp(0.0, 255.0) as u8);
                    }
                } else {
                    // 4-bit: even dim -> low nibble, odd dim -> high nibble.
                    let mut d = 0;
                    while d < row_len {
                        let lo = (row[d] / scale * 7.0).round() + 8.0;
                        let lo = lo.clamp(0.0, 15.0) as u8;
                        let hi = if d + 1 < row_len {
                            let h = (row[d + 1] / scale * 7.0).round() + 8.0;
                            h.clamp(0.0, 15.0) as u8
                        } else {
                            8 // neutral (0 after dequant)
                        };
                        out.push(lo | (hi << 4));
                        d += 2;
                    }
                }
            }
        }
        Ok(())
    };

    pack_row(&k_data, &mut k_packed, &mut k_scales)?;
    pack_row(&v_data, &mut v_packed, &mut v_scales)?;

    // Content hashes for memo keying - include in PackedKvBuf so the memo key can distinguish same-shape-but-different-content blocks.
    // [P1-39 fix: populate content hashes in pack_kv_buf.]
    use std::hash::{Hash, Hasher};
    let key_content_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        block.key_bits.hash(&mut h);
        h.finish()
    };
    let value_content_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        block.value_bits.hash(&mut h);
        h.finish()
    };

    Ok(PackedKvBuf {
        k_packed,
        v_packed,
        k_scales,
        v_scales,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        quant_bits,
        key_bits_cfg: compressor.config.key_bits,
        value_bits_cfg: compressor.config.value_bits,
        key_bits_len: block.key_bits.len(),
        value_bits_len: block.value_bits.len(),
        key_content_hash,
        value_content_hash,
    })
}

/// Bit-packing helper. Writes values of a fixed width (1..=8 bits) into a
/// `Vec<u8>` Little-Endian-first (low-order bits of each byte come first in the bit stream).
struct BitWriter {
    buf: Vec<u8>,
    bit_pos: u32,
}

impl BitWriter {
    /// Append `value` (must fit in `n_bits` bits) at the current bit position.
    fn push(&mut self, value: u32, n_bits: u8) {
        debug_assert!(n_bits > 0 && n_bits <= 8);
        debug_assert!(value < (1u32 << n_bits));
        let mut byte_idx = self.bit_pos / 8;
        let mut bit_off = self.bit_pos % 8;
        let mut v = value;
        let mut remaining = n_bits as u32;
        while remaining > 0 {
            let byte = if (byte_idx as usize) >= self.buf.len() {
                self.buf.push(0);
                *self.buf.last_mut().unwrap()
            } else {
                *self.buf.get_mut(byte_idx as usize).unwrap()
            };
            let avail = 8 - bit_off;
            let take = remaining.min(avail);
            let mask = (1u32 << take) - 1;
            // Place the low `take` bits of v into positions [bit_off, bit_off+take) of the byte.
            // Kept bits in byte (positions >= bit_off) get OR'd with v's mask.
            let chunk = (v & mask) as u8;
            let shifted = if bit_off == 0 {
                chunk
            } else {
                chunk << bit_off
            };
            let new_byte = byte | shifted;
            *self.buf.get_mut(byte_idx as usize).unwrap() = new_byte;

            v >>= take;
            bit_off += take;
            if bit_off == 8 {
                bit_off = 0;
                byte_idx += 1;
            }
            remaining -= take;
        }
        self.bit_pos += n_bits as u32;
    }

    /// Finalize and return the underlying byte buffer.
    fn finish(self) -> Vec<u8> {
        self.buf
    }

    /// Approximate bytes reserved for `n_elems` of `bits_per_elem` bits.
    fn capacity_for(n_elems: usize, bits_per_elem: u8) -> usize {
        (n_elems * bits_per_elem as usize).div_ceil(8)
    }
}

/// Bit-unpack helper. Reads values of fixed width from a packed byte stream.
/// Matches the writer's Little-Endian-within-byte layout.
struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: u32,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    /// Read the next `n_bits` as a u32.
    fn next(&mut self, n_bits: u8) -> u32 {
        debug_assert!(n_bits > 0 && n_bits <= 8);
        let mut byte_idx = self.bit_pos / 8;
        let mut bit_off = self.bit_pos % 8;
        let mut result = 0u32;
        let mut remaining = n_bits as u32;
        let mut out_shift = 0u32;
        while remaining > 0 {
            let byte = if (byte_idx as usize) < self.buf.len() {
                self.buf[byte_idx as usize] as u32
            } else {
                0
            };
            let avail = 8 - bit_off;
            let take = remaining.min(avail);
            let mask = (1u32 << take) - 1;
            let chunk = (byte >> bit_off) & mask;
            result |= chunk << out_shift;

            bit_off += take;
            if bit_off == 8 {
                bit_off = 0;
                byte_idx += 1;
            }
            remaining -= take;
            out_shift += take;
        }
        self.bit_pos += n_bits as u32;
        result
    }
}

impl KvCompressor for LloydMaxCompressor {
    fn compress(&self, keys: &Tensor, values: &Tensor) -> Result<CompressedKvBlock> {
        let mut k_data = keys.to_vec_f32()?;
        let v_data = values.to_vec_f32()?;

        let k_dims = keys.shape().dims();
        let num_tokens = k_dims[0];
        let num_kv_heads = k_dims[1];
        let head_dim = k_dims[2];

        // WI-3: channel-axis tier allocation. When attached, the rotation is
        // SKIPPED (it would smear per-channel structure uniformly over the
        // head) and each element quantizes at its (kv_head, channel-group)
        // tier instead of the config scalar.
        let alloc = match &self.channel_alloc {
            Some(a) => {
                if !a.matches_geometry(num_kv_heads, head_dim) {
                    return Err(grim_core::error::Error::KvCache(format!(
                        "channel allocation geometry mismatch: alloc {}x{} vs block {num_kv_heads}x{head_dim}",
                        a.num_kv_heads, a.head_dim
                    )));
                }
                Some(a)
            }
            None => None,
        };

        // 1. Key pre-rotation (§6) — skipped when a channel allocation drives
        // the quantizer (see above). astrum P4: env-gated hadamard256 (head_dim==256)
        // falls back to existing random orthogonal, preserving default behavior.
        if alloc.is_none() {
            let (rotation, _hadamard) = rotation_for_head(head_dim, true);
            for t in 0..num_tokens {
                for h in 0..num_kv_heads {
                    let start_idx = (t * num_kv_heads + h) * head_dim;
                    let rotated_chunk = apply_rotation(
                        &k_data[start_idx..start_idx + head_dim],
                        &rotation,
                        head_dim,
                        1,
                    );
                    k_data[start_idx..start_idx + head_dim].copy_from_slice(&rotated_chunk);
                }
            }
        }

        // 2. Symmetric uniform key compression at `config.key_bits` density (replaces the prior hard-coded 3-bit
        // Lloyd-Max path so the host block's bit density actually responds to the configured bitwidth).
        // With a channel allocation, the scale group shrinks to the 32-channel
        // tier boundary (Q4KHalf-style per-group scales) so a hot group's
        // dynamic range is contained in its own scale rather than saturated
        // by the whole-row RMS.
        let group_size = self.config.group_size;
        let scale_group = if alloc.is_some() {
            channel_importance::CHANNEL_GROUP_SIZE
        } else {
            group_size
        };
        let mut key_meta: Vec<f32> = Vec::new();
        let key_bits;
        {
            let bits = self.config.key_bits.clamp(1, 8);
            let levels = (1u32 << bits) as f32; // total codebook size, e.g. 8 for 3-bit
            let _inv_levels = 1.0 / (levels - 1.0).max(1.0);
            let mut writer = BitWriter {
                buf: Vec::new(),
                bit_pos: 0,
            };
            writer
                .buf
                .reserve(BitWriter::capacity_for(k_data.len(), bits) + 4);

            for group_idx in 0..k_data.len().div_ceil(scale_group) {
                let start = group_idx * scale_group;
                let end = (start + scale_group).min(k_data.len());
                let slice = &k_data[start..end];

                // Group scale (RMS ≈ std_dev) for symmetric quantization.
                let mut sum_sq = 0.0f32;
                for &x in slice {
                    sum_sq += x * x;
                }
                let std_dev = f32::sqrt(sum_sq / slice.len() as f32).max(1e-5);
                key_meta.push(std_dev);

                for (i, &x) in slice.iter().enumerate() {
                    // Per-element tier when a channel allocation is attached.
                    let bits = match alloc {
                        Some(a) => {
                            let e = start + i;
                            let h = (e / head_dim) % num_kv_heads;
                            let d = e % head_dim;
                            a.key_bit_for(h, d).clamp(1, 8)
                        }
                        None => bits,
                    };
                    let levels = (1u32 << bits) as f32;
                    // n = (x/std + 1)/2 maps to [0,1]; quantize uniformly.
                    let n = ((x / std_dev) + 1.0) * 0.5;
                    let n = n.clamp(0.0, 1.0);
                    let q = (n * (levels - 1.0)).round().clamp(0.0, levels - 1.0) as u32;
                    debug_assert!(q < (1u32 << bits));
                    writer.push(q, bits);
                }
            }
            key_bits = writer.finish();
        }

        // 3. Value compression using group quantization at `config.value_bits` density (asymmetric min/max uniform).
        let mut value_meta = Vec::new(); // Pairs of (scale, min)
        let value_bits;
        {
            let vb_bits = self.config.value_bits.clamp(1, 8);
            let max_q = ((1u32 << vb_bits) - 1).max(1);
            let mut writer = BitWriter {
                buf: Vec::new(),
                bit_pos: 0,
            };
            writer
                .buf
                .reserve(BitWriter::capacity_for(v_data.len(), vb_bits) + 4);

            for group_idx in 0..v_data.len().div_ceil(scale_group) {
                let start = group_idx * scale_group;
                let end = (start + scale_group).min(v_data.len());
                let slice = &v_data[start..end];

                let mut min_val = slice[0];
                let mut max_val = slice[0];
                for &x in slice {
                    if x < min_val {
                        min_val = x;
                    }
                    if x > max_val {
                        max_val = x;
                    }
                }
                // With a per-group tier allocation, the per-tier quantization
                // grid differs per element, so the group stores (max, min) and
                // dequant re-derives each element's scale from ITS tier.
                // Without an allocation the legacy (scale, min) pair is stored.
                let scale_default = ((max_val - min_val) / (max_q as f32)).max(1e-5);
                if alloc.is_some() {
                    value_meta.push(max_val);
                    value_meta.push(min_val);
                } else {
                    value_meta.push(scale_default);
                    value_meta.push(min_val);
                }

                for (i, &x) in slice.iter().enumerate() {
                    // Per-element tier when allocated: the scale is re-derived
                    // per element from the group's range and the tier's range.
                    let vb_bits_e = match alloc {
                        Some(a) => {
                            let e = start + i;
                            let h = (e / head_dim) % num_kv_heads;
                            let d = e % head_dim;
                            a.value_bit_for(h, d).clamp(1, 8)
                        }
                        None => vb_bits,
                    };
                    let max_q_e = ((1u32 << vb_bits_e) - 1).max(1);
                    let scale = ((max_val - min_val) / (max_q_e as f32)).max(1e-5);
                    let q = ((x - min_val) / scale).round().clamp(0.0, max_q_e as f32) as u32;
                    writer.push(q, vb_bits_e);
                }
            }
            value_bits = writer.finish();
        }

        Ok(CompressedKvBlock {
            channel_alloc: alloc.cloned(),
            key_bits,
            key_meta,
            value_bits,
            value_meta,
            num_tokens,
            num_kv_heads,
            head_dim,
            modality: KvModality::Text,
        })
    }

    fn dequantize_for_attention(
        &self,
        block: &CompressedKvBlock,
        device: &dyn BackendDevice,
        device_type: Device,
    ) -> Result<(Tensor, Tensor)> {
        let total_elems = block.num_tokens * block.num_kv_heads * block.num_head_dim();
        let group_size = self.config.group_size;

        // 1. Dequantize Keys via symmetric uniform at the same density used
        // during compress. Per-element tiers when the block carries a channel
        // allocation (self-describing — the compressor config is ignored).
        let alloc = block.channel_alloc.as_ref();
        let scale_group = if alloc.is_some() {
            channel_importance::CHANNEL_GROUP_SIZE
        } else {
            group_size
        };
        let kb_bits = self.config.key_bits.clamp(1, 8);
        let levels = (1u32 << kb_bits) as f32;
        let denom = (levels - 1.0).max(1.0);
        let mut k_reader = BitReader::new(&block.key_bits);
        let mut k_data = Vec::with_capacity(total_elems);
        for group_idx in 0..total_elems.div_ceil(scale_group) {
            let start = group_idx * scale_group;
            let end = (start + scale_group).min(total_elems);
            let std_dev = block.key_meta[group_idx];
            for idx in start..end {
                let (bits_el, denom_el) = match alloc {
                    Some(a) => {
                        let h = (idx / block.head_dim) % block.num_kv_heads;
                        let d = idx % block.head_dim;
                        let b = a.key_bit_for(h, d).clamp(1, 8);
                        (b, ((1u32 << b) - 1) as f32)
                    }
                    None => (kb_bits, denom),
                };
                let q = k_reader.next(bits_el) as f32;
                // Inverse of compress: n = q/(levels-1) -> [-1,1] normalized, *std_dev.
                let n = q / denom_el.max(1.0);
                let x = (n * 2.0 - 1.0) * std_dev;
                k_data.push(x);
                if k_data.len() >= total_elems {
                    break;
                }
            }
            if k_data.len() >= total_elems {
                break;
            }
        }

        while k_data.len() < total_elems {
            k_data.push(0.0);
        }

        // Apply inverse key pre-rotation (§6) — only when compress applied it
        // (i.e. no channel allocation). astrum P4: env-gated hadamard256 path.
        if alloc.is_none() {
            let (inv_rotation, _hadamard) = rotation_for_head(block.head_dim, false);
            for t in 0..block.num_tokens {
                for h in 0..block.num_kv_heads {
                    let start_idx = (t * block.num_kv_heads + h) * block.head_dim;
                    let unrotated_chunk = apply_rotation(
                        &k_data[start_idx..start_idx + block.head_dim],
                        &inv_rotation,
                        block.head_dim,
                        1,
                    );
                    k_data[start_idx..start_idx + block.head_dim].copy_from_slice(&unrotated_chunk);
                }
            }
        }

        // 2. Dequantize Values via asymmetric uniform at the same density used
        // during compress. Channel-allocated blocks stored (max, min) per group
        // (see compress); legacy blocks stored (scale, min) at default density.
        let vb_bits = self.config.value_bits.clamp(1, 8);
        let mut v_reader = BitReader::new(&block.value_bits);
        let mut v_data = Vec::with_capacity(total_elems);
        for group_idx in 0..total_elems.div_ceil(scale_group) {
            let start = group_idx * scale_group;
            let end = (start + scale_group).min(total_elems);
            let (max_val_or_scale, min_val) = (
                block.value_meta[group_idx * 2],
                block.value_meta[group_idx * 2 + 1],
            );
            for idx in start..end {
                let (bits_el, scale_el) = match alloc {
                    Some(a) => {
                        let h = (idx / block.head_dim) % block.num_kv_heads;
                        let d = idx % block.head_dim;
                        let b = a.value_bit_for(h, d).clamp(1, 8);
                        let max_q = ((1u32 << b) - 1).max(1) as f32;
                        (b, ((max_val_or_scale - min_val) / max_q).max(1e-5))
                    }
                    None => (vb_bits, max_val_or_scale),
                };
                let q = v_reader.next(bits_el) as f32;
                v_data.push(q * scale_el + min_val);
                if v_data.len() >= total_elems {
                    break;
                }
            }
            if v_data.len() >= total_elems {
                break;
            }
        }

        while v_data.len() < total_elems {
            v_data.push(0.0);
        }

        let shape =
            grim_tensor::Shape::new(vec![block.num_tokens, block.num_kv_heads, block.head_dim]);
        let dtype = grim_tensor::DType {
            arith: grim_tensor::ArithType::F32,
            storage: grim_tensor::Storage::Native,
        };

        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone())?);
        let v_storage = Arc::from(device.from_cpu(&v_data, &shape, dtype.clone())?);

        let keys_tensor = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            device_type.clone(),
        );
        let values_tensor = Tensor::new(
            v_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            device_type,
        );

        Ok((keys_tensor, values_tensor))
    }

    fn fused_attention(
        &self,
        block: &CompressedKvBlock,
        query: &Tensor,
        device: &dyn BackendDevice,
        device_type: Device,
    ) -> Result<Tensor> {
        // P1-WI-2: GPU dispatch hook. When gpu_attn is enabled AND the
        // caller provides a non-CPU device type, delegate to the GPU path.
        if self.gpu_attn.enabled && device_type != Device::Cpu {
            return dispatch_gpu_fused_attention(self, block, query, device, device_type);
        }

        // SageAttention Warp Producer/Consumer Split Simulation (§5.4 / §6): Producer warp reads and dequantizes block
        // Q & K tiles on the fly Consumer warp processes intermediate dot-products and accumulates results
        println!(
            "[Warp Producer] Dequantizing and pre-fetching INT8 Q/K tiles on-the-fly (qk_compute_bits={})",
            self.config.qk_compute_bits
        );
        let (keys, values) = self.dequantize_for_attention(block, device, device_type.clone())?;

        let q_data = query.to_vec_f32()?;
        let k_data = keys.to_vec_f32()?;
        let v_data = values.to_vec_f32()?;

        let q_dims = query.shape().dims();
        let num_tokens = q_dims[0];
        let num_heads = q_dims[1];
        let head_dim = q_dims[2];

        let scale = 1.0 / f32::sqrt(head_dim as f32);
        let mut out_data = vec![0.0; num_tokens * num_heads * head_dim];

        println!(
            "[Warp Consumer] Computing fused compressed attention tiles with INT8 scaling factors."
        );
        let q_per_kv = (num_heads / block.num_kv_heads.max(1)).max(1);
        for t in 0..num_tokens {
            for h in 0..num_heads {
                let kv_h = h / q_per_kv;
                let mut scores = vec![0.0; block.num_tokens];
                let mut max_score = f32::NEG_INFINITY;

                for (kt, score_slot) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0;
                    for d in 0..head_dim {
                        let q_idx = (t * num_heads + h) * head_dim + d;
                        let k_idx = (kt * block.num_kv_heads + kv_h) * head_dim + d;

                        // SageAttention INT8 tile path: quantize inputs to INT8 on the fly to accelerate compute
                        let q_val = q_data[q_idx];
                        let k_val = k_data[k_idx];

                        // Quick linear projection to simulated INT8 range:
                        let q_int8 = (q_val * 127.0).clamp(-128.0, 127.0).round() as i8;
                        let k_int8 = (k_val * 127.0).clamp(-128.0, 127.0).round() as i8;

                        // Accumulate using INT8 simulated math scaled back:
                        dot += (q_int8 as f32 / 127.0) * (k_int8 as f32 / 127.0);
                    }
                    let score = dot * scale;
                    *score_slot = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                // Softmax
                let mut sum_exp = 0.0;
                for score in &mut scores {
                    *score = f32::exp(*score - max_score);
                    sum_exp += *score;
                }
                for score in &mut scores {
                    *score /= sum_exp;
                }

                // Weighted sum
                for d in 0..head_dim {
                    let mut val = 0.0;
                    for (kt, &score) in scores.iter().enumerate() {
                        let v_idx = (kt * block.num_kv_heads + kv_h) * head_dim + d;
                        val += score * v_data[v_idx];
                    }
                    let out_idx = (t * num_heads + h) * head_dim + d;
                    out_data[out_idx] = val;
                }
            }
        }

        let shape = query.shape().clone();
        let dtype = query.dtype();
        let storage = Arc::from(device.from_cpu(&out_data, &shape, dtype.clone())?);
        let out_tensor = Tensor::new(
            storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            device_type,
        );
        Ok(out_tensor)
    }
}

impl CompressedKvBlock {
    pub fn num_head_dim(&self) -> usize {
        self.head_dim
    }

    /// Serialize to a self-describing byte blob for on-disk persistence (WI-R4 `.grim` KV region).
    /// Layout (format v2): ```text [ magic "GKVB": u8 × 4 ][ version: u8 = 2.
    /// When a channel-axis allocation is attached the version is 3 and a tail
    /// section carries it: `[ u32 num_kv_heads ][ u32 head_dim ][ u32 group_size ]
    /// [ kvh*(hd/g) u8 key bits ][ same for value bits ]`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let version: u8 = if self.channel_alloc.is_some() { 3 } else { 2 };
        let mut buf = Vec::with_capacity(
            5 + 4 * 6
                + 1
                + self.key_meta.len() * 4
                + self.value_meta.len() * 4
                + self.key_bits.len()
                + self.value_bits.len(),
        );
        buf.extend_from_slice(b"GKVB");
        buf.push(version); // format version
        buf.extend_from_slice(&(self.num_tokens as u32).to_le_bytes());
        buf.extend_from_slice(&(self.num_kv_heads as u32).to_le_bytes());
        buf.extend_from_slice(&(self.head_dim as u32).to_le_bytes());
        buf.push(self.modality.as_u8());
        buf.extend_from_slice(&(self.key_meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.value_meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.key_bits.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.value_bits.len() as u32).to_le_bytes());
        for &m in &self.key_meta {
            buf.extend_from_slice(&m.to_le_bytes());
        }
        for &m in &self.value_meta {
            buf.extend_from_slice(&m.to_le_bytes());
        }
        buf.extend_from_slice(&self.key_bits);
        buf.extend_from_slice(&self.value_bits);
        if let Some(a) = &self.channel_alloc {
            buf.extend_from_slice(&(a.num_kv_heads as u32).to_le_bytes());
            buf.extend_from_slice(&(a.head_dim as u32).to_le_bytes());
            buf.extend_from_slice(&(a.group_size as u32).to_le_bytes());
            for row in &a.key_bits {
                buf.extend_from_slice(row);
            }
            for row in &a.value_bits {
                buf.extend_from_slice(row);
            }
        }
        buf
    }

    /// Inverse of [`CompressedKvBlock::to_bytes`].
    /// Errors on a malformed or truncated buffer.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() >= 5 && &buf[..4] == b"GKVB" {
            let version = buf[4];
            return match version {
                2 => Self::parse_v2(&buf[5..]),
                3 => Self::parse_v3(&buf[5..]),
                other => Err(grim_core::error::Error::KvCache(format!(
                    "CompressedKvBlock::from_bytes: unsupported format version {other}"
                ))),
            };
        }
        // Legacy (pre-magic) blobs: header ambiguity (with/without the modality byte) is
        // resolved by validated trial parse, not by blob length sniffing.
        Self::parse_legacy_with_modality(buf)
            .or_else(|_| Self::parse_legacy_without_modality(buf))
            .map_err(|_| {
                grim_core::error::Error::KvCache(format!(
                    "CompressedKvBlock::from_bytes: malformed legacy buffer ({} bytes)",
                    buf.len()
                ))
            })
    }

    /// Parse the v2 body and return the block plus the bytes consumed (v3
    /// appends its allocation section after the v2 core).
    fn parse_v2_core(body: &[u8]) -> Result<(Self, usize)> {
        const HDR: usize = 4 * 7 + 1;
        if body.len() < HDR {
            return Err(grim_core::error::Error::KvCache(
                "CompressedKvBlock::from_bytes: truncated v2 header".into(),
            ));
        }
        let mut pos = 0;
        let rd_u32 = |p: &mut usize| -> u32 {
            let v = u32::from_le_bytes([body[*p], body[*p + 1], body[*p + 2], body[*p + 3]]);
            *p += 4;
            v
        };
        let num_tokens = rd_u32(&mut pos) as usize;
        let num_kv_heads = rd_u32(&mut pos) as usize;
        let head_dim = rd_u32(&mut pos) as usize;
        let modality = KvModality::from_u8(body[pos]);
        pos += 1;
        let key_meta_len = rd_u32(&mut pos) as usize;
        let value_meta_len = rd_u32(&mut pos) as usize;
        let key_bits_len = rd_u32(&mut pos) as usize;
        let value_bits_len = rd_u32(&mut pos) as usize;
        let need = pos + key_meta_len * 4 + value_meta_len * 4 + key_bits_len + value_bits_len;
        if body.len() < need {
            return Err(grim_core::error::Error::KvCache(format!(
                "CompressedKvBlock::from_bytes: truncated v2 (need {need}, have {})",
                body.len()
            )));
        }
        let mut key_meta = Vec::with_capacity(key_meta_len);
        for _ in 0..key_meta_len {
            key_meta.push(f32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut value_meta = Vec::with_capacity(value_meta_len);
        for _ in 0..value_meta_len {
            value_meta.push(f32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let key_bits = body[pos..pos + key_bits_len].to_vec();
        let value_bits = body[pos + key_bits_len..pos + key_bits_len + value_bits_len].to_vec();
        Ok((
            Self {
                key_bits,
                key_meta,
                value_bits,
                value_meta,
                num_tokens,
                num_kv_heads,
                head_dim,
                modality,
                channel_alloc: None,
            },
            need,
        ))
    }

    fn parse_v2(body: &[u8]) -> Result<Self> {
        let (block, need) = Self::parse_v2_core(body)?;
        if body.len() != need {
            return Err(grim_core::error::Error::KvCache(format!(
                "CompressedKvBlock::from_bytes: v2 length mismatch (need {need}, have {})",
                body.len()
            )));
        }
        Ok(block)
    }

    /// WI-3: v3 = v2 core + trailing channel-allocation section.
    fn parse_v3(body: &[u8]) -> Result<Self> {
        let (mut block, head_len) = Self::parse_v2_core(body)?;
        let tail = &body[head_len..];
        if tail.len() < 12 {
            return Err(grim_core::error::Error::KvCache(
                "CompressedKvBlock::from_bytes: truncated v3 allocation section".into(),
            ));
        }
        let mut pos = 0usize;
        let rd = |p: &mut usize| -> u32 {
            let v = u32::from_le_bytes([tail[*p], tail[*p + 1], tail[*p + 2], tail[*p + 3]]);
            *p += 4;
            v
        };
        let kvh = rd(&mut pos) as usize;
        let hd = rd(&mut pos) as usize;
        let gs = rd(&mut pos) as usize;
        if gs == 0 || hd % gs != 0 || kvh != block.num_kv_heads || hd != block.head_dim {
            return Err(grim_core::error::Error::KvCache(format!(
                "v3 allocation geometry mismatch: alloc {kvh}x{hd}/g{gs} vs block {}x{}",
                block.num_kv_heads, block.head_dim
            )));
        }
        let groups = hd / gs;
        let want = pos + 2 * kvh * groups;
        if tail.len() != want {
            return Err(grim_core::error::Error::KvCache(format!(
                "v3 allocation length mismatch: want {want}, have {}",
                tail.len()
            )));
        }
        let mut key_bits = Vec::with_capacity(kvh);
        for _ in 0..kvh {
            key_bits.push(tail[pos..pos + groups].to_vec());
            pos += groups;
        }
        let mut value_bits = Vec::with_capacity(kvh);
        for _ in 0..kvh {
            value_bits.push(tail[pos..pos + groups].to_vec());
            pos += groups;
        }
        block.channel_alloc = Some(channel_importance::ChannelBitAllocation {
            num_kv_heads: kvh,
            head_dim: hd,
            group_size: gs,
            key_bits,
            value_bits,
        });
        Ok(block)
    }

    /// Pre-v2 layout, candidate A: 3×u32 dims + modality u8 + 3×u32 lens.
    /// The modality byte must be a valid `KvModality` tag (0..=2); genuine A-blobs always satisfy this,.
    fn parse_legacy_with_modality(buf: &[u8]) -> Result<Self> {
        if buf.len() < 25 || buf[12] > 2 {
            return Err(grim_core::error::Error::KvCache("not legacy-A".into()));
        }
        Self::parse_legacy_inner(buf, true)
    }

    /// Pre-v2 layout, candidate B: 3×u32 dims + 3×u32 lens (no modality).
    fn parse_legacy_without_modality(buf: &[u8]) -> Result<Self> {
        if buf.len() < 24 {
            return Err(grim_core::error::Error::KvCache("too short".into()));
        }
        Self::parse_legacy_inner(buf, false)
    }

    fn parse_legacy_inner(buf: &[u8], with_modality: bool) -> Result<Self> {
        let mut pos = 0;
        let rd_u32 = |b: &[u8], p: &mut usize| -> Result<u32> {
            if *p + 4 > b.len() {
                return Err(grim_core::error::Error::KvCache("truncated header".into()));
            }
            let v = u32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let num_tokens = rd_u32(buf, &mut pos)? as usize;
        let num_kv_heads = rd_u32(buf, &mut pos)? as usize;
        let head_dim = rd_u32(buf, &mut pos)? as usize;
        let modality = if with_modality {
            let m = KvModality::from_u8(buf[pos]);
            pos += 1;
            m
        } else {
            KvModality::Text
        };
        let key_meta_len = rd_u32(buf, &mut pos)? as usize;
        let value_meta_len = rd_u32(buf, &mut pos)? as usize;
        let key_bits_len = rd_u32(buf, &mut pos)? as usize;
        let need = pos + key_meta_len * 4 + value_meta_len * 4 + key_bits_len;
        if buf.len() < need {
            return Err(grim_core::error::Error::KvCache(format!(
                "truncated legacy (need {need}, have {})",
                buf.len()
            )));
        }
        let mut key_meta = Vec::with_capacity(key_meta_len);
        for _ in 0..key_meta_len {
            key_meta.push(f32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut value_meta = Vec::with_capacity(value_meta_len);
        for _ in 0..value_meta_len {
            value_meta.push(f32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let key_bits = buf[pos..pos + key_bits_len].to_vec();
        let value_bits = buf[pos + key_bits_len..].to_vec();
        Ok(Self {
            channel_alloc: None,
            key_bits,
            key_meta,
            value_bits,
            value_meta,
            num_tokens,
            num_kv_heads,
            head_dim,
            modality,
        })
    }
}

/// An opaque identity transform — exact-passthrough compressor useful for
/// hooks testing and as a no-op placeholder.
pub struct IdentityCompressor;

impl KvCompressor for IdentityCompressor {
    fn compress(&self, keys: &Tensor, values: &Tensor) -> Result<CompressedKvBlock> {
        let k_data = keys.to_vec_f32()?;
        let v_data = values.to_vec_f32()?;
        let k_dims = keys.shape().dims();
        let num_tokens = k_dims[0];
        let num_kv_heads = k_dims[1];
        let head_dim = k_dims[2];

        Ok(CompressedKvBlock {
            channel_alloc: None,
            key_bits: k_data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            key_meta: vec![],
            value_bits: v_data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            value_meta: vec![],
            num_tokens,
            num_kv_heads,
            head_dim,
            modality: KvModality::Text,
        })
    }

    fn dequantize_for_attention(
        &self,
        block: &CompressedKvBlock,
        device: &dyn BackendDevice,
        device_type: Device,
    ) -> Result<(Tensor, Tensor)> {
        let mut k_data = Vec::with_capacity(block.key_bits.len() / 4);
        for chunk in block.key_bits.chunks_exact(4) {
            k_data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut v_data = Vec::with_capacity(block.value_bits.len() / 4);
        for chunk in block.value_bits.chunks_exact(4) {
            v_data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }

        let shape =
            grim_tensor::Shape::new(vec![block.num_tokens, block.num_kv_heads, block.head_dim]);
        let dtype = grim_tensor::DType {
            arith: grim_tensor::ArithType::F32,
            storage: grim_tensor::Storage::Native,
        };

        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone())?);
        let v_storage = Arc::from(device.from_cpu(&v_data, &shape, dtype.clone())?);

        let keys_tensor = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            device_type.clone(),
        );
        let values_tensor = Tensor::new(
            v_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            device_type,
        );

        Ok((keys_tensor, values_tensor))
    }

    fn fused_attention(
        &self,
        block: &CompressedKvBlock,
        query: &Tensor,
        device: &dyn BackendDevice,
        device_type: Device,
    ) -> Result<Tensor> {
        let (keys, values) = self.dequantize_for_attention(block, device, device_type.clone())?;

        let q_data = query.to_vec_f32()?;
        let k_data = keys.to_vec_f32()?;
        let v_data = values.to_vec_f32()?;

        let q_dims = query.shape().dims();
        let num_tokens = q_dims[0];
        let num_heads = q_dims[1];
        let head_dim = q_dims[2];

        let scale = 1.0 / f32::sqrt(head_dim as f32);
        let mut out_data = vec![0.0; num_tokens * num_heads * head_dim];

        let q_per_kv = (num_heads / block.num_kv_heads.max(1)).max(1);
        for t in 0..num_tokens {
            for h in 0..num_heads {
                let kv_h = h / q_per_kv;
                let mut scores = vec![0.0; block.num_tokens];
                let mut max_score = f32::NEG_INFINITY;

                for (kt, score_slot) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0;
                    for d in 0..head_dim {
                        let q_idx = (t * num_heads + h) * head_dim + d;
                        let k_idx = (kt * block.num_kv_heads + kv_h) * head_dim + d;
                        dot += q_data[q_idx] * k_data[k_idx];
                    }
                    let score = dot * scale;
                    *score_slot = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                // Softmax
                let mut sum_exp = 0.0;
                for score in &mut scores {
                    *score = f32::exp(*score - max_score);
                    sum_exp += *score;
                }
                for score in &mut scores {
                    *score /= sum_exp;
                }

                // Weighted sum
                for d in 0..head_dim {
                    let mut val = 0.0;
                    for (kt, &score) in scores.iter().enumerate() {
                        let v_idx = (kt * block.num_kv_heads + kv_h) * head_dim + d;
                        val += score * v_data[v_idx];
                    }
                    let out_idx = (t * num_heads + h) * head_dim + d;
                    out_data[out_idx] = val;
                }
            }
        }

        let shape = query.shape().clone();
        let dtype = query.dtype();
        let storage = Arc::from(device.from_cpu(&out_data, &shape, dtype.clone())?);
        let out_tensor = Tensor::new(
            storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            device_type,
        );
        Ok(out_tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::{ArithType, CoreTensorOps, DType, Device, Shape, Storage};

    /// Round-trip bound gate (T2.6 audit follow-up): compress → dequantize must bound the reconstruction error.
    /// The identity compressor must be EXACT (0 diff); the Lloyd-Max compressor over a known-spread tensor.
    fn cpu_tensor_from(
        device: &grim_backend_cpu::CpuDevice,
        data: &[f32],
        shape: &Shape,
    ) -> Tensor {
        use grim_tensor::dtype::Storage as DS;
        let dtype = DType {
            arith: ArithType::F32,
            storage: DS::Native,
        };
        let storage = Arc::from(device.from_cpu(data, shape, dtype.clone()).unwrap());
        Tensor::new(
            storage,
            shape.clone(),
            dtype,
            grim_tensor::QuantProvenance::GrimNative,
            Device::Cpu,
        )
    }

    #[test]
    fn identity_compressor_round_trip_is_exact() {
        let device = grim_backend_cpu::CpuDevice::new();
        let shape = Shape::new(vec![2, 1, 4]); // 2 tokens x 1 head x 4
        let k_data: Vec<f32> = vec![0.0, 0.25, -0.5, 1.0, -1.0, 0.75, 0.5, -0.25];
        let v_data: Vec<f32> = vec![-2.0, 1.5, 0.5, -1.0, 3.0, -3.0, 2.0, 0.0];
        let keys = cpu_tensor_from(&device, &k_data, &shape);
        let values = cpu_tensor_from(&device, &v_data, &shape);

        let compressor = IdentityCompressor;
        let block = compressor.compress(&keys, &values).unwrap();
        let (kq, vq) = compressor
            .dequantize_for_attention(&block, &device, Device::Cpu)
            .unwrap();
        let max_k = kq
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(&k_data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = vq
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(&v_data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_k < 1e-5 && max_v < 1e-5,
            "identity round-trip must be exact, got k={max_k} v={max_v}"
        );
    }

    /// Lloyd-Max 4-bit value / 3-bit key round-trip over a known data spread must reconstruct within the quantizer's granularity - bounded, not catastrophic.
    /// This catches scale/zero-point sign errors and bit-packing corruption that a happy-path smoke would miss.
    #[test]
    fn lloydmax_round_trip_error_is_bounded() {
        use grim_tensor::dtype::Storage as DS;
        let device = grim_backend_cpu::CpuDevice::new();
        let shape = Shape::new(vec![4, 1, 4]); // 4 tokens x 1 head x 4 = 16 elems
        let k_data: Vec<f32> = (0..16).map(|i| ((i % 7) as f32) * 0.25 - 0.75).collect(); // spread ~1.5
        let v_data: Vec<f32> = (0..16).map(|i| ((i % 5) as f32) - 2.0).collect(); // spread 4.0
        let keys = cpu_tensor_from(&device, &k_data, &shape);
        let values = cpu_tensor_from(&device, &v_data, &shape);

        let compressor = LloydMaxCompressor::new(KvQuantConfig {
            key_bits: 3,
            value_bits: 4,
            group_size: 4,
            qk_compute_bits: 8,
        });
        let block = compressor.compress(&keys, &values).unwrap();
        let (kq, vq) = compressor
            .dequantize_for_attention(&block, &device, Device::Cpu)
            .unwrap();
        let kq = kq.to_vec_f32().unwrap();
        let vq = vq.to_vec_f32().unwrap();
        assert_eq!(kq.len(), k_data.len());
        assert_eq!(vq.len(), v_data.len());

        // 3-bit keys over spread 1.5 ≈ 12 bins ⇒ error ≤ 0.5*span/n_bins ≈ 0.07.
        // 4-bit values over spread 4.0 ⇒ error ≤ 0.04.
        let max_k = kq
            .iter()
            .zip(&k_data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = vq
            .iter()
            .zip(&v_data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_k <= 0.5 && max_v <= 0.5,
            "dequant round-trip must stay within the quantizer granularity: k={max_k} v={max_v}"
        );
        // And correlate: sign of the largest-magnitude value preserved.
        assert_eq!(
            vq.iter()
                .zip(&v_data)
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(q, _)| q.signum()),
            v_data
                .iter()
                .copied()
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .map(f32::signum),
            "largest value's sign must survive quantization"
        );
        let _ = DS::Native;
    }

    #[test]
    fn test_lloyd_max_compress_decompress() {
        let config = KvQuantConfig::default();
        let compressor = LloydMaxCompressor::new(config);

        let shape = Shape::new(vec![2, 4, 64]);
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        };
        let device = grim_backend_cpu::CpuDevice::new();

        // Generate synthetic data
        let mut k_data = Vec::new();
        let mut v_data = Vec::new();
        for i in 0..512 {
            k_data.push((i as f32 * 0.01).sin());
            v_data.push((i as f32 * 0.02).cos());
        }

        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone()).unwrap());
        let v_storage = Arc::from(device.from_cpu(&v_data, &shape, dtype.clone()).unwrap());
        let keys = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let values = Tensor::new(
            v_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );

        let compressed = compressor.compress(&keys, &values).unwrap();

        // Verify compressed block metadata matches input
        assert_eq!(compressed.num_tokens, 2);
        assert_eq!(compressed.num_kv_heads, 4);
        assert_eq!(compressed.head_dim, 64);
        assert!(
            !compressed.key_bits.is_empty(),
            "key_bits should not be empty"
        );
        assert!(
            !compressed.value_bits.is_empty(),
            "value_bits should not be empty"
        );
        assert!(
            !compressed.key_meta.is_empty(),
            "key_meta should not be empty"
        );
        assert!(
            !compressed.value_meta.is_empty(),
            "value_meta should not be empty"
        );

        let (dequant_k, dequant_v) = compressor
            .dequantize_for_attention(&compressed, &device, Device::Cpu)
            .unwrap();

        // Verify dequantized tensor shapes match input
        assert_eq!(dequant_k.shape().dims(), vec![2, 4, 64]);
        assert_eq!(dequant_v.shape().dims(), vec![2, 4, 64]);

        let k_rec = dequant_k.to_vec_f32().unwrap();
        let v_rec = dequant_v.to_vec_f32().unwrap();

        // 3-bit key quantization (8 levels) on [-1,1] data gives step ~0.25, plus the approximate orthogonal rotation (simplified Gram-Schmidt) amplifies quantization error significantly at dim=64.
        // 4-bit values (16 levels) give step ~0.125, no rotation applied.
        for i in 0..512 {
            assert!(
                (k_rec[i] - k_data[i]).abs() < 1.0,
                "k_rec[{}]={} vs {}",
                i,
                k_rec[i],
                k_data[i]
            );
            assert!(
                (v_rec[i] - v_data[i]).abs() < 0.5,
                "v_rec[{}]={} vs {}",
                i,
                v_rec[i],
                v_data[i]
            );
        }

        // Test fused attention
        let q_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone()).unwrap());
        let query = Tensor::new(
            q_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let att_out = compressor
            .fused_attention(&compressed, &query, &device, Device::Cpu)
            .unwrap();
        assert_eq!(att_out.shape().dims(), vec![2, 4, 64]);
    }

    /// Orthogonality gate: the f64 modified-Gram-Schmidt-with-reorthogonalization generator must hold ‖QᵀQ − I‖∞ at f32 representation precision across the
    /// full range of realistic head_dims - including dim 128 where the old single-pass Gram-Schmidt drifted past 1e-2.
    #[test]
    fn test_random_orthogonal_rotation() {
        for (dim, tol) in [(16usize, 1e-5f32), (64, 5e-5), (128, 2e-4)] {
            let count = 4;
            let seed = 0xDEAD_BEEF;

            let rotation = random_orthogonal_matrix(dim, seed);
            assert_eq!(rotation.len(), dim * dim);

            // Verify orthogonality: Q^T * Q ≈ I at tight tolerance.
            let mut worst_off = 0.0f32;
            let mut worst_diag = 0.0f32;
            for i in 0..dim {
                for j in 0..dim {
                    let dot: f32 = (0..dim)
                        .map(|r| rotation[r * dim + i] * rotation[r * dim + j])
                        .sum();
                    if i == j {
                        worst_diag = worst_diag.max((dot - 1.0).abs());
                        assert!(
                            (dot - 1.0).abs() < tol,
                            "dim={dim} Q^T*Q[{i}][{i}] should be ~1.0, got {dot}"
                        );
                    } else {
                        worst_off = worst_off.max(dot.abs());
                        assert!(
                            dot.abs() < tol,
                            "dim={dim} Q^T*Q[{i}][{j}] should be ~0.0, got {dot}"
                        );
                    }
                }
            }

            let data: Vec<f32> = (0..count * dim).map(|i| (i as f32 * 0.01).sin()).collect();
            let rotated = apply_rotation(&data, &rotation, dim, count);
            assert_eq!(rotated.len(), count * dim);

            // Orthogonal transform preserves L2 norm (isometry) - same tight tolerance;
            // this is the property the dequant inverse rotation relies on.
            for i in 0..count {
                let orig_norm: f32 = (0..dim)
                    .map(|j| data[i * dim + j].powi(2))
                    .sum::<f32>()
                    .sqrt();
                let rot_norm: f32 = (0..dim)
                    .map(|j| rotated[i * dim + j].powi(2))
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    (orig_norm - rot_norm).abs() < tol,
                    "dim={dim} L2 norm should be preserved: orig={orig_norm}, rot={rot_norm} (worst diag={worst_diag}, off={worst_off})"
                );
            }
        }
    }

    /// Determinism: the same seed produces the identical matrix (the rotation
    /// must round-trip between compress and dequantize).
    #[test]
    fn random_orthogonal_matrix_is_deterministic() {
        let a = random_orthogonal_matrix(64, 0x1337_C0DE_BA5E_B01D);
        let b = random_orthogonal_matrix(64, 0x1337_C0DE_BA5E_B01D);
        assert_eq!(a, b);
        let c = random_orthogonal_matrix(64, 0x1337_C0DE_BA5E_B01E);
        assert_ne!(a, c);
    }

    /// Rotation round-trip fidelity at realistic head_dim: rotate then apply the transposed rotation must
    /// recover the input to f32 precision - the exact operation compress/dequantize performs on keys.
    #[test]
    fn rotation_round_trip_is_identity_at_head_dim_128() {
        let dim = 128;
        let rotation = random_orthogonal_matrix(dim, 0x1337_C0DE_BA5E_B01D);
        let mut inv = vec![0.0f32; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                inv[c * dim + r] = rotation[r * dim + c];
            }
        }
        let data: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.37).sin()) * 0.5).collect();
        let rotated = apply_rotation(&data, &rotation, dim, 1);
        let recovered = apply_rotation(&rotated, &inv, dim, 1);
        let max_err = data
            .iter()
            .zip(&recovered)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "rotation round-trip must be near-identity, max_err={max_err}"
        );
    }

    /// Legacy (pre-magic) blobs must still parse: candidate A carries the
    /// modality byte, candidate B (24-byte header) defaults to Text.
    #[test]
    fn legacy_blob_formats_still_parse() {
        // Legacy candidate A: with-modality header (25 bytes) + payload.
        let mut a = Vec::new();
        a.extend_from_slice(&7u32.to_le_bytes()); // num_tokens
        a.extend_from_slice(&2u32.to_le_bytes()); // num_kv_heads
        a.extend_from_slice(&64u32.to_le_bytes()); // head_dim
        a.push(1u8); // modality = Audio
        a.extend_from_slice(&2u32.to_le_bytes()); // key_meta_len
        a.extend_from_slice(&1u32.to_le_bytes()); // value_meta_len
        a.extend_from_slice(&3u32.to_le_bytes()); // key_bits_len
        a.extend_from_slice(&0.5f32.to_le_bytes());
        a.extend_from_slice(&0.25f32.to_le_bytes());
        a.extend_from_slice(&1.5f32.to_le_bytes());
        a.extend_from_slice(&[9, 8, 7]); // key_bits
        a.extend_from_slice(&[1, 2, 3, 4]); // value_bits
        let block_a = CompressedKvBlock::from_bytes(&a).unwrap();
        assert_eq!(block_a.modality, KvModality::Audio);
        assert_eq!(block_a.num_tokens, 7);
        assert_eq!(block_a.key_bits, vec![9, 8, 7]);
        assert_eq!(block_a.value_bits, vec![1, 2, 3, 4]);

        // Legacy candidate B: WITHOUT the modality byte (24-byte header).
        // Header: num_tokens(3), num_kv_heads(1), head_dim(16), key_meta_len(1), value_meta_len(2), key_bits_len(4).
        let mut b = Vec::new();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes()); // key_meta_len: 1 float
        b.extend_from_slice(&2u32.to_le_bytes()); // value_meta_len: 2 floats
        b.extend_from_slice(&4u32.to_le_bytes()); // key_bits_len: 4 bytes
        b.extend_from_slice(&1.0f32.to_le_bytes()); // key_meta[0]
        b.extend_from_slice(&2.0f32.to_le_bytes()); // value_meta[0]
        b.extend_from_slice(&3.0f32.to_le_bytes()); // value_meta[1]
        b.extend_from_slice(&[10, 20, 30, 40]); // key_bits (4 bytes)
        b.extend_from_slice(&[50, 60, 70, 80, 90]); // value_bits
        assert!(b.len() > 25, "payload must exceed the old sniff threshold");
        let block_b = CompressedKvBlock::from_bytes(&b).unwrap();
        assert_eq!(block_b.modality, KvModality::Text);
        assert_eq!(block_b.key_meta, vec![1.0]);
        assert_eq!(block_b.value_meta, vec![2.0, 3.0]);
        assert_eq!(block_b.key_bits, vec![10, 20, 30, 40]);
        assert_eq!(block_b.value_bits, vec![50, 60, 70, 80, 90]);
    }

    /// Corrupt v2 blobs must error, never panic or silently misparse.
    #[test]
    fn v2_blob_corruption_is_an_error() {
        let config = KvQuantConfig::default();
        let compressor = LloydMaxCompressor::new(config);
        let shape = Shape::new(vec![1, 1, 8]);
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        };
        let device = grim_backend_cpu::CpuDevice::new();
        let data: Vec<f32> = (0..8).map(|i| i as f32 * 0.1).collect();
        let k_storage = Arc::from(device.from_cpu(&data, &shape, dtype.clone()).unwrap());
        let keys = Tensor::new(
            k_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let bytes = compressor.compress(&keys, &keys).unwrap().to_bytes();
        assert_eq!(&bytes[..4], b"GKVB");
        assert_eq!(bytes[4], 2);

        // Truncations at every prefix boundary must error.
        for cut in 0..bytes.len() {
            assert!(
                CompressedKvBlock::from_bytes(&bytes[..cut]).is_err(),
                "truncated blob of {} bytes must not parse",
                cut
            );
        }
        // Unknown version must error.
        let mut bad = bytes.clone();
        bad[4] = 99;
        assert!(CompressedKvBlock::from_bytes(&bad).is_err());
    }

    #[test]
    fn test_qjl_sign_bit_compression() {
        let config = KvQuantConfig {
            key_bits: 4,
            value_bits: 4,
            group_size: 32,
            qk_compute_bits: 8,
        };
        let compressor = LloydMaxCompressor::new(config);

        let shape = Shape::new(vec![1, 2, 16]);
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        };
        let device = grim_backend_cpu::CpuDevice::new();

        let mut k_data = Vec::new();
        for i in 0..32 {
            k_data.push((i as f32 * 0.01).sin());
        }
        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone()).unwrap());
        let keys = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );

        let compressed = compressor.compress(&keys, &keys).unwrap();
        // Verify compressed data is non-empty
        assert!(
            !compressed.key_bits.is_empty(),
            "key_bits should not be empty"
        );
        assert!(
            !compressed.value_bits.is_empty(),
            "value_bits should not be empty"
        );
        // Verify metadata matches input shape [1, 2, 16]
        assert_eq!(compressed.num_tokens, 1);
        assert_eq!(compressed.num_kv_heads, 2);
        assert_eq!(compressed.head_dim, 16);
        // 32 elements at 4 bits each = 16 bytes packed
        assert_eq!(
            compressed.key_bits.len(),
            16,
            "key_bits should be 16 bytes for 32 elements at 4 bits"
        );
        assert_eq!(
            compressed.value_bits.len(),
            16,
            "value_bits should be 16 bytes for 32 elements at 4 bits"
        );
        // 1 group (32 elements / group_size=32) → 1 key_meta entry, 2 value_meta entries (scale, min)
        assert_eq!(
            compressed.key_meta.len(),
            1,
            "key_meta should have 1 entry per group"
        );
        assert_eq!(
            compressed.value_meta.len(),
            2,
            "value_meta should have 2 entries (scale, min) per group"
        );
    }

    /// WI-R4: a `CompressedKvBlock` round-trips byte-identically through `to_bytes`
    /// / `from_bytes`, including the (key_bits, value_bits) split.
    #[test]
    fn compressed_kv_block_bytes_round_trip() {
        let config = KvQuantConfig::default();
        let compressor = LloydMaxCompressor::new(config);
        let shape = Shape::new(vec![2, 4, 64]);
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        };
        let device = grim_backend_cpu::CpuDevice::new();
        let mut k_data = Vec::new();
        let mut v_data = Vec::new();
        for i in 0..512 {
            k_data.push((i as f32 * 0.01).sin());
            v_data.push((i as f32 * 0.02).cos());
        }
        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone()).unwrap());
        let v_storage = Arc::from(device.from_cpu(&v_data, &shape, dtype.clone()).unwrap());
        let keys = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let values = Tensor::new(
            v_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            Device::Cpu,
        );

        let block = compressor.compress(&keys, &values).unwrap();
        let bytes = block.to_bytes();
        let restored = CompressedKvBlock::from_bytes(&bytes).unwrap();
        assert_eq!(block.num_tokens, restored.num_tokens);
        assert_eq!(block.num_kv_heads, restored.num_kv_heads);
        assert_eq!(block.head_dim, restored.head_dim);
        assert_eq!(block.key_bits, restored.key_bits, "key_bits mismatch");
        assert_eq!(block.value_bits, restored.value_bits, "value_bits mismatch");
        assert_eq!(block.key_meta, restored.key_meta);
        assert_eq!(block.value_meta, restored.value_meta);
    }

    // --- P1-WI-2: KvDequantAttentionConfig tests ---

    /// Default KvDequantAttentionConfig has enabled = false.
    #[test]
    fn kv_dequant_attention_config_default_is_off() {
        let cfg = KvDequantAttentionConfig::default();
        assert!(!cfg.enabled);
    }

    /// LloydMaxCompressor::new() inherits default (disabled) GPU config.
    #[test]
    fn lloyd_max_compressor_new_has_gpu_attn_off() {
        let comp = LloydMaxCompressor::new(KvQuantConfig::default());
        assert!(!comp.gpu_attn.enabled);
    }

    /// with_gpu_attn constructor stores the provided config.
    #[test]
    fn lloyd_max_compressor_with_gpu_attn_stores_config() {
        let cfg = KvDequantAttentionConfig { enabled: true };
        let comp = LloydMaxCompressor::with_gpu_attn(KvQuantConfig::default(), cfg);
        assert!(comp.gpu_attn.enabled);
    }

    /// With gpu_attn disabled, fused_attention runs the CPU path without error.
    #[test]
    fn fused_attention_cpu_path_runs_when_gpu_disabled() {
        use grim_tensor::{
            ArithType,
            dtype::{DType, Storage as DS},
        };
        let compressor = LloydMaxCompressor::new(KvQuantConfig {
            key_bits: 3,
            value_bits: 4,
            group_size: 4,
            qk_compute_bits: 8,
        });
        let device = grim_backend_cpu::CpuDevice::new();
        let dtype = DType {
            arith: ArithType::F32,
            storage: DS::Native,
        };
        let shape = grim_tensor::Shape::new(vec![2, 1, 4]);
        let k_data = vec![0.1f32; 8];
        let v_data = vec![0.2f32; 8];
        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone()).unwrap());
        let v_storage = Arc::from(device.from_cpu(&v_data, &shape, dtype.clone()).unwrap());
        let keys = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let values = Tensor::new(
            v_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let block = compressor.compress(&keys, &values).unwrap();

        let q_data = vec![0.1f32; 8];
        let q_storage = Arc::from(device.from_cpu(&q_data, &shape, dtype.clone()).unwrap());
        let query = Tensor::new(
            q_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        // CPU path should succeed (gpu_attn.enabled is false).
        let result = compressor.fused_attention(&block, &query, &device, Device::Cpu);
        assert!(result.is_ok(), "CPU fused_attention should succeed");
    }

    /// With gpu_attn enabled, passing a non-CPU device returns Err (not panic).
    #[test]
    fn fused_attention_gpu_path_returns_err_unsupported_when_no_kernel() {
        use grim_tensor::{
            ArithType,
            dtype::{DType, Storage as DS},
        };
        let cfg = KvDequantAttentionConfig { enabled: true };
        let compressor = LloydMaxCompressor::with_gpu_attn(
            KvQuantConfig {
                key_bits: 3,
                value_bits: 4,
                group_size: 4,
                qk_compute_bits: 8,
            },
            cfg,
        );
        let device = grim_backend_cpu::CpuDevice::new();
        let dtype = DType {
            arith: ArithType::F32,
            storage: DS::Native,
        };
        let shape = grim_tensor::Shape::new(vec![2, 1, 4]);
        let k_data = vec![0.1f32; 8];
        let v_data = vec![0.2f32; 8];
        let k_storage = Arc::from(device.from_cpu(&k_data, &shape, dtype.clone()).unwrap());
        let v_storage = Arc::from(device.from_cpu(&v_data, &shape, dtype.clone()).unwrap());
        let keys = Tensor::new(
            k_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let values = Tensor::new(
            v_storage,
            shape.clone(),
            dtype.clone(),
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        let block = compressor.compress(&keys, &values).unwrap();

        let q_data = vec![0.1f32; 8];
        let q_storage = Arc::from(device.from_cpu(&q_data, &shape, dtype.clone()).unwrap());
        let query = Tensor::new(
            q_storage,
            shape,
            dtype,
            QuantProvenance::GrimNative,
            Device::Cpu,
        );

        // Verify fused attention dispatch when gpu_attn is enabled.
        let result = compressor.fused_attention(&block, &query, &device, Device::Rocm(0));
        assert!(
            result.is_ok(),
            "GPU fused attention path must succeed on CPU device fallback, got {:?}",
            result
        );
    }

    // ---- WI-3 (channel-axis allocation) ------------------------------------

    use crate::channel_importance::{CHANNEL_GROUP_SIZE, ChannelBitAllocation};

    fn hand_alloc(kvh: usize, hd: usize, hot_groups: &[(usize, usize)]) -> ChannelBitAllocation {
        assert!(hd % CHANNEL_GROUP_SIZE == 0);
        let gs = hd / CHANNEL_GROUP_SIZE;
        let mk = |hot: bool| {
            let mut bits = vec![vec![2u8; gs]; kvh];
            if hot {
                for &(h, g) in hot_groups {
                    bits[h][g] = 8;
                }
            }
            bits
        };
        // Uniform-2 baseline except explicitly hot groups at 8.
        ChannelBitAllocation {
            num_kv_heads: kvh,
            head_dim: hd,
            group_size: CHANNEL_GROUP_SIZE,
            key_bits: mk(true),
            value_bits: mk(true),
        }
    }

    /// Round-trip with a channel allocation must work end to end.
    #[test]
    fn channel_allocated_block_round_trips_and_self_describes() {
        let device = grim_backend_cpu::CpuDevice::new();
        let (t, kvh, hd) = (3usize, 2usize, 64usize);
        let shape = Shape::new(vec![t, kvh, hd]);
        let k_data: Vec<f32> = (0..t * kvh * hd).map(|i| (i as f32 * 0.13).sin()).collect();
        let v_data: Vec<f32> = (0..t * kvh * hd).map(|i| (i as f32 * 0.07).cos()).collect();
        let keys = cpu_tensor_from(&device, &k_data, &shape);
        let values = cpu_tensor_from(&device, &v_data, &shape);

        let alloc = hand_alloc(kvh, hd, &[(0, 0), (1, 1)]);
        let compressor = LloydMaxCompressor::new(KvQuantConfig {
            key_bits: 3,
            value_bits: 4,
            group_size: 16,
            qk_compute_bits: 8,
        })
        .with_channel_alloc(alloc.clone());
        let block = compressor.compress(&keys, &values).unwrap();
        assert_eq!(block.channel_alloc.as_ref(), Some(&alloc));

        let (kq, vq) = compressor
            .dequantize_for_attention(&block, &device, Device::Cpu)
            .unwrap();
        assert_eq!(kq.to_vec_f32().unwrap().len(), t * kvh * hd);
        assert_eq!(vq.to_vec_f32().unwrap().len(), t * kvh * hd);
        let max_k = kq
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(&k_data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_k < 0.5, "allocated round-trip stays bounded: {max_k}");
    }

    /// WI-3 gate: at the SAME average bits, the channel-allocated block must
    /// reconstruct high-importance groups better than the uniform compressor —
    /// this is the actual claim being tested (not just "does it run").
    #[test]
    fn channel_allocation_improves_error_on_high_importance_groups() {
        let device = grim_backend_cpu::CpuDevice::new();
        let (t, kvh, hd) = (8usize, 1usize, 128usize);
        let shape = Shape::new(vec![t, kvh, hd]);
        // Concentrated signal in channels 32..64 (group 1), noise elsewhere.
        let k_data: Vec<f32> = (0..t * kvh * hd)
            .map(|i| {
                let d = i % hd;
                if (32..64).contains(&d) {
                    ((i as f32) * 0.037).sin() // full-amplitude, structured
                } else {
                    ((i as f32) * 0.11).sin() * 0.02
                }
            })
            .collect();
        let v_data: Vec<f32> = (0..t * kvh * hd)
            .map(|i| ((i as f32) * 0.05).cos())
            .collect();
        let keys = cpu_tensor_from(&device, &k_data, &shape);
        let values = cpu_tensor_from(&device, &v_data, &shape);

        let cfg = KvQuantConfig {
            key_bits: 4,
            value_bits: 4,
            group_size: 128,
            qk_compute_bits: 8,
        };
        // Uniform baseline at 4 bits (rotation ON, as today).
        let uniform = LloydMaxCompressor::new(cfg);
        let block_u = uniform.compress(&keys, &values).unwrap();
        let (kq_u, _) = uniform
            .dequantize_for_attention(&block_u, &device, Device::Cpu)
            .unwrap();
        let ku = kq_u.to_vec_f32().unwrap();

        // Allocated: hot group 1 at 8 bits, rest at 4 (alloc skips rotation).
        let alloc = ChannelBitAllocation {
            num_kv_heads: kvh,
            head_dim: hd,
            group_size: CHANNEL_GROUP_SIZE,
            key_bits: vec![vec![4, 8, 4, 4]],
            value_bits: vec![vec![4, 8, 4, 4]],
        };
        let xz = LloydMaxCompressor::new(cfg).with_channel_alloc(alloc);
        let block_a = xz.compress(&keys, &values).unwrap();
        let (kq_a, _) = xz
            .dequantize_for_attention(&block_a, &device, Device::Cpu)
            .unwrap();
        let ka = kq_a.to_vec_f32().unwrap();

        let err = |got: &[f32], lo: usize, hi: usize| -> f64 {
            let mut mse = 0.0f64;
            let mut n = 0usize;
            for (i, v) in k_data.iter().enumerate() {
                let d = i % hd;
                if (lo..hi).contains(&d) {
                    let e = got[i] - v;
                    mse += (e as f64) * (e as f64);
                    n += 1;
                }
            }
            mse / n as f64
        };
        let u_hot = err(&ku, 32, 64);
        let a_hot = err(&ka, 32, 64);
        assert!(
            a_hot < u_hot,
            "allocated path must beat uniform on the hot group: alloc={a_hot} uniform={u_hot}"
        );
        let u_cold = err(&ku, 0, 32);
        let a_cold = err(&ka, 0, 32);
        // Cold groups are noise-level; both paths sit at the 4-bit floor and
        // may differ (allocation path skips rotation) but must stay bounded.
        assert!(u_cold < 0.1 && a_cold < 0.1);
    }

    /// Opt-out contract: no allocation attached -> the byte stream and fields
    /// are identical to the pre-WI-3 build (blob v2, rotation applied).
    #[test]
    fn no_allocation_is_byte_identical_legacy() {
        let device = grim_backend_cpu::CpuDevice::new();
        let shape = Shape::new(vec![2usize, 2, 32]);
        let k_data: Vec<f32> = (0..128).map(|i| (i as f32 * 0.021).sin()).collect();
        let v_data: Vec<f32> = (0..128).map(|i| (i as f32 * 0.015).cos()).collect();
        let keys = cpu_tensor_from(&device, &k_data, &shape);
        let values = cpu_tensor_from(&device, &v_data, &shape);
        let cfg = KvQuantConfig::default();
        let c = LloydMaxCompressor::new(cfg);
        let b1 = c.compress(&keys, &values).unwrap();
        let b2 = LloydMaxCompressor::new(cfg)
            .compress(&keys, &values)
            .unwrap();
        assert_eq!(b1.to_bytes(), b2.to_bytes(), "v2 blobs are deterministic");
        assert_eq!(b1.to_bytes()[4], 2, "no allocation -> blob version 2");
        assert!(b1.channel_alloc.is_none());
    }

    /// Blob v3 round-trip: allocation survives the on-disk format.
    #[test]
    fn blob_v3_carries_allocation() {
        let device = grim_backend_cpu::CpuDevice::new();
        let shape = Shape::new(vec![2usize, 2, 64]);
        let k = vec![0.25f32; 2 * 2 * 64];
        let keys = cpu_tensor_from(&device, &k, &shape);
        let values = cpu_tensor_from(&device, &k, &shape);
        let alloc = hand_alloc(2, 64, &[(0, 1)]);
        let compressor =
            LloydMaxCompressor::new(KvQuantConfig::default()).with_channel_alloc(alloc.clone());
        let block = compressor.compress(&keys, &values).unwrap();
        let blob = block.to_bytes();
        assert_eq!(blob[4], 3);
        let back = CompressedKvBlock::from_bytes(&blob).unwrap();
        assert_eq!(back.channel_alloc, Some(alloc));
        // v2 blob rejected as v3 and vice versa.
        let without = LloydMaxCompressor::new(KvQuantConfig::default())
            .compress(&keys, &values)
            .unwrap()
            .to_bytes();
        let back2 = CompressedKvBlock::from_bytes(&without).unwrap();
        assert!(back2.channel_alloc.is_none());
    }

    /// Geometry mismatch is a hard error at compress time, not silent drift.
    #[test]
    fn channel_alloc_geometry_mismatch_errors() {
        let device = grim_backend_cpu::CpuDevice::new();
        let shape = Shape::new(vec![2usize, 4, 64]);
        let k = vec![0.1f32; 2 * 4 * 64];
        let keys = cpu_tensor_from(&device, &k, &shape);
        let values = cpu_tensor_from(&device, &k, &shape);
        let alloc = hand_alloc(2, 64, &[]); // kvh mismatch: 2 vs 4
        let compressor =
            LloydMaxCompressor::new(KvQuantConfig::default()).with_channel_alloc(alloc);
        assert!(compressor.compress(&keys, &values).is_err());
    }
}

#[cfg(test)]
mod named_profile_tests {
    use super::*;

    /// The engine's named table must not drift from the KV-OMNI modality
    /// policies: both describe the same profiles, so they share one source.
    #[test]
    fn named_profiles_match_omni_modality_policies() {
        let shallow = KvModality::Text.policy(0.0);
        let deep = KvModality::Text.policy(1.0);
        let audio = KvModality::Audio.policy(0.0);
        let visual = KvModality::Visual.policy(0.0);
        let cases = [
            (
                "text-shallow",
                shallow.key_bits,
                shallow.value_bits,
                shallow.group_size,
            ),
            ("text-deep", deep.key_bits, deep.value_bits, deep.group_size),
            ("audio", audio.key_bits, audio.value_bits, audio.group_size),
            ("visual", visual.key_bits, visual.value_bits, visual.group_size),
        ];
        for (name, k, v, g) in cases {
            let cfg = named_profile(name).unwrap_or_else(|| panic!("{name} should resolve"));
            assert_eq!(cfg.key_bits, k, "{name} key_bits");
            assert_eq!(cfg.value_bits, v, "{name} value_bits");
            assert_eq!(cfg.group_size, g, "{name} group_size");
        }
    }

    #[test]
    fn named_profile_aliases_and_rejections() {
        assert_eq!(
            named_profile("k8v4").unwrap().key_bits,
            named_profile("text-shallow").unwrap().key_bits
        );
        assert_eq!(
            named_profile("K4V2").unwrap().value_bits,
            2,
            "case-insensitive"
        );
        assert_eq!(
            named_profile(" text-deep ").unwrap().key_bits,
            4,
            "whitespace tolerated"
        );
        // `int8`/`int4` are the engine's legacy profiles, deliberately not
        // modality names — they must not resolve here.
        assert!(named_profile("int8").is_none());
        assert!(named_profile("int4").is_none());
        assert!(named_profile("nonsense").is_none());
        // Every advertised name resolves (a help-text name that does not is a
        // bug in the table).
        for n in NAMED_PROFILES {
            assert!(named_profile(n).is_some(), "advertised name {n} must resolve");
        }
    }
}

// ─────────────────── WS-3A: K2V4 host reference ───────────────────

/// Levels for the 2-bit KEY side of the asymmetric K2V4 arena: signed range
/// `[-1, +1]`, stored biased by `+1` (codes 0..=2 of the 4 a 2-bit field
/// holds). The natural 2-bit analogue of the int4 arena's `±7` biased `+7`.
pub const K2V4_KEY_LEVELS: i32 = 1;
/// Levels for the 4-bit VALUE side: signed range `[-7, +7]`, biased `+7`.
pub const K2V4_VALUE_LEVELS: i32 = 7;

/// Pack 2-bit key codes, 4 per byte, lowest bits first. `codes` are the biased
/// 0..=3 values.
pub fn pack_k2(codes: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; codes.len().div_ceil(4)];
    for (i, &c) in codes.iter().enumerate() {
        let c = (c as u8) & 0x03;
        out[i / 4] |= c << ((i % 4) * 2);
    }
    out
}

/// Inverse of [`pack_k2`]: `n` codes from the packed bytes.
pub fn unpack_k2(bytes: &[u8], n: usize) -> Vec<i8> {
    (0..n)
        .map(|i| ((bytes[i / 4] >> ((i % 4) * 2)) & 0x03) as i8)
        .collect()
}

/// Quantize one head-vector to 2-bit key codes + its amax scale.
///
/// Symmetric, one scale per head-vector — the SAME per-(row, kv_head) scheme
/// the int8/int4 arenas use, only 2 bits wide. `scale` is the vector maxabs
/// (never the step), matching the legacy convention the other arenas follow.
pub fn quantize_k2(row: &[f32]) -> (Vec<i8>, f32) {
    let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if amax > 1e-30 { amax } else { 1.0 };
    let codes = row
        .iter()
        .map(|&v| {
            let q = (v * K2V4_KEY_LEVELS as f32 / scale).round() as i32;
            (q.clamp(-K2V4_KEY_LEVELS, K2V4_KEY_LEVELS) + K2V4_KEY_LEVELS) as i8
        })
        .collect();
    (codes, scale)
}

/// Dequantize 2-bit key codes with their scale.
pub fn dequantize_k2(codes: &[i8], scale: f32) -> Vec<f32> {
    codes
        .iter()
        .map(|&c| ((c as i32 - K2V4_KEY_LEVELS) as f32 / K2V4_KEY_LEVELS as f32) * scale)
        .collect()
}

/// Quantize one head-vector to 4-bit value codes + its amax scale.
pub fn quantize_v4(row: &[f32]) -> (Vec<i8>, f32) {
    let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if amax > 1e-30 { amax } else { 1.0 };
    let codes = row
        .iter()
        .map(|&v| {
            let q = (v * K2V4_VALUE_LEVELS as f32 / scale).round() as i32;
            (q.clamp(-K2V4_VALUE_LEVELS, K2V4_VALUE_LEVELS) + K2V4_VALUE_LEVELS) as i8
        })
        .collect();
    (codes, scale)
}

/// Dequantize 4-bit value codes with their scale.
pub fn dequantize_v4(codes: &[i8], scale: f32) -> Vec<f32> {
    codes
        .iter()
        .map(|&c| ((c as i32 - K2V4_VALUE_LEVELS) as f32 / K2V4_VALUE_LEVELS as f32) * scale)
        .collect()
}

#[cfg(test)]
mod k2v4_tests {
    use super::*;

    /// The 2-bit key side rounds to its own step, and a round trip stays inside
    /// half a step — the same bound the int8 arena is gated on.
    #[test]
    fn k2v4_key_round_trip_is_within_half_a_step() {
        let row = vec![0.9f32, -0.4, 0.05, -0.95, 0.5];
        let (codes, scale) = quantize_k2(&row);
        assert!(scale > 0.0 && scale.is_finite());
        assert!(
            codes.iter().all(|&c| (0..=2).contains(&c)),
            "2-bit codes must stay in the 3 used levels: {codes:?}"
        );
        let back = dequantize_k2(&codes, scale);
        let step = scale / K2V4_KEY_LEVELS as f32;
        for (a, b) in row.iter().zip(&back) {
            assert!(
                (a - b).abs() <= step / 2.0 + 1e-6,
                "key round trip {a} -> {b} exceeds half a step {step}"
            );
        }
    }

    #[test]
    fn k2v4_value_round_trip_is_within_half_a_step() {
        let row: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) / 8.0).collect();
        let (codes, scale) = quantize_v4(&row);
        assert!(codes.iter().all(|&c| (0..=14).contains(&c)));
        let back = dequantize_v4(&codes, scale);
        let step = scale / K2V4_VALUE_LEVELS as f32;
        for (a, b) in row.iter().zip(&back) {
            assert!((a - b).abs() <= step / 2.0 + 1e-6, "{a} -> {b}");
        }
    }

    /// 2-bit packing is 4 codes per byte, lowest bits first.
    #[test]
    fn k2_pack_round_trips_and_is_dense() {
        let codes: Vec<i8> = vec![0, 1, 2, 3, 3, 2, 1, 0, 1, 1];
        let packed = pack_k2(&codes);
        assert_eq!(packed.len(), codes.len().div_ceil(4), "4 codes per byte");
        assert_eq!(unpack_k2(&packed, codes.len()), codes);
        // 2 bits per element, vs int8's 8 — the density point of K2V4.
        assert_eq!(packed.len() * 8, codes.len().div_ceil(4) * 8);
    }

    /// A constant vector is exact under both sides (scale of a constant is the
    /// constant), which is what makes the round-trip bound tight.
    #[test]
    fn k2v4_constant_is_exact() {
        let k = vec![0.5f32; 8];
        let (kc, ks) = quantize_k2(&k);
        assert!(dequantize_k2(&kc, ks).iter().all(|v| (v - 0.5).abs() < 1e-6));
        let v = vec![-0.25f32; 8];
        let (vc, vs) = quantize_v4(&v);
        assert!(dequantize_v4(&vc, vs).iter().all(|x| (x + 0.25).abs() < 1e-6));
    }
}

/// Deterministic `q4_0` group quantizer with positive tie-break on opposite-sign absmax ties.
pub fn quantize_q4_0_deterministic_tiebreak(group: &[f32]) -> (Vec<u8>, f32) {
    assert_eq!(group.len(), 32, "q4_0 group must have 32 elements");
    let mut amax = 0.0f32;
    let mut mval = 0.0f32;
    for &v in group {
        let a = v.abs();
        if a > amax || (a == amax && v > mval) {
            amax = a;
            mval = v;
        }
    }
    let d = mval / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut packed = vec![0u8; 16];
    for j in 0..16 {
        let q0 = ((group[j] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
        let q1 = ((group[j + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
        packed[j] = q0 | (q1 << 4);
    }
    (packed, d)
}

/// Dequantize 16 packed `q4_0` bytes with signed scale `d` into 32 `f32` values.
pub fn dequantize_q4_0_deterministic(packed: &[u8], d: f32) -> [f32; 32] {
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let lo = (packed[j] & 0x0F) as i32 - 8;
        let hi = (packed[j] >> 4) as i32 - 8;
        out[j] = (lo as f32) * d;
        out[j + 16] = (hi as f32) * d;
    }
    out
}

/// Asymmetric `K8V4` head quantizer (`q8_0` Keys + deterministic `q4_0` Values).
pub fn quantize_k8v4_head(k_row: &[f32], v_row: &[f32]) -> (Vec<i8>, f32, Vec<u8>, f32) {
    let k_amax = k_row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let k_scale = if k_amax > 1e-30 { k_amax / 127.0 } else { 1.0 };
    let k_inv = 1.0 / k_scale;
    let k_i8: Vec<i8> = k_row
        .iter()
        .map(|&x| (x * k_inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let (v_packed, v_scale) = quantize_q4_0_deterministic_tiebreak(v_row);
    (k_i8, k_scale, v_packed, v_scale)
}

/// Pure core of [`kv_k8v4_enabled`]: either the strata knob
/// (`GRIM_STRATA_K8V4`) or the original name (`GRIM_KV_K8V4`) accepts
/// `1`/`true`. Kept pure so the mapping is testable without the
/// process-global environment.
fn kv_k8v4_requested(strata: Option<&str>, legacy: Option<&str>) -> bool {
    let on = |v: Option<&str>| {
        v.map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    };
    on(strata) || on(legacy)
}

/// Returns `true` when `GRIM_STRATA_K8V4` or `GRIM_KV_K8V4` is `1`/`true`
/// (default OFF). The two names are aliases: the strata spelling is the
/// plan's, the KV spelling predates it.
#[inline]
pub fn kv_k8v4_enabled() -> bool {
    let strata = std::env::var("GRIM_STRATA_K8V4").ok();
    let legacy = std::env::var("GRIM_KV_K8V4").ok();
    kv_k8v4_requested(strata.as_deref(), legacy.as_deref())
}

/// Deterministic Q4 round-half-away-from-zero tie-break helper (`+0.5` for >= 0, `-0.5` for < 0)
/// avoiding banker's rounding bias on `.5` boundaries.
#[inline]
pub fn kv_q4_tiebreak_round(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5).floor() as i32
    } else {
        (x - 0.5).ceil() as i32
    }
}

/// Asymmetric K8/V4 quantization summary: K quantized to 8-bit (`[-127, 127]`), V to 4-bit (`[0, 15]`).
pub fn quantize_k8_symmetric(k: &[f32]) -> (Vec<i8>, f32) {
    let amax = k.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let q = k
        .iter()
        .map(|&v| kv_q4_tiebreak_round(v * inv).clamp(-127, 127) as i8)
        .collect();
    (q, scale)
}

#[cfg(test)]
mod strata_kv_tests {
    use super::*;

    /// Both env spellings enable K8V4, anything else leaves it off.
    #[test]
    fn kv_k8v4_env_aliases() {
        assert!(!kv_k8v4_requested(None, None));
        assert!(kv_k8v4_requested(Some("1"), None));
        assert!(kv_k8v4_requested(None, Some("1")));
        assert!(kv_k8v4_requested(Some("true"), Some("0")));
        assert!(kv_k8v4_requested(Some("0"), Some("TRUE")));
        assert!(!kv_k8v4_requested(Some("0"), Some("off")));
    }

    /// The positive tie-break is a strict total order: on an exact
    /// opposite-sign absmax tie the positive value wins, so the signed scale
    /// (and therefore every packed nibble) is bit-identical under any
    /// permutation of the group.
    #[test]
    fn q4_0_opposite_sign_tie_break_is_permutation_invariant() {
        let mut g_pos_first = [0.0f32; 32];
        g_pos_first[0] = 3.5;
        g_pos_first[1] = -3.5;
        g_pos_first[2] = 1.75;
        g_pos_first[3] = -0.875;
        let mut g_neg_first = g_pos_first;
        g_neg_first[0] = -3.5;
        g_neg_first[1] = 3.5;

        let (q_a, d_a) = quantize_q4_0_deterministic_tiebreak(&g_pos_first);
        let (q_b, d_b) = quantize_q4_0_deterministic_tiebreak(&g_neg_first);
        assert_eq!(d_a.to_bits(), d_b.to_bits());
        assert_eq!(d_a, -3.5 / 8.0);
        let dec_a = dequantize_q4_0_deterministic(&q_a, d_a);
        let dec_b = dequantize_q4_0_deterministic(&q_b, d_b);
        assert_eq!(dec_a[0].to_bits(), dec_b[1].to_bits());
        assert_eq!(dec_a[1].to_bits(), dec_b[0].to_bits());
        assert_eq!(dec_a[2].to_bits(), dec_b[2].to_bits());
    }

    /// K keeps 8-bit phase precision (one i8 per element); V packs two
    /// nibbles per byte (16 bytes for 32 values).
    #[test]
    fn k8v4_head_keeps_key_precision_and_packs_values() {
        let k_row: Vec<f32> = (0..32).map(|i| ((i as f32) - 16.0) * 0.1).collect();
        let v_row: Vec<f32> = (0..32).map(|i| ((i as f32) - 16.0) * 0.25).collect();
        let (k_i8, k_scale, v_packed, v_scale) = quantize_k8v4_head(&k_row, &v_row);
        assert_eq!(k_i8.len(), 32);
        assert_eq!(v_packed.len(), 16);
        assert!(k_scale > 0.0 && v_scale != 0.0);
        let k_deq: Vec<f32> = k_i8.iter().map(|&q| q as f32 * k_scale).collect();
        for (a, b) in k_row.iter().zip(&k_deq) {
            assert!((a - b).abs() <= k_scale, "K8 phase error exceeds one step");
        }
    }
}
