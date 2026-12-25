//! Low-level GGUF v3 binary reader. Handles the file header, metadata
//! key-value map, tensor info index, and aligned tensor data region.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

use grim_tensor::dtype::DType;
use grim_tensor::dtype::{FloatPackScheme, KQuantScheme, Storage};
use grim_tensor::error::{Error, Result};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
pub const GGUF_VERSION: u32 = 3;

/// Maximum nesting depth for GGUF array values during parsing.
/// Real-world GGUF metadata arrays are effectively always depth 1 (a flat list of scalars).
const MAX_GGUF_ARRAY_NESTING_DEPTH: u32 = 64;

/// Metadata value type tags from GGUF spec.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

static WARNED_AS_U32_TRUNCATED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Warn once when `as_u32` drops an integer metadata value that falls outside the `u32` range (negative or > u32::MAX).
/// Previously these were silently truncated with `as u32`, which produced nonsense values (e.g.
fn warn_as_u32_truncated() {
    if !WARNED_AS_U32_TRUNCATED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[grim-format] GgufValue::as_u32: integer metadata value outside u32 range \
             (negative or > u32::MAX) dropped — check the source GGUF metadata"
        );
    }
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        let wide: i128 = match self {
            GgufValue::Uint8(v) => *v as i128,
            GgufValue::Uint16(v) => *v as i128,
            GgufValue::Uint32(v) => *v as i128,
            GgufValue::Uint64(v) => *v as i128,
            GgufValue::Int8(v) => *v as i128,
            GgufValue::Int16(v) => *v as i128,
            GgufValue::Int32(v) => *v as i128,
            GgufValue::Int64(v) => *v as i128,
            _ => return None,
        };
        match u32::try_from(wide) {
            Ok(u) => Some(u),
            Err(_) => {
                warn_as_u32_truncated();
                None
            }
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        let wide: i128 = match self {
            GgufValue::Uint8(v) => *v as i128,
            GgufValue::Uint16(v) => *v as i128,
            GgufValue::Uint32(v) => *v as i128,
            GgufValue::Uint64(v) => *v as i128,
            GgufValue::Int8(v) => *v as i128,
            GgufValue::Int16(v) => *v as i128,
            GgufValue::Int32(v) => *v as i128,
            GgufValue::Int64(v) => *v as i128,
            _ => return None,
        };
        u64::try_from(wide).ok()
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::Float32(v) => Some(*v),
            GgufValue::Float64(v) => Some(*v as f32),
            GgufValue::Uint32(v) => Some(*v as f32),
            GgufValue::Int32(v) => Some(*v as f32),
            GgufValue::Uint64(v) => Some(*v as f32),
            GgufValue::Int64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            GgufValue::Int8(v) => Some(*v as i32),
            GgufValue::Int16(v) => Some(*v as i32),
            GgufValue::Int32(v) => Some(*v),
            GgufValue::Int64(v) => i32::try_from(*v).ok(),
            GgufValue::Uint8(v) => Some(*v as i32),
            GgufValue::Uint16(v) => Some(*v as i32),
            GgufValue::Uint32(v) => i32::try_from(*v).ok(),
            GgufValue::Uint64(v) => i32::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        let arr = self.as_array()?;
        let mut res = Vec::with_capacity(arr.len());
        for item in arr {
            res.push(item.as_u32()?);
        }
        Some(res)
    }
    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        let arr = self.as_array()?;
        let mut res = Vec::with_capacity(arr.len());
        for item in arr {
            res.push(item.as_i32()?);
        }
        Some(res)
    }
}

/// GGUF tensor data type tags (§6 of GGUF spec).
/// https://github.com/ggml-org/gguf/blob/master/docs/gguf.md
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_upper_case_globals)]
pub enum GgufDType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    // Codes 16..30 are the ggml canonical values. They were previously
    // shifted (IQ2_XXS sat at 23, F64 at 20, IQ4_NL at 35), which made every
    // checkpoint using them unreadable: a Qwen3.8-27B with 7 IQ4_NL tensors
    // was declared F64 and refused, while llama.cpp read it fine.
    //   ggml/include/ggml.h GGML_TYPE_*
    #[allow(non_camel_case_types)]
    IQ2_XXS = 16,
    #[allow(non_camel_case_types)]
    IQ2_XS = 17,
    #[allow(non_camel_case_types)]
    IQ3_XXS = 18,
    #[allow(non_camel_case_types)]
    IQ1_S = 19,
    #[allow(non_camel_case_types)]
    IQ4_NL = 20,
    #[allow(non_camel_case_types)]
    IQ3_S = 21,
    #[allow(non_camel_case_types)]
    IQ2_S = 22,
    #[allow(non_camel_case_types)]
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    #[allow(non_camel_case_types)]
    IQ1_M = 29,
    #[allow(non_camel_case_types)]
    BF16 = 30,
    #[allow(non_camel_case_types)]
    TQ1_0 = 34,
    #[allow(non_camel_case_types)]
    TQ2_0 = 35,
    #[allow(non_camel_case_types)]
    MXFP4 = 39,
    /// Removed upstream (`ggml.h`: "support has been removed"), so it has no
    /// canonical tag. Parked on a private id alongside NVFP4/PQ2_0 rather than
    /// squatting a standard one, which is what made this whole table unsafe.
    Q4_2 = 79,
    /// Same: removed upstream, private id, never written by a real file.
    Q8_1Hx = 80,
    /// NVFP4: NVIDIA 4-bit floating point (E2M1 codebook) for Blackwell.
    /// Same OCP E2M1 encoding as MXFP4 but uses a different block-scaling
    /// convention (per-16-element block with E4M3 scales). Upstream tag 40.
    #[allow(non_camel_case_types)]
    NVFP4 = 40,
    /// Upstream's ternary-ish group quant. Not implemented here; parsed and
    /// sized so a file using it fails with a clear "not implemented" naming
    /// the format rather than an unknown-tag parse error.
    Q1_0 = 41,
    Q2_0 = 42,
    /// Prism-private 2-bit group quant at group size 128 (2.125 bpw). Upstream
    /// assigned tag 42 to its own group-64 `Q2_0`; upstream wins, so this sits
    /// on a private id and the two coexist.
    #[allow(non_camel_case_types)]
    GsqRco3p5 = 81,
    /// Prism-private ternary at group size 128 (1.75 bpw), base-3 trits.
    #[allow(non_camel_case_types)]
    PQ2_0 = 142,
    #[allow(non_camel_case_types)]
    PTQ1_0 = 143,

    // ---- Raven / Crow series: grim-native tags, width-partitioned ----------
    //
    // These are NOT GGUF. They live in grim's own tag space and only resolve
    // under grim: a stock GGUF reader (llama.cpp, any other tool) has never
    // heard of them and will reject the file, which is the point -- they
    // describe kernel-specific payloads that carry no upstream meaning.
    //
    // The space is partitioned by weight width so a reader can reject a
    // whole block with one comparison, and so a future 4-bit and 8-bit entry
    // can never collide:
    //
    //   660..668  4-bit kernels
    //   669..677  8-bit kernels
    //
    // 660 is the base of the 4-bit block and 669 the base of the 8-bit block,
    // not an arbitrary pair of ids: 669 = 660 + 9 reserves exactly nine 4-bit
    // slots before the 8-bit block begins.
    //
    // Every payload here is BARE CODES with no scale prefix. That is not an
    // accident -- the kernels read `const float8_t*` / `unsigned*` straight
    // out of the tensor, so a 4-byte f32 header (which `quant_fp8` emits for
    // its own format) would shift every code by four and decode to finite,
    // plausible, wrong weights.
    /// Crow 4-bit block: W4A4 OSTQuant u4 x u4, native `V_DOT8_I32_IU4`.
    /// Group-128: 64 packed codes + bf16 scale + u8 zero per 128 weights.
    #[allow(non_camel_case_types)]
    WhiteCrow = 660,
    /// Raven: dense FP8 E4M3, native `V_DOT4_F32_FP8_FP8`. Bare codes.
    #[allow(non_camel_case_types)]
    Raven = 669,
    /// WhiteRaven: FP8 E4M3 in 16x16-blocked order, native
    /// `V_WMMA_F32_16X16X16_FP8_FP8`. Same bytes as `Raven`, permuted so each
    /// WMMA fragment load is one contiguous 256B read instead of 16 K-strided
    /// segments. Requires `n % 16 == 0` and `k % 16 == 0`.
    #[allow(non_camel_case_types)]
    WhiteRaven = 670,
    /// GreyRaven: 2:4-sparse FP8 E4M3, native
    /// `V_SWMMAC_F32_16X16X32_FP8_FP8`. 4.75 bpw: per 32 originals, 16 survivor
    /// bytes + 12 metadata bytes. Declared so the tag space is complete and so
    /// a file carrying it fails naming the format -- but there is no packer
    /// yet, so nothing can load it.
    #[allow(non_camel_case_types)]
    GreyRaven = 671,
    /// ForestRaven: INT8, native `V_DOT4_I32_IU8`. Bare codes.
    #[allow(non_camel_case_types)]
    ForestRaven = 672,
    /// GreyRaven-HW tiled: per-(16-row tile, 32-col window) 256 B A-fragment
    /// in hardware lane order plus one u32 sidx (260 B per 512 weights).
    /// The kernel-consumable arrangement; flat tag 671 stays the canonical
    /// interchange form. Same WhiteRaven lesson: distinct layouts, distinct
    /// tags, no silent conversion.
    #[allow(non_camel_case_types)]
    GreyRavenHw = 673,
}

impl GgufDType {
    /// Base of the grim-native 4-bit tag block (660).
    pub const GRIM_NATIVE_4BIT_BASE: u32 = 660;
    /// Base of the grim-native 8-bit tag block (669) = 4BIT_BASE + 9.
    pub const GRIM_NATIVE_8BIT_BASE: u32 = 669;

    /// True for the Raven/Crow tags, which resolve only under grim.
    ///
    /// Callers that hand files to OTHER readers must gate on this: a stock
    /// GGUF reader rejects these tags as unknown, so a checkpoint carrying one
    /// is unloadable outside grim by construction, not by accident.
    pub fn is_grim_native(self) -> bool {
        let t = self.tag();
        (Self::GRIM_NATIVE_4BIT_BASE..Self::GRIM_NATIVE_8BIT_BASE).contains(&t)
            || (Self::GRIM_NATIVE_8BIT_BASE..=Self::GRIM_NATIVE_8BIT_BASE + 8).contains(&t)
    }

    /// Element weight of the payload, in bits, for the grim-native tags.
    ///
    /// `None` for every other format; this exists because the grim-native
    /// payloads are not described by ggml's block geometry (they are bare
    /// code planes, plus one framed block for WhiteCrow).
    pub fn grim_native_bpw(self) -> Option<f64> {
        Some(match self {
            GgufDType::WhiteCrow => 4.0 + (16.0 + 8.0) / 128.0, // codes + bf16 scale + u8 zero
            GgufDType::Raven | GgufDType::WhiteRaven => 8.0,
            GgufDType::ForestRaven => 8.0,
            GgufDType::GreyRaven => 4.75,
            GgufDType::GreyRavenHw => 260.0 * 8.0 / 512.0,
            _ => return None,
        })
    }
}

impl GgufDType {
    pub fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(GgufDType::F32),
            1 => Some(GgufDType::F16),
            2 => Some(GgufDType::Q4_0),
            3 => Some(GgufDType::Q4_1),
            6 => Some(GgufDType::Q5_0),
            7 => Some(GgufDType::Q5_1),
            8 => Some(GgufDType::Q8_0),
            9 => Some(GgufDType::Q8_1),
            10 => Some(GgufDType::Q2K),
            11 => Some(GgufDType::Q3K),
            12 => Some(GgufDType::Q4K),
            13 => Some(GgufDType::Q5K),
            14 => Some(GgufDType::Q6K),
            15 => Some(GgufDType::Q8K),
            16 => Some(GgufDType::IQ2_XXS),
            17 => Some(GgufDType::IQ2_XS),
            18 => Some(GgufDType::IQ3_XXS),
            19 => Some(GgufDType::IQ1_S),
            20 => Some(GgufDType::IQ4_NL),
            21 => Some(GgufDType::IQ3_S),
            22 => Some(GgufDType::IQ2_S),
            23 => Some(GgufDType::IQ4_XS),
            24 => Some(GgufDType::I8),
            25 => Some(GgufDType::I16),
            26 => Some(GgufDType::I32),
            27 => Some(GgufDType::I64),
            28 => Some(GgufDType::F64),
            29 => Some(GgufDType::IQ1_M),
            30 => Some(GgufDType::BF16),
            34 => Some(GgufDType::TQ1_0),
            35 => Some(GgufDType::TQ2_0),
            39 => Some(GgufDType::MXFP4),
            79 => Some(GgufDType::Q4_2),
            80 => Some(GgufDType::Q8_1Hx),
            40 => Some(GgufDType::NVFP4),
            41 => Some(GgufDType::Q1_0),
            42 => Some(GgufDType::Q2_0),
            81 => Some(GgufDType::GsqRco3p5),
            142 => Some(GgufDType::PQ2_0),
            143 => Some(GgufDType::PTQ1_0),
            // grim-native Raven/Crow block. See the enum for the width
            // partitioning and why these are not GGUF.
            Self::GRIM_NATIVE_4BIT_BASE => Some(GgufDType::WhiteCrow),
            669 => Some(GgufDType::Raven),
            670 => Some(GgufDType::WhiteRaven),
            671 => Some(GgufDType::GreyRaven),
            672 => Some(GgufDType::ForestRaven),
            673 => Some(GgufDType::GreyRavenHw),
            _ => None,
        }
    }

    /// Returns the canonical GGUF type tag for this dtype.
    pub fn tag(self) -> u32 {
        match self {
            GgufDType::F32 => 0,
            GgufDType::F16 => 1,
            GgufDType::Q4_0 => 2,
            GgufDType::Q4_1 => 3,
            GgufDType::Q5_0 => 6,
            GgufDType::Q5_1 => 7,
            GgufDType::Q8_0 => 8,
            GgufDType::Q8_1 => 9,
            GgufDType::Q2K => 10,
            GgufDType::Q3K => 11,
            GgufDType::Q4K => 12,
            GgufDType::Q5K => 13,
            GgufDType::Q6K => 14,
            GgufDType::Q8K => 15,
            GgufDType::IQ2_XXS => 16,
            GgufDType::IQ2_XS => 17,
            GgufDType::IQ3_XXS => 18,
            GgufDType::IQ1_S => 19,
            GgufDType::IQ4_NL => 20,
            GgufDType::IQ3_S => 21,
            GgufDType::IQ2_S => 22,
            GgufDType::IQ4_XS => 23,
            GgufDType::I8 => 24,
            GgufDType::I16 => 25,
            GgufDType::I32 => 26,
            GgufDType::I64 => 27,
            GgufDType::F64 => 28,
            GgufDType::IQ1_M => 29,
            GgufDType::BF16 => 30,
            GgufDType::TQ1_0 => 34,
            GgufDType::TQ2_0 => 35,
            GgufDType::MXFP4 => 39,
            GgufDType::Q4_2 => 79,
            GgufDType::Q8_1Hx => 80,
            GgufDType::NVFP4 => 40,
            GgufDType::Q1_0 => 41,
            GgufDType::Q2_0 => 42,
            GgufDType::GsqRco3p5 => 81,
            GgufDType::PQ2_0 => 142,
            GgufDType::PTQ1_0 => 143,
            GgufDType::WhiteCrow => 660,
            GgufDType::Raven => 669,
            GgufDType::WhiteRaven => 670,
            GgufDType::GreyRaven => 671,
            GgufDType::ForestRaven => 672,
            GgufDType::GreyRavenHw => 673,
        }
    }

    /// Returns the number of bytes per element for this dtype (used by
    /// downstream materializers to size CPU buffers).
    pub fn elem_size(self) -> u64 {
        match self {
            GgufDType::F32 => 4,
            GgufDType::F16 | GgufDType::BF16 => 2,
            GgufDType::I8 => 1,
            GgufDType::I16 => 2,
            GgufDType::I32 => 4,
            GgufDType::I64 => 8,
            GgufDType::F64 => 8,
            _ => 1,
        }
    }

    /// Number of weights stored per quantization block.
    /// Quant layouts package N weights together with shared scales/deltas; this is the N.
    pub fn block_size(self) -> u64 {
        match self {
            GgufDType::F32
            | GgufDType::F16
            | GgufDType::BF16
            | GgufDType::F64
            | GgufDType::I8
            | GgufDType::I16
            | GgufDType::I32
            | GgufDType::I64
            | GgufDType::Q4_2
            | GgufDType::Q8_1Hx => 1,
            // K-quants and iquants: 256-elem super-block
            GgufDType::Q2K
            | GgufDType::Q3K
            | GgufDType::Q4K
            | GgufDType::Q5K
            | GgufDType::Q6K
            | GgufDType::Q8K
            | GgufDType::IQ4_NL
            | GgufDType::IQ4_XS
            | GgufDType::IQ3_XXS
            | GgufDType::IQ3_S
            | GgufDType::IQ2_XXS
            | GgufDType::IQ2_XS
            | GgufDType::IQ2_S
            | GgufDType::IQ1_S
            | GgufDType::IQ1_M
            | GgufDType::MXFP4
            | GgufDType::NVFP4 => 256,
            // GGUF Q2_0 (tag 42) packs 64 weights per block (QK2_0), not 256. Prism
            // GSQRCO (tag 81) shares this geometry.
            GgufDType::Q2_0 | GgufDType::GsqRco3p5 => 64,
            // GGML Q1_0 (tag 41, unimplemented — `type_size_per_block` returns 0 so
            // the parser refuses before this value is used): QK1_0 = 128
            // (llama1 `ggml-common.h:180`), NOT the `_ => 32` fallthrough.
            GgufDType::Q1_0 => 128,
            // Prism-private: both are group-size 128.
            GgufDType::PQ2_0 => 128,
            // grim-native. WhiteCrow is the one framed payload: group-128 (64
            // codes + bf16 scale + u8 zero = 67 bytes). The rest are bare code
            // planes, so block_size 1 with one byte per element.
            GgufDType::WhiteCrow => 128,
            GgufDType::Raven | GgufDType::WhiteRaven | GgufDType::ForestRaven => 1,
            // 2:4 sparse: 16 survivors + 12 metadata bytes per 32 originals.
            GgufDType::GreyRaven => 32,
            // HW-tiled: 512 weights per (16x32) tile-window.
            GgufDType::GreyRavenHw => 512,
            GgufDType::PTQ1_0 => 128,
            // Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1: 32-elem block
            _ => 32,
        }
    }

    /// Bytes consumed by ONE quantization block.
    /// For F32/F16/I* kinds this is just `elem_size`.
    pub fn type_size_per_block(self) -> u64 {
        match self {
            GgufDType::F32 => 4,
            GgufDType::F16 | GgufDType::BF16 => 2,
            GgufDType::I8 => 1,
            GgufDType::I16 => 2,
            GgufDType::I32 => 4,
            GgufDType::I64 => 8,
            GgufDType::F64 => 8,
            GgufDType::Q4_0 => 2 + 32 / 2,
            GgufDType::Q4_1 => 2 + 2 + 32 / 2,
            GgufDType::Q4_2 => 0,
            GgufDType::Q5_0 => 2 + 4 + 32 / 2,
            GgufDType::Q5_1 => 2 + 2 + 4 + 32 / 2,
            GgufDType::Q8_0 => 2 + 32,
            GgufDType::Q8_1 => 2 + 2 + 32,
            GgufDType::Q2K => 84,
            GgufDType::Q3K => 110,
            GgufDType::Q4K => 144,
            GgufDType::Q5K => 176,
            GgufDType::Q6K => 210,
            GgufDType::Q8K => 292,
            GgufDType::IQ4_NL => 144,
            GgufDType::IQ4_XS => 136,
            GgufDType::IQ3_XXS => 98,
            GgufDType::IQ3_S => 110,
            GgufDType::IQ2_XXS => 66,
            GgufDType::IQ2_XS => 74,
            GgufDType::IQ2_S => 82,
            GgufDType::IQ1_S => 50,
            GgufDType::IQ1_M => 56,
            GgufDType::MXFP4 => 136,
            // NVFP4: 256 weights per super-block. 1 byte E8M0 scale per 16-elem
            // sub-block (16 scales) + 128 bytes packed E2M1 codes (2 per byte).
            GgufDType::NVFP4 => 16 + 128,
            // Upstream Q2_0 (`ggml-common.h:187`): ggml_half d + qs[QK2_0/4] = 2 + 16 B.
            // Prism GSQRCO (tag 81) shares this geometry.
            GgufDType::Q2_0 | GgufDType::GsqRco3p5 => 18,
            // PQ2_0: 2-byte fp16 delta + 128*2/8 packed codes.
            GgufDType::PQ2_0 => 34,
            // PTQ1_0: 24 B qs (5 trits/byte) + 2 B qh (4 trits/byte) + 2 B fp16 delta.
            GgufDType::PTQ1_0 => 28,
            // ---- grim-native Raven/Crow ------------------------------------
            //
            // These matter more than their neighbours: the reader derives a
            // tensor's byte length from `block_size` / `type_size_per_block`,
            // and this fn's fallback is `_ => 0`. A grim-native tag missing
            // here does not error -- it declares a ZERO-BYTE tensor, which
            // loads successfully and hands every downstream consumer an empty
            // buffer. That is the exact failure this whole tag block was built
            // to avoid, so the omission is silent by design and must be caught
            // by `no_declared_format_sizes_its_tensor_to_zero_bytes`.
            // WhiteCrow: 64 codes + bf16 scale + u8 zero per 128 weights.
            GgufDType::WhiteCrow => 64 + 2 + 1,
            // Bare code planes: one byte per weight. See the enum -- the reason
            // there is no 4-byte scale prefix here.
            GgufDType::Raven | GgufDType::WhiteRaven | GgufDType::ForestRaven => 1,
            // 2:4 sparse: 16 survivor bytes + 12 metadata bytes per 32 originals.
            GgufDType::GreyRaven => 16 + 12,
            // HW-tiled: 256 B frag + u32 sidx per 512 weights.
            GgufDType::GreyRavenHw => 256 + 4,
            _ => 0,
        }
    }
}

/// One tensor index entry from a GGUF file.
/// Every GGUF dtype tag, for geometry-based candidate search.
pub const ALL_GGUF_DTYPES: &[GgufDType] = &[
    GgufDType::F32,
    GgufDType::F16,
    GgufDType::BF16,
    GgufDType::F64,
    GgufDType::I8,
    GgufDType::I16,
    GgufDType::I32,
    GgufDType::I64,
    GgufDType::Q4_0,
    GgufDType::Q4_1,
    GgufDType::Q5_0,
    GgufDType::Q5_1,
    GgufDType::Q8_0,
    GgufDType::Q2K,
    GgufDType::Q3K,
    GgufDType::Q4K,
    GgufDType::Q5K,
    GgufDType::Q6K,
    GgufDType::Q8K,
    GgufDType::IQ4_NL,
    GgufDType::IQ4_XS,
    GgufDType::IQ3_XXS,
    GgufDType::IQ3_S,
    GgufDType::IQ2_XXS,
    GgufDType::IQ2_XS,
    GgufDType::IQ2_S,
    GgufDType::IQ1_S,
    GgufDType::MXFP4,
    GgufDType::GsqRco3p5,
    GgufDType::PQ2_0,
    GgufDType::PTQ1_0,
    // Tag 42 is fully implemented (dot4 GEMV, MMQ engine, backward GEMM,
    // codec) — its absence here meant companion-JSON `override_dtype: "Q2_0"`
    // was refused as unknown and mis-tag diagnosis could never propose it.
    GgufDType::Q2_0,
    // Name-parseable but unimplemented: the parser's type_size 0 refusal
    // produces the clear per-dtype error; listing it here only lets the
    // companion-JSON name resolve.
    GgufDType::Q1_0,
];

/// Byte size a tensor of `dtype` and `dims` must occupy, per gguf's own rule:
/// `(params * type_size_per_block) / block_size`.
pub fn expected_tensor_bytes(dtype: GgufDType, dims: &[u64]) -> Option<u64> {
    let block = dtype.block_size();
    let tsize = dtype.type_size_per_block();
    if block == 0 || tsize == 0 {
        return None;
    }
    let params = dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if block == 1 {
        params.checked_mul(tsize)
    } else {
        params.checked_mul(tsize).map(|t| t / block)
    }
}

/// A tensor whose on-disk payload contradicts its declared dtype tag.
#[derive(Debug, Clone)]
pub struct DtypeContradiction {
    pub name: String,
    pub declared: GgufDType,
    /// Bytes the declared dtype implies for this shape.
    pub expected: u64,
    /// Bytes actually occupied (offset span to the next tensor).
    pub actual: u64,
    /// Dtypes whose geometry matches the actual span exactly.
    pub candidates: Vec<GgufDType>,
}

/// Find tensors whose payload span contradicts their declared dtype tag.
///
/// A GGUF file stores tensors back to back, so each tensor's byte length is the
/// gap to the next tensor's offset. `data_len` is the length of the whole tensor
/// data section — tensor `offset`s are **relative to the section start**, not
/// absolute file offsets. Comparing the span against
/// [`expected_tensor_bytes`] catches exporters that wrote a wrong dtype tag —
/// e.g. a 4-bit-quantized tensor tagged `F64`. Without this check the loader
/// reinterprets packed bytes as floats (silently wrong weights) and allocates
/// `expected` bytes rather than `actual` (an OOM).
///
/// This is deliberately detection, not repair: several formats share a byte
/// density (Q4_0, IQ4_NL and Q4_K are all 0.5625 B/element), so the payload
/// alone cannot identify the format. A mismatch must be resolved explicitly.
pub fn dtype_contradictions(tensors: &[GgufTensorInfo], data_len: u64) -> Vec<DtypeContradiction> {
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);

    let mut out = Vec::new();
    for (pos, &i) in order.iter().enumerate() {
        let t = &tensors[i];
        let next_offset = order
            .get(pos + 1)
            .map(|&j| tensors[j].offset)
            .unwrap_or(data_len);
        let Some(actual) = next_offset.checked_sub(t.offset) else {
            continue;
        };
        let Some(expected) = expected_tensor_bytes(t.dtype, &t.dims) else {
            continue;
        };
        if actual == expected {
            continue;
        }
        // GGUF aligns tensor starts, so a span modestly LARGER than expected is
        // benign padding. A span SMALLER than expected cannot be explained by
        // alignment: the declared dtype claims more bytes than exist.
        if actual >= expected {
            continue;
        }
        let innermost = t.dims.last().copied().unwrap_or(1).max(1);
        let candidates = ALL_GGUF_DTYPES
            .iter()
            .copied()
            .filter(|c| expected_tensor_bytes(*c, &t.dims) == Some(actual))
            .filter(|c| {
                let b = c.block_size();
                b == 1 || innermost % b == 0 || t.dims.iter().product::<u64>() % b as u64 == 0
            })
            .collect();
        out.push(DtypeContradiction {
            name: t.name.clone(),
            declared: t.dtype,
            expected,
            actual,
            candidates,
        });
    }
    out
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    /// Offset (in bytes) from the start of the file to the tensor data.
    pub offset: u64,
    /// Size of the tensor data in bytes.
    pub size_bytes: u64,
    /// GGUF tensor data type (includes quantization info).
    pub dtype: GgufDType,
}

impl GgufTensorInfo {
    pub fn shape(&self) -> Vec<usize> {
        let mut s: Vec<usize> = self.dims.iter().map(|d| *d as usize).collect();
        s.reverse();
        s
    }
    pub fn elem_count(&self) -> usize {
        self.shape().iter().product()
    }
}

/// Parsed GGUF file metadata. The raw file bytes are not kept — we store
/// tensor info (name + offset) and metadata KV pairs.
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    /// Byte offset where the aligned tensor data section begins.
    pub data_start: u64,
}

// `.grim` ROCm extension types

/// AMD GCN architecture identifiers for ROCm profile hints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrimRocmlProfile {
    /// CDNA2 compute (MI210, MI250)
    Cdna2,
    /// CDNA3 compute (MI300X)
    Cdna3,
    /// RDNA2 graphics (RX 6000 series, Steam Deck APU — gfx1036)
    Rdna2,
    /// RDNA3 graphics (RX 7900 XTX)
    Rdna3,
    /// RDNA4 graphics (RX 8000 series)
    Rdna4,
    /// All supported architectures (no specialization)
    All,
    /// Unknown — no ROCm-specific optimization hints
    #[default]
    Unknown,
}

impl GrimRocmlProfile {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "cdna2" => GrimRocmlProfile::Cdna2,
            "cdna3" | "mi300x" => GrimRocmlProfile::Cdna3,
            "rdna2" | "gfx1036" => GrimRocmlProfile::Rdna2,
            "rdna3" => GrimRocmlProfile::Rdna3,
            "rdna4" => GrimRocmlProfile::Rdna4,
            "all" => GrimRocmlProfile::All,
            _ => GrimRocmlProfile::Unknown,
        }
    }

    pub fn wavefront_size(&self) -> u32 {
        match self {
            GrimRocmlProfile::Cdna2 => 32,
            GrimRocmlProfile::Cdna3 => 32,
            // RDNA hardware executes Wave32 (gfx1100/gfx1200 report
            // wavefront 32; the CLI contract is "RDNA -> Wave32"). The
            // previous 64s here stamped W64 into every RDNA .grim, and the
            // loader's Wave64/Wave32 compat guard then fell back to the
            // sibling GGUF at load — the converted file was never served
            // (Xing4.0, 2026-10-05).
            GrimRocmlProfile::Rdna2 => 32,
            GrimRocmlProfile::Rdna3 => 32,
            GrimRocmlProfile::Rdna4 => 32,
            GrimRocmlProfile::All | GrimRocmlProfile::Unknown => 0,
        }
    }

    pub fn lds_size(&self) -> u32 {
        match self {
            GrimRocmlProfile::Cdna2 => 65536,
            GrimRocmlProfile::Cdna3 => 65536,
            GrimRocmlProfile::Rdna2 => 32768,
            GrimRocmlProfile::Rdna3 => 32768,
            GrimRocmlProfile::Rdna4 => 32768,
            GrimRocmlProfile::All | GrimRocmlProfile::Unknown => 0,
        }
    }
}

/// Per-tensor quantization override decoded from `grim.quant_overrides`.
#[derive(Debug, Clone)]
pub struct GrimQuantOverride {
    /// Tensor name matching an entry in `gguf_tensor_infos`.
    pub tensor_name: String,
    /// Effective bits per weight after non-uniform re-quantization.
    pub effective_bpw: u32,
    /// GGUF dtype tag to use for this tensor (e.g. `Q5_K = 13`).
    pub override_dtype: GgufDType,
    /// Importance score from importance-matrix calibration (higher = more sensitive).
    pub importance_score: f32,
    /// Optional layout hint for ROCm LDS tiling.
    pub layout_hint: Option<GrimLayoutHint>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrimLayoutHint {
    /// Reorder weights into wavefront-aligned tiles for LDS efficiency.
    WavefrontTiled,
    /// Enable block sparsity pattern for FFN layers.
    BlockSparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrimTrainQuantMode {
    Fp4,
    Nf4,
    Fp8,
    Bf16,
}

impl GrimTrainQuantMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp4" => Some(Self::Fp4),
            "nf4" => Some(Self::Nf4),
            "fp8" => Some(Self::Fp8),
            "bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp4 => "fp4",
            Self::Nf4 => "nf4",
            Self::Fp8 => "fp8",
            Self::Bf16 => "bf16",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrimFusionOp {
    RmsNormMatMul,
    QkvAttention,
}

impl GrimFusionOp {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rmsnorm_matmul" => Some(Self::RmsNormMatMul),
            "qkv_attention" => Some(Self::QkvAttention),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RmsNormMatMul => "rmsnorm_matmul",
            Self::QkvAttention => "qkv_attention",
        }
    }
}

/// `.grim` file metadata - parsed from `grim.*` GGUF metadata keys.
/// Absent keys indicate the file is a plain GGUF (no ROCm hints).
#[derive(Debug, Clone)]
pub struct GrimMetadata {
    /// `"grim-v1"` if this is a `.grim` file; absent otherwise.
    pub magic: Option<String>,
    /// Oxidizer toolchain version that produced this file.
    pub quant_version: Option<u32>,
    /// Target ROCm profile (CDNA2, RDNA3, MI300X, etc.).
    pub rocml_profile: GrimRocmlProfile,
    /// Wavefront size from ROCm profile (0 if unknown).
    pub wavefront_size: u32,
    /// AMD GCN identifier e.g. `"gfx90a"`, `"gfx942"`.
    pub target_gcn: Option<String>,
    /// Recommended thread block size for GEMM kernels.
    pub block_size: Option<u32>,
    /// LDS (Local Data Share) size in bytes for target GPU.
    pub lds_size: Option<u32>,
    /// Whether matrix instruction units are available (WMMA/Tensile).
    pub tensor_core_enabled: bool,
    /// Quantization method used: `"evopress-gptq"`, `"uniform-kquant"`, etc.
    pub quant_method: Option<String>,
    /// Name/path of calibration dataset used for non-uniform quantization.
    pub calibration_dataset: Option<String>,
    /// Per-tensor encoding overrides (non-uniform bitwidth assignment).
    pub quant_overrides: Vec<GrimQuantOverride>,

    /// RCO bit-allocation sidecar: the per-tensor assignment the search (or a
    /// reused external allocation) produced, embedded so the allocation
    /// travels with the file instead of a loose `.rco-allocation.txt`.
    /// Shape mirrors `quant_overrides` but carries the ASSIGNMENT (pre-pack)
    /// rather than the packer's payload verdict.
    pub rco_allocation: Option<Vec<GrimQuantOverride>>,
    /// Source provenance for the allocation: "search" (run in-session),
    /// "reused:<name>" (external table), plus the target bpw.
    pub rco_allocation_provenance: Option<String>,

    /// Calibration sidecar: per-tensor importance scores embedded so
    /// re-quantization does not depend on a loose `.importance.json`.
    pub calibration_scores: Option<Vec<(String, f32)>>,
    /// Preferred quant materialization for training-capable `.grim` artifacts.
    pub train_quant_mode: Option<GrimTrainQuantMode>,
    /// Requested fusion patterns for training or runtime lowering.
    pub train_fusion_ops: Vec<GrimFusionOp>,
    /// ROCm-specialized fusion ops baked into this artifact.
    pub rocm_fusion_ops: Vec<GrimFusionOp>,
    /// Whether XNACK was enabled on the calibration or bake target.
    pub xnack_enabled: Option<bool>,
    /// Whether the KV cache layout was pre-optimized for ROCm decode.
    pub kv_layout_optimized: Option<bool>,
    /// Whether the registry entries contain KV fields.
    pub has_kv_registry: Option<bool>,
    /// Per-tensor capability extensions attached via the JSON metadata layer.
    /// Each entry declares capabilities (per-row scales, mixed bitwidth, backup streams, GPTQ-ORDERED, fusion mask) without changing.
    pub ext_entries: Vec<crate::spec::GrimTensorExt>,
    /// Raw GGUF key-value pairs preserved from the source GGUF file during conversion.
    /// This carries `tokenizer.ggml.*` and other metadata that the native `.grim` format does not otherwise track.
    pub gguf_metadata: Option<HashMap<String, GgufValue>>,
    /// Target WeightFormat codec to use during conversion. When `None`,
    /// `Bf16` (the default codec) is used.
    pub target_weight_format: Option<String>,
    /// Rotation preprocessing identifier, e.g. `"gyrot"`.
    pub rotation_id: Option<String>,
    /// Raw bytes of the inverse rotation transform for runtime inversion.
    pub rotation_inverse: Option<Vec<u8>>,
    /// Error reconstruction method, e.g. `"serq"`.
    pub recon_method: Option<String>,
    /// Rank of the reconstruction residual matrix.
    pub recon_rank: Option<u32>,
    /// KV cache quantization method, e.g. `"rotatekv"`.
    pub kv_method: Option<String>,
    /// Target bits-per-weight for KV cache quantization.
    pub kv_bpw: Option<f32>,
    /// Preferred tensor precision format (e.g. `"bf16"`, `"f16"`, `"f32"`).
    pub preferred_dtype: Option<String>,
    /// Preferred GEMM backend (e.g. `"rocblas"`).
    pub gemm_backend: Option<String>,
    /// Whether FP8 execution is enabled.
    pub fp8: Option<bool>,
    /// Multi-GPU dispatch strategy (e.g. `"replica-dp"`).
    pub multi_gpu_strategy: Option<String>,
}

impl Default for GrimMetadata {
    fn default() -> Self {
        GrimMetadata {
            magic: None,
            quant_version: None,
            rocml_profile: GrimRocmlProfile::Unknown,
            wavefront_size: 0,
            target_gcn: None,
            block_size: None,
            lds_size: None,
            tensor_core_enabled: false,
            quant_method: None,
            calibration_dataset: None,
            quant_overrides: Vec::new(),
            rco_allocation: None,
            rco_allocation_provenance: None,
            calibration_scores: None,
            train_quant_mode: None,
            train_fusion_ops: Vec::new(),
            rocm_fusion_ops: Vec::new(),
            xnack_enabled: None,
            kv_layout_optimized: None,
            has_kv_registry: None,
            ext_entries: Vec::new(),
            gguf_metadata: None,
            target_weight_format: None,
            rotation_id: None,
            rotation_inverse: None,
            recon_method: None,
            recon_rank: None,
            kv_method: None,
            kv_bpw: None,
            preferred_dtype: None,
            gemm_backend: None,
            fp8: None,
            multi_gpu_strategy: None,
        }
    }
}

// Format v2 extension payload helpers

/// Extension payloads for rotation, reconstruction, and KV cache metadata.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GrimMetadataV2 {
    pub rotation_id: Option<String>,
    pub rotation_inverse: Option<Vec<u8>>,
    pub recon_method: Option<String>,
    pub recon_rank: Option<u32>,
    pub kv_method: Option<String>,
    pub kv_bpw: Option<f32>,
}

impl GrimMetadata {
    /// Read format-v2 rotation id from the nested metadata object.
    pub fn rotation_id(&self) -> Option<String> {
        self.gguf_metadata
            .as_ref()
            .and_then(|m| m.get("grim.ext.v2.json"))
            .and_then(|v| match v {
                GgufValue::String(s) => serde_json::from_str::<GrimMetadataV2>(s)
                    .ok()
                    .and_then(|v2| v2.rotation_id),
                _ => None,
            })
    }

    /// Write v2 payload back into the nested metadata object.
    ///
    /// Returns an error (rather than panicking) if the payload cannot be
    /// serialized — e.g. a non-finite `kv_bpw`, which JSON cannot represent.
    pub fn set_v2(&mut self, v2: GrimMetadataV2) -> Result<()> {
        let json = serde_json::to_string(&v2)
            .map_err(|e| Error::Backend(format!("grim metadata v2 serialization failed: {e}")))?;
        let mut map = self.gguf_metadata.take().unwrap_or_default();
        map.insert("grim.ext.v2.json".into(), GgufValue::String(json));
        self.gguf_metadata = Some(map);
        Ok(())
    }

    /// Read v2 payload from the nested metadata object.
    pub fn v2(&self) -> GrimMetadataV2 {
        self.gguf_metadata
            .as_ref()
            .and_then(|m| m.get("grim.ext.v2.json"))
            .and_then(|v| match v {
                GgufValue::String(s) => serde_json::from_str::<GrimMetadataV2>(s).ok(),
                _ => None,
            })
            .unwrap_or_default()
    }

    /// Convenience accessor for format-v2 reconstruction metadata.
    pub fn recon_method(&self) -> Option<String> {
        self.v2().recon_method
    }
}

// GgufValue ↔ JSON conversion helpers

fn gguf_value_to_json(v: &GgufValue) -> serde_json::Value {
    match v {
        GgufValue::Uint8(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Int8(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Uint16(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Int16(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Uint32(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Int32(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Uint64(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Int64(n) => serde_json::Value::Number((*n).into()),
        GgufValue::Float32(f) => match serde_json::Number::from_f64(*f as f64) {
            Some(n) => serde_json::Value::Number(n),
            None => serde_json::Value::String(format!("{f}")),
        },
        GgufValue::Float64(f) => match serde_json::Number::from_f64(*f) {
            Some(n) => serde_json::Value::Number(n),
            None => serde_json::Value::String(format!("{f}")),
        },
        GgufValue::Bool(b) => serde_json::Value::Bool(*b),
        GgufValue::String(s) => serde_json::Value::String(s.clone()),
        GgufValue::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(gguf_value_to_json).collect())
        }
    }
}

fn gguf_value_from_json(v: &serde_json::Value) -> Option<GgufValue> {
    match v {
        serde_json::Value::Bool(b) => Some(GgufValue::Bool(*b)),
        serde_json::Value::String(s) => Some(GgufValue::String(s.clone())),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u <= u8::MAX as u64 {
                    return Some(GgufValue::Uint8(u as u8));
                }
                if u <= u16::MAX as u64 {
                    return Some(GgufValue::Uint16(u as u16));
                }
                if u <= u32::MAX as u64 {
                    return Some(GgufValue::Uint32(u as u32));
                }
                Some(GgufValue::Uint64(u))
            } else if let Some(i) = n.as_i64() {
                if i >= i8::MIN as i64 && i <= i8::MAX as i64 {
                    return Some(GgufValue::Int8(i as i8));
                }
                if i >= i16::MIN as i64 && i <= i16::MAX as i64 {
                    return Some(GgufValue::Int16(i as i16));
                }
                if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
                    return Some(GgufValue::Int32(i as i32));
                }
                Some(GgufValue::Int64(i))
            } else {
                n.as_f64().map(GgufValue::Float64)
            }
        }
        serde_json::Value::Array(arr) => {
            let items: Vec<GgufValue> = arr.iter().filter_map(gguf_value_from_json).collect();
            Some(GgufValue::Array(items))
        }
        serde_json::Value::Null | serde_json::Value::Object(_) => None,
    }
}

impl GrimMetadata {
    /// Retrieve per-tensor extension capabilities for a named tensor if present.
    pub fn get_tensor_ext(&self, tensor_name: &str) -> Option<&crate::spec::GrimTensorExt> {
        self.ext_entries
            .iter()
            .find(|e| e.tensor_name == tensor_name)
    }

    /// Build a `GrimMetadata` by scanning `metadata` for `grim.` keys.
    pub fn from_gguf_metadata(metadata: &HashMap<String, GgufValue>) -> Self {
        let magic = metadata
            .get("grim.magic")
            .and_then(|v| v.as_str())
            .map(String::from);
        let quant_version = metadata.get("grim.quant_version").and_then(|v| v.as_u32());
        let rocml_profile_str = metadata.get("grim.rocml.profile").and_then(|v| v.as_str());
        let profile = rocml_profile_str
            .map(GrimRocmlProfile::parse)
            .unwrap_or_default();
        let wavefront_size = metadata
            .get("grim.rocml.wavefront_size")
            .and_then(|v| v.as_u32())
            .unwrap_or_else(|| profile.wavefront_size());
        let target_gcn = metadata
            .get("grim.rocml.target_gcn")
            .and_then(|v| v.as_str())
            .map(String::from);
        let block_size = metadata
            .get("grim.rocml.block_size")
            .and_then(|v| v.as_u32());
        let lds_size = metadata.get("grim.rocml.lds_size").and_then(|v| v.as_u32());
        let tensor_core_enabled = metadata
            .get("grim.rocml.tensor_core_enabled")
            .and_then(|v| match v {
                GgufValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);
        let quant_method = metadata
            .get("grim.quant_method")
            .and_then(|v| v.as_str())
            .map(String::from);
        let calibration_dataset = metadata
            .get("grim.calibration_dataset")
            .and_then(|v| v.as_str())
            .map(String::from);
        let quant_overrides = metadata
            .get("grim.quant_overrides")
            .and_then(read_grim_quant_overrides)
            .unwrap_or_default();
        // Sidecars: RCO allocation (same field order as the write side) and
        // calibration scores. Malformed entries are skipped with a named
        // warning rather than failing the whole load.
        let rco_allocation = metadata.get("grim.rco.allocation").and_then(|v| {
            let arr = v.as_array()?;
            let mut alloc = Vec::with_capacity(arr.len());
            for entry in arr {
                let inner = match entry.as_array() {
                    Some(a) if a.len() >= 4 => a,
                    _ => {
                        eprintln!("[grim-format] skipping malformed rco allocation entry");
                        continue;
                    }
                };
                let name = match inner[0].as_str() {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                let bpw = match inner[1] {
                    GgufValue::Uint32(b) => b,
                    _ => continue,
                };
                let dtype = GgufDType::from_tag(match inner[2] {
                    GgufValue::Uint32(t) => t,
                    _ => continue,
                });
                let score = match inner[3] {
                    GgufValue::Float32(f) => f,
                    _ => 0.0,
                };
                let layout_hint = inner
                    .get(4)
                    .and_then(|v| v.as_str())
                    .and_then(layout_hint_from_tag);
                if let Some(dt) = dtype {
                    alloc.push(GrimQuantOverride {
                        tensor_name: name,
                        effective_bpw: bpw,
                        override_dtype: dt,
                        importance_score: score,
                        layout_hint,
                    });
                }
            }
            Some(alloc)
        });
        let rco_allocation_provenance = metadata
            .get("grim.rco.allocation.provenance")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let calibration_scores = metadata.get("grim.calibration.scores").and_then(|v| {
            let arr = v.as_array()?;
            let mut scores = Vec::with_capacity(arr.len());
            for entry in arr {
                let inner = match entry.as_array() {
                    Some(a) if a.len() >= 2 => a,
                    _ => {
                        eprintln!("[grim-format] skipping malformed calibration score entry");
                        continue;
                    }
                };
                let name = match inner[0].as_str() {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                let score = match inner[1] {
                    GgufValue::Float32(f) => f,
                    _ => 0.0,
                };
                scores.push((name, score));
            }
            Some(scores)
        });
        let train_quant_mode = metadata
            .get("grim.train.quant_mode")
            .and_then(|v| v.as_str())
            .and_then(GrimTrainQuantMode::parse);
        let train_fusion_ops = metadata
            .get("grim.train.fusion_ops")
            .and_then(read_grim_fusion_ops)
            .unwrap_or_default();
        let rocm_fusion_ops = metadata
            .get("grim.rocm.fusion_ops")
            .and_then(read_grim_fusion_ops)
            .unwrap_or_default();
        let xnack_enabled = metadata.get("grim.rocm.xnack_enabled").and_then(read_bool);
        let kv_layout_optimized = metadata
            .get("grim.rocm.kv_layout_optimized")
            .and_then(read_bool);
        let has_kv_registry = metadata.get("grim.has_kv_registry").and_then(read_bool);
        let preferred_dtype = metadata
            .get("grim.preferred_dtype")
            .and_then(|v| v.as_str())
            .map(String::from);
        let gemm_backend = metadata
            .get("grim.gemm_backend")
            .and_then(|v| v.as_str())
            .map(String::from);
        let fp8 = metadata.get("grim.fp8").and_then(read_bool);
        let multi_gpu_strategy = metadata
            .get("grim.multi_gpu_strategy")
            .and_then(|v| v.as_str())
            .map(String::from);

        GrimMetadata {
            magic,
            quant_version,
            rocml_profile: profile,
            wavefront_size,
            target_gcn,
            target_weight_format: None,
            block_size,
            lds_size,
            tensor_core_enabled,
            quant_method,
            calibration_dataset,
            quant_overrides,
            rco_allocation,
            rco_allocation_provenance,
            calibration_scores,
            train_quant_mode,
            train_fusion_ops,
            rocm_fusion_ops,
            xnack_enabled,
            kv_layout_optimized,
            has_kv_registry,
            ext_entries: Vec::new(),
            gguf_metadata: None,
            rotation_id: None,
            rotation_inverse: None,
            recon_method: None,
            recon_rank: None,
            kv_method: None,
            kv_bpw: None,
            preferred_dtype,
            gemm_backend,
            fp8,
            multi_gpu_strategy,
        }
    }

    /// Returns `true` if this is a `.grim` file (has `grim.magic`).
    pub fn is_grim(&self) -> bool {
        self.magic.is_some()
    }

    /// Look up a per-tensor override by tensor name. Returns `None` if the
    /// tensor has no override (use the GGUF dtype from the tensor info).
    pub fn override_for(&self, tensor_name: &str) -> Option<&GrimQuantOverride> {
        self.quant_overrides
            .iter()
            .find(|o| o.tensor_name == tensor_name)
    }

    pub fn to_gguf_metadata(&self) -> HashMap<String, GgufValue> {
        let mut metadata = HashMap::new();
        if let Some(magic) = &self.magic {
            metadata.insert("grim.magic".into(), GgufValue::String(magic.clone()));
        }
        if let Some(version) = self.quant_version {
            metadata.insert("grim.quant_version".into(), GgufValue::Uint32(version));
        }
        metadata.insert(
            "grim.rocml.profile".into(),
            GgufValue::String(
                match self.rocml_profile {
                    GrimRocmlProfile::Cdna2 => "cdna2",
                    GrimRocmlProfile::Cdna3 => "cdna3",
                    GrimRocmlProfile::Rdna2 => "rdna2",
                    GrimRocmlProfile::Rdna3 => "rdna3",
                    GrimRocmlProfile::Rdna4 => "rdna4",
                    GrimRocmlProfile::All => "all",
                    GrimRocmlProfile::Unknown => "unknown",
                }
                .to_string(),
            ),
        );
        if self.wavefront_size > 0 {
            metadata.insert(
                "grim.rocml.wavefront_size".into(),
                GgufValue::Uint32(self.wavefront_size),
            );
        }
        if let Some(target_gcn) = &self.target_gcn {
            metadata.insert(
                "grim.rocml.target_gcn".into(),
                GgufValue::String(target_gcn.clone()),
            );
        }
        if let Some(block_size) = self.block_size {
            metadata.insert(
                "grim.rocml.block_size".into(),
                GgufValue::Uint32(block_size),
            );
        }
        if let Some(lds_size) = self.lds_size {
            metadata.insert("grim.rocml.lds_size".into(), GgufValue::Uint32(lds_size));
        }
        metadata.insert(
            "grim.rocml.tensor_core_enabled".into(),
            GgufValue::Bool(self.tensor_core_enabled),
        );
        if let Some(quant_method) = &self.quant_method {
            metadata.insert(
                "grim.quant_method".into(),
                GgufValue::String(quant_method.clone()),
            );
        }
        if let Some(calibration_dataset) = &self.calibration_dataset {
            metadata.insert(
                "grim.calibration_dataset".into(),
                GgufValue::String(calibration_dataset.clone()),
            );
        }
        if let Some(alloc) = &self.rco_allocation {
            metadata.insert(
                "grim.rco.allocation".into(),
                GgufValue::Array(
                    alloc.iter()
                        .map(|ov| {
                            GgufValue::Array(vec![
                                GgufValue::String(ov.tensor_name.clone()),
                                GgufValue::Uint32(ov.effective_bpw),
                                GgufValue::Uint32(ov.override_dtype.tag()),
                                GgufValue::Float32(ov.importance_score),
                            GgufValue::String(layout_hint_tag(ov.layout_hint.as_ref()).to_string()),
                            ])
                        })
                        .collect(),
                ),
            );
        }
        if let Some(prov) = &self.rco_allocation_provenance {
            metadata.insert(
                "grim.rco.allocation.provenance".into(),
                GgufValue::String(prov.clone()),
            );
        }
        if let Some(scores) = &self.calibration_scores {
            metadata.insert(
                "grim.calibration.scores".into(),
                GgufValue::Array(
                    scores.iter()
                        .map(|(name, score)| {
                            GgufValue::Array(vec![
                                GgufValue::String(name.clone()),
                                GgufValue::Float32(*score),
                            ])
                        })
                        .collect(),
                ),
            );
        }
        if !self.quant_overrides.is_empty() {
            metadata.insert(
                "grim.quant_overrides".into(),
                GgufValue::Array(
                    self.quant_overrides
                        .iter()
                        .map(|ov| {
                            GgufValue::Array(vec![
                                GgufValue::String(ov.tensor_name.clone()),
                                GgufValue::Uint32(ov.effective_bpw),
                                GgufValue::Uint32(ov.override_dtype.tag()),
                                GgufValue::Float32(ov.importance_score),
                                GgufValue::String(
                                    match ov.layout_hint {
                                        Some(GrimLayoutHint::WavefrontTiled) => "wavefront-tiled",
                                        Some(GrimLayoutHint::BlockSparse) => "block-sparse",
                                        None => "none",
                                    }
                                    .to_string(),
                                ),
                            ])
                        })
                        .collect(),
                ),
            );
        }
        if let Some(mode) = self.train_quant_mode {
            metadata.insert(
                "grim.train.quant_mode".into(),
                GgufValue::String(mode.as_str().to_string()),
            );
        }
        if !self.train_fusion_ops.is_empty() {
            metadata.insert(
                "grim.train.fusion_ops".into(),
                GgufValue::Array(
                    self.train_fusion_ops
                        .iter()
                        .map(|op| GgufValue::String(op.as_str().to_string()))
                        .collect(),
                ),
            );
        }
        if !self.rocm_fusion_ops.is_empty() {
            metadata.insert(
                "grim.rocm.fusion_ops".into(),
                GgufValue::Array(
                    self.rocm_fusion_ops
                        .iter()
                        .map(|op| GgufValue::String(op.as_str().to_string()))
                        .collect(),
                ),
            );
        }
        if let Some(xnack_enabled) = self.xnack_enabled {
            metadata.insert(
                "grim.rocm.xnack_enabled".into(),
                GgufValue::Bool(xnack_enabled),
            );
        }
        if let Some(kv_layout_optimized) = self.kv_layout_optimized {
            metadata.insert(
                "grim.rocm.kv_layout_optimized".into(),
                GgufValue::Bool(kv_layout_optimized),
            );
        }
        if let Some(has_kv_registry) = self.has_kv_registry {
            metadata.insert(
                "grim.has_kv_registry".into(),
                GgufValue::Bool(has_kv_registry),
            );
        }
        metadata
    }

    /// Serialize to a JSON object for the native `.grim` metadata layer.
    /// The native format stores metadata as a JSON blob between the header and the tensor.
    pub fn to_json(&self) -> serde_json::Value {
        let mut obj = serde_json::Map::new();
        if let Some(magic) = &self.magic {
            obj.insert("magic".into(), serde_json::Value::String(magic.clone()));
        }
        if let Some(version) = self.quant_version {
            obj.insert(
                "quant_version".into(),
                serde_json::Value::Number(version.into()),
            );
        }
        obj.insert(
            "rocml_profile".into(),
            serde_json::Value::String(
                match self.rocml_profile {
                    GrimRocmlProfile::Cdna2 => "cdna2",
                    GrimRocmlProfile::Cdna3 => "cdna3",
                    GrimRocmlProfile::Rdna2 => "rdna2",
                    GrimRocmlProfile::Rdna3 => "rdna3",
                    GrimRocmlProfile::Rdna4 => "rdna4",
                    GrimRocmlProfile::All => "all",
                    GrimRocmlProfile::Unknown => "unknown",
                }
                .into(),
            ),
        );
        if self.wavefront_size > 0 {
            obj.insert(
                "wavefront_size".into(),
                serde_json::Value::Number(self.wavefront_size.into()),
            );
        }
        if let Some(gcn) = &self.target_gcn {
            obj.insert("target_gcn".into(), serde_json::Value::String(gcn.clone()));
        }
        if let Some(block_size) = self.block_size {
            obj.insert(
                "block_size".into(),
                serde_json::Value::Number(block_size.into()),
            );
        }
        if let Some(lds) = self.lds_size {
            obj.insert("lds_size".into(), serde_json::Value::Number(lds.into()));
        }
        obj.insert(
            "tensor_core_enabled".into(),
            serde_json::Value::Bool(self.tensor_core_enabled),
        );
        if let Some(method) = &self.quant_method {
            obj.insert(
                "quant_method".into(),
                serde_json::Value::String(method.clone()),
            );
        }
        if let Some(dataset) = &self.calibration_dataset {
            obj.insert(
                "calibration_dataset".into(),
                serde_json::Value::String(dataset.clone()),
            );
        }
        if !self.quant_overrides.is_empty() {
            obj.insert(
                "quant_overrides".into(),
                serde_json::Value::Array(
                    self.quant_overrides.iter().map(override_to_json).collect(),
                ),
            );
        }
        if let Some(alloc) = &self.rco_allocation {
            obj.insert(
                "rco_allocation".into(),
                serde_json::Value::Array(alloc.iter().map(override_to_json).collect()),
            );
        }
        if let Some(prov) = &self.rco_allocation_provenance {
            obj.insert(
                "rco_allocation_provenance".into(),
                serde_json::Value::String(prov.clone()),
            );
        }
        if let Some(scores) = &self.calibration_scores {
            obj.insert(
                "calibration_scores".into(),
                serde_json::Value::Array(
                    scores
                        .iter()
                        .map(|(name, score)| {
                            serde_json::json!({ "name": name, "score": score })
                        })
                        .collect(),
                ),
            );
        }
        if let Some(mode) = self.train_quant_mode {
            obj.insert(
                "train_quant_mode".into(),
                serde_json::Value::String(mode.as_str().into()),
            );
        }
        if !self.train_fusion_ops.is_empty() {
            obj.insert(
                "train_fusion_ops".into(),
                serde_json::Value::Array(
                    self.train_fusion_ops
                        .iter()
                        .map(|o| serde_json::Value::String(o.as_str().into()))
                        .collect(),
                ),
            );
        }
        if !self.rocm_fusion_ops.is_empty() {
            obj.insert(
                "rocm_fusion_ops".into(),
                serde_json::Value::Array(
                    self.rocm_fusion_ops
                        .iter()
                        .map(|o| serde_json::Value::String(o.as_str().into()))
                        .collect(),
                ),
            );
        }
        if let Some(xnack) = self.xnack_enabled {
            obj.insert("xnack_enabled".into(), serde_json::Value::Bool(xnack));
        }
        if let Some(kv_opt) = self.kv_layout_optimized {
            obj.insert(
                "kv_layout_optimized".into(),
                serde_json::Value::Bool(kv_opt),
            );
        }
        if let Some(has_kv) = self.has_kv_registry {
            obj.insert("has_kv_registry".into(), serde_json::Value::Bool(has_kv));
        }
        if !self.ext_entries.is_empty() {
            // Capability extensions are tucked under a namespaced key so the on-disk
            // wire layout (header + JSON metadata + tensor registry) stays unchanged.
            obj.insert(
                "grim.ext.entries".into(),
                serde_json::Value::Array(
                    self.ext_entries
                        .iter()
                        .map(crate::spec::GrimTensorExt::to_json)
                        .collect(),
                ),
            );
        }
        if let Some(ref gguf) = self.gguf_metadata {
            let mut gguf_obj = serde_json::Map::new();
            for (k, v) in gguf {
                gguf_obj.insert(k.clone(), gguf_value_to_json(v));
            }
            obj.insert("_gguf_metadata".into(), serde_json::Value::Object(gguf_obj));
        }
        if let Some(id) = &self.rotation_id {
            obj.insert("rotation_id".into(), serde_json::Value::String(id.clone()));
        }
        if let Some(bytes) = &self.rotation_inverse {
            obj.insert(
                "rotation_inverse".into(),
                serde_json::Value::Array(
                    bytes
                        .iter()
                        .map(|b| serde_json::Value::Number((*b).into()))
                        .collect(),
                ),
            );
        }
        if let Some(method) = &self.recon_method {
            obj.insert(
                "recon_method".into(),
                serde_json::Value::String(method.clone()),
            );
        }
        if let Some(rank) = self.recon_rank {
            obj.insert("recon_rank".into(), serde_json::Value::Number(rank.into()));
        }
        if let Some(method) = &self.kv_method {
            obj.insert(
                "kv_method".into(),
                serde_json::Value::String(method.clone()),
            );
        }
        if let Some(bpw) = self.kv_bpw {
            obj.insert(
                "kv_bpw".into(),
                serde_json::Value::Number(
                    serde_json::Number::from_f64(bpw as f64)
                        .unwrap_or_else(|| serde_json::Number::from(0)),
                ),
            );
        }
        if let Some(dtype) = &self.preferred_dtype {
            obj.insert(
                "preferred_dtype".into(),
                serde_json::Value::String(dtype.clone()),
            );
        }
        if let Some(gemm) = &self.gemm_backend {
            obj.insert(
                "gemm_backend".into(),
                serde_json::Value::String(gemm.clone()),
            );
        }
        if let Some(fp8) = self.fp8 {
            obj.insert("fp8".into(), serde_json::Value::Bool(fp8));
        }
        if let Some(strategy) = &self.multi_gpu_strategy {
            obj.insert(
                "multi_gpu_strategy".into(),
                serde_json::Value::String(strategy.clone()),
            );
        }
        serde_json::Value::Object(obj)
    }

    /// Deserialize from a JSON object produced by [`to_json`](Self::to_json).
    /// Missing keys fall back to [`Default`] values, so a partial or empty JSON object yields.
    pub fn from_json(value: &serde_json::Value) -> Self {
        let empty = serde_json::Map::new();
        let obj = value.as_object().unwrap_or(&empty);

        let magic = obj.get("magic").and_then(|v| v.as_str()).map(String::from);
        let quant_version = obj
            .get("quant_version")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let profile = obj
            .get("rocml_profile")
            .and_then(|v| v.as_str())
            .map(GrimRocmlProfile::parse)
            .unwrap_or_default();
        let wavefront_size = obj
            .get("wavefront_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or_else(|| profile.wavefront_size());
        let target_gcn = obj
            .get("target_gcn")
            .and_then(|v| v.as_str())
            .map(String::from);
        let block_size = obj
            .get("block_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let lds_size = obj
            .get("lds_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let tensor_core_enabled = obj
            .get("tensor_core_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let quant_method = obj
            .get("quant_method")
            .and_then(|v| v.as_str())
            .map(String::from);
        let calibration_dataset = obj
            .get("calibration_dataset")
            .and_then(|v| v.as_str())
            .map(String::from);
        let quant_overrides = obj
            .get("quant_overrides")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(override_from_json).collect())
            .unwrap_or_default();
        let rco_allocation = obj
            .get("rco_allocation")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(override_from_json).collect());
        let rco_allocation_provenance = obj
            .get("rco_allocation_provenance")
            .and_then(|v| v.as_str())
            .map(String::from);
        let calibration_scores = obj.get("calibration_scores").and_then(|v| v.as_array()).map(
            |arr| {
                arr.iter()
                    .filter_map(|e| {
                        Some((
                            e.get("name")?.as_str()?.to_string(),
                            e.get("score")?.as_f64()? as f32,
                        ))
                    })
                    .collect::<Vec<(String, f32)>>()
            },
        );
        let train_quant_mode = obj
            .get("train_quant_mode")
            .and_then(|v| v.as_str())
            .and_then(GrimTrainQuantMode::parse);
        let train_fusion_ops = obj
            .get("train_fusion_ops")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .filter_map(GrimFusionOp::parse)
                    .collect()
            })
            .unwrap_or_default();
        let rocm_fusion_ops = obj
            .get("rocm_fusion_ops")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .filter_map(GrimFusionOp::parse)
                    .collect()
            })
            .unwrap_or_default();
        let xnack_enabled = obj.get("xnack_enabled").and_then(|v| v.as_bool());
        let kv_layout_optimized = obj.get("kv_layout_optimized").and_then(|v| v.as_bool());
        let has_kv_registry = obj.get("has_kv_registry").and_then(|v| v.as_bool());
        let rotation_id = obj
            .get("rotation_id")
            .and_then(|v| v.as_str())
            .map(String::from);
        let rotation_inverse = obj
            .get("rotation_inverse")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as u8))
                    .collect()
            });
        let recon_method = obj
            .get("recon_method")
            .and_then(|v| v.as_str())
            .map(String::from);
        let recon_rank = obj
            .get("recon_rank")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let kv_method = obj
            .get("kv_method")
            .and_then(|v| v.as_str())
            .map(String::from);
        let kv_bpw = obj.get("kv_bpw").and_then(|v| v.as_f64()).map(|v| v as f32);
        let preferred_dtype = obj
            .get("preferred_dtype")
            .and_then(|v| v.as_str())
            .map(String::from);
        let gemm_backend = obj
            .get("gemm_backend")
            .and_then(|v| v.as_str())
            .map(String::from);
        let fp8 = obj.get("fp8").and_then(|v| v.as_bool());
        let multi_gpu_strategy = obj
            .get("multi_gpu_strategy")
            .and_then(|v| v.as_str())
            .map(String::from);
        let ext_entries = obj
            .get("grim.ext.entries")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(crate::spec::GrimTensorExt::from_json)
                    .collect()
            })
            .unwrap_or_default();

        let gguf_metadata = obj
            .get("_gguf_metadata")
            .and_then(|v| v.as_object())
            .map(|gguf_obj| {
                gguf_obj
                    .iter()
                    .filter_map(|(k, v)| Some((k.clone(), gguf_value_from_json(v)?)))
                    .collect::<HashMap<String, GgufValue>>()
            });

        GrimMetadata {
            magic,
            quant_version,
            rocml_profile: profile,
            wavefront_size,
            target_gcn,
            target_weight_format: None,
            block_size,
            lds_size,
            tensor_core_enabled,
            quant_method,
            calibration_dataset,
            quant_overrides,
            rco_allocation,
            rco_allocation_provenance,
            calibration_scores,
            train_quant_mode,
            train_fusion_ops,
            rocm_fusion_ops,
            xnack_enabled,
            kv_layout_optimized,
            has_kv_registry,
            rotation_id,
            rotation_inverse,
            recon_method,
            recon_rank,
            kv_method,
            kv_bpw,
            preferred_dtype,
            gemm_backend,
            fp8,
            multi_gpu_strategy,
            ext_entries,
            gguf_metadata,
        }
    }
}

/// Canonical `GrimLayoutHint` spelling — shared by the GGUF sidecar array and
/// the native JSON layer so the two carriers cannot drift apart.
fn layout_hint_tag(hint: Option<&GrimLayoutHint>) -> &'static str {
    match hint {
        Some(GrimLayoutHint::WavefrontTiled) => "wavefront-tiled",
        Some(GrimLayoutHint::BlockSparse) => "block-sparse",
        None => "none",
    }
}

fn layout_hint_from_tag(tag: &str) -> Option<GrimLayoutHint> {
    match tag {
        "wavefront-tiled" => Some(GrimLayoutHint::WavefrontTiled),
        "block-sparse" => Some(GrimLayoutHint::BlockSparse),
        _ => None,
    }
}

/// Serialize a [`GrimQuantOverride`] to JSON for the native metadata layer.
fn override_to_json(ov: &GrimQuantOverride) -> serde_json::Value {
    serde_json::json!({
        "tensor_name": ov.tensor_name,
        "effective_bpw": ov.effective_bpw,
        "override_dtype": ov.override_dtype.tag(),
        "importance_score": ov.importance_score,
        "layout_hint": match ov.layout_hint {
            Some(GrimLayoutHint::WavefrontTiled) => "wavefront-tiled",
            Some(GrimLayoutHint::BlockSparse) => "block-sparse",
            None => "none",
        }
    })
}

/// Deserialize a [`GrimQuantOverride`] from JSON.
fn override_from_json(value: &serde_json::Value) -> Option<GrimQuantOverride> {
    let tensor_name = value.get("tensor_name")?.as_str()?.to_string();
    let effective_bpw = value.get("effective_bpw")?.as_u64()? as u32;
    let override_dtype_tag = value.get("override_dtype")?.as_u64()? as u32;
    let override_dtype = GgufDType::from_tag(override_dtype_tag)?;
    let importance_score = value
        .get("importance_score")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let layout_hint = value
        .get("layout_hint")
        .and_then(|v| v.as_str())
        .and_then(|s| match s {
            "wavefront-tiled" => Some(GrimLayoutHint::WavefrontTiled),
            "block-sparse" => Some(GrimLayoutHint::BlockSparse),
            _ => None,
        });

    Some(GrimQuantOverride {
        tensor_name,
        effective_bpw,
        override_dtype,
        importance_score,
        layout_hint,
    })
}

/// Decode `grim.quant_overrides` from a GGUF `Array` metadata value.
/// Each entry in the array is itself a GGUF `Array` of `[name, effective_bpw, override_dtype, importance_score]`.
fn read_grim_quant_overrides(value: &GgufValue) -> Option<Vec<GrimQuantOverride>> {
    let arr = value.as_array()?;
    let mut overrides = Vec::with_capacity(arr.len());
    for entry in arr {
        let inner = match entry.as_array() {
            Some(a) => a,
            None => {
                eprintln!("[grim-format] skipping malformed quant override entry (not an array)");
                continue;
            }
        };
        if inner.len() < 4 {
            eprintln!("[grim-format] skipping quant override entry with < 4 fields");
            continue;
        }
        let tensor_name = match inner[0].as_str() {
            Some(s) => s.to_string(),
            None => {
                eprintln!("[grim-format] skipping quant override entry with non-string name");
                continue;
            }
        };
        let effective_bpw = match inner[1].as_u32() {
            Some(v) => v,
            None => {
                eprintln!(
                    "[grim-format] skipping quant override '{tensor_name}': invalid effective_bpw"
                );
                continue;
            }
        };
        let override_dtype_tag = match inner[2].as_u32() {
            Some(v) => v,
            None => {
                eprintln!(
                    "[grim-format] skipping quant override '{tensor_name}': invalid override dtype tag"
                );
                continue;
            }
        };
        let override_dtype = match GgufDType::from_tag(override_dtype_tag) {
            Some(d) => d,
            None => {
                eprintln!(
                    "[grim-format] skipping quant override '{tensor_name}': unknown dtype tag {override_dtype_tag}"
                );
                continue;
            }
        };
        let importance_score = inner[3].as_f32().unwrap_or(0.0);

        let layout_hint = inner.get(4).and_then(|v| v.as_str()).and_then(|s| match s {
            "wavefront-tiled" => Some(GrimLayoutHint::WavefrontTiled),
            "block-sparse" => Some(GrimLayoutHint::BlockSparse),
            _ => None,
        });

        overrides.push(GrimQuantOverride {
            tensor_name,
            effective_bpw,
            override_dtype,
            importance_score,
            layout_hint,
        });
    }
    Some(overrides)
}

fn read_grim_fusion_ops(value: &GgufValue) -> Option<Vec<GrimFusionOp>> {
    let values = value.as_array()?;
    Some(
        values
            .iter()
            .filter_map(|v| v.as_str())
            .filter_map(GrimFusionOp::parse)
            .collect(),
    )
}

fn read_bool(value: &GgufValue) -> Option<bool> {
    match value {
        GgufValue::Bool(v) => Some(*v),
        _ => None,
    }
}

/// Loader that reads from a reader and returns parsed GGUF structure.
pub fn read_gguf<R: Read + Seek>(mut reader: R) -> Result<GgufFile> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    let magic = u32::from_le_bytes(buf);
    if magic != GGUF_MAGIC {
        return Err(Error::Backend(format!(
            "not a GGUF file: magic {:#010x}",
            magic
        )));
    }
    reader.read_exact(&mut buf[..4])?;
    let version = u32::from_le_bytes(buf);
    if version != 2 && version != 3 {
        return Err(Error::Backend(format!(
            "unsupported GGUF version {version}, expected 2 or 3"
        )));
    }
    let tensor_count = read_u64_le(&mut reader)?;
    let metadata_kv_count = read_u64_le(&mut reader)?;

    if tensor_count > 1_000_000 {
        return Err(Error::Backend(format!(
            "GGUF header tensor_count {tensor_count} exceeds safety limit"
        )));
    }
    if metadata_kv_count > 1_000_000 {
        return Err(Error::Backend(format!(
            "GGUF header metadata_kv_count {metadata_kv_count} exceeds safety limit"
        )));
    }

    let mut metadata = HashMap::with_capacity((metadata_kv_count as usize).min(10_000));
    for _ in 0..metadata_kv_count {
        let key = read_gguf_string(&mut reader)?;
        let value = read_gguf_value(&mut reader)?;
        metadata.insert(key, value);
    }
    let mut tensors = Vec::with_capacity((tensor_count as usize).min(10_000));
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut reader)?;
        let n_dims = read_u32_le(&mut reader)?;
        if n_dims > 16 {
            return Err(Error::Backend(format!(
                "GGUF tensor n_dims {n_dims} exceeds maximum allowed rank (16)"
            )));
        }
        let mut dims: Vec<u64> = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64_le(&mut reader)?);
        }
        // Read the tensor data type (GGUF ≥ v2 stores dtype per tensor)
        let dtype_tag = read_u32_le(&mut reader)?;
        let dtype = GgufDType::from_tag(dtype_tag)
            .ok_or_else(|| Error::Backend(format!("unknown GGUF dtype tag {dtype_tag}")))?;
        let offset = read_u64_le(&mut reader)?;
        // Compute size using the dtype's BLOCK layout (per gguf-main/src/lib.rs):
        //   size_bytes = (params × type_size_per_block) / block_size
        let block_size = dtype.block_size();
        let type_size = dtype.type_size_per_block();
        let params: u64 = dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "GGUF tensor '{name}' dimension product overflowed u64"
                ))
            })?;
        let size_bytes: u64 = if block_size == 1 {
            params.checked_mul(type_size).ok_or_else(|| {
                Error::Backend(format!("GGUF tensor '{name}' byte size overflowed u64"))
            })?
        } else if type_size == 0 {
            // Unimplemented/unsupported dtype - don't silently produce a zero-byte tensor (which loads as empty data with no error anywhere in the chain).
            // [P1-22 fix: error on Q4_2/Q8_1Hx instead of silent zero bytes.]
            return Err(Error::Backend(format!(
                "GGUF tensor '{name}': dtype {:?} has no implemented block size — \
                 cannot compute byte size",
                dtype
            )));
        } else {
            params
                .checked_mul(type_size)
                .map(|total| total / block_size)
                .ok_or_else(|| {
                    Error::Backend(format!("GGUF tensor '{name}' byte size overflowed u64"))
                })?
        };
        tensors.push(GgufTensorInfo {
            name,
            dims,
            offset,
            size_bytes,
            dtype,
        });
    }
    // data_start is at current reader position aligned to general.alignment (default 32)
    let pos = reader.stream_position()?;
    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| match v {
            GgufValue::Uint32(a) => Some(*a as u64),
            GgufValue::Uint64(a) => Some(*a),
            GgufValue::Uint16(a) => Some(*a as u64),
            GgufValue::Uint8(a) => Some(*a as u64),
            GgufValue::Int32(a) if *a > 0 => Some(*a as u64),
            GgufValue::Int64(a) if *a > 0 => Some(*a as u64),
            _ => None,
        })
        .unwrap_or(32);
    let data_start = if alignment > 0 && (alignment & (alignment - 1)) == 0 {
        let mask = alignment - 1;
        (pos + mask) & !mask
    } else {
        (pos + 31) & !31
    };

    Ok(GgufFile {
        version,
        tensor_count,
        metadata,
        tensors,
        data_start,
    })
}

/// Read one tensor's raw bytes from a GGUF-backed file.
pub fn read_tensor_bytes<R: Read + Seek>(
    reader: &mut R,
    file: &GgufFile,
    info: &GgufTensorInfo,
) -> Result<Vec<u8>> {
    let start = file.data_start.checked_add(info.offset).ok_or_else(|| {
        Error::Backend(format!("GGUF tensor '{}' start offset overflow", info.name))
    })?;
    // Derive the length from the dtype rather than trusting the header's cached
    // `size_bytes`: callers that correct a wrong dtype tag (via an override)
    // need the length to follow the corrected dtype, and for an honest tensor the
    // recomputation is identical.
    let size_u64 = expected_tensor_bytes(info.dtype, &info.dims).unwrap_or(info.size_bytes);
    let size = size_u64 as usize;
    let end = start.checked_add(size_u64).ok_or_else(|| {
        Error::Backend(format!("GGUF tensor '{}' end offset overflow", info.name))
    })?;
    let file_len = reader.seek(SeekFrom::End(0))?;
    if end > file_len {
        return Err(Error::Backend(format!(
            "GGUF tensor '{}' offset {}..{} exceeds file length {}",
            info.name, start, end, file_len
        )));
    }
    reader.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; size];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

// ---------- low-level helpers ----------

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64_le(r)?;
    if len > 64 * 1024 * 1024 {
        return Err(Error::Backend(format!(
            "GGUF string length {len} exceeds safety limit of 64MB"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| Error::Backend(format!("GGUF string not valid UTF-8: {e}")))
}

fn read_gguf_value<R: Read>(r: &mut R) -> Result<GgufValue> {
    let tag = read_u32_le(r)?;
    read_gguf_value_with_tag(r, tag, 0)
}

/// Read a single GGUF metadata value given its type tag.
/// GGUF stores scalars at their natural byte widths (UINT8/INT8/BOOL = 1 byte, UINT16/INT16 = 2,.
fn read_gguf_value_with_tag<R: Read>(r: &mut R, tag: u32, depth: u32) -> Result<GgufValue> {
    match tag {
        // GGUF metadata value type tags
        0 => Ok(GgufValue::Uint8({
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            buf[0]
        })),
        1 => Ok(GgufValue::Int8({
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            i8::from_le_bytes(buf)
        })),
        2 => Ok(GgufValue::Uint16({
            let mut buf = [0u8; 2];
            r.read_exact(&mut buf)?;
            u16::from_le_bytes(buf)
        })),
        3 => Ok(GgufValue::Int16({
            let mut buf = [0u8; 2];
            r.read_exact(&mut buf)?;
            i16::from_le_bytes(buf)
        })),
        4 => Ok(GgufValue::Uint32(read_u32_le(r)?)),
        5 => Ok(GgufValue::Int32({
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            i32::from_le_bytes(buf)
        })),
        6 => Ok(GgufValue::Float32({
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            f32::from_le_bytes(buf)
        })),
        7 => Ok(GgufValue::Bool({
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            buf[0] != 0
        })),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        9 => {
            // Array: element type tag (u32) + count (u64) + `count` raw elements of that type (no per-element tag).
            // Elements may themselves be arrays (nested), so recurse on the element tag.
            if depth >= MAX_GGUF_ARRAY_NESTING_DEPTH {
                return Err(Error::Backend(format!(
                    "GGUF array nesting exceeds max depth of {MAX_GGUF_ARRAY_NESTING_DEPTH}"
                )));
            }
            let elem_tag = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            if count > 10_000_000 {
                return Err(Error::Backend(format!(
                    "GGUF array count {count} exceeds safety limit of 10M elements"
                )));
            }
            let mut items = Vec::with_capacity((count as usize).min(100_000));
            for _ in 0..count {
                items.push(read_gguf_value_with_tag(r, elem_tag, depth + 1)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::Uint64(read_u64_le(r)?)),
        11 => Ok(GgufValue::Int64({
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            i64::from_le_bytes(buf)
        })),
        12 => Ok(GgufValue::Float64({
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            f64::from_le_bytes(buf)
        })),
        t => Err(Error::Backend(format!("unknown GGUF metadata tag {t}"))),
    }
}

static WARNED_DTYPE_F64: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WARNED_DTYPE_INT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Warn once when a GGUF dtype loses precision under the canonical grim
/// dtype mapping (value precision is not preserved).
fn warn_dtype_lossy(kind: &str, flag: &std::sync::atomic::AtomicBool) {
    if !flag.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[grim-format] GGUF dtype {kind} is lossy under the canonical grim dtype mapping — \
             value precision is not preserved"
        );
    }
}

/// Canonical GGUF dtype → grim `DType` mapping, preserving quantization storage.
/// This is the single source of truth for how GGUF tensor dtypes map to grim's.
pub fn map_gguf_dtype_to_storage(gguf_dtype: GgufDType) -> DType {
    match gguf_dtype {
        GgufDType::F32 => DType::F32,
        GgufDType::F16 => DType::F16,
        GgufDType::F64 => {
            warn_dtype_lossy("F64", &WARNED_DTYPE_F64);
            DType::F32
        }
        GgufDType::I8 => DType {
            arith: grim_tensor::ArithType::U8,
            storage: Storage::Native,
        },
        GgufDType::I16 | GgufDType::I32 | GgufDType::I64 => {
            warn_dtype_lossy("I16/I32/I64", &WARNED_DTYPE_INT);
            DType::F32
        }
        GgufDType::Q2K => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q2K),
        },
        GgufDType::Q3K => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q3K),
        },
        GgufDType::Q4K => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q4K),
        },
        // Legacy block quants. Q4_0 gets its own storage: it is 18 B per 32
        // weights (f16 scale, bias 8), NOT the 144 B per 256 super-block of
        // Q4_K, so typing it as KQuant(Q4K) sliced and decoded every payload
        // with the wrong geometry. Q4_1/Q4_2 (20 B) and Q5_0/Q5_1 (22/24 B)
        // have their own zero conventions and no decoder here, so they carry
        // correct geometry and refuse to decode rather than masquerading as
        // K-quant.
        GgufDType::Q4_0 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Q4_0),
        },
        // Q4_1 now has a decoder (grim_quant::dequant_q4_1); it was Unsupported
        // until the Llama-3.2-1B-Q4_1 fixture needed it (plan Phase M, cond 1).
        GgufDType::Q4_1 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Q4_1),
        },
        GgufDType::Q4_2 | GgufDType::Q5_0 | GgufDType::Q5_1 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Unsupported(grim_tensor::dtype::UnsupportedFormat {
                name: match gguf_dtype {
                    GgufDType::Q4_2 => "Q4_2",
                    GgufDType::Q5_0 => "Q5_0",
                    _ => "Q5_1",
                },
                block_size: Some(32),
                bytes_per_block: Some(match gguf_dtype {
                    GgufDType::Q4_1 | GgufDType::Q4_2 => 20,
                    GgufDType::Q5_0 => 22,
                    _ => 24,
                }),
                reason: format!("{gguf_dtype:?} has no decoder in grim"),
            }),
        },
        GgufDType::Q5K => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q5K),
        },
        GgufDType::Q6K => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q6K),
        },
        GgufDType::Q8K | GgufDType::Q8_0 | GgufDType::Q8_1 | GgufDType::Q8_1Hx => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q80),
        },
        GgufDType::IQ4_NL => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ4NL),
        },
        GgufDType::IQ4_XS => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ4XS),
        },
        GgufDType::IQ3_XXS => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ3XXS),
        },
        GgufDType::IQ3_S => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ3S),
        },
        GgufDType::IQ2_XXS => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ2XXS),
        },
        GgufDType::IQ2_XS => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ2XS),
        },
        // IQ1_S/IQ1_M have their OWN block geometries (50/56 B per 256 per
        // ggml-common.h:429/:437) — aliasing them to IQ2S (66 B/256) made the
        // IQ2S GPU kernel read 18-32% past the tensor allocation, which the
        // 27B Swift-1.5 artifact (4x IQ1_M + 4x IQ1_S) exposed as a
        // `Page not present` memory access fault at the first forward.
        GgufDType::IQ2_S => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ2S),
        },
        GgufDType::IQ1_S => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ1S),
        },
        GgufDType::IQ1_M => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ1M),
        },
        GgufDType::BF16 => DType::BF16,
        GgufDType::MXFP4 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::FloatPack(FloatPackScheme::MxFp4),
        },
        GgufDType::NVFP4 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::FloatPack(FloatPackScheme::NutFp4),
        },
        GgufDType::GsqRco3p5 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::GsqRco3p5),
        },
        // Upstream `Q2_0` (tag 42), NOT GSQRCO. Both pack 64 weights into 18 bytes
        // (2.25 bpw), but their codebooks differ by one level: upstream is
        // `y = (q - 1) * d` over `{-1, 0, +1, +2}`, GSQRCO is `y = (q - 2) * d`
        // over `{-2, -1, 0, +1}`. Confusing the two yields finite, plausible,
        // wrong weights, so they get separate schemes.
        //
        // This is the tag the Qwen3.8-Flash-Next GSQ-RCO-3.5bit release writes
        // for 62 expert tensors. Upstream llama.cpp reads that file with
        // `dequantize_row_q2_0` and scores ppl 2.502
        // (`plans/eval/qwen4exp-reference-ppl-2026-09-26.json`), which is what
        // identifies the payload as `Q2_0` rather than GSQRCO.
        GgufDType::Q2_0 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q2_0),
        },
        // Prism-private formats: parsed and sized correctly so a checkpoint
        // using them fails later with a clear "not implemented" naming the
        // format, rather than an unknown-tag parse failure here. They are
        // deliberately NOT given a KQuant scheme, so no existing fused kernel
        // can be selected for them by accident.
        // ---- grim-native Raven/Crow ------------------------------------
        //
        // WhiteRaven is the only one with a real loader. Its payload is FP8
        // E4M3 codes in 16x16-blocked order, which is exactly what
        // `Storage::FloatPack(Fp8Blocked16)` means to every downstream
        // consumer: `varbuilder::dequant_to_f32` unblocks, the ROCm dispatch
        // routes to `grim_wmma_gemm_fp8_e4m3_blocked`, and the host fallbacks
        // (CPU, Vulkan, grim-format) unblock before decoding.
        //
        // `arith: U8` is load-bearing: the codes ARE the bytes, and declaring
        // F32 (as the older Fp8 tag does) invites a consumer to reinterpret
        // them as floats.
        GgufDType::WhiteRaven => DType {
            arith: grim_tensor::ArithType::U8,
            storage: Storage::FloatPack(FloatPackScheme::Fp8Blocked16),
        },
        // Raven: dense FP8 E4M3, the same bare-code plane [`Self::WhiteRaven`]
        // permutes into 16x16 blocks. A source carrying it runs today: the
        // ROCm dispatch routes `FloatPack(Fp8)` to the dot4 GEMV at m=1 and
        // the MFMA fused-dequant path at m>1.
        GgufDType::Raven => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::FloatPack(FloatPackScheme::Fp8),
        },
        // WhiteCrow: W4A4 OSTQuant u4×u4, group-128. The blob is three
        // u64-length-prefixed streams ([qw][sc][zr]); `Storage::
        // W4A4OstQuant` feeds the sudot8 GEMM on gfx12 through the ROCm
        // dispatch.
        GgufDType::WhiteCrow => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::W4A4OstQuant(grim_tensor::dtype::OstQuantConfig {
                group_size: 128,
            }),
        },
        // GreyRaven 2:4: E4M3 survivors plus per-group position metadata,
        // 4.75 bpw. `Storage::Block(Fp8Sparse24)` decodes on the host via
        // `dequant_grey_raven`; the production SWMMAC kernel is still the
        // probe, so GPU dispatch refuses while host decode serves.
        GgufDType::GreyRaven => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Sparse24),
        },
        // GreyRaven-HW tiled: the kernel-consumable arrangement (frag order +
        // sidx words). Served ONLY through .grim (explicit payload sizes):
        // GGUF-direct refuses below because a stock reader must never accept
        // tag 673, and grim's own GGUF reader cannot validate the tile
        // tiling from byte counts alone.
        GgufDType::GreyRavenHw => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Sparse24Hw),
        },
        // ForestRaven: symmetric per-output-row absmax INT8 in the framed
        // blob (`[u64 codes_len][codes][u64 scales_len][scales]`). This IS the
        // storage the format lives in -- but only the .grim reader can serve
        // it, because the .grim entry carries an explicit payload size while
        // the GGUF reader derives lengths from fixed block geometry, which
        // row-scaled framing has none of. `GgufProvider` refuses tag 672
        // below with a message pointing at `.grim`; `GrimProvider` serves it
        // through the quant_override of the same tag.
        GgufDType::ForestRaven => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Int8PerChannel),
        },
        // Task 10.5: Prism PQ2_0 (tag 142) has a device kernel —
        // `grim_dot4_pq2_0_q80_gemv` (geometry clone of the Q2_0 dot4 arm at
        // 128-weight blocks) and a host decoder (`grim_quant::dequant_pq2_0`).
        // Served as a real block dtype so Bonsai-27B loads without a 108 GB
        // f32 expansion. The other Prism tags stay refused.
        GgufDType::PQ2_0 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Pq2_0),
        },
        GgufDType::PTQ1_0
        | GgufDType::TQ1_0
        | GgufDType::TQ2_0
        | GgufDType::Q1_0 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Unsupported(grim_tensor::dtype::UnsupportedFormat {
                name: gguf_dtype.display_name(),
                block_size: Some(gguf_dtype.block_size() as usize),
                bytes_per_block: Some(gguf_dtype.type_size_per_block() as usize),
                reason: format!(
                    "Prism-private quant format {} (GGUF tag {}) is recognized and \
                     decodable via grim_quant::dequant_{}, but no GPU/CPU Storage \
                     backend is wired up for it. Re-quantize to a supported type \
                     (Q2_0 tag 42, Q4_K, Q8_0) or add a Storage implementation.",
                    gguf_dtype.display_name(),
                    gguf_dtype.tag(),
                    gguf_dtype.display_name().to_lowercase(),
                ),
            }),
        },
    }
}

impl GgufDType {
    /// Check whether `out_dim` can be evenly split into `world_size` shards
    /// without breaking GGUF block-quant alignment.
    pub fn block_boundary_valid(self, out_dim: usize, world_size: usize) -> bool {
        if world_size == 0 {
            return false;
        }
        if out_dim % world_size != 0 {
            return false;
        }
        let shard_dim = out_dim / world_size;
        let bsize = self.block_size() as usize;
        if bsize <= 1 {
            return true;
        }
        shard_dim % bsize == 0
    }
}

/// GGUF dtype → `(DType, effective_bpw)` for provenance tracking.
/// Delegates to [`map_gguf_dtype_to_storage`] for the DType, then attaches the effective bits-per-weight as provenance metadata.
pub fn map_gguf_dtype_to_grim(gguf_dtype: GgufDType) -> (DType, Option<u32>) {
    let dtype = map_gguf_dtype_to_storage(gguf_dtype);
    let bpw = match gguf_dtype {
        GgufDType::F32 | GgufDType::F64 | GgufDType::I32 | GgufDType::I64 => None,
        GgufDType::F16 | GgufDType::BF16 | GgufDType::I16 => Some(16),
        GgufDType::I8 => Some(8),
        GgufDType::Q4_0
        | GgufDType::Q4_1
        | GgufDType::Q4_2
        | GgufDType::Q4K
        | GgufDType::IQ4_NL
        | GgufDType::IQ4_XS
        | GgufDType::MXFP4
        | GgufDType::NVFP4
        // grim-native: WhiteCrow is 4-bit plus per-group scale/zero overhead,
        // so its true density is 4.18 bpw, not 4. Claiming exactly 4 would
        // understate VRAM.
        | GgufDType::WhiteCrow => Some(4),
        GgufDType::Raven
        | GgufDType::WhiteRaven
        | GgufDType::ForestRaven
        | GgufDType::GreyRaven => Some(8),
        // HW-tiled: 260 B per 512 weights = 4.0625 bpw. Reports 4 (whole
        // weights); the true density lives in grim_native_bpw, same split
        // as the WhiteCrow arm above.
        GgufDType::GreyRavenHw => Some(4),
        GgufDType::Q5_0 | GgufDType::Q5_1 | GgufDType::Q5K => Some(5),
        GgufDType::Q6K => Some(6),
        GgufDType::Q2K
        | GgufDType::IQ2_XXS
        | GgufDType::IQ2_XS
        | GgufDType::IQ2_S
        | GgufDType::GsqRco3p5
        | GgufDType::PQ2_0
        | GgufDType::PTQ1_0
        | GgufDType::TQ2_0
        | GgufDType::Q2_0 => Some(2),
        GgufDType::Q3K | GgufDType::IQ3_XXS | GgufDType::IQ3_S => Some(3),
        GgufDType::IQ1_S | GgufDType::IQ1_M | GgufDType::TQ1_0 | GgufDType::Q1_0 => Some(1),
        GgufDType::Q8_0 | GgufDType::Q8_1 | GgufDType::Q8_1Hx | GgufDType::Q8K => Some(8),
    };
    (dtype, bpw)
}

/// Enum extension to determine if a GGUF dtype is quantized.
impl GgufDType {
    pub fn is_quantized(self) -> bool {
        matches!(
            self,
            GgufDType::Q4_0
                | GgufDType::Q4_1
                | GgufDType::Q4_2
                | GgufDType::Q5_0
                | GgufDType::Q5_1
                | GgufDType::Q8_0
                | GgufDType::Q8_1
                | GgufDType::Q8_1Hx
                | GgufDType::Q2K
                | GgufDType::Q3K
                | GgufDType::Q4K
                | GgufDType::Q5K
                | GgufDType::Q6K
                | GgufDType::Q8K
                | GgufDType::IQ4_NL
                | GgufDType::IQ4_XS
                | GgufDType::IQ3_XXS
                | GgufDType::IQ3_S
                | GgufDType::IQ2_XXS
                | GgufDType::IQ2_XS
                | GgufDType::IQ2_S
                | GgufDType::IQ1_S
                | GgufDType::IQ1_M
                | GgufDType::MXFP4
                | GgufDType::NVFP4
                | GgufDType::GsqRco3p5
                | GgufDType::TQ1_0
                | GgufDType::TQ2_0
                | GgufDType::Q1_0
                | GgufDType::Q2_0
        )
    }

    /// Returns the GGUF display name for this dtype.
    pub fn display_name(self) -> &'static str {
        match self {
            GgufDType::F32 => "F32",
            GgufDType::F16 => "F16",
            GgufDType::BF16 => "BF16",
            GgufDType::F64 => "F64",
            GgufDType::I8 => "I8",
            GgufDType::I16 => "I16",
            GgufDType::I32 => "I32",
            GgufDType::I64 => "I64",
            GgufDType::WhiteCrow => "WhiteCrow",
            GgufDType::Raven => "Raven",
            GgufDType::WhiteRaven => "WhiteRaven",
            GgufDType::GreyRaven => "GreyRaven",
            GgufDType::GreyRavenHw => "GreyRavenHw",
            GgufDType::ForestRaven => "ForestRaven",
            GgufDType::Q4_0 => "Q4_0",
            GgufDType::Q4_1 => "Q4_1",
            GgufDType::Q4_2 => "Q4_2",
            GgufDType::Q5_0 => "Q5_0",
            GgufDType::Q5_1 => "Q5_1",
            GgufDType::Q8_0 => "Q8_0",
            GgufDType::Q8_1 => "Q8_1",
            GgufDType::Q8_1Hx => "Q8_1Hx",
            GgufDType::Q2K => "Q2_K",
            GgufDType::Q3K => "Q3_K",
            GgufDType::Q4K => "Q4_K",
            GgufDType::Q5K => "Q5_K",
            GgufDType::Q6K => "Q6_K",
            GgufDType::Q8K => "Q8_K",
            GgufDType::IQ4_NL => "IQ4_NL",
            GgufDType::IQ4_XS => "IQ4_XS",
            GgufDType::IQ3_XXS => "IQ3_XXS",
            GgufDType::IQ3_S => "IQ3_S",
            GgufDType::IQ2_XXS => "IQ2_XXS",
            GgufDType::IQ2_XS => "IQ2_XS",
            GgufDType::IQ2_S => "IQ2_S",
            GgufDType::IQ1_S => "IQ1_S",
            GgufDType::IQ1_M => "IQ1_M",
            GgufDType::Q1_0 => "Q1_0",
            GgufDType::Q2_0 => "Q2_0",
            GgufDType::TQ1_0 => "TQ1_0",
            GgufDType::TQ2_0 => "TQ2_0",
            GgufDType::MXFP4 => "MXFP4",
            GgufDType::NVFP4 => "NVFP4",
            // NOT "Q2_0": same geometry, different codebook ((q-2) vs (q-1)) and
            // a private tag (81) — a metadata dump must be able to tell them apart.
            GgufDType::GsqRco3p5 => "GsqRco3p5",
            GgufDType::PQ2_0 => "PQ2_0",
            GgufDType::PTQ1_0 => "PTQ1_0",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_metadata() -> GrimMetadata {
        GrimMetadata {
            magic: Some("grim-v1".into()),
            quant_version: Some(1),
            rocml_profile: GrimRocmlProfile::Rdna3,
            wavefront_size: 64,
            target_gcn: Some("gfx1100".into()),
            target_weight_format: None,
            block_size: Some(256),
            lds_size: Some(32768),
            tensor_core_enabled: true,
            quant_method: Some("evopress-gptq".into()),
            calibration_dataset: Some("wikitext".into()),
            quant_overrides: vec![GrimQuantOverride {
                tensor_name: "model.layers.0.wq".into(),
                effective_bpw: 4,
                override_dtype: GgufDType::Q4K,
                importance_score: 0.42,
                layout_hint: Some(GrimLayoutHint::WavefrontTiled),
            }],
            rco_allocation: Some(vec![
                GrimQuantOverride {
                    tensor_name: "model.layers.0.wq".into(),
                    effective_bpw: 4,
                    override_dtype: GgufDType::Q4K,
                    importance_score: 0.42,
                    layout_hint: Some(GrimLayoutHint::WavefrontTiled),
                },
                GrimQuantOverride {
                    tensor_name: "model.layers.1.wo".into(),
                    effective_bpw: 2,
                    override_dtype: GgufDType::GsqRco3p5,
                    importance_score: 0.11,
                    layout_hint: None,
                },
            ]),
            rco_allocation_provenance: Some("search target_bpw=2.10 tensors=2".into()),
            calibration_scores: Some(vec![
                ("model.layers.0.wq".to_string(), 0.42),
                ("model.layers.1.wo".to_string(), 0.11),
            ]),
            train_quant_mode: Some(GrimTrainQuantMode::Bf16),
            train_fusion_ops: vec![GrimFusionOp::RmsNormMatMul],
            rocm_fusion_ops: vec![GrimFusionOp::QkvAttention],
            xnack_enabled: Some(false),
            kv_layout_optimized: Some(true),
            has_kv_registry: Some(true),
            rotation_id: Some("gyrot".into()),
            rotation_inverse: Some(vec![1, 2, 3]),
            recon_method: Some("serq".into()),
            recon_rank: Some(4),
            kv_method: Some("rotatekv".into()),
            kv_bpw: Some(3.25),
            ext_entries: Vec::new(),
            gguf_metadata: None,
            preferred_dtype: Some("bf16".into()),
            gemm_backend: Some("rocblas".into()),
            fp8: Some(false),
            multi_gpu_strategy: Some("replica-dp".into()),
        }
    }

    #[test]
    fn metadata_json_round_trip_preserves_all_fields() {
        let original = sample_metadata();
        let json = original.to_json();
        let restored = GrimMetadata::from_json(&json);
        assert_eq!(original.magic, restored.magic);
        assert_eq!(original.quant_version, restored.quant_version);
        assert_eq!(original.rocml_profile, restored.rocml_profile);
        assert_eq!(original.wavefront_size, restored.wavefront_size);
        assert_eq!(original.target_gcn, restored.target_gcn);
        assert_eq!(original.block_size, restored.block_size);
        assert_eq!(original.lds_size, restored.lds_size);
        assert_eq!(original.tensor_core_enabled, restored.tensor_core_enabled);
        assert_eq!(original.quant_method, restored.quant_method);
        assert_eq!(original.calibration_dataset, restored.calibration_dataset);
        assert_eq!(
            original.quant_overrides.len(),
            restored.quant_overrides.len()
        );
        assert_eq!(
            original.quant_overrides[0].tensor_name,
            restored.quant_overrides[0].tensor_name
        );
        assert_eq!(
            original.quant_overrides[0].effective_bpw,
            restored.quant_overrides[0].effective_bpw
        );
        assert_eq!(
            original.quant_overrides[0].override_dtype,
            restored.quant_overrides[0].override_dtype
        );
        assert!(
            (original.quant_overrides[0].importance_score
                - restored.quant_overrides[0].importance_score)
                .abs()
                < 1e-6
        );
        assert_eq!(
            original.quant_overrides[0].layout_hint,
            restored.quant_overrides[0].layout_hint
        );
        let orig_alloc = original.rco_allocation.as_ref().unwrap();
        let rest_alloc = restored.rco_allocation.as_ref().unwrap();
        assert_eq!(orig_alloc.len(), rest_alloc.len());
        assert_eq!(orig_alloc[1].tensor_name, rest_alloc[1].tensor_name);
        assert_eq!(orig_alloc[1].effective_bpw, rest_alloc[1].effective_bpw);
        assert_eq!(orig_alloc[1].override_dtype, rest_alloc[1].override_dtype);
        assert_eq!(
            original.rco_allocation_provenance,
            restored.rco_allocation_provenance
        );
        assert_eq!(original.calibration_scores, restored.calibration_scores);
        assert_eq!(original.train_quant_mode, restored.train_quant_mode);
        assert_eq!(original.train_fusion_ops, restored.train_fusion_ops);
        assert_eq!(original.rocm_fusion_ops, restored.rocm_fusion_ops);
        assert_eq!(original.xnack_enabled, restored.xnack_enabled);
        assert_eq!(original.kv_layout_optimized, restored.kv_layout_optimized);
        assert_eq!(original.preferred_dtype, restored.preferred_dtype);
        assert_eq!(original.gemm_backend, restored.gemm_backend);
        assert_eq!(original.fp8, restored.fp8);
        assert_eq!(original.multi_gpu_strategy, restored.multi_gpu_strategy);
    }

    #[test]
    fn metadata_json_round_trip_default_is_identity() {
        let original = GrimMetadata::default();
        let json = original.to_json();
        let restored = GrimMetadata::from_json(&json);
        assert_eq!(original.magic, restored.magic);
        assert_eq!(original.quant_version, restored.quant_version);
        assert_eq!(original.rocml_profile, restored.rocml_profile);
        assert_eq!(original.wavefront_size, restored.wavefront_size);
        assert!(original.quant_overrides.is_empty());
    }

    #[test]
    fn metadata_from_empty_json_yields_default() {
        let empty = serde_json::Value::Object(serde_json::Map::new());
        let restored = GrimMetadata::from_json(&empty);
        assert_eq!(restored.magic, None);
        assert_eq!(restored.quant_version, None);
        assert_eq!(restored.rocml_profile, GrimRocmlProfile::Unknown);
        assert_eq!(restored.wavefront_size, 0);
    }

    /// WI-S5: the RDNA2 (gfx1036) profile parses from both `rdna2` and `gfx1036` aliases, returns the RDNA-family numeric
    /// hints (wavefront 32 — RDNA hardware executes Wave32; the earlier 64 was a table defect that stamped W64 into every
    /// RDNA .grim and tripped the loader's Wave64/Wave32 guard into a sibling-GGUF fallback), and round-trips through JSON
    /// metadata exactly like its RDNA3/RDNA4 siblings.
    #[test]
    fn rocml_profile_rdna2_parses_aliases_and_round_trips() {
        assert_eq!(GrimRocmlProfile::parse("rdna2"), GrimRocmlProfile::Rdna2);
        assert_eq!(GrimRocmlProfile::parse("gfx1036"), GrimRocmlProfile::Rdna2);
        assert_eq!(GrimRocmlProfile::parse("RDNA2"), GrimRocmlProfile::Rdna2);
        assert_eq!(GrimRocmlProfile::Rdna2.wavefront_size(), 32);
        assert_eq!(GrimRocmlProfile::Rdna2.lds_size(), 32768);

        // Round-trip through the JSON metadata layer.
        let mut original = sample_metadata();
        original.rocml_profile = GrimRocmlProfile::Rdna2;
        original.wavefront_size = GrimRocmlProfile::Rdna2.wavefront_size();
        original.lds_size = Some(GrimRocmlProfile::Rdna2.lds_size());
        let restored = GrimMetadata::from_json(&original.to_json());
        assert_eq!(restored.rocml_profile, GrimRocmlProfile::Rdna2);
        assert_eq!(restored.wavefront_size, 32);
        assert_eq!(restored.lds_size, Some(32768));
    }

    /// The spec capability extensions ride the JSON metadata layer under `grim.ext.entries`.
    /// This test proves a populated `ext_entries` round-trips through `to_json`/`from_json` with all fields intact.
    #[test]
    fn metadata_ext_entries_round_trip_through_json() {
        use crate::spec::{
            GrimTensorExt, LayoutDescriptor, LayoutHintTag, OutlierIndexEncoding,
            PayloadCompression, PerRowBpwMode, RowScaleDtype,
        };

        let original = GrimMetadata {
            ext_entries: vec![GrimTensorExt {
                tensor_name: "layer.0.weight".into(),
                row_count: 128,
                row_stride: 4096,
                block_size: 0,
                per_row_bpw_mode: PerRowBpwMode::PerRowTable,
                default_bpw: 4,
                own_bpw_table: 1,
                row_scale_dtype: RowScaleDtype::U8,
                scale_offset: 8192,
                scale_size: 128,
                gptq_ordered: 1,
                outlier_index_encoding: OutlierIndexEncoding::DeltaVarint,
                outlier_residual_bpw: 8,
                compression: PayloadCompression::Zstd,
                fusion_mask: 0b11,
                layout_hint: LayoutHintTag::WavefrontTiled,
                layout_descriptor: LayoutDescriptor([1, 2, 3, 4]),
                backup1: crate::spec::BackupLayer {
                    codes_offset: 16384,
                    codes_size: 4096,
                    bpw: 8,
                    scale_offset: 20480,
                    scale_size: 64,
                },
                backup2: crate::spec::BackupLayer::default(),
                ..Default::default()
            }],
            ..Default::default()
        };

        let json = original.to_json();
        let restored = GrimMetadata::from_json(&json);

        assert_eq!(restored.ext_entries.len(), 1);
        let ext = &restored.ext_entries[0];
        assert_eq!(ext.tensor_name, "layer.0.weight");
        assert_eq!(ext.row_count, 128);
        assert_eq!(ext.row_stride, 4096);
        assert_eq!(ext.per_row_bpw_mode, PerRowBpwMode::PerRowTable);
        assert_eq!(ext.default_bpw, 4);
        assert_eq!(ext.row_scale_dtype, RowScaleDtype::U8);
        assert_eq!(ext.scale_offset, 8192);
        assert_eq!(ext.scale_size, 128);
        assert_eq!(ext.gptq_ordered, 1);
        assert_eq!(
            ext.outlier_index_encoding,
            OutlierIndexEncoding::DeltaVarint
        );
        assert_eq!(ext.outlier_residual_bpw, 8);
        assert_eq!(ext.compression, PayloadCompression::Zstd);
        assert_eq!(ext.fusion_mask, 0b11);
        assert_eq!(ext.layout_hint, LayoutHintTag::WavefrontTiled);
        assert_eq!(ext.layout_descriptor.0, [1, 2, 3, 4]);
        assert!(ext.backup1.is_present());
        assert_eq!(ext.backup1.codes_offset, 16384);
        assert_eq!(ext.backup1.bpw, 8);
        assert!(!ext.backup2.is_present());
    }

    /// A metadata object without `grim.ext.entries` deserializes to an
    /// empty extension list, not an error — V1 files still load cleanly.
    #[test]
    fn metadata_without_ext_entries_yields_empty_list() {
        let json = serde_json::json!({
            "magic": "grim-v1",
            "quant_version": 1,
        });
        let restored = GrimMetadata::from_json(&json);
        assert!(restored.ext_entries.is_empty());
    }

    /// Verifies binary GGUF stream reading, metadata KV parsing, and tensor info extraction.
    #[test]
    fn test_read_gguf_binary_parsing_and_metadata() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&2u64.to_le_bytes()); // metadata_kv_count = 2

        // KV 1: "general.architecture" -> String "llama"
        let key1 = "general.architecture";
        buf.extend_from_slice(&(key1.len() as u64).to_le_bytes());
        buf.extend_from_slice(key1.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // String type
        let val1 = "llama";
        buf.extend_from_slice(&(val1.len() as u64).to_le_bytes());
        buf.extend_from_slice(val1.as_bytes());

        // KV 2: "llama.block_count" -> Uint32 32
        let key2 = "llama.block_count";
        buf.extend_from_slice(&(key2.len() as u64).to_le_bytes());
        buf.extend_from_slice(key2.as_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes()); // Uint32 type
        buf.extend_from_slice(&32u32.to_le_bytes());

        // Tensor 1: "blk.0.attn_q.weight", dims [4, 4], F32 (0), offset 0
        let t_name = "blk.0.attn_q.weight";
        buf.extend_from_slice(&(t_name.len() as u64).to_le_bytes());
        buf.extend_from_slice(t_name.as_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&(GgufDType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let cursor = std::io::Cursor::new(buf);
        let gguf = read_gguf(cursor).expect("read gguf stream");
        assert_eq!(gguf.version, GGUF_VERSION);
        assert_eq!(gguf.tensor_count, 1);
        assert_eq!(gguf.tensors.len(), 1);
        assert_eq!(gguf.tensors[0].name, t_name);
        assert_eq!(gguf.tensors[0].dims, vec![4, 4]);

        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str());
        assert_eq!(arch, Some("llama"));
    }

    /// Test that legitimately nested arrays (2-3 levels deep) still parse correctly.
    #[test]
    fn test_gguf_nested_array_parsing() {
        // Build a buffer for nested array [[1, 2], [3, 4]] When read_gguf_value_with_tag is called with tag=9 (Array), it reads: - elem_tag (u32): the type tag of elements in this array - count (u64): number of elements - count elements,
        // each read via read_gguf_value_with_tag(r, elem_tag, depth+1) For [[1, 2], [3, 4]]: - Outer array: elem_tag=9 (elements are arrays), count=2 - Element 1 (an array): elem_tag=4 (Uint32), count=2, values=[1, 2] - Element 2 (an array): elem_tag=4 (Uint32), count=2, values=[3, 4]
        let mut buf = Vec::new();

        // Outer array header: elements are arrays (tag 9), count = 2
        buf.extend_from_slice(&9u32.to_le_bytes()); // elem_tag = 9 (Array)
        buf.extend_from_slice(&2u64.to_le_bytes()); // count = 2

        // Element 1: inner array [1, 2]
        buf.extend_from_slice(&4u32.to_le_bytes()); // inner array elem_tag = 4 (Uint32)
        buf.extend_from_slice(&2u64.to_le_bytes()); // inner array count = 2
        buf.extend_from_slice(&1u32.to_le_bytes()); // value 1
        buf.extend_from_slice(&2u32.to_le_bytes()); // value 2

        // Element 2: inner array [3, 4]
        buf.extend_from_slice(&4u32.to_le_bytes()); // inner array elem_tag = 4 (Uint32)
        buf.extend_from_slice(&2u64.to_le_bytes()); // inner array count = 2
        buf.extend_from_slice(&3u32.to_le_bytes()); // value 3
        buf.extend_from_slice(&4u32.to_le_bytes()); // value 4

        let mut cursor = std::io::Cursor::new(buf);
        // Call with tag 9 (Array) - function will read elem_type and count from stream
        let value = read_gguf_value_with_tag(&mut cursor, 9, 0).expect("parse nested array");
        if let GgufValue::Array(outer) = value {
            assert_eq!(outer.len(), 2, "outer array should have 2 elements");
            if let GgufValue::Array(inner1) = &outer[0] {
                assert_eq!(inner1.len(), 2);
                assert_eq!(inner1[0], GgufValue::Uint32(1));
                assert_eq!(inner1[1], GgufValue::Uint32(2));
            } else {
                panic!("expected inner array at index 0, got {:?}", outer[0]);
            }
            if let GgufValue::Array(inner2) = &outer[1] {
                assert_eq!(inner2.len(), 2);
                assert_eq!(inner2[0], GgufValue::Uint32(3));
                assert_eq!(inner2[1], GgufValue::Uint32(4));
            } else {
                panic!("expected inner array at index 1, got {:?}", outer[1]);
            }
        } else {
            panic!("expected outer array, got {:?}", value);
        }
    }

    /// Test that arrays nested beyond MAX_GGUF_ARRAY_NESTING_DEPTH return an error.
    #[test]
    fn test_gguf_array_nesting_depth_limit() {
        // Build a buffer for an array nested 65 levels deep (exceeds MAX_GGUF_ARRAY_NESTING_DEPTH = 64)
        let mut buf = Vec::new();

        // GGUF array format when called via read_gguf_value_with_tag(tag=9, ...): [elem_type_tag(u32), count(u64), elements...] For nested arrays, each element is itself an array.
        // The buffer is read from the beginning, so the outermost level comes first.

        // Outermost level: elem_type = 9 (Array), count = 1
        buf.extend_from_slice(&9u32.to_le_bytes()); // elem_type = 9 (Array)
        buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1

        // 64 wrapping levels: each elem_type = 9 (Array), count = 1
        for _ in 0..64 {
            buf.extend_from_slice(&9u32.to_le_bytes()); // elem_type = 9 (Array)
            buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        }

        // Innermost level: elem_type = 4 (Uint32), count = 1, value = 42
        buf.extend_from_slice(&4u32.to_le_bytes()); // elem_type = 4 (Uint32)
        buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        buf.extend_from_slice(&42u32.to_le_bytes()); // value 42

        let mut cursor = std::io::Cursor::new(buf);
        // Call with tag 9 (Array) - function will read elem_type and count from stream
        // depth starts at 0, and after 65 recursive calls we reach depth=65 which exceeds the limit
        let result = read_gguf_value_with_tag(&mut cursor, 9, 0);
        assert!(
            result.is_err(),
            "expected error for deeply nested array, got {:?}",
            result
        );
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("GGUF array nesting exceeds max depth"),
            "error should mention nesting depth limit: {err_msg}"
        );
    }

    /// Test that arrays nested exactly at the limit (64 levels) still parse.
    #[test]
    fn test_gguf_array_nesting_at_limit() {
        // Build a buffer for an array nested exactly 64 levels deep (at the limit)
        let mut buf = Vec::new();

        // Innermost level: array containing Uint32 value 42
        //   elem_type = 4 (Uint32), count = 1, value = 42
        buf.extend_from_slice(&4u32.to_le_bytes()); // elem_type = 4 (Uint32)
        buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        buf.extend_from_slice(&42u32.to_le_bytes()); // value 42

        // Wrap in 63 more levels of arrays (total 64 levels, at the limit)
        for _ in 0..63 {
            buf.extend_from_slice(&9u32.to_le_bytes()); // elem_type = 9 (Array)
            buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        }

        let mut cursor = std::io::Cursor::new(buf);
        // Call with tag 9 (Array)
        let result = read_gguf_value_with_tag(&mut cursor, 9, 0);
        assert!(
            result.is_ok(),
            "expected success for array at depth limit, got {:?}",
            result
        );
        // Verify we got an array (the outermost wrapper)
        let value = result.unwrap();
        assert!(
            matches!(value, GgufValue::Array(_)),
            "expected array at depth limit"
        );
    }

    #[test]
    fn rco_allocation_and_calibration_sidecars_round_trip_via_gguf_metadata() {
        let original = sample_metadata();
        let meta = original.to_gguf_metadata();
        assert!(meta.contains_key("grim.rco.allocation"));
        assert!(meta.contains_key("grim.rco.allocation.provenance"));
        assert!(meta.contains_key("grim.calibration.scores"));

        let restored = GrimMetadata::from_gguf_metadata(&meta);
        let orig_alloc = original.rco_allocation.as_ref().unwrap();
        let rest_alloc = restored.rco_allocation.as_ref().unwrap();
        assert_eq!(orig_alloc.len(), rest_alloc.len());
        for (o, r) in orig_alloc.iter().zip(rest_alloc.iter()) {
            assert_eq!(o.tensor_name, r.tensor_name);
            assert_eq!(o.effective_bpw, r.effective_bpw);
            assert_eq!(o.override_dtype, r.override_dtype);
            assert!((o.importance_score - r.importance_score).abs() < 1e-6);
            assert_eq!(o.layout_hint, r.layout_hint);
        }
        assert_eq!(
            original.rco_allocation_provenance,
            restored.rco_allocation_provenance
        );
        assert_eq!(original.calibration_scores, restored.calibration_scores);
    }

    #[test]
    fn sidecars_default_absent_for_plain_metadata() {
        let restored = GrimMetadata::from_gguf_metadata(&HashMap::new());
        assert!(restored.rco_allocation.is_none());
        assert!(restored.rco_allocation_provenance.is_none());
        assert!(restored.calibration_scores.is_none());
    }

    #[test]
    fn as_u64_preserves_values_above_u32_max() {
        let big: u64 = 20_000_000_000_000;
        let v = GgufValue::Uint64(big);
        assert_eq!(v.as_u64(), Some(big));
        assert_eq!(v.as_u32(), None);
        assert_eq!(GgufValue::Int64(big as i64).as_u64(), Some(big));
        assert_eq!(GgufValue::Int64(-1).as_u64(), None);
    }
}
