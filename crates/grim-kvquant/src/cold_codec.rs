//! Certified cold-KV packed format v1 (Lane H, plan §6 E1).
//!
//! Pipeline per block: per-channel key-mean removal -> seeded mean-centered
//! FWHT (`fwht_inplace`, zero-padded to the next power of two) -> Lloyd-Max
//! scalar codebooks at 2/3/4 bits. Values are mean-removed and Lloyd-Max
//! quantized directly (no transform). The blob header carries the deviation
//! certificate `(max ||k - mu||, ||v - vbar||)` computed over the *decoded
//! reconstruction* against the stored means, so the header certificate is
//! bitwise reproducible from the blob alone (round-trip certificate equality).
//!
//! Blob layout v1 (all LE):
//! `0..8` magic `COLDKV01` | `8..10` format id (`COLD_KV_FORMAT_ID`) |
//! `10..12` version | `12..16` dim u32 | `16..20` n_tokens u32 | `20` k_bits |
//! `21` v_bits | `22..24` reserved | `24..28` fwht width u32 |
//! `28..32` max_k_dev f32 | `32..36` max_v_dev f32 | `36..44` sign-seed u64 |
//! then f32 arrays:
//! k_mu[dim], v_bar[dim], k_codebook[1<<k_bits], v_codebook[1<<v_bits],
//! packed k codes (n*width), packed v codes (n*dim).
//!
//! Wire compatibility: the blob travels through
//! `grim-kvtransport::SharedSpillManager::demote_packed(format = COLD_KV_FORMAT_ID)`
//! — a new u16 id outside the `PagedKvQuantFormat` small-int range (0..=9).
//! No unsafe, no unwrap/expect, deterministic fixed-order accumulation.

use grim_core::error::{Error, Result};

/// New `demote_packed` format id for this codec ("CK"). Distinct from every
/// `PagedKvQuantFormat` discriminant (0..=9) and from raw/compressed spill.
pub const COLD_KV_FORMAT_ID: u16 = 0x434B;
/// Blob magic: `COLDKV01`.
pub const COLD_KV_BLOB_MAGIC: &[u8; 8] = b"COLDKV01";
const VERSION: u16 = 1;
const HEADER_BYTES: usize = 44;
const FIXED_HEADER: usize = HEADER_BYTES;
/// Lloyd-Max refinement iterations (deterministic, fixed count).
const LLOYD_ITERS: usize = 12;

/// Cold-KV deviation certificate carried in the blob header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColdKvCertificate {
    /// `max_t ||k_t - mu||_2` over the decoded reconstruction.
    pub max_k_dev: f32,
    /// `max_t ||v_t - vbar||_2` over the decoded reconstruction.
    pub max_v_dev: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColdCodecError {
    Empty,
    DimMismatch { expected: usize, got: usize },
    NonFinite { what: String },
    UnsupportedBits { bits: u8 },
    BadHeader { what: String },
    LengthMismatch { expected: usize, got: usize },
}

impl std::fmt::Display for ColdCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "cold codec: empty block"),
            Self::DimMismatch { expected, got } => {
                write!(
                    f,
                    "cold codec: dim mismatch: expected {expected}, got {got}"
                )
            }
            Self::NonFinite { what } => write!(f, "cold codec: non-finite input: {what}"),
            Self::UnsupportedBits { bits } => {
                write!(f, "cold codec: unsupported bit width {bits} (only 2/3/4)")
            }
            Self::BadHeader { what } => write!(f, "cold codec: bad header: {what}"),
            Self::LengthMismatch { expected, got } => {
                write!(
                    f,
                    "cold codec: length mismatch: expected {expected}, got {got}"
                )
            }
        }
    }
}

impl std::error::Error for ColdCodecError {}

type CodecResult<T> = std::result::Result<T, ColdCodecError>;

fn to_result<T>(r: CodecResult<T>) -> Result<T> {
    r.map_err(|e| Error::KvCache(e.to_string()))
}

// ── deterministic Lloyd-Max (ideas: HKV WHT→Lloyd-Max cold codec) ─────────────

/// Train `levels` centroids on `data` with a deterministic Lloyd-Max loop
/// (uniform-quantizer init, midpoint thresholds, fixed iteration count and
/// fixed accumulation order). Ties in assignment resolve to the lowest index.
fn lloyd_max_codebook(data: &[f32], levels: usize) -> CodecResult<Vec<f32>> {
    if data.is_empty() || levels == 0 {
        return Err(ColdCodecError::Empty);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (i, &x) in data.iter().enumerate() {
        if !x.is_finite() {
            return Err(ColdCodecError::NonFinite {
                what: format!("data[{i}] = {x}"),
            });
        }
        let x = x as f64;
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if hi == lo {
        // Degenerate block: single centroid at the constant value.
        return Ok(vec![lo as f32; levels]);
    }
    let mut centroids: Vec<f64> = (0..levels)
        .map(|i| lo + (hi - lo) * (i as f64 + 0.5) / levels as f64)
        .collect();
    let mut sums = vec![0.0f64; levels];
    let mut counts = vec![0u64; levels];
    for _ in 0..LLOYD_ITERS {
        for s in sums.iter_mut() {
            *s = 0.0;
        }
        for c in counts.iter_mut() {
            *c = 0;
        }
        for &x in data {
            let x = x as f64;
            // Nearest centroid, lowest index wins ties.
            let mut best = 0usize;
            let mut best_d = f64::INFINITY;
            for (i, &c) in centroids.iter().enumerate() {
                let d = (x - c).abs();
                if d < best_d {
                    best_d = d;
                    best = i;
                }
            }
            sums[best] += x;
            counts[best] += 1;
        }
        for i in 0..levels {
            if counts[i] > 0 {
                centroids[i] = sums[i] / counts[i] as f64;
            }
            // Empty cells keep their previous centroid (deterministic).
        }
    }
    Ok(centroids.iter().map(|c| *c as f32).collect())
}

fn nearest_code(x: f32, codebook: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &c) in codebook.iter().enumerate() {
        let d = ((x - c) as f64).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

// ── bit packing (MSB-first within each code, fixed order) ────────────────────

/// Exact packed byte count: `ceil(n * bits / 8)`. The historical
/// `n.div_ceil(8 / bits)` evaluated `8 / bits` with integer division
/// (`8 / 3 == 2`), over-allocating ~33% at 3 bits.
fn packed_len(n: usize, bits: u8) -> usize {
    (n * bits as usize).div_ceil(8)
}

fn pack_bits(codes: &[u8], bits: u8) -> Vec<u8> {
    let bits = bits as usize;
    let mut out = vec![0u8; packed_len(codes.len(), bits as u8)];
    for (i, &c) in codes.iter().enumerate() {
        for b in 0..bits {
            let bit_pos = i * bits + b;
            if (c >> (bits - 1 - b)) & 1 == 1 {
                out[bit_pos / 8] |= 1 << (7 - bit_pos % 8);
            }
        }
    }
    out
}

fn unpack_bits(buf: &[u8], n: usize, bits: u8) -> CodecResult<Vec<u8>> {
    let need = packed_len(n, bits);
    if buf.len() < need {
        return Err(ColdCodecError::LengthMismatch {
            expected: need,
            got: buf.len(),
        });
    }
    let bits = bits as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = 0u8;
        for b in 0..bits {
            let bit_pos = i * bits + b;
            let off = 7 - bit_pos % 8;
            v = (v << 1) | ((buf[bit_pos / 8] >> off) & 1);
        }
        out.push(v);
    }
    Ok(out)
}

// ── seeded sign pattern (Randomized-Hadamard-style decorrelation) ────────────

struct SignStream(u64);
impl SignStream {
    fn new(seed: u64) -> Self {
        // xorshift64 has 0 as a fixed point: seed = 0 would emit all +1 signs
        // (no decorrelation) silently. Mix a nonzero constant instead so the
        // blob header can still carry seed = 0.
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_sign(&mut self) -> f32 {
        // xorshift64: deterministic from the blob seed.
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        if x & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    }
}

fn next_pow2(n: usize) -> usize {
    n.next_power_of_two().max(1)
}

// ── certificate ──────────────────────────────────────────────────────────────

/// Outward-rounded f32 ceiling of a non-negative f64 radius.
fn outward(r: f64) -> f32 {
    if r == 0.0 {
        return 0.0;
    }
    let s = r as f32;
    if (s as f64) >= r {
        s
    } else {
        s.next_up()
    }
}

/// `max_t ||x_t - mean||_2` over a flat `[n, dim]` token set, f64 fixed-order.
fn max_deviation(flat: &[f32], mean: &[f32], dim: usize) -> CodecResult<f32> {
    if dim == 0 || flat.is_empty() {
        return Err(ColdCodecError::Empty);
    }
    if flat.len() % dim != 0 || mean.len() != dim {
        return Err(ColdCodecError::DimMismatch {
            expected: mean.len(),
            got: flat.len(),
        });
    }
    let n = flat.len() / dim;
    let mut worst = 0.0f64;
    for t in 0..n {
        let mut acc = 0.0f64;
        for d in 0..dim {
            let dv = flat[t * dim + d] as f64 - mean[d] as f64;
            acc += dv * dv;
        }
        worst = worst.max(acc.sqrt());
    }
    if !worst.is_finite() {
        return Err(ColdCodecError::NonFinite {
            what: "certificate accumulation".to_string(),
        });
    }
    Ok(outward(worst))
}

// ── encode / decode ──────────────────────────────────────────────────────────

fn check_bits(bits: u8) -> CodecResult<usize> {
    match bits {
        2 | 3 | 4 => Ok(1usize << bits),
        _ => Err(ColdCodecError::UnsupportedBits { bits }),
    }
}

fn push_f32(out: &mut Vec<u8>, x: f32) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn read_f32(buf: &[u8], off: usize, what: &str) -> CodecResult<f32> {
    if off + 4 > buf.len() {
        return Err(ColdCodecError::LengthMismatch {
            expected: off + 4,
            got: buf.len(),
        });
    }
    let x = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
    if !x.is_finite() {
        return Err(ColdCodecError::BadHeader {
            what: format!("{what} = {x}"),
        });
    }
    Ok(x)
}

fn read_u64(buf: &[u8], off: usize) -> CodecResult<u64> {
    if off + 8 > buf.len() {
        return Err(ColdCodecError::LengthMismatch {
            expected: off + 8,
            got: buf.len(),
        });
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[off..off + 8]);
    Ok(u64::from_le_bytes(b))
}

fn read_u32(buf: &[u8], off: usize) -> CodecResult<u32> {
    if off + 4 > buf.len() {
        return Err(ColdCodecError::LengthMismatch {
            expected: off + 4,
            got: buf.len(),
        });
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

/// Encode one block: keys through mean-removal + seeded FWHT + Lloyd-Max,
/// values through mean-removal + Lloyd-Max. The header certificate is computed
/// on the decoded reconstruction (bitwise reproducible from the blob alone).
pub fn encode_block(
    k_flat: &[f32],
    v_flat: &[f32],
    dim: usize,
    k_bits: u8,
    v_bits: u8,
    seed: u64,
) -> CodecResult<Vec<u8>> {
    if dim == 0 || k_flat.is_empty() || v_flat.is_empty() {
        return Err(ColdCodecError::Empty);
    }
    if k_flat.len() % dim != 0 || v_flat.len() != k_flat.len() {
        return Err(ColdCodecError::DimMismatch {
            expected: k_flat.len(),
            got: v_flat.len(),
        });
    }
    let k_levels = check_bits(k_bits)?;
    let v_levels = check_bits(v_bits)?;
    let n = k_flat.len() / dim;
    let width = next_pow2(dim);

    // Per-channel means (fixed token order).
    let mut k_mu = vec![0.0f64; dim];
    let mut v_bar = vec![0.0f64; dim];
    for t in 0..n {
        for d in 0..dim {
            let x = k_flat[t * dim + d];
            if !x.is_finite() {
                return Err(ColdCodecError::NonFinite {
                    what: format!("k[{t},{d}] = {x}"),
                });
            }
            k_mu[d] += x as f64;
            let y = v_flat[t * dim + d];
            if !y.is_finite() {
                return Err(ColdCodecError::NonFinite {
                    what: format!("v[{t},{d}] = {y}"),
                });
            }
            v_bar[d] += y as f64;
        }
    }
    let mut k_mu32 = vec![0.0f32; dim];
    let mut v_bar32 = vec![0.0f32; dim];
    for d in 0..dim {
        k_mu32[d] = (k_mu[d] / n as f64) as f32;
        v_bar32[d] = (v_bar[d] / n as f64) as f32;
    }

    // Keys: center -> seeded signs -> FWHT (zero-padded rows).
    let mut k_coef = vec![0.0f32; n * width];
    let mut signs = SignStream::new(seed);
    for t in 0..n {
        for d in 0..dim {
            k_coef[t * width + d] = (k_flat[t * dim + d] - k_mu32[d]) * signs.next_sign();
        }
        crate::fwht_inplace(&mut k_coef[t * width..(t + 1) * width]);
    }

    // Values: center only.
    let mut v_centered = vec![0.0f32; n * dim];
    for t in 0..n {
        for d in 0..dim {
            v_centered[t * dim + d] = v_flat[t * dim + d] - v_bar32[d];
        }
    }

    // Lloyd-Max codebooks over all coefficients (single shared codebook per
    // array — amortized over the block, which is what makes the 1/3 gate).
    let k_cb = lloyd_max_codebook(&k_coef, k_levels)?;
    let v_cb = lloyd_max_codebook(&v_centered, v_levels)?;
    let k_codes: Vec<u8> = k_coef
        .iter()
        .map(|&x| nearest_code(x, &k_cb) as u8)
        .collect();
    let v_codes: Vec<u8> = v_centered
        .iter()
        .map(|&x| nearest_code(x, &v_cb) as u8)
        .collect();
    let k_packed = pack_bits(&k_codes, k_bits);
    let v_packed = pack_bits(&v_codes, v_bits);

    // Reconstruct (decode path) to certify what the blob actually reproduces.
    let (k_hat, v_hat) = reconstruct(
        &k_codes, &v_codes, &k_cb, &v_cb, width, dim, &k_mu32, &v_bar32, seed,
    );
    let cert = ColdKvCertificate {
        max_k_dev: max_deviation(&k_hat, &k_mu32, dim)?,
        max_v_dev: max_deviation(&v_hat, &v_bar32, dim)?,
    };

    let mut out = Vec::with_capacity(
        HEADER_BYTES + 8 * dim + 4 * (k_levels + v_levels) + k_packed.len() + v_packed.len(),
    );
    out.extend_from_slice(COLD_KV_BLOB_MAGIC);
    out.extend_from_slice(&COLD_KV_FORMAT_ID.to_le_bytes());
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.push(k_bits);
    out.push(v_bits);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(width as u32).to_le_bytes());
    push_f32(&mut out, cert.max_k_dev);
    push_f32(&mut out, cert.max_v_dev);
    out.extend_from_slice(&seed.to_le_bytes());
    for &x in k_mu32.iter().chain(v_bar32.iter()) {
        push_f32(&mut out, x);
    }
    for &x in k_cb.iter().chain(v_cb.iter()) {
        push_f32(&mut out, x);
    }
    out.extend_from_slice(&k_packed);
    out.extend_from_slice(&v_packed);
    Ok(out)
}

/// Decode a v1 blob into `(k_flat, v_flat, n_tokens, dim, certificate)`.
pub fn decode_block(
    blob: &[u8],
) -> std::result::Result<(Vec<f32>, Vec<f32>, usize, usize, ColdKvCertificate), ColdCodecError> {
    if blob.len() < FIXED_HEADER {
        return Err(ColdCodecError::LengthMismatch {
            expected: FIXED_HEADER,
            got: blob.len(),
        });
    }
    if &blob[0..8] != COLD_KV_BLOB_MAGIC {
        return Err(ColdCodecError::BadHeader {
            what: "magic".to_string(),
        });
    }
    let format = u16::from_le_bytes([blob[8], blob[9]]);
    if format != COLD_KV_FORMAT_ID {
        return Err(ColdCodecError::BadHeader {
            what: format!("format id {format:#06x}"),
        });
    }
    let version = u16::from_le_bytes([blob[10], blob[11]]);
    if version != VERSION {
        return Err(ColdCodecError::BadHeader {
            what: format!("version {version}"),
        });
    }
    let dim = read_u32(blob, 12)? as usize;
    let n = read_u32(blob, 16)? as usize;
    let k_bits = blob[20];
    let v_bits = blob[21];
    let width = read_u32(blob, 24)? as usize;
    let cert = ColdKvCertificate {
        max_k_dev: read_f32(blob, 28, "max_k_dev")?,
        max_v_dev: read_f32(blob, 32, "max_v_dev")?,
    };
    let seed = read_u64(blob, 36)?;
    let k_levels = check_bits(k_bits)?;
    let v_levels = check_bits(v_bits)?;
    if dim == 0 || n == 0 || width < dim || width.next_power_of_two() != width {
        return Err(ColdCodecError::BadHeader {
            what: format!("geometry dim={dim} n={n} width={width}"),
        });
    }
    let mut off = FIXED_HEADER;
    let read_f32s = |count: usize, off: &mut usize| -> CodecResult<Vec<f32>> {
        let mut v = Vec::with_capacity(count);
        for i in 0..count {
            v.push(read_f32(blob, *off + i * 4, "payload f32")?);
        }
        *off += count * 4;
        Ok(v)
    };
    let k_mu = read_f32s(dim, &mut off)?;
    let v_bar = read_f32s(dim, &mut off)?;
    let k_cb = read_f32s(k_levels, &mut off)?;
    let v_cb = read_f32s(v_levels, &mut off)?;
    let k_codes_len = n * width;
    let v_codes_len = n * dim;
    let k_packed_len = packed_len(k_codes_len, k_bits);
    let v_packed_len = packed_len(v_codes_len, v_bits);
    if blob.len() < off + k_packed_len + v_packed_len {
        return Err(ColdCodecError::LengthMismatch {
            expected: off + k_packed_len + v_packed_len,
            got: blob.len(),
        });
    }
    let k_codes = unpack_bits(&blob[off..off + k_packed_len], k_codes_len, k_bits)?;
    let v_codes = unpack_bits(
        &blob[off + k_packed_len..off + k_packed_len + v_packed_len],
        v_codes_len,
        v_bits,
    )?;
    let (k, v) = reconstruct(
        &k_codes, &v_codes, &k_cb, &v_cb, width, dim, &k_mu, &v_bar, seed,
    );
    Ok((k, v, n, dim, cert))
}

/// Shared reconstruction: codes -> centroids -> inverse FWHT (keys) -> mean add.
#[allow(clippy::too_many_arguments)]
fn reconstruct(
    k_codes: &[u8],
    v_codes: &[u8],
    k_cb: &[f32],
    v_cb: &[f32],
    width: usize,
    dim: usize,
    k_mu: &[f32],
    v_bar: &[f32],
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let n = k_codes.len() / width.max(1);
    let mut k = vec![0.0f32; n * dim];
    let mut signs = SignStream::new(seed);
    for t in 0..n {
        let mut row = vec![0.0f32; width];
        for j in 0..width {
            row[j] = k_cb[k_codes[t * width + j] as usize];
        }
        // Inverse FWHT: the butterfly is its own inverse but unnormalized
        // (H*H = N*I), so scale by 1/width here, then undo the seeded signs.
        crate::fwht_inplace(&mut row);
        for x in row.iter_mut() {
            *x /= width as f32;
        }
        for d in 0..dim {
            k[t * dim + d] = row[d] * signs.next_sign() + k_mu[d];
        }
    }
    let mut v = vec![0.0f32; n * dim];
    for t in 0..n {
        for d in 0..dim {
            v[t * dim + d] = v_cb[v_codes[t * dim + d] as usize] + v_bar[d];
        }
    }
    (k, v)
}

/// Recompute the header certificate from decoded data + stored means.
/// Bitwise-stable with the encoder's computation by construction.
pub fn recompute_certificate(
    k_decoded: &[f32],
    v_decoded: &[f32],
    blob: &[u8],
) -> CodecResult<ColdKvCertificate> {
    if blob.len() < FIXED_HEADER {
        return Err(ColdCodecError::LengthMismatch {
            expected: FIXED_HEADER,
            got: blob.len(),
        });
    }
    let dim = read_u32(blob, 12)? as usize;
    let k_mu_start = FIXED_HEADER;
    let mut k_mu = Vec::with_capacity(dim);
    for i in 0..dim {
        k_mu.push(read_f32(blob, k_mu_start + i * 4, "k_mu")?);
    }
    let v_bar_start = k_mu_start + dim * 4;
    let mut v_bar = Vec::with_capacity(dim);
    for i in 0..dim {
        v_bar.push(read_f32(blob, v_bar_start + i * 4, "v_bar")?);
    }
    Ok(ColdKvCertificate {
        max_k_dev: max_deviation(k_decoded, &k_mu, dim)?,
        max_v_dev: max_deviation(v_decoded, &v_bar, dim)?,
    })
}

/// `grim_core::Result`-flavored encode for callers that map errors into
/// `Error::KvCache` (the spill path's error domain).
pub fn encode_block_checked(
    k_flat: &[f32],
    v_flat: &[f32],
    dim: usize,
    k_bits: u8,
    v_bits: u8,
    seed: u64,
) -> Result<Vec<u8>> {
    to_result(encode_block(k_flat, v_flat, dim, k_bits, v_bits, seed))
}
