//! Packed moment boxes with outward-rounded bounds (Lane H, plan §6 C1).
//!
//! A moment box is a per-block certified summary of a cold KV block: quantized
//! coordinate bounds, quantized block means, and outward-rounded f32 scales /
//! radii, such that every true token of the block is provably enclosed. All
//! bound arithmetic that must be *sound* is done in f64; storage is f32/i8.
//!
//! Certificates (Theorems 1, 2, 2b) live in the second half of this module and
//! are additive on top of the packing primitive.
//!
//! Rules: no `unsafe`, no `unwrap()`/`expect()` outside tests, deterministic
//! fixed-order accumulation, fail loud on non-finite input.

// ── errors ────────────────────────────────────────────────────────────────────

/// Every way the moment-box primitive can refuse to certify a summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MomentError {
    /// Zero tokens or zero dimension.
    Empty,
    /// Input length does not match the configured geometry.
    DimMismatch { expected: usize, got: usize },
    /// NaN/Inf in the data, scales, or radii. Always loud, never silent.
    NonFinite { what: String },
    /// The outward f32 scale cannot represent the block's dynamic range.
    ScaleOverflow { what: String },
    /// A certified bound was violated: the summary no longer encloses the
    /// block. This is a hard internal invariant, never a data condition.
    BoundsViolation,
    /// More tokens than the record format can address.
    TooManyTokens { max: usize, got: usize },
}

impl std::fmt::Display for MomentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "moment box: empty block or zero dim"),
            Self::DimMismatch { expected, got } => {
                write!(
                    f,
                    "moment box: dim mismatch: expected {expected}, got {got}"
                )
            }
            Self::NonFinite { what } => write!(f, "moment box: non-finite input: {what}"),
            Self::ScaleOverflow { what } => write!(f, "moment box: scale overflow: {what}"),
            Self::BoundsViolation => {
                write!(
                    f,
                    "moment box: certified enclosure violated (BoundsViolation)"
                )
            }
            Self::TooManyTokens { max, got } => {
                write!(f, "moment box: {got} tokens exceeds record max {max}")
            }
        }
    }
}

impl std::error::Error for MomentError {}

fn require_finite(x: f32, what: &str) -> Result<(), MomentError> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(MomentError::NonFinite {
            what: format!("{what} = {x}"),
        })
    }
}

// ── config and record ─────────────────────────────────────────────────────────

/// Geometry for packing one block. Quantization constants are fixed (int8
/// symmetric codes with outward-rounded scales) so records are comparable
/// across blocks of the same head dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MomentConfig {
    /// Head dimension `d` (>= 1).
    pub dim: usize,
}

const MAX_CODE: i32 = 127;
/// Record magic: "MBOX".
const RECORD_MAGIC: u32 = 0x4D_42_4F_58;
const RECORD_VERSION: u16 = 1;

/// Packed, certified summary of one cold KV block.
///
/// Enclosure guarantees (all arithmetic in f64 on exact `code * scale`):
/// - for every token i and dim j: `k_min[j]*s_k <= k_i[j] <= k_max[j]*s_k`
/// - `max_i ||k_i - mu_hat||_2 <= r_k`  (mu_hat = k_mu code * s_k)
/// - `max_i ||v_i - v_bar_hat||_2 <= rho_v` (v_bar_hat = v_bar code * s_v)
#[derive(Debug, Clone, PartialEq)]
pub struct MomentBox {
    pub dim: usize,
    /// Exact token count in the block, `1 <= n_tok <= u16::MAX`.
    pub n_tok: u16,
    /// Per-dim lower key bounds, int8 codes scaled by `k_scale`.
    pub k_min: Vec<i8>,
    /// Per-dim upper key bounds, int8 codes scaled by `k_scale`.
    pub k_max: Vec<i8>,
    /// Quantized block mean key.
    pub k_mu: Vec<i8>,
    /// Quantized block mean value.
    pub v_bar: Vec<i8>,
    /// Outward-rounded key scale: every |k| <= 127 * k_scale.
    pub k_scale: f32,
    /// Outward-rounded value scale: every |v| <= 127 * v_scale.
    pub v_scale: f32,
    /// Outward-rounded Euclidean key radius around `mu_hat`.
    pub r_k: f32,
    /// Outward-rounded Euclidean value dispersion around `v_bar_hat`.
    pub rho_v: f32,
}

impl MomentBox {
    /// Dequantized mean key, exact in f64.
    pub fn k_mu_f64(&self) -> Vec<f64> {
        self.k_mu
            .iter()
            .map(|&c| c as f64 * self.k_scale as f64)
            .collect()
    }

    /// Dequantized mean value, exact in f64.
    pub fn v_bar_f64(&self) -> Vec<f64> {
        self.v_bar
            .iter()
            .map(|&c| c as f64 * self.v_scale as f64)
            .collect()
    }

    /// Per-dim lower bound `k_min[j] * s_k`, exact in f64.
    pub fn k_min_f64(&self) -> Vec<f64> {
        self.k_min
            .iter()
            .map(|&c| c as f64 * self.k_scale as f64)
            .collect()
    }

    /// Per-dim upper bound `k_max[j] * s_k`, exact in f64.
    pub fn k_max_f64(&self) -> Vec<f64> {
        self.k_max
            .iter()
            .map(|&c| c as f64 * self.k_scale as f64)
            .collect()
    }

    /// Fixed-order little-endian record. Layout:
    /// magic u32 | version u16 | dim u32 | n_tok u16 | k_scale f32 |
    /// v_scale f32 | r_k f32 | rho_v f32 | k_min[dim] i8 | k_max[dim] i8 |
    /// k_mu[dim] i8 | v_bar[dim] i8.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(22 + 4 * self.dim);
        out.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        out.extend_from_slice(&RECORD_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&self.n_tok.to_le_bytes());
        out.extend_from_slice(&self.k_scale.to_le_bytes());
        out.extend_from_slice(&self.v_scale.to_le_bytes());
        out.extend_from_slice(&self.r_k.to_le_bytes());
        out.extend_from_slice(&self.rho_v.to_le_bytes());
        for arr in [&self.k_min, &self.k_max, &self.k_mu, &self.v_bar] {
            for &c in arr.iter() {
                out.push(c as u8);
            }
        }
        out
    }

    /// Parse a record produced by [`MomentBox::to_bytes`]. Rejects bad magic,
    /// bad version, wrong length, non-finite scales/radii, and zero dim.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, MomentError> {
        let fixed = 28usize;
        if buf.len() < fixed {
            return Err(MomentError::DimMismatch {
                expected: fixed,
                got: buf.len(),
            });
        }
        let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if magic != RECORD_MAGIC {
            return Err(MomentError::DimMismatch {
                expected: RECORD_MAGIC as usize,
                got: magic as usize,
            });
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != RECORD_VERSION {
            return Err(MomentError::DimMismatch {
                expected: RECORD_VERSION as usize,
                got: version as usize,
            });
        }
        let dim = u32::from_le_bytes([buf[6], buf[7], buf[8], buf[9]]) as usize;
        if dim == 0 {
            return Err(MomentError::Empty);
        }
        let n_tok = u16::from_le_bytes([buf[10], buf[11]]);
        if n_tok == 0 {
            // A zero-token box certifies a zero partition mass (bound = 0
            // silently); refuse it loudly instead.
            return Err(MomentError::Empty);
        }
        let k_scale = f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let v_scale = f32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let r_k = f32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let rho_v = f32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        // Recompute the fixed section size honestly (8 fields before codes).
        let total = fixed + 4 * dim;
        if buf.len() != total {
            return Err(MomentError::DimMismatch {
                expected: total,
                got: buf.len(),
            });
        }
        for (name, x) in [
            ("k_scale", k_scale),
            ("v_scale", v_scale),
            ("r_k", r_k),
            ("rho_v", rho_v),
        ] {
            if !x.is_finite() || x < 0.0 {
                return Err(MomentError::NonFinite {
                    what: format!("record field {name} = {x}"),
                });
            }
        }
        let mut codes = Vec::with_capacity(4 * dim);
        for chunk in buf[28..].chunks(dim) {
            codes.push(chunk.iter().map(|&b| b as i8).collect::<Vec<i8>>());
        }
        if codes.len() != 4 {
            return Err(MomentError::DimMismatch {
                expected: 4,
                got: codes.len(),
            });
        }
        let mut it = codes.into_iter();
        let (Some(k_min), Some(k_max), Some(k_mu), Some(v_bar)) =
            (it.next(), it.next(), it.next(), it.next())
        else {
            return Err(MomentError::DimMismatch {
                expected: 4,
                got: 0,
            });
        };
        Ok(Self {
            dim,
            n_tok,
            k_min,
            k_max,
            k_mu,
            v_bar,
            k_scale,
            v_scale,
            r_k,
            rho_v,
        })
    }
}

// ── outward-rounded f32 arithmetic ────────────────────────────────────────────

/// Smallest outward-rounded f32 scale `s` with `127 * s >= max_abs` (f64
/// comparison). Zero data maps to the smallest positive normal so records
/// never carry a zero scale (codes stay exact zeros).
pub fn outward_scale(max_abs: f64) -> Result<f32, MomentError> {
    if !max_abs.is_finite() {
        return Err(MomentError::NonFinite {
            what: format!("max_abs = {max_abs}"),
        });
    }
    if max_abs < 0.0 {
        return Err(MomentError::NonFinite {
            what: format!("negative max_abs = {max_abs}"),
        });
    }
    if max_abs == 0.0 {
        return Ok(f32::MIN_POSITIVE);
    }
    let target = max_abs / 127.0;
    let s = target as f32; // round-to-nearest f64 -> f32
    if !s.is_finite() {
        return Err(MomentError::ScaleOverflow {
            what: format!("max_abs {max_abs} needs a scale beyond f32 range"),
        });
    }
    // If rounding landed below the target, step one ulp up.
    let s = if (s as f64) >= target { s } else { s.next_up() };
    if !s.is_finite() {
        return Err(MomentError::ScaleOverflow {
            what: format!("max_abs {max_abs} overflows outward scale"),
        });
    }
    Ok(s)
}

/// Outward-rounded f32 ceiling of a non-negative f64 radius.
fn outward_radius(r: f64, what: &str) -> Result<f32, MomentError> {
    if !r.is_finite() || r < 0.0 {
        return Err(MomentError::NonFinite {
            what: format!("{what} = {r}"),
        });
    }
    if r == 0.0 {
        return Ok(0.0);
    }
    let s = r as f32;
    let s = if !s.is_finite() {
        return Err(MomentError::ScaleOverflow {
            what: format!("{what} {r} beyond f32 range"),
        });
    } else if (s as f64) >= r {
        s
    } else {
        s.next_up()
    };
    Ok(s)
}

// ── f64 oracles ───────────────────────────────────────────────────────────────

/// Higham float32 dot-product rounding margin `c_d = (d + 4) * 2^-22`.
pub fn higham_margin(dim: usize) -> f64 {
    (dim as f64 + 4.0) * (-22f64).exp2()
}

/// Deterministic fixed-order f64 dot product. Fails loud on length mismatch or
/// non-finite input.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f64, MomentError> {
    if a.len() != b.len() {
        return Err(MomentError::DimMismatch {
            expected: a.len(),
            got: b.len(),
        });
    }
    let mut acc = 0.0f64;
    for i in 0..a.len() {
        let x = a[i];
        let y = b[i];
        if !x.is_finite() || !y.is_finite() {
            return Err(MomentError::NonFinite {
                what: format!("dot input[{i}] = ({x}, {y})"),
            });
        }
        acc += x as f64 * y as f64;
    }
    if !acc.is_finite() {
        return Err(MomentError::NonFinite {
            what: "dot accumulation overflow".to_string(),
        });
    }
    Ok(acc)
}

/// Deterministic fixed-order f64 Euclidean norm. Fails loud on non-finite.
pub fn l2_norm(a: &[f32]) -> Result<f64, MomentError> {
    let mut acc = 0.0f64;
    for (i, &x) in a.iter().enumerate() {
        if !x.is_finite() {
            return Err(MomentError::NonFinite {
                what: format!("norm input[{i}] = {x}"),
            });
        }
        acc += x as f64 * x as f64;
    }
    if !acc.is_finite() {
        return Err(MomentError::NonFinite {
            what: "norm accumulation overflow".to_string(),
        });
    }
    Ok(acc.sqrt())
}

// ── packing ───────────────────────────────────────────────────────────────────

/// Pack a block of `n` tokens (flat row-major `[n * dim]` K and V) into a
/// certified moment box. Fails loud on empty input, geometry mismatch,
/// non-finite data, or any enclosure violation detected while packing.
pub fn pack_moment_box(
    cfg: &MomentConfig,
    k_flat: &[f32],
    v_flat: &[f32],
) -> Result<MomentBox, MomentError> {
    let dim = cfg.dim;
    if dim == 0 || k_flat.is_empty() || v_flat.is_empty() {
        return Err(MomentError::Empty);
    }
    if k_flat.len() % dim != 0 {
        return Err(MomentError::DimMismatch {
            expected: k_flat.len().next_multiple_of(dim),
            got: k_flat.len(),
        });
    }
    let n = k_flat.len() / dim;
    if v_flat.len() != n * dim {
        return Err(MomentError::DimMismatch {
            expected: n * dim,
            got: v_flat.len(),
        });
    }
    if n > u16::MAX as usize {
        return Err(MomentError::TooManyTokens {
            max: u16::MAX as usize,
            got: n,
        });
    }
    for (i, &x) in k_flat.iter().chain(v_flat.iter()).enumerate() {
        if !x.is_finite() {
            return Err(MomentError::NonFinite {
                what: format!("block data[{i}] = {x}"),
            });
        }
    }

    // Per-dim min/max and means in f64, fixed token order.
    let mut k_minf = vec![f64::INFINITY; dim];
    let mut k_maxf = vec![f64::NEG_INFINITY; dim];
    let mut k_sum = vec![0.0f64; dim];
    let mut v_sum = vec![0.0f64; dim];
    let mut k_abs_max = 0.0f64;
    let mut v_abs_max = 0.0f64;
    for t in 0..n {
        for d in 0..dim {
            let x = k_flat[t * dim + d] as f64;
            k_minf[d] = k_minf[d].min(x);
            k_maxf[d] = k_maxf[d].max(x);
            k_sum[d] += x;
            k_abs_max = k_abs_max.max(x.abs());
        }
    }
    for t in 0..n {
        for d in 0..dim {
            let x = v_flat[t * dim + d] as f64;
            v_sum[d] += x;
            v_abs_max = v_abs_max.max(x.abs());
        }
    }

    // Outward scales (f32) chosen so 127*s encloses the block range.
    let k_scale = outward_scale(k_abs_max)?;
    let v_scale = outward_scale(v_abs_max)?;
    let sk = k_scale as f64;
    let sv = v_scale as f64;

    // Codes: floor/ceil so code*s encloses the true min/max exactly in f64.
    let mut k_min_c = vec![0i8; dim];
    let mut k_max_c = vec![0i8; dim];
    let mut k_mu_c = vec![0i8; dim];
    let mut v_bar_c = vec![0i8; dim];
    for d in 0..dim {
        let lo = (k_minf[d] / sk).floor() as i64;
        let hi = (k_maxf[d] / sk).ceil() as i64;
        if lo < -(MAX_CODE as i64) || hi > MAX_CODE as i64 {
            return Err(MomentError::BoundsViolation);
        }
        k_min_c[d] = lo as i8;
        k_max_c[d] = hi as i8;
        let mu = k_sum[d] / n as f64;
        let mu_c = ((mu / sk).round() as i64).clamp(-(MAX_CODE as i64), MAX_CODE as i64);
        k_mu_c[d] = mu_c as i8;
        let vbar = v_sum[d] / n as f64;
        let vbar_c = ((vbar / sv).round() as i64).clamp(-(MAX_CODE as i64), MAX_CODE as i64);
        v_bar_c[d] = vbar_c as i8;
    }

    // Radii against the *dequantized* means actually stored, in f64.
    let mut r_k = 0.0f64;
    let mut rho_v = 0.0f64;
    for t in 0..n {
        let mut sk2 = 0.0f64;
        let mut sv2 = 0.0f64;
        for d in 0..dim {
            let dk = k_flat[t * dim + d] as f64 - k_mu_c[d] as f64 * sk;
            let dv = v_flat[t * dim + d] as f64 - v_bar_c[d] as f64 * sv;
            sk2 += dk * dk;
            sv2 += dv * dv;
        }
        r_k = r_k.max(sk2.sqrt());
        rho_v = rho_v.max(sv2.sqrt());
    }
    let r_k = outward_radius(r_k, "key radius")?;
    let rho_v = outward_radius(rho_v, "value radius")?;

    let mut b = MomentBox {
        dim,
        n_tok: n as u16,
        k_min: k_min_c,
        k_max: k_max_c,
        k_mu: k_mu_c,
        v_bar: v_bar_c,
        k_scale,
        v_scale,
        r_k,
        rho_v,
    };
    // Defensive self-check: the record must enclose its own source block.
    check_enclosure(&b, k_flat, v_flat)?;
    // Radii are certified against the stored record, not the pre-rounding f64.
    recheck_radii(&mut b, k_flat, v_flat)?;
    Ok(b)
}

/// Verify that a (possibly deserialized or hand-tampered) box still encloses
/// the block it claims to summarize. Any violation is a `BoundsViolation`.
pub fn check_enclosure(b: &MomentBox, k_flat: &[f32], v_flat: &[f32]) -> Result<(), MomentError> {
    let dim = b.dim;
    if k_flat.is_empty() || v_flat.is_empty() {
        return Err(MomentError::Empty);
    }
    if k_flat.len() % dim != 0 || v_flat.len() != k_flat.len() {
        return Err(MomentError::DimMismatch {
            expected: k_flat.len(),
            got: v_flat.len(),
        });
    }
    for (name, x) in [
        ("k_scale", b.k_scale),
        ("v_scale", b.v_scale),
        ("r_k", b.r_k),
        ("rho_v", b.rho_v),
    ] {
        require_finite(x, name)?;
    }
    let sk = b.k_scale as f64;
    let sv = b.v_scale as f64;
    let n = k_flat.len() / dim;
    for t in 0..n {
        for d in 0..dim {
            let x = k_flat[t * dim + d] as f64;
            let lo = b.k_min[d] as f64 * sk;
            let hi = b.k_max[d] as f64 * sk;
            if !(lo <= x && x <= hi) {
                return Err(MomentError::BoundsViolation);
            }
        }
        let mut sk2 = 0.0f64;
        let mut sv2 = 0.0f64;
        for d in 0..dim {
            let dk = k_flat[t * dim + d] as f64 - b.k_mu[d] as f64 * sk;
            let dv = v_flat[t * dim + d] as f64 - b.v_bar[d] as f64 * sv;
            sk2 += dk * dk;
            sv2 += dv * dv;
        }
        if sk2.sqrt() > b.r_k as f64 || sv2.sqrt() > b.rho_v as f64 {
            return Err(MomentError::BoundsViolation);
        }
    }
    Ok(())
}

/// Re-certify the radii of a record against its source block, rounding
/// outwards. Used after `from_bytes` / any record mutation.
fn recheck_radii(b: &mut MomentBox, k_flat: &[f32], v_flat: &[f32]) -> Result<(), MomentError> {
    let dim = b.dim;
    let n = k_flat.len() / dim;
    let sk = b.k_scale as f64;
    let sv = b.v_scale as f64;
    let mut r_k = 0.0f64;
    let mut rho_v = 0.0f64;
    for t in 0..n {
        let mut sk2 = 0.0f64;
        let mut sv2 = 0.0f64;
        for d in 0..dim {
            let dk = k_flat[t * dim + d] as f64 - b.k_mu[d] as f64 * sk;
            let dv = v_flat[t * dim + d] as f64 - b.v_bar[d] as f64 * sv;
            sk2 += dk * dk;
            sv2 += dv * dv;
        }
        r_k = r_k.max(sk2.sqrt());
        rho_v = rho_v.max(sv2.sqrt());
    }
    b.r_k = outward_radius(r_k, "key radius")?;
    b.rho_v = outward_radius(rho_v, "value radius")?;
    Ok(())
}

// ── Theorem 1: certified partition bounds ─────────────────────────────────────

/// Certified logit bounds for one block, on the softmax-scaled score
/// `s * q^T k` (Theorem 1). All arithmetic is f64 on exact `code * scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockBounds {
    /// Certified lower logit bound `s * L_J(q)` (Jensen + int8 mean slack).
    pub lower: f64,
    /// Certified upper logit bound `s * U(q)` (intersection of box and ball).
    pub upper: f64,
}

fn checked_query(q: &[f32], dim: usize) -> Result<Vec<f64>, MomentError> {
    if q.len() != dim {
        return Err(MomentError::DimMismatch {
            expected: dim,
            got: q.len(),
        });
    }
    let mut qf = Vec::with_capacity(dim);
    for (i, &x) in q.iter().enumerate() {
        if !x.is_finite() {
            return Err(MomentError::NonFinite {
                what: format!("q[{i}] = {x}"),
            });
        }
        qf.push(x as f64);
    }
    Ok(qf)
}

/// Certified upper logit `s * U_b(q) = min(U_box, U_ball)` for one block
/// against query `q` (Theorem 1, upper bound only).
pub fn box_upper_logit(b: &MomentBox, q: &[f32], softmax_scale: f64) -> Result<f64, MomentError> {
    let bounds = score_bounds(b, q, softmax_scale)?;
    Ok(bounds.upper)
}

/// Full Theorem 1 bound pair `(s*L_J(q), s*U(q))` for one block.
pub fn score_bounds(
    b: &MomentBox,
    q: &[f32],
    softmax_scale: f64,
) -> Result<BlockBounds, MomentError> {
    if !softmax_scale.is_finite() {
        return Err(MomentError::NonFinite {
            what: format!("softmax_scale = {softmax_scale}"),
        });
    }
    let qf = checked_query(q, b.dim)?;
    let sk = b.k_scale as f64;
    let kmin = b.k_min_f64();
    let kmax = b.k_max_f64();
    let mu = b.k_mu_f64();

    // ||q||_2 and ||mu_hat||_2, fixed order.
    let mut q_sq = 0.0f64;
    let mut mu_sq = 0.0f64;
    for j in 0..b.dim {
        q_sq += qf[j] * qf[j];
        mu_sq += mu[j] * mu[j];
    }
    let q_n = q_sq.sqrt();
    let mu_n = mu_sq.sqrt();

    // Box upper: q+ · k_max + q- · k_min + Higham margin on the worst-corner norm.
    let c_d = higham_margin(b.dim);
    let mut box_up = 0.0f64;
    let mut corner_sq = 0.0f64;
    for j in 0..b.dim {
        let qp = qf[j].max(0.0);
        let qm = qf[j].min(0.0);
        box_up += qp * kmax[j] + qm * kmin[j];
        let corner = kmin[j].abs().max(kmax[j].abs());
        corner_sq += corner * corner;
    }
    box_up += c_d * q_n * corner_sq.sqrt();

    // Ball upper: q·mu + ||q|| r_k + Higham margin on ||mu||.
    let mut q_dot_mu = 0.0f64;
    for j in 0..b.dim {
        q_dot_mu += qf[j] * mu[j];
    }
    let ball_up = q_dot_mu + q_n * (b.r_k as f64) + c_d * q_n * mu_n;

    let upper_raw = box_up.min(ball_up);
    // Jensen lower with the int8 mean-quantization slack (1/2 sqrt(d) s_k ||q||).
    let lower_raw = q_dot_mu - c_d * q_n * mu_n - 0.5 * (b.dim as f64).sqrt() * sk * q_n;
    let lower_raw = lower_raw.min(upper_raw);
    if !upper_raw.is_finite() || !lower_raw.is_finite() {
        return Err(MomentError::NonFinite {
            what: "score bound accumulation overflow".to_string(),
        });
    }
    Ok(BlockBounds {
        lower: softmax_scale * lower_raw,
        upper: softmax_scale * upper_raw,
    })
}

// ── exact partials and LSE merge ──────────────────────────────────────────────

/// One split-attention partial state `(out, m, l)` in f64. `out` is the
/// normalized weighted mean over this partial's tokens; `m` the log-space
/// anchor (the running max logit for exact partials); `l` the running sum of
/// `exp(logit - m)`.
///
/// Single invariant (the ONLY mass representation): the partial's total
/// softmax mass is `Z = l * exp(m)`, so [`AttentionPartial::log_z`] is always
/// `m + ln(l)`. Every constructor must satisfy it — in particular the virtual
/// pruned-set partial built by [`CertifiedAttention::certified_attention`]
/// carries its raw mass directly as `(m = 0, l = Z_p)` (relative to the 0
/// anchor), never `(m = ln Z_p, l = Z_p)`, which would encode `Z_p²` and make
/// `log_z()` report `2·ln Z_p`.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionPartial {
    pub out: Vec<f64>,
    pub m: f64,
    pub l: f64,
}

impl AttentionPartial {
    /// The all-masked identity: `m = -inf`, `l = 0`, zero output.
    pub fn empty(dim: usize) -> Self {
        Self {
            out: vec![0.0; dim],
            m: f64::NEG_INFINITY,
            l: 0.0,
        }
    }

    /// `log(sum exp(logit))` for this partial (`-inf` when empty).
    pub fn log_z(&self) -> f64 {
        if self.m == f64::NEG_INFINITY || self.l == 0.0 {
            f64::NEG_INFINITY
        } else {
            self.m + self.l.ln()
        }
    }

    fn validate(&self) -> Result<(), MomentError> {
        for (i, &x) in self.out.iter().enumerate() {
            if !x.is_finite() {
                return Err(MomentError::NonFinite {
                    what: format!("partial out[{i}] = {x}"),
                });
            }
        }
        if !self.m.is_finite() && self.m != f64::NEG_INFINITY {
            return Err(MomentError::NonFinite {
                what: format!("partial m = {}", self.m),
            });
        }
        if !self.l.is_finite() || self.l < 0.0 {
            return Err(MomentError::NonFinite {
                what: format!("partial l = {}", self.l),
            });
        }
        Ok(())
    }
}

/// Exact online-softmax attention over a token set, in f64 with fixed token
/// order. Returns the `(out, m, l)` partial; an empty token set returns the
/// all-masked identity partial (the plan §4 merge identity). Fails loud on
/// geometry mismatch or non-finite input.
pub fn exact_attention(
    q: &[f32],
    k_flat: &[f32],
    v_flat: &[f32],
    dim: usize,
    softmax_scale: f64,
) -> Result<AttentionPartial, MomentError> {
    if !softmax_scale.is_finite() {
        return Err(MomentError::NonFinite {
            what: format!("softmax_scale = {softmax_scale}"),
        });
    }
    let qf = checked_query(q, dim)?;
    // Plan §4: an empty token set is the all-masked identity partial, not an
    // error — an all-cold step (zero resident tokens) must still merge.
    if k_flat.is_empty() || v_flat.is_empty() {
        return Ok(AttentionPartial::empty(dim));
    }
    if k_flat.len() % dim != 0 || v_flat.len() != k_flat.len() {
        return Err(MomentError::DimMismatch {
            expected: k_flat.len(),
            got: v_flat.len(),
        });
    }
    let n = k_flat.len() / dim;
    let mut m = f64::NEG_INFINITY;
    let mut logits = Vec::with_capacity(n);
    for t in 0..n {
        let row = &k_flat[t * dim..(t + 1) * dim];
        let mut acc = 0.0f64;
        for j in 0..dim {
            let x = row[j];
            if !x.is_finite() {
                return Err(MomentError::NonFinite {
                    what: format!("k[{t},{j}] = {x}"),
                });
            }
            acc += qf[j] * x as f64;
        }
        let logit = softmax_scale * acc;
        if !logit.is_finite() {
            return Err(MomentError::NonFinite {
                what: format!("logit[{t}] = {logit}"),
            });
        }
        m = m.max(logit);
        logits.push(logit);
    }
    let mut l = 0.0f64;
    let mut out = vec![0.0f64; dim];
    for (t, &logit) in logits.iter().enumerate() {
        let w = (logit - m).exp();
        l += w;
        let row = &v_flat[t * dim..(t + 1) * dim];
        for (j, &x) in row.iter().enumerate() {
            if !x.is_finite() {
                return Err(MomentError::NonFinite {
                    what: format!("v[{t},{j}] = {x}"),
                });
            }
            out[j] += w * x as f64;
        }
    }
    if l > 0.0 {
        for x in out.iter_mut() {
            *x /= l;
        }
    }
    Ok(AttentionPartial { out, m, l })
}

/// Exact online log-sum-exp merge of partials in fixed input order (the plan
/// §4 merge contract: fixed (tier, index) order, no reordering). Empty
/// (`m = -inf, l = 0`) partials are the merge identity.
pub fn merge_attention_partials(
    partials: &[AttentionPartial],
) -> Result<AttentionPartial, MomentError> {
    let dim = match partials.first() {
        Some(p) => p.out.len(),
        None => return Err(MomentError::Empty),
    };
    for p in partials {
        if p.out.len() != dim {
            return Err(MomentError::DimMismatch {
                expected: dim,
                got: p.out.len(),
            });
        }
        p.validate()?;
    }
    let mut m = f64::NEG_INFINITY;
    for p in partials {
        if !(p.m == f64::NEG_INFINITY && p.l == 0.0) {
            m = m.max(p.m);
        }
    }
    if m == f64::NEG_INFINITY {
        return Ok(AttentionPartial::empty(dim));
    }
    let mut l = 0.0f64;
    let mut out = vec![0.0f64; dim];
    for p in partials {
        if p.m == f64::NEG_INFINITY && p.l == 0.0 {
            continue;
        }
        let e = (p.m - m).exp();
        let w = p.l * e;
        l += w;
        for (o, &x) in out.iter_mut().zip(p.out.iter()) {
            *o += x * w;
        }
    }
    if !l.is_finite() || l <= 0.0 {
        return Err(MomentError::NonFinite {
            what: format!("merge l = {l}"),
        });
    }
    for x in out.iter_mut() {
        *x /= l;
        if !x.is_finite() {
            return Err(MomentError::NonFinite {
                what: "merge output".to_string(),
            });
        }
    }
    Ok(AttentionPartial { out, m, l })
}

// ── certified zero-drop attention (Theorems 2 / 2b) ───────────────────────────

/// Certified attention driver over one fixed geometry `(dim, softmax_scale)`.
#[derive(Debug, Clone, Copy)]
pub struct CertifiedAttention {
    pub dim: usize,
    pub softmax_scale: f64,
}

/// Result of a certified zero-drop step over `E` (exact set) plus `P`
/// (pruned/miss blocks represented by their moment boxes).
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedOutput {
    /// Zero-drop estimate `\hat{o}` (f32 view of the f64 partial output).
    pub out: Vec<f32>,
    /// Exact-set-only output `o_E` (what naive dropping would return).
    pub out_exact_set: Vec<f32>,
    /// `log Z` of the merged partial.
    pub log_z: f64,
    /// Theorem 2 (linear partition) error certificate.
    pub bound_lin: f64,
    /// Theorem 2b (self-normalized convex hull) error certificate.
    pub bound_sn: f64,
    /// Naive-drop error bound `alpha_max * max_b(rho_b + ||v_bar_b - o_E||)`.
    pub naive_bound: f64,
}

impl CertifiedOutput {
    /// The shipping certificate: `min(E_lin, E_sn)`.
    pub fn error_bound(&self) -> f64 {
        self.bound_lin.min(self.bound_sn)
    }
}

impl CertifiedAttention {
    /// Validate geometry up front; fails loud on empty dim or non-finite scale.
    pub fn new(dim: usize, softmax_scale: f64) -> Result<Self, MomentError> {
        if dim == 0 {
            return Err(MomentError::Empty);
        }
        if !softmax_scale.is_finite() {
            return Err(MomentError::NonFinite {
                what: format!("softmax_scale = {softmax_scale}"),
            });
        }
        Ok(Self { dim, softmax_scale })
    }

    /// Exact attention over a token set with this driver's geometry.
    pub fn exact_attention(
        &self,
        q: &[f32],
        k_flat: &[f32],
        v_flat: &[f32],
    ) -> Result<AttentionPartial, MomentError> {
        exact_attention(q, k_flat, v_flat, self.dim, self.softmax_scale)
    }

    /// Certified zero-drop step (Theorems 1, 2, 2b): exact partial over the
    /// resident set `E`, moment-box virtual partial over every pruned block,
    /// exact LSE merge, and deterministic f64 error certificates. Boxes merge
    /// in the given (tier, index) order — the caller owns determinism.
    pub fn certified_attention(
        &self,
        q: &[f32],
        k_flat: &[f32],
        v_flat: &[f32],
        boxes: &[&MomentBox],
    ) -> Result<CertifiedOutput, MomentError> {
        let qf = checked_query(q, self.dim)?;
        let p_e = self.exact_attention(q, k_flat, v_flat)?;

        // Per-box certified partition bounds and zero-drop weights (f64).
        let s = self.softmax_scale;
        let mut zb_min = Vec::with_capacity(boxes.len());
        let mut zb_max = Vec::with_capacity(boxes.len());
        let mut zt = Vec::with_capacity(boxes.len());
        let mut dz = Vec::with_capacity(boxes.len());
        let mut v_hat: Vec<Vec<f64>> = Vec::with_capacity(boxes.len());
        let mut zt_p = 0.0f64;
        let mut zp_min = 0.0f64;
        let mut zp_max = 0.0f64;
        let mut zt_v = vec![0.0f64; self.dim];
        for b in boxes {
            if b.dim != self.dim {
                return Err(MomentError::DimMismatch {
                    expected: self.dim,
                    got: b.dim,
                });
            }
            let bounds = score_bounds(b, q, s)?;
            let n = b.n_tok as f64;
            let zmin = n * bounds.lower.exp();
            let zmax = n * bounds.upper.exp();
            let mu = b.k_mu_f64();
            let mut q_dot_mu = 0.0f64;
            for j in 0..self.dim {
                q_dot_mu += qf[j] * mu[j];
            }
            let zt_b = (n * (s * q_dot_mu).exp()).clamp(zmin, zmax);
            let dz_b = (zmax - zt_b).max(zt_b - zmin);
            let vh = b.v_bar_f64();
            zt_p += zt_b;
            zp_min += zmin;
            zp_max += zmax;
            for (acc, &x) in zt_v.iter_mut().zip(vh.iter()) {
                *acc += zt_b * x;
            }
            zb_min.push(zmin);
            zb_max.push(zmax);
            zt.push(zt_b);
            dz.push(dz_b);
            v_hat.push(vh);
        }

        // Virtual partial for the pruned set, merged exactly like any other.
        // Invariant (see `AttentionPartial`): `Z = l * exp(m)` — the pruned
        // mass `Z_p` is carried RAW as `(m = 0, l = Z_p)`, anchored at 0, so
        // `log_z()` reports `ln Z_p` and the merge weight is
        // `Z_p * exp(-m_ref)` as required. The previous `(m = ln Z_p, l =
        // Z_p)` encoding doubled the mass (`Z = Z_p²`, `log_z = 2·ln Z_p`).
        let p_out: Vec<f64> = if zt_p > 0.0 {
            zt_v.iter().map(|x| x / zt_p).collect()
        } else {
            vec![0.0; self.dim]
        };
        let p_partial = if zt_p > 0.0 {
            AttentionPartial {
                out: p_out.clone(),
                m: 0.0,
                l: zt_p,
            }
        } else {
            // No pruned mass: the merge identity.
            AttentionPartial::empty(self.dim)
        };
        let merged = merge_attention_partials(&[p_e.clone(), p_partial])?;

        // Exact-set partition mass: Z_E = l_E * exp(m_E).
        let z_e = if p_e.m == f64::NEG_INFINITY {
            0.0
        } else {
            p_e.l * p_e.m.exp()
        };
        let ztot_min = z_e + zp_min;
        if ztot_min <= 0.0 {
            return Err(MomentError::NonFinite {
                what: format!("Z_tot_min = {ztot_min}"),
            });
        }
        let o_hat = &merged.out;
        let o_e = &p_e.out;

        // Theorem 2 (linear partition certificate).
        let mut e_lin = 0.0f64;
        for i in 0..boxes.len() {
            let mut dev_sq = 0.0f64;
            for (a, &x) in o_hat.iter().zip(v_hat[i].iter()) {
                let d = a - x;
                dev_sq += d * d;
            }
            e_lin += zb_max[i] * boxes[i].rho_v as f64 + dz[i] * dev_sq.sqrt();
        }
        let e_lin = e_lin / ztot_min;

        // Theorem 2b (self-normalized convex-hull certificate).
        let alpha_max = zp_max / (z_e + zp_max);
        let alpha_min = zp_min / (z_e + zp_min);
        let alpha_t = zt_p / (z_e + zt_p);
        let d_alpha = (alpha_max - alpha_t).max(alpha_t - alpha_min);
        let mut worst_sn = 0.0f64;
        let mut worst_naive = 0.0f64;
        for i in 0..boxes.len() {
            let mut sn_sq = 0.0f64;
            let mut nv_sq = 0.0f64;
            for (a, &x) in p_out.iter().zip(v_hat[i].iter()) {
                let d = a - x;
                sn_sq += d * d;
            }
            for (a, &x) in o_e.iter().zip(v_hat[i].iter()) {
                let d = a - x;
                nv_sq += d * d;
            }
            worst_sn = worst_sn.max(boxes[i].rho_v as f64 + sn_sq.sqrt());
            worst_naive = worst_naive.max(boxes[i].rho_v as f64 + nv_sq.sqrt());
        }
        let mut o_e_o_p = 0.0f64;
        for (a, &x) in o_e.iter().zip(p_out.iter()) {
            let d = a - x;
            o_e_o_p += d * d;
        }
        let e_sn = alpha_max * worst_sn + d_alpha * o_e_o_p.sqrt();
        let naive_bound = alpha_max * worst_naive;

        let out = o_hat.iter().map(|x| *x as f32).collect::<Vec<f32>>();
        for (i, &x) in out.iter().enumerate() {
            if !x.is_finite() {
                return Err(MomentError::NonFinite {
                    what: format!("certified out[{i}] = {x}"),
                });
            }
        }
        let out_exact_set = o_e.iter().map(|x| *x as f32).collect::<Vec<f32>>();
        Ok(CertifiedOutput {
            out,
            out_exact_set,
            log_z: merged.log_z(),
            bound_lin: e_lin,
            bound_sn: e_sn,
            naive_bound,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG in [-1, 1). No external deps.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / 4294967295.0) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    const DIM: usize = 64;
    const NTOK: usize = 16;

    /// Test-only bridge so tests never call `unwrap()`/`expect()` in src scope.
    trait UnwrapInTest {
        type Out;
        fn unwrap_in_test(self) -> Self::Out;
    }
    impl<T> UnwrapInTest for Result<T, MomentError> {
        type Out = T;
        fn unwrap_in_test(self) -> T {
            match self {
                Ok(v) => v,
                Err(e) => panic!("unexpected MomentError in test: {e}"),
            }
        }
    }

    fn lcg_data(seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut r = Lcg(seed);
        (r.vec(NTOK * DIM), r.vec(NTOK * DIM))
    }

    #[test]
    fn outward_scale_encloses_max_abs() {
        for &m in &[1e-6f64, 0.5, 1.0, 3.25, 127.0, 1e6, 3.0e38] {
            let s = outward_scale(m).unwrap_in_test();
            assert!(s.is_finite() && s > 0.0);
            assert!(
                (127.0f64) * (s as f64) >= m,
                "scale must enclose: 127*{s} < {m}"
            );
        }
    }

    #[test]
    fn pack_rejects_empty_and_dim_mismatch() {
        let cfg = MomentConfig { dim: DIM };
        assert!(matches!(
            pack_moment_box(&cfg, &[], &[]),
            Err(MomentError::Empty)
        ));
        let (k, v) = lcg_data(1);
        let bad_cfg = MomentConfig { dim: DIM + 1 };
        assert!(matches!(
            pack_moment_box(&bad_cfg, &k, &v),
            Err(MomentError::DimMismatch { .. })
        ));
        let short_cfg = MomentConfig { dim: 33 };
        assert!(matches!(
            pack_moment_box(&short_cfg, &k, &v),
            Err(MomentError::DimMismatch { .. })
        ));
        assert!(matches!(
            pack_moment_box(&MomentConfig { dim: 0 }, &k, &v),
            Err(MomentError::Empty)
        ));
    }

    #[test]
    fn pack_rejects_non_finite() {
        let cfg = MomentConfig { dim: 4 };
        let mut k = vec![0.5f32; 8];
        k[3] = f32::NAN;
        let v = vec![0.25f32; 8];
        assert!(matches!(
            pack_moment_box(&cfg, &k, &v),
            Err(MomentError::NonFinite { .. })
        ));
        let k2 = vec![0.5f32; 8];
        let mut v2 = vec![0.25f32; 8];
        v2[6] = f32::INFINITY;
        assert!(matches!(
            pack_moment_box(&cfg, &k2, &v2),
            Err(MomentError::NonFinite { .. })
        ));
    }

    #[test]
    fn packed_box_encloses_all_tokens() {
        let cfg = MomentConfig { dim: DIM };
        let (k, v) = lcg_data(7);
        let box_ = pack_moment_box(&cfg, &k, &v);
        assert!(box_.is_ok(), "pack failed: {box_:?}");
        let b = box_.unwrap_in_test();
        assert_eq!(b.n_tok as usize, NTOK);
        assert_eq!(b.dim, DIM);
        // Per-dim coordinate enclosure (f64 arithmetic on code * scale).
        for t in 0..NTOK {
            for d in 0..DIM {
                let x = (k[t * DIM + d]) as f64;
                let lo = (b.k_min[d] as f64) * (b.k_scale as f64);
                let hi = (b.k_max[d] as f64) * (b.k_scale as f64);
                assert!(lo <= x && x <= hi, "k[{t},{d}]={x} not in [{lo},{hi}]");
            }
        }
        // Ball enclosure around the stored means.
        let mu = b.k_mu_f64();
        let vbar = b.v_bar_f64();
        let mut worst_k = 0.0f64;
        let mut worst_v = 0.0f64;
        for t in 0..NTOK {
            let mut sk = 0.0f64;
            let mut sv = 0.0f64;
            for d in 0..DIM {
                let dk = (k[t * DIM + d]) as f64 - mu[d];
                let dv = (v[t * DIM + d]) as f64 - vbar[d];
                sk += dk * dk;
                sv += dv * dv;
            }
            worst_k = worst_k.max(sk.sqrt());
            worst_v = worst_v.max(sv.sqrt());
        }
        assert!(
            worst_k <= b.r_k as f64,
            "key radius {worst_k} exceeds certified {}",
            b.r_k
        );
        assert!(
            worst_v <= b.rho_v as f64,
            "value radius {worst_v} exceeds certified {}",
            b.rho_v
        );
    }

    #[test]
    fn mutation_breaks_enclosure_loudly() {
        // Shrink the key scale 1000x (the C3 mutation is exactly this line);
        // the box's own invariant checker must report a violation.
        let cfg = MomentConfig { dim: DIM };
        let (k, v) = lcg_data(11);
        let mut b = pack_moment_box(&cfg, &k, &v).unwrap_in_test();
        b.k_scale *= 0.001;
        assert!(matches!(
            check_enclosure(&b, &k, &v),
            Err(MomentError::BoundsViolation)
        ));
        // Value-side too.
        let mut b2 = pack_moment_box(&cfg, &k, &v).unwrap_in_test();
        b2.v_scale *= 0.001;
        assert!(matches!(
            check_enclosure(&b2, &k, &v),
            Err(MomentError::BoundsViolation)
        ));
    }

    #[test]
    fn box_bytes_round_trip() {
        let cfg = MomentConfig { dim: DIM };
        let (k, v) = lcg_data(23);
        let b = pack_moment_box(&cfg, &k, &v).unwrap_in_test();
        let bytes = b.to_bytes();
        let b2 = MomentBox::from_bytes(&bytes).unwrap_in_test();
        assert_eq!(b, b2);
        // Truncated / corrupt records fail loud.
        assert!(MomentBox::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut corrupt = bytes.clone();
        corrupt[0] ^= 0xFF;
        assert!(MomentBox::from_bytes(&corrupt).is_err());
        // A zero-token record certifies bound = 0 silently; reject loudly.
        let mut zero = bytes.clone();
        zero[10] = 0;
        zero[11] = 0;
        assert!(matches!(
            MomentBox::from_bytes(&zero),
            Err(MomentError::Empty)
        ));
    }

    #[test]
    fn dot_and_l2_are_f64_oracles() {
        let mut r = Lcg(99);
        let a = r.vec(128);
        let b = r.vec(128);
        let got = dot(&a, &b).unwrap_in_test();
        let want: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0));
        let n = l2_norm(&a).unwrap_in_test();
        let want_n: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        assert!((n - want_n).abs() <= 1e-9 * want_n.max(1.0));
        // Fail loud: dim mismatch and non-finite input.
        assert!(matches!(
            dot(&a, &b[..64]),
            Err(MomentError::DimMismatch { .. })
        ));
        let mut bad = a.clone();
        bad[0] = f32::NAN;
        assert!(matches!(dot(&bad, &b), Err(MomentError::NonFinite { .. })));
        assert!(matches!(l2_norm(&bad), Err(MomentError::NonFinite { .. })));
        assert!(matches!(dot(&a, &a), Ok(_)));
    }

    // ── Theorem 1 / 2 / 2b certificate tests (C1 second half) ─────────────────

    const CDIM: usize = 32;
    const BLOCKS: usize = 4;
    const BTOK: usize = NTOK;

    fn cert_fixture(seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut r = Lcg(seed);
        let k = r.vec(BLOCKS * BTOK * CDIM);
        let v = r.vec(BLOCKS * BTOK * CDIM);
        let q = r.vec(CDIM);
        (k, v, q)
    }

    fn block_slice(flat: &[f32], b: usize) -> &[f32] {
        &flat[b * BTOK * CDIM..(b + 1) * BTOK * CDIM]
    }

    fn blocks_to_flat(flat: &[f32], blocks: &[usize]) -> Vec<f32> {
        let mut out = Vec::new();
        for &b in blocks {
            out.extend_from_slice(block_slice(flat, b));
        }
        out
    }

    #[test]
    fn score_bounds_enclose_f64_oracle() {
        let (k, _v, q) = cert_fixture(41);
        let cfg = MomentConfig { dim: CDIM };
        let scale = 1.0 / (CDIM as f64).sqrt();
        for b in 0..BLOCKS {
            let box_ =
                pack_moment_box(&cfg, block_slice(&k, b), block_slice(&k, b)).unwrap_in_test();
            let bounds = score_bounds(&box_, &q, scale).unwrap_in_test();
            assert!(bounds.lower <= bounds.upper);
            for t in 0..BTOK {
                let row = &block_slice(&k, b)[t * CDIM..(t + 1) * CDIM];
                let logit = dot(row, &q).unwrap_in_test() * scale;
                assert!(
                    logit <= bounds.upper,
                    "oracle logit {logit} above certified upper {}",
                    bounds.upper
                );
            }
        }
        // Upper logit helper agrees with the bound.
        let box_ = pack_moment_box(&cfg, block_slice(&k, 0), block_slice(&k, 0)).unwrap_in_test();
        let up = box_upper_logit(&box_, &q, scale).unwrap_in_test();
        let bounds = score_bounds(&box_, &q, scale).unwrap_in_test();
        assert!((up - bounds.upper).abs() == 0.0);
        // Geometry and finiteness fail loud.
        assert!(matches!(
            score_bounds(&box_, &q[..8], scale),
            Err(MomentError::DimMismatch { .. })
        ));
        let mut bad_q = q.clone();
        bad_q[0] = f32::NAN;
        assert!(matches!(
            score_bounds(&box_, &bad_q, scale),
            Err(MomentError::NonFinite { .. })
        ));
    }

    #[test]
    fn certificate_holds_and_zero_drop_beats_naive() {
        let (k, v, q) = cert_fixture(77);
        let cfg = MomentConfig { dim: CDIM };
        let scale = 1.0 / (CDIM as f64).sqrt();
        let ca = CertifiedAttention::new(CDIM, scale).unwrap_in_test();

        let resident = [0usize, 1];
        let pruned = [2usize, 3];
        let rk = blocks_to_flat(&k, &resident);
        let rv = blocks_to_flat(&v, &resident);
        let boxes: Vec<MomentBox> = pruned
            .iter()
            .map(|&b| {
                pack_moment_box(&cfg, block_slice(&k, b), block_slice(&v, b)).unwrap_in_test()
            })
            .collect();
        let box_refs: Vec<&MomentBox> = boxes.iter().collect();

        let exact = ca.exact_attention(&q, &k, &v).unwrap_in_test();
        let certified = ca
            .certified_attention(&q, &rk, &rv, &box_refs)
            .unwrap_in_test();
        let l2 = |a: &[f32], b: &[f64]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = x as f64 - y;
                    d * d
                })
                .sum::<f64>()
                .sqrt()
        };
        let err_certified = l2(&certified.out, &exact.out);
        let err_naive = l2(&certified.out_exact_set, &exact.out);

        // Theorem 2/2b certificate holds on the actual output error.
        assert!(
            err_certified <= certified.error_bound(),
            "actual error {err_certified} exceeds certified bound {}",
            certified.error_bound()
        );
        // Zero-drop beats naive dropping on this dense fixture.
        assert!(
            err_certified < err_naive,
            "zero-drop error {err_certified} not better than naive {err_naive}"
        );
        // Certificate must be sane (finite, non-negative).
        assert!(certified.error_bound().is_finite());
        assert!(certified.log_z.is_finite());
    }

    #[test]
    fn all_cold_step_merges_empty_exact_partial_as_identity() {
        // P0: an all-cold step (0 exact tokens, boxes only) must merge the
        // empty resident partial as the merge identity, not error.
        let (k, v, q) = cert_fixture(131);
        let scale = 1.0 / (CDIM as f64).sqrt();
        let ca = CertifiedAttention::new(CDIM, scale).unwrap_in_test();

        // Empty exact set is the identity partial.
        let empty = ca.exact_attention(&q, &[], &[]).unwrap_in_test();
        assert_eq!(empty.m, f64::NEG_INFINITY);
        assert_eq!(empty.l, 0.0);
        assert!(empty.out.iter().all(|&x| x == 0.0));

        // Box-only certified step: output equals the box-only oracle (the
        // count-weighted softmax mixture of the stored box means).
        let cfg = MomentConfig { dim: CDIM };
        let boxes: Vec<MomentBox> = (0..BLOCKS)
            .map(|b| pack_moment_box(&cfg, block_slice(&k, b), block_slice(&v, b)).unwrap_in_test())
            .collect();
        let refs: Vec<&MomentBox> = boxes.iter().collect();
        let cold = ca.certified_attention(&q, &[], &[], &refs).unwrap_in_test();

        let qf: Vec<f64> = q.iter().map(|&x| x as f64).collect();
        let mut z = 0.0f64;
        let mut acc = vec![0.0f64; CDIM];
        for b in &boxes {
            let mu = b.k_mu_f64();
            let mut d = 0.0f64;
            for j in 0..CDIM {
                d += qf[j] * mu[j];
            }
            let zb = (b.n_tok as f64) * (scale * d).exp();
            z += zb;
            let vbar = b.v_bar_f64();
            for (a, &x) in acc.iter_mut().zip(vbar.iter()) {
                *a += zb * x;
            }
        }
        for j in 0..CDIM {
            let want = acc[j] / z;
            assert!(
                (cold.out[j] as f64 - want).abs() <= 0.02,
                "all-cold out[{j}] {} vs box-only oracle {want}",
                cold.out[j]
            );
        }
        // Naive drop over an empty exact set returns zeros.
        assert!(cold.out_exact_set.iter().all(|&x| x == 0.0));
        // Certificate stays finite and positive on the all-cold step.
        assert!(cold.error_bound().is_finite());
        assert!(cold.error_bound() > 0.0);
        assert!(cold.log_z.is_finite());
    }

    #[test]
    fn lse_merge_identity_including_minus_inf() {
        let (k, v, q) = cert_fixture(101);
        let scale = 1.0 / (CDIM as f64).sqrt();
        let ca = CertifiedAttention::new(CDIM, scale).unwrap_in_test();

        let p1 = ca
            .exact_attention(&q, block_slice(&k, 0), block_slice(&v, 0))
            .unwrap_in_test();
        let p2 = ca
            .exact_attention(&q, block_slice(&k, 1), block_slice(&v, 1))
            .unwrap_in_test();
        let merged = merge_attention_partials(&[p1.clone(), p2.clone()]).unwrap_in_test();
        let full = ca
            .exact_attention(
                &q,
                block_slice(&k, 0)
                    .iter()
                    .chain(block_slice(&k, 1).iter())
                    .copied()
                    .collect::<Vec<f32>>()
                    .as_slice(),
                &{
                    let mut x = block_slice(&v, 0).to_vec();
                    x.extend_from_slice(block_slice(&v, 1));
                    x
                },
            )
            .unwrap_in_test();

        assert_eq!(merged.out.len(), CDIM);
        for i in 0..CDIM {
            let a = merged.out[i];
            let b = full.out[i];
            assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0));
        }
        assert!((merged.log_z() - full.log_z()).abs() <= 1e-9 * full.log_z().abs().max(1.0));

        // -inf / empty partial is the merge identity.
        let empty = AttentionPartial::empty(CDIM);
        let m1 = merge_attention_partials(&[empty.clone(), p1.clone()]).unwrap_in_test();
        assert!((m1.log_z() - p1.log_z()).abs() <= 1e-12);
        for i in 0..CDIM {
            assert!((m1.out[i] - p1.out[i]).abs() <= 1e-12);
        }
        let both = merge_attention_partials(&[empty.clone(), empty]).unwrap_in_test();
        assert_eq!(both.m, f64::NEG_INFINITY);
        assert_eq!(both.l, 0.0);
        assert_eq!(both.log_z(), f64::NEG_INFINITY);
        assert!(both.out.iter().all(|&x| x == 0.0));
        // Mixed dims fail loud.
        let odd = AttentionPartial::empty(CDIM + 1);
        assert!(matches!(
            merge_attention_partials(&[p1.clone(), odd]),
            Err(MomentError::DimMismatch { .. })
        ));
        // Non-finite partial output fails loud.
        let mut bad = p1.clone();
        bad.out[0] = f64::NAN;
        assert!(matches!(
            merge_attention_partials(&[bad]),
            Err(MomentError::NonFinite { .. })
        ));
    }

    /// Exact-mass fixture: per-block constant keys on exact int8 grid points
    /// (`k_scale = 1`, codes small integers), so the manually built moment
    /// box has ZERO quantization error — its mass estimate `zt_b` is
    /// bit-identical to the block's true token mass
    /// `n_b * exp(scale * q·mu)` and `Z_p` is analytically known.
    /// Returns `(k, v, q, boxes)` with the f32 rows exactly equal to the
    /// dequantized box means.
    fn exact_mass_fixture(seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<MomentBox>) {
        let mut r = Lcg(seed);
        let q = r.vec(CDIM);
        let cfg = MomentConfig { dim: CDIM };
        let _ = cfg;
        let mut k = Vec::with_capacity(BLOCKS * BTOK * CDIM);
        let mut v = Vec::with_capacity(BLOCKS * BTOK * CDIM);
        let mut boxes = Vec::with_capacity(BLOCKS);
        for b in 0..BLOCKS {
            // Deterministic small-integer codes: dequantization is exact.
            let codes: Vec<i8> = (0..CDIM).map(|j| ((b as i8 + j as i8) % 5) - 2).collect();
            let v_codes: Vec<i8> = (0..CDIM)
                .map(|j| ((b as i8 * 2 + j as i8) % 7) - 3)
                .collect();
            let row: Vec<f32> = codes.iter().map(|&c| c as f32).collect();
            let v_row: Vec<f32> = v_codes.iter().map(|&c| c as f32).collect();
            let _ = &mut r;
            for _ in 0..BTOK {
                k.extend_from_slice(&row);
                v.extend_from_slice(&v_row);
            }
            boxes.push(MomentBox {
                dim: CDIM,
                n_tok: BTOK as u16,
                k_min: codes.clone(),
                k_max: codes.clone(),
                k_mu: codes.clone(),
                v_bar: v_codes,
                k_scale: 1.0,
                v_scale: 1.0,
                r_k: 0.0,
                rho_v: 0.0,
            });
        }
        (k, v, q, boxes)
    }

    /// The pruned-only virtual partial must report `log_z == ln(Z_p)`: with
    /// exact-mass boxes, `Z_p` is the analytic pruned mass
    /// `Σ_b n_b * exp(scale * q·mu_b)` — not twice its log.
    #[test]
    fn pruned_only_log_z_equals_ln_of_pruned_mass() {
        let (k, v, q, boxes) = exact_mass_fixture(4242);
        let scale = 1.0 / (CDIM as f64).sqrt();
        let ca = CertifiedAttention::new(CDIM, scale).unwrap_in_test();
        let refs: Vec<&MomentBox> = boxes.iter().collect();

        let cold = ca.certified_attention(&q, &[], &[], &refs).unwrap_in_test();

        // Analytic pruned mass from the boxes' exact dequantized means.
        let qf: Vec<f64> = q.iter().map(|&x| x as f64).collect();
        let mut z_p = 0.0f64;
        for b in &boxes {
            let mu = b.k_mu_f64();
            let mut d = 0.0f64;
            for j in 0..CDIM {
                d += qf[j] * mu[j];
            }
            z_p += (b.n_tok as f64) * (scale * d).exp();
        }
        let _ = (&k, &v);
        let want = z_p.ln();
        assert!(
            (cold.log_z - want).abs() <= 1e-9 * want.abs().max(1.0),
            "pruned-only log_z {} != ln(Z_p) {want}",
            cold.log_z
        );
    }

    /// On exact-mass boxes, merging the exact partial with the virtual pruned
    /// partial must reproduce the exact_attention LSE over the SAME tokens.
    #[test]
    fn merged_lse_matches_exact_attention_on_exact_mass_boxes() {
        let (k, v, q, all_boxes) = exact_mass_fixture(1717);
        let scale = 1.0 / (CDIM as f64).sqrt();
        let ca = CertifiedAttention::new(CDIM, scale).unwrap_in_test();
        // Block 0 resident (exact), blocks 1.. pruned (exact-mass virtual).
        let resident = [0usize];
        let pruned = [1usize, 2, 3];
        let boxes: Vec<MomentBox> = pruned.iter().map(|&b| all_boxes[b].clone()).collect();
        let refs: Vec<&MomentBox> = boxes.iter().collect();

        let certified = ca
            .certified_attention(
                &q,
                &blocks_to_flat(&k, &resident),
                &blocks_to_flat(&v, &resident),
                &refs,
            )
            .unwrap_in_test();

        let mut full_k = blocks_to_flat(&k, &resident);
        let mut full_v = blocks_to_flat(&v, &resident);
        full_k.extend_from_slice(&blocks_to_flat(&k, &pruned));
        full_v.extend_from_slice(&blocks_to_flat(&v, &pruned));
        let full = ca.exact_attention(&q, &full_k, &full_v).unwrap_in_test();

        assert!(
            (certified.log_z - full.log_z()).abs() <= 1e-9 * full.log_z().abs().max(1.0),
            "merged log_z {} != exact_attention log_z {}",
            certified.log_z,
            full.log_z()
        );
        for (i, (&a, &b)) in certified.out.iter().zip(full.out.iter()).enumerate() {
            let (a, b) = (a as f64, b as f64);
            // `out` is an f32 view of two different f64 accumulation orders
            // (token-ordered vs two-partial merge); agreement to f32
            // half-ulp scale is the exactness bar here, `log_z` above is the
            // tight one.
            assert!(
                (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                "merged out[{i}] {a} != exact out {b}"
            );
        }
    }
}
