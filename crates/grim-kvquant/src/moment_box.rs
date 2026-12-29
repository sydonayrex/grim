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
        let k_scale = f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let v_scale = f32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let r_k = f32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let rho_v = f32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        // Recompute the fixed section size honestly (8 fields before codes).
        let _ = fixed;
        let total = 28 + 4 * dim;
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
        Ok(Self {
            dim,
            n_tok,
            k_min: it.next().unwrap_or_default(),
            k_max: it.next().unwrap_or_default(),
            k_mu: it.next().unwrap_or_default(),
            v_bar: it.next().unwrap_or_default(),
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
}
