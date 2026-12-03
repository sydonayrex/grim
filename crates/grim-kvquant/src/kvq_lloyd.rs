//! openset P1.1: Hadamard + Lloyd-Max `KV4` / `KV5` / `KV6` 256-dim KV row quantizer.
//!
//! Block layout (one 256-value `(token, kv_head)` row):
//! - 4 B `f32` least-squares gain `d`
//! - `32 * bits` B packed little-endian `bits`-bit codes (`132 / 164 / 196 B` for 4/5/6-bit)
//!   where `code = (sign << (bits - 1)) | level_idx`.

pub const KVQ_BLOCK_ELEMS: usize = 256;

pub const KVQ_LV4: [i8; 8] = [6, 18, 30, 43, 58, 74, 95, 126];
pub const KVQ_LV5: [i8; 16] = [
    3, 8, 13, 18, 23, 28, 34, 40, 46, 53, 60, 68, 77, 88, 102, 124,
];
pub const KVQ_LV6: [i8; 32] = [
    1, 3, 6, 8, 10, 12, 15, 17, 19, 22, 24, 27, 29, 32, 34, 37, 40, 43, 46, 49, 52, 55, 59, 63, 67,
    72, 77, 83, 89, 97, 108, 125,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvqBits {
    Kv4 = 4,
    Kv5 = 5,
    Kv6 = 6,
}

impl KvqBits {
    pub fn bits(self) -> usize {
        self as usize
    }

    pub fn block_bytes(self) -> usize {
        4 + 32 * self.bits()
    }

    pub fn levels(self) -> &'static [i8] {
        match self {
            Self::Kv4 => &KVQ_LV4,
            Self::Kv5 => &KVQ_LV5,
            Self::Kv6 => &KVQ_LV6,
        }
    }

    pub fn unit_per_sigma(self) -> f32 {
        match self {
            Self::Kv4 => 46.0,
            Self::Kv5 => 37.81,
            Self::Kv6 => 33.68,
        }
    }
}

/// Normalized 256-point Fast Walsh-Hadamard Transform (orthogonal involution: `fwht(fwht(x)) == x`).
pub fn fwht_256(buf: &mut [f32; KVQ_BLOCK_ELEMS]) {
    let mut h = 1usize;
    while h < KVQ_BLOCK_ELEMS {
        let mut i = 0;
        while i < KVQ_BLOCK_ELEMS {
            for j in i..(i + h) {
                let u = buf[j];
                let v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let scale = 1.0f32 / 16.0; // 1 / sqrt(256)
    for x in buf.iter_mut() {
        *x *= scale;
    }
}

/// Hadamard-rotate and quantize a 256-element f32 KV row into a packed `KV4`/`KV5`/`KV6` block.
pub fn quantize_block(input: &[f32; KVQ_BLOCK_ELEMS], fmt: KvqBits) -> Vec<u8> {
    let mut x = *input;
    fwht_256(&mut x);

    let bits = fmt.bits();
    let lv = fmt.levels();
    let nl = lv.len();
    let mut thr = [0.0f32; 31];
    for t in 0..(nl - 1) {
        thr[t] = 0.5 * (lv[t] as f32 + lv[t + 1] as f32);
    }

    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let rms = (ss / KVQ_BLOCK_ELEMS as f32).sqrt();
    let is = if rms > 0.0 {
        fmt.unit_per_sigma() / rms
    } else {
        0.0
    };

    let mut idx = [0usize; KVQ_BLOCK_ELEMS];
    for i in 0..KVQ_BLOCK_ELEMS {
        let a = x[i].abs() * is;
        let mut k = 0usize;
        for &th in &thr[..(nl - 1)] {
            if a > th {
                k += 1;
            }
        }
        idx[i] = k;
    }

    let mut xc = 0.0f32;
    let mut cc = 0.0f32;
    for i in 0..KVQ_BLOCK_ELEMS {
        let l = lv[idx[i]] as f32;
        xc += x[i].abs() * l;
        cc += l * l;
    }
    let d = if cc > 0.0 { xc / cc } else { 0.0 };

    let mut out = vec![0u8; fmt.block_bytes()];
    out[0..4].copy_from_slice(&d.to_le_bytes());
    let qs = &mut out[4..];
    for i in 0..KVQ_BLOCK_ELEMS {
        let code = (idx[i] as u32) | if x[i] < 0.0 { nl as u32 } else { 0 };
        let bit = i * bits;
        let byte = bit >> 3;
        let sh = bit & 7;
        let v = code << sh;
        qs[byte] |= (v & 0xFF) as u8;
        if (v >> 8) != 0 {
            qs[byte + 1] |= ((v >> 8) & 0xFF) as u8;
        }
    }
    out
}

/// Unpack a `KV4`/`KV5`/`KV6` block and apply inverse FWHT back to the original basis.
pub fn dequantize_block(block: &[u8], fmt: KvqBits) -> [f32; KVQ_BLOCK_ELEMS] {
    debug_assert_eq!(block.len(), fmt.block_bytes());
    let d = f32::from_le_bytes(block[0..4].try_into().expect("4-byte gain"));
    let qs = &block[4..];
    let bits = fmt.bits();
    let lv = fmt.levels();
    let nl = lv.len() as u32;
    let mask = (1u32 << bits) - 1;

    let mut x = [0.0f32; KVQ_BLOCK_ELEMS];
    for i in 0..KVQ_BLOCK_ELEMS {
        let bit = i * bits;
        let byte = bit >> 3;
        let sh = bit & 7;
        let lo = qs[byte] as u32;
        let hi = if byte + 1 < qs.len() {
            (qs[byte + 1] as u32) << 8
        } else {
            0
        };
        let code = ((lo | hi) >> sh) & mask;
        let neg = (code & nl) != 0;
        let idx = (code & (nl - 1)) as usize;
        let val = d * (lv[idx] as f32);
        x[i] = if neg { -val } else { val };
    }
    fwht_256(&mut x);
    x
}

/// Parameterized byte size for `head_dim D in {64, 128, 256}` (`4 + (D * bits) / 8`).
pub fn block_bytes_for_dim(head_dim: usize, fmt: KvqBits) -> usize {
    4 + (head_dim * fmt.bits()) / 8
}

/// Normalized power-of-two FWHT in-place for any `D in {64, 128, 256}`.
pub fn fwht_slice(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two() && n > 0);
    let mut h = 1usize;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..(i + h) {
                let u = buf[j];
                let v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let scale = 1.0f32 / (n as f32).sqrt();
    for x in buf.iter_mut() {
        *x *= scale;
    }
}

/// CPU golden oracle: Hadamard-rotate and quantize a `D`-element (`D in {64, 128, 256}`) row.
pub fn quantize_row_d(input: &[f32], fmt: KvqBits) -> Vec<u8> {
    let n = input.len();
    debug_assert!(matches!(n, 64 | 128 | 256));
    let mut x = input.to_vec();
    fwht_slice(&mut x);

    let bits = fmt.bits();
    let lv = fmt.levels();
    let nl = lv.len();
    let mut thr = [0.0f32; 31];
    for t in 0..(nl - 1) {
        thr[t] = 0.5 * (lv[t] as f32 + lv[t + 1] as f32);
    }

    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let rms = (ss / n as f32).sqrt();
    let is = if rms > 0.0 {
        fmt.unit_per_sigma() / rms
    } else {
        0.0
    };

    let mut idx = vec![0usize; n];
    for i in 0..n {
        let a = x[i].abs() * is;
        let mut k = 0usize;
        for &th in &thr[..(nl - 1)] {
            if a > th {
                k += 1;
            }
        }
        idx[i] = k;
    }

    let mut xc = 0.0f32;
    let mut cc = 0.0f32;
    for i in 0..n {
        let l = lv[idx[i]] as f32;
        xc += x[i].abs() * l;
        cc += l * l;
    }
    let d = if cc > 0.0 { xc / cc } else { 0.0 };

    let mut out = vec![0u8; block_bytes_for_dim(n, fmt)];
    out[0..4].copy_from_slice(&d.to_le_bytes());
    let qs = &mut out[4..];
    for i in 0..n {
        let code = (idx[i] as u32) | if x[i] < 0.0 { nl as u32 } else { 0 };
        let bit = i * bits;
        let byte = bit >> 3;
        let sh = bit & 7;
        let v = code << sh;
        qs[byte] |= (v & 0xFF) as u8;
        if (v >> 8) != 0 {
            qs[byte + 1] |= ((v >> 8) & 0xFF) as u8;
        }
    }
    out
}

/// CPU golden oracle: unpack a `D`-element `KV4`/`KV5`/`KV6` block and apply inverse FWHT-D.
pub fn dequantize_row_d(block: &[u8], head_dim: usize, fmt: KvqBits) -> Vec<f32> {
    debug_assert_eq!(block.len(), block_bytes_for_dim(head_dim, fmt));
    let d = f32::from_le_bytes(block[0..4].try_into().expect("4-byte gain"));
    let qs = &block[4..];
    let bits = fmt.bits();
    let lv = fmt.levels();
    let nl = lv.len() as u32;
    let mask = (1u32 << bits) - 1;

    let mut x = vec![0.0f32; head_dim];
    for i in 0..head_dim {
        let bit = i * bits;
        let byte = bit >> 3;
        let sh = bit & 7;
        let lo = qs[byte] as u32;
        let hi = if byte + 1 < qs.len() {
            (qs[byte + 1] as u32) << 8
        } else {
            0
        };
        let code = ((lo | hi) >> sh) & mask;
        let neg = (code & nl) != 0;
        let idx = (code & (nl - 1)) as usize;
        let val = d * (lv[idx] as f32);
        x[i] = if neg { -val } else { val };
    }
    fwht_slice(&mut x);
    x
}
