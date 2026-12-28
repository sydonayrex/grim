//! Host replica of the K8V4 arena's quantized K/V round-trip, used by device
//! parity gates so the f32 host oracle and the GPU see identical cell values.

/// Host replica of fp16 round-to-nearest-even, returned as f32 - what
/// `__float2half` + `__half2float` does to a block scale.
pub fn f16_rne(x: f32) -> f32 {
    let b = x.to_bits();
    let sign = b & 0x8000_0000;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return x;
    }
    if exp == 0 {
        return 0.0;
    }
    let e16 = exp - 127 + 15;
    if e16 <= 0 {
        // f16 subnormal (or zero): value = m * 2^-24, m in [0, 1024).
        let unit = 2f64.powi(-24);
        let m = ((x.abs() as f64) / unit).round_ties_even();
        let v = (m * unit) as f32;
        return if sign != 0 { -v } else { v };
    }
    let mut h = (sign >> 16) | ((e16 as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    let sgn = h & 0x8000;
    let e = (h >> 10) & 0x1F;
    let m = h & 0x3FF;
    f32::from_bits((sgn << 16) | (((e as i32) - 15 + 127) as u32) << 23 | (m << 13))
}

/// Host replica of `grim_kv_append_q81` + the K8 decode: per 32 elements,
/// `d = amax/127` (fp16-stored), `code = rn(v/d)` clamped to int8.
pub fn k8_round_trip(k: &[f32]) -> Vec<f32> {
    let mut out = k.to_vec();
    for chunk in out.chunks_mut(32) {
        let amax = chunk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = if amax / 127.0 > 1e-30 { amax / 127.0 } else { 1e-30 };
        let d16 = f16_rne(d);
        for x in chunk.iter_mut() {
            let q = (*x / d).round_ties_even().clamp(-127.0, 127.0);
            *x = d16 * q;
        }
    }
    out
}

/// Host replica of `grim_kv_append_q41` + the V4 decode: per 32 elements,
/// `d = (max-min)/15`, `m = min` (both fp16-stored), `code = rn((v-min)/d)`.
pub fn v4_round_trip(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    for chunk in out.chunks_mut(32) {
        let vmin = chunk.iter().copied().fold(f32::INFINITY, f32::min);
        let vmax = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let d = (vmax - vmin) / 15.0;
        let inv = if d > 1e-30 { 1.0 / d } else { 0.0 };
        let d16 = f16_rne(d);
        let m16 = f16_rne(vmin);
        for x in chunk.iter_mut() {
            let q = ((*x - vmin) * inv).round_ties_even().clamp(0.0, 15.0);
            *x = d16 * q + m16;
        }
    }
    out
}
