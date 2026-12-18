//! Can the packed sign-expansion trick be used on grim's IQ2 codebook?
//!
//! Maya's expert kernels apply a weight's sign to four packed codebook bytes at
//! once: one multiply spreads the four sign bits into the high bit of four
//! bytes, then XOR masks and a two's-complement correction give the signed
//! values. The correction `(x ^ m) + (m & 0x01010101)` adds 1 to every negative
//! byte, and that addition carries into the next byte exactly when the byte is
//! 0 - which is why their note says "codebook bytes are positive and nonzero".
//!
//! This test enumerates the WHOLE IQ2_XS codebook and every sign pattern and
//! checks the packed form against the scalar form element by element. If it
//! passes, the trick is exact for this codebook; if it fails, the precondition
//! does not hold here and the kernel must keep the scalar path.

use grim_quant::iq_tables::{IQ2XS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

/// The scalar decode: codebook byte times +-1.
fn scalar(gv: u64, signs: u8, j: usize) -> f32 {
    let g = ((gv >> (8 * j)) & 0xFF) as f32;
    let sign = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
    g * sign
}

/// The packed decode for the four bytes `j0..j0+4`: XOR mask from the sign
/// bits, then the two's-complement correction, then read each byte as i8.
fn packed(gv: u64, signs: u8, j0: usize) -> [f32; 4] {
    let word = (gv >> (8 * j0)) as u32;
    let mut m: u32 = 0;
    for b in 0..4 {
        if signs & KMASK_IQ2XS[j0 + b] != 0 {
            m |= 0xFFu32 << (8 * b);
        }
    }
    let y = (word ^ m).wrapping_add(m & 0x0101_0101);
    let mut out = [0.0f32; 4];
    for b in 0..4 {
        out[b] = ((y >> (8 * b)) & 0xFF) as u8 as i8 as f32;
    }
    out
}

#[test]
fn packed_sign_expansion_is_exact_for_the_whole_iq2xs_codebook() {
    let mut checked = 0usize;
    let mut mismatches = 0usize;
    let mut first_bad = None;
    for (idx, &gv) in IQ2XS_GRID.iter().enumerate() {
        for (si, &signs) in KSIGNS_IQ2XS.iter().enumerate() {
            for j0 in [0usize, 4] {
                let got = packed(gv, signs, j0);
                for b in 0..4 {
                    let want = scalar(gv, signs, j0 + b);
                    checked += 1;
                    if got[b].to_bits() != want.to_bits() {
                        mismatches += 1;
                        if first_bad.is_none() {
                            first_bad = Some((idx, si, j0 + b, want, got[b]));
                        }
                    }
                }
            }
        }
    }
    eprintln!("[packed-sign] checked {checked} values, {mismatches} mismatches, first bad {first_bad:?}");
    assert_eq!(
        mismatches, 0,
        "the packed sign expansion is not exact for this codebook (first differ {first_bad:?}) - \
         the carry-free precondition fails, so the kernel must keep the scalar path"
    );
}
