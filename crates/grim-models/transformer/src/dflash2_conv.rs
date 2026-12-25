//! Pure-Rust reference implementation of the DFlash2 grouped dynamic convolution.
//!
//! Serves as the deterministic CPU oracle for verifying future ROCm/HIP kernels.
//!
//! Each layer wraps attention and FFN with a prepare/finish dynamic convolution:
//! - Input `hidden`: `[seq_len, hidden_size]`
//! - Dynamic coefficients `coef`: `[seq_len, 2 * kernel_size * num_groups]`
//!   (first half for `side = 0` prepare, second half for `side = 1` finish)
//! - Base weights `base`: `[2, kernel_size, hidden_size]`
//! - Output: `[seq_len, hidden_size]`

/// Apply the grouped causal convolution for a single side (0 = prepare, 1 = finish).
///
/// For token `t`, channel `c` in group `g = c / group_size`:
/// ```text
/// out[t, c] = sum_{k=0}^{kernel_size-1} (base[side, k, c] + coef[t, side, k, g]) * hidden[t - k, c]
/// ```
/// with zero-padding when `t < k`.
pub fn dflash2_conv_ref(
    hidden: &[f32],
    coef: &[f32],
    base: &[f32],
    seq_len: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    side: usize,
) -> Vec<f32> {
    assert!(group_size > 0 && hidden_size % group_size == 0);
    assert!(side < 2);
    let num_groups = hidden_size / group_size;
    let coef_stride = 2 * kernel_size * num_groups;
    let side_coef_off = side * kernel_size * num_groups;
    let side_base_off = side * kernel_size * hidden_size;

    assert_eq!(hidden.len(), seq_len * hidden_size);
    assert_eq!(coef.len(), seq_len * coef_stride);
    assert_eq!(base.len(), 2 * kernel_size * hidden_size);

    let mut out = vec![0.0f32; seq_len * hidden_size];
    for t in 0..seq_len {
        let out_row = &mut out[t * hidden_size..(t + 1) * hidden_size];
        let coef_row = &coef[t * coef_stride + side_coef_off..];
        for c in 0..hidden_size {
            let g = c / group_size;
            let mut acc = 0.0f32;
            for k in 0..kernel_size {
                if t >= k {
                    let h = hidden[(t - k) * hidden_size + c];
                    let w_base = base[side_base_off + k * hidden_size + c];
                    let w_dyn = coef_row[k * num_groups + g];
                    acc += (w_base + w_dyn) * h;
                }
            }
            out_row[c] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_conv_identity_with_zero_coef_and_unit_k0() {
        let seq = 4;
        let h = 4;
        let k = 2;
        let g = 2;
        let hidden: Vec<f32> = (0..seq * h).map(|i| i as f32 + 1.0).collect();
        let coef = vec![0.0f32; seq * 2 * k * (h / g)];
        let mut base = vec![0.0f32; 2 * k * h];
        // side 0, k=0 -> 1.0
        for c in 0..h {
            base[c] = 1.0;
        }
        let out = dflash2_conv_ref(&hidden, &coef, &base, seq, h, k, g, 0);
        assert_eq!(out, hidden);
    }

    #[test]
    fn dflash2_conv_causal_tap_and_dynamic_coef() {
        // seq=2, hidden=2, k=2, group_size=2 (1 group)
        let hidden = vec![1.0, 2.0, 10.0, 20.0];
        // side 0: k=0 -> +1.0, k=1 -> +2.0 for both tokens; side 1: 0
        let coef = vec![1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0];
        let base = vec![0.0f32; 2 * 2 * 2];
        let out = dflash2_conv_ref(&hidden, &coef, &base, 2, 2, 2, 2, 0);
        // t=0: k=0 only -> [1, 2] * 1 = [1, 2]
        // t=1: [10, 20]*1 + [1, 2]*2 = [12, 24]
        assert_eq!(out, vec![1.0, 2.0, 12.0, 24.0]);
    }
}
