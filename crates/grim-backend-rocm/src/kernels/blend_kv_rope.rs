//! CPU reference for fused RoPE + scatter KV cache blending.
//!
//! The HIP kernel and its launchers were archived to
//! `old/kernels/rocm/blend_kv_rope_full_gpu.rs` (2026-12-23 audit: no
//! production GPU call site). The CPU reference stays because
//! `tests/blend_kernel.rs` and `grim-engine/tests/cache_blend_prefill.rs`
//! use it as the oracle.

use grim_tensor::error::{Error, Result};

/// Configuration parameters for fused KV cache blending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendConfig {
    pub block_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub divergence_token: usize,
    /// Rotary dimension (ggml `n_rot`). Only dims `[0, rotary_dim)` rotate;
    /// `[rotary_dim, head_dim)` pass through untouched. Must be nonzero,
    /// even, and `<= head_dim`. For full-rotary models set it to `head_dim`.
    /// (rerope-golden rule: the freq denominator is `rotary_dim`, never
    /// `head_dim` — the partial-rotary trap behind the Gate D root cause.)
    pub rotary_dim: usize,
    /// GPT-J interleaved pairing (adjacent elements) instead of NeoX
    /// half-split pairing within the rotary region.
    pub interleaved: bool,
}

/// Fused KV cache blending CPU reference implementation.
/// Preserves `k_dst[..divergence_token]` and `v_dst[..divergence_token]` from existing cache,
/// and applies RoPE to `k_src[divergence_token..]` before scattering into `k_dst`.
pub fn blend_kv_rope_cpu(
    cfg: &BlendConfig,
    k_src: &[f32],
    v_src: &[f32],
    k_dst: &mut [f32],
    v_dst: &mut [f32],
    base_pos: usize,
    rope_theta: f32,
) -> Result<()> {
    blend_kv_rope_transform_cpu(
        cfg, k_src, v_src, k_dst, v_dst, None, // no unrotate; k_src is unrotated
        base_pos, rope_theta,
    )
}

/// Fused KV cache blending with two-position RoPE unrotate(old_pos) -> rotate(new_pos).
/// When `old_base_pos` is `Some(old)`, `k_src` is assumed to be POST-RoPE at `old + t` and is first unrotated
/// by `-angle_old` before being rotated by `+angle_new` at `new + t`.
/// If `old_base_pos` is `None`, standard forward-only RoPE rotation from `new + t` is performed.
pub fn blend_kv_rope_transform_cpu(
    cfg: &BlendConfig,
    k_src: &[f32],
    v_src: &[f32],
    k_dst: &mut [f32],
    v_dst: &mut [f32],
    old_base_pos: Option<usize>,
    new_base_pos: usize,
    rope_theta: f32,
) -> Result<()> {
    let elem_per_token = cfg.num_heads * cfg.head_dim;
    let expected_len = cfg.block_size * elem_per_token;

    if k_src.len() != expected_len || v_src.len() != expected_len {
        return Err(Error::Backend(format!(
            "blend_kv_rope: input buffer size mismatch (expected {expected_len}, got k={}, v={})",
            k_src.len(),
            v_src.len()
        )));
    }
    if k_dst.len() != expected_len || v_dst.len() != expected_len {
        return Err(Error::Backend(format!(
            "blend_kv_rope: destination buffer size mismatch (expected {expected_len}, got k={}, v={})",
            k_dst.len(),
            v_dst.len()
        )));
    }

    if cfg.divergence_token > cfg.block_size {
        return Err(Error::Backend(format!(
            "blend_kv_rope: divergence_token {} exceeds block_size {}",
            cfg.divergence_token, cfg.block_size
        )));
    }
    let n_rot = cfg.rotary_dim;
    if n_rot == 0 || n_rot > cfg.head_dim || n_rot % 2 != 0 || cfg.head_dim % 2 != 0 {
        return Err(Error::Backend(format!(
            "blend_kv_rope: invalid rotary_dim {n_rot} for head_dim {} (need 0 < n_rot <= head_dim, both even)",
            cfg.head_dim
        )));
    }

    // Copy divergent tail for V (no RoPE on V)
    let tail_start = cfg.divergence_token * elem_per_token;
    v_dst[tail_start..].copy_from_slice(&v_src[tail_start..]);

    // Apply RoPE and copy divergent tail for K. Golden conventions
    // (crates/grim-backend-cpu/tests/rerope_golden.rs): freq denominator is
    // n_rot; pairing lives entirely within [0, n_rot); dims >= n_rot pass
    // through untouched; retargeting applies no mscale (the cached K already
    // carries M·R(old)·x, so unrotate→rotate is a pure delta rotation).
    let half_rot = n_rot / 2;
    for t in cfg.divergence_token..cfg.block_size {
        let token_offset = t * elem_per_token;

        for h in 0..cfg.num_heads {
            let head_offset = token_offset + h * cfg.head_dim;

            // Pass-through dims beyond the rotary region
            for d in n_rot..cfg.head_dim {
                k_dst[head_offset + d] = k_src[head_offset + d];
            }

            for d in 0..half_rot {
                let freq = 1.0 / (rope_theta.powf((2 * d) as f32 / n_rot as f32));
                let delta_pos = match old_base_pos {
                    Some(old) => (new_base_pos as f32) - (old as f32),
                    None => (new_base_pos + t) as f32,
                };
                let angle = delta_pos * freq;
                let (sin_val, cos_val) = angle.sin_cos();

                let (i0, i1) = if cfg.interleaved {
                    (2 * d, 2 * d + 1)
                } else {
                    (d, d + half_rot)
                };

                let k0 = k_src[head_offset + i0];
                let k1 = k_src[head_offset + i1];

                // Rotary rotation by angle (delta_pos)
                k_dst[head_offset + i0] = k0 * cos_val - k1 * sin_val;
                k_dst[head_offset + i1] = k0 * sin_val + k1 * cos_val;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The archived HIP source must stay byte-identical to the CPU oracle on
    /// the golden shapes the old parity tests used; this only checks the CPU
    /// reference still behaves (full GPU parity lived in tests/blend_kernel.rs
    /// against this same fn).
    #[test]
    fn blend_kv_rope_cpu_preserves_prefix_and_rotates_tail() {
        let cfg = BlendConfig {
            block_size: 4,
            num_heads: 2,
            head_dim: 8,
            divergence_token: 1,
            rotary_dim: 8,
            interleaved: false,
        };
        let n = cfg.block_size * cfg.num_heads * cfg.head_dim;
        let k_src: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
        let v_src: Vec<f32> = (0..n).map(|i| i as f32 * -0.5).collect();
        let mut k_dst = vec![0.0f32; n];
        let mut v_dst = vec![0.0f32; n];
        blend_kv_rope_cpu(&cfg, &k_src, &v_src, &mut k_dst, &mut v_dst, 0, 10000.0).unwrap();
        // Caller contract: prefix slots (< divergence_token) keep whatever the
        // destination already holds — the fn leaves them untouched.
        let elem = cfg.num_heads * cfg.head_dim;
        assert!(k_dst[..elem].iter().all(|v| *v == 0.0));
        assert!(v_dst[..elem].iter().all(|v| *v == 0.0));
        // Tail is written: V verbatim, K rotated (d=0 freq=1 -> non-trivially
        // different from the unrotated source).
        assert_eq!(&v_dst[elem..], &v_src[elem..]);
        assert!(k_dst[elem..] != k_src[elem..]);
    }
}
