//! KV-OMNI: training-time quantization of KV activations (QAT).
//!
//! The KV cache is quantized at inference time, so training can simulate the
//! same rounding on the K/V activations it produces: the model adapts to the
//! quantization error instead of meeting it only at serve time. This module
//! holds the modality profile and the fake-quantize primitive; the forward
//! applies it (grim-engine).

/// KV-OMNI quantization profile: bits per key and per value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvOmniConfig {
    pub key_bits: u32,
    pub value_bits: u32,
}

impl KvOmniConfig {
    /// The text profile used by default (`text-shallow` / `k8v4`).
    pub fn text_default() -> Self {
        Self {
            key_bits: 8,
            value_bits: 4,
        }
    }

    /// Parse one of the documented `GRIM_KV_QUANT` modality profiles.
    pub fn from_profile(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "text-shallow" | "k8v4" | "q8v4" => Some(Self {
                key_bits: 8,
                value_bits: 4,
            }),
            "text-deep" | "k4v2" => Some(Self {
                key_bits: 4,
                value_bits: 2,
            }),
            "audio" | "k2v2" => Some(Self {
                key_bits: 2,
                value_bits: 2,
            }),
            "visual" | "k8v16" => Some(Self {
                key_bits: 8,
                value_bits: 16,
            }),
            _ => None,
        }
    }
}

impl Default for KvOmniConfig {
    fn default() -> Self {
        Self::text_default()
    }
}

/// Symmetric per-tensor fake quantization (quantize then dequantize) in
/// place, simulating what the KV cache stores. Returns the scale used.
/// `bits >= 24` is a no-op (f32 has nothing left to simulate).
pub fn fake_quantize_per_tensor(values: &mut [f32], bits: u32) -> f32 {
    if bits >= 24 || values.is_empty() {
        return 0.0;
    }
    let max_abs = values.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return 0.0;
    }
    let qmax = ((1u32 << (bits - 1)) - 1) as f32;
    let scale = max_abs / qmax;
    if scale == 0.0 || !scale.is_finite() {
        return 0.0;
    }
    for v in values.iter_mut() {
        let q = (*v / scale).round().clamp(-qmax, qmax);
        *v = q * scale;
    }
    scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_match_the_documented_table() {
        assert_eq!(
            KvOmniConfig::from_profile("text-shallow"),
            Some(KvOmniConfig {
                key_bits: 8,
                value_bits: 4
            })
        );
        assert_eq!(
            KvOmniConfig::from_profile("k4v2"),
            Some(KvOmniConfig {
                key_bits: 4,
                value_bits: 2
            })
        );
        assert_eq!(KvOmniConfig::from_profile("nonsense"), None);
    }

    #[test]
    fn fake_quant_error_is_bounded_by_half_a_scale() {
        let mut values = vec![0.0f32, 0.11, -0.37, 0.9, -1.2, 0.55];
        let original = values.clone();
        let scale = fake_quantize_per_tensor(&mut values, 4);
        assert!(scale > 0.0);
        for (q, o) in values.iter().zip(&original) {
            assert!(
                (q - o).abs() <= scale / 2.0 + 1e-6,
                "quantized {q} vs {o}, scale {scale}"
            );
        }
        // The largest magnitude element is exactly representable.
        assert_eq!(values.iter().cloned().fold(0.0f32, |a, v| a.max(v.abs())), 1.2);
    }

    #[test]
    fn high_bits_and_zero_tensors_are_noops() {
        let mut values = vec![0.3f32, -0.7];
        fake_quantize_per_tensor(&mut values, 32);
        assert_eq!(values, vec![0.3, -0.7]);

        let mut zeros = vec![0.0f32; 4];
        assert_eq!(fake_quantize_per_tensor(&mut zeros, 4), 0.0);
        assert_eq!(zeros, vec![0.0; 4]);
    }

    #[test]
    fn lower_bits_quantize_more_coarsely() {
        let mut coarse = vec![0.1f32, 0.35, -0.62, 0.99];
        let mut fine = coarse.clone();
        let coarse_scale = fake_quantize_per_tensor(&mut coarse, 2);
        let fine_scale = fake_quantize_per_tensor(&mut fine, 8);
        assert!(coarse_scale > fine_scale);
        let coarse_err: f32 = coarse
            .iter()
            .zip([0.1f32, 0.35, -0.62, 0.99])
            .map(|(q, o)| (q - o).abs())
            .sum();
        let fine_err: f32 = fine
            .iter()
            .zip([0.1f32, 0.35, -0.62, 0.99])
            .map(|(q, o)| (q - o).abs())
            .sum();
        assert!(coarse_err > fine_err);
    }
}
