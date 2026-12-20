//! Typed kernel registry.
//!
//! Every kernel a launcher can launch is a [`KernelId`]. The launch helpers
//! accept only `KernelId`, so a kernel name cannot reach the driver without
//! being registered here. Each id carries the source unit that defines it,
//! so the JIT compiles exactly the module that owns the kernel.

use super::source::KERNELS_SOURCE;
use super::charon::CHARON_SOURCE;
use super::compressed_gemm::COMPRESSED_GEMM_SOURCE;
use super::device_sampler::DEVICE_SAMPLER_SOURCE;
use super::gptq_gemm::GPTQ_GEMM_SOURCE;
use super::iq_gemm::IQ_GEMM_SOURCE;
use super::kv_dequant_attention::KV_DEQUANT_ATTENTION_SOURCE;
use super::mla_decode::MLA_DECODE_SOURCE;
use super::mxfp_gemm::MXFP_GEMM_SOURCE;
use super::nutcracker_gemm::NUTCRACKER_GEMM_SOURCE;
use super::q_gemm::Q_GEMM_SOURCE;
use super::sage_attention::SAGE_ATTENTION_SOURCE;
use super::scythe_persistent::SCYTHE_PERSISTENT_SOURCE;
use super::speculative_sampler::SPECULATIVE_SAMPLER_SOURCE;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KernelId {
    name: &'static str,
    source: &'static str,
}

impl KernelId {
    /// The CUDA symbol name, exactly as declared in the source.
    pub const fn name(self) -> &'static str { self.name }

    /// The source unit that defines this kernel.
    pub const fn source(self) -> &'static str { self.source }
}

macro_rules! kernel_registry {
    ($($ident:ident => $name:literal @ $src:expr),* $(,)?) => {
        impl KernelId {
            $(pub const $ident: KernelId = KernelId { name: $name, source: $src };)*
        }
        /// Every registered kernel, for coverage tests.
        pub const ALL_KERNELS: &[KernelId] = &[$(KernelId::$ident),*];
    };
}

kernel_registry! {
    ADD => "grim_add" @ KERNELS_SOURCE,
    ADD_RMS_NORM => "grim_add_rms_norm" @ KERNELS_SOURCE,
    ADD_SCALAR => "grim_add_scalar" @ KERNELS_SOURCE,
    BROADCAST_BIAS => "grim_broadcast_bias" @ KERNELS_SOURCE,
    DELTA_RULE_DECODE => "grim_delta_rule_decode" @ KERNELS_SOURCE,
    DEQUANT_FP8 => "grim_dequant_fp8" @ KERNELS_SOURCE,
    DEQUANT_IQ2S => "grim_dequant_iq2s" @ KERNELS_SOURCE,
    DEQUANT_IQ2XS => "grim_dequant_iq2xs" @ KERNELS_SOURCE,
    DEQUANT_IQ2XXS => "grim_dequant_iq2xxs" @ KERNELS_SOURCE,
    DEQUANT_IQ3S => "grim_dequant_iq3s" @ KERNELS_SOURCE,
    DEQUANT_IQ3XXS => "grim_dequant_iq3xxs" @ KERNELS_SOURCE,
    DEQUANT_IQ4NL => "grim_dequant_iq4nl" @ KERNELS_SOURCE,
    DEQUANT_IQ4XS => "grim_dequant_iq4xs" @ KERNELS_SOURCE,
    DEQUANT_MXFP4 => "grim_dequant_mxfp4" @ KERNELS_SOURCE,
    DEQUANT_MXFP8 => "grim_dequant_mxfp8" @ KERNELS_SOURCE,
    DEQUANT_Q4K => "grim_dequant_q4k" @ KERNELS_SOURCE,
    DEQUANT_Q5K => "grim_dequant_q5k" @ KERNELS_SOURCE,
    DEQUANT_Q6K => "grim_dequant_q6k" @ KERNELS_SOURCE,
    DEQUANT_Q8_0 => "grim_dequant_q8_0" @ KERNELS_SOURCE,
    EMBEDDING => "grim_embedding" @ KERNELS_SOURCE,
    EMBEDDING_BACKWARD => "grim_embedding_backward" @ KERNELS_SOURCE,
    FUSED_ADAMW_STEP => "grim_fused_adamw_step" @ KERNELS_SOURCE,
    FUSED_DEQUANT_GEMM_IQ2S => "grim_fused_dequant_gemm_iq2s" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_IQ2XS => "grim_fused_dequant_gemm_iq2xs" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_IQ2XXS => "grim_fused_dequant_gemm_iq2xxs" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_IQ3S => "grim_fused_dequant_gemm_iq3s" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_IQ3XXS => "grim_fused_dequant_gemm_iq3xxs" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_IQ4NL => "grim_fused_dequant_gemm_iq4nl" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_IQ4XS => "grim_fused_dequant_gemm_iq4xs" @ IQ_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_Q4K => "grim_fused_dequant_gemm_q4k" @ Q_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_Q5K => "grim_fused_dequant_gemm_q5k" @ Q_GEMM_SOURCE,
    FUSED_DEQUANT_GEMM_Q6K => "grim_fused_dequant_gemm_q6k" @ Q_GEMM_SOURCE,
    FUSED_LION_STEP => "grim_fused_lion_step" @ KERNELS_SOURCE,
    FUSED_MADAM_STEP => "grim_fused_madam_step" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_FP8 => "grim_fused_quant_gemm_fp8" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_IQ4NL => "grim_fused_quant_gemm_iq4nl" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_IQ4XS => "grim_fused_quant_gemm_iq4xs" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_MXFP4 => "grim_fused_quant_gemm_mxfp4" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_NUTCRACKER => "grim_fused_quant_gemm_nutcracker" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_Q4_K => "grim_fused_quant_gemm_q4_k" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_Q5_K => "grim_fused_quant_gemm_q5_k" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_Q6_K => "grim_fused_quant_gemm_q6_k" @ KERNELS_SOURCE,
    FUSED_QUANT_GEMM_Q8_0_PACKED => "grim_fused_quant_gemm_q8_0_packed" @ KERNELS_SOURCE,
    GATHER_ROWS_BYTES => "grim_gather_rows_bytes" @ KERNELS_SOURCE,
    GPTQ_DEQUANT_GEMM => "grim_gptq_dequant_gemm" @ GPTQ_GEMM_SOURCE,
    KDA_GATED_DELTA_RULE_BATCHED => "grim_kda_gated_delta_rule_batched" @ KERNELS_SOURCE,
    KDA_GATED_DELTA_RULE_SCAN => "grim_kda_gated_delta_rule_scan" @ KERNELS_SOURCE,
    KDA_GATED_DELTA_RULE_STEP => "grim_kda_gated_delta_rule_step" @ KERNELS_SOURCE,
    KDA_HEAD_NORM_GATE => "grim_kda_head_norm_gate" @ KERNELS_SOURCE,
    KV_DEQUANT_ATTENTION => "grim_kv_dequant_attention" @ KV_DEQUANT_ATTENTION_SOURCE,
    LOG_SOFTMAX_VJP => "grim_log_softmax_vjp_kernel" @ KERNELS_SOURCE,
    LORA_ACCUMULATE => "grim_lora_accumulate" @ KERNELS_SOURCE,
    MLA_ABSORBED_DECODE => "grim_mla_absorbed_decode" @ MLA_DECODE_SOURCE,
    MLA_ABSORBED_PREFILL => "grim_mla_absorbed_prefill" @ MLA_DECODE_SOURCE,
    MLA_Q_KV_NORM_SPLIT => "grim_mla_q_kv_norm_split" @ KERNELS_SOURCE,
    MOE_FUSED_DISPATCH => "grim_moe_fused_dispatch" @ CHARON_SOURCE,
    MUL => "grim_mul" @ KERNELS_SOURCE,
    MUL_SCALAR => "grim_mul_scalar" @ KERNELS_SOURCE,
    MXFP4_GEMM => "grim_mxfp4_gemm" @ MXFP_GEMM_SOURCE,
    NUTCRACKER_GEMM => "grim_nutcracker_gemm" @ NUTCRACKER_GEMM_SOURCE,
    NVFP4_GEMM => "grim_nvfp4_gemm" @ NUTCRACKER_GEMM_SOURCE,
    QKV_ATTENTION => "grim_qkv_attention" @ KERNELS_SOURCE,
    QKV_ATTENTION_I2V4 => "grim_qkv_attention_i2v4" @ KERNELS_SOURCE,
    QKV_ATTENTION_I4 => "grim_qkv_attention_i4kv" @ KERNELS_SOURCE,
    QKV_ATTENTION_I8 => "grim_qkv_attention_i8kv" @ KERNELS_SOURCE,
    QKV_ATTENTION_PAGED => "grim_qkv_attention_paged" @ KERNELS_SOURCE,
    QKV_ATTENTION_PAGED_QUANT => "grim_qkv_attention_paged_quant" @ KERNELS_SOURCE,
    QKV_ATTENTION_WHITECROW => "grim_qkv_attention_whitecrow" @ KERNELS_SOURCE,
    QK_NORM_ROPE => "grim_qk_norm_rope" @ MXFP_GEMM_SOURCE,
    QUANTIZED_MATMUL_Q8_0 => "grim_quantized_matmul_q8_0" @ KERNELS_SOURCE,
    QUANT_FP8 => "grim_quant_fp8" @ KERNELS_SOURCE,
    QUANT_Q8_0 => "grim_quant_q8_0" @ KERNELS_SOURCE,
    RECIP => "grim_recip" @ KERNELS_SOURCE,
    REPEAT_PENALTY_APPLY => "grim_repeat_penalty_apply" @ DEVICE_SAMPLER_SOURCE,
    REROPE => "grim_rerope" @ KERNELS_SOURCE,
    RMSNORM_BACKWARD => "grim_rmsnorm_backward" @ KERNELS_SOURCE,
    RMS_NORM => "grim_rms_norm" @ KERNELS_SOURCE,
    RMS_NORM_INPLACE => "grim_rms_norm_inplace" @ KERNELS_SOURCE,
    ROPE => "grim_rope" @ KERNELS_SOURCE,
    ROPE_BACKWARD => "grim_rope_backward" @ KERNELS_SOURCE,
    ROPE_YARN => "grim_rope_yarn" @ KERNELS_SOURCE,
    ROW_SCALE => "grim_row_scale" @ KERNELS_SOURCE,
    RWKV_CHANNEL_MIX => "grim_rwkv_channel_mix" @ KERNELS_SOURCE,
    RWKV_CHANNEL_MIX_FULL => "grim_rwkv_channel_mix_full" @ KERNELS_SOURCE,
    RWKV_TIME_MIX => "grim_rwkv_time_mix" @ KERNELS_SOURCE,
    RWKV_WKV_RECURRENCE => "grim_rwkv_wkv_recurrence" @ KERNELS_SOURCE,
    SAGE_ATTENTION => "grim_sage_attention" @ SAGE_ATTENTION_SOURCE,
    SCYTHE_PERSISTENT => "grim_scythe_persistent_loop" @ SCYTHE_PERSISTENT_SOURCE,
    SAMPLE_LOGITS_STOCHASTIC => "grim_sample_logits_stochastic" @ DEVICE_SAMPLER_SOURCE,
    SCALE_BIAS_EPILOGUE => "grim_scale_bias_epilogue" @ KERNELS_SOURCE,
    SELECTIVE_SCAN => "grim_selective_scan" @ KERNELS_SOURCE,
    SELECTIVE_SCAN_BACKWARD => "grim_selective_scan_backward" @ KERNELS_SOURCE,
    SELECTIVE_SCAN_HEADED => "grim_selective_scan_headed" @ KERNELS_SOURCE,
    SHORT_CONV1D_CAUSAL_STEP => "grim_short_conv1d_causal_step" @ KERNELS_SOURCE,
    SILU_MUL => "grim_silu_mul" @ KERNELS_SOURCE,
    SILU_MUL_BACKWARD => "grim_silu_mul_backward" @ KERNELS_SOURCE,
    SILU_MUL_QUANT_Q8_0 => "grim_silu_mul_quant_q8_0" @ KERNELS_SOURCE,
    SOFTMAX => "grim_softmax" @ KERNELS_SOURCE,
    SOFTMAX_BACKWARD => "grim_softmax_backward" @ KERNELS_SOURCE,
    SPECULATIVE_REJECTION_SAMPLE => "grim_speculative_rejection_sample" @ SPECULATIVE_SAMPLER_SOURCE,
    SPECULATIVE_TREE_VERIFY => "grim_speculative_tree_verify" @ SPECULATIVE_SAMPLER_SOURCE,
    SQRT => "grim_sqrt" @ KERNELS_SOURCE,
    SUB => "grim_sub" @ KERNELS_SOURCE,
    TRANSPOSE_2D => "grim_transpose_2d" @ KERNELS_SOURCE,
    TREE_ATTENTION => "grim_tree_attention" @ KERNELS_SOURCE,
    W8A8_FP8_DEQUANT_GEMM => "grim_w8a8_fp8_dequant_gemm" @ COMPRESSED_GEMM_SOURCE,
    W8A8_INT8_DEQUANT_GEMM => "grim_w8a8_int8_dequant_gemm" @ COMPRESSED_GEMM_SOURCE,
    ZERO_F32 => "grim_zero_f32" @ KERNELS_SOURCE,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A macro-generated kernel is defined through `grim_<stem>_##NAME` plus an
    /// invocation of the generating macro with the concrete suffix.
    fn macro_defined(src: &str, name: &str) -> bool {
        let Some(suffix) = name.strip_prefix("grim_fused_dequant_gemm_") else {
            return false;
        };
        if !src.contains("grim_fused_dequant_gemm_##NAME") {
            return false;
        }
        src.contains(&format!("({suffix},")) || src.contains(&format!("({suffix})"))
    }

    #[test]
    fn every_registered_kernel_is_defined_exactly_once_in_its_source() {
        for kid in ALL_KERNELS {
            let src = kid.source();
            let exact = src.matches(&format!("void {}(", kid.name())).count();
            if macro_defined(src, kid.name()) {
                assert_eq!(exact, 0, "{}: macro kernel also has an exact definition", kid.name());
            } else {
                assert_eq!(
                    exact, 1,
                    "{} must be defined exactly once in its declared source, found {}",
                    kid.name(), exact
                );
            }
        }
    }

    #[test]
    fn registry_has_no_duplicate_names() {
        let mut names: Vec<_> = ALL_KERNELS.iter().map(|k| k.name()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len(), "duplicate KernelId names in registry");
    }

    /// Every registered kernel must resolve on the device: its owning source
    /// unit compiles and defines the symbol. Skips when no GPU is present.
    #[test]
    fn every_registered_kernel_resolves_on_device() {
        let dev = match crate::device::cuda_device::CudaDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIP every_registered_kernel_resolves_on_device: {e}");
                return;
            }
        };
        let mut failed = Vec::new();
        for kid in ALL_KERNELS {
            if let Err(e) = dev.resolve_kernel(*kid) {
                failed.push(format!("{}: {e}", kid.name()));
            }
        }
        assert!(failed.is_empty(), "registered kernels failed to resolve: {failed:#?}");
    }

    /// No raw kernel-name literal may be passed to a launch API: every kernel
    /// reference in device code must go through [`KernelId`]. The only literals
    /// allowed are the tracing target and the JIT cache directory.
    #[test]
    fn device_code_has_no_raw_kernel_name_literals() {
        const ALLOWED: &[&str] = &["grim_cuda", "grim_cuda_cache"];
        fn visit(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
            for entry in std::fs::read_dir(dir).expect("read_dir") {
                let path = entry.expect("entry").path();
                if path.is_dir() {
                    visit(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).expect("read source");
                    for (i, line) in text.lines().enumerate() {
                        let mut rest = line;
                        while let Some(pos) = rest.find("\"grim_") {
                            let tail = &rest[pos + 1..];
                            let end = tail[1..].find('"').map(|e| e + 1).unwrap_or(tail.len());
                            let lit = &tail[..end];
                            if !ALLOWED.contains(&lit) {
                                out.push((format!("{}:{}", path.display(), i + 1), lit.to_string()));
                            }
                            rest = &tail[end..];
                        }
                    }
                }
            }
        }
        let mut found = Vec::new();
        visit(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/device"), &mut found);
        assert!(found.is_empty(), "raw kernel-name literals in device code (use KernelId): {found:?}");
    }
}
