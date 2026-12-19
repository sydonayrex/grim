//! Build script for the Vulkan backend.
//!
//! Compiles every GLSL compute kernel to SPIR-V via `glslangValidator` at
//! compile time. The `.spv` blobs are embedded into the crate via
//! `include_bytes!`, so `spirv_for()` returns genuine SPIR-V with no runtime
//! dependency on an external compiler. All kernels share a single
//! `push_constant` `Params` block, with dynamic dispatch values supplied via
//! push constants rather than baked into shader source.

use std::path::PathBuf;
use std::process::Command;

/// Load a kernel source file as-is (already contains `#version` and `PARAMS_GLSL`).
fn load_kernel(name: &str) -> String {
    let path = PathBuf::from("kernels").join(format!("{name}.comp"));
    std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("Failed to read kernel source: {}", path.display()))
}

/// (kernel name, glsl source) used for `.comp`/`.spv` files and `include_bytes!` constants.
fn kernels() -> Vec<(&'static str, String)> {
    vec![
        ("add", load_kernel("add")),
        ("mul", load_kernel("mul")),
        ("silu_mul", load_kernel("silu_mul")),
        ("rms_norm", load_kernel("rms_norm")),
        ("rmsnorm_backward", load_kernel("rmsnorm_backward")),
        ("add_rms_norm", load_kernel("add_rms_norm")),
        ("softmax", load_kernel("softmax")),
        ("softmax_backward", load_kernel("softmax_backward")),
        ("embedding", load_kernel("embedding")),
        ("embedding_backward", load_kernel("embedding_backward")),
        ("matmul_32", load_kernel("matmul_tile_32")),
        ("matmul_64", load_kernel("matmul_tile_64")),
        ("matmul_64_bf16", load_kernel("matmul_tile_64_bf16")),
        ("qkv_attention", load_kernel("qkv_attention")),
        ("qkv_attention_swa", load_kernel("qkv_attention_swa")),
        ("mul_scalar", load_kernel("mul_scalar")),
        ("sub", load_kernel("sub")),
        ("add_scalar", load_kernel("add_scalar")),
        ("sub_scalar", load_kernel("sub_scalar")),
        ("div_scalar", load_kernel("div_scalar")),
        ("reduce_sum", load_kernel("reduce_sum")),
        ("reduce_max", load_kernel("reduce_max")),
        ("argmax", load_kernel("argmax")),
        ("transpose_2d", load_kernel("transpose_2d")),
        ("broadcast_bias", load_kernel("broadcast_bias")),
        ("scale_bias_epilogue", load_kernel("scale_bias_epilogue")),
        ("sqrt", load_kernel("sqrt")),
        ("recip", load_kernel("recip")),
        ("rope", load_kernel("rope")),
        ("rope_backward", load_kernel("rope_backward")),
        ("rope_yarn", load_kernel("rope_yarn")),
        ("rerope", load_kernel("rerope")),
        (
            "fused_dequant_gemm_q4k",
            load_kernel("fused_dequant_gemm_q4k"),
        ),
        (
            "fused_dequant_gemm_q5k",
            load_kernel("fused_dequant_gemm_q5k"),
        ),
        (
            "fused_dequant_gemm_q6k",
            load_kernel("fused_dequant_gemm_q6k"),
        ),
        (
            "fused_dequant_gemm_q8_0",
            load_kernel("fused_dequant_gemm_q8_0"),
        ),
        (
            "fused_dequant_gemm_iq4nl",
            load_kernel("fused_dequant_gemm_iq4nl"),
        ),
        (
            "fused_dequant_gemm_iq4xs",
            load_kernel("fused_dequant_gemm_iq4xs"),
        ),
        (
            "fused_dequant_gemm_iq3xxs",
            load_kernel("fused_dequant_gemm_iq3xxs"),
        ),
        (
            "fused_dequant_gemm_iq3s",
            load_kernel("fused_dequant_gemm_iq3s"),
        ),
        (
            "fused_dequant_gemm_iq2xxs",
            load_kernel("fused_dequant_gemm_iq2xxs"),
        ),
        (
            "fused_dequant_gemm_iq2xs",
            load_kernel("fused_dequant_gemm_iq2xs"),
        ),
        (
            "fused_dequant_gemm_iq2s",
            load_kernel("fused_dequant_gemm_iq2s"),
        ),
        (
            "fused_dequant_gemm_fp8_e4m3",
            load_kernel("fused_dequant_gemm_fp8_e4m3"),
        ),
        (
            "fused_dequant_gemm_mxfp4",
            load_kernel("fused_dequant_gemm_mxfp4"),
        ),
        (
            "fused_dequant_gemm_nutcracker",
            load_kernel("fused_dequant_gemm_nutcracker"),
        ),
        (
            "fused_dequant_gemm_w8a8_fp8",
            load_kernel("fused_dequant_gemm_w8a8_fp8"),
        ),
        (
            "fused_dequant_gemm_w8a8_int8",
            load_kernel("fused_dequant_gemm_w8a8_int8"),
        ),
        ("kv_dequant_attention", load_kernel("kv_dequant_attention")),
        ("log_softmax_vjp", load_kernel("log_softmax_vjp")),
        ("selective_scan", load_kernel("selective_scan")),
        ("qkv_attention_paged", load_kernel("qkv_attention_paged")),
        (
            "qkv_attention_paged_swa",
            load_kernel("qkv_attention_paged_swa"),
        ),
        ("tree_attention", load_kernel("tree_attention")),
        ("flash_attention", load_kernel("flash_attention")),
        ("silu_mul_backward", load_kernel("silu_mul_backward")),
        (
            "quantized_matmul_backward_dx",
            load_kernel("quantized_matmul_backward_dx"),
        ),
        (
            "quantized_matmul_backward_dx_q8_0",
            load_kernel("quantized_matmul_backward_dx_q8_0"),
        ),
        (
            "quantized_matmul_backward_dx_generic",
            load_kernel("quantized_matmul_backward_dx_generic"),
        ),
        ("rwkv_time_mix", load_kernel("rwkv_time_mix")),
        ("rwkv_channel_mix", load_kernel("rwkv_channel_mix")),
        ("all_reduce", load_kernel("all_reduce")),
        ("ring_allreduce", load_kernel("ring_allreduce")),
        ("comm_fuse_reduce", load_kernel("comm_fuse_reduce")),
        ("quant_q8_0", load_kernel("quant_q8_0")),
        ("quant_fp8", load_kernel("quant_fp8")),
        (
            "fused_quant_gemm_q8_0",
            load_kernel("fused_quant_gemm_q8_0"),
        ),
        ("fused_quant_gemm_fp8", load_kernel("fused_quant_gemm_fp8")),
        ("moe_fused_dispatch", load_kernel("moe_fused_dispatch")),
        ("mla_decode", load_kernel("mla_decode")),
        ("sage_attention", load_kernel("sage_attention")),
        ("fused_adamw", load_kernel("fused_adamw")),
        ("fused_lion", load_kernel("fused_lion")),
        ("mrope", load_kernel("mrope")),
        ("marlin_gemm", load_kernel("marlin_gemm")),
        ("fused_linear_ce", load_kernel("fused_linear_ce")),
        ("flash_decode_split_k", load_kernel("flash_decode_split_k")),
        ("softmax_merge", load_kernel("softmax_merge")),
        (
            "qkv_attention_paged_dequant",
            load_kernel("qkv_attention_paged_dequant"),
        ),
        ("speculative_acceptor", load_kernel("speculative_acceptor")),
        (
            "cooperative_matrix_gemm",
            load_kernel("cooperative_matrix_gemm"),
        ),
        ("charon_backward", load_kernel("charon_backward")),
        ("moe_mega_kernel", load_kernel("moe_mega_kernel")),
        (
            "short_conv1d_causal_step",
            load_kernel("short_conv1d_causal_step"),
        ),
        (
            "gated_delta_net_decode",
            load_kernel("gated_delta_net_decode"),
        ),
        ("mla_qkv_norm_split", load_kernel("mla_qkv_norm_split")),
        (
            "selective_scan_headed",
            load_kernel("selective_scan_headed"),
        ),
        ("fused_mxfp4_qkv", load_kernel("fused_mxfp4_qkv")),
        (
            "block_diffusion_attention",
            load_kernel("block_diffusion_attention"),
        ),
        ("delta_rule_decode", load_kernel("delta_rule_decode")),
        ("rwkv_wkv_recurrence", load_kernel("rwkv_wkv_recurrence")),
        (
            "rwkv_channel_mix_full",
            load_kernel("rwkv_channel_mix_full"),
        ),
    ]
}

fn vulkan_available() -> bool {
    for p in [
        "/usr/lib/x86_64-linux-gnu/libvulkan.so",
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib64/libvulkan.so",
        "/usr/lib64/libvulkan.so.1",
        "/usr/local/lib/libvulkan.so",
    ] {
        if std::path::Path::new(p).exists() {
            return true;
        }
    }
    false
}

fn main() {
    if vulkan_available() {
        println!("cargo:rustc-link-lib=dylib=vulkan");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels/add.comp");
    println!("cargo:rerun-if-changed=kernels/mul.comp");
    println!("cargo:rerun-if-changed=kernels/silu_mul.comp");
    println!("cargo:rerun-if-changed=kernels/rms_norm.comp");
    println!("cargo:rerun-if-changed=kernels/rmsnorm_backward.comp");
    println!("cargo:rerun-if-changed=kernels/softmax.comp");
    println!("cargo:rerun-if-changed=kernels/softmax_backward.comp");
    println!("cargo:rerun-if-changed=kernels/embedding.comp");
    println!("cargo:rerun-if-changed=kernels/embedding_backward.comp");
    println!("cargo:rerun-if-changed=kernels/matmul_tile_32.comp");
    println!("cargo:rerun-if-changed=kernels/matmul_tile_64.comp");
    println!("cargo:rerun-if-changed=kernels/matmul_tile_64_bf16.comp");
    println!("cargo:rerun-if-changed=kernels/qkv_attention.comp");
    println!("cargo:rerun-if-changed=kernels/qkv_attention_swa.comp");
    println!("cargo:rerun-if-changed=kernels/mul_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/sub.comp");
    println!("cargo:rerun-if-changed=kernels/add_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/sub_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/div_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/reduce_sum.comp");
    println!("cargo:rerun-if-changed=kernels/reduce_max.comp");
    println!("cargo:rerun-if-changed=kernels/argmax.comp");
    println!("cargo:rerun-if-changed=kernels/transpose_2d.comp");
    println!("cargo:rerun-if-changed=kernels/broadcast_bias.comp");
    println!("cargo:rerun-if-changed=kernels/scale_bias_epilogue.comp");
    println!("cargo:rerun-if-changed=kernels/sub.comp");
    println!("cargo:rerun-if-changed=kernels/add_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/sub_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/div_scalar.comp");
    println!("cargo:rerun-if-changed=kernels/reduce_sum.comp");
    println!("cargo:rerun-if-changed=kernels/reduce_max.comp");
    println!("cargo:rerun-if-changed=kernels/argmax.comp");
    println!("cargo:rerun-if-changed=kernels/transpose_2d.comp");
    println!("cargo:rerun-if-changed=kernels/sqrt.comp");
    println!("cargo:rerun-if-changed=kernels/recip.comp");
    println!("cargo:rerun-if-changed=kernels/rope.comp");
    println!("cargo:rerun-if-changed=kernels/rope_backward.comp");
    println!("cargo:rerun-if-changed=kernels/rope_yarn.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_q4k.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_q5k.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_q6k.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_q8_0.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq4nl.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq4xs.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq3xxs.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq3s.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq2xxs.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq2xs.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_iq2s.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_fp8_e4m3.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_mxfp4.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_nutcracker.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_w8a8_fp8.comp");
    println!("cargo:rerun-if-changed=kernels/fused_dequant_gemm_w8a8_int8.comp");
    println!("cargo:rerun-if-changed=kernels/kv_dequant_attention.comp");
    println!("cargo:rerun-if-changed=kernels/log_softmax_vjp.comp");
    println!("cargo:rerun-if-changed=kernels/selective_scan.comp");
    println!("cargo:rerun-if-changed=kernels/qkv_attention_paged.comp");
    println!("cargo:rerun-if-changed=kernels/qkv_attention_paged_swa.comp");
    println!("cargo:rerun-if-changed=kernels/tree_attention.comp");
    println!("cargo:rerun-if-changed=kernels/flash_attention.comp");
    println!("cargo:rerun-if-changed=kernels/silu_mul_backward.comp");
    println!("cargo:rerun-if-changed=kernels/quantized_matmul_backward_dx.comp");
    println!("cargo:rerun-if-changed=kernels/quantized_matmul_backward_dx_q8_0.comp");
    println!("cargo:rerun-if-changed=kernels/quantized_matmul_backward_dx_generic.comp");
    println!("cargo:rerun-if-changed=kernels/rwkv_time_mix.comp");
    println!("cargo:rerun-if-changed=kernels/rwkv_channel_mix.comp");
    println!("cargo:rerun-if-changed=kernels/all_reduce.comp");
    println!("cargo:rerun-if-changed=kernels/ring_allreduce.comp");
    println!("cargo:rerun-if-changed=kernels/comm_fuse_reduce.comp");
    println!("cargo:rerun-if-changed=kernels/quant_q8_0.comp");
    println!("cargo:rerun-if-changed=kernels/quant_fp8.comp");
    println!("cargo:rerun-if-changed=kernels/fused_quant_gemm_q8_0.comp");
    println!("cargo:rerun-if-changed=kernels/fused_quant_gemm_fp8.comp");
    println!("cargo:rerun-if-changed=kernels/moe_fused_dispatch.comp");
    println!("cargo:rerun-if-changed=kernels/mla_decode.comp");
    println!("cargo:rerun-if-changed=kernels/sage_attention.comp");
    println!("cargo:rerun-if-changed=kernels/fused_adamw.comp");
    println!("cargo:rerun-if-changed=kernels/fused_lion.comp");
    println!("cargo:rerun-if-changed=kernels/mrope.comp");
    println!("cargo:rerun-if-changed=kernels/marlin_gemm.comp");
    println!("cargo:rerun-if-changed=kernels/fused_linear_ce.comp");
    println!("cargo:rerun-if-changed=kernels/flash_decode_split_k.comp");
    println!("cargo:rerun-if-changed=kernels/softmax_merge.comp");
    println!("cargo:rerun-if-changed=kernels/qkv_attention_paged_dequant.comp");
    println!("cargo:rerun-if-changed=kernels/speculative_acceptor.comp");
    println!("cargo:rerun-if-changed=kernels/cooperative_matrix_gemm.comp");
    println!("cargo:rerun-if-changed=kernels/charon_backward.comp");
    println!("cargo:rerun-if-changed=kernels/moe_mega_kernel.comp");
    println!("cargo:rerun-if-changed=kernels/rerope.comp");
    println!("cargo:rerun-if-changed=kernels/short_conv1d_causal_step.comp");
    println!("cargo:rerun-if-changed=kernels/gated_delta_net_decode.comp");
    println!("cargo:rerun-if-changed=kernels/mla_qkv_norm_split.comp");
    println!("cargo:rerun-if-changed=kernels/selective_scan_headed.comp");
    println!("cargo:rerun-if-changed=kernels/fused_mxfp4_qkv.comp");
    println!("cargo:rerun-if-changed=kernels/block_diffusion_attention.comp");
    println!("cargo:rerun-if-changed=kernels/delta_rule_decode.comp");
    println!("cargo:rerun-if-changed=kernels/rwkv_wkv_recurrence.comp");
    println!("cargo:rerun-if-changed=kernels/rwkv_channel_mix_full.comp");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");
    println!("cargo:rerun-if-env-changed=GRIM_VULKAN_HEADLESS");

    let validator =
        std::env::var("GLSLANG_VALIDATOR").unwrap_or_else(|_| "glslangValidator".to_string());
    // Without a GLSL compiler the crate can only embed empty SPIR-V stubs, and
    // every kernel then fails at runtime with an opaque driver error. That is
    // opt-in: the `headless` feature (or GRIM_VULKAN_HEADLESS) says the build
    // is allowed to produce a non-runnable stub set.
    let headless = std::env::var_os("CARGO_FEATURE_HEADLESS").is_some()
        || matches!(
            std::env::var("GRIM_VULKAN_HEADLESS").as_deref(),
            Ok("1" | "true" | "on" | "yes")
        );

    let mut gen_code = String::new();
    gen_code.push_str("// @generated by build.rs — do not edit.\n");
    gen_code.push_str("// Real SPIR-V blobs compiled from GLSL via glslangValidator.\n\n");

    for (name, glsl) in kernels() {
        let comp_path = out_dir.join(format!("{name}.comp"));
        let spv_path = out_dir.join(format!("{name}.spv"));
        std::fs::write(&comp_path, glsl.as_bytes()).expect("write .comp");

        let status = Command::new(&validator)
            .arg("-V")
            .arg("--target-env")
            .arg("vulkan1.1")
            .arg(&comp_path)
            .arg("-o")
            .arg(&spv_path)
            .status();

        match status {
            Ok(s) if s.success() => {
                gen_code.push_str(&format!(
                    "pub const SPIRV_{}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{}.spv\"));\n",
                    sanitize(name),
                    name
                ));
            }
            Ok(s) if headless => {
                eprintln!(
                    "build.rs: glslangValidator failed for kernel `{name}` (status {s}); \
                     headless build, emitting empty fallback blob"
                );
                // Create an empty dummy .spv so include_bytes! succeeds.
                let _ = std::fs::write(&spv_path, []);
                gen_code.push_str(&format!(
                    "pub const SPIRV_{}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{}.spv\"));\n",
                    sanitize(name),
                    name
                ));
            }
            Ok(s) => panic!(
                "build.rs: glslangValidator failed for kernel `{name}` (status {s}). \
                 Install glslang (or set GLSLANG_VALIDATOR to its path); to build without a \
                 GLSL compiler, enable the `headless` feature or set GRIM_VULKAN_HEADLESS=1 \
                 (the resulting SPIR-V stubs are empty and cannot run)."
            ),
            Err(e) if headless => {
                eprintln!(
                    "build.rs: could not invoke glslangValidator for kernel `{name}`: {e}; \
                     headless build, emitting empty fallback blob"
                );
                // Create an empty dummy .spv so include_bytes! succeeds.
                let _ = std::fs::write(&spv_path, []);
                gen_code.push_str(&format!(
                    "pub const SPIRV_{}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{}.spv\"));\n",
                    sanitize(name),
                    name
                ));
            }
            Err(e) => panic!(
                "build.rs: could not invoke glslangValidator for kernel `{name}`: {e}. \
                 Install glslang (or set GLSLANG_VALIDATOR to its path); to build without a \
                 GLSL compiler, enable the `headless` feature or set GRIM_VULKAN_HEADLESS=1 \
                 (the resulting SPIR-V stubs are empty and cannot run)."
            ),
        }
    }

    let gen_path = out_dir.join("spirv_spv.rs");
    std::fs::write(&gen_path, gen_code).expect("write generated spirv module");
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                c.to_ascii_uppercase()
            } else if c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
