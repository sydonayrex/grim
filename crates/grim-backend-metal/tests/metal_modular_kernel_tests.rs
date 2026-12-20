use grim_backend_metal::kernels::{
    ATTENTION_MSL, GEMM_MSL, MATH_MSL, OPTIMIZER_MSL, QUANTIZATION_MSL, SPECULATIVE_MSL,
    load_unified_msl,
};

#[test]
fn test_metal_modular_kernel_sources_non_empty() {
    assert!(!MATH_MSL.is_empty(), "MATH_MSL must not be empty");
    assert!(!GEMM_MSL.is_empty(), "GEMM_MSL must not be empty");
    assert!(!ATTENTION_MSL.is_empty(), "ATTENTION_MSL must not be empty");
    assert!(
        !QUANTIZATION_MSL.is_empty(),
        "QUANTIZATION_MSL must not be empty"
    );
    assert!(!OPTIMIZER_MSL.is_empty(), "OPTIMIZER_MSL must not be empty");
    assert!(
        !SPECULATIVE_MSL.is_empty(),
        "SPECULATIVE_MSL must not be empty"
    );

    assert!(MATH_MSL.contains("grim_add"));
    assert!(MATH_MSL.contains("grim_rms_norm"));
    assert!(GEMM_MSL.contains("grim_matmul"));
    assert!(ATTENTION_MSL.contains("grim_qkv_attention"));
    assert!(QUANTIZATION_MSL.contains("grim_dequant_fp8"));
    assert!(OPTIMIZER_MSL.contains("grim_fused_adamw"));
    assert!(SPECULATIVE_MSL.contains("grim_speculative_acceptor"));
}

#[test]
fn test_metal_unified_bundle_integrity() {
    let unified = load_unified_msl();
    assert!(unified.contains("grim_matmul"));
    assert!(unified.contains("grim_qkv_attention"));
    assert!(unified.contains("grim_sage_attention"));
    assert!(unified.contains("grim_mla_decode"));
    assert!(unified.contains("grim_speculative_acceptor"));
}

/// The modular fragments are not part of the runtime bundle, so nothing else
/// compiles them: a drift (mixed thread-attribute widths, bad builtins) would
/// only surface when someone wires them in. Compile each one with the Metal
/// toolchain when it is available; skip elsewhere (no Xcode).
#[test]
fn test_metal_modular_fragments_compile() {
    let compiled = [GEMM_MSL, MATH_MSL, ATTENTION_MSL, QUANTIZATION_MSL, OPTIMIZER_MSL, SPECULATIVE_MSL];
    let dir = std::env::temp_dir();
    for (i, source) in compiled.iter().enumerate() {
        let path = dir.join(format!("grim_fragment_{i}_{}.msl", std::process::id()));
        std::fs::write(&path, source).unwrap();
        let out = std::process::Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-x", "metal", "-c"])
            .arg(&path)
            .arg("-o")
            .arg(dir.join(format!("grim_fragment_{i}_{}.air", std::process::id())))
            .output();
        let _ = std::fs::remove_file(&path);
        match out {
            Ok(o) => assert!(
                o.status.success(),
                "fragment {i} does not compile:\n{}",
                String::from_utf8_lossy(&o.stderr)
            ),
            // No Metal toolchain on this host: nothing to check.
            Err(_) => return,
        }
    }
}
