use grim_backend_metal::kernels::load_unified_msl;

#[test]
fn test_metal_unified_bundle_integrity() {
    let unified = load_unified_msl();
    assert!(!unified.is_empty(), "unified MSL bundle must not be empty");
    assert!(unified.contains("grim_matmul"));
    assert!(unified.contains("grim_qkv_attention"));
    assert!(unified.contains("grim_sage_attention"));
    assert!(unified.contains("grim_mla_decode"));
    assert!(unified.contains("grim_speculative_acceptor"));
}
