//! HW-5 test: `compute_specialized_cache_key` incorporates `linear_specialization_key`
//! so distinct encodings or dims produce distinct HSACO cache keys and identical inputs
//! produce identical keys.

use grim_backend_rocm::device::jit_cache::compute_specialized_cache_key;

#[test]
fn hw5_jit_specialization_key_distinguishes_dims_and_encodings() {
    let k1 = compute_specialized_cache_key(
        "gfx1201",
        "__global__ void k(){}",
        &[],
        4096,
        4096,
        Some("q4_k"),
    );
    let k2 = compute_specialized_cache_key(
        "gfx1201",
        "__global__ void k(){}",
        &[],
        4096,
        4096,
        Some("q4_k"),
    );
    let k3 = compute_specialized_cache_key(
        "gfx1201",
        "__global__ void k(){}",
        &[],
        4096,
        4096,
        Some("q8_0"),
    );
    let k4 = compute_specialized_cache_key(
        "gfx1201",
        "__global__ void k(){}",
        &[],
        4096,
        11008,
        Some("q4_k"),
    );

    assert_eq!(k1, k2, "identical spec must produce identical cache key");
    assert_ne!(k1, k3, "different encoding must produce distinct cache key");
    assert_ne!(k1, k4, "different out_dim must produce distinct cache key");
}
