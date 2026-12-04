use grim_backend_rocm::device::arch::{
    DEFAULT_WAVEFRONT_SIZE, gcn_arch_bin, is_rdna3, is_rdna4, physical_wave_size,
};
use grim_backend_rocm::quantization::GcnArch;

#[test]
fn physical_wave_is_32_on_every_rdna_part() {
    assert_eq!(DEFAULT_WAVEFRONT_SIZE, 32);
    for a in [
        "gfx1201", "gfx1200", "gfx1151", "gfx1100", "gfx1036", "gfx1010",
    ] {
        assert_eq!(physical_wave_size(a), 32, "{a}");
    }
}

#[test]
fn unknown_arch_falls_back_to_32_and_never_64() {
    assert_eq!(physical_wave_size(""), 32);
    assert_eq!(physical_wave_size("gfx0000"), 32);
    assert_eq!(physical_wave_size("garbage"), 32);
}

#[test]
fn rdna4_predicate_matches_gfx12_only() {
    assert!(is_rdna4("gfx1201"));
    assert!(is_rdna4("gfx1200"));
    assert!(!is_rdna4("gfx1100"));
    assert!(!is_rdna4(""));
}

#[test]
fn rdna3_predicate_excludes_rdna4() {
    assert!(is_rdna3("gfx1100"));
    assert!(!is_rdna3("gfx1201"));
}

#[test]
fn arch_bin_covers_the_forms_the_loader_emits() {
    assert_eq!(gcn_arch_bin("gfx1201"), GcnArch::RDNA4);
    assert_eq!(gcn_arch_bin("gfx1100"), GcnArch::RDNA3);
    assert_eq!(gcn_arch_bin("gfx1036"), GcnArch::RDNA2);
    assert_eq!(gcn_arch_bin("gfx0000"), GcnArch::Other);
}

/// M-WAVE-01: raising the RDNA4 wave to 64 makes this fail.
#[test]
fn mutation_wave_01_rdna4_wave_is_detected() {
    assert_eq!(physical_wave_size("gfx1201"), 32);
    assert_ne!(physical_wave_size("gfx1201"), 64);
}
