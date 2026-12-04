//! Canonical per-arch predicates. Every function is total: an unknown or empty
//! arch string returns the conservative answer, never a panic and never the
//! aggressive one.

use crate::quantization::GcnArch;

/// RDNA1-4 are all wave32. There is no wave64 consumer part in this project.
pub const DEFAULT_WAVEFRONT_SIZE: u32 = 32;

/// Physical wavefront width for `gcn_arch`. 64 only for CDNA (gfx9xx); this
/// project is RDNA-first, so the answer is 32 for anything it recognises and 32
/// for anything it does not.
pub fn physical_wave_size(gcn_arch: &str) -> u32 {
    // `gcn_arch_bin` bins every gfx9xx part into `Other`, so the raw prefix is
    // the only way to tell CDNA (wave64) from a malformed string (wave32).
    match gcn_arch_bin(gcn_arch) {
        GcnArch::Other if gcn_arch.starts_with("gfx9") => 64,
        _ => DEFAULT_WAVEFRONT_SIZE,
    }
}

pub fn is_rdna4(gcn_arch: &str) -> bool {
    matches!(gcn_arch, "gfx1200" | "gfx1201")
}

pub fn is_rdna3(gcn_arch: &str) -> bool {
    gcn_arch.starts_with("gfx11")
}

/// Coarse bin. Delegates to `quantization::gcn_arch`, which already handles the
/// `:N` revision suffix, UDNA and RDNA1/2: do not duplicate that logic here.
pub fn gcn_arch_bin(gcn_arch: &str) -> GcnArch {
    crate::quantization::gcn_arch(gcn_arch)
}
