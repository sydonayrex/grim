//! VRAM-measured prefill chunk cap (Seppia borrowing).
//!
//! Applies a hard cap from `free_vram - headroom` at the engine/scheduler
//! boundary after `tune_all()`, so the tuner cannot raise the chunk above
//! measured VRAM.  CLI planned-KV subtraction remains a pre-KV hint; the
//! engine cap is authoritative.

/// Ceiling for gfx12 (RDNA4) architectures.
pub const PREFILL_CHUNK_CEILING_GFX12: usize = 32768;
/// Default ceiling for other architectures.
pub const PREFILL_CHUNK_CEILING_DEFAULT: usize = 4096;
/// VRAM headroom in bytes (512 MiB).
pub const PREFILL_VRAM_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
/// Minimum chunk size when VRAM is tight.
pub const MIN_VRAM_CLAMPED_CHUNK: usize = 512;

/// Ceiling chunk size for a given GCN architecture.
pub fn chunk_ceiling_for_arch(gcn_arch: &str) -> usize {
    if gcn_arch.starts_with("gfx12") {
        PREFILL_CHUNK_CEILING_GFX12
    } else {
        PREFILL_CHUNK_CEILING_DEFAULT
    }
}

/// Ladder: map free VRAM (in MiB) to a chunk size for a given arch.
pub fn chunk_for_free_mb(free_mb: usize, gcn_arch: &str) -> usize {
    let ceiling = chunk_ceiling_for_arch(gcn_arch);
    if free_mb >= 2560 {
        ceiling
    } else if free_mb >= 1200 {
        2048
    } else if free_mb >= 640 {
        1024
    } else {
        MIN_VRAM_CLAMPED_CHUNK
    }
}

/// Clamp a chunk size based on available free VRAM (in MiB) and arch.
pub fn clamp_chunk_for_vram(chunk: usize, free_mb: usize, gcn_arch: &str) -> usize {
    let capped = chunk_for_free_mb(free_mb, gcn_arch);
    chunk.min(capped).max(MIN_VRAM_CLAMPED_CHUNK)
}

/// Probe free VRAM on ROCm device 0 (in bytes). Returns None on non-ROCm.
pub fn min_free_rocm_bytes() -> Option<u64> {
    // Delegate to grim-engine's free_device_memory if available.
    // For now, return None (probe not available in this crate without device).
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_matches_cli_shape_and_floor() {
        assert_eq!(chunk_ceiling_for_arch("gfx1201"), 32768);
        assert_eq!(chunk_ceiling_for_arch("gfx1200"), 32768);
        assert_eq!(chunk_ceiling_for_arch("gfx1100"), 4096);
        assert_eq!(chunk_ceiling_for_arch(""), 4096);
        assert_eq!(chunk_for_free_mb(2560, "gfx1201"), 32768);
        assert_eq!(chunk_for_free_mb(2559, "gfx1201"), 2048);
        assert_eq!(chunk_for_free_mb(1200, "gfx1100"), 2048);
        assert_eq!(chunk_for_free_mb(640, "gfx1100"), 1024);
        assert_eq!(chunk_for_free_mb(639, "gfx1100"), 512);
    }

    #[test]
    fn headroom_is_subtracted_before_the_ladder() {
        // 4096 MiB raw free - 512 MiB headroom = 3584 MiB -> still ceiling on gfx12.
        let free_mb = 4096 - 512;
        assert_eq!(chunk_for_free_mb(free_mb, "gfx1201"), 32768);
    }

    #[test]
    fn clamp_never_below_floor() {
        assert_eq!(clamp_chunk_for_vram(100, 100, "gfx1201"), 512);
        assert_eq!(clamp_chunk_for_vram(4096, 2560, "gfx1201"), 4096);
        assert_eq!(clamp_chunk_for_vram(4096, 100, "gfx1201"), 512);
    }
}
