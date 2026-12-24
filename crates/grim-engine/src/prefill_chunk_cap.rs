//! Shared VRAM-measured prefill chunk cap ladder (P1a / borrowings plan).
//!
//! Single authoritative VRAM -> chunk_size function for both `grim-engine` and
//! `grim-cli`: floor 512, gfx12 ceiling 32768, default ceiling 4096, 512 MiB
//! headroom.

/// Ceiling for RDNA4 (`gfx1200` / `gfx1201`) cards.
pub const PREFILL_CHUNK_CEILING_GFX12: usize = 32_768;
/// Default ceiling for other GPU architectures.
pub const PREFILL_CHUNK_CEILING_DEFAULT: usize = 4_096;
/// Explicit free-VRAM headroom retained before clamping (512 MiB).
pub const PREFILL_VRAM_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
/// Floor chunk size so long-context KV never collapses chunks below 512.
pub const MIN_VRAM_CLAMPED_CHUNK: usize = 512;

/// Architecture-dependent prefill chunk ceiling.
pub fn chunk_ceiling_for_arch(gcn_arch: &str) -> usize {
    match gcn_arch {
        "gfx1200" | "gfx1201" => PREFILL_CHUNK_CEILING_GFX12,
        _ => PREFILL_CHUNK_CEILING_DEFAULT,
    }
}

/// Pure VRAM -> chunk_size ladder with explicit `>= 512` floor.
pub fn chunk_for_free_mb(min_free_mb: u64, gcn_arch: &str) -> usize {
    let ceiling = chunk_ceiling_for_arch(gcn_arch);
    if min_free_mb >= 2560 {
        ceiling
    } else if min_free_mb >= 1200 {
        2048
    } else if min_free_mb >= 640 {
        1024
    } else {
        MIN_VRAM_CLAMPED_CHUNK
    }
}

/// Clamp `requested` chunk size against live `free_bytes` (minus headroom).
pub fn clamp_chunk_for_vram(requested: usize, free_bytes: u64, gcn_arch: &str) -> usize {
    let usable_mb = free_bytes.saturating_sub(PREFILL_VRAM_HEADROOM_BYTES) / (1024 * 1024);
    let cap = chunk_for_free_mb(usable_mb, gcn_arch);
    requested.min(cap).max(MIN_VRAM_CLAMPED_CHUNK)
}

/// Subtract planned per-card KV MiB from pre-KV free VRAM, then apply ladder.
pub fn clamp_after_planned_kv(min_free_mb: u64, planned_kv_mb: u64, gcn_arch: &str) -> usize {
    chunk_for_free_mb(min_free_mb.saturating_sub(planned_kv_mb), gcn_arch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_matches_gfx12_and_default_ceilings_and_floor() {
        assert_eq!(chunk_for_free_mb(20_480, "gfx1201"), 32_768);
        assert_eq!(chunk_for_free_mb(2_560, "gfx1201"), 32_768);
        assert_eq!(chunk_for_free_mb(2_559, "gfx1201"), 2_048);
        assert_eq!(chunk_for_free_mb(1_200, "gfx1200"), 2_048);
        assert_eq!(chunk_for_free_mb(1_199, "gfx1200"), 1_024);
        assert_eq!(chunk_for_free_mb(640, "gfx1201"), 1_024);
        assert_eq!(chunk_for_free_mb(639, "gfx1201"), 512);
        assert_eq!(chunk_for_free_mb(0, "gfx1201"), 512);

        assert_eq!(chunk_for_free_mb(4_096, "gfx1100"), 4_096);
        assert_eq!(chunk_for_free_mb(2_000, "gfx1100"), 2_048);
        assert_eq!(chunk_for_free_mb(1_000, "gfx1100"), 1_024);
        assert_eq!(chunk_for_free_mb(500, "gfx1100"), 512);
    }

    #[test]
    fn clamp_subtracts_headroom_and_planned_kv() {
        let mib = 1024 * 1024;
        // 1600 MiB free - 512 MiB headroom = 1088 MiB -> cap 1024
        assert_eq!(clamp_chunk_for_vram(4096, 1600 * mib, "gfx1201"), 1024);
        // 4096 - 3600 = 496 MiB -> floor 512
        assert_eq!(clamp_after_planned_kv(4096, 3600, "gfx1100"), 512);
    }
}
