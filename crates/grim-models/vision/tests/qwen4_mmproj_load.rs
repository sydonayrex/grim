//! The Qwen4 vision encoder loads from its real mmproj GGUF.
//!
//! The mmproj is a separate `clip`/`mmproj` file; the text checkpoint never
//! contains it. This proves the existing Qwen3-VL clip tower can read the real
//! Qwen4 artifact (27 blocks, 1152 wide, 16 heads, merger to 2048) and produce
//! a non-degenerate embedding for an image.

use std::path::Path;

use grim_format::tprov::GgufProvider;
use grim_models_vision::qwen3vl_clip::{Qwen3VlClip, Qwen3VlClipConfig};

const MMPROJ: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../models/Qwen4MoE/mmproj-Qwen4-35B-A3B-BF16.gguf"
);

#[test]
fn qwen4_mmproj_loads_and_encodes_an_image() {
    if !Path::new(MMPROJ).exists() {
        eprintln!("skipping: {} not present", MMPROJ);
        return;
    }
    let provider = GgufProvider::open(MMPROJ).expect("open mmproj");
    let cfg = Qwen3VlClipConfig::from_provider(&provider).expect("mmproj config");
    assert_eq!(cfg.block_count, 27);
    assert_eq!(cfg.embedding_length, 1152);
    assert_eq!(cfg.patch_size, 16);
    assert_eq!(cfg.spatial_merge_size, 2);
    assert_eq!(cfg.projection_dim, 2048);
    assert_eq!(cfg.num_heads, 16);
    assert_eq!(cfg.feed_forward_length, 4304);

    let clip = Qwen3VlClip::load(&provider, cfg.clone()).expect("mmproj weights");
    // 32x32 pixels = 2x2 patches = exactly one merged token.
    let (h, w) = (32usize, 32usize);
    let pixels: Vec<f32> = (0..cfg.in_channels * h * w)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let out = clip.forward_cpu(&pixels, h, w).expect("vision forward");
    assert_eq!(out.len(), cfg.projection_dim, "one merged token");
    assert!(out.iter().all(|v| v.is_finite()), "finite embedding");
    assert!(
        out.iter().any(|v| *v != 0.0),
        "embedding must not be all zeros"
    );
}
