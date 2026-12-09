//! Qwen4 image geometry: smart resize and image-token expansion.
//!
//! The Qwen4 processor (`Qwen2VLImageProcessorFast` settings in the model
//! folder's `preprocessor_config.json`) resizes every image so both sides are
//! whole multiples of `patch_size * merge_size` (16 * 2 = 32) inside a pixel
//! budget, then the chat template reserves one `<|image_pad|>` token per
//! merged 2x2 patch block. Getting this wrong shifts every text position
//! after the image.

use grim_tensor::error::{Error, Result};

/// One image's post-resize geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4ImageGeometry {
    /// Resized height/width, multiples of `patch_size * merge_size`.
    pub height: usize,
    pub width: usize,
    /// Patch grid per side (`height / patch_size`, `width / patch_size`).
    pub patch_rows: usize,
    pub patch_cols: usize,
    /// Number of raw patches (`patch_rows * patch_cols`, each `temporal_patch_size` deep).
    pub patches: usize,
    /// Number of `<|image_pad|>` tokens: one per `merge_size^2` patches.
    pub tokens: usize,
}

/// HF `smart_resize`: round each side to a multiple of `factor`, then scale
/// into `[min_pixels, max_pixels]` keeping the aspect ratio.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if factor == 0 || height == 0 || width == 0 {
        return Err(Error::Shape(format!(
            "smart_resize: degenerate input height={height} width={width} factor={factor}"
        )));
    }
    let mut h_bar = ((height as f64 / factor as f64).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / factor as f64).round() as usize).max(1) * factor;

    let hw = height as f64 * width as f64;
    if h_bar * w_bar > max_pixels {
        let beta = (hw / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / hw).sqrt();
        h_bar = ((height as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Geometry for one image (single temporal slice).
pub fn image_geometry(
    height: usize,
    width: usize,
    patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<Qwen4ImageGeometry> {
    if merge_size == 0 {
        return Err(Error::Shape("image_geometry: merge_size is 0".into()));
    }
    let factor = patch_size * merge_size;
    let (height, width) = smart_resize(height, width, factor, min_pixels, max_pixels)?;
    let patch_rows = height / patch_size;
    let patch_cols = width / patch_size;
    let patches = patch_rows * patch_cols;
    let tokens = patches / (merge_size * merge_size);
    Ok(Qwen4ImageGeometry {
        height,
        width,
        patch_rows,
        patch_cols,
        patches,
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_images_are_untouched() {
        // 768x768 is the tower's reference resolution: 24x24 patches of 16,
        // merged 2x2 into 144 tokens.
        let g = image_geometry(768, 768, 16, 2, 65536, 16_777_216).unwrap();
        assert_eq!((g.height, g.width), (768, 768));
        assert_eq!((g.patch_rows, g.patch_cols), (48, 48));
        assert_eq!(g.tokens, 48 * 48 / 4);
    }

    #[test]
    fn odd_sizes_round_to_the_merge_block() {
        // 300x500 = 150k pixels: inside the budget, so it only rounds.
        let g = image_geometry(300, 500, 16, 2, 65536, 16_777_216).unwrap();
        assert_eq!((g.height, g.width), (288, 512));
        assert_eq!(g.tokens, (288 / 32) * (512 / 32));
    }

    #[test]
    fn tiny_images_are_scaled_up_to_the_pixel_floor() {
        // 10x10 is far below min_pixels=65536, so it grows to at least that.
        let g = image_geometry(10, 10, 16, 2, 65536, 16_777_216).unwrap();
        assert!(g.height * g.width >= 65536, "{}x{}", g.height, g.width);
        assert_eq!(g.height % 32, 0);
        assert_eq!(g.width % 32, 0);
    }

    #[test]
    fn huge_images_are_scaled_down_to_the_pixel_ceiling() {
        let g = image_geometry(4000, 3000, 16, 2, 65536, 16_777_216).unwrap();
        assert!(g.height * g.width <= 16_777_216, "{}x{}", g.height, g.width);
        assert_eq!(g.height % 32, 0);
        assert_eq!(g.width % 32, 0);
    }

    #[test]
    fn degenerate_input_is_rejected() {
        assert!(smart_resize(0, 10, 32, 1, 100).is_err());
        assert!(image_geometry(10, 10, 16, 0, 1, 100).is_err());
    }
}
