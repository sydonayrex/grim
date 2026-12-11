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
    // Mirrors HF exactly: float aspect test, unclamped rounding feeding the
    // branch choice, and the `factor` floor only in the downscale branch.
    if height.max(width) as f64 / height.min(width) as f64 > 200.0 {
        return Err(Error::Shape(format!(
            "smart_resize: absolute aspect ratio must be under 200, got {height}x{width}"
        )));
    }
    let mut h_bar = (height as f64 / factor as f64).round_ties_even() as usize * factor;
    let mut w_bar = (width as f64 / factor as f64).round_ties_even() as usize * factor;

    let hw = height as f64 * width as f64;
    if h_bar * w_bar > max_pixels {
        let beta = (hw / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / hw).sqrt();
        h_bar = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        w_bar = (width as f64 * beta / factor as f64).ceil() as usize * factor;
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

/// A decoded RGB image, row-major `[height, width, 3]` bytes.
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub data: Vec<u8>,
    pub height: usize,
    pub width: usize,
}

/// Decodes an image file to RGB8.
pub fn load_rgb_image(path: &std::path::Path) -> Result<RgbImage> {
    let img = image::open(path)
        .map_err(|e| Error::Shape(format!("image {}: {e}", path.display())))?
        .to_rgb8();
    let (width, height) = img.dimensions();
    Ok(RgbImage {
        data: img.into_raw(),
        height: height as usize,
        width: width as usize,
    })
}

/// Resizes to `(height, width)` and normalizes into planar `[3, height, width]`
/// f32, the layout [`Qwen3VlClip::forward_cpu`] expects.
///
/// The resize is Catmull-Rom (cubic); HF's torchvision path uses PIL bicubic
/// with antialiasing, so the two can differ by a filter's worth on strong
/// edges. Decode/resize aside, the normalization is exact.
pub fn preprocess_rgb(
    img: &RgbImage,
    height: usize,
    width: usize,
    mean: &[f32],
    std: &[f32],
) -> Result<Vec<f32>> {
    if mean.len() != 3 || std.len() != 3 || std.iter().any(|s| *s == 0.0) {
        return Err(Error::Shape(
            "preprocess_rgb: mean/std must be 3 non-zero entries".into(),
        ));
    }
    if height == 0 || width == 0 {
        return Err(Error::Shape("preprocess_rgb: zero target size".into()));
    }
    let src = image::RgbImage::from_raw(img.width as u32, img.height as u32, img.data.clone())
        .ok_or_else(|| {
            Error::Shape(format!(
                "preprocess_rgb: {} bytes do not match {}x{} RGB",
                img.data.len(),
                img.width,
                img.height
            ))
        })?;
    let resized = image::imageops::resize(
        &src,
        width as u32,
        height as u32,
        image::imageops::FilterType::CatmullRom,
    );
    let plane = height * width;
    let mut out = vec![0.0f32; 3 * plane];
    for y in 0..height {
        for x in 0..width {
            let px = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                out[c * plane + y * width + x] = (px[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
    Ok(out)
}

/// 3-axis position ids for a prompt with interleaved vision spans.
#[derive(Debug, Clone, PartialEq)]
pub struct MropeIds {
    /// One `[t, h, w]` position per text token, in order.
    pub positions: Vec<[u32; 3]>,
    /// The next free position (HF's `llm_positions.max() + 1`).
    pub next_pos: usize,
}

/// Modality per token: 0 text, 1 image, 2 video - what the processor emits as
/// `mm_token_type_ids`.
pub fn token_types_from_ids(
    ids: &[u32],
    image_token_id: u32,
    video_token_id: Option<u32>,
) -> Vec<u8> {
    ids.iter()
        .map(|id| {
            if *id == image_token_id {
                1
            } else if Some(*id) == video_token_id {
                2
            } else {
                0
            }
        })
        .collect()
}

/// HF `get_rope_index` for a single sequence: text runs advance a shared
/// counter; each vision span lays out a `(t, h/merge, w/merge)` grid of 3-axis
/// positions starting at the current counter, which then jumps past the span.
///
/// Contract for video: the reference pre-splits a video into one span per
/// frame (`video_grid_thw[:, 0] = 1`), so callers pass per-frame grids with
/// `t = 1`; a `t > 1` grid is laid out as a single span instead.
pub fn mrope_position_ids(
    token_types: &[u8],
    image_grids: &[(usize, usize, usize)],
    video_grids: &[(usize, usize, usize)],
    spatial_merge: usize,
    start_pos: usize,
) -> Result<MropeIds> {
    if spatial_merge == 0 {
        return Err(Error::Shape("mrope_position_ids: spatial_merge is 0".into()));
    }
    let mut positions = Vec::with_capacity(token_types.len());
    let mut current = start_pos;
    let (mut img_i, mut vid_i) = (0usize, 0usize);
    let mut i = 0usize;
    while i < token_types.len() {
        let ty = token_types[i];
        let mut j = i;
        while j < token_types.len() && token_types[j] == ty {
            j += 1;
        }
        if ty == 0 {
            for _ in i..j {
                positions.push([current as u32; 3]);
                current += 1;
            }
        } else {
            let grid = if ty == 1 {
                let g = image_grids.get(img_i).copied().ok_or_else(|| {
                    Error::Shape("mrope_position_ids: more image spans than grids".into())
                })?;
                img_i += 1;
                g
            } else {
                let g = video_grids.get(vid_i).copied().ok_or_else(|| {
                    Error::Shape("mrope_position_ids: more video spans than grids".into())
                })?;
                vid_i += 1;
                g
            };
            let (lt, lh, lw) = (
                grid.0.max(1),
                (grid.1 / spatial_merge).max(1),
                (grid.2 / spatial_merge).max(1),
            );
            if j - i != lt * lh * lw {
                return Err(Error::Shape(format!(
                    "mrope_position_ids: vision span has {} tokens but the grid needs {}",
                    j - i,
                    lt * lh * lw
                )));
            }
            let mut max_pos = current;
            for ti in 0..lt {
                for hi in 0..lh {
                    for wi in 0..lw {
                        let (tt, hh, ww) = (current + ti, current + hi, current + wi);
                        max_pos = max_pos.max(tt).max(hh).max(ww);
                        positions.push([tt as u32, hh as u32, ww as u32]);
                    }
                }
            }
            current = max_pos + 1;
        }
        i = j;
    }
    Ok(MropeIds {
        positions,
        next_pos: current,
    })
}

/// Replaces every `<|image_pad|>` row of `embeds` (`[S, hidden]`) with the next
/// row of the concatenated image embeddings (HF `masked_scatter`).
///
/// `image_embeds` holds one `[n_i * hidden]` block per image, in prompt order;
/// the total must equal the number of image-token rows exactly.
pub fn splice_image_rows(
    embeds: &mut [f32],
    ids: &[u32],
    image_token_id: u32,
    image_embeds: &[Vec<f32>],
    hidden: usize,
) -> Result<usize> {
    if hidden == 0 || embeds.len() != ids.len() * hidden {
        return Err(Error::Shape(format!(
            "splice_image_rows: embeds hold {} values, expected {} tokens x {hidden}",
            embeds.len(),
            ids.len()
        )));
    }
    let positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == image_token_id)
        .map(|(i, _)| i)
        .collect();
    let source: Vec<f32> = image_embeds.iter().flatten().copied().collect();
    if source.len() != positions.len() * hidden {
        return Err(Error::Shape(format!(
            "splice_image_rows: {} image embedding values for {} image tokens x {hidden} = {}",
            source.len(),
            positions.len(),
            positions.len() * hidden
        )));
    }
    for (n, row) in positions.iter().enumerate() {
        let dst = row * hidden;
        if dst + hidden > embeds.len() {
            return Err(Error::Shape(format!(
                "splice_image_rows: row {row} past the embedding buffer"
            )));
        }
        embeds[dst..dst + hidden].copy_from_slice(&source[n * hidden..(n + 1) * hidden]);
    }
    Ok(positions.len())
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
    fn slivers_use_the_unclamped_round_for_the_branch_choice() {
        // 15x2729: round(15/32) = 0, so the reference sees 0 pixels, enters the
        // upscale branch and lands on (32, 3456). Clamping to 32 first would
        // instead treat it as already inside the budget.
        assert_eq!(smart_resize(15, 2729, 32, 65536, 16_777_216).unwrap(), (32, 3456));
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
        // 8000x6000 = 48M pixels, over the 16.7M ceiling: the downscale branch
        // runs and lands on exactly the reference dimensions.
        let g = image_geometry(8000, 6000, 16, 2, 65536, 16_777_216).unwrap();
        assert_eq!((g.height, g.width), (4704, 3520));
        assert!(g.height * g.width <= 16_777_216);
    }

    #[test]
    fn half_even_rounding_matches_the_reference() {
        // 720/32 = 22.5: Python round() is half-to-even -> 22 (704), not 23.
        let g = image_geometry(720, 1280, 16, 2, 65536, 16_777_216).unwrap();
        assert_eq!((g.height, g.width), (704, 1280));
        // The reference rejects absurd aspect ratios (float division: 26330/131
        // is 200.99, over the limit, while integer division says 200).
        assert!(smart_resize(8, 4000, 32, 1, usize::MAX).is_err());
        assert!(smart_resize(26330, 131, 32, 1, usize::MAX).is_err());
        assert!(smart_resize(200, 1, 32, 1, usize::MAX).is_ok());
    }

    #[test]
    fn image_rows_are_spliced_in_prompt_order() {
        let hidden = 2;
        let img = 7u32;
        let ids = [1u32, img, img, 2];
        let mut embeds = vec![0.0f32; 8];
        let image = vec![vec![1.0f32, 2.0], vec![3.0, 4.0]];
        let n = splice_image_rows(&mut embeds, &ids, img, &image, hidden).unwrap();
        assert_eq!(n, 2);
        assert_eq!(&embeds[0..2], &[0.0, 0.0], "text rows untouched");
        assert_eq!(&embeds[2..4], &[1.0, 2.0], "first image row at the first placeholder");
        assert_eq!(&embeds[4..6], &[3.0, 4.0], "second image row next");
        // A count mismatch is rejected, not padded.
        let mut short = vec![0.0f32; 8];
        assert!(splice_image_rows(&mut short, &ids, img, &[vec![1.0, 2.0]], hidden).is_err());
        // A buffer that is not [tokens, hidden] is rejected too.
        let mut bad = vec![0.0f32; 7];
        assert!(splice_image_rows(&mut bad, &ids, img, &image, hidden).is_err());
        // hidden == 0 with an empty everything else: without the guard this
        // would return Ok(1) (one image token, zero-width rows).
        assert!(splice_image_rows(&mut [], &[img], img, &[], 0).is_err());
    }

    #[test]
    fn mrope_positions_follow_the_reference_layout() {
        // 2 text tokens, one image grid (t=1, h=4, w=4) merged by 2 -> 2x2 = 4
        // tokens, then 1 text token.
        let types = [0u8, 0, 1, 1, 1, 1, 0];
        let ids = mrope_position_ids(&types, &[(1, 4, 4)], &[], 2, 0).unwrap();
        assert_eq!(ids.positions[0], [0, 0, 0]);
        assert_eq!(ids.positions[1], [1, 1, 1]);
        // Image span starts at 2; h/w indices 2..4, width fastest.
        assert_eq!(ids.positions[2], [2, 2, 2]);
        assert_eq!(ids.positions[3], [2, 2, 3]);
        assert_eq!(ids.positions[4], [2, 3, 2]);
        assert_eq!(ids.positions[5], [2, 3, 3]);
        // Text resumes past the grid (max was 3).
        assert_eq!(ids.positions[6], [4, 4, 4]);
        assert_eq!(ids.next_pos, 5);
        // A span whose length disagrees with its grid is rejected.
        assert!(mrope_position_ids(&types, &[(1, 2, 2)], &[], 2, 0).is_err());
    }

    #[test]
    fn preprocess_normalizes_into_planar_layout() {
        // Constant colour: resampling cannot change it, so every value must be
        // exactly the normalized source, in [channel][y][x] order.
        let img = RgbImage {
            data: vec![255, 0, 128].repeat(4),
            height: 2,
            width: 2,
        };
        let out = preprocess_rgb(&img, 3, 5, &[0.5, 0.5, 0.5], &[0.5, 0.5, 0.5]).unwrap();
        let plane = 3 * 5;
        assert_eq!(out.len(), 3 * plane);
        let want = [(1.0 - 0.5) / 0.5, (0.0 - 0.5) / 0.5, (128.0 / 255.0 - 0.5) / 0.5];
        for c in 0..3 {
            for i in 0..plane {
                assert!(
                    (out[c * plane + i] - want[c]).abs() < 1e-6,
                    "channel {c} elem {i}: {} vs {}",
                    out[c * plane + i],
                    want[c]
                );
            }
        }
        // Degenerate arguments are rejected.
        assert!(preprocess_rgb(&img, 3, 5, &[0.5], &[0.5]).is_err());
        assert!(preprocess_rgb(&img, 3, 5, &[0.5; 3], &[0.0; 3]).is_err());
        assert!(preprocess_rgb(&img, 0, 5, &[0.5; 3], &[0.5; 3]).is_err());
    }

    #[test]
    fn resize_is_not_transposed() {
        // Source varies only along WIDTH; after resizing to a non-square target
        // the output must still vary only along x - a transposed resize (h/w
        // swapped) would vary along y instead.
        let (h, w) = (2usize, 4usize);
        let data: Vec<u8> = (0..h * w)
            .flat_map(|i| {
                let x = i % w;
                [x as u8 * 60, 0, 0]
            })
            .collect();
        let img = RgbImage {
            data,
            height: h,
            width: w,
        };
        let (th, tw) = (5usize, 3usize);
        let out = preprocess_rgb(&img, th, tw, &[0.5; 3], &[0.5; 3]).unwrap();
        for x in 0..tw {
            let v0 = out[x];
            for y in 1..th {
                assert!(
                    (out[y * tw + x] - v0).abs() < 1e-6,
                    "row {y} differs at x={x}: {} vs {v0}",
                    out[y * tw + x]
                );
            }
        }
        assert!(out[0] < out[tw - 1], "must vary along x");
    }

    #[test]
    fn image_files_round_trip_through_decode() {
        let dir = std::env::temp_dir().join(format!("grim_img_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("probe.png");
        let src = image::RgbImage::from_raw(2, 2, vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
            .unwrap();
        src.save(&path).unwrap();
        let got = load_rgb_image(&path).unwrap();
        assert_eq!((got.height, got.width), (2, 2));
        assert_eq!(got.data, src.into_raw());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn degenerate_input_is_rejected() {
        assert!(smart_resize(0, 10, 32, 1, 100).is_err());
        assert!(image_geometry(10, 10, 16, 0, 1, 100).is_err());
    }
}
