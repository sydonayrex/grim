//! IQ1_S quantizer, ported from llama.cpp-master `ggml/src/ggml-quants.c`
//! (`quantize_row_iq1_s_impl`, :4508; wrapper `quantize_iq1_s`, :4672).
//!
//! Reference layout -- `block_iq1_s` is `ggml_half d` + `uint8_t qs[QK_K/8]` +
//! `uint16_t qh[QK_K/32]` (ggml-common.h:427, `static_assert` 50 B):
//!
//! ```text
//!   d   f16 global scale                                    @0..2
//!   qs  one grid index per 8 weights, low 8 bits             @2..34
//!   qh  per 32-weight sub-block (u16 LE):
//!         bits 0..12   high 3 bits of the four grid indices
//!         bits 12..15  3-bit sub-scale
//!         bit 15       grid shift sign                      @34..50
//! ```
//!
//! Each 32-weight sub-block is first fit against the 3-value lattice
//! {-1, 0, 1} + delta by an exhaustive two-boundary search, then each group of
//! 8 is snapped to the 2048-entry 1-bit grid (nearest-neighbour search over
//! llama.cpp's three tie levels) and the sub-scale is refit.
//!
//! `d = fp16(max_scale/15 * 1.125)` -- the fudge factor is in the reference.

use crate::iq_tables::{IqQuantTables, iq1s_quant_tables};
use crate::{Error, IQ1S_DELTA, Result};

/// Weights per block.
const QK1S: usize = 256;
/// Bytes per block: `d` (2) + `qs` (32) + `qh` (16).
const IQ1S_BLOCK_BYTES: usize = 50;
/// Sub-block size (`IQ1S_BLOCK_SIZE`).
const IQ1S_BLOCK_SIZE: usize = 32;
/// Sub-blocks per block.
const N_SUB: usize = QK1S / IQ1S_BLOCK_SIZE;
/// Below this a sub-block is treated as all-zero (`GROUP_MAX_EPS_IQ1_S`).
const GROUP_MAX_EPS: f32 = 1e-12;

/// ggml `ggml_compute_fp32_to_fp16` (ggml-impl.h): round-to-nearest-even.
/// The crate-wide `f32_to_f16` truncates the mantissa, which would perturb the
/// f16 block scale off llama.cpp's value.
fn f32_to_f16_rne(v: f32) -> u16 {
    let w = v.to_bits();
    let shl1_w = w.wrapping_add(w);
    let sign = (shl1_w >> 16) as u16 & 0x8000;
    let mut bias = shl1_w & 0xFF00_0000;
    if bias < 0x7100_0000 {
        bias = 0x7100_0000;
    }
    let scale_to_inf = f32::from_bits(0x7780_0000); // 0x1.0p+112
    let scale_to_zero = f32::from_bits(0x0880_0000); // 0x1.0p-110
    let base = f32::from_bits((bias >> 1).wrapping_add(0x0780_0000))
        + (v.abs() * scale_to_inf) * scale_to_zero;
    let bits = base.to_bits();
    let exp_bits = (bits >> 13) & 0x0000_7C00;
    let mantissa_bits = bits & 0x0000_0FFF;
    let nonsign = (exp_bits + mantissa_bits) as u16;
    sign | if shl1_w > 0xFF00_0000 {
        0x7E00
    } else {
        nonsign
    }
}

/// llama.cpp `nearest_int`: bit-trick round-to-nearest-even via the f32
/// mantissa (ggml-quants.c:621).
fn nearest_int(fval: f32) -> i32 {
    debug_assert!(fval.abs() <= 4194303.0f32);
    let val = fval + 12582912.0f32;
    (val.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// Quantize f32 values to IQ1_S bytes (50 bytes per 256 weights).
///
/// `importance` is llama.cpp's `quant_weights` (an imatrix-style per-weight
/// importance). llama.cpp asserts it is non-null; grim takes it from
/// `TensorRewritePlan::importance` when present and otherwise synthesizes
/// `0.25*sigma2 + x^2` exactly like grim's IQ2_S encoder does, so a rewrite
/// without an importance vector still quantizes.
///
/// The input length must be a multiple of 256 (the reference asserts it).
pub fn quantize_iq1s(data: &[f32], importance: Option<&[f32]>) -> Result<Vec<u8>> {
    if data.len() % QK1S != 0 {
        return Err(Error::Backend(format!(
            "quant_iq1s: length {} must be a multiple of {QK1S}",
            data.len()
        )));
    }
    if let Some(w) = importance {
        if w.len() != data.len() {
            return Err(Error::Backend(format!(
                "quant_iq1s: importance length {} != data length {}",
                w.len(),
                data.len()
            )));
        }
    }
    let tables = iq1s_quant_tables();
    let mut out = Vec::with_capacity(data.len() / QK1S * IQ1S_BLOCK_BYTES);
    for (blk, xbl) in data.chunks_exact(QK1S).enumerate() {
        let qw = importance.map(|w| &w[blk * QK1S..][..QK1S]);
        out.extend_from_slice(&quantize_block(xbl, qw, tables)?);
    }
    Ok(out)
}

fn quantize_block(
    xbl: &[f32],
    qw_block: Option<&[f32]>,
    tables: &IqQuantTables,
) -> Result<[u8; IQ1S_BLOCK_BYTES]> {
    let mut qs = [0u8; QK1S / 8];
    let mut qh = [0u16; QK1S / 32];

    let mut sumx2 = 0.0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0f32 * sumx2 / QK1S as f32;

    let x_p = [-1.0f32 + IQ1S_DELTA, IQ1S_DELTA, 1.0f32 + IQ1S_DELTA];
    let x_m = [-1.0f32 - IQ1S_DELTA, -IQ1S_DELTA, 1.0f32 - IQ1S_DELTA];

    let mut scales = [0.0f32; N_SUB];
    let mut shifts = [0i8; N_SUB];
    let mut max_scale = 0.0f32;

    for ib in 0..N_SUB {
        let xb = &xbl[ib * IQ1S_BLOCK_SIZE..][..IQ1S_BLOCK_SIZE];
        let mut weight = [0.0f32; IQ1S_BLOCK_SIZE];
        for i in 0..IQ1S_BLOCK_SIZE {
            // No importance vector: the same 0.25*sigma2 + x^2 proxy grim's
            // IQ2_S encoder uses (lib.rs `quant_iq2s`).
            let qw = match qw_block {
                Some(w) => w[ib * IQ1S_BLOCK_SIZE + i],
                None => 0.25f32 * sigma2 + xb[i] * xb[i],
            };
            weight[i] = qw * (sigma2 + xb[i] * xb[i]).sqrt();
        }

        let mut max = xb[0].abs();
        for &v in &xb[1..] {
            max = max.max(v.abs());
        }
        let mut l = [1i8; IQ1S_BLOCK_SIZE];
        if max < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            shifts[ib] = 1;
            continue;
        }

        // Exact weighted-SSD fit with 3 allowed values: sort ascending and
        // try every pair of split boundaries. Ties keep their original order
        // (stable sort); the reference's iq1_sort_helper compares only the
        // value, so its qsort leaves the order of equal elements unspecified
        // and the stable order is the one it actually produces here.
        let mut order: Vec<usize> = (0..IQ1S_BLOCK_SIZE).collect();
        order.sort_by(|&a, &b| {
            let (l, r) = (xb[a], xb[b]);
            if l < r {
                std::cmp::Ordering::Less
            } else if l > r {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        let mut sumx = [0.0f32; IQ1S_BLOCK_SIZE + 1];
        let mut sumw = [0.0f32; IQ1S_BLOCK_SIZE + 1];
        for j in 0..IQ1S_BLOCK_SIZE {
            let i = order[j];
            sumx[j + 1] = sumx[j] + weight[i] * xb[i];
            sumw[j + 1] = sumw[j] + weight[i];
        }

        let mut best_score = -f32::MAX;
        let mut scale = max;
        let mut besti1: i32 = -1;
        let mut besti2: i32 = -1;
        let mut best_shift: i32 = 0;
        for i1 in 0..=IQ1S_BLOCK_SIZE {
            for i2 in i1..=IQ1S_BLOCK_SIZE {
                let mut sumqx = (sumx[i1] - sumx[0]) * x_p[0]
                    + (sumx[i2] - sumx[i1]) * x_p[1]
                    + (sumx[IQ1S_BLOCK_SIZE] - sumx[i2]) * x_p[2];
                let mut sumq2 = (sumw[i1] - sumw[0]) * x_p[0] * x_p[0]
                    + (sumw[i2] - sumw[i1]) * x_p[1] * x_p[1]
                    + (sumw[IQ1S_BLOCK_SIZE] - sumw[i2]) * x_p[2] * x_p[2];
                if sumq2 > 0.0 && sumqx * sumqx > best_score * sumq2 {
                    scale = sumqx / sumq2;
                    best_score = scale * sumqx;
                    besti1 = i1 as i32;
                    besti2 = i2 as i32;
                    best_shift = 1;
                }
                sumqx = (sumx[i1] - sumx[0]) * x_m[0]
                    + (sumx[i2] - sumx[i1]) * x_m[1]
                    + (sumx[IQ1S_BLOCK_SIZE] - sumx[i2]) * x_m[2];
                sumq2 = (sumw[i1] - sumw[0]) * x_m[0] * x_m[0]
                    + (sumw[i2] - sumw[i1]) * x_m[1] * x_m[1]
                    + (sumw[IQ1S_BLOCK_SIZE] - sumw[i2]) * x_m[2] * x_m[2];
                if sumq2 > 0.0 && sumqx * sumqx > best_score * sumq2 {
                    scale = sumqx / sumq2;
                    best_score = scale * sumqx;
                    besti1 = i1 as i32;
                    besti2 = i2 as i32;
                    best_shift = -1;
                }
            }
        }
        if besti1 < 0 || besti2 < 0 || best_shift == 0 {
            scales[ib] = 0.0;
            shifts[ib] = 1;
            continue;
        }
        for j in 0..besti1 as usize {
            l[order[j]] = 0;
        }
        for j in besti1 as usize..besti2 as usize {
            l[order[j]] = 1;
        }
        for j in besti2 as usize..IQ1S_BLOCK_SIZE {
            l[order[j]] = 2;
        }
        if scale < 0.0 {
            for v in l.iter_mut() {
                *v = 2 - *v;
            }
            scale = -scale;
            best_shift = -best_shift;
        }

        let mut all_on_grid = true;
        let xx = if best_shift == 1 { &x_p } else { &x_m };
        let mut index = [0u16; IQ1S_BLOCK_SIZE / 8];
        for k in 0..IQ1S_BLOCK_SIZE / 8 {
            let mut u = 0u16;
            for j in 0..8 {
                u |= (l[8 * k + j] as u16) << (2 * j);
            }
            let grid_index = match tables.map.get(u as usize).copied().unwrap_or(-1) {
                g if g >= 0 => g,
                _ => {
                    all_on_grid = false;
                    let nb = tables
                        .best_neighbour_iq1(
                            u,
                            &xb[8 * k..8 * k + 8],
                            &weight[8 * k..8 * k + 8],
                            scale,
                            xx,
                        )
                        .ok_or_else(|| {
                            Error::Backend(format!("IQ1_S quantize: no neighbour for code {u}"))
                        })?;
                    // iq1_find_best_neighbour2 returns the chosen grid row's
                    // lane codes in L; the caller's L is overwritten the same way.
                    for j in 0..8 {
                        l[8 * k + j] = tables.grid_lane(nb, j) as i8;
                    }
                    nb as i32
                }
            };
            index[k] = grid_index as u16;
        }

        if !all_on_grid {
            let mut sumqx = 0.0f32;
            let mut sumq2 = 0.0f32;
            for k in 0..IQ1S_BLOCK_SIZE / 8 {
                let gi = index[k] as usize;
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[tables.grid_lane(gi, j) as usize];
                    sumqx += w * q * xb[8 * k + j];
                    sumq2 += w * q * q;
                }
            }
            if sumqx > 0.0 && sumq2 > 0.0 {
                scale = sumqx / sumq2;
            }
        }

        let mut h = 0u16;
        for k in 0..IQ1S_BLOCK_SIZE / 8 {
            qs[(IQ1S_BLOCK_SIZE / 8) * ib + k] = (index[k] & 255) as u8;
            h |= (index[k] >> 8) << (3 * k);
        }
        qh[ib] = h;
        // The reference asserts this; a NaN scale is the only way to get here.
        if !(scale >= 0.0) {
            return Err(Error::Backend(format!(
                "IQ1_S quantize: sub-block {ib} scale {scale} is not non-negative"
            )));
        }
        scales[ib] = scale;
        shifts[ib] = best_shift as i8;
        max_scale = max_scale.max(scale);
    }

    let mut block = [0u8; IQ1S_BLOCK_BYTES];
    if max_scale != 0.0 {
        let d = max_scale / 15.0;
        // 1.125f is the reference's fudge factor.
        block[0..2].copy_from_slice(&f32_to_f16_rne(d * 1.125f32).to_le_bytes());
        let id = 1.0 / d;
        for ib in 0..N_SUB {
            let mut sc = nearest_int(0.5f32 * (id * scales[ib] - 1.0)).clamp(0, 7) as u16;
            if shifts[ib] == -1 {
                sc |= 8;
            }
            qh[ib] |= sc << 12;
        }
    }
    block[2..QK1S / 8 + 2].copy_from_slice(&qs);
    for (ib, &v) in qh.iter().enumerate() {
        block[2 + QK1S / 8 + 2 * ib..4 + QK1S / 8 + 2 * ib].copy_from_slice(&v.to_le_bytes());
    }
    Ok(block)
}
