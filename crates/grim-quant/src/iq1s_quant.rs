//! IQ1_S and IQ1_M quantizers, ported from llama.cpp-master
//! `ggml/src/ggml-quants.c` (`quantize_row_iq1_s_impl`, :4508, and
//! `quantize_row_iq1_m_impl`, :4692; wrappers `quantize_iq1_s` :4672 and
//! `quantize_iq1_m` :4917).
//!
//! Both formats share the 2048-entry 1-bit lattice and its search tables
//! (see [`crate::iq_tables::iq1s_quant_tables`]); they differ in block shape.
//!
//! IQ1_S -- `block_iq1_s` is `ggml_half d` + `uint8_t qs[QK_K/8]` +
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
//! IQ1_M -- `block_iq1_m` is `uint8_t qs[QK_K/8]` + `uint8_t qh[QK_K/16]` +
//! `uint8_t scales[QK_K/32]` (ggml-common.h:433, 56 B):
//!
//! ```text
//!   qs     grid indices, low 8 bits (two 8-groups per 16-weight sub-block)
//!   qh     per 16-weight sub-block: high 3 bits of both indices in the low
//!          nibble, the two shift-sign bits at 0x08 / 0x80
//!   scales 4 x u16: 12 bits of 3-bit sub-scales + the f16 block scale
//!          split across the top nibbles
//! ```
//!
//! Each 16- or 32-weight sub-block is first fit against the 3-value lattice
//! {-1, 0, 1} + delta, then each group of 8 is snapped to the 1-bit grid
//! (nearest-neighbour search over llama.cpp's three tie levels) and the scale
//! is refit. IQ1_S stores `d = fp16(max_scale/15 * 1.125)`, IQ1_M packs an
//! f16 `d * 1.1125` into the scale words -- the fudge factors are in the
//! reference.

use crate::iq_tables::{IqQuantTables, iq1s_quant_tables};
use crate::{Error, IQ1S_DELTA, Result};

/// Weights per block (both IQ1 formats).
const QK1S: usize = 256;
/// Bytes per IQ1_S block: `d` (2) + `qs` (32) + `qh` (16).
const IQ1S_BLOCK_BYTES: usize = 50;
/// IQ1_S sub-block size (`IQ1S_BLOCK_SIZE`).
const IQ1S_BLOCK_SIZE: usize = 32;
/// IQ1_S sub-blocks per block.
const N_SUB: usize = QK1S / IQ1S_BLOCK_SIZE;
/// Below this an IQ1_S sub-block is treated as all-zero (`GROUP_MAX_EPS_IQ1_S`).
const GROUP_MAX_EPS: f32 = 1e-12;
/// Bytes per IQ1_M block: `qs` (32) + `qh` (16) + `scales` (8).
const IQ1M_BLOCK_BYTES: usize = 56;
/// IQ1_M sub-block size (`IQ1M_BLOCK_SIZE`).
const IQ1M_BLOCK_SIZE: usize = 16;
/// IQ1_M sub-blocks per block.
const N_SUB_M: usize = QK1S / IQ1M_BLOCK_SIZE;
/// Below this an IQ1_M sub-block is treated as all-zero (`GROUP_MAX_EPS_IQ1_M`).
const GROUP_MAX_EPS_IQ1M: f32 = 1e-7;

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

/// Ascending order of `xb`'s indices. Ties keep their original order (stable
/// sort); the reference's `iq1_sort_helper` compares only the value, so the
/// order of equal elements is unspecified there and the stable order is the
/// one its qsort produces on this platform.
fn sorted_order(xb: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..xb.len()).collect();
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
    order
}

/// Snap one 8-weight group to the 1-bit grid: an on-grid code is used as is,
/// otherwise the nearest neighbour is searched and `l8` is overwritten with
/// the chosen grid row's lanes (as `iq1_find_best_neighbour2` does through its
/// `L` pointer). Returns the grid index and whether the code was on the grid.
fn snap_group(
    l8: &mut [i8],
    tables: &IqQuantTables,
    xb8: &[f32],
    weight8: &[f32],
    scale: f32,
    xg: &[f32; 3],
) -> Result<(u16, bool)> {
    let mut u = 0u16;
    for j in 0..8 {
        u |= (l8[j] as u16) << (2 * j);
    }
    match tables.map.get(u as usize).copied().unwrap_or(-1) {
        g if g >= 0 => Ok((g as u16, true)),
        _ => {
            let nb = tables
                .best_neighbour_iq1(u, xb8, weight8, scale, xg)
                .ok_or_else(|| {
                    Error::Backend(format!("IQ1 quantize: no neighbour for code {u}"))
                })?;
            for j in 0..8 {
                l8[j] = tables.grid_lane(nb, j) as i8;
            }
            Ok((nb as u16, false))
        }
    }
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
        // try every pair of split boundaries.
        let order = sorted_order(xb);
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
            let (grid_index, on_grid) = snap_group(
                &mut l[8 * k..8 * k + 8],
                tables,
                &xb[8 * k..8 * k + 8],
                &weight[8 * k..8 * k + 8],
                scale,
                xx,
            )?;
            all_on_grid &= on_grid;
            index[k] = grid_index;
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

/// Quantize f32 values to IQ1_M bytes (56 bytes per 256 weights).
///
/// `importance` is llama.cpp's optional `quant_weights`: when present it is
/// taken from `TensorRewritePlan::importance` and combined with the block
/// statistics exactly as the reference does. Unlike IQ1_S, the reference's
/// IQ1_M encoder supports a null weight vector (its assert is commented out),
/// so the fallback here is the reference's own `weight = x^2`, not a
/// synthesized importance.
///
/// The input length must be a multiple of 256 (the reference asserts it).
pub fn quantize_iq1m(data: &[f32], importance: Option<&[f32]>) -> Result<Vec<u8>> {
    if data.len() % QK1S != 0 {
        return Err(Error::Backend(format!(
            "quant_iq1m: length {} must be a multiple of {QK1S}",
            data.len()
        )));
    }
    if let Some(w) = importance {
        if w.len() != data.len() {
            return Err(Error::Backend(format!(
                "quant_iq1m: importance length {} != data length {}",
                w.len(),
                data.len()
            )));
        }
    }
    let tables = iq1s_quant_tables();
    let mut out = Vec::with_capacity(data.len() / QK1S * IQ1M_BLOCK_BYTES);
    for (blk, xbl) in data.chunks_exact(QK1S).enumerate() {
        let qw = importance.map(|w| &w[blk * QK1S..][..QK1S]);
        out.extend_from_slice(&quantize_iq1m_block(xbl, qw, tables)?);
    }
    Ok(out)
}

fn quantize_iq1m_block(
    xbl: &[f32],
    qw_block: Option<&[f32]>,
    tables: &IqQuantTables,
) -> Result<[u8; IQ1M_BLOCK_BYTES]> {
    let mut qs = [0u8; QK1S / 8];
    let mut qh = [0u8; QK1S / 16];
    let mut scales_bytes = [0u8; QK1S / 32];

    let mut sumx2 = 0.0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0f32 * sumx2 / QK1S as f32;

    // IQ1M_DELTA is the same 0.125 as IQ1S_DELTA.
    let x_p = [-1.0f32 + IQ1S_DELTA, IQ1S_DELTA, 1.0f32 + IQ1S_DELTA];
    let x_m = [-1.0f32 - IQ1S_DELTA, -IQ1S_DELTA, 1.0f32 - IQ1S_DELTA];
    // Shift-sign bits for the two 8-groups of a 16-weight sub-block.
    let masks = [0x00u8, 0x80, 0x08, 0x88];

    let mut scales = [0.0f32; N_SUB_M];
    let mut shifts = [0i8; N_SUB_M];
    let mut max_scale = 0.0f32;

    for ib in 0..N_SUB_M {
        let xb = &xbl[ib * IQ1M_BLOCK_SIZE..][..IQ1M_BLOCK_SIZE];
        let mut weight = [0.0f32; IQ1M_BLOCK_SIZE];
        for i in 0..IQ1M_BLOCK_SIZE {
            weight[i] = match qw_block {
                Some(w) => w[ib * IQ1M_BLOCK_SIZE + i] * (sigma2 + xb[i] * xb[i]).sqrt(),
                // The reference's IQ1_M null-weight path (its assert is
                // commented out): plain squared magnitude.
                None => xb[i] * xb[i],
            };
        }

        let mut max = xb[0].abs();
        for &v in &xb[1..] {
            max = max.max(v.abs());
        }
        let mut l = [1i8; IQ1M_BLOCK_SIZE];
        if max < GROUP_MAX_EPS_IQ1M {
            scales[ib] = 0.0;
            shifts[ib] = 0;
            continue;
        }

        let order = sorted_order(xb);
        // Prefix sums per half of the block: each half can use its own sign.
        let mut px = [[0.0f32; IQ1M_BLOCK_SIZE + 1]; 2];
        let mut pw = [[0.0f32; IQ1M_BLOCK_SIZE + 1]; 2];
        for j in 0..IQ1M_BLOCK_SIZE {
            let i = order[j];
            let h = if i < IQ1M_BLOCK_SIZE / 2 { 0 } else { 1 };
            px[h][j + 1] = px[h][j] + weight[i] * xb[i];
            px[1 - h][j + 1] = px[1 - h][j];
            pw[h][j + 1] = pw[h][j] + weight[i];
            pw[1 - h][j + 1] = pw[1 - h][j];
        }
        let txs = [px[0][IQ1M_BLOCK_SIZE], px[1][IQ1M_BLOCK_SIZE]];
        let tws = [pw[0][IQ1M_BLOCK_SIZE], pw[1][IQ1M_BLOCK_SIZE]];
        let p2 = x_p[2];
        let m2 = x_m[2];
        let cp1 = x_p[0] * x_p[0] - x_p[1] * x_p[1];
        let cp2 = x_p[1] * x_p[1] - x_p[2] * x_p[2];
        let cm1 = x_m[0] * x_m[0] - x_m[1] * x_m[1];
        let cm2 = x_m[1] * x_m[1] - x_m[2] * x_m[2];
        let mut best_score = -f32::MAX;
        let mut scale = max;
        let mut besti1: i32 = -1;
        let mut besti2: i32 = -1;
        let mut best_k: i32 = -1;
        for i1 in 0..=IQ1M_BLOCK_SIZE {
            for i2 in i1..=IQ1M_BLOCK_SIZE {
                let mut qx_p = [0.0f32; 2];
                let mut qx_m = [0.0f32; 2];
                let mut q2_p = [0.0f32; 2];
                let mut q2_m = [0.0f32; 2];
                for h in 0..2 {
                    let sx = px[h][i1] + px[h][i2];
                    qx_p[h] = txs[h] * p2 - sx;
                    qx_m[h] = txs[h] * m2 - sx;
                    q2_p[h] = tws[h] * p2 * p2 + pw[h][i1] * cp1 + pw[h][i2] * cp2;
                    q2_m[h] = tws[h] * m2 * m2 + pw[h][i1] * cm1 + pw[h][i2] * cm2;
                }
                let sumqx = [
                    qx_p[0] + qx_p[1],
                    qx_p[0] + qx_m[1],
                    qx_m[0] + qx_p[1],
                    qx_m[0] + qx_m[1],
                ];
                let sumq2 = [
                    q2_p[0] + q2_p[1],
                    q2_p[0] + q2_m[1],
                    q2_m[0] + q2_p[1],
                    q2_m[0] + q2_m[1],
                ];
                for k in 0..4 {
                    if sumq2[k] > 0.0 && sumqx[k] * sumqx[k] > best_score * sumq2[k] {
                        scale = sumqx[k] / sumq2[k];
                        best_score = scale * sumqx[k];
                        besti1 = i1 as i32;
                        besti2 = i2 as i32;
                        best_k = k as i32;
                    }
                }
            }
        }
        if besti1 < 0 || besti2 < 0 || best_k < 0 {
            scales[ib] = 0.0;
            shifts[ib] = 0;
            continue;
        }
        for j in 0..besti1 as usize {
            l[order[j]] = 0;
        }
        for j in besti1 as usize..besti2 as usize {
            l[order[j]] = 1;
        }
        for j in besti2 as usize..IQ1M_BLOCK_SIZE {
            l[order[j]] = 2;
        }
        if scale < 0.0 {
            for v in l.iter_mut() {
                *v = 2 - *v;
            }
            scale = -scale;
            best_k = match best_k {
                0 => 3,
                1 => 2,
                2 => 1,
                _ => 0,
            };
        }

        let mut all_on_grid = true;
        let mut index = [0u16; 2];
        for k in 0..2 {
            let xx = iq1m_shift(best_k, k, &x_p, &x_m);
            let (grid_index, on_grid) = snap_group(
                &mut l[8 * k..8 * k + 8],
                tables,
                &xb[8 * k..8 * k + 8],
                &weight[8 * k..8 * k + 8],
                scale,
                xx,
            )?;
            all_on_grid &= on_grid;
            index[k] = grid_index;
        }
        if !all_on_grid {
            let mut sumqx = 0.0f32;
            let mut sumq2 = 0.0f32;
            for k in 0..2 {
                let xx = iq1m_shift(best_k, k, &x_p, &x_m);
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
        qs[2 * ib] = (index[0] & 255) as u8;
        qs[2 * ib + 1] = (index[1] & 255) as u8;
        qh[ib] = ((index[0] >> 8) as u8) | (((index[1] >> 8) as u8) << 4);
        // The reference asserts this; a NaN scale is the only way to get here.
        if !(scale >= 0.0) {
            return Err(Error::Backend(format!(
                "IQ1_M quantize: sub-block {ib} scale {scale} is not non-negative"
            )));
        }
        scales[ib] = scale;
        shifts[ib] = best_k as i8;
        max_scale = max_scale.max(scale);
    }

    if max_scale != 0.0 {
        let mut sc = [0u16; 4];
        let mut d = max_scale / 15.0;
        let id = 1.0 / d;
        let mut sumqx_f = 0.0f32;
        let mut sumq2_f = 0.0f32;
        for ib in 0..N_SUB_M {
            let ll = nearest_int(0.5f32 * (id * scales[ib] - 1.0)).clamp(0, 7) as u16;
            sc[ib / 4] |= ll << (3 * (ib % 4));
            qh[ib] |= masks[shifts[ib] as usize];
            let xb = &xbl[ib * IQ1M_BLOCK_SIZE..][..IQ1M_BLOCK_SIZE];
            let mut weight = [0.0f32; IQ1M_BLOCK_SIZE];
            for i in 0..IQ1M_BLOCK_SIZE {
                weight[i] = match qw_block {
                    Some(w) => w[ib * IQ1M_BLOCK_SIZE + i] * (sigma2 + xb[i] * xb[i]).sqrt(),
                    None => xb[i] * xb[i],
                };
            }
            for k in 0..2 {
                let xx = iq1m_shift(shifts[ib] as i32, k, &x_p, &x_m);
                let gi = (qs[2 * ib + k] as usize) + (((qh[ib] as usize) << (8 - 4 * k)) & 0x700);
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[tables.grid_lane(gi, j) as usize] * (2 * ll + 1) as f32;
                    sumqx_f += w * q * xb[8 * k + j];
                    sumq2_f += w * q * q;
                }
            }
        }
        if sumq2_f > 0.0 {
            d = sumqx_f / sumq2_f;
        }
        // 1.1125f is the reference's fudge factor.
        let bits = f32_to_f16_rne(d * 1.1125);
        sc[0] |= (bits & 0x000f) << 12;
        sc[1] |= (bits & 0x00f0) << 8;
        sc[2] |= (bits & 0x0f00) << 4;
        sc[3] |= bits & 0xf000;
        for (i, &v) in sc.iter().enumerate() {
            scales_bytes[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    let mut block = [0u8; IQ1M_BLOCK_BYTES];
    block[..QK1S / 8].copy_from_slice(&qs);
    block[QK1S / 8..QK1S / 8 + QK1S / 16].copy_from_slice(&qh);
    block[QK1S / 8 + QK1S / 16..].copy_from_slice(&scales_bytes);
    Ok(block)
}

/// The 3-value lattice for 8-group `k` under shift code `best_k`
/// (`0: +,+  1: +,-  2: -,+  3: -, -`).
fn iq1m_shift<'a>(best_k: i32, k: usize, x_p: &'a [f32; 3], x_m: &'a [f32; 3]) -> &'a [f32; 3] {
    if k == 0 {
        if best_k < 2 { x_p } else { x_m }
    } else if best_k % 2 == 0 {
        x_p
    } else {
        x_m
    }
}
