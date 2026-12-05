//! CU-bounded persistent multi-row (`M = 1..32`) quantized panel kernels (`grim_panel_*`).
//!
//! Targets the small-cohort regime (`M = 2..32`: speculative/MTP verify and
//! large-vocab `lm_head`) where `M = 1` GEMVs re-stream weights `M` times and
//! 16x16 WMMA wastes 50-75% of matrix rows.
//!
//! Schedule (Wave32, 0 B LDS, pure register-resident):
//! - 256 threads (`8` Wave32 cohorts per CTA).
//! - Adaptive output panels per cohort:
//!   - `M <= 4`  -> `PANELS = 4` (`32` output columns/CTA, `16` f32 acc/lane)
//!   - `M <= 8`  -> `PANELS = 2` (`16` output columns/CTA, `16` f32 acc/lane)
//!   - `M <= 32` -> `PANELS = 1` (`8` output columns/CTA,  `32` f32 acc/lane)
//! - Grid clamped to `min(total_tiles, max(1, 4 * cu_count))` using the
//!   capture-safe `RocmDeviceProps::cu_count` snapshot.
//! - Reuses `mmq_rdna`'s `grim_mmq_unpack_<tag>` signed-`int8_t` unpackers and
//!   `Q8_1` activations (`sdot4` on RDNA2, `sudot4` on RDNA3/4).

use crate::kernels::mmq_rdna::{MmqFormat, mmq_prelude_and_unpacks};

/// Select the adaptive panel count (`4`, `2`, or `1`) for `M = 1..=32`.
pub fn panel_count_for_m(m: usize) -> usize {
    if m <= 4 {
        4
    } else if m <= 8 {
        2
    } else {
        1
    }
}

/// Output columns processed per 256-thread CTA for the given `M`.
pub fn panel_tile_cols(m: usize) -> usize {
    8 * panel_count_for_m(m)
}

/// Capture-safe CU-bounded persistent grid X dimension.
pub fn panel_grid_x(n: usize, m: usize, cu_count: u32) -> u32 {
    let tile_cols = panel_tile_cols(m);
    let total_tiles = n.div_ceil(tile_cols);
    let budget = (cu_count.max(1) as usize).saturating_mul(4);
    total_tiles.min(budget).max(1) as u32
}

/// Kernel entry name for a given format, panel count, and residual-add mode.
pub fn panel_entry_name(fmt: MmqFormat, panels: usize, add_resid: bool) -> String {
    let suffix = if add_resid { "_resid" } else { "" };
    format!("grim_panel_{}_p{panels}{suffix}", fmt.tag())
}

fn emit_panel_kernel(fmt: MmqFormat, panels: usize, max_m: usize, add_resid: bool) -> String {
    let tag = fmt.tag();
    let suffix = if add_resid { "_resid" } else { "" };
    let resid_param = if add_resid {
        "\n    const float* __restrict__ resid,"
    } else {
        ""
    };
    let store_expr = if add_resid {
        "const long long oi = (long long)r * N + col;\n                    C[oi] = v + resid[oi];"
    } else {
        "C[(long long)r * N + col] = v;"
    };
    let blk_elems = fmt.block_elems();
    let blk_bytes = fmt.block_bytes();
    let blks_per_sb = blk_elems / 32;
    let sub16 = fmt.sub_width() == 16;
    let has_min16 = fmt.has_min16();

    let dot_and_scale = if sub16 {
        let min16_term = if has_min16 {
            r#"
                    int sum_lo = 0, sum_hi = 0;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        sum_lo = grim_mmq_dot4(a_w[t],     0x01010101, sum_lo);
                        sum_hi = grim_mmq_dot4(a_w[t + 4], 0x01010101, sum_hi);
                    }
                    acc[p][r] += d_a * (mn_lo[p] * (float)sum_lo + mn_hi[p] * (float)sum_hi);"#
        } else {
            ""
        };
        format!(
            r#"
                int d_lo = 0, d_hi = 0;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {{
                    d_lo = grim_mmq_dot4(a_w[t],     w_lo[p][t], d_lo);
                    d_hi = grim_mmq_dot4(a_w[t + 4], w_hi[p][t], d_hi);
                }}
                acc[p][r] += d_a * (sc_lo[p] * (float)d_lo + sc_hi[p] * (float)d_hi);{min16_term}"#,
            min16_term = min16_term
        )
    } else {
        r#"
                int dot32 = 0;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    dot32 = grim_mmq_dot4(a_w[t],     w_lo[p][t], dot32);
                    dot32 = grim_mmq_dot4(a_w[t + 4], w_hi[p][t], dot32);
                }
                acc[p][r] += (d_a * sc_lo[p]) * (float)dot32 + mn_lo[p] * s_a;"#
            .to_string()
    };

    format!(
        r#"
extern "C" __global__ __launch_bounds__(256) void grim_panel_{tag}_p{panels}{suffix}(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ B_q,
    float* __restrict__ C,{resid_param}
    int M, int N, int K)
{{
    const int tid    = threadIdx.x;
    const int cohort = tid >> 5;
    const int lane   = tid & 31;
    const int n_kb   = K >> 5;
    const long long a_row_bytes = (long long)n_kb * 36ll;
    const long long b_row_bytes = (long long)(K / {blk_elems}) * (long long){blk_bytes};
    const int tile_cols   = 8 * {panels};
    const int total_tiles = (N + tile_cols - 1) / tile_cols;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {{
        const int base_col = tile * tile_cols + cohort * {panels};

        float acc[{panels}][{max_m}];
        #pragma unroll
        for (int p = 0; p < {panels}; ++p)
            #pragma unroll
            for (int r = 0; r < {max_m}; ++r)
                acc[p][r] = 0.0f;

        for (int kb = lane; kb < n_kb; kb += 32) {{
            const int sb_idx = kb / {blks_per_sb};
            const int in_sb  = (kb % {blks_per_sb}) * 32;

            int w_lo[{panels}][4];
            int w_hi[{panels}][4];
            float sc_lo[{panels}], sc_hi[{panels}];
            float mn_lo[{panels}], mn_hi[{panels}];

            #pragma unroll
            for (int p = 0; p < {panels}; ++p) {{
                const int col = base_col + p;
                if (col < N) {{
                    const unsigned char* bp = B_q + (long long)col * b_row_bytes
                        + (long long)sb_idx * (long long){blk_bytes};
                    signed char c_lo[16], c_hi[16];
                    grim_mmq_unpack_{tag}(bp, in_sb,      c_lo, &sc_lo[p], &mn_lo[p]);
                    grim_mmq_unpack_{tag}(bp, in_sb + 16, c_hi, &sc_hi[p], &mn_hi[p]);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {{
                        w_lo[p][t] = (int)grim_mmq_pack4(c_lo + t * 4);
                        w_hi[p][t] = (int)grim_mmq_pack4(c_hi + t * 4);
                    }}
                }} else {{
                    sc_lo[p] = 0.0f; sc_hi[p] = 0.0f;
                    mn_lo[p] = 0.0f; mn_hi[p] = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {{ w_lo[p][t] = 0; w_hi[p][t] = 0; }}
                }}
            }}

            for (int r = 0; r < M; ++r) {{
                const unsigned char* ap = A_q81 + (long long)r * a_row_bytes + (long long)kb * 36ll;
                const unsigned int ds = *(const unsigned int*)ap;
                const float d_a = fp16_to_float_device((unsigned short)(ds & 0xFFFFu));
                const float s_a = fp16_to_float_device((unsigned short)(ds >> 16));
                const int* qp = (const int*)(ap + 4);
                int a_w[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) a_w[t] = qp[t];

                #pragma unroll
                for (int p = 0; p < {panels}; ++p) {{
                    if (base_col + p < N) {{
{dot_and_scale}
                    }}
                }}
            }}
        }}

        #pragma unroll
        for (int p = 0; p < {panels}; ++p) {{
            const int col = base_col + p;
            if (col >= N) continue;
            for (int r = 0; r < M; ++r) {{
                float v = acc[p][r];
                v += __shfl_xor(v, 16, 32);
                v += __shfl_xor(v, 8,  32);
                v += __shfl_xor(v, 4,  32);
                v += __shfl_xor(v, 2,  32);
                v += __shfl_xor(v, 1,  32);
                if (lane == 0) {{
                    {store_expr}
                }}
            }}
        }}
    }}
}}
"#
    )
}

/// Isolated per-format HIP source for the CU-bounded `M = 1..32` panel kernels
/// (both overwrite and `_resid` sibling entry points for `p4`, `p2`, `p1`).
pub fn quant_panel_source_for(fmt: MmqFormat) -> String {
    let mut s = mmq_prelude_and_unpacks(&[fmt]);
    for &(panels, max_m) in &[(4usize, 4usize), (2, 8), (1, 32)] {
        s.push_str(&emit_panel_kernel(fmt, panels, max_m, false));
        s.push_str(&emit_panel_kernel(fmt, panels, max_m, true));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_count_boundaries() {
        assert_eq!(panel_count_for_m(1), 4);
        assert_eq!(panel_count_for_m(4), 4);
        assert_eq!(panel_count_for_m(5), 2);
        assert_eq!(panel_count_for_m(8), 2);
        assert_eq!(panel_count_for_m(9), 1);
        assert_eq!(panel_count_for_m(32), 1);
    }

    #[test]
    fn panel_grid_clamps_to_4x_cu_count() {
        // 248320 vocab, M=4 -> tile_cols=32 -> 7760 tiles, clamped to 4*64=256.
        assert_eq!(panel_grid_x(248_320, 4, 64), 256);
        // Small N=128, M=4 -> 4 tiles < 256 -> exact 4 tiles.
        assert_eq!(panel_grid_x(128, 4, 64), 4);
        // Zero CU count defensively clamps to 1*4=4.
        assert_eq!(panel_grid_x(248_320, 4, 0), 4);
    }

    #[test]
    fn panel_source_emits_all_six_entries() {
        let src = quant_panel_source_for(MmqFormat::Q6K);
        for &(p, resid) in &[
            (4, false),
            (4, true),
            (2, false),
            (2, true),
            (1, false),
            (1, true),
        ] {
            let name = panel_entry_name(MmqFormat::Q6K, p, resid);
            assert!(src.contains(&format!("void {name}(")), "missing {name}");
        }
    }
}
