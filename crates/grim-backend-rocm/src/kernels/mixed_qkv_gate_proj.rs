//! Single-launch mixed-quant `Q + Gate + K + V` attention input projection (`M <= 4`).
//!
//! Shares one `Q8_1` activation row across heterogeneous per-tensor quant formats
//! (e.g. `Q4_K`/`IQ4_NL` for `W_qgate` & `W_k` with `Q5_K`/`Q6_K` for `W_v`) and
//! writes split `Q`, `Gate`, `K`, `V` outputs directly in one launch.
//!
//! Compiled lazily per observed `(fmt_qgate, fmt_k, fmt_v)` tuple in `jit_cache`
//! (~1 tiny HSACO per checkpoint; zero Cartesian pre-generation).

use crate::kernels::mmq_rdna::{MmqFormat, mmq_prelude_and_unpacks};

/// Stable kernel entry name for a specific `(fmt_qgate, fmt_k, fmt_v)` tuple.
pub fn mixed_qkv_gate_entry(
    fmt_qgate: MmqFormat,
    fmt_k: MmqFormat,
    fmt_v: MmqFormat,
) -> String {
    format!(
        "grim_mixed_qkv_gate_{}_{}_{}",
        fmt_qgate.tag(),
        fmt_k.tag(),
        fmt_v.tag()
    )
}

/// Stable HSACO cache key for a specific `(fmt_qgate, fmt_k, fmt_v)` tuple.
pub fn mixed_qkv_gate_module_key(
    fmt_qgate: MmqFormat,
    fmt_k: MmqFormat,
    fmt_v: MmqFormat,
) -> String {
    format!(
        "mixed_qkv_gate_v1_{}_{}_{}",
        fmt_qgate.tag(),
        fmt_k.tag(),
        fmt_v.tag()
    )
}

fn emit_group_dot_branch(fmt: MmqFormat, w_ptr: &str, row_var: &str) -> String {
    let tag = fmt.tag();
    let blk_elems = fmt.block_elems();
    let blk_bytes = fmt.block_bytes();
    let blks_per_sb = blk_elems / 32;
    let sub16 = fmt.sub_width() == 16;
    let has_min16 = fmt.has_min16();

    let accum = if sub16 {
        let min16_term = if has_min16 {
            r#"
        int sum_lo = 0, sum_hi = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            sum_lo = grim_mmq_dot4(a_w[t],     0x01010101, sum_lo);
            sum_hi = grim_mmq_dot4(a_w[t + 4], 0x01010101, sum_hi);
        }
        acc += d_a * (mn_lo * (float)sum_lo + mn_hi * (float)sum_hi);"#
        } else {
            ""
        };
        format!(
            r#"
        int d_lo = 0, d_hi = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {{
            d_lo = grim_mmq_dot4(a_w[t],     (int)grim_mmq_pack4(c_lo + t * 4), d_lo);
            d_hi = grim_mmq_dot4(a_w[t + 4], (int)grim_mmq_pack4(c_hi + t * 4), d_hi);
        }}
        acc += d_a * (sc_lo * (float)d_lo + sc_hi * (float)d_hi);{min16_term}"#,
            min16_term = min16_term
        )
    } else {
        r#"
        int dot32 = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            dot32 = grim_mmq_dot4(a_w[t],     (int)grim_mmq_pack4(c_lo + t * 4), dot32);
            dot32 = grim_mmq_dot4(a_w[t + 4], (int)grim_mmq_pack4(c_hi + t * 4), dot32);
        }
        acc += (d_a * sc_lo) * (float)dot32 + mn_lo * s_a;"#
            .to_string()
    };

    format!(
        r#"
        const long long row_bytes = (long long)(K / {blk_elems}) * (long long){blk_bytes};
        const int sb_idx = kb / {blks_per_sb};
        const int in_sb  = (kb % {blks_per_sb}) * 32;
        const unsigned char* bp = {w_ptr} + (long long){row_var} * row_bytes
            + (long long)sb_idx * (long long){blk_bytes};
        signed char c_lo[16], c_hi[16];
        float sc_lo, sc_hi, mn_lo, mn_hi;
        grim_mmq_unpack_{tag}(bp, in_sb,      c_lo, &sc_lo, &mn_lo);
        grim_mmq_unpack_{tag}(bp, in_sb + 16, c_hi, &sc_hi, &mn_hi);{accum}"#
    )
}

/// Emit isolated HIP source for one `(fmt_qgate, fmt_k, fmt_v)` tuple.
pub fn mixed_qkv_gate_source(
    fmt_qgate: MmqFormat,
    fmt_k: MmqFormat,
    fmt_v: MmqFormat,
) -> String {
    let mut s = mmq_prelude_and_unpacks(&[fmt_qgate, fmt_k, fmt_v]);
    let entry = mixed_qkv_gate_entry(fmt_qgate, fmt_k, fmt_v);
    let qgate_branch = emit_group_dot_branch(fmt_qgate, "W_qgate", "row");
    let k_branch = emit_group_dot_branch(fmt_k, "W_k", "key_row");
    let v_branch = emit_group_dot_branch(fmt_v, "W_v", "val_row");

    s.push_str(&format!(
        r#"
extern "C" __global__ __launch_bounds__(64) void {entry}(
    const unsigned char* __restrict__ A_q81,
    const unsigned char* __restrict__ W_qgate,
    const unsigned char* __restrict__ W_k,
    const unsigned char* __restrict__ W_v,
    float* __restrict__ Q_out,
    float* __restrict__ Gate_out,
    float* __restrict__ K_out,
    float* __restrict__ V_out,
    int M, int K, int q_heads, int kv_heads, int head_dim)
{{
    const int row = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const int q_channels    = q_heads * head_dim;
    const int q_gate_rows   = q_channels * 2;
    const int kv_rows       = kv_heads * head_dim;
    const int key_end       = q_gate_rows + kv_rows;
    const int total_rows    = key_end + kv_rows;
    if (row >= total_rows) return;

    const int n_kb = K >> 5;
    const long long a_row_bytes = (long long)n_kb * 36ll;
    const unsigned char* a_row = A_q81 + (long long)m * a_row_bytes;

    const int key_row = row - q_gate_rows;
    const int val_row = row - key_end;

    float acc = 0.0f;
    for (int kb = tid; kb < n_kb; kb += 64) {{
        const unsigned char* ap = a_row + (long long)kb * 36ll;
        const unsigned int ds = *(const unsigned int*)ap;
        const float d_a = fp16_to_float_device((unsigned short)(ds & 0xFFFFu));
        const float s_a = fp16_to_float_device((unsigned short)(ds >> 16));
        const int* qp = (const int*)(ap + 4);
        int a_w[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) a_w[t] = qp[t];

        if (row < q_gate_rows) {{
{qgate_branch}
        }} else if (row < key_end) {{
{k_branch}
        }} else {{
{v_branch}
        }}
    }}

    // 2-wave Wave32 XOR reduction + 8-byte LDS partial sum.
    acc += __shfl_xor(acc, 16, 32);
    acc += __shfl_xor(acc, 8,  32);
    acc += __shfl_xor(acc, 4,  32);
    acc += __shfl_xor(acc, 2,  32);
    acc += __shfl_xor(acc, 1,  32);

    __shared__ float s_part[2];
    if ((tid & 31) == 0) s_part[tid >> 5] = acc;
    __syncthreads();

    if (tid == 0) {{
        const float val = s_part[0] + s_part[1];
        if (row < q_gate_rows) {{
            const int pair_w = head_dim * 2;
            const int head   = row / pair_w;
            const int within = row % pair_w;
            if (within < head_dim) {{
                Q_out[(long long)m * q_channels + head * head_dim + within] = val;
            }} else {{
                Gate_out[(long long)m * q_channels + head * head_dim + (within - head_dim)] = val;
            }}
        }} else if (row < key_end) {{
            K_out[(long long)m * kv_rows + key_row] = val;
        }} else {{
            V_out[(long long)m * kv_rows + val_row] = val;
        }}
    }}
}}
"#
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_qkv_emits_deduped_unpackers_and_entry() {
        let src = mixed_qkv_gate_source(MmqFormat::Q4K, MmqFormat::Q4K, MmqFormat::Q6K);
        let entry = mixed_qkv_gate_entry(MmqFormat::Q4K, MmqFormat::Q4K, MmqFormat::Q6K);
        assert!(src.contains(&format!("void {entry}(")));
        assert_eq!(src.matches("void grim_mmq_unpack_q4k(").count(), 1);
        assert_eq!(src.matches("void grim_mmq_unpack_q6k(").count(), 1);
    }
}
