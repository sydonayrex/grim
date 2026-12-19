# Kernel occupancy inventory - ROCm backend (2026-12-19)

Static analysis only: no GPU runs, no rebuilds. Every occupancy number below was read
from the compiled metadata already present in the hsaco cache (`~/.cache/grim/hsaco_cache`;
404 `.hsaco` files present at extraction time, 403 parseable - one 8-byte
`test_key` stub is not a valid ELF object). The cache is live and grew while this audit
ran, so file counts are a snapshot; the kernel set is stable across those entries.

## Method

- **Kernel entries** were enumerated from `crates/grim-backend-rocm/src/kernels/**/*.rs`
  by scanning every HIP source string for `__global__` declarations, including those emitted
  by C preprocessor macros (`FWHT_*_KERNEL`, `GRIM_*_ROWS_*`, `GRIM_IQ_TILE_KERNEL*`),
  Rust-side template stampers (`mmq_rdna`, `wmma_quantized_gemm`, `wmma_big_gemm`, GDN chunk
  templates in `compute_kernels.rs`) and the GDN dispatcher arms in `device_recurrent.rs`.
- **Metadata** was extracted per cached code object with
  `/opt/rocm/lib/llvm/bin/llvm-readelf --notes <hsaco>` (fields `.name`, `.vgpr_count`,
  `.sgpr_count`, `.private_segment_fixed_size`, `.group_segment_fixed_size`,
  `.wavefront_size`, `.vgpr_spill_count`, `.sgpr_spill_count`). Each cached code object is a
  whole translation unit holding hundreds of kernels; identical entries were de-duplicated.
- **Arch**: cache keys span `gfx1200` and `gfx1201` (RDNA4). The arch column shows the
  cache key(s) the kernel was found under (`1200`, `1201`, or `1200/1201` when both and
  the metadata is identical).
- All cached entries are wave32 (`.wavefront_size = 32`).

## Occupancy model (gfx12)

From `docs/rdna4-kernel-optimization-synthesis-2026-12-17.md`:

| resource | budget |
|---|---|
| VGPR | 1536 per SIMD, granule 24 (wave32) |
| SGPR | 800 total |
| LDS | 64 KiB addressable per CU (128 KiB physical per WGP) |

For each kernel: `alloc_vgpr = ceil(VGPR/24)*24`,
`waves = min(1536/alloc_vgpr, 800/SGPR, 65536/LDS_B)`, and the limiter is the term that
achieves the minimum. The waves figure is a resource-budget ceiling, not clamped to the
hardware's resident-wave limit; LDS is counted as workgroup slots per CU, so it is a
lower bound on waves for multi-wave workgroups. `†` marks a kernel with more than one
distinct compiled metadata variant - the worst-occupancy variant is shown.

## Summary

- Cached kernel entries analysed: **1007** rows over **985** unique kernel names.
- Source-declared entries with no cached hsaco: **9**.
- Cached names absent from current sources (stale cache): **10**;
  test-only kernels in the cache: **15**.
- Limiter counts (a kernel can tie on several): VGPR-limited **347**,
  SGPR-limited **380**, LDS-limited **302**.
- Exact limiter split: SGPR 364, VGPR 329, LDS 293, VGPR/SGPR 12, VGPR/LDS 5, SGPR/LDS 3, VGPR/SGPR/LDS 1.
- Kernels with register spills: **32**.

### Worst offenders

Lowest waves/SIMD (ties broken by LDS):

| kernel | arch | VGPR | SGPR | LDS B | waves | limiter | spills |
|---|---|---:|---:|---:|---:|---|---|
| `grim_fused_dequant_gemm_iq2s_ldstile_kouter_t64x64` | 1200/1201 | 41 | 34 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_t64x64` | 1200/1201 | 47 | 34 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_kouter_t64x64` | 1200/1201 | 40 | 34 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_t64x64` | 1200/1201 | 46 | 34 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_kouter_t64x64` | 1200/1201 | 41 | 32 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_t64x64` | 1200/1201 | 47 | 32 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_kouter_t64x64` | 1200/1201 | 42 | 34 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t64x64` | 1200/1201 | 48 | 34 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t96x64` | 1200/1201 | 58 | 38 | 65536 | 1 | LDS | - |
| `grim_synth_g3_expert_dedup` | 1200/1201 | 55 | 46 | 65536 | 1 | LDS | - |
| `grim_gdn_chunk64_fwd_wmma12_glds` | 1201 | 213 | 47 | 62080 | 1 | LDS | - |
| `grim_gdn_chunk64_fwd_wmma12_gprefetch` | 1201 | 213 | 48 | 62080 | 1 | LDS | - |
| `grim_kda_gated_delta_rule_scan_v4_wy32` | 1200/1201 | 192 | 84 | 61824 | 1 | LDS | v250/s0 |
| `grim_gdn_chunk64_fwd_wmma12_vglobal` | 1201 | 256 | 39 | 59776 | 1 | LDS | v26/s0 |
| `grim_gdn_chunk64_fwd_wmma12_inv_nbatch` | 1201 | 183 | 107 | 59136 | 1 | LDS | v0/s61 |

Largest LDS footprints:

| kernel | arch | LDS B | VGPR | waves | limiter |
|---|---|---:|---:|---:|---|
| `grim_fused_dequant_gemm_iq2s_ldstile_kouter_t64x64` | 1200/1201 | 65536 | 41 | 1 | LDS |
| `grim_fused_dequant_gemm_iq2s_ldstile_t64x64` | 1200/1201 | 65536 | 47 | 1 | LDS |
| `grim_fused_dequant_gemm_iq2xs_ldstile_kouter_t64x64` | 1200/1201 | 65536 | 40 | 1 | LDS |
| `grim_fused_dequant_gemm_iq2xs_ldstile_t64x64` | 1200/1201 | 65536 | 46 | 1 | LDS |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_kouter_t64x64` | 1200/1201 | 65536 | 41 | 1 | LDS |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_t64x64` | 1200/1201 | 65536 | 47 | 1 | LDS |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_kouter_t64x64` | 1200/1201 | 65536 | 42 | 1 | LDS |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t64x64` | 1200/1201 | 65536 | 48 | 1 | LDS |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t96x64` | 1200/1201 | 65536 | 58 | 1 | LDS |
| `grim_synth_g3_expert_dedup` | 1200/1201 | 65536 | 55 | 1 | LDS |

Largest VGPR footprints:

| kernel | arch | VGPR | SGPR | LDS B | waves | limiter | spills |
|---|---|---:|---:|---:|---:|---|---|
| `grim_gdn_chunk64_fwd_wmma12_vglobal` | 1201 | 256 | 39 | 59776 | 1 | LDS | v26/s0 |
| `grim_mmq_q2k_q81_wmma_iu8_m16n64` | 1200 | 256 | 16 | 0 | 5 | VGPR | v92/s0 |
| `grim_gdn_chunk16_fwd_wmma12_inv_cs2` | 1200/1201 | 243 | 107 | 6912 | 5 | VGPR | v0/s53 |
| `grim_dot4_q4k_q81_moe_ptrs` | 1200/1201 | 236 | 30 | 0 | 6 | VGPR | - |
| `grim_mmq_iq3s_q81_wmma_iu8_m16n64` | 1200 | 229 | 16 | 0 | 6 | VGPR | - |
| `grim_mmq_iq3s_q81_wmma_iu8_m16n64` | 1201 | 229 | 16 | 0 | 6 | VGPR | - |
| `grim_whitecrow_x_gemv` | 1200 | 229 | 32 | 0 | 6 | VGPR | - |
| `grim_gdn_chunk32_fwd_wmma12` | 1200/1201 | 224 | 107 | 27008 | 2 | LDS | v0/s41 |
| `grim_gdn_chunk32_fwd_wmma12_nbatch` | 1201 | 224 | 107 | 27520 | 2 | LDS | v0/s75 |
| `grim_mmq_q5k_q81_wmma_iu8_m16n64` | 1200/1201 | 223 | 16 | 0 | 6 | VGPR | - |

Kernels with register spills (32):

| kernel | arch | VGPR | SGPR | LDS B | waves | limiter | VGPR spills | SGPR spills |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `grim_dot4_q6k_q81_gemv_ref` | 1200/1201 | 192 | 29 | 0 | 8 | VGPR | 1042 | 0 |
| `grim_dot4_iq4xs_q81_gemv_fast` | 1200/1201 | 192 | 30 | 64 | 8 | VGPR | 424 | 0 |
| `grim_gdn_chunk64_fwd_wmma12` | 1201 | 189 | 108 | 57984 | 1 | LDS | 8 | 397 |
| `grim_dot4_iq4xs_q81_gemv` | 1200/1201 | 192 | 30 | 64 | 8 | VGPR | 366 | 0 |
| `grim_kda_gated_delta_rule_scan_v4_wy32` | 1200/1201 | 192 | 84 | 61824 | 1 | LDS | 250 | 0 |
| `grim_qkv_attention_paged` | 1200/1201 | 24 | 107 | 8384 | 7 | SGPR/LDS | 0 | 187 |
| `grim_tree_attention` | 1200/1201 | 24 | 107 | 8384 | 7 | SGPR/LDS | 0 | 187 |
| `grim_gdn_chunk64_fwd_wmma12_vnorm` | 1201 | 179 | 107 | 57856 | 1 | LDS | 0 | 114 |
| `grim_mmq_q2k_q81_wmma_iu8_m16n64` | 1200 | 256 | 16 | 0 | 5 | VGPR | 92 | 0 |
| `grim_gdn_chunk32_fwd_wmma12_nbatch` | 1201 | 224 | 107 | 27520 | 2 | LDS | 0 | 75 |
| `grim_gdn_chunk64_fwd_wmma12_nbatch` | 1201 | 181 | 107 | 59136 | 1 | LDS | 0 | 73 |
| `grim_mxfp4_gemm_rows_r8` | 1200/1201 | 139 | 107 | 0 | 7 | SGPR | 0 | 67 |
| `grim_gdn_chunk32_fwd_wmma12_cs2` | 1201 | 222 | 107 | 14848 | 4 | LDS | 0 | 65 |
| `grim_gdn_chunk64_fwd_wmma12_cs2` | 1201 | 179 | 107 | 33792 | 1 | LDS | 0 | 65 |
| `grim_gdn_commit_ssm_n` | 1200 | 136 | 105 | 0 | 7 | SGPR | 0 | 64 |
| `grim_gdn_commit_ssm_n` | 1201 | 136 | 105 | 0 | 7 | SGPR | 0 | 64 |
| `grim_gdn_chunk64_fwd_wmma12_vpred` | 1201 | 181 | 107 | 57984 | 1 | LDS | 0 | 63 |
| `grim_gdn_chunk64_fwd_wmma12_inv_nbatch` | 1201 | 183 | 107 | 59136 | 1 | LDS | 0 | 61 |
| `grim_gdn_chunk32_fwd_wmma12_inv_cs2` | 1201 | 214 | 107 | 14848 | 4 | LDS | 0 | 58 |
| `grim_gdn_chunk16_fwd_wmma12_inv_cs2` | 1200/1201 | 243 | 107 | 6912 | 5 | VGPR | 0 | 53 |
| `grim_gdn_chunk64_fwd_wmma12_inv_cs2` | 1201 | 182 | 107 | 33792 | 1 | LDS | 0 | 53 |
| `grim_gdn_chunk32_fwd_wmma12_inv` | 1201 | 216 | 107 | 27008 | 2 | LDS | 0 | 51 |
| `grim_gdn_chunk64_fwd_wmma12_inv` | 1201 | 184 | 107 | 57984 | 1 | LDS | 0 | 51 |
| `grim_gdn_chunk64_fwd_wmma12_vsolve` | 1201 | 181 | 107 | 57984 | 1 | LDS | 0 | 50 |
| `grim_gdn_chunk32_fwd_wmma12` | 1200/1201 | 224 | 107 | 27008 | 2 | LDS | 0 | 41 |
| `grim_gdn_chunk64_fwd_wmma12` | 1200 | 181 | 107 | 57984 | 1 | LDS | 0 | 40 |
| `grim_gdn_chunk64_fwd_wmma12_gvec` | 1201 | 181 | 107 | 57984 | 1 | LDS | 0 | 40 |
| `grim_gdn_chunk16_fwd_wmma12` | 1200/1201 | 195 | 107 | 13056 | 5 | LDS | 0 | 39 |
| `grim_gdn_chunk64_fwd_wmma12_vglobal` | 1201 | 256 | 39 | 59776 | 1 | LDS | 26 | 0 |
| `grim_ice_raven_moe_dispatch_iu4` | 1200 | 192 | 89 | 0 | 8 | VGPR/SGPR | 10 | 0 |
| `grim_ice_raven_moe_dispatch_iu4` | 1201 | 192 | 89 | 0 | 8 | VGPR/SGPR | 10 | 0 |
| `grim_dot4_q4k_q81_gemv` | 1200/1201 | 192 | 29 | 0 | 8 | VGPR | 9 | 0 |

## Attention (93)

_attention decode/prefill/split-K/MLA/KV-quant, flash decode, cross/extend, sage, preshuffled, QK-RoPE, Inkling2 model kernels_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_qkv_attention_wmma_f16` | 1200/1201 | 69 | 43 | 544 | 56832 | 1 | LDS | - |
| `grim_qkv_attention_wmma_f16_v4_bc64` | 1200/1201 | 105 | 74 | 800 | 52224 | 1 | LDS | - |
| `grim_qkv_attention_wmma_inkling2_f16` | 1200/1201 | 168 | 98 | 800 | 52224 | 1 | LDS | - |
| `grim_qkv_attention_wmma_f16_v2` | 1200/1201 | 74 | 61 | 800 | 23040 | 2 | LDS | - |
| `grim_qkv_attention_wmma_f16_v3` | 1200/1201 | 82 | 64 | 800 | 27648 | 2 | LDS | - |
| `grim_qkv_attention_wmma_inkling2_k8v4` | 1200/1201 | 169 | 96 | 800 | 27648 | 2 | LDS | - |
| `grim_qkv_attention_wmma_k8v4_v2` | 1200/1201 | 85 | 73 | 800 | 27648 | 2 | LDS | - |
| `grim_qkv_attention_wmma_q81` | 1200/1201 | 74 | 60 | 800 | 23040 | 2 | LDS | - |
| `grim_qkv_attention_wmma_q81_v2` | 1200/1201 | 83 | 65 | 800 | 27648 | 2 | LDS | - |
| `grim_qkv_attention_wmma_q81_v2_sparse` | 1200/1201 | 187 | 69 | 800 | 27648 | 2 | LDS | - |
| `grim_qkv_attention_tiled` | 1200/1201 | 128 | 62 | 0 | 16768 | 3 | LDS | - |
| `grim_qkv_attention_wmma` | 1200/1201 | 21 | 42 | 0 | 17536 | 3 | LDS | - |
| `grim_qkv_attention` | 1200/1201 | 34 | 51 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev` | 1200/1201 | 48 | 45 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_f16_splitk †` | 1200 | 41 | 54 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_f16_splitk` | 1201 | 41 | 60 | 0 | 8648 | 7 | LDS | - |
| `grim_qkv_attention_dev_i4` | 1200/1201 | 59 | 52 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_i8` | 1200/1201 | 53 | 58 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_q81` | 1200/1201 | 41 | 49 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_q81_splitk` | 1200/1201 | 41 | 46 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_whitecrow` | 1200/1201 | 47 | 44 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_dev_whitecrow_split` | 1200/1201 | 47 | 54 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_f16kv` | 1200/1201 | 34 | 53 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_i4kv` | 1200/1201 | 46 | 54 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_i8kv` | 1200/1201 | 37 | 54 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_ixkv` | 1200/1201 | 59 | 56 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_paged` | 1200/1201 | 24 | 107 | 0 | 8384 | 7 | SGPR/LDS | v0/s187 |
| `grim_qkv_attention_paged_quant` | 1200/1201 | 55 | 76 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_paged_quant_split` | 1200/1201 | 55 | 85 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_q81kv` | 1200/1201 | 48 | 34 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_q81kv_v2_coop` | 1200/1201 | 41 | 36 | 0 | 8384 | 7 | LDS | - |
| `grim_qkv_attention_whitecrow` | 1200/1201 | 47 | 46 | 0 | 8384 | 7 | LDS | - |
| `grim_tree_attention` | 1200/1201 | 24 | 107 | 0 | 8384 | 7 | SGPR/LDS | v0/s187 |
| `grim_qkv_attention_inkling2_splitk_k8v4` | 1200/1201 | 27 | 91 | 0 | 32 | 8 | SGPR | - |
| `grim_qkv_attention_inkling2_decode_f16` | 1200/1201 | 24 | 87 | 0 | 32 | 9 | SGPR | - |
| `grim_qkv_attention_dev_f16_gqa_splitk` | 1200/1201 | 99 | 36 | 0 | 4096 | 12 | VGPR | - |
| `grim_qkv_attention_dev_q81_gqa_splitk` | 1200/1201 | 108 | 31 | 0 | 2304 | 12 | VGPR | - |
| `grim_qk_norm_rope` | 1200/1201 | 22 | 58 | 0 | 0 | 13 | SGPR | - |
| `grim_fp32_mm_splitk_lds` | 1200/1201 | 40 | 31 | 0 | 4096 | 16 | LDS | - |
| `grim_inkling2_attn_f32` | 1200/1201 | 11 | 49 | 0 | 8 | 16 | SGPR | - |
| `grim_qkv_attention_dev_k6v4_gqa_splitk_hd128` | 1200/1201 | 89 | 42 | 0 | 0 | 16 | VGPR | - |
| `grim_qkv_attention_dev_k6v4_gqa_splitk_hd256` | 1200/1201 | 89 | 41 | 0 | 0 | 16 | VGPR | - |
| `grim_qkv_attention_dev_k6v4_gqa_splitk_hd64` | 1200/1201 | 89 | 42 | 0 | 0 | 16 | VGPR | - |
| `grim_qkv_attention_dev_k8v4_gqa_splitk` | 1200/1201 | 88 | 38 | 0 | 0 | 16 | VGPR | - |
| `grim_qkv_attention_dev_k8v4_gqa_splitk_sparse` | 1200/1201 | 88 | 42 | 0 | 2304 | 16 | VGPR | - |
| `grim_inkling2_attn_f32_devlen` | 1200/1201 | 12 | 45 | 0 | 8 | 17 | SGPR | - |
| `grim_inkling2_block_attn` | 1200/1201 | 20 | 45 | 0 | 288 | 17 | SGPR | - |
| `grim_qkv_attention_dev_whitecrow_merge` | 1200/1201 | 30 | 40 | 0 | 0 | 20 | SGPR | - |
| `grim_flash_decode_stage1_mrows` | 1200/1201 | 17 | 38 | 0 | 0 | 21 | SGPR | - |
| `grim_inkling2_sconv_dynamic` | 1200/1201 | 28 | 38 | 0 | 0 | 21 | SGPR | - |
| `grim_mla_absorbed_decode` | 1200/1201 | 33 | 36 | 0 | 2048 | 22 | SGPR | - |
| `grim_flash_decode_stage2_mrows` | 1200/1201 | 9 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_qk_rope_append_kv` | 1200/1201 | 32 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_preshuffled_paged_attention` | 1200/1201 | 11 | 33 | 0 | 0 | 24 | SGPR | - |
| `grim_flash_decode_stage1` | 1200/1201 | 17 | 31 | 0 | 0 | 25 | SGPR | - |
| `grim_mla_absorbed_indexed_decode` | 1200/1201 | 30 | 32 | 0 | 0 | 25 | SGPR | - |
| `grim_qkv_attention_splitk_combine` | 1200/1201 | 9 | 32 | 0 | 0 | 25 | SGPR | - |
| `grim_inkling2_sconv_static` | 1200/1201 | 21 | 30 | 0 | 0 | 26 | SGPR | - |
| `grim_qkv_attention_paged_merge` | 1200/1201 | 10 | 30 | 0 | 0 | 26 | SGPR | - |
| `grim_extend_attention_chunk` | 1200/1201 | 7 | 29 | 0 | 0 | 27 | SGPR | - |
| `grim_flash_decode_stage2` | 1200/1201 | 7 | 28 | 0 | 0 | 28 | SGPR | - |
| `grim_inkling2_moe_swiglu_softcap` | 1200/1201 | 13 | 28 | 0 | 0 | 28 | SGPR | - |
| `grim_cross_attention` | 1200/1201 | 23 | 27 | 0 | 0 | 29 | SGPR | - |
| `grim_mla_absorbed_prefill` | 1200/1201 | 27 | 27 | 0 | 0 | 29 | SGPR | - |
| `blend_kv_rope_transform_kernel` | 1200/1201 | 21 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_qkv_attention_k6v4_decode_v2` | 1200/1201 | 29 | 26 | 0 | 32 | 30 | SGPR | - |
| `grim_sage_attention` | 1200/1201 | 13 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_inkling2_logit_softcap` | 1200/1201 | 13 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_inkling2_moe_scatter_add` | 1200/1201 | 13 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_inkling2_sigmoid_topk_router` | 1200/1201 | 46 | 20 | 0 | 2048 | 32 | VGPR/LDS | - |
| `grim_mla_q_kv_norm_split` | 1200/1201 | 11 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_qkv_attention_inkling2_splitk_reduce` | 1200/1201 | 9 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_qkv_attention_k8v4_decode_v2` | 1200/1201 | 25 | 24 | 0 | 32 | 32 | VGPR | - |
| `grim_inkling2_concat_2d` | 1200/1201 | 13 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_inkling2_moe_gather` | 1200/1201 | 13 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_inkling2_rel_proj` | 1200/1201 | 13 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_qkv_attention_k8v4_decode` | 1200/1201 | 19 | 24 | 0 | 1024 | 33 | SGPR | - |
| `grim_qk_rope_dev_base` | 1200/1201 | 24 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_qk_rope_wide_dev_base` | 1200/1201 | 20 | 22 | 0 | 32 | 36 | SGPR | - |
| `grim_merge_attn_states` | 1200/1201 | 9 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_inkling2_l2_clip` | 1200/1201 | 8 | 20 | 0 | 512 | 40 | SGPR | - |
| `grim_inkling2_moe_swiglu_softcap_q8_1` | 1200/1201 | 13 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_inkling2_rel_proj_reduce` | 1200/1201 | 9 | 20 | 0 | 16 | 40 | SGPR | - |
| `grim_inkling2_rmsnorm` | 1200/1201 | 11 | 20 | 0 | 32 | 40 | SGPR | - |
| `grim_reshape_and_cache_preshuffled` | 1200/1201 | 7 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_sparse_index_score` | 1200/1201 | 8 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_inkling2_msg_gate_combine` | 1200/1201 | 10 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_inkling2_add_inplace` | 1200/1201 | 4 | 7 | 0 | 0 | 64 | VGPR | - |
| `grim_inkling2_gated_sigmoid_mul` | 1200/1201 | 9 | 7 | 0 | 0 | 64 | VGPR | - |
| `grim_split_k_reduction` | 1200/1201 | 5 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_split_k_reduction_bf16` | 1200/1201 | 6 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_split_k_reduction_f32` | 1200/1201 | 6 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_splitk_state †` | 1200 | 3 | 8 | 0 | 0 | 64 | VGPR | - |

## GDN / GLA / recurrent (61)

_chunked GDN prefill (CH=16/32/64 arms), GLA state update, KDA / gated-delta-rule, selective scan_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_gdn_chunk64_fwd_wmma12 †` | 1200 | 181 | 107 | 272 | 57984 | 1 | LDS | v0/s40 |
| `grim_gdn_chunk64_fwd_wmma12 †` | 1201 | 189 | 108 | 272 | 57984 | 1 | LDS | v8/s397 |
| `grim_gdn_chunk64_fwd_wmma12_cs2 †` | 1201 | 179 | 107 | 272 | 33792 | 1 | LDS | v0/s65 |
| `grim_gdn_chunk64_fwd_wmma12_glds` | 1201 | 213 | 47 | 272 | 62080 | 1 | LDS | - |
| `grim_gdn_chunk64_fwd_wmma12_gprefetch` | 1201 | 213 | 48 | 272 | 62080 | 1 | LDS | - |
| `grim_gdn_chunk64_fwd_wmma12_gvec` | 1201 | 181 | 107 | 272 | 57984 | 1 | LDS | v0/s40 |
| `grim_gdn_chunk64_fwd_wmma12_inv` | 1201 | 184 | 107 | 272 | 57984 | 1 | LDS | v0/s51 |
| `grim_gdn_chunk64_fwd_wmma12_inv_cs2` | 1201 | 182 | 107 | 272 | 33792 | 1 | LDS | v0/s53 |
| `grim_gdn_chunk64_fwd_wmma12_inv_nbatch` | 1201 | 183 | 107 | 272 | 59136 | 1 | LDS | v0/s61 |
| `grim_gdn_chunk64_fwd_wmma12_nbatch` | 1201 | 181 | 107 | 272 | 59136 | 1 | LDS | v0/s73 |
| `grim_gdn_chunk64_fwd_wmma12_vcarry` | 1201 | 179 | 83 | 272 | 57984 | 1 | LDS | - |
| `grim_gdn_chunk64_fwd_wmma12_vglobal` | 1201 | 256 | 39 | 368 | 59776 | 1 | LDS | v26/s0 |
| `grim_gdn_chunk64_fwd_wmma12_vnorm` | 1201 | 179 | 107 | 272 | 57856 | 1 | LDS | v0/s114 |
| `grim_gdn_chunk64_fwd_wmma12_vpred` | 1201 | 181 | 107 | 272 | 57984 | 1 | LDS | v0/s63 |
| `grim_gdn_chunk64_fwd_wmma12_vsolve` | 1201 | 181 | 107 | 272 | 57984 | 1 | LDS | v0/s50 |
| `grim_gdn_chunk64_kkt †` | 1200 | 37 | 37 | 0 | 50176 | 1 | LDS | - |
| `grim_gdn_chunk64_kkt †` | 1201 | 37 | 37 | 0 | 50176 | 1 | LDS | - |
| `grim_gdn_chunk64_kkt_wmma12` | 1200/1201 | 94 | 34 | 0 | 33408 | 1 | LDS | - |
| `grim_kda_gated_delta_rule_scan_v4_wy32` | 1200/1201 | 192 | 84 | 1008 | 61824 | 1 | LDS | v250/s0 |
| `grim_gdn_chunk32_fwd_wmma12` | 1200/1201 | 224 | 107 | 0 | 27008 | 2 | LDS | v0/s41 |
| `grim_gdn_chunk32_fwd_wmma12_inv` | 1201 | 216 | 107 | 0 | 27008 | 2 | LDS | v0/s51 |
| `grim_gdn_chunk32_fwd_wmma12_nbatch` | 1201 | 224 | 107 | 0 | 27520 | 2 | LDS | v0/s75 |
| `grim_gdn_chunk64_inv_t †` | 1201 | 28 | 14 | 0 | 32768 | 2 | LDS | - |
| `grim_gdn_chunk32_kkt_wmma12` | 1200/1201 | 85 | 34 | 0 | 16768 | 3 | LDS | - |
| `grim_gdn_chunk32_fwd_wmma12_cs2 †` | 1201 | 222 | 107 | 0 | 14848 | 4 | LDS | v0/s65 |
| `grim_gdn_chunk32_fwd_wmma12_inv_cs2` | 1201 | 214 | 107 | 0 | 14848 | 4 | LDS | v0/s58 |
| `grim_gdn_chunk16_fwd_wmma12` | 1200/1201 | 195 | 107 | 0 | 13056 | 5 | LDS | v0/s39 |
| `grim_gdn_chunk16_fwd_wmma12_inv_cs2` | 1200/1201 | 243 | 107 | 0 | 6912 | 5 | VGPR | v0/s53 |
| `grim_kda_gated_delta_rule_scan_v2` | 1200/1201 | 50 | 71 | 0 | 12416 | 5 | LDS | - |
| `grim_gdn_chunk16_kkt_wmma12` | 1200/1201 | 62 | 34 | 0 | 8448 | 7 | LDS | - |
| `grim_gdn_commit_ssm_n †` | 1200 | 136 | 105 | 528 | 0 | 7 | SGPR | v0/s64 |
| `grim_gdn_commit_ssm_n †` | 1201 | 136 | 105 | 528 | 0 | 7 | SGPR | v0/s64 |
| `grim_gdn_chunk32_inv_t` | 1201 | 28 | 14 | 0 | 8192 | 8 | LDS | - |
| `grim_kda_step_window` | 1200/1201 | 94 | 80 | 0 | 0 | 10 | SGPR | - |
| `grim_gla_state_update_output` | 1200/1201 | 27 | 70 | 0 | 1280 | 11 | SGPR | - |
| `grim_kda_fused_step` | 1200/1201 | 84 | 67 | 0 | 0 | 11 | SGPR | - |
| `grim_gdn_chunk64_fwd` | 1200/1201 | 34 | 66 | 1040 | 640 | 12 | SGPR | - |
| `grim_kda_step_window_v2` | 1200/1201 | 84 | 62 | 0 | 32 | 12 | SGPR | - |
| `grim_gla_persistent_megakernel` | 1200/1201 | 61 | 56 | 0 | 4144 | 14 | SGPR | - |
| `grim_kda_gated_delta_rule_batched` | 1200/1201 | 74 | 36 | 0 | 0 | 16 | VGPR | - |
| `grim_kda_gated_delta_rule_norm_gate` | 1200/1201 | 81 | 44 | 0 | 2116 | 16 | VGPR | - |
| `grim_kda_step_window_raw` | 1200/1201 | 93 | 39 | 0 | 0 | 16 | VGPR | - |
| `grim_kda_gated_delta_rule_scan_v3_reg128` | 1200/1201 | 49 | 45 | 528 | 1152 | 17 | SGPR | - |
| `grim_kda_gated_delta_rule_scan` | 1200/1201 | 40 | 42 | 0 | 0 | 19 | SGPR | - |
| `grim_gdn_perm_f32` | 1200/1201 | 13 | 27 | 0 | 0 | 29 | SGPR | - |
| `grim_gdn_state_update_d128_f32` | 1200/1201 | 10 | 27 | 0 | 0 | 29 | SGPR | - |
| `grim_rwkv_time_mix` | 1200/1201 | 12 | 27 | 0 | 0 | 29 | SGPR | - |
| `grim_gdn_chunk16_inv_t` | 1200/1201 | 29 | 14 | 0 | 2048 | 32 | VGPR/LDS | - |
| `grim_kda_head_norm_gate` | 1200/1201 | 38 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_selective_scan` | 1200/1201 | 19 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_selective_scan_headed` | 1200/1201 | 13 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_gdn_chunk16_norm_epi` | 1200/1201 | 9 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_gdn_chunk32_norm_epi` | 1201 | 9 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_gdn_chunk64_norm_epi` | 1201 | 9 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_gdn_chunk16_prep_cumsum` | 1200/1201 | 17 | 20 | 0 | 64 | 40 | SGPR | - |
| `grim_gdn_chunk32_prep_cumsum` | 1200/1201 | 17 | 20 | 0 | 128 | 40 | SGPR | - |
| `grim_gdn_chunk64_prep_cumsum` | 1200/1201 | 17 | 20 | 0 | 256 | 40 | SGPR | - |
| `grim_kda_gated_delta_rule_step` | 1200/1201 | 10 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_selective_scan_backward` | 1200/1201 | 16 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_gdn_commit_conv_n` | 1200/1201 | 16 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_rwkv_channel_mix` | 1200/1201 | 13 | 16 | 0 | 0 | 50 | SGPR | - |

## MoE / Charon / Raven (51)

_Charon / WhiteRaven / WhiteCrow / ForestRaven / IceRaven / GreyRaven / GreyRook dispatch and grouped MoE GEMVs, routing_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_grey_rook_moe_dispatch †` | 1200 | 192 | 58 | 0 | 0 | 8 | VGPR | - |
| `grim_grey_rook_moe_dispatch †` | 1201 | 192 | 58 | 0 | 0 | 8 | VGPR | - |
| `grim_ice_raven_moe_dispatch †` | 1200 | 136 | 100 | 0 | 0 | 8 | SGPR | - |
| `grim_ice_raven_moe_dispatch †` | 1201 | 136 | 100 | 0 | 0 | 8 | SGPR | - |
| `grim_ice_raven_moe_dispatch_iu4 †` | 1200 | 192 | 89 | 44 | 0 | 8 | VGPR/SGPR | v10/s0 |
| `grim_ice_raven_moe_dispatch_iu4 †` | 1201 | 192 | 89 | 44 | 0 | 8 | VGPR/SGPR | v10/s0 |
| `grim_ice_raven_moe_dispatch_v2 †` | 1200 | 136 | 99 | 0 | 0 | 8 | SGPR | - |
| `grim_ice_raven_moe_dispatch_v2 †` | 1201 | 136 | 99 | 0 | 0 | 8 | SGPR | - |
| `grim_moe_fused_dispatch_whitecrow †` | 1200 | 37 | 81 | 0 | 0 | 9 | SGPR | - |
| `grim_moe_fused_dispatch_whitecrow` | 1201 | 37 | 81 | 0 | 0 | 9 | SGPR | - |
| `grim_moe_mega_kernel` | 1200/1201 | 15 | 82 | 0 | 8 | 9 | SGPR | - |
| `grim_moe_fused_grouped_awq` | 1200/1201 | 43 | 78 | 0 | 0 | 10 | SGPR | - |
| `grim_moe_fused_grouped_iqk` | 1200/1201 | 46 | 76 | 528 | 0 | 10 | SGPR | - |
| `grim_moe_fused_grouped_q4k_dot4` | 1200/1201 | 135 | 54 | 0 | 0 | 10 | VGPR | - |
| `grim_moe_fused_grouped_q80_dot4` | 1200/1201 | 127 | 50 | 0 | 0 | 10 | VGPR | - |
| `grim_moe_fused_grouped_w8a8_int8_dot4` | 1200/1201 | 133 | 66 | 0 | 0 | 10 | VGPR | - |
| `grim_moe_fused_dispatch_w8a8_int8_dot4` | 1200/1201 | 107 | 45 | 0 | 0 | 12 | VGPR | - |
| `grim_moe_fused_dispatch_whiteraven` | 1200/1201 | 112 | 36 | 0 | 0 | 12 | VGPR | - |
| `grim_moe_fused_grouped_fp8` | 1200/1201 | 31 | 58 | 0 | 0 | 13 | SGPR | - |
| `grim_moe_fused_grouped_mxfp4` | 1200/1201 | 33 | 54 | 0 | 0 | 14 | SGPR | - |
| `grim_moe_fused_grouped_mxfp8` | 1200/1201 | 31 | 55 | 0 | 0 | 14 | SGPR | - |
| `grim_moe_fused_dispatch_awq` | 1200/1201 | 40 | 52 | 0 | 0 | 15 | SGPR | - |
| `grim_moe_fused_dispatch_kq_native` | 1200/1201 | 65 | 52 | 0 | 0 | 15 | SGPR | - |
| `grim_moe_fused_grouped_w8a8_int8` | 1200/1201 | 33 | 52 | 0 | 0 | 15 | SGPR | - |
| `grim_moe_fused_dispatch_forest_raven` | 1200/1201 | 93 | 39 | 0 | 0 | 16 | VGPR | - |
| `grim_moe_fused_grouped` | 1200/1201 | 24 | 50 | 0 | 0 | 16 | SGPR | - |
| `grim_moe_fused_grouped_w8a8_fp8` | 1200/1201 | 30 | 50 | 0 | 0 | 16 | SGPR | - |
| `grim_moe_fused_grouped_wmma` | 1200/1201 | 44 | 50 | 16400 | 0 | 16 | SGPR | - |
| `grim_moe_fused_grouped_q80` | 1200/1201 | 28 | 45 | 0 | 0 | 17 | SGPR | - |
| `grim_moe_route_topk †` | 1200 | 33 | 47 | 528 | 1608 | 17 | SGPR | - |
| `grim_moe_route_topk` | 1201 | 32 | 47 | 528 | 1608 | 17 | SGPR | - |
| `grim_moe_fused_grouped_gelu` | 1200/1201 | 18 | 44 | 0 | 0 | 18 | SGPR | - |
| `grim_moe_fused_dispatch_ab` | 1200/1201 | 24 | 39 | 0 | 0 | 20 | SGPR | - |
| `grim_moe_fused_dispatch_abc` | 1200/1201 | 72 | 40 | 0 | 0 | 20 | SGPR | - |
| `grim_rope_append_whitecrow_k` | 1200/1201 | 18 | 40 | 0 | 1088 | 20 | SGPR | - |
| `grim_moe_fused_dispatch_normal_ca` | 1200/1201 | 21 | 33 | 0 | 2052 | 24 | SGPR | - |
| `grim_moe_fused_dispatch_cta` | 1200/1201 | 13 | 30 | 0 | 2052 | 26 | SGPR | - |
| `grim_moe_fused_dispatch_mxfp4` | 1200/1201 | 27 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_moe_fused_dispatch_w8a8_fp8` | 1200/1201 | 24 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_moe_fused_dispatch_w8a8_int8` | 1200/1201 | 26 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_moe_fused_dispatch` | 1200/1201 | 19 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_lora_expand_dispatched` | 1200/1201 | 6 | 19 | 0 | 0 | 42 | SGPR | - |
| `grim_moe_scatter_rows_idx` | 1200/1201 | 5 | 19 | 0 | 0 | 42 | SGPR | - |
| `grim_lora_shrink_dispatched` | 1200/1201 | 7 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_moe_gather_rows_ids` | 1200/1201 | 5 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_short_conv1d_forestraven_step` | 1200/1201 | 15 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_moe_gather_rows` | 1200/1201 | 5 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_moe_token_reduce` | 1200/1201 | 7 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_grey_probe` | 1200/1201 | 15 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_moe_pairs_reduce` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_moe_rows_reduce_w` | 1200/1201 | 6 | 12 | 0 | 0 | 64 | VGPR | - |

## Quant GEMV / GEMM / MMQ / WMMA (629)

Grouped by weight format; each group is sorted by waves/SIMD.

### Q4_K (42)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_q4k_wmma_128x128` | 1201 | 139 | 24 | 0 | 22528 | 2 | LDS | - |
| `grim_wmma_big128_q4k` | 1200/1201 | 83 | 23 | 0 | 30720 | 2 | LDS | - |
| `grim_wmma_big64x128_q4k` | 1200/1201 | 87 | 26 | 0 | 30720 | 2 | LDS | - |
| `grim_fused_dequant_gemm_q4k_tiled` | 1200/1201 | 32 | 19 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q4k_q81_m16n64` | 1200/1201 | 213 | 18 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q4k_wmma_64x128` | 1201 | 94 | 24 | 0 | 16896 | 3 | LDS | - |
| `grim_wmma_big_q4k` | 1200/1201 | 87 | 26 | 0 | 20480 | 3 | LDS | - |
| `grim_wmma_w4a8_q4k_q81_pingpong_gfx12` | 1200/1201 | 95 | 21 | 0 | 15360 | 4 | LDS | - |
| `grim_mmq_q4k_wmma_64x64` | 1201 | 108 | 24 | 0 | 11264 | 5 | LDS | - |
| `grim_dot4_q4k_q81_moe_ptrs` | 1200/1201 | 236 | 30 | 0 | 0 | 6 | VGPR | - |
| `grim_mmq_q4k_q81_wmma_iu8_m16n64` | 1200/1201 | 214 | 16 | 0 | 0 | 7 | VGPR | - |
| `grim_mmq_q4k_wmma_32x64` | 1201 | 85 | 24 | 0 | 8448 | 7 | LDS | - |
| `grim_dot4_q4k_q81_gemv` | 1200/1201 | 192 | 29 | 28 | 0 | 8 | VGPR | v9/s0 |
| `grim_dot4_q4k_q81_gemv_ref` | 1200/1201 | 186 | 29 | 0 | 0 | 8 | VGPR | - |
| `grim_wmma_fused_dequant_q4k` | 1200/1201 | 72 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_wmma_fused_dequant_q4k_fp16` | 1200/1201 | 72 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_mmq_q4k_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_dot4_q4k_q81_gemv_rows_hv8` | 1200/1201 | 118 | 51 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_rows_r4` | 1200/1201 | 105 | 46 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_sub_v3_prefetch` | 1200/1201 | 117 | 38 | 0 | 0 | 12 | VGPR | - |
| `grim_synth_g1_q4k_gemv` | 1200/1201 | 106 | 62 | 0 | 1024 | 12 | VGPR/SGPR | - |
| `grim_dot4_q4k_q81_gemv_dmmv` | 1200/1201 | 73 | 26 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_fast` | 1200/1201 | 83 | 32 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_rows_hv2` | 1200/1201 | 94 | 30 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_rows_hv4` | 1200/1201 | 92 | 39 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_rows_r2` | 1200/1201 | 77 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_sub` | 1200/1201 | 51 | 30 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_sub_v2` | 1200/1201 | 72 | 34 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q4k_q81_moe_grouped` | 1200/1201 | 62 | 29 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_gemm_q4k` | 1200/1201 | 70 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_synth_g2_q4k_gemv_dpp` | 1200/1201 | 30 | 32 | 0 | 128 | 25 | SGPR | - |
| `grim_dot4_q4k_q81_gemv_2row_u4` | 1200/1201 | 47 | 17 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_4row_u4` | 1200/1201 | 35 | 18 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_4row_u4_multi` | 1200/1201 | 40 | 17 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_gemm_q4k_ksplit` | 1200/1201 | 46 | 25 | 0 | 2048 | 32 | VGPR/SGPR/LDS | - |
| `grim_mmq_q4k_gemv` | 1201 | 33 | 23 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_q4k_q81_gemv_4wave_1row` | 1200/1201 | 24 | 22 | 0 | 16 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_q4k` | 1200/1201 | 18 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_dequant_q4k_f16` | 1200/1201 | 7 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_embedding_q4k_gather` | 1200/1201 | 12 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_dequant_q4k` | 1200/1201 | 19 | 7 | 0 | 0 | 64 | VGPR | - |
| `grim_embedding_q4k` | 1200/1201 | 13 | 8 | 0 | 0 | 64 | VGPR | - |

### Q5_K (26)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_q5k_wmma_128x128` | 1201 | 139 | 25 | 0 | 22528 | 2 | LDS | - |
| `grim_wmma_big128_q5k` | 1200/1201 | 83 | 23 | 0 | 30720 | 2 | LDS | - |
| `grim_wmma_big64x128_q5k` | 1200/1201 | 87 | 26 | 0 | 30720 | 2 | LDS | - |
| `grim_fused_dequant_gemm_q5k_backward_tiled` | 1200/1201 | 32 | 20 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_q5k_tiled` | 1200/1201 | 33 | 18 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q5k_wmma_64x128` | 1201 | 94 | 25 | 0 | 16896 | 3 | LDS | - |
| `grim_wmma_big_q5k` | 1200/1201 | 87 | 26 | 0 | 20480 | 3 | LDS | - |
| `grim_mmq_q5k_wmma_64x64` | 1201 | 108 | 25 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_q5k_q81_wmma_iu8_m16n64` | 1200/1201 | 223 | 16 | 0 | 0 | 6 | VGPR | - |
| `grim_mmq_q5k_wmma_32x64` | 1201 | 86 | 25 | 0 | 8448 | 7 | LDS | - |
| `grim_dot4_q5k_q81_gemv_sub_v3_prefetch` | 1200/1201 | 165 | 38 | 0 | 0 | 9 | VGPR | - |
| `grim_wmma_fused_dequant_q5k` | 1200/1201 | 90 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_wmma_fused_dequant_q5k_fp16` | 1200/1201 | 90 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_dot4_q5k_q81_gemv_rows_r4` | 1200/1201 | 125 | 46 | 0 | 0 | 10 | VGPR | - |
| `grim_mmq_q5k_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_dot4_q5k_q81_gemv_rows_r2` | 1200/1201 | 97 | 40 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_q5k_q81_gemv_sub_v2` | 1200/1201 | 105 | 34 | 0 | 0 | 12 | VGPR | - |
| `grim_fused_dequant_gemm_q5k` | 1200/1201 | 88 | 22 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q5k_q81_gemv_sub` | 1200/1201 | 58 | 30 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q5k_q81_moe_grouped` | 1200/1201 | 69 | 28 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q5k_q81_gemv_4row_u4` | 1200/1201 | 46 | 18 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_q5k_q81_gemv_4row_u4_multi` | 1200/1201 | 45 | 17 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_q5k_q81_gemv_4wave_1row` | 1200/1201 | 27 | 22 | 0 | 16 | 32 | VGPR | - |
| `grim_mmq_q5k_gemv` | 1201 | 44 | 24 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_backward_gemm_q5k` | 1200/1201 | 22 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_dequant_q5k_f16` | 1200/1201 | 8 | 14 | 0 | 0 | 57 | SGPR | - |

### Q6_K (39)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_wmma_big128_q6k` | 1200/1201 | 86 | 24 | 0 | 30720 | 2 | LDS | - |
| `grim_wmma_big64x128_q6k` | 1200/1201 | 88 | 26 | 0 | 30720 | 2 | LDS | - |
| `grim_fused_dequant_gemm_q6k_backward_tiled` | 1200/1201 | 32 | 20 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_q6k_tiled` | 1200/1201 | 33 | 16 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q6k_wmma_128x128` | 1201 | 141 | 25 | 0 | 21504 | 3 | LDS | - |
| `grim_wmma_big_q6k` | 1200/1201 | 88 | 27 | 0 | 20480 | 3 | LDS | - |
| `grim_mmq_q6k_wmma_64x128` | 1201 | 101 | 25 | 0 | 16384 | 4 | LDS | - |
| `grim_mmq_q6k_q81_wmma_iu8_m16n64` | 1200/1201 | 220 | 16 | 0 | 0 | 6 | VGPR | - |
| `grim_mmq_q6k_wmma_64x64` | 1201 | 102 | 25 | 0 | 10752 | 6 | LDS | - |
| `grim_dot4_q6k_f32act_gemv_r2` | 1200/1201 | 175 | 42 | 0 | 0 | 8 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_ref` | 1200/1201 | 192 | 29 | 884 | 0 | 8 | VGPR | v1042/s0 |
| `grim_mmq_q6k_wmma_32x64` | 1201 | 78 | 25 | 0 | 8192 | 8 | LDS | - |
| `grim_wmma_fused_dequant_q6k` | 1200/1201 | 71 | 21 | 0 | 6656 | 9 | LDS | - |
| `grim_wmma_fused_dequant_q6k_fp16` | 1200/1201 | 71 | 21 | 0 | 6656 | 9 | LDS | - |
| `grim_dot4_q6k_f32act_gemv` | 1200/1201 | 127 | 38 | 0 | 0 | 10 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_rows_r4` | 1200/1201 | 142 | 48 | 0 | 2048 | 10 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_sub_v3_prefetch` | 1200/1201 | 127 | 39 | 0 | 0 | 10 | VGPR | - |
| `grim_mmq_q6k_dp4a_64x64` | 1201 | 138 | 22 | 0 | 5376 | 10 | VGPR | - |
| `grim_dot4_q6k_f32act_gemv_r4` | 1200/1201 | 108 | 48 | 0 | 2048 | 12 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_rows_r4_v4` | 1200/1201 | 101 | 38 | 0 | 2048 | 12 | VGPR | - |
| `grim_dot4_q6k_f32act_gemv_4row_multi` | 1200/1201 | 88 | 17 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q6k_f32act_gemv_v2` | 1200/1201 | 82 | 28 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q6k_q81_gemv` | 1200/1201 | 95 | 37 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_rows_r2` | 1200/1201 | 92 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_sub_v2` | 1200/1201 | 79 | 37 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_rows_r2_v4` | 1200/1201 | 64 | 25 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_sub_v4` | 1200/1201 | 51 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q6k_q81_moe_grouped` | 1200/1201 | 49 | 32 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_gemm_q6k` | 1200/1201 | 72 | 29 | 0 | 0 | 21 | VGPR | - |
| `grim_mmq_q6k_gemv` | 1201 | 49 | 24 | 0 | 0 | 21 | VGPR | - |
| `grim_q6k_head_bounds` | 1200/1201 | 57 | 19 | 0 | 0 | 21 | VGPR | - |
| `grim_q6k_head_shared_argmax` | 1200/1201 | 49 | 22 | 0 | 256 | 21 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_sub` | 1200/1201 | 47 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_dot4_q6k_q81_gemv_4row_u4` | 1200/1201 | 48 | 17 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_q6k_q81_gemv_4row_u4_multi` | 1200/1201 | 47 | 17 | 0 | 0 | 32 | VGPR | - |
| `grim_q6k_head_proxy` | 1200/1201 | 41 | 18 | 0 | 0 | 32 | VGPR | - |
| `grim_q6k_rerank_candidates` | 1200/1201 | 43 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_backward_gemm_q6k` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_embedding_q6k_gather` | 1200/1201 | 13 | 13 | 0 | 0 | 61 | SGPR | - |

### Q2_K (20)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_q2k_wmma_128x128` | 1201 | 165 | 26 | 0 | 25600 | 2 | LDS | - |
| `grim_fused_dequant_gemm_q2k_backward_tiled` | 1200/1201 | 43 | 34 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_q2k_tiled` | 1200/1201 | 37 | 16 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q2k_wmma_64x128` | 1201 | 117 | 26 | 0 | 19456 | 3 | LDS | - |
| `grim_mmq_q2k_q81_wmma_iu8_m16n64` | 1200 | 256 | 16 | 372 | 0 | 5 | VGPR | v92/s0 |
| `grim_mmq_q2k_wmma_64x64` | 1201 | 118 | 26 | 0 | 12800 | 5 | LDS | - |
| `grim_mmq_q2k_wmma_32x64` | 1201 | 92 | 26 | 0 | 9728 | 6 | LDS | - |
| `grim_wmma_fused_dequant_q2k` | 1200/1201 | 70 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_wmma_fused_dequant_q2k_fp16` | 1200/1201 | 70 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_mmq_q2k_dp4a_64x64` | 1201 | 139 | 22 | 0 | 6400 | 10 | VGPR/LDS | - |
| `grim_dot4_q2k_q81_gemv_sub_v6_vec_col8` | 1200/1201 | 81 | 53 | 0 | 0 | 15 | SGPR | - |
| `grim_dot4_q2k_q81_gemv_fast` | 1200/1201 | 75 | 31 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q2k_q81_gemv_rows_r2` | 1200/1201 | 74 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q2k_q81_gemv_sub` | 1200/1201 | 51 | 32 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q2k_q81_gemv_sub_v2` | 1200/1201 | 54 | 37 | 0 | 0 | 21 | VGPR/SGPR | - |
| `grim_dot4_q2k_q81_gemv` | 1200/1201 | 44 | 31 | 0 | 0 | 25 | SGPR | - |
| `grim_mmq_q2k_gemv` | 1201 | 33 | 23 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_gemm_q2k` | 1200/1201 | 14 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_q2k_grouped` | 1200/1201 | 19 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_q2k` | 1200/1201 | 19 | 21 | 0 | 0 | 38 | SGPR | - |

### Q3_K (24)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_fused_dequant_gemm_q3k_backward_tiled` | 1200/1201 | 59 | 34 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_q3k_tiled` | 1200/1201 | 37 | 16 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q3k_wmma_128x128` | 1201 | 131 | 31 | 0 | 21504 | 3 | LDS | - |
| `grim_mmq_q3k_wmma_64x128` | 1201 | 85 | 31 | 0 | 16384 | 4 | LDS | - |
| `grim_mmq_q3k_wmma_64x64` | 1201 | 102 | 31 | 0 | 10752 | 6 | LDS | - |
| `grim_mmq_q3k_q81_wmma_iu8_m16n64` | 1200/1201 | 210 | 16 | 0 | 0 | 7 | VGPR | - |
| `grim_mmq_q3k_wmma_32x64` | 1201 | 78 | 31 | 0 | 8192 | 8 | LDS | - |
| `grim_dot4_q3k_q81_gemv` | 1200/1201 | 153 | 32 | 0 | 0 | 9 | VGPR | - |
| `grim_wmma_fused_dequant_q3k` | 1200/1201 | 81 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_wmma_fused_dequant_q3k_fp16` | 1200/1201 | 81 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_mmq_q3k_dp4a_64x64` | 1201 | 138 | 27 | 0 | 5376 | 10 | VGPR | - |
| `grim_dot4_q3k_q81_gemv_fast` | 1200/1201 | 119 | 32 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_q3k_q81_gemv_rows_r4_vec` | 1200/1201 | 114 | 45 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_q3k_q81_gemv_rows_r2_vec` | 1200/1201 | 88 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q3k_q81_gemv_sub_v2` | 1200/1201 | 79 | 37 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q3k_q81_gemv_sub_v4_vec` | 1200/1201 | 79 | 37 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q3k_q81_moe_grouped` | 1200/1201 | 84 | 41 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q3k_q81_gemv_sub` | 1200/1201 | 68 | 30 | 0 | 0 | 21 | VGPR | - |
| `grim_mmq_q3k_gemv` | 1201 | 50 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_gemm_q3k` | 1200/1201 | 18 | 29 | 0 | 0 | 27 | SGPR | - |
| `grim_fused_dequant_backward_gemm_q3k` | 1200/1201 | 25 | 21 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_gemm_q3k_grouped` | 1200/1201 | 20 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_dequant_q3k_f16` | 1200/1201 | 10 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_embedding_q3k_gather` | 1200/1201 | 16 | 13 | 0 | 0 | 61 | SGPR | - |

### Q4_0 / Q4_1 / Q5_0 / Q5_1 / GSQ-RCO (30)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_gsq_rco_3p5_wmma_128x128` | 1201 | 139 | 23 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_q4_0_wmma_128x128` | 1201 | 137 | 22 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_q4_1_wmma_128x128` | 1201 | 137 | 22 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_q5_0_wmma_128x128` | 1201 | 165 | 22 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_q5_1_wmma_128x128` | 1201 | 165 | 22 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_gsq_rco_3p5_wmma_64x128` | 1201 | 94 | 23 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_q4_0_wmma_64x128` | 1201 | 92 | 22 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_q4_1_wmma_64x128` | 1201 | 92 | 22 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_q5_0_wmma_64x128` | 1201 | 118 | 22 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_q5_1_wmma_64x128` | 1201 | 118 | 22 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_gsq_rco_3p5_wmma_64x64` | 1201 | 108 | 23 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_q4_0_wmma_64x64` | 1201 | 106 | 22 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_q4_1_wmma_64x64` | 1201 | 106 | 22 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_q5_0_wmma_64x64` | 1201 | 106 | 22 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_q5_1_wmma_64x64` | 1201 | 106 | 22 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_gsq_rco_3p5_wmma_32x64` | 1201 | 85 | 23 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_q4_0_wmma_32x64` | 1201 | 83 | 22 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_q4_1_wmma_32x64` | 1201 | 83 | 22 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_q5_0_wmma_32x64` | 1201 | 75 | 22 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_q5_1_wmma_32x64` | 1201 | 75 | 22 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_q5_0_dp4a_64x64` | 1201 | 169 | 22 | 0 | 5632 | 8 | VGPR | - |
| `grim_mmq_q5_1_dp4a_64x64` | 1201 | 169 | 22 | 0 | 5632 | 8 | VGPR | - |
| `grim_mmq_gsq_rco_3p5_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_mmq_q4_0_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_mmq_q4_1_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_mmq_q5_0_gemv` | 1201 | 53 | 20 | 0 | 0 | 21 | VGPR | - |
| `grim_mmq_q5_1_gemv` | 1201 | 50 | 20 | 0 | 0 | 21 | VGPR | - |
| `grim_mmq_gsq_rco_3p5_gemv` | 1201 | 18 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_mmq_q4_0_gemv` | 1201 | 22 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_mmq_q4_1_gemv` | 1201 | 23 | 20 | 0 | 0 | 40 | SGPR | - |

### Q2_0 / PQ2_0 (16)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_pq2_0_wmma_128x128` | 1201 | 139 | 23 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_q2_0_wmma_128x128` | 1201 | 139 | 23 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_pq2_0_wmma_64x128` | 1201 | 94 | 23 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_q2_0_wmma_64x128` | 1201 | 94 | 23 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_pq2_0_wmma_64x64` | 1201 | 108 | 23 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_q2_0_wmma_64x64` | 1201 | 108 | 23 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_pq2_0_wmma_32x64` | 1201 | 85 | 23 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_q2_0_wmma_32x64` | 1201 | 85 | 23 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_pq2_0_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_mmq_q2_0_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_dot4_pq2_0_f32act_gemv` | 1200/1201 | 10 | 62 | 0 | 0 | 12 | SGPR | - |
| `grim_dot4_pq2_0_q80_gemv` | 1200/1201 | 35 | 65 | 0 | 0 | 12 | SGPR | - |
| `grim_dot4_q2_0_q80_gemv` | 1200/1201 | 54 | 29 | 0 | 0 | 21 | VGPR | - |
| `grim_mmq_pq2_0_gemv` | 1201 | 18 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_mmq_q2_0_gemv` | 1201 | 18 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_q2_0` | 1200/1201 | 16 | 21 | 0 | 0 | 38 | SGPR | - |

### Q8_0 / Q8_1 (116)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_q8_0_wmma_128x128` | 1201 | 137 | 22 | 0 | 22528 | 2 | LDS | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v3` | 1200/1201 | 63 | 29 | 0 | 20480 | 3 | LDS | - |
| `grim_fused_dequant_gemm_q8_0_backward_tiled` | 1200/1201 | 31 | 20 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_q8_0_tiled` | 1200/1201 | 33 | 16 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_q8_0_wmma_64x128` | 1201 | 92 | 22 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_q8_0_wmma_64x64` | 1201 | 106 | 22 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq3s_q81_wmma_iu8_m16n64 †` | 1200 | 229 | 16 | 0 | 0 | 6 | VGPR | - |
| `grim_mmq_iq3s_q81_wmma_iu8_m16n64` | 1201 | 229 | 16 | 0 | 0 | 6 | VGPR | - |
| `grim_dot4_gate_up_silu_q80_f32act_gemv` | 1200/1201 | 56 | 105 | 0 | 0 | 7 | SGPR | - |
| `grim_dot4_iq3s_q81_gemv_rows_r8` | 1200/1201 | 195 | 52 | 0 | 0 | 7 | VGPR | - |
| `grim_mmq_iq3xxs_q81_wmma_iu8_m16n64 †` | 1200 | 213 | 16 | 0 | 0 | 7 | VGPR | - |
| `grim_mmq_q8_0_wmma_32x64` | 1201 | 83 | 22 | 0 | 8448 | 7 | LDS | - |
| `grim_dot4_iq2s_q81_gemv_rows_r2` | 1200/1201 | 70 | 33 | 0 | 8192 | 8 | LDS | - |
| `grim_dot4_iq2s_q81_gemv_rows_r4` | 1200/1201 | 115 | 38 | 80 | 8192 | 8 | LDS | - |
| `grim_dot4_iq2s_q81_gemv_rows_r5` | 1200/1201 | 128 | 40 | 96 | 8192 | 8 | LDS | - |
| `grim_dot4_iq2s_q81_gemv_rows_r8` | 1200/1201 | 152 | 46 | 144 | 8192 | 8 | LDS | - |
| `grim_dot4_iq2s_q81_gemv_v2_lds` | 1200/1201 | 54 | 36 | 0 | 8192 | 8 | LDS | - |
| `grim_dot4_iq2s_q81_moe_grouped` | 1200/1201 | 54 | 36 | 0 | 8192 | 8 | LDS | - |
| `grim_dot4_iq3s_q81_gemv_rows_r4` | 1200/1201 | 130 | 45 | 0 | 8192 | 8 | LDS | - |
| `grim_dot4_iq4xs_q81_gemv` | 1200/1201 | 192 | 30 | 620 | 64 | 8 | VGPR | v366/s0 |
| `grim_dot4_iq4xs_q81_gemv_fast` | 1200/1201 | 192 | 30 | 676 | 64 | 8 | VGPR | v424/s0 |
| `grim_dot4_q80_f32act_add_gemv` | 1200/1201 | 49 | 94 | 0 | 0 | 8 | SGPR | - |
| `grim_dot4_q80_f32act_add_gemv_tile8` | 1200/1201 | 83 | 96 | 0 | 0 | 8 | SGPR | - |
| `grim_dot4_q80_f32act_gemv` | 1200/1201 | 84 | 92 | 0 | 0 | 8 | SGPR | - |
| `grim_dot4_qkv_q80_f32act_gemv` | 1200/1201 | 51 | 92 | 0 | 0 | 8 | SGPR | - |
| `grim_dot4_iq2xs_q81_gemv_rows_r8` | 1200/1201 | 150 | 46 | 144 | 4096 | 9 | VGPR | - |
| `grim_dot4_iq2xxs_q81_gemv_rows_r8` | 1200/1201 | 146 | 47 | 144 | 2048 | 9 | VGPR | - |
| `grim_dot4_q80_f32act_add_gemv_tile16` | 1200/1201 | 50 | 88 | 0 | 0 | 9 | SGPR | - |
| `grim_mmq_iq4xs_q81_wmma_iu8_m16n64` | 1200/1201 | 162 | 16 | 0 | 0 | 9 | VGPR | - |
| `grim_wmma_fused_dequant_q8_0` | 1200/1201 | 71 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_wmma_fused_dequant_q8_0_fp16` | 1200/1201 | 71 | 20 | 0 | 6656 | 9 | LDS | - |
| `grim_dot4_iq2xs_q81_gemv_rows_r5` | 1200/1201 | 133 | 40 | 96 | 4096 | 10 | VGPR | - |
| `grim_dot4_iq2xxs_q81_gemv_rows_r5` | 1200/1201 | 124 | 41 | 96 | 2048 | 10 | VGPR | - |
| `grim_dot4_q80_f32act_gemv_mrow` | 1200/1201 | 138 | 46 | 0 | 0 | 10 | VGPR | - |
| `grim_dot4_q80_f32act_gemv_v2_4w` | 1200/1201 | 124 | 24 | 0 | 0 | 10 | VGPR | - |
| `grim_mmq_q8_0_dp4a_64x64` | 1201 | 111 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_dot4_add_rms_norm_gate_up_silu_q80_gemv` | 1200/1201 | 116 | 55 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_iq2xs_q81_gemv_rows_r4` | 1200/1201 | 119 | 38 | 80 | 4096 | 12 | VGPR | - |
| `grim_dot4_iq2xxs_q81_gemv_rows_r4` | 1200/1201 | 112 | 40 | 80 | 2048 | 12 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_rows_hv8` | 1200/1201 | 99 | 52 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_rows_hv8_dpp` | 1200/1201 | 99 | 52 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_rows_hv8` | 1200/1201 | 102 | 52 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_rows_r8` | 1200/1201 | 119 | 56 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v5b` | 1200/1201 | 66 | 64 | 0 | 0 | 12 | SGPR | - |
| `grim_dot4_q80_f32act_gemv_skip` | 1200/1201 | 106 | 34 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_q80_f32act_gemv_v2` | 1200/1201 | 113 | 32 | 0 | 0 | 12 | VGPR | - |
| `grim_wmma_i8_q80_q81_doublek_gfx12` | 1200/1201 | 81 | 17 | 0 | 4608 | 14 | LDS | - |
| `grim_dot4_gate_up_silu_q80_gemv` | 1200/1201 | 52 | 53 | 0 | 0 | 15 | SGPR | - |
| `grim_dot4_iq4nl_q81_gemv_col8` | 1200/1201 | 70 | 51 | 0 | 0 | 15 | SGPR | - |
| `grim_dot4_iq1m_q81_moe_ptrs` | 1200/1201 | 77 | 27 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq2xs_q81_gemv_rows_r2` | 1200/1201 | 67 | 33 | 0 | 4096 | 16 | LDS | - |
| `grim_dot4_iq3xxs_q81_gemv_rows_r4` | 1200/1201 | 92 | 39 | 0 | 1024 | 16 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_prefetch` | 1200/1201 | 77 | 38 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_rows_hv2` | 1200/1201 | 73 | 31 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_rows_hv4` | 1200/1201 | 83 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_rows_hv4_dpp` | 1200/1201 | 83 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_rows_hv2` | 1200/1201 | 76 | 31 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_rows_hv4` | 1200/1201 | 86 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_rows_r2` | 1200/1201 | 94 | 37 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v5` | 1200/1201 | 92 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q80_norm_f32act_argmax_u64` | 1200/1201 | 86 | 34 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_q80_norm_f32act_gemv` | 1200/1201 | 86 | 34 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_qkv_q80_norm_f32act_gemv` | 1200/1201 | 87 | 39 | 0 | 0 | 16 | VGPR | - |
| `grim_quantize_q8_1_f16` | 1200/1201 | 14 | 44 | 0 | 0 | 18 | SGPR | - |
| `grim_dot4_q80_q81_gemv_qkv4` | 1200/1201 | 58 | 42 | 0 | 0 | 19 | SGPR | - |
| `grim_dot4_iq3s_q81_moe_gate_up` | 1200/1201 | 53 | 39 | 0 | 2048 | 20 | SGPR | - |
| `grim_dot4_iq4nl_q81_gemv_rows_r2` | 1200/1201 | 55 | 40 | 0 | 0 | 20 | SGPR | - |
| `grim_dot2_q80_gemv` | 1200/1201 | 60 | 16 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq2s_q81_gemv` | 1200/1201 | 55 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq2xs_q81_gemv` | 1200/1201 | 53 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq2xs_q81_moe_grouped` | 1200/1201 | 53 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq2xxs_q81_gemv_rows_r2` | 1200/1201 | 60 | 38 | 0 | 2048 | 21 | VGPR/SGPR | - |
| `grim_dot4_iq3s_q81_gemv` | 1200/1201 | 53 | 37 | 0 | 0 | 21 | VGPR/SGPR | - |
| `grim_dot4_iq3s_q81_gemv_rows_r2` | 1200/1201 | 69 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq3s_q81_gemv_v2_lds` | 1200/1201 | 54 | 37 | 0 | 2048 | 21 | VGPR/SGPR | - |
| `grim_dot4_iq3s_q81_moe_grouped` | 1200/1201 | 54 | 38 | 0 | 2048 | 21 | VGPR/SGPR | - |
| `grim_dot4_iq3xxs_q81_gemv` | 1200/1201 | 50 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq3xxs_q81_gemv_rows_r2` | 1200/1201 | 66 | 33 | 0 | 1024 | 21 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv` | 1200/1201 | 52 | 34 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4nl_q81_gemv_v2` | 1201 | 57 | 23 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4nl_q81_moe_grouped` | 1200/1201 | 57 | 32 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_4row_u4` | 1200/1201 | 56 | 16 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_4row_u4_multi` | 1200/1201 | 55 | 17 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub` | 1200/1201 | 62 | 32 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v2` | 1200/1201 | 58 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v4` | 1200/1201 | 64 | 37 | 0 | 0 | 21 | VGPR/SGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v7` | 1200/1201 | 51 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_sub_v8` | 1200/1201 | 51 | 34 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q80_q81_gemv_v2` | 1200/1201 | 58 | 34 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_q80_q81_moe_grouped` | 1200/1201 | 65 | 32 | 0 | 0 | 21 | VGPR | - |
| `grim_q81_decode_quest_topk_bc32` | 1200/1201 | 14 | 22 | 0 | 3076 | 21 | LDS | - |
| `grim_q81_topk_blocks_bc32` | 1200/1201 | 14 | 24 | 0 | 3076 | 21 | LDS | - |
| `grim_quantize_q8_1` | 1200/1201 | 13 | 38 | 0 | 0 | 21 | SGPR | - |
| `grim_dot4_iq3xxs_q81_gemv_v2_lds` | 1200/1201 | 47 | 36 | 0 | 1024 | 22 | SGPR | - |
| `grim_dot4_iq3xxs_q81_moe_grouped` | 1200/1201 | 47 | 36 | 0 | 1024 | 22 | SGPR | - |
| `grim_dot4_qkv_q80_gemv` | 1200/1201 | 31 | 36 | 0 | 0 | 22 | SGPR | - |
| `grim_dot4_iq2xxs_q81_gemv` | 1200/1201 | 47 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_dot4_iq2xxs_q81_moe_grouped` | 1200/1201 | 47 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_dot4_iq4nl_q81_gemv_fast` | 1200/1201 | 46 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_dot4_q80_q81_add_gemv` | 1200/1201 | 27 | 32 | 0 | 0 | 25 | SGPR | - |
| `grim_q81_score_qtile_minmax_bc32` | 1200/1201 | 12 | 32 | 0 | 1024 | 25 | SGPR | - |
| `grim_dot4_q80_q81_gemv` | 1200/1201 | 27 | 30 | 0 | 0 | 26 | SGPR | - |
| `grim_q81_decode_quest_score_bc32` | 1200/1201 | 10 | 28 | 0 | 1024 | 28 | SGPR | - |
| `grim_iq4xs_q81_gemv_load_probe` | 1200/1201 | 14 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_mmq_q8_0_gemv` | 1201 | 15 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_dequant_q8_0` | 1200/1201 | 41 | 6 | 0 | 0 | 32 | VGPR | - |
| `grim_dot4_iq4xs_q81_gemv_4wave_1row` | 1200/1201 | 33 | 21 | 0 | 16 | 32 | VGPR | - |
| `grim_fused_dequant_gemm_q8_0_rows4` | 1200/1201 | 28 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_q81_build_minmax_f16_bc32` | 1200/1201 | 11 | 24 | 0 | 1024 | 33 | SGPR | - |
| `grim_fused_dequant_gemm_q8_0` | 1200/1201 | 13 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_iq4xs_q81_gemv_loadb_probe` | 1200/1201 | 11 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_q81_k_block_minmax_bc32` | 1200/1201 | 10 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_q81_minmax_update_f16_bc32` | 1200/1201 | 13 | 22 | 0 | 1024 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_q8_0` | 1200/1201 | 13 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_q81_kv_dequant_f16` | 1200/1201 | 7 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_quant_q8_0` | 1200/1201 | 8 | 12 | 0 | 128 | 64 | VGPR | - |

### IQ1_S / IQ1_M (23)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_iq1s_wmma_128x128` | 1201 | 142 | 24 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_iq1m_wmma_128x128` | 1201 | 134 | 24 | 0 | 21504 | 3 | LDS | - |
| `grim_mmq_iq1s_wmma_64x128` | 1201 | 98 | 24 | 0 | 16896 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq1s_tiled` | 1200/1201 | 32 | 20 | 0 | 16384 | 4 | LDS | - |
| `grim_mmq_iq1m_wmma_64x128` | 1201 | 87 | 24 | 0 | 16384 | 4 | LDS | - |
| `grim_mmq_iq1s_wmma_64x64` | 1201 | 111 | 24 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq1m_wmma_64x64` | 1201 | 104 | 24 | 0 | 10752 | 6 | LDS | - |
| `grim_mmq_iq1s_wmma_32x64` | 1201 | 88 | 24 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_iq1m_wmma_32x64` | 1201 | 80 | 24 | 0 | 8192 | 8 | LDS | - |
| `grim_mmq_iq1m_dp4a_64x64` | 1201 | 140 | 22 | 0 | 5376 | 10 | VGPR | - |
| `grim_mmq_iq1s_dp4a_64x64` | 1201 | 119 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_fused_dequant_gemm_iq1m_grouped` | 1200/1201 | 61 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_gemm_iq1s_grouped` | 1200/1201 | 57 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_backward_gemm_iq1m` | 1200/1201 | 25 | 21 | 0 | 0 | 32 | VGPR | - |
| `grim_mmq_iq1m_gemv` | 1201 | 34 | 23 | 0 | 0 | 32 | VGPR | - |
| `grim_mmq_iq1s_gemv` | 1201 | 30 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_gemm_iq1m` | 1200/1201 | 17 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_iq1s` | 1200/1201 | 14 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq1s` | 1200/1201 | 20 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq1s_split1` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq1s_split2` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq1s_split4` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq1s_split8` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |

### IQ2_S / IQ2_XS / IQ2_XXS (72)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_fused_dequant_gemm_iq2s_ldstile_kouter_t64x32` | 1200/1201 | 28 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_kouter_t64x64` | 1200/1201 | 41 | 34 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_rc4x4` | 1200/1201 | 56 | 34 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_t64x32` | 1200/1201 | 37 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_t64x64` | 1200/1201 | 47 | 34 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_kouter_t64x32` | 1200/1201 | 27 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_kouter_t64x64` | 1200/1201 | 40 | 34 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_rc4x4` | 1200/1201 | 55 | 34 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_t64x32` | 1200/1201 | 36 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_t64x64` | 1200/1201 | 46 | 34 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_kouter_t64x32` | 1200/1201 | 29 | 30 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_kouter_t64x64` | 1200/1201 | 41 | 32 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_rc4x4` | 1200/1201 | 56 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_t64x32` | 1200/1201 | 37 | 30 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_t64x64` | 1200/1201 | 47 | 32 | 0 | 65536 | 1 | LDS | - |
| `grim_mmq_iq2xxs_wmma_128x128` | 1201 | 163 | 27 | 0 | 22528 | 2 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_backward_tiled` | 1200/1201 | 32 | 24 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile` | 1200/1201 | 32 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_kouter_t64x16` | 1200/1201 | 23 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_nonorm` | 1200/1201 | 30 | 26 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_rc2x2` | 1200/1201 | 30 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_ldstile_t128x16` | 1200/1201 | 37 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_tiled` | 1200/1201 | 33 | 20 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_backward_tiled` | 1200/1201 | 32 | 22 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile` | 1200/1201 | 31 | 30 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_rc2x2` | 1200/1201 | 29 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_ldstile_t128x16` | 1200/1201 | 36 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xs_tiled` | 1200/1201 | 34 | 20 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_backward_tiled` | 1200/1201 | 32 | 22 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile` | 1200/1201 | 32 | 29 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_rc2x2` | 1200/1201 | 31 | 30 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_ldstile_t128x16` | 1200/1201 | 37 | 30 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq2xxs_tiled` | 1200/1201 | 34 | 20 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_iq2s_wmma_128x128` | 1201 | 134 | 34 | 0 | 21504 | 3 | LDS | - |
| `grim_mmq_iq2xs_wmma_128x128` | 1201 | 140 | 31 | 0 | 21504 | 3 | LDS | - |
| `grim_mmq_iq2xxs_wmma_64x128` | 1201 | 119 | 27 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_iq2s_wmma_64x128` | 1201 | 88 | 34 | 0 | 16384 | 4 | LDS | - |
| `grim_mmq_iq2xs_wmma_64x128` | 1201 | 94 | 34 | 0 | 16384 | 4 | LDS | - |
| `grim_mmq_iq2xxs_wmma_64x64` | 1201 | 119 | 27 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq2s_wmma_64x64` | 1201 | 105 | 34 | 0 | 10752 | 6 | LDS | - |
| `grim_mmq_iq2xs_wmma_64x64` | 1201 | 111 | 34 | 0 | 10752 | 6 | LDS | - |
| `grim_mmq_iq2xxs_wmma_32x64` | 1201 | 96 | 27 | 0 | 8448 | 7 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_grouped_lds` | 1200/1201 | 101 | 25 | 0 | 8192 | 8 | LDS | - |
| `grim_mmq_iq2s_wmma_32x64` | 1201 | 81 | 34 | 0 | 8192 | 8 | LDS | - |
| `grim_mmq_iq2xs_wmma_32x64` | 1201 | 87 | 34 | 0 | 8192 | 8 | LDS | - |
| `grim_mmq_iq2xs_dp4a_64x64` | 1201 | 146 | 30 | 0 | 5376 | 9 | VGPR | - |
| `grim_mmq_iq2s_dp4a_64x64` | 1201 | 140 | 30 | 0 | 5376 | 10 | VGPR | - |
| `grim_mmq_iq2xxs_dp4a_64x64` | 1201 | 134 | 22 | 0 | 5632 | 10 | VGPR | - |
| `grim_wmma_fused_dequant_iq2xs` | 1200/1201 | 21 | 58 | 1040 | 1024 | 13 | SGPR | - |
| `grim_wmma_fused_dequant_iq2s` | 1200/1201 | 21 | 54 | 1040 | 1024 | 14 | SGPR | - |
| `grim_fused_dequant_gemm_iq2xs_v2` | 1200/1201 | 96 | 43 | 0 | 4224 | 15 | LDS | - |
| `grim_fused_dequant_gemm_iq2s_grouped` | 1200/1201 | 81 | 44 | 0 | 0 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq2xxs_v2` | 1200/1201 | 95 | 43 | 0 | 2176 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq2xs_grouped` | 1200/1201 | 50 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_gemm_iq2xxs_grouped` | 1200/1201 | 50 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_wmma_fused_dequant_iq2xxs` | 1200/1201 | 54 | 38 | 0 | 2048 | 21 | VGPR/SGPR | - |
| `grim_mmq_iq2xxs_gemv` | 1201 | 43 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_mmq_iq2s_gemv` | 1201 | 41 | 33 | 0 | 0 | 24 | SGPR | - |
| `grim_mmq_iq2xs_gemv` | 1201 | 46 | 33 | 0 | 0 | 24 | SGPR | - |
| `grim_dequant_iq2xs` | 1200/1201 | 13 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_iq2s` | 1200/1201 | 14 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_iq2xs` | 1200/1201 | 13 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_iq2xxs` | 1200/1201 | 14 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq2s` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq2xs` | 1200/1201 | 19 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq2xxs` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_dequant_iq2xxs` | 1200/1201 | 13 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_dequant_iq2s` | 1200/1201 | 20 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_dequant_iq2s_f16` | 1200/1201 | 11 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_dequant_iq2xs_f16` | 1200/1201 | 11 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_dequant_iq2xxs_f16` | 1200/1201 | 11 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_embedding_iq2s_gather` | 1200/1201 | 10 | 13 | 0 | 0 | 61 | SGPR | - |

### IQ3_S / IQ3_XXS (47)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_fused_dequant_gemm_iq3xxs_ldstile_kouter_t64x32` | 1200/1201 | 29 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_kouter_t64x64` | 1200/1201 | 42 | 34 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_rc4x4` | 1200/1201 | 57 | 34 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t128x32` | 1200/1201 | 48 | 34 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t64x32` | 1200/1201 | 38 | 32 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t64x64` | 1200/1201 | 48 | 34 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t96x32` | 1200/1201 | 43 | 34 | 0 | 33792 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t96x64` | 1200/1201 | 58 | 38 | 0 | 65536 | 1 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_wmma_lds` | 1200/1201 | 78 | 28 | 0 | 45568 | 1 | LDS | - |
| `grim_mmq_iq3s_wmma_128x128` | 1201 | 144 | 24 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_iq3xxs_wmma_128x128` | 1201 | 163 | 26 | 0 | 22528 | 2 | LDS | - |
| `grim_fused_dequant_gemm_iq3s_backward_tiled` | 1200/1201 | 34 | 20 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3s_tiled` | 1200/1201 | 33 | 18 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_backward_tiled` | 1200/1201 | 32 | 26 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile` | 1200/1201 | 33 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_nonorm` | 1200/1201 | 31 | 26 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_rc2x2` | 1200/1201 | 31 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t128x16` | 1200/1201 | 38 | 32 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_ldstile_t96x16` | 1200/1201 | 43 | 34 | 0 | 17408 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq3xxs_tiled` | 1200/1201 | 33 | 20 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_iq3s_wmma_64x128` | 1201 | 113 | 24 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_iq3xxs_wmma_64x128` | 1201 | 119 | 26 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_iq3s_wmma_64x64` | 1201 | 113 | 24 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq3xxs_wmma_64x64` | 1201 | 119 | 26 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq3s_wmma_32x64` | 1201 | 90 | 24 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_iq3xxs_wmma_32x64` | 1201 | 96 | 26 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_iq3s_dp4a_64x64` | 1201 | 121 | 22 | 0 | 5632 | 10 | VGPR | - |
| `grim_mmq_iq3xxs_dp4a_64x64` | 1201 | 134 | 22 | 0 | 5632 | 10 | VGPR | - |
| `grim_wmma_fused_dequant_iq3s` | 1200/1201 | 22 | 58 | 1040 | 1024 | 13 | SGPR | - |
| `grim_wmma_fused_dequant_iq3xxs` | 1200/1201 | 22 | 58 | 1040 | 1024 | 13 | SGPR | - |
| `grim_dot4_iq3s_f32act_gemv` | 1200/1201 | 95 | 32 | 0 | 2048 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq3s_grouped` | 1200/1201 | 79 | 22 | 0 | 0 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq3s_grouped_lds` | 1200/1201 | 76 | 42 | 0 | 2048 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq3xxs_grouped` | 1200/1201 | 83 | 42 | 0 | 0 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq3xxs_grouped_lds` | 1200/1201 | 86 | 22 | 0 | 1536 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_iq3s_decode` | 1200/1201 | 72 | 45 | 0 | 2048 | 17 | SGPR | - |
| `grim_mmq_iq3s_gemv` | 1201 | 50 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_mmq_iq3xxs_gemv` | 1201 | 57 | 22 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_dequant_backward_gemm_iq3s` | 1200/1201 | 28 | 21 | 0 | 0 | 32 | VGPR | - |
| `grim_fused_dequant_gemm_iq3s` | 1200/1201 | 15 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_iq3xxs` | 1200/1201 | 13 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq3xxs` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_dequant_iq3xxs` | 1200/1201 | 12 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_dequant_iq3s` | 1200/1201 | 13 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_dequant_iq3xxs_f16` | 1200/1201 | 12 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_dequant_iq3s_f16` | 1200/1201 | 13 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_embedding_iq3s_gather` | 1200/1201 | 16 | 13 | 0 | 0 | 61 | SGPR | - |

### IQ4_NL / IQ4_XS (29)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mmq_iq4nl_wmma_128x128` | 1201 | 137 | 24 | 0 | 22528 | 2 | LDS | - |
| `grim_mmq_iq4xs_wmma_128x128` | 1201 | 139 | 25 | 0 | 22528 | 2 | LDS | - |
| `grim_fused_dequant_gemm_iq4xs_backward_tiled` | 1200/1201 | 32 | 20 | 0 | 17664 | 3 | LDS | - |
| `grim_fused_dequant_gemm_iq4xs_tiled` | 1200/1201 | 33 | 18 | 0 | 17408 | 3 | LDS | - |
| `grim_mmq_iq4nl_wmma_64x128` | 1201 | 92 | 24 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_iq4xs_wmma_64x128` | 1201 | 94 | 25 | 0 | 16896 | 3 | LDS | - |
| `grim_mmq_iq4nl_wmma_64x64` | 1201 | 106 | 24 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq4xs_wmma_64x64` | 1201 | 108 | 25 | 0 | 11264 | 5 | LDS | - |
| `grim_mmq_iq4nl_wmma_32x64` | 1201 | 83 | 24 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_iq4xs_wmma_32x64` | 1201 | 85 | 25 | 0 | 8448 | 7 | LDS | - |
| `grim_mmq_iq4nl_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_mmq_iq4xs_dp4a_64x64` | 1201 | 116 | 22 | 0 | 5632 | 11 | LDS | - |
| `grim_fused_dequant_gemm_iq4xs_grouped` | 1200/1201 | 77 | 22 | 0 | 0 | 16 | VGPR | - |
| `grim_synth_g1_iq4xs_gemv` | 1200/1201 | 78 | 39 | 0 | 1024 | 16 | VGPR | - |
| `grim_wmma_fused_dequant_iq4nl` | 1200/1201 | 21 | 48 | 1040 | 1024 | 16 | SGPR | - |
| `grim_wmma_fused_dequant_iq4xs` | 1200/1201 | 21 | 48 | 1040 | 1024 | 16 | SGPR | - |
| `grim_wmma_iq4nl_fast` | 1200/1201 | 71 | 40 | 0 | 2048 | 20 | SGPR | - |
| `grim_wmma_iq4xs_fast` | 1200/1201 | 69 | 40 | 0 | 2048 | 20 | SGPR | - |
| `grim_fused_dequant_gemm_iq4nl_v2` | 1200/1201 | 69 | 22 | 0 | 64 | 21 | VGPR | - |
| `grim_mmq_iq4nl_gemv` | 1201 | 39 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_mmq_iq4xs_gemv` | 1201 | 41 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_fused_dequant_gemm_iq4nl` | 1200/1201 | 13 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_gemm_iq4xs` | 1200/1201 | 13 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq4nl` | 1200/1201 | 14 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_iq4xs` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_dequant_iq4xs` | 1200/1201 | 10 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_dequant_iq4nl` | 1200/1201 | 7 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_dequant_iq4xs_f16` | 1200/1201 | 7 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_dequant_iq4nl_f16` | 1200/1201 | 15 | 6 | 0 | 0 | 64 | VGPR | - |

### MXFP4 / MXFP8 / FP8 / NVFP4 (40)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mxfp4_gemm_rows_r8_v10` | 1200/1201 | 161 | 31 | 0 | 16384 | 4 | LDS | - |
| `grim_magpie_mxfp8_gemm_rows_r8_v10` | 1200/1201 | 216 | 68 | 0 | 0 | 7 | VGPR | - |
| `grim_mxfp4_gemm_rows_r8` | 1200/1201 | 139 | 107 | 0 | 0 | 7 | SGPR | v0/s67 |
| `grim_dot4_fp8_gemv_rows_r8_v10` | 1200/1201 | 183 | 70 | 0 | 8192 | 8 | VGPR/LDS | - |
| `grim_dot4_fp8_gemv_rows_r2_v10` | 1200/1201 | 136 | 64 | 0 | 2048 | 10 | VGPR | - |
| `grim_magpie_mxfp8_gemv_v10` | 1200/1201 | 125 | 16 | 0 | 4096 | 10 | VGPR | - |
| `grim_mxfp4_gemm_splitk` | 1200/1201 | 60 | 80 | 0 | 0 | 10 | SGPR | - |
| `grim_dot4_fp8_gate_up_silu_v10` | 1200/1201 | 115 | 25 | 0 | 1024 | 12 | VGPR | - |
| `grim_dot4_fp8_gemv_rows_r2` | 1200/1201 | 101 | 31 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_fp8_gemv_rows_r8` | 1200/1201 | 116 | 52 | 0 | 0 | 12 | VGPR | - |
| `grim_dot4_fp8_gemv_v2` | 1200/1201 | 79 | 40 | 0 | 0 | 16 | VGPR | - |
| `grim_fused_dequant_gemm_fp8_mfma` | 1200/1201 | 30 | 48 | 0 | 0 | 16 | SGPR | - |
| `grim_mxfp4_gemm_tiled` | 1200/1201 | 94 | 49 | 0 | 0 | 16 | VGPR/SGPR | - |
| `grim_mxfp4_gemv_v10` | 1200/1201 | 73 | 16 | 0 | 2048 | 16 | VGPR | - |
| `grim_mxfp4_gemv_v2` | 1200/1201 | 93 | 25 | 0 | 0 | 16 | VGPR | - |
| `grim_dot4_fp8_gemv` | 1200/1201 | 57 | 28 | 0 | 0 | 21 | VGPR | - |
| `grim_dot4_fp8_gemv_v10` | 1200/1201 | 71 | 23 | 0 | 1024 | 21 | VGPR | - |
| `grim_mxfp4_backward_gemm` | 1200/1201 | 70 | 20 | 0 | 0 | 21 | VGPR | - |
| `grim_nvfp4_gemm_tiled` | 1200/1201 | 53 | 13 | 0 | 0 | 21 | VGPR | - |
| `grim_nvfp4_gemv` | 1200/1201 | 52 | 24 | 0 | 1024 | 21 | VGPR | - |
| `grim_wmma_gemm_fp8_e4m3_blocked_v3_quad` | 1200/1201 | 49 | 30 | 0 | 1024 | 21 | VGPR | - |
| `grim_nvfp4_moe_grouped` | 1200/1201 | 43 | 30 | 0 | 0 | 26 | SGPR | - |
| `grim_wmma_gemm_fp8_e4m3` | 1200/1201 | 29 | 28 | 0 | 1024 | 28 | SGPR | - |
| `grim_wmma_gemm_fp8_e4m3_blocked_v2` | 1200/1201 | 35 | 27 | 0 | 1024 | 29 | SGPR | - |
| `grim_w8a8_fp8_dequant_gemm` | 1200/1201 | 12 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_w8a8_fp8_dequant_gemm_backward_dx` | 1200/1201 | 12 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_fused_dequant_backward_gemm_mxfp4` | 1200/1201 | 12 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_fused_dequant_backward_gemm_mxfp8` | 1200/1201 | 19 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_fused_dequant_gemm_mxfp4` | 1200/1201 | 12 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_fused_dequant_gemm_mxfp8` | 1200/1201 | 20 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_mxfp4_splitk_reduce` | 1200/1201 | 6 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_quant_fp8_pad16` | 1200/1201 | 7 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_fused_dequant_backward_gemm_fp8` | 1200/1201 | 12 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_fused_dequant_backward_gemm_fp8_mfma` | 1200/1201 | 11 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_fused_dequant_gemm_fp8` | 1200/1201 | 13 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_dequant_fp8` | 1200/1201 | 6 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_dequant_mxfp4` | 1200/1201 | 7 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_dequant_mxfp8` | 1200/1201 | 8 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_dequant_nvfp4` | 1200/1201 | 8 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_quant_fp8` | 1200/1201 | 7 | 12 | 0 | 0 | 64 | VGPR | - |

### GPTQ / AWQ / Marlin / BitNet / W8A8 / WNA16 (17)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_gptq_dequant_gemm` | 1200/1201 | 21 | 37 | 0 | 0 | 21 | SGPR | - |
| `grim_awq_dequant_gemm` | 1200/1201 | 18 | 30 | 0 | 0 | 26 | SGPR | - |
| `grim_awq_dequant_backward_gemm` | 1200/1201 | 20 | 29 | 0 | 0 | 27 | SGPR | - |
| `grim_gptq_dequant_backward_gemm` | 1200/1201 | 24 | 28 | 0 | 0 | 28 | SGPR | - |
| `grim_marlin_gemm_w4a16` | 1200/1201 | 27 | 21 | 0 | 0 | 32 | VGPR | - |
| `grim_marlin_gemm_w4a16_f32` | 1200/1201 | 27 | 21 | 0 | 0 | 32 | VGPR | - |
| `grim_nutcracker_gemm_tiled` | 1200/1201 | 45 | 13 | 0 | 0 | 32 | VGPR | - |
| `grim_nutcracker_gemv` | 1200/1201 | 44 | 24 | 0 | 1024 | 32 | VGPR | - |
| `grim_wna16_dequant_gemm` | 1200/1201 | 15 | 23 | 0 | 0 | 34 | SGPR | - |
| `grim_wna16_dequant_gemm_backward_dx` | 1200/1201 | 14 | 23 | 0 | 0 | 34 | SGPR | - |
| `grim_w8a8_int8_dequant_gemm` | 1200/1201 | 14 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_w8a8_int8_dequant_gemm_backward_dx` | 1200/1201 | 11 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_bitnet_gemm_w158a8` | 1200/1201 | 10 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_bitnet_gemm_w158a8_int8` | 1200/1201 | 10 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_dequant_wna16` | 1200/1201 | 11 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_dequant_embedding_wna16_int` | 1200/1201 | 9 | 12 | 0 | 0 | 64 | VGPR | - |
| `grim_dequant_nutcracker` | 1200/1201 | 8 | 6 | 0 | 0 | 64 | VGPR | - |

### WhiteCrow / WhiteRaven / ForestRaven / IceRaven / GreyRaven / GreyRook (12)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_whitecrow_x_gemv †` | 1200 | 229 | 32 | 0 | 0 | 6 | VGPR | - |
| `grim_whitecrow_x_gemv_n8` | 1200/1201 | 217 | 31 | 0 | 0 | 6 | VGPR | - |
| `grim_whitecrow_x_gemv_r2` | 1200/1201 | 219 | 32 | 0 | 0 | 6 | VGPR | - |
| `grim_whitecrow_x_gemv_r4` | 1200/1201 | 217 | 32 | 0 | 0 | 6 | VGPR | - |
| `grim_whitecrow_x_gemv †` | 1201 | 171 | 27 | 0 | 0 | 8 | VGPR | - |
| `grim_grey_raven_gemm_v3_prefetch` | 1200/1201 | 62 | 24 | 0 | 0 | 21 | VGPR | - |
| `grim_wmma_whitecrow_x_gemv` | 1200 | 62 | 31 | 0 | 0 | 21 | VGPR | - |
| `grim_grey_raven_gemm_v2` | 1200/1201 | 45 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_grey_raven_gemm` | 1200/1201 | 21 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_grey_raven_b_prologue` | 1200/1201 | 8 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_grey_raven_b_prologue_v2` | 1200/1201 | 12 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_grey_raven_probe` | 1200/1201 | 16 | 8 | 0 | 0 | 64 | VGPR | - |

### Custom codebook families (Forest / TreePie / ScrubJay / Scythe / W4A4) (35)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_dot4_forest_gemv_rows_r8_v10` | 1200/1201 | 218 | 68 | 0 | 9216 | 6 | VGPR | - |
| `grim_dot4_forest_gemv_rows_r8` | 1200/1201 | 201 | 95 | 0 | 0 | 7 | VGPR | - |
| `grim_dot4_forest_gemv_rows_r2_v10` | 1200/1201 | 170 | 30 | 0 | 2304 | 8 | VGPR | - |
| `grim_dot8_w4a4_gemv_rows_r2` | 1200/1201 | 180 | 40 | 0 | 0 | 8 | VGPR | - |
| `grim_dot8_w4a4_gemv_rows_r4` | 1200/1201 | 173 | 50 | 0 | 0 | 8 | VGPR | - |
| `grim_dot8_w4a4_gemv_rows_r8` | 1200/1201 | 189 | 70 | 0 | 0 | 8 | VGPR | - |
| `grim_scrub_jay_gemm_rows_v10` | 1200/1201 | 117 | 45 | 0 | 8192 | 8 | LDS | - |
| `grim_dot4_forest_gemv_rows_r2` | 1200/1201 | 149 | 76 | 0 | 0 | 9 | VGPR | - |
| `grim_dot4_forest_gemv_rows_r2_v11_coop` | 1200/1201 | 161 | 27 | 0 | 2304 | 9 | VGPR | - |
| `grim_dot4_forest_gemv_v10` | 1200/1201 | 154 | 25 | 0 | 1152 | 9 | VGPR | - |
| `grim_dot4_forest_gemv_v11_coop` | 1200/1201 | 157 | 25 | 0 | 1152 | 9 | VGPR | - |
| `grim_tree_pie_gemm_v10` | 1200/1201 | 153 | 56 | 0 | 0 | 9 | VGPR | - |
| `grim_dot4_forest_gemv_v2` | 1200/1201 | 142 | 40 | 0 | 0 | 10 | VGPR | - |
| `grim_scrub_jay_gemm_rows_v9` | 1200/1201 | 108 | 74 | 0 | 0 | 10 | SGPR | - |
| `grim_scythe_persistent_dispatch` | 1200/1201 | 137 | 54 | 1040 | 16 | 10 | VGPR | - |
| `grim_tree_pie_gemm_v2` | 1200/1201 | 124 | 50 | 0 | 0 | 10 | VGPR | - |
| `grim_dot8_w4a4_gemv_v5` | 1200/1201 | 97 | 30 | 0 | 0 | 12 | VGPR | - |
| `grim_dot8_w4a4_gemv` | 1200/1201 | 50 | 52 | 0 | 0 | 15 | SGPR | - |
| `grim_tree_pie_gemv` | 1200/1201 | 93 | 16 | 0 | 0 | 16 | VGPR | - |
| `grim_tree_pie_gemm` | 1200/1201 | 37 | 44 | 0 | 0 | 18 | SGPR | - |
| `grim_dot4_forest_gemv` | 1200/1201 | 47 | 40 | 0 | 0 | 20 | SGPR | - |
| `grim_scrub_jay_gemv_v10` | 1200/1201 | 67 | 27 | 0 | 0 | 21 | VGPR | - |
| `grim_scrub_jay_quantize_u8` | 1200/1201 | 69 | 36 | 0 | 0 | 21 | VGPR | - |
| `grim_tree_pie_gemv_v10` | 1200/1201 | 68 | 18 | 0 | 2048 | 21 | VGPR | - |
| `grim_scythe_enqueue_dynamic_moe` | 1200/1201 | 23 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_tree_pie_gemv_v2` | 1200/1201 | 37 | 30 | 0 | 0 | 26 | SGPR | - |
| `grim_scrub_jay_gemv` | 1200/1201 | 37 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_scrub_jay_gemm_tiled` | 1200/1201 | 41 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_scrub_jay_gemv_v2` | 1200/1201 | 42 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_scythe_write_slot` | 1200/1201 | 13 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_scythe_wait_counter` | 1200/1201 | 2 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_scythe_wait_flag_change` | 1200/1201 | 2 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_scythe_publish_head` | 1200/1201 | 2 | 3 | 0 | 0 | 64 | VGPR | - |
| `grim_scythe_wait_descriptor` | 1200/1201 | 2 | 11 | 0 | 0 | 64 | VGPR | - |
| `grim_scythe_wait_flag` | 1200/1201 | 2 | 11 | 0 | 0 | 64 | VGPR | - |

### FP32 / FP16 dense (23)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_wmma_f16_tn_128x128x32` | 1200/1201 | 117 | 23 | 0 | 20480 | 3 | LDS | - |
| `grim_wmma_f32_tn_128x128x32` | 1200/1201 | 116 | 23 | 0 | 20480 | 3 | LDS | - |
| `grim_f16_mm_tile_2row_prefetch` | 1200/1201 | 128 | 39 | 0 | 0 | 10 | VGPR | - |
| `grim_f16_mm_tile_prefetch` | 1200/1201 | 104 | 37 | 0 | 0 | 12 | VGPR | - |
| `grim_fused_dequant_backward_gemm_f16` | 1200/1201 | 37 | 48 | 0 | 0 | 16 | SGPR | - |
| `grim_dot2_bf16_gemv_v2` | 1200/1201 | 29 | 39 | 0 | 0 | 20 | SGPR | - |
| `grim_dequant_expert_banks_f32 †` | 1200 | 24 | 38 | 0 | 0 | 21 | SGPR | - |
| `grim_dequant_expert_banks_f32` | 1201 | 24 | 38 | 0 | 0 | 21 | SGPR | - |
| `grim_f16_mm_tile_2row` | 1200/1201 | 59 | 32 | 0 | 0 | 21 | VGPR | - |
| `grim_fp32_gemv_4row_nt_unroll2` | 1200/1201 | 66 | 21 | 0 | 0 | 21 | VGPR | - |
| `grim_fp32_gemv_8row_ilp4` | 1200/1201 | 71 | 18 | 0 | 0 | 21 | VGPR | - |
| `grim_fp32_gemv_v2` | 1200/1201 | 29 | 36 | 0 | 0 | 22 | SGPR | - |
| `grim_fused_dequant_gemm_f16` | 1200/1201 | 27 | 36 | 0 | 0 | 22 | SGPR | - |
| `grim_fp32_gemv` | 1200/1201 | 13 | 31 | 0 | 0 | 25 | SGPR | - |
| `grim_f16_mm_tile` | 1200/1201 | 39 | 29 | 0 | 0 | 27 | SGPR | - |
| `grim_dot2_bf16_gemv` | 1200/1201 | 18 | 27 | 0 | 0 | 29 | SGPR | - |
| `grim_dot2_f16_gemv` | 1200/1201 | 18 | 27 | 0 | 0 | 29 | SGPR | - |
| `grim_fp32_gemv_4row_ilp4` | 1200/1201 | 41 | 18 | 0 | 0 | 32 | VGPR | - |
| `grim_fp32_gemv_row_per_cta` | 1200/1201 | 9 | 22 | 0 | 32 | 36 | SGPR | - |
| `grim_dot4_moe_rows_reduce_w_f32` | 1200/1201 | 8 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_fp32_gemv_4wave_1row` | 1200/1201 | 15 | 20 | 0 | 16 | 40 | SGPR | - |
| `grim_fp32_gemv_nt4_m1` | 1200/1201 | 17 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_decode_gemm_f16` | 1200/1201 | 9 | 14 | 0 | 0 | 57 | SGPR | - |

### Other / mixed (18)

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_synth_g3_expert_dedup` | 1200/1201 | 55 | 46 | 0 | 65536 | 1 | LDS | - |
| `grim_wmma_gemm_b_transposed_rdna4 †` | 1200 | 59 | 36 | 0 | 6144 | 10 | LDS | - |
| `grim_wmma_gemm_b_transposed_rdna4 †` | 1201 | 61 | 28 | 0 | 6144 | 10 | LDS | - |
| `grim_wmma_gemm_iu8_mtile` | 1200/1201 | 88 | 28 | 0 | 1024 | 16 | VGPR | - |
| `grim_wmma_gemm_b_transposed` | 1200 | 54 | 26 | 0 | 1536 | 21 | VGPR | - |
| `grim_wmma_gemm_b_transposed †` | 1201 | 56 | 26 | 0 | 1536 | 21 | VGPR | - |
| `grim_wmma_gemm` | 1200 | 45 | 22 | 0 | 2592 | 25 | LDS | - |
| `grim_wmma_gemm †` | 1201 | 45 | 22 | 0 | 2592 | 25 | LDS | - |
| `grim_wmma_gemm_iu8` | 1200/1201 | 28 | 28 | 0 | 1024 | 28 | SGPR | - |
| `grim_quantize_u4_group128` | 1200/1201 | 19 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_wmma_w4a8_iu8_gfx12` | 1200/1201 | 18 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_embedding_backward` | 1200/1201 | 8 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_xing_q_absorb` | 1200/1201 | 9 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_xing_q_split` | 1200/1201 | 6 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_dequantize_fp16` | 1200/1201 | 4 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_embedding` | 1200/1201 | 5 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_quantize_fp16` | 1200/1201 | 5 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_xing_pack_latent` | 1200/1201 | 8 | 10 | 0 | 0 | 64 | VGPR | - |

## Norm / RoPE / softmax / activations (47)

_RMS norm, RoPE, softmax, SiLU/SiGeLU/Sigmoid, reductions_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_fused_rmsnorm_mxfp4_gemm_rope_kv` | 1200/1201 | 72 | 103 | 0 | 0 | 7 | SGPR | - |
| `grim_fused_rmsnorm_mxfp4_gemm` | 1200/1201 | 71 | 83 | 0 | 0 | 9 | SGPR | - |
| `grim_add_rms_norm_quant_q81_dual` | 1200/1201 | 73 | 27 | 0 | 36 | 16 | VGPR | - |
| `grim_fp32_gate_up_silu_mm_tile` | 1200/1201 | 70 | 29 | 0 | 4096 | 16 | LDS | - |
| `grim_rmsnorm_quant_i8` | 1200/1201 | 74 | 16 | 0 | 0 | 16 | VGPR | - |
| `grim_rope` | 1200/1201 | 53 | 20 | 0 | 0 | 21 | VGPR | - |
| `grim_rope_dev_base †` | 1200 | 52 | 24 | 0 | 0 | 21 | VGPR | - |
| `grim_rope_dev_base †` | 1201 | 52 | 24 | 0 | 0 | 21 | VGPR | - |
| `grim_silu_mul_quant_q8_1` | 1200/1201 | 66 | 12 | 0 | 0 | 21 | VGPR | - |
| `grim_softmax †` | 1201 | 71 | 14 | 0 | 0 | 21 | VGPR | - |
| `grim_rerope` | 1200/1201 | 32 | 20 | 0 | 0 | 32 | VGPR | - |
| `grim_rms_norm †` | 1201 | 39 | 16 | 0 | 0 | 32 | VGPR | - |
| `grim_rmsnorm_rope` | 1200/1201 | 27 | 25 | 0 | 0 | 32 | VGPR/SGPR | - |
| `grim_softmax †` | 1200 | 29 | 13 | 0 | 0 | 32 | VGPR | - |
| `grim_add_rms_norm_decode` | 1200/1201 | 12 | 22 | 0 | 36 | 36 | SGPR | - |
| `grim_layer_norm_i8` | 1200/1201 | 14 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_rope_yarn` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_rope_yarn_pos0` | 1200/1201 | 21 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_grouped_rms_norm_f32` | 1200/1201 | 9 | 20 | 0 | 1024 | 40 | SGPR | - |
| `grim_log_softmax_vjp_kernel` | 1200/1201 | 16 | 20 | 0 | 520 | 40 | SGPR | - |
| `grim_rms_norm_quant_q81_dual` | 1200/1201 | 16 | 20 | 0 | 128 | 40 | SGPR | - |
| `grim_layer_norm` | 1200/1201 | 14 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_mrope_qk` | 1200/1201 | 18 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_rms_norm_decode` | 1200/1201 | 10 | 18 | 0 | 36 | 44 | SGPR | - |
| `grim_rmsnorm_matmul` | 1200/1201 | 14 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_add_rms_norm` | 1200/1201 | 13 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_rms_norm_i8` | 1200/1201 | 19 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_rmsnorm_backward` | 1200/1201 | 16 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_silu_mul_quantize` | 1200/1201 | 12 | 16 | 0 | 1024 | 50 | SGPR | - |
| `grim_rms_norm †` | 1200 | 16 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_sigmoid_weighted_stream_reduce_f32` | 1200/1201 | 10 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_silu_mul_backward` | 1200/1201 | 12 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_silu_mul_quant_q81` | 1200/1201 | 14 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_silu_mul_quantize_q8_1_f32` | 1200/1201 | 18 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_rms_match_f32` | 1200/1201 | 16 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_rope_backward` | 1200/1201 | 12 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_softmax_backward` | 1200/1201 | 11 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_gelu` | 1200/1201 | 8 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_gelu_tanh_mul` | 1200/1201 | 8 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_recip` | 1200/1201 | 8 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_scale_silu_f32` | 1200/1201 | 9 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_sigmoid` | 1200/1201 | 8 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_sigmoid_mul` | 1200/1201 | 9 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_silu` | 1200/1201 | 9 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_silu_mul` | 1200/1201 | 10 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_sqrt` | 1200/1201 | 8 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_tanh_softcap` | 1200/1201 | 8 | 9 | 0 | 0 | 64 | VGPR | - |

## Sampler / argmax / speculative (13)

_argmax stages, logits sampling, speculative accept/reject_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_sample_logits_stochastic` | 1200/1201 | 13 | 28 | 0 | 8192 | 8 | LDS | - |
| `grim_speculative_rejection_sample` | 1200/1201 | 6 | 36 | 0 | 0 | 22 | SGPR | - |
| `grim_argmax_fused_u64` | 1200/1201 | 7 | 13 | 0 | 2048 | 32 | LDS | - |
| `grim_argmax_stage1` | 1200/1201 | 7 | 15 | 0 | 2048 | 32 | LDS | - |
| `grim_argmax_stage2` | 1200/1201 | 9 | 15 | 0 | 2048 | 32 | LDS | - |
| `grim_sample_logits_argmax †` | 1200 | 8 | 12 | 0 | 2048 | 32 | LDS | - |
| `grim_sample_logits_argmax †` | 1201 | 8 | 12 | 0 | 2048 | 32 | LDS | - |
| `grim_sample_stochastic` | 1200/1201 | 15 | 22 | 0 | 2048 | 32 | LDS | - |
| `grim_speculative_tree_verify` | 1200/1201 | 7 | 25 | 0 | 2048 | 32 | SGPR/LDS | - |
| `grim_head_argmax_merge` | 1200/1201 | 7 | 17 | 0 | 64 | 47 | SGPR | - |
| `grim_sample_logits_argmax_v4` | 1200/1201 | 11 | 16 | 0 | 256 | 50 | SGPR | - |
| `grim_spec_greedy_accept` | 1200/1201 | 7 | 16 | 0 | 0 | 50 | SGPR | - |
| `grim_repeat_penalty_apply` | 1200/1201 | 12 | 13 | 0 | 0 | 61 | SGPR | - |

## KV cache (32)

_KV append / quantize / gather / dequant, paged and Lloyd KV attention helpers_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_kv_dequant_attention` | 1200/1201 | 48 | 56 | 0 | 8256 | 7 | LDS | - |
| `grim_kvq_lloyd_pack_f32` | 1200/1201 | 10 | 18 | 0 | 5120 | 12 | LDS | - |
| `grim_kvq_lloyd_flash_decode` | 1200/1201 | 52 | 57 | 0 | 2304 | 14 | SGPR | - |
| `grim_kv_append_i4` | 1200/1201 | 9 | 34 | 0 | 36 | 23 | SGPR | - |
| `grim_kv_append_i8` | 1200/1201 | 9 | 34 | 0 | 36 | 23 | SGPR | - |
| `grim_kv_append_k6` | 1200/1201 | 9 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_kv_append_q41` | 1200/1201 | 9 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_kv_append_q81` | 1200/1201 | 8 | 34 | 0 | 0 | 23 | SGPR | - |
| `grim_kv_append_whitecrow` | 1200/1201 | 14 | 34 | 0 | 1088 | 23 | SGPR | - |
| `grim_kv_gather_f32_d2sep` | 1201 | 14 | 29 | 0 | 0 | 27 | SGPR | - |
| `grim_kv_append_f32_devidx` | 1200/1201 | 9 | 26 | 0 | 0 | 30 | SGPR | - |
| `grim_kv_append_fp4_e2m1` | 1200/1201 | 29 | 14 | 0 | 0 | 32 | VGPR | - |
| `grim_kv_attend_fp4_e2m1` | 1200/1201 | 26 | 24 | 0 | 128 | 32 | VGPR | - |
| `grim_kv_gather_f32_d2` | 1201 | 45 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_kv_gather_f32_d2nt` | 1201 | 45 | 22 | 0 | 0 | 32 | VGPR | - |
| `grim_kv_quantize_rows_i2` | 1200/1201 | 10 | 24 | 0 | 36 | 33 | SGPR | - |
| `grim_kv_quantize_rows_i4` | 1200/1201 | 9 | 24 | 0 | 36 | 33 | SGPR | - |
| `grim_kv_quantize_rows_i8` | 1200/1201 | 9 | 24 | 0 | 36 | 33 | SGPR | - |
| `grim_kv_quantize_rows_q41` | 1200/1201 | 9 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_kv_gather_f32 †` | 1200 | 15 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_kv_gather_f32 †` | 1201 | 15 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_kv_quantize_rows_k6` | 1200/1201 | 12 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_kv_dequant_to_f32` | 1200/1201 | 15 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_kv_quantize_rows_q81` | 1200/1201 | 10 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_kv_quantize_rows_whitecrow` | 1200/1201 | 14 | 20 | 0 | 1088 | 40 | SGPR | - |
| `grim_kv_gather_k8v4` | 1200/1201 | 12 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_kv_append` | 1200/1201 | 9 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_kv_gather_q81` | 1200/1201 | 13 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_kvq_lloyd_unpack_f32` | 1200/1201 | 8 | 14 | 0 | 1024 | 57 | SGPR | - |
| `grim_kv_clamp_total` | 1200/1201 | 3 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_kv_copy_f32_to_f16_rows` | 1200/1201 | 7 | 12 | 0 | 0 | 64 | VGPR | - |
| `grim_kv_gather_f32_legacy` | 1201 | 8 | 10 | 0 | 0 | 64 | VGPR | - |

## QSA (8)

_query-sparse attention indexer and gather-attend_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_qsa_prefill_gather_attend †` | 1200 | 57 | 26 | 0 | 16384 | 4 | LDS | - |
| `grim_qsa_prefill_gather_attend †` | 1201 | 77 | 34 | 0 | 16384 | 4 | LDS | - |
| `grim_qsa_prefill_gather_attend_k8v4` | 1200/1201 | 49 | 29 | 0 | 16384 | 4 | LDS | - |
| `grim_qsa_block_topk` | 1200/1201 | 15 | 31 | 0 | 6144 | 10 | LDS | - |
| `grim_qsa_indexer_append_pool` | 1200/1201 | 17 | 24 | 0 | 2048 | 32 | LDS | - |
| `grim_qsa_index_score_rows` | 1200/1201 | 19 | 24 | 0 | 0 | 33 | SGPR | - |
| `grim_qsa_index_score` | 1200/1201 | 19 | 20 | 0 | 0 | 40 | SGPR | - |
| `grim_qsa_kv_append` | 1200/1201 | 6 | 14 | 0 | 0 | 57 | SGPR | - |

## FWHT (7)

_Hadamard transforms (smem / block / tiled, f32/f16/q80)_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_fwht_block_f16` | 1200/1201 | 17 | 28 | 0 | 4096 | 16 | LDS | - |
| `grim_fwht_block_f32` | 1200/1201 | 15 | 28 | 0 | 4096 | 16 | LDS | - |
| `grim_fwht_smem_f16` | 1200/1201 | 11 | 28 | 0 | 4096 | 16 | LDS | - |
| `grim_fwht_smem_f32` | 1200/1201 | 11 | 28 | 0 | 4096 | 16 | LDS | - |
| `grim_fwht_tiled_f16` | 1200/1201 | 17 | 16 | 0 | 4096 | 16 | LDS | - |
| `grim_fwht_tiled_f32` | 1200/1201 | 15 | 16 | 0 | 4096 | 16 | LDS | - |
| `grim_fwht_tiled_q80_f32` | 1200/1201 | 40 | 22 | 0 | 4096 | 16 | LDS | - |

## Comm (6)

_P2P copy, fused allreduce + RMS norm, comm-fuse epilogue_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_fused_allreduce_rms_norm` | 1200/1201 | 11 | 17 | 0 | 1024 | 47 | SGPR | - |
| `grim_all_reduce_accum` | 1200/1201 | 5 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_all_reduce_accum_bf16` | 1200/1201 | 7 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_all_reduce_accum_f16` | 1200/1201 | 5 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_comm_fuse_p2p_epilogue` | 1200/1201 | 5 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_copy_link_16b` | 1200/1201 | 12 | 10 | 0 | 0 | 64 | VGPR | - |

## Misc / elementwise / training (60)

_elementwise ops, copies, optimizer steps, short conv / PLE / HC state kernels, microbenchmarks_

| kernel | arch | VGPR | SGPR | scratch B | LDS B | waves/SIMD | limiter | spills |
|---|---|---:|---:|---:|---:|---:|---|---|
| `grim_mhc_gates` | 1200/1201 | 19 | 39 | 0 | 512 | 20 | SGPR | - |
| `grim_fp32_wmma12_bf16hilo_m16n64` | 1200/1201 | 56 | 14 | 0 | 0 | 21 | VGPR | - |
| `grim_fused_adamw_step_foreach` | 1200/1201 | 18 | 33 | 0 | 0 | 24 | SGPR | - |
| `grim_madam_update_f32` | 1200/1201 | 31 | 33 | 0 | 0 | 24 | SGPR | - |
| `grim_fp32_mm_tile` | 1200/1201 | 39 | 29 | 0 | 0 | 27 | SGPR | - |
| `grim_fused_linear_ce_forward` | 1200/1201 | 12 | 26 | 0 | 516 | 30 | SGPR | - |
| `grim_fused_linear_ce_backward` | 1200/1201 | 12 | 25 | 0 | 0 | 32 | SGPR | - |
| `grim_rho_wmma_f16` | 1200/1201 | 37 | 7 | 0 | 512 | 32 | VGPR | - |
| `grim_rho_wmma_i8` | 1200/1201 | 35 | 6 | 0 | 256 | 32 | VGPR | - |
| `grim_fused_adamw_step` | 1200/1201 | 19 | 22 | 0 | 0 | 36 | SGPR | - |
| `grim_short_conv1d_crow_q4k_step` | 1200/1201 | 16 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_short_conv1d_iu4_step` | 1200/1201 | 16 | 21 | 0 | 0 | 38 | SGPR | - |
| `grim_head_repeat` | 1200/1201 | 7 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_loop_blend_f32` | 1200/1201 | 9 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_ple_gate_f32` | 1200/1201 | 7 | 18 | 0 | 1024 | 44 | SGPR | - |
| `grim_short_conv1d_fp8_step` | 1200/1201 | 15 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_short_conv1d_fused_step` | 1200/1201 | 12 | 18 | 0 | 0 | 44 | SGPR | - |
| `grim_col_copy` | 1200/1201 | 5 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_col_copy_into` | 1200/1201 | 5 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_ple_dilated_conv_step_f32` | 1200/1201 | 12 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_short_conv1d_causal_step` | 1200/1201 | 13 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_short_conv1d_scan` | 1200/1201 | 17 | 17 | 0 | 0 | 47 | SGPR | - |
| `grim_row_copy` | 1200/1201 | 5 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_row_copy_into` | 1200/1201 | 5 | 15 | 0 | 0 | 53 | SGPR | - |
| `grim_fused_madam_step` | 1200/1201 | 22 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_hc_write_back_step` | 1200/1201 | 8 | 14 | 0 | 0 | 57 | SGPR | - |
| `grim_reduce_max_stage1` | 1200/1201 | 6 | 14 | 0 | 1024 | 57 | SGPR | - |
| `grim_copy_bytes` | 1200/1201 | 8 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_hc_inject_f32` | 1200/1201 | 10 | 13 | 0 | 0 | 61 | SGPR | - |
| `grim_reduce_max_stage2` | 1200/1201 | 6 | 13 | 0 | 1024 | 61 | SGPR | - |
| `grim_reduce_sum_stage1` | 1200/1201 | 6 | 13 | 0 | 1024 | 61 | SGPR | - |
| `grim_add` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_add_scalar` | 1200/1201 | 4 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_advance_pos_kv` | 1200/1201 | 7 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_axpy` | 1200/1201 | 6 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_broadcast_bias` | 1200/1201 | 4 | 7 | 0 | 0 | 64 | VGPR | - |
| `grim_broadcast_heads` | 1200/1201 | 4 | 7 | 0 | 0 | 64 | VGPR | - |
| `grim_bump_i32` | 1200/1201 | 3 | 6 | 0 | 0 | 64 | VGPR | - |
| `grim_col_major_to_row_major_f32` | 1200/1201 | 5 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_cvt_f32_f16` | 1200/1201 | 6 | 11 | 0 | 0 | 64 | VGPR | - |
| `grim_empty_probe` | 1200/1201 | 0 | 0 | 0 | 0 | 64 | VGPR | - |
| `grim_f32_to_f16` | 1200/1201 | 6 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_fused_lion_step` | 1200/1201 | 9 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_hc_collapse_step` | 1200/1201 | 6 | 11 | 0 | 0 | 64 | VGPR | - |
| `grim_hc_mean_step` | 1200/1201 | 7 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_int8_expand_row` | 1200/1201 | 4 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_mul` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_mul_row_scalar_f32` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_mul_scalar` | 1200/1201 | 4 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_pack_router_u32_f32` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_reduce_sum_stage2` | 1200/1201 | 6 | 11 | 0 | 1024 | 64 | VGPR/LDS | - |
| `grim_rho_fp32_fma` | 1200/1201 | 5 | 5 | 0 | 0 | 64 | VGPR | - |
| `grim_row_scale` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_scale_bias_epilogue` | 1200/1201 | 7 | 12 | 0 | 0 | 64 | VGPR | - |
| `grim_split_2d_halves` | 1200/1201 | 9 | 12 | 0 | 0 | 64 | VGPR | - |
| `grim_stream_read_probe` | 1200/1201 | 10 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_sub` | 1200/1201 | 6 | 10 | 0 | 0 | 64 | VGPR | - |
| `grim_transpose_2d_f32` | 1200/1201 | 6 | 9 | 0 | 0 | 64 | VGPR | - |
| `grim_wtab_patch` | 1200/1201 | 4 | 5 | 0 | 0 | 64 | VGPR | - |
| `grim_zero_f32` | 1200/1201 | 3 | 6 | 0 | 0 | 64 | VGPR | - |

## Entries with no cached hsaco

Declared in the current kernel sources but never compiled on this machine
(no `.hsaco` in the cache and no run produced them here):

| kernel | declared in |
|---|---|
| `grim_gdn_chunk16_fwd_wmma12_cs2` | template |
| `grim_gdn_chunk16_fwd_wmma12_inv` | template |
| `grim_gdn_chunk16_fwd_wmma12_inv_nbatch` | template |
| `grim_gdn_chunk16_fwd_wmma12_nbatch` | template |
| `grim_gdn_chunk32_fwd_wmma12_inv_nbatch` | template |
| `grim_grey_raven_probe_lane_idx` | grey_raven.rs |
| `grim_moe_fused_grouped_backward` | charon_backward.rs |
| `grim_streamk_fixup_f32` | streamk_fixup.rs |
| `prefill_hit_compact_kernel` | prefill_compact.rs |

## Cached names absent from current sources (stale cache)

These appear in cached code objects but no longer exist in the tree - they predate
a source rename/removal and carry no current source entry:

- `grim_dot4_iq4nl_q81_gemv_v2`
- `grim_ice_raven_moe_dispatch_v2`
- `grim_kv_gather_f32_d2`
- `grim_kv_gather_f32_d2nt`
- `grim_kv_gather_f32_d2sep`
- `grim_kv_gather_f32_legacy`
- `grim_mmq_iq3xxs_q81_wmma_iu8_m16n64`
- `grim_mmq_q2k_q81_wmma_iu8_m16n64`
- `grim_splitk_state`
- `grim_wmma_whitecrow_x_gemv`

## Out of scope

- Test-only kernels in the cache (`tests/rdna4_compute_vectors.rs`): `cv_atomic`, `cv_barrier`, `cv_empty`, `cv_gather`, `cv_lat`, `cv_lds`, `cv_mem`, `cv_occ`, `cv_rows_r1`, `cv_rows_r2`, `cv_rows_r4`, `cv_rows_r8`, `cv_simd`, `cv_wmma`, `cv_xlane`.
- `test_kernel` entries are harness placeholders in the cache.

## Caveats

- The cache retains code objects from several historical runs; register counts for a
  kernel can vary between translation-unit compositions (see `†` rows).
- Occupancy figures are compile-time metadata, not measured occupancy.
- LDS is per workgroup; waves/SIMD from the LDS term assumes one wave per workgroup.
- Private scratch memory (`.private_segment_fixed_size`) is reported but not part of the
  waves formula.
