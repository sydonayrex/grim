//! Ground-level pyramid is `src/lib.rs`; this module holds per-kernel HIP [see: `lib.rs`]

pub mod awq_gemm;
/// SCYTHE-2 WI-6: CommFuse decomposed P2P fan-in.
pub mod batched_lora;
pub mod bitnet_gemm;
pub mod blend_kv_rope;
/// Charon — P-DAFD fused MoE dispatch kernel (`rocm_kernel_plan.md` WI-A).
pub mod charon;
/// Charon - MoE backward pass (expert-weight gradients, WI-Charon-1).
/// FP32 expert-weight backward: `d_gate_w`/`d_up_w`/`d_down_w`/`d_x` for the grouped (token-sorted) shape, mirroring `wmma_gemm::grim_fused_dequant_backward_gemm_{fp8,mxfp4,mxfp8}`'s dense-GEMM backward structure adapted.
pub mod charon_backward;
/// Charon - WMMA / tensor-core grouped forward (WI-Charon-2).
/// Grouped (token-sorted, matching `grim_moe_fused_grouped`'s sort/pad contract) rocWMMA 16×16 tile GEMM for gate/up/down, FP32 accumulation, gated.
pub mod charon_wmma;
pub mod comm_fuse;
pub mod compressed_gemm;
pub mod compute_kernels;
pub mod cross_attention;
pub mod decode_gemm;
/// DFlash2 block-diffusion drafter kernels (conv, selector, slot-RoPE).
pub mod dflash2;
/// WI-X3: device-side stochastic sampler (`grim_sample_logits_stochastic`) —
/// temperature/top-k/top-p + Gumbel-max multinomial draw, 4-byte token readback.
pub mod device_sampler;
/// SPEED-DOT: VOP3 vector dot-product GEMV kernels for M=1 decode on RDNA3/4
/// (`grim_dot4_q80_q81_gemv` + q8_1 activation quantizer). WMMA wastes 15/16 rows
/// at M=1; these use one wave per output column with the VOP3 `v_dot4_i32_i8`.
pub mod dot_gemv;
pub mod extend_attention;
pub mod flash_decode;
/// Zero-rocBLAS RDNA quantized linear engine: int8-WMMA MMQ at 64x64 / 64x128 /
/// 128x128 tiles over q8_1 activations, per-format unpack + preference tables.
pub mod mmq_rdna;
/// Prism/Bonsai FWHT-1024 (Hadamard) HIP kernels — port of PrismML fwht.cu.
pub mod fwht;
pub mod fp8_standalone;
pub mod fused_dequant_gemm;
pub mod fused_linear_ce;
pub mod gla_kernels;
pub mod gla_mega_kernel;
/// GPTQ/EfficientQAT GroupInt fused dequant-GEMM (forward + backward).
pub mod gptq_gemm;
/// GreyRaven (WS-E) probe for the sparse FP8 SWMMAC fragment layout. Not yet a
/// GEMM: the layout is what E6 has to discover first.
pub mod grey_raven;
/// GreyRaven production GEMM over HW-order tiled weights (E6 closed).
pub mod grey_raven_gemm;
/// IceRaven: persistent, pair-count-adaptive corvid MoE dispatch (forks the
/// WhiteRaven MoE math onto a persistent grid).
pub mod ice_raven;
/// GreyRook: IQ3_XXS weights decoded to E4M3 for the FP8 WMMA (W=iq3xxs, A=fp8).
pub mod grey_rook;
pub mod iq_dequant;
pub mod iq_gemm;
/// Inkling2Loop device-side router top-k histogram (C3 routing record).
pub mod inkling2_route_hist;
pub mod jit_cache;
pub mod kv_dequant_attention;
pub mod kv_lloyd_attention;
pub mod log_softmax_vjp;
pub mod marlin_gemm;
pub mod mla_decode;
pub mod moe_mega_kernel;
pub mod mrope;
pub mod mxfp4_gemm;
pub mod mxfp_standalone;
pub mod preshuffled_attention;
/// PTQ1_0 (GGUF tag 143) ternary decode GEMV: packed trits through an LDS
/// digit table, exact int8 dot, one fp16 scale per 128 weights.
pub mod ptq1_0_gemm;
pub mod q2_0_gemm;
pub mod q2k_gemm;
pub mod q3k_gemm;
pub mod q4k_dequant;
pub mod q4k_gemm;
pub mod q5k_gemm;
pub mod q6k_gemm;
pub mod qkv_attention;
pub mod quant_standalone;
pub mod quant_tiled_gemm;
pub mod rmsnorm_quant;
pub mod rwkv;
pub mod sage_attention;
/// ScrubJay (WS-B) 5.5 bpw fused dequant + M=1 GEMV over a frozen codebook.
pub mod scrub_jay;
pub mod scythe_persistent;
pub mod silu_mul_quant;
pub mod speculative_sampler;
/// Synthesis G1/G2/G3 (2026-12-08 bakeoff): 8-row no-LDS GEMV, DPP reduce,
/// expert-dedup mega. Env-gated (`GRIM_SYNTH_G1`), appended at END of TU.
pub mod synth_g1;
/// Plan Phase M task M4: the persistent task ring — the host-side plan, staged
/// descriptor array, and ONE-launch submit for `op::GEMM` nodes. Device side is
/// `scythe_persistent::grim_scythe_persistent_dispatch`'s staged prologue.
pub mod task_ring;
/// TreePie (WS-A) 5.0 bpw decode + M=1 GEMV over V_DOT2_F32_F16.
pub mod tree_pie;

#[cfg(any(test, feature = "gpu-test-shims"))]
pub mod rho_microbench;
pub mod selective_scan;
pub mod shared_device_fns;
pub mod source_asm;
/// Stream-K work decomposition and the deterministic (no-atomics) fixup.
pub mod streamk_fixup;
pub mod tile_geometry;
pub mod tile_picker;
pub mod wmma_big_gemm;
pub mod wmma_fp8_gemm;
pub mod wmma_gemm;
pub mod wmma_i8_gemm;
pub mod wmma_iq_gemm;
pub mod wmma_quantized_gemm;
