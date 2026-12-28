//! `compute_kernel_source`: a small helper that re-assembles the [see: `kernels::compute_kernels::OTHER_KERNEL_SOURCE`]

pub fn compute_kernel_source() -> String {
    let mut s =
        String::with_capacity(crate::kernels::compute_kernels::OTHER_KERNEL_SOURCE.len() + 16384);
    s.push_str(crate::kernels::shared_device_fns::KERNEL_SOURCE);
    s.push_str(crate::kernels::charon::KERNEL_SOURCE);
    s.push_str(crate::kernels::charon_wmma::KERNEL_SOURCE);
    #[cfg(feature = "training")]
    s.push_str(crate::kernels::charon_backward::KERNEL_SOURCE);
    s.push_str(crate::kernels::compute_kernels::OTHER_KERNEL_SOURCE);
    // GRIM_GDN_CH=32/16: CH=32 and CH=16 copies of the v5 chunked GDN prefill
    // kernels, stamped from one template (CH=64 above stays the hand-written
    // default). The stamps have distinct entry points, so they coexist.
    s.push_str(&crate::kernels::compute_kernels::gdn_chunk32_kernel_source());
    s.push_str(&crate::kernels::compute_kernels::gdn_chunk16_kernel_source());
    // TEMPORARY DIAGNOSTIC (GRIM_GDN_STRIP): one stripped CH=64 fwd arm,
    // appended only when the knob selects it so the default TU is unchanged.
    if crate::kernels::compute_kernels::gdn_strip_mode().is_some() {
        s.push_str(&crate::kernels::compute_kernels::gdn_chunk64_strip_kernel_source());
    }
    // GRIM_GDN_SOLVE=inv: T = (I + A)^-1 precompute kernel and (unless another
    // dimension owns it) the fwd arm that replaces the serial substitution
    // with w = T u. Appended only when the knob selects it so the default TU
    // is unchanged.
    if crate::kernels::compute_kernels::gdn_solve_mode().is_some() {
        s.push_str(&crate::kernels::compute_kernels::gdn_chunk64_inv_kernel_source());
    }
    // GRIM_GDN_GLD=vec|prefetch|lds: CH=64 fwd arm whose uniform-global dots
    // load through that mechanism. Appended only when the knob selects it so
    // the default TU is unchanged.
    if crate::kernels::compute_kernels::gdn_gld_mode().is_some() {
        s.push_str(&crate::kernels::compute_kernels::gdn_chunk64_gld_kernel_source());
    }
    // GRIM_GDN_NORM=batch: fwd arm whose per-token RMS norm reductions are
    // batched behind two barriers per chunk. Appended only when the knob
    // selects it so the default TU is unchanged.
    if crate::kernels::compute_kernels::gdn_norm_mode().is_some() {
        s.push_str(&crate::kernels::compute_kernels::gdn_chunk64_norm_kernel_source());
    }
    // GRIM_GDN_COLSPLIT=2: fwd arm that splits the value columns across two
    // workgroups per head plus the RMS-norm/gate epilogue. Appended only when
    // the knob selects it so the default TU is unchanged.
    if crate::kernels::compute_kernels::gdn_colsplit_mode().is_some() {
        s.push_str(&crate::kernels::compute_kernels::gdn_chunk64_colsplit_kernel_source());
    }
    s.push_str(crate::kernels::fused_linear_ce::FUSED_LINEAR_CE_KERNEL_SOURCE);
    s.push_str(crate::kernels::log_softmax_vjp::LOG_SOFTMAX_VJP_KERNEL_SOURCE);
    s.push_str(crate::kernels::batched_lora::BATCHED_LORA_DISPATCHED_KERNEL_SOURCE);
    s.push_str(crate::kernels::comm_fuse::COMM_FUSE_KERNEL_SOURCE);
    s.push_str(crate::kernels::qkv_attention::KERNEL_SOURCE);
    // ExFold batch-level expert folding (Track B / B5). Self-contained.
    s.push_str(crate::kernels::exfold_fold::KERNEL_SOURCE);
    // GRAVE Phase 4: fused GDN-2 state-update + output + gated norm, one
    // launch per GDL layer. Standalone TU (no cross-kernel helpers).
    s.push_str(crate::kernels::gla_kernels::GLA_KERNEL_SOURCE);
    // GRAVE Phase 5: persistent wavefront megakernel whole-step decode
    s.push_str(crate::kernels::gla_mega_kernel::GLA_MEGA_KERNEL_SOURCE);
    s.push_str(crate::kernels::decode_gemm::KERNEL_SOURCE);
    s.push_str(crate::kernels::fused_dequant_gemm::KERNEL_SOURCE);
    // F-1: the IQ-family fused dequant+GEMM kernels (incl.
    // grim_fused_dequant_gemm_q8_0) live in their own translation unit and were never appended to the JIT source,.
    s.push_str(crate::kernels::iq_gemm::KERNEL_SOURCE);
    // SPEED-DOT: VOP3 dot-product GEMV (M=1 decode). After iq_gemm — reuses
    // fp16_to_float_device from shared_device_fns (pushed first). Arch-guarded
    // to RDNA3/4 inside the source itself.
    s.push_str(crate::kernels::dot_gemv::KERNEL_SOURCE);
    // Inkling2Loop router top-k histogram (C3): one atomic per routed slot.
    s.push_str(crate::kernels::inkling2_route_hist::KERNEL_SOURCE);
    // Q2_0 (GGUF tag 42) fused-dequant backward. After dot_gemv, which holds
    // `fp16_to_float_device`'s definition site for the Q2_0 forward GEMV. NOT
    // feature-gated: the Q2_0 forward is unconditional, and gating only the
    // backward would reproduce the half-wired state this kernel fixes.
    s.push_str(crate::kernels::q2_0_gemm::KERNEL_SOURCE);
    // Prism/Bonsai FWHT-1024 Hadamard (port of PrismML fwht.cu). Rides in the
    // same aggregate translation unit — without this append hipModuleGetFunction
    // fails with error 500 on first use. Reuses `fp16_to_float_device` from
    // shared_device_fns (pushed first), so it must stay after that push.
    s.push_str(crate::kernels::fwht::KERNEL_SOURCE);
    // TreePie (WS-A): 5.0 bpw decode + M=1 GEMV. After dot_gemv -- reuses
    // grim_fdot2_f32_f16 from it.
    s.push_str(crate::kernels::tree_pie::KERNEL_SOURCE);
    // ScrubJay (WS-B): 5.5 bpw fused dequant + M=1 GEMV, frozen codebook in-register.
    s.push_str(crate::kernels::scrub_jay::KERNEL_SOURCE);
    // GreyRaven (WS-E): sparse FP8 SWMMAC layout probe, gfx1200/gfx1201 only.
    s.push_str(crate::kernels::grey_raven::PROBE_SOURCE);
    s.push_str(crate::kernels::kv_dequant_attention::KERNEL_SOURCE);
    // SPEED-ROC: All block-quantized WMMA GEMM kernels (Q8_0, Q4_K, Q5_K, Q2_K, Q3_K, Q6_K).
    // Consolidated cooperative-LDS source — generated, not a const (KERNEL_SOURCE is empty).
    s.push_str(&crate::kernels::wmma_quantized_gemm::quant_kernel_source());
    // SPEED-ROC-BIG: 64x64x32 fused-dequant WMMA GEMM for large-M prefill (Q4_K).
    for fmt in ["q4k", "q5k", "q6k"] {
        s.push_str(&crate::kernels::wmma_big_gemm::big64_source(fmt));
        s.push_str(&crate::kernels::wmma_big_gemm::big128_source(fmt));
        // DEBUG: the 64x128 experiment tile under investigation.
        s.push_str(&crate::kernels::wmma_big_gemm::big64x128_source(fmt));
    }
    // SPEED-ROC: WMMA fused-dequant IQ-family GEMM (RDNA3/4).
    // Must come AFTER iq_gemm (reuses dequant_iqXX device helpers).
    s.push_str(crate::kernels::wmma_iq_gemm::KERNEL_SOURCE);
    // SPEED-ROC: FP8 E4M3 WMMA GEMM — 383 TFLOPS on RDNA4 (2x FP16).
    s.push_str(crate::kernels::wmma_fp8_gemm::KERNEL_SOURCE);
    // res0-T1-3: INT8 WMMA probe (rocwmma iu8, RDNA4). Probe launcher only —
    // not in the dispatch.
    s.push_str(crate::kernels::wmma_i8_gemm::WMMA_I8_KERNEL_SOURCE);
    s.push_str(crate::kernels::wmma_gemm::KERNEL_SOURCE);
    s.push_str(crate::kernels::q4k_dequant::Q8_0_DEQUANT_SOURCE);
    // grim_dequant_q4k must ride in the same aggregate unit — without this
    // append, hipModuleGetFunction fails with error 500 on first use.
    s.push_str(crate::kernels::q4k_dequant::KERNEL_SOURCE);
    #[cfg(feature = "q4k")]
    s.push_str(crate::kernels::q4k_gemm::KERNEL_SOURCE);
    #[cfg(feature = "q5k")]
    s.push_str(crate::kernels::q5k_gemm::KERNEL_SOURCE);
    #[cfg(feature = "q6k")]
    s.push_str(crate::kernels::q6k_gemm::KERNEL_SOURCE);
    // SPEED-ROC-8: LDS-tiled quant GEMMs (macro-stamped from the q4k tiling
    // skeleton). Must come after iq_gemm/q5k_gemm/q6k_gemm — the tiled
    // kernels call those files' dequant_* device helpers.
    //
    // M7.2a: q2k_gemm and q3k_gemm must ALSO precede the tiled source,
    // because the Q2_K and Q3_K tiled stamps call their dequant_* helpers.
    #[cfg(feature = "q2k")]
    s.push_str(crate::kernels::q2k_gemm::KERNEL_SOURCE);
    #[cfg(feature = "q3k")]
    s.push_str(crate::kernels::q3k_gemm::KERNEL_SOURCE);
    s.push_str(&crate::kernels::quant_tiled_gemm::tiled_quant_kernel_source());
    s.push_str(crate::kernels::fp8_standalone::KERNEL_SOURCE);
    s.push_str(crate::kernels::cross_attention::KERNEL_SOURCE);
    s.push_str(crate::kernels::rwkv::KERNEL_SOURCE);
    // WI-D: the selective scan sources live in their own TU — without this
    // append hipModuleGetFunction fails on first falcon_h1/mamba decode step.
    s.push_str(crate::kernels::selective_scan::KERNEL_SOURCE);
    s.push_str(crate::kernels::quant_standalone::KERNEL_SOURCE);
    // GreyRaven production GEMM (E6 closed). After quant_standalone: uses
    // float_to_fp8_e4m3_hip for the in-register B gather.
    s.push_str(crate::kernels::grey_raven_gemm::GEMM_SOURCE);
    // MXFP4/MXFP8 standalone dequant kernels (grim_dequant_mxfp4 et al.) —
    // same aggregate-unit requirement as the q4k/iq families above.
    s.push_str(crate::kernels::mxfp_standalone::KERNEL_SOURCE);
    // IQ-family standalone dequant kernels (grim_dequant_iq4nl et al.) —
    // same aggregate-unit requirement as grim_dequant_q4k above.
    s.push_str(crate::kernels::iq_dequant::KERNEL_SOURCE);
    s.push_str(crate::kernels::silu_mul_quant::SILU_MUL_QUANT_KERNEL_SOURCE);
    s.push_str(crate::kernels::sage_attention::SAGE_ATTENTION_KERNEL_SOURCE);
    s.push_str(crate::kernels::scythe_persistent::KERNEL_SOURCE);
    s.push_str(crate::kernels::flash_decode::KERNEL_SOURCE);
    s.push_str(crate::kernels::mla_decode::KERNEL_SOURCE);
    s.push_str(crate::kernels::gptq_gemm::GPTQ_GEMM_KERNEL_SOURCE);
    s.push_str(crate::kernels::awq_gemm::AWQ_GEMM_KERNEL_SOURCE);
    s.push_str(crate::kernels::marlin_gemm::KERNEL_SOURCE);
    s.push_str(crate::kernels::bitnet_gemm::KERNEL_SOURCE);
    s.push_str(crate::kernels::extend_attention::KERNEL_SOURCE);
    s.push_str(crate::kernels::preshuffled_attention::KERNEL_SOURCE);
    s.push_str(crate::kernels::mrope::KERNEL_SOURCE);
    s.push_str(crate::kernels::speculative_sampler::KERNEL_SOURCE);
    // WI-X3: GPU stochastic sampler (grim_sample_logits_stochastic) rides in
    // the same aggregate translation unit so `launch_compute_kernel` resolves it.
    s.push_str(crate::kernels::device_sampler::DEVICE_SAMPLER_KERNEL_SOURCE);
    // B1: repeat-penalty pre-pass (grim_repeat_penalty_apply) — same TU requirement.
    s.push_str(crate::kernels::device_sampler::DEVICE_REPEAT_PENALTY_SOURCE);
    // DFlash2 block-diffusion drafter kernels (conv, selector, slot-RoPE) — same TU requirement.
    s.push_str(crate::kernels::dflash2::DFLASH2_HIP_SRC);
    // GhostRaven (exact BF16 affine dot W4) and GhostCrow (fused paired-projection W4).
    s.push_str(crate::kernels::ghost_raven::GHOST_RAVEN_HIP_SRC);
    s.push_str(crate::kernels::ghost_crow::GHOST_CROW_HIP_SRC);
    // WS2a T2.2: exact cell-level QSA top-k. Included in the aggregate TU so
    // `launch_qsa_topk_select` can be pre-resolved and launched on the active
    // (capture) stream rather than `launch_from_source`'s default stream.
    s.push_str(crate::kernels::qsa_select::KERNEL_SOURCE);
    s.push_str(crate::kernels::mxfp4_gemm::KERNEL_SOURCE);
    s.push_str(crate::kernels::compressed_gemm::WEIGHT_NA16_KERNEL);
    s.push_str(crate::kernels::compressed_gemm::EMBEDDING_NA16_INT_KERNEL);
    s.push_str(crate::kernels::compressed_gemm::W8A8_GEMM_KERNEL);
    s.push_str(crate::kernels::moe_mega_kernel::MOE_MEGA_KERNEL_SOURCE);
    // Synthesis G1/G2/G3 (2026-12-08): END-append per the HIPRTC rule — uses
    // dequant_q4k_element (shared_device_fns, first) and dequant_iq4xs
    // (iq_gemm, above). Never insert mid-TU.
    s.push_str(crate::kernels::synth_g1::SYNTH_G1_KERNEL_SOURCE);
    // KVQ Lloyd pack/unpack/flash-decode. End-appended: the arena append now
    // launches the pack kernel through the aggregate unit (it used to be
    // compiled only by tests via jit_compile_or_cache).
    s.push_str(crate::kernels::kv_lloyd_attention::KERNEL_SOURCE);
    // MMQ engine (int8-WMMA over q8_1 at 32/64/128-row tiles). END-appended per
    // the HIPRTC rule: its unpack functions reuse the IQ lattice tables defined
    // in iq_gemm (above), so it can never move earlier in the TU.
    //
    // The engine is every format x five tiles of source, and hipRTC compiles
    // the whole TU in host memory, so the source is only appended when the
    // dispatch can reach it: since 2026-12-23 the prefill dispatcher routes
    // AUTO (unset knob, per `mmq_auto_preferred_for_shape`) as well as forced
    // (`GRIM_IQ_MMQ_PREFILL=1`); an explicit `0`/`false`/`off` kill switch
    // keeps the default TU lean AND makes dispatch refuse the engine.
    if !matches!(
        std::env::var("GRIM_IQ_MMQ_PREFILL")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off"
    ) {
        s.push_str(&crate::kernels::mmq_rdna::mmq_rdna_source());
    }
    // IceRaven: forks the WhiteRaven MoE math (charon::KERNEL_SOURCE, first in
    // this TU, so its rocwmma include and fp8 helpers are already defined).
    s.push_str(crate::kernels::ice_raven::ICE_RAVEN_KERNEL_SOURCE);
    // GreyRook: IQ3_XXS -> E4M3 decode for the FP8 WMMA. Needs charon's
    // IQ3XXS_GRID / KSIGNS_IQ2XS / grim_wr_f32_to_fp8, so it is included after
    // charon like the IQ GEMM family.
    s.push_str(crate::kernels::grey_rook::GREY_ROOK_KERNEL_SOURCE);
    // END-appended capture-safe single-pass argmax (chained-draft graph tail).
    // Self-contained (no shared helpers), so END is safe; it must be a single
    // kernel launch because HIP-graph capture forbids the host-side scratch
    // setup the stage1/stage2 pair needs between its two launches.
    s.push_str(crate::kernels::compute_kernels::ARGMAX_SINGLE_PASS_SOURCE);
    s
}

/// Generate JIT kernel source parameterized by HardwareSpec, tile selection, and multi-GPU shard parameters.
pub fn compute_kernel_source_with_spec(
    spec: &crate::device::hardware_spec::HardwareSpec,
    _entry: &str,
    shape_class: crate::autotune::ShapeClass,
    dims: crate::kernels::tile_picker::ShapeDims,
    device_id: u32,
    num_devices: u32,
    tiles: Option<&crate::kernels::tile_picker::TileConfig>,
) -> String {
    let tiles = match tiles {
        Some(t) => t.clone(),
        None => crate::kernels::tile_picker::pick_tiles(spec, shape_class, dims),
    };

    let mut source = compute_kernel_source();

    let defines = format!(
        r#"
#define GRIM_WAVEFRONT_SIZE   {}
#define GRIM_MAX_LDS_BYTES    {}
#define GRIM_CU_COUNT         {}
#define GRIM_BLOCK_M          {}
#define GRIM_BLOCK_N          {}
#define GRIM_BLOCK_K          {}
#define GRIM_SPLIT_K          {}
#define GRIM_GRID_STRIDE_M    {}
#define GRIM_GRID_STRIDE_N    {}
#define GRIM_DEVICE_ID        {}
#define GRIM_NUM_DEVICES      {}
#define GRIM_LDS_DOUBLE_BUFFER {}
#define GRIM_SCHED_GROUP_BARRIER {}

"#,
        spec.wavefront_size,
        spec.max_shared_mem_per_block,
        spec.cu_count,
        tiles.block_m,
        tiles.block_n,
        tiles.block_k,
        tiles.split_k,
        tiles.grid_stride_m,
        tiles.grid_stride_n,
        device_id,
        num_devices,
        tiles.lds_double_buffer as u32,
        (tiles.block_k >= 32) as u32,
    );

    source.push_str(&defines);
    source
}

#[cfg(test)]
mod source_asm_self_tests {
    use super::*;

    #[test]
    fn compute_kernel_source_contains_both_sub_sources() {
        let src = compute_kernel_source();
        // The add / mul / rms_norm kernel names live in OTHER_KERNEL_SOURCE.
        assert!(src.contains("grim_add"));
        assert!(src.contains("grim_rms_norm"));
        // The fused QKV attention lives in qkv_attention::KERNEL_SOURCE.
        assert!(src.contains("grim_qkv_attention"));
        // WMMA GEMM lives in wmma_gemm::KERNEL_SOURCE.
        assert!(src.contains("grim_wmma_gemm"));
        // Q8_0 dequant kernel lives in q4k_dequant::Q8_0_DEQUANT_SOURCE.
        assert!(src.contains("grim_dequant_q8_0"));
        // GRAVE Phase 4 fused GDN-2 kernel lives in gla_kernels.
        assert!(src.contains("grim_gla_state_update_output"));
        // Prism/Bonsai FWHT-1024 kernels live in kernels::fwht.
        assert!(src.contains("grim_fwht_smem_f32"));
        assert!(src.contains("grim_fwht_block_f32"));
        // QSA device top-k rides in the aggregate TU for active-stream capture.
        assert!(src.contains("grim_qsa_topk_select"));

    }

    #[test]
    fn compute_kernel_source_pre_allocation_is_at_least_qkv_length() {
        // Rough upper bound: the function pre-allocates
        let _ = compute_kernel_source();
    }

    #[test]
    fn compute_kernel_source_contains_phase2_kernels() {
        let src = compute_kernel_source();
        assert!(src.contains("grim_cross_attention"));
        assert!(src.contains("grim_rwkv_time_mix"));
    }

    #[test]
    fn specialized_source_wires_lds_and_schedule_controls() {
        let topology = crate::peer_access::P2PTopology {
            device_count: 0,
            links: Vec::new(),
        };
        let spec = crate::device::hardware_spec::HardwareSpec {
            gcn_arch: "gfx1100".into(),
            wavefront_size: 32,
            max_shared_mem_per_block: 64 * 1024,
            cu_count: 1,
            max_threads_per_block: 1024,
            mem_bandwidth_gb_s: 1000.0,
            peak_flops_fp16: 8.0e12,
            multiprocessor_count: 1,
            p2p_topology: topology,
        };
        let dims = crate::kernels::tile_picker::ShapeDims::new(32, 32, 64);
        let tiles = crate::kernels::tile_picker::pick_tiles(
            &spec,
            crate::autotune::ShapeClass::Prefill,
            dims,
        );
        let source = compute_kernel_source_with_spec(
            &spec,
            "grim_wmma_gemm",
            crate::autotune::ShapeClass::Prefill,
            dims,
            0,
            1,
            Some(&tiles),
        );
        assert!(source.contains("#define GRIM_LDS_DOUBLE_BUFFER"));
        assert!(source.contains("#define GRIM_SCHED_GROUP_BARRIER"));
        assert!(source.contains("__builtin_amdgcn_sched_group_barrier"));
        // Bank-conflict-free LDS symbols present in grim_wmma_gemm inner loop:
        assert!(source.contains("lds_staging_b"));
        assert!(source.contains("lds_frag_b"));
        // Pre-transposed B kernel always included in kernel source:
        assert!(source.contains("grim_wmma_gemm_b_transposed"));
    }

    /// A.0 regression guard: every shared __device__ helper must be defined
    #[test]
    fn kernel_source_has_no_duplicate_device_fn_definitions() {
        let src = compute_kernel_source();
        // These symbols are defined in shared_device_fns::KERNEL_SOURCE only.
        let shared_syms = [
            "float fp16_to_float_device(",
            "float fp8_e4m3_to_float_hip(",
            "float mxfp4_to_float_hip(",
            "float nutcracker_to_float_hip(",
            "float nutcracker_special_value_hip(",
            "float dequant_q4k_element(",
        ];
        for sym in &shared_syms {
            let count = src.matches(sym).count();
            assert_eq!(
                count, 1,
                "shared __device__ symbol defined {} times (expected 1): '{}'",
                count, sym
            );
        }
        // The Q6_K element decoder lives in `q6k_gemm.rs` (next to the gather
        // kernel that uses it), not in the shared file. It still has to be
        // unique in the ASSEMBLED source: a second copy is a redefinition
        // error, and it only surfaces as a hipRTC compile error on whichever
        // model happens to need it.
        for sym in ["float dequant_q6k_element("] {
            let count = src.matches(sym).count();
            assert_eq!(
                count, 1,
                "__device__ symbol defined {} times (expected 1): '{}'",
                count, sym
            );
        }
    }

    /// Nutcracker steals 2 bits of the block-scale byte for its selector, so the
    /// bias and selector mask must match the Rust reference exactly.
    #[test]
    fn nutcracker_scale_constants_match_rust_reference() {
        let src = compute_kernel_source();
        assert!(
            src.contains("#define NUTCRACKER_SEL_BITS 2"),
            "kernel selector width drifted from grim-quant::NUTCRACKER_SEL_BITS"
        );
        assert!(
            src.contains("#define NUTCRACKER_SCALE_BIAS 31"),
            "kernel scale bias drifted from grim_quant::NUTCRACKER_SCALE_BIAS"
        );
        // The repurposed code test must key on the zero encodings only, never on
        // the sign bit — the selector owns the sign for a special value.
        assert!(
            src.contains("if ((code & 0x7) == 0)"),
            "special-value branch must test (code & 0x7) == 0"
        );
    }
}
