//! Quantization operations and quantized GEMM dispatch for `RocmDevice`.

//! IQ-quant (iq2xxs..iq4xs) fused dequant GEMMs + generic elementwise dequant dispatch.

use std::ffi::c_void;

use grim_tensor::error::{Error, Result};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, arg};

/// Threads per block for a standalone IQ dequant kernel.
///
/// Load-bearing, and NOT uniform across the family. Each kernel is declared
/// `__launch_bounds__` for exactly the thread count its own geometry needs:
/// the 256-element super-blocks (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
/// IQ4_XS) need 64 threads x 4 elements each, but IQ4_NL's llama.cpp block is
/// `QK4_NL = 32` weights (ggml-common.h), so it needs 8 x 4 = 32.
///
/// Launching an `__launch_bounds__(8)` kernel with 64 threads per block is
/// rejected by the runtime, and it rejects it as a bare
/// `hipErrorLaunchFailure` (719) naming neither the kernel's launch bounds nor
/// the thread count that broke them -- which is why this used to sit in the
/// shared launcher as a hardcoded 64 and took the whole IQ4_NL path down with
/// it.
const IQ_SUPERBLOCK_THREADS: u32 = 64;
const IQ4_NL_BLOCK_THREADS: u32 = 8;

impl RocmDevice {
    pub(crate) fn launch_dequant_iq2xxs(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq2xxs",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    pub(crate) fn launch_dequant_iq2xs(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq2xs",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    pub(crate) fn launch_dequant_iq2s(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq2s",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    pub(crate) fn launch_dequant_iq3xxs(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq3xxs",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    pub(crate) fn launch_dequant_iq3s(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq3s",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// IQ4_NL: 18 bytes per **32** weights, so 8 threads per block -- not the
    /// family's 64.
    pub(crate) fn launch_dequant_iq4nl(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq4nl",
            packed_storage,
            out_storage,
            n_blocks,
            IQ4_NL_BLOCK_THREADS,
        )
    }

    pub(crate) fn launch_dequant_iq4xs(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq4xs",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Direct F16 dequantization of IQ4_NL for prefill rocBLAS GEMM.
    /// Uses 64 threads per workgroup covering 8 blocks (256 elements).
    pub(crate) fn launch_dequant_iq4nl_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        let grid_blocks = n_blocks.div_ceil(8);
        self.launch_generic_dequant_with_grid(
            "grim_dequant_iq4nl_f16",
            packed_storage,
            out_storage,
            n_blocks,
            grid_blocks,
            64,
        )
    }

    /// Direct F16 dequantization of IQ4_XS for prefill rocBLAS GEMM.
    pub(crate) fn launch_dequant_iq4xs_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq4xs_f16",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Direct F16 dequantization of IQ3_S for prefill rocBLAS GEMM.
    pub(crate) fn launch_dequant_iq3s_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq3s_f16",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Direct F16 dequantization of IQ2_XS for the prefill dequant + F16 WMMA
    /// GEMM route.
    pub(crate) fn launch_dequant_iq2xs_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq2xs_f16",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Direct F16 dequantization of IQ2_XXS for the prefill dequant + F16 WMMA
    /// GEMM route.
    pub(crate) fn launch_dequant_iq2xxs_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq2xxs_f16",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Direct F16 dequantization of IQ2_S for the prefill dequant + F16 WMMA
    /// GEMM route.
    pub(crate) fn launch_dequant_iq2s_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq2s_f16",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Direct F16 dequantization of IQ3_XXS for the prefill dequant + F16 WMMA
    /// GEMM route.
    pub(crate) fn launch_dequant_iq3xxs_f16(
        &self,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
    ) -> Result<*mut c_void> {
        self.launch_generic_dequant(
            "grim_dequant_iq3xxs_f16",
            packed_storage,
            out_storage,
            n_blocks,
            IQ_SUPERBLOCK_THREADS,
        )
    }

    /// Generic helper for standalone dequant kernels that take (packed, out,
    /// n_blocks).
    ///
    /// `threads_per_block` is a parameter, not a constant, because it must
    /// match each kernel's `__launch_bounds__` and that is per-kernel. Every
    /// caller states its own kernel's contract at the call site, where the
    /// kernel name is in view, so a future format with a different block width
    /// cannot inherit the wrong one by omission.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_generic_dequant(
        &self,
        name: &str,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
        threads_per_block: u32,
    ) -> Result<*mut c_void> {
        let packed_ptr = packed_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{}: packed has no device ptr", name)))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{}: out has no device ptr", name)))?;
        if threads_per_block == 0 {
            return Err(Error::Backend(format!(
                "{name}: threads_per_block must be non-zero"
            )));
        }
        let grid_x: u32 = n_blocks
            .try_into()
            .map_err(|_| Error::Backend(format!("{}: grid overflow", name)))?;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(threads_per_block, 1, 1);
        let mut packed = packed_ptr;
        let mut out = out_ptr;
        let mut n_blk = n_blocks as i32;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        self.launch_compute_kernel(
            name,
            grid_dim,
            block_dim,
            &mut [arg(&mut packed), arg(&mut out), arg(&mut n_blk)],
        )
    }

    pub(crate) fn launch_generic_dequant_with_grid(
        &self,
        name: &str,
        packed_storage: &RocmStorage,
        out_storage: &RocmStorage,
        n_blocks: usize,
        grid_x: usize,
        threads_per_block: u32,
    ) -> Result<*mut c_void> {
        let packed_ptr = packed_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{}: packed has no device ptr", name)))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{}: out has no device ptr", name)))?;
        if threads_per_block == 0 {
            return Err(Error::Backend(format!(
                "{name}: threads_per_block must be non-zero"
            )));
        }
        let grid_u32: u32 = grid_x
            .try_into()
            .map_err(|_| Error::Backend(format!("{}: grid overflow", name)))?;
        let grid_dim = HipDim3::new(grid_u32, 1, 1);
        let block_dim = HipDim3::new(threads_per_block, 1, 1);
        let mut packed = packed_ptr;
        let mut out = out_ptr;
        let mut n_blk = n_blocks as i32;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        self.launch_compute_kernel(
            name,
            grid_dim,
            block_dim,
            &mut [arg(&mut packed), arg(&mut out), arg(&mut n_blk)],
        )
    }

    /// res0-T1 A/B wrapper for IQ2_XXS fused dequant GEMM.
    pub fn launch_fused_dequant_gemm_iq2xxs_stock_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq2xxs(a, b, out, m, n, k)
    }

    pub(crate) fn launch_fused_dequant_gemm_iq2xxs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // v2 (block-outer decode, LDS codebook) is bitwise equal to the grouped
        // kernel and beats the LDS-tiled kernel up to m=4 (N=16384 K=4096:
        // 2.78x m=1, 2.59x m=2, 6.10x m=4; a tie at m=8, then the tiled kernel
        // wins 2.3x at m=16 and 6x+ by m=256). Prefill keeps the tiled path.
        if m <= 4 && k % 256 == 0 {
            return self.launch_fused_deq_gemm_simple(
                "grim_fused_dequant_gemm_iq2xxs_v2",
                a,
                b,
                out,
                m,
                n,
                k,
                1,
            );
        }
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. Measured against the LDS-tiled fused
        // kernel (N=16384 K=4096): 2.3x at m=33, 2.9x m=64, 5.4-5.9x m=128,
        // 7.8-8.5x m=256; output rel L2 2.5e-4 (F16 weight rounding, the same
        // trade the K prefill route makes). Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 256 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq2xxs")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        if Self::iq_ldstile_enabled() && m >= 4 && n >= 16 && k % 256 == 0 {
            return self.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                "grim_fused_dequant_gemm_iq2xxs_ldstile",
                a,
                b,
                None,
                out,
                m,
                n,
                k,
            );
        }
        // D2-2: group-hoisted kernel; scalar entry kept as the parity oracle.
        if matches!(
            std::env::var("GRIM_IQ_WMMA").as_deref(),
            Ok("1" | "true" | "on")
        ) && m >= 16
            && k % 256 == 0
        {
            return self.launch_wmma_fused_dequant_iq2xxs(a, b, out, m, n, k);
        }
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq2xxs_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Scalar IQ2XXS oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq2xxs_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq2xxs", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq2xxs(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq2xxs",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    /// res0-T1 A/B wrapper for IQ2_XS fused dequant GEMM.
    pub fn launch_fused_dequant_gemm_iq2xs_stock_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq2xs(a, b, out, m, n, k)
    }

    pub(crate) fn launch_fused_dequant_gemm_iq2xs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // v2 (block-outer decode, LDS codebook) is bitwise equal to the grouped
        // kernel and beats it at every measured m; it also beats the LDS-tiled
        // kernel up to m=4 (N=16384 K=4096: 2.44x m=1, 2.57x m=2, 2.08x m=4)
        // while m=8 is a tie and the tiled kernel wins from m=16 (0.74x -> 0.30x
        // at m=256). Prefill keeps the tiled path.
        if m <= 4 && k % 256 == 0 {
            return self.launch_fused_deq_gemm_simple(
                "grim_fused_dequant_gemm_iq2xs_v2",
                a,
                b,
                out,
                m,
                n,
                k,
                1,
            );
        }
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. Measured against the LDS-tiled fused
        // kernel (N=16384 K=4096): 2.1x at m=33, 3.0x m=64, 5.9x m=128, 8.5-9.0x
        // m=256; output rel L2 2.5e-4 (F16 weight rounding, the same trade the
        // K prefill route makes). Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 256 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq2xs")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        if Self::iq_ldstile_enabled() && m >= 4 && n >= 16 && k % 256 == 0 {
            return self.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                "grim_fused_dequant_gemm_iq2xs_ldstile",
                a,
                b,
                None,
                out,
                m,
                n,
                k,
            );
        }
        // D2-2: group-hoisted kernel; scalar entry kept as the parity oracle.
        if matches!(
            std::env::var("GRIM_IQ_WMMA").as_deref(),
            Ok("1" | "true" | "on")
        ) && m >= 16
            && k % 256 == 0
        {
            return self.launch_wmma_fused_dequant_iq2xs(a, b, out, m, n, k);
        }
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq2xs_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Scalar IQ2XS oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq2xs_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq2xs", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq2xs(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq2xs",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    /// res0-T1 A/B launcher: the codebook-cache LDS variant of the IQ2_S
    /// grouped kernel. NOT the production dispatch.
    pub fn launch_fused_dequant_gemm_iq2s_lds_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if matches!(
            std::env::var("GRIM_IQ_WMMA").as_deref(),
            Ok("1" | "true" | "on")
        ) && m >= 16
            && k % 256 == 0
        {
            return self.launch_wmma_fused_dequant_iq2s(a, b, out, m, n, k);
        }
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq2s_grouped_lds",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// res0-T1 A/B wrapper: the PRODUCTION IQ2_S decode leg (grouped).
    pub fn launch_fused_dequant_gemm_iq2s_stock_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq2s(a, b, out, m, n, k)
    }

    pub(crate) fn launch_fused_dequant_gemm_iq2s(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 256 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq2s")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        if Self::iq_ldstile_enabled() && m >= 4 && n >= 16 && k % 256 == 0 {
            return self.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                "grim_fused_dequant_gemm_iq2s_ldstile",
                a,
                b,
                None,
                out,
                m,
                n,
                k,
            );
        }
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq2s_grouped_lds",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Scalar IQ2_S oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq2s_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq2s", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq2s(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq2s",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    /// res0-T1 A/B launcher: the codebook-cache LDS variant of the IQ3_XXS
    /// grouped kernel. NOT the production dispatch.
    pub fn launch_fused_dequant_gemm_iq3xxs_lds_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if matches!(
            std::env::var("GRIM_IQ_WMMA").as_deref(),
            Ok("1" | "true" | "on")
        ) && m >= 16
            && k % 256 == 0
        {
            return self.launch_wmma_fused_dequant_iq3xxs(a, b, out, m, n, k);
        }
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq3xxs_grouped_lds",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// WMMA+LDS IQ3_XXS GEMM (`grim_fused_dequant_gemm_iq3xxs_wmma_lds`):
    /// tensor-core MACs with the 64-row shared dequant. Not bitwise vs the
    /// scalar path (f16 dequant), so it is a bakeoff arm behind
    /// `GRIM_IQ_TILE_SHAPE=wmma`.
    pub fn launch_fused_dequant_gemm_iq3xxs_wmma_lds_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend("iq3xxs_wmma_lds: a has no device ptr".into()))?;
        let b_ptr = b
            .device_ptr
            .ok_or_else(|| Error::Backend("iq3xxs_wmma_lds: b has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("iq3xxs_wmma_lds: out has no device ptr".into()))?;
        let grid_x: u32 = n
            .div_ceil(16)
            .try_into()
            .map_err(|_| Error::Backend("iq3xxs_wmma_lds: grid overflow".into()))?;
        let grid_y: u32 = m
            .div_ceil(64)
            .try_into()
            .map_err(|_| Error::Backend("iq3xxs_wmma_lds: grid overflow".into()))?;
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_fused_dequant_gemm_iq3xxs_wmma_lds",
            HipDim3::new(grid_x, grid_y, 1),
            HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// res0-T1 A/B wrapper: the PRODUCTION IQ3_XXS decode leg (grouped).
    pub fn launch_fused_dequant_gemm_iq3xxs_stock_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq3xxs(a, b, out, m, n, k)
    }

    pub(crate) fn launch_fused_dequant_gemm_iq3xxs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if matches!(std::env::var("GRIM_IQ_TILE_SHAPE").as_deref(), Ok("wmma")) && k % 256 == 0 {
            return self.launch_fused_dequant_gemm_iq3xxs_wmma_lds_for_ab(a, b, out, m, n, k);
        }
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 256 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq3xxs")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        if Self::iq_ldstile_enabled() && m >= 4 && n >= 16 && k % 256 == 0 {
            return self.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                Self::iq3xxs_ldstile_kernel(),
                a,
                b,
                None,
                out,
                m,
                n,
                k,
            );
        }
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq3xxs_grouped_lds",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Master switch for the LDS-tiled IQ forward GEMMs. Default off until the
    /// 27B TTFT win is measured; per-quant kernels are bitwise-equal variants.
    fn iq_ldstile_enabled() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // DEFAULT ON (2026-12-11, 27B GSQ-RCO IQ3_XXS, 301/1001-token prompts):
        // prefill TTFT 13.9s -> 3.0s / 40.3s -> 12.7s (4.2-4.6x) with
        // token-identical greedy output. The iq3xxs arm is bitwise-equal to the
        // grouped kernel by test; the other three use the same dequant formula
        // and accumulation order. GRIM_IQ_LDSTILE=0 restores the old path.
        *V.get_or_init(|| {
            !matches!(
                std::env::var("GRIM_IQ_LDSTILE").as_deref(),
                Ok("0" | "false" | "off")
            )
        })
    }

    /// Same switch and threshold the K formats' prefill dequant + F16 GEMM
    /// route reads (wmma_routing), so the two families cannot drift apart.
    fn iq_prefill_dequant_enabled() -> bool {
        !matches!(
            std::env::var("GRIM_PREFILL_DEQUANT_GEMM").as_deref(),
            Ok("0" | "false" | "off")
        )
    }

    fn iq_prefill_dequant_min_m() -> usize {
        std::env::var("GRIM_PREFILL_DEQUANT_MIN_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(33)
    }

    /// LDS-tiled IQ forward GEMM: 64 rows x 16 cols per CTA, weight block
    /// dequantized once per CTA into LDS for all rows (`kernel` names the
    /// per-quant instantiation, e.g. `grim_fused_dequant_gemm_iq2xs_ldstile`).
    /// `partner = Some(gate)` applies the SwiGLU epilogue at the store.
    pub fn launch_fused_dequant_gemm_iq_ldstile_for_ab(
        &self,
        kernel: &str,
        a: &RocmStorage,
        b: &RocmStorage,
        partner: Option<&RocmStorage>,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq_ldstile_full_for_ab(
            kernel, a, b, partner, None, None, None, out, m, n, k,
        )
    }

    /// Tile shape (rows, cols) of an LDS-tiled IQ kernel instantiation. The
    /// launcher's grid must match the kernel's compile-time tile exactly.
    fn iq_ldstile_shape(kernel: &str) -> (usize, usize, u32) {
        if kernel.ends_with("_t128x16") {
            (128, 16, 1024)
        } else if kernel.ends_with("_t64x32") {
            (64, 32, 1024)
        } else if kernel.ends_with("_t128x32") {
            (128, 32, 1024)
        } else if kernel.ends_with("_t64x64") {
            (64, 64, 1024)
        } else if kernel.ends_with("_t96x16") {
            (96, 16, 512)
        } else if kernel.ends_with("_t96x32") {
            (96, 32, 1024)
        } else if kernel.ends_with("_t96x64") {
            (96, 64, 1024)
        } else if kernel.ends_with("_rc2x2") {
            // Register-blocked bakeoff prototypes: RP=2 rows x CP=2 cols per
            // thread, 64x16 tile, 256 threads.
            (64, 16, 256)
        } else if kernel.ends_with("_rc4x4") {
            // RP=4 x CP=4, 128x32 tile, 256 threads.
            (128, 32, 256)
        } else {
            (64, 16, 1024)
        }
    }

    /// `GRIM_IQ_TILE_SHAPE` selects a bakeoff tile shape for the IQ3_XXS
    /// instantiation (64x16 default; 128x16, 64x32, 128x32, 64x64 variants).
    fn iq3xxs_ldstile_kernel() -> &'static str {
        match std::env::var("GRIM_IQ_TILE_SHAPE").as_deref() {
            Ok("128x16") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t128x16",
            Ok("64x32") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t64x32",
            Ok("128x32") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t128x32",
            Ok("64x64") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t64x64",
            Ok("96x16") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t96x16",
            Ok("96x32") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t96x32",
            Ok("96x64") => "grim_fused_dequant_gemm_iq3xxs_ldstile_t96x64",
            _ => "grim_fused_dequant_gemm_iq3xxs_ldstile",
        }
    }

    /// Full form of the LDS-tiled IQ GEMM launcher: optional SwiGLU epilogue
    /// (`partner`), optional RMS-norm prologue (`norm_w` + `inv_rms`, one
    /// inverse-RMS per activation row) and optional residual-add epilogue
    /// (`residual`, added to the stored value - the GEMM accumulates into the
    /// residual stream). Null-able pointers, one kernel serves every combination.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fused_dequant_gemm_iq_ldstile_full_for_ab(
        &self,
        kernel: &str,
        a: &RocmStorage,
        b: &RocmStorage,
        partner: Option<&RocmStorage>,
        norm_w: Option<&RocmStorage>,
        inv_rms: Option<&RocmStorage>,
        residual: Option<&RocmStorage>,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let (tile_m, tile_n, threads) = Self::iq_ldstile_shape(kernel);
        let a_ptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: a has no device ptr")))?;
        let b_ptr = b
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: b has no device ptr")))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: out has no device ptr")))?;
        let partner_ptr = partner.and_then(|p| p.device_ptr).unwrap_or(0);
        let norm_ptr = norm_w.and_then(|p| p.device_ptr).unwrap_or(0);
        let inv_ptr = inv_rms.and_then(|p| p.device_ptr).unwrap_or(0);
        let res_ptr = residual.and_then(|p| p.device_ptr).unwrap_or(0);
        let grid_x: u32 = n
            .div_ceil(tile_n)
            .try_into()
            .map_err(|_| Error::Backend(format!("{kernel}: grid overflow")))?;
        let grid_y: u32 = m
            .div_ceil(tile_m)
            .try_into()
            .map_err(|_| Error::Backend(format!("{kernel}: grid overflow")))?;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(threads, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut part = partner_ptr;
        let mut nptr = norm_ptr;
        let mut iptr = inv_ptr;
        let mut rptr = res_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            kernel,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut part),
                arg(&mut nptr),
                arg(&mut iptr),
                arg(&mut rptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Scalar IQ3_XXS oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq3xxs_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq3xxs", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq3xxs(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq3xxs",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    /// res0-T1 A/B launcher: the codebook-cache LDS variant of the IQ3_S
    /// grouped kernel. NOT the production dispatch.
    pub fn launch_fused_dequant_gemm_iq3s_lds_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq3s_grouped_lds",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// res0-T1 A/B wrapper: the PRODUCTION IQ3_S decode leg (grouped).
    pub fn launch_fused_dequant_gemm_iq3s_stock_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq3s_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    pub(crate) fn launch_fused_dequant_gemm_iq3s(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Decode fast path: at m == 1, 1-thread-per-column leaves the GPU idle
        // (e.g. at down-proj n=5120, k=17408, each thread serially walks 68 super-blocks).
        // grim_fused_dequant_gemm_iq3s_decode distributes the K/256 super-blocks across
        // 32 lanes of a warp per column, reducing via shuffle.
        if m == 1
            && !matches!(
                std::env::var("GRIM_IQ3S_DECODE").as_deref(),
                Ok("0" | "false" | "off")
            )
        {
            let a_ptr = a.device_ptr.ok_or_else(|| {
                Error::Backend("launch_fused_dequant_gemm_iq3s: a has no device ptr".into())
            })?;
            let b_ptr = b.device_ptr.ok_or_else(|| {
                Error::Backend("launch_fused_dequant_gemm_iq3s: b has no device ptr".into())
            })?;
            let out_ptr = out.device_ptr.ok_or_else(|| {
                Error::Backend("launch_fused_dequant_gemm_iq3s: out has no device ptr".into())
            })?;
            // 64 threads per block (80 blocks at N=5120 across 64 CUs) + LDS codebook
            let grid_x = (n as u32).div_ceil(64);
            let mut aptr = a_ptr;
            let mut bptr = b_ptr;
            let mut optr = out_ptr;
            let mut mm = m as i32;
            let mut nn = n as i32;
            let mut kk = k as i32;
            return self.launch_compute_kernel(
                "grim_fused_dequant_gemm_iq3s_decode",
                HipDim3::new(grid_x, 1, 1),
                HipDim3::new(64, 1, 1),
                &mut [
                    arg(&mut aptr),
                    arg(&mut bptr),
                    arg(&mut optr),
                    arg(&mut mm),
                    arg(&mut nn),
                    arg(&mut kk),
                ],
            );
        }
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 256 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq3s")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        // D2-2: group-hoisted kernel; scalar entry kept as the parity oracle.
        // Re-benchmarked 2026-10-31 with warmup on RDNA4 (iq_lds_codebook_ab):
        // LDS codebook is 1.21x faster at n=4096 (155 vs 188 us) and 1.16x faster
        // at n=17408 (216 vs 250 us). Pre-decode / general dispatch retains grouped.
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq3s_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Scalar IQ3_S oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq3s_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq3s", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_gemm_iq1s(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Prompt tiling when it can pay (see the tiled launcher), else the
        // GROUP-HOISTED kernel (D2-2: grid-index math + IQ1S_GRID load hoisted
        // out of each 8-weight group). Both are bit-identical to the scalar
        // kernel — same values, same ascending accumulation order — which stays
        // reachable for the parity gates via `..._iq1s_scalar`.
        // PROMPT TILING IS MEASURED-NEUTRAL — DEFAULT OFF.
        //
        // `grim_fused_dequant_gemm_iq1s_tiled` stages a dequantized weight tile
        // in LDS and reuses it across TILE_M=16 prompt rows, cutting weight
        // traffic and dequant work 16x. Measured at the production shape
        // (n=17408, k=5120), grouped vs tiled: **m=110 21.7 vs 21.7 ms, m=339
        // 58.5 vs 60.0 ms** — i.e. 0.97-1.00x, no win. The reason: the kernel
        // is COMPUTE-bound (scalar dequant + FMA at ~500 GFLOP/s), not
        // weight-traffic-bound, and tiling does not reduce the FLOP count. The
        // linear growth of prompt cost with m is simply m*n*k FLOPs, not the
        // re-read. The tiled kernel and its bit-exact parity gate are kept as
        // the record of that measurement (and as a base for real vectorization,
        // which must change the accumulation order and therefore needs a
        // tolerance/PPL gate, not the 0.0 parity this one holds).
        // `GRIM_IQ_TILED_M_MIN=<m>` opts in for experiments.
        let tiled_m_min: usize = std::env::var("GRIM_IQ_TILED_M_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        if m >= tiled_m_min && k % 256 == 0 {
            return self.launch_fused_dequant_gemm_iq1s_tiled(a, b, out, m, n, k);
        }
        // MEASURED NEGATIVE — a bit-identical vec4 variant (float4 activation
        // loads, same accumulation order) was tried and REMOVED: 52.0 vs 27.9 ms
        // at m=110 (1.9x SLOWER) and slower at m=1 too, because the eight grid
        // byte extractions cost more than the load issue they saved. Recorded
        // here so it is not re-tried blind. The remaining levers are structural
        // (matrix cores with a vectorized dequant, or a q8_1-act integer dot),
        // both of which change the accumulation order and need a tolerance/PPL
        // gate rather than the 0.0 parity this kernel holds.
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq1s_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Prompt-tiled IQ1_S GEMM: TILE_M prompt rows share one LDS-staged
    /// dequantized weight tile, so weight traffic and dequant work drop by
    /// TILE_M. Grid (ceil(N/16), ceil(M/16)), block 256 (8 waves of 32).
    ///
    /// Only used when it can pay: `m >= TILE_M` (a partial tile wastes
    /// (TILE_M - m) rows of work) and `k % 256 == 0` (super-block layout).
    pub(crate) fn launch_fused_dequant_gemm_iq1s_tiled(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // TILE_M must equal the KERNEL's GRIM_IQ1S_TILE_M (16), not an
        // independently chosen number: the kernel derives m0 from
        // blockIdx.y * TILE_M and assigns row = tid / TILE_N, so a launcher
        // that advances grid.y by 64 while the kernel advances 16 covers only
        // a quarter of the rows it thinks it covers (m=128 wrote rows 0..79 and
        // silently left 80..127 zero) and computes 4x redundant rows. Measured
        // 2026-12-13 (quest Q5). Block = TILE_M * TILE_N = 256 threads.
        const TILE_M: usize = 16;
        const TILE_N: usize = 16;
        let mut aptr = a
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("iq1s_tiled: a has no ptr".into()))?;
        let mut bptr = b
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("iq1s_tiled: b has no ptr".into()))?;
        let mut optr = out
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("iq1s_tiled: out has no ptr".into()))?;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let grid = crate::HipDim3::new(n.div_ceil(TILE_N) as u32, m.div_ceil(TILE_M) as u32, 1);
        let block = crate::HipDim3::new((TILE_M * TILE_N) as u32, 1, 1);
        self.launch_compute_kernel(
            "grim_fused_dequant_gemm_iq1s_tiled",
            grid,
            block,
            &mut [
                crate::arg(&mut aptr),
                crate::arg(&mut bptr),
                crate::arg(&mut optr),
                crate::arg(&mut mm),
                crate::arg(&mut nn),
                crate::arg(&mut kk),
            ],
        )
    }

    /// The original per-weight scalar IQ1_S GEMM, kept as the parity oracle for
    /// the grouped kernel (and as the fallback if the grouped one regresses).
    /// Only the parity gate calls it in-tree, hence the allow.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq1s_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq1s", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_gemm_iq1m(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // D2-2: group-hoisted kernel; scalar entry kept as the parity oracle.
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq1m_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Scalar IQ1_M oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq1m_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq1m", a, b, out, m, n, k, 1)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq1s(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq1s",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    /// Prototype N-split IQ1_S backward (quest Q7): `split` in {1,2,4,8}
    /// selects `grim_fused_dequant_backward_gemm_iq1s_split{split}` with
    /// grid.z = split. dX must be zeroed before a split > 1 launch (the
    /// chunks accumulate with atomicAdd); split = 1 is a plain store.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_backward_gemm_iq1s_split_for_ab(
        &self,
        split: usize,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let name = match split {
            1 => "grim_fused_dequant_backward_gemm_iq1s_split1",
            2 => "grim_fused_dequant_backward_gemm_iq1s_split2",
            4 => "grim_fused_dequant_backward_gemm_iq1s_split4",
            8 => "grim_fused_dequant_backward_gemm_iq1s_split8",
            other => {
                return Err(crate::Error::Backend(format!(
                    "iq1s bwd split: split={other} not in {{1,2,4,8}}"
                )));
            }
        };
        let mut dyp = dy
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("iq1s bwd split: dy has no ptr".into()))?;
        let mut bp = b
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("iq1s bwd split: b has no ptr".into()))?;
        let mut dxp = dx
            .device_ptr
            .ok_or_else(|| crate::Error::Backend("iq1s bwd split: dx has no ptr".into()))?;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        const BLOCK: usize = 256;
        let total = (m as u64) * (k as u64);
        let grid = HipDim3::new(total.div_ceil(BLOCK as u64) as u32, 1, split as u32);
        let block = HipDim3::new(BLOCK as u32, 1, 1);
        self.launch_compute_kernel(
            name,
            grid,
            block,
            &mut [
                arg(&mut dyp),
                arg(&mut bp),
                arg(&mut dxp),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq1m(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq1m",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq3s(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq3s",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    pub(crate) fn launch_fused_dequant_gemm_iq4nl(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. IQ4_NL uses 32-weight blocks, so the
        // dequant block gate is k % 32 == 0. Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 32 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq4nl")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        // v2 (block-outer decode, codebook in LDS) is bitwise equal to the
        // original and measured 9.1-19.6x faster (m=1..256, N=16384 K=4096):
        // .100x/lanes/K1-iq4nl-gemm-v2.md.
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq4nl_v2", a, b, out, m, n, k, 1)
    }

    /// Public A/B wrapper for the reference scalar fused IQ4_NL GEMV.
    pub fn launch_fused_dequant_gemm_iq4nl_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq4nl(a, b, out, m, n, k)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq4nl(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq4nl",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }

    pub(crate) fn launch_fused_dequant_gemm_iq4xs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        // Prefill: dequantize once to F16 and run the F16 WMMA GEMM, the route
        // the K formats already take. Same env policy as that route.
        if Self::iq_prefill_dequant_enabled()
            && m >= Self::iq_prefill_dequant_min_m()
            && n % 16 == 0
            && k % 256 == 0
            && !b.is_released()
        {
            self.launch_iq_prefill_dequant_rocblas_f16(a, b, out, m, n, k, "iq4xs")?;
            // The composite launches several kernels; no single handle applies.
            // Every caller of this launcher discards the returned pointer.
            return Ok(std::ptr::null_mut());
        }
        // D2-2: group-hoisted kernel; scalar entry kept as the parity oracle.
        self.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq4xs_grouped",
            a,
            b,
            out,
            m,
            n,
            k,
            1,
        )
    }

    /// Scalar IQ4_XS oracle for the grouped kernel's parity gate.
    #[cfg(test)]
    pub(crate) fn launch_fused_dequant_gemm_iq4xs_scalar(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_gemm_simple("grim_fused_dequant_gemm_iq4xs", a, b, out, m, n, k, 1)
    }

    /// A/B wrapper around the PRODUCTION IQ4_XS decode leg (the group-hoisted
    /// f32-act `_grouped` kernel), so the dot4-vs-grouped speed gate and the
    /// parity harness drive the same launcher the dispatch runs.
    pub fn launch_fused_dequant_gemm_iq4xs_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_dequant_gemm_iq4xs(a, b, out, m, n, k)
    }

    pub(crate) fn launch_fused_dequant_backward_gemm_iq4xs(
        &self,
        dy: &RocmStorage,
        b: &RocmStorage,
        dx: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_fused_deq_backward_gemm_simple(
            "grim_fused_dequant_backward_gemm_iq4xs",
            dy,
            b,
            dx,
            m,
            n,
            k,
        )
    }
}

#[cfg(test)]
mod iq1s_grouped_parity {
    use grim_tensor::{
        ArithType, BackendStorage, CoreTensorOps, DType, KQuantScheme, MemoryOps, Shape, Storage,
    };

    fn packed_iq3xxs(n: usize, k: usize) -> Vec<u8> {
        // block_iq3_xxs = d(2) + qs(64) + ss(32) = 98 B / 256 weights.
        const BLK: usize = 98;
        let row_bytes = (k / 256) * BLK;
        let mut b = vec![0u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..(k / 256) {
                let off = row * row_bytes + blk * BLK;
                b[off] = 0x00;
                b[off + 1] = 0x3C; // d = 1.0f16
                for i in 2..BLK {
                    b[off + i] = ((row * 53 + blk * 29 + i * 11) & 0xFF) as u8;
                }
            }
        }
        b
    }

    fn packed_iq3s(n: usize, k: usize) -> Vec<u8> {
        // block_iq3_s = d(2) + qs(64) + qh(8) + signs(32) + scales(4) = 110 B / 256.
        const BLK: usize = 110;
        let row_bytes = (k / 256) * BLK;
        let mut b = vec![0u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..(k / 256) {
                let off = row * row_bytes + blk * BLK;
                b[off] = 0x00;
                b[off + 1] = 0x3C; // d = 1.0f16
                for i in 2..BLK {
                    b[off + i] = ((row * 97 + blk * 41 + i * 13) & 0xFF) as u8;
                }
            }
        }
        b
    }

    fn packed_iq2s(n: usize, k: usize) -> Vec<u8> {
        // block_iq2_s = d(2) + qs(32) + signs(32) + qh(8) + scales(8) = 82 B / 256.
        const BLK: usize = 82;
        let row_bytes = (k / 256) * BLK;
        let mut b = vec![0u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..(k / 256) {
                let off = row * row_bytes + blk * BLK;
                b[off] = 0x00;
                b[off + 1] = 0x3C;
                for i in 2..BLK {
                    b[off + i] = ((row * 71 + blk * 23 + i * 5) & 0xFF) as u8;
                }
            }
        }
        b
    }

    fn packed_fixed(n: usize, k: usize, blk_bytes: usize, seed: usize) -> Vec<u8> {
        let row_bytes = (k / 256) * blk_bytes;
        let mut b = vec![0u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..(k / 256) {
                let off = row * row_bytes + blk * blk_bytes;
                b[off] = 0x00;
                b[off + 1] = 0x3C; // d = 1.0f16
                for i in 2..blk_bytes {
                    b[off + i] = ((row * seed + blk * 23 + i * 5) & 0xFF) as u8;
                }
            }
        }
        b
    }

    fn packed_iq2xs(n: usize, k: usize) -> Vec<u8> {
        packed_fixed(n, k, 74, 61)
    }
    fn packed_iq2xxs(n: usize, k: usize) -> Vec<u8> {
        packed_fixed(n, k, 66, 43)
    }

    fn packed_iq4xs(n: usize, k: usize) -> Vec<u8> {
        packed_fixed(n, k, 136, 29)
    }

    fn packed_iq1m(n: usize, k: usize) -> Vec<u8> {
        packed_fixed(n, k, 56, 37)
    }

    fn packed_iq1s(n: usize, k: usize) -> Vec<u8> {
        // Deterministic fabricated bytes in the real IQ1_S layout
        // (block_iq1_s = 2 + 32 + 16 = 50 B / 256 weights). Values are
        // arbitrary; the gate compares two KERNELS, not two values.
        const BLK: usize = 50;
        let row_bytes = (k / 256) * BLK;
        let mut b = vec![0u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..(k / 256) {
                let off = row * row_bytes + blk * BLK;
                b[off] = 0x00;
                b[off + 1] = 0x3C; // d = 1.0f16
                for i in 2..BLK {
                    b[off + i] = ((row * 131 + blk * 17 + i * 7) & 0xFF) as u8;
                }
            }
        }
        b
    }

    /// D2-2 gate: the group-hoisted IQ1_S GEMM must be BIT-IDENTICAL to the
    /// scalar per-weight kernel it replaces (same dequant values, same
    /// ascending accumulation order). Any drift here is a kernel bug, not
    /// reduction-order noise.
    #[test]
    fn grouped_iq1s_gemm_matches_the_scalar_kernel() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let _lock = crate::device::util::gpu_test_lock();
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] device 0 unavailable");
            return;
        };
        for (scheme, blk_bytes, packer) in [
            (
                KQuantScheme::IQ1S,
                50usize,
                packed_iq1s as fn(usize, usize) -> Vec<u8>,
            ),
            (KQuantScheme::IQ3XXS, 98usize, packed_iq3xxs),
            (KQuantScheme::IQ3S, 110usize, packed_iq3s),
            (KQuantScheme::IQ2S, 82usize, packed_iq2s),
            (KQuantScheme::IQ2XS, 74usize, packed_iq2xs),
            (KQuantScheme::IQ2XXS, 66usize, packed_iq2xxs),
            (KQuantScheme::IQ4XS, 136usize, packed_iq4xs),
            (KQuantScheme::IQ1M, 56usize, packed_iq1m),
        ] {
            let _ = blk_bytes;
            let dt = DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(scheme),
            };
            for (n, k) in [(64usize, 512usize), (256, 5120)] {
                let bytes = packer(n, k);
                let w_box = dev
                    .from_cpu_bytes(&bytes, &Shape::new(vec![n, k]), dt.clone())
                    .expect("packed weight");
                let w = w_box
                    .as_any()
                    .downcast_ref::<crate::RocmStorage>()
                    .expect("RocmStorage");
                let act: Vec<f32> = (0..k).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
                let a_box = dev
                    .from_cpu(&act, &Shape::new(vec![1, k]), DType::F32)
                    .expect("act");
                let a = a_box
                    .as_any()
                    .downcast_ref::<crate::RocmStorage>()
                    .expect("RocmStorage");
                let out_scalar_box = dev
                    .zeros(&Shape::new(vec![1, n]), DType::F32)
                    .expect("out alloc");
                let out_grouped_box = dev
                    .zeros(&Shape::new(vec![1, n]), DType::F32)
                    .expect("out alloc");
                let out_scalar = out_scalar_box
                    .as_any()
                    .downcast_ref::<crate::RocmStorage>()
                    .expect("RocmStorage");
                let out_grouped = out_grouped_box
                    .as_any()
                    .downcast_ref::<crate::RocmStorage>()
                    .expect("RocmStorage");
                match scheme {
                    KQuantScheme::IQ1S => {
                        dev.launch_fused_dequant_gemm_iq1s_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq1s(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                    KQuantScheme::IQ3XXS => {
                        dev.launch_fused_dequant_gemm_iq3xxs_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq3xxs(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                    KQuantScheme::IQ3S => {
                        dev.launch_fused_dequant_gemm_iq3s_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq3s_stock_for_ab(
                            &a,
                            &w,
                            &out_grouped,
                            1,
                            n,
                            k,
                        )
                        .expect("grouped launch");
                    }
                    KQuantScheme::IQ2S => {
                        dev.launch_fused_dequant_gemm_iq2s_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq2s(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                    KQuantScheme::IQ2XS => {
                        dev.launch_fused_dequant_gemm_iq2xs_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq2xs(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                    KQuantScheme::IQ2XXS => {
                        dev.launch_fused_dequant_gemm_iq2xxs_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq2xxs(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                    KQuantScheme::IQ4XS => {
                        dev.launch_fused_dequant_gemm_iq4xs_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq4xs(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                    _ => {
                        dev.launch_fused_dequant_gemm_iq1m_scalar(&a, &w, &out_scalar, 1, n, k)
                            .expect("scalar launch");
                        dev.launch_fused_dequant_gemm_iq1m(&a, &w, &out_grouped, 1, n, k)
                            .expect("grouped launch");
                    }
                }
                dev.synchronize();
                let s = out_scalar.to_cpu_vec_f32().expect("scalar readback");
                let g = out_grouped.to_cpu_vec_f32().expect("grouped readback");
                assert_eq!(s.len(), g.len());
                let mut worst = 0.0f32;
                let mut worst_i = 0usize;
                for (i, (x, y)) in s.iter().zip(g.iter()).enumerate() {
                    let d = (x - y).abs();
                    if d > worst {
                        worst = d;
                        worst_i = i;
                    }
                }
                eprintln!(
                    "[iq-grouped-parity] {scheme:?} n={n} k={k}: worst abs {worst:.3e} at {worst_i}"
                );
                assert!(
                    worst <= 1e-6,
                    "grouped {scheme:?} GEMM diverges from the scalar kernel: worst {worst:.3e} at \
                 {worst_i} (scalar {}, grouped {})",
                    s[worst_i],
                    g[worst_i]
                );
            }
        }
    }

    #[test]
    fn iq3s_decode_kernel_matches_grouped_oracle_within_tolerance() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let _lock = crate::device::util::gpu_test_lock();
        let dev = crate::device::roc_device::RocmDevice::try_new(0).expect("device");
        // Test 27B down_proj shape (n=5120, k=17408) where 68 super-blocks are reduced across warp lanes
        let (n, k) = (5120usize, 17408usize);
        let block_bytes = 110;
        let blocks = (n * k) / 256;
        let mut seed = 0xD3C0DEu64;
        let mut rand_byte = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u8
        };
        let mut bytes = vec![0u8; blocks * block_bytes];
        for b in 0..blocks {
            let offset = b * block_bytes;
            // Valid fp16 scale
            bytes[offset] = 0x00;
            bytes[offset + 1] = 0x3c; // 1.0 in fp16
            for i in 2..block_bytes {
                bytes[offset + i] = rand_byte();
            }
        }
        let dt = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ3S),
        };
        let w_box = dev
            .from_cpu_bytes(&bytes, &Shape::new(vec![n, k]), dt)
            .expect("packed weight");
        let w = w_box
            .as_any()
            .downcast_ref::<crate::RocmStorage>()
            .expect("RocmStorage");
        let act: Vec<f32> = (0..k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let a_box = dev
            .from_cpu(&act, &Shape::new(vec![1, k]), DType::F32)
            .expect("act");
        let a = a_box
            .as_any()
            .downcast_ref::<crate::RocmStorage>()
            .expect("RocmStorage");

        let out_decode_box = dev
            .zeros(&Shape::new(vec![1, n]), DType::F32)
            .expect("out decode");
        let out_oracle_box = dev
            .zeros(&Shape::new(vec![1, n]), DType::F32)
            .expect("out oracle");
        let out_decode = out_decode_box
            .as_any()
            .downcast_ref::<crate::RocmStorage>()
            .unwrap();
        let out_oracle = out_oracle_box
            .as_any()
            .downcast_ref::<crate::RocmStorage>()
            .unwrap();

        // Run default (routes to grim_fused_dequant_gemm_iq3s_decode when m==1)
        dev.launch_fused_dequant_gemm_iq3s(a, w, out_decode, 1, n, k)
            .expect("launch decode");

        // Run grouped oracle via A/B stock launcher
        dev.launch_fused_dequant_gemm_iq3s_stock_for_ab(a, w, out_oracle, 1, n, k)
            .expect("launch oracle");
        dev.synchronize();

        let got_decode = out_decode.to_cpu_vec_f32().expect("read decode");
        let got_oracle = out_oracle.to_cpu_vec_f32().expect("read oracle");
        assert_eq!(got_decode.len(), n);

        let scale = got_oracle
            .iter()
            .fold(0f32, |x, v| x.max(v.abs()))
            .max(1e-6);
        let mut max_abs_diff = 0.0f32;
        for i in 0..n {
            let diff = (got_decode[i] - got_oracle[i]).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
        }
        let max_rel_to_max = max_abs_diff / scale;
        eprintln!(
            "[iq3s_decode_test] n={n} k={k}: max_abs_diff={max_abs_diff:.4e}, scale={scale:.4e}, rel_to_max={max_rel_to_max:.4e}"
        );
        // Tolerance gate: relative-to-max deviation <= 1e-3 across 17408-element summation reordering
        assert!(
            max_rel_to_max <= 1e-3,
            "max relative-to-max error {max_rel_to_max} exceeded 1e-3 tolerance gate"
        );
    }

    /// D3-B gate: the PROMPT-TILED IQ1_S kernel (LDS-staged dequant reused
    /// across TILE_M rows) must be bit-identical to the grouped kernel at
    /// prompt shapes, including a PARTIAL final tile (m=40 with TILE_M=16) and
    /// a non-multiple n (the store guard).
    #[test]
    fn tiled_iq1s_gemm_matches_the_grouped_kernel_at_prompt_shapes() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let _lock = crate::device::util::gpu_test_lock();
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] device 0 unavailable");
            return;
        };
        let dt = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ1S),
        };
        // (m, n, k): full tiles, a partial tile row block (40 = 2x16 + 8), a
        // non-multiple n, and the production k.
        for (m, n, k) in [
            (16usize, 64usize, 512usize),
            (40, 48, 512),
            (16, 256, 5120),
            (33, 80, 1024),
        ] {
            let bytes = packed_iq1s(n, k);
            let w_box = dev
                .from_cpu_bytes(&bytes, &Shape::new(vec![n, k]), dt.clone())
                .expect("packed weight");
            let w = w_box
                .as_any()
                .downcast_ref::<crate::RocmStorage>()
                .expect("RocmStorage");
            let act: Vec<f32> = (0..m * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.01)
                .collect();
            let a_box = dev
                .from_cpu(&act, &Shape::new(vec![m, k]), DType::F32)
                .expect("act");
            let a = a_box
                .as_any()
                .downcast_ref::<crate::RocmStorage>()
                .expect("RocmStorage");
            let out_g_box = dev
                .zeros(&Shape::new(vec![m, n]), DType::F32)
                .expect("out alloc");
            let out_t_box = dev
                .zeros(&Shape::new(vec![m, n]), DType::F32)
                .expect("out alloc");
            let out_g = out_g_box
                .as_any()
                .downcast_ref::<crate::RocmStorage>()
                .expect("RocmStorage");
            let out_t = out_t_box
                .as_any()
                .downcast_ref::<crate::RocmStorage>()
                .expect("RocmStorage");
            dev.launch_fused_dequant_gemm_iq1s_scalar(&a, &w, &out_g, m, n, k)
                .expect("grouped launch");
            dev.launch_fused_dequant_gemm_iq1s_tiled(&a, &w, &out_t, m, n, k)
                .expect("tiled launch");
            dev.synchronize();
            let g = out_g.to_cpu_vec_f32().expect("grouped readback");
            let t = out_t.to_cpu_vec_f32().expect("tiled readback");
            let mut worst = 0.0f32;
            let mut at = 0usize;
            for (i, (x, y)) in g.iter().zip(t.iter()).enumerate() {
                let d = (x - y).abs();
                if d > worst {
                    worst = d;
                    at = i;
                }
            }
            eprintln!("[iq1s-tiled-parity] m={m} n={n} k={k}: worst abs {worst:.3e} at {at}");
            assert!(
                worst <= 1e-6,
                "tiled IQ1_S GEMM diverges from the grouped kernel at m={m} n={n} k={k}: \
                 worst {worst:.3e} at {at} (grouped {}, tiled {})",
                g[at],
                t[at]
            );
        }
    }
}
