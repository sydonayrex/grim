//! Quantization operations and quantized GEMM dispatch for `RocmDevice`.

//! Module root: the trait-required `QuantOps` impl, kept whole.

use std::ffi::c_void;
use std::sync::atomic::Ordering;

use grim_tensor::backend::{ComputeHandle, ReadyHandle};
use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, CoreTensorOps, QuantOps, Shape};

use crate::device::roc_device::{
    FUSED_BACKWARD_DISPATCH_STATS, FUSED_FORWARD_DISPATCH_STATS, RocmDevice,
};
use crate::memory::storage::RocmStorage;
use crate::{RocmHandle, arg, dtype_f32};

mod dequant_fp_quants;
mod dequant_host;
mod dequant_iq_quants;
mod dequant_k_quants;
mod dequant_q2_0;
mod gptq_awq;
mod mtp_mrow;
mod mxfp_gemm;
mod quantize_forward;
mod wmma_routing;

#[allow(unused_imports)] // flat public API surface: `device::quant::<method>`
pub use dequant_fp_quants::*;
#[allow(unused_imports)]
pub use dequant_host::*;
#[allow(unused_imports)]
pub use dequant_iq_quants::*;
#[allow(unused_imports)]
pub use dequant_k_quants::*;
#[allow(unused_imports)]
pub use gptq_awq::*;
#[allow(unused_imports)]
pub use mtp_mrow::*;
#[allow(unused_imports)]
pub use mxfp_gemm::*;
#[allow(unused_imports)]
pub use quantize_forward::*;
#[allow(unused_imports)]
pub use wmma_routing::*;

/// Prefill (m >= 64, gfx12) IQ matmul through the MMQ engine when
/// `GRIM_IQ_MMQ_PREFILL` is not explicitly disabled and
/// `mmq_auto_preferred_for_shape` says this format wins at this shape.
/// Reuses the per-device q8_1 buffer and its `(src, m, k)`
/// tag, so sibling projections of one normalized activation quantize once.
/// Returns true when the MMQ arm served the matmul.
///
/// Knob semantics (wired 2026-12-23): unset = AUTO, i.e. the measured
/// static m-windows in `mmq_auto_preferred` (Q2_K/Q4_K/Q5_K m>=64, IQ3_S
/// m<=64, ...) decide — measured 1.01-4.43x wins over dequant+WMMA on
/// gfx1201 (mmq_rdna.rs doc). `0`/`false`/`off` = kill switch back to the
/// dequant+WMMA route. `1`/`true`/`on` = legacy opt-in spelling; the
/// shape table still decides (kept so benches that set `1` and assert a
/// mcut override routes m=64 to the GEMV hold).
///
/// IQ4_NL history (why the auto table decides, not this doc): the
/// 2026-12-13 sweep said the engine wins at every M; the 2026-12-17
/// production-entry measurement said m=64 loses 2.2x (engine 1100.5 us vs
/// legacy 494.2 us); the 2026-12-19 bw-compute Table 4 agreed (13.59 vs
/// 23.97 TF/s at M=512). Two of three measurements + the static table now
/// keep the default fused-dequant route for IQ4_NL.
fn try_mmq_prefill(
    dev: &RocmDevice,
    a_storage: &RocmStorage,
    b_storage: &RocmStorage,
    out_storage: &RocmStorage,
    m: usize,
    n: usize,
    k: usize,
    fmt: crate::kernels::mmq_rdna::MmqFormat,
) -> Result<bool> {
    use crate::kernels::mmq_rdna as eng;
    let knob = std::env::var("GRIM_IQ_MMQ_PREFILL").unwrap_or_default();
    let knob = knob.to_ascii_lowercase();
    let disabled = matches!(knob.as_str(), "0" | "false" | "off");
    if k % 256 != 0
        || !dev.gpu_target.starts_with("gfx12")
        || disabled
        || !eng::mmq_auto_preferred_for_shape(&dev.gpu_target, fmt, m, n, k)
    {
        return Ok(false);
    }
    let q81_bytes = (k / 32) * 36 * m;
    let mut buf_guard = dev.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
    let need_alloc = match buf_guard.as_ref() {
        Some(s) => s.bytes < q81_bytes,
        None => true,
    };
    if need_alloc {
        *buf_guard = Some(RocmStorage::alloc_gpu(
            &Shape::new(vec![q81_bytes]),
            DType {
                arith: ArithType::U8,
                storage: DTypeStorage::Native,
            },
            &dev.allocator,
            dev.ordinal,
        )?);
    }
    let a_prequant = a_storage.dtype().arith == ArithType::U8;
    let act_q81 = buf_guard
        .as_ref()
        .ok_or_else(|| Error::Backend("mmq prefill: act_q81 buf is None".into()))?;
    if !a_prequant {
        let cache_on = !dev.is_capturing() && eager_q81_cache_enabled();
        let mut tag = dev.act_q81_tag.lock().unwrap_or_else(|e| e.into_inner());
        let want_tag = (a_storage.uid, m, k, act_q81.device_ptr.unwrap_or(0) as u64);
        if !cache_on || *tag != want_tag {
            let q_stream = dev.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
            fence_act_quant(dev, q_stream);
            *tag = want_tag;
        }
    }
    let arch = crate::quantization::gcn_arch(&dev.gpu_target);
    let entry = eng::mmq_entry(fmt, arch, m, n);
    let (tm, tn) = eng::mmq_tile(arch, m, n);
    dev.launch_mmq_wmma_for_ab(&entry, act_q81, b_storage, out_storage, m, n, k, tm, tn)?;
    Ok(true)
}

impl QuantOps for RocmDevice {
    fn quantize(
        &self,
        x: &dyn BackendStorage,
        format: grim_tensor::QuantFormat,
    ) -> Result<Box<dyn BackendStorage>> {
        let (out, _handle) = self.quantize_on_device(x, format)?;
        Ok(out)
    }

    fn fused_quant_gemm(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        format: grim_tensor::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.quantized_matmul(a, b, &[], format, out_shape)
    }

    fn quantized_matmul(
        &self,
        a: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        _b_scales: &[f32],
        _format: grim_tensor::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        FUSED_FORWARD_DISPATCH_STATS
            .attempts
            .fetch_add(1, Ordering::Relaxed);
        let a_storage = match a.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => return self.matmul(a, b_packed, out_shape),
        };
        let b_storage = match b_packed.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => return self.matmul(a, b_packed, out_shape),
        };

        let dims = out_shape.dims();
        let (m, n) = match dims.len() {
            2 => (dims[0], dims[1]),
            _ => (
                dims[..dims.len() - 1].iter().product(),
                dims[dims.len() - 1],
            ),
        };
        // A U8 activation is a packed Q8_1 buffer: (k/32)*36 bytes, so its
        // last dim is NOT k. Deriving K from it makes every block loop and
        // B-row stride run 9/8 too far and read B out of bounds (the
        // `n=1024 k=1152` trace and GPU page fault seen when a q81 buffer is
        // routed through this entry). Take K from the weight instead.
        let k = if a_storage.dtype().arith == ArithType::U8 {
            b_storage.shape().dims().last().copied().unwrap_or(0)
        } else {
            a_storage.shape().dims().last().copied().unwrap_or(0)
        };
        if crate::device::util::is_debug_enabled()
            || crate::device::util::knobs::GRIM_QMM_TRACE.is_set()
        {
            eprintln!(
                "[qmm] ordinal={} m={m} n={n} k={k} b_dtype={:?}",
                self.ordinal,
                b_storage.dtype().storage
            );
        }
        // SPEED-ROC: WMMA dispatch threshold; env-overridable (GRIM_WMM_MAX_M).
        let wmma_max_m: usize = self.wmma_max_m;
        // WMMA kernels are wave32-only (rocWMMA on RDNA3/4; wave64 CDNA never qualifies).
        let wave32 = matches!(
            self.props.wavefront_size,
            crate::device::handles::WavefrontSize::W32
        );

        let out_storage = RocmStorage::alloc_gpu(
            out_shape,
            DType {
                arith: ArithType::F32,
                storage: DTypeStorage::Native,
            },
            &self.allocator,
            self.ordinal,
        )?;

        use grim_tensor::{BlockDtype, FloatPackScheme, KQuantScheme};
        match b_storage.dtype().storage {
            DTypeStorage::KQuant(KQuantScheme::Q4K) => {
                // SPEED-DOT: On RDNA3/4, use vector dot4 GEMV for M=1 decode (100% tensor util vs 6.25% for WMMA).
                let is_rdna34 = self.is_rdna34;
                // RDNA2 has V_DOT4_I32_I8 (signed x signed) — same builtin flags
                // as RDNA3/4 sudot4 usage; B operands are all < 128 so the
                // dot4 GEMV is sign-agnostic. WMMA stays RDNA3/4-only.
                // grim_dot4_q4k_q81_gemv was long documented as RDNA2-only:
                // "on RDNA3/4 it mis-computes (scale-shuffle skews)". That claim
                // was never tested, because every parity test for the kernel is
                // itself gated on gfx103x and skips elsewhere -- so the belief
                // could not be refuted by the tests that would have refuted it,
                // and RDNA3/4 fell through to the scalar fused-dequant kernel.
                // That scalar kernel measures 0.2-3.0 GB/s on an RX 9060 XT, so
                // a working vector-dot kernel sat disabled for want of one run of
                // the experiment.
                //
                // tests/dot4_q4k_arch_probe.rs now runs the kernel on whatever
                // device is present. On gfx1200 it agrees with the oracle to
                // 5.5e-3 (k=1024) and 5.9e-3 (k=4096), so it is correct here and
                // the gate is lifted for this arm only. Q5K/Q6K/Q2K/Q3K keep the
                // RDNA2-only gate: the same belief attaches to them, but unlike
                // this one they have not been probed, and a passing test for Q4_K
                // says nothing about them.
                let is_rdna2 = matches!(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    crate::quantization::GcnArch::RDNA2
                );
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::Q4K,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                } else if b_storage.is_released() {
                    self.launch_fused_dequant_gemm_q4k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else if (is_rdna2 || is_rdna34)
                    && m <= 63
                    && !dot_disabled
                    && !b_storage.is_released()
                    && k % 256 == 0
                    && !crate::device::quant::exact_decode_gemv()
                {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_q4k_q81_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let cache_on = !self.is_capturing() && eager_q81_cache_enabled();
                        let mut tag = self.act_q81_tag.lock().unwrap_or_else(|e| e.into_inner());
                        let want_tag =
                            (a_storage.uid, m, k, act_q81.device_ptr.unwrap_or(0) as u64);
                        if !cache_on || *tag != want_tag {
                            let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                            fence_act_quant(self, q_stream);
                            *tag = want_tag;
                        }
                        drop(tag);
                        self.launch_dot4_q4k_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                // 64x64x32 big-tile kernel for large-M prefill: one weight
                // pass per 64 rows instead of ceil(M/16). The previous NOTE
                // here blamed a "pipeline stage handoff" for the inf from K
                // step 2; the real defect was a missing & 0x0F on the
                // high-nibble path of grim_big_deq_q4k (found by dumping the
                // dequant's own intermediates — d/sc/qs bytes were all
                // correct, the nibble was a 28-bit shift). Partial tiles are
                // masked in-kernel.
                // MEASURED (tests/midm_crossover.rs, gfx1201 RX 9070 XT, median
                // of 25, device-synced): the 64x128 WMMA big tile beats
                // dequant+rocBLAS f16 at m = 64..112 on both [4096,5120] and
                // [5120,17408] -- e.g. m=64 591 vs 732 us on the small shape,
                // m=112 2072 vs 3271 us on the large one. At m=128 the shapes
                // disagree (rocBLAS wins on [4096,5120], big64x128 on
                // [5120,17408]), so m >= 128 stays with rocBLAS. The big-tile
                // branch further down still owns m = 33..63.
                } else if is_rdna34 && m >= 64 && m <= 112 && n % 128 == 0 && k % 256 == 0 {
                    self.launch_wmma_big64x128_q4k(a_storage, b_storage, &out_storage, m, n, k)?;
                } else if matches!(self.gpu_target.as_str(), "gfx1201" | "gfx1200")
                    && m >= 64
                    && k % 256 == 0
                    && kquant_dequant_prefill_enabled()
                    && (self.gpu_target != "gfx1200" || kquant_dequant_prefill_gfx1200_enabled())
                {
                    self.launch_iq_prefill_dequant_rocblas_f16(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        "q4k",
                    )?;
                } else if is_rdna34 && m >= 33 && n % 128 == 0 && k % 256 == 0 {
                    self.launch_wmma_big64x128_q4k(a_storage, b_storage, &out_storage, m, n, k)?;
                } else if is_rdna34 && m >= 128 && n % 64 == 0 && k % 256 == 0 {
                    self.launch_wmma_big128_q4k(a_storage, b_storage, &out_storage, m, n, k)?;
                    if crate::device::util::knobs::GRIM_BIG_GEMM_TRACE.is_set() {
                        eprintln!("[big-gemm] Q4K m={m} n={n} k={k} -> launch_wmma_big128_q4k");
                    }
                } else if is_rdna34 && m >= 33 && n % 64 == 0 && k % 256 == 0 {
                    self.launch_wmma_big_q4k(a_storage, b_storage, &out_storage, m, n, k)?;
                    if crate::device::util::knobs::GRIM_BIG_GEMM_TRACE.is_set() {
                        eprintln!("[big-gemm] Q4K m={m} n={n} k={k} -> launch_wmma_big_q4k");
                    }
                } else if is_rdna34 && wmma_quant_path_ok(wave32, m, n, k, 256) {
                    self.launch_wmma_fused_dequant_q4k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.launch_fused_dequant_gemm_q4k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::Q5K) => {
                let is_rdna34 = self.is_rdna34;
                // RDNA2 has V_DOT4_I32_I8 (signed x signed) — same builtin flags
                // as RDNA3/4 sudot4 usage; B operands are all < 128 so the
                // dot4 GEMV is sign-agnostic. WMMA stays RDNA3/4-only.
                // Gate lifted for RDNA3/4 on measured evidence. The comment that
                // used to sit here claimed this kernel "mis-computes on RDNA3/4
                // (scale-shuffle skews)", and named grim_dot4_q4k_q81_gemv in this
                // Q5K arm -- a copy-paste slip. The claim was never tested:
                // every parity test for these kernels is itself gfx103x-gated and
                // returns early elsewhere, so it could not be refuted by the tests
                // meant to refute it, and RDNA3/4 fell through to the scalar
                // fused-dequant path instead.
                //
                // tests/dot4_q4k_arch_probe.rs now runs each of these kernels on
                // whatever device is present. On gfx1200 this one agrees with the
                // oracle to 1.8e-3 (k=256). Q5_K/Q6_K fixtures come from grim's
                // own packers; Q2_K/Q3_K have dequantizers but no packers (those
                // formats arrive from GGUF), so their fixtures are structurally-valid
                // synthesized superblocks, asserted to dequantize to finite weights
                // before use. The stock kernels are correct here; the Q4_K
                // GRIM_DOT4_FAST variant is not (1.0 relative error) and stays off.
                let is_rdna2 = matches!(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    crate::quantization::GcnArch::RDNA2
                );
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                // DECODE FAST PATH: u4 lanes before the dot4 GEMV (2.2 ms
                // per launch measured vs 70 us for the lane kernel). The
                // lanes write out_storage directly; the arm falls through to
                // the shared return.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::Q5K,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                } else if b_storage.is_released() {
                    self.launch_fused_dequant_gemm_q4k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else if (is_rdna2 || is_rdna34)
                    && m <= 63
                    && !dot_disabled
                    && !b_storage.is_released()
                    && k % 256 == 0
                    && !crate::device::quant::exact_decode_gemv()
                {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_q5k_q81_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let cache_on = !self.is_capturing() && eager_q81_cache_enabled();
                        let mut tag = self.act_q81_tag.lock().unwrap_or_else(|e| e.into_inner());
                        let want_tag =
                            (a_storage.uid, m, k, act_q81.device_ptr.unwrap_or(0) as u64);
                        if !cache_on || *tag != want_tag {
                            let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                            fence_act_quant(self, q_stream);
                            *tag = want_tag;
                        }
                        drop(tag);
                        self.launch_dot4_q5k_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else if matches!(self.gpu_target.as_str(), "gfx1201" | "gfx1200")
                    && m >= 64
                    && k % 256 == 0
                    && kquant_dequant_prefill_enabled()
                    && (self.gpu_target != "gfx1200" || kquant_dequant_prefill_gfx1200_enabled())
                {
                    self.launch_iq_prefill_dequant_rocblas_f16(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        "q5k",
                    )?;
                } else if is_rdna34 && m >= 33 && n % 128 == 0 && k % 256 == 0 {
                    self.launch_wmma_big64x128_q5k(a_storage, b_storage, &out_storage, m, n, k)?;
                } else if is_rdna34 && m >= 128 && n % 64 == 0 && k % 256 == 0 {
                    self.launch_wmma_big128_q5k(a_storage, b_storage, &out_storage, m, n, k)?;
                    if crate::device::util::knobs::GRIM_BIG_GEMM_TRACE.is_set() {
                        eprintln!("[big-gemm] Q5K m={m} n={n} k={k} -> launch_wmma_big128_q5k");
                    }
                } else if is_rdna34 && m >= 33 && n % 64 == 0 && k % 256 == 0 {
                    self.launch_wmma_big_q5k(a_storage, b_storage, &out_storage, m, n, k)?;
                    if crate::device::util::knobs::GRIM_BIG_GEMM_TRACE.is_set() {
                        eprintln!("[big-gemm] Q5K m={m} n={n} k={k} -> launch_wmma_big_q5k");
                    }
                } else if is_rdna34 && wmma_quant_path_ok(wave32, m, n, k, 16) {
                    self.launch_wmma_fused_dequant_q5k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.launch_fused_dequant_gemm_q5k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::GsqRco3p5) => {
                // CityCrow: GSQ-RCO (tag 81) is the densest K-quant in the tree
                // at 2.25 bpw (18 B per 64 weights), and `V_DOT8_I32_IU4`
                // consumes 4-bit lanes -- so feeding it the packed blocks
                // directly would inflate to 4.0 bpw, 1.78x the bytes, throwing
                // away the format's only property. Instead the resident packed
                // tensor stays at 2.25 bpw and `repack_to_u4_lanes` pays the
                // 4.0 bpw conversion once, at first use, then the existing
                // `grim_dot8_w4a4_gemv` serves it with no second GEMV.
                //
                // The conversion D2Hs and allocates, so it must not run under
                // HIP graph capture (`hipMemcpy` sync + alloc poison capture).
                // `u4_lane_weights` memoizes per (pointer, bytes, shape), so the
                // eager path pays it once per weight, not once per launch.
                //
                // Arch first, then K: on a non-gfx12 card the GPU is the
                // problem, and a "K must be divisible by 128" message would
                // mislead. `w4a4_ostquant_supported` is the same gate the
                // `W4A4OstQuant` arm below uses, for the same kernel.
                crate::quantization::w4a4_ostquant_supported(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    k,
                )
                .map_err(Error::Backend)?;
                // Capture-safe as of the rms_norm_into Int8PerChannel fix
                // (see the twin note in gemm_launchers linear_decode_into).
                let lanes = self.u4_lane_weights(b_storage, n, k, KQuantScheme::GsqRco3p5)?;
                self.launch_w4a4_ostquant_gemv(
                    a_storage,
                    lanes.qweight_rocm()?,
                    lanes.scales_rocm()?,
                    lanes.zeros_rocm()?,
                    &out_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q2_0) => {
                // Upstream GGUF Q2_0 (tag 42) x Q8_0 GEMV, ported from
                // llama.cpp `ggml_vec_dot_q2_0_q8_0_generic`.
                //
                // Scalar integer MAC rather than the V_DOT4 path the Q8_0 arm
                // uses: the weight's 2-bit codes are packed 4-per-byte and must
                // be unpacked before any dot instruction sees them, so there is
                // no 4-wide int8 operand to hand `sudot4`. The win is that the
                // weight is never expanded to f32 -- 14.6 GB of expert bank
                // stays packed in VRAM.
                //
                // A weight block pairs with exactly two activation blocks, so K
                // must be 64-aligned; otherwise fall through to plain matmul,
                // matching the generic `_` arm below.
                //
                // `wave32` is required, not an optimisation. The kernel lives
                // inside dot_gemv.rs's `#if defined(__gfx1030__) ... ||
                // __gfx1201__` guard, so on CDNA (wave64) it is never compiled
                // and the launch would fail at module lookup with a bare
                // "kernel not found". That is a loud failure, not silent
                // corruption -- but it is the wrong kind of loud, so gate it
                // here and take the generic path instead.
                if wave32 && k % 64 == 0 && !Self::is_fp16_activation(a_storage) {
                    let q80_bytes = (k / 32) * 34 * m;
                    let mut buf_guard = self.act_q80_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q80_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &Shape::new(vec![q80_bytes]),
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let act_q80 = buf_guard
                        .as_ref()
                        .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                    let _ = self.launch_quant_q8_0(a_storage, act_q80, m * k)?;
                    self.launch_dot4_q2_0_q80_gemv(act_q80, b_storage, &out_storage, m, n, k)?;
                } else {
                    return self.matmul(a, b_packed, out_shape);
                }
            }
            DTypeStorage::Block(BlockDtype::Pq2_0) => {
                // Task 10.5: Prism PQ2_0 (tag 142, Ternary-2) x Q8_0 GEMV —
                // geometry clone of the Q2_0 arm at 128-weight blocks. Same
                // wave32 requirement, K must be 128-aligned.
                if !wave32 || k % 128 != 0 {
                    return self.matmul(a, b_packed, out_shape);
                }
                // Parity mode (GRIM_PQ2_F32ACT=1): skip the q8_0 activation
                // quantize and run the f32-act GEMV twin. The act quantize is
                // the last per-GEMV numeric error on this path (~1e-3 rel);
                // it compounds across layers x steps until near-tie logits
                // reorder (Gate D t18 flip). Slower by design: 4x activation
                // bytes through the dot4 kernel.
                let pq2_f32act = matches!(
                    crate::device::util::knobs::GRIM_PQ2_F32ACT.get(),
                    Ok("1" | "true" | "on")
                );
                if pq2_f32act {
                    if a_storage.dtype().arith != ArithType::F32 {
                        return Err(Error::Backend(
                            "quantized_matmul: GRIM_PQ2_F32ACT requires f32 activation".into(),
                        ));
                    }
                    self.launch_dot4_pq2_0_f32act_gemv(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                if Self::is_fp16_activation(a_storage) {
                    return self.matmul(a, b_packed, out_shape);
                }
                let q80_bytes = (k / 32) * 34 * m;
                let mut buf_guard = self.act_q80_buf.write().unwrap_or_else(|e| e.into_inner());
                let need_alloc = match buf_guard.as_ref() {
                    Some(s) => s.bytes < q80_bytes,
                    None => true,
                };
                if need_alloc {
                    *buf_guard = Some(RocmStorage::alloc_gpu(
                        &Shape::new(vec![q80_bytes]),
                        DType {
                            arith: ArithType::U8,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?);
                }
                let act_q80 = buf_guard
                    .as_ref()
                    .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                let _ = self.launch_quant_q8_0(a_storage, act_q80, m * k)?;
                self.launch_dot4_pq2_0_q80_gemv(act_q80, b_storage, &out_storage, m, n, k)?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q6K) => {
                let is_rdna34 = self.is_rdna34;
                // RDNA2 has V_DOT4_I32_I8 (signed x signed) — same builtin flags
                // as RDNA3/4 sudot4 usage; B operands are all < 128 so the
                // dot4 GEMV is sign-agnostic. WMMA stays RDNA3/4-only.
                // Gate lifted for RDNA3/4 on measured evidence. The comment that
                // used to sit here claimed this kernel "mis-computes on RDNA3/4
                // (scale-shuffle skews)", and named grim_dot4_q4k_q81_gemv in this
                // Q6K arm -- a copy-paste slip. The claim was never tested:
                // every parity test for these kernels is itself gfx103x-gated and
                // returns early elsewhere, so it could not be refuted by the tests
                // meant to refute it, and RDNA3/4 fell through to the scalar
                // fused-dequant path instead.
                //
                // tests/dot4_q4k_arch_probe.rs now runs each of these kernels on
                // whatever device is present. On gfx1200 this one agrees with the
                // oracle to 1.7e-5 (k=256). Q5_K/Q6_K fixtures come from grim's
                // own packers; Q2_K/Q3_K have dequantizers but no packers (those
                // formats arrive from GGUF), so their fixtures are structurally-valid
                // synthesized superblocks, asserted to dequantize to finite weights
                // before use. The stock kernels are correct here; the Q4_K
                // GRIM_DOT4_FAST variant is not (1.0 relative error) and stays off.
                let is_rdna2 = matches!(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    crate::quantization::GcnArch::RDNA2
                );
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                // M7.2e: the Q6_K dot4 leg is ON by default. The reason it
                // was off ("not bit-exact at production shapes: rel 3.2e-3 /
                // max_abs 1.5 on the Xing4.0-29B lm_head") is REFUTED by
                // measurement on the REAL 27B tensors.
                //
                // The cited number was a RELATIVE error whose denominator is
                // a near-zero logit: a 27B's logits are O(1) and most of a
                // 248320-row head's outputs land near zero, so dividing by
                // |logit| explodes. Measured on the real Q4_K_M 27B's
                // output.weight (Q6_K, n=248320, k=5120) with the real
                // bytes, comparing the dot4 kernel against the host dequant
                // dotted with the SAME q8_1 codes the kernel consumed:
                //
                //   A. the kernel's OWN error   Q6_K 9.6e-8 rms-rel (absmax
                //      2.6e-7)   Q5_K 1.2e-3   Q4_K 1.3e-3
                //   B. vs the f32-activation oracle
                //      Q6_K 3.6e-3   Q5_K 3.7e-3   Q4_K 3.9e-3
                //
                // So the Q6_K dot4 kernel is the ONLY numerically exact
                // K-quant dot4 kernel: Q6_K has no dmin term, so it never
                // rounds the q8_1 block's stored f16 sum the way the Q4_K and
                // Q5_K kernels do. And the production error (B) is the Q8_1
                // ACTIVATION quantization, which the Q5_K leg (131 of the
                // 27B's tensors) and the Q4_K leg already carry by default at
                // the same magnitude.
                //
                // What it buys, on the real lm_head shape (n=248320,
                // k=5120, 1.04 GB of weights): the dot4 GEMV runs at 78.5
                // GB/s against the exact path's 4.9 GB/s — the exact path
                // spends ~213 ms per token on this ONE tensor, the dot4 leg
                // ~13 ms.
                //
                // The escape hatch is now an opt-OUT (GRIM_Q6K_DOT4=0) so
                // both can still be A/B'd in ONE binary, and "the oracle got
                // better" is not the same claim as "the model got better".
                //
                // The LM HEAD is excluded from the leg
                // (`kquant_dot4_ok_for`): the head's output IS the token, and
                // the measured top-1 margin (0.0096 .. 0.497 over eight real
                // hidden states) is often smaller than the leg's logit error
                // (0.028). Inside a body tensor that error is diluted over
                // 64 layers; in the head it is the answer.
                let q6k_dot4_ok = !matches!(
                    crate::device::util::knobs::GRIM_Q6K_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::Q6K,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                } else if q6k_dot4_ok
                    && (is_rdna2 || is_rdna34)
                    // Verify window (m<=8) allowed for BOTH body and LM head:
                    // the launcher serves m=1..8 with the SAME per-row kernel as
                    // m=1 (grid.y=m, independent CTAs), bitwise identical by
                    // construction - the property tests/mtp_window_kernel_parity.rs
                    // requires for lossless MTP. The weight-sharing rows/multi
                    // arms (which round differently) are opt-in via
                    // GRIM_MTP_WINDOW_MULTI=1. Measured at the 27B head shape
                    // (248320x5120 Q6_K): the m>=2 16-row WMMA tile was 9.8-10x
                    // an m=1 head; the per-row f32act window is m x m=1.
                    && (m == 1 || m <= 8)
                    && !dot_disabled
                    && k % 256 == 0
                    && !crate::device::quant::exact_decode_gemv()
                {
                    if crate::device::quant::kquant_dot4_ok_for(n) {
                        // Body tensor: dot4 with Q8_1 activations (fast, Q8_1 act
                        // error is acceptable inside the body — diluted over 64 layers).
                        let q81_bytes = (k / 32) * 36 * m;
                        let shape = Shape::new(vec![q81_bytes]);
                        let mut buf_guard =
                            self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                        let need_alloc = match buf_guard.as_ref() {
                            Some(s) => s.bytes < q81_bytes,
                            None => true,
                        };
                        if need_alloc {
                            *buf_guard = Some(RocmStorage::alloc_gpu(
                                &shape,
                                DType {
                                    arith: ArithType::U8,
                                    storage: DTypeStorage::Native,
                                },
                                &self.allocator,
                                self.ordinal,
                            )?);
                        }
                        let a_prequant = a_storage.dtype().arith == ArithType::U8;
                        if a_prequant {
                            drop(buf_guard);
                            self.launch_dot4_q6k_q81_gemv(
                                a_storage,
                                b_storage,
                                &out_storage,
                                m,
                                n,
                                k,
                            )?;
                        } else {
                            let act_q81 = buf_guard
                                .as_ref()
                                .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                            let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                            fence_act_quant(self, q_stream);
                            self.launch_dot4_q6k_q81_gemv(
                                act_q81,
                                b_storage,
                                &out_storage,
                                m,
                                n,
                                k,
                            )?;
                        }
                    } else {
                        // LM HEAD (n >= 65536): dot4 with f32 activations (fast,
                        // exact activations — head output IS the token, so no
                        // Q8_1 quantization error allowed). Falls back to the
                        // exact fused-dequant leg (~4.9 GB/s) when dot4 can't
                        // run (m > 1, k % 256 != 0, etc.).
                        //
                        // A/B (2026-12-08): the m=1 head is the #1 kernel by
                        // total GPU time in both real-model profiles (2648 us
                        // on the 9B, 3283 us on the MTP probe). The m=2 head
                        // already uses grim_wmma_fused_dequant_q6k (807 us), so
                        // this gate tests the same WMMA kernel at m=1.
                        let head_wmma = matches!(
                            crate::device::util::knobs::GRIM_Q6K_HEAD_WMMA.get(),
                            Ok("1" | "true" | "on")
                        );
                        // A/B (2026-12-08): the exact-f32 head is 767 GFLOP/s
                        // (~7% of the card's fp32 peak), so the <=100 us bar is
                        // unreachable in fp32 (2 GFLOP at 100 us = 20 TFLOPS >
                        // fp32 peak). The int8 dot4 (q81) arm is the only
                        // existing kernel with the throughput; test it here
                        // with the same token-parity check before any default
                        // change (the head errors matter because the output IS
                        // the token).
                        let head_q81 = matches!(
                            crate::device::util::knobs::GRIM_Q6K_HEAD_Q81.get(),
                            Ok("1" | "true" | "on")
                        );
                        if head_wmma && m == 1 && n % 64 == 0 && k % 64 == 0 {
                            self.launch_wmma_fused_dequant_q6k(
                                a_storage,
                                b_storage,
                                &out_storage,
                                m,
                                n,
                                k,
                            )?;
                        } else if head_q81 && m == 1 && k % 256 == 0 {
                            let q81_bytes = (k / 32) * 36 * m;
                            let shape = Shape::new(vec![q81_bytes]);
                            let mut buf_guard =
                                self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                            let need_alloc = match buf_guard.as_ref() {
                                Some(s) => s.bytes < q81_bytes,
                                None => true,
                            };
                            if need_alloc {
                                *buf_guard = Some(RocmStorage::alloc_gpu(
                                    &shape,
                                    DType {
                                        arith: ArithType::U8,
                                        storage: DTypeStorage::Native,
                                    },
                                    &self.allocator,
                                    self.ordinal,
                                )?);
                            }
                            let a_prequant = a_storage.dtype().arith == ArithType::U8;
                            if a_prequant {
                                drop(buf_guard);
                                self.launch_dot4_q6k_q81_gemv(
                                    a_storage,
                                    b_storage,
                                    &out_storage,
                                    m,
                                    n,
                                    k,
                                )?;
                            } else {
                                let act_q81 = buf_guard.as_ref().ok_or_else(|| {
                                    Error::Backend("quant buf_guard is None".into())
                                })?;
                                let q_stream =
                                    self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                                fence_act_quant(self, q_stream);
                                self.launch_dot4_q6k_q81_gemv(
                                    act_q81,
                                    b_storage,
                                    &out_storage,
                                    m,
                                    n,
                                    k,
                                )?;
                            }
                        } else {
                            self.launch_dot4_q6k_f32act_gemv_for_ab(
                                a_storage,
                                b_storage,
                                &out_storage,
                                m,
                                n,
                                k,
                            )?;
                        }
                    }
                } else if is_rdna34 && m >= 33 && n % 128 == 0 && k % 256 == 0 {
                    self.launch_wmma_big64x128_q6k(a_storage, b_storage, &out_storage, m, n, k)?;
                } else if is_rdna34 && m >= 128 && n % 64 == 0 && k % 256 == 0 {
                    self.launch_wmma_big128_q6k(a_storage, b_storage, &out_storage, m, n, k)?;
                    if crate::device::util::knobs::GRIM_BIG_GEMM_TRACE.is_set() {
                        eprintln!("[big-gemm] Q6K m={m} n={n} k={k} -> launch_wmma_big128_q6k");
                    }
                } else if is_rdna34 && m >= 33 && n % 64 == 0 && k % 256 == 0 {
                    self.launch_wmma_big_q6k(a_storage, b_storage, &out_storage, m, n, k)?;
                    if crate::device::util::knobs::GRIM_BIG_GEMM_TRACE.is_set() {
                        eprintln!("[big-gemm] Q6K m={m} n={n} k={k} -> launch_wmma_big_q6k");
                    }
                } else if is_rdna34 && wmma_quant_path_ok(wave32, m, n, k, 16) {
                    self.launch_wmma_fused_dequant_q6k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.launch_fused_dequant_gemm_q6k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::Q2K) => {
                // T4: Q2_K prefill through the MMQ engine. The engine is
                // stamped for Q2_K and its TU emits the WMMA kernels, but
                // only the IQ arms ever called try_mmq_prefill; Q2_K is the
                // slowest K-quant, so it gets the same route. The gate
                // (GRIM_IQ_MMQ_PREFILL, m >= 64, k % 256 == 0, gfx12, shape
                // preference) lives in try_mmq_prefill, not here.
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::Q2K,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let is_rdna34 = self.is_rdna34;
                // RDNA2 has V_DOT4_I32_I8 (signed x signed) — same builtin flags
                // as RDNA3/4 sudot4 usage; B operands are all < 128 so the
                // dot4 GEMV is sign-agnostic. WMMA stays RDNA3/4-only.
                // Gate lifted for RDNA3/4 on measured evidence. The comment that
                // used to sit here claimed this kernel "mis-computes on RDNA3/4
                // (scale-shuffle skews)", and named grim_dot4_q4k_q81_gemv in this
                // Q2K arm -- a copy-paste slip. The claim was never tested:
                // every parity test for these kernels is itself gfx103x-gated and
                // returns early elsewhere, so it could not be refuted by the tests
                // meant to refute it, and RDNA3/4 fell through to the scalar
                // fused-dequant path instead.
                //
                // tests/dot4_q4k_arch_probe.rs now runs each of these kernels on
                // whatever device is present. On gfx1200 this one agrees with the
                // oracle to 1.8e-6 (k=256). Q5_K/Q6_K fixtures come from grim's
                // own packers; Q2_K/Q3_K have dequantizers but no packers (those
                // formats arrive from GGUF), so their fixtures are structurally-valid
                // synthesized superblocks, asserted to dequantize to finite weights
                // before use. The stock kernels are correct here; the Q4_K
                // GRIM_DOT4_FAST variant is not (1.0 relative error) and stays off.
                let is_rdna2 = matches!(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    crate::quantization::GcnArch::RDNA2
                );
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                if (is_rdna2 || is_rdna34)
                    && m <= 63
                    && !dot_disabled
                    && k % 256 == 0
                    && !crate::device::quant::exact_decode_gemv()
                {
                    // Phase 4.5f: m==1 decode routes to the Q2_K dot4 GEMV.
                    // Activations must be pre-quantized to Q8_1; quantize on the fly otherwise.
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_q2k_q81_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_q2k_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else if Self::tiled_quant_prompt_ok("q2k", m, n, k) {
                    // M7.2a: the IQ recipe (the LDS-tiled prompt GEMM) for
                    // Q2_K. The scalar kernel re-reads every weight block M
                    // times; the tiled kernel stages a weight tile in LDS once
                    // and reuses it across TILE_M rows. Measured at the 27B's
                    // dominant shape (n=17408, k=5120): Q2_K at m=64 was
                    // 6.90 ms (4.2 GB/s) on the scalar path where Q5_K/Q6_K
                    // measure ~1.25 ms on the tiled one.
                    //
                    // Before the WMMA branch, for the same reason as Q3_K.
                    self.launch_fused_dequant_gemm_q2k_tiled(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else if is_rdna34 && wmma_quant_path_ok(wave32, m, n, k, 16) {
                    self.launch_wmma_fused_dequant_q2k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    // M7.2g: the group-hoisted scalar GEMM — byte-identical to
                    // `launch_fused_dequant_gemm_q2k`, 2.29x faster at m=1
                    // (16.6 vs 38.0 ms at n=17408 k=5120). Used as the final
                    // fallback when dot4 (m==1) and WMMA both decline.
                    self.launch_fused_dequant_gemm_q2k_grouped_for_ab(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::Q3K) => {
                let is_rdna34 = self.is_rdna34;
                // RDNA2 has V_DOT4_I32_I8 (signed x signed) — same builtin flags
                // as RDNA3/4 sudot4 usage; B operands are all < 128 so the
                // dot4 GEMV is sign-agnostic. WMMA stays RDNA3/4-only.
                // Gate lifted for RDNA3/4 on measured evidence. The comment that
                // used to sit here claimed this kernel "mis-computes on RDNA3/4
                // (scale-shuffle skews)", and named grim_dot4_q4k_q81_gemv in this
                // Q3K arm -- a copy-paste slip. The claim was never tested:
                // every parity test for these kernels is itself gfx103x-gated and
                // returns early elsewhere, so it could not be refuted by the tests
                // meant to refute it, and RDNA3/4 fell through to the scalar
                // fused-dequant path instead.
                //
                // tests/dot4_q4k_arch_probe.rs now runs each of these kernels on
                // whatever device is present. On gfx1200 this one agrees with the
                // oracle to 9.6e-7 (k=256). Q5_K/Q6_K fixtures come from grim's
                // own packers; Q2_K/Q3_K have dequantizers but no packers (those
                // formats arrive from GGUF), so their fixtures are structurally-valid
                // synthesized superblocks, asserted to dequantize to finite weights
                // before use. The stock kernels are correct here; the Q4_K
                // GRIM_DOT4_FAST variant is not (1.0 relative error) and stays off.
                let is_rdna2 = matches!(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    crate::quantization::GcnArch::RDNA2
                );
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                // DECODE FAST PATH: u4 lanes before the dot4 GEMV (2.2 ms
                // per launch measured vs 70 us for the lane kernel). The
                // lanes write out_storage directly; the arm falls through to
                // the shared return.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        // Q3_K, not Q5_K: this is the Q3_K arm. Passing Q5_K
                        // sized the row stride at 176 B/block (3520 B/row)
                        // against a Q3_K allocation of 110 B/block, so the
                        // requant sliced past the tensor and aborted. The
                        // scheme here must be the arm's own dtype.
                        grim_tensor::dtype::KQuantScheme::Q3K,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                    // CORRECTNESS GATE (2026-11-13, real-weight probe
                    // tests/real_weight_window_parity.rs): the Q3_K dot4-q81 M=1
                    // kernel is ~129x off the faithful per-row dequant oracle on
                    // REAL checkpoint bytes (blk0.ffn_up, Q3K) while the m=2
                    // WMMA route matches to 0.29 (3-bit quantization tolerance).
                    // Default = WMMA fallback; GRIM_Q3K_DOT4=1 re-enables the
                    // fast kernel. Same defect class as the IQ4XS arm (see its
                    // gate above): exact on grim-quant synthetic bytes, wrong on
                    // llama.cpp importance-matrix quantized bytes.
                } else if !matches!(
                    crate::device::util::knobs::GRIM_Q3K_DOT4.get(),
                    Ok("0" | "false" | "off")
                ) && (is_rdna2 || is_rdna34)
                    && m <= 4
                    && !dot_disabled
                    && k % 256 == 0
                    && !crate::device::quant::exact_decode_gemv()
                {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_q3k_q81_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_q3k_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else if Self::tiled_quant_prompt_ok("q3k", m, n, k) {
                    // M7.2a: the IQ recipe for Q3_K — see the Q2_K arm above.
                    // Measured at the 27B's dominant shape: Q3_K at m=64 was
                    // 7.81 ms (4.9 GB/s) on the scalar path.
                    //
                    // This branch comes BEFORE the WMMA one on purpose. The
                    // 27B's profile measured the WMMA fused-dequant kernels
                    // at 19.6 s of a run's 21.6 s of kernel time, and the
                    // WMMA shape gate (n % 64 == 0, k % 16 == 0) is
                    // satisfied at the prompt shapes — so WMMA was taking
                    // these formats' prompt work and losing. The tiled route
                    // is the recipe that was measured against it.
                    self.launch_fused_dequant_gemm_q3k_tiled(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else if matches!(self.gpu_target.as_str(), "gfx1201" | "gfx1200")
                    && m >= 64
                    && k % 256 == 0
                    && kquant_dequant_prefill_enabled()
                    && (self.gpu_target != "gfx1200" || kquant_dequant_prefill_gfx1200_enabled())
                {
                    self.launch_iq_prefill_dequant_rocblas_f16(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        "q3k",
                    )?;
                } else if is_rdna34 && wmma_quant_path_ok(wave32, m, n, k, 16) {
                    self.launch_wmma_fused_dequant_q3k(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    // M7.2g: the group-hoisted scalar GEMM — byte-identical to
                    // `launch_fused_dequant_gemm_q3k`, 2.29x faster at m=1
                    // (16.6 vs 38.0 ms at n=17408 k=5120). Used as the final
                    // fallback when dot4 (m==1), u4 lanes, and WMMA all decline.
                    self.launch_fused_dequant_gemm_q3k_grouped_for_ab(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }

            DTypeStorage::KQuant(KQuantScheme::IQ1S) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ1S,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                // Scalar fused-dequant GEMM ported from llama.cpp
                // dequantize_row_iq1_s (ggml-quants.c:2650); the previous
                // state aliased IQ1_S to IQ2S here, whose 66 B/256 kernel
                // read 32% past the 50 B/256 allocation — the 27B
                // Swift-1.5 artifact's `Page not present` fault.
                self.launch_fused_dequant_gemm_iq1s(a_storage, b_storage, &out_storage, m, n, k)?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ1M) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ1M,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                // Scalar fused-dequant GEMM ported from llama.cpp
                // dequantize_row_iq1_m (ggml-quants.c:2675); same
                // mis-aliasing history as IQ1S above (56 vs 66 B/256).
                self.launch_fused_dequant_gemm_iq1m(a_storage, b_storage, &out_storage, m, n, k)?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ2XXS) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ2XXS,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ2XXS_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // m <= 8: the dot4 ladder covers the MTP verify window
                // (m=3/4) and small batches with rows_r2 (m=2) / rows_r4
                // (m=3..8); above it the WMMA/scalar fallback wins.
                if self.is_dot4_arch && m <= 8 && !dot_disabled && k % 256 == 0 {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq2xxs_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq2xxs_q81_gemv(
                            act_q81,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    }
                } else {
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq2xxs,
                        true,
                        Self::launch_fused_dequant_gemm_iq2xxs,
                        None,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::IQ2XS) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ2XS,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ2XS_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // u4-lane route (opt-in via GRIM_DECODE_W4A4): converter serves
                // IQ2XS; V_DOT8 lane GEMV is the fastest M=1 arm measured.
                // Lossy requant, so A/B only.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::IQ2XS,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                    // m <= 8: rows_r2/rows_r4 already exist in the launcher ladder
                    // (rows_r4 at m>=4, rows_r2 at m>=2); the old m<=2 gate stranded
                    // the verify window on the scalar grouped fallback (measured
                    // 1-4 GB/s at m=3/4/8 vs 108 GB/s at m=1).
                } else if self.is_dot4_arch && m <= 8 && !dot_disabled && k % 256 == 0 {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq2xs_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq2xs_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else {
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq2xs,
                        true,
                        Self::launch_fused_dequant_gemm_iq2xs,
                        None,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::IQ2S) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ2S,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ2S_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // m <= 8: the dot4 ladder covers the MTP verify window
                // (m=3/4) and small batches with rows_r2 (m=2) / rows_r4
                // (m=3..8); above it the WMMA/scalar fallback wins.
                if self.is_dot4_arch && m <= 8 && !dot_disabled && k % 256 == 0 {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq2s_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq2s_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else {
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq2s,
                        true,
                        Self::launch_fused_dequant_gemm_iq2s,
                        None,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::IQ3XXS) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ3XXS,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ3XXS_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // u4-lane route (opt-in via GRIM_DECODE_W4A4): converter serves
                // IQ3XXS; V_DOT8 lane GEMV is the fastest M=1 arm measured.
                // Lossy requant, so A/B only.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::IQ3XXS,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                } else if self.is_dot4_arch && m <= 63 && !dot_disabled && k % 256 == 0 {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq3xxs_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq3xxs_q81_gemv(
                            act_q81,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    }
                } else {
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq3xxs,
                        true,
                        Self::launch_fused_dequant_gemm_iq3xxs,
                        None,
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::IQ3S) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ3S,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ3S_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // NOTE (2026-12-08): a fused f32-activation IQ3_S GEMV
                // (grim_dot4_iq3s_f32act_gemv, gate GRIM_IQ3S_F32ACT) was built
                // to remove the quantize_q8_1 launch, and MEASURED SLOWER:
                // 108 GB/s vs 143 for v2_lds at M=1. The 4 B/weight activation
                // read plus the scalar float dot cost more than the saved
                // launch, so the gate is not wired.
                // u4-lane route (opt-in via GRIM_DECODE_W4A4): the converter
                // already supports IQ3S, and the V_DOT8 lane GEMV is the fastest
                // M=1 kernel measured (485 GB/s vs ~140 for dot4). The requant
                // is lossy (IQ3 ~3.44 bpw -> 4-bit lanes), so this is an A/B
                // arm, not a default.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::IQ3S,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                    // m <= 8: the launcher ladder already selects rows_r2 at m>=2
                    // and rows_r4 at m>=4 (compute/dot_gemv.rs:3835-3839); the old
                    // m<=2 gate left m=3/4 on the scalar grouped fallback
                    // (measured 14/7 GB/s vs 140 at m=1).
                } else if self.is_dot4_arch && m <= 8 && !dot_disabled && k % 256 == 0 {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq3s_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq3s_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else {
                    // The fused WMMA IQ3_S GEMM does NOT match the CPU reference
                    // on real weights (Xing4.0 oracle: rel 0.76 vs 2.6e-6 with
                    // the scalar kernel) - no bit-exact gate covered the IQ
                    // family, and this kernel reads garbage. Scalar until it does.
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq3s,
                        false,
                        Self::launch_fused_dequant_gemm_iq3s,
                        Some("iq3s"),
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::IQ4NL) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ4NL,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ4NL_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // u4-lane route (opt-in via GRIM_DECODE_W4A4): converter
                // supports IQ4NL; V_DOT8 lane GEMV is the fastest M=1 arm
                // measured. Lossy requant, so A/B only.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::IQ4NL,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                } else if self.is_dot4_arch && m <= 63 && !dot_disabled && k % 32 == 0 {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq4nl_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq4nl_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else {
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq4nl,
                        true,
                        Self::launch_fused_dequant_gemm_iq4nl,
                        Some("iq4nl"),
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::IQ4XS) => {
                if try_mmq_prefill(
                    self,
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    crate::kernels::mmq_rdna::MmqFormat::IQ4XS,
                )? {
                    return Ok((Box::new(out_storage), Box::new(ReadyHandle)));
                }
                let is_rdna2 = matches!(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    crate::quantization::GcnArch::RDNA2
                );
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                // CORRECTNESS GATE (2026-11-13, real-weight probe
                // tests/real_weight_window_parity.rs): the IQ4XS dot4-q81 M=1
                // kernel mis-computes on REAL checkpoint bytes (ffn_gate/
                // ffn_down outputs off by up to 3.2e-2 abs vs the faithful
                // llama.cpp-reference per-row dequant; the m=2 WMMA route
                // matches the oracle to 2.3e-4). It is exact on synthetic
                // bytes from grim's own quant_iq4xs, so the bug is triggered
                // by scale/nibble patterns the llama.cpp importance-matrix
                // quantizer emits. This noise was the measured per-layer
                // floor of the prefill-vs-decode divergence (0.276) and the
                // MTP verify-window drift. Default = WMMA fallback (oracle-
                // exact); GRIM_IQ4XS_DOT4=1 re-enables the fast kernel until
                // its byte-pattern bug is fixed. NOTE: the old comment
                // claiming RDNA3/4 correctness cited the Q4_K arch probe —
                // IQ4XS was never probed on real weights until now. (An M=2
                // gate lift of this arm was also tried for MTP and measured
                // worse, 0.259 -> 0.298, plus intermittent dev1 page faults —
                // see the m==2 rows_hv2 arm in launch_dot4_iq4xs_q81_gemv.)
                let iq4xs_dot4 = !matches!(
                    crate::device::util::knobs::GRIM_IQ4XS_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // u4-lane route (opt-in via GRIM_DECODE_W4A4): converter now
                // serves IQ4XS (dequant_iq4xs); V_DOT8 lane GEMV is the fastest
                // M=1 arm measured. Lossy requant, so A/B only.
                let lane_served = self
                    .try_u4_lane_decode(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        grim_tensor::dtype::KQuantScheme::IQ4XS,
                    )?
                    .is_some();
                if lane_served {
                    // out_storage is written by the lane GEMV.
                } else if iq4xs_dot4
                    && (is_rdna2 || self.is_rdna34)
                    && m <= 63
                    && !dot_disabled
                    && k % 256 == 0
                    && !crate::device::quant::exact_decode_gemv()
                {
                    let q81_bytes = (k / 32) * 36 * m;
                    let shape = Shape::new(vec![q81_bytes]);
                    let mut buf_guard = self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                    let need_alloc = match buf_guard.as_ref() {
                        Some(s) => s.bytes < q81_bytes,
                        None => true,
                    };
                    if need_alloc {
                        *buf_guard = Some(RocmStorage::alloc_gpu(
                            &shape,
                            DType {
                                arith: ArithType::U8,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?);
                    }
                    let a_prequant = a_storage.dtype().arith == ArithType::U8;
                    if a_prequant {
                        drop(buf_guard);
                        self.launch_dot4_iq4xs_q81_gemv(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else {
                        let act_q81 = buf_guard
                            .as_ref()
                            .ok_or_else(|| Error::Backend("quant buf_guard is None".into()))?;
                        let q_stream = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                        fence_act_quant(self, q_stream);
                        self.launch_dot4_iq4xs_q81_gemv(act_q81, b_storage, &out_storage, m, n, k)?;
                    }
                } else {
                    self.launch_iq_wmma_fallback(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                        Self::launch_wmma_fused_dequant_iq4xs,
                        true,
                        Self::launch_fused_dequant_gemm_iq4xs,
                        Some("iq4xs"),
                    )?;
                }
            }
            DTypeStorage::KQuant(KQuantScheme::Q80) => {
                // Q8_0 uses the fused dequant+GEMM kernel (34-byte blocks → F32), matching
                // the other KQuant schemes rather than falling back to dequant+matmul.
                // SPEED-ROC: On RDNA3/4, use the WMMA fused-dequant kernel for decode (M=1)
                // and small prefill. Falls back to scalar/LDS-tiled for larger prefill.
                let is_rdna34 = self.is_rdna34;
                // SPEED-ROC: measured A/B — fp32 GEMv (20.5 ms/tok) LOSES to the
                // 4-tile WMMA kernel (14.3 ms/tok) at m=1: RDNA3/4 removed the
                // scalar `dot1-insts` feature (`__builtin_amdgcn_sdot4` needs
                // dot1-insts, absent on gfx1100/gfx1201), so the int8-dot GEMV
                // kernel can't compile. (The VOP3 vector `v_dot4_i32_i8` IS still
                // present on RDNA4, but WMMA tensor tiles are faster.) GEMV kernel
                // source removed from the JIT aggregate (P3+ cleanup).
                if is_rdna34 && m <= wmma_max_m {
                    // Decode/small-prefill: WMMA kernel is fastest for small M.
                    // SPEED-DOT (space-balls.md): M=1 decode GEMV via VOP3
                    // `v_dot4_i32_i8` — WMMA wastes 15/16 rows at m=1 (rows
                    // 1..15 multiply zeroed A, 6.25% tensor utilization); the
                    // dot4 kernel runs one wave per output column at 100%
                    // utilization with the Q8_0 scale hoisted out of the loop.
                    // SPEED-DOT: Q8_0 x Q8_1 GEMV via V_DOT4_I32_IU8 (__builtin_amdgcn_sudot4).
                    // Active by default for m <= wmma_max_m unless disabled via GRIM_DOT_GEMV=0.
                    // Small-M policy (T2): resettable, no OnceLock, so a
                    // per-model handle or a test can change it between calls.
                    let (dot_disabled, use_legacy_dot2) =
                        crate::device::compute::small_m_policy::dot_gemv_cfg();
                    let dot4_max_m: usize = crate::device::util::knobs::GRIM_PREFILL_DOT4_M_MAX
                        .get()
                        .ok()
                        .and_then(|v| v.parse().ok())
                        // Measured 2026-12-13 (gfx1201, N=16384 K=4096, quest Q4):
                        // the dot4 GEMV only wins for m <= 4. dot4 vs WMMA TF/s:
                        // m=1 2.34 vs 0.55, m=2 2.88 vs 1.36, m=4 3.08 vs 2.68,
                        // m=8 3.07 vs 5.17, m=64 3.08 vs 41.1, m=256 40.7 vs 40.9.
                        // The old default of 64 kept m=8..64 on a 13x slower kernel.
                        .unwrap_or(4);
                    // Q8_0 codes are SIGNED (-128..127). `grim_sdot4` now emits
                    // the dot with BOTH packed operands sign-extended (the
                    // RDNA3/4 fallback used to read B as unsigned, which made
                    // every negative weight code read +256 too large — the
                    // Qwen3.8-27B blk.11.attn_v defect). Q4K/Q5K/Q6K codes are
                    // < 128, so the signed B path is numerically identical for
                    // them. Q8_0 therefore uses dot4 on every arch again.
                    if !dot_disabled && m <= dot4_max_m && !Self::is_fp16_activation(a_storage) {
                        // N4: K80 fallback — round K down to a 32-multiple. A
                        // tightly-packed Q8_0 buffer stores only K/32 full
                        // blocks, so the missing tail weight is zero by
                        // convention; dot4 over K_aligned is therefore exact.
                        let k_aligned = k - (k % 32);
                        if k_aligned >= 32 && !(use_legacy_dot2 && m == 1) {
                            let q81_bytes = (k_aligned / 32) * 36 * m;
                            let shape = Shape::new(vec![q81_bytes]);
                            let mut buf_guard =
                                self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                            let need_alloc = match buf_guard.as_ref() {
                                Some(s) => s.bytes < q81_bytes,
                                None => true,
                            };
                            if need_alloc {
                                *buf_guard = Some(RocmStorage::alloc_gpu(
                                    &shape,
                                    DType {
                                        arith: ArithType::U8,
                                        storage: DTypeStorage::Native,
                                    },
                                    &self.allocator,
                                    self.ordinal,
                                )?);
                            }
                            let a_prequant = a_storage.dtype().arith == ArithType::U8;
                            if a_prequant {
                                drop(buf_guard);
                                self.launch_dot4_q80_q81_gemv(
                                    a_storage,
                                    b_storage,
                                    &out_storage,
                                    m,
                                    n,
                                    k_aligned,
                                )?;
                            } else {
                                // Task 7 (Plan 3): Small-batch prefill & decode direct f32act dot4 GEMV.
                                // Directly quantizes in registers and computes GEMV without standalone quantize launch.
                                drop(buf_guard);
                                // Lane D MTP row arm: shared-read M-row GEMV (one
                                // weight read for all rows), bitwise per row vs the
                                // M=1 kernel. Opt-in, default 0.
                                if mtp_mrow_gemv_enabled() && (2..=4).contains(&m) {
                                    self.launch_dot4_q80_f32act_gemv_mrow_for_ab(
                                        a_storage,
                                        b_storage,
                                        &out_storage,
                                        m,
                                        n,
                                        k_aligned,
                                    )?;
                                } else {
                                    self.launch_dot4_q80_f32act_gemv(
                                        a_storage,
                                        b_storage,
                                        &out_storage,
                                        m,
                                        n,
                                        k_aligned,
                                    )?;
                                }
                            }
                        } else if use_legacy_dot2 && m == 1 && k % 32 == 0 {
                            let act_f16 = RocmStorage::alloc_gpu(
                                &Shape::new(vec![k]),
                                DType {
                                    arith: ArithType::F16,
                                    storage: DTypeStorage::Native,
                                },
                                &self.allocator,
                                self.ordinal,
                            )?;
                            let _ = self.quantize_fp16(a_storage, &act_f16)?;
                            self.launch_dot2_q80_gemv(&act_f16, b_storage, &out_storage, n, k)?;
                            drop(act_f16);
                        } else {
                            // Q8_1 format: 36 bytes per 32-element block
                            let q81_bytes = (k / 32) * 36 * m;
                            let shape = Shape::new(vec![q81_bytes]);
                            let mut buf_guard =
                                self.act_q81_buf.write().unwrap_or_else(|e| e.into_inner());
                            let need_alloc = match buf_guard.as_ref() {
                                Some(s) => s.bytes < q81_bytes,
                                None => true,
                            };
                            if need_alloc {
                                *buf_guard = Some(RocmStorage::alloc_gpu(
                                    &shape,
                                    DType {
                                        arith: ArithType::U8,
                                        storage: DTypeStorage::Native,
                                    },
                                    &self.allocator,
                                    self.ordinal,
                                )?);
                            }
                            // SPEED-DOT-OPFUSE: a U8-typed activation is an
                            // already-packed q8_1 buffer (produced by the fused
                            // grim_rms_norm_quant_q81_dual epilogue) — skip
                            // the quantize launch entirely.
                            let a_prequant = a_storage.dtype().arith == ArithType::U8;
                            if a_prequant {
                                drop(buf_guard);
                                self.launch_dot4_q80_q81_gemv(
                                    a_storage,
                                    b_storage,
                                    &out_storage,
                                    m,
                                    n,
                                    k,
                                )?;
                            } else {
                                let act_q81 = buf_guard.as_ref().ok_or_else(|| {
                                    Error::Backend("quant buf_guard is None".into())
                                })?;
                                let _ = self.launch_quantize_q8_1(a_storage, act_q81, m, k)?;
                                self.launch_dot4_q80_q81_gemv(
                                    act_q81,
                                    b_storage,
                                    &out_storage,
                                    m,
                                    n,
                                    k,
                                )?;
                            }
                        }
                    }
                    // SPEED-ROC: if the activation is already FP16 in global
                    // memory, use the FP16-input kernel to halve A-read bandwidth.
                    else if Self::is_fp16_activation(a_storage) {
                        self.launch_wmma_fused_dequant_q8_0_fp16(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    } else if crate::device::util::knobs::GRIM_FP16_ACT.get() == Ok("1") {
                        // Env-gated pre-quantize path: convert FP32 activations
                        // to FP16 on-device, then run the FP16-input WMMA
                        // kernel.  Proves the bandwidth-saving dispatch without
                        // requiring callers to materialize FP16 activations.
                        let fp16_buf = RocmStorage::alloc_gpu(
                            a_storage.shape(),
                            DType {
                                arith: ArithType::F16,
                                storage: DTypeStorage::Native,
                            },
                            &self.allocator,
                            self.ordinal,
                        )?;
                        let q_stream = self.quantize_fp16(a_storage, &fp16_buf)?;
                        // Quantize and GEMM run on the active stream in order;
                        // synchronize the quantize before reusing a_storage is
                        // unnecessary — a_storage is read-only here.
                        let _ = q_stream;
                        // Optional self-verify (GRIM_FP16_VERIFY=1): dequantize
                        // the FP16 buffer back to FP32 and confirm the
                        // round-trip matches the original activation within
                        // FP16 tolerance.  This exercises dequantize_fp16 and
                        // pins the quantize/dequantize kernel contract.
                        if crate::device::util::knobs::GRIM_FP16_VERIFY.get() == Ok("1") {
                            let n_el = a_storage.shape().elem_count();
                            let verify_buf = RocmStorage::alloc_gpu(
                                a_storage.shape(),
                                dtype_f32(),
                                &self.allocator,
                                self.ordinal,
                            )?;
                            let dv = self.dequantize_fp16(&fp16_buf, &verify_buf)?;
                            let _ = dv;
                            let original = a_storage.to_cpu_vec_f32()?;
                            let roundtrip = verify_buf.to_cpu_vec_f32()?;
                            drop(verify_buf);
                            let mut max_diff = 0.0f32;
                            for i in 0..n_el {
                                max_diff = max_diff.max((original[i] - roundtrip[i]).abs());
                            }
                            if max_diff > 1e-3_f32 {
                                return Err(Error::Backend(format!(
                                    "FP16 activation round-trip exceeded tol: max_diff={max_diff}"
                                )));
                            }
                            if crate::device::util::knobs::GRIM_QMM_TRACE.is_set() {
                                eprintln!("[qmm] FP16 act round-trip OK max_diff={max_diff}");
                            }
                        }
                        self.launch_wmma_fused_dequant_q8_0_fp16(
                            &fp16_buf,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                        // fp16_buf dropped after the GEMM launch is enqueued;
                        // single-stream ordering keeps it live long enough.
                        drop(fp16_buf);
                    } else if m >= 64
                        && k % 32 == 0
                        && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201")
                        && !matches!(
                            crate::device::util::knobs::GRIM_WMMA_I8_DOUBLEK.get(),
                            Ok("0" | "false" | "off")
                        )
                    {
                        // Phase 1C: INT8 WMMA Double-K (MMA_K=32) for Q8_1 x Q8_0.
                        let q81_bytes = m * (k / 32) * 36;
                        let act_q81 = RocmStorage::alloc_gpu_with_bytes(
                            &Shape::new(vec![m, (k / 32) * 36]),
                            DType::U8,
                            q81_bytes,
                            &self.allocator,
                            self.ordinal,
                        )?;
                        let _ = self.launch_quantize_q8_1(a_storage, &act_q81, m, k)?;
                        self.launch_wmma_i8_q80_q81_doublek_gfx12(
                            &act_q81,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                        drop(act_q81);
                    } else {
                        self.launch_wmma_fused_dequant_q8_0(
                            a_storage,
                            b_storage,
                            &out_storage,
                            m,
                            n,
                            k,
                        )?;
                    }
                } else {
                    self.launch_fused_dequant_gemm_q8_0(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::Block(BlockDtype::Fp8)
            | DTypeStorage::FloatPack(FloatPackScheme::Fp8) => {
                // Phase 4.5c: M=1 decode routes to the fp8 dot4 GEMV (RDNA4
                // dot11-insts V_DOT4_F32_FP8_FP8; activations quantized to
                // E4M3 in-register). WMMA/MFMA GEMM stays the prefill path.
                // Escape hatch: GRIM_DOT_GEMV=0.
                let is_rdna34 = self.is_rdna34;
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                );
                if is_rdna34 && m == 1 && !dot_disabled && k % 32 == 0 {
                    self.launch_dot4_fp8_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                }
                // gfx12 prefill: row-major FP8 WMMA (`grim_wmma_gemm_fp8_e4m3`,
                // the kernel WhiteRaven measured 3.5x against at the kernel
                // level). Same capture-safe act prologue as the WhiteRaven
                // arm: F32/U8 activations -> padded FP8 codes in cached
                // per-device scratch, no host round-trip. B is bare FP8 codes
                // row-major (the tag-669/convert contract: n*k bytes, no
                // 4-byte scale prefix -- the launcher validates tile padding).
                //
                // This replaced `grim_fused_dequant_gemm_fp8_mfma`, which
                // despite its name is a scalar fallback (one thread per
                // output, per-element powf() dequant, no tiling): ~13.7ms at
                // m=16/n=k=4096 versus ~0.2ms here. The scalar kernel stays
                // for non-gfx12 and ragged shapes, where it is correct.
                else if self.gpu_target.starts_with("gfx12") && m > 1 {
                    if a_storage.dtype().arith != ArithType::U8
                        && a_storage.dtype().arith != ArithType::F32
                    {
                        return Err(Error::Backend(format!(
                            "Raven prefill act must be u8 codes or f32, got {:?}",
                            a_storage.dtype().arith
                        )));
                    }
                    let a_rows = m.div_ceil(16) * 16;
                    let scratch = self.white_raven_act_scratch(a_rows * k)?;
                    self.launch_quant_fp8_pad16(a_storage, &scratch, m, k)?;
                    self.launch_wmma_gemm_fp8_e4m3_for_ab(
                        scratch.as_ref(),
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
                // gfx1200+ uses MFMA for FP8 throughput; other architectures use scalar.
                else if self.gpu_target.starts_with("gfx12") {
                    self.launch_fused_dequant_gemm_fp8_mfma(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.launch_fused_dequant_gemm_fp8(
                        a_storage,
                        b_storage,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::FloatPack(FloatPackScheme::TreePie) => {
                // TreePie (WS-A) routes M=1 decode to the in-register E2M2 GEMV
                // over V_DOT2_F32_F16. Two hard preconditions, both enforced by the
                // launcher as well: M must be 1 (there is no TreePie GEMM kernel, so
                // Prefill (m > 1) routes to `grim_tree_pie_gemm`, which shares one B
                // decode across TP_M_TILE rows of A. K must be a multiple of 32,
                // since the 5.0 bpw claim only holds at 32-value granularity and a
                // ragged tail would silently overstate the density.
                //
                if k % 32 != 0 {
                    return Err(Error::Backend(format!(
                        "TreePie requires k % 32 == 0 for the 5.0 bpw claim; got k = {k}"
                    )));
                }
                // `RocmStorage` is not Clone, so the converted buffer is bound
                // out here and borrowed in both branches.
                let converted;
                let act_storage = if a_storage.dtype().arith == ArithType::F16 {
                    a_storage
                } else {
                    let raw = a_storage
                        .copy_to_host()
                        .map_err(|e| Error::Backend(format!("TreePie act readback: {e}")))?;
                    let src = a_storage.dtype();
                    let mut bits: Vec<u8> = Vec::with_capacity(m * k * 2);
                    if src.arith == ArithType::F32 {
                        for v in raw.chunks_exact(4) {
                            let f = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                            bits.extend_from_slice(&half::f16::from_f32(f).to_bits().to_le_bytes());
                        }
                    } else {
                        bits.extend_from_slice(&raw[..(m * k * 2).min(raw.len())]);
                    }
                    converted = RocmStorage::copy_from_host_raw_bytes(
                        &bits,
                        &Shape::new(vec![m * k]),
                        DType {
                            arith: ArithType::F16,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?;
                    &converted
                };
                if m != 1 {
                    self.launch_tree_pie_gemm(act_storage, b_storage, &out_storage, m, n, k)?;
                } else {
                    self.launch_tree_pie_gemv(act_storage, b_storage, &out_storage, n, k)?;
                }
            }
            DTypeStorage::FloatPack(FloatPackScheme::Fp8Blocked16) => {
                // WhiteRaven blocked WMMA (V_WMMA_F32_16X16X16_FP8_FP8), decode
                // and prefill from one kernel: grid_y covers m > 1. B is
                // 16x16-blocked (block_fp8_16x16, FP8_BLOCK16_ENCODER_VERSION)
                // so each fragment load is one contiguous 256B tile.
                // Activations arrive as whatever the caller had; the kernel
                // wants fp8 codes padded to whole 16-row tiles (fragment loads
                // are unmasked, only the store is).
                //
                // This used to convert through the HOST -- a D2H readback plus
                // a fresh allocation per call. Measured cost at decode shape
                // (m=1, n=16384, k=4096): 347.8 us/call, versus 136.3 us for
                // the row-major dispatch whose kernel is 3.5x SLOWER. The
                // kernel win was real and the arm around it buried it: ~200us
                // of per-call host work against ~90us of kernel time saved.
                //
                // So the eager path now uses the same capture-safe prologue as
                // graph decode, writing into a cached per-device scratch. Both
                // the sync and the allocation are gone; the quantization runs
                // on device. Stream-ordered reuse is safe because the GEMM that
                // reads the scratch is enqueued on the same stream.
                if a_storage.dtype().arith != ArithType::U8
                    && a_storage.dtype().arith != ArithType::F32
                {
                    return Err(Error::Backend(format!(
                        "WhiteRaven act must be u8 codes or f32, got {:?}",
                        a_storage.dtype().arith
                    )));
                }
                let a_rows = m.div_ceil(16) * 16;
                let scratch = self.white_raven_act_scratch(a_rows * k)?;
                self.launch_quant_fp8_pad16(a_storage, &scratch, m, k)?;
                let act_fp8 = scratch.as_ref();
                self.launch_wmma_gemm_fp8_e4m3_blocked(act_fp8, b_storage, &out_storage, m, n, k)?;
            }
            DTypeStorage::FloatPack(FloatPackScheme::MxFp4) => {
                // The MXFP4 kernel reads one E8M0 exponent per 32-element block (block_idx = (col*K+k)/32) and expects B_codes / B_exps as separate device buffers.
                // Weight tensors carry the length-prefixed framing [u64 codes_len][codes][u64 exps_len][exps]; both segment lengths are derivable from.
                let elems = k * n;
                let codes_len = elems / 2;
                let exps_len = elems.div_ceil(32);
                let framed_len = 16 + codes_len + exps_len;
                let base = b_storage
                    .device_ptr_u64()
                    .ok_or_else(|| Error::Backend("mxfp4 gemm: b has no device ptr".into()))?;

                // Keep any transient exponent storage alive until after the kernel launch
                // below (single-stream ordering makes pooled reuse safe once this binding drops).
                let exps_storage: Option<RocmStorage>;
                let (codes_ptr, exps_ptr): (u64, u64) = if b_storage.bytes == framed_len {
                    exps_storage = None;
                    (base + 8, base + 16 + codes_len as u64)
                } else if !_b_scales.is_empty() {
                    // Caller-supplied f32 E8M0 byte values as exponents.
                    let exps_u8: Vec<u8> = _b_scales
                        .iter()
                        .map(|s| s.round().clamp(0.0, 255.0) as u8)
                        .collect();
                    let storage = RocmStorage::copy_from_host_raw_bytes(
                        &exps_u8,
                        &Shape::new(vec![exps_u8.len()]),
                        DType {
                            arith: ArithType::U8,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let ptr = storage
                        .device_ptr_u64()
                        .ok_or_else(|| Error::Backend("mxfp4 gemm: exps upload failed".into()))?;
                    exps_storage = Some(storage);
                    (base, ptr)
                } else {
                    // Legacy/empty path: zeroed dummy exponents.
                    let storage = RocmStorage::alloc_gpu(
                        &Shape::new(vec![exps_len.max(1)]),
                        DType {
                            arith: ArithType::U8,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let ptr = storage
                        .device_ptr_u64()
                        .ok_or_else(|| Error::Backend("mxfp4 gemm: dummy exps failed".into()))?;
                    exps_storage = Some(storage);
                    (base, ptr)
                };

                let use_fused = self
                    .mxfp4_fused_dequant_gemm_enabled
                    .load(Ordering::Relaxed);
                if use_fused {
                    self.launch_fused_dequant_gemm_mxfp4(
                        a_storage,
                        codes_ptr,
                        exps_ptr,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.launch_mxfp4_gemm_tiled(
                        a_storage,
                        codes_ptr,
                        exps_ptr,
                        &out_storage,
                        m,
                        n,
                        k,
                    )?;
                }
                // Keep any transient exponent storage alive until the kernel launch(es) above are enqueued on the active stream.
                // Pooled reuse is only safe once the transitive storage drops.
                drop(exps_storage);
            }
            DTypeStorage::FloatPack(FloatPackScheme::MxFp8) => {
                let dummy_exps = RocmStorage::alloc_gpu(
                    &Shape::new(vec![(k * n).max(32) / 32]),
                    DType {
                        arith: ArithType::U8,
                        storage: DTypeStorage::Native,
                    },
                    &self.allocator,
                    self.ordinal,
                )?;
                self.launch_fused_dequant_gemm_mxfp8(
                    a_storage,
                    b_storage,
                    &dummy_exps,
                    &out_storage,
                    m,
                    n,
                    k,
                )?;
            }
            // NVFP4 is NOT a validated RDNA4 path. It was found incompatible with
            // RDNA4 (gfx1200) and dropped from the tested set; the tests covering
            // `dequant_nvfp4` went with it, so neither the host dequant nor these
            // kernels has test coverage any more. The code is kept only so an
            // existing NVFP4 checkpoint can still be read. There is no gfx1200
            // gate here on purpose: gating it would hide the decision, whereas
            // reaching this arm on RDNA4 is exactly the case we do not trust.
            // Do not add new work on this path, and do not read it as a working
            // RDNA4 GEMM. See `launch_nvfp4_gemv` / `launch_nvfp4_gemm_tiled`.
            DTypeStorage::FloatPack(FloatPackScheme::NvFp4) => {
                if m <= 4 {
                    self.launch_nvfp4_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                } else {
                    self.launch_nvfp4_gemm_tiled(a_storage, b_storage, &out_storage, m, n, k)?;
                }
            }
            DTypeStorage::FloatPack(FloatPackScheme::NutFp4) => {
                if m <= 4 {
                    self.launch_nutcracker_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                } else {
                    self.launch_nutcracker_gemm_tiled(a_storage, b_storage, &out_storage, m, n, k)?;
                }
            }
            DTypeStorage::ResidualPacked(cfg) => {
                // Generic variable-bitwidth packed + residual layout (WI-C / WI-T8): [see: `grim_fused_dequant_gemm_f16`, `enabled`]
                // Lock-free enabled check via AtomicBool shadow. [see: `fused_dequant_gemm_enabled`, `set_fused_dequant_gemm_enabled`]
                if !self.fused_dequant_gemm_enabled.load(Ordering::Relaxed) {
                    FUSED_FORWARD_DISPATCH_STATS
                        .fallback_calls
                        .fetch_add(1, Ordering::Relaxed);
                    grim_core::emit_fallback(
                        "grim-backend-rocm/quant_matmul",
                        grim_core::FallbackReason::FusedQuantGemmDisabled,
                        format!("forward m={m} n={n} k={k}"),
                    );
                    return self.matmul(a, b_packed, out_shape);
                }
                let out_f32 =
                    RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
                let residuals = grim_tensor::QuantizedMatmulBackwardResiduals::from_provenance(
                    &b_storage.provenance(),
                );
                let provenance = b_storage.provenance();
                let (primary_bytes, outlier_indices, outlier_values) = match provenance {
                    grim_tensor::QuantProvenance::WithResiduals {
                        primary_scale_bytes,
                        outlier_indices,
                        outlier_values_bits,
                        ..
                    } => (
                        primary_scale_bytes,
                        outlier_indices,
                        outlier_values_bits
                            .into_iter()
                            .map(f32::from_bits)
                            .collect::<Vec<_>>(),
                    ),
                    _ => (Vec::new(), Vec::new(), Vec::new()),
                };
                let scales_storage = if primary_bytes.is_empty() {
                    None
                } else {
                    Some(RocmStorage::copy_from_host_raw_bytes(
                        &primary_bytes,
                        &Shape::from_slice(&[primary_bytes.len()]),
                        DType {
                            arith: ArithType::U8,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?)
                };
                let index_bytes: Vec<u8> = outlier_indices
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                let value_bytes: Vec<u8> = outlier_values
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                let indices_storage = if outlier_indices.is_empty() {
                    None
                } else {
                    Some(RocmStorage::copy_from_host_raw_bytes(
                        &index_bytes,
                        &Shape::from_slice(&[outlier_indices.len()]),
                        DType {
                            arith: ArithType::U32,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?)
                };
                let values_storage = if outlier_values.is_empty() {
                    None
                } else {
                    Some(RocmStorage::copy_from_host_raw_bytes(
                        &value_bytes,
                        &Shape::from_slice(&[outlier_values.len()]),
                        DType::F32,
                        &self.allocator,
                        self.ordinal,
                    )?)
                };
                let scale_ptr = scales_storage
                    .as_ref()
                    .and_then(|s| s.device_ptr)
                    .map(|p| p as *const c_void)
                    .unwrap_or(std::ptr::null());
                let index_ptr = indices_storage
                    .as_ref()
                    .and_then(|s| s.device_ptr)
                    .map(|p| p as *const c_void)
                    .unwrap_or(std::ptr::null());
                let value_ptr = values_storage
                    .as_ref()
                    .and_then(|s| s.device_ptr)
                    .map(|p| p as *const c_void)
                    .unwrap_or(std::ptr::null());
                let stream = self.launch_fused_dequant_gemm_f16(
                    a_storage,
                    b_storage,
                    scale_ptr,
                    &out_f32,
                    m,
                    n,
                    k,
                    cfg.bpw,
                    residuals.outlier_count,
                    index_ptr,
                    value_ptr,
                    residuals.backup1_bpw,
                    residuals.backup1_codes_offset,
                    residuals.backup1_scale_offset,
                    residuals.backup2_bpw,
                    residuals.backup2_codes_offset,
                    residuals.backup2_scale_offset,
                )?;
                FUSED_FORWARD_DISPATCH_STATS
                    .kernel_calls
                    .fetch_add(1, Ordering::Relaxed);
                FUSED_FORWARD_DISPATCH_STATS
                    .last_backup2_bpw
                    .store(residuals.backup2_bpw as usize, Ordering::Relaxed);
                FUSED_FORWARD_DISPATCH_STATS
                    .last_backup2_codes_offset
                    .store(residuals.backup2_codes_offset, Ordering::Relaxed);
                FUSED_FORWARD_DISPATCH_STATS
                    .last_backup2_scale_offset
                    .store(residuals.backup2_scale_offset, Ordering::Relaxed);
                let handle: Box<dyn ComputeHandle> = Box::new(RocmHandle::new(Some(stream)));
                return Ok((Box::new(out_f32), handle));
            }
            DTypeStorage::GroupInt(cfg) => {
                // GPTQ/EfficientQAT fused dequant-GEMM: the packed four-segment blob stays resident on-device and the kernel dequantizes in-kernel (previously
                // this arm fell through to `_ =>`, forcing a host-side F32 inflation of every GPTQ weight).
                if !matches!(cfg.bits, 2 | 4 | 8) {
                    return Err(Error::Backend(format!(
                        "gptq quantized_matmul: unsupported bit width {}",
                        cfg.bits
                    )));
                }
                let (qw_off, qz_off, sc_off, gi_off, has_g_idx) =
                    Self::gptq_segment_offsets(cfg.bits, cfg.group_size, k, n, b_storage.bytes())?;
                self.launch_gptq_dequant_gemm(
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    cfg.bits,
                    cfg.group_size,
                    has_g_idx,
                    qw_off,
                    qz_off,
                    sc_off,
                    gi_off,
                )?;
            }
            DTypeStorage::Awq(cfg) => {
                // AWQ fused dequant-GEMM: packed three-segment blob ([qweight][qzeros][scales(f16)]).
                if !matches!(cfg.bits, 2 | 4 | 8) {
                    return Err(Error::Backend(format!(
                        "awq quantized_matmul: unsupported bit width {}",
                        cfg.bits
                    )));
                }
                let (qw_off, qz_off, sc_off) =
                    Self::awq_segment_offsets(cfg.bits, cfg.group_size, k, n, b_storage.bytes())?;
                self.launch_awq_dequant_gemm(
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    cfg.bits,
                    cfg.group_size,
                    qw_off,
                    qz_off,
                    sc_off,
                )?;
            }
            DTypeStorage::W4A4OstQuant(cfg) => {
                // OSTQuant native W4A4 GEMV via sudot8 on RDNA4:
                // resident packed blob: [u64 qw_len][qweight][u64 sc_len][scales][u64 zr_len][zeros]
                // Arch first, then K: on a non-gfx12 card the GPU is the problem,
                // and a "K must be divisible by 128" message would mislead.
                crate::quantization::w4a4_ostquant_supported(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    k,
                )
                .map_err(Error::Backend)?;
                self.launch_w4a4_ostquant_gemv_blob(
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    cfg.group_size,
                )?;
            }
            DTypeStorage::W4A16(w4) => {
                // Quant workstream wiring: Marlin-style fused W4A16 GEMM over
                // the resident blob ([codes u32][scales f32], B stored [N, K/8]).
                if k % 8 != 0 {
                    return Err(Error::Backend(format!(
                        "w4a16 quantized_matmul: K={k} must be divisible by 8"
                    )));
                }
                self.launch_marlin_gemm_w4a16_blob(
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    w4.group_size,
                )?;
            }
            DTypeStorage::WNA16 => {
                // Fused dequant-GEMM over the resident blob; the header
                // carries n_bit/num_blocks.
                let (n_bit_raw, blocks_raw) = Self::wna16_read_params(b_storage, self.ordinal)?;
                let mut n_bit_v = n_bit_raw as i32;
                let mut blocks_v = blocks_raw as i32;
                self.launch_elementwise_dequant_gemm(
                    "grim_wna16_dequant_gemm",
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    &mut [arg(&mut n_bit_v), arg(&mut blocks_v)],
                )?;
            }
            DTypeStorage::EmbeddingWNA16Int => {
                // Embedding tables ride the dequant-at-load service, not a
                // GEMM — fail loudly if routed here.
                return Err(Error::Backend(
                    "quantized_matmul: EmbeddingWNA16Int is an embedding format; dequantize at load (dequant_embedding_wna16_int_to_f32)"
                        .into(),
                ));
            }
            DTypeStorage::CompressedTensorsW8A8Int8 => {
                // SmoothQuant-style W8 (int8 codes + per-output-channel f32
                // scales); activations F32 on this path.
                self.launch_elementwise_dequant_gemm(
                    "grim_w8a8_int8_dequant_gemm",
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    &mut [],
                )?;
            }
            DTypeStorage::CompressedTensorsW8A8Fp8 => {
                // OCP E4M3 codes + per-tensor f32 scale; activations F32.
                self.launch_elementwise_dequant_gemm(
                    "grim_w8a8_fp8_dequant_gemm",
                    a_storage,
                    b_storage,
                    &out_storage,
                    m,
                    n,
                    k,
                    &mut [],
                )?;
            }
            DTypeStorage::Block(bd) => {
                // ForestRaven: per-row absmax INT8 GEMV via V_DOT4_I32_IU8.
                // Kernel when its contract holds (RDNA3/4, F32 activations,
                // K a nonzero multiple of 32, m within the dot4 prefill cap);
                // host-dequant + F32 matmul otherwise. The fallback is
                // correct everywhere and slow per-token, so the kernel is
                // preferred, never assumed: every condition below names its
                // reason, and GRIM_DOT_GEMV=0 forces the fallback for A/B.
                if matches!(bd, grim_tensor::dtype::BlockDtype::Int8PerChannel) {
                    let a_f32 = a_storage.dtype().arith == ArithType::F32
                        && matches!(a_storage.dtype().storage, DTypeStorage::Native);
                    if !a_f32 {
                        return Err(Error::Backend(format!(
                            "ROCm ForestRaven: activations must be F32 native (in-register quant), got {:?}",
                            a_storage.dtype()
                        )));
                    }
                    let dot_disabled = matches!(
                        std::env::var("GRIM_DOT_GEMV").as_deref(),
                        Ok("0" | "false" | "off")
                    );
                    let dot4_max_m: usize = crate::device::util::knobs::GRIM_PREFILL_DOT4_M_MAX
                        .get()
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(64);
                    if self.is_rdna34
                        && !dot_disabled
                        && k % 32 == 0
                        && k > 0
                        && m <= dot4_max_m
                        && m > 0
                    {
                        self.launch_dot4_forest_gemv(a_storage, b_storage, &out_storage, m, n, k)?;
                    } else {
                        return self.forest_fallback_matmul(a, b_storage, out_shape, m, n, k);
                    }
                } else if matches!(bd, grim_tensor::dtype::BlockDtype::Fp8Sparse24Hw) {
                    // GreyRaven-HW tiled: production SWMMAC GEMM (E6 closed).
                    // Kernel on gfx12 (RDNA4/UDNA carry V_SWMMAC; RDNA3 and
                    // older do not); host-dequant + F32 matmul otherwise.
                    // F32 native activations only: the kernel gathers X as
                    // float and encodes E4M3 in-register.
                    let a_f32 = a_storage.dtype().arith == ArithType::F32
                        && matches!(a_storage.dtype().storage, DTypeStorage::Native);
                    if !a_f32 {
                        return Err(Error::Backend(format!(
                            "ROCm GreyRaven-HW: activations must be F32 native, got {:?}",
                            a_storage.dtype()
                        )));
                    }
                    let gfx12 = matches!(
                        crate::quantization::gcn_arch(&self.gpu_target),
                        crate::quantization::GcnArch::RDNA4 | crate::quantization::GcnArch::UDNA
                    );
                    if gfx12 && m > 0 && n > 0 && k > 0 {
                        let n_tiles = n.div_ceil(16);
                        let n_windows = k.div_ceil(32);
                        let m_tiles = m.div_ceil(16);
                        // B-prologue first: quantize X into fragment order once
                        // per (M-tile, window) in cached scratch, then the GEMM
                        // reads plain fragments. Same-stream ordering makes the
                        // reuse safe (WhiteRaven act-prologue discipline).
                        let b_scratch = self.white_raven_act_scratch(m_tiles * n_windows * 512)?;
                        self.launch_grey_raven_b_prologue(
                            a_storage, &b_scratch, m, k, m_tiles, n_windows,
                        )?;
                        self.launch_grey_raven_gemm(
                            b_storage,
                            &b_scratch,
                            &out_storage,
                            m,
                            n,
                            k,
                            n_tiles,
                            n_windows,
                        )?;
                    } else if gfx12 {
                        return Err(Error::Backend(format!(
                            "ROCm GreyRaven-HW: degenerate shape m={m} n={n} k={k}"
                        )));
                    } else {
                        // Slow path, correct everywhere: decode the HW blob on
                        // the host, upload F32, regular matmul. Per-call D2H +
                        // H2D; fine for non-gfx12 bring-up, never hot.
                        let blob = b_storage.copy_to_host().map_err(|e| {
                            Error::Backend(format!("grey fallback: download failed: {e}"))
                        })?;
                        let w = grim_quant::grey_raven::dequant_grey_raven_hw(&blob, n, k)
                            .map_err(|e| {
                                Error::Backend(format!("grey fallback: decode failed: {e}"))
                            })?;
                        let b_f32 = CoreTensorOps::from_cpu(
                            self,
                            &w,
                            &Shape::new(vec![n, k]),
                            DType {
                                arith: ArithType::F32,
                                storage: DTypeStorage::Native,
                            },
                        )?;
                        return self.matmul(a, b_f32.as_ref(), out_shape);
                    }
                } else {
                    // No fused block-quant GEMM on this backend. Falling through to
                    // `matmul` would reinterpret packed codes as F32 and emit
                    // garbage, so refuse explicitly and let the caller fall back.
                    return Err(Error::Unimplemented(format!(
                        "ROCm quantized_matmul: no fused kernel for block format {bd:?}"
                    )));
                }
            }
            _ => {
                return self.matmul(a, b_packed, out_shape);
            }
        }

        let handle: Box<dyn ComputeHandle> = Box::new(ReadyHandle);
        Ok((Box::new(out_storage), handle))
    }

    /// WI-F5-close: fused dequant backward dispatch (the lattice point [see: `grim-autograd::matmul_backward`]
    fn quantized_matmul_backward_dx(
        &self,
        dy: &dyn BackendStorage,
        b_packed: &dyn BackendStorage,
        b_scales: &[f32],
        default_bpw: u8,
        m: usize,
        n: usize,
        k: usize,
        out_shape: &Shape,
        residuals: Option<&grim_tensor::QuantizedMatmulBackwardResiduals>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        FUSED_BACKWARD_DISPATCH_STATS
            .attempts
            .fetch_add(1, Ordering::Relaxed);

        // Both operands must already be ROCm-resident for the kernel to run
        let dy_storage = match dy.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => {
                return Err(Error::Backend(
                    "quantized_matmul_backward_dx: dy not ROCm-resident; CPU fallback expected"
                        .into(),
                ));
            }
        };
        let b_storage = match b_packed.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => return Err(Error::Backend(
                "quantized_matmul_backward_dx: b_packed not ROCm-resident; CPU fallback expected"
                    .into(),
            )),
        };

        // Extract residual metadata or use defaults when absent.
        let outlier_count = residuals.map(|r| r.outlier_count).unwrap_or(0);
        let outlier_indices_ptr = residuals
            .and_then(|r| {
                if r.outlier_count > 0 {
                    Some(r.outlier_indices_ptr())
                } else {
                    None
                }
            })
            .unwrap_or(std::ptr::null());
        let outlier_values_ptr = residuals
            .and_then(|r| {
                if r.outlier_count > 0 {
                    Some(r.outlier_values_ptr())
                } else {
                    None
                }
            })
            .unwrap_or(std::ptr::null());
        let backup1_bpw = residuals.map(|r| r.backup1_bpw).unwrap_or(0);
        let backup1_codes_offset = residuals.map(|r| r.backup1_codes_offset).unwrap_or(0);
        let backup1_scale_offset = residuals.map(|r| r.backup1_scale_offset).unwrap_or(0);
        let backup2_bpw = residuals.map(|r| r.backup2_bpw).unwrap_or(0);
        let backup2_codes_offset = residuals.map(|r| r.backup2_codes_offset).unwrap_or(0);
        let backup2_scale_offset = residuals.map(|r| r.backup2_scale_offset).unwrap_or(0);

        // Allocate the dX output buffer (f32 row-major [M, K]).
        let dx_storage = match out_shape.dims() {
            &[mm, kk] if mm == m && kk == k => RocmStorage::alloc_gpu(
                out_shape,
                DType {
                    arith: ArithType::F32,
                    storage: DTypeStorage::Native,
                },
                &self.allocator,
                self.ordinal,
            )?,
            other => {
                return Err(Error::Shape(format!(
                    "quantized_matmul_backward_dx: out_shape must be [{m},{k}], got {:?}",
                    other
                )));
            }
        };

        // Pack scales into a temporary ROCm buffer so the kernel can reach them.
        // `grim_fused_dequant_backward_gemm_f16` (and the matching forward `grim_fused_dequant_gemm_f16`) read scales as `const unsigned char*` and divide by.
        let scales_storage = if b_scales.is_empty() {
            None
        } else {
            let byte_scales: Vec<u8> = b_scales
                .iter()
                .map(|&s| {
                    let n = s.clamp(0.0f32, 1.0f32) * 255.0f32;
                    n.round().clamp(0.0f32, 255.0f32) as u8
                })
                .collect();
            Some(RocmStorage::copy_from_host_raw_bytes(
                &byte_scales,
                &Shape::new(vec![byte_scales.len()]),
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
                &self.allocator,
                self.ordinal,
            )?)
        };
        let b_scales_ptr = match &scales_storage {
            Some(s) => match s.device_ptr {
                Some(raw) => raw as *const c_void,
                None => {
                    return Err(Error::Backend(
                        "quantized_matmul_backward_dx: scales alloc missing gpu ptr".into(),
                    ));
                }
            },
            None => std::ptr::null(),
        };

        // Call the actual kernel based on quantization storage type (not bpw,
        use grim_tensor::{BlockDtype, FloatPackScheme, KQuantScheme};
        match b_storage.dtype().storage {
            DTypeStorage::KQuant(KQuantScheme::Q4K) => {
                self.launch_fused_dequant_backward_gemm_q4k(
                    dy_storage,
                    b_storage,
                    b_scales_ptr,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q80) => {
                self.launch_fused_dequant_backward_gemm_q8_0(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q5K) => {
                self.launch_fused_dequant_backward_gemm_q5k(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q6K) => {
                self.launch_fused_dequant_backward_gemm_q6k(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q2K) => {
                self.launch_fused_dequant_backward_gemm_q2k(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q3K) => {
                self.launch_fused_dequant_backward_gemm_q3k(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ1S) => {
                // Backward: scalar fused-dequant GEMM (ggml-quants.c:2650).
                self.launch_fused_dequant_backward_gemm_iq1s(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ1M) => {
                // Backward: scalar fused-dequant GEMM (ggml-quants.c:2675).
                self.launch_fused_dequant_backward_gemm_iq1m(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ2XXS) => {
                self.launch_fused_dequant_backward_gemm_iq2xxs(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ2XS) => {
                self.launch_fused_dequant_backward_gemm_iq2xs(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ2S) => {
                self.launch_fused_dequant_backward_gemm_iq2s(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ3XXS) => {
                self.launch_fused_dequant_backward_gemm_iq3xxs(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ3S) => {
                self.launch_fused_dequant_backward_gemm_iq3s(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ4NL) => {
                self.launch_fused_dequant_backward_gemm_iq4nl(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::IQ4XS) => {
                self.launch_fused_dequant_backward_gemm_iq4xs(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::Block(BlockDtype::Fp8)
            | DTypeStorage::FloatPack(FloatPackScheme::Fp8) => {
                if self.gpu_target.starts_with("gfx12") {
                    self.launch_fused_dequant_backward_gemm_fp8_mfma(
                        dy_storage,
                        b_storage,
                        &dx_storage,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.launch_fused_dequant_backward_gemm_fp8(
                        dy_storage,
                        b_storage,
                        &dx_storage,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DTypeStorage::FloatPack(FloatPackScheme::MxFp4) => {
                let exps_storage = if !b_scales.is_empty() {
                    let exps_u8: Vec<u8> = b_scales
                        .iter()
                        .map(|s| s.round().clamp(0.0, 255.0) as u8)
                        .collect();
                    RocmStorage::copy_from_host_raw_bytes(
                        &exps_u8,
                        &Shape::new(vec![exps_u8.len()]),
                        DType {
                            arith: ArithType::U8,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?
                } else {
                    RocmStorage::alloc_gpu(
                        &Shape::new(vec![(k * n).max(32) / 32]),
                        DType {
                            arith: ArithType::U8,
                            storage: DTypeStorage::Native,
                        },
                        &self.allocator,
                        self.ordinal,
                    )?
                };
                let codes_ptr = b_storage
                    .device_ptr
                    .ok_or_else(|| Error::Backend("mxfp4 backward: b has no device ptr".into()))?;
                let exps_ptr = exps_storage.device_ptr.ok_or_else(|| {
                    Error::Backend("mxfp4 backward: exps has no device ptr".into())
                })?;

                self.launch_fused_dequant_backward_gemm_mxfp4(
                    dy_storage,
                    codes_ptr,
                    exps_ptr,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::FloatPack(FloatPackScheme::MxFp8) => {
                let dummy_exps = RocmStorage::alloc_gpu(
                    &Shape::new(vec![(k * n).max(32) / 32]),
                    DType {
                        arith: ArithType::U8,
                        storage: DTypeStorage::Native,
                    },
                    &self.allocator,
                    self.ordinal,
                )?;
                let fp8_ptr = b_storage
                    .device_ptr
                    .ok_or_else(|| Error::Backend("mxfp8 backward: b has no device ptr".into()))?;
                let exps_ptr = dummy_exps.device_ptr.ok_or_else(|| {
                    Error::Backend("mxfp8 backward: exps has no device ptr".into())
                })?;

                self.launch_fused_dequant_backward_gemm_mxfp8(
                    dy_storage,
                    fp8_ptr,
                    exps_ptr,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::ResidualPacked(cfg) => {
                // Mirror the forward `enabled` gate: when the fused backward path is disabled, fall back to a standard matmul of dY against the transposed dequantized B (same behavior as the forward fallback at line ~2252).
                // This fixes the asymmetry where the forward dispatch honors `FusedDequantGemmConfig::enabled` but the backward dispatch unconditionally.
                if !self.fused_dequant_gemm_enabled.load(Ordering::Relaxed) {
                    FUSED_BACKWARD_DISPATCH_STATS
                        .fallback_calls
                        .fetch_add(1, Ordering::Relaxed);
                    grim_core::emit_fallback(
                        "grim-backend-rocm/quant_matmul",
                        grim_core::FallbackReason::FusedQuantGemmDisabled,
                        format!("backward m={m} n={n} k={k}"),
                    );
                    return self.matmul(dy, b_packed, out_shape);
                }
                self.launch_fused_dequant_backward_gemm_f16(
                    dy_storage,
                    b_storage,
                    b_scales_ptr,
                    &dx_storage,
                    m,
                    n,
                    k,
                    cfg.bpw,
                    outlier_count,
                    outlier_indices_ptr,
                    outlier_values_ptr,
                    backup1_bpw,
                    backup1_codes_offset,
                    backup1_scale_offset,
                    backup2_bpw,
                    backup2_codes_offset,
                    backup2_scale_offset,
                )?;
            }
            DTypeStorage::Native => {
                // Unquantized weights: no dequant needed. Use straight matmul (dY @ B^T).
                return self.matmul(dy, b_packed, out_shape);
            }
            DTypeStorage::GroupInt(cfg) => {
                // GPTQ/EfficientQAT fused dequant backward: mirror the forward GroupInt arm instead of falling into the ResidualPacked-style `_`
                // catch-all, whose kernel ABI (u8 scales / backup regions) does not match the GPTQ packed layout.
                if !matches!(cfg.bits, 2 | 4 | 8) {
                    return Err(Error::Backend(format!(
                        "gptq quantized_matmul_backward_dx: unsupported bit width {}",
                        cfg.bits
                    )));
                }
                let (qw_off, qz_off, sc_off, gi_off, has_g_idx) =
                    Self::gptq_segment_offsets(cfg.bits, cfg.group_size, k, n, b_storage.bytes())?;
                self.launch_gptq_dequant_backward_gemm(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                    cfg.bits,
                    cfg.group_size,
                    has_g_idx,
                    qw_off,
                    qz_off,
                    sc_off,
                    gi_off,
                )?;
            }
            DTypeStorage::Awq(cfg) => {
                // AWQ fused dequant backward dX:
                if !matches!(cfg.bits, 2 | 4 | 8) {
                    return Err(Error::Backend(format!(
                        "awq quantized_matmul_backward_dx: unsupported bit width {}",
                        cfg.bits
                    )));
                }
                let (qw_off, qz_off, sc_off) =
                    Self::awq_segment_offsets(cfg.bits, cfg.group_size, k, n, b_storage.bytes())?;
                self.launch_awq_dequant_backward_gemm(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                    cfg.bits,
                    cfg.group_size,
                    qw_off,
                    qz_off,
                    sc_off,
                )?;
            }
            DTypeStorage::W4A16(_)
            | DTypeStorage::EmbeddingWNA16Int
            | DTypeStorage::W4A4OstQuant(_) => {
                // Weight-only (W4A16), embedding (EmbeddingWNA16Int), and W4A4 (W4A4OstQuant) formats are
                // inference-only: no weight-gradient kernel exists. Fail loudly.
                return Err(Error::Backend(
                    "quantized_matmul_backward_dx: W4A16/EmbeddingWNA16Int have no backward \
                     kernel; these are inference-only"
                        .into(),
                ));
            }
            DTypeStorage::WNA16 => {
                // Fused dequant-GEMM backward: dX[M, K] = dY[M, N] @ deq(B)[N, K].
                let (n_bit_raw, blocks_raw) = Self::wna16_read_params(b_storage, self.ordinal)?;
                let mut n_bit_v = n_bit_raw as i32;
                let mut blocks_v = blocks_raw as i32;
                self.launch_elementwise_dequant_gemm_backward(
                    "grim_wna16_dequant_gemm_backward_dx",
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                    &mut [arg(&mut n_bit_v), arg(&mut blocks_v)],
                )?;
            }
            DTypeStorage::CompressedTensorsW8A8Int8 => {
                self.launch_elementwise_dequant_gemm_backward(
                    "grim_w8a8_int8_dequant_gemm_backward_dx",
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                    &mut [],
                )?;
            }
            DTypeStorage::CompressedTensorsW8A8Fp8 => {
                self.launch_elementwise_dequant_gemm_backward(
                    "grim_w8a8_fp8_dequant_gemm_backward_dx",
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                    &mut [],
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::Q2_0) => {
                // Q2_0 has its own backward kernel. Until this arm existed the
                // scheme fell through to the `_` arm below, which calls
                // `launch_fused_dequant_backward_gemm_f16` -- that reads the
                // weight as f16, i.e. it read the 18-byte packed code stream as
                // half-precision floats and returned finite, plausible, garbage
                // gradients with no fault and no NaN.
                self.launch_fused_dequant_backward_gemm_q2_0(
                    dy_storage,
                    b_storage,
                    &dx_storage,
                    m,
                    n,
                    k,
                )?;
            }
            DTypeStorage::KQuant(KQuantScheme::GsqRco3p5) => {
                // GSQ-RCO has NO backward kernel, and this arm is the only
                // thing standing between it and silent gradient corruption.
                //
                // The forward route is CityCrow: `repack_to_u4_lanes` converts
                // the 18-byte blocks to the u4 group-128 lanes
                // `grim_dot8_w4a4_gemv` consumes. A backward kernel would have
                // to read those u4 lanes, not the source blocks, so it is not a
                // Q2_0-shaped kernel with a different offset -- the weight
                // layout on the backward path genuinely differs, and writing it
                // is its own piece of work rather than an arm here.
                //
                // The `_` arm's f16 residual-packing kernel would read the
                // packed code bytes as half-precision floats. Refusing is the
                // point.
                return Err(Error::Backend(
                    "GsqRco3p5 has no ROCm backward_dx kernel. Its forward \
                     route (CityCrow u4 lanes) is inference-only, and its weight \
                     layout on the backward path would be those u4 lanes rather \
                     than the source 18-byte blocks, so this is not a Q2_0 arm \
                     with a different offset. Refusing rather than falling \
                     through to the f16 residual-packing kernel, which would read \
                     packed code bytes as f16 and return plausible garbage \
                     gradients."
                        .into(),
                ));
            }
            _ => {
                self.launch_fused_dequant_backward_gemm_f16(
                    dy_storage,
                    b_storage,
                    b_scales_ptr,
                    &dx_storage,
                    m,
                    n,
                    k,
                    default_bpw,
                    outlier_count,
                    outlier_indices_ptr,
                    outlier_values_ptr,
                    backup1_bpw,
                    backup1_codes_offset,
                    backup1_scale_offset,
                    backup2_bpw,
                    backup2_codes_offset,
                    backup2_scale_offset,
                )?;
            }
        }

        FUSED_BACKWARD_DISPATCH_STATS
            .kernel_calls
            .fetch_add(1, Ordering::Relaxed);

        let handle: Box<dyn ComputeHandle> = Box::new(ReadyHandle);
        Ok((Box::new(dx_storage), handle))
    }
}

/// WMMA tiled-quant dispatch gate (RDNA3/4, wave32 only).
/// The tiled kernels use 128-thread (4x wave32) blocks with cross-wave LDS
/// sharing, which is only correct when every output tile is whole:
/// M % 16 == 0, N % 64 == 0, K % blk == 0 (one full super-block per row).
/// Wave64 (CDNA) devices never qualify. Everything else takes the scalar
/// fused-dequant path, which is exact for arbitrary shapes.
///
/// Fence the activation-quantize launch against the subsequent dot4 GEMV.
/// On the cold-JIT path the quantize kernel and the GEMV can end up on
/// different streams/contexts; the GEMV then reads the (zeroed) activation
/// buffer before the quantize kernel's writes land. Record an event on the
/// quantize stream and make the compute stream wait on it.
fn fence_act_quant(dev: &RocmDevice, quantize_stream: *mut c_void) {
    use crate::device::handles::hipStreamWaitEvent;
    let _ = quantize_stream;
    // Under capture both launches share the capture stream, so ordering is
    // implicit and the cached event is not recorded - do nothing.
    if dev.is_capturing() {
        return;
    }
    let _dev_guard = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    // Reuse the per-device event that launch_quantize_q8_1 already recorded on
    // the quantize stream. The previous body created, recorded, waited on and
    // destroyed a FRESH event on every call - two driver calls per attention
    // launch for an edge the cached event already expresses.
    let ev = dev.q81_quant_event();
    if !ev.is_null() {
        unsafe {
            let _ = hipStreamWaitEvent(dev.active_stream(), ev, 0);
        }
    }
}

/// Whether a quantized GEMM may use the f16-WMMA matrix-core path.
///
/// The M extent is deliberately UNCONSTRAINED (`m > 0` only). The kernel masks
/// every partial tile — A fill `(row < M && kk < K) ? A[...] : 0`, B dequant
/// guarded by `col < N && kk < K` else zeros, C store `row < M && col < N` — so
/// `m % 16 == 0` was never a correctness requirement, and it excluded every real
/// prefill shape: the 9B's 5-token prompt is M=5 and a 4K-token prompt is
/// M=4056, neither a multiple of 16.
///
/// Reference for the tiling: FlyDSL `kernels/gemm/rdna_f16_gemm.py`, written for
/// gfx120x (this card), documents the 16x16x16 WMMA atom and that the fragment
/// load does not require the M extent to be a multiple of the fragment height
/// (`load_matrix_sync` from rocWMMA, which grim's kernel already uses).
/// `partial_m_tiles_are_accepted` pins this contract.
///
/// `k % blk` is a genuine format precondition: a packed row is whole quant
/// blocks and the dequant indexes `kk / blk`. `n % 64` is conservative rather
/// than required (the kernel masks columns too); retained because no measured
/// shape needs it relaxed, and pinned by the same test so relaxing it later is a
/// deliberate act.
/// Env-gated per-launch big-tile trace (GRIM_BIG_GEMM_TRACE) is latched in
/// `device::util::knobs`: one line per big-tile GEMM with its shape, for
/// per-GEMM accounting against the model's call sites.
fn wmma_quant_tile_ok(wave32: bool, m: usize, n: usize, k: usize, blk: usize) -> bool {
    m > 0 && wave32 && n % 64 == 0 && k % blk == 0
}

/// Shape gate for the five per-scheme WMMA dispatch arms (`GRIM_WMM_QUANT` retired in Phase 7 item 11).
fn wmma_quant_path_ok(wave32: bool, m: usize, n: usize, k: usize, blk: usize) -> bool {
    wmma_quant_tile_ok(wave32, m, n, k, blk)
}

/// Whether decode GEMVs should use the exact fused-dequant leg instead of
/// quantizing the activation to Q8_1 for the dot4 kernel.
///
/// Measured on Xing4.0's `o_proj` (Q4_K, m=1) against a host oracle built
/// from the dequantized weight:
///   dot4 with a Q8_1 activation .... rel 6.2e-3 (graph) / 1.4e-2 (eager)
///   fused dequant with an F32 act ... rel 5.8e-7
/// So the Q8_1 activation quantization IS the error, and because eager and the
/// graph quantize differently it also puts ~0.6% between them — which then
/// compounds over the residual stream and diverges their greedy tokens.
///
/// ONE switch, read by BOTH dispatch sites (the graph's `linear_decode_into`
/// and eager's `quantized_matmul`). Two switches with different defaults is
/// precisely how those two paths drifted apart in the first place.
/// The LM head is the one tensor whose OUTPUT IS THE TOKEN, so it is the one
/// tensor where a quantised activation is not an acceptable trade.
///
/// `n > 65536` is the existing convention for "this is the vocab-scale GEMV"
/// (the Q4_K exact leg above uses the same test to recognise the head). The
/// 27B's vocab is 248320 and the 9B's is 151936; no projection inside a model
/// body reaches 65536 columns.
pub(crate) const GRIM_VOCAB_HEAD_MIN_COLS: usize = 65_536;

/// Whether a K-quant tensor may ride the Q8_1-activation dot4 leg.
///
/// M7.2e. The dot4 leg's kernel is exact (the Q6_K one agrees with the host
/// dequant to 6.3e-7 when both consume the same q8_1 codes), but the leg
/// QUANTISES THE ACTIVATION, and that quantization is worth ~3.6e-3 rms
/// relative on the output. Inside a model body that error is diluted over
/// 64 layers; in the LM head it lands directly in the logits, where the
/// measured top-1 margin is often smaller than the logit error:
///
///   real 27B output.weight (Q6_K, n=248320, k=5120), exact leg vs dot4 leg:
///     max|dlogit| 0.028 on logits of magnitude ~4.7
///     top-1 margin 0.0096 .. 0.497 over 8 hidden states
///     0/8 argmax flips, but one state had err/margin = 2.9
///
/// So the head keeps the exact path and the body may take the dot4 leg.
/// This is the same trade `exact_decode_gemv` already makes for Q4_K, and
/// the same one llama.cpp makes (it quantizes the lm_head activation to
/// Q8_0 as well) — grim is choosing to be exact where it is cheap to be.
pub(crate) fn kquant_dot4_ok_for(n: usize) -> bool {
    n < GRIM_VOCAB_HEAD_MIN_COLS
}

pub(crate) fn decode_w4a4_enabled() -> bool {
    std::env::var("GRIM_DECODE_W4A4")
        .map(|v| v == "1" || v == "true" || v == "on")
        .unwrap_or(false)
}

pub(crate) fn exact_decode_gemv() -> bool {
    // Small-M policy (T2): resettable, no OnceLock.
    crate::device::compute::small_m_policy::exact_decode_gemv()
}

/// `GRIM_EAGER_Q81_CACHE` kill-switch (latched): `0`/`false`/`off` disables
/// the eager Q8_1 activation cache. One latch shared by every dispatch site.
#[inline]
pub(crate) fn eager_q81_cache_enabled() -> bool {
    !matches!(
        crate::device::util::knobs::GRIM_EAGER_Q81_CACHE.get(),
        Ok("0" | "false" | "off")
    )
}

/// `GRIM_KQUANT_DEQUANT_PREFILL` kill-switch (latched).
#[inline]
pub(crate) fn kquant_dequant_prefill_enabled() -> bool {
    !matches!(
        crate::device::util::knobs::GRIM_KQUANT_DEQUANT_PREFILL.get(),
        Ok("0" | "false" | "off")
    )
}

/// `GRIM_KQUANT_DEQUANT_PREFILL_GFX1200` kill-switch (latched, gfx1200 only).
#[inline]
pub(crate) fn kquant_dequant_prefill_gfx1200_enabled() -> bool {
    !matches!(
        crate::device::util::knobs::GRIM_KQUANT_DEQUANT_PREFILL_GFX1200.get(),
        Ok("0" | "false" | "off")
    )
}

#[cfg(test)]
mod kquant_dot4_head_gate_tests {
    use super::kquant_dot4_ok_for;

    /// The head carve-out is a boundary, and a boundary is exactly the kind
    /// of thing that is off by one in a way nothing else notices: a head that
    /// silently took the dot4 leg would put a 0.6% logit error straight into
    /// the token, and a body tensor that took the exact leg would just be
    /// slow. Both ends are pinned here.
    #[test]
    fn the_vocab_head_is_excluded_and_the_body_is_not() {
        assert!(!kquant_dot4_ok_for(65_536), "the head must stay exact");
        assert!(
            !kquant_dot4_ok_for(248_320),
            "the 27B's vocab must stay exact"
        );
        assert!(
            !kquant_dot4_ok_for(151_936),
            "the 9B's vocab must stay exact"
        );
        assert!(
            kquant_dot4_ok_for(65_535),
            "the body below the head must not"
        );
        assert!(kquant_dot4_ok_for(17_408), "a 27B projection must not");
        assert!(kquant_dot4_ok_for(1_024), "a small tensor must not");
    }
}

#[cfg(test)]
mod wmma_tile_gate_tests {
    use super::wmma_quant_tile_ok;

    /// RED/GREEN guard for the M clause of the WMMA tile gate.
    ///
    /// The f16-WMMA quantized kernel masks EVERY partial tile: the A fill is
    /// `(row < M && kk < K) ? A[...] : 0`, the B dequant is guarded by
    /// `col < N && kk < K` (else zeros), and the C store is guarded by
    /// `row < M && col < N`. So a row count that is not a multiple of the
    /// 16-row WMMA tile is already handled correctly, and requiring
    /// `m % 16 == 0` only kept the matrix-core path away from real prefill
    /// shapes (the 9B's is M=5).
    ///
    /// Reference for the tiling: FlyDSL `kernels/gemm/rdna_f16_gemm.py`, which
    /// is written for gfx120x (this card) and documents the 16x16x16 WMMA atom,
    /// the 2x2 wave layout and the K-padded LDS tiles; and rocWMMA's
    /// `load_matrix_sync`/`store_matrix_sync`, whose fragment load does not
    /// require the M extent to be a multiple of the fragment height.
    #[test]
    fn partial_m_tiles_are_accepted() {
        const BLK: usize = 256;
        // Accepted for ANY M: the kernel masks the tail rows.
        for m in [1usize, 5, 15, 16, 17, 251] {
            assert!(
                wmma_quant_tile_ok(true, m, 64, 256, BLK),
                "m={m} must be accepted: the WMMA kernel masks rows >= M"
            );
        }
        // Still rejected: these are real preconditions, not conservatism.
        assert!(
            !wmma_quant_tile_ok(false, 5, 64, 256, BLK),
            "wave64 (CDNA) has no WMMA path"
        );
        assert!(
            !wmma_quant_tile_ok(true, 5, 64, 255, BLK),
            "k must be a multiple of the quant block: rows are whole blocks"
        );
        // And the N clause is retained conservatively (the kernel masks columns
        // too, so this one is stricter than necessary) — pinned so that
        // relaxing it later is a deliberate, tested act rather than a drive-by.
        assert!(
            !wmma_quant_tile_ok(true, 5, 63, 256, BLK),
            "n % 64 is retained: conservative, not required by the kernel"
        );
    }
}

#[cfg(test)]
mod env_latch_tests {

    // Counted bypass: knobs toggled at runtime by existing parity tests
    // (GRIM_DOT_GEMV, GRIM_IQ_MMQ_PREFILL, GRIM_DECODE_W4A4, GRIM_STREAMK,
    // GRIM_STREAMK_SPLITS) deliberately stay unlatched here. A latch freezes
    // the first value, and those tests set both values in one process; a
    // reset hook would have to live in test files this lane does not own.
    use super::*;
    use crate::device::util::{env_read_count, env_read_count_lock, knobs, reset_env_read_counts};

    /// T1.6b: repeated dispatch through the latched knobs reads each `GRIM_*`
    /// environment value at most once per process, and never again after.
    #[test]
    fn dispatch_helpers_read_each_env_once() {
        let _count_lock = env_read_count_lock();
        reset_env_read_counts();
        for _ in 0..64 {
            let _ = eager_q81_cache_enabled();
            let _ = kquant_dequant_prefill_enabled();
            let _ = kquant_dequant_prefill_gfx1200_enabled();
        }
        for (name, knob) in [
            ("GRIM_EAGER_Q81_CACHE", &knobs::GRIM_EAGER_Q81_CACHE),
            (
                "GRIM_KQUANT_DEQUANT_PREFILL",
                &knobs::GRIM_KQUANT_DEQUANT_PREFILL,
            ),
            (
                "GRIM_KQUANT_DEQUANT_PREFILL_GFX1200",
                &knobs::GRIM_KQUANT_DEQUANT_PREFILL_GFX1200,
            ),
        ] {
            assert!(
                knob.is_initialized(),
                "{name} must be latched after dispatch"
            );
            assert!(
                env_read_count(name) <= 1,
                "{name} read {} times; a latched knob reads the environment once",
                env_read_count(name)
            );
        }
        let once = env_read_count("GRIM_EAGER_Q81_CACHE");
        for _ in 0..64 {
            let _ = eager_q81_cache_enabled();
        }
        assert_eq!(
            env_read_count("GRIM_EAGER_Q81_CACHE"),
            once,
            "repeated dispatch must not re-read the environment"
        );
    }
}
