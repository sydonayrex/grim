# Purpose

`src/device/quant/` owns the quantization surface of `RocmDevice`. `mod.rs` holds the
trait-required `impl QuantOps for RocmDevice` (`quantize`, `fused_quant_gemm`,
`quantized_matmul`) and the dispatch that routes each format to a launcher. The
siblings own the per-family work: K-quants (`dequant_k_quants`), IQ-family
(`dequant_iq_quants`), FP/MXFP/NVFP4/F16 (`dequant_fp_quants`), Q2_0
(`dequant_q2_0`), host-side dequantization and CPU mirrors (`dequant_host`),
GPTQ/AWQ/Marlin/BitNet/OSTQuant/WNA16 weight-only GEMMs (`gptq_awq`), MXFP tiled and
split-K GEMMs (`mxfp_gemm`), forward quantizers (`quantize_forward`), MTP row-invariant
GEMV arms (`mtp_mrow`), and WMMA capability routing plus the `GpuDequant` impl
(`wmma_routing`).

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain and narrow.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Quantized kernel work
  - Source: `grim-kernel`, `rocm-kernels`, `rocm-quantization-inference`
  - Trigger: dequant GEMMs, format dispatch, WMMA routing, arch gates.
- Speculative decoding / MTP
  - Source: `grim-mtp`
  - Trigger: MTP verify-window rows and row-invariant GEMV arms.
- Measurement
  - Source: `rocm-profiling-perf`, `benchmarking`
  - Trigger: arm selection or performance claims.

# Local Contracts

- **Formats are shared, not forked.** Format constants and codecs live in
  `grim-quant` / `grim-format`; this module dispatches on them.
- **K comes from the weight.** When the activation is a packed Q8_1 buffer
  (`ArithType::U8`, `(k/32)*36` bytes) the last dim is not K; `quantized_matmul` takes
  K from the weight's last dim. Deriving it from the activation reads B out of bounds.
- **WMMA routing needs all three.** `wmma_route_decision` is true only with a
  per-tensor `LayoutHintTag::PackedQuantWmma { bits }` where bits is 2/3/4/8, an F16
  output arith type, and the WMMA config enabled.
- **Host dequant may decline.** `GpuDequant::dequantize` returns `Ok(None)` when a
  storage has no WMMA host-dequant arm; the caller must use the generic dequant path.
- **Host dequant is serialized per device.** The conversion pack loop runs under
  rayon; concurrent conversion on one device faulted with `hipErrorLaunchFailure`
  (719). `dequant_serial_lock(ordinal)` (16 locks, `ordinal.min(15)`) makes it take
  the serial path, which is bit-exact against the CPU oracle at the largest
  checkpoint sizes.
- **Shipping quant gates stay on.** q2k..q6k are in `default` because dispatch routes
  to their fused kernels unconditionally; a non-default build crashes Q2_K/Q3_K
  models at first forward. A family gate must satisfy the parity recipe documented
  in `Cargo.toml` (cfg in `kernels/mod.rs`, compiles, Charon symbol, WMMA symbol,
  cache-key marker).
- **Opt-in arms must be measured.** `try_mmq_prefill` requires
  `GRIM_IQ_MMQ_PREFILL`, gfx12, `k % 256 == 0`, and
  `mmq_auto_preferred_for_shape`; it stays opt-in because it measured 2.2x slower at
  m=64.
- **Q8_1 activation reuse is tagged.** The per-device `act_q81_buf` is reused only
  when `(src uid, m, k, buffer ptr)` matches; caching is off during capture and can
  be disabled with `GRIM_EAGER_Q81_CACHE=0`.
- **Dispatch stats are the proof.** `FUSED_FORWARD_DISPATCH_STATS` and
  `FUSED_BACKWARD_DISPATCH_STATS` count attempts, kernel calls, and fallbacks - use
  them to show which arm ran.
- **MTP rows must be row-invariant.** MTP commits state from verify rows, so an arm
  that partitions the reduction differently from M=1 compounds ulp differences.
- **Q2_0 is separate by geometry.** 18 bytes per 64 elements is not a 256-element
  super-block format, so it lives in its own module.

# Work Guidance

- Build: `cargo build -p grim-backend-rocm`; per-family check:
  `cargo check -p grim-backend-rocm --features q4k,q5k,fp8`.
- CPU-tier tests: `cargo test -p grim-backend-rocm` (CPU-oracle parity lives in
  `tests/standalone_dequant_parity.rs`, `tests/q4k_dequant_diag.rs`,
  `tests/q8_0_diag.rs`, ...).
- Parity/test umbrella (cubecl JIT toolchain): `cargo test -p grim-backend-rocm
  --features parity-tests`.
- GPU tier: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm -- --ignored`.
- Debugging knobs: `GRIM_QMM_TRACE=1` traces quantized matmul dispatch;
  `GRIM_WMMA` / `GRIM_WMMA_M_MAX` control WMMA selection;
  `GRIM_KQUANT_DEQUANT_PREFILL` selects the K-quant prefill dequant path;
  `GRIM_IQ_MMQ_PREFILL=1` enables the MMQ prefill arm.
- Adding a format: define it in `grim-quant`/`grim-format` first, add its kernel under
  `src/kernels/`, gate it in `Cargo.toml` if it is a family, wire `HsaoKernelCache`
  plus the Charon/WMMA siblings, then add a CPU-oracle parity test.

# Verification

- `cargo test -p grim-backend-rocm` (CPU tier) and the GPU tier above on a ROCm box;
  no GPU CI runner exists, so record local output. Current pass/fail state is not
  asserted here (unknown in this environment).
- `cargo fmt --all -- --check` and clippy with `-D warnings`.

# Child TLDR Index

No child TLDRs.
