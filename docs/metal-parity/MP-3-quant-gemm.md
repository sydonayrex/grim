---
id: MP-3
state: resolved
area: quant-gemm
---

Specialized quantized GEMM families (MP-3): GPTQ, AWQ, NVFP4, Nutcracker, W8A8, f16 decode GEMM, MXFP4 GEMM and the fused_quant_gemm_* variants have no Metal kernels; CUDA has dedicated families for each.

Evidence: kernel-name mapping in [README.md](README.md).
- First quant GEMM family: `grim_fused_dequant_gemm_mxfp8` (A f32 x MXFP8 B), wired into `quantized_matmul` for MxFp8 storage, with a CPU-reference parity test.
- Second quant GEMM family: `grim_fused_dequant_gemm_nvfp4` (A f32 x NVFP4 B), wired into `quantized_matmul` for NvFp4 storage, with a CPU-reference parity test.
- Third quant GEMM family: `grim_fused_dequant_gemm_nutfp4` (Nutcracker decode over the NVFP4 byte layout), wired into `quantized_matmul` for NutFp4 storage, with a CPU-reference parity test.
- Fourth quant GEMM family: `grim_decode_gemm_f16` (f16 x f16 with f32 accumulation) as `MetalDevice::decode_gemm_f16`, with a parity test.
- Fifth quant GEMM family: `grim_w8a8_fp8_gemm` (FP8 E4M3 x FP8 with per-tensor scales) with a parity test.
- GPTQ/AWQ: blocked on the GroupInt layout logic (`gptq_segment_offsets`) living in the CUDA backend; it must move to a shared crate before Metal can route it.

## GPTQ fused GEMM: extracted reference contract

Storage: `DTypeStorage::GroupInt(GpuIntConfig { bits, group_size, scheme, desc_act })`;
the packed blob is one Metal buffer with length-prefixed segments.

Segment offsets (`gptq_segment_offsets(bits, group_size, k, n, blob_bytes)`):
- `vpw = {2:16, 4:8, 8:1}[bits]`, `groups = ceil(k/group_size)`
- `qw_len = ceil(k/vpw) * n * 4`, `qz_len = groups * ceil(n/vpw) * 4`, `sc_len = groups * n * 4`
- `qw_off = 8`, `qz_off = 8 + qw_len + 8`, `sc_off = qz_off + qz_len + 8`, `gi_off = sc_off + sc_len + 8`
- Optional `g_idx` (u32 per k) makes `blob_bytes` larger; 64-bit entries are rejected.

Per output element `(row, col)` (CUDA `grim_gptq_dequant_gemm`):
```
zpw = ceil(N / vpw)
for kk in 0..K:
    group  = has_g_idx ? g_idx[kk] : kk / group_size
    word   = ((u32*)(B + qw_off))[(kk / vpw) * N + col]
    code   = (word >> ((kk % vpw) * bits)) & ((1 << bits) - 1)
    zword  = ((u32*)(B + qz_off))[group * zpw + col / vpw]
    zero   = (zword >> ((col % vpw) * bits)) & ((1 << bits) - 1)   // +1 for bits == 3
    scale  = ((f32*)(B + sc_off))[group * N + col]
    acc   += A[row * K + kk] * (code - zero) * scale
C[row * N + col] = acc
```
Metal plan: same kernel with the offsets computed host-side (blocked on moving
`gptq_segment_offsets` out of the CUDA crate), plus a CPU-reference parity test.
- GPTQ fused dequant GEMM implemented (`grim_gptq_dequant_gemm`) with the segment-offset layout now shared in `grim_quant::gptq_segment_offsets`; routed from `quantized_matmul` for GroupInt storage (2/4/8-bit, no 3-bit) with a CPU-reference parity test.
- AWQ fused dequant GEMM implemented (`grim_awq_dequant_gemm`), with the segment layout in `grim_quant::awq_segment_offsets`; routed from `quantized_matmul` for `Awq` storage with a CPU-reference parity test.

## 3-bit GPTQ: not a usable parity target

`gptq_segment_offsets` rejects `bits == 3` (`unsupported bit width 3`) in both the
CUDA host and the shared `grim-quant` copy, even though `grim_gptq_read_code3` /
`grim_gptq_read_zero` have 3-bit branches in the CUDA kernel. There is therefore no
defined packed-blob layout to mirror on Metal; the CUDA path cannot dispatch 3-bit
either. Also note the CUDA 3-bit qweight indexing (`base = (k/32)*3*N + col`, words at
`base..base+2`) implies overlapping columns unless the loader packs `[k_group][col][3]`
- worth confirming before anyone implements it. Metal keeps returning a clear
Unimplemented for 3-bit.
- Marlin W4A16 fused GEMM: the pre-existing `grim_marlin_gemm` kernel was dead (unregistered); it is now pipelined and routed from `quantized_matmul` for `W4A16` storage, with a CPU-reference parity test.
- Fused IQ4_NL GEMM added (`grim_fused_dequant_gemm_iq4nl`), sharing the extracted `iq4nl_decode` helper with the standalone kernel; routed from `quantized_matmul` with a CPU-reference parity test.
- Fused IQ4_XS GEMM added (`grim_fused_dequant_gemm_iq4xs`), sharing the extracted `iq4xs_decode` helper; routed from `quantized_matmul` with a CPU-reference parity test.
- Quantized backward GEMM for MXFP8 (`grim_fused_dequant_backward_gemm_mxfp8`, dX = dY . B^T) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- Quantized backward GEMM for Q4_K (`grim_fused_dequant_backward_gemm_q4k`), sharing the extracted `q4k_decode` helper with the standalone dequant kernel; routed from `quantized_matmul_backward_dx` with a CPU-reference parity test.
- FP8 backward GEMM (`grim_fused_dequant_backward_gemm_fp8`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ4_NL backward GEMM (`grim_fused_dequant_backward_gemm_iq4nl`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ4_XS backward GEMM (`grim_fused_dequant_backward_gemm_iq4xs`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ2_XXS backward GEMM (`grim_fused_dequant_backward_gemm_iq2xxs`, codebooks bound at 6/7) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ2_XS backward GEMM (`grim_fused_dequant_backward_gemm_iq2xs`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ2_S backward GEMM (`grim_fused_dequant_backward_gemm_iq2s`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ3_XXS backward GEMM (`grim_fused_dequant_backward_gemm_iq3xxs`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- IQ3_S backward GEMM (`grim_fused_dequant_backward_gemm_iq3s`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test. IQ backward coverage is now complete.
- AWQ backward GEMM (`grim_fused_dequant_backward_gemm_awq`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- Marlin W4A16 backward GEMM (`grim_fused_dequant_backward_gemm_marlin`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- MXFP4 backward GEMM (`grim_fused_dequant_backward_gemm_mxfp4`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- W8A8 int8 GEMM (`grim_w8a8_int8_gemm`, signed int8 operands with per-tensor scales) with a parity test.
- Fused `silu_mul` + Q8_0 quantization (`grim_silu_mul_quant_q8_0`) with a CPU-reference parity test.
- NVFP4 backward GEMM (`grim_fused_dequant_backward_gemm_nvfp4`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- NutFp4 backward GEMM (`grim_fused_dequant_backward_gemm_nutfp4`) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.
- Cross-entropy/log-softmax VJP implemented on Metal (`grim_log_softmax_vjp`, with ignore-index rows zeroed), with a CPU-reference parity test.
- NVFP4 GEMV (`grim_nvfp4_gemv`, c = a . dequant(B[col, :])) implemented with a CPU-reference parity test.
- Nutcracker GEMV (`grim_nutfp4_gemv`) implemented with a CPU-reference parity test.
- Fused QK-Norm + RoPE implemented on Metal (`grim_qk_norm_rope`, in place on Q and K, interleaved or half-split) with a CPU-reference parity test.
- Fused quantize-on-the-fly Q8_0 GEMM (`grim_fused_quant_gemm_q8_0`) implemented with a parity test against the backend quantizer + dequant reference.
- `reshape_and_cache_preshuffled` (vector-tiled K/V cache ingest) implemented with a parity test. The pre-shuffled paged attention reader remains.
- `preshuffled_paged_attention` reader implemented (online softmax over the swizzled K/V cache) with a parity test that feeds it through the ingest kernel.
- `gelu_tanh_mul` (tanh-approximate GELU times a gate) implemented on Metal with a parity test.
- `fused_quant_gemm_q4_k` implemented as the on-device composition of the Q4_K quantizer and fused dequant GEMM. Its parity test exposed and fixed the fused Q4_K forward kernel still using the old interleaved nibble mapping (now `q4k_decode`).

## FP8 fused-quant GEMM: convention mismatch

Composing `quantize_on_device(Fp8)` with the fused FP8 GEMM is wrong: the
quantizer writes a 4-byte f32 scale header before the E4M3 codes, while
`grim_fused_dequant_gemm_fp8` reads B from byte 0. The measured parity error
confirms the off-by-4. Needs a decision: either FP8 weight buffers never carry
the header (and the composition must strip it), or the GEMM takes a header
offset. Same question applies to the other `fused_quant_gemm_*` members built by
composition.
- `fused_quant_gemm_fp8` implemented as a real fused kernel (per-element E4M3 round-trip in-register; no header-prefixed buffer crosses the GEMM boundary - the chosen convention), with a parity test against the quantizer readback.
- `fused_quant_gemm_iq4nl` implemented (per-block nearest-codebook rounding with an amax/127 scale) with a CPU-reference parity test.
- `fused_quant_gemm_nutcracker` implemented (per-16 exponent from amax, nearest E2M1 magnitude, zero mapped to the smallest non-zero code) with a CPU-reference parity test.
- `fused_quant_gemm_q6_k` implemented (per-super-block d, 6-bit per-16 scales, 6-bit codes) with a CPU-reference parity test.
- `fused_quant_gemm_q5_k` implemented (shared d/dmin, 6-bit per-32 scale/min, 5-bit codes) with a CPU-reference parity test.
- `fused_quant_gemm_iq4xs` implemented (super-block d, 6-bit per-32 multipliers biased by 32, IQ4_NL codebook) with a CPU-reference parity test. The fused_quant_gemm_* family is now covered.
- `grim_tanh` implemented (`MetalDevice::tanh_op`) with a parity test. Kernel-name diff classification: every remaining CUDA-only name is either a templated variant, equivalent to a Metal kernel under another name (flash decode stages, marlin_w4a16, mrope_qk, mla_q_kv_norm_split, nutcracker/nvfp4/mxfp4 GEMM/GEMV, fused adamw/lion steps, zero_f32, sample_logits_argmax/stochastic, scythe_persistent_loop, w8a8, gather_rows_bytes, lora_accumulate, embedding_backward), or the undefined fused_quant_gemm_q8_0_packed.
- `fused_quant_gemm_q8_0_packed` implemented (standard 34-byte Q8_0 blocks, `row_groups` kept for contract compatibility) with a parity test. Every CUDA-only kernel name is now implemented or classified as an equivalent.

## Closure (final kernel-name diff)

Every CUDA-only name now has a Metal implementation, either under the same
name or an equivalent: the `fused_quant_gemm_*` family (q8_0, q8_0_packed,
q4_k, q5_k, q6_k, fp8, iq4nl, iq4xs, mxfp4, mxfp8, nutcracker, nvfp4),
`fused_dequant_*` forward/backward for every routed weight format, the
`qkv_attention_*` variants (i8/i4/i2v4, paged_quant for all nine formats,
whitecrow, alibi), FlashDecode split-K + merge (wired through
`MetalDevice::flash_decode`), `mrope`, MLA decode/prefill, the W8A8 FP8/int8
GEMMs, the f16 decode GEMM, and the elementwise/fusion helpers. Any new
CUDA kernel added upstream is a new ticket.

Real-toolchain verification (running the Linux/CUDA build) is tracked
separately and requires CI access or Linux/CUDA hardware.
- GPTQ backward GEMM (`grim_fused_dequant_backward_gemm_gptq`, 2/4/8-bit plus the corrected 3-bit extraction) routed from `quantized_matmul_backward_dx`, with a CPU-reference parity test.

## Open end: parallel Metal test flake

`test_metal_gptq_backward_gemm` passes alone and with `--test-threads=1` (whole suite green, 162 tests) but intermittently reads a zero output in the fully parallel run, with the command buffer reporting success. The Metal backend commands run concurrently on the shared `MTLCommandQueue`; `MetalHandle::synchronize` now surfaces command-buffer errors, but this case completes without one. Needs a dedicated investigation (likely shared-context contention in tests).

Bisection notes (parallel flake): it reproduces at a varying rate only when the whole quant target runs in parallel, always in `test_metal_gptq_backward_gemm` (zero output, command buffer reports success). It disappears when run alone or with `--test-threads=1`, and no 6-run subset bisection separated a culprit test - the rate is too noisy. Next step would be an instrumented run (log the bound buffer addresses in the kernel) rather than more subset runs.

Instrumentation result: with env-gated device/cmd-buffer ids, 32 MetalDeviceInner instances were created in one parallel run and NONE was used by more than one thread - command buffers are not shared across tests. The duplicate heap addresses seen first were allocator reuse. The flake therefore is not cross-test buffer sharing; next instrument the kernel itself (write constants/code/zero into a debug buffer for element 0) to see which value is wrong when it fails.

Kernel probe (GRIM_GPTQ_DIAG=1, encoded dx[0] = bits*1000 + code*100 + zero*10 + scale): failures decode to bits=4, code=8, zero=2 - all correct - with scale reading 0.0 instead of the expected 1.0. So the code/zero unpacking is right and the anomaly is the scale read (or a torn/aliased scales view) under parallel execution. The env-gated probe stays in the kernel (default off) for the next pass.

RESOLVED: the flake was 64-bit segment offsets bound with a 4-byte setBytes length in the AWQ and GPTQ backward branches - the kernel read a garbage upper half, so the segment pointers (and the scale) were wrong intermittently. All sites now bind 8 bytes; 10/10 parallel runs of the quant target are clean and the full Metal suite is green (162 tests).

Real-toolchain verification: `cargo check -p grim-backend-metal` finished without error on a ROCm RDNA box (Linux; dev profile, target defaults). The non-Apple code path builds on a real Linux toolchain, not just the stubbed local check.

Also verified: `cargo check` for the Metal backend on a CUDA-equipped system finishes with no errors - the non-Apple path builds independently of which GPU vendor the host has.
