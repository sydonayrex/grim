# SGLang RDNA4 patch corpus: what bears on grim (2026-12-14)

Source: `old/repo/2x-R9700-RDNA4-GFX1201-sglang-inference-main/patches/`
(166 files, 2 MB; 132 active patches on SGLang v1.0.0 for 2x RX 9070 XT class
RDNA4 cards). About 50 patches touch native kernels; the rest is Python
plumbing (model configs, fp8 fallbacks, parsers, server args) with no bearing
on grim. Each item below is an IDEA to adapt and test in grim, not code to
copy.

## Highest bearing

### 1. Verify / split-KV combine (patches 065, 100, 107, 109, 110, 111, 112, 125, 126, 128, 144, 145, 147)

- **109**: the combine stage's single `[N_SPLITS, L_EXT, Dv]` fp32 register
  tile spilled ~3 KB per thread at head_dim 256 and reserved 1.3 GB of local
  memory on first launch. Fix: process one split at a time into
  `o_prefix[L_EXT, Dv]`. Also: a split with no keys gets only a `-inf` lse
  sentinel and its `Att_Out` is UNINITIALIZED - NaN there survives a zero
  weight, so it must be zeroed explicitly.
- **111**: combine-stage warps 4 -> 8: the `[L_EXT, 256]` fp32 tiles spilled
  346 / 2,156 registers at L_EXT 16 / 64 with 4 warps; 8 warps gives
  56 / 952 (head_dim 256) and 0 / 374 (head_dim 128), numerics identical.
  16 warps gains nothing and costs 8-15% at 16 rows.
- **125**: GQA-grouped prefix stage - group query heads per K/V tile read
  (one program per KV head), growing the split count to keep the card full.

Bearing: HIGH. grim's MTP verify window is exactly this shape (L_EXT rows,
head_dim 256, split reductions), and grim has a history of row-dependent
verify bugs. Two concrete checks for grim: (a) register spill / scratch on the
verify-combine kernel at head_dim 256, (b) any uninitialized split output
multiplied by a zero weight.

### 2. Exact argmax from an int8 LM head (patch 127)

The bf16 head reads N*K*2 bytes per token; the int8 copy halves that. Rather
than trusting the approximation, it computes a rigorous per-row bound:

```
approx[i] = sum_g scale[i][g] * sum_{k in g} code[i][k] * x[k]
hw[i]     = sum_g err[i][g] * ||x_g|| + arith * ||x|| * ||w_i||
m         = max_i (approx[i] - hw[i])
window    = rows with approx[i] + hw[i] >= m - ulp_bf16(m)
```

then rescores only `window` rows in bf16 - the argmax is EXACT, not
approximate. Bearing: HIGH for grim's LM-head dispatch (`GRIM_FUSED_HEAD_ARGMAX`
and the Q6_K head). The pattern generalizes to any greedy sample: a cheap
proxy plus a Cauchy-Schwarz error bound that keeps the answer exact.

### 3. Prefix-cache exactness (patch 141)

Two causes of a cache-hit prefill diverging from a cold prefill:
- the chunk kernel stored the tracked checkpoint state gathered from bf16
  per-chunk states; writing it in fp32 fixes a 64-token-later divergence,
- rocBLAS's solution (and fp32 summation order) depends on the row count, so
  a re-prefill of a cached tail did not match. Fix: one fixed Triton tile for
  the BA projection instead of rocBLAS.

Bearing: HIGH. grim has prefix caching and has repeatedly hit batch/row-shape
numerics differences (the MTP verify row gates). "Same K reduction order for
every M" is the invariant to hold.

### 4. M=1 GEMV decode for fp8 (patch 122)

A wave reduces one output row, 32 lanes x 16 contiguous weight bytes per pass;
E4M3 decoded with `v_cvt_pk_f32_fp8`; per-token-group activation quantizer is
skipped by reading bf16 activations directly; wave sum via
`v_permlanex16_b32` + DPP xor adds instead of the LDS crossbar; RB rows per
wave for narrow rows. (It credits radiance's r4d_fp8_wmma as its model -
radiance is a source grim already draws from.)

Bearing: HIGH for grim's GEMV reduction pattern: the DPP-only wave sum and
"decode reads activations unquantized" are directly testable ideas.

## Medium bearing

### 5. MoE tile policy and launch fusion (004, 032, 033, 075, 116, 136, 138, 139, 155)

- **138**: `block_m = clamp(next_pow2(slots/num_experts + 1), 16, 256)` - a
  program dequantizes its expert's weight tile once for all its rows, so the
  M tile grows with mean rows per expert; `block_k` fixed at 64; warps 4 -> 8
  once block_m > 16.
- **136/139**: per-expert HIP MoE kernel and a 32-token specialization.
- **155/156**: paged experts on ROCm with a ctypes `memfd_create` fallback for
  the host tier.

Bearing: MEDIUM. grim's grouped MoE and `GRIM_MOE_AUTOTUNE` could use the
slots-per-expert-driven M tile; the paged-expert host tier relates to grim's
KV host tiering work.

### 6. Attention (011, 027, 108, 131, 133)

fp32 softcap accumulation, per-token attention sinks, fp8 QK with a
mixed-head fp8 KV correctness fix (077), and a HIP prefill attention (131).
Bearing: MEDIUM - grim's attention kernels are HIP already, but per-token
sinks and the fp8 KV cache store (082) are features grim tracks.

### 7. Batch-invariant matmul and the LDS budget (094)

Triton's 3-stage pipeline needs 98,816 B (f16) / 65,792 B (bf16) for the
128x256x64 / 128x128x64 tiles, above gfx1201's 65,536 B per workgroup; 2
stages fit (49,664 / 33,024 B) and keep the fixed reduction order that
batch invariance needs. Bearing: MEDIUM - grim already budgets 64 KB LDS, and
this is a clean worked example of stages x tile bytes and why determinism and
occupancy fight.

### 8. Multi-GPU allreduce (119, 129, 130)

Custom allreduce without amdsmi, PCIe uncached staging, two-rank bf16
attention-sum wire. Bearing: MEDIUM given the known 2-GPU RCCL trouble on
this box; the P2P-BAR allreduce reference remains the workaround.

## Lower bearing

- **Mamba/SSD (046)**: an RDNA4 Triton compiler bug - a branch REASSIGNS a
  pointer to a different base tensor, making it a divergent fat pointer, which
  aborts `TritonAMDGPUCanonicalizePointers` with buffer ops on (capped Mamba2
  hybrids at ~8K). Workaround: keep the pointer single-based and select the
  VALUE at the matmul site. grim is HIP, not Triton, but the fault class
  (pointer base selection in a branch) is worth knowing when a mamba/SSD path
  faults on gfx12.
- **Quant kernels (006 AWQ HIP, 032 hybrid W4A16 MoE, 117 mxfp4 W4A8 Triton,
  050 GPTQ autoround)**: alternative quant schemes; grim's own quant set is
  broader, so the bearing is the specific W4A16 hybrid idea (dense + experts
  in one layer) and AWQ decode GEMV (041).
- **Python plumbing**: the majority of the corpus (model config wrappers,
  fp8 allowlists, tool parsers, server args) has no bearing on grim.

## Quest candidates from this review

- Q12: verify-combine register spill at head_dim 256 (check scratch/local on
  grim's verify combine; try 8-warp form) - from 109/111.
- Q13: exact int8 LM-head argmax with a per-group Cauchy-Schwarz bound -
  from 127.
- Q14: prefix-cache bitwise parity (fp32 tracked state + row-invariant GEMM
  tile) - from 141.
- Q15: DPP-only wave reduction in GEMV kernels - from 122.
