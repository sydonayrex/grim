# RDNA4 Kernel Optimization: Synthesis of the 2026 Corpus

**Date:** 2026-12-17
**Target:** AMD RDNA4, gfx1200/gfx1201 - Radeon AI PRO R9700, RX 9070 XT, RX 9060 XT
**Scope:** post-2026-01-01 material only, plus living docs/sources accessed 2026-12-17.
**Companion skill:** `~/.agents/skills/grim-kernel/SKILL.md`
**Evidence grades:** [A] measured on RDNA4 hardware with a stated method; [B] measured but
self-reported or on adjacent hardware; [C] documented/derived, unmeasured; [D] claim only.

---

## 1. Executive summary

1. **RDNA4's matrix core is WMMA, wave32, with a half-width register ABI.** Each lane holds
   8 A/B elements (gfx11: 16), K is split across the two half-waves, and the C/D fragment
   maps to contiguous 8-row blocks per half-wave. Every downstream decision - LDS swizzle
   unit, fragment cost, tile geometry - follows from this.
2. **The card is a bandwidth-capacity device, not a dense-decode speed device.** 640 GB/s
   and 32 GB (R9700) explain field results: dense 27B Q4 decode 22-26 tok/s, MoE decode
   75-200 tok/s, and a 14.4 GB/step stream has a 22.8 ms floor. Kernel work on R9700
   should optimize bytes moved and per-byte cost, then launch overhead.
3. **The measured RDNA4 peaks are lower than the datasheet.** AMD publishes FP16 191,
   FP8 383 TFLOP/s. Measured: FP8 WMMA ~325 TF/s (vLLM-Radiance), F16 WMMA ~160 TF/s
   (paiton), grim's roofline probe 113 TF/s F16 / 199 TF/s FP8. Quote the probe.
4. **Dequant-fused WMMA and codebook formats are the dominant kernel story.** IQ/LQ4-style
   formats decode weights inside the kernel into the MMA's native operand format. LQ4 is the
   clearest design: its codebook is E4M3-exact so it runs on FP8 WMMA, with a `v_perm` LUT
   decode and a 32-column group scale folded into the weight byte.
5. **Most of the remaining headroom is not new math, it is removing wrong assumptions:**
   gfx11-style fragments, missing launch bounds, f32 LDS staging, pad-only LDS, lane-0
   serialized reductions, one-thread-per-output scalar kernels, and dispatch tables that
   route to a slow engine.
6. **R9700-specific published literature is nearly nonexistent.** No peer-reviewed paper
   and no arXiv paper with R9700 measurements for ML inference exists as of 2026-12-17.
   Everything is extrapolated from RX 9070 XT (same gfx1201 silicon), gfx1200 parts, or
   CDNA/NVIDIA work.
7. **Hardware counters do not work on gfx1201** in grim's testing. Attribution must come
   from SASS/footprint inference and controlled A/Bs.

---

## 2. The silicon: what is documented

### 2.1 R9700 / gfx1201

From AMD's product page (2026) and ROCm docs:

| Property | Value |
|---|---|
| Architecture | RDNA4, Navi 48, gfx1201 |
| Compute units | 64 (128 AI accelerators), 4096 stream processors |
| Matrix peaks | FP16 191 TFLOP/s; FP8 383; INT8 383 TOPS; INT4 766 TOPS (sparsity doubles) |
| Vector peaks | FP32 47.8, FP16 47.8 TFLOP/s |
| Memory | 32 GB GDDR6, 256-bit, 640 GB/s, 64 MB Infinity Cache, ECC (Linux only) |
| LDS | 128 KiB per WGP (64 KiB per CU); 64 KiB addressable per workgroup; 32 banks |
| VGPR | 1536 per SIMD; 256 addressable per wave; granule 24 (wave32) |
| SGPR | 800 total, 106 addressable per wave |
| PCIe / power | PCIe 5.0 x16; 300 W TBP |
| ROCm status | Supported in the ROCm 10.2 compatibility matrix (R9700/R9700S named) |

AMD's own product pages classify the R9700 as **"Form Factor: Desktops"** and market it for
"local AI inference". No AMD statement positions it as a data-center accelerator - the
data-center line remains Instinct. Enterprise evidence is indirect: server partners
(ASRock, Gigabyte, MITAC, Supermicro), ECC, multi-GPU support, and the passive R9700S SKU.

### 2.2 gfx1200 vs gfx1201

ISA-identical in every 2026 source checked (LLVM feature set, LDS, WMMA, VGPR/SGPR). The
differences are product-level: CU count (gfx1200 retail parts are smaller), Infinity Cache
(gfx1201 64 MiB vs gfx1200 32 MiB per rocMLIR/LLVM data), clocks, and memory size. **Binary
and tuning artifacts are per-arch**: gfx1200 files are "gfx1201 twins with the architecture
renamed" but the runtime only loads code objects built for the device, and tuned tables
(gfx1201 Origami catalogs, INT8 TN tables) do not transfer automatically.

### 2.3 What gfx12 does and does not have

Present: WMMA 128b family (16x16x16 f16/bf16/fp8/bf8/iu8/iu4; iu4 16x16x32), SWMMAC sparse
WMMA, native split barriers, `s_wait_loadcnt/storecnt/kmcnt/dscnt`, `s_clause` (32 ops),
buffer descriptors (32-bit `num_records`, restricted `soffset`), scoped memory operations,
`v_dot4`/`v_dot8`, packed FP8 conversions, 128-B data cache lines.

Absent: MFMA (CDNA only), native FP4 MMA (E2M1 is decoded in software), scaled WMMA
(gfx1250), async global-to-LDS copy (`global_load_lds` rejected for gfx1200), TMA, clusters,
LDS transpose loads (`ds_read_*_tr*` gated to gfx950/gfx1250), WGP mode (compiler does not
support it on gfx12+).

Consequence: **register + LDS double buffering is the correct RDNA4 pipeline**, not
cp.async/TMA. Missing async copy is not a gap to chase.

---

## 3. The gfx12 WMMA programming contract

Sources: AMD RDNA4 ISA [A], GPUOpen 2026 WMMA guide parts 1-3 [A], ROCm FP16/FP8 GEMM blogs
2026-10 [A], rocWMMA `native_gfx12.hpp` (living source), FlyDSL `GFX120X/MmaAtom.cpp`,
hipfire `wmma-matrix.md` ("silicon-validated on R9700"), vLLM `octave_rdna4`, comfy-kitchen
`mma.h`, kisenteh `wtile_gemm.hip`.

### 3.1 Fragment layout

- Base shape 16x16x16, wave32, unified for FP16/INT8/INT4; FP8 has separate gfx12 builtins.
- **8 elements per lane** for A/B. Lanes 0-15 carry K 0-7; lanes 16-31 carry K 8-15.
  `A[lane%16][8*(lane/16)+e]`; `B[8*(lane/16)+e][lane%16]`.
- C/D is row-fragmented with **contiguous 8-row blocks per half-wave**:
  `acc[j] = C[8*(tid>>4)+j][tid&15]`.
- D is M-major. **Swap A and B** to get an N-major D that chains into the next GEMM without
  a transpose (used in llama.cpp RDNA4 Flash Attention).
- Fragment VGPR cost: D/C f32 = 8; A/B f16/bf16 = 4; A/B fp8/i8 = 2.
- `op_sel` must be 0 on gfx12.
- WMMA hazard: a `v_nop` or independent VALU is required between dependent WMMAs sharing
  A/B/index or D registers.

### 3.2 Why gfx11 kernels do not port

gfx11 fragments replicate operand data across the two 16-lane halves (every lane carries
all 16 K values) and use `kRepeat = 2`; gfx12 splits K across half-waves with 8 unique
elements. Macro-swapping the intrinsic name produces wrong lane-to-element mapping; LLVM
may also fail to select the intrinsic at all. Ports must rewrite the fragment map, the LDS
read split (one 128-bit read instead of two), and the accumulator row map. This is the same
lesson from gsplat's silent backward corruption when wave64 assumptions survived on wave32.

### 3.3 Matrix instruction inventory useful to grim

| Instruction | Shape | Notes |
|---|---|---|
| `wmma_f32_16x16x16_{f16,bf16,fp8_fp8,fp8_bf8,bf8_fp8,bf8_bf8}` | 16x16x16 | workhorse; FP8 is the RDNA4 sweet spot |
| `wmma_i32_16x16x16_{iu8,iu4}` | 16x16x16 | per-operand signedness flags |
| `wmma_i32_16x16x32_iu4` | 16x16x32 | K=32 4-bit; proven in ninfer A8Q4, unused in grim |
| `swmmac_*_16x16x32/64_*` | sparse | 2:4 structured sparsity |
| `v_dot4_f32_fp8_fp8` | vector | T1 GEMV path (ninfer LQ4) |
| `v_dot8_i32_iu4` | vector | W4A4 decode (grim) |

---

## 4. Occupancy and the memory hierarchy

### 4.1 The budget

```
ABI default occupancy on gfx12: 8 waves/EU  ->  192 VGPR cap
1536 VGPRs/SIMD:  8 waves -> 192   10 -> 153   12 -> 128   16 -> 96   6 -> 256 (addressable max)
granule 24 (wave32): request 100 -> allocate 120 -> 12 waves; 128 -> 144 -> 10 waves
SGPR: 800/8 = 100 per wave at 8 waves; overflow spills to VGPRs
LDS: 64 KiB addressable/WG; two resident WGs need <= 32 KiB each
```

Observed in practice: ROCm's tuned GEMM sat at 12 waves/SIMD with a 32 KB tile and 8
waves/SIMD with padding at 48 KB; VGPRs 138-245; FP8 kernels 210-235 VGPRs at 4 waves; tela
254 VGPRs / 0 spills; ninfer prefill caps at 240 VGPRs with `waves_per_eu(6)`; grim's MMQ
measured 14/7/4 workgroups per CU for 64x64/64x128/128x128 tiles.

### 4.2 LDS

- 32 banks x 4 B; a wave32 `ds_read_b128` moves 512 B = 4 LDS cycles, b64 = 2, b32 = 1.
- Padding is the portable first fix; XOR swizzle is the tuned second fix and must use
  `unit = 8` on RDNA4 (the fragment width).
- grim's measured data: unpadded IQ tile = 16-way bank conflicts and no win; padding
  `[256][TN+1]` and `BK+8` are the standard shapes.
- LDS is also the occupancy knob: dropping from 63 KB to 32 KB doubles waves/SIMD.

### 4.3 Cache

- 64 MiB Infinity Cache on gfx1201 is why warm-cache microbenchmarks above DRAM peak are meaningless: an 11 MB tensor is fully resident; a 64 MB bank is at the edge.
- grim measured ~1448 GB/s IC vs ~645 GB/s DRAM. Standard protocol: state the working set.
- Data cache line 128 B; coalesce 16-byte loads across 128 B.
- Scoped ops: SCOPE_CU for workgroup-local, SCOPE_DEV/agent, SCOPE_SYS/system. `sc0` invalidates L1, `sc1` writes back L2, `nt` bypasses.

---

## 5. Technique catalog (ranked, with evidence)

The ranking weighs evidence quality x transferability to grim. Full per-technique detail in
the skill; here are the ones with measured support.

### 5.1 Data-path and MMA
1. **Correct gfx12 fragments** - required, not optional. [A]
2. **Dequant-fused WMMA** (decode weights inside the kernel into f16/fp8 operands): grim's
   f16-WMMA-routed formats reach 20-25 TF/s while IQ at 3.4 TF/s stays on scalar grouped
   kernels. [A]
3. **FP8 WMMA for E4M3-exact codebooks (LQ4)**: 15-44% faster than hipBLASLt per call at
   T2048 (ninfer docs); 325 TF/s measured on R9700. [A]
4. **Pre-permuted weight layouts** matching MMA operand order: grim prototype 10.3-59.7x
   (authors' caveat: baseline included LDS staging); Flash-gluon/LQ4 store layouts are
   permutations for the same reason. [B]
5. **K=32 IU4 WMMA** in ninfer A8Q4 vs grim's two IU8 K=16 steps for the same 32 weights. [A]
6. **In-register transpose via identity WMMA** where an explicit transpose would otherwise be needed. [A]

### 5.2 LDS and pipelining
7. **Padding first, XOR swizzle second** (unit=8). [A]
8. **Double buffering with interleaved prefetch** one instruction ahead of the consumer;
   `s_setprio(1)` around MMA bursts. ROCm's tuned kernel: 14 prefetch chunks, all issued by
   instruction 14 of 48. [A]
9. **LDS-only barrier** (`s_wait_dscnt` + signal/wait) instead of `__syncthreads` when global
   loads must stay in flight. [A]
10. **Safe-tile split**: branch-free in-bounds fast phase + boundary phase keeps the hot
    loop in the I-cache (llama.cpp's gfx1101 MMQ tuning; grim's `TILE_M` geometry fix). [B]

### 5.3 Work reduction
11. **Multi-row / shared-read weight reuse**: grim shared-read LM head 1.99 -> 1.007x at m=2;
    hv row-sharing +65% IQ4_NL at M=4. [A]
12. **Epilogue fusion**: RMSNorm+quant, SiLU, residual, argmax; ninfer's fused GDN pair;
    grim's fused residual/GateUp 357 vs 328 tok/s. [A]
13. **Exact bounded argmax**: grim Q6_K head 6.9x gfx1201 / 5.1x gfx1200 with zero bound
    violations; ninfer int8 LM head +1.2-2.5%. [A]
14. **Split-K / split-KV**: grim 2.14x at 256K; ninfer verify split; MXFP4 splitk pair. [A]

### 5.4 Scheduling and system
15. **Persistent kernels + graph capture**: grim graph 4.59x (1 layer), 2.40x GDN, 2.71x
    Qwen4 MoE e2e; ninfer persistent T1 hosting -8.37% decode; paiton cudagraph-safe
    split counts. [A]
16. **Expert-major MoE prefill + deterministic combine**: grim 17.07x bitwise. [A]
17. **Packed-key device routing top-k**: grim 3.77-4.47x. But the eager device router was
    8.41x slower as a whole - optimize the right part. [A]
18. **Per-shape tuned dispatch tables**: hipBLASLt's gfx1201 heuristic picked 2-3x slower kernels (82 vs 169 TF/s); Origami catalogs gave 1.23x geomean; grim MMQ 58-68 TF/s at M=512 vs scalar grouped 3.4. [A]
19. **L2/IC CTA swizzle** (`group_m`) for weight-stationary GEMMs. [A]
20. **Custom two-rank P2P all-reduce** where RCCL hangs at small messages (llama.cpp PR 45.1 -> 47.9 tok/s; RCCL 15.9; paiton 3.145 -> 1.317 ms). [A]

### 5.5 Techniques that did NOT pay off (measured)
- DPP-only wave reduction as a blanket replacement (grim median -2%).
- k-outer loop interchange (1.2-1.9x slower).
- Register blocking rc2x2/rc4x4 beyond the existing scheme (no gain).
- f16 WMMA + LDS for IQ ldstile (3x worse).
- Doubling resident waves per CU in MMQ (18% regression, gufo NCW experiment).
- Device MoE router in eager mode (8.41x slower).
- int4 KV as a speed play (memory only; decode within 2%).
- MTP depth 2 in the ledger run (3.73 vs 4.86 tok/s).
- Tensor-split mode for stability (21.3 vs 33.7 tok/s layer vs tensor).

---

## 6. Case study: LQ4

LQ4 is the 4-bit weight format of the ninfer R9700 engine (`jmander11/ninfer-amd-r9700` on
GitHub; HF artifacts `aptp/...-ninfer-R9700-LQ4`). No public spec or paper exists; the
definition below is from the local repo (`ninfer-amd-r9700-master/docs/maintainer/`).

### 6.1 Format
- 4-bit sign-magnitude per weight: bit 3 sign, bits 0-2 magnitude index j.
- Group = 32 columns; one 8-bit group code `b` per group; one FP32 row multiplier `R`.
- `E = (b>>3) - 26`, `m = b&7`; magnitudes are `E4M3FN_RNE(n_j*(8+m)*2^(E-7))`, saturating
  at 448, with `n = {0,13,27,41,56,74,94,120}` (sixteenths; zero level + Lloyd fit).
- Value = `±magnitude * R`. **Every decoded magnitude is exactly E4M3**, so the group scale
  folds into the FP8 weight operand and only `R` and the token scale apply after the K sum.
- Cost: 4 + 8/32 + 32/K bits/weight = **4.25 bpw** at K=5120.
- Quality claim (publisher): 0.82x the relative L2 error of Q4G64 absmax at equal bits.

### 6.2 Storage
Layout `r9700-lq4-n16k64-v1`: `[N,K]`, `N%16==0`, K padded to 128; N16xK64 tiles at
`(r/16)*(Kpad/64)+k/64`, slot `16*((k%64)/32)+r%16`. Three planes, each 256-B aligned:
code bytes (512 B/tile, 16 B/slot, low nibble = even k), group bytes (32 B/tile, 1 B/slot),
`R[N]` FP32.

### 6.3 Quantizer
Row scale `max|row|/120`; group search over 3 exponents x 8 mantissas around
`e0 = floor(log2(amax/7.5))` by decoded squared error; GPTQ with inverse-Hessian Cholesky
(damping 0.3 MLP-down, 0.1 elsewhere); **attention Q/K keep independent rounding** because
GPTQ failed 8K multikey NIAH (5/10).

### 6.4 Kernels
All gfx1201-only, wave32 contract. Decode is a byte-permute LUT (`v_perm`) of 8 table bytes
with the sign moved from nibble bit 3 to byte bit 7; the 256-entry table is staged in LDS
from constant memory. Routes: T1 GEMV (FP8 `dot4`, no WMMA), small-T GEMM (T<=16, K-split 4,
8x `v_wmma_f32_16x16x16_fp8_fp8`), mid-T (8 waves, LDS-staged activations, `kMidStride=80`),
deep mid-T (register ring `kDepth` 2-4, LDS-only barrier), prefill GEMM (256 tokens x 128
rows, 8 waves, 4x4 WMMA fragments/wave, `__launch_bounds__(256)` + `waves_per_eu(6)`,
240-VGPR cap, double-buffered weight slab `kSlabStride=72`), raw FP8 reuse, fused GDN pair,
persistent decode hosting.

### 6.5 Measured (publisher docs)
LQ4 Linear = 58-69% of decode, 73% of 32K prefill; gate/up ~215 TF/s at the 300 W bound;
prefill GEMM 15-44% faster than hipBLASLt per call at T2048; e2e C1 prefill
3375/2903/2477/1907/1355 tok/s at 8K/32K/64K/128K/240K; C1 decode 192.7/207.1/223.9 tok/s
at 8K/32K/64K; C6 8K 672.6 aggregate; persistent T1 hosting -8.37%. External HF cards
report 104 tok/s single-agent up to 749 tok/s at 16 agents at 8K, 70-96 tok/s single-session
MTP.

### 6.6 What to steal for grim
1. Codebook-of-E4M3-values + group scale folded into the operand (no post-MMA scale per group).
2. `v_perm` LUT decode with the sign stored in the index's spare bit.
3. Pre-permuted N16xK64 storage so lanes read exactly what WMMA wants.
4. Route by T: VALU dot for T1, WMMA K-split for small T, deep pipeline for mid T, big CTA for prefill.
5. LDS-only barriers and staging reuse as K-split partials.
6. FP8 WMMA rather than IU4 for a codebook format (IU4 needs integer-friendly layouts).

---

## 7. Case study: grim's ROCm backend

### 7.1 Inventory
- ~330 `__global__` quant kernels; 194 in `dot_gemv.rs`, 49 in `iq_gemm.rs`, 16 in `mxfp4_gemm.rs`.
- ~70 attention kernels in `qkv_attention.rs` (19.9k lines) across f32/i8/i4/q81/f16/whitecrow/k8v4/k6v4/i2v4/fp4/lloyd x decode/prefill/split/sparse/paged/tree/MLA/Inkling2.
- Aggregate JIT TU assembled in `kernels/source_asm.rs` (order load-bearing).

### 7.2 What grim already exploits
`sudot4` at 146 sites; `sudot8` for W4A4; gfx12 IU8 and FP16 WMMA (64 f16 sites); FP8
WMMA and sparse FP8 SWMMAC; multi-row GEMV (rows_r2/r4/r8, hv hoisted decode); LDS staging
with padding and double buffering in the MMQ/big-tile kernels; L2 CTA swizzle; MMQ
occupancy veto with real per-tile residency; fused prologues/epilogues; exact bounded
LM-head argmax; split-KV attention with exact LSE merge; GQA-shared K/V tiles; paged KV;
MLA absorbed decode; quest-style block-sparse selection; KV compression to 2/4-bit; fused
GDN state update; persistent GDN megakernel; device MoE routing with deterministic
tie-breaks; deterministic MoE combine.

### 7.3 Measured record (from `docs/`; see lane report for every citation)
Yardsticks on gfx1201: DRAM stream 584-611 GB/s, IC ~1448 GB/s, roofline WMMA F16 113.4 /
BF16 120.1 / FP8 199.3 TF/s, launch ~5 us fixed.

Top wins: group-hoisted IQ GEMM 24.2x e2e (bit-identical); Qwen4 MoE+graph 2.71x decode /
4.27x TTFT; GDN 181.6x + graph 2.40x; QSA gather 360.9x @19k; last-row LM head 98.6-388x;
expert-major MoE 17.07x; MMA-operand permutation 10.3-59.7x; IQ2_XXS MMQ routing 4.4-9.5x;
INT8 WMMA double-K 48.52 TOP/s bit-exact; bounded Q6_K argmax 6.9x/5.1x.

### 7.4 Ranked gaps (from the two source evaluations)
1. IQ-family prefill never reaches the fast engines: scalar grouped at ~3.4 TF/s vs MMQ 55-65
   TF/s; MMQ is opt-in (`GRIM_IQ_MMQ_PREFILL`) and m>=64 only.
2. Native `V_WMMA_I32_16X16X32_IU4` never executed in grim (rocWMMA decomposes; ninfer proves it works).
3. LDS strategy is f32-heavy, pad-only, sometimes single-buffered; no XOR swizzle anywhere.
4. No buffer descriptors / raw-buffer loads in any quant kernel despite gfx12's buffer path.
5. Occupancy discipline uneven: 42/194 GEMV kernels lack `__launch_bounds__`; no `waves_per_eu`; 9 min-waves bounds.
6. DPP-only reductions in 2/194 GEMV kernels despite the faster path existing.
7. Q8_1 activation quantizer serialized on lane 0 (6-14% of MMQ GEMM time at M=8).
8. Split-K narrow: MMQ and fused-dequant WMMA have none.
9. Formats routed to dequant+f16 WMMA even when a fused-dequant WMMA is compiled.
10. No cache-policy hints on weight streams.
11. W4A4 env-gated off; NVFP4 known-incompatible on RDNA4.
12. Attention: lane-0 fp64 dot in the default f32 kernel; paged attention recomputes the dot per thread; lane-0 RMSNorm; no ds_swizzle/buffer/async/split-barrier usage; syncthreads-per-step reductions; missing launch bounds on the WMMA prefill kernels; hard-coded wave/block assumptions; scalar MoE expert compute.

### 7.5 Resolved contradiction
grim's `docs/benchmarks.md` states gfx1200/1201 expose no int8 WMMA. That is wrong as
written: grim's own MMQ emits `wmma_i32_16x16x16_iu8_w32_gfx12` (`mmq_rdna.rs:1155-1162`),
avalon and gufo emit the same gfx12 builtin, and LLVM defines it. The likely original
claim concerns the K=32 IU8 form (which does not exist - only IU4 is K=32) or the
rocWMMA-decomposed path. Treat 16x16x16 IU8 as available; do not assume 16x16x32 IU8.

---

## 8. What the competitor repos actually contain

| Repo | RDNA4 reality | LQ4 |
|---|---|---|
| ninfer-amd-r9700 | **The** LQ4 engine; gfx1201-only, wave32 contract, extensive RDNA4 kernel map (FP8/IU4/IU8/BF16/FP16 WMMA, KV compression, GDN) | **yes** (the only one) |
| 2x-R9700 sglang stack | 132-patch SGLang stack, TP=2 dual R9700, native HIP prefill attention (FP8 KV, hd 256, GQA 6), W8A16 GEMV/GEMM, AWQ INT4, NVFP4/MXFP8 MoE; 10.68 GB/s PCIe transport | no |
| paiton vLLM plugin | Prebuilt gfx1201 `.so` kernels + manifests (wave32, wmma, 64 KiB LDS); PDK attention, 4-bit drafter, MXFP4 W4A8, int2 heads, P2P all-reduce | no |
| hrx-system | Deep RDNA4 compiler target: WMMA/SWMMAC contracts, wave32/64, split barriers, GFX12 waitcounts, residency model; no committed perf data | no |
| hrx-loom-library | gfx11-first; zero RDNA4 code | no |
| tandem.cpp | CUDA-first MoE offload patch over llama.cpp; HIP-generic, validated on 7900 XTX only | no |
| gufo | Strix Halo gfx1151 product; vendors RDNA4-aware MMQ/MMA code but refuses non-gfx1151 builds; `chat-r9700` preset is packaging only | no |
| avalon | Real RDNA4 llama.cpp fork: 314-line RDNA4 MMQ tile table, arch-specific MMVQ warp whitelist, gfx12 WMMA builtins, Vulkan RDNA4 exclusions, gfx1201 CI, R9700 hang workaround | no |
| rocmlirTriton | Real engineering: RDNA4 = WMMA v2, per-chip arch data (64 MiB IC gfx1201, 16 waves/EU, 1536 VGPR/EU), LDS blacklists, tuning tables, gfx1201 CI | no |
| ATOM | AMD vLLM-like engine; one dedicated gfx1201 wave32 Triton split-KV decode kernel; all FP4 paths gated to gfx950/gfx1250 | no |
| petit-kernel | CDNA-only MFMA, wave64; gfx12 mentions are OCP numerics conditionals | no |
| rocmlir / rocWMMA / CK / aiter / hipBLASLt / vLLM / Triton | Library-level gfx12 support; aiter labels R9700 "Experimental"; vLLM has R9700-tuned configs + nightly CI since Dec 2026 | no |

---

## 9. 2026 research map

### 9.1 RDNA4/R9700-specific record (all of it)
- arXiv:2607.22997 (2026-07-25) Real2Sim2Real VLA pipeline on R9700 + W7900 - no per-GPU numbers.
- Zenodo 10.5281/zenodo.19851346 (2026-04-28) NaviMed-UMB - the only systematic R9700 benchmark campaign (21 models, BF16/AWQ, vLLM 0.19, ROCm 7.2).
- Zenodo 10.5281/zenodo.24795620 (2026-12-03) bit-identical decoding - RMSNorm kernel agrees on R9700 vs RTX 8000/L4.
- Zenodo 10.5281/zenodo.20514966 (2026-06-02) distributed heterogeneous Radeon inference incl. RX 9070 XT.
- Zenodo 10.5281/zenodo.22933540 (2026-09-24) Thai ASR on RX 9070 XT - the only public 4-bit-on-RDNA4 measurement, and it is negative (NF4 raised VRAM and latency).
- Zenodo 10.5281/zenodo.23761187, 10.5281/zenodo.25093950 - RDNA4 non-LLM kernels (sparse polynomial multiplication, cryo-EM Triton).
- arXiv:2611.01045 (2026-10-31) ET-SoC-1 sGEMM comparison incl. RX 9060 XT (gfx1200): hipBLAS fp32 4,985/7,435 GFLOP/s, hand fp32 2,926/4,302, hand FP16 tensor 10,810/15,200 at N=2048/4096.
- arXiv:2603.28793 (2026-03-22) universal GPU ISA analysis (RDNA1-4, CDNA1-4).
- arXiv:2612.13120 (2026-12-08) vla-hip on gfx1151 (RDNA3.5 APU) - adjacent.

**Verdict: the R9700 literature is thin enough that any quantitative claim about it is an
extrapolation from gfx1201 twins (RX 9070 XT), gfx1200 parts, or other architectures.**

### 9.2 General kernel-optimization papers (67 verified 2026 arXiv IDs)
Verified through one batched arXiv API call. Grouped by theme; all 2026.

Tensor-core/MMA/GEMM: 2612.19167 (Blackwell TMEM limits), 2611.32440 (power-wall tensor-core opt), 2611.26657 (BitPrefill W1.58A4), 2611.25717 (VR-SparseQuant FP4+2:4), 2611.18769 (MIXFP4), 2611.16219 (GC-MoE SM120 FP8xFP4), 2609.16389 (Exo-GPU), 2604.17834 (AsyncSparse), 2604.23466 (CuTile eval), 2608.10103 (hand PTX tensor-core GEMM).

Attention: 2612.14177 (Flash-GDN2), 2612.08728 (Solar Delta Attention), 2611.32039 (FlashQLA), 2611.03344 (FLAMIA microscaling attention), 2610.17901 (FlashMask-3), 2605.00555 (Sim-FA simulator), 2612.05716 (SiblingAttention), 2612.11674 (Sieve FP8 KV), 2611.09722 (FOSCAR 2/4-bit KV), 2611.09225 (Fused-Softmax quantized attention, MI355X), 2610.24349 (FlashRT-PAI).

Low-bit quantization: 2611.39032 (FP4 training traffic), 2611.21584 (CertiSum bitwise MXFP4), 2606.20474 (UltraQuant 4-bit KV), 2612.12467 (low-precision preconditioners), 2612.16476 (FastRound PTQ), 2612.19178 (NVFP4 expert scale compression), 2610.30480 (FIGFLEX FP-INT GEMM).

MoE: 2605.23911 (cross-platform fused MoE dispatch), 2612.13720 (LigerMoE), 2612.10463 (Sillage block-diffusion MoE), 2612.27681 (NuXS adaptive MoE), 2612.28716 (TwinCore CPU-GPU exact MoE), 2611.40668 (activation-aware CPU/GPU experts), 2612.28329 (MoE all-reduce hiding).

Autotuning/codegen/agentic: 2612.25255 (Auto-KForge, MICRO 2026), 2612.22237 (VitaKernels), 2611.12079 (local 7B code model for kernels), 2606.26453 (KernelPro micro-profiling agents), 2610.07742 (Cleave), 2609.36800 (AI as Triton compiler), 2609.35587 (CUTLASS selection features), 2609.29067 (TileBench), 2609.03114 (polyhedral hill climbing), 2612.02898 (muSmith agentic serving engines), 2612.23848 (optimizer-targeted CUDA compiler fuzzing), 2604.18616 (Ave data-flow invariants).

AMD tooling/platform: 2609.12471 (AMDKernelVault), 2608.20711 (AsmEvo), 2612.06990 (WeaveProfiler), 2605.03208 (Kerncap), 2612.18795 (KCert verified compiler), 2612.27623 (agentic AIE codegen).

Roofline/perf models/benchmarks: 2611.32975 (LLM roofline AI), 2612.23559 (differential architecture), 2610.03197 (machine-shape prediction), 2604.10852 (xPU-athalon, ISPASS 2026), 2610.31917 (Kokkos energy roofline).

AMD inference/serving: 2611.07496 (ZYFA FP8 FA CDNA4), 2611.07198 (capability gain MI300A/MI250X), 2609.15627 (DeepSeek-V4-Flash gfx90a), 2603.10031 (MI325X benchmark study), 2612.11575 (SamePath deterministic), 2611.04032 (InferaSim), 2610.22230 (Meta AMD co-design, MICRO 2026), 2609.00791 (Instella-MoE), 2604.06056 (power attribution MI250X/MI300A).

Survey: 2611.19061 (2026-11-14) "Large Language Models for AI Infrastructure" - the only 2026 survey covering kernel engineering systematically.

Evidence quality: 3 of 67 are peer-reviewed (MICRO/ISPASS); the rest are preprints.

### 9.3 What the literature does NOT contain
- No 2026 paper on WMMA-based kernels specifically for RDNA (only the ISA analysis).
- No paper on memory-bandwidth-bound LLM decode on GDDR GPUs.
- No kernel-generation/autotuning paper targeting gfx12.
- No public LQ4 spec, paper, or independent evaluation.

---

## 10. Contradictions and resolutions

| Conflict | Sources | Resolution |
|---|---|---|
| R9700 as data-center card vs workstation | User premise vs AMD product pages | AMD markets it as desktop/local-AI; enterprise features (ECC, server partners, passive SKU) make it deployable, but no AMD data-center positioning. |
| Bandwidth 640 vs 644 GB/s | AMD spec vs common quote | Use 640 GB/s (official). grim measured 584-611 GB/s achievable. |
| 64 MB Infinity Cache = L2? | Product page vs ISA | AMD labels it Infinity Cache, not L2. Treating it as the L2 slice is reasonable but unconfirmed. |
| FP16 peak 191 vs ~160 vs 113 TF/s | AMD vs paiton/ROCm blog vs grim probe | Different probes/shapes. Always say which. The datasheet number is not an achieved number. |
| int8 WMMA on RDNA4? | grim doc says no; avalon/gufo/FlyDSL/grim MMQ use `iu8_w32_gfx12` | 16x16x16 IU8 exists. The doc claim is wrong as written (possibly meant K=32 IU8). |
| R9700 CU count 64 vs "32-CU runtime" | AMD page vs paiton qronos loader contract | AMD documents 64 CU. The 32-CU runtime descriptor appears to be a software/hardware-envelope constraint, unexplained; do not treat it as the hardware spec. |
| Dense 27B Q4 decode 22-26 vs 45 vs 60 tok/s | llama.cpp no-MTP vs multi-GPU vs HN vs spec-decode | Different engines, quants, context, drafting. Only same-session on/off ratios are comparable. |
| R9700 value vs Arc Pro B70 | Phoronix/HN positive vs HN regret | Split between performance-per-dollar and software maturity; both can be true. |
| FP4 on RDNA4 | Marketing "FP4" vs LLVM no-fp4-MMA | No native FP4 MMA. E2M1 is decoded in software or embedded in BF8/FP8 lanes; MXFP4 checkpoints still work. |
| Wave64 legal? | LLVM supports `-mwavefrontsize64`; rocWMMA refuses gfx12 | Wave32 is the supported contract. Vulkan cooperative-matrix reports wave64 for a 16x16x16 op - unexplained API-level difference. |

---

## 11. Open questions / unmeasured

- Native IU4 K=32 WMMA throughput on gfx1201 (no published TFLOPS).
- INT4 WMMA peak; BF16 WMMA measured peak.
- Whether LDS is truly 4-byte bank width and 128 B/cycle (derived, not stated).
- Whether base gfx12 supports `global_load_lds` in some form (LLVM rejects it; absence is not proof).
- Wave64 vs wave32 performance on RDNA4 (no benchmark).
- L1/L2 streaming/eviction policy experiments.
- K8V4 accuracy cost on real code tasks; long-context sparse KV quality.
- Full M x format x depth bandwidth matrix.
- Multi-GPU interconnect beyond PCIe: only 1.88 GB/s P2P copy and 68.3 us rendezvous are recorded; RCCL hangs at small messages on R9700 pairs.

---

## 12. Recommended roadmap for grim (ordered)

1. **Enable the MMQ engine where it wins** (IQ prefill >= 64) by default, and fix the IQ4_NL m=64 routing where WMMA wins. Re-run the production-entry A/B.
2. **Port LQ4's design ideas into a grim codebook format** (E4M3-exact codebook, folded group scale, `v_perm` decode, N16xK64 permuted layout), or if LQ4 is already the format: wire K=32 IU4 and FP8 WMMA variants per shape.
3. **Execute `v_wmma_i32_16x16x32_iu4` in a controlled bench** and compare against two IU8 K=16 steps for the same 32 weights.
4. **Add XOR-swizzled LDS to one hot kernel** (MMQ m16n64) against the padded baseline, with a validated parity gate.
5. **Audit launch bounds across `dot_gemv.rs`** and set explicit targets for the 42 unbounded kernels; measure with `--resource-usage` and `rocprofv3 --occupancy`.
6. **Replace lane-0 serialized reductions** (Q8_1 quantizer, RMSNorm, default attention QK dot) with wave reductions that preserve bit order via documented fixed-order trees.
7. **Introduce buffer descriptors** in one quant kernel family for branch-free tails.
8. **Use split barriers and `s_clause`** in the mid/prefill pipelines.
9. **Keep the negative-results ledger** and re-run only untested arms (the autotune-only-what-is-untested rule).

---

## 13. Source ledger

Local repos (read-only, under `/drive/bigfast/grim/old/repo/`): ninfer-amd-r9700-master,
ninfer-master, 2x-R9700-RDNA4-GFX1201-sglang-inference-main, paiton-vllm-plugin-main,
hrx-system-main, hrx-loom-library-main, tandem.cpp-main, gufo, avalon, rocmlirTriton-develop,
ATOM-main, petit-kernel-master.

grim material: `docs/quant_kernel_bench_2026-12-13.md`, `docs/benchmarks/*`,
`docs/amd-isa-review-2026-12-13.md`, `docs/sglang-rdna4-patch-review-2026-12-14.md`,
`crates/grim-backend-rocm/src/kernels/*.rs`, `crates/grim-backend-rocm/src/device/*`.

Official/external (2026 unless noted): AMD R9700/R9700S product pages; ROCm 10.2 compatibility
matrix; ROCm Radeon 7.2.1 matrices; GPUOpen 2026 WMMA guide parts 1-3; ROCm blogs RDNA FP16
GEMM (2026-10-16), FP8 GEMM (2026-10-23), Hyperloom Radeon (2026-12-15); LLVM AMDGPU
TargetParser/GCNFeatures/IntrinsicsAMDGPU (living); Clang attribute reference; rocWMMA
`native_gfx12.hpp`/`config.hpp`; hipBLASLt gfx1201 tuning PRs #17239/#17497; CK FMHA
backward #17998; FlyDSL GFX120X MmaAtom; vLLM `octave_rdna4`; llama.cpp RDNA4 PRs
#24386/#25940/#31804/#32930; comfy-kitchen; ROCm/plasm; hipfire `wmma-matrix.md`;
stew675/llama-cpp-rdna-boosts; doug.sh field reports; ServeTheHome R9700 reviews;
Phoronix ROCm 7.0 vs 7.2.3 R9700 (2026-05-14); arXiv list in section 9.
