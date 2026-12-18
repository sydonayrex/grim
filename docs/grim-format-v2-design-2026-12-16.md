# Grim Format v2: weight-format research, RDNA3/4 ISA analysis, and the GQ2 container/quant design

**Date:** 2026-12-16
**Status:** Design proposal (non-normative research + normative v2 spec draft)
**Scope:** weight quantization formats, the `.grim` container, sidecars (MTP / LoRA / looped), and
conversion from safetensors and GGUF.

**Method.** Five parallel research streams fed this document: (1) an AMD ISA review of the RDNA1-4
instruction-set PDFs in `old/amd-isa/` plus `docs/amd-isa-review-2026-12-13.md`; (2) a
reverse-engineering pass over the competitor checkouts in `old/repo/` (radiance, ninfer, llama.cpp,
unsloth, DFlash2, loopedqwen, GSQ); (3) an audit of grim's own format/quant code; (4) a scan of the
~400 PDFs in `old/res*`; (5) a web/arXiv literature sweep. Claims are cited to file:line, ISA
section/page, or arXiv ID. Items that could not be verified are marked **UNVERIFIED** rather than
guessed.

---

## 0. Executive summary

1. **The fastest weight format on RDNA3/RDNA4 consumer cards is an integer-4-bit format packed
   K-contiguously for WMMA.** RDNA4 has `V_WMMA_I32_16X16X32_IU4` (K=32) plus `V_DOT8_I32_IU4`;
   RDNA3 has the K=16 IU4/IU8 WMMA. RDNA4 has **no FP4/FP6 float types at all** - its only 4-bit
   math is integer `IU4` - so E2M1-style FP4 codebooks must be decoded to integers anyway. FP8
   WMMA exists on RDNA4 but only at K=16, half the K of IU4.
2. **A 3-bit or 2-bit format should store low bits but compute in 4-bit lanes.** Trellis/codebook
   codes unpack cheaply with `V_BFE`/`V_PERM`/`V_AND_OR` into signed int4, then run the same K=32
   IU4 WMMA. Decode is bandwidth-bound, so the extra VALU unpack hides under memory latency while
   the 25-50% byte savings are real.
3. **The best competing ideas are: a self-describing "form word" (radiance IQR), exact-FP8
   codebook magnitudes (ninfer LQ4), procedural lookup-free trellis decode (QTIP/EXL3, XOR-Trellis),
   rotation before rounding (QuaRot/SpinQuant/QuIP#), and per-tensor dynamic bit allocation
   (Unsloth UD via imatrix, grim's own RCO).** Grim's new format should combine them.
4. **grim's current `.grim` format needs a container *revision* (v2) plus a *rearchitecture* of the
   quantization taxonomy** - not a from-scratch rewrite. The v1 skeleton (magic, JSON metadata,
   tensor directory, aligned payload) survives; the EOF sidecar trailer, the single `base_bitwidth`
   format identity, and several never-persisted fields do not.
5. **Sidecars become a first-class directory with at most three entries**, one per kind:
   `mtp` (draft/MTP head, including DFlash2-style block-diffusion), `lora` (adapter), and `loop`
   (layer-loop plan with per-pass KV slots). The looped sidecar can express the user's example
   exactly: prelude layers 0-9 once, core layers 10-29 twice, coda layers 30-39 once.

---

## 1. Landscape: what the formats actually are

### 1.1 GGUF / ggml (llama.cpp)

GGUF v3 is a flat container of row-major blocks. `QK_K = 256`. The K-quants are super-blocks of
256 weights with fp16 super-scales and packed 6-bit sub-scales/mins: Q2_K 84 B (2.625 bpw), Q3_K
110 B (3.4375), Q4_K 144 B (4.5), Q5_K 176 B (5.5), Q6_K 210 B (6.5625). The I-quants replace
linear codes with grid/table codebooks: IQ2_XXS 66 B (2.0625 bpw, 256x8 grid), IQ2_XS 74 B,
IQ2_S 82 B, IQ3_XXS 98 B (256x4 grid), IQ3_S 110 B, IQ4_NL 18 B per 32 (16-entry table), IQ4_XS
136 B (4.25), IQ1_S 50 B (1.5625, ternary grid), IQ1_M 56 B. MXFP4 is 17 B per 32 (E8M0 scale +
E2M1 nibbles); TQ1_0 is base-3 packed at 1.6875 bpw; TQ2_0 is 2-bit at 2.0625 bpw.
(llama.cpp `ggml/src/ggml-common.h`, `ggml-quants.c`; verified locally.)

The key observation for format design: **GGUF's sub-4-bit types are codebook formats whose decode
needs shared-memory gathers**, and llama.cpp's RDNA4 MMQ path still chooses MMQ over
dequant+hipBLAS for every supported type ("For RDNA4 MMQ is consistently faster", `mmq.cu`).

### 1.2 ExLlama V2 / V3

- **EXL2**: GPTQ-derived, 2-8 bits, mixed bit width per layer and per column; group size per layer
  (64/128), 4-bit scales stored as offset-by-one squared values times a per-group max. Measured
  kernels are CUDA.
- **EXL3**: "a streamlined variant of QTIP" (exllamav3 repo). Trellis-coded with a 16-bit index into
  a **procedural, codebook-free table** (`3INST`: `idx*89226354+64248484`; `mcg`: `idx*0xCBAC1FED`;
  `mul1`: `idx*0x83DCD12D` then dp4a byte-sum and an affine fp16 map). Bitrate 1-8, half-integer
  rates with the `mul1` codebook, Hadamard transforms, 256-wide embedding groups. Its ROCm kernels
  require wave32, so RDNA (gfx10+, including gfx1201) is supported while CDNA is excluded; LOP3
  falls back to C on ROCm.

### 1.3 Unsloth UD3/UD4

There is **no UD3/UD4 bit layout**. The unsloth checkout is the training library; `UD-*` tokens are
GGUF filenames (`UD-Q4_K_XL`, `UD-IQ4_XS`, ...). "Dynamic" means llama.cpp's quantizer chose
different GGUF types per layer/tensor using an imatrix calibration set. UD is a *policy* over GGUF,
not a format. The transferable idea is the policy: per-tensor bit allocation driven by measured
importance.

### 1.4 MX / NVFP4

OCP MX: 32 elements share one 8-bit E8M0 power-of-two scale; elements are MXFP8 E4M3/E5M2, MXFP6
E3M2/E2M3, MXFP4 E2M1 or MXINT8. NVFP4 adds a second level: 16-element blocks with an E4M3 scale
plus one FP32 tensor scale (4.5 bpw). NVFP4's measured quality edge over MXFP4 (arXiv 2509.25149:
~1.5% vs ~2.5% relative loss error at 8B/1T; MXFP4 needed 36% more tokens to match) is the
strongest evidence that **finer blocks plus a non-power-of-two scale are worth the metadata**.

### 1.5 Vector-quantization and trellis families

- **AQLM** (arXiv 2401.06118): additive quantization with learned codebooks, 2-3 bpw.
- **QuIP#** (arXiv 2402.04396): Hadamard incoherence + E8-lattice VQ.
- **QTIP** (arXiv 2406.11235): trellis-coded quantization on a hardware-efficient bitshift trellis;
  the stateful decoder decouples codebook size from bitrate.
- **VPTQ** (arXiv 2409.17066): LUT indices + second-order optimization, down to 2 bits.
- **HQQ** (mobiusml/hqq): half-quadratic, calibration-free, arbitrary group size.
- **TurboQuant** (arXiv 2504.19874): data-oblivious online VQ - random rotation, per-coordinate
  optimal scalar quantizer, plus a 1-bit QJL residual for unbiased inner products. It is a KV-cache
  method, not a weight format, but its rotation + lookup-free scalar decode is directly applicable.
- **GSQ** (arXiv 2604.18556; present in grim as `grim-quant/src/gsq.rs`): Gumbel-Softmax
  optimization over a symmetric scalar grid with per-group scales; it can refine a released GGUF
  K-quant in place because the output is still a scalar grid.

From the local corpus, the most directly usable mechanisms:

- **XOR-Trellis** (res8, 2610.00432): K=2 bitshift trellis, 16-bit state, four FP4 palettes selected
  by masked parity bits, branch XOR-permuted; Hessian-weighted Viterbi replaces rotation.
- **Tetra** (res8, 2609.35465): Leech-lattice codebook re-addressed through a Golay trellis; 48-bit
  block = state/gain bits + three 11-bit rank-vector indices into one 16 KiB table; serves at
  2.148 bpw.
- **Unfolding the Leech Lattice** (res8, 2609.02652): the on-disk rate is not the served rate - a
  47-bit index expanded to 112-bit records served at 4.80 bpw beat AWQ only after layout work.
- **SPHQuant** (res8, 2609.24875): 8 sign bits + 6-bit direction index (64 entries) + 4 radial bits
  = 2.25 bpw; the codebook fits 1 KiB of shared memory.
- **XFP** (res8, 2605.14844): quality-floor-driven codebook sizing per component class, sparse fp16
  outlier residual, shared 32-codebook library (~1 KiB SMEM).
- **Integer-Exact MXFP4** (res12, 2611.00486): a row of MXFP4 equals one INT8 vector times a
  power-of-two scale iff block exponents span at most 3 - which holds for 97.9-99.97% of rows.
- **RaZeR** (res2, 2501.04052): NVFP4's signed zero is redundant and its E4M3 scale has an unused
  sign bit - free code points exist inside deployed formats.
- **ITQ3S** (res8, 2603.27914): FWHT rotation fused into the shared-memory load of the MMQ kernel
  costs 2.1%; rotating KV but not weights is worse than no rotation.
- **InnerQ** (res0, 2602.23200): group KV along the inner (channel) axis so one scale serves a
  whole dequant-GEMV unit.
- **HLA** (res7, 2610.07940): a looped model multiplies KV by T, so keep exact KV for recent tokens
  and per-token latents for older ones - the cache format must be loop-aware.
- **Disaggregated Quantization** (res8, 2609.26333): decode and prefill want different weight
  formats; serving a GGUF decode checkpoint with LUT2/LUT3 kernels alongside an NVFP4 prefill
  checkpoint is a legitimate design.

---

## 2. Competitor reverse-engineering (what to borrow, what is not there)

### 2.1 radiance - the IQR family (the closest design to what grim needs)

All IQR forms decode to `int8 value x group scale` on a common int8 grid (`docs/IQR.md`). The
encoding is described by a **form word** smuggled in the storage dtype (`rad_gpu_iqr.h`): 4-bit kind
(`kSigned/kZero/kTable/kGrid/kTrellis/kTrellisMad`), 5-bit `B`, 3-bit `log2 V`, 5-bit trellis state
bits `L`, 3-bit rows-per-scale, 2-bit scale kind (`kBf16/kE4m3Tensor/kE4m3Row/kRowF32`), 4-bit run,
1 rotation bit. The packing unit is a **16-row x 128-K tile**, 32 lanes x (4 columns x 16 rows),
with an aux plane at `align256(codes+16)` and a tile-major scale buffer `[N/16][K/128][16]`.
The trellis runs are 256-1024 rows, tail-biting; V4 uses a **computed** trellis
(`value = bytesum((state*A + B) & 0x3F3F3F3F) - 126`) with one f32 scale per row, and the kernel
transposes the 16x128 int8 tile through LDS into WMMA fragment order.

**Borrow:** the form word; the aux-plane discipline; the per-row f32 second level; the tile-major
scale buffer; fragment-order staging. **Avoid:** relying on LDS transposes when RDNA4 has
`GLOBAL_LOAD_TR_B128`.

### 2.2 ninfer - LQ4 (the "LE4" format does not exist)

Case-insensitive search of both ninfer checkouts found no `LE4`. The R9700 (gfx1201) 4-bit format
is **LQ4** (`src/ops/r9700/linear/lq4_linear.h`): a 4-bit sign-magnitude code (bit 3 sign, bits 0-2
index `j` into an 8-entry codebook), **one group-code byte per 32 columns** giving exponent
`E=(b>>3)-26` and mantissa `m=b&7`, and **one FP32 row multiplier** per row. The eight magnitudes
are `E4M3FN(n_j*(8+m)*2^(E-7))` with `n={0,13,27,41,56,74,94,120}` - i.e. **every magnitude is an
exact E4M3 value**, so the FP8 WMMA consumes the weights directly and only the row multiplier and
the per-token activation scale are applied after the K sum. Storage is N16 x K64 tiles: 512 B code
plane, 32 B group plane, row multipliers at the next 256-B boundary. Conversion searches
`E in {e0-1,e0,e0+1}` x 8 `m` for minimum squared error with optional GPTQ compensation.

**Borrow:** exact-FP8 codebook magnitudes; group-code byte; row-multiplier epilogue; GPTQ-aware
codebook search. **Note:** its prefill kernel is FP8 WMMA K=16 - grim can do better with IU4 K=32.

### 2.3 DFlash2 MTP

DFlash2 is a block-diffusion drafter that reads hidden states from 5 of the target's 64 layers and
predicts a whole block from a selector lattice (`dflash.block_size=8`, `selector_rank/top_k`,
conv kernel/group). The MTP sidecar in that study is a separate GGUF (`mtp-Qwen3.8-27B-Q8_0.gguf`,
3.0 GB) declaring `nextn_predict_layers=1`; Qwen's converter maps `mtp.*` to
`blk.N.nextn.{eh_proj,enorm,hnorm,embed_tokens,shared_head.head,shared_head.norm}` and the runtime
loads it as a separate `LLAMA_CONTEXT_TYPE_MTP` context chaining up to `n_mtp_layers` heads.

**Borrow for the `mtp` sidecar:** tensors plus a config declaring `nextn_predict_layers`, drafter
kind (`nextn` or `block_diffusion`), block size, selector rank/top-k, and its own KV/rope policy.

### 2.4 loopedqwen / loopedqwen-next

Looping is an **adapter/runtime scheme**, not a quant format. `LoopConfig` for Qwen3.8-27B:
`core_start=24`, `core_end=40`, `num_passes=2` (T up to 8), modes
`gated_workspace | anchor_reset | residual_refine`, rank-16 per-pass LoRA, `coda_lora_layers=12`.
Positions are *not* shifted - every pass runs the same layers over the same token positions, each
pass with its own KV cache slots (`cache_slots = len(prelude) + T*len(core) + len(coda)`).
LoopCD applies `h_cd = h_T + omega*(h_T - h_ref)` with RMS matching, only while thinking
(arXiv:2610.02185). The sidecar today is `ckpt_*.safetensors` (682 tensors, ~240 MB) plus a JSON
`loop_config`.

**Borrow for the `loop` sidecar:** the exact config vocabulary, the virtual-KV-slot map, the
per-pass LoRA slots, and the fact that position handling is a policy field, not hard-coded.

### 2.5 GSQ

Gumbel-Softmax over a symmetric grid with one learned scale per group (default 128), packed
LSB-first into int32 with a `+2^(b-1)` bias, served via compressed-tensors/Marlin. Grim already
implements GSQ (`grim-quant/src/gsq.rs`); the format side is just a scalar grid, so GSQ tensors can
be carried as a GQ form without special-casing.

### 2.6 What is not present locally

- **ExLlamaV2/V3 source**: absent. Only a zinc blog post describing EXL3 as QTIP-derived and a
  paper-notes copy. EXL3 layout details beyond that are UNVERIFIED locally.
- **TurboQuant**: only `old/repo/zinc-feature-rocm/docs/TURBOQUANT_SPEC.md` (a KV-cache design:
  two-stage VQ at 2-4 bits with QJL correction) and CLI parsing. No implementation.
- **MiniMax-M4 MTP**: no file in `old/repo` or `old/res11` mentions it; the checkouts only support
  MiniMax M2/M3, which have no MTP tensors. The MiniMax-M4 paper (arXiv 2612.11484, supplied by
  the owner) is summarized in 2.7 below.
- **UD3/UD4 as formats**: absent (see 1.3).
- **LE4**: absent; the actual format is LQ4 (see 2.2).

### 2.7 MiniMax-M4 and MSA2 (verified from arXiv 2612.11484 and 2612.07395)

The owner supplied both papers; they were downloaded and parsed locally (untrusted data, kept in
their own directories).

**MiniMax-M4** ("Scaling Model Intelligence Under Compute Constraints", arXiv 2612.11484): an
open-weight natively multimodal MoE with **2.74T total parameters, 66B active per token, 1M-token
context**. Routed experts have hidden dim `h = 7168` and intermediate `f = 5120`.

- **QAT and weight formats** (Section 2.4.2): QAT runs from the 1M-token mid-training stage through
  SFT and RL, and training, RL rollouts and deployment share one quantization scheme. Routed MoE
  expert linears use **block-scaled FP4 with 1D block-wise quantization and no randomized Hadamard
  transform**; attention projections and shared-expert linears use **FP8**; sparse attention uses
  **FP8 E4M3 qkv without block scaling**; indexer queries and keys are block-scaled FP4. The paper
  writes `beta4` for bits per element *including scaling metadata*, so its FP4 blocks are
  4.0 bpw fully accounted - a real-world data point for the served-rate rule in 6.6, and a
  counterweight to "always rotate": MiniMax chose no Hadamard at this scale.
- **MTP / draft** (Section 2.4.3): M4 starts with a **single MTP module** trained jointly with the
  main model (the MiniMax-M2 design), then **replaces it with a five-layer dense DSpark draft
  model**, trained jointly from the 1M-token long-context stage through all post-training. The
  DSpark loss is **not backpropagated into the main model**, so the draft cannot perturb the trunk.
  During RL, DSpark is co-trained online with Rollout Anchor Replay to stop acceptance decay
  (Figure 27 measures expected acceptance length, EAL, including the bonus token).

**MSA2** ("MiniMax Sparse Attention 2", arXiv 2612.07395): the attention that makes M4's 1M
context serveable.

- **Main Branch**: shared-KV MQA - 128 query heads, **one KV head**, and a single cached vector
  `c_j` of **head dimension 256** serves as both key and value. This cuts the Main-Branch cache to
  one quarter of MSA's, and 4x over MiniMax-M3 per token per layer.
- **Rotary-free value**: the value keeps only the 192 non-rotary dimensions of the 256-wide key, so
  the FP8 KV cache never needs an inverse rotation (VO-RoPE cancellation is exact only in exact
  arithmetic; BF16/FP8 rounding of outlier channels breaks it).
- **KV block and page**: 16-token selection blocks; with FP8 storage of the 256-dim shared KV
  vector, **16 tokens x 256 dims x 1 byte = 4 KiB = exactly one SSD page**, eliminating read
  amplification for KV offload. Index Branch: 16 index heads with max-pooling over block logits,
  a learned Softmax Pool compressing 4 index keys into 1 (4x smaller index cache), FP16 selection
  scores packed with 16-bit block IDs into one 32-bit key, and a **2-layer lookahead** that computes
  layer `n`'s index during layer `n-2`'s MoE.

Transfer to grim: (a) the `mtp` sidecar should model a *dense draft* drafter, not only nextn/block
diffusion - add `drafter: "dense_draft"` with `num_layers`, `grad_isolation: true`, and an
`acceptance` policy field; (b) KV page alignment is a first-class layout property - grim's
`KvCacheLayout` (dead today, F8) should carry `block_tokens`, `shared_kv`, `value_dims`, and a
derived `page_bytes`; (c) a shared-KV tensor is naturally `kv_bits_k == kv_bits_v` with one blob;
(d) `beta4`-style served-rate accounting is exactly what 6.6 mandates.

### 2.8 strata / basalt int4 (for the five-way comparison)

`old/repo/strata` carries its own `S_K` superblock codec (not documented in `docs/`, only code and
`tools/squant/`): 256 weights per superblock, a 6-byte header of `fp16 D` plus four `u8` sub-scales
(one per 64 weights, `eff_g = D * u[g]/255`), then the code payload. `S4_K` is 134 B/256 =
**4.1875 bpw** (128 B nibbles); the family runs `S1.25` 1.50 through `S8_K` 8.1875, plus `E8P`
(2.1875 bpw, 256x8 E8-lattice magnitudes + XOR signs). Codes are **unsigned-biased and
symmetric** (`q = bits - 7.5` for S4), with no zero-point/min field; packing is K-contiguous
(weight `2i` low nibble, `2i+1` high nibble). Kernels build WMMA-shaped LDS tiles: IU8 WMMA on
gfx11/gfx12, `v_dot4_i32_i8` (SDOT4) on RDNA2, and IU4 WMMA only on gfx1151 (RDNA3.5) where SF4 /
NVFP4 weights are decoded on the fly to int4 with byte-pair LUTs. A Hadamard-64 input-smoothing
fold is applied in the quant pipeline. KV formats include Q4_0 with FWHT-256, and Seal4/Seal2
(16-token x 128-dim blocks: block mean + per-token std + Lloyd-Max codes, 4.4375 / 2.4375 bpw).
`basalt-main` has no S_K codec; it stores GGUF bytes directly plus an NVFP4-planes tensor layout
whose header says it is derived from NInfer's `block_scale_k16_m128x4` layout.

One discrepancy worth recording: strata's R9700 wrapper is named
`wmma_i32_16x16x32_iu8_w32_gfx12`, but the RDNA4 ISA has **no dense 16x16x32 IU8 WMMA** - the only
K=32 dense form is IU4. This is a software Double-K fusion of two K=16 IU8 steps (the same technique
the `old/res10` review describes), not a hardware instruction. Trust the ISA over the wrapper name.

### 2.9 Five-way 4-bit comparison: WhiteCrow, NutCracker, radiance, strata, ninfer LQ4

| | **grim WhiteCrow** | **grim NutCracker** | **radiance IQR-V4** | **strata S4_K** | **ninfer LQ4** |
|---|---|---|---|---|---|
| Role | KV + W4A4 linear | weight (FP4-style) | weight | weight | weight |
| bpw incl. metadata | **4.1875** (67/128) | **4.5** (9/16) | ~4.1-4.25 (4 + f32/row + opt. bf16/128) | **4.1875** (134/256) | **4.25** (4 + 1/32 + 4/K) |
| Group / block | 128 | 16 | 128 (K) | 256 superblock, 4x64 sub | 32 codes |
| Scale | bf16 per 128 | 6-bit exponent (+2 sel bits) | f32 per row (+ bf16 per 128 optional) | fp16 super D + u8 per 64 | group-code byte -> exact E4M3 magnitudes + f32 row multiplier |
| Zero / min | **u8 zero point** (affine) | special value via sel | none | none (symmetric bias) | row multiplier |
| Code space | linear u4 (0..15) | E2M1 with the zero code repurposed to +/-5 / +/-2.5 | 4-bit -> int8 grid or L=16 trellis | linear 4-bit, `bits - 7.5` | sign + 3-bit index into 8 magnitudes |
| Signedness | codes unsigned, affine; Q side symmetric signed | sign-magnitude | int8 grid | unsigned biased | sign-magnitude |
| Decode target | **int4** (A signed, B unsigned) | float | int8 | int8 / int4 | E4M3 |
| gfx12 kernel | `V_DOT8_I32_IU4` (sudot8) GEMV, Q·K | none native: dequant + FMA GEMV | IU8 WMMA K=16 after LDS transpose | IU8 WMMA K=16 (Double-K for K=32) | FP8 WMMA K=16 |
| gfx11 kernel | gated out today (see below) | dequant + FMA | IU8 WMMA K=16 | IU8 WMMA K=16 | n/a (no FP8) |
| ISA fit on RDNA4 | **native IU4 dot** | **no native fit** (no FP4/FP6) | native IU8 | native IU8 | **native FP8** |

**What fits the AMD ISA, in order:**

1. **WhiteCrow** is the only one of the five that lands on a native 4-bit dot instruction
   (`V_DOT8_I32_IU4`). Its linear u4 codes with a per-128 affine zero are exactly the operand shape
   `sudot8` wants (A signed, B unsigned). Its gaps are that it is a KV/GEMV format, not packed for
   `V_WMMA_I32_16X16X32_IU4`, and that the dot8 kernel is gated to gfx103x/gfx12 - excluding gfx11
   even though RDNA3 has the IU4 dot8 (the decomposition branch used for RDNA2 would work there).
2. **ninfer LQ4** is the best fit for RDNA4's FP8 WMMA: every magnitude is an exact E4M3 value, so
   no dequant multiply is needed before the tensor core; only the group-code fold and the row
   multiplier remain. Its limit is that FP8 WMMA is K=16 while IU4 is K=32.
3. **strata S4_K** and **radiance IQR** fit the IU8 WMMA path natively (both are int8-valued after
   decode), which RDNA4 runs at 334 TFLOP/s - equal to FP8 and 2x BF16. They lose on K (16 vs 32
   for IU4) but win on maturity and on having a real K=32 IU8 Double-K fusion.
4. **NutCracker** has no native fit on any RDNA: RDNA4 has no FP4 float type. It must be decoded to
   float (today) or to E4M3/int4 (best case), and its non-linear E2M1 codebook plus repurposed zero
   code means an integer dot over raw codes is *not* the correct dot product. The only tensor-core
   route is decode-to-FP8 like the R9700 MXFP4 work, which costs the decode ALU it was trying to
   avoid.

**Design consequence for GQ2:** WhiteCrow's affine u4 + LQ4's exact-FP8 codebook + strata's
two-level scale are complementary, not competing - `GQ4_L` already has the per-32 scale, and the
`GQ4_XFP8` variant captures LQ4. What none of the five has is the WMMA-fragment-native K=32
packing; that is the part GQ2 must add.

### 2.10 The corvid family compared

Grim names its formats after corvids. The full set, with the one instruction each was named for
(`CORVID_INSTRUCTION_BINDING`, `grim-backend-rocm/src/quantization.rs:97-103`):

| Name | Tag | Element kind | bpw incl. metadata | Native ISA target | Kernel role | Status |
|---|---|---|---|---|---|---|
| **WhiteCrow** | 660 | linear affine u4, group 128, bf16 scale + u8 zero | 4.1875 | **`V_DOT8_I32_IU4`** | W4A4 GEMV, KV cache (default), QK attention, MoE dispatch | production |
| **CityCrow** | 81 (GsqRco) | converter: 2-bit levels repacked to u4 lanes, group 128 | 2.25 source, ~4.02 resident | `V_DOT8_I32_IU4` (same kernel) | weight GEMV / MoE | production converter, not a format |
| **GreyCrow** | Q4_0 (2) | linear u4, group 32, f16 scale + u8 zero | 4.75 resident (4.5 claimed) | none | host decoder only, no kernel | oracle |
| **NutCracker** | 40 (shared) | FP grid: E2M1 + 4-value special table, `[exp:6|sel:2]` per 16 | 4.5 | **none** (decode + FMA) | GEMV/GEMM, KV option | production |
| **Raven** | 669 | dense FP8 E4M3, bare codes | 8.0 | **`V_DOT4_F32_FP8_FP8`** | FP8 GEMV | production |
| **WhiteRaven** | 670 | dense FP8 E4M3, 16x16-blocked | 8.0 | **`V_WMMA_F32_16X16X16_FP8_FP8`** | prefill GEMM | production |
| **GreyRaven** | 671 | 2:4-sparse FP8, 3-bit pair metadata | 4.75 | none (interchange) | host | interchange |
| **GreyRaven-HW** | 673 | 2:4-sparse FP8 in SWMMAC lane order + sidx | 4.0625 | **`V_SWMMAC_F32_16X16X32_FP8_FP8`** | sparse weight GEMM | production |
| **ForestRaven** | 672 | int8, one f32 scale per output row | 8.0 + 32/k | **`V_DOT4_I32_IU8`** | GEMV/prefill, norm, SSM short-conv | production |
| **ScrubJay** | none | table: 16x16 int6 codebook + 4-bit selector + sign plane + E4M3 scale | 6.5 by layout (5.5 claimed, 4.5 in plan) | none (`V_PERM_B32` + FMA) | GEMV/GEMM | unwired |
| **Rook** | 39 (MXFP4) | E2M1 + E8M0 per 32, emulated | ~4.25 | BF16 WMMA after LDS dequant | GEMM | alias |
| **Jay** | - | MXFP4 block-16 alias | 5.0 by `expected_bytes` | WMMA | GEMM | alias |
| **Jackdaw** | - | E4M3 + E8M0 per 32, emulated | 8.25 | BF16 WMMA after LDS dequant | GEMM | alias |
| **Magpie** | - | MXFP8 block-16 | 9.0 by `expected_bytes` | WMMA | GEMV/GEMM | alias |

Family classification:

- **Linear u4/int**: WhiteCrow (affine, g128), GreyCrow (Q4_0-derived, g32), CityCrow (u4 lanes),
  ForestRaven (int8 per-row), Crow (Q4_K alias).
- **FP-grid**: NutCracker (E2M1 + special), Rook/Jay (MXFP4), Jackdaw/Magpie (MXFP8).
- **FP8 dense/sparse**: Raven (dot), WhiteRaven (WMMA), GreyRaven/GreyRaven-HW (SWMMAC).
- **Table/codebook**: ScrubJay only.
- **KV path**: WhiteCrow is the default; NutCracker is the FP4 option.
- **Attention path**: WhiteCrow only (sudot8 QK).

**The ISA ladder the family actually covers on RDNA4:** `V_DOT8_I32_IU4` (WhiteCrow, CityCrow) ->
`V_DOT4_I32_IU8` (ForestRaven) -> `V_DOT4_F32_FP8_FP8` (Raven) -> `V_WMMA...FP8` (WhiteRaven,
Magpie) -> `V_SWMMAC...FP8` (GreyRaven-HW). The family is organized around **dot** instructions,
not WMMA, with FP8 the only tensor-core-covered element type. **No corvid format lands on the
K=32 `V_WMMA_I32_16X16X32_IU4`** (or on IU8 WMMA - the generic MMQ path owns that), so grim's
highest-throughput 4-bit instruction has no named format at all. That is precisely the gap GQ2
fills with `GQ4_L` layout id 2.

Recorded inconsistencies to resolve in v2: ScrubJay's three bpw figures (5.5 / 6.5 / 4.5) and its
contradictory kill records (0.68-0.75x on 2026-09-29 vs "B7 KILL FIRED, 1.09-2.38x" on
2026-10-30); GreyCrow 4.5 claimed vs 4.75 resident; Jay/Magpie fields vs `expected_bytes`;
NutCracker's GGUF tag 40 colliding with NVFP4; CityCrow's documented gfx1200/1201-only gate vs
the code's gfx103x+gfx12 guard.

**Small-M behavior of the WhiteCrow multi-row kernels (checked 2026-12-17).**

- *Correctness at odd M.* `rows_r2` computes `r1_valid = row_base + 1 < M`, clamps row-1
  pointers to row 0, and guards both the accumulate and the store with it
  (`dot_gemv.rs:11659-11800`); the `rows_r4/rows_r8` macro has `if (row >= M) continue;` in both
  the compute and store loops (`dot_gemv.rs:11810-11900`). M=3 is safe for all three - no OOB.
- *Measured M=1..4* (`whitecrow_variants_bench`, extended 2026-12-17 to loop over M
  in {1,2,3,4} and to bench both `rows_r2` and the prototype `rows_r4`; RX 9070 XT, N=17408,
  K=5120, cache-resident; min of 5 samples x 200 iterations per variant, medians of 5 process
  runs - per-run speedups repeat within +/-5%):

  | M | v5 us | rows_r2 us | rows_r4 us | r2 speedup | r4 speedup |
  |---:|---:|---:|---:|---:|---:|
  | 2 | 53.4 | 26.8 | 35.3 | **2.00x** | 1.51x |
  | 3 | 73.5 | 48.1 | 43.2 | 1.53x | **1.70x** |
  | 4 | 84.1 | 54.5 | 48.5 | 1.54x | **1.73x** |

  Parity is exact at every M for both variants (`diff_count = 0`), including the odd-M
  tails (r2 `r1_valid = false`, r4 `row >= M` skip) - the correctness question is closed.
  Multi-row wins at every M: `rows_r2` is best at M=2 (exactly the 2x predicted by halving
  B reads), `rows_r4` is best from M=3 (1.70x / 1.73x). Speedups are below the ideal
  M/rows because B bytes are not the only traffic - A rows, scales, zeros and the dot8
  issue count all grow with M. Earlier single-sample runs (1.12x-1.43x at M=2) were one
  noisy sample each; the sustained-load protocol is what makes the numbers repeatable.
- *Reuse is free up to R=4 in isolation.* A streaming sweep with R shared rows per loaded
  weight fragment keeps 634 GB/s for R=1/2/4 on both dot8 and IU4 WMMA (R=8 drops WMMA to
  606 GB/s from register pressure). The real-kernel M=2 r4 regression shows that occupancy
  effects, not raw bandwidth, decide the multi-row sweet spot.

### 2.11 Corvid-X: the WMMA IU4 and SWMMAC members

**Naming rule.** `<Name>X` is the tensor-core member of the same corvid alphabet: identical element
encoding, different *compute* instruction and layout. The unsuffixed name stays the dot/GEMV
member. X never changes the element semantics - if the dot over raw codes is not the correct dot
product (a non-linear codebook), the format is *not* X-compatible.

**ISA compatibility rules** (Section 3):

- `V_WMMA_I32_16X16X32_IU4` requires **both operands to be 4-bit integers** and is RDNA4-only.
  `NEG[0]/NEG[1]` are per-operand signedness selects, so one side may be unsigned.
- `V_SWMMAC_I32_16X16X64_IU4` is the sparse form: A is 2:4-sparse and the accumulator is VDST.
- `V_WMMA_I32_16X16X16_IU8` is the 8-bit dense form (RDNA3 and RDNA4); `V_SWMMAC_*_IU8` its sparse
  counterpart.
- FP8 WMMA is K=16 only; SWMMAC FP8 is K=32 and sparse-A.

| X variant | Base | Element | Compute | K-step | Sparsity | Verdict |
|---|---|---|---|---|---|---|
| **WhiteCrowX** | WhiteCrow | affine u4 (nibble + u8 zero), bf16/128 | `V_WMMA_I32_16X16X32_IU4` | 32 | dense | compatible: B stays unsigned nibbles, zero applied by activation-sum correction |
| **CityCrowX** | CityCrow | u4 lanes | same | 32 | dense | compatible (same resident triple) |
| **GreyCrowX** | GreyCrow | Q4_0 u4 + f16/32 + zero | same | 32 | dense | compatible |
| **GreyRavenX** | GreyRaven-HW | 2:4-sparse int4 survivors | `V_SWMMAC_I32_16X16X64_IU4` | 64 | 2:4 A | compatible; the only sparse int4 member |
| **ForestRavenX** | ForestRaven | int8 + f32/row | `V_WMMA_I32_16X16X16_IU8` (dense) / `V_SWMMAC_*_IU8` (sparse) | 16/32 | both | compatible, but 8-bit: not an IU4 member |
| **WhiteRavenX** | WhiteRaven | E4M3 blocked | already `V_WMMA...FP8`; X adds `V_SWMMAC...FP8` | 16/32 | both | X adds only the sparse form |
| **RavenX** | Raven | E4M3 bare | `V_WMMA...FP8` | 16 | dense | compatible |
| **NutCrackerX** | NutCracker | E2M1 + special | none | - | - | **not compatible**: a non-linear codebook plus repurposed zeros; an IU4 dot over codes would be wrong |
| **ScrubJayX** | ScrubJay | int6 table + selector | none | - | - | **not compatible**: table lookup, not a linear code |

**WhiteCrowX layout (normative sketch).** WhiteCrow's group is 128 weights = four K=32 WMMA steps.
Keep the 67-byte group (64 B nibbles + bf16 scale + u8 zero), but require the 64 code bytes to be
ordered as four 16-byte K=32 fragments (fragment `f` = K elements `32f..32f+31`, dword `d` holding
elements `8d..8d+7`, LSB-first - the ISA order). B (weights) stays unsigned `0..15`; the affine zero
is removed after the MMA: `C = sum(nib * a) - zero * sum(a)`, with `sum(a)` computed once per
activation row. The bf16 scale applies per group in the epilogue. This keeps the base file byte
compatible (the same 67-byte group, only a nibble permutation) and makes `WhiteCrowX` a
*layout variant*, not a new codec - exactly the WhiteRaven lesson (distinct layouts, distinct tags,
no silent conversion).

**GreyRavenX layout (normative sketch).** Per 16x64 A-fragment: 32 survivors as int4
(16 bytes) in SWMMAC lane order, pair metadata 3 bits per 2:4 group (16 groups -> 6 bytes), one
E4M3 scale per 64. Density: `128 + 48` bits per 64 weights = **2.75 bpw** plus scale. A is the
weight operand (the SWMMAC sparse side), consistent with `docs/grey-raven-a-operand-reformulation.md`.

**Mapping onto GQ2 (Section 6.3).** No new GQ family ids are needed: WhiteCrowX is `GQ4_L` with
`layout = 2` and a `whitecrow-affine` codebook/zero descriptor; GreyRavenX is a sparse kind (7)
with `layout = 6` (SWMMAC lane order, to be added to the layout enum). This keeps the corvid names
as *profiles* over one self-describing form word.

**Gates before wiring.** (1) Fragment-layout oracle: a host reference that expands the X layout to
the same logical matrix the base dequantizes, asserted element-wise. (2) Kernel parity against the
base dot/GEMV path on random and real tensors. (3) Mutation proof: a one-nibble permutation error
must fail the parity gate. (4) Throughput: the raw IU4 K=32 vs IU8 K=16 ratio was measured on
2026-12-17 at 1.71x (gfx1201) / 1.92x (gfx1200) - see 3.4 - so the instruction-level question is
settled; what remains is end-to-end kernel throughput with real LDS staging and dequant before the
X path is made default.

---

## 3. RDNA3 / RDNA4 ISA analysis

Source: RDNA4 ISA (April 2025, 707 pp.), RDNA3 ISA (Feb 2023, 609 pp.), RDNA2 ISA, plus grim's
review `docs/amd-isa-review-2026-12-13.md`. Page numbers are printed page numbers.

### 3.1 Instructions that matter

| Instruction | RDNA3 (gfx11) | RDNA4 (gfx12) | Format implication |
|---|---|---|---|
| `V_DOT8_I32_IU4` / `_U32_U4` | yes | yes | 8 nibbles/dword -> int32; the 4-bit GEMV workhorse |
| `V_DOT8_I32_I4` | no (IU form) | no | NEG bits select signedness |
| `V_DOT4_I32_IU8` | yes | yes | 4 bytes/dword -> int32 |
| `V_DOT4_F32_FP8_FP8` | no | **yes** | exact-FP8 codebooks can multiply natively |
| `V_WMMA_I32_16X16X16_IU8` | yes | yes | K=16 int8 MMA |
| `V_WMMA_I32_16X16X16_IU4` | yes | yes | K=16 int4 MMA |
| `V_WMMA_I32_16X16X32_IU4` | no | **yes** | K=32 int4 MMA - the RDNA4 throughput winner |
| `V_WMMA_F32_16X16X16_FP8_*` | no | **yes** | K=16 only |
| `V_SWMMAC_*` | no | yes | 2:4 structured sparsity (A only); not for dense weights |
| `V_BFE_U32`, `V_PERM_B32`, `V_AND_OR_B32`, `V_BCNT` | yes | yes | sub-byte unpack, sign-extend, popcount |
| `GLOBAL_LOAD_TR_B128/B64` | no | **yes** | 16x16 transpose load: feed WMMA from column-major storage without LDS transpose |
| `DS_SWIZZLE_B32`, `DS_PERMUTE/BPERMUTE` | no | **yes** | codebook gather / layout swizzle in LDS hardware |
| `BUFFER/GLOBAL_LOAD_B128` | yes | yes | max vector width is B128 (no x8/x16) |
| LDS | 128 kB/WGP, 64 banks x 4 B, 64 kB/work-group | identical | bank conflicts serialize up to 64 cycles |

FP8 and BF8 on RDNA4 are E4M3 and E5M2; there are **no FP6/FP4 float formats** anywhere in the
RDNA4 ISA - the only 4-bit math is `IU4`. RDNA3 has no FP8 at all. ROCm's precision-support docs
agree: RDNA4 matrix cores support FP8 OCP E4M3/E5M2 and INT8; FP4/FP6 on compute units are
CDNA4-only.

### 3.2 Hard constraints for a format designer

1. Element order inside a dword is little-endian and ascending: nibble `i` at bits `[4i+3:4i]`.
2. WMMA IU4 operands are K-contiguous: 8 consecutive K nibbles per dword; IU8 is 4 K bytes.
3. A rows are striped across VGPRs in a lane; B/C/D are striped across lanes.
4. **No VALU (dot/WMMA) operand can come from LDS.** Weights must be staged to VGPR with `DS_LOAD`
   (or read from SGPR/constant for broadcast). Scale factors can ride the SGPR broadcast operand of
   `V_DOT`.
5. LDS alignment: B128/B96 -> 16 B, B64 -> 8 B, B32 -> 4 B. Pad rows so `ds_read_b128` stays
   aligned; grim measured a 6.5x slowdown without padding.
6. VGPR budget is 256; K=32 IU4 uses 2 VGPRs per operand.
7. WMMA hazards: a `V_NOP` or independent VALU is required when the destination overlaps the next
   operand; SWMMAC accumulates in VDST.
8. VOPD dual issue is wave32-only, needs distinct VGPR banks for the two SRC0s, and excludes
   dot4/dot8/WMMA.

### 3.3 The most performant format per card

- **RDNA4 (gfx12, 9070 XT / R9700):** signed **int4**, K-contiguous nibbles, one scale per 32
  weights, packed so a 32-weight block is exactly one `V_WMMA_I32_16X16X32_IU4` K-step. The scale
  lives in an SGPR broadcast or is folded into the epilogue. Optional rotation before rounding.
  FP8 WMMA is a secondary path (K=16) for exact-FP8 codebooks.
- **RDNA3 (gfx11, 7900 XTX):** the same layout with K=16 steps and per-16 or per-32 scales
  (`V_WMMA_I32_16X16X16_IU4`), or int8 IU8 for high-sensitivity tensors. No FP8 path.
- **Decode (M=1, bandwidth-bound):** sub-4-bit trellis/table forms win on bytes even though decode
  costs VALU; unpack to int4 lanes and use the WMMA path at batch, `V_DOT8` at GEMV.
- **Prefill (large M, compute-bound):** 4-bit IU4 WMMA wins; a dual-form tensor (3-bit primary +
  4-bit backup for prefill) is a legitimate use of the backup mechanism.

### 3.4 Measured RDNA4 numbers (2026 sources only)

A 2026-only rescan of the local corpus and repo trees found **no dedicated 2026 arXiv paper on
RDNA4 weight-quantization formats or kernels**: arXiv queries for `RDNA4 WMMA quantization`,
`gfx12` and `gfx1201` return nothing on-topic, and the 2026 matrix-core papers in the corpus are
CDNA/NVIDIA (2602.10262 MI300A, 2609.14845 CDNA models, 2611.09225 / 2611.07496 MI355X,
2608.10103 NVIDIA L4). The usable 2026 RDNA4 evidence is in kernel trees:

| Source (2026) | Measurement |
|---|---|
| `old/repo/radiance/libr4d/isa/README.md` (gfx1201) | `v_wmma_f32_16x16x16_fp8_fp8` = **330 TFLOP/s** at 300 W, 8 clocks/SIMD, 2037 FLOP/CU/clk; `v_wmma_i32_16x16x16_iu8` = **334**; `v_wmma_f32_16x16x16_bf16` = **170** at 16 clocks; one FP8 WMMA = 12.9 VALU slots; LDS = 64 B/clk/CU |
| `old/repo/2x-R9700-RDNA4-GFX1201-sglang-inference-main/benchmarks/radiance-parity/notes/agent-mxfp4.md` | MXFP4->E4M3 decode + FP8 WMMA = **325 TF/s**; BF16 WMMA 160 TF/s; Triton FP8 dot 43 TF/s; WPERM fragment order 1.44x over checkpoint order, bit-identical |
| `old/res10/RDNA4-WMMA-sources-review.md` | INT8 "Double-K" (two K=16 MMAs fused into a logical 16x16x32) = **2048 FLOP/clk/CU = 2x FP16**; integer accumulation is exactly associative, so any K-split is bit-identical |
| R9700 tree patches 128/131/136 | Block-FP8 W8A16 via BF16 WMMA + `v_cvt_pk_f32_fp8`; FP8 attention QK8/PV8 with `GLOBAL_LOAD_TR_B128` (prefill 1.65x); NVFP4 experts decoded to BF16 WMMA because there is no FP4 hardware |

Consequences for the design:

1. On RDNA4, IU8, FP8 and IU4 are the only tensor-core integer/low-precision paths; BF16 WMMA is
   half their rate. FP4 checkpoints must always be decoded.
2. **IU4 K=32 was unmeasured in the corpus; it was measured for this document on 2026-12-17.**
   A register-resident microbenchmark (four independent accumulator chains per warp, 32 warps per
   CU, 5-run minimum, non-zero output witness, both arches built) gives:

   | Card | IU4 K=32 | IU8 K=16 | Ratio |
   |---|---:|---:|---:|
   | RX 9070 XT (gfx1201, 32 CU) | **622.6 TFLOP/s** | 364.5 TFLOP/s | **1.71x** |
   | RX 9060 XT (gfx1200, 16 CU) | **330.8 TFLOP/s** | 171.9 TFLOP/s | **1.92x** |

   So the K=32 IU4 form delivers roughly **1.8x** the FLOP rate of IU8 K=16 on RDNA4 (not the
   naive 2x, likely power/clock limited). Absolute numbers are matrix-core issue rates with no
   memory traffic or dequant, so they are an upper bound for real kernels, not a kernel result.
   The benchmark source is preserved at `plans/prototypes/iu4-wmma-bench/bench.hip`.

3. **Weight-streaming bandwidth saturates for every 4-bit consumer (measured 2026-12-17).**
   The same harness streams a 1 GiB buffer (far larger than Infinity Cache) with 16 B/lane
   grid-stride loads and consumes the bytes either by pure read, by IU4 K=32 WMMA (two WMMA per
   16 B), or by WhiteCrow-style `V_DOT8_I32_IU4` (four dot8 per 16 B):

   | blocks/CU (256 thr) | pure read GB/s | IU4 WMMA GB/s | WhiteCrow dot8 GB/s |
   |---:|---:|---:|---:|
   | 1 | 530.3 | 541.0 | 541.1 |
   | 2 | 633.3 | 632.7 | 632.2 |
   | 4 | 632.1 | 633.2 | 633.3 |
   | 8 | 631.6 | 631.9 | 632.2 |
   | 16 | 634.1 | 634.5 | 634.8 |
   | 32 | 636.0 | 635.9 | 635.7 |

   RX 9070 XT (gfx1201): **>= 2 blocks/CU (512 threads) saturates at ~634 GB/s**, which is ~98% of
   the ~645 GB/s HBM3e peak, and IU4 WMMA matches pure read and WhiteCrow dot8 exactly at every
   occupancy. RX 9060 XT (gfx1200): 316.8 GB/s at 16 blocks/CU against a ~322 GB/s card peak - the
   card, not the instruction, caps it, so 600 GB/s is unreachable there by any format. At
   634 GB/s the IU4 path runs at ~81 TFLOP/s, only 13% of its 622 TFLOP/s compute peak: the
   streaming regime is memory-bound with large headroom. The previously recorded WhiteCrow
   decode figure of 435 GB/s comes from a different in-kernel harness and is not directly
   comparable.

   **Consequence:** for weight streaming, instruction choice between IU4 WMMA and IU4 dot8 does
   not matter - both are bandwidth-saturated. What matters is bits per weight and how many
   weights each byte can serve. The IU4 WMMA advantage belongs to high-arithmetic-intensity work
   (prefill, large M), not decode. Source: `plans/prototypes/iu4-wmma-bench/bench_bw.hip`.

4. **Working-set size decides which memory you measure (2026-12-17).** The same IU4 WMMA
   streaming kernel at 16 blocks/CU:

   | working set | GB/s |
   |---:|---:|
   | 16 MB | 658 |
   | 32 MB | 1054 |
   | 48 MB | **1448** |
   | 64 MB | 1177 |
   | 96 MB | 424 |
   | 128 MB | 548 |
   | 256 MB | 623 |

   The RX 9070 XT has a 64 MB Infinity Cache, so a working set <= ~48 MB runs at **2.3x the
   DRAM ceiling**; at capacity it degrades, just past it thrashes, and by 256 MB it is an
   honest DRAM stream. Every benchmark must state its working set: the WhiteCrow variants
   bench (B ~ 45 MB) reports 1.27-1.69 TB/s at small M for this reason, and those numbers say
   nothing about DRAM. The 1 GiB saturation result above is the DRAM-honest one.

5. **Wave-count cliff: not reproduced on gfx1201.** Radiance reports a 5x latency jump for the
   last 32 waves below a multiple of 2048 on its 64-CU part (`r4d_common.h:349-375`). A
   dedicated probe on the 9070 XT (256-thread blocks, LDS round-trip + dependent FMA, counts
   120-1032, repeated) flipped between ~45 us and ~141 us in ranges that did not track
   workgroup count and moved between process runs - a ~3x bimodal state consistent with
   clock/power gating, not grid geometry. The probe has a 1 KB LDS footprint and a 4-byte
   output, so Infinity Cache cannot explain it either. Verdict: grid padding is a WATCH item
   to re-test on the target part with clock pinning; it is not a validated win here.
   (`plans/prototypes/iu4-wmma-bench/cliff_probe.hip`.)
3. Weight-preserve/register-only relayout ("preshuffle") is measured to matter as much as the
   arithmetic format itself - the preshuffle comment records the win as the layout, not the math.

---

## 4. grim today: what exists and what is broken

### 4.1 The container

Two carriers share the `.grim` extension:

1. **Native** (`grim-format/src/format.rs`): magic `GRIM\x01` (5 bytes, version embedded), then
   `u64 metadata_len`, `u32 num_tensors`, JSON metadata, a tensor registry of
   `GrimTensorEntry { name, shape, base_bitwidth, payload_offset/size, outlier_count/offset,
   kv_* fields }`, then 64-byte-aligned (or wave-segment-aligned) payloads.
2. **GGUF carrier** (`convert_gguf_to_grim`, `convert.rs:99-251`): a normal GGUF v3 file with
   injected `grim.*` metadata, also named `.grim`.

Per-tensor extensions live in the JSON under `grim.ext.entries` (`spec.rs`): block size,
per-row bpw mode, row-scale dtype, two backup layers, SpQR indices/values, act-quant metadata,
WMMA layout hint, and an opaque `layout_descriptor: [u32;4]`.

Sidecar-like mechanisms today: the **GRIMATT EOF trailer** (`"GRIMATT" | u32 count | entries
{kind, offset, size, sha256} | u64 trailer_start`) with kinds `mmproj`, `imatrix`, `mtp`,
`expert_priors`; the external `.grim.train` binary training-state sidecar (`GRIMTRN\x01`);
`backup1`/`backup2` per-tensor residual streams (LoRA bolt-on uses `backup2`); per-tensor KV blobs;
metadata-embedded fields; MTP weights (attachment, `mtp.`-prefixed tensors, or GGUF graft); and
external loop adapters in grim-loops.

### 4.2 Defects found by the audit

| # | Defect | Evidence |
|---|---|---|
| F1 | Only two residual slots; `backup2` already claimed by LoRA | `spec.rs:294-296`, `bolt_on.rs:18-19` |
| F2 | Attachment trailer is single-index and append-only: a second write orphans earlier blobs; duplicate kinds have no policy | `format.rs:1033-1080` |
| F3 | Attachment blobs are unaligned, conflicting with the O_DIRECT mode | `format.rs:907-919` |
| F4 | `rewrite_metadata`, `merge_bolt_on`, `overwrite_tensor_f32` silently drop the trailer | `format.rs:1422-1472`, `bolt_on.rs:345-397,724-759` |
| F5 | SpQR indices/values never persist: `to_json` omits them, `from_json` returns empty | `spec.rs:380-423,523-524` |
| F6 | Per-row bpw table is in-memory only; `bpw_table_offset` is documented but does not exist | `spec.rs:88-90,261-264` |
| F7 | `target_weight_format` never round-trips | `gguf.rs:917,1856`, `weight_format.rs:265-269` |
| F8 | `KvCacheLayout` is dead schema (no callers outside `spec.rs`) | `spec.rs:640-692` |
| F9 | Runtime adapters only target the logits projection; per-layer LoRA is skipped | `grim-server/src/routes/adapters.rs:135-159` |
| F10 | No attachment revision/version field; only SHA-256 integrity | `format.rs:1104-1119` |
| F11 | Format identity is only `base_bitwidth: u8`, resolved by `quant_overrides` scan or a lossy heuristic (`16->F16, 8->Q80, 4->Fp4, 3|2->Q2K`) | `tprov.rs:1217-1407` |
| F12 | The generic packer only packs 2-bit; other widths pass through F32 | `convert.rs:1877-1917` |
| F13 | K-quant geometry requires `last_dim % 256 == 0`, else silent IQ4_NL fallback | `convert.rs:1522-1530` |
| F14 | GGUF tag space mixes upstream, Prism-private and grim-native ids; NVFP4 maps inconsistently (`NutFp4` vs `NvFp4`); Q8K/Q8_0/Q8_1 alias one decoder | `gguf.rs:195-297,2389-2442`, `convert.rs:2629-2632` |
| F15 | Safetensors accepts only F32/BF16/F16/I8/U8/F8_E4M3/E5M2; ONNX import is a stub | `safetensors.rs:190-210`, `onnx.rs:81-116` |
| F16 | A native `.grim` input to `grim convert` is routed to `GgufProvider`, so it cannot be re-oxidized; loading still needs a sibling `.gguf`/`config.json` | `convert.rs:900-902`, `grim-engine/src/model_loader.rs:995-1044` |
| F17 | `docs/data-model.md` does not match the code (header layout, `GrimMetadata`, `TrainState`) | `docs/data-model.md:14-90` |

### 4.3 grim's own 4-bit codecs (WhiteCrow, NutCracker)

- **WhiteCrow** (`grim-quant/src/lib.rs:211-334`, kernel `grim-backend-rocm/src/kernels/dot_gemv.rs:11348-11897`):
  KV/W4A4 affine u4 in 67-byte groups of 128 (64 B codes + bf16 scale + u8 zero). The K side is
  quantized symmetrically (`amax/7`, codes -8..7, round-ties-even), the V side asymmetrically.
  The dot8 kernel uses `__builtin_amdgcn_sudot8` on gfx1200/1201 (native `V_DOT8_I32_IU4`, A
  signed, B unsigned) and a `udot8` decomposition on gfx103x. GEMV variants exist at R=1, 2, 4, 8
  rows. **gfx11 is not enabled**, despite RDNA3 having the IU4 dot8 instruction.
- **NutCracker** (`grim-quant/src/lib.rs:3700-3813`, kernel `grim-backend-rocm/src/kernels/mxfp4_gemm.rs:1085+`):
  9 B per 16 values (4.5 bpw): one scale byte `[exp:6 | sel:2]` plus 8 code bytes. The code is E2M1
  with the zero code replaced by a selector-chosen special value (+/-5.0, +/-2.5), stealing the
  top two scale bits. On ROCm it decodes to float and runs an FMA GEMV; there is no tensor-core
  path because RDNA4 has no FP4 hardware.

---

## 5. Verdict on the current grim format

**Small updates: no. Complete revision: no. The correct answer is a container *revision* (`.grim` v2)
plus a *rearchitecture* of the quantization taxonomy.**

- **Keep (works, tested, cheap):** the magic-plus-JSON-metadata-plus-tensor-directory skeleton; the
  aligned payload region; the provider abstraction (`GgufProvider`, `SafetensorsProvider`,
  `GrimProvider`); the per-tensor extension concept; the MMQ WMMA kernel framework; the GGUF
  interop vocabulary; the bolt-on LoRA machinery; grim-loops' runtime.
- **Revise (container v2):** sidecars move from an append-only EOF trailer into an aligned,
  directory-addressed section that survives rewrites (F2-F4, F10); tensor descriptors become
  self-describing with format+layout ids instead of `base_bitwidth` (F11); the extension table gets
  real persisted fields for per-row bpw tables, codebooks, rotations and backups (F5-F8); one
  carrier, with GGUF as an import/export profile rather than a second `.grim` (F14, F16); fix the
  round-trip bugs and docs (F5-F8, F17).
- **Rearchitect (quant taxonomy):** the 22+ independent GGUF/Prism format tags, each with its own
  kernel arm, become parameterizations of one **GQ form word** (kind x bits x vector dim x trellis
  states x group x scale kind x second level x rotation x layout). Existing GGUF types are
  registered as *compat forms*, so nothing is lost.

This is a revision in the sense that a v2 reader can migrate a v1 file; it is a rearchitecture in
the sense that the quant-scheme layer is replaced, not extended.

---

## 6. The new format: `.grim` v2 with GQ2 weight forms

### 6.1 Design goals

1. One self-describing format family covering 1-8 bits, linear/table/grid/trellis/zero/FP kinds.
2. WMMA-native packing on RDNA3 (K=16) and RDNA4 (K=32), with a linear-K layout for GGUF imports.
3. Two-level scaling that can express MX (E8M0 per 32), NVFP4 (E4M3 per 16 + FP32 tensor),
   K-quant (6-bit scale + min per 32 under a super-scale) and radiance-style per-row F32.
4. Optional rotation recorded per tensor, fused into the load.
5. Persisted mixed bitwidth (per-row table) driven by an RCO/imatrix allocator.
6. Up to three sidecars with stable identities: `mtp`, `lora`, `loop`.
7. Served-rate accounting: the file states the effective bpw the kernel will pay, not just the
   code rate.
8. Lossless migration from v1 and round-trip import/export of GGUF.

### 6.2 Container layout (normative)

All integers little-endian.

#### 6.2.1 Header (128 bytes)

| Off | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `"GRIM"` |
| 4 | 2 | version = 2 |
| 6 | 2 | flags (bit0 = O_DIRECT aligned, bit1 = sidecars present, bit2 = GGUF-export metadata) |
| 8 | 4 | header_size = 128 |
| 12 | 4 | crc32 of bytes 0..123 |
| 16 | 8 | metadata_off |
| 24 | 8 | metadata_len |
| 32 | 8 | tensor_dir_off |
| 40 | 8 | tensor_dir_len |
| 48 | 8 | ext_table_off |
| 56 | 8 | ext_table_len |
| 64 | 8 | sidecar_dir_off |
| 72 | 8 | sidecar_dir_len |
| 80 | 8 | payload_off |
| 88 | 8 | payload_len |
| 96 | 4 | tensor_count |
| 100 | 4 | ext_count |
| 104 | 1 | sidecar_count (0..3) |
| 105 | 1 | align_log2 (7 = 128 B, 8 = 256 B wave segment, 12 = 4 KiB O_DIRECT) |
| 106 | 2 | reserved |
| 108 | 4 | index_off (0 = none; optional footer index) |
| 112 | 16 | content uuid |

The metadata JSON keeps v1's open schema (unknown keys ignored) and carries the same model fields
plus `_gguf_metadata` passthrough for tokenizer/architecture data. It is capped at 100 MB on read.

#### 6.2.2 Tensor descriptor (repeated `tensor_count` times)

```
u16 name_len; u8 name[name_len]
u8  ndim; u32 dim[ndim]
u16 form_id        // GQ family id (table 6.3.1)
u16 layout_id      // layout enum (6.3.4)
u16 flags          // bit0 has_aux, bit1 has_outliers, bit2 has_crc
u16 ext_index      // 0xFFFF = none
u64 payload_off; u64 payload_size
u64 aux_off;     u64 aux_size      // scales, codebooks, bpw table, rotation
u64 outlier_off; u32 outlier_count; u32 crc32
```

Every field is present (no gated tail), so a reader never desyncs - the v1 FMT-15 lesson.

#### 6.2.3 Extension record (fixed 128 bytes, repeated `ext_count` times)

```
u16 version; u16 flags
u32 form_word            // table 6.3.2
u32 codebook_id
u32 rotation_id
u32 group_size
u16 sub_width
u8  scale_dtype          // 0 E8M0, 1 E4M3, 2 F16, 3 U8, 4 F32
u8  level2_kind          // 0 none, 1 per-row F32, 2 per-tensor F32, 3 per-row F16
u64 scale_off;    u64 scale_size
u64 level2_off;   u64 level2_size
u64 codebook_off; u64 codebook_size
u64 bpw_table_off; u32 bpw_table_rows; u32 bpw_table_bits
u32 backup_count; u64 backup_table_off
u64 rotation_off; u32 rotation_size
u32 outlier_encoding
u32 act_quant
u32 served_bpw_x100       // effective bits/weight the kernel will pay, x100
u32 crc32
```

#### 6.2.4 Sidecar directory and sidecar blobs (normative)

`sidecar_count <= 3`, at most one of each kind. Each directory entry is 64 bytes:

```
u8  kind        // 0 empty, 1 mtp, 2 lora, 3 loop, 4-255 reserved
u8  version
u16 flags
u32 inner_magic // "GSMT" | "GSLR" | "GSLP"
u64 offset; u64 size; u64 tensor_count
u8  sha256[32]
```

Sidecar data lives in its own aligned region referenced by the directory - never appended at EOF -
so metadata rewrites and adapter merges preserve it (fixes F2-F4). A sidecar blob is a
self-describing sub-container:

```
"GRIMSIDE" (8) | u16 kind | u16 version | u32 json_len | u32 tensor_count | u32 crc32 | u32 reserved
JSON config (json_len bytes)
TensorDesc[] (same encoding as 6.2.2)
payload (aligned to align_log2)
```

Unknown kinds are preserved byte-for-byte and skipped on load. A validator rejects duplicate kinds
and `sidecar_count > 3`.

### 6.3 GQ2 weight forms

#### 6.3.1 GQ family ids (16-bit, `form_id = kind<<8 | variant`)

| id | Name | Meaning |
|---|---|---|
| 0x0000 | `GQ_F32` | unquantized reference |
| 0x0100 | `GQ8_L` | 8-bit linear, group scale |
| 0x0200 | `GQ6_L` | 6-bit linear |
| 0x0300 | `GQ4_L` | 4-bit linear (default) |
| 0x0301 | `GQ4_C` | 4-bit 16-entry codebook |
| 0x0302 | `GQ4_XFP8` | 4-bit sign-magnitude, exact-FP8 magnitudes + group-code byte + row multiplier |
| 0x0400 | `GQ3_T` | 3-bit trellis (table or procedural) |
| 0x0401 | `GQ3_C` | 3-bit 8-entry codebook |
| 0x0500 | `GQ2_T` | 2-bit trellis |
| 0x0501 | `GQ2_G` | 2-bit 8-dim grid |
| 0x0600 | `GQ_T158` | ternary (BitNet-style) |
| 0x0700 | `GQ_MXFP4` | OCP MXFP4 compat |
| 0x0701 | `GQ_NVFP4` | NVFP4 compat |
| 0x07F0 | `GQ_GGUF_K` | GGUF K-quant compat (sub-format in form_word) |
| 0x07F1 | `GQ_GGUF_IQ` | GGUF I-quant compat |

#### 6.3.2 Form word (32-bit, in the extension)

```
bits  0-3   kind       0 linear, 1 table, 2 grid, 3 trellis, 4 trellis_proc, 5 zero, 6 fp, 7 sparse
bits  4-7   B          code bits (1..8)
bits  8-10  log2 V     vector dimension of a codebook entry (V = 1,2,4,8)
bits 11-14  L          trellis state bits (0..15)
bits 15-18  log2 group elements per scale (4..8 => 16..256)
bits 19-21  scale     0 E8M0, 1 E4M3, 2 F16, 3 U8, 4 F32
bits 22-23  level2    0 none, 1 per-row F32, 2 per-tensor F32, 3 per-row F16
bit  24     affine    1 = additive min/zero-point (K-quant style)
bits 25-27  rotation  0 none, 1 FWHT-128, 2 FWHT-256, 3 learned (id in ext.rotation_id)
bits 28-30  layout    0 linear-K, 1 WMMA 16x16x16 IU8, 2 WMMA 16x16x32 IU4,
                      3 WMMA 16x16x16 IU4, 4 block-interleaved (16x128 lane segments),
                      5 transposed (GLOBAL_LOAD_TR_B128-friendly)
bit  31     signed    1 = two's-complement signed codes
```

#### 6.3.3 Primary form: `GQ4_L` (normative layout)

Per 32 weights along K:

```
byte 0            scale (E8M0 exponent by default; F16 when scale=2)
bytes 1..16       16 B codes = 32 nibbles, K ascending, LSB-first:
                  dword d holds K elements 8d..8d+7; nibble i of dword d = K element 8d+i
= 17 B / 32 weights = 4.25 bpw
```

Optional levels, all recorded in the form word: E4M3 per-16 sub-scale (2 B per block, NVFP4
style), additive min (f16 per 32, K-quant style), per-row F32 second level (4 B per row), rotation
(FWHT-128/256). The layout id selects whether the 16 code bytes are linear-K or already in
WMMA fragment order; `layout=2` places each 32-weight block as one RDNA4 K=32 IU4 K-step, and
`layout=3` as two RDNA3 K=16 steps.

`GQ4_XFP8` generalizes ninfer LQ4: code = sign bit + 3-bit magnitude index, one group-code byte per
32 columns, one F32 row multiplier. Its magnitudes are exact E4M3 values, so on RDNA4 it can feed
FP8 WMMA directly; on RDNA3 it decodes to int8 for IU8 WMMA.

#### 6.3.4 Storage-3-bit / compute-4-bit (`GQ3_T`)

- 8-entry codebook (table or grid) or a bitshift trellis with `L` state bits.
- Codes stored at 3 bpw, group scale per 32 (E4M3 or F16), optional per-row F32.
- Kernel decode: `V_BFE`/`V_PERM`/`V_AND_OR` extract and sign-extend each 3-bit code into a signed
  int4 lane; the block is then one K=32 IU4 WMMA step on RDNA4 (two K=16 on RDNA3).
- Trellis variant: table `2^L` int8 in the aux plane, or procedural decode
  `value = bytesum((state*A + B) & 0x3F3F3F3F) - bias` with `A`, `B` in the extension - the
  radiance-V4 / EXL3 lesson that the codebook can cost zero memory.
- Served rate must be recorded honestly (`served_bpw_x100`): 3 bpw storage + scale overhead, plus
  the VALU unpack cost in the kernel's documented cost model.

`GQ2_T` is the same with 2-bit codes and a 4-entry codebook / L=8-12 trellis.

#### 6.3.5 Layout constraints (normative)

1. Code elements within a dword are ascending in K, LSB-first (ISA-mandated).
2. `layout=2` (RDNA4 IU4) uses 2 VGPRs per K=32 operand; `layout=3` uses K=16.
3. Rows and aux planes are padded to the wave segment (128 B wave32 / 256 B wave64) - never to a
   fragment pitch that would break `ds_read_b128` alignment.
4. Codebooks are at most 2 KiB and LDS-resident; larger tables are not permitted (the ISA has no
   VALU LDS operand, so the kernel stages them).
5. Scale factors are SGPR-broadcast or epilogue-applied; a scale may never require an LDS operand
   in the inner dot loop.
6. Trellis runs are tail-biting and row-major, with the run length stored in the extension.

### 6.4 Mixed bitwidth

`bpw_table_off` points at a per-row table of `bpw_table_bits` each (default 4 bits per row, values
2..8). The descriptor's `form_id` is the *default*; rows with a different value read their own form
from the table. The allocator is grim's existing RCO search (`grim-quant/src/rco.rs`) seeded by
imatrix/Fisher importance (`imatrix.rs`, `compute_fisher_diagonal`). This persists what v1 designed
but never wrote (F6).

### 6.5 Rotation

Per tensor, `rotation_id` names a transform: 0 none, 1 FWHT-128, 2 FWHT-256, or a learned matrix in
`rotation_off/rotation_size`. Conversion applies the rotation before quantization and records the
inverse id; kernels fuse the inverse into the LDS load (ITQ3S measured 2.1% overhead). Rule from the
corpus: rotate weights and KV consistently - rotating one side only is worse than none.

### 6.6 Served-rate accounting

`served_bpw_x100` is mandatory. It counts codes + scales + second level + codebook amortization +
any expansion the kernel performs. The Leech-lattice paper is the cautionary tale: a 4.8-bit index
that expands to 112-bit records served at 4.80 bpw was no better than AWQ. A format that lies about
its served rate will lose benchmarks it should win.

### 6.7 Sidecar specifications

Rules: at most three sidecars, at most one of each kind, each versioned, SHA-256 addressed, and
preserved across rewrites. Unknown kinds are kept opaque.

#### 6.7.1 `mtp` - draft / MTP head (`GSMT`)

```json
{
  "kind": "mtp", "version": 1,
  "drafter": "nextn | block_diffusion | dense_draft",
  "num_layers": 1,
  "grad_isolation": false,
  "nextn_predict_layers": 1,
  "block_size": 8,
  "selector_rank": 0, "selector_top_k": 0,
  "conv_kernel_size": 0, "conv_group_size": 0,
  "rope": {"theta": 10000.0, "scaling": "none"},
  "kv": {"policy": "own"},
  "acceptance": {"policy": "greedy", "max_depth": 4},
  "tensors": ["blk.N.nextn.eh_proj", "blk.N.nextn.enorm", "blk.N.nextn.hnorm",
              "blk.N.nextn.shared_head.head", "blk.N.nextn.shared_head.norm"]
}
```

`drafter` covers the Qwen-style nextn chain, the DFlash2 block-diffusion lattice
(`block_size`, `selector_rank`, `selector_top_k`, conv fields), and the MiniMax-M4-style dense
DSpark draft (`num_layers = 5`, `grad_isolation = true`; arXiv 2612.11484 Section 2.4.3). The
tensors are ordinary GQ forms in the sidecar payload, so an MTP head can itself be 4-bit or 3-bit.

#### 6.7.2 `lora` - adapter (`GSLR`)

```json
{
  "kind": "lora", "version": 1,
  "rank": 16, "alpha": 32,
  "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
  "merge": "runtime | baked",
  "per_layer": {"24": {"rank": 32, "alpha": 64}}
}
```

Tensor names follow `layers.<n>.<target>.{lora_a,lora_b}`. `merge=baked` means the adapter was
folded into the base tensor at conversion time (and then the sidecar records provenance only);
`runtime` means the engine applies it per layer - which today's `grim-server` adapter path cannot
do (F9) and v2 must.

#### 6.7.3 `loop` - layer-loop plan (`GSLP`)

The config is the loopedqwen vocabulary generalized to arbitrary ranges:

```json
{
  "kind": "loop", "version": 1,
  "prelude": [0, 10],
  "core":    [10, 30],
  "coda":    [30, 40],
  "passes": 2, "min_passes": 1, "max_passes": 8, "max_trained_passes": 2,
  "mode": "gated_workspace | anchor_reset | residual_refine",
  "entry_rank": 16, "mixer_rank": 16, "mixer_layers": [10, 15, 20, 25, 29],
  "mixer_source": "workspace",
  "s_hat_mode": "none",
  "pass_lora": {"rank": 16, "alpha": 32, "layers": [10, 11, "…", 29]},
  "coda_lora": {"rank": 16, "layers": [30, "…", 39]},
  "loop_cd": {"omega": 1.0, "ref": "prev_pass", "rms_match": true, "thinking_only": true,
               "outlier_thresh": 0.0},
  "kv": {"virtual_slots": true, "policy": "per_pass",
          "slot_map": "prelude + T*core + coda"},
  "positions": "unchanged",
  "control_t1": false, "anchor_only": false, "clamp_pass_idx": -1
}
```

The user's example - "prompt goes through the first 10 layers, then layers 11-30 twice, then the
final 31-40" - is exactly `prelude=[0,10], core=[10,30], passes=2, coda=[30,40]` (0-based halves).
With `virtual_slots`, the KV slot map is `N_pre + T*N_core + N_coda` (loopedqwen's formula), and a
GatedDeltaNet-style recurrent state gets `ArraysCache(size=2)` per pass. Per-pass LoRA tensors may
be stored in the sidecar payload (`tensor_count > 0`) or referenced from a separate `lora`
sidecar, but the loop sidecar owns the pass-to-slot mapping.

### 6.8 What is novel here (honest accounting)

The individual mechanisms come from existing work. The synthesis that is new for grim:

1. **One form word spanning GGUF/QTIP/radiance/IQ/MX parameterizations, with WMMA-native layouts
   as a first-class axis** - none of the surveyed formats carries storage kind, trellis, scale
   hierarchy, rotation and fragment layout in one descriptor.
2. **Storage-3-bit / compute-4-bit trellis decode feeding the RDNA4 K=32 IU4 WMMA** - EXL3-style
   trellis decode exists but not combined with a native IU4 K=32 compute path.
3. **The served-rate field in the format**, motivated by the Leech-lattice result.
4. **A three-kind sidecar directory inside the model container** (MTP / LoRA / loop) with a
   virtual-KV loop plan - loop adapters and MTP heads are currently external files everywhere.

---

## 7. Conversion pipeline

### 7.1 CLI

```
grim oxidizer --input model.safetensors --output model.grim \
    --profile gq4 | gq3 | gq2 | mixed \
    --imatrix cal.imatrix --rotate fwht256 --gptq \
    --sidecar mtp=mtp.safetensors --sidecar lora=adapter.safetensors \
    --sidecar loop=loop.json

grim oxidizer --input model.gguf --output model.grim [--keep-gguf-types]
grim migrate  --input old.grim --output new.grim
grim inspect  --input model.grim        # prints forms, served bpw, sidecars
grim verify   --input model.grim        # crc + sidecar digests + form totality
```

### 7.2 safetensors -> GQ2

1. Open with `SafetensorsProvider` (extend to I32/U32/F64/I64/U64 and FP8 - F15).
2. Per tensor, decide the form: policy table (`--profile`) or RCO allocation seeded by imatrix.
3. Optional GPTQ/AWQ/GSQ refinement (grim already has `gptq.rs`, `awq.rs`, `gsq.rs`).
4. Apply rotation (FWHT) when requested and record the inverse id.
5. Quantize, pack to the selected layout, compute the scale hierarchy, write descriptor + ext.

### 7.3 GGUF -> GQ2

1. Parse GGUF metadata and dtype per tensor (grim already reads all K/IQ/MXFP4/NVFP4 types).
2. If `--keep-gguf-types`, register the source type as a `GQ_GGUF_K`/`GQ_GGUF_IQ` compat form and
   copy bytes verbatim (lossless round-trip; the kernel arm already exists).
3. Otherwise dequantize to f32 (or transcode codes directly when the target form shares the code
   geometry, e.g. Q4_K -> `GQ4_L` with affine min), then requantize to the requested GQ form.
4. Preserve tokenizer/architecture metadata under `_gguf_metadata`; never re-map ambiguous tags
   silently (Q8K vs Q8_0 vs Q8_1 - F14).
5. A `.grim` input is read through `GrimProvider` v2 (not `GgufProvider`) - F16.

### 7.4 v1 -> v2 migration

Read the v1 native or GGUF carrier, map `base_bitwidth`+`quant_overrides` to a compat form, move
`GRIMATT` attachments into the sidecar directory (`mtp` stays `mtp`; `imatrix`/`mmproj` become
auxiliary blobs referenced from metadata), and carry `grim.ext.entries` into the extension table.
Unknown metadata keys are preserved.

### 7.5 Validation gates

- **Round-trip:** `GQ_GGUF_*` compat forms must reproduce the source bytes bit-exactly; v1->v2->v1
  metadata must preserve every key.
- **Totality:** every `form_id` x `layout_id` pair either decodes or returns a typed error - no
  silent finite-but-wrong decode (the v1 failure mode at `gguf.rs:2447-2457`).
- **Kernel parity:** each GQ form's WMMA output against the reference host dequantizer, with a
  golden oracle vector per form.
- **Mutation proof:** flip one nibble / one scale byte / one sidecar byte and assert the crc or the
  parity gate fails.
- **Boundary:** group sizes 16/32/64/128/256, K not divisible by the group, zero rows, max rows.
- **Served rate:** assert `served_bpw_x100` equals the measured bytes per weight within 1%.

---

## 8. Implementation plan (phased)

| Phase | Work | Gate |
|---|---|---|
| P0 | Container v2 (header, descriptors, extension table, sidecar directory) + v1 reader | v1->v2->v1 round-trip |
| P1 | `GQ4_L` linear + WMMA K=32 layout on RDNA4, K=16 on RDNA3 | kernel parity, served-rate |
| P2 | Scale hierarchy (E8M0/E4M3/F16/F32-row) and rotation | boundary + rotation consistency |
| P3 | GGUF compat forms + oxidizer keep-types path | bit-exact GGUF round-trip |
| P4 | `GQ3_T`/`GQ2_T` trellis decode into int4 lanes | mutation proof, decode-cost model |
| P5 | `GQ4_XFP8` exact-FP8 codebook (FP8 WMMA / int8 fallback) | parity vs LQ4-style reference |
| P6 | Mixed bitwidth table + RCO allocator wiring | per-row form totality |
| P7 | Sidecars: `mtp`, `lora`, `loop` (with virtual KV slots) | duplicate-kind rejection, rewrite preservation |
| P8 | Runtime: per-layer adapter application; loop runner reads sidecar | e2e loop and MTP gates |

### 8.1 Transferable latency / launch-time techniques from radiance and strata

Two scans of `old/repo/radiance` and `old/repo/strata` (2026-12-17) produced the list below.
Only techniques grim does not already have are kept; the win column keeps the source's own
number and its provenance (RDNA measurement vs CUDA/other, claimed vs measured). Most source
numbers are from a 64-CU R9700 or NVIDIA parts, so they are directional until re-measured here
(see 3.4: this card measures the Infinity Cache at <= 48 MB and has a bimodal clock state).

**Launch-time reductions (ranked)**

| # | Technique | Source | Win |
|---|---|---|---|
| L1 | Fuse norm / quant / rope / KV-store / router into the producing kernel's epilogue (radiance `r4d_gemm_iqr.hip:80-132`; strata `ink_hip_strixhalo_decode.hip.h:1941`, `ink_hip_r9700_v2.hip.h:6760`) | both | -144 to -288 launches/step, -0.52 ms/step for 96 single-CTA launches (R9700); ~4.5 us fixed cost per dispatch |
| L2 | Self-resetting completion counter for split-K / MoE reduces (strata `q4_moe.cu:487-496`, `ink_hip_r9700_v2.hip.h:5489`; radiance last-arriver `r4d_gemm_i8a8.hip:413-459`) | both | -48 launches/tok (strata); one launch instead of a reduce at 2.8 us/dispatch (2.3 in a graph), bit-identical ascending-z |
| L3 | Graph keyed on every shape flag, segmented per layer, pre-instantiated at warmup (strata `hy4_graph.hip.h:1184-1221`, `:1739-1743`) | strata | ~2,200 launches -> 1-3 graph launches; but `hipGraphInstantiate` stalls 80-150 ms on a 42-layer MoE graph, so capture must be in warmup |
| L4 | Batch independent linears into one launch: up to 5 slices (radiance `r4d_gemm_i8a8.hip:663-687`), gate+up sharing one activation decode (strata `rdna_mmvq.cu:87-96`) | both | one launch per small linear at decode |
| L5 | Aux FP32 rows placed first in the same grid (strata `ink_hip_r9700_v2.hip.h:293-346`) | strata | free: wave 1 hides them |
| L6 | Launch-path hygiene: no allocation on the launch path, params-array marshalling, priced `hipGetLastError`, fewer instantiations (radiance `r4d_emit.h:1-69`, `isa/launchreg.hip:1-12`) | radiance | AQL packet ~6 ns vs `hipLaunchKernel` 0.5-1.3 us; engine launch ~2x in-binary |
| L7 | Pin the grid to clean wave counts (radiance `r4d_common.h:349-375`) | radiance | reported 5x at 253-256 wg on a 64-CU part - **NOT reproduced here** (3.4 item 5); WATCH |

**Decode-latency reductions (ranked)**

| # | Technique | Source | Win |
|---|---|---|---|
| D1 | Register-direct weight fragments: drop the LDS tile and its barrier in the decode/verify WMMA path (strata `q4_moe_i8_direct.inc:1-10,493-510`; radiance `r4d_gemm_mxfp4a8_gemv.hip:6-33`) | both | LDS tile was ~6% of IU8 peak on R9700; register-only relayout median -10.3% over 192 cells |
| D2 | Multi-row / multi-token reuse of one decoded weight (radiance NT=2..4 `r4d_gemm_iqr.hip:1000-1026`; strata `rdna_mmvq.cu:84-134`, `q4_moe.cu:252-320`) | both | 35-45% at 32-64 tokens (radiance); our own rows_r2/r4 agree at M=2..4 (2.00x / 1.73x) |
| D3 | Probe `wmma_i32_16x16x32_iu8` with `__has_builtin`, not arch macros (strata `ink_hip_common.hip.h:320`) | strata | claimed 2x K per issue - **conflicts with the ISA** (no dense K=32 IU8 WMMA; likely a Double-K wrapper) - probe before use |
| D4 | LDS pitches 72/80/136/264 (+8 elements) for 16-byte vector reads (strata `q4_moe_i8_dev.inc:12`, `skwmma.hip.h:176`; radiance `kTrPitch=136`) | both | bank-conflict-free `ds_read_b128`; grim already measured 6.5x without padding |
| D5 | LDS-scoped barriers: `fence(local) + s_wait_dscnt + s_barrier` instead of `__syncthreads` (strata `hip_unsloth_wmma.hpp:78-94`; radiance `r4d_common.h:282-290`) | both | +1% (radiance prefill) plus no L0/L1 invalidation; gfx12 has the signal/wait pair |
| D6 | Register-prefetch ring, exactly one tile ahead (strata `skwmma.hip.h:284-285`; radiance `r4d_gemm_8a8_prefill.h:54-63`) | both | two tiles ahead: 240 VGPRs, spills, 25-38% slower; unconditional prefetch +1% |
| D7 | Compile-time occupancy pinning `__launch_bounds__` + waves/SIMD | radiance `r4d_common.h:35-39` | WMMA rate 94% at 4 waves, 96% at 6, 98% at 12; prevents toolchain drift |
| D8 | Grid raster grouping (kGroupM) for prefill | radiance `r4d_gemm_8a8_prefill.h:132-145` | +1-3% |
| D9 | Bias-fold: seed int32 accumulator so its bits read as f32, one FMA applies the scale (radiance `r4d_gemm_8a8_prefill.h:64-83`) | radiance | +4-5% in prefill ablation; residual under bf16 rounding |
| D10 | Split-K sizing tied to wave targets, split count fixed (batch-invariant) so verify sums in decode order (radiance `r4d_gemm_i8a8.hip:59-74`; strata `mla_attn.hip.h:126-127`) | both | IQR 8-token down 74 -> 54/56/66 us; keeps speculative verify bit-comparable |
| D11 | Tile-major scale plane `[N/16][K/128][16]` so a lane's scale reads are one `uint4` (radiance `rad_gpu_iqr.h:49-56`) | radiance | avoids per-row gathers; relevant to GQ2 scale layout |
| D12 | Two-term int8 activation slices (strata `q4_moe_i8_dev.inc:6-9,467-471`) | strata | ~15-bit accuracy for exactly two int8 MMAs; 1-term is the 2x speed mode |
| D13 | Non-temporal weight loads, per shape with a byte threshold (both) | both | mixed: ViT -25..-50%, logits head 2x slower, attention K no change - A/B per shape only |
| D14 | DPP wave reductions (strata `rdna_mmvq.cu:55-64`) | strata | 5 instructions for a 32-lane sum; grim's 2026-12-14 GEMV test found no win for reductions after a long k loop - keep for reduction-heavy kernels |
| D15 | Clamped loads + counted `s_wait_loadcnt`, never predicated loads in WMMA loops (radiance `r4d_gemm_mxfp4a8_tiled.hip:43-47`) | radiance | keeps the pipeline across the tail |

**Not portable / do not chase**

- PDL (programmatic dependent launch): a no-op on HIP (strata `pdl.hpp:53`).
- Chained AQL launches that drop the packet barrier (radiance: the largest single launch win, 1.3 ms of a
  14 ms step) need radiance's own command processor; grim's realistic route to the same effect is L1 fusion.
- `cp.async` double buffering: `Stage::kStages = 1` on HIP (strata `ling32_dev.cuh:199-239`); use register prefetch.
- Wave specialization: the only numbers are CUDA (CMP 170HX); no RDNA evidence.
- Direct-to-LDS global loads: unavailable on gfx1201 (radiance `libr4d/README.md:276-277`).
- Persistent / cooperative kernels: radiance has none; the kernel boundary is its grid barrier.

---

## 9. Open questions and unverified items

- MiniMax-M4's FP4 policy deliberately omits the Hadamard transform at 2.74T scale (Section 2.4.2)
  while the local corpus (ITQ3S, AdaHOP) argues rotation is essential at small scale; grim should
  make rotation a per-tensor field (6.5) and decide by measurement, not globally.
- EXL3's trellis state count and block size: UNVERIFIED locally (only the zinc blog post and paper
  notes exist).
- TurboQuant bit layout: only a spec (`TURBOQUANT_SPEC.md`), no implementation; the rotation +
  lookup-free scalar decode idea is what transfers.
- Whether the R9700's LQ4 group-code byte can be reproduced losslessly as a GQ4_XFP8 extension:
  needs a prototype against the LQ4 codec.
- ~~RDNA4 IU4 K=32 throughput relative to IU8 K=16~~ - **resolved 2026-12-17**: 1.71x on gfx1201 and
  1.92x on gfx1200 (622.6 vs 364.5 TFLOP/s; 330.8 vs 171.9). Still open: IU4 vs **FP8** K=16, and
  the same ratio inside a real kernel with staging.
- SWMMAC sparse forms: 2:4 structured sparsity is A-only and not drop-in for dense weights; a
  sparse GQ form is future work.

---

## 10. References

**Local (grim)**
- `docs/amd-isa-review-2026-12-13.md`; `old/amd-isa/rdna{1,2,3,4}-*instruction-set-architecture*.pdf`
- `crates/grim-format/src/{format,spec,bolt_on,convert,gguf,safetensors,tprov,train,graft_mtp}.rs`
- `crates/grim-quant/src/{gsq,rco,iq3xxs_quant,spqr,tqk_trellis,tree_pie,citycrow,grey_raven}.rs`
- `crates/grim-loops/src/{runner,config,loader}.rs`
- `old/repo/radiance/docs/IQR.md`, `kernelcommon/rad_gpu_iqr.h`, `libr4d/r4d_iqr_dec.h`
- `old/repo/ninfer-amd-r9700-master/docs/maintainer/tensor-formats.md`,
  `src/ops/r9700/linear/lq4_linear.{h,hip}`, `tools/convert/qwen3_8_27b_r9700/lq4_codec.py`
- `old/repo/strata/engine/src/q4lite/q4_codec.hpp`, `engine/include/strata/quant/sk_codecs.hpp`,
  `engine/src/q4lite/q4_moe_i8_dev.inc`,
  `engine/src/inkling2/hip/ink_hip_strixhalo_prefill.hip.h`, `tools/squant/codecs.py`
- `old/repo/radiance/libr4d/isa/README.md`, `libr4d/r4d_gemm_w4a8_prefill.hip`
- `old/repo/2x-R9700-RDNA4-GFX1201-sglang-inference-main/benchmarks/radiance-parity/notes/`
  (`agent-mxfp4.md`, `agent-gemm.md`), `patches/{128,131,136}-*`
- `old/res10/RDNA4-WMMA-sources-review.md`
- `crates/grim-quant/src/lib.rs` (WhiteCrow 211-334, NutCracker 3700-3813),
  `crates/grim-backend-rocm/src/kernels/dot_gemv.rs` (11348-11897),
  `crates/grim-backend-rocm/src/kernels/mxfp4_gemm.rs` (1085+)
- `old/repo/llama.cpp-master/ggml/src/ggml-common.h`, `ggml-quants.c`, `ggml-cuda/mmq*.cuh`
- `old/repo/DFlash2_Qwen3.8_3.6_27B_LlamaCPP-main/README.md`, `common/speculative.cpp`,
  `src/models/dflash.cpp`
- `old/repo/loopedqwen-main/looped_qwen38.py`, `release/HUGGINGFACE_MODEL_CARD.md`
- `old/repo/GSQ-main/README.md`
- `old/repo/zinc-feature-rocm/docs/TURBOQUANT_SPEC.md`,
  `site/src/content/posts/2026-05-17-exl3-trellis-quantization-no-path-to-rdna4-yet.md`

**Papers (arXiv)**
- QTIP 2406.11235; QuIP# 2402.04396; AQLM 2401.06118; VPTQ 2409.17066; HQQ (mobiusml/hqq)
- QuaRot 2404.00456; SpinQuant 2405.16406; BitNet b1.58 2402.17764; BitNet a4.8 2411.04965
- TurboQuant 2504.19874; NVFP4 2509.25149; GSQ 2604.18556; LoopCD 2610.02185
- MiniMax-M4 2612.11484; MiniMax Sparse Attention 2 (MSA2) 2612.07395
- From the local corpus (IDs as recorded there): XOR-Trellis 2610.00432; Tetra 2609.35465;
  Unfolding the Leech Lattice 2609.02652; SPHQuant 2609.24875; BiSCo-LLM 2607.08643;
  XFP 2605.14844; CodeGEMM 2512.17970; VQ-LLM 2503.02236; ELUTQ/HLQ 2510.19482;
  InnerQ 2602.23200; Minima-KV 2608.23834; Low-Bit GDN 2610.39931; Why GDN Survives 4-Bit
  2609.04098; EntMTP 2606.27550; AngelSpec 2607.25852; UBTree 2609.39972; CAST 2610.00321;
  HLA 2610.07940; ITQ3S 2603.27914; AdaHOP 2604.02525; Integer-Exact Microscaling 2611.00486;
  M2XFP 2601.19213; RaZeR 2501.04052; Disaggregated Quantization 2609.26333; BITCOS 2609.16338;
  BitPrefill 2611.26657; FPE2M2 2025.findings-acl.943; Scaled Outer Product 2605.14929;
  RooflineBench 2602.11506; GGUF throughput prediction 2609.14864.

**Web**
- OCP Microscaling Formats (MX) v1.0; microsoft/microxcaling; amd/Quark
- turboderp-org/exllamav2, exllamav3; unsloth.ai dynamic-GGUF docs; ggml-org/llama.cpp docs
- ROCm precision support; hipBLASLt data-type support
