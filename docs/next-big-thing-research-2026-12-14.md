# Next big thing: research synthesis for grim on ROCm/RDNA4 (2026-12-14)

Question: what is the next structural discovery that makes grim the fastest inference engine
for ROCm/RDNA, mining radiance, strata, basalt, the wider web, and arXiv?
Method: six parallel reviewers - radiance AQL device layer, radiance beyond AQL, strata, basalt,
HSA/AMD command-submission web research, frontier paper scan. Everything below is attributed to
a source; nothing is measured on grim hardware yet. Concepts are adapted here as contracts to
test in grim, never copied code.

## What the three engines actually do

- **radiance** - C++ engine, HSA-native. Each stream is a directly-written AQL queue (4096
  packets) with a kernel-argument ring in BAR-writable VRAM; copies run on user-mode SDMA rings
  opened via KFD ioctl; decode passes are *recorded* as packet tapes and replayed with a
  state-complete key plus audit-against-fresh-issue every 1024 plays. Measured host cost: ~6 ns
  per packet write vs 0.5-1.3 us hipLaunchKernel; dependent-chain dispatch 2.1 us with acquire;
  SDMA lane 28.7 GB/s vs HIP copy 22 GB/s (HIP copy slows concurrent kernels 8%); coarse system
  memory 27 GB/s vs 15 fine-grained on gfx1201 (`old/repo/radiance/core/device/aql.cpp:4-8,
  1257-1327, 3355-3374`; `spec.md:519-522`).
- **strata** - C++/HIP engine with an explicit AMD-first performance agenda: hardware queue
  priming, routing-aware expert copy streams, CPU-shared prefill, GPU QSA indexer with exact
  radix-select top-k, int8-KV WMMA attention, exchange-buffer rotation (`old/repo/strata/engine/src/...`).
- **basalt** - CUDA/Blackwell C++ engine whose wins are policy, not kernels: one unified VRAM
  budget where expert copies and KV cells lend each other room, executed by a persistent
  device-side MoE kernel; per-batch-composition graphs that replay at any position;
  segment-aware bitwise-invariant decode attention (`old/repo/basalt-main/...`).

## The convergent discovery

Three independent lines - the local engines, the HSA submission research, and the 2025-26 paper
scan - converge on the same answer:

> **Stop executing a step as many small kernels chained by the runtime. Execute it as a few
> persistent megakernels that schedule their own work on-device from event counters, keep the
> hottest weights on chip, and let the host ring one doorbell.**

Evidence that this is where the frontier is moving:

- Hazy Research Megakernels (blog+repo, 2025-05-27): one kernel per Llama-1B forward, paged
  shared memory, global-memory dependency counters, ~2.5x vLLM on H100.
- Event Tensor (arXiv:2604.13327, 2026-04): compiler abstraction lowering tiled-task
  dependencies to persistent kernels with static and dynamic schedules - the part that matters
  because it survives shape and *data-dependent* dynamism (paged KV, continuous batching, MTP
  widths), which graph capture cannot express.
- Ada-MK (arXiv:2605.11581): hoists every runtime decision of a decode megakernel to compile
  time via MLIR DAG search; deployed in TensorRT-LLM, +23.6% on L20.
- AutoMegaKernel (arXiv:2606.09682): W8A16 persistent kernel beats CUDA-graphed cuBLAS bf16 at
  batch-1 decode on RTX 5090 by 1.19-1.23x, with a statically checked schedule IR (deadlock/race).
- MonoMoE (arXiv:2609.04244): weight-major fused MoE decode megakernel, 1.54x over vLLM grouped
  GEMM, up to 18.7% lower TPOT on H200.
- Weights That Stay (arXiv:2611.00506): keep vocabulary-projection shards on chip across the
  serial draft walk, +12.3% throughput.
- cuDNN linear attention (arXiv:2611.36424): one persistent pass for Mamba-2/GDN/GDP/KDA/GDN-2,
  split-dv when B*H is small - exactly the 1-3 GPU regime; up to 7.1x over Triton on GB200.
- Local: basalt's persistent MoE tail with device-side ring/doorbell; strata's persistent GDN
  megakernel (phase counters, dynamic work scheduler, occupancy-derived grid); radiance's
  AQL-level control, which is the substrate that makes this expressible outside HIP's launch
  boundaries; grim already ships `scythe_persistent`, `moe_mega_kernel`, `gla_mega_kernel` and
  a device task ring (`task_graph_exec.rs`).

RDNA4 adaptation (why the datacenter form does not transfer verbatim): gfx12 has **no TMA, no
clusters, no async global-to-LDS** - LLVM 23 rejects `global_load_lds_dword` for gfx1200 - so
the pipeline stage is explicit VGPR staging plus LDS double-buffering; wave32; 1536 VGPR/SIMD;
WMMA 16x16x16 only, no MFMA. Cooperative launch is supported and the persistent grid must be
sized from real occupancy, not paper grids.

## The three bets, ranked

### Bet 1 (primary): event-scheduled persistent decode runtime
- **Idea**: one persistent grid per decode step (or per graph segment) that walks layers from
  an on-device work descriptor; inter-stage dependencies become atomic counters/flags instead
  of kernel boundaries; hot weight shards (lm_head/MTP vocab, shared expert, active KV slices)
  stay resident in LDS/registers across their uses; the host submits one packet.
- **Evidence**: the megakernel line above (blog + 5 arXiv papers), basalt persistent MoE,
  strata GDN megakernel, radiance AQL.
- **grim landing site**: `grim-backend-rocm/src/kernels/scythe_persistent.rs`,
  `moe_mega_kernel.rs`, `gla_mega_kernel.rs`, `task_graph_exec.rs`, plus graph capture as fallback.
- **Proof gate**: decode tok/s and inter-kernel gap count on gfx1200 for a 27B Q4_K at ctx 4k,
  megakernel vs current HIP graph; bitwise output parity; report occupancy-derived grid and
  "% serialized nodes eliminated".

### Bet 2: one unified VRAM budget, device-driven, with route-aware SDMA
- **Idea**: experts and KV cells lend each other room under one budget; decayed heat ranking
  with shadow/quarantine slots; a route-aware bounded-depth prefetch lane on SDMA; hot-KV
  working set resolved by the attention selector.
- **Evidence**: basalt (2.6x on a small card; 400K-context decode; elastic array), radiance
  heat planner (`core/place/heat.h:24-90`), strata route-aware stream (23% fewer experts
  streamed at 2K), HiSparse (up to 4.7x peak gen throughput), radiance SDMA measurement
  (28.7 vs 22.0 GB/s, 8% kernel slowdown avoided).
- **grim landing site**: `grim-memory/src/moe_budget.rs` (planner-only today),
  `elastic_slab.rs`, `expert_prefetch_stream.rs` (gated off, not route-aware), `grim-kvtransport`.
- **Proof gate**: decoded tok/s at fixed HBM budget on a Q4_K MoE model; bytes streamed per
  token; zero output change.

### Bet 3: GPU-side sparse-attention indexer with exact top-k
- **Idea**: pooled low-dim indexer keys -> block scores -> exact weighted radix-select top-k on
  GPU -> attention runs only over selected paged-KV cells; hot working set stays in a bounded
  per-layer cache.
- **Evidence**: strata QSA indexer+select (selection 22.0 -> 0.93 ms at 524K; 500K prompt +34%
  tok/s on gfx1201), HiSparse (bounded hot set + fused RESOLVE kernel), Treecode attention
  (arXiv:2612.18616, far-field corrections at 8-10% KV bytes, graph-safe).
- **grim landing site**: `grim-nn/src/sparse_attention.rs` (host-side today),
  `grim-backend-rocm/src/device/attention`, `grim-memory` (hot set).
- **Proof gate**: selection ms and decode tok/s at 32K/128K/262K vs full attention with the
  same KV budget; exactness of top-k vs reference selector.

## Cheap wins confirmed on RDNA4 (days, not weeks)

1. **Hardware queue priming** - create the two hot queues in a fixed order before any other
   thread exists so MES places compute and staging on different pipes; strata claims 13% on
   gfx1200/1201 (1,980 vs 2,290 tok/s at 4K), 0/32 slow starts primed vs 10/32 unprimed. Grim
   creates streams ad hoc (`device/roc_device.rs`, `handles.rs:245`).
2. **`MADV_SEQUENTIAL` on mapped weight/expert files** - one call at map time in
   `grim-format/src/mmap_drop.rs`; strata measured cold-cache turns 65/76 s -> 23-28 s.
3. **Graph node priority** - `hipGraphInstantiateFlagUseNodePriority` exists in HIP; grim
   instantiates with no flags (`graph_capture.rs:327`); strata claims +1.8% bit-exact on CUDA,
   AMD caller guarded off - prototype and measure.
4. **Hazard-marked overlap inside the decode graph** - operand roles are known at capture, so
   independent kernels can be emitted as parallel branches instead of one serial chain
   (radiance drops the barrier bit per packet from range analysis).
5. **Audit-on-replay** - every N replays, re-issue eagerly into a scratch capture and compare
   kernel sequence, grid/block and full argument bytes; fail on first difference (radiance
   does this every 1024th play; grim's key is shape plus three pointers,
   `decode_graph_buffers.rs:8-10`).

## Prefill-side transfers (from strata, with its own RDNA4 numbers where given)

- **CPU-shared prefill**: `MoeHybridExecutor` exists in grim but is never driven from
  `moe_prefill_pipeline.rs`; strata 4K prompt 4,273 -> 2,077 ms on RTX 5090 (auto-armed on gfx12).
- **int8-KV WMMA prompt attention**: grim's `wmma_i8_gemm.rs` is an unwired probe; strata claims
  +31% at 8.8K prompt on RDNA4 with int8 KV.
- **KV prefetch on a side stream during prefill**: grim has tiered KV but no prefetch stream
  (strata 5.3% at 131K, never parity-tested).
- **Exchange-buffer rotation** instead of host memcpy on expert swap (strata ~+15% decode,
  23/23 turns faster, +1.4 GiB pinned RAM): `grim-memory/src/moe_budget.rs:221`.

## Frontier extras worth tracking (not yet ranked into bets)

- FOSCAR (arXiv:2611.09722): affine-folding for INT2/INT4 KV to cut ALU issue pressure - fits
  gfx12 WMMA int8/iu4 and grim's KV quant.
- Draft-tree throughput oracle (arXiv:2612.18604): pick verify topologies by measured loop time,
  not acceptance; one frozen topology keeps 91.7% of oracle. Pairs with the earlier
  MTP verify-pack synthesis.
- GC-MoE on SM120 (arXiv:2611.16219): consumer-Blackwell template of warp-level MMA with
  register-resident low-bit weights - structurally the closest analog to RDNA4's constraints.
- Segmented bitwise-invariant decode attention (basalt `gqa_attn.cu:40,64,200`): batching can
  change shape without changing a row's bits - the property that makes MTP widths safe to vary.

## What not to pursue

- **Direct amdgpu USERQ from Rust** (libdrm, IP-specific MQD): new UAPI, no kernel fences, hang
  recovery is full-GPU reset - high risk for marginal control over ROCr.
- **PDL / griddepcontrol chaining** (basalt): no ROCm equivalent on RDNA4; only the overlap
  intent transfers, and the task ring already does that.
- **HW/SW chip co-design** (CHEETAH/UNICO): fixed RDNA4 silicon.
- **AQL tape as a raw dispatch-speed play**: graphs already amortize host launch; the tape's
  value is the control it buys (overlap, SDMA lanes, patch + audit), which Bets 1-2 absorb.

## Evidence status

- Local-repo mechanisms: read from source by reviewers; file:line cites are first-pass and must
  be re-confirmed before editing.
- Paper claims: arXiv results on NVIDIA hardware unless stated; strata's gfx12 numbers are its
  own claims in its docs, not reproduced here.
- Nothing in this document was measured on grim. Each bet carries its proof gate above.

---

# Second wave: 30-study scan (2026-12-14)

Method: six themed batches (A megakernels, B AMD/RDNA systems, C spec decoding, D KV/long
context, E MoE/tiering, F quant kernels), each searching the arXiv API (2025-26) and reviewing
5 studies, deduped against the nes corpus and the first wave. Bibliography at the end.

## What changed in the thesis

- **"One megakernel" is refuted by the literature.** 2610.35336 found the best design was
  always 2-4 megakernel regions or fully conventional, never a monolith; 2611.00495 shows CTA
  residency can *mislead* (runtime ordering costs can outweigh prefetch). The bet survives as
  **planned persistent regions with a dependency-counter protocol**, and it must be A/B'd
  ring-vs-eager per step before the ring grows.
- **Residency policy is the dominant theme** in 4 of 6 batches: what stays on chip
  (APRO-MoE, Rimuru, Weights That Stay), what occupies hot VRAM/pages (PRO-KV, FlashOffloading,
  HiSparse), and who owns the unified pool.
- **Exactness is an enabler, not just a gate.** Integer-exact weight formats (2611.00486),
  lossless KV pages (2611.40469), and bitwise-invariant attention order (basalt; SamePath
  2612.11575) let batching, width and placement change freely without re-validating numerics.
- **Budget laws beat heuristics** for spec decode: accepted length ~ log B / C_T(q) for a
  B-node tree (2612.04869); acceptance curves predict the ON/OFF *action* but not the *gain*
  (2612.18125) - never quote a forecast, only an action.

## Top 10 for grim, ranked (inferred; none measured here)

1. **PRO-KV pre-RoPE mean subtraction** (2612.19709) - ADOPT - `grim-kvquant`; one mean per
   request, exact restore; restores int4 KV quality where TurboQuant/q4_0 collapse.
2. **Budget-law width/tree allocation** (2612.04869) - ADOPT - `verify_width.rs`,
   `draft_tree.rs`; pool draft cross-entropy on target text, size trees from log B / C_T(q).
3. **APRO-MoE residency policy** (2612.16084) - ADOPT (policy half) - `moe_budget.rs`,
   `expert_offload.rs`; executable low-precision base resident, high bits SSD-backed refinement.
4. **CU-split concurrent P/D** (2601.11822) - PROTOTYPE - `cu_mask.rs`, `grim-scheduler`,
   `grim-disagg`; up to 4.1x unconstrained, 32x+ under SLO on AMD Instinct.
5. **Per-arch block-size / KV-offload policy** (2603.10031) - ADOPT as config - MLA needs
   block size 1 and cannot offload; GQA benefits from both - `layer_groups.rs`.
6. **ForgeMegakernel dependency counters** (2609.12379) - PROTOTYPE - `scythe_task_descriptors.rs`,
   `task_ring.rs`; per-edge counters replace grid barriers and status-word polling.
7. **Fleet chiplet-L2 weight tiling** (2604.15379) - PROTOTYPE - `scythe_persistent.rs`; L2 hit
   12->54%, HBM traffic -37%, 1.3-1.5x decode on MI350.
8. **Rimuru unified page pool** (2610.40305) - PROTOTYPE - `elastic_slab.rs`,
   `moe_mega_kernel.rs`; one pool for KV and experts with a page-table-aware fused kernel.
9. **Integer-Exact Microscaling** (2611.00486) - PROTOTYPE - `wmma_i8_gemm.rs`, `q4k_gemm.rs`
   epilogue; exact INT8 accumulation gives a free bit-identity gate.
10. **DMTP MTP-seeded block drafting** (2611.37561) - PROTOTYPE - `native_mtp.rs`,
    `draft_backbone.rs`; +10.7-28.3% accepted length over DFlash.

## Adopt-class disciplines (cheap, process-level)

- Acceptance-curve audit (2612.18125): require action agreement before trusting any gain forecast.
- Residency A/B (2611.00495): audit ring vs eager per step, at equal batch, with a win-rate.
- SamePath determinism tiers (2612.11575): deterministic reduction order as a feature, with its
  measured tok/s cost (~60-81% of default within a family).

## Full verdicts (30)

**A - megakernels / persistent / device scheduling**
- [2611.00495] Understanding GPU Megakernels: Why Residency Can Mislead - ADOPT methodology - ring vs eager per step; PDL overlap beat persistence in TK on H100.
- [2610.35336] One Megakernel is Not Enough - PROTOTYPE - boundary planner over `TaskGraph`; best covers were 2-4 regions.
- [2609.12379] ForgeMegakernel - PROTOTYPE - per-edge dependency counters; 1.21x geomean over SGLang.
- [2604.07609] Blink - WATCH - CPU-free serving via SmartNIC; only the device-side scheduler half is portable.
- [2606.23521] Concordia - WATCH - persistent-kernel checkpointing; already cited by grim's descriptor ring.

**B - AMD / RDNA / ROCm systems**
- [2609.15627] DeepSeek-V4-Flash on gfx90a - PROTOTYPE - correctness-first bring-up, peer-read all-reduce, HIP graph exec.
- [2604.15379] Fleet - PROTOTYPE - chiplet-L2 task tiling on a persistent kernel.
- [2601.11822] RAPID-Serve - PROTOTYPE - CU-split concurrent P/D via `hipExtStreamCreateWithCUMask`.
- [2612.11575] SamePath - PROTOTYPE - cross-vendor bit-identity tiers; cost measured.
- [2603.10031] Architecture-Aware LLM Inference on AMD Instinct - ADOPT config - per-arch block size and offload policy.

**C - speculative decoding / MTP**
- [2610.38331] Multi-Token Prediction Done Right (Soft-MTP) - WATCH - training-side loss fix.
- [2611.37561] DMTP - PROTOTYPE - MTP first token seeds a block drafter.
- [2612.04869] The Budget Decides the Drafter - ADOPT - log B / C_T(q) budget law.
- [2611.38572] AdaTree - PROTOTYPE - 2D (size, depth) controller; rate axis collapses at batch 1.
- [2612.18125] Auditing Acceptance-Curve Transfer - ADOPT discipline - action yes, gain no.

**D - KV cache / long context**
- [2612.19709] PRO-KV - ADOPT - pre-RoPE key-mean removal.
- [2612.02036] SealKV - PROTOTYPE - trellis-coded sealed blocks.
- [2611.40469] KVSeal - PROTOTYPE - lossless BF16-exponent page coding.
- [2611.07542] FlashOffloading - PROTOTYPE - host-resident KV + hot cache + reverse sparse index.
- [2612.12029] TileKV (on-CPU serving) - WATCH - read-amplification accounting only.

**E - MoE / memory tiering**
- [2612.16084] APRO-MoE - ADOPT policy - resident low-precision base + refined high bits.
- [2612.16088] Alcor - PROTOTYPE - divert overloaded expert branches to CPU MLPs.
- [2610.40305] Rimuru - PROTOTYPE - one page pool for KV + experts.
- [2612.16928] Dual-Column TP - PROTOTYPE - output-dim sharding for full-K MoE GEMMs.
- [2611.10219] AdaOffload - WATCH - adaptive offload-fraction controller only.

**F - quantized decode / GEMM kernels**
- [2611.00486] Integer-Exact Microscaling - PROTOTYPE - exact INT8 4-bit weight format.
- [2606.11357] TileFuse - PROTOTYPE - fused unpack+dequant+GEMM layout/dataflow.
- [2512.17970] CodeGEMM - PROTOTYPE - codebook Psumbook partial-sum gather.
- [2609.02652] Leech Lattice decoding - WATCH format / PROTOTYPE layout method.
- [2605.13915] Multi-Scale Dequant - PROTOTYPE - activation decomposition onto INT8 GEMM.

## Bibliography

Megakernels & scheduling: arXiv:2611.00495, 2610.35336, 2609.12379, 2604.07609, 2606.23521.
AMD/RDNA systems: arXiv:2609.15627, 2604.15379, 2601.11822, 2612.11575, 2603.10031.
Speculative decoding: arXiv:2610.38331, 2611.37561, 2612.04869, 2611.38572, 2612.18125.
KV cache & long context: arXiv:2612.19709, 2612.02036, 2611.40469, 2611.07542, 2612.12029.
MoE & memory tiering: arXiv:2612.16084, 2612.16088, 2610.40305, 2612.16928, 2611.10219.
Quant kernels: arXiv:2611.00486, 2606.11357, 2512.17970, 2609.02652, 2605.13915.
First wave: arXiv:2604.13327, 2609.04244, 2611.00506, 2606.09682, 2611.36424, 2612.18616,
2605.11581, 2611.09722, 2612.18604, 2611.16219, 2609.14845, 2612.13120, 2612.17856.

---

# Third wave: engines, AQL/SDMA, heat planners, DeepSeek/MiniMax (2026-12-14)

Eight reviewers: DeepSeek studies (5), MiniMax-M4 + drafting (5), tandem.cpp, avalon,
project-maya, an engine sweep (10 repos), an AQL/SDMA packet-level deep dive, and a heat-planner
policy study. Same rules: paper/engine claims are attributed, nothing measured on grim here.

## The AQL tape, now at packet level

From `old/repo/radiance/core/device/aql.cpp` (queues ~2122-2301, dispatch ~1574-1659, barrier
~1543-1572, publish ~1268-1327, SDMA ~3355-3973, tape ~1329-1823):

- A step is 64-byte dispatch packets in a 4096-packet ring plus a 1 KiB-slot kernarg ring in
  BAR VRAM. A barrier-AND packet exists only for event/ride/SDMA handshakes.
- The tape stores full packets (header zeroed) with argument blocks placed once in VRAM.
  Replay copies bytes 4..63 and release-stores only the 4-byte header; chained records rewrite
  32 chain bytes; every 1024th play is diff-audited against a fresh issue.
- The SDMA lane is a 1 MiB GTT ring opened by KFD ioctl (engine 0 copy, engine 1 prefetch),
  driven by COPY/FENCE/POLL_REGMEM dwords; completion goes compute barrier -> engine poll ->
  FENCE -> system-acquire barrier. It beats HIP copy (28.7 vs 22.0 GB/s) because HIP on gfx10+
  writebacks/invalidates all of L2 twice around every copy; DMA bypasses L2.
- Three ranked designs for grim: (1) tape replay for decode (highest payoff; risk: key
  incompleteness silently replays stale arguments); (2) SDMA copy lane for expert/prefetch
  (risk: KFD ABI drift, address reachability); (3) barrier-value dependency graph across the 4
  compute rings (risk: spin-wait forward progress; radiance disables chaining below 16 CUs).

## Heat planner / residency policy

Radiance's policy, documented: decay 0.985/step (half-life ~46), routed credit capped at 512,
promote iff `H_hot >= 1.5*H_cold + 2.5`, hot-cache admission `H >= 8`, coldest victim of the same
slab class skipping pinned/in-flight and layers below 0.5x the class mean, 64 moves/step per
class (hit rate 63.8%@8 -> 77.8%@128), 32 shadow slots with quarantine until a post-publish
event, 2-deep staging ring, 4x32 MiB O_DIRECT windows. Prefill is staging (copy coming layers),
decode is prediction.

Grim policy design (to sweep): the same score with a capped credit; KV blocks on a 2Q
probation/protected queue with second-touch admission; promotion only through shadow slots with
generation checks; route-aware prefetch of layer+1 from the previous histogram. Knobs:
decay {0.95..0.99}, hysteresis {1.25,1.5,2.0}, min_gain {1.5,2.5,4.0}, credit_cap {256..1024},
moves/step {8..128}, turnover {32..192}, admit_heat {4,8,16}, layer_floor {0,0.5,0.8}, KV policy
{LRU,2Q,S3-FIFO}. Proof gate: byte-identical output first, then hit rate, swap bytes/step,
readmits, decode tok/s.

## DeepSeek studies (5)

- [2610.33625] RAQ-MLA - **ADOPT** - training-free role-aware MLA KV quant (latent per-token,
  positional key per-channel, transforms fitted to attention-output error): 3.96x BF16 KV
  capacity, 2.51x decode at 256K on SGLang. `grim-kvquant/kv_omni.rs` + MLA path.
- [2610.36564] DeepInfer-Mac - **ADOPT policy** - next-use (not LRU) eviction + next-layer
  prefetch for SSD-streamed experts: prefetch +21.0%, next-use +35.8% at tight capacity.
  `moe_budget.rs`, `elastic_slab.rs`.
- [2611.18972] NVFP4-MLA - PROTOTYPE - FP4 KV + attention for MLA with outlier-channel
  residuals; needs an FP4 path on gfx1201. `grim-kvquant`, `grim-quant`.
- [2612.01233] AttnEx - PROTOTYPE - per-layer indexer head allocation under a global budget +
  fused streaming exact top-k (15 heads/layer vs 64 in V3.2). `sparse_attention.rs`.
- [2607.27269] MLA draft functional reconstruction - PROTOTYPE - match the pre-conversion
  attention's post-projection response; better acceptance in 37/64 cells. `draft_backbone.rs`.

## MiniMax-M4 and drafting (5)

- [2612.07395] MSA2 - **ADOPT** shared-KV MQA main branch + max-logit 128-token block indexer
  (4x KV vs M3; 4.48x prefill / 8.00x decode sparse TFLOP/s). Lookahead = PROTOTYPE (needs
  hidden-state plumbing). `sparse_attention.rs`.
- [2612.09588] MFlashKV - PROTOTYPE - HBM->SSD KV with no host-DRAM tier; 16-token blocks on
  aligned 4 KiB pages; select/fetch window split. `grim-kvtransport` + NVMe tier.
- [2612.19852] DSparse - PROTOTYPE - block-diffusion drafter with block-shared sparse attention;
  8 draft positions per tile cut attention 5.1x. `draft_backbone.rs`, `draft_tree.rs`.
- [2610.20503] ReaDy - PROTOTYPE - draft positions retrieve from the target's committed
  recurrent states; +8.5% accepted length over DSpark. `mamba_speculative.rs`.
- [2611.34092] Tail-augmented drafting - **ADOPT** hidden-state gradient detach (enforces
  "draft gradients never reach the trunk"); hidden-state mixing = PROTOTYPE. `distill.rs`.

## Engines

### avalon (llama.cpp fork tuned for Qwen3.8-Flash-Next MoE on RDNA3)

- **ADOPT**: offline allocation plan (largest-first, lowest free address, lifetimes; prefill
  3,075 MiB vs 2,666 live) -> `bufplan.rs`; MoE tail skip at rank >= R -> `routing/moe_dispatch.rs`
  (grim has it only in `inkling2_loop.rs:3167`); MTP sharing the target's expert-cache session
  with device-side h-row handoff -> `native_mtp.rs`; automatic MoE-aware placement (cache gets the
  remainder) -> model loader.
- **PROTOTYPE**: whole-expert cache entries with depth-adaptive LFU aging; hosted MoE with
  concurrent CPU/GPU expert compute and a cost-model dispatcher; prefill prefetch byte ring
  (event-guarded, vs grim's 2-slot buffer); registered RAM arena filled O_DIRECT by readers;
  compute buffers borrowed from the expert cache; multi-task kernel batching (bit-identical,
  53->39 launches); chunked GDN prefill on WMMA; two-GPU stage-pipelined prefill (1.7x at 19k).
- **WATCH**: KV tail lent to expert cache. **REJECT**: MoE pregate (measured regression).

### project-maya (C++/HIP, llama.cpp + strata lineage)

- **ADOPT**: skip-unpicked expert transfers in prefill (2.35x on 2x R9700+9070); AMD-native warp
  reduction via `v_permlanex16` + DPP instead of `__shfl_xor` (which goes through LDS on AMD):
  3.84x on gfx1201, bit-exact - applies to every warp-reduce kernel (`gla_mega_kernel.rs`,
  `source_asm.rs`); joint multi-source draft-row allocation under one cost model
  (`verify_width.rs` + `draft_policy.rs`); MTP draft-vocabulary trimming with auto-disable
  (`native_mtp.rs`); measured post-plan VRAM reserve (`bufplan.rs`); fused GDN norm+gate.
- **PROTOTYPE**: per-layer VRAM quota + device wait-kernel handshake (hit 42.3->75.5%, decode
  11.3->18.0 tok/s when quotas replaced one shared counter); heat-decay eviction; startup
  auto-calibration of the prefill all-reduce transport (peer 3.46 vs AR2 7.14 vs host 18.16 ms
  per reduction on an R9700 pair; 9.23% lower warm 2048-token prefill); verify-window replay
  rollback for linear attention (cheaper than per-step snapshots); device DSA indexer; NUMA
  expert split; KV streaming with a second-chance clock.
- **WATCH**: RDNA4 MoE tile enumeration; IQ decode-expert kernels (gfx1201 untuned).
  **REJECT**: its prompt cache (grim's radix + recurrent attach is ahead).

### tandem.cpp (llama.cpp patch set)

- **ADOPT**: hybrid CPU/GPU expert split `L/(L+kR)`, k=2.25 with an A/B gate (97.3 vs 29.8
  tok/s claimed on a 24G card); fault-thread page-in (MADV_WILLNEED + touch raises SSD queue
  depth); pinned expert copies + THP; **HIP pinned H2D staging ring** (pageable copies 0.01 ->
  3 GB/s, ROCm-specific); packed input upload / readback (one H2D + scatter, one kernel for all
  D2H); Q8_1 activation cache + expert-dedup MMVQ; **GDN one-plane replay** (keep one S plane +
  last ubatch inputs, replay after rollback: 450 -> 135 MiB with 3 drafts, exact); GDN direct
  state read + fused gates; hyper-connection mix fusion (6 nodes -> 2 kernels, +2.5% on 7900
  XTX); adaptive draft count `E(n)/R(n)` (replaces grim's PID-on-acceptance `depth_tuner.rs`);
  lookahead prefetch wiring (`expert_prefetch_stream.rs` is gated OFF); auto cache sizing +
  graph pool; CPU expert kernels; prompt-checkpoint buffer pool; multi-request MoE draft cap.
- **PROTOTYPE**: store-mode pinned arena (whole experts as the sole RAM copy, O_DIRECT reads);
  prefill CPU share + expert chunks; async MoE overlap modes (doorbell, late pass, GPU fetch,
  shadow pass).
- **REJECT**: tail skip as shipped (approximate; quality TODO) - note the conflict with
  avalon's tail-skip ADOPT (GSM8K unchanged there): grim must run its own exactness gate
  before either. **WATCH**: pregate-style prediction.

### Engine sweep

- **ninfer-amd-r9700-master** (gfx1201) - **ADOPT as peer reference**: persistent decode
  kernel with grid-barrier phases, HIP decode-graph capture, NVFP4-default KV with FP8-INT4 and
  TQ-K4-V3 codecs, paged scatter, host-RAM/SSD prefix retention, DFlash2/MTP rounds, GDN
  recurrence. Cross-read against `grim-kvquant`, `grim-memory`, `grim-speculative`.
- **hrx/libamdf** - ADOPT/PROTOTYPE for the AQL work: real KFD user-queue/AQL submission layer
  (~1,049 lines in `libamdf/src/gpu/umd/kfd/user_queue.c`).
- **ROCmFPX** - PROTOTYPE: AMD GGUF codebook formats (2/3/4/6/8-bit, dual UE4M3 scales) with HIP
  kernels -> `grim-quant`.
- engine-main - PROTOTYPE: compact HIP paged-attention reference.
- petit-kernel - PROTOTYPE: CDNA MoE/FP4 kernel structure (wave64 target).
- Hyperloom - WATCH: tuning methodology only. zinc / paiton / ATOM / AMD-PACE / ninfer-CUDA -
  WATCH or REJECT (platform mismatch).

## Wave-3 bibliography

DeepSeek: arXiv:2611.18972, 2610.33625, 2612.01233, 2607.27269, 2610.36564.
MiniMax/drafting: arXiv:2612.07395, 2612.09588, 2612.19852, 2610.20503, 2611.34092.
Cache/residency literature: arXiv:2401.14361, 2410.17954, 2611.03173, 2602.03921, 2608.07911,
2408.03675, 2503.12491, 2605.07234, 2611.00391, 2612.00909, 1512.00727, 2105.08770, 2608.27975,
2605.01055, 2609.30468, 2608.01657, 2512.22995, 1503.07624; plus LRU-K (SIGMOD'93), 2Q (VLDB'94),
ARC (FAST'03), LIRS (SIGMETRICS'02), Belady (CACM'66) without arXiv IDs.
Engines: local repos under `old/repo/` (radiance, strata, basalt-main, avalon, project-maya-main,
tandem.cpp-main, ninfer-amd-r9700-master, hrx, ROCmFPX-main, engine-main, Hyperloom-main,
petit-kernel-master, zinc-feature-rocm, paiton-vllm-plugin-main, ATOM-main, AMD-PACE-main).
