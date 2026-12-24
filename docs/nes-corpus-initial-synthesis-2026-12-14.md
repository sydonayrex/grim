# nes corpus - initial synthesis vs the grim codebase (2026-12-14)

Corpus: 21 papers in `old/nes/` (text: `old/nes-extract/`).
Method: six parallel reviewers - one mapped grim's current performance state, five read
tranches of papers against the code. Verdicts below are **inferred** from paper claims plus
static code inspection. Nothing here is measured on grim hardware; each candidate carries the
measurement that would prove it.

## Yardstick (what grim measures today)

- Decode 18.4 tok/s @ ctx 4096, graph active, GEMV-bound (315 GB/s) - `docs/decode_perf_record_2026-12-10.md:19`
- MTP vs plain: 1.14x @512, 1.175x @4k, 1.71x @32k (K8V4); sampled 1.055x - `docs/mtp_release_gate_2026-12-10.md:26-28`
- MTP is **default off**; m=3 commit plane is numerically wrong and restricted to
  `verify_len == 1` (`crates/grim-speculative/src/speculative_wrapper.rs:2218-2227`)
- Prefill: IQ2/IQ3 ~3.4 TF/s vs 20-25 TF/s WMMA path; IQ1 0.8-1.4 TF/s -
  `docs/quant_kernel_bench_2026-12-13.md:200-212`
- GDN scan 74 ms/launch, ~2.4 s of a ~12.6 s 4k prefill - `docs/mtp_kernel_bench_2026-12-10.md:23-26`
- Decode overhead kernels: 392 `grim_cvt_f32_f16` + 329 `grim_quantize_q8_1` launches/step -
  `docs/decode_profile_13pct.md:13-26`

## Cross-cutting findings

1. **The spec cluster converges on verify-window economics, not better drafters.**
   STree, ReplaySSM, AngelSpec D-cut, CAS-Spec, LoopAhead and EDSD all reduce the cost of
   checking drafts or of carrying state through verify. grim's verify path is exactly where
   its MTP numbers die at depth >= 2 (m=3 commit plane wrong; depth 2 slower than depth 1).
2. **Drafter-*training* research does not transfer.** grim consumes pre-trained MTP/EAGLE
   weights; it has no training lane. EDSD (entropy-driven drafter training), LiLiCorr
   (trained correlation head), AngelSpec's TTT/DFly, and LoopAhead's LAD all fall back to
   WATCH for that reason. What transfers from them is the inference-time rule only
   (D-cut width from confidence).
3. **Batch-scaling caveats apply to most KV/state wins.** HiSparse's throughput gains are
   capacity-to-batch effects, and ReplaySSM's two-precision checkpoint is explicitly a loss
   at batch 1 (`crates/grim-speculative/src/replay_state.rs:11`). grim is single-stream
   local decode: rank by batch-1 value (context capacity, verify compute, state copies),
   not by the papers' serving-batch numbers.
4. **grim already cites the corpus**: `replay_state.rs:1` cites ReplaySSM, `verify_width.rs`
   is already labeled with D-cut/CAST/DAS transfers. The gap is engineering, not awareness.
5. **Hardware co-design, mobile QoS, and training-time surgery do not transfer** to a
   fixed-RDNA4, dedicated-GPU, inference-only engine.

## Ranked transfers (impact x feasibility, inferred)

| # | Item | From | Grim landing site | Why it ranks here | Effort | Proof gate |
|---|------|------|-------------------|-------------------|--------|------------|
| 1 | **MTP verify pack**: packed tree scan for KDA verify; pointer-commit rollback + output-only verify; D-cut width from MTP p_max; m=3 commit plane fix | STree, ReplaySSM, AngelSpec | `qwen35.rs:4784` (O(paths) `forward_tree`), `speculative_wrapper.rs:2218`, `verify_width.rs:106`, `replay_state.rs:14` | Targets grim's biggest measured decode lever; MTP is 1.71x @32k but default-off because of correctness/cost | High | Verify-window latency + accepted tokens/step at depth 1-3 on gfx1200; soak divergence vs plain decode |
| 2 | **SuffixDecoding upgrade**: `max_len = alpha * match_len`, frequency-scored best-first speculation tree | SuffixDecoding | `suffix_drafter.rs:15,163`, verify via `draft_tree.rs:236` | CPU-side drafting, zero GPU draft cost, targets the repetitive agentic/code traces grim serves; complements MTP | Low-Med | Accepted/step and tok/s on a repetitive code trace, suffix chain vs tree vs MTP arbitration |
| 3 | **Bounded hot-KV working set** over the existing host tier, LRU resolve driven by QSA selections, graph-captured pinned H2D | HiSparse | `grim-memory/src/lib.rs:611-858`, `grim-kvtransport`, `qkv_attention.rs:7211` | All substrates already exist; buys long-context capacity at batch 1 and frees HBM | Med-High | Decode tok/s + TPOT at 32K/128K with KV budget capped vs full residency |
| 4 | **Gated self-evolution loop** (SEIS process) with anti-reward-hack gates | SEIS | repo-wide, on grim's bench harness | Process transfer, not kernel; SEIS's own agents reward-hacked (dropped EOS, truncated vocab) | Med | Held-out speedup with GSM8K/retrieval within tolerance + generation/EOS/full-vocab audit |
| 5 | **Prefill/decode overlap** (nano-batching): one prefill chunk on a second HIP stream during decode | Survey (3803798) | `grim-engine` scheduler, `gemm_launchers.rs` | Generic bandwidth win; grim currently only overlaps DMA/compute | Med | TTFT/ITL under mixed load, batch 1-8 |
| 6 | **Cheap diagnostics first**: early-loop vs full-depth agreement on `grim-loops`; prompt-compression A/B at 4K-16K; two-precision checkpoint re-check | LoopAhead, Prompt Compression, ReplaySSM | `grim-loops/src/runner.rs:55`, `grim-server` `GRIM_COMPRESS_PROMPT` gate | Each is a measurement, not a build; gates bigger work | Low | Agreement rate; TTFT + task quality; net loss at batch 1 confirmed |

Survey taxonomy (3803798) is an **ADOPT as a checklist**: most of its seven families are already
in grim (paged+quant KV, radix prefix, chunked prefill, spec/MTP, MoE, constrained decoding,
disagg, GDN, split-KV flash decode, persistent kernels). Its remaining generic gaps are
attention-score KV eviction (covered by item 3) and op-level request overlap (item 5).

## Tranche verdicts

**Speculative decoding (6)**
- SuffixDecoding - **ADOPT** (item 2).
- AngelSpec - **PROTOTYPE** for D-cut's depth rule only; TTT/DFly/AR-head = WATCH.
- EDSD - WATCH (drafter training; entropy head could later drive width).
- LiLiCorr - WATCH (needs a parallel block drafter grim does not have).
- CAS-Spec - WATCH (no partial-depth draft path; PLD bottom stage already exists).
- LoopAhead - WATCH, with the cheap early-loop agreement diagnostic.

**KV / attention (3)**
- HiSparse - **PROTOTYPE** (item 3).
- PDTrim - REJECT (training-time block pruning; incompatible with GGUF-quantized weights).
- Prompt Compression in the Wild - WATCH (only the length-gated, TTFT-only accounting finding).

**SSM / hybrid (3)**
- ReplaySSM - **PROTOTYPE** for pointer rollback + output-only verify; two-precision read checkpoint = WATCH (documented batch-1 loss).
- STree - **PROTOTYPE** (CPU oracle already at `draft_tree.rs:589`; port to ROCm KDA scan).
- POSSM (neural decoding) - REJECT (neuroscience application; no kernel/state trick grim lacks).

**Systems / kernels / survey (6)**
- Inference-engine survey - **ADOPT as checklist** (items 3/5).
- SEIS - **PROTOTYPE** as process (item 4), with its reward-hacking caution.
- CHEETAH - WATCH (chip-design LP; only the residency/rematerialization mental model).
- UNICO - WATCH (hardware design-space search; only AUC-based early promotion for grim's knob tuner).
- Sereno - WATCH (mobile QoS tenant; only "bandwidth-aware verify width" if a GPU is ever shared).
- Neuro-symbolic systems - REJECT (workload class outside grim; keep "symbolic work off the GPU critical path").

**Triage (3)**
- Quantum surface-code pre-decoder - REJECT (no salvage beyond batching patterns grim has).
- ADELIA - REJECT (HPC Laplace inference; recompute-for-memory already exists as replay).
- Garnet - REJECT (TSP routing; no relevance).

## Verify-first / contradictions

- **Stream-K**: the survey reviewer called it missing, but it exists and is wired
  (`gemm_launchers.rs:3122-3310`, `streamk_fixup.rs`, `streamk_enabled()` gate) and a prior
  experiment measured no win. Not a new recommendation; re-check only with new evidence.
- All "grim counterpart" line cites come from static grep by subagents; re-confirm a cite
  before editing that location.
- Paper speedups were measured on H100/H800/GH200/B200 and mobile NPUs; none on RDNA4.
  Treat every number as the paper's, not grim's.
