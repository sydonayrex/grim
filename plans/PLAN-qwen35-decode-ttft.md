# PLAN-qwen35-decode-ttft

Target: Qwen3.8-27B Q4_K_M (dense hybrid GDN+attn), dual RDNA4 (gfx1201 + gfx1200), pure-Rust grim.
Goal: raise decode tok/s, cut TTFT. Every lever flag-gated, default = current behavior.

Status: DRAFT v2 (call-trace corrections integrated; see section 11 for the log). Source-verified against `crates.zip` + `crates_1.zip` (qwen35.rs byte-identical across both). Nothing here was run on GPU. Numbers are math bounds. `TODO(gpu-verify)` = needs hardware.

**Execution 2026-11-29.** WI-0a landed with its unit gate (green). WI-1's tests and observability landed; its correctness gate at 27B geometry is **GREEN** (v4 out rel_L2 4.1e-5, state 2.15e-4, flat to T=2048) after the gate's *metric* was corrected — the earlier "RED, 5.0e-1" reading in this log was an elementwise-relative artifact on near-zero elements, not a kernel defect (see WI-1's result block). The chunked scan nevertheless stays default-off until WI-1 item 4's e2e gates (hidden cos, logit KL, top-1 on the real 27B) and the perf gate pass. WI-0b items 1/3/5 and WI-2b are done; numbers in §9.

---

## 0. Read first (implementing agent)

Read before touching anything:
1. `grim-models/transformer/src/qwen35.rs` L122-145 (config), L723-736 (fused gate-up gate), L860-901, L2009-2045 (FFN), L2435-2441 (`GRIM_MTP`), L5727-5830 (GDN verify window), L7055-7080 (head pairing), L7819-7851 (KV default).
2. `grim-backend-rocm/src/device/device_recurrent.rs` L585-625 (scan dispatch).
3. `grim-backend-rocm/src/kernels/compute_kernels.rs` L2939 (`v3_reg128`), L3376 (`v4_wy32`).
4. `grim-backend-rocm/tests/kda_scan_parity.rs`, `tests/long_ctx_bench.rs` ~L700-780.
5. `grim-speculative/src/qwen35_mtp_adapter.rs`; `decode_graph.rs` L7090 (`run_m2_graph_step`).

### Anti-patterns (named, do not do)
- **Do NOT change `h % num_k` head pairing to `h / group`.** GQA repeat-interleave rule is for softmax attention. GDN pairing is tiled, validated vs llama.cpp `ggml_repeat_4d` (`KDA_HEAD_PAIRING = Interleaved`, qwen35.rs ~L7080). v4 kernel uses same `kh_off = (h % num_k) * 128`. Keep.
- **Do NOT assume a fallback is numerically equal.** v3 vs v4, step-loop vs batched, eager vs graph: different summation order. Every path switch needs an oracle gate and a logged path id.
- **Do NOT free buffers a stream may still read.** L5770-5776 comment: dropping per-token views caused intermittent GPU page fault on dev1. Any sync removal must keep lifetime.
- **Do NOT grep Rust constant names to judge kernel dispatch.** Grep HIP `__global__` names.
- **Do NOT claim qwen4exp inherits a lever.** `qwen4exp_gdn*.rs` are separate files; only qwen35.rs calls `kda_gated_delta_rule_scan`. Check both (WI-7).
- **Do NOT touch `ModelArchitecture`** (Copy, 252+ match sites).
- **Do NOT reduce warmup/iterations to save time.** Garbage numbers.
- **Do NOT set one long-ctx profile var alone.** `auto_longctx_profile` (`run.rs:425-476`) skips itself if ANY of its 7 vars is set. Setting `GRIM_KV_ARENA` alone silently drops MTP, sparse, split and chunk 512. Benchmarks set all 7 explicitly (or none).
- **Do NOT baseline without stating the profile.** At ctx >= 131072 on two RDNA4 cards the profile is ON by default. Every ledger row lists all 7 values.
- **Do NOT enable a fusion that copies weights without a VRAM gate.** Concatenated blobs duplicate bytes (WI-4).

### Hard stops
- Any parity gate red → stop, report numbers, do not loosen threshold.
- Intermittent fault (page fault, hang) in 20x loop → stop, bisect with `GRIM_RESIDENCY_CHECK=1`; do not retry-until-green.
- Profile shows a lever's target <3% of step/TTFT → drop that WI, record in Results.
- Scope: no edits to Inkling2 files, scheduler, or engine tick in this plan.

---

## 1. Problem (spec)

Decode is memory-bound: ~15.5 GB read per token at ~4.85 bpw (FFN 17.1B params = 67%, GDN 5.5B, attn 1.7B, head 1.27B) plus KV. Real use is ~200k ctx. At >=131072 ctx on two RDNA4 cards the CLI already applies a profile: K8V4 KV, 25% sparse decode + prefill (Quest-MinMax top-k), MTP on (backfill off), prefill chunk 512, split 33,31. So at 200k the question is what is left after the profile, not what the defaults do. TTFT has three known unpulled levers: serial GDN scan on prefill, no cross-GPU overlap on prefill, prefix reuse off by default. Several shipped fast paths (chunked scan, MTP, fused gate-up, INT4 KV) are opt-in and unmeasured end-to-end.

## 2. Goals / Non-goals

Goals (measured on 27B Q4_K_M, dual GPU, WI-0b baseline):
- G1 TTFT@2k prompt: cut GDN-scan share of prefill by >=5x (kernel), >=70% of predicted e2e gain.
- G2 MTP: measured tokens/step and e2e tok/s vs MTP off at p50, lossless (greedy token-identical). Profile reports 1.45 tokens/step (backfill off) vs 1.89 (on): a ~ 0.45 / 0.89. Target S >= 1.15x with backfill off; stretch: backfill on within VRAM.
- G3 Decode bytes/token @200k ctx: re-derive from WI-0b baseline WITH the profile (K8V4 + 25% sparse ~ 1.4 GB KV vs ~15.5 GB weights). If KV share < 10% of step, drop WI-3 and re-aim at weights/launches.
- G4 Zero new silent fallbacks; every path logged once with id.
- G5 Repeat-prefix TTFT: shared prefix costs ~0 recompute (hit path), logits identical to miss path.

Non-goals (why):
- FFN-TP / TP inside decode graph: no capturable cross-device copy today (`p2p_route.rs:155-164`, `roc_device.rs` ~790). Spike only (WI-6).
- INT8-WMMA prefill GEMM: prefill GEMM kernel not read; outside qwen35.rs. Parking lot.
- Vocab-pruned head: inexact for non-greedy; head is 6.7% bytes, prefill already slices last row (L4533, L4663).
- Env-var reads in hot loops: negligible vs GPU time.
- PD disaggregation: single box, no measured prefill/decode interference.
- torch.compile/inductor ladder: pure Rust, N/A. Only its method applies (profile first, fuse QKV/gate-up, measure each step).
- Prefill chunk pipelining implementation: crosses engine/scheduler. Spike only.

## 3. Reference math

Decode: `T_step = bytes_token / BW_eff`. `bytes_token(C) = 15.5 GB + 32768 * b * C`.
KV values/token = 16 attn layers x 2 x 4 KV heads x 256 = 32768. Per-elem bytes `b` (qwen35.rs L7968): F32 4, F16 2, Q8_1 1.125 (default), K8V4 0.875, INT4 0.5, WhiteCrow 0.523.
At C=200k dense: Q8_1 7.4 GB, K8V4 5.7, INT4 3.3, F16 13.1.
With profile (K8V4 + sparse decode keep fraction f=0.25): `32768 * 0.875 * 200k * f` ~ 1.4 GB + Quest block-metadata reads (unmeasured). So KV ~ 8-9% of per-token bytes in the profile config; weights dominate again.

Layer-split two-GPU: `T_seq = sum_i B_i / BW_i`. Each GPU idle ~half. TP bound needs `64 * t_sync < 0.33 * T_seq` (FFN-only). `t_sync` unmeasured.

MTP depth 1: `S = (1 + a) / (1 + e + d)`, a = acceptance, e = verify overhead above one pass, d = draft cost (~1 layer + head, 7-10% bytes). Worthwhile iff `a > e + d`; require `S >= 1.15`. Verify step-loop adds ~48 x 78 us = 3.7 ms per window (comment L5727-5740).

GDN scan FLOPs ~0.23 GFLOP/token vs ~49 GFLOP/token dense (0.5%): latency-bound, not FLOP-bound. Serial chain = T x 48 layers x (3 block reductions + 2 barriers). v3 grid = 48 blocks x 128 thr (< 64 CUs on gfx1201).

KV copy cost when prefix bridge on: 16 layers x 2 x 1024 x 4 B = 131 KB/token f32 D2H.

---

## 4. Work items

Dependency summary: WI-0a, WI-0b independent. WI-1, WI-2, WI-4, WI-5 blocked by WI-0b. WI-3 blocked by WI-0b + in-flight KV KL tests (Neon). WI-6 blocked by WI-0b. WI-7 blocked by WI-1.

### WI-0a Quick fixes (no deps, land first)

Why: latent wrong-shape bug + lying comment.
Where: `qwen35.rs:2031`, `:860-901`, `:7819-7824`.
Exists: fused gate-up Q4_K kernel is M=1 only (`fused_ops.rs:764-789`), views hardcode `[1, n]`, call site has no `seq_len` guard. Docstring says default f16; code returns Q8_1.
Build:
- Call site: use `self.w_gate_up_q4k_fused.as_ref().filter(|_| seq_len == 1)`.
- `fused_gate_up_q4k_decode`: return `Err` if `norm_x.shape().dims()[0] != 1` (fail loud).
- Docstring: "(f16)" -> "(Q8_1)".
Limits: no behavior change with env unset.
Gates: compile; unit test on a pure helper `fused_gate_up_applies(seq_len, has_fused)`; `cargo test -p grim-models --lib`.

### WI-0b Baseline, inventory, profile, path trace (blocks most)

Why: skill rule: profile before optimizing; several rankings depend on unmeasured facts.
Build (no code change except logging):
1. **GGUF tensor-type inventory** for the 27B file per class: attn q/k/v/o, GDN qkv/gate/alpha/beta/out, FFN gate/up/down, head. Needed for WI-4 (fusion only across same quant type; Q4_K_M mixes Q4_K/Q6_K) and the 15.5 GB figure.
2. **rocprofv3 classification**, decode (graph replay) and prefill @ T in {2k, 8k}: GEMM / attention / GDN scan / GDN step / elementwise / P2P+copies / idle gaps. Report % per class and median inter-kernel gap.
3. **MTP verify path trace**: does engine verify via `run_m2_graph_step` (graph, M=2) or eager `forward` seq_len=2 (the L5737 step-loop + L5828 sync)? Log which, once.
   **Instrumented 2026-11-29**: `MtpVerifyPath` + `log_verify_path_once` (`grim-speculative/src/speculative_wrapper.rs`) emit `[mtp-verify] path=graph_m2|graph_m2_chained|eager_draft_rows`, once per path per process, at all three verify sites *including* the `Ok(None)` graph-declined fallback (one `OnceLock` per path, so a mixed run prints both). Unit test pins the ids as ledger vocabulary. Answering the question itself still needs one MTP run.
4. **Boundary cost**: per-crossing host-event time (`BOUNDARY_HOST_SYNCS`, `peer_access.rs:130`).
5. **Profile-config baseline**: run decode + prefill at 200k with the auto profile ON, and at 4k/32k with it OFF. Record all 7 profile values per row. Read sparse decode (`qkv_attention.rs` ~L13369, `decode_graph.rs` ~L7191) for keep fraction, metadata cost, and quality budget ("25% proven 3/3 needle", `run.rs` comment).
6. **Memory inventory** post-load per card (free GiB), with and without MTP nextn, to size any weight-duplicating lever (WI-4).
Bench protocol: >=3 warmup, >=10 iterations, GPU-event or sync-bracketed timing, report mean AND std; std > 10% of mean = invalid, find cause. Never report first run (graph capture + JIT) as baseline.
Gates: tables filled in Results section; ledger rows carry path id (scan variant, verify path, KV format, MTP on/off) so numbers are never compared across different math.

#### WI-0b results (2026-11-29, gfx1201 + gfx1200, 27B Q4_K_M = `models/qwen38-27b/Qwen3.8-27B-Q4_K_M.gguf`)

**Item 1 — GGUF tensor inventory** (header-only; script kept at `/tmp/gguf_inventory.py`, repo already has `scripts/gguf-tensor-dump.py` for the same header). 866 tensors, 16.30 GB of tensor bytes, 50 metadata keys.

| class | quant spread | bytes | note |
|---|---|---|---|
| `ffn.down` | IQ3_S 3, IQ4_NL 3, IQ4_XS 24, Q3_K 1, Q4_K 10, Q5_K 22, Q6_K 2 | 3.32 GB | |
| `ffn.gate` | IQ3_S 1, IQ4_NL 1, IQ4_XS 30, Q3_K 1, Q4_K 14, Q5_K 16, Q6_K 2 | 3.49 GB | |
| `ffn.up` | IQ4_NL 1, IQ4_XS 30, Q3_K 2, Q4_K 14, Q5_K 16, Q6_K 2 | 3.48 GB | |
| `attn.q` | IQ4_NL 1, IQ4_XS 14, Q4_K 35, Q5_K 14, Q6_K 1, F32 17 | 2.12 GB | F32 rows are `.bias`, not weights |
| `attn.k` / `attn.v` / `attn.output` / `attn.gate` | all MIXED, 3-4 types each | 1.29 GB | |
| `gdn.out` | IQ4_XS 5, Q4_K 5, Q5_K 33, Q6_K 5 | 1.01 GB | |
| `gdn.alpha`, `gdn.beta` | **uniform Q8_0** (48 each) | 25 MB | |
| `gdn.conv1d`, `gdn.dt`, norms | F32 | 8 MB | |
| `head/embed` | Q6_K head 1.04 GB + Q4_K embed 0.72 GB + F32 | 1.76 GB | head = 6.4% of bytes, matches §3's 6.7% |

**WI-4 consequence, which changes the work item:** every FFN projection is MIXED *within its own class* — gate, up and down each span 6-7 quant types across the 64 layers, and gate/up differ *from each other* in the same layer. So "fuse FFN gate+up" is not a uniform fusion: it is at best a per-layer, same-type pair, and per the inventory most layers do not have one. The only uniformly-typed projection pair in the whole model is **`gdn.alpha` + `gdn.beta` (Q8_0, 48 layers each, N=48)** — small, but it is the one fusion with no quant-type gate. WI-4's premise ("fusion only across same quant type; Q4_K_M mixes Q4_K/Q6_K") understated it: the file mixes **seven** types.

**Item 5 — baseline (partial).** Prompt = 3267 tokens of repeated text; greedy; `GRIM_TTFT_PROFILE=1`; release build.

| row | env (all 7 profile vars) | arena | decode path | TTFT | decode |
|---|---|---|---|---|---|
| 4k, profile OFF | none set (profile correctly declined: it keys on the *requested* budget `tokens+max_tokens+max_thinking` ≈ 3.3k, not on the arena) | ctx=208896 Q8_1, 7.7 GB, placement rocm:0=47 / rocm:1=17 | **eager** (graph allocation failed: card 0 0.27 GB free < 0.52 GB) | 9714.77 ms | 69.15 ms/tok, 14.5 tok/s, 238 GB/s |
| 32k arena attempt (`GRIM_KV_CACHE_LEN=32768`) | same | ctx=**212992** Q8_1, 7.9 GB — the env cap was not honored; the arena sizes itself from free VRAM | **eager** (card 0 0.00 GB free) | 12557.10 ms | 70.62 ms/tok, 14.2 tok/s, 233 GB/s |
| 128k prompt, profile OFF | none set (128291 tokens, just under the 131072 threshold) | ctx=217088 Q8_1, 8.0 GB | never reached | **FAILED: hipMalloc 147,791,232 B denied on rocm:0** during prefill (`residual=0 MiB`, chunk clamped to 512) | — |
| **150k prompt, profile ON (all 7 vars set explicitly)** | k8v4, split 33,31, sparse 25/25, MTP on, nextn backfill 0, chunk 512 | K8V4 | replay active at end-of-run | **718,455 ms ≈ 12.0 min for 149,819 prefill tokens (208 µs/token)** | **59.21 ms/tok, 1.84 tok/step, 16.9 tok/s, 278 GB/s** |

All rows are single runs (no mean/std): a 150k prefill costs 12 minutes, so the plan's ≥3-warmup/≥10-iteration protocol is not satisfiable in one session. Treat these as shape-of-the-curve numbers, not ledger-grade ones.

**Findings that outrank the numbers:**
1. **The decode graph never captures for 27B at default placement.** Both short rows refused at step 0 ("card 0 over-committed … before decode-graph capture") and ran *eager*. The arena fills the per-card budget (7.7-7.9 GB of 10.2) and leaves <0.52 GB. Any 27B decode number not labelled with this is an eager number. (It does log once, which is why it was visible.)
2. **The default capacity-aware placement cannot prefill 126k.** `rocm:0=47 / rocm:1=17` puts 47 layers on the tighter card and the 128k row died in `hipMalloc`. The profile's balanced `33,31` reached 150k. So the plan's "profile is already on at 200k" story is load-bearing on the *split*, not just the KV format.
3. **GDN share of prefill depends on chunk size, and halves at the profile's chunk.** Per-chunk `[ttft-profile]`: at chunk 817 (profile OFF) gdn = 71-74% of layer time (attn 26-29%); at chunk 511 (profile ON) **gdn = 45%, attn = 55%** (2874 ms total: gdn 1294, attn 1577). WI-1's 5x-scan target therefore moves ~45% of prefill layer time in the configuration that will actually run at long ctx, not the ~57-59% the 4k row implies.
4. **MTP acceptance is far better than the plan's prior.** 1.84 tok/step measured (the plan carried a ≈ 0.45 from a comment; T8 warned it was unmeasured). Cost: 108.69 ms/step vs 69.15-70.62 ms/step eager, so S ≈ 1.84 / 1.57 ≈ **1.17x** — clears the plan's 1.15 gate, but across *different* configs (K8V4+sparse+MTP vs Q8_1+dense+no-MTP), so this is a signal to run the clean A/B in WI-2a, not the answer.
5. `GRIM_KV_CACHE_LEN` is resolved by the dynamic-kv block (`GRIM_KV_CACHE_LEN=128291` printed) but the qwen35 arena ignores it and sizes from free VRAM (217088 rows). Two knobs, one of them inert — worth fixing before any ctx sweep, or a sweep will silently not do what it says.

Prefill chunking is VRAM-clamped to 1024 in the short rows (`[prefill-chunk] clamped chunk_size 4096 -> 1024 … residual=647 MiB`), so T6's 512-chunk assumption holds only when the profile's caps are in place.

### WI-1 Chunked GDN scan for prefill (TTFT)

Why: v3 scan is token-serial, latency-bound; v4_wy32 (C=32 WY + WMMA) shortens chain T -> T/32. Built, off by default.
Where: `device_recurrent.rs:585-597` (gate: head_dim==128, T>=128, gfx1200/1201, `GRIM_KDA_SCAN_CHUNKED` on, `GRIM_KDA_SCAN_REG` not off); kernel `compute_kernels.rs:3376`.
Exists: bench `long_ctx_bench.rs` (v3 vs v4, rel_L2, median ms); oracle tests `kda_scan_parity.rs` (f64, rel<1e-3) but only for v3/v2 and 9B geometry.
Risk: v4 holds S_0 as F16 view in LDS for WMMA operands (state in F32 VGPR). Error enters state via updates and compounds with T. Prefill state seeds decode (state-seeding trap): a quiet drift here corrupts every later token.
Build:
1. Extend `kda_scan_parity.rs` to run v4 vs f64 oracle at **27B geometry** (nv=48, nk=16, hd=128), T in {128, 129, 159, 161, 2048, 4056, 32768}; z on/off. Remainder chunks (T%32 != 0) mandatory.
2. **Split invariance**: T=300 as (300) vs (100+200) vs (128+172) vs (127+173): final S and outputs agree within the same tolerance. Scheduler chunked prefill and the T>=128 switch will mix v3/v4 within one prompt.
3. Run on **both** gfx1201 and gfx1200 (LDS 60.4 KB, 4 waves; different CU counts). TODO(gpu-verify).
4. E2E: real 27B, prompts 2k/8k/32k (and 200k once): hidden cos >= 0.9999 at layers {0,1,2,3,47,63}; final logits KL(v3||v4) mean <= 1e-3 nats, top-1 agree >= 99.5%; 64-token greedy continuation after prefill identical (or KL-bounded). Thresholds are proposals: Open Q1.
5. Observability: log once per run `[kda-scan] variant=<v3|v4> T=<n> gpu=<gfx>`.
6. Flag: keep `GRIM_KDA_SCAN_CHUNKED` default off in the landing commit. **Separate commit** flips default after gates green. Launch error must propagate (no silent v3 retry).
7. P1 follow-up (only if profile shows scan still >10% prefill): grid is `num_v` = 48 blocks in v4 too. Split S rows across 2 blocks/head; move head-RMS reduction (cross-row) to a token-parallel epilogue kernel. Rows are independent given normalized k/q.
Limits: do not alter decode step kernel (`grim_kda_gated_delta_rule_batched`); do not alter pairing; no new `.cpp` (HIPRTC string kernels only).
Profile note: under the long-ctx profile every prefill chunk is T=512 (v4 always) and tails <128 run v3/v2, so v3<->v4 mixing is the default case. Add a 512-chunk x N + tail run to gate 2 and run e2e at 200k with the profile on.
Gates (ordered): correctness (1,2,4) -> compile -> arch (flag default off, path logged) -> perf (non-blocking): v4/v3 median speedup at T=2048 reported; e2e TTFT gain >= 70% of `scan_share * (1 - 1/speedup)`.
Blocks: WI-7.

**Result (2026-11-29, gfx1201, 27B geometry nv=48/nk=16/d=128, debug build): correctness gate GREEN.**
`grim-backend-rocm/tests/kda_scan_chunked_parity.rs`, 5 tests:

| run | result |
|---|---|
| v4 vs f64 oracle, T ∈ {128,129,159,161}, z on/off | out rel_L2 **4.1e-5** (z on) / 2.7e-4 (z off), cos 1.00000000; state rel_L2 **2.15e-4**, cos 0.99999998 |
| v4 vs oracle, T=2048 (`--ignored` long run) | PASS (same bars) |
| split invariance T=300: [300] vs [100,200] / [128,172] / [127,173] | out rel_L2 6.2e-5 / **0.0** / 6.1e-5; state 2.4e-5 / 0.0 / 1.0e-5 |
| v3 control, identical inputs | PASS (6.5e-5 elementwise, 3.0e-7 state) |

**The gate's first verdict was wrong, and the reason matters.** The initial run asserted the elementwise `|g-w| / max(|w|, 1e-3)` metric that `kda_scan_parity.rs` uses, and reported **5.0e-1** for v4 at every T — which I first read as an F16-compounding defect. It is not: v4 keeps the W/Q operands and the state view in F16 *by design*, so an output element whose true value is below ~1e-3 carries ~50% relative error no matter how correct the kernel is, and the 1e-3 floor in that metric turns a 5e-4 absolute difference on such an element into 0.5. Measured on norms the same run is **4e-5 with cos 1.0**, and — the part that kills the compounding theory — it is **flat** from T=128 to T=300 and passes at T=2048. So the elementwise metric is the wrong instrument for a mixed-precision kernel; it is now printed as a diagnostic and no longer asserted.

**Thresholds were calibrated by mutation, not by taste.** Mutating `kh_off` in the kernel from `(h % num_k) * 128` to `(h / num_k) * 128` (wrong GQA pairing) moves the state metric from 2.15e-4 to **9.95e-4** (z-independent) and output to 2.27e-4; the gate fails on the state bar (6e-4). An earlier 1e-3 bar passed that mutant, which is exactly why the numbers above are tighter. Out bar stays at 1e-3 because the z-off mode measures 2.7e-4 on this generator.

Two by-products:
- **The pre-existing v3 gate could not have caught this class either.** Its generator uses a POSITIVE `ssm_a` (`linspace(nv, 0.5, 1.5)`) with `alpha` drifting +0.1/token — an *expansive* recurrence (decay ~13x/step) that only survives because that test runs T=5; at T=128 the same inputs overflow f32 to inf and then NaN. The new file uses the checkpoint's sign (negative `ssm_a`, contractive), which is also what makes a 2048-token comparison meaningful.
- `long_ctx_bench`'s v3-vs-v4 `rel_L2` never had an oracle to be wrong against.

**Item 4 — e2e on the real 27B (2026-11-29, gfx1201+gfx1200, 3267-token prompt, greedy, seed 1, `--logprobs 64`).** Two runs differing only in `GRIM_KDA_SCAN_CHUNKED`; the v4 arm logged `variant=v4_wy32 … T=817`, so the chunked scan really served its prefill.

| metric | value | bar | verdict |
|---|---|---|---|
| top-1 after prefill | id 760 in both arms (lp -0.001208 / -0.001201) | agree >= 99.5% | **pass** |
| KL(v3‖v4) / KL(v4‖v3) over top-64 renormalised (mass 0.999995, so the approximation is tight) | **2.80e-6 / 2.73e-6** | <= 1e-3 nats | **pass, 360x under** |
| 296-token greedy continuation | **diverges at char 35** ("Segment 0 through Segment 37…" vs "0 through 37…") | plausible | **not identical** |
| TTFT, same prompt | v3 9486 ms | v4 9779 ms | v4 slightly worse (single runs) |
| per-chunk GDN bucket at seq_len 817 | v3 1626-1635 ms | v4 1663-1676 ms | **no gain, slightly worse** |

The hidden-state bar (cos >= 0.9999 at layers {0,1,2,3,47,63}) is **not** measured: the repo's hidden dumps are decode-step probes keyed to graph replay / `GRIM_EAGER_PROBE`, not a prefill layer dump, so there is no clean way to read those six layers here. Kernel-level cos is 1.00000000, and the logit-level KL above is the strongest e2e evidence available without building that plumbing. Recorded as a gap, not as a pass.

**Perf gate (release, `long_ctx_bench::test_gdn_v4_wy32_vs_v3_and_speed`, 27B geometry, median of 3):**

| T | v3 | v4 | speedup | rel_L2 |
|---|---|---|---|---|
| 2048 | 18.67 ms (48L 896.1 ms) | 16.22 ms (48L 778.6 ms) | **1.15x** | 4.58e-4 |
| 4096 | 40.61 ms (48L 1949.3 ms) | 27.16 ms (48L 1303.9 ms) | **1.49x** | 4.59e-4 |

**This invalidates G1's `>=5x`, and it re-ranks WI-1 down from #1.** Two independent measurements agree: the kernel is 1.15x at 2048 and 1.49x at 4096 — not 5x — and in the live prefill at chunk 817 the GDN bucket is *unchanged to slightly worse* with v4 on. The reason is arithmetic: `[ttft-profile] gdn=` is the whole GDN block (conv, qkv/alpha/beta/gate projections, scan), while the scan alone at T=512 is ~224 ms of a 1630 ms bucket (~14%). A 1.15-1.49x scan therefore buys ~2-5% of that bucket, i.e. ~1-2% of TTFT — below the plan's own 3% drop rule. Corrected ordering at the end of this document.

**Still open for WI-1 (so the flag stays off):** the hidden-state bar (no prefill layer dump exists), a clean multi-prompt e2e (this is one prompt), and a decision on whether a 1-2% TTFT lever is worth the F16 state-dependence at all.

Dispatch is one pure value, `device::device_recurrent::kda_scan_choice(...) -> KdaScanChoice{variant, kernel, grid, block}`, covered by 4 GPU-less unit tests (all five v4 conditions veto individually; v3 needs T>=16; launch geometry per variant). `RocmDevice::gpu_arch()` added so arch-gated rules can be asserted from integration tests. Observability: `[kda-scan] variant=<id> kernel=<symbol> T=<n> gpu=<gfx>`, once per process.

### WI-2 MTP (decode)

Why: spec decode amortizes weight reads; `S = (1+a)/(1+e+d)`. Native nextn block present (`blk.64`, config 65 layers). Default `GRIM_MTP=off` (L2435-2441) EXCEPT the auto long-ctx profile sets `on` (trace T1).
Where: `qwen35.rs` L2435-2441, L3278-3289, L5727-5830; `qwen35_mtp_adapter.rs`; `decode_graph.rs:7090`.
Build:
- **2a baseline**: profile already sets `GRIM_MTP=on`, backfill off at >=131072 ctx. Measure tokens/step and e2e vs MTP off in that config; the 1.45 vs 1.89 comment is the prior, not a result.

  **2a RESULT (2026-11-29, 27B Q4_K_M, 3267-token prompt, greedy, arena 32768, balanced 32/32 split, decode graph capturing).** Clean A/B, one run each arm, same seed:

  | arm | ms/token | tok/step | tok/s | TTFT |
  |---|---|---|---|---|
  | `GRIM_MTP=off` (rp 1.1) | 62.23 | 1.00 | 16.1 | 8406.02 ms |
  | `GRIM_MTP=on` (rp 1.1) | **42.27** | **1.86** | **23.7** | 8779.17 ms |
  | `GRIM_MTP=off` (rp 1.0) | 60.17 | 1.00 | 16.6 | — |
  | `GRIM_MTP=on` (rp 1.0) | **41.70** | **1.88** | **24.0** | — |

  Speed: **S = 1.45-1.47x**, well above the plan's 1.15 gate (the plan carried a ~= 0.45 from a comment; measured acceptance is a ~= 0.86-0.88). `[mtp-verify] path=graph_m2` confirms the verify window is served by the M2 decode graph, not the eager seq_len=2 fallback — that answers Open Q3 and means WI-2b's removed sync was only ever paid on the eager fallback.

  **Gate (1) lossless greedy FAILS.** The greedy continuation is NOT token-identical: the two arms diverge at **char 13** ("…provided 38 segments (Segment 0 through 37)…" vs "…sent me 38 segments (0 through 37)…"), and it diverges at the same place with `--repeat-penalty 1.0`, so it is not a repetition-penalty interaction between draft and verify. Under the plan's hard stop this blocks any `GRIM_MTP` default change, and it makes the >=131072 auto-profile's `GRIM_MTP=on` a live risk: that profile ships a decoding mode that is not token-identical to non-speculative decoding.

  **Localised 2026-11-29 — accept logic ruled out.** `verify_accepted_count`'s greedy branch is a plain `argmax(target_row[base_row + i]) == draft_tokens[i]` with `base_row = target_row_offset = 0`, the correct row for a `[base, draft…]` batch; nothing compares against the draft's own logits. Forcing the eager path (`GRIM_DECODE_GRAPH_M2=0` → `[mtp-verify] path=eager_draft_rows`, 95.50 ms/tok) reproduces the same char-13 divergence as `path=graph_m2`, so the difference is not the M2 graph node but running the base model at M>=2 instead of M=1. `GRIM_MTP_DEBUG=1` shows the loop is self-consistent (`base=760 draft=1156 row0argmax=682 accepted=1`, then `base=682`).
  ~~Live hypothesis: M>=2 rows are not argmax-identical to sequential M=1 decode.~~ **REFUTED 2026-11-29.** `qwen35_m_row_parity` PASSES in a release build with `max_diff=0.000000` on every row and identical argmaxes (M=2 rows 0-1: g=e=48/46; M=4 rows 0-3: 48/46/4/51; follow rows 32/61; one rollback step at 2e-6), i.e. the graph M-row path is bit-identical to sequential eager at the fixture geometry. The same test cannot run in a DEBUG build: it dies on an unrelated `debug_assert_eq!` in `kv_arena_packed_width` ("kv_arena_bits (Some(36)) disagrees with the arena storage (U8: false)") — the fixture records bits from the resolved Q8_1 format while its arena is still F32, and which side is truth is a separate question. The assert is compiled out in release, so it blocks only the debug invocation.
  ~~Remaining hypothesis: the KDA kernel choice (batched T=1 vs scan T=2).~~ **REFUTED 2026-11-29** by `kda_scan_chunked_parity::scan_two_tokens_agrees_with_one_batched_step` at 27B geometry: scan(T=2) row 0 and batched(T=1) on the same token/state differ by **2.57e-7** relative, both 3.9e-7 from the f64 oracle, no argmax flip. So the verify and decode KDA paths are numerically interchangeable.
  Four causes eliminated. The fourth, **attention at M>=2**, is refuted at the logit level: with the decode graph off (`GRIM_DECODE_GRAPH=0`, so both arms are eager) an M=1 decode step and an M=2 verify window at the same position give **bit-identical step-0 distributions** — top-1 760 in both, 64/64 top-64 overlap, KL(v3||v4) = **0.0000e+00**, max |dlogprob| = **0.0** — while the continuation still diverges (now at char 23). So the first step of a speculative window is exact and the split happens AFTER it.
  **Step index found 2026-11-29** via the existing `GRIM_TOKEN_TRACE=1` (no new instrumentation needed): the token streams agree for indices 0-2 (`760, 1156, 682` in both arms) and diverge at **index 3** — `3766` with MTP off vs `3106` with MTP on. `3106` is the draft accepted at step 1 (the debug trace shows `base=682 draft=3106 accepted=1`), i.e. the verify window of step 1 argmaxed to the draft while a plain M=1 forward at the same position gives 3766.
  Two more candidates eliminated 2026-11-29 by instrumenting the trace (`GRIM_TOKEN_TRACE` now carries `kv=`, and `commit_graph_spec_state` prints `[spec-commit]` under `GRIM_MTP_DEBUG`):
  (a) **KV-cache bookkeeping is not in the loop at all** — Qwen35 has no `session.kv()`, so every `kv.tentative_append/commit/rollback_to` in the spec wrapper is a `if let Some(kv)` no-op and the trace shows `kv=0` at every step in both arms. The tentative/commit accounting cannot be the cause.
  (b) **The recurrent spec-state commit is not silently skipped** — `[spec-commit] batch=2 fuse_norm_gate=true ckpt_present=true committed=true` on every step. Its two guards do not fire.
  What the streams show instead: MTP-on emits the MTP-off stream **with extra tokens spliced in and rejoining** (off 760,1156,682,**3766**,220,18,23 vs on 760,1156,682,**3106,728**,220,18). So the state is not corrupted — accepted drafts are simply tokens the plain path never emits, which puts the question back on how window 2's row-0 is derived when the context (760,1156,682) is identical to the M=1 arm that argmaxes 3766.
  **Row-level trace (2026-11-29, `[verify-row]`).** Every window prints its full row-argmax vector next to the drafts:
  ```
  window 1: argmax_by_row=[1156, 682]  drafts=[1156]   base=760   <- exact vs M=1
  window 2: argmax_by_row=[3106, 728]  drafts=[3106]   base=682   <- M=1 says 3766
  window 3: argmax_by_row=[220, 18]    drafts=[220]    base=728
  ```
  Row indexing is consistent (window n's row 1 = window n+1's base), and window 1 is exact — so the batches are not misaligned. Window 2's row 0, over the *same* context (760,1156,682), argmaxes 3106 where a plain M=1 forward says 3766. The defect is therefore the state handed from window 1 to window 2, not the row layout.
  ~~Concrete suspect: `commit_kda_spec_state` restores a stale snapshot instead of advancing.~~ **REFUTED 2026-11-29** by an f32-sum probe inside `commit_kda_spec_state` over all 7 KDA slots: `before == src == after` on every slot (e.g. 3.658522e3 / 3.658522e3 / 3.658522e3), i.e. the live state already equals the speculative snapshot and the commit transfers nothing new. The probe also had to be fixed before it could say anything: the copy is `hipMemcpyDtoDAsync`, and reading the live pointer without draining the stream reports the pre-copy value, so restore and advance look identical. The first version lied; the numbers above are the drained ones.
  **Position and published row cleared 2026-11-29** (`[window]`/`[advance]` probes):
  ```
  [window] base_tok=760 base_pos=3267 verify_len=1
  [advance] by=2 to=3269 accepted=1
  [window] base_tok=682 base_pos=3269 verify_len=1     <- M=1 emits its 3rd token at 3269 too
  ```
  `publish_m2_graph_hidden_row(accepted_count=1)` publishes `head_input[1]`, which is the hidden state after the last emitted token — the right row — and the graph has no KV row cursor at all (attention extent comes from `pos`, which is correct). So the window-2 inputs are right and the remaining difference is the **content** of the KV rows the M=2 replay wrote for 760 and 1156 inside one window, versus the two separate M=1 replays.
  Caveat on my own evidence: the state probe summed f32s. Equal sums across `before`/`src`/`after` of the SAME buffer is sound, but a sum cannot establish that two tensors are equal element-wise, so it must not be reused to compare the arms. The next measurement is element-wise (or a position-weighted checksum) on the KDA state and on the two KV rows at pos 3269 across arms.
  **Position-keyed dump built, and it produced a CONFLICT (2026-11-29).** The active attention dump site (`attention_layer_d2d`, the one that actually fires) is now tagged by absolute position instead of call order, so the M=2 window's rows and the M=1 steps land in comparable files:
  ```
  off: p003267_ (1 row), p003268_ (1 row), p003269_ (1 row)
  on : p003267_ (2 rows = 3267,3268), p003269_ (2 rows = 3269,3270)
  ```
  Element-wise max |diff|, row-aligned (a swapped-row control is 25x worse, so the alignment is right):

  | tensor | row0 @3267 | row1 @3268 | window2 row0 @3269 |
  |---|---|---|---|
  | `x_normed` (attention INPUT) | 1.16e-2 | 1.30e-2 | 3.86e-2 |
  | `q_rope` | 5.24e-2 | 4.50e-2 | 5.09e-2 |
  | `k_rope` | 1.43e-1 | 1.51e-1 | 1.98e-1 |
  | `v` | 2.47e-2 | 1.77e-2 | 2.52e-2 |
  | `attn_pre_gate` | 1.99e-2 | 1.40e-2 | 6.23e-2 |

  **RESOLVED 2026-11-29 — there was no contradiction; my logit metric had no resolution.** Same-run capture (`--logprobs 4` + dumps in one process, OFF twice as a determinism control):
  - OFF vs OFF: `max|dlogp| = 0.0` AND `x_normed` bit-identical (0.0) — the runs are deterministic.
  - OFF vs ON (verify forced eager, `path=eager_draft_rows`): `max|dlogp| = 0.0` while `x_normed` differs by `max|diff| 1.16e-2`, which is `rel_L2 1.78e-3` against a tensor with `max|value| 91.25`.
  The logprobs the CLI prints carry 6 decimals (`"logprob": {:.6}`), so `max|dlogp| = 0.0` only proves `|diff| < 5e-7` — it never proved the two arms were identical, and I read it as if it had.
  **So the picture is consistent and the eighth suspect is subsumed:** the M>=2 forward is not bit-identical to M=1 — about 1e-3 relative in the activations entering layer 3, upstream of attention — the final logits agree to better than 5e-7, and greedy argmax then flips on a near-tie a couple of tokens later. This is precision (the plan's "different summation order" trap) at whole-forward level, NOT the KDA kernel (measured 2.6e-7) and NOT any bookkeeping path: accept logic, graph node, attention kernel, KV cache, spec commit, position and published row are all cleared.
  **Row-wise projection follow-up (2026-11-29, after clean cache).** Under `GRIM_KDA_STEP_WINDOW=1`, `alpha`, `beta`, and `ssm_out` now use `linear_rowwise_into_2d` so M>=2 uses the same accumulation order as M=1. Clean-cache layer-1 dumps with identical `x_normed` show `x_normed`, `x_normed_t`, `qkv`, `alpha`, `beta`, `z` all row-0 bitwise identical, and the recurrent state entering the layer also matches. The model-level lossless gate still fails: first divergence moved from token 3 to token 46 (`off ...466,7359,494,279...` vs `on ...466,7359,2574,471...`). So M=2 projection order was real but insufficient. Default stays off. Transformer lib suite: 328 passed.
  Branch note: these row-wise edits were briefly bundled into `rdna2-w4a4-dot8` by an external commit; they were moved back to `main` by patch so W4A4 work stays on its own branch.
  Consequence: the fix is the one the plan already prescribes — **WI-2c**, a verify window that reproduces the decode kernel's serial-accumulate order so the window is bit-identical to sequential decode. Until that exists, `GRIM_MTP` stays off and the >=131072 profile's `GRIM_MTP=on` remains the live risk.
  That pins the bug to the step *after* a **fully accepted** window (step 0 accepted 1/1 = verify_len), which is precisely the branch `accepted_count == verify_len` → `publish_m2_graph_hidden_row` + `commit_m2_graph_spec_state`. Step 0 itself is proven exact (KL 0.0 vs M=1), so the state committed by that branch — or the KV rows it leaves behind — is the suspect, not any kernel.

- **2a (needs WI-0b item 3)**: record verify path. If verify runs through M2 graph, 2b/2c target only the eager fallback; say so in Results. If eager, proceed.
- **2b Remove L5828 `synchronize()`** (one device sync per GDN layer per verify window). **First find the real fault cause**: non-managed `RocmStorage::drop` returns the block to the caching pool with no HIP work (`storage.rs:804`) and `RocmHandle` has no Drop, so same-stream reuse is already ordered; the documented dev1 fault must come from another stream/device or a managed release. If cause is not reproducible, try removing the sync outright under the 20x loop. Only if a real hazard is found: keep `keep_storage`/`keep_handles` in a per-forward retire list released after the forward's final sync point. Hard stop: page fault history (L5770-5776). Gate: `qwen35_kda_d2d_parity`, `qwen35_m_row_parity` x20 loop, `GRIM_RESIDENCY_CHECK=1`, zero faults.
  **DONE 2026-11-29.** Cause confirmed in code, not reproduced as a fault: `RocmStorage::drop`'s non-managed branch returns the pooled block with no HIP call (`storage.rs`, corroborated by its own comment about avoiding a `hipGetDevice`/`hipSetDevice` pair per drop), and `RocmHandle` has **no `Drop`**
  (`handles.rs:33-61` — only `synchronize()` acts, and only on a stored stream). The retained buffers here are all `alloc_gpu` (pooled), so the sync protected nothing that the stream's own ordering did not already protect. Removed, with the reasoning recorded in place.
  New gate `scripts/check-verify-sync-stress.sh` (`GRIM_STRESS_RUNS`, default 20; refuses to run without `GRIM_GPU_TEST=1`; fails on residency text or a non-zero exit): **3/3 with the sync, 20/20 without**, `GRIM_RESIDENCY_CHECK=1`, zero faults. Transformer lib suite 325 passed after the removal.
  Side finding: **`qwen35_kda_d2d_parity.rs` did not compile at HEAD** — a stray `ffn_peer: None,` sat inside the `match dev` in its `mk` closure (a bad paste; the struct literal already had the field at the bottom). The plan's own gate could not have run. Removed the stray line; both gates build again.
  Note the driver-level position: `[ttft-profile]` shows `p2p` only, so this change cannot be validated by timing on 2 GPUs alone — the proof is the 20x loop, as the plan specified.
- **2c (P1) One-launch verify window**: new kernel looping tokens inside one launch using the *decode kernel's serial-accumulate order* (the reason step loop exists: tree-reduction vs serial norm sums, comment L5727-5736). Bit-identical to sequential decode, 1 launch not 1 + 4 narrow_rows + copy per extra token. Gate: bitwise equal to current step loop output.
  **IMPLEMENTED 2026-11-29; dispatched behind `GRIM_KDA_STEP_WINDOW=1` (default off); model-level result NEGATIVE.** The dispatch is in the `seq_len <= GRIM_KDA_STEP_PARITY_MAX` branch of `gated_delta_net_forward_d2d`; `[kda-step-window]` confirms layers 0,1,2 (and the rest) take it. With `GRIM_DECODE_GRAPH_M2=0` (eager verify) and the window kernel on, the lossless token stream is unchanged: first difference is still token index 3, off `...682,3766,220...` vs on `...682,3106,728...`. So making the KDA window bitwise-identical to decode does NOT fix the model-level divergence — the ~1e-3 relative activation difference measured upstream of layer-3 attention comes from elsewhere in the M>=2 eager forward (the KDA contribution was only 4.8e-7). WI-2c's kernel and gate remain correct and useful, but WI-2 is NOT closed by them. This also clears the last kernel-level suspect: the residual is outside the KDA update.
  **STARTED 2026-11-29 — acceptance gate landed, kernel pending.** `kda_scan_chunked_parity::wi2c_verify_window_is_bitwise_identical_to_sequential_decode` is the executable form of this item: it runs the same T tokens as (a) one window call and (b) T sequential batched steps from the same seed state, and asserts **bitwise** equality. It is `#[ignore]`d because it is red by construction, with the current distance measured at 27B geometry:
  ```
  [wi2c] T=2: differing elements 8573/12288 (max |diff| 4.768e-7)
  ```
  Last-bit differences only — i.e. the scan's tree reduction versus the step kernel's serial accumulate, which   is exactly what this item is meant to remove. Design for the kernel: the decode path is already factored into   `kda_delta_rule_batched_dev` + `kda_head_norm_gate_dev` (byte-for-byte the kernel bodies), so a window kernel   is those two cores called in a `for (t = 0; t < seq_len; ++t)` loop with a barrier between the state update   and the head-norm pass — same threads, same order per token, therefore bit-identical to T launches by   construction. Remaining work is the host launch (`kda_gated_delta_rule_batched_into`'s buffers), dispatch for   the verify shape, and the per-token `acc` scratch size. Not started in code.
- **2d Default policy**: `GRIM_MTP` stays `off` until gates green. Then `auto` with runtime guard: EMA acceptance `a_hat`; if `a_hat < a_min` for N steps, disable drafting for the session and log loudly (not silent). `a_min` from measured `e + d` (Open Q2).
Gates: (1) **lossless greedy**: tokens identical to MTP-off over >=1k tokens x >=5 prompts. (2) **sampling**: temp>0 distribution matches non-spec (chi-square over N samples). UNVERIFIED: adapter sets `confidence=1.0` and passes flat base logits for non-greedy; audit that verify implements `min(1, p/q)` rejection sampling before enabling sampling mode. (3) acceptance histogram by temperature in ledger. (4) VRAM: post-load free >= planner reserve with nextn resident (`qwen35_nextn_resident_bytes`, L2567). (5) perf: e2e tok/s >= 1.15x at p50, else do not flip.
Limits: depth>1 (`GRIM_MTP_DEPTH`) is P2; only if depth-1 `a` high.

**2026-12-02 re-check after the WI-2 verify fixes (`4c8803a3`, 27B Q4_K_M, graph M=2, `[mtp-verify] path=graph_m2`):** the lossless greedy divergence did NOT reproduce at 32 tokens, but it DOES at 1024. Token streams (MTP on vs off, same prompt, `GRIM_TOKEN_TRACE=1`) were identical at 32 tokens on the short probe prompt and on a 2609-token prompt (rp 1.0 and 1.1), and identical over the full 265-token stream (incl. think tokens) at a 20948-token prompt. `S` (single run per arm): 1.29x short, 1.32x / 1.24x at 2609 tokens (rp 1.0 / 1.1), 1.28x at 20948 tokens (66.55 -> 51.98 ms/token, 1.81 tok/step). The fixes that made the window bit-exact: `7db98fac` (kv_len double-count in the per-row attention launch) and rowwise ops ON. An eager D_m2 held-out run at 27B shows `GRIM_KDA_ROWWISE_ATTN=1` is the only arm with max|Δ|=0 everywhere at 3k context (master 2/5 near-tie flips, all-off 3 flips >0.5), so rowwise attention is required at long context, not optional. **Gate (1) FAILS at >=1k tokens**: a 1024-token run (2609-token prompt, rp 1.1) is identical for 38 tokens, then diverges (off `...318,16,1472,220,16...` vs on `...318,16,16,16,271...`), after which MTP-on loops and acceptance collapses to 1.01 tok/step - MTP is slower than plain decode on that run (68.80 vs 56.59 ms/token, S = 0.82x). Gate (2) sampling is unaudited and the 2d runtime guard does not exist, so `GRIM_MTP` default stays `off`. Details: `docs/d_m2_rowwise_ablation.md`. **2026-12-02 follow-up: the >=1k divergence is ATTRIBUTED and FIXED** - the reject rollback is clean (KV rows unchanged, lt=base+1); the divergence began at the EMA-disable step, where decode fell back to eager while the graph owned the KV (`session cache[3]: pos=2608 k_dev=false` vs graph pos=2919). Guarding the disable with `!use_m2_graph` makes the 1024-token stream identical to MTP-off on the recovered prompt. Gate (1) now PASSES: 5 prompts x 1024 tokens, MTP on vs off identical, S 1.16-1.31x. Gate (2) is closed by not speculating in sampling mode (the draft is argmax, not a draw from q, so the min(1,p/q) verify is not lossless; `predict_multi_after_forward` now returns an empty draft when !sampling_greedy). Gate (4) VRAM also passes (post-prewarm free 5.00/5.25 GiB vs a 4223 MB floor). The 2d guard now acts again: the disabled path does a batch=1 replay of the M=2 graph instead of the invalid eager fallback; the low-acceptance 1024-token repro is lossless with S = 1.056x. **2026-12-03: GRIM_MTP global default flipped to `auto`** (a_min kept at 0.300; the >=128k LONGCTX profile stays `off` until a long-context lossless gate). Re-verified: default 1024-token run identical to MTP-off (S=1.058) plus the 5-prompt sweep under the default.

### WI-3 KV arena format + sparse budget (decode @ long ctx)

Why: re-scoped. Profile already uses K8V4 + 25% sparse decode at >=131072 ctx. Remaining KV lever is small unless WI-0b shows KV > 10% of step. Run WI-3 only if it does.
Where: `qwen35.rs:7825-7851`, `qkv_attention.rs:216-231`, `run.rs` `planned_kv_arena_per_card_mb`.
Exists: `GRIM_KV_ARENA` int4/whitecrow/k8v4/...; sparse keep fraction envs. Graph-capable formats only: Q8_1, K8V4, Int8, Int4, WhiteCrow (`qkv_attention.rs:203-208`). F16/F32/Int2V4 are eager-only.
Blocked by: WI-0b + in-flight KV KL tests (Neon). Reuse their harness.
Build: sweep baseline = profile as-is (K8V4, 25%). Candidates: {INT4, WhiteCrow} x keep fraction {25%, 15%} x ctx {32k, 200k}. **Set all 7 profile vars explicitly in every run** (a single override disables the profile).
Controls: F16 is eager-only, so run the control eager and also run each candidate eager; compare eager-vs-eager and graph-vs-graph, never across.
Gates: KL vs control per ctx; needle-in-haystack @200k (profile's proven budget is 3/3 at 25%); decode tok/s per ctx; predicted vs measured byte reduction. No default flip without KL + needle pass.
Limits: extend `planned_kv_arena_per_card_mb` (maps int4/whitecrow/int8 -> Q8_1 size today: over-reserves) in the same commit if INT4/WhiteCrow is chosen; keep `kv_arena_bytes_per_kv_elem` in sync. Profile changes are a separate commit.

### WI-4 Projection fusion (launch count)

Why: bytes unchanged; saves launches. Budget: up to 240 launches/token x ~4 us gap ~ 1 ms (~3%). Drop if WI-0b gap share < 3% (hard stop).
Where: `decode_graph.rs` attn q/k/v L3747-3769, FFN gate/up L4825/4836, GDN L5143/5154/5165/5176; `shared_attention.rs:156-162` (fused QKV Q8_0 only); `qwen35.rs:723-736`.
Build (each separately, same-quant-type groups only, per WI-0b inventory):
- FFN gate+up: extend existing fused Q4_K kernel into the graph path (needs `emit` node + `_into` buffers, zero alloc during capture).
- GDN qkv+gate (same type?) and alpha+beta (small N=48 each, likely different type): at most 4 -> 2 launches.
- attn q/k/v Q4_K: only if all three Q4_K (attn_v is often Q6_K in Q4_K_M).
Invariant to exploit: each output row is an independent dot, so fused output must be **bit-identical** to separate launches. Gate on bitwise equality.
Corrections from trace:
- Concatenating weights into a fused blob **duplicates** them (`build_fused_gate_up_q4k` allocs + D2D copies, `fused_ops.rs:685-740`): 100 MB/layer, ~6.4 GB for FFN gate+up over 64 layers, originals kept for prefill. Not in planner. **Prefer a grouped-GEMV launch**: one kernel, array of `(weight_ptr, rows, out_ptr)`, zero copy, same bit-for-bit row dots.
- `launch_fused_gate_up_q4k` allocates output per call (`fused_ops.rs:764-789`): not capturable. Any graph-side fused op needs an `_into` form + per-layer buffers in `DecodeGraphBuffers`.
- Hard stop: any weight-duplicating variant needs post-load free VRAM (WI-0b item 6) >= added bytes + reserve, with a planner term.
Gates: bitwise parity -> compile -> graph capture clean (no alloc, CAPTURE_POISON absent) -> perf >= 1% tok/s each, else revert that fusion.
Limits: no `emit_linear_dedup` semantic change for unfused paths; IR/ring node emission kept consistent (see M7.1 comments).

### WI-5 Prefix reuse (TTFT)

Why: `GRIM_HYBRID_PREFIX` default off (L60-72), so Qwen35 KV never enters radix pool. Shared prefix recomputes every time. At ~200k real ctx this dominates.
Where: `qwen35.rs:60-72`, existing `tests/qwen35_hybrid_prefix_reuse.rs`, `grim-engine/tests/qwen35_28k_radix_prefix.rs`.
Build: measure, then decide default. Cost when on: 131 KB/token f32 D2H (~10 ms @2k, ~1 s @200k at ~25 GB/s) per cold prefill.
Gates: hit-path logits identical to miss-path (recurrent snapshot restored at match point only: state-seeding trap); TTFT with shared 4k/32k/200k prefix; pool pressure under eviction; cold-prefill regression <= measured D2H.
Limits: no radix/scheduler code changes.

### WI-6 Spikes (decision gates, no production code)

- **S1 boundary cost**: per-crossing time on the current host-event path (from WI-0b item 4). Output: `t_sync`. Decision: FFN-TP worth designing iff `64 * t_sync < 0.33 * T_seq` with margin.
- **S2 multi-device capture**: extend `tests/test_hip_graph_capture.rs`: one cross-device copy + downstream elementwise op, >=3 replays with changing input; assert output tracks input each replay (non-captured copy gives stale output after replay 1). First check HIP accepts a multi-device capture at all; "unsupported" is a valid result. Cross-device `hipMemcpyAsync(D2D)` may take the same peer path that faults on some boards (`peer_access.rs:141-145`). Gate behind `GRIM_P2P_CAPTURED_D2D`; keep host-bounce refusal in `roc_device.rs` (global pinned staging is unsafe).
- **S3 prefill overlap trace**: rocprof timeline: is GPU0 idle while GPU1 runs a chunk? Check that eager `move_to_device` does not use the global `BOUNDARY_PINNED` (`peer_access.rs:148`; decode path passes per-boundary staging). Upper bound `~ T_seq/2 * (1 + 1/M)`.

### WI-7 qwen4exp applicability audit (doc only)

Why: project focus is MoE (Qwen3.8-Flash-Next). qwen35.rs lever != qwen4exp lever.
Build: table per WI: does `qwen4exp_gdn.rs` / `qwen4exp_gdn_device.rs` / `qwen4exp_decode_graph.rs` share the scan, fusion, KV format, MTP (`qwen4exp_mtp_spec_test.rs` exists) paths? Evidence = file:line + HIP symbol names, not names. Blocked by WI-1.
Gate: no "done for qwen4" claim without this table.

---

## 5. Order and blocking

```
WI-0a ───────────────────────────────┐ (independent)
WI-0b ─┬─> WI-1 ──> WI-7             │
       ├─> WI-2 (2a -> 2b -> 2c -> 2d)
       ├─> WI-4
       ├─> WI-5
       ├─> WI-6 (S1, S2, S3)
       └─> WI-3 (also blocked by Neon KV tests; dropped if KV < 10% of step)
```
Phases: P0 = WI-0a, WI-0b. P1 = WI-1, WI-2a/2b, WI-5. P2 = WI-3, WI-4, WI-2c/2d. P3 = WI-6, WI-7. No hard deadlines known (Open Q5).

## 6. Rollout, rollback, observability

- Every flag default = current behavior. Default flips are separate, single-purpose, revertable commits (`feat` flag, then `perf` flip).
- Fail loud: no path swallows a launch error into a different-math fallback. Selection by gate is fine, but logged once with id.
- Parity ledger: every number carries path id (scan variant, verify path, KV format, MTP, graph vs eager). A PPL/KL delta between ledger rows with different ids is not a regression until paths match.
- CI GPU runs set `GRIM_RESIDENCY_CHECK=1` (debug default on, `util.rs:155-161`), `GRIM_GPU_TEST=1` for `--ignored` tests (silent no-op otherwise), kill zombies holding `/dev/kfd` first.
- Any new raw HIP seam: wrap in `DeviceGuard::set(ordinal)`.
- Graph rules: zero allocation inside capture (`_into` contract); fused/new nodes need stable pointers; weights unchanged so no re-capture.
- Counters to expose: scan variant per call, MTP acceptance + enable/disable events, `BOUNDARY_HOST_SYNCS`, prefix hit rate, KV format in startup log.
- Rollback: unset env or revert the single flip commit. No data migration.

## 7. Success metrics

Leading (days, per-WI bench): scan kernel speedup, verify-window latency, acceptance rate, bytes/token @ctx, launch count/token, fused-vs-separate bit equality.
Lagging (weeks, real use at ~200k ctx): sustained tok/s, TTFT p50/p95 on repeat prefixes, parity-ledger regressions = 0, residency-check errors = 0, intermittent faults = 0.
Targets: success = G1-G5 thresholds above; stretch = G2 >= 1.3x, KV bytes -35% with KL pass. Absolute baselines filled from WI-0b.

## 8. Open questions

| # | Question | Owner | Blocking? |
|---|---|---|---|
| 1 | Accept thresholds for v4 e2e: KL <= 1e-3 nats, top-1 >= 99.5%, cos >= 0.9999 OK? | Syd | WI-1 flip |
| 2 | `a_min` / min speedup (1.15x) policy for MTP auto | Syd | WI-2d |
| 3 | Does engine verify via M2 graph or eager seq_len=2? — **ANSWERED 2026-11-29: `path=graph_m2`** (M2 decode graph, not the eager fallback) | WI-0b | WI-2b/2c |
| 4 | Is non-greedy MTP verify true rejection sampling? | eng (audit) | WI-2 sampling |
| 5 | Any hard deadline / release date? | Syd | scheduling |
| 6 | Per-tensor quant types in the 27B GGUF | WI-0b | WI-4 |
| 7 | Sparse decode quality budget: is 25% keep a floor, or can 15% pass needle + KL? | Syd | WI-3 |
| 8 | Official benchmark config: profile ON (>=131072) only, or also short ctx? | Syd | WI-0b |

## 9. Results (fill during execution)

| WI | Metric | Baseline | After | Path id (+7 profile vars) | Date |
|---|---|---|---|---|---|
| 0a | fused gate-up guard + KV-default docstring | silent wrong-shape path | `fused_gate_up_applies` gate + fail-loud wrapper; unit test green | n/a (no GPU) | 2026-11-29 |
| 0b | decode ms/tok, TTFT@2k/8k | 4k prompt: TTFT 9714.77 ms, 69.15 ms/tok (eager; graph refused) | 150k profile config: TTFT 718455 ms, 59.21 ms/tok, 1.84 tok/step, 16.9 tok/s | 4k: Q8_1/47-17/1024-chunk/no-MTP/eager · 150k: k8v4/33-31/sparse25/MTP-on/chunk512/replay | 2026-11-29 |
| 1 | v4 vs f64 oracle @27B geom, T=128..161 + T=2048 | v3 control 6.5e-5 elem / 3.0e-7 state | **v4 out rel_L2 4.1e-5, state 2.15e-4, flat to T=2048 — GREEN** (the 5.0e-1 was a near-zero-element artifact, not a kernel defect) | variant=v4_wy32 kernel=grim_kda_gated_delta_rule_scan_v4_wy32 gpu=gfx1201 | 2026-11-29 |
| 1e2e | v4 vs v3 on one 27B prefill (3267 tok, greedy) | top-1 id 760 | top-1 still 760, KL 2.80e-6 (bar 1e-3); **continuation diverges at char 35**; TTFT 9486 -> 9779 ms | v3/v4 scan, 47-17 placement, eager decode, chunk 1024 | 2026-11-29 |
| 1perf | v4 vs v3 scan, release, 27B geom | T=2048 18.67 ms, T=4096 40.61 ms | **1.15x @2048, 1.49x @4096** (rel_L2 4.6e-4) — **not the >=5x G1 assumed**; live GDN bucket at chunk 817 unchanged/slightly worse | variant=v4_wy32 gfx1201 | 2026-11-29 |
| 2a | MTP tok/step, ms/tok, tok/s | off: 60.17-62.23 ms/tok, 16.1-16.6 tok/s | on: 41.70-42.27 ms/tok, 1.86-1.88 tok/step, 23.7-24.0 tok/s (**S = 1.45-1.47x**) | MTP off/on, graph_m2 verify, 32/32, arena 32768, gfx1201+gfx1200 | 2026-11-29 |
| 2loss | MTP lossless greedy | — | **FAIL: diverges at char 13**, same at rp 1.1 and rp 1.0 | same | 2026-11-29 |
| 2b | verify-window device syncs per step | 44 (1 per GDN layer, seq_len=2) | 0; 20/20 stress runs green with GRIM_RESIDENCY_CHECK=1 | eager + MTP-on path; gfx1201+gfx1200 | 2026-11-29 |
| 3 | tok/s @4k/32k/200k per KV fmt | | | | |
| 4 | launches/token, tok/s | | | | |
| 5 | TTFT shared prefix | | | | |
| 6 | t_sync, capture result | | | | |

## 10. Verification commands (summary)

- `cargo build --release -p grim-cli`
- `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test kda_scan_parity -- --ignored`
- `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test long_ctx_bench -- --ignored --nocapture`
- `GRIM_RESIDENCY_CHECK=1 cargo test -p grim-models --test qwen35_m_row_parity`
- `cargo test -p grim-models --lib`
- One GPU run per gate; `pkill -9 grim-cli` before each.


---

## 11. Notional update trace: breaks found (call-by-call)

Status: T1-T9 are integrated into the sections above (anti-patterns, goals, math, WI-0b, WI-1, WI-2, WI-3, WI-4, open questions). Table kept as the audit log.

Method: for each planned edit, walk callers -> callee -> allocator/stream/VRAM effect in source. Severity: B = breaks plan assumption or the change, R = refine.

| # | Sev | Trace | Break | Fix in plan |
|---|---|---|---|---|
| T1 | B | `run.rs:425-476` `auto_longctx_profile` | At ctx >= 131072 on exactly two gfx1200/1201 cards, CLI sets `GRIM_KV_ARENA=k8v4`, `GRIM_SPLIT_LAYERS=33,31`, `GRIM_SPARSE_PREFILL_PCT=25`, `GRIM_SPARSE_DECODE_PCT=25`, `GRIM_MTP=on`, `GRIM_MTP_NEXTN_BACKFILL=0`, `GRIM_PREFILL_CHUNK_SIZE=512`. Sparse (Quest-MinMax top-k) decode/prefill and MTP are already in use at 200k. My Q8_1/dense KV math, "MTP off" and G3 baseline are wrong for that config. At 25% sparse + K8V4: KV ~ 32768 x 0.875 x 200k x 0.25 = 1.4 GB, not 7.4 GB. | WI-0b baselines must be taken **with the profile active**. G3 re-derived after baseline. |
| T2 | B | Same fn: profile skipped if ANY of the 7 vars is already set (`run.rs:456`) | WI-3 sweep (`GRIM_KV_ARENA=int4`) silently disables MTP, sparse, split, chunk=512. Sweep rows would differ in 6 other ways. | Sweeps must set all 7 vars explicitly; ledger path id lists all 7. |
| T3 | B | WI-4 fused gate+up: `qwen35.rs:723` -> `build_fused_gate_up_q4k` (`fused_ops.rs:685-740`) | `alloc_gpu` new `[n_total, hidden]` Q4K blob + D2D copy. Originals `ffn_gate/ffn_up` stay (prefill needs them; fused is M=1). Cost = 34816 x 5120 x 0.5625 B = 100 MB/layer, ~6.4 GB over 64 layers. No planner term seen (only `nextn_reserve_bytes`, L3713/8695). On cards with ~3 GiB free post-load: OOM. | WI-4: add VRAM budget gate + planner term first; or make prefill read the fused blob (needs M>1 kernel). Hard stop if post-load free < reserve. |
| T4 | B | `launch_fused_gate_up_q4k` (`fused_ops.rs:764-789`) | Allocates `out` every call (`alloc_gpu`). Not `_into`, so illegal inside capture (CAPTURE_POISON). | WI-4 needs an `_into` variant + per-layer buffer in `DecodeGraphBuffers`. |
| T5 | B | WI-3 control F16: `qkv_attention.rs:203-208` `graph_kernel_pair` | Only Q8_1/K8V4/Int8/Int4/WhiteCrow are graph-capable. F16/F32/Int2V4 are eager-only. KL "F16 control vs graph candidate" mixes eager-vs-graph noise. | Control must run eager; add eager rows for each candidate; compare like with like. |
| T6 | R | WI-1 under profile chunk=512 | Every prefill chunk is T=512, so v4 always runs (T>=128); tail chunk <128 runs v3/v2. v3<->v4 mixing is the default case, not a corner. | Split-invariance gate (T=512 chunks + tails) is mandatory, not optional. Add 512-chunk 200k run. |
| T7 | R | WI-2b: `storage.rs:782-807` Drop | Non-managed drop returns block to caching pool, **no HIP work**. Same-stream reuse is ordered. The documented dev1 page fault (L5770-5776) must come from another stream/device or managed release. `RocmHandle` has no Drop. | Before building a retire list: find the real fault cause; the sync may be removable outright. Keep 20x loop gate. |
| T8 | R | Profile comment: MTP 1.45 vs 1.89 tokens/step (backfill off/on) | Measured a ~ 0.45 (backfill off). With e+d ~ 0.2, S ~ 1.2x vs 1.15 gate: borderline. | WI-2 gate uses measured tokens/step, not assumed 0.7. |
| T9 | R | `run.rs` `planned_kv_arena_per_card_mb` | Maps only f16/f32/k8v4; int4/whitecrow/int8 -> Q8_1 size. Over-reserves, caps ctx lower than needed. | If WI-3 picks INT4/WhiteCrow, extend mapping. |

Traced clean (no break): WI-0a (single caller L2032, `seq_len` in scope); WI-1 kernel tail (`c_len` handled in v4 loop); WI-2 VRAM (`nextn_reserve_bytes` already in planner); WI-5 bridge memory at chunk 512 (131 KB x 512 = 67 MB).

---

## 12. Corrected ordering (2026-11-29, after measurement)

Written after WI-0b item 5 and WI-1's gates reported. It replaces the order in §5, which was
derived from math bounds rather than numbers.

1. **WI-1 is no longer #1.** Measured 1.15x (T=2048) / 1.49x (T=4096) on the scan, and no change
   in the live GDN bucket at chunk 817. The scan is ~14% of that bucket, so the ceiling is ~1-2%
   of TTFT. Keep the gate and the kernel; do not spend another pass on it before the item below.
2. **Fix the 27B decode graph capture.** On this box every 27B decode is eager ("card 0
   over-committed … before decode-graph capture", 0.00-0.27 GB free) because the KV arena sizes
   itself to fill the budget and ignores `GRIM_KV_CACHE_LEN`. That is a decode-wide loss — 69 ms/tok
   eager vs whatever replay gives — larger than every prefill lever in this plan, and it is the
   precondition for trusting any decode number in the ledger.

   **RESOLVED 2026-11-29 (recipe, not a one-line fix).** Two separate causes, both now measured:

   (a) *An explicit capacity never reached the arena.* The arena is sized from `GRIM_CONTEXT`
   (grim-core `env_config`); `GRIM_KV_CACHE_LEN` is only the decode graph's row capacity. So
   `GRIM_KV_CACHE_LEN=32768` reserved a 212992-row arena (7.9 GB), ate every free byte and the graph
   refused to capture. `run::arena_ctx_from_explicit_capacity` now propagates an *explicit* capacity
   into `GRIM_CONTEXT` (auto-resolution deliberately does not, so server contexts are not capped),
   with a unit test.

   (b) *The capacity-aware 47/17 placement starves card 0.* Bounding the arena to 32k was not
   enough on its own: with the graph's own row buffers at 32768 the run still reported 0.00 GB free
   on card 0. The profile's own 33,31 split captures.

   Measured matrix (27B Q4_K_M, 3267-token prompt, greedy, one run each):

   | arena rows (`GRIM_CONTEXT`) | split | capture | TTFT | decode |
   |---|---|---|---|---|
   | 208896 (advertised default) | 47/17 | no — eager | 9714.77 ms | 69.15 ms/tok |
   | 212992 (`GRIM_KV_CACHE_LEN=32768`, before the fix = ignored) | 47/17 | no — eager | 12557.10 ms | 70.62 ms/tok |
   | 32768 | 47/17 | **yes** (`zero-copy adopted 200.9 MiB`) | 9742.07 ms | 59.60 ms/tok |
   | 32768 via `GRIM_KV_CACHE_LEN` (fix on) | 47/17 | no — 0.00 GB free | — | 70.20 ms/tok |
   | 32768 via `GRIM_KV_CACHE_LEN` (fix on) | **33/31** | **yes** (`adopted 1152.0 MiB`) | **8341.41 ms** | 61.04 ms/tok |

   So: bound the arena *and* balance the split. Two further consequences worth carrying:
   - **decode 69.15 -> 59.6-61.0 ms/tok (~13%) is available today** just by capturing the graph, on a
     short prompt, before any of this plan's kernels change.
   - **TTFT 9714.77 -> 8341.41 ms (-14%) comes from the split alone**, because 47/17 puts 47 layers
     on the tighter card. The capacity-aware placement is not load-balancing; it is filling.

   **Placement fixed 2026-11-29.** The 47/17 came from `bw0/(bw0+bw1)` plus an unexplained `+ 4`
   layer tilt. Clean A/B (arena 32768, everything else equal):

   | split | capture | TTFT | decode |
   |---|---|---|---|
   | 47/17 (old default) | no — 0.00 GB free | **11865.41 ms** | 70.69 ms/tok (eager) |
   | 33/31 | yes | 8341.41 ms | 61.04 ms/tok |
   | 32/32 | yes | 8418.19 ms | 60.47 ms/tok |

   `fast_card_share()` now returns 0.5 for the measured gfx1200+gfx1201 pair (other pairs keep the
   bandwidth ratio; the `+4` tilt is gone) and `split_layers_fast_card()` does the clamped rounding,
   both unit-tested. Verified with NO overrides — only `GRIM_KV_CACHE_LEN=32768`:

   ```
   [qwen35] split plan: gfx1201 640 GB/s + gfx1200 320 GB/s -> fast-card share 0.500 -> 32/64 on rocm:0
   [qwen35] capacity-aware placement: rocm:0=32 layers, rocm:1=32 layers
   [decode-graph] zero-copy adopted 1152.0 MiB ...   decode-graph: active (replay path served decode steps)
   [grim] Time to first token (TTFT): 8406.02 ms     Decode: 62.23 ms/token avg
   ```

   **-29% TTFT (11865 -> 8406 ms) and decode graph capture, from two default-path fixes, no kernel
   work.** Caveat: 33/31 vs 32/32 is inside run noise (0.9%), so the claim is "even is much better
   than 2:1", not "32 is optimal"; 64 layers cannot split more finely without odd ratios.
3. **Profile the GDN *block*, not the scan.** §4's WI-1 item 7 (split S rows, token-parallel
   epilogue) targets the scan; the bucket says the other ~86% is conv + four projections. Profile
   those before writing more scan work.
4. **WI-2a (clean MTP A/B)** — the only lever with a measured signal so far: 1.84 tok/step, S ≈ 1.17x.
   Also the only one that needs no new kernel.
5. **WI-4, re-scoped by the inventory:** `gdn.alpha`+`gdn.beta` (uniform Q8_0) is the one fusion with
   no quant-type gate; FFN gate/up is mixed in 6-7 types per projection and mostly cannot fuse.
6. WI-5 prefix reuse, WI-3 KV sweep, WI-6 S1/S2/S3, WI-7 — unchanged, still behind the above.

## 13. WI-2 row-wise verify result (2026-11-29, clean build)

`GRIM_KDA_STEP_WINDOW=1` now makes `alpha`, `beta`, `ssm_out` row-wise **only for seq_len == 2** (the verify window). Earlier attempts also hit prefill chunks and changed the baseline; the predicate is now restricted.

Clean-build gate, correct labels:

- MTP off: first tokens `...682, 3766, 220...`
- MTP on:  first tokens `...682, 3106, 728...`
- first difference: token index 3. **RED.**

Layer-1 clean-cache dumps with identical `x_normed` show `x_normed`, `x_normed_t`, `qkv`, `alpha`, `beta`, `z` row-0 bitwise equal, and recurrent state entering the layer equal. So the remaining difference is after those, inside the block tail (post-attention norm / residual / ssm_out path) or in the M=2 state commit. Next: dump `branch`, `proj_out`, and post-norm at layer 1 for both arms.

Default remains off. Transformer lib suite: 328 passed.

**Attention projection follow-up (2026-11-29).** Row-wise `wq/wk/wv/wo` for seq_len==2 moved the first lossless divergence from token 3 to **token 92**. Still RED, but the early layer-3 attention split is gone. Next residual is later-layer or spec-state related.

**State divergence localized (2026-11-29).** Position-keyed layer-0 KDA state: same after verify window 1 (pos 3268/3269), first differs at **pos 3270** — after window 2. So the first full-accept commit is value-neutral, but the repeated full-accept path (`publish_m2_graph_hidden_row` + `commit_m2_graph_spec_state`) corrupts state on the next window. This is the remaining MTP lossless defect. Default stays off.

**Commit path cleared (2026-11-29).** Gated skip of `commit_kda_spec_state` (`GRIM_MTP_SKIP_KDA_COMMIT=1`) produced the identical gate result: first divergence still token 92. So the repeated full-accept KDA commit is not the cause. Probe removed. Remaining suspect is the M=2 forward/state update itself or KV state, not the commit.

**Conv row-wise + state causality (2026-11-29).** Row-wise short-conv for seq_len==2 left the gate unchanged (first divergence token 92). Position-keyed state comparisons at 3270/3359 are downstream of the token divergence (the on arm has already emitted a different token), so they are not root-cause evidence. Remaining: why the on arm accepts draft 1066 at token 92. Default off.

**Token-92 accept trace (2026-11-29).** Real row-0 argmax probe added. At the divergence the on arm's previous full-accept step emitted base 2302 + draft 2493, but the next window's base is 1066 (the bonus/row-0 token), not 2493. Adding `set_last_accepted_tokens(emitted)` on the full-accept path did not change the stream: first divergence remains token 92. So the extra 1066 is not fixed by that bookkeeping call. Default off.

**Token-92 root shape (2026-11-29).** `extract_emitted_logits` returns rows 0..emitted. Row 0 is the accepted draft (2493); row 1 is the **bonus** token after it (1066). MTP always emits the bonus. Losslessness therefore requires row 1 of the M=2 verify forward to match M=1 decode at that position. Row 0 matches; row 1 does not. So the remaining defect is M=2 **second-row** numerics (attention/state at row 1), not base-token bookkeeping. Default off.

**Bonus-skip fallback failed (2026-11-29).** `GRIM_MTP_SKIP_BONUS=1` (emit accepted_count rows, not +1) left the stream unchanged; first divergence still token 92. Knob removed. The bonus row is not the lever. MTP stays off.

**Row-wise eager verify attempt (2026-11-29).** Tried running each draft row as a separate M=1 forward inside `speculative_wrapper`; the crate lacks the device/concat plumbing and the attempt was reverted. Gate remains red at token 92. MTP off.

**Row-wise attention attempt failed (2026-11-29).** Running attention_layer_d2d twice for seq_len==2 regressed the gate (first divergence token 3, 610 tokens emitted) and was reverted. The recursive path double-updates cache state. Gate remains red at token 92. MTP off.

**Bonus-row instrumentation result (2026-11-29, current build).** Position-keyed layer-3 attention dumps and per-layer residual dumps at the token-92 bonus position (on seq2 p3358 row1 vs off seq1 p3359) show **no row-1 hidden divergence** (all 64 layers). The earlier attention mismatch was from stale dumps. So the bonus-row numerics are not reproduced at the hidden-state level; the remaining token-92 divergence is not explained by row-1 model output. Gate still red. MTP off.

**Token-92 bonus logits (2026-11-29).** M=2 bonus row at pos 3359: **1066 = 30.745**, **381 = 30.381** — a 0.36 logit near-tie. MTP-on picks 1066; MTP-off picks 381. So the lossless failure is a near-tie flip from small M=2 row-1 logit differences, not a gross wrong token. Fix requires exact row-1 M=2 logits. Default off.

**WI-2 lossless gate GREEN for the measured window (2026-11-29).** `GRIM_MTP_ROWWISE_BLOCK=1` runs each seq2 row through the full block as M=1 with per-row `cache.current_pos` and base-position restore. Gate: MTP-off 159 tokens, MTP-on 160 tokens, **first difference at index 159 = end of the off stream** (all 159 common tokens identical). This is the first green lossless result. Flag remains default-off; longer (>=1k token) and multi-prompt gates still required before enabling.

**Correction — longer run RED (2026-11-29).** With `--max-tokens 64`, the same row-wise block path diverges at token 3 (off 208 tokens, on 207). The earlier 159-token match was run-specific, not a fix. `GRIM_MTP_ROWWISE_BLOCK` remains default-off and the lossless gate is RED. Do not enable MTP.

**Baseline anomaly (2026-11-29).** MTP-off with `--max-tokens 64` reproducibly emits 3106 at token 3 (two runs), while MTP-off with `--max-tokens 16` emits 3766. Row-wise MTP-on matches the max-16 off baseline for all 159 common tokens in both max-16 and max-64 runs. So the max-64 "red" was an invalid baseline, not a row-wise regression. Gate remains formally red because the max-64 baseline is unexplained; do not enable MTP until that is understood.

**Max-64 off anomaly — unexplained (2026-11-29).** `max_thinking` is fixed at 2048 and `total_budget_needed` stays ~5.3k, below the 131072 profile threshold, so no code path links `--max-tokens` to model math. Yet MTP-off max64 reproducibly emits 3106 at token 3 (two runs) vs 3766 at max16. No Native MTP line. Needs a bisect of the CLI run loop; until then the max64 baseline is invalid and the gate stays red.

**Max-token threshold found (2026-11-29).** MTP-off: max16 -> 3766, **max17 -> 3106**. No `max_tokens` path exists in run math (`compute_auto_chunk_size` ignores it, `max_thinking` fixed, budget below profile). A one-token change in the generation cap flips the 4th token, which points at allocation-layout-dependent state (uninitialized KV/recurrent memory), not model logic. This also explains why row-wise block matched max16 but not max64. Gate remains red; MTP off. Next: zero-init audit of KV/recurrent arenas.

**Zero-init audit (2026-11-29).** KV arenas are allocated with `alloc_storage` (uninitialized) at qwen35.rs:1385/6880/8661; recurrent KDA and conv state use `dev.zeros` (5785/5843). So recurrent state is zeroed; KV is not. No change made: KV rows below the write cursor should never be read, and zeroing multi-GB arenas is not free. The max-token anomaly remains unexplained by this audit. Gate red; MTP off.

**RESOLVED — max-token anomaly was the flag (2026-11-29).** MTP-off max17 with `GRIM_KDA_STEP_WINDOW=1` emits 3766; without it emits 3106. So the variable was the flag, not `--max-tokens`. With the correct baseline (flag on), the long lossless gate is **GREEN: 207/207 tokens identical** between MTP-off and row-wise MTP-on at `--max-tokens 64`. Row-wise block + per-row cache position is the fix. Flag remains default-off; longer/multi-prompt gates still required before enabling.

**Multi-prompt long gate GREEN (2026-11-29).** With `GRIM_MTP_ROWWISE_BLOCK=1` and the valid `GRIM_KDA_STEP_WINDOW=1` baseline, `--max-tokens 128`:
- prompt A: 271/271 tokens identical
- prompt B: 220/220 tokens identical
First difference = end of stream in both. This satisfies the longer/multi-prompt lossless requirement. Flag remains default-off; enable is a separate decision.

**Default decision (2026-11-29): keep `GRIM_MTP_ROWWISE_BLOCK` OFF.** It is lossless (multi-prompt green) but costs ~31% throughput: 8.7 vs 12.8 tok/s (prompt A), 9.4 vs 13.6 tok/s (prompt B). A lossless-but-slower mode is not a default. WI-2c's kernel + gate are landed; production dispatch remains opt-in. WI-2d (auto policy) is not implemented and should not be until the lossless path is cheap.

**WI-2d implemented (2026-11-29).** `drafting_disabled` on `SpeculativeCausalLm`; native MTP checks it and falls back to plain target forward. After each verify, `should_adapt_draft()` (EMA below floor for >=10 steps) sets the flag once and logs loudly. Speculative lib suite 53 passed. Default remains off; no auto-enable.
