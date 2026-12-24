# Grim vs Radiance / Basalt / Seppia — Inkling-2-Mini and Qwen4-0 MoE audit

Date: 2026-12-21
Scope: `/drive/bigfast/grim` at HEAD `88ed79243` (local main, 33 commits behind `origin/main` `6f133022f`), working tree including uncommitted Vulkan edits. Reference sources: `old/repo/radiance`, `old/repo/basalt-main`, `old/repo/seppia`, and the reviews/plans under `old/` and `plans/`.
Method: static code and plan review, plus recorded measurements already in the repo. **No GPU test, benchmark, `rocm-smi`, or probe was run.** No files were modified.

## 0. Bottom line

1. Grim is not 2–4× slower because of one bad kernel. The measured gap on the same silicon is ~3.7× (about 31–37 tok/s on one RX 9070 XT vs Radiance's 138 tok/s on one R9700 with a different quant; Strata's 122 tok/s on the same 9070 XT with IQ3_XXS is the most alarming same-card/same-quant comparison). The causes are, in order: (a) decode is not captured on the default path / capture is fragmented; (b) verify is per-row or tolerance-bounded instead of row-shared and bitwise; (c) MTP is either off by default or net-negative because verify costs 3.3–4.0× a plain step for ~1.6 committed tokens; (d) launch and support-op amplification (quantize, column copies, fp32 GEMV, PLE, add, SiLU) plus host round-trips; (e) MoE is latency-bound (190–259 GB/s vs 580–624 GB/s roofline) with per-route blocks; (f) QSA selection is host-side with 2 syncs/layer and a 2048-token cliff; (g) PLE is per-row host reads with no prefetch. The kernels themselves are often good; the assembly and the state/verify contract are the problem.

2. There is a live critical memory-safety bug in the Qwen4 split-K attention scratch: the allocator defaults to 8 query rows, but the graph launcher does not cap `seq_len` at 8. The kernel indexes partials as `split_id * (seq_len*num_heads) + g_h`. At 14 rows with 16 heads and head_dim 256, it writes ~14.68 MB into an 8.39 MB allocation — ~6.3 MB past the end. At 32 rows it writes ~33.55 MB — ~25.2 MB past. The recorded `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` after ~3 runs and the token-0 loops are consistent with this overflow corrupting adjacent VRAM and then hitting a guard page or a live buffer. The eager path caps at 8; the graph path does not. The fix is to size the scratch from the actual `seq_len` (or cap the graph at 8 and fall back to serial/f16), with a test that runs a 14-token prefill under capture.

3. There is a second live correctness bug in Inkling-2 graph MTP: eager taps use the 1-based slot (`tap_mtp(slot_idx, ...)` after increment), while the graph taps `slot_idx - 1` (0-based). With target layers `[5,23,41,48]`, the graph taps slots 0–47, shifts every tap by one layer, and never taps 48. `inkling2_publish_mn_taps` returns early if any tap is missing, so the drafter silently keeps the previous step's taps. Graph-served Inkling MTP can draft from stale context. This is a reading-verified bug; its quality impact was not re-measured.

4. The multi-row verify default is incoherent. The production error and comment say multi-row verify is known-wrong for interior rows and should be refused by default; the predicate actually returns false (allow) by default after a claimed 13-parity-gate pass; and a local untracked pin test asserts `refused == true`, so it fails against the current predicate. Either the 13 gates fixed the interior-row bug (then the error/comment/test are stale) or the default is enabling a measured-wrong path. Pick one default, update all three artifacts, and re-run interior-row parity before shipping either state.

5. The plans are mostly roadmaps with partial implementations, not shipped features. The 2026-12-21 Seppia borrowings plan is 41/41 unchecked on main: the four seams it proposes (`prefill_chunk_cap.rs`, `hooks/proposal.rs`, `hooks/accept_graph.rs`, `drafter_seam.rs`, CUDA `conditional_graph.rs`) do not exist on main. The MTP hardening plan is approved but its HIGH/MED items are largely open; later commits landed some outcomes (verify graph default, width calibration, Qwen4 depth/fuse/partial-accept commit, 8-byte argmax) but not the exactness/rollback/calibration core. The Qwen4 memory-tiers plan is at T0 baseline 28.1 tok/s with T1–T7 open; its G1/G2/G3 targets (55/77/122 tok/s) are not met. The MoE placement plan is v12 with several arms unmeasured. `PLAN-small-m-remaining` documents Inkling M=n as not decode-equivalent, `m_cut` as prefill-only with zero callers, the autotune gate as absent, and the seed-judge policy with no production caller. The MoE matrix plan claims 281 tok/s prefill and 45 tok/s MTP decode — far below reference and still MTP-default-off.

6. The smoke test is a launch census, not a throughput measurement. The nine entries are launch counts, not times; they sum to 4,077. At the measured 17.6 µs empty-launch cost on gfx1201, 4,077 launches would cost ~71.8 ms if serialized; at a 25 ms/token the host must already pipeline at roughly 6 µs/launch. Graph replay collapses a launch to ~2.2 µs. The mix is the finding: 26.5% compute vs 73.5% support ops across the recorded top entries; Inkling's profile is ~47.75% grouped MoE and ~26% copy/fill. Every main GEMV has nearly a quantize, a column copy and an fp32 GEMV — a 3–4× amplification around each matvec. The three arms (PLAIN, MTP ONLY, MTP + WIDE SUFFIX) are byte-identical because MTP was off (`GRIM_MTP` default off), `GRIM_WIDE_SUFFIX_VERIFY` does not exist at local HEAD (its commit is on `origin/main` but not checked out, and the feature defaults off), the route counter only instruments `launch_compute_kernel`, the total-launch counter prints 0 via a `RocmDevice::new` bug, and the output has no binary/commit/env provenance or per-arm window. `[grim] decode-graph: inactive` confirms eager execution; capture never succeeded. The smoke output cannot support any throughput claim.

7. What would close the gap, in measured-leverage order: (1) make graph capture the default for both models or remove the graph machinery; (2) finish row-shared bitwise verify for M=2..5 across all formats and delete the per-row exact loop from the default path; (3) make the MTP head cheap and block-shaped (draft-vocab shortlist, device draft chain, fused head, calibrated confidence, block drafting); (4) collapse the support-op storm (fuse quantize into producers, delete per-op copies, fuse HC/norm/gate/router, extend q8_1 sharing to M>1); (5) MoE run-grouped/persistent scheduling with deterministic combine; (6) device-side QSA select and PLE prefetch/pinning; (7) one sync per speculative round with device accept/commit; (8) fix the measurement floor first. The first three plausibly move a 9070 XT into the 90–120 tok/s band; the references' 200–800 numbers add better hardware and deeper drafting on top. Do not promise 3.7× from one change.

## 1. Scope, method, and a note on the requested skills

The skill names in the request — `grim-mtp`, `mtp-tuning`, `grim-kernel`, `amd-kernels`, `rocm tuning`, and a ponytail audit/review skill — are not present in this profile's skill registry. I used the closest installed equivalents: `ai-llm-inference`, `ai-architecture-advisor`, `code-review-process`, `senior-code-critic`, `rust-development`, `rocm-doctor`, and `software-development/writing-plans`. The conclusions below do not depend on those names.

Environment caveat: local `main` is at `88ed79243` and is 33 commits behind `origin/main` (`6f133022f`). The working tree has 20 modified and 20 untracked files, mostly Vulkan backend and new tests. I audited the working tree at HEAD and checked the key items against `origin/main`. Several things that look broken at HEAD are already fixed or landed on `origin/main` (wide suffix, stream-keyed split-K scratch, grouped dot4 MoE banks, P2P seed sync, the capture-time split-K allocation). Several others persist on `origin/main` (the Inkling tap off-by-one, the split-K default of 8, the multi-row predicate contradiction). The smoke output has no binary provenance, so it is not possible to tell which tree produced it.

No GPU was used. Recorded numbers are from `docs/`, `plans/`, and test logs in the repo; I did not re-run them. The two critical code findings are verified by reading and arithmetic, not by a live fault injection.

## 2. The two models and the peers

### 2.1 Inkling-2-Mini (`models/Inkling2mini/config.json`)

- 24 hidden layers, hidden 2304, 24 attention heads / 8 KV heads, head_dim 128, GQA, sliding window 1024, short-conv kernel 4, block size 6 for attention residual blocks.
- Loop: layers 6–17 run `loop_num_passes=3`; layers 0–5 and 18–23 run once. That is 6 + 36 + 6 = **48 layer executions per token**, not 24. The HF reference has the same structure (pass 1 no messages; passes 2–3 restart from pre-loop hidden/block states and receive messages from the previous pass). No pass is redundant. `GRIM_INKLING2_NO_PASS_RESTORE` is an opt-in diagnostic that changes the semantics and is not default.
- MoE: 128 routed experts, 8 active per token, 0 shared experts, intermediate 1152, softcapped SwiGLU, router bias for top-k selection, route scale 8.0.
- MTP: 3 draft layers, block_size 8, markov rank 256, RNN hidden, target layers `[5,23,41,48]` (1-based slot numbers; slot 48 is layer 23 pass 3).
- Sizes on disk: 11 GB IQ3_S GGUF, 12.6 GB GSQ-RCO `.grim`, 19.5 BF16 safetensors, 635 MB MTP safetensors. 3072 routed experts total (24×128), roughly 12–14 GB packed at ~4 MB each.

### 2.2 Qwen4-0 MoE (`models/Qwen4MoE/config.json`)

- 40 hidden layers, hidden 2048, 16 attention heads / 2 KV heads, head_dim 256, 30 linear-attention (GDN) layers and 10 full-attention layers (full every 4th), partial RoPE 0.25, MRoPE sections [11,11,10], rope theta 10M, max position 1,048,576.
- MoE: 256 experts, 8 active per token in the config, intermediate 512, shared expert 512, sigmoid output gate, no shared-expert gate. The hard default in `qwen4exp_flash_next.rs:605` is 10; the model loader maps `num_experts_per_tok` to `qwen4exp.expert_used_count` (`model_loader.rs:681`), so the shipped 8 should override it. **Print the resolved value; if it is 10, that is a 25% expert-slot increase over the checkpoint.**
- PLE: layer 2, `ple_embed_dim` 2048, conv kernel 4, plus an 8-way row cache and batch gather.
- N-gram: 8 heads, 2048 indexer budget, compression ratio 4, indexer 4 heads / 1 KV head / head_dim 128, 128 split parts.
- Hybrid state: `hc_count` 4, `hc_lowrank` 256, linear 16 key / 32 value heads with 128 dims, FP32 Mamba state.
- MTP: 1 hybrid layer, full-attention layer type, rope theta 10M.
- Sizes: 35B total, 3B active; IQ3_XXS shards total ~37.3 GB on disk (larger than a pure 3-bit estimate; treat the on-disk size as the truth for load/VRAM, not the name).

### 2.3 The peers

- **Radiance** (`old/repo/radiance`, C++20/HIP, `libr4d` for gfx1200/1201): row-shared/block verify with accept on card, 2–8 rows per launch, direct AQL packets, graph replay, two recurrent-state copies, device QSA/indexer, unified KV groups with i8/i6r/i4r/fp8, prefix cache, KV streaming, split-K with a host-side split law and f16 partials sized to traffic, fused prologue/epilogue, persistent kernels. Published Qwen4 numbers: 138 tok/s MTP-0 / 215 at depth 2 on one 32 GB R9700 with IQ4R-V4 (not IQ3_XXS).
- **Basalt** (`old/repo/basalt-main`, C++20/CUDA): whole-window CUDA graphs, row-invariant weights, one graph, in-graph accept/commit, persistent MoE (`pk_moe`, `mid_chain`), GDN window kernels that never write state during a draft and replay accepted rows at commit, chunked prefill on 256-token grids, deterministic split-KV, pool/paged KV with sliding ring, low-bit KV ladder, T-invariant row arithmetic as an explicit contract. It is CUDA, so the transferable material is algorithmic/structural, not code.
- **Seppia** (`old/repo/seppia`, C++20/CUDA, bare-metal, zero runtime deps): Mega-Graph / one launch per round, nsys gate ≤1.25 launches/round, in-graph accept and commit, per-expert GPU LRU with fetch scratch and live/floor slots, seal2 2.41 bits/value KV and 12 formats, radix prefix, host/NVMe tiers, packed prefill and persistent MoE, DFlash2/suffix/MTP, chunked prefill at 2048–3072, zero pageable copies/allocs in decode, one sync/round. Published Qwen4 numbers: 579.4 tok/s short decode on a 4090 with UD-IQ4_XS + DFlash2 + suffix, 468.6 native MTP, 253.7 plain; Inkling-2-Mini 472.6 DFlash2 short on an RTX PRO 6000, 337.3 on a 4090, 246.0 on a 3090. Its DESIGN documents the same 48 logical Inkling visits (8 full + 40 sliding), 128 experts top-8, but adds chunked prefill, width-2/4/8 graphs with history+taps, conditional verify/accept graphs, one host sync/round, zero pageable copies/allocs, VRAM-fit context, and a per-expert GPU LRU.

The comparison must control model, quant, context, prompt set, batch, and GPU. Radiance's 138 is IQ4R-V4 on a 32 GB R9700; grim's 28.1 is IQ3_XXS on dual 16 GB 9070 XT + 9060 XT. Strata's 122.3 is the cleanest same-card/same-quant comparator: one 16 GB 9070 XT, IQ3_XXS, `--spec 4`, int8 KV, 32K resident KV. Even against Strata, grim is ~4.3× slower on dual cards.

## 3. The measured gap: what it does and does not prove

Recorded in-tree numbers (not re-run by me):

| Configuration | tok/s | Source |
|---|---:|---|
| Grim Qwen4-35B-A3B IQ3_XXS, dual 9070 XT + 9060 XT, graph | 28.1 (35.41 ms/tok), 437 GB/s GEMV, 48 GB/s active | `docs/benchmarks/2026-12-14-qwen4-moe-graph.md` |
| Grim Qwen4 graph-off baseline | 10.4 (95.92 ms/tok) | same |
| Grim Inkling-2-Mini, 1-card / 2-card | ~31 / ~14 with MTP (MTP off ~37?) | `plans/audit-grim-majesty.md` §4, §10 |
| Strata Qwen4 IQ3_XXS, one 9070 XT, `--spec 4`, int8 KV | 122.3 short / 101.9 @4K / 101.2 @16K | `plans/PLAN-qwen4-decode-ttft-memory-tiers.md:7` |
| Radiance Qwen4 IQ4R-V4, one R9700 32 GB | 138 MTP-0 / 215 depth 2 | same, `:8` |
| Avalon Qwen4, R9700, MTP | 86.6 | same, `:9` |
| Seppia Qwen4 UD-IQ4_XS, 4090, DFlash2+suffix | 579.4 short / 468.6 native MTP / 253.7 plain | `old/repo/seppia/README.md` |
| Seppia Inkling-2-Mini NVFP4+MXFP8, 4090 | 337.3 DFlash2 short / 290.3 DSpark / 207.9 plain | same |

Normalization:

- R9700 and RX 9070 XT are both gfx1201, 64 CU, 640 GB/s, 64 MB Infinity Cache. The R9700 has 32 GB vs 16 GB; that is capacity, not per-byte bandwidth. A 14.4 GB/token stream at 640 GB/s has a 22.8 ms floor (~44 tok/s). So a 40 tok/s number is near the bandwidth floor only if the step actually streams ~14.4 GB/token.
- Qwen4's measured active traffic is ~1.70 GB/token. At 28.1 tok/s that is 47.8 GB/s, versus 317 GB/s measured total GEMV bandwidth and ~640 GB/s peak. That is ~7–9× below the GEMV roofline and ~13× below DRAM peak. The step is **not bandwidth-bound**; it is launch/round-trip/compute bound. The 90–120 tok/s band at 640 GB/s implies ~6–9 GB/token, not 1.7 GB, so those reference numbers must involve a different quant/active set, a smaller effective step, or multi-card placement. Do not attribute the 3.7× to DRAM bandwidth alone.
- Inkling2's top-8 MoE path would be roughly 2–3 GB/token (dense weights + 8/128 experts), i.e. 80–120 GB/s at 40 tok/s — also not bandwidth-bound. If the all-or-nothing residency guard forces the scalar host path, or if the engine streams all 128 experts, the step can approach 11 GB/token and become bandwidth-bound. The routing trace is required to distinguish "top-8 fast path" from "all-experts or host fallback."
- The 9070 XT's 64 MB Infinity Cache gives ~1448 GB/s for working sets ≤48 MB, but a 20B-class model's weights do not fit; the relevant number is DRAM ~645 GB/s. A small-working-set microbenchmark says nothing about decode.

Conclusion: the gap is real and largely fixable in dispatch/verify/host overhead, but any claim that it is "one kernel" or "pure bandwidth" is wrong. The same-silicon 3.7× is mostly overhead; the cross-engine 200–800 numbers are mostly hardware + quant + drafting + graph maturity.

## 4. Inkling-2-Mini: full path

### 4.1 Model construction and the 48-pass loop

The ROCm path is `forward_rocm` (`inkling2_loop.rs:6723`), described as 100% GPU-resident with zero per-layer host activation bounces. It allocates `total_slots = loop_start + (loop_end-loop_start)*passes + (num_hidden_layers-loop_end)` = 48 slots, creates per-(layer,pass) KV arenas and four short-conv rings per slot, and runs pre-loop, three loop passes with message gates and pre-loop state restore, then post-loop. The eager path at `9033-9110` mirrors it.

The CPU fallback (`inkling2_loop.rs:1-15`, `8879+`) has no KV and recomputes the whole prompt per token — O(n²) decode. It is a correctness fallback, not a performance path. Any deployment that accidentally lands on CPU/Vulkan gets quadratic decode and silent MTP loss.

### 4.2 Attention and recurrent state

The geometry is GQA 24/8, head_dim 128, sliding window 1024, short conv k=4, attention residual blocks of 6, block states and message gates across loop passes. The graph adoption/rollback design is thoughtful: per-replay ring snapshots, zero-recompute rollback for accepted prefixes, clean stop at context capacity, fail-closed on host-resident experts, and per-(layer,pass) KV/conv state. The 8 full + 40 sliding slot structure (Seppia's description) matches the 48 visits.

The remaining attention issues are operational, not structural: the graph is capped at f32 KV (K8V4 is opt-in/unvalidated), `kv_cap ≤ log_scaling_n_floor` (8192), no host experts, and 256 MiB scratch; default graph context is 4096. At 8k–1M context the user loses the fast path or gets a clean stop. The graph can span at most two segments; segment placement is opt-in by default for Inkling (`GRIM_INKLING2_CAPTURE_PLACEMENT`), so the default may not capture at all.

### 4.3 MoE: top-8, but an all-or-nothing residency cliff

The router is a sigmoid top-8 with bias for selection and unbiased weights for the combination (`inkling2_loop.rs:3863-3898`). The fast grouped NVFP4/IQ4NL path runs 8 ids per token, two grouped GEMVs per token per GPU tier, no D2H router sync, no per-expert launches (`5888`, `6007`, loops at `5942`/`6083`). That is the right design.

The catch is coverage: the fast path requires `nvfp4_cover == 128` or `iq4nl_cover == 128` (`5860-5900`). If **any one** of the 128 experts is in the host tier, the whole layer falls back to a scalar host path that D2Hs the router ids, syncs, and dequantizes expert planes per token (`6155-6185`; `moe_batch` guard at `4160-4180`; dequant at `2405`). There are 3072 experts × ~4 MB ≈ 12–14 GB. Default auto-enroll is 30% GPU0 / 70% GPU1 (`2808-2830`), and the graph refuses to attach if any layer has host-resident experts (`7520-7640`). This is a real cliff, not bandwidth: one offloaded expert turns a GPU grouped GEMV into CPU dequant + GEMV for the entire layer, every token. The fix is per-expert dispatch: run the banked experts in the grouped kernel and dispatch only the host experts separately (or promote them), never fall back the whole layer.

Prefill is asymmetric: the ROCm prefill loops `for s in 0..seq` through per-token grouped MoE GEMVs (`5942`, `6083`), while the expert-batched algorithm exists only in the CPU `moe_batch` (`4145-4314`) and is not wired to GPU. For a 4k prefill × 48 layer executions this is tens of thousands of launches and a latency-bound path (190–259 GB/s vs 580–624 GB/s roofline). A GPU batched grouped MoE (jobs per expert, `[m_e, hidden] × W`) is the missing piece; keep the per-token path for seq==1.

### 4.4 Prefill

The engine default is a single full-prompt forward (`engine/core.rs:309`). `GRIM_PREFILL_CHUNK_SIZE` is a CLI/VRAM-planning knob (`run.rs:568-590`), not an engine chunk loop I found. One 48-pass forward over the full prompt pays O(N²) attention per pass and large activations; TTFT and peak memory grow ~N² in attention and N in passes. Seppia chunks at 2048–3072. The model already supports positions and `skip_output_projection`, so an engine chunk loop that appends per-pass KV and skips the head on intermediate chunks is feasible. This is a TTFT/peak-memory problem, not a decode-tok/s problem, but it dominates time-to-first-token for long prompts.

### 4.5 Decode and the graph

Decode is 48 layer executions per token, plus attention/recurrent/MLP/scov work, plus the MTP head when active. The graph constraints are strict: f32 KV (K8V4 opt-in/unvalidated), kv_cap ≤ 8192 (default 4096), no host experts, 256 MiB scratch, two segments max, clean stop at capacity. The default is eager unless placement/capture is enabled. The smoke test prints `decode-graph: inactive`, which is consistent.

Even when eager, the default D2Hs the full logits every step: ~804 KB/token for a 201,024-float vocab, plus host argmax/softmax (`7187-7190`, `7239-7241`). The graph also D2Hs `head_output` (`decode_graph.rs:19778-19790`). A GPU `argmax_top1_prob_f32` helper exists (`attention_ops.rs:4469`) but is wired only to Qwen35 (`qwen35.rs:4525`), not Inkling. Returning 8 bytes instead of 804 KB is a low-effort, clearly positive change.

MTP taps are captured and D2H'd for all seq rows and cloned into `prefill_taps` (`7146-7170`): 4 × seq × 2304 × 4 B ≈ 37 MB at 1k, ~302 MB at 8k, plus a host MTP KV (~24 KB/token). At 1M context this is unscalable. Keep taps/MTP KV device-resident; D2H only the final row; seed MTP KV on-device.

#### Critical Inkling graph MTP tap bug

Eager taps after increment:

- pre-loop: `slot_idx += 1; tap_mtp(slot_idx, ...)` (`6941`, `7002`, `7072`, `7111`)
- loop passes: same pattern (`7002`, `7072`, `7111`)

Graph taps before the target lookup:

- `capture_mtp_tap(slot_idx - 1, ...)` after increment (`8114`, `8203`, `8280`, `8322`), closure at `8011` matches `mtp_tap_targets` (the MTP head's `target_layer_ids`, `[5,23,41,48]`).

With 48 slots (0-based 0–47), the graph never taps 48. It also taps one slot lower than eager for every target, so it reads the wrong hidden state for 5/23/41. `inkling2_publish_mn_taps` (`8767-8792`) returns early if any tap is None, leaving `last_mtp_hiddens` at the previous step. The drafter then drafts from stale or wrong context. The CPU path writes only slot 48 into `captured_mtp_hiddens` and never populates `last_mtp_hiddens`, so CPU/Vulkan MTP returns empty drafts silently.

Minimal fix: unify on one slot convention (use 1-based slots in both, or 0-based in both with a load-time assert that `taps.len() == ntaps` and each target maps), publish only when all taps are present (else log/error, not silent stale), and add a graph-vs-eager tap dump test.

#### Multi-row verify: a live default/contradiction

At `decode_graph.rs:19636-19652`, the error and comment say multi-row verify is measured wrong for interior rows at every width ≥2 (2.14e-1 row-0 anchor, 8→7 2.77e-1 with an argmax flip, 7→6 2.1e-1) and should be refused by default. At `19798-19815`, the predicate returns false (allow) by default, with a comment claiming 13 parity gates passed. The local untracked `inkling2_verify_guard_pin.rs:11-13` asserts `refused == true`, so it fails against the predicate. The 13 parity gates may have fixed the bug; if so, the error/comment/test are stale. If they did not, the default is enabling a known-wrong path. Either way the code is incoherent. Resolve by: (a) re-running interior-row parity (row 0 vs last row, all formats M=2..5); (b) if it passes, flip the error/comment/test to allow and document the evidence; (c) if it fails, flip the default back to refuse and keep the MTP adapter on per-row verify. Add the interior-row assertion as a permanent gate.

### 4.6 MTP/DSpark

The head is loaded whenever `ws.has_tensor("mtp.fuse_weight")` (`3723-3743`), with no env gate; the shipped `.grim` has ~54 `mtp.*` tensors including a 4×4 fuse weight, ~0.9–1.0 GB f32 resident even with MTP off. Drafting is gated by `GRIM_MTP` default `"off"` (`run.rs:516`, `2594-2598`, `2725-2775`). MTP is `.grim`-only; the standalone GGUF `dspark-*` sidecar has no Rust loader path. The loader also degrades silently to `None` on load failure.

Drafting: 3-layer DFlare head, block size 8, Markov rank 256, greedy-only. The device drafter is opt-in (`GRIM_DRAFT_DEVICE=1`) and still has ~30 blocking host trips per forward, with host ctx mix, RoPE, attention, and SwiGLU; recorded acceptance 0.33 device vs 0.67 host. The host path is the default.

Verify: per-row M=1 loop for 2–8 rows by default; M=2 bitwise, M=3/4 tolerance-bounded (KDA 1e-3, ShortConv 2e-1), M=5 only for IQ3_XXS in the kernel parity suite. The exactness gate is red: Inkling spec-vs-plain 23/23 hard, top-2 gap up to 4.04 nats, 14 vs 31 tok/s with MTP, verify 107–131 ms vs 32.4 ms plain for ~1.6 committed tokens. The recorded recommendation is keep `GRIM_MTP` off for Inkling; re-validate at HEAD because the 2026-12-21 commits landed the verify graph, width calibration, and Qwen4 depth rollout, but no post-change Inkling outcome gate exists.

Rollback/accept: `keep` is ignored in `inkling2_rollback_mn` (`8758-8760`); D4 full-accept can double-advance when the adapter already advanced but reports graph-serve; the new test covers only the pure function. `mtp_rollback_honesty` is 5/5 at HEAD on a CPU mock with no GDN/hc/indexer/device KV and never touches `qwen4_mtp.rs` or `commit_window_rows`, so it does not cover the real rollback paths. The audit's 3/5 is stale; the real coverage gap is not.

Compounding factor: the graph tap bug means graph-served MTP drafts from stale/wrong taps even if the accept/rollback logic is correct.

## 5. Qwen4-0 MoE: full path

### 5.1 Architecture and routing

40 layers, 30 GDN + 10 full (full every 4th), hidden 2048, 16/2 heads, head_dim 256, PLE layer 2, n-gram 8 heads, hc 4/lowrank 256, indexer 2048/4/1, 256 experts, 8 active per config (code default 10, loader override), MTP 1 hybrid.

The fused MoE arm is default on (`qwen4_fused_moe_enabled`, `qwen4exp_flash_next.rs:33-37`) and keeps routing and the grouped GEMM on device; the benchmark log says all 40/40 MoE layers are zero-D2H on that arm. The fallback (`qwen4exp_flash_next.rs:1896-1990`, `qwen4exp_moe_device.rs:460-575`) is used when the fused kernel is missing or the ordinal mismatches, or with `GRIM_QWEN4_FUSED_MOE=0`: per MoE layer it either device top-k + an explicit `synchronize()` + one packed 2k-float D2H, or `router_logits.to_vec_f32()` + host top-k. If the fused arm is unavailable, that is up to 40 syncs + 40 small D2H per step — a serialization point per layer.

All 256 experts are resident by default (~10 GB at IQ3_XXS for 35B) on a 32 GB card, so the step is not expert-residency/LRU-bound. The recorded 1.70 GB active/token is ~40% above a strict top-8 estimate (~1.2 GB), implying ~11–14 effectively active experts or extra full reads (PLE key/value, indexer, norms, aux). It is not consistent with all-256 dispatch (~10 GB/token), which would put the R9700 at the roofline. The `expert_prefetch_stream.rs` is a CPU stub that is never called; `ExpertOffloadBanks` has a separate 8-entry staging cache; `UseCappedResidentPolicy` (cap 15, keep_hottest top 7) is default off (`GRIM_MOE_USE_VICTIM=1`) and selection-only; `GRIM_MOE_CACHE_CAP` default 8. Seppia's slot-cached expert pool with fetch scratch and live/floor slots is stronger, but grim's bottleneck is launch/round-trip, not eviction.

### 5.2 Prefill

Prefill is fully eager, no capture: `use_block_graph` requires `seq_len == 1 || seq_len == 2` (`qwen4exp_flash_next.rs:7117-7118`). There is a mandatory graph break at the PLE layer: the n-gram lookup/conv is host work that cannot be captured, so a captured group may start at a PLE layer but never spans one (`7198-7216`). That is ≥2 segments every step and layers 2..k are not fused across PLE.

PLE n-gram gather is host-side: `ngram_emb.lookup(&ngram_hist, ids_u32.len())` returns a CPU tensor (`4780-4800`), with optional NVMe/SSD `get_range`, then H2D per call. Hashing + a 20M-entry table walk on the host, once per step at layer 2. The GPU PLE path is per-row, not vectorized: `for r in 0..rows` with per-row `zeros`, `copy_slice_range` ×3, `ple_gate_f32`, `norm_conv`, `ple_dilated_conv_step_f32`, `copy_slice_range` (`4973-5060`) — ~10–12 dispatches per row, plus H2D and add. A 512-token prefill chunk at layer 2 alone is ~5–6k launches. There is a host fallback (`5062-5190`) that D2Hs key/query/value (`rows×8192×4 B`, ~16 MB at 512 rows) and runs a pure-CPU gate/conv, triggered by `GRIM_QWEN4_PLE_HOST=1` or missing device buffers.

MoE prefill: `route_and_dispatch_prefill_gemm` (`GRIM_MOE_PREFILL_GEMM=1`, default off) reads routing back on the host, so it never runs under capture, and is measured ~19% slower. The fused native arm has a rows==1 guard (`qwen4exp_moe_device.rs:394`). QSA prefill/history uses host indexer + masked GQA + D2H (`3223-3248`, `3449-3470`, `3113`, `3151`); device GDN advances `gdn_cache.pos` by 1 regardless of seq_len (`qwen4exp_gdn.rs:487,627` vs `flash_next.rs:2701`). The per-row gather-attend kernel is the missing piece; the plan explicitly rejects the per-row launch loop (~320k launches at 32K over 10 QSA layers) and proposes a fused per-row gather-and-attend in LDS with O(1) launches per layer per chunk, or chunks capped at ≤256 rows.

TTFT: 649.86 ms at 23 tokens (owner), 629.11 ms in the report, 671 ms at 28 tokens in the audit. That is far above what the reference prefill rates imply, but cold-start costs are unknown and no warm reference TTFT at 28 tokens is quoted; attribution is unmeasured. The plan's T0 canonical baseline is the first task for a reason.

### 5.3 Decode and attention

The graph captures contiguous GDN+QSA+MoE spans, with the PLE break, and is limited to `seq_len == 1 || 2`. Above the QSA `indexer_top_k` (2048), the indexer and masked softmax are host reference code (`3375-3390`): it reads K/V history back across the bus once per token per sparse layer (the code itself estimates 125 ms/layer/step at 10k rows). The device QSA indexer pool (`QsaIndexerPool`, `5156-5230`) exists but is opt-in (`GRIM_QSA_DEVICE_POOL=1`), disabled during capture, and has a max-rows cap. `is_graphable_layer` returns None when `arena.len + 1 >= indexer_top_k` or `>= arena.cap` (`7145-7150`), so full-attention layers silently leave the decode graph past 2048 and execution goes eager. That is a hard cliff: 2K tokens.

Accept/verify: `VerifyRoute::PointMass` (`hooks/verify.rs:17-31`); with no device verifier attached for Qwen4, `point_mass_path_with_params` does `target_logits.to_vec_f32()` on the whole `(1+n) × 248320` fp32 window — ~2 MB/step at n=1, ~8 MB at n=4 — plus a sync. Draft ids come from `argmax_last_row_on_device` (4-byte D2H per row), which is fine. I found no `VerifyRoute::Device` wiring on the Qwen4 MTP path. The device verifier applies a raw softmax (no temperature/top-p/top-k/penalty/min-p), so under the CLI default (T=0.7, rp=1.1) it verifies the wrong distribution and is correctly not used.

The critical memory bug is in split-K scratch sizing:

- `grim_qkv_attention_dev_k8v4_gqa_splitk` (`qkv_attention.rs:9641`) computes `total_h = seq_len * num_heads` (`:9675`) and writes `slot_idx = split_id * total_h + g_h` (`:9852`), where `g_h = qr*num_heads + h` and `qr < seq_len`.
- `get_or_alloc_splitk_scratch` (`:19689-19756`) sizes `alloc_h = max_q_rows * num_heads`, with `max_q_rows` defaulting to 8 (`:19699-19703`), and allocates `SPLIT_K(64) * alloc_h * head_dim * 4`.
- For Qwen4 (16 heads, 256 dim), the 8-row allocation is 64×8×16×256×4 = 8.39 MB. At seq_len 14 the kernel needs 64×14×16×256×4 = 14.68 MB, and the max slot index is 63×224 + 223 = 14,335, i.e. 14.68 MB. That is ~6.29 MB past the end. At 32 rows it needs 33.55 MB, ~25.16 MB past.
- The eager path caps at `seq_len <= splitk_max_rows` (default 8) in `attention_ops.rs:2725-2736`, but the graph launcher `launch_qkv_attention_dev_batch_k8v4` (`:16848-16870`) and its `launch_qkv_attention_dev_batch_splitk_named` (`:16908-16950`) do not cap `seq_len`. They call the same scratch allocator and launch with the real row count.
- `origin/main` changed the default to 32 (or 64 with forced width) only when `GRIM_WIDE_SUFFIX_VERIFY=1`; with the feature off (the default), it is still 8. So the bug persists on the default path there too.
- The pool is keyed by ordinal only in HEAD (origin/main keys by `(dev, stream)` at `e1c278893`), never frees old pointers because a captured graph may reference them, and prewarm hardcodes `(32 heads, 256 dim)` at `decode_graph_buffers.rs:4170` rather than the model's real heads/rows. Under capture with no matching pool entry, the launcher errors instead of falling back to serial (`:16930`).

Why single runs pass and ~3 runs fault: the static pool is allocated once and retained; the overflow may hit mapped-but-unused VA and not immediately change output, or corrupt a neighbor that is not live yet. Repeated runs/iterations shift VA adjacency and/or let the overflow corrupt a live buffer (KV arena, output, or a captured graph's input), so the failure surfaces a few iterations later as `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`. The retained-buffer counter is print-only, so the leak is invisible unless `GRIM_ALLOC_TRACE` is set. This is the root cause of the recorded multi-run fault and the token-0 loops; the earlier capture-time `hipMalloc` refusal was a separate, now-fixed blocker (`26b5e2799`, `6fd9f651a`).

Blast radius: every split-K attention launch with seq_len > 8 query rows — any full-attention prefill chunk longer than 8 tokens and any multi-row/batch attention window >8 — on the f16/q81/k8v4/k6v4 split-K paths. M=1/2 decode is in bounds, which is why decode-only runs look clean. Secondary: permanent 8.4–16.8 MB-per-resize leak per ordinal and stale-pointer risk for captured graphs holding a pre-resize scratch. The fix is to size the scratch from the actual `seq_len` (or cap the graph at 8 and use serial/f16), add a runtime assert/grid clamp, prewarm from the model's real `(heads, head_dim, max_rows)`, key the pool by `(ordinal, stream)`, and make capture fall back to serial rather than error.

### 5.4 MTP

Qwen4 has multi-step drafting (`qwen4_mtp.rs:692-774`), GPU `fuse`/broadcast-add, slice_rows, depth 1..4 rollout, a persistent 8-slot output ring, a runtime draft-vocab tier override, and an 8-byte `(argmax, top1_prob)` kernel. The 2026-12-21 commits delivered: GPU fuse/broadcast-add and depth 1..4 (`d868a68a9`), multi-row GDN graph (`0aa066240`), partial-accept fast commit accepted=0..seq_len-1 (`fa8707696`), per-step DraftStepMark (`0e8a5cfda`), 8-slot persistent output ring (`dd63b9036`), width calibration (`ea94e0d81`), verify graph default on (`68d473bec`), KDA rowwise opt-in (`25f02a0bf`), draft vocab for IQ4_XS (-25.7% draft_ms, `742240ca9`), and 8-byte argmax (`068cc93ea`).

What remains: every draft step runs a full 248K-vocab LM head + argmax (`qwen4_mtp.rs:723-749`); the draft-vocab shortlist is prefix-only and Qwen3.5-specific; per-step GDN cache snapshots are cloned (`:688`, `750-762`); the draft-layer GDN runs host (`:156-168` passes None); rollback is host scalar writes + cache clones; no device verifier wiring; sampled verify uses raw softmax or host point-mass; the default sampled CLI (T=0.7, rp=1.1) is not verified by the device path. Recorded: HEAD MTP 26.7 tok/s vs plain 28.1 (slower), TTFT 716.30 ms; phase-0 pre-HEAD 41.3 vs 37.2 (+10%); post-fix plain decode was corrupt pre-fix (token-0 loops on 22/23 prompts), fixed, then post-fix repeatability 3/23 and spec-vs-plain 11 hard diffs, prime suspect `charon.rs` MoE atomicAdd combine; `mtp_rollback_honesty` 5/5 on a CPU mock with no real GDN/hc/indexer/device KV/commit coverage.

The MTP support matrix in `docs/mtp_qwen4_support_matrix.md` is stale (says depth >1 nominal, draft KV rollback NO, graph verify NO; HEAD has multi-step drafting and draft slot marks, graph verify still eager). The plan's T5 (recurrent state snapshot/restore, M=2 hooks, device draft GDN) is open.

## 6. MTP/drafting mechanics: the end-to-end contract and where grim breaks it

The full path is: serve model → load weights/KV → receive prompt → prefill → draft N tokens → verify 1+N rows against the target → accept the longest verifiable prefix (+ bonus) → rollback rejected/draft state → emit accepted tokens → repeat. Correctness requires: the emitted token is always the target's; draft rows never mutate live state; only accepted rows publish to KV/GDN/conv/positions; rejected and bonus-only rows mutate none; greedy is bitwise equal to serial M=1; sampled verification uses the target's distribution (temperature/top-p/top-k/penalty/min-p), not a raw softmax; rollback restores byte-identical state; the acceptance policy is calibrated to measured round times.

| Mechanism | Grim | Radiance | Basalt | Seppia | Verdict |
|---|---|---|---|---|---|
| Verify width | Inkling per-row M=1 loop for 2–8 rows; Qwen4 eager multi-row; M4/M1 3–4.3× | packed verify sharing K/V tiles; accept on card | 2–8 rows per launch, row-invariant, one graph; tree/block | wide/tree 16–64 rows, in-graph accept + commit | Grim is serial or tolerance-bounded; references are row-shared |
| Drafting | serial MTP chain; one head; full-vocab head per draft; fake confidence until recently; Qwen4 depth nominal | DFlash2 block, DSpark, prompt n-gram; tree proposal | DSpark/DFlash2/MTP/DMTP; calibrated DraftPolicy from measured round times | DFlash2 block/tree, MTP, suffix hybrid; calibrated confidence bins | Grim has the pieces but host islands, full-vocab head, fake/stale confidence, no calibrated policy |
| MoE | grouped GEMV 190–259 GB/s; per-route blocks; no persistent kernel; atomic combine | grouped GEMM, expert runs, CPU tail | persistent kernels, expert tiers, CPU pool, elastic copies | persistent s8tc/NVFP4, in-graph expert LRU, fused combine | Grim latency-bound; need run-grouped/persistent/deterministic |
| Attention | split-K K8V4 (good), QSA select on host with 2 syncs/layer, Inkling relative attention per-row | paged GQA/relative, QSA device select, packed verify | QSA device select, GDN window kernels | QSA device, fused GDN conv+recurrent+norm+quant, sealKV | Grim QSA host + 2048 cliff; Inkling per-row attention |
| KV | K8V4 default (~6 bits/value), F32 mirrors, no KVQ in Qwen4 arena | unified KV groups, i8/i6r/i4r/fp8, prefix cache, streaming | VMM elastic, many formats, prefix cache | seal2 2.41 bits/value, 12 formats, radix prefix, host/NVMe tiers | Grim KV 2–2.5× heavier in bits; no KVQ in Qwen4 arena |
| Fusion | some (silu_mul_quant, grouped rmsnorm, fused MoE epilogue) but many standalone quantize/copy/add/fp32 GEMV | declared fused ops | extensive fused GDN/HC/mid-chain/expert | extensive fusion + PDL | Support-op storm |
| Host overhead | QSA syncs, MTP accept D2H, PLE row reads, per-step allocs | issue-ahead, card-side accept | zero-doorbell graphs, commit in draft shadow | one sync/round, mapped memory, zero allocations in decode | Grim multiple syncs/round-trips |
| Expert residency | placement/tier plan; 2 cards slower than 1 for Inkling | expert tiered + KV lending | VMM + CPU pool + elastic copies | in-graph LRU + pinned/NVMe tiers | Grim tier plan, no LRU/prefetch by default |
| Prefill | chunked (32K gfx12) in the plan, expert-major MoE; attention 5.5–5.8 TF/s | pipelined pieces, per-shape split-K law | TMA persistent MoE, beside-decode reads | packed prefill, persistent MoE | Plan says chunked; engine default is full-prompt, chunk knob not an engine loop |

The measured verify cost is the clearest MTP problem: 107–131 ms per Inkling window vs 32.4 ms plain, 3.3–4.0× a plain step for 1.6 committed tokens. Basalt/Seepia evaluate 8–64 row windows for barely more than a 1-row step because their kernels are row-invariant. Grim's per-row loop cannot win at that arithmetic. The fix is not a better draft; it is a row-shared, bitwise verify kernel (M=2..5, all formats) plus a cheap block head.

Exactness status:

- Greedy token identity: Inkling 23/23 hard failures pre-HEAD (top-2 gap up to 4.04 nats); Qwen4 post-fix 11 hard diffs, mostly pos-64 EOS/max-tokens boundary plus 3 mid-stream flips consistent with the atomicAdd nondeterminism; 3/23 repeatability between identical plain runs. The E1 gate cannot classify near-ties because there is no top-2 logit readback (`top2_gap: null` everywhere).
- Sampled: the device verifier applies raw softmax, so under T=0.7/rp=1.1 it verifies the wrong distribution; the host point-mass path carries the default sampled case with the least exactness coverage. The correction-token residual can be discarded when only one row returns and the host resamples from the base row.
- Rollback: `mtp_rollback_honesty` passes 5/5 on a CPU mock but does not cover real GDN/hc/indexer/device KV/commit_window_rows; the audit's 3/5 is stale, the coverage gap is not. `keep` is ignored; D4 full-accept can double-advance; the new test covers only the pure function.

## 7. Plans review: half-solutions and partial implementations

The following is reconciled at HEAD, not at the plan's last edit. The detailed per-plan table is in `plans/audit-grim-majesty.md` §7; I summarize the entries that touch these models and add the 2026-12-21 Seppia adoption log.

| Plan / record | Recorded status | What is actually missing at HEAD | Cost if shipped as-is |
|---|---|---|---|
| `plans/2026-12-21-seppia-borrowings.md` | not started (41 unchecked) | All four borrowings plan-only. `prefill_chunk_cap.rs`, `hooks/proposal.rs`, `hooks/accept_graph.rs`, `drafter_seam.rs`, CUDA `conditional_graph.rs` do not exist on main. Two new default-off flags. | No VRAM-measured chunk cap, no conditional verify/accept graph, no fixed-address proposal buffers/one sync, no drafter seam. The plan is a wish list; shipping it as code would be half of each mechanism. |
| `plans/Grim Seppia adoption plan.md` §15 | Branch `grim_seppia_adoption`, updated 2026-12-21 | P1a/P2/K1/S2 done on the branch; W1/W2 wired but default off and not in local HEAD (commit `2d2ed26b9` is on `origin/main`, not checked out); E1 Qwen4 pass, Inkling fail 23/23; E2/T2 GPU-unverified; P3 gaps; E3 split-K/stream hazards; E1 live Qwen4 post-fix repeatability 3/23 and 11 hard diffs. | If treated as shipped, the adoption ledger overstates readiness. The branch is not main; local HEAD lacks P1a, W1/W2, and several fixes. |
| `plans/PLAN-mtp-hardening-speed.md` | approved, executing | A1 error propagation, A2 4-slot mapping, A3 cursor helper, A4 device last-row logits, A5 depth ledger, A6 arm summary, A7 extraction, A8 rp, A9 seed defer are mostly open. Later commits landed verify graph default, width calibration, Qwen4 depth/fuse/partial commit, 8-byte argmax, draft vocab. Still open: all-format M=2..5 parity, rowwise removal for ffn/qkv/out/out_proj, 232 MiB scratch fit, calibration bins, policy merge, rollback honesty, rp, seed defer, ctx-4096 OOM. | MTP remains net-negative or unvalidated on Inkling; defaults flipped on parity/unit gates while the outcome gate is red. |
| `plans/PLAN-qwen4-decode-ttft-memory-tiers.md` (rev 8) | baseline 28.1 tok/s | T0 canonical baseline/attribution not done; T1 `Offloaded` never constructed, SSD expert tier unwired, PLE no madvise/O_DIRECT/prefetch, MTP no recurrent rollback, T2 launch/device scalars, T2b AQL tape, T3 GEMV/quant fusion, T4 prefill/TTFT, T5 MTP state, T6 memory tiers, T7 kernel correctness. G1 55, G2 2× TTFT, G3 77, G4 AQL ≥10% are not met. | The plan is a 4–8 week per-task roadmap; treating it as shipped would claim a 2×/1.4× gain that is not in the tree. |
| `plans/PLAN-moe-placement-adoption-2026-12-20.md` (v12) | approved, several arms NOT MEASURED | L1/L5/L4/L3 lanes; acceptance is outcome-only (right rule), but several arms unmeasured; `Offloaded` constructed 7× (so the "never constructed" claim in the memory-tiers plan is stale); L2 blocked (no IQ4_XS checkpoint); L6/L7 backlog. | Don't promise the L1/L5/L4/L3 gains until the outcome gates run. |
| `plans/PLAN-small-m-remaining.md` (rev 3) | rev 3 | Inkling M=n not decode-equivalent; `m_cut` prefill-only with zero callers; `GRIM_AUTOTUNE_MCUT` documented but absent; seed-judge policy has no production caller. | Small-M dispatch is not a validated production policy; M=n remains per-row/tolerance-bounded. |
| `plans/PLAN-moe-matrix-prefill-decode.md` | T0–T10 checked | Claims 281 tok/s prefill and 45 tok/s MTP decode — far below reference and still MTP-default-off. | The baseline claims are not credible as acceptance targets. |
| `plans/mtp/*` lanes A–G | all lanes unchecked | The harness/exactness/device-accept/arbitration/release lane set is "not started" as written while pieces landed ad hoc in `speculative_wrapper.rs`. The coordination seam (`00`) was never built. | The lane plan cannot be used as a tracking surface; ad hoc changes are not gated. |
| `plans/MTP-audit-im.md` | audit complete, implementation in progress | D2 stop tokens fixed; D3 host GDN snapshot fixed in branch; D1 fixed in branch; D4 full-accept position overshoot open (opt-in graph adapter); D6 host-mediated MTP open; D7 Qwen4 2-row parity unmeasured. Phase B B1/B4/B6 wired CPU-pinned; B2 landed at HEAD (`qwen4_mtp_broadcast_add`); B3/B5 absent. | Partial; the remaining items are the exactness/rollback core. |
| `plans/mtp_speed_accuracy_plan-AUDIT-2026-12-20.md` | 1 DONE / 12 PARTIAL / 8 NOT STARTED; outcome FAIL | Since the audit: verify graph default (`68d473bec`), width calibration (`ea94e0d81`), Qwen4 depth rollout (`d868a68a9`), partial-accept commit (`fa8707696`), multi-row GDN graph (`0aa066240`). Still open: all-format M=2..5 parity, rowwise removal, 232 MiB scratch fit, calibration bins, policy merge, `mtp_rollback_honesty`. | The audit's outcome FAIL stands; the branch commits improved some arms but no post-change Inkling/Qwen4 outcome gate exists. |
| `plans/mtp_speed_accuracy_plan.md` and `plans/2026-12-09-grim-mtp-decode-max-perf.md` | missing | Audits reference plans the repo does not contain. | Broken traceability; the audited plan is not the plan in the tree. |
| `docs/mtp_qwen4_support_matrix.md` | 2026-12-18, stale | Says depth >1 nominal, draft KV rollback NO, graph verify NO. HEAD has multi-step drafting and draft slot marks; graph verify still eager. | Operators will believe unsupported capabilities are absent/present incorrectly. |
| `docs/mtp_p2_divergence.md` | OPEN | Later audits located it in the served row (GDN M-row reassociation) and fixed the per-row default; doc stale, outcome gate still red on Inkling. | Root-cause doc and current behavior disagree. |

Cross-cutting patterns (the consistent rule is: default ON only after an outcome gate passes, default OFF while red or unmeasured — the criticism applies in both directions):

1. Default-OFF everywhere: `GRIM_MTP`, `GRIM_DRAFT_DEVICE`, `GRIM_WIDE_SUFFIX_VERIFY`, `GRIM_MTP_VOCAB_TIERS`, `GRIM_SPEC_ACCEPT_GRAPH`, `GRIM_SPEC_REQUIRE_GRAPH_VERIFY`, `GRIM_MTP_SEED_DEFER`, `GRIM_MTP_WINDOW_SHARED`, `GRIM_SPEC_GREEDY_DEVICE`, `GRIM_INKLING2_CAPTURE_PLACEMENT`. Many never promoted after their gate.
2. Diagnostic gates adopting changes: multi-row verify and MTP verify graph flipped on parity/unit gates while the outcome gate was red or unmeasured. HEAD commits claim 2.8–2.9× on Qwen3.8-27B d3/d4 — a real outcome for that model — but no post-change outcome gate exists for Inkling or Qwen4.
3. Unmerged features recorded as wired: W1/W2 is the clearest case; the adoption branch is not local HEAD.
4. Unmeasured rows treated as absent: many `NOT MEASURED` cells; defaults move anyway.
5. Host fallbacks in production: QSA host select, PLE row reads, MTP accept, MoE fallback.
6. Stale documents contradicting HEAD: support matrix, p2 doc, qwen4-argmax doc, `GRIM_AUTOTUNE_MCUT`.

Ponytail audit (over-engineering and dead flexibility), ranked:

- Two `NativeMtp` types in two crates (`grim-speculative/src/native_mtp.rs`, 203 lines; `grim-models/transformer/src/native_mtp.rs`, 689 lines) with overlapping trait surfaces — unify the interface; they are not duplicates and neither is dead.
- Five overlapping graph switches (`GRIM_DECODE_GRAPH`, `GRIM_DECODE_GRAPH_M2`, `GRIM_MTP_VERIFY_GRAPH`, `GRIM_QWEN4_DECODE_GRAPH`, `GRIM_FLASH_DECODE_GRAPH`) — one `GraphPolicy` with per-model capability.
- Documented-but-unread env knobs (`GRIM_DBG_ATTN`) or wire them; `GRIM_AUTOTUNE_MCUT` is absent, not dangling.
- Per-width `WidthBuffers` HashMap keyed by `(ordinal, seq_len)` with only 1 and verify widths used — keep two buffers.
- `GRIM_MTP_M1_VERIFY` early-adopt path — a second graph adoption route beside the normal one.
- Monoliths: `decode_graph.rs` 19.8k lines, `dot_gemv.rs` 21.2k, `qkv_attention.rs` 20.7k mix every model family; split by family for reviewability.
- PLE row cache copies bytes out before decoding (`hit_bytes.to_vec()`); decode in place.
- Per-step `state.caches[slot].clone()` in the Qwen4 draft loop — snapshot by length/offset, not whole-cache clone per step.
- `RocmDevice::new(ord)` where the process-wide `shared(ord)` is meant — the platform already keeps the singleton.

Net: −5 public switches, −2 dead enum/table paths, −1 duplicate module, and three monolith splits possible. None of these closes the 3.7× gap by itself; they reduce the surface that makes the gap hard to attribute.

## 8. The launch/smoke test: what it actually measures

The pasted smoke output:

```
=== PLAIN ===
  - grim_dot4_q80_f32act_gemv_v2            : 720
  - grim_quantize_q8_1                      : 656
  - grim_fp32_gemv_4wave_1row               : 626
  - grim_col_copy_into                      : 612
  - grim_wmma_i8_q80_q81_doublek_gfx12      : 360
  - grim_ple_dilated_conv_step_f32          : 294
  - grim_ple_gate_f32                       : 294
  - grim_add                                : 273
  - grim_scale_silu_f32                     : 242
[grim] decode-graph: inactive (eager; capture never succeeded)
```

(identical for MTP ONLY and MTP + WIDE SUFFIX)

What it is: the top-10 kernel entries by launch count from the route snapshot, plus a graph status line. The nine listed sum to 3,197; the audit's table says the pasted top entries sum to 4,077 (the 10th entry is not shown). These are counts, not microseconds. There is no step count, no window, no total, no per-arm baseline, no binary/commit/env provenance, and the total-launch counter prints 0 because `run.rs` calls `RocmDevice::new(ordinal)` instead of `shared(ordinal)` (`run.rs:4322-4325,3451-3452`; `roc_device.rs:667,1028,1413-1419`). The route counter only instruments `launch_compute_kernel` (`kernel_infra.rs:1818-1850`); GEMM-launcher and copy/fill launches are outside it. So the profile is partial and unnormalized.

Why the arms are identical:

- `GRIM_MTP` defaults to off (`run.rs:516`, `2594-2598`, `2725-2775`). If the smoke did not set it, MTP-only did not draft.
- `GRIM_WIDE_SUFFIX_VERIFY` does not exist at local HEAD; commit `2d2ed26b9` is on `origin/main` but not checked out, and the feature defaults off. If the smoke binary was built from local HEAD, wide suffix was not compiled in. If from `origin/main`, it exists but is still off unless the env was set; the output does not say.
- The counter is partial (only `launch_compute_kernel`), so MTP draft/verify launches that go through other launchers may not appear; the total is 0.
- The smoke harness may share one counter window across arms or not reset it. No per-arm window is printed.

The mix is the finding:

- 26.5% compute (dot4 + WMMA) vs 73.5% support (quantize, col-copy, fp32 GEMV, PLE, add, silu) across recorded top entries.
- Inkling profile independently: ~47.75% grouped MoE, ~26% copyBuffer + fillBuffer.
- For every main GEMV there is nearly a quantize, a column copy and an fp32 GEMV: a 3–4× launch amplification around each matvec. Exactly what fusion and graph capture remove.
- The launch-overhead floor: 4,077 × 17.6 µs = 71.8 ms if serialized. At the measured 25 ms/token, the host must already pipeline at ~6 µs/launch. Graph replay is ~2.2 µs per launch. Even at half the count, dispatch is the same order as the token time. This is derived, not profiled, but it explains why the graph is the first lever.

The decode-graph line: `inactive (eager; capture never succeeded)` means neither the M1 graph nor an active MTP graph served the decode steps. For Inkling, the MTP graph adapter disables the M1 graph by design (`inkling2_graph_mtp_active`) to avoid scratch OOM; if the MTP graph were active, the line would print active. It did not. For Qwen4, the graph default may be on, but this run did not use it. The smoke is therefore an eager launch census, not a graph/replay measurement.

What a real smoke must record: binary path, git SHA, dirty flag, ROCm/CUDA version, GPU model/ordinal, model file + quant + size, prompt/token counts/ctx/KV arena, MTP depth/flags, graph on/off and fallback reason, per-arm window (exclude prefill/warmup/capture), decode steps, total launches and launches/step split by class (GEMM/copy/fill/quant/elementwise), kernel times or at least busy/gap, TTFT, p50/p95 ms/tok, tok/s, tokens/step, acceptance, and a control arm (MTP off, graph off) in the same session. Without that, the smoke is a launch census.

## 9. Severity-ranked findings and minimal fixes

| # | Sev | File:line | What the code does | Cost / gap | Minimal fix | Verification |
|---:|---|---|---|---|---|---|
| 1 | Critical | `qkv_attention.rs:9675,9852` vs `:19689-19756`; graph launcher `:16848-16950`; eager cap `attention_ops.rs:2725-2736` | Split-K scratch sizes 8 rows by default; the graph path does not cap seq_len; kernel indexes by seq_len×heads. 14 rows → 14.68 MB into 8.39 MB (+6.29 MB); 32 rows → 33.55 MB (+25.16 MB). | Root cause of the recorded multi-run `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, token-0 loops, and potential silent corruption. Decode M=1/2 is in bounds, so decode-only looks clean. | Size scratch from actual seq_len (or cap graph at 8 and fall back to serial/f16); runtime assert/grid clamp; prewarm from real heads/rows; key pool by (dev, stream); capture falls back to serial. | 14-token prefill under graph capture on both GPUs; shadow/VA check; then 200-step soak; repeat with 9/16/32 rows. |
| 2 | High | `inkling2_loop.rs:6941,7002,7072,7111` (eager) vs `8114,8203,8280,8322` (graph), `8011`, `8767-8792` | Eager taps 1-based `slot_idx`; graph taps `slot_idx-1` (0-based). Targets `[5,23,41,48]`; graph taps 0–47, shifts all taps by one, never taps 48; publish returns early on None → stale `last_mtp_hiddens`. | Graph-served MTP drafts from stale/wrong context; CPU/Vulkan MTP returns empty drafts silently; quality/acceptance loss, not a crash. | Unify slot convention; assert taps.len()==ntaps and every target maps; publish only when all taps present else log/error; add graph-vs-eager tap dump. | Graph MTP with tap dump vs eager; acceptance and spec-vs-plain; force missing tap and assert error. |
| 3 | High | `decode_graph.rs:19636-19652` vs `19798-19815`; `crates/grim-speculative/tests/inkling2_verify_guard_pin.rs:11-13` | Error/comment say multi-row verify is known-wrong for interior rows and should be refused; predicate allows by default; local pin test asserts refuse and fails. 13 parity gates vs measured 1.9e-1 interior row. | If the gates did not fix it, the default enables a wrong accepted prefix. If they did, the error/test are stale and the next change re-breaks it. | Re-run interior-row parity (row 0 vs last, all formats M=2..5); then set one default and update error/comment/test; add interior-row assertion as a permanent gate. | GPU parity M=2..5 all formats, row 0 vs last; E1 23-prompt greedy; determinism. |
| 4 | High | `inkling2_loop.rs:5860-5900,6155-6185,4160-4180,2405` | Fast grouped MoE requires 128/128 banked per layer; one host-tier expert forces the whole layer to scalar host per-token: D2H ids, sync, dequant w13/w2 per token. 3072 experts ~12–14 GB; default 30/70 tier; graph refuses host experts. | One offloaded expert turns a GPU grouped GEMV into CPU dequant+GEMV per token per layer; catastrophic decode, not bandwidth. Graph cannot attach. | Per-expert dispatch: banked experts grouped, host experts separate/promoted; never fall back the whole layer. | Force one host expert per layer; measure step and VRAM; assert no whole-layer fallback; stress tier changes. |
| 5 | High | `qwen4exp_flash_next.rs:4973-5060,4780-4800,7198-7216,3391-3400,7145-7150` | PLE n-gram gather is host-side; GPU PLE is per-row ~10–12 launches/row (~5–6k per 512 chunk) plus host fallback D2H rows×8192×4 B; forced graph break at layer 2; QSA device pool opt-in/disabled under capture; graph leaves past 2048. | TTFT/peak memory and graph exit; per-row launch storm; long-context eager fallback. | Batched PLE gate+conv over [rows,hc_dim] or rows≥2 path; device n-gram gather/fuse; remove forced break or make it capture-legal; device QSA indexer by default or document 2048 cliff. | Prefill 512/4K/32K TTFT; launch counts; capture graph with PLE; 8K/32K attention parity. |
| 6 | High | `inkling2_loop.rs:7187-7190,7239-7241`; `decode_graph.rs:19778-19790`; `attention_ops.rs:4469`; `qwen35.rs:4525`; `hooks/verify.rs:17-31,177-191` | Default returns host logits (~804 KB/token) and host argmax/softmax; graph D2Hs head_output; point-mass verify D2Hs full (1+n)×vocab fp32; GPU argmax helper is Qwen35-only; no device verifier wiring. | Per-step round-trips and host 201k scan; low-single-digit % at 30 tok/s but grows with batch/width; accept is host-side. | Wire device argmax/sampler (greedy at least) into Inkling graph/eager; return 8 bytes; device accept/commit or accept from device argmax + draft ids; wire device verifier with sampling transforms. | Counted decision-path D2H; step p50; parity; sampled distributional gate. |
| 7 | High | `plans/audit-grim-majesty.md` §4/§6; `plans/Grim Seppia adoption plan.md` §15 E1; `docs/mtp_p2_divergence.md` | Inkling spec-vs-plain 23/23 hard (top-2 gap up to 4.04 nats), 14 vs 31 tok/s, verify 107–131 ms vs 32.4 ms; Qwen4 post-fix 3/23 repeatability and 11 hard diffs, atomicAdd suspect; `mtp_rollback_honesty` 5/5 CPU mock only; `keep` ignored, D4 double-advance latent. | MTP is net-negative on Inkling and unvalidated on Qwen4; exactness gate red; correctness debt blocks A/B. | Row-shared bitwise verify M=2..5 all formats; delete per-row exact loop; device verifier with sampling transforms; deterministic MoE combine; top-2 gap readback; real rollback/accept tests; keep MTP off until gates pass. | Interior-row parity; 23-prompt greedy E1 with top-2 gap; 5-rep determinism; MTP A/B depth 1–4 with/without graph; rollback injection. |
| 8 | High | `inkling2_loop.rs:3723-3743,7146-7170,8767-8792,9080,10354-10361` | MTP head loads on tensor presence, no gate (~0.9–1 GB f32); taps D2H all rows/clone; CPU path writes only slot 48 and never populates last taps; MTP `.grim`-only, GGUF sidecar no loader; load failure silent. | Memory with MTP off; long-context tap blowup; silent MTP loss on fallback; GGUF users cannot use MTP. | Lazy/gated head load; device-resident taps/MTP KV, D2H final row; populate taps in CPU path or explicit unavailable error; add GGUF sidecar loader or document unsupported. | Load with MTP off: VRAM/log; 1k/8k/1M tap memory; CPU MTP behavior; GGUF sidecar load. |
| 9 | Medium-High | `engine/core.rs:309`; `run.rs:568-590`; `inkling2_loop.rs:1-15,8879+` | Engine default full-prompt prefill; chunk knob is CLI/VRAM planning, not an engine chunk loop; CPU fallback no KV, O(n²) recompute. | TTFT/peak memory ~N² attention / N passes; fallback quadratic decode and silent MTP loss. | Engine chunked prefill that appends per-pass KV and skips the head on intermediate chunks; make CPU fallback explicit/limited or add KV; document. | TTFT 512/4K/32K; peak VRAM; chunk vs full parity; fallback decode timing. |
| 10 | Medium | `inkling2_loop.rs:5942,6083` vs `4145-4314` | ROCm prefill loops per-token through grouped MoE GEMVs; expert-batched algorithm exists only in CPU `moe_batch`, not wired to GPU. | Tens of thousands of launches for 4k prefill × 48 executions; latency-bound (190–259 vs 580–624 GB/s). | Wire GPU batched grouped MoE for seq>1 (jobs per expert, `[m_e,hidden]×W`); keep per-token for seq==1. | Prefill tok/s and launch counts; M-row parity; batch vs per-token exactness. |
| 11 | Medium | `qwen4exp_flash_next.rs:605,705,8128`; `model_loader.rs:681` | Hard default 10 active experts; loader maps config `num_experts_per_tok` to `qwen4exp.expert_used_count`, so 8 should override. If not, 10 is used. | 25% more expert slots/traffic if 10 is active; could change routing/output. | Read the resolved value in a config dump; make the loader mapping explicit and assert 8 for the shipped config; add a test. | Log resolved `expert_used_count`; compare 8 vs 10 parity/perf. |
| 12 | Medium | `qwen4exp_flash_next.rs:1140,1289-1302,1451-1463,4916-4929,4993-5013`; `expert_offload.rs`; `docs/benchmarks/expert-residency.md` | `Offloaded` declared but construction/SSD tier unwired; `GRIM_MOE_USE_VICTIM` default off; `GRIM_MOE_CACHE_CAP` 8; prefetch stub never called; all 256 resident ~10 GB. | Not the measured bottleneck (1.7 GB/token, 48 GB/s active), but limits overflow/long-context and headroom. | Implement prefetch/fusion first; add victim/LRU only if T0 shows spill; construct Offloaded and wire SSD tier; measure. | T0 residency print; forced 8 GB cap; overflow decode; expert hit rate. |
| 13 | Medium | `qwen4exp_flash_next.rs:5141-5157,5424-5428`; `PLAN-qwen4-decode-ttft-memory-tiers.md` | Qwen4 arena is dense F32 + K8V4 only; no KVQ representation; K8V4 default; KV 2–2.5× heavier in bits than Seppia seal2 2.41; arena grows by 512 rows with D2D copy (~2× traffic). | Capacity/TTFT/long-context; not the 28 tok/s decode gap. | Add KVQ representation behind one gather interface; page-align; segmented/ring arena to avoid full-prefix copy; measure capacity. | KVQ parity/KL; 32K/256K VRAM; arena copy traffic. |
| 14 | Medium | Multiple plans/docs | Plan debt: 41/41 unchecked Seppia borrowings; MTP hardening HIGH/MED open; Qwen4 tiers T1–T7 open; small-m half-solutions; stale support matrix/p2 doc; missing plan files; unmerged features recorded as wired. | Claims and defaults outrun code; operators cannot tell shipped from planned; A/B comparisons invalid. | Merge or delete each plan item; gate every default on an outcome; update docs; add a plan-to-code status check in CI. | Plan lint/status report; default flags vs outcome gate; doc link check. |
| 15 | Medium | `run.rs:4322-4325,3451-3452`; `kernel_infra.rs:1818-1850`; `audit-grim-majesty.md` §5 | Total-launch counter prints 0 (`RocmDevice::new`); route counter partial (compute only); no per-arm window/provenance; smoke arms identical. | Cannot measure or attribute the gap; smoke cannot support a throughput claim. | Fix counter to `shared(ordinal)`; instrument all launch classes; record binary/SHA/dirty/env/tuple/window per arm; assert arm distinction. | Re-run smoke with counters/provenance; verify counts sum and differ across arms; compare to `nvidia-smi`/`rocprof` busy time. |
| 16 | Low-Medium | `run.rs:2684-2712`; `ple_offload.rs:186-190`; `qwen4_mtp.rs:688,750-762`; five graph switches; monoliths; duplicate `NativeMtp` | Unsafe downcast ownership dance; PLE copies bytes before decode; per-step whole-cache clone; five graph switches; monoliths; duplicate trait surface. | Structural/complexity, not the 3.7× by itself; makes attribution/review hard. | Ponytail cuts: one GraphPolicy, snapshot by length/offset, decode in place, split monoliths, unify NativeMtp. | Review diffs; no behavior change; benchmarks before/after. |
| 17 | Low | `varbuilder.rs:655-666`; loader noise | Loader prints dozens of expected shape mismatches before fallback. | Diagnostics noise; can hide real mismatches. | Quiet expected mismatches, log unexpected ones; assert final shapes. | Loader log on each model; count unexpected. |

## 10. What would actually close the gap

Ordered by measured leverage, each with the outcome gate that must adopt it:

1. **Make graph capture the default for both models, or remove the graph machinery.** Inkling: make segment placement default (or capture with default placement). Qwen4: implement `DecodeGraphModel` for `Qwen38FlashNext` or capture at the engine level. Gate: served tok/s on a pinned tuple, not parity. This is the largest single lever because the step currently runs thousands of launches and the graph replay is ~2.2 µs vs 17.6 µs empty.
2. **One verify window, row-shared.** Finish multi-row bitwise kernels (all formats M=2..5) and delete the per-row exact loop from the default path. Until then MTP cannot be profitable at the measured per-row cost (verify 3.3–4.0× plain for 1.6 committed tokens). Gate: spec-vs-plain stream equality (greedy) or distributional equivalence (sampled) **and** tok/s.
3. **Make the MTP head cheap and block-shaped.** Draft-vocab shortlist with fallback, device draft chain, fused draft head, block drafting (DSpark/DFlash2 machinery exists), calibrated confidence. Gate: draft ms and accepted tokens/round.
4. **Collapse the support-op storm.** Fuse quantize into producers, delete per-op column copies, fuse HC/norm/gate/router, extend q8_1 sharing to M>1. Gate: launches/token and step p50.
5. **MoE: run-grouped schedule, persistent blocks, deterministic combine.** Gate: MoE GB/s and bitwise repeatability.
6. **Device-side QSA select and PLE prefetch/pinning.** Gate: full-attention layer time at 8K/32K.
7. **One sync per speculative round, device accept/commit.** Gate: counted decision-path D2H (the `host_decision_reads` seam exists).
8. **Fix the measurement floor first:** launch counter bug, arm-distinguishing smoke output, stale support matrix, pinned baseline tuple per model. Everything above needs it.

Honest expectation: the first three plausibly move a 9070 XT into the 90–120 tok/s band; the references' 200–800 numbers add better hardware (4090/5090/R9700 32 GB), deeper drafting, and graph maturity on top. The 3.7× same-silicon gap is mostly dispatch/verify/host round-trips, not one bad kernel. Do not promise 3.7× from one change, and do not compare 28.1 dual-16 GB IQ3_XXS to 579 4090 UD-IQ4_XS without normalizing.

## 11. Verification plan (next runs; GPU requires explicit per-session authorization)

CPU-only/static first:

1. Print the resolved Qwen4 `expert_used_count` and confirm 8 vs the 10 default.
2. Add a config/loader assertion for `num_experts_per_tok` and a test for the mapping.
3. Add a graph-vs-eager tap dump test for Inkling; assert all four targets and no stale publish.
4. Add a split-K sizing unit test: for seq_len 9/14/32, required bytes > default allocation; assert the graph path rejects or sizes.
5. Add a multi-row predicate consistency test that fails if the error/comment/test/predicate disagree.

GPU, with authorization:

6. Reproduce the split-K overflow: 14-token prefill under graph capture on both cards; check shadow/VA and the retained counter; then apply the fix and re-run 200 steps, 9/16/32 rows.
7. Interior-row parity M=2..5 all formats; decide the multi-row default; update error/comment/test.
8. Force one host-tier Inkling expert per layer; measure the MoE cliff and the graph attach refusal; implement per-expert dispatch and re-measure.
9. Graph MTP tap dump vs eager; measure acceptance/spec-vs-plain with the tap bug fixed.
10. Determinism: 5 reps of plain Qwen4; 23-prompt E1 with top-2 gap readback; MTP A/B depth 1–4 with/without graph, TTFT/decode, acceptance; rollback injection.
11. Launch/token and phase trace on the default arm; kernel times; per-layer; active bytes vs weight bytes; 14.4 GB/step floor check; PLE/QSA 8K/32K.
12. Compare only on a pinned tuple: model, quant, prompt set, tokens, ctx, KV arena, seed, GPU, clocks. Use Strata 122.3 on one 9070 XT IQ3_XXS as the same-card comparator; Radiance 138/215 on R9700 IQ4R-V4 as a different-quant reference; Seppia 579/337 on 4090 as a different-hardware reference.

## 12. Changelog

- Wrote this audit to `docs/audits/2026-12-21-grim-inkling2-qwen4-audit.md`.
- Verified by reading: the split-K sizing arithmetic and the graph/eager row-cap asymmetry; the Inkling graph/eager tap offset and missing target 48; the multi-row predicate/error/test contradiction; the MoE all-or-nothing coverage guard; the full-logits D2H and point-mass full-vocab copy; the Qwen4 PLE per-row path and forced graph break; the QSA 2048 cliff; the plan statuses in `audit-grim-majesty.md` §7 and the Seppia adoption §15; the launch-count arithmetic and counter bugs.
- Did not modify code. Did not run GPU tests/benchmarks/rocm-smi. Did not re-run recorded measurements. Did not resolve the multi-row default or the split-K bug; both need a decision and a GPU test.
- Note: local HEAD is 33 commits behind `origin/main`; `origin/main` contains wide suffix, stream-keyed split-K scratch, grouped dot4 MoE banks, P2P seed sync, and the capture-time split-K allocation fix, but not the Inkling tap offset, the split-K default of 8, or the multi-row predicate contradiction. Re-run this audit against `origin/main` if that is the shipped tree.