# PLAN-avalon-transfers — SOURCE-VERIFIED, RE-SCOPED (Q0-Q9)

> **READ FIRST.** This plan supersedes the earlier WP-A/WP-B/WP-C1/WP-C2/WP-D/WP-E plan. It incorporates THREE rounds of Claude review (2026-11-20). Round 2's fix list is applied in full; round 3's verdict — "PLAN wins, and is mostly sound now" — confirmed the Q0→sync-removal→Q8→Q7→Q9 ordering and added two hygiene items, both folded in: fix `expert_prefetch_stream.rs`'s false module doc when implementing Q5(b), and note the review's HEAD drift (`9aa53b9a` → `6b07f8d0`, docs-only). Where this plan conflicts with `AVALON-transfer-review.md`, THIS plan wins — `AVALON-transfer-review.md` is background, not an execution order. Where this plan conflicts with source code, SOURCE wins: retract the claim in writing and record the corrected `file:line`.

> **For agentic workers:** Each phase below is independently testable and committable. Sub-agents commit locally; NEVER push. Follow the steps in order. Do not skip a step because it looks obvious.

**Goal:** Close the engineering gap between dense Qwen3.8-27B (`qwen35.rs`) and Flash-Next (`qwen4exp_*.rs`) by removing host synchronisation from the Flash-Next forward, then adding device-side execution, graph capture, placement and MTP in that order.

**Architecture:** Q0 measures first. Q1a/Q1b/Q2/Q3/Q4 remove specific host readbacks. Q8 (graph capture) is blocked until Q2+Q3+Q4 are done. Q7 placement is only needed if VRAM forces it. Q9 MTP is last. New logic goes in NEW modules; the shared `qwen4exp_flash_next.rs` receives only call-site edits, serialised by an integrator.

**Tech Stack:** Rust workspace; HIPRTC kernels as string literals inside `.rs` files; `cargo test`; `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1`; `GRIM_KERNEL_TIMES=1`; `cli_decode_parity.rs`; `docs/benchmarks/<slug>.md`.

---

## 0. Rules for every agent (read twice)

1. **Two model paths exist. Never infer one from the other.** `qwen35.rs` (dense 27B, hybrid GDN+attention) and `qwen4exp_*.rs` (Flash-Next, 512 experts / 10 active, GDN + QSA + hyper-connections + PLE) are separate code. A feature present in `qwen35.rs` / `decode_graph.rs` does NOT exist on the qwen4 side unless found in `qwen4exp_*.rs` or code it calls. Before writing "already done", grep BOTH sides and cite both.
2. **Every claim needs `file:line`.** Grep HIP `__global__` symbol names, not Rust constants, when checking kernel dispatch. List a crate's files before concluding a feature is absent. "Looks implemented, isn't" is a known pattern: check for production callers outside tests.
3. **Plans and "phase results" are not evidence.** Only code and executed gates are.
4. **Never claim a number you did not measure.** Do not copy Avalon / Basalt / llama.cpp numbers into grim results. No GPU → write `NOT RUN — no GPU`.
5. **Fail loud.** A requested device path that fails falls back ONLY to the exact host oracle for that path, with one stderr line `[<path>] fallback: <reason>`. Never fall through to dense when a sparse mask exists. Never silently degrade.
6. **New code paths go behind env flags defaulting to existing behavior.** Gate order: correctness → compile → architecture-cleanliness → performance. Performance is non-blocking.
7. **Text diff is NOT a correctness oracle** (temp=0 generation is nondeterministic). Use token-ID parity, logit max-diff, `scripts/check-mtp-semantic-gate.sh`.
8. **Red phase first; never edit a test to make it pass; never loosen a tolerance.** If a plan-supplied test is wrong (known cases in §7), STOP and report; do not "fix" it silently.
9. **Never assume a symbol/API named in a plan exists. Read it.** If the real signature differs (e.g. `Device::ordinal()` returns `Option<usize>`, `grim-tensor/src/dtype.rs:23`), STOP and report.
10. **No new kernels unless the phase explicitly allows it.** Standing decisions: no new C++ files; kernels are HIPRTC string literals in `.rs` files; append new kernels at the END of shared `KERNEL_SOURCE`; wire format stays `GRIM\x01`. A HIP source change requires Gate D (32/32 token identity). Q3 is the only phase here that may add kernels, with owner approval.
11. **Fusion is allowed only if the reduction order is reproducible.** A prior fusion changed bytes and greedy text diverged (session `79b865a4`). Byte-identity gate first.
12. **One phase = one diff domain = one commit.** No push. No scope expansion. If you need to touch a file you do not own, STOP.
13. **Do not run the full Flash-Next checkpoint with a bare `grim-cli run`.** Check `free -g` and VRAM first, cap the think phase, `kill -9` hung PIDs.
14. **Mark claims needing hardware with `TODO(gpu-verify)`.**
15. **GPU tests skip silently.** Always `GRIM_REQUIRE_GPU=1`; check executed count. 0 executed = failure.
16. **Bench:** 3 runs per arm, median, ±1 tok/s noise. Record in the phase's own `docs/benchmarks/<slug>.md`. No GPU → `NOT RUN — no GPU`.

---

## 1. Capability matrix: qwen35 vs qwen4exp (SOURCE-VERIFIED)

| Capability | qwen35 / 27B | qwen4exp / Flash-Next |
|---|---|---|
| Decode HIP-graph capture/replay | yes — `decode_graph.rs` string graph keys, e.g. `:5920` | **none** — no graph capture in `qwen4exp*.rs` [SRC] |
| Device argmax / sampler | yes — `gpu_argmax_into_dev` at `decode_graph.rs:5759,5915` | **none** — forward returns all logits (`qwen4exp_flash_next.rs:2480`, `Ok(self.output.forward(&normed)?)`), engine takes last row [SRC] |
| Multi-device layer placement | yes — `plan_layer_devices` `qwen35.rs:7489`, NextN reserve at `:7577-7582`, called `:2995` | **none** — struct holds one `Device` (`:2024-2032`) [SRC] |
| MTP | engine-wired, default OFF (`GRIM_MTP`, `qwen35.rs:2202`, `run.rs:1867`) | `Qwen38FlashNextMtp` wraps eager forward (`native_mtp.rs:309`) [SRC] |
| MoE routing | device `moe_route_topk_on_device` (`moe_dispatch.rs:296`) used at `decode_graph.rs:2070,9496,9970,10391,10835,14423`, `lfm2_graph.rs:1905`, `shared_moe.rs:1123`, `grim-nn/src/moe.rs:2670` | **host** — `router_logits.to_vec_f32()` at `:771` + host sort over 512 experts [SRC] |
| MoE grouped dispatch | Charon `moe_fused_grouped_dispatch_resident` (`moe_dispatch.rs:195`) | per-expert `forward_expert` + `axpy_on_device`; staging via `staged_to`; 8-entry cache `clear()` at `:686-722` [SRC] |
| GDN recurrence | device launchers exist (`gla_launchers.rs:49,144`); which one 27B decode calls is `TODO(gpu-verify)` | **host** — conv, alpha/beta, recurrence on host slices (`:1305-1367`, `qwen4exp_gdn.rs`) [SRC] |
| Attention | device kernels | device `qkv_attention` only when no QSA mask; QSA = host indexer, host K/V readback, host masked softmax (`:1504-1722`) [SRC] |

`shared_moe.rs:2731 route_topk(...)` is a HOST function. The device router is `moe_route_topk_on_device`. Do not confuse them.

---

## 2. Flash-Next forward: host-sync map (the real bottleneck)

Per decode token, per layer, in `crates/grim-models/transformer/src/qwen4exp_flash_next.rs`:

- MoE router: full 512-logit D2H + host sort/softmax (`:771-815`).
- Per selected expert: `staged_to(&target)` host→device when not cached (`:686-722`); cache `clear()` at 8 entries.
- GDN: qkv D2H → host `short_conv1d` → host alpha/beta → host `gated_delta_net_forward` → H2D (`:1305-1367`).
- QSA layers: K/V `to_vec_f32` (`:1534-1537,1562-1564`), host indexer + mask (`qwen4exp_qsa.rs:175,276,304`), host attention, `move_to_device` (`:1669-1710`). Cost grows with context length.
- Embedding: PLE n-gram lookup is host by design (`Qwen38NgramEmbedding::lookup_and_project`, table `to_vec_f32` at `:1972`); acceptable, but it blocks full-graph capture unless kept outside the graph.

Prefill additionally:

- MoE prefill is a per-token host loop (`:819-870`): per token, per expert, `forward_expert(...).to_vec_f32()` (`:852`) and per-token shared expert (`:859`). Each expert is re-staged per token. Dominant TTFT cost **on its face**, `TODO(gpu-verify)` until Q0 profiles it.
- QSA prefill falls back to dense (`:1695-1710`); mask is single-row (decode only).
- `output.forward` runs over all prompt rows although the engine consumes only the last row. Speculative verification needs multiple rows, so any slice must be conditional (Q1a).

**Consequence:** every earlier "Tier-1/2" win (QSA tile lists, prefetch ring, backend argmax, graph reuse) assumes a device-resident forward. None is reachable until the sync points above are removed. Sequence accordingly.

---

## 3. Sequencing (blocking relationships)

```
Q0 baseline profile ─────────────► gates every later claim
 ├─ Track MoE : Q1b expert-major prefill ─► Q2 device router ─► Q5 residency/prefetch
 ├─ Track GDN : Q3 device GDN (decode step, then prefill chunk)
 ├─ Track ATT : Q4 QSA device gather (decode) ─► (later) tile lists / device indexer
 ├─ Track ENG : Q1a last-row lm_head (prefill) ; Q6 device argmax (greedy)
 └─ Q2 + Q3 + Q4 done ─► Q8 graph capture ─► Q7 placement/2-GPU (can precede Q8 if VRAM-forced)
                                           └► Q9 MTP last
```

- Q0 blocks everything. Count D2H syncs and time per layer for decode and prefill before building.
- Q8 is blocked until no host read remains inside the captured region (router, GDN, QSA, MoE staging). Do not start it early.
- File contention: `qwen4exp_flash_next.rs` is touched by Q1b, Q2, Q3, Q4, Q5. Put new logic in NEW modules (suggested: `qwen4exp_moe_device.rs`, `qwen4exp_gdn_device.rs`) and leave only a call-site edit in the shared file. Call-site edits are serialised by an integrator; no two agents edit the same line range concurrently. Re-issue the ownership table before starting.

---

## 4. Numeric TDD contract (unchanged)

Tolerance ladder: bitwise copies/gathers = 0 mismatches; f32 oracle ≤1e-5; indexer score <1e-4; f16/WMMA ≤1e-3 rel; model logits same top-1 and max diff <1e-2; Gate D 32/32 tokens; lossless PPL Δ ≤0.01; lossy changes use top-1/KL, never byte identity. **Never use 0.5 abs** (`PLAN-rocm-test-numerical-audit.md:35`).

Three layers per phase: unit oracle on CPU → cross-crate integration → end-to-end parity + A/B (3 runs/arm, median, ±1 tok/s noise). Report format: `COMMAND`, `EXECUTED`, `BEFORE`, `AFTER`, `NUMERIC GATE`, `TOKEN PARITY`, `VERDICT`. Always `GRIM_REQUIRE_GPU=1`; 0 executed = failure.

---

## 5. Ownership table (re-issued — NEW modules to avoid contention)

| Path (under `/drive/bigfast/grim/`) | Owner | Scope |
|---|---|---|
| `crates/grim-models/transformer/src/qwen4exp_baseline_probe.rs` (new) | Q0 | instrumentation helpers only |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q0 (via INTEGRATOR) | instrumentation call inside `Qwen38FlashNextBlock::forward` (`:1247`); serial call-site edit |
| `docs/benchmarks/flash-next-baseline.md` (new) | Q0 | results |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q1a (via INTEGRATOR) | forward end `:2480` conditional last-row slice only |
| `crates/grim-engine/src/engine/scheduler.rs` | Q1a | `drive_prefill` `:166` / `drive_prefill_inner` `:178` |
| `crates/grim-core/src/model.rs` | OWNER-APPROVAL ONLY | `CausalLm` trait `:153` — signature change requires explicit owner approval; otherwise Q1a STOPs |
| `docs/benchmarks/last-row-lmhead.md` (new) | Q1a | results |
| `crates/grim-models/transformer/src/qwen4exp_moe_device.rs` (new) | Q1b then Q2 | Q1b creates the module and expert-major helper; Q2 appends the device-router helper after Q1b lands |
| `crates/grim-models/transformer/src/lib.rs` | INTEGRATOR | `pub mod` lines `:215-225` — integrator adds each new module's declaration when landing it |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q1b/Q2 (via INTEGRATOR) | MoE forward call sites `:760-875` only; serial |
| `docs/benchmarks/moe-prefill-expert-major.md` (new) | Q1b | results |
| `docs/benchmarks/device-router.md` (new) | Q2 | results |
| `crates/grim-backend-rocm/src/device/routing/moe_dispatch.rs:296` | Q2 | READ ONLY; if no route_mode matches, STOP |
| `crates/grim-models/transformer/src/qwen4exp_gdn_device.rs` (new) | Q3 | new module |
| `crates/grim-backend-rocm/src/kernels/gla_kernels.rs` | Q3 | ONLY with owner-approved new kernel, appended at END of `KERNEL_SOURCE`; Gate D after |
| `crates/grim-backend-rocm/src/device/compute/gla_launchers.rs` | Q3 | new launcher for the approved kernel |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q3 (via INTEGRATOR) | GDN call site `:1305-1367` only; serial |
| `docs/benchmarks/device-gdn.md` (new) | Q3 | results |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q4 | QSA dispatch `:1620-1648` only (widened to yield `(mask, sel)`) |
| `crates/grim-models/transformer/tests/qwen4exp_qsa_wiring_test.rs` | Q4 | gate test |
| `crates/grim-models/transformer/tests/qsa_device_gather_integration.rs` (new) | Q4 | cross-crate numeric test |
| `docs/benchmarks/qsa-device-gather.md` (new) | Q4 | results |
| `crates/grim-memory/src/moe_budget.rs` | Q5 | `UseCappedResidentPolicy` beside `:212` |
| `crates/grim-memory/src/lib.rs` | Q5 | export near `:17-18` |
| `crates/grim-memory/tests/moe_use_victim.rs` (new) | Q5 | unit tests |
| `crates/grim-engine/tests/moe_policy_integration.rs` (new) | Q5 | cross-crate behavior test |
| `docs/benchmarks/expert-residency.md` (new) | Q5 | results |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q5 (via INTEGRATOR) | staging cache `:686-722` only; serial, AFTER Q4 lands |
| `crates/grim-engine/src/engine/speculative.rs` / `model_registry.rs` | Q6 | Flash-Next greedy argmax boundary (design-first; see §6 Q6) |
| `crates/grim-models/transformer/src/qwen4exp_flash_next.rs` | Q6 (via INTEGRATOR) | logits pointer exposure at `:2480` only |
| `docs/benchmarks/qwen4-argmax.md` (new) | Q6 | results |
| `docs/design/qwen4exp-placement.md` (new) | Q7 | design note ONLY; no code without owner approval |
| `crates/grim-models/transformer/src/qwen4exp_graph.rs` (new, later) | Q8 | string-keyed graph capture module; blocked by Q2+Q3+Q4 |
| `docs/benchmarks/qwen4-graph-capture.md` (new) | Q8 | results |
| `crates/grim-speculative/src/draft_policy.rs` | Q9 | `may_verify` + probe exception; only after MTP enabled |
| `crates/grim-speculative/src/speculative_wrapper.rs` | Q9 | wiring site; only after MTP enabled |
| `crates/grim-speculative/tests/may_verify_soundness.rs` (new) | Q9 | soundness + recovery test |
| `docs/benchmarks/mtp-may-verify.md` (new) | Q9 | results |
| `docs/benchmarks.md` | NO OWNER | final integration only |

`AVALON-transfer-review.md` is read-only during execution.

---

## 6. Phase seeds (Why / Where / What exists / Build / Limits / Gates)

### Q0 — Baseline sync/time profile (no behavior change)

**NOTE: Q0's instrumentation call site lives inside `Qwen38FlashNextBlock::forward` (`qwen4exp_flash_next.rs:1247`), which is INTEGRATOR-owned. Q0 is therefore NOT independently committable: the probe module and benchmark doc are Q0's, but the one-line forward call needs the integrator. State this in the Q0 report.**

- [ ] **Q0.1 RED:** create `crates/grim-models/transformer/src/qwen4exp_baseline_probe.rs` with a `ProbeStage` enum (`Router`, `ExpertStage`, `Gdn`, `Qsa`, `LmHead`) and a `span(stage, f)` wrapper that, when `GRIM_FLASH_PROFILE=1`, accumulates wall time and D2H/H2D counts; when unset it must be a zero-cost pass-through (`#[inline] fn span` that just calls `f()`). Add a unit test asserting the unset path returns `f()`'s value unchanged. Run `cargo test -p grim-models-transformer --lib qwen4exp_baseline_probe` → FAIL (module missing).
- [ ] **Q0.2 GREEN:** implement until the unit test passes. Integrator then adds `pub mod qwen4exp_baseline_probe;` to `crates/grim-models/transformer/src/lib.rs:215-225` (alphabetical: after `qwen4exp_qsa_blocks`) and one `probe::span(...)` call per stage inside `forward` at `:1247`. Run `cargo test -p grim-models-transformer --lib` → PASS; token identity unchanged.
- [ ] **Q0.3 Measure:** Flash-Next, (a) 1-token decode at ~1k context, (b) 1-token decode at ~19k context, (c) ~2k-token prefill. `GRIM_FLASH_PROFILE=1 GRIM_KERNEL_TIMES=1`. Record per-layer per-stage wall time and D2H/H2D counts in `docs/benchmarks/flash-next-baseline.md` using the §1.3 format. Report the dominant stage. This table decides Q1-Q4 order.
- [ ] **Q0.4 commit:** `git add crates/grim-models/transformer/src/qwen4exp_baseline_probe.rs crates/grim-models/transformer/src/lib.rs crates/grim-models/transformer/src/qwen4exp_flash_next.rs docs/benchmarks/flash-next-baseline.md && git commit -m "perf(flash): baseline sync/time profile behind GRIM_FLASH_PROFILE"`. Do NOT push.

### Q1a — Last-row-only lm_head on prefill

- **Why:** forward computes `[seq, 248320]` logits; engine uses last row. [SRC] both halves; cost `TODO(gpu-verify)` until Q0.
- **Where:** `self.output.forward(&normed)` at `qwen4exp_flash_next.rs:2480` (end of `CausalLm::forward`); caller `crates/grim-engine/src/engine/scheduler.rs:166 drive_prefill`.
- **Constraints:** speculative verification and any consumer of non-last rows must still get all rows. `set_last_hidden_state(normed.clone())` must keep the FULL normed tensor. The model cannot tell prefill from verify through the current forward signature: if the knob needs a `CausalLm` trait change (`crates/grim-core/src/model.rs:153`), STOP and get owner approval; do not change the trait unilaterally.
- **Gates:** top-1 and last-row logit max-diff vs current path. Bitwise preferred; if a GEMV-on-row vs row-slice-of-GEMM differs, gate is `<1e-2` + token parity and the report says which. Flag default OFF.
- **Status:** DESIGN-AND-MEASURE phase. Do not start before Q0 confirms lm_head is a measurable share; do not start without the trait-constraint answer.

### Q1b — Expert-major MoE prefill

- **Why:** per-token/per-expert re-staging at `:819-870`. Expert-major grouping stages each expert once per chunk.
- **Where:** the `else` (prefill) branch of the MoE forward, `:819-870`. New helper in `qwen4exp_moe_device.rs`.
- **Build:** group `(token, expert)` pairs by expert; gather rows; run each expert once; store per-`(token, slot)` outputs and reduce per token in ORIGINAL top-k slot order so output is bitwise-identical to the per-token loop. Batch the shared expert over all tokens (`:859`). Gather/scatter device ops: `TODO(gpu-verify)` whether they exist in `grim_nn::modules`; if not, host gather into CPU tensors then `move_to_device` per expert is acceptable for the first step (hidden states are already on host in this branch). No new kernels.
- [ ] **Q1b.1 RED unit test** in new `crates/grim-models/transformer/tests/moe_expert_major_prefill.rs`: build a 4-token x 6-expert deterministic case (seeded LCG like `parity_cpu_rocm.rs:8`), run the EXISTING per-token loop (`:819-870`) and the new expert-major helper on the same inputs, assert per-layer outputs are **bitwise identical** (`==` on every f32, not a tolerance). Include: an expert with 1 token, an expert selected by all tokens, and a top-k tie (two experts with equal logit). Run `cargo test -p grim-models-transformer --test moe_expert_major_prefill` → MUST FAIL to compile (helper missing). If it passes, STOP.
- [ ] **Q1b.2 GREEN:** implement `expert_major_prefill(...)` in `crates/grim-models/transformer/src/qwen4exp_moe_device.rs`; integrator adds `pub mod qwen4exp_moe_device;` to `lib.rs:215-225` and one call-site branch at `:819` behind `GRIM_MOE_EXPERT_MAJOR=1` (default OFF). Re-run the unit test → PASS, bitwise.
- [ ] **Q1b.3 integration gate:** real Flash-Next checkpoint, ~2k prefill, gate OFF vs ON in the same process: token IDs identical, per-layer outputs bitwise. Run through the existing `plan_journey_e2e.rs` pattern if a Flash-Next journey exists; otherwise use the weight-loading test fixture. Record max diff (must be 0).
- [ ] **Q1b.4 A/B:** 3 runs per arm at ~2k prefill, `GRIM_FLASH_PROFILE=1`; record TTFT and per-stage time in `docs/benchmarks/moe-prefill-expert-major.md` (§1.3 format). If slower or any token differs, keep OFF and record negative.
- [ ] **Q1b.5 commit:** `git add crates/grim-models/transformer/src/qwen4exp_moe_device.rs crates/grim-models/transformer/src/lib.rs crates/grim-models/transformer/src/qwen4exp_flash_next.rs crates/grim-models/transformer/tests/moe_expert_major_prefill.rs docs/benchmarks/moe-prefill-expert-major.md && git commit -m "perf(flash): env-gated expert-major MoE prefill"`. Do NOT push.

### Q2 — Device router for Flash-Next MoE

- **Why:** removes per-layer 512-logit D2H and host sort (`:771-815`), first prerequisite for graph capture.
- **What exists:** `moe_route_topk_on_device(logits, bias, out_tokens, out_experts, out_weights, seq_len, num_experts, top_k, route_mode, norm_weights)` at `moe_dispatch.rs:296`, tested in `crates/grim-backend-rocm/tests/moe_d2d_routing_gpu.rs` (softmax, sqrtsoftplus, renorm).
- **Host semantics to match exactly** [SRC `:771-815`]: softmax over ALL experts (max-subtracted); top-k by logit descending with stable sort (ties → lower index); weight = `exp(l-max)/denom × routed_scaling_factor`; no renormalization of top-k. Read route_mode ids and `norm_weights` semantics in `moe_dispatch.rs`; if no mode reproduces this, STOP and report; do not add a mode silently. Confirm where `routed_scaling_factor` is applied.
- **Build:** device router call → D2H of only the 10 expert ids (+10 weights) for the staging path, until Q8. Use `moe_route_topk_on_device`, NOT host `route_topk`.
- [ ] **Q2.1 RED test** appended to `crates/grim-backend-rocm/tests/moe_d2d_routing_gpu.rs` (same file, new test — coordinate with WP owners; this file has no other owner in this plan): a Flash-Next-shaped case (512 experts, top_k 10, `route_mode` matching the host block at `:771-815`) with deliberate ties (two equal logits at adjacent indices) and an all-equal row. Assert device expert IDs are **identical** to the host block's IDs and device weights `<1e-4` vs host. Run `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 cargo test -p grim-backend-rocm --test moe_d2d_routing_gpu -- --ignored --nocapture` → the new test MUST FAIL (helper missing). If it passes, STOP.
- [ ] **Q2.2 GREEN:** implement the helper in `qwen4exp_moe_device.rs` (after Q1b lands) that calls `moe_route_topk_on_device` and returns `(ids, weights)`; integrator adds the call-site branch at `:771` behind `GRIM_MOE_DEVICE_ROUTER=1` (default OFF), keeping the host block as oracle. Re-run the Q2.1 test → PASS.
- [ ] **Q2.3 integration gate:** same-process Flash-Next decode, gate OFF vs ON at 1k and 19k context: token IDs identical, per-layer routing IDs identical, weights `<1e-4`.
- [ ] **Q2.4 A/B:** 3 medians, `GRIM_FLASH_PROFILE=1`, decode tok/s and per-stage router time in `docs/benchmarks/device-router.md`. If no win, keep OFF and record negative.
- [ ] **Q2.5 commit:** `git add crates/grim-models/transformer/src/qwen4exp_moe_device.rs crates/grim-models/transformer/src/lib.rs crates/grim-models/transformer/src/qwen4exp_flash_next.rs crates/grim-backend-rocm/tests/moe_d2d_routing_gpu.rs docs/benchmarks/device-router.md && git commit -m "perf(flash): env-gated device MoE router"`. Do NOT push.

### Q3 — Device GDN for qwen4 (decode step first, then prefill chunk)

- **Why:** GDN is on host (`:1305-1367`); largest per-layer sync after router.
- **What exists:** device GDN launchers in qwen35 stack (`gla_launchers.rs:49,144`); host oracle for qwen4 in `qwen4exp_gdn.rs`. HIP kernel `gdn_wy_chunk_64_kernel` (`gla_kernels.rs:198-245`) is a placeholder: builds A then writes `out = v + s*0.0`; `GLA_WY_CHUNK_KERNEL_SOURCE` has no launcher. Do not treat it as a WY implementation. [REMOVED 2026-12-09: dead placeholder deleted from `gla_kernels.rs`; the real chunked GPU path is the v5_chunk64 pipeline (`grim_gdn_chunk64_fwd`).]
- **Known difference** [REVIEW]: qwen4 GDN gate is sigmoid, Qwen3.5 uses silu (upstream `qwen4exp.cpp:1088-1218`). Verify against `qwen4exp_gdn.rs`, which wins. Do not reuse qwen35 kernel without parity oracle against qwen4 host path.
- **Build:** first locate which launcher 27B decode graph actually calls (read `decode_graph.rs` GDN section; do not assume). Then a qwen4 device decode step (conv state + gates + recurrence on device), host path kept. Kernel additions ALLOWED here ONLY, each proposed to owner, appended at END of `KERNEL_SOURCE`, Gate D afterward.
- [ ] **Q3.1 locate:** read `decode_graph.rs` GDN section and record which `gla_launchers.rs:49,144` launcher the 27B decode graph calls, with dims and gate function. Write the answer into `docs/benchmarks/device-gdn.md` before any code.
- [ ] **Q3.2 RED oracle test** in new `crates/grim-models/transformer/tests/qwen4exp_gdn_device.rs`: seeded signed inputs (positive and negative), 1-row and multi-row cases, compare the planned device step against `qwen4exp_gdn.rs` host oracle; assert state AND output `<1e-5` abs. MUST FAIL (device path missing).
- [ ] **Q3.3 owner approval:** present the kernel/launcher design (`qwen4exp_gdn_device.rs` + new launcher in `gla_launchers.rs`, kernel string appended at END of `KERNEL_SOURCE` in `gla_kernels.rs`) to the owner. No code before approval.
- [ ] **Q3.4 GREEN:** implement after approval; run the Q3.2 test → PASS; add a 10-step recurrence drift check (state after 10 steps vs host oracle, `<1e-5` per step, cumulative drift reported); Gate D (32/32) because HIP source changed.
- [ ] **Q3.5 integration + A/B:** Flash-Next decode token parity ON vs OFF at 1k/19k; 3-median tok/s A/B with `GRIM_FLASH_PROFILE=1` in `docs/benchmarks/device-gdn.md`. If slower or tokens differ, keep OFF, record negative.
- [ ] **Q3.6 commit:** `git add crates/grim-models/transformer/src/qwen4exp_gdn_device.rs crates/grim-models/transformer/src/lib.rs crates/grim-models/transformer/src/qwen4exp_flash_next.rs crates/grim-backend-rocm/src/kernels/gla_kernels.rs crates/grim-backend-rocm/src/device/compute/gla_launchers.rs crates/grim-models/transformer/tests/qwen4exp_gdn_device.rs docs/benchmarks/device-gdn.md && git commit -m "perf(flash): env-gated device GDN decode step"`. Do NOT push.

### Q4 — QSA device gather (decode), corrected WP-A

- **Why:** decode reads K/V back across bus per sparse layer per token (`:1534-1564`), O(context).
- **What exists:** `grim_qsa_index_score`, `grim_kv_gather_f32` (`qkv_attention.rs:6068`); launchers `launch_kv_gather_f32:7670`, `launch_qsa_index_score`; only test callers (`tests/qsa_gather_parity.rs:146,236,351`).
- **Honest scope:** removes K/V readback and host attention for `seq_len==1` ONLY. Indexer scoring and mask stay host. Prefill stays dense (`:1695-1710`). Do NOT claim TTFT gain from this package.
- **Corrections applied:** `sel` is declared inside the `Some(qcfg) => { ... }` arm (~`:1627`) and is out of scope after the match; the match must yield `(mask, sel)` (owned range widened to roughly 1620-1648; integrator re-issues ranges). `x.device().ordinal()` is `Option<usize>` (`dtype.rs:23`); use `ok_or(..)`, never direct `shared_if_alive`.
- [ ] **Q4.1 RED unit test** in `crates/grim-models/transformer/tests/qwen4exp_qsa_wiring_test.rs`: assert `qsa_device_gather_enabled()` is false by default and true under `GRIM_QSA_DEVICE_GATHER=1` (mutex-guarded env, pattern `qwen4exp_qsa_wiring_test.rs:87-104`). Run `cargo test -p grim-models-transformer --test qwen4exp_qsa_wiring_test` → MUST FAIL (function missing). If it passes, STOP.
- [ ] **Q4.2 GREEN gate function:** add to `qwen4exp_flash_next.rs` before `impl Qwen38FlashNextBlock` (`:934`):
```rust
/// Tier-1 transfer: device-side QSA gather. Default OFF. When off, the
/// existing host indexer/masked-softmax oracle is the only path.
#[inline]
pub(crate) fn qsa_device_gather_enabled() -> bool {
    std::env::var("GRIM_QSA_DEVICE_GATHER").ok().as_deref() == Some("1")
}
```
  Do not change `GRIM_QWEN38_QSA` parsing at `:1516-1519`.
- [ ] **Q4.3 widen the match.** Change the `qsa_keep` match (`:1625-1636`) so the `Some` arm returns `(mask, sel)` instead of `Some(mask)`: `Some((crate::qwen4exp_qsa::build_top_k_mask(kv_len, &sel, None)?, sel))` and `None => None`. The integrator owns lines ~1620-1648 for this edit.
- [ ] **Q4.4 device branch.** Insert AFTER the match closes and BEFORE `dev.qkv_attention` at `:1648`:
  1. Guard: `qsa_keep.is_some() && seq_len == 1 && qsa_device_gather_enabled()` and the device is ROCm. Else skip the branch.
  2. `let (mask, sel) = ...; let n_ids = sel.len();` If `n_ids == 0`, skip.
  3. IDs: `let ids_f32: Vec<f32> = sel.iter().map(|&i| f32::from_bits(i as u32)).collect();` (convention `qsa_gather_parity.rs:137-141`); `cpu_tensor` + `grim_nn::modules::move_to_device` (pattern `:1697-1702`).
  4. `let stride = (*num_kv_heads * *head_dim).max(1);` allocate `k_g`/`v_g` with the device-zero pattern used in this function.
  5. `let ordinal = x.device().ordinal().ok_or_else(|| ...)?;` then `RocmDevice::shared_if_alive(ordinal)` (pattern `commandr.rs:122`); on `None`, log `[qsa-device-gather] fallback: no live device` and fall through to the host oracle.
  6. `launch_kv_gather_f32(...)` (`qkv_attention.rs:7670-7727`).
  7. `dev.qkv_attention(q_rope, k_g, v_g, *num_kv_heads, n_ids, (n_ids - 1) as u32, None, &out_shape, None, None)?`. **`cache_offset` MUST be `n_ids - 1`.** With `0` the kernel bounds each query to `[0, i+1)` (`qkv_attention.rs:344-347`) and the attention is silently wrong (every query sees only the first gathered cell).
  8. Wrap the result exactly as `:1660-1666`.
  9. On ANY `Err`: log ONE stderr line `[qsa-device-gather] fallback: <reason>` and fall through to the host oracle at `:1669-1721`. Never return the error, never fall through to dense while a mask exists.
- [ ] **Q4.5 Layer-2 integration test** in `crates/grim-models/transformer/tests/qsa_device_gather_integration.rs`: same-process gate OFF vs ON, Flash-Next checkpoint slice via the `qwen4exp_weight_loading_test.rs` fixture, seq_len=1, contexts ~1k and ~19k. Assert logits max-diff `≤1e-4`, identical top-1, and `n_ids == qcfg.select_width(n_kv).min(kv_len)`. `#[ignore]` + `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1`; if no checkpoint slice fixture exists, write `NOT RUN` and STOP.
  `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 cargo test -p grim-models-transformer --test qsa_device_gather_integration -- --ignored --nocapture` → PASS, executed 1.
- [ ] **Q4.6 existing numeric gates.** `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 cargo test -p grim-backend-rocm --test qsa_gather_parity -- --ignored --nocapture` → 3 tests, 0 bitwise mismatches (`:209`), score `<1e-4` (`:267`). Then `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test cli_decode_parity -- --ignored --nocapture` → same top-1, max diff `<1e-2`.
- [ ] **Q4.7 A/B.** 1k and 19k context decode, 3 medians, OFF vs ON, `GRIM_FLASH_PROFILE=1`: record decode tok/s and per-layer QSA time in `docs/benchmarks/qsa-device-gather.md`. This is a DECODE win; do not claim prefill TTFT. If slower or any token differs, keep OFF, record negative.
- [ ] **Q4.8 commit:** `git add crates/grim-models/transformer/src/qwen4exp_flash_next.rs crates/grim-models/transformer/tests/qwen4exp_qsa_wiring_test.rs crates/grim-models/transformer/tests/qsa_device_gather_integration.rs docs/benchmarks/qsa-device-gather.md && git commit -m "perf(flash): env-gated device QSA gather with host oracle"`. Do NOT push.

### Q5 — Expert residency (corrected WP-B) and a real prefetch stream

**NOTE: the policy CODE below must be written by the executing agent — it is specified here in full, not pre-existing.** The old WP-B text described the tests but the implementation was never written; write it exactly as specified.

**Q5 is TWO separate realities — do not conflate them:**
- **(a) Host residency policy** at `:686-722`: `keep_hottest`, cap/halving/MRU, per-block instance (512 experts). Feasible now; needs real-trace hit-rate + token/logit parity.
- **(b) "Real prefetch stream"**: NEW HIP work — `expert_prefetch_stream.rs` currently has NO `hipStreamCreate`/`hipMemcpyAsync`/`hipEvent*` (grep-verified); `enqueue_next_layer_prefetch` copies host slices into `Vec<u8>` ring slots and `sync_layer_ready` flips a bool. That is a different, bigger job than "wire" and is NOT part of Q5 step 1. When (b) is eventually implemented, ALSO fix the stale module doc — it claims a "secondary HIP stream" and a "completion event" that do not exist (clean-code-guard: doc must match implementation).

- **Why:** staging cache `clear()`s at 8 entries (`:695-698`); use-based eviction keeps hot experts.
- **Step 1 (host only):** `UseCappedResidentPolicy` (cap 15, halving clock, MRU tie-break), ONE INSTANCE PER MOE BLOCK (512 experts), in `grim-memory/src/moe_budget.rs` beside `LruResidencyTracker:212`. Wire only at `:686-722` behind `GRIM_MOE_USE_VICTIM=1`, and that wiring is INTEGRATOR-only, AFTER Q4 lands (serial: same file).
- **Corrected tests:** the old red test `assert_eq!(p.victim(&[]), Some(2))` was WRONG — experts 3..7 have 0 looks and `min_by_key` returns the FIRST minimum → `Some(3)`. Give every other expert ≥2 looks so expert 2 is the unique minimum. `p.look(0) < 20` was vacuous (cap is 15); assert a post-halving value strictly below pre-halving (count 8 → 4). Add an explicit MRU tie-break rule and test it.
- [ ] **Q5.1 RED unit tests** in new `crates/grim-memory/tests/moe_use_victim.rs`:
```rust
#[test]
fn least_used_expert_is_the_unique_victim() {
    let mut p = grim_memory::moe_budget::UseCappedResidentPolicy::new(8, 256);
    // Every expert except 2 gets >=2 looks, so 2 is the UNIQUE minimum.
    for _ in 0..3 { p.count_look(0); p.count_look(1); p.count_look(3); p.count_look(4);
                     p.count_look(5); p.count_look(6); p.count_look(7); }
    p.count_look(2);
    assert_eq!(p.victim(&[]), Some(2));
}
#[test]
fn halving_strictly_reduces_counts_below_cap() {
    let mut p = grim_memory::moe_budget::UseCappedResidentPolicy::new(8, 256);
    for _ in 0..8 { p.count_look(0); }
    assert_eq!(p.look(0), 8);
    for _ in 0..256 { p.begin_token(); }
    assert_eq!(p.look(0), 4, "halving must be exact: 8 -> 4");
    assert!(p.look(0) < 8);
}
#[test]
fn mru_tie_break_prefers_most_recently_used_among_equals() {
    let mut p = grim_memory::moe_budget::UseCappedResidentPolicy::new(8, 256);
    p.count_look(5); p.count_look(6);          // equal counts
    p.touch(6);                                 // 6 used most recently
    assert_eq!(p.victim(&[]), Some(5), "MRU among equals is kept, LRU among equals is the victim");
}
#[test]
fn cap_is_15() {
    let mut p = grim_memory::moe_budget::UseCappedResidentPolicy::new(8, 256);
    for _ in 0..1000 { p.count_look(3); }
    assert_eq!(p.look(3), 15);
}
```
  Run `cargo test -p grim-memory --test moe_use_victim` → MUST FAIL to compile. If it passes, STOP.
- [ ] **Q5.2 GREEN — write the policy** in `crates/grim-memory/src/moe_budget.rs` after `LruResidencyTracker` (`:325`):
```rust
/// Use-capped residency policy (Basalt tier_policy transfer).
/// cap = 15 looks; counts halve every `half_life` tokens; MRU tie-break:
/// among equal counts the MOST recently used expert is kept and the LEAST
/// recently used is the victim.
#[derive(Debug, Clone)]
pub struct UseCappedResidentPolicy {
    looks: Vec<u16>,
    last_seen: Vec<u64>,
    clock: u64,
    half_life: u64,
}

impl UseCappedResidentPolicy {
    pub fn new(n_experts: usize, half_life: u64) -> Self {
        Self { looks: vec![0; n_experts], last_seen: vec![0; n_experts], clock: 0, half_life: half_life.max(1) }
    }
    pub fn begin_token(&mut self) {
        self.clock += 1;
        if self.clock % self.half_life == 0 {
            for c in &mut self.looks { *c /= 2; }
        }
    }
    pub fn count_look(&mut self, expert: usize) {
        if let Some(c) = self.looks.get_mut(expert) {
            *c = c.saturating_add(1).min(15);
        }
        if let Some(t) = self.last_seen.get_mut(expert) {
            *t = self.clock;
        }
    }
    /// Mark an expert as touched WITHOUT incrementing its use count (MRU bookkeeping).
    pub fn touch(&mut self, expert: usize) {
        if let Some(t) = self.last_seen.get_mut(expert) { *t = self.clock; }
    }
    pub fn look(&self, expert: usize) -> u16 { self.looks.get(expert).copied().unwrap_or(0) }
    pub fn forget_use(&mut self) { for c in &mut self.looks { *c = 0; } }
    pub fn victim(&self, protected: &[usize]) -> Option<usize> {
        let mut best: Option<(u16, u64, usize)> = None; // (looks, oldest last_seen, index)
        for (i, c) in self.looks.iter().enumerate() {
            if protected.contains(&i) { continue; }
            let key = (*c, self.last_seen[i]);
            let better = match best {
                None => true,
                Some((bc, bt, _)) => *c < bc || (*c == bc && self.last_seen[i] < bt),
            };
            if better { best = Some(key); }
        }
        best.map(|(_, _, i)| i)
    }
    pub fn keep_hottest(&self, keep: &[usize]) -> Vec<usize> {
        let mut v = keep.to_vec();
        v.sort_unstable_by(|a, b| {
            self.look(*b).cmp(&self.look(*a))
                .then_with(|| self.last_seen[*b].cmp(&self.last_seen[*a]))
        });
        v
    }
}
```
  Export from `crates/grim-memory/src/lib.rs` beside the `moe_budget` exports. Run `cargo test -p grim-memory --test moe_use_victim -- --nocapture` → PASS, executed 4. If any test fails, fix the implementation, not the test.
- [ ] **Q5.3 Layer-2 cross-crate integration test** in new `crates/grim-engine/tests/moe_policy_integration.rs`: drive 64 deterministic routing steps through the engine-side MoE fixture from `crates/grim-engine/tests/moe_aware_runtime_integration.rs:45-53`; assert (a) the victim never lands on an expert used in the last 4 steps when `protected` is supplied, (b) policy hit-rate ≥ existing LRU tracker hit-rate on the same trace, (c) gate OFF reproduces clear-all behaviour. Run `cargo test -p grim-engine --test moe_policy_integration -- --nocapture` → PASS.
- [ ] **Q5.4 wiring (INTEGRATOR, AFTER Q4).** At `qwen4exp_flash_next.rs:695-698`, gate ON: evict everything outside `policy.keep_hottest(&cached_ids)` (same 8-entry cap); gate OFF: keep `cache.clear()`. Feed `count_look` from the existing stage lookup; `forget_use` at prompt start. Do NOT touch device-resident weights or `moe.rs` math. Do NOT call `expert_prefetch_stream.rs` as if it were a real stream — it is a CPU stub; replacing it is a SEPARATE later package.
- [ ] **Q5.5 gates + A/B.** Real Flash-Next routing trace (NOT a synthetic trace — synthetic hit-rate is not evidence): token parity ON vs OFF (same top-1, `<1e-2` max logit diff), 3-median decode tok/s and hit-rate at 19k in `docs/benchmarks/expert-residency.md`. `TODO(gpu-verify)` on any speed claim.
- [ ] **Q5.6 commit:** `git add crates/grim-memory/src/moe_budget.rs crates/grim-memory/src/lib.rs crates/grim-memory/tests/moe_use_victim.rs crates/grim-engine/tests/moe_policy_integration.rs crates/grim-models/transformer/src/qwen4exp_flash_next.rs docs/benchmarks/expert-residency.md && git commit -m "perf(memory): env-gated use-capped expert residency"`. Do NOT push.

### Q6 — Device argmax for qwen4 greedy (REPLACES deleted WP-C2 argmax task)

- **Why:** qwen4 returns full logits and does host argmax in the engine; qwen35's main path already avoids this.
- **Where:** the engine/model boundary for Flash-Next, **NOT** `decode_graph.rs:6179` (that is qwen35's NextN draft path; `logits_s` is moved into `Arc::new(logits_s)` at `:6165`, so the old plan's `logits_s.device_ptr()` was a use-after-move; the pinned-D2H body depends on chain-state variables not in scope). The path also still returns logits to its caller.
- **Build:** `gpu_argmax_into_dev` (`kernel_infra.rs:215-241`) over the output result + one 4-byte pinned D2H, mirroring `decode_graph.rs:5748-5772`. Greedy only; any path needing logits (sampling, constrained decoding, speculation) keeps them. Logits ownership: do not move storage before taking its pointer.
- **Gates:** device argmax vs CPU over full vocab (248320) including ties (lowest index), all-equal row, last-index max; token parity. [REVIEW] Avalon found this neutral on ROCm — A/B before believing a gain.
- **Placement:** keep ONLY the placement regression test from old WP-C2. `qwen35.rs:7577-7582` already subtracts `nextn_reserve_bytes`; a test is enough. Do not "fix" it.

### Q7 — Two-device placement for Flash-Next

- **Why:** qwen4 has a single device. A checkpoint that does not fit one card needs placement or expert offload. Whether runs use `Qwen38MoeExperts::Offloaded` is `TODO(gpu-verify)` — inspect before designing.
- **Build:** design note first (reuse `plan_layer_devices` ideas: reserve accounting for embedding, output head, NextN block). Needs owner approval; do not start without Q0 table. Dual-GPU hidden-state-only crossing is already how qwen35 works; TP2 was measured and closed (`plans/PLAN-tp2-decode.md`): do NOT reopen TP.
- **Gate:** design note reviewed by owner before code.

### Q8 — Decode graph capture for Flash-Next

- **Blocked by** Q2, Q3, Q4 (no host read inside captured region) and the PLE host lookup (must stay OUTSIDE the graph).
- **Build:** follow qwen35 pattern (string graph keys, `begin_graph_capture_force` / `replay_graph_force`, M-bucket prewarm).
- **Do NOT extend `DecodeGraphKey`** (`graph_capture.rs:18-37`): it is used by `GraphCaptureManager` / `DecodeBucketGraphPool` (tests, LFM2 P4), not by Qwen decode graphs (string keys). Qwen4 captures no graphs. A constant bool field is a no-op.

### Q9 — MTP / speculative for Flash-Next (last)

- Last. The MTP wrapper sits on the eager forward, so speculation can only pay once the main forward is fast.
- **may_verify:** DEFER until MTP is enabled for the target model. If built, it MUST include Basalt's probe exception (`kProbeChance=0.85`); otherwise once `chance[0]` looks low, speculation stops, no new observations arrive, and the EMA never recovers (permanent disable). Add a recovery test: low-chance period then high-chance period must re-enable.

---

## 7. Corrections to the OLD plan (apply before any agent executes it)

| Old WP | Verdict | Defect (source-verified) | Required change |
|---|---|---|---|
| WP-A QSA gather | KEEP, FIX | `sel` is arm-scoped; out of scope at old insertion point. `ordinal()` is `Option<usize>`. Decode-only. | Yield `(mask, sel)`; widen range to ~1620-1648; use `ok_or(..)`; remove TTFT claim. |
| WP-B residency | KEEP, FIX TESTS | Wrong victim test (first-zero wins); vacuous halving assertion. | Unique-minimum test; strict post-halving assertion; MRU tie-break; per-block instances. |
| WP-C1 may_verify | DEFER | Omits probe exception; soundness test restates body; MTP default OFF. | Build only after MTP on; include probe + recovery test. |
| WP-C2 nextn argmax | DROP (keep placement test only) | Wrong site; use-after-move; chain-state vars absent; still returns logits. | Replace with Q6; keep `qwen35.rs:7577-7582` test. |
| WP-D graph key | DROP | `DecodeGraphKey` not used by Qwen graphs; qwen4 captures none; constant bool is no-op. | Remove. |
| WP-E GDN WY A/B | KEEP, RELABEL | `GRIM_GDN_WY_CHUNK=1` switches host chunked formulation; HIP kernel placeholder. A/B compares host vs host. | Record as "host oracle comparison", not GPU-port evidence. |
| WP-INT-1 | MERGED into Q5 | Depends on Q4's range change. | The Flash-Next wiring is now **Q5.4** (integrator-only, after Q4 lands); there is no separate WP-INT-1 section. |

The old blanket "no new HIP kernel source" rule excluded the work that actually moves Flash-Next (Q3, later QSA tile lists). Rule 0.10 now allows it explicitly.

---

## 8. Corrections to AVALON-transfer-review.md

- Item 2 "GDN WY: WIRE" is overstated: placeholder kernel, host-only real path. It is a build, not a flag flip.
- F1.2 "fit charges NextN layers to output GPU" is already done for qwen35 (`qwen35.rs:7577-7582`); absent for qwen4 because no placement exists. Relevant only with Q7.
- Item 3 "expert prefetch: WIRE" — stub has no HIP stream. Build, don't wire.
- Item 4 "backend greedy: PORT" — done on qwen35 main path; absent on qwen4 (Q6). Avalon found it neutral on ROCm.
- Item 1 "QSA ... long-context TTFT" — production branch is `seq_len==1`; Q4 helps long-context decode, not prefill TTFT.
- "Reuse route_topk" — that is the host function; use `moe_route_topk_on_device`.

---

## 9. Concept verdicts for Flash-Next

| Concept | Verdict | Phase | Kernel? | Note |
|---|---|---|---|---|
| Expert-major prefill grouping | DO | Q1b | no | bitwise via slot-ordered reduce |
| Device router (existing asset) | DO | Q2 | no | prerequisite for graph capture |
| Device GDN (existing launchers) | DO | Q3 | yes | oracle = host `qwen4exp_gdn.rs` |
| QSA device gather (existing kernels) | DO | Q4 | no | decode only; tile lists later |
| Use-capped expert victim | DO | Q5 | no | host policy; real-trace evidence required |
| Bounded lend + MRU compaction | LATER | Q5+ | no | needs real device staging arena |
| Prefill expert byte ring / ubatch fit | LATER | Q5+ | maybe | needs real prefetch stream |
| ClassLRU/CRF + CPU share (llama1) | LATER | Q5+ | no | better-specified than partial P3 |
| Last-row lm_head | DO | Q1a | no | signature constraint |
| Backend greedy argmax | DO, A/B | Q6 | no | Avalon neutral on ROCm |
| Graph reuse / capture | LATER | Q8 | no | blocked by Q2-Q4 |
| Device SWA/position metadata → one graph | LATER | Q8 | small | only after graph exists |
| Pinned deferred checkpoint copy | LATER | — | no | follow-up TTFT; reuse P10 |
| may_verify early stop | DEFER | Q9 | no | with probe, after MTP on |
| Fused hc_post+norm | LATER | — | yes | byte-identity gate; low rank on RDNA3 |
| MoE tail skip | LAST, lossy | — | no | top-1/KL gate; default OFF |
| WMMA GDN chunk | LATER | Q3b | yes | only after device GDN and Q0 says prefill GDN dominates |
| IQ3_KS, FP8 KV, PDL, NVFP4, DFlash2, FR-Spec, mma.sync GDN | NO | — | — | wrong backend/model/needs new checkpoint |
| k-group sparsity skip | CLOSED | — | — | built and measured; default OFF |
| TP2 decode | CLOSED | — | — | measured stop verdict; pipeline split stays |

---

## 10. Open questions — resolve before building

1. Do real Flash-Next runs use `Qwen38MoeExperts::Offloaded`, `Bank`, or `Individual`? Decides Q1b/Q5 shape.
2. What does `load_tp` (`qwen4exp_flash_next.rs:2085`) do with `TensorParallelConfig` for this model? Not yet read.
3. Which GDN launcher does 27B decode graph call, and do its dims/gate match qwen4's? (Q3)
4. Is there any engine-side slice of prefill logits to the last row already? (Q1a)
5. Are gather/scatter-rows device ops available in `grim_nn::modules`? (Q1b)
6. `route_mode` ids and `norm_weights` semantics in `moe_dispatch.rs`, and where `routed_scaling_factor` is applied. (Q2)
7. Shape/layout of `k_rope`/`v` storage versus `[n_cells, stride]` expected by gather launcher. (Q4)

If an answer contradicts this file, trust the source, retract this file's claim explicitly, and record the corrected anchor.

---

## 11. Dense 27B track — not forgotten

Open, unverified here: current 27B TTFT; enforcing native MTP; dual-GPU pipeline latency; graph reuse across reserves; BF16 residual + cells-only last-layer prefill (Basalt G2.6). These need their own review against `qwen35.rs`. Do not let MoE work crowd them out.

---

## 12. Final integration (main agent)

- [ ] `cargo test --workspace --exclude grim-cl-hip --no-fail-fast`; compare to known 11 pre-existing failures (`plans/TODO-open-items.md` §C2); no new failures.
- [ ] Re-run every GPU gate with `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1`; check executed counts. Gate D if HIP source changed.
- [ ] `bash scripts/check-mtp-semantic-gate.sh` — 0 token flips.
- [ ] Aggregate only headings/summaries from `docs/benchmarks/<slug>.md` into `docs/benchmarks.md`; one commit.
- [ ] Review each phase diff, then push once. `git status --short` clean. Plan files stay untracked/ignored.
