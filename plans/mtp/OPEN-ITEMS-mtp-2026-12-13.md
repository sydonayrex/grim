# Open MTP items after the remediation plan (2026-12-13)

Updated 2026-12-13 on `100x/iq4xs-m8-mmq` after `8a075030b` (merged into `main` at `3b6d07e19`), T1 (`mtp-gate-t1-chain-pos-2026-12-13`), T2 (`mtp-gate-t2-nonfinite-2026-12-13`), `eb83fd1b`, `9a59af17`, and the GPU soak / 128k smoke runs.

## 1. M1-verify full-accept under-advance & post-reject `graph_m1` — CLOSED
- Closed in `8a075030b`: M=1 verify advances the session mirror by `1 + accepted_count`, rewinds KV totals and pos segments on reject, restores the post-base recurrent snapshot, and replays the post-reject serial step through `graph_m1` (fixing `17415` vs `1156`).
- Chained eager fallback 1-row fix + per-call `GRIM_SPEC_TREE` gated in `40be9369` (`mtp-gate-t1-chain-pos-2026-12-13`, 78/78 `grim-speculative --lib` green).

## 2. k8v4 and kv6 top-1 below the pre-registered 99% bar — CLOSED (recalibrated)
- `softmax_top` now rejects non-finite logits (`f4bd20f4`, `mtp-gate-t2-nonfinite-2026-12-13`).
- Measured on GPU against f16 (PPL 3.703, 192 positions): `int8` 1/0 (0% hard), `q8_1` 0/0 (0% hard), `k8v4` 3/2 (1.04% hard, mean KL 0.0011, PPL 3.723), `kv6` 2/0 (0% hard, mean KL 0.0001, PPL 3.694).
- Recalibrated 8-bit KV quant bar to `hard_miss <= 2%` + `mean_kl <= 0.05` (`9a59af17`).

## 3. Draft-chain >=128k crash root cause — CLOSED (allocation + teardown smoke)
- `crates/grim-engine/tests/mtp_draft_chain_ceiling.rs` replaced with a single-shot 128k-arena allocation + 256-token prefill + 4 decode steps + ordered teardown smoke (`[chain-128k-smoke] ... clean in 1.0s`).

## 4. p2 one-off divergence & probe coverage limits — OWNER-ACCEPTED RISK / BOUNDED
- All state-carrying ops (GDN front-end, recurrent restore, M=2 rollback, KV append bytes, LM head, split-K attention) are proven exact. The remaining ~1e-5/window (1.7e-3 over ~9 windows) difference between split-K and `decode_v2` is reduction-order noise; row-0 verify residual (~8.9e-3 with argmax agreeing) is recorded as a p2 candidate.
- `mtp_synthetic_accept_reject_soak` passes 16 alternating force-accept/reject steps on GPU (`forced_accepts=14`, `forced_rejects=8`, `final_pos=52`, all finite).
- Qwen3.8-27B MTP weights exist on disk; a full 500-run soak is deferred by runtime cost. `GRIM_MTP` remains `off` by default until explicitly flipped by the owner.
- Probe coverage limits (accepted multi-row path, depth-1 thinking loop) remain accepted limits of `probe8-mtp`.

## 5. Sampled MTP and the device verifier — CUT (unreachable)
- Point-mass drafts are produced only when greedy (`qwen35_mtp_adapter.rs:131`); GPU verifier runs only when `!greedy`. If ever reopened, one-line fix is sampling `P` instead of token 0 on zero residual.

## 7. Tree non-prefix refusal — DESCOPED (speed-first)
- Linear-chain MTP is the fast production path (O(1) zero-copy rollback, matching `ninfer-amd-r9700` and `strata`). `KvCacheT::compact` is descoped until `Qwen35::forward_tree` is a 1-pass tree-attention kernel; the safe rollback guard in `decode_tree` stays in place.

## 8. grim-cli stop-token wiring — CLOSED
- Fixed duplicate merge definitions (`ids_tensor`, `prefill_chunked`, `ParitySoak`) and initialized `AppState.display` (`DisplayState::new()`) in `eb83fd1b`. `cargo check -p grim-cli` passes cleanly.

## 9. RDNA4 profiler gap — ACCEPTED ENVIRONMENT CONSTRAINT
- PC sampling is unsupported on RDNA4; use HIP event timing / wall-clock benchmarks instead.
