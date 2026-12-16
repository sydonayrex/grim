# PLAN — Qwen4 MTP M=2 window cost amortization (2026-12-15)

Status: APPROVED, executing. Judge-reviewed; blocking findings folded in.

## Context
MTP on Qwen4-35B-A3B (depth 1) has exact greedy parity with plain decode but loses on
speed (prior-session, context only): plain decode 40.8 tok/s @ 24.5 ms/step vs MTP
35.8-38.1 tok/s @ 41.7-44.3 ms/step, 1.58-1.68 tok/step. Attribution: kernels shared
across rows (WMMA) cost 1.0x; the GEMV family costs ~2x per row (every row re-streams
the weights); every verify step snapshots with two fresh device allocations per GDN
layer; a reject restores and replays a full seq=1 forward.

Basalt/radiance do two things grim is missing, both already patterned in-tree:
rows in registers against one weight read (Q6_K shared head kernel), and a window
that never touches live recurrent state (Qwen35 commit plane).

Goal: same-session S = tok/s(MTP on)/tok/s(MTP off) > 1.0 at steady state, emitted
token ids identical to GRIM_MTP=off.
Out of scope: depth 2-4, attention kernels (already per-row causal + bitwise),
MoE rows-in-registers (T3), draft-path nondeterminism.

## T0 — Baseline and attribution
1. Rebuild release (binary was stale). 2. Save this plan.
3. `GRIM_MTP_TIMING` breakdown: snapshot, restore+replay, window, draft.
4. Steady state (200 forced tokens) on/off, one session.
5. Order rule: snapshot + restore/replay >= 5 ms/step avg => T2 before T1, else T1 first.

## T1 — Shared-read 2-row GEMVs (bitwise); fixed 2 rows only
- T1a `grim_dot4_q80_f32act_gemv_v2_r2` (kernels/dot_gemv.rs next to v2): grid
  (ceil(n/4),1), block 32, `facc[2][4]`; weights loaded once per block; per row the
  identical quantize + `grim_sdot4` chain + `d_a*(d_b*(float)iacc)`; per-row per-column
  shfl_xor 16,8,4,2,1. Dispatch in `launch_dot4_q80_f32act_gemv` after the
  `GRIM_KGROUP_SKIP_TAU` return, only the non-`GRIM_DOT4_WAVES` v2 branch, m==2.
  `GRIM_Q80_ROWS_SHARED` default off until gate + measurement pass. No OnceLock latch.
- T1b `grim_fp32_gemv_4wave_r2` next to `_1row`: one wv load per iteration into each
  row's nested fmaf chain, `smem[2][4]`, combine in the same order. Dispatch at the
  window gate in `launch_fp32_gemv`, m==2. `matmul_into` m>1 route unchanged.
- T1c `linear_decode_shared_q81` to m==2: gate (1248), `linear_decode_quant_kind(w, m, ..)`
  (1269), q81 buffer x2 (1287), `launch_quantize_q8_1(.., m, k)` (1303). Only if the
  consumer kind at m=2 is the same kernel family.
- Tests (mtp_window_kernel_parity.rs): `q80_f32act_r2_bitwise_m1`, `f32_gemv_4wave_r2_bitwise_m1`
  (m=2 vs two m=1, to_bits, route name; shapes n4096/k5120, k%128!=0, n65536/k5120);
  `linear_decode_shared_q81` layer hashes unchanged at seq_len 2. Mutations: `(d_a*d_b)*iacc`
  and reordered smem combine => red. Contraction hazard: if not bitwise after
  restructuring, NOT admitted.
- Perf gate: same-session on/off; kernel-times toward 1.0-1.3x of 1-row.

## T2 — Snapshot cost and reject replay
- T2a: snapshot copies stored on `Qwen38GdnSession`, allocated once. One live snapshot
  per session (debug assertion). Gates: state-hash A/B unchanged; two consecutive
  snapshots return the same buffer pointer.
- T2b: commit plane for Qwen4exp reusing `gdn_commit_ssm_n`/`gdn_commit_conv_n`
  (hd 128 hard-coded, conv history <= 8). One gate `commit_plane_enabled()` for wrapper
  arming and model-side recording. Guard: hd==128, taps-1<=8, verify_len==1, else T2a path.
  State inventory: device conv/ssm mirrors per GDN layer; PLE device conv + host
  `ple_conv`; host `ngram_ctx`; arena len/len_dev incl. draft slot 40.
  Window capture: `launch_kda_delta_rule_raw_into_win` (4 outputs instead of nulls).
  Full accept = `end_spec_state(true)`, no commit kernels. Reject = `end_spec_state(false)`
  + commit n=1, len/pos `base_p+1+accepted_count`, NO seq=1 replay, no pending draft
  (qwen35 behaviour; next step is a plain base step). Wrapper downcast -> two-variant enum.
- Tests: gdn_commit_parity.rs (2-row window, commit 1, bitwise vs sequential single steps;
  if not bitwise, stop and report); mutation commit 2 => red; CPU synthetic reject test;
  e2e token trace identical; state hash equal at committed positions.

## T3 — MoE rows-in-registers: DEFERRED (WATCH)
One 32-thread CTA per (row,slot) per 4-col tile; top-8 of 256 experts means two rows
share an expert at the same slot ~1/256. Cross-slot reuse needs expert-bucketed dispatch.

## T4 — Verification
amd-smi idle check as a separate step; `flock /tmp/grim-gpu.lock systemd-run --user
--scope -p MemoryMax=16G -p MemorySwapMax=0`; builds at MemoryMax=10G. Tests:
mtp_window_kernel_parity, k8v4_append_ordering_parity, qsa_gather_parity (backend),
qsa_device_gather_integration (transformer), gdn_commit_parity, dot4_kquant_grouped_parity,
grim-speculative suites, qwen4exp_mtp_spec_test. Literal gate command ("Hi", 120 tokens,
temp 0, seed 42) ids identical vs off. Steady state 200 forced tokens, both arms one
session, S > 1.0. Nothing committed without the owner.

## EXECUTION RESULT (2026-12-15)

**Outcome: the reject cost is gone and token parity is exact; MTP is now at/above
break-even instead of clearly losing.** Steady-state same-session ratios measured:
"Hi" 200 tok: on 45.5 tok/s @ 34.85 ms/step vs off 37.4 @ 26.75 => S = 1.22;
held-out prompt 300 tok: on 40.2 vs off 43.7 => S = 0.92, then on 37.0-39.2 vs off
37.4-38.6 => S ~ 0.96-1.03 (off-arm step time itself swings 22.9-26.8 ms across runs,
so single pairs are noisy). Before the fix: on 32.4 @ 48.9 vs off 41.1 @ 24.3 (S = 0.79).
Token traces identical: 226/226 ("Hi") and 615/615 (held-out), twice.
The absolute gate (>30.8 tok/s, <=45 ms/step) is met. A robust S > 1 needs the
window itself cheaper (see "Next lever"): verify is ~36-40 ms for 1.57 tok vs
~26 ms for one plain token, and only ~11 ms of it is instrumented kernels.

### T0 attribution (GRIM_MTP_TIMING, 124 window steps)
snap 0.10 ms | verify 37.3 | draft 2.4 | rollback 31.2 ms on every reject (41/124 steps,
10.3 ms/step averaged). Reject step wall 72 ms vs accept 41.7 ms.
- The "~17 ms/step snapshot" figure was Qwen35's; it does NOT apply to Qwen4exp (0.10 ms).
  => T2a (snapshot buffer reuse) DROPPED, nothing to gain.

### T2 as BUILT (replaces the commit-plane port)
The base row of the window is ALWAYS committed, so the window saves the state right
after row 0 and a reject copies it back - no commit kernels, no mirrors, no launcher
variant, exact by construction:
- `Qwen38GdnDeviceCache::base_row` + `save_base_row` (after row 0 of a 2-row window,
  inside the M=2 GDN loop; captured by the m2 block graph) + `restore_base_row`
  (qwen4exp_gdn_device.rs).
- `ple_base_row` module (qwen4exp_flash_next.rs): PLE conv slot after row 0.
- `Qwen38GdnSession::{window_kv_pre, window_kv_touched, ngram_base_row,
  window_base_hidden}` + `commit_window_base_row()`; declines (state untouched) if any
  piece is missing so the caller falls back to restore + replay.
- Wrapper: `SpeculativeCausalLm::commit_window_base_row` + `base_committed` branch in the
  reject path: no seq=1 replay, row-0 logits and wide hidden reused for the re-draft.
- Gate: tests/qwen4_gdn_base_row_commit.rs - window + commit BITWISE equal to the single
  step; mutation (save after the speculative row) => red. Revert => green.
- Measured: rollback 31.2 -> 0.34 ms; reject wall 72 -> 34 ms.

### T1 REFUTED by measurement - fully reverted (dot_gemv.rs kernel + dispatch + tests at HEAD)
Per-kernel device time per MTP step: dot4_q80_f32act_gemv_v2 35 launches 0.75 ms,
fp32_gemv_4wave_1row 26 launches 0.77 ms; ALL instrumented kernels 10.8 ms of a ~35-44 ms
step. The earlier "~2x per row" was per-STEP time, not per-launch cost: a 2-row launch
costs the same as a 1-row launch (22.5 vs 23.3 us) - the family is launch-latency-bound,
not weight-bandwidth-bound.
- `grim_dot4_q80_f32act_gemv_v2_r2`: bitwise at n=4096/1024/65536 (k=5120, k=5056), trace
  identical, but SLOWER: verify 38.5-39.5 vs 35.8-36.0 ms, 43-44 vs 40.6 ms/step
  (interleaved on/off/on/off). Not admitted.
- `grim_fp32_gemv_4wave_r2`: had a half-grid launch bug (rows_per_cta divides N), caught
  by the e2e trace (every draft rejected, 2nd token wrong); no production entry reaches
  launch_fp32_gemv at m=2 via dev.matmul. Removed.
- T1c (shared quantize) not attempted: quantize_q8_1 is 0.64 ms/step total.

### T3 MoE: stays DEFERRED (unchanged reasoning).

### Next lever (not in this plan)
The MTP step is gap-bound, not kernel-bound: ~24 ms/step outside instrumented kernels
(two-GPU pipeline, ~366 launches/step, PLE/GDN per-row loops). Candidates: fuse the
per-row GDN loop's 3 D2D row copies per layer, per-layer graph units, launch count.

### Aside observed
With every draft rejected (the fp32 bug run) generation ran 2,235 steps and did not stop
at --max-tokens 200; the healthy arms stopped on EOS at 225. max-tokens enforcement on
the MTP-disabled fallback path was not investigated.

## CAMPAIGN 2 (approved 2026-12-15, judge-approved after 3 rounds)

Built: `grim_kda_step_window_raw` kernel (kernels/compute_kernels.rs) + `launch_kda_step_window_raw_into`
(gla_launchers.rs) + gate tests/kda_step_window_raw_parity.rs:
`step_window_raw_is_bitwise_two_sequential` asserts (production nv=32 and nv=48 geometry) that a
2-row window is BITWISE equal to two sequential raw KDA launches for acc row0, acc row1, the
row-0 S snapshot and the final S, with a non-vacuity check. Both mutation proofs go red
(reversed token order -> acc row 0; S snapshot after row 1 -> "S snapshot is not the ROW-0 state").
GATE: GREEN, RDNA4-only.

Wiring trial (M=2 GDN branch uses the window kernel, GRIM_KDA_WINDOW_ROWS gate) measured
against the pre-registered rule (median of 4 paired diffs >= 1.0 ms improvement on both prompts):
Hi pairs (on - off ms/step): -4.61, +1.87, -6.69, -1.60 => median ~ -3.1 => REVERTED.
Token traces were identical in every pair (window on/off and vs MTP-off), so the kernel is
correct - it is simply not faster in the graph-captured production path, as the judge predicted.
The kernel + gate stay in tree; the model-side wiring is reverted.

Also in this campaign's Task 0: fixed the pre-existing incomplete `Qwen38PleLayer` test
initializer (unit-test build), corrected the env-flag test to the documented always-on default
(GRIM_GDN_DEVICE is dead), and made `grim bench` accept GRIM_MTP=1/true.
