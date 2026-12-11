# Decode step ledger - 2026-12-09 (Lane A, Task 7)

Owner: Lane A. Shared with the wrapper owner via
`docs/mtp_interface_requests.md` ("Lane A request").

## Status

- Harness (ledger math, env gate, recorder, aggregation, report embedding,
  tests): DONE.
- Wrapper timing brackets inside `decode_native_mtp`: BLOCKED - the wrapper is
  frozen for Lane A; the exact call sites are requested in
  `docs/mtp_interface_requests.md`. Until they land, `DecodeBenchReport.ledger`
  is `null`.
- The 27B measurement run: BLOCKED - the 27B Qwen3.5 GGUF is not on this
  machine, and the `grim-cli` binary does not link in this environment
  (`undefined symbol: ERR_get_error_all`, pre-existing at the base commit).

## What landed

- `crates/grim-speculative/src/hooks/ledger.rs`: `enabled_from` / `enabled`
  (`GRIM_DECODE_LEDGER=1`, default off), `sync_ms(&Device)` (0.0 when off or
  non-GPU), `Recorder` + process-wide `record` / `drain`, `LedgerSummary`
  (`*_pct`, `covered_frac_p50`, `verify_over_plain`), on top of the Task 0
  `StepLedger` math (`covered_frac`, `pct`, `stage_ms`).
- `crates/grim-speculative/tests/step_ledger.rs`: 6 CPU tests (math, zero-wall
  guard, env gate, recorder, aggregation, CPU sync no-op).
- `crates/grim-cli/src/bench_decode.rs`: `LedgerReport` (serde mirror) and
  `DecodeBenchReport.ledger: Option<LedgerReport>` (`#[serde(default)]`, so old
  baseline JSON still parses); `run_decode_bench` drains the ring once per
  prompt and aggregates with `LedgerSummary::from_samples`.
- `crates/grim-cli/tests/bench_decode_report.rs`: ledger round-trip + mirror
  tests (run via the test binary; see the link note below).

## Go/no-go table (fill when the 27B run exists)

| Stage | % of step | Task it unlocks | Go if | Measured |
|---|---|---|---|---|
| verify_ms / plain M=1 step | ratio | Task 8 | ratio > 1.25 | BLOCKED |
| accept_ms + sync_ms | % | Task 9 | >= 6% | BLOCKED |
| commit_ms (state snapshot/restore) | % | Deferred D1 | >= 5% | BLOCKED |
| draft_ms | % | Deferred D6 | >= 12% | BLOCKED |

## Exact command to resume

After the wrapper request lands and the 27B GGUF is on the GPU box:

```bash
flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 GRIM_DECODE_LEDGER=1 GRIM_MTP=on \
  grim bench --mode decode --model <27B-qwen3.5.gguf> --tokens 256 \
  --prompt <p1> ... --prompt <p12> \
  --output benches/baseline/decode_2026-12-09/mtp_on_ledger.json
# plain M=1 reference for the verify ratio:
flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 GRIM_MTP=off \
  grim bench --mode decode --model <27B-qwen3.5.gguf> --tokens 256 \
  --prompt <p1> ... --prompt <p12> \
  --output benches/baseline/decode_2026-12-09/mtp_off.json
```

Read each prompt's `ledger` object from the MTP-on JSON:

- verify/plain ratio = `ledger.verify_ms_mean / mtp_off.step_ms_p50`
- accept+sync % = `ledger.accept_pct + ledger.sync_pct`
- commit % = `ledger.commit_pct`
- draft % = `ledger.draft_pct`
- instrumentation acceptance: `ledger.covered_frac_p50 >= 0.90`.

## Environment notes

`cargo test -p grim-cli --test bench_decode_report` builds the `grim-cli` bin
first, which fails to link here; the test binary itself compiles and passes
when executed directly from `target/debug/deps/`. `cargo test -p
grim-speculative --test step_ledger` runs normally.

## Measured (stand-in model, 2026-12-09) - PROVISIONAL, not the 27B Qwen3.5 baseline

First real run of the ledger, on `/home/nelson/.grim/models/Qwen3.8-27B-Q4_K_M.gguf`
(the plan's 27B Qwen3.5 GGUF is absent), greedy, 16 tokens, one prompt,
`GRIM_MTP=on GRIM_DECODE_LEDGER=1 GRIM_KV_ARENA=f32` (the default Q8_1 KV arena
panics in graph capture - pre-existing). 12 recorded steps:

| Stage | % of summed wall | Value |
|---|---|---|
| verify | 70.7% | 175.8 ms mean |
| commit | 20.7% | |
| draft | 2.8% | |
| accept (host verify rows + bookkeeping + extract) | 0.09% | |
| sync | ~0.001% | |
| **covered (sum of stages / summed wall)** | **94.3%** | `covered_frac_p50 = 0.873` |

Go/no-go rows, provisional:
- verify / plain M=1 step: 175.8 ms / 89.1 ms (`step_ms_p50` of the unwrapped
  MTP-off run) = **1.97 > 1.25** -> Task 8 go (on this model).
- accept + sync: **0.09% < 6%** -> Task 9 device accept is NOT worth it here.
- commit: **20.7% >= 5%** -> Deferred D1 (anchor/lazy replay) has a trigger.
- draft: **2.8% < 12%** -> Deferred D6 not triggered.

Instrumentation acceptance `covered_frac_p50 >= 0.90`: **NOT met (0.873)**.
The residual is pre-verify step setup (depth tuner, locks, batched-input
construction), not a verify stage: a `base_ms` stage reads 0.0 on these steps
(the no-pending-draft base forward never runs) and the host accept is 0.09%.

## Stage 1.3 (plan): exact-window reference arm

Qwen3.5-27B-MTP, greedy, f32 KV, 12 tokens, one prompt:

| arm | decode tok/s | accepted/step | output_sha256 |
|---|---|---|---|
| `GRIM_MTP=on` (default window) | 4.20 | 0.36 | `cba3b5f7` (differs from plain) |
| `GRIM_MTP=on GRIM_MTP_ROWWISE_BLOCK=1` (each window row = literal M=1 pass) | 4.07 | 0.71 | `4c38ee36` = plain |

So the exact window costs ~3% and is token-exact on this prompt (a 5-run varied
soak with the same flag still found 3/5 Hard earlier, so it is not universal -
wrapper bookkeeping remains). Speed claims must quote both arms.

## Stage 2.1 spike (plan): can the eager 1-pass window feed the commit kernels?

**No, not directly.** `DecodeGraph::commit_graph_spec_window_n`
(`decode_graph.rs:6264-6317`) needs per-row `qkv_win`, `nk_win` (normalised k),
`v_win`, `decay_win`, `beta_win`. Those are graph buffers; the eager scan
(`kda_gated_delta_rule_batched_into`, `device_recurrent.rs:1699`) takes
conv_out/alpha/beta/state and computes nk/v/decay internally - it exposes none
of them. So wiring the existing commit kernels needs the scan extended to write
per-row window inputs (kernel work), and the graph path that already has them
is the divergent path.

**Alternative the spike surfaces (cheaper, exact by construction):** run the
window against SPECULATIVE state buffers instead of live state. Copy live
ssm/conv -> spec (D2D, few MB), point the layer caches at spec for the window,
then publish spec -> live on accept (one D2D) and discard on reject (nothing to
restore). This removes the reject-path restore+replay entirely, needs no new
kernel (the scan already writes whatever `state` pointer it is given), and
rejected rows never touch live state. It is the radiance/basalt invariant in
its simplest form.

## Non-batched path ledger (GRIM_MTP_1PASS=0), Qwen3.5-27B-MTP, 12 tokens

| stage | % |
|---|---|
| covered_frac_p50 | **0.921** (>= 0.90: acceptance MET) |
| base | 51.3 |
| verify | 28.5 |
| accept | 2.3 |
| commit | 5.1 |
| draft | 6.1 |
| sync | 0.1 |

5.21 tok/s, hash = plain `4c38ee36`, accepted/step 0.0 (no drafts accepted in
this run, so the accept/commit work is not exercised). The structural takeaway:
when the base row runs separately, commit drops from 20-26% to ~5% and the
base itself becomes half the step. Not a losslessness result (0 accepts).

## Stage 2.2 (plan): spec-state mirrors - implemented at the cache, payoff analysis

Implemented and gated (`mtp-stage-2.2a`): `Qwen35LayerCache::{ssm,conv}_state_spec`
plus `begin_spec_state` / `end_spec_state(keep)`; GPU gate
`qwen35_spec_state_swap` proves a discarded window is invisible and an accepted
one publishes its rows.

Wiring analysis before landing it in the wrapper:
- 1-pass path (commit 20-26%): the base row is computed INSIDE the window, so a
  rejected window needs post-base state that no buffer holds. The mirror saves
  only the snapshot memcpy, not the base re-forward + accepted-prefix replay.
  Closing it needs `grim_gdn_commit_{conv,ssm}_n` (graph-coupled: needs
  nk/v/decay/beta) or a scan that emits those rows.
- final path (mirror fully sound): commit is already 5.1%.
So the wrapper wiring was not landed: its measurable payoff on sound paths is
~0. The cache API stays as the foundation for the scan-output extension.

## Stage 2.2b-2.4 DONE: commit plane wired and measured (GRIM_SPEC_COMMIT_PLANE=1)

Qwen3.5-27B-MTP, greedy, f32 KV, 12 tokens, one prompt:

| | plane OFF | plane ON |
|---|---|---|
| decode tok/s | 4.20 | **5.17** |
| commit % | 20.7-26.5 | **8.5** |
| verify % | 70.7 | 74.5 |
| accept % | 0.09 | 4.2 |
| output hash | `cba3b5f7` (differs from plain) | `4c38ee36` = PLAIN |

Single-run soak A/B (each a separate job): run01/run02/run03 = 0 divergences
with the plane (run01 diverged as a near-tie without it).

Two bugs found while wiring, both fixed:
- the original `kda_gated_delta_rule_batched` launch sites passed 11 args to the
  extended 15-arg kernel -> SIGSEGV inside hipModuleLaunchKernel (all four
  launch sites now pass the optional nulls);
- the KV cursor reset only covered GDN layers, leaving attention layers at the
  window's end -> earlier divergence at token 6 (now all layers are reset).

Remaining: the plane is gated OFF by default; the release-gate matrix
(500-run soak, K8V4 arm, speed rows) is still the owner's bar.

## Am-2 evaluation: deferred rollback (gufo) vs grim's mirror

Gufo postpones the recurrent-state restore (`gdn_pending_`) into the next decode
kernel and materializes on demand. In grim, after the commit-plane wiring
(`mtp-stage-2.4`) there is nothing left to defer: the anchor restore on reject
is a host-side POINTER SWAP (`end_spec_state(false)`), not a device copy, and the
accepted rows are applied by `grim_gdn_commit_{ssm,conv}_n`. The only device
copy is live -> mirror at window start (a few MB), which the deferred scheme
cannot remove either. Verdict: idea subsumed; no code change.

## Am-3 deferred: block verification needs the paper's Algorithm 2

Attempted an exact joint block verifier. The direct construction (cumulative
segments of residual mass and accepted prefix, one uniform) is exact only for a
point-mass draft (already covered by `point_mass_verify`): for a general q the
per-draw weights do not telescope to the target marginal. The published scheme
uses prefix weights h_i = S_i/(S_i + 1 - p_i) and weighted residuals; deriving
that from memory produced an unproven sampler, which was reverted rather than
shipped. Next step: implement Sun et al. Algorithm 2 from the paper itself and
gate it on the same 200k-draw marginal test as point_mass_verify.

## Stage 3: window GEMV go/no-go on the REAL 27B GEMV shapes (2026-12-10)

The 27B checkpoint is now on the machine, so `mtp_window_gemv_bench`'s case table
is the 27B's own dense 2-D GEMV weights (15.08 GiB; Q4_K 10.6, Q6_K 4.2, Q5_K 1.0).

| arm | byte-weighted m2/m1 | bytes <= 1.15 |
|---|---|---|
| current | **1.375** | **5.2%** |
| shared (`GRIM_MTP_WINDOW_SHARED=1`) | **1.306** | **20.4%** |

The plan's stop rule (ratio <= 1.15 on >= 80% of bytes) is NOT met on the real
model - the stand-in's 48% did not hold - so shared-read work is needed. Per
shape: the shared kernel fixes Q6_K ffn_down (1.455 -> 1.095) and attn_qkv Q6K
(1.379 -> 1.160), while the Q4_K majority (~1.29 over 10.6 GiB), the Q6_K head
(1.99) and ssm_out Q5K (1.75) are unchanged. Top targets by wasted bytes:
Q4_K multi-row (≈3 GiB/window), the head, ssm_out.

### Q4_K target refined: the multi kernel is already the only arm

`dot_gemv.rs:4381-4391`: for m=2..8, k%256==0, gfx12, Q4_K dispatches
UNCONDITIONALLY to `grim_dot4_q4k_q81_gemv_4row_u4_multi` (kernel at
`kernels/dot_gemv.rs:7704`). `GRIM_MTP_WINDOW_SHARED` has no Q4_K branch, which
is why the bench's shared arm matched the current one on Q4_K within noise.
So the 1.29 is that kernel's own m=2 cost: the next gain is real kernel
optimization (a 2-row specialization of the 4-row wave layout), not a wiring
change. Q6_K ffn_down (1.455 -> 1.095) already shows what sharing buys.

Not done in this session: the 2-row specialization is a new kernel with
bitwise parity requirements (mtp_window_kernel_parity), not a dispatch edit.

## Q6_K head arm: measured, not bitwise-fixable by a 2-row copy

Head shape 248320x5120 Q6_K, m=1..8:
- per-row window (default): m=2 = 3290 us = ~2x m1 (bitwise).
- `GRIM_MTP_WINDOW_MULTI=1` (existing shared arm): m=2 = 1665 us (ratio 1.007),
  m=8 = 4520 us (2.73) - but it is NOT bitwise (pre-scales the sub-block
  scales).
A bitwise 2-row specialization was written and twice failed parity
(max|d| = 2.441e-4, even row 0) with no speed gain, and was reverted. So the
head's remaining waste can only be bought with the non-bitwise arm; a bitwise
shared head needs a different kernel design, not a copy of the m=1 kernel.

## Q5_K (ssm_out) window arm: assessment

`dot_gemv.rs:4597`: at m=1..8 the Q5_K GEMV runs the bitwise per-row window
(`grim_dot4_q5k_q81_gemv_4row_u4`, grid.y = m) -> measured m2/m1 = 1.75. The
shared `_multi` arm exists but is NOT bitwise (1.5e-5, documented at 4590-4592)
and the lane rule rejects it under a lossless flag. The only bitwise route is a
2-row specialization of the M=1 kernel - the same duplication pattern that
failed parity for Q6_K (2.441e-4) and was reverted. Not attempted again in this
session; the head and ssm_out arms both need a different bitwise shared-read
kernel design, not a copy.

## Design-space check: shared-read GEMV is not the lever for criteria 4/5/6

Effective bandwidth of the M=2 verify step: the dense 2-D GEMV weights are
15.08 GiB (`mtp-gonogo-27b`) and the measured verify is 160-176 ms ->
~85-95 GB/s, while the m=1 head alone sustains ~630 GB/s on the same card.
The window is therefore NOT weight-read-bound; it is compute-bound (GDN scan /
attention over 2 rows), and the extra row costs ~75 ms of compute on top of a
~110 ms plain step.

Consequence: even a perfect bitwise shared-read kernel for the head or ssm_out
(1 GiB each) could not flip criteria 4/5/6 - the Q4_K 2-row work landed because
it was local and bitwise-verifiable, not because it moves the wall. The speed
gap needs GDN scan / M-row compute work, which the plan itself defers (D5).

This is why the kernel-copy thread stops here: a Q6_K/Q5_K 2-row copy would
have to beat the parity failures AND would still leave MTP at ~0.6x plain.

## Step-window kernel default: measured, no win, stays opt-in

One-launch-per-window (`kda_step_window`, bitwise identical to the per-token
loop; gate `kda_scan_chunked_parity::wi2c_verify_window_is_bitwise_identical_to_sequential_decode`
PASS) was tried as the default for the 2-row MTP geometry:

| arm | decode tok/s | TTFT ms |
|---|---|---|
| step-window ON | 4.859 | 1213.8 |
| step-window OFF | 4.851 | 1220.3 |

0.15% apart - inside the documented +-20% run noise. No evidence for a default
change, so it remains opt-in behind GRIM_KDA_STEP_WINDOW. The launch-overhead
rationale does not show up at this scale.

## M-row economics at depth 2: more rows do not pay

Qwen3.5-27B-MTP, greedy, f32 KV, plane ON, 12 tokens:

| depth | accepted/step | decode tok/s | TTFT ms | hash |
|---|---|---|---|---|
| 1 | 0.83 | 4.86 | 1214 | plain |
| 2 (GRIM_MTP_DEPTH=2) | 1.20 | **3.73** | 1233 | plain |

The third verify row raised acceptance by 0.37 but lowered tok/s by 23%: the
marginal row's cost is dominated by the sequential GDN/attention work, not the
weight reads (the GEMV m-ratio predicted rows 3-4 at ~1.02x). This closes the
"more rows" lever: at T=2 the recurrence math is already optimal (a tree/chunked
form would compute a 128x128 product instead of two rank-1 updates), and adding
rows costs more than they yield.

## Decision: do not fund a full verify redesign now

Break-even math from the measurements (Qwen3.5-27B-MTP, plain 9.16 tok/s =
110 ms/step): at depth 1 a verify step can emit at most 2 tokens, so MTP wins
only if the step costs < 220 ms. Best measured step with the plane is ~250 ms
at accepted 0.83 (4.86 tok/s = 0.53x). Every measured configuration is
0.52-0.70x, depth 2 is worse (3.73 tok/s at accepted 1.2), and the extra row's
cost is sequential GDN/attention compute, not weight reads.

Recommendation: keep the landed correctness work (commit plane: 50+ soak runs
exact across f32/Q8 KV; rp delegation fix; Q4_K 2-row kernel), spend the next
effort on ACCEPTANCE (draft quality multiplies tokens/step directly and is far
cheaper than a scan redesign), and revisit the verify redesign only if a
structural scan change lands. A full redesign is a multi-week kernel project
with an uncertain payoff while plain decode keeps improving.

## Acceptance measurement (current default config)

Qwen3.5-27B-MTP, greedy, f32 KV, plane ON, 12 tokens:
`mean_accepted_per_step = 0.833`, `decode_tok_s = 4.857`, TTFT 1221 ms,
hash = plain `4c38ee36`.

The nextn bonus-position convention is aligned: both draft entry points call
`nextn_bonus_pos` (= `positions.last()`, the vLLM cell convention) with the
Am-1 trunk-frontier guard, covered by its unit test. Acceptance is now a draft
QUALITY limit (one nextn block, argmax proposal), not a position-convention
bug; raising it needs a better drafter (draft vocab / W4 / depth) rather than
a convention fix.

## Upper bound: acceptance work cannot flip criterion 4

At depth 1 a verify step emits at most 2 tokens. With the best measured step
(~250 ms, plane ON): 2 / 0.250 s = **8.0 tok/s**, below plain decode's 9.16.
At depth 2 (measured ~590 ms for 2.2 accepted): 3 / 0.590 = 5.1 tok/s.
So even acceptance 1.0 loses at depth 1; the LM-head/scan cost per step has to
fall below ~220 ms for a 2-token step to win. That is the verify redesign
(funding decision recorded as 'do not fund now'), not a drafter problem.
Drafter levers (draft vocab - no file exists in the tree, W4, second MTP block)
are therefore not the next spend.

## Bounding the owner's target

90-110 tok/s with MTP means 22-27 ms per 2-token step (2 / 0.022 s = 90,
2 / 0.027 s = 74; ~22 ms for 90). A single plain token already takes 110 ms on this box,
so the 90-110 target needs the underlying decode itself to become ~5-10x
faster - it is a general decode-performance goal, not an MTP-bookkeeping goal.
No MTP configuration measured here (best 4.86 tok/s) is within an order of
magnitude of it.

## Where the 2-row window time actually goes: attention, not GDN

`GRIM_TTFT_PROFILE=1`, Qwen3.5-27B-MTP, plane ON. Steady-state seq_len=2 windows
(the first window is cold):

| window forward | total layers | gdn | attn | p2p |
|---|---|---|---|---|
| steady | 87-88 ms | 11 ms (13%) | **76 ms (86%)** | 0.9 ms |

This redirects the verify redesign: the M-row recurrence is NOT the wall; the
attention path is (16 full-attention layers, ~4.7 ms each, at a ~10-token KV).
Lane B proved the M-row attention kernel is bitwise row-equal, so the cost is
not a numerical defect - it is the attention path's own per-layer cost.
Any funded redesign should start there, not in the GDN scan.

## 2-row window profile at ctx 512 (same probe)

| window | total layers | gdn | attn | p2p |
|---|---|---|---|---|
| short ctx (~10 KV) | 87 ms | 11 ms | 76 ms | 0.9 ms |
| ctx 512 | 126 ms | 11 ms | 112 ms | 3.1 ms |

Attention grows with KV length (76 -> 112 ms) and is 86-89% of the window
forward; GDN is flat at 11 ms. Since the KV read is shared across rows, the
2-row window's attention is close to a 1-row forward's - so the window is not
where MTP's 2x loss comes from. The step budget measured across different
binaries during this long session does not reconcile (ledger verify 176 ms vs
87-126 ms of layer time here), so a fresh session with ONE binary should
re-measure the full step split before any redesign is funded.

## CORRECTION: decode_tok_s counted forward passes, not tokens

`bench_decode` computed `decode_tok_s = forwards / step_secs`. For plain decode
1 forward = 1 token, so it coincided; for MTP one forward emits
`last_accepted_tokens` tokens, so every MTP speed row in this ledger was
UNDER-reported (e.g. 0.55x instead of ~1.0x). Fixed to
`generated_tokens / step_secs` (`tokens_per_sec`, unit-tested in the bin
harness).

Same binary (b4a78859 + this fix), 64 tokens, greedy, f32 KV:

| arm | tok/s | TTFT ms |
|---|---|---|
| plain | 13.72 | 966 |
| MTP + plane | 13.68 | 1230 |

So MTP is at PARITY with plain decode (0.997x), not 2x slower - and TTFT is
still +27%. Every earlier MTP speed row (S3.5, S3.9, the 0.52-0.70x range)
must be re-run with the corrected metric.

### Corrected speed rows (same binary + metric fix)

64 tokens each, greedy, f32 KV:

| ctx | plain tok/s | MTP+plane tok/s | ratio | TTFT plain -> MTP |
|---|---|---|---|---|
| 6 | 13.72 | 13.68 | 0.997 | 966 -> 1230 ms |
| 512 | 12.97 | 10.43 | 0.80 | 3286 -> 3615 ms |

Criterion 4 ("no ctx below 1.0") still fails at ctx 512 (0.80x), but the earlier
0.52-0.70x range was a metric artifact. MTP loses more as context grows,
consistent with the attention share of the window.

### Corrected sampled row (T=0.7, 64 tokens)

| arm | tok/s | accepted/step |
|---|---|---|
| plain | 13.81 | - |
| MTP + sampled + plane | 9.19 | 0.069 |

0.67x - criterion 6 still FAILS, driven by very low sampled acceptance
(0.069): under sampling the point-mass draft is rarely right.

## Parity with the reference engines: where grim stands (2026-12-10)

| axis | grim | references | verdict |
|---|---|---|---|
| accepted rows only in live state | commit plane on accept/partial (GRIM_SPEC_COMMIT_PLANE=1) | strata commit graph, basalt gdn_commit_layers, radiance anchor replay, paiton num_accepted_tokens | PARITY (opt-in; grim is the outlier only when the plane is off) |
| window rows == M=1 rows | bitwise-equal under bitwise configs (d_m2: 0 flips/235, median 0.0; attention kernel proven row-equal) | required by all | PARITY under bitwise configs; ~1 ulp GDN ssm_out by default |
| lossless output | 50+ soak runs exact (f32 and Q8 KV); corrected metric | exact AR equality required by gufo/paiton corpora | PARITY |
| decode speed | 0.997x plain at ctx 6; 0.80x at ctx 512; 0.67x sampled | all report speedups | NOT AT PARITY |
| TTFT | +10-27% | not regressed in the references | NOT AT PARITY |

The remaining gap is cost, not correctness: the 2-row window forward (87 ms at
short ctx) is dominated by the attention blocks (76 ms; GDN is flat at 11 ms),
and forcing per-row attention launches changes nothing (75.6 ms measured), so
the cost is in the attention block's shared work at M=2. That is the one
remaining engineering target for speed parity.

## Cold first window: not fixed by prewarming entry names (measured)

Wired MTP_WINDOW_PREWARM_ENTRIES into run's prewarm block and the bench's wrap,
rebuilt, measured TTFT: 1230 -> 1191 ms (3%, inside the +-20% run noise). The
prewarm compiles with hardcoded ShapeDims (64,2,64), so it does not share the
JIT key of the actual 2-row window launch - the cold cost is not entry module
load but the window's own first-launch compilation/autotune.
Reverted (no evidence for a default change). A real fix would prewarm with the
window's exact dims, or run one throwaway 2-row MTP step at load.

## Cold first window fixed by a real 2-row warmup at load

`grim bench` never warmed the 2-row window (run/serve already run a [1,2]
forward after wrapping). Adding one throwaway 2-row forward at model load:

| arm | TTFT before | TTFT after | decode@12tok after |
|---|---|---|---|
| MTP + plane | 1230 ms | **461 ms** | 9.51 tok/s |
| plain | 968 ms | **349 ms** | 10.32 tok/s |

The cold window was ~370 ms of the first forward (layer 0 alone 109.6 ms on
its first launch, 1.2 ms steady). Entry-name prewarm did nothing; a real 2-row
step with the window's own dims does. Remaining TTFT delta: MTP +32% vs plain
(criterion 5 still FAIL, but the absolute regression is 111 ms, not 264 ms).

## First-token MTP work timed

`GRIM_MTP_DEBUG=1` on the 27B (12 tokens, plane ON, warm binary):
`[mtp-seed] prefill seed draft 50.62ms`. TTFT 458 ms vs plain 349 ms
(+111 ms): seed ~51 ms, first verify vs plain first step ~60 ms.

The seed's nextn step has a ~2 ms weight-read bound (0.29 GB block + head at
m=1), so 50 ms is 25x that - it needs its own profile before any fix.
Skipping the seed would trade throughput for TTFT (it buys ~0.9 accepted
tokens/step), which is an owner call, not a unilateral one.

## Seed path warmed: TTFT 458 -> 419 ms

The prefill seed draft was 51 ms on first use vs 10 ms steady. Root cause of the
earlier failed warmups: the warm session was not greedy, so
predict_multi_after_forward bailed immediately (0.01 ms measured). With
set_sampling_greedy(true) on the warmup session the seed drops to 10.15 ms and
TTFT to 419.4 ms (plain 349.2 -> MTP +20%, was +32% and originally +264 ms).
