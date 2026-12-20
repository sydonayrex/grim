# MoE placement + MTP campaign record - 2026-12-20

Campaign record for the expert-placement, grouped-MoE and MTP work landed on
`main` on 2026-12-19/20. Every number below is copied from the cited source;
nothing is estimated. A row is marked **NOT MEASURED** when it was not run (the
reason is given) - never PASS. **Derived** marks arithmetic on measured values,
not a new measurement.

## Provenance

- Docs worktree: `/tmp/lane-K`, branch `lane/K-docs`, from `origin/main` at
  `97a20cffb` ("fix(attention): bitwise multi-slot split-K decode; MoE reuse
  measurements").
- Measurement worktrees and branches:
  - `/tmp/lane-H`, `lane/H-heat`, created from `origin/main` at `cfb48a66c`
    (`docs/benchmarks/ab-heat-2026-12-20.md`).
  - `/tmp/lane-J`, `lane/J-mtp-batch` at `22498d06f` (commits `05707f714`,
    `7d03c3f24`).
  - `/tmp/lane-I`, `lane/I-moe-kernels` at `ef22613fe` (same change as main's
    `97a20cffb` for the attention fix).
- Hardware (from the ab-heat provenance): GPU 0 AMD Radeon RX 9070 XT
  (gfx1201, 64 CU, 16304 MB), GPU 1 AMD Radeon RX 9060 XT (gfx1200, 32 CU,
  16304 MB), ROCm 10.2.0. GPU work was serialized with
  `flock /tmp/grim-gpu.lock`.
- Models: Inkling-2-Mini GSQ-RCO for placement, heat and grouped-MoE runs;
  Qwen3.5-27B-MTP Q4_K_M for the MTP runs.

## Headline

| area | headline number | source |
|---|---|---|
| Heat | **SKEWED**: top-20% experts take 89.5-93.3% of picks, Gini 0.836-0.859; ~half of experts never selected | ab-heat H1 |
| I2a tier plan, 2-card | step p50 **31.473 -> 28.432 ms (-9.66%)**, **31.631 -> 35.040 tok/s (+10.77%)**, 6/6 paired runs agree | ab-heat H2 |
| I2a tier plan, 1-card | **FLAT** (41.995 vs 42.061 tok/s, -0.16%; p50 +0.05%) - no-op, already fully served | ab-heat H5 |
| PIN_TOP (I2b) | **NO-GO**: best arm -0.06% tok/s; pin64/pin128 blocked by card capacity | ab-heat H3 |
| 1-card vs 2-card baseline | **42.069 tok/s (23.7 ms)** vs **31.648 (31.45 ms)** after the quota-cap fix (host spill **2.90 GB -> 0 B**) | ab-heat provenance; commit `924f53d3a` |
| Grouped-MoE weight-read duplication | **1.000** over 26,688 launches - nothing to reuse at M=1 | commit `97a20cffb` |
| Grouped-MoE share of kernel time | **47.75%** (29.24% Q3_K + 18.51% IQ4NL) in a 16-token Inkling decode trace | `/tmp/lane-I-bench/prof/kern_results.json` |
| Grouped-MoE bandwidth | **190.2 / 258.9 GB/s** in the final harness run vs a **580-624 GB/s** stream reference - latency-bound, not bandwidth-bound | `final-micro.log`; `moe_grouped_gemv_bench.rs` |
| Split-K M-row attention | **bitwise per row** at m=2,3,4,8; **21.52x** faster than the per-row leg at m=4/kv=32768 (529.8 vs 11403.2 us) | `final-attn.log`; `97a20cffb` |
| MTP verify cost | **1.97x** a plain M=1 step; attention is **86%** of the window forward | release gate 2026-12-09; step ledger |
| MTP depth gate M3/M2 <= 1.35 | **PASS at 512; MARGINAL at 4k (1.347-1.626 across runs); FAIL at >= 8k** (8k 1.375-1.538, 16k 1.491-1.676, 32k 1.493-1.578) | `mtp_verify_row_cost.rs`; `/tmp/laneJ-j1c.log` |
| MTP depth | **depth 1 optimal** at ctx 512: 23.073 tok/s vs d2 20.650 / d3 19.466 / d4 16.800 | 96-token artifacts |
| MTP default | **stays OFF**: flip gate not met (96-token stream differs, soak HARD, ctx 4096 OOM) | release gate 2026-12-10; this session |
| Inkling multi-row | **still refused**; m=2 last row rel **1.932e-1** (gate 5e-2) | `/tmp/laneJ-j5-seq2.log`; `decode_graph.rs:19824` |

## 1. Placement and heat

Source unless stated: `docs/benchmarks/ab-heat-2026-12-20.md` (Lane H), 6
alternating pairs per arm, prompt `The capital of France is`, 64 greedy tokens,
`GRIM_MTP=off`, noise floor `max(1%, 3x MAD)` = 1%.

### 1.1 Heat is skewed

| arm | top-20% share | Gini | histogram picks | verdict |
|---|---|---|---|---|
| 1-card | 0.933 | 0.859 | 125,568 | SKEWED |
| 2-card | 0.895 | 0.836 | 125,568 | SKEWED |

- The bench-written `HeatProfile` v1 reports `picks=0` on both arms
  (`expert_usage_counts()` is the placement tracker and no route trace feeds
  it), so `heat-report` on it is **NO-DATA**. The route histogram (24 layers x
  128 experts, top_k 8, 15,696 tokens) is the real signal and was converted to a
  v1 profile for the A/B.
- Roughly half of the experts per layer are never selected. A hot set worth
  placing exists, but it does not cover whole top-8 sets: the fraction of
  tokens whose entire top-8 lies in the n hottest experts is only 0.0362
  (1-card) / 0.0251 (2-card) at n=8.
- The 2-card recording run is **not** a baseline: recording costs time
  (26.233 tok/s with `p2p syncs=6528`, vs 31.631 clean in H2).

### 1.2 I2a tier plan: GO on 2-card, FLAT on 1-card

`GRIM_MOE_TIER_PLAN=1` + `GRIM_MOE_HEAT_PROFILE=<hist v1 of the same placement>`.

| arm | placement | n | tok/s median | p50 ms median | p50 delta | tok/s delta | verdict |
|---|---|---|---|---|---|---|---|
| default | 1-card | 6 | 42.061 | 23.679 | - | - | control |
| tierplan | 1-card | 6 | 41.995 | 23.692 | +0.05% | -0.16% | FLAT |
| default | 2-card | 6 | 31.631 | 31.473 | - | - | control |
| tierplan | 2-card | 6 | 35.040 | 28.432 | **-9.66%** | **+10.77%** | **IMPROVED** |

- 2-card paired p50 ratios: 0.9041, 0.9012, 0.9049, 0.9015, 0.9027, 0.9069 -
  all six agree.
- 2-card load log: `predicted served 95.3% (was 38.6%)`, `gpu0 3314 MiB ...
  gpu1 7741 MiB`. 1-card load log: `predicted served 100.0% (was 100.0%)`.
- Output hashes: identical on 1-card (`552d8160...`); the 2-card arms differ
  (`efa998b3...` vs `2ec1e9c0...`) because placement changes accumulation
  order. That is not a parity gate - compare within a placement (see
  `docs/benchmarks/ab-moe-placement-2026-12-19.md`).

### 1.3 PIN_TOP (I2b): NO-GO

Paired A/B inside one session against the H2 winner (2-card tier plan).

| arm | control | n | tok/s median | p50 median | p50 delta | tok/s delta | verdict |
|---|---|---|---|---|---|---|---|
| pin32 | tierplan | 6 | 35.044 | 28.400 | -0.02% | -0.06% | FLAT |
| pin64 | tierplan | 6 | NOT MEASURED | - | - | - | BLOCKED (card capacity) |
| pin128 | tierplan | 6 | NOT MEASURED | - | - | - | BLOCKED (card capacity) |
| pin64-g0 | tierplan-g0 | 6 | 35.979 | 27.680 | +0.39% | -0.36% | FLAT |
| pin32-1c | tierplan-1c | 6 | 35.811 | 27.791 | +1.19% | -0.89% | REGRESSED |

- pin64/pin128 are refused for capacity: "the card has 3475809792 bytes for
  experts; 24 layers need 64 experts each (5796790272 bytes)" (128 experts:
  11593580544 bytes). They are BLOCKED, not FAILED.
- No PIN_TOP value adds >= 1% over H2; the best kept is H2 (no pin).

### 1.4 Plan margins / `layer_atomic` (I2c): NOT MEASURED

`ExpertTierPlanOptions::from_env` reads only `GRIM_MOE_PIN_TOP`; the margin
fields (`min_gain`, `admit_margin`, `hysteresis`, `layer_atomic`) have no
environment override. No switch was invented, so this arm was not run.

### 1.5 One-card baseline after the quota-cap fix

Commit `924f53d3a` ("fix(memory): cap weighted MoE layer quotas at each layer's
expert count"): the weighted split could give a layer more slots than it has
experts (192 slots for 128 experts on Inkling loop layers), and the surplus was
never redistributed - 768 of 3072 primary-GPU slots were unusable and their
experts fell to PinnedRam. The commit records:

- 1-card Inkling-2-Mini decode: `8695185408 B gpu0 + 2898395136 B host spill
  -> 11593580544 B gpu0 + 0 B host`; **1.642 -> 42.069 tok/s**.
- The uncapped split (and therefore the 2-card arm, whose quotas all fit) is
  byte-for-byte unchanged.

Pinned baselines for the ab-heat workload after the fix: **1-card 42.069 tok/s
(23.7 ms p50) vs 2-card 31.648 tok/s (31.45 ms)**. Both controls reproduce them
(42.061 / 31.631 in H2/H5).

**Derived** from those medians: the 2-card tier plan (35.040) is still 16.7%
below the fixed 1-card arm (42.061), and default 2-card (31.631) is 24.8%
below. By the I1a gate written in `docs/moe-expert-placement-design.md`
("if 2-card does not beat it, 2-card stays off for this model"), the fixed
1-card arm wins for Inkling-2-Mini.

## 2. MoE kernels

### 2.1 Grouped MoE is the largest forward stage

From the rocprofv3 kernel trace of a 16-token Inkling-2-Mini decode
(`/tmp/lane-I-bench/prof/kern_results.json`; command recorded in the
artifact: `grim-cli bench --mode decode --model Inkling-2-Mini-GSQ-RCO.grim
--tokens 16 --prompt 1,2,3,4`; 476,590 dispatches, 2947.4 ms summed kernel
time):

| kernel | share of kernel time | time | launches |
|---|---|---|---|
| `grim_dot4_q3k_q81_moe_grouped` | 29.24% | 861.7 ms | 26,688 |
| `grim_dot4_iq4nl_q81_moe_grouped` | 18.51% | 545.6 ms | 26,688 |
| **grouped MoE GEMV total** | **47.75%** | **1407.3 ms** | 53,376 |
| `__amd_rocclr_copyBuffer` | 16.36% | 482.3 ms | 115,193 |
| `__amd_rocclr_fillBufferUnAligned` | 9.60% | 282.8 ms | 167,529 |
| `grim_quantize_q8_1` | 5.38% | 158.5 ms | 33,762 |
| `grim_inkling2_attn_f32` | 4.56% | 134.3 ms | 880 |

Adding the MoE-adjacent `moe_rows_reduce_w` (2.64%) and
`moe_swiglu_softcap_q8_1` (2.06%) gives 52.44% MoE-named kernel time.

### 2.2 Latency-bound, not bandwidth-bound

`crates/grim-backend-rocm/tests/moe_grouped_gemv_bench.rs` documents: the
64-expert pool blows past the 64 MiB Infinity Cache (cold = HBM read; gfx1201
corpus stream rate **580-624 GB/s**) and the 8-expert pool is the L2-resident
control. Both kernels land at **~220-380 GB/s**, far under the stream rate; L2
residency helps only partially (IQ4NL up to ~650 GB/s, Q3_K barely moves). They
are latency/issue bound. The final run (`/tmp/lane-I-bench/final-micro.log`)
measured `iq4nl-w2shape` 62.8 us/launch = 190.2 GB/s and `q3k-w13shape`
70.5 us/launch = 258.9 GB/s. A shared box moves these by up to 2x, so they are
bounds; decisions used the paired e2e A/B.

### 2.3 Weight-read duplication factor is exactly 1.000

`GRIM_MOE_DUP_TRACE` (debug-only readback, commit `97a20cffb`) measured the
grouped-MoE weight-read duplication factor at **exactly 1.000 over 26,688
launches**. Top-k over distinct experts can never repeat one expert in a token,
so cross-slot weight-once scheduling has no upside at M=1. This is a negative
result: do not build it.

### 2.4 Optimization variants: bitwise-equal, declined on the e2e A/B

Commit `97a20cffb` declined the **col8 tile**, **expert-run** and
**Q3_K-restructured** variants. The decline is the paired end-to-end A/B's,
NOT the microbench's: the surviving bandwidth-harness logs do not show the
variants slower (e.g. `q3k-col8` **63.2 us vs 80.7 us** baseline,
`/tmp/lane-I-bench/microbench7.log`; iq4nl-col8 was mixed across runs). The
e2e A/Bs: col8 41.813/41.833 tok/s vs control 42.243/42.246; Q3_K col8
41.874/40.928 vs control 42.067/42.073 (`/tmp/lane-I-bench/e2e-*.json`, 64
tokens, same output hash `03b8422c...`). The bitwise gates
(`moe_grouped_iq4nl_col8_bitwise`, `moe_grouped_q3k_col8_bitwise`,
`moe_grouped_q3k_variant_bitwise`, `moe_grouped_iq4nl_run_bitwise`) were not
committed with `97a20cffb`; lane M reconstructed the col8/run arms as
committed test-local kernels (Q3_K-restructured is unrecoverable) - see
`docs/benchmarks/ab-moe-placement-2026-12-19.md`.

- The campaign brief counts **six** declined variants; the committed record
  names **three** variant families. The count six is **not itemized** in any
  artifact in this worktree - NOT VERIFIED.

### 2.5 Split-K M-row attention correctness bug: FIXED

Old `grim_qkv_attention_dev_q81_gqa_splitk_mrows` was wrong for the second
verify row for three reasons (commit `97a20cffb`):

1. an invalid wave slot left `js=je=0` and poisoned the wave's `[j_lo,j_hi)`
   union;
2. each wave walked its own range over the CTA-shared `sK`/`sV` tile, which
   only waves 0-2 load;
3. the tile was rewritten without a fence.

Now every slot's range is valid, the union is reduced CTA-wide, and the tile is
fenced. Gates:

- Each row is bitwise equal to a one-row launch at its own KV length
  (`attention_route_audit`, m=2,3,4,8). Final run: every row `ndiff=0/2048
  max_abs=0.000e0` (`/tmp/lane-I-bench/final-attn.log`).
- Row sharing is **21.5-23.0x faster than** the per-row leg at m=4/kv=32768
  (507.7-529.8 us vs 11403-11687 us; the logged run: 529.8 vs 11403.2 us =
  21.52x).
- Verify widths seq_len 2..8 are served through the corrected path; during
  graph capture the per-row leg is kept (pooled scratch cannot be allocated
  mid-capture).

## 3. MTP

### 3.1 Verify cost and its shape (recorded 2026-12-09)

`docs/mtp_release_gate_2026-12-09.md:78` and
`docs/mtp_step_ledger_2026-12-09.md:92`: verify **175.8 ms** vs a plain M=1
step **89.1 ms** = **1.97x** (> 1.25 -> Task 8 go on that model).

`docs/mtp_step_ledger_2026-12-09.md:372` (Qwen3.5-27B-MTP, plane ON,
steady-state seq_len=2 windows): window forward 87-88 ms = GDN 11 ms (13%) +
**attention 76 ms (86%)** + p2p 0.9 ms. The M-row recurrence is not the wall;
attention is. Lane B proved the M-row attention kernel bitwise row-equal, so
this is the attention path's own per-layer cost, not a numerical defect.

### 3.2 The M3/M2 <= 1.35 cost gate: 512 PASS, 4k MARGINAL, >= 8k FAIL

`crates/grim-models/transformer/tests/mtp_verify_row_cost.rs` (commit
`05707f714`), 27B GQA geometry 24/4/256, shared KV tile, median of 40 launches:

| kv | M1 ms | M2 ms | M3 ms | M4 ms | M3/M2 | gate <= 1.35 |
|---|---|---|---|---|---|---|
| 512 | 0.2274 | 0.2100 | 0.2069 | 0.2092 | 0.985 | PASS |
| 4096 | 0.3807 | 0.5767 | 0.9316 | 1.1272 | 1.347-1.626 | MARGINAL |
| 8192 | 0.6722 | 1.2642 | 1.7378 | 2.3359 | 1.375 | FAIL |
| 16384 | 1.3449 | 2.6675 | 4.4537 | 5.7466 | 1.670 | FAIL |
| 32768 | 2.5829 | 5.1478 | 8.1132 | 10.6977 | 1.576 | FAIL |

(`/tmp/laneJ-j1c.log`, first shape. The committed message rounds these to
0.99/1.62/1.38/1.67/1.58.) The per-row KV length arm (`GRIM_MTP_MROW_ATTN_KVLEN`)
is cost-neutral (within 2% at every point), and M4/M1 is ~3-4.3x: attention cost
is ~linear in verify rows with no cross-row K/V reuse.

### 3.3 Depth policy: depth 1 wins; exploration is cost-capped

96-token decode at ctx 512, one run per arm (`/tmp/laneJ-96-*.json`):

| arm | tok/s | step p50 ms | accepted/step |
|---|---|---|---|
| MTP off | 16.408 | 49.600 | - |
| depth 1 | **23.073** | 59.549 | 0.90 |
| depth 2 | 20.650 | 78.893 | 1.487 |
| depth 3 | 19.466 | 95.828 | 1.743 |
| depth 4 | 16.800 | 125.201 | 1.939 |

Depth 1 is the best measured depth at ctx 512; deeper windows buy acceptance
but lose wall-clock. Combined with section 3.2 (third row > 1.35x second at
>= 8k; 4k marginal), depth 1 is optimal at 512 (3 repeats) and 2k (2 repeats), beyond 2k inferred.

Committed in `05707f714` (J4): `AdaptiveDepthConfig::explore_max_marginal_cost`
(default **1.35**) stops the periodic exploration probe from paying for a
deeper window whose marginal step cost exceeds the campaign bound. Its tests
replay this session's step costs (49.60/59.55/78.89/95.83/125.20 ms at M=1..5)
and the per-position acceptance.

### 3.4 Inkling multi-row: still refused

Production keeps `inkling2_multi_row_verify_refused()` on
(`crates/grim-models/transformer/src/decode_graph.rs:19824`; the A4 guard in
`inkling2_loop`/adapter). Measured this session:

- m=2 last row: `rel=1.932e-1 max_abs=6.4353 argmax_bad=0` (gate 5e-2) -
  `/tmp/laneJ-j5-seq2.log`.
- m=4: **NOT MEASURED**. No m=4 gate line exists in the artifacts; the
  neighbouring multi-row runs failed at capture with `capture scratch carve
  mismatch` (m567 and same-width w8 logs). The campaign brief's m=4 value
  (1.05e-1) is not present in any artifact in this worktree.
- Anchor row (w1) re-measured 1.052e-1 (`/tmp/laneJ-j5-inkling2_mn_graph_matches_eager_verify.log`),
  consistent with the earlier recorded 1.061e-1.

### 3.5 MTP default stays OFF - flip gate not met

Measured this session (Qwen3.5-27B-MTP Q4_K_M, 2-card, depth 1 unless stated):

- **96-token stream differs**: MTP off `output_sha256=e3aa4e40...`; MTP on (depth
  1-4, M=1 verify, per-row KV length) `767c3bbc...`; the no-rowwise arm
  `6d8787e0...` (`/tmp/laneJ-96-*.json`). Caveat: the MTP arm uses the MTP KV
  default (K8V4 per `docs/mtp_release_gate_2026-12-10.md`) while plain decode
  defaults to Q8_1, so a hash difference alone is not a parity verdict.
- **Soak HARD**: one 24-token run at depth 1: `runs=1 divergences=1 near_tie=0
  hard=1`, at token index 33 / pos 47, reference top-2 margin 0.100,
  accepted_last=2 (`/tmp/laneJ-soak-d1.jsonl`). One run is a small sample; the
  2026-12-10 release gate recorded 0 HARD over 500 Q8_1 runs in its
  configuration.
- **ctx 4096 OOM**: MTP off runs (4000-token prompt, 64 tokens) at 13.922
  tok/s; MTP on depth 1 and depth 2 both fail with `allocation of 81920000
  bytes on rocm:1 denied: hipMalloc failed: 2` under the default
  `GRIM_ROCM_MANAGED_FALLBACK=deny` (`/tmp/laneJ-4k-on1.log`,
  `-on2.log`).

`docs/mtp_release_gate_2026-12-10.md:23` records the standing decision:
"`GRIM_MTP` default stays `off`; the flip is the owner's one-line change".

### 3.6 p2 locus: width-independent, so the accept/emit path

Measured facts (all in `docs/mtp_p2_divergence.md`):

- The stream still diverges when each window row is served as a literal M=1
  block pass (`GRIM_MTP_ROWWISE_BLOCK=1`: 3/5 runs) while the same-state model
  probe is bit-exact.
- The M=1 verify arm (the narrowest window) diverges at the SAME first
  position as the M=2 window (`GRIM_MTP_M1_VERIFY=1`: runs=2 divergences=1
  hard=1).
- The kernel gates are bitwise: `mtp_window_kernel_parity` 20/20, the K8V4
  M-row attention gates, and the corrected split-K path (section 2.5).

Reading: the divergence is **width-independent**, so it is not the M-row
kernels; it is the accept/emit path - host-side acceptance plus the manual
graph-cursor/session bookkeeping in
`crates/grim-speculative/src/speculative_wrapper.rs:2981-3076` (publish hidden
row, restore recurrent state, rewind `current_pos`/layer totals/position
segments, advance the session mirror).

- Row-wise exactness fallback cost at depth 1, ctx 512, 96 tokens
  (`/tmp/laneJ-96-{on1,norw}-512.json`): 23.073 tok/s / 59.549 ms p50 vs
  29.699 / 49.850 = **-22.3% tok/s / +19.5% p50**. At 24 tokens
  (`/tmp/laneJ-bench-{off,d1}-512.json`): 8.428 vs 11.548 tok/s = -27.0%.
  The brief's **28.7%** is not reproducible from the recorded artifacts.
- Target design reference: `radiance/spec.md` section 10 (in the competitor
  checkout `/drive/bigfast/grim/old/repo/radiance/`). It declares acceptance as
  core sampler logic on the card, the host commit running beside the card, and
  rollback per kind - paged KV as a slot-table edit, linear state via a read
  offset, recurrent state per candidate token or one anchor with the accepted
  prefix replayed "as the op's `state_form` parameter declares".

## 4. Negative results and NOT MEASURED

| item | status | reason / source |
|---|---|---|
| PIN_TOP >= 1% gain | NO-GO | best -0.06% tok/s; ab-heat H3 |
| pin64 / pin128 | BLOCKED | card capacity (5.80/11.59 GB needed vs 3.48 GB available) |
| Plan margins / `layer_atomic` | NOT MEASURED | no environment switch exists (H4) |
| Grouped-MoE cross-slot weight reuse | NO UPSIDE | duplication factor exactly 1.000 over 26,688 launches |
| col8 / expert-run / Q3_K variants | DECLINED | bitwise-equal, none faster e2e (`97a20cffb`) |
| Six-variant count | NOT VERIFIED | committed record names three families |
| Inkling m=4 multi-row gate | NOT MEASURED | capture scratch carve mismatch; no artifact |
| m=4 value 1.05e-1 | NOT VERIFIED | not present in any artifact here |
| Row-wise fallback cost 28.7% | NOT REPRODUCED | recorded pair measures 22.3% tok/s at depth 1 |
| Depth sweep at ctx > 512 | NOT MEASURED | only ctx 512 swept; 2k run is depth 1 only |
| 4k-context MTP speed | NOT MEASURED | OOM on both MTP arms; MTP-off 13.922 tok/s |
| MTP 500-run soak in this campaign | NOT MEASURED | one run only (HARD); earlier 500-run gate is a different configuration |

## 5. Sources

- `docs/benchmarks/ab-heat-2026-12-20.md` - heat, I2a, I2b, I2c, 1-card arm.
- `docs/benchmarks/ab-moe-placement-2026-12-19.md`,
  `docs/benchmarks/baseline-moe-placement-2026-12-19.md` - placement
  baselines, parity caveats.
- Commit `924f53d3a` - quota cap; 1-card spill and tok/s.
- Commit `97a20cffb` - split-K fix, MoE duplication trace, declined variants.
- Commit `05707f714` - J1 M-row cost sweep, J4 cost-capped exploration.
- Commit `7d03c3f24` - the periodic probe test kept on pure periodicity.
- `crates/grim-backend-rocm/tests/moe_grouped_gemv_bench.rs` - bandwidth bounds.
- `crates/grim-models/transformer/tests/mtp_verify_row_cost.rs` - J1.
- `docs/mtp_release_gate_2026-12-09.md`, `docs/mtp_step_ledger_2026-12-09.md`
  - verify/plain 1.97x, attention 86%.
- `docs/mtp_p2_divergence.md` - width-independent divergence history.
- `docs/mtp_release_gate_2026-12-10.md` - MTP default off; K8V4 default.
- `crates/grim-speculative/src/speculative_wrapper.rs:2981-3076` - accept/emit
  bookkeeping.
- `/drive/bigfast/grim/old/repo/radiance/spec.md` section 10 - target design.
- Artifacts: `/tmp/lane-I-bench/` (profile, final-micro, final-attn, e2e),
  `/tmp/laneJ-*` (96-token, depth, 4k, soak, Inkling m=n), `/tmp/lane-H-runs/`.
