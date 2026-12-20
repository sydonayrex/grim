# MoE expert placement: design and lane handoff (2026-12-19)

Status: design record for the expert-aware MoE placement work on `integ/moe-placement`.
Lane E owns this document only; it changes no code. Everything below is either a
mechanism verified in a checkout (cited `file:line`) or explicitly marked
**(plan)** / **(hypothesis)**.

Update 2026-12-20 (Lane K): the campaign's measured results are in section 8.
They supersede the quota-cap caveat in section 1 and close O1/I1a: the one-card
arm is now fully card-resident at 42.069 tok/s, and the 2-card arms do not beat
it for Inkling-2-Mini.

## Provenance

- grim worktree: `/tmp/lane-E`, branch `lane/E-docs`, based on `integ/moe-placement`.
  All grim citations are repo-relative paths in that worktree.
- Competitor checkouts, verified this session under the main checkout
  `/drive/bigfast/grim/old/repo/` (outside the worktree):
  `basalt-main/`, `radiance/`, `strata/`. Citations for those are relative to
  each checkout root.
- Numbers are quoted only from files cited here. Nothing is estimated.

## 1. Problem and measured baseline

Inkling-2-Mini may fit on one 16 GB card, but that is not yet demonstrated, and
the two-card split carries a measured peer-copy cost on it.

Decode baseline, same checkpoint, prompt and build; 64 greedy tokens; 3 repeats
per config (`docs/benchmarks/baseline-moe-placement-2026-12-19.md:22-39,52-57`):

| config | decode tok/s | step p50 (ms) | step p95 (ms) |
|---|---|---|---|
| 2-card (auto split) | 29.33 | 33.78 | 35.79 |
| 1-card (`GRIM_MOE_SECONDARY_GPU=off`) | WITHDRAWN | - | - |

The 1-card row is withdrawn: those runs predate C1's host-expert coverage guard,
so the grouped kernel silently dropped host-resident experts and the decode was
both wrong and fast. The guarded run of the same config measures 1.651 tok/s
(step p50 604.06 ms), not 42.78, and the "+45.8%" delta must not be cited
(`baseline-moe-placement-2026-12-19.md:44-68`,
`docs/benchmarks/ab-moe-placement-2026-12-19.md:38-57`). The 1-card run loads
(13,484 MiB free on GPU 0 before the expert upload, no OOM) but at the time of
that record the per-layer quota cap still spilled ~2.9 GB to pinned host RAM.
**Fixed 2026-12-20** (`924f53d3a`): the weighted split is capped at each layer's
expert count, so 1-card decode is `11593580544 B gpu0 + 0 B host` and measures
**42.069 tok/s (23.7 ms p50)** instead of 1.642. The 2-card
config is the default auto-split: GPU 1 enrolled, 30% of expert slots on GPU 0
(`baseline-moe-placement-2026-12-19.md:34-35`, matching
`crates/grim-models/transformer/src/inkling2_loop.rs:2695-2705`).

The plan's "~35.5 ms/token" for 2-card is consistent with the recorded p95
(35.79 ms) and with the p2p-instrumented run's p50 (35.07 ms); the table above
uses the recorded medians.

Why the split loses: the cross-card path is dominated by copy launches, not
bytes. With counters around `p2p_copy_f32_storage`, 8 decode tokens took
**52,480 calls (~6,560 per token) and 296 MB (~37 MB per token)**; step p50 was
35.07 ms. "The BYTES are negligible (~1.3 ms/token at 28.7 GB/s) but the CALL
COUNT is huge - launch/enqueue overhead, not DMA"
(`docs/mtp_hardening_execution_2026-12-18.md:681-685`; the same finding is the
subject of commit `868a7dc06`). Co-locating a token's top-k experts on the
computing card removes most of those calls (same lines).

Also recorded: placement changes accumulation order across devices, so output
hashes differ between configs (`cfff01d6c750` vs `17ed5e0dcbae`); parity gates
must compare within a placement config or allow a documented tolerance
(`baseline-moe-placement-2026-12-19.md:69-72`).

## 2. grim architecture today

### 2.1 The placement model (`crates/grim-memory/src/moe_budget.rs`)

- Four tiers, strictly bandwidth-ordered (`moe_budget.rs:2855-2864`):
  `PrimaryGpu`, `SecondaryGpu(usize)`, `PinnedRam`, `NvmeSpill`.
- `TieredExpertConfig::from_env` reads `GRIM_MOE_GPU0_EXPERTS`,
  `GRIM_MOE_SECONDARY_GPU`, `GRIM_MOE_GPU1_EXPERTS`, `GRIM_MOE_RAM_EXPERTS`,
  `GRIM_MOE_NVME_SPILL_DIR` (`moe_budget.rs:2893-2925`).
- `TieredExpertPlacement::new` fills greedily Primary -> Secondary -> PinnedRam
  -> NvMe per layer (`moe_budget.rs:2952-2999`); `plan_dispatch` partitions a
  token's top-k by tier (`moe_budget.rs:3005-3017`).
- Promotion is hysteresis-gated in `record_hit_and_maybe_promote`
  (`moe_budget.rs:3022-3055`); `apply_plan` installs a precomputed plan and now
  fails closed on dimension mismatch (`moe_budget.rs:3057-3067`, landed as B2
  `c27cf47d7`). `LayerQuotaExpertCache` holds per-layer quotas
  (`moe_budget.rs:1889`).

### 2.2 Load-time bank split (`crates/grim-models/transformer/src/inkling2_loop.rs`)

- The tier table is decided at load: capture-placement overrides
  (`inkling2_loop.rs:2736-2754`), optional usage-weighted plan from a heat
  profile (`inkling2_loop.rs:2756-2765`), then the per-layer bank is built by
  iterating `expert_placement.tier(i, e)` and appending each expert's bytes to
  the GPU0 or GPU1 contiguous bank plus an `expert_map` (`i32` slot or -1)
  (`inkling2_loop.rs:3078-3096`, maps uploaded at `:3104-3105`).
- A layer whose bank cannot be fully placed stays host-resident and is served
  by the eager path, with a loud warning naming the device, missing bytes and
  VRAM holders (`inkling2_loop.rs:3404-3469`).

### 2.3 Grouped decode peer block

- `run_grouped_banks_routed` runs one grouped-bank body per bank on the bank's
  owning device (`inkling2_loop.rs:1752-1816`).
- A bank on another device costs **4 p2p copies + 2 syncs per layer-pass**:
  pre-sync (`:1784-1786`), `x`/ids/weights to the peer (`:1803-1805`), peer sync
  (`:1808-1810`), output back (`:1812`). The doc comment states the same count
  (`:1740-1742`).
- C2 added exact-skip: a bank already on the executing ordinal runs in place
  (`inkling2_loop.rs:1775-1783`, commit `eb2d8d531`).

### 2.4 Capture placement and its limits

- `GRIM_INKLING2_CAPTURE_PLACEMENT=1` splits the model into segments: loop
  layers' experts on the loop device, everything else on GPU 0
  (`inkling2_loop.rs:2736-2754`), loop-layer weights loaded onto the loop
  device (`:3519-3530`), GPU1 copies of the query/bias banks (`:3576-3611`,
  `:3632-3647`).
- Capture refuses configurations it cannot replay: non-segment placement
  (`inkling2_loop.rs:7254-7261`) and, decisively, any host-resident expert
  layer - an H2D from pageable memory inside the capture bracket is illegal -
  with the layer list in the error (`inkling2_loop.rs:7282-7297`).

### 2.5 No runtime weight mover

- `expert_gpu_banks` is built once at load (`inkling2_loop.rs:1480`, `:2924`,
  pushed `:3390`, stored `:3724`) and only read afterwards (e.g. `:5602`,
  `:5717`, `:5836`).
- The only promotion path rewrites the tier table and the quota cache
  (`moe_budget.rs:3022-3055`); it is called only from the host-dispatch
  `moe()` (`inkling2_loop.rs:3816-3821`), never from `moe_gpu`
  (`inkling2_loop.rs:5581`). This is also why a bench-produced heat profile has
  no picks (`baseline-moe-placement-2026-12-19.md:79-89`).

## 3. Competitor mechanisms (verified this session)

### 3.1 basalt

- **Peer tier as a concurrent share, gated by a doorbell word.**
  `PeerExperts::arm` queues the peer's grouped kernels and plan staging first,
  gated on a `go` word; `raise()` fills the plan from the routed ids and rings
  the word, so the peer computes alongside the primary instead of being
  bounced one copy at a time (`src/core/peer_experts.cpp:427-476`). Contract:
  the pool thread launches the peer right after publishing the primary's plan,
  the CPU computes the rest, and the peer's rows land in the same mapped rows
  before the pool returns (`include/basalt/core/peer_experts.hpp:1-11`).
- **Peer priced slower.** The second card computes an expert ~3.6x slower, so a
  promotion goes there only if the replaced entry has been idle well longer
  (`src/core/expert_tier.cpp:1521-1525`); the seniority is
  `kPeerMoveAge = 1280` lookups (`include/basalt/core/tier_policy.hpp:15`).
- **Overlap across streams.** Side streams `stream_` and `refill_`
  (`src/core/peer_experts.cpp:198-199`) plus a fetch stream (`:482`);
  `mark_gap` notes a point so promotion copies start behind the layer's sum and
  use the next layer's attention/head gap (`src/core/expert_tier.cpp:1587`,
  `include/basalt/core/expert_tier.hpp:271-278`, e.g.
  `src/models/hy4flash/session.cpp:4488`).
- **Persistent tiles, weights read once for many rows.** The peer card is served
  by a persistent kernel window
  (`src/models/qwen4exp/decode/verify/expert_plan.hpp:15`,
  `src/models/qwen4exp/decode/verify/expert_resources.cpp:246`); a persistent
  grid walks work items of "tile of routed rows of expert e x block of weight
  rows" (`src/models/qwen4exp/prefill/moe_fused.cu:189-190`); multi-token
  kernels decode the weights once for all tokens
  (`src/kernels/cpu/native_expert.cpp:387`).
- **Adaptive PCIe-vs-CPU bus share.** Initial 0.50, clamped [0.15, 0.85], step
  0.005 (`include/basalt/core/tier_policy.hpp:261-267`); the share shrinks when
  the bus was still busy and grows when idle (`:289-292`), and
  `adaptive_bus_count` turns it into how many misses the bus takes (`:277-286`).

### 3.2 radiance

- **Pointer-table indirection (`RAD_WTAB`).** A routed layer's weight table is a
  device array of expert pointers; the mover changes a few entries and the
  kernel patches at most `kWtabPatch = 40` per dispatch
  (`core/runtime/wtab.h:12-28`, constant at `:22`). `issue.cpp` resolves tables
  and patches only entries whose pointer changed, into the op's gather when one
  exists (`core/runtime/issue.cpp:309-464`; `table_refresh` starts at `:362`).
- **Mapped pinned host pool, zero-copy.** The host pool is "Mapped, not merely
  pinned" - the kernel-addressable base is what makes the zero-copy execution
  site work (`core/mem/pools.cpp:222-227`).
- **Decode-band grid: one run per block.** At decode a block map gives each
  block one (expert, first row) run, so a streamed expert's weight crosses the
  link once (`libr4d/r4d_moe.hip:2635-2648`); the decode/prefill crossover is a
  run length, `2*T <= 3*n_expert` (`libr4d/r4d_moe.hip:2676-2678`, rationale
  `:15-22`).
- **Heat policy with guards.** LFU with decay 0.985, hysteresis 1.50, min_gain
  2.5, per-layer floor 0.50 of the mean, a move budget, and a credit cap
  (`core/place/heat.h:39-100`; constants at `:46`, `:50`, `:54`, `:60`, `:70`,
  `:78`). Pin-top of the profile head is `core/place/planner.cpp:1259-1284`.
- **Shadow/quarantine mover.** Swap slots are shadow/turnover slots and a
  quarantined old copy stays valid until readers drain
  (`core/place/mover.cpp:67-75`, `:252-281`, `:488-491`).
- **Next-layer prefetch (`xprefetch`).** Each routed layer applies the next
  layer's router to its own router input, DMA-copies likely pinned-pool experts,
  and redirects the next layer's weight-table entries to landed copies;
  late copies go unused (`core/runtime/xprefetch.h:1-30`, summary
  `spec.md:974-978`).

### 3.3 strata

- **Profile as policy, hottest first.** `profile.bin` ranks every (layer,
  expert) by routing frequency and the engine plans from it; compulsory-miss
  measured h = 0.4864 vs the profile's 0.6447
  (`engine/include/strata/core/expert_cache.hpp:40-55`).
- **Per-layer admission quotas.** Each layer owns `slots/n_layers` slots
  (`ExpertCache::layer_slot_range`, `engine/src/core/expert_cache.cpp:771-783`)
  and admission is capped by the layer's own range instead of one global
  counter (`ExpertCache::admit`, `:785-800`, R4.2g comment `:790-793`).
  Measured: one shared counter capped hits at 2.97%; 8 slots per layer is worth
  21.4% (`expert_cache.hpp:186-187`).
- **Mapped host PCIe alias.** The device address of a pinned, mapped blob, so
  the GPU reads it over PCIe (`engine/include/strata/core/expert_source.hpp:251`,
  the mapped arena at `:406-431`).
- **Doorbell: early routing publish.** Per-layer graphs are split at the
  router: `pre` ends by ringing the doorbell, the host runs the pool on what it
  published, `post` combines with this layer's weights
  (`engine/src/core/session.cpp:380-386`, pool at `:894`; contract
  `engine/include/strata/core/session.hpp:10-14`,
  `engine/include/strata/core/layer.hpp:162`).
- **GPU l+1 attention overlapped with CPU layer l misses.** The host decides
  when each layer runs, which "lets the CPU expert pool start while the GPU is
  still working on the next layer"
  (`engine/include/strata/core/session.hpp:10-14`; `session.cpp:938`).
- **Router look-ahead.** `RouterLookahead::submit` predicts layers l+1..l+depth
  and warms them on a worker thread (`engine/src/core/expert_source.cpp:3674`,
  worker `:3790`, next-layer-only copy at `:3911`; interface
  `engine/include/strata/core/expert_source.hpp:354-362`).
- **Tiny-cache anti-thrash pin.** Under 25% resident, dampen swaps and pin the
  top 25% profile slots (`engine/include/strata/core/low_vram_rules.hpp:7-11`,
  `:118-130`). Caveat from the same file: measured on an RTX 5080 the rules
  regressed decode, so they are opt-in since 0.2.21 (`:100-105`).

## 4. Adoption table

Adopted means "this design should carry the mechanism"; it is a decision for
the follow-up lanes, not an implementation.

| # | Mechanism | Verified source | Decision | Reason / grim fit |
|---|---|---|---|---|
| A1 | Peer-as-parking concurrent share | basalt `peer_experts.cpp:427-476`, `peer_experts.hpp:1-11` | ADOPTED (I2) | grim currently bounces 4 copies + 2 syncs per cross (`inkling2_loop.rs:1740-1742`, `:1803-1812`); basalt runs the peer share concurrently and joins once. |
| A2 | Pointer-table indirection | radiance `wtab.h:22`, `issue.cpp:309-464` | ADOPTED (I2) | grim's bank map is a fixed `i32` array uploaded at load (`inkling2_loop.rs:3070-3076`, `:3104-3105`); a patchable table turns a tier change or a host-mapped entry into <=40 writes instead of a bank rebuild. |
| A3 | In-place mapped host pool | radiance `pools.cpp:222-227`, strata `expert_source.hpp:251` | ADOPTED (I2) | grim's `PinnedRam` tier is host bytes the grouped kernel cannot index; a mapped pinned pool gives the GPU a device address over PCIe, which A2 lets the table name. |
| A4 | Profile-as-policy + per-layer quota + pin-top | strata `expert_cache.hpp:40-55`, `expert_cache.cpp:771-800`, `low_vram_rules.hpp:118-130` | ADOPTED | `HeatProfile` v1 exists (`moe_budget.rs:649`) and the plan path landed (`1ed2d6bac`, B4 `8e70d7227`); strata's 2.97% -> 21.4% (`expert_cache.hpp:186-187`) is the measured target. |
| A5 | Heat with decay, hysteresis, floor | radiance `heat.h:46-60` | ADOPTED (I3) | grim's heat is monotone `observed_hits` (`moe_budget.rs:2938`, `:3023`, `:3096`) with no decay; radiance's guards are the tested policy. |
| A6 | Device-side routing histogram | grim C3 `41562b061` | ADOPTED, landed | One atomic per routed slot, per-device buffers, a single readback (`inkling2_loop.rs:3670-3693`, `:3748-3755`, `:5682-5688`). |
| A7 | Next-layer look-ahead | radiance `xprefetch.h:1-30`, strata `expert_source.cpp:3674-3790` | ADOPTED as OPTIONAL (I3) | Only worth its complexity if I2 leaves headroom; both engines hide the link under the next layer's compute. |
| R1 | Runtime shadow/quarantine mover | radiance `mover.cpp:252-281` | REJECTED for Inkling now | grim has no runtime weight mover: banks are immutable after load (`inkling2_loop.rs:1480`, `:2924-3390`, `:3724`), the promotion path is host-path-only (`moe_budget.rs:3022-3055`; `inkling2_loop.rs:3821` vs `:5581`), and capture forbids host-resident experts (`:7282-7297`). A mover is a separate, graph-safe project. |
| R2 | File / O_DIRECT tier | strata `expert_source.hpp:930`, radiance O_DIRECT landing zone (`pools.cpp:222-227`) | REJECTED | grim already has `PinnedRam` and `NvmeSpill` (`moe_budget.rs:2861-2864`); no SSD tier is on this box's measured path, and the measured problem is PCIe launch count, not disk. |
| R3 | Adaptive PCIe-vs-CPU bus share | basalt `tier_policy.hpp:261-267`, `:289-292` | REJECTED | grim has no CPU expert pool computing concurrently with the GPU in the Inkling decode hot path; host dispatch is a correctness fallback (`inkling2_loop.rs:4087-4093`). There is no second compute engine to balance against. |

## 5. What lanes A, B and C landed

Commits are given by the recorded hash; each subject was checked in this
worktree.

| Lane | Commit | Subject | Gate recorded |
|---|---|---|---|
| A | `32f1008d` | heat-report, heat-coverage, `bench --save-heat` artifacts | Unit tests for SKEWED/MODERATE/FLAT verdicts and the coverage estimator; A4 produced the 2-card decode baseline in `docs/benchmarks/baseline-moe-placement-2026-12-19.md` (29.33 tok/s; its 1-card arm is withdrawn, see section 1). |
| B | `315b90b16` | B1 explicit per-tier ladder budgets | `tier_plan_ladder_fills_peer_then_pinned_then_nvme` (red without the fix); no-budget fill byte-for-byte unchanged. |
| B | `c27cf47d7` | B2 `apply_plan` fails closed | `apply_plan_refuses_mismatched_plan_and_keeps_tiers` (red without the check). |
| B | `ee62c6eb2` | B3 whole-layer assignment option | `atomic_layer_plan_assigns_whole_layers` - reaches 29 served picks where the incremental fill reaches 28 on a synthetic profile. |
| B | `8e70d7227` | B4 plan margins + `GRIM_MOE_PIN_TOP` | `pin_top_raises_the_hard_floor`, `plan_margins_gate_spare_slots` (both red without the logic); defaults unchanged. |
| C | `be845d1c5` | C0 `P2pCounters` snapshot | Counters around `p2p_copy_f32_storage` produced the ~6,560 calls/token, 37 MB/token measurement (`docs/mtp_hardening_execution_2026-12-18.md:681-685`). |
| C | `db37a5763` | C1 host-expert coverage guard | Guard keeps a partially banked layer off the grouped kernel so routed host experts are not silently dropped (`inkling2_loop.rs:5689-5714`). |
| C | `eb2d8d531` | C2 exact-skip peer leg | A bank on the executing ordinal is not copied onto itself (`inkling2_loop.rs:1775-1800`). |
| C | `41562b061` | C3 device-side routing histogram | One readback, no D2H in the hot path (`inkling2_loop.rs:3670-3693`). |
| C | `c3737087b` | C4 partition-independent peer-rows combine | Default off; fixed combine order by bank order (`inkling2_loop.rs:1744-1747`). |

Honest gap: B and C recorded unit/integration gates in their commit bodies, not
a tok/s gate. The only measured decode gate in the record is lane A's baseline
document, which is why I1a below turns it into a regression gate.

## 6. Negative results carried from the MTP hardening record

From the Inkling sections of `docs/mtp_hardening_execution_2026-12-18.md`
(`:394-685`). Only refuted hypotheses are listed:

- **The LM head as the multi-row divergence source - REFUTED.** The head probe
  compared different inputs; with the first row fixed to the same vector the
  head is bitwise (max|d| 0, 0/201024) (`:415-418`).
- **The MoE exact arm as a fix for multi-row parity - REFUTED.** It improved
  the anchor to 7.813e-2 but introduced an argmax flip, and combined with the
  per-row attention + router arms it was worse than not using it; it is also not
  graph-safe beyond the first row (`:456-464`, `:557-559`).
- **Per-row attention output projection - no effect** (`:478-479`).
- **Per-row short-conv launches - no effect** (`:552-555`).
- **Per-row MLP message gate - no effect** (6.117e-2 -> 6.114e-2, discarded)
  (`:637-639`).
- **Warmup pollution / restoring the pristine ring before capture - REFUTED.**
  Block states and x are freshly zero-allocated every walk (`:627-630`), and an
  early ring restore changed the anchor not at all (`:666`).
- **Scratch sizing (128 -> 256 MB) as the anchor cause - REFUTED.** The anchor
  is unchanged at 256 MB; the padded-replay defect is separate
  (`:420-436`).

Superseded readings, recorded so they are not re-investigated: the 2.9e-1
attnconv value was conv-ring pollution (`:449-454`), and the qent
inconsistency was the unused outer multi-row q, not a tap bug (`:673-677`).
The graph/MoE multi-row parity track is separate from placement, but it matters
here because placement changes accumulation order
(`baseline-moe-placement-2026-12-19.md:69-72`).

## 7. Open items and iteration plan

### Hardware envelope

Two RDNA4 cards, 16 GB each - RX 9070 XT (gfx1201, 64 CU) and RX 9060 XT
(gfx1200, 32 CU) - with 64 GB host RAM
(`baseline-moe-placement-2026-12-19.md:12-16`,
`docs/inkling2-memory-brief-2026-12-16.md:4-5`). No 24-32 GB card: every plan
must fit 16 GB per card and cannot assume a single big card.

### Open items

- O1. RESOLVED 2026-12-20: the 2-card auto-split IS a pessimization for
  Inkling-2-Mini. After the quota-cap fix (`924f53d3a`) 1-card measures 42.069
  tok/s (23.7 ms p50) against 2-card 31.648 (31.45 ms); even the 2-card tier
  plan (35.040) stays 16.7% below 1-card
  (`docs/benchmarks/ab-heat-2026-12-20.md`). A fit-aware default is still not
  implemented in the code.
- O2. Heat is not recorded on the grouped path into the tier ledger
  (`baseline-moe-placement-2026-12-19.md:79-89`); C3's histogram exists but is
  not wired to the plan.
- O3. No runtime mover; any host tier is eager-only because capture refuses
  host-resident experts (`inkling2_loop.rs:7282-7297`).
- O4. The p2p call count is launch-bound
  (`docs/mtp_hardening_execution_2026-12-18.md:681-685`); the peer block's
  4 copies + 2 syncs (`inkling2_loop.rs:1803-1812`) is the structural cause to
  remove.
- O5. B/C have no decode-speed gate (section 5).

### Iteration plan

- **I1a - fit-aware default and a real measurement gate (plan).** When the
  expert set fits one card, do not auto-enroll GPU 1 (or refuse the split), and
  expose `P2pCounters` in the bench report so calls/token is a reported number
  (`bench` now prints the calls/bytes/syncs delta). Gate: there is no valid
  1-card comparator yet - the recorded 1-card number is withdrawn (section 1)
  and the guarded run measures 1.651 tok/s with host spill until the quota cap
  is fixed (Lane G). Restated gate: after that fix, re-run the guarded 1-card
  arm; if 2-card does not beat it, 2-card stays off for this model. Until then,
  2-card must not regress against its own 29.33 tok/s baseline.
  **Measured 2026-12-20:** 1-card 42.069 vs 2-card 31.648 tok/s (2-card tier
  plan 35.040) - 2-card does not beat it, so under this gate 2-card stays off
  for Inkling-2-Mini. The fit-aware default itself is still **(plan)**.
- **I1b - profile-as-policy plan (plan).** Feed C3's histogram into the
  `HeatProfile` v1 artifacts (A2/A3), apply B4's margins and `GRIM_MOE_PIN_TOP`,
  and report served share against the slot plan. Gate: served share on the
  recorded profile at least the current plan's, with no tok/s regression against
  I1a's baseline.
- **I2 - peer-as-parking, pointer table, host pool (plan).** Replace the
  copy-activation-to-peer/copy-output-back block with a concurrent peer share
  joined once; make the bank map a patchable pointer table; back the host tier
  with a mapped pinned pool so a miss is a read, not a copy. Gate: p2p
  calls/token down from 6,560 (`docs/mtp_hardening_execution_2026-12-18.md:681`),
  and 2-card step p50 below 23.30 ms (`baseline-moe-placement-2026-12-19.md:56`).
- **I3 - optional look-ahead and heat guards (plan).** Only if I2 leaves
  headroom: next-layer router look-ahead into spare pinned slots, plus heat
  decay/hysteresis/floor. Gate: a measured decode win; otherwise keep it off.

Dependencies: I1a and I1b are cheap and independent; I2 is the only structural
change and consumes I1b's placement table; I3 is conditional on I2's result.

## 8. Campaign results (2026-12-20)

Sources: `docs/benchmarks/ab-heat-2026-12-20.md` (Lane H; 6 alternating pairs
per arm, Inkling-2-Mini, prompt `The capital of France is`, 64 greedy tokens,
`GRIM_MTP=off`, noise floor `max(1%, 3x MAD)` = 1%) and commit `924f53d3a`
(quota cap). Full campaign record:
`docs/benchmarks/campaign-moe-mtp-2026-12-20.md`. Measured means run this
campaign; nothing here is a plan.

### 8.1 Heat is strongly skewed

| arm | top-20% share of picks | Gini | histogram picks | verdict |
|---|---|---|---|---|
| 1-card | 0.933 | 0.859 | 125,568 | SKEWED |
| 2-card | 0.895 | 0.836 | 125,568 | SKEWED |

The bench-written `HeatProfile` v1 is NO-DATA (`picks=0`: no route trace feeds
`expert_usage_counts()`); the route histogram (24 layers x 128 experts, top_k
8, 15,696 tokens) converted to a v1 profile is the real signal. Roughly half
the experts per layer are never selected. Whole top-8 coverage is only 0.0362
(1-card) / 0.0251 (2-card) at n=8, so a hot set exists but does not cover whole
routing decisions.

### 8.2 I2a tier plan: GO on 2-card, FLAT on 1-card

`GRIM_MOE_TIER_PLAN=1` + `GRIM_MOE_HEAT_PROFILE=<hist v1>`.

| placement | arm | n | tok/s median | p50 ms median | p50 delta | tok/s delta | verdict |
|---|---|---|---|---|---|---|---|
| 1-card | default | 6 | 42.061 | 23.679 | - | - | control |
| 1-card | tier plan | 6 | 41.995 | 23.692 | +0.05% | -0.16% | FLAT |
| 2-card | default | 6 | 31.631 | 31.473 | - | - | control |
| 2-card | tier plan | 6 | **35.040** | **28.432** | **-9.66%** | **+10.77%** | **IMPROVED** |

All six 2-card paired p50 ratios agree (0.9041, 0.9012, 0.9049, 0.9015, 0.9027,
0.9069). The 2-card load log moves `predicted served` 38.6% -> 95.3%. The
1-card plan is a no-op (`predicted served 100.0% (was 100.0%)`) because every
expert already fits GPU 0. Output hashes are identical across 1-card arms; the
2-card arms differ because placement changes accumulation order (not a parity
gate - compare within a placement).

### 8.3 I2b PIN_TOP: NO-GO

| arm | control | n | tok/s median | p50 median | p50 delta | tok/s delta | verdict |
|---|---|---|---|---|---|---|---|
| pin32 | tier plan | 6 | 35.044 | 28.400 | -0.02% | -0.06% | FLAT |
| pin64 | tier plan | 6 | NOT MEASURED | - | - | - | BLOCKED (capacity) |
| pin128 | tier plan | 6 | NOT MEASURED | - | - | - | BLOCKED (capacity) |
| pin64-g0 | tier plan-g0 | 6 | 35.979 | 27.680 | +0.39% | -0.36% | FLAT |
| pin32-1c | tier plan-1c | 6 | 35.811 | 27.791 | +1.19% | -0.89% | REGRESSED |

pin64/pin128 are refused for card capacity (5.80/11.59 GB needed vs 3.48 GB
available) - BLOCKED, not FAILED. No pin value adds >= 1%; the best kept is the
unpinned tier plan.

### 8.4 I2c plan margins / `layer_atomic`: NOT MEASURED

`ExpertTierPlanOptions::from_env` reads only `GRIM_MOE_PIN_TOP`; the margin
fields have no environment override and no switch was invented.

### 8.5 One-card baseline after the quota-cap fix

`924f53d3a` records `8695185408 B gpu0 + 2898395136 B host spill ->
11593580544 B gpu0 + 0 B host`, `1.642 -> 42.069 tok/s` for 1-card Inkling
decode. Pinned baselines after the fix: **1-card 42.069 tok/s (23.7 ms) vs
2-card 31.648 (31.45 ms)**; both controls reproduce them (42.061 / 31.631).
Derived: the 2-card tier plan is still 16.7% below the fixed 1-card arm.

## Handoff

Lane E's branch `lane/E-docs` carries this document only. No code, config or
gate is changed here; I1a/I1b/I2/I3 are proposals for the next lanes.
