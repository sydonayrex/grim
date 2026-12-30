# Tiered KV measurements (Lane M)

Lane M probe results for plans/tiered-kv-split-merge-plan.md. Lane H appends
`## Correctness`; Lane P appends its own section; do not edit those here.

Machine: dual-GPU ROCm box, GPU0 = gfx1200 (bench device), GPU1 = gfx1201
(peer-copy destination ONLY in the A2 probe). RCCL collectives are broken on
this box; peer movement is HIP peer copy only.

All GPU commands serialized under `flock /tmp/grim-gpu.lock` with a timeout;
no bench left running unattended.

Environment at probe time (2026-12-29 ~13:35 CST): owner's `cargo build
--release --bin grim-cli` (LTO rustc, no GPU use) running; both GPUs idle per
`amd-smi list` before the probe; box has 5 recent gpucore dumps in the repo
root from 2026-12-27/28 (three within 3 minutes on 12-28), indicating prior
GPU instability on this machine.

## Baseline (A1: dynamic-KV OOM ignoring GRIM_KV_CACHE_LEN)

MEASURED 2026-12-29 ~18:40-19:00 CST. `GRIM_KV_CACHE_LEN` unset, production
entry point `grim-cli run models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-
00001-of-00002.gguf --prompt-file <ctx>.txt --raw --max-tokens 8 --seed 42`,
each run individually under `flock /tmp/grim-gpu.lock timeout 240`, amd-smi
verified healthy between runs. NOTE: the production path splits the model
across BOTH cards (32+32 layers) and stores KV quantized (GRIM_KV_ARENA=k8v4,
dtype K8V4) — so the run touches GPU1 as part of the normal prod path, and
KV bytes are ~1.5 B/elem, not f32.

Growth curve (banner `kv.capacity` / `dev{0,1}_bytes_mb`, per card; both
cards identical):

| prompt tokens | resolved cap | KV MB/card | KiB/token/card |
|---|---|---|---|
| 1915 | 4096 | 56.0 | 13.67 |
| ~8000 | 9714 | 132.8 | 13.67 |
| ~31000 | 32684 | 446.9 | 13.67 |
| ~61000 | 63314 | 865.6 | 13.67 |

Perfectly linear, NO cap hand-off: with `GRIM_KV_CACHE_LEN` unset the
dynamic path resolves its own capacity = prompt-length-derived budget from
free VRAM (`Target budget N tokens`, floor 512 MB), allocates it up front,
and its "max fit" line admits 996513-1001472 tokens (~27 GB/card — more
than the 15.9 GB VRAM). There is no spill hand-off at any point.

Observed failure modes, in order of increasing ctx:
1. ctx 8k (EXIT 1): `Error: Backend("qsa device select: device pool at 7661
   + 2 but KV arena has 7661 rows (non-contiguous history; host selection
   required)")` — the arena filled exactly to the resolved cap and the QSA
   top-k device pool needs +2 rows beyond it. Same error at ctx 32k (pool at
   30632 + 3 of 30632 rows). This guard converts what would be the VRAM OOM
   into a hard backend error at any ctx beyond ~4k+margin.
2. ctx 64k: prefill (61k tokens, chunk clamped 4096->2048 at 2834 MiB free)
   did not complete within 240 s — killed by the stage timeout, GPU healthy
   after (recorded as the prefill-time wall, not a hang).

Conclusion for the plan: the OOM is real but currently MASKED by the QSA
guard — the cache grows allocations linearly with ctx (13.67
KiB/token/card, K8V4) with a safety-floor check (512 MB) but never hands
pressure to a tier; a model/path without the QSA guard, or a forced-large
arena, OOMs at the floor. Peak VRAM observed ~12.5/15.9 GB on the loaded
card (model + growing KV), consistent with the 3.5 GiB free line.

## Thresholds (A2: peer BW, page-in latency, minimum-miss threshold)

MEASURED 2026-12-29 ~18:35 CST (probe v2, `/tmp/lane_m_probe2.cpp`, run under
`flock /tmp/grim-gpu.lock timeout 240`; the run exited cleanly and amd-smi
verified healthy on both cards before and after). Probe v1 wedge notes
retained at the bottom of this section. Devices: GPU0 = RX 9070 XT (gfx1200),
GPU1 = RX 9060 XT (gfx1201); peer access bidirectional OK.

Direct D2D peer copy (`hipMemcpyPeerAsync`, sync per iteration):

| transfer | 0->1 (gfx1200->gfx1201) | 1->0 |
|---|---|---|
| 16 blk = 10 MiB | 5.20 ms = 2.0 GB/s | 7.55 ms = 1.4 GB/s |
| 160 blk = 100 MiB | 51.7 ms = 2.0 GB/s | 76.1 ms = 1.4 GB/s |
| 1600 blk = 1 GiB | 528 ms = 2.0 GB/s | 782 ms = 1.4 GB/s |

Host-staged cross-card copy (100 MiB, pinned D2H + pinned H2D):
18.8 ms = 5.6 GB/s — ~2.8x FASTER than direct peer on this box. The peer
link is the bottleneck, not the PCIe path; if this holds in the ladder
(F2), the peer tier should move blocks via pinned-host staging rather than
`hipMemcpyPeerAsync` (the (dim+2) partials stay tiny either way).

H2D page-in (host-RAM tier -> GPU0), 16 blk = 10 MiB:
- pinned: 0.38 ms (27.4 GB/s)
- pageable: 0.38 ms (27.3 GB/s) — no pinned penalty observed at this size

NVMe-tier page-in (file read + H2D, 16 blk): 0.64 ms total (16.4 GB/s).
CAVEAT: the blob was just written, so this is a page-cache-hot number, not
a true cold-NVMe read; treat as an upper bound on NVMe page-in latency.

Minimum-miss threshold default (formula: overlap early iff
`miss_bytes / pagein_BW < resident-partial ms`, i.e. threshold_miss_bytes =
pagein_BW x partial_ms): with peer BW 1.4-2.0 GB/s, awaiting even one
16-block miss (10 MiB) costs 5.2-7.6 ms serialized, so the default OPPOSES
blocking waits on the peer tier (merge peer partials after the resident
partial, next step), while host-RAM misses at 27 GB/s (0.38 ms per 16
blocks) are cheap enough to await inline up to
`threshold_miss_bytes ~= 27 GB/s x partial_ms`. With A3's resident step
time (29.76 ms) the exact defaults are: threshold_miss_bytes = 815 MB
(host-RAM arm), 60 MB (peer direct), 167 MB (peer staged). Note this box's
KV is K8V4-quantized in the production path: one 16-token block is ~437 KiB
(27.3 KiB/token), so the peer threshold is ~137 K8V4 16-blocks per step and
the host threshold is never hit in practice (a fully-cold 4096-token arena
is ~107 MB, well under 815 MB).

Historical: v1 probe incident 2026-12-29 13:39-14:11 (full timeline and
recovery actions in git history of this file — hipMemcpyPeerAsync never
returned, box wedged ~30 min, owner reset). v2 removed the mid-process
`hipDeviceDisablePeerAccess`, uses per-stage lazy alloc/free, unbuffered
per-stage stderr logging, alarm(60) per stage. v2's first attempt hit an
unrelated bug (hipMemset on a malloc'd host buffer, exit 2, no wedge);
fixed and re-run once, per the one-retry protocol.

## Resident baseline (A3: per-step decode ms, all resident)

MEASURED 2026-12-29 ~19:05 CST. Everything resident (KV cap 4096 >= ctx
1915 + 64 generated; no demotion possible), production entry point, one
flock'd run, amd-smi healthy before and after:

    GRIM_MTP=off GRIM_KV_CACHE_LEN=4096 grim-cli run \
      models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
      --prompt-file /tmp/lane_m_ctx/ctx_2000.txt \
      --raw --max-tokens 64 --temperature 0 --repeat-penalty 1.0 --seed 42

Result: **29.76 ms/step** (Decode: 29.76 ms/token avg, 63 tokens / 63 steps,
1.00 tok/step — pure eager decode, no speculative), 33.6 tokens/sec,
522.1 GB/s achieved GEMV bandwidth, TTFT 7028 ms (prefill 1915 tokens).
Raw log: /tmp/lane_m_a3.err.

Provenance: commit 69426ef78 (HEAD, "fix(attention): align residual epilogue
to raw-mass wire convention"); arm GRIM_MTP=off (plain decode, MTP disabled);
model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (part 1 sha256
6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033); ctx 1915
prompt tokens; KV cap GRIM_KV_CACHE_LEN=4096 (explicit env, K8V4 arena,
56 MB/card as banner-confirmed); GPU0 (gfx1200) UUID
c7007550-0000-1000-8035-b78dad778a9e + GPU1 (gfx1201, model split 32/32) —
production path uses both cards.

Caveats for F0 comparison: model split 32+32 across both cards (not
GPU0-only); MTP-off forces 1.00 tok/step — the MTP-on default arm was
measured in the same session during the A1 smoke (2.25 tok/step, 47.4
ms/token, 21.1 tok/s at ctx 7) but is NOT the A3 baseline; A3 is the
resident-only reference the ladder's F0/F1 rungs compare against.

This 29.76 ms/step feeds the A2 threshold defaults above (815 MB host-arm,
60 MB peer-direct, 167 MB peer-staged miss thresholds).

## Correctness (Lane H, C3 outcome gate)

Host-only CPU gates over `grim-memory` / `grim-kvquant`; run via
`cargo test -p grim-memory --test had_a_kv` (10 tests, all green at this
commit). No GPU. Provenance: Lane H fix commits on top of
`77a92ec2c` (scheduler promote actions) / `d3fa9a7bb` (this file's A1-A3).

- Tail boundaries (`tail_boundaries_17_32_33_48`): n = 17, 32, 33, 48 —
  resident + boxed token counts sum to n, no-resident-error certified step
  matches the f64 exact oracle (<= 1e-5 rel per dim), cold tail boxes carry
  exactly the remainder tokens and stay inside a finite certificate.
- Determinism (`certified_step_is_byte_identical_on_repeat_calls`): repeated
  certified steps are byte-identical (f32 LE bytes compared) and plan hashes
  match.
- Certificate-vs-naive-drop (`certified_step_wired_to_plan_and_beats_naive_drop`,
  `outcome_gate_margin_on_dense_fixture`): on the dense fixture (cold tail
  blocks carry the largest logits), zero-drop error beats naive cold-drop with
  a >= 2x margin, and the actual error sits inside the shipped certificate
  `min(E_lin, E_sn)` — assert fires "actual error {err} exceeds certificate
  {bound}" / "margin gate: certified {err} vs naive {naive}" on violation.
- Mutation proof (`mutation_breaks_enclosure_loudly` in grim-kvquant): shrinking
  either outward scale 1000x post-pack trips the invariant checker with
  `MomentError::BoundsViolation` ("moment box: certified enclosure violated");
  `from_bytes` rejects zero-token records (would certify bound = 0 silently)
  and corrupt magic/length/truncation fail loud (`DimMismatch`).
- All-cold steps (`all_cold_step_merges_identity_and_matches_box_only_oracle`,
  `all_cold_step_merges_empty_exact_partial_as_identity`): 0 exact tokens + N
  boxes merges the empty resident partial as the plan §4 identity; output
  equals the box-only oracle exactly and the certificate stays finite and
  positive. Naive cold-drop of everything returns the zero output.
- Non-identity page mapping
  (`certification_survives_non_identity_logical_to_physical`): after
  truncate + pool re-alloc the table is `[0,4,5,3,2,1]`; token counts keyed by
  logical position certify the correct 48 boxed tokens (physical-id indexing
  reads the wrong slot and fails the `boxed_tokens == 48` gate), and the
  certified output still beats naive drop inside the certificate.

## Lane G (fix round: B2 capture gate, D2D-primary peer hops, arena bridge, D2 driver)

- B2 capture gate (`capture_gate_zero_output_replay_is_nonempty_and_deterministic` in
  `device/attention/extend_attention.rs`): the plan clause is "verify captured work is non-empty
  (zero output, replay once) via the host-mocked peer". Real `hipGraph` capture/replay CANNOT be
  exercised host-mocked (graph capture requires a live device context), so this gate covers:
  (a) the captured merge WORK-ITEM LIST is non-empty and deterministic across captures
  (`capture_peer_merge_work_items`: kernel names, grids, blocks, arg words), empty work is refused;
  (b) replay into a ZEROED output through the host f64 merge mirror is non-empty, correct vs Lane
  H's f64 oracle (out <= 1e-6 rel, lse <= 1e-5), and bitwise-identical across replays.
  NOT covered here (deferred to the Phase F ladder, rung F2): real hipGraph capture, stream-level
  replay determinism on device, and live D2D partial bytes.
- D2D-primary default: all three boundary hops in `merge_peer_partial_decode` now go through
  `peer_hop_boundary` (device/attention/peer_arena_bridge.rs): direct `hipMemcpyPeerAsync` D2D by
  default; host bounce only under `GRIM_TIERED_KV_PEER_HOST_BOUNCE=1`. NOTE for follow-up:
  `peer_access::copy_boundary_ordered`'s own default remains `force_host_bounce = true` for its
  other callers, and its `BOUNDARY_PINNED` staging buffer is process-global rather than keyed by
  (ordinal, stream) — keying it is a peer_access.rs follow-up; Lane G's peer hot path no longer
  touches it except in the explicit bounce fallback.
- Arena bridge: `peer_kv_storage_view` builds a non-owning RocmStorage view from a COMMITTED peer
  slot's (device_ptr, ordinal, byte_size); uncommitted receipts are a hard error
  (CommitSlotState must precede use). The `dyn PeerKvArena` adapter is cfg(test) until
  grim-kvtransport becomes a real backend dependency.
- D2 driver: `tiered_step.rs` `run_tiered_attention_step` — resident partial, fixed (tier, index)
  page-in work emission, fixed-order LSE merge, certified residual epilogue for cold groups.
  `TieredStepPlan` locally mirrors grim-scheduler's `TieredAttentionPlan` (scheduler is NOT a
  backend dependency by lane rule; field mapping documented in the module).
- P2 cleanups: `pack_peer_partial` returns Result; side stream cached per (ordinal, consumer
  stream); peer-partial per-call temporaries pooled per device ordinal; mutation gate simplified
  to the out-bits comparison. The scythe lane's test-name note (test is `#[ignore]`, not failing)
  is acknowledged — no code change.
- Wire-convention alignment (grim-kvquant 58e27cf27 follow-up): the certified
  residual epilogue now consumes the virtual partial in the mass-aware
  encoding — wire `(m = 0, l = Z_p RAW MASS)`, total mass `Z = l·exp(m)`,
  `log_z() = m + ln(l)` unconditionally. Host mirror
  `merge_residual_epilogue_f64` computes the virtual weight as
  `w = Z_p * exp(-m_max)` (one exp of the negative exponent, then a multiply —
  the bitwise E2 gate requires the multiplication form). GPU kernel
  `grim_merge_attn_states_residual` mirrors it (`w2 = l * expf(-max)`); the
  empty-virtual sentinel is `l == 0`, with the legacy log-scale sentinels
  (`-inf` / `-1e20` / `<= -1e19`) still accepted as "no residual" for
  backward host compatibility (documented in the kernel source). Mutation
  probe adapted: the probe now corrupts the raw mass slot `l` directly
  (sign flip) and the bitwise gate still detects it.

## Lane W (production wire)

Append-only. Lane W wired the production decode path; all validation here is
host-mocked (NO GPU work — the ladder owns the GPU).

> HISTORICAL: the revision-1 description below (host f64 resident partial,
> `run_tiered_attention_step` / `TieredStepPlan`) is SUPERSEDED by
> `### Lane W revision 2` further down — the on-path now runs all attention
> math on card (chunk kernel + GPU merge). Read revision 2 as current.

### Call site (file:line at commit time)

- `crates/grim-models/transformer/src/qwen4exp_flash_next.rs`,
  `qsa_device_gather_attention_arena` (gate inserted at the top of the
  function, before the `k_k8`/`v_v4` let-else) and
  `qsa_device_gather_attention` (gate after the empty-selection check).
  These are the seq_len==1 decode attention entries for the Qwen4-35B-A3B
  bench (`grim-cli run models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-*.gguf`):
  QSA is default-ON (`GRIM_QWEN38_QSA`), device gather default-ON
  (`GRIM_QSA_DEVICE_GATHER`), so decode enters through the arena variant
  (K8V4 quantized gather via `launch_kv_gather_k8v4`).
- Per-model variant: the Qwen38FlashNext (`qwen4exp`) decode path ONLY.
  Prefill, the dense non-QSA decode fallback (`dev.qkv_attention` over the
  full arena), decode_graph.rs patterns for other architectures: untouched.

### On/off semantics

- `GRIM_TIERED_KV` unset/`0`: the gates return immediately and the legacy
  code runs byte-for-byte unchanged (F0 bitwise gate; the off-path functions
  contain zero modified statements — the wire is a pure early-return arm).
  The gate is read PER CALL (no OnceLock) in `tiered_qsa::tiered_kv_enabled`.
- `GRIM_TIERED_KV=1` (`true`/`on`/`yes` accepted): decode routes through
  `crates/grim-models/transformer/src/tiered_qsa.rs`:
  `tiered_device_gather_attention` → `tiered_gather_attention`, which
  1. runs the demote trigger (below),
  2. builds the tier plan with grim-scheduler's `plan_tiered_attention_step`
     over the selected 16-token blocks (converted field-for-field to the
     backend `TieredStepPlan`),
  3. gathers resident tokens through the SAME device kernel the off path
     uses (`launch_kv_gather_k8v4` / `launch_kv_gather_f32`) and reads the
     gathered rows to host,
  4. computes per-head f64 oracle partials (`exact_attention`) for the
     resident group and for every retrieved miss block,
  5. folds everything through Lane G's `run_tiered_attention_step` (fixed
     `(tier, index)` order, await-then-attend — no overlap, no codec:
     certified cold groups are the F4 arm and pass empty).
  Output is uploaded back as a `[1, heads*head_dim]` f32 tensor; errors
  propagate into the caller's existing `[qsa-d2d] FAILOVER` host path.

### Demote trigger

Per-process `TieredKvState` (spill manager + grim-scheduler stub
`KvBudgetLedger`; budgets from `GRIM_TIERED_KV_HOT_BLOCKS` /
`GRIM_TIERED_KV_PEER_BLOCKS`, default `KvVramBudget::fallback()` = 4096/4096
blocks of 16 tokens). Each tiered decode step feeds the ledger the still-hot
blocks covered by the QSA selection and executes `TierAction::Demote` against
the spill manager: peer first, falling back to pinned host RAM when no peer
arena is attached (pre-F2), else NVMe escalation. The wire consumes ONLY
Demote actions; Promote actions are deliberately ignored (a ledger
readmission without a physical arena write-back would silently diverge from
the hardware — demoted blocks are attended via per-step retrieve instead,
which is exactly F1's blocking retrieve semantics). Authoritative residency
is `spill.get_tier`.

DEMOTE COPY PATH: peer demotion goes through kvtransport's `demote_to_peer`,
whose byte path serializes on the HOST and hands the payload to the peer
arena — the HOST-STAGED path (Lane M: 5.6 GB/s staged vs 2.0 GB/s direct).
Deliberate choice per Lane M thresholds (60 MB peer-direct vs 167 MB
peer-staged) until B2 re-measures with MoE traffic live.

### Tests (host-mocked, `cargo test -p grim-models-transformer --lib tiered`)

4 tests, all green:
- `on_path_mixed_residency_equals_f64_oracle`: hot + HostRam + NvMe blocks
  in one selection through `tiered_gather_attention` (the real call-site
  seam's core, over the real merge driver) equals per-head
  `merge_attention_partials` (f64 fold exact to 1e-9 lse; f32 upload to
  1e-6 relative — the only lossy step is the f32 upload).
- `demote_trigger_fires_and_demoted_blocks_are_not_regathered`: budget
  pressure demotes ledger victims (host fallback), demoted blocks are never
  gathered through the resident path afterwards, oracle still matches.
- `gate_is_read_per_call`: `GRIM_TIERED_KV` consulted per call (unset/`1`/`0`).
- `block_mapping_matches_qsa_granularity`: 16-token tier blocks = QSA's
  indexer block size.

Off-path: grim-models-transformer lib tests pass unchanged (465 passed; 2
pre-existing `inkling2_loop` GPU-bank-upload failures are environment-
dependent, unrelated to this lane). grim-memory lib tests: 93 passed.

### Cargo surface

NO new deps. grim-memory `lib.rs` gained additive re-exports (kvtransport
`CacheTier`/`SharedSpillManager`/`BlockId`, scheduler plan/ledger types,
kvquant moment_box oracle) so grim-models-transformer needs no new direct
workspace dependencies.

### STOPPED items / notes for the ladder

- No user-dirty file was touched: attention_ops.rs and all backend files
  were clean at wire time; the pre-existing dirty set is 7 grim-memory files
  (conversation_checkpoint, elastic_slab, kv_arena, moe_budget, prefix_store,
  radix, semantic_anchor), none of which this lane needed. grim-memory
  lib.rs was CLEAN before the additive re-exports; only Lane W lines are
  staged from it.
- `tiered_step`'s certified residual epilogue and the peer storage view
  (`peer_arena_bridge`) are NOT wired into this seam: F4 attaches certified
  cold groups; F2 attaches a real peer arena (without one, `demote_to_peer`
  errs and the wire falls back to pinned host).
- The F3 overlap machinery (side-stream page-in) is not wired: the
  `page_in` closure in the driver is a no-op here because retrieves are
  await-then-attend.
- F-rung settings: F0 = `GRIM_TIERED_KV` unset (bitwise baseline). F1 =
  `GRIM_TIERED_KV=1` (+ optionally `GRIM_TIERED_KV_PEER_BLOCKS=0` to force
  host/NVMe-only demotion; note the hot budget must also be lowered, e.g.
  `GRIM_TIERED_KV_HOT_BLOCKS=<N>`, or no block ever demotes). F2 = F1 +
  a peer arena attached to the `SharedSpillManager` (requires a small
  attach patch — the lane left `set_peer_arena` call site absent on
  purpose; kvtransport is not a dependency of grim-models-transformer).
  F3 = F2 + overlap (needs the page_in closure wired to
  `enqueue_side_stream_page_in` — currently a no-op). F4 = F3 + certified
  codec (needs `CertifiedColdGroup`s produced from cold blocks — currently
  empty). F5 = F1-F4 all on at target context.

### Lane W revision 2 (owner rule: F1 must isolate ONE mechanism)

The original on-path computed the RESIDENT partial in host f64 (rows D2H,
per-head `exact_attention`) — F1 would have measured "tiered plumbing + CPU
attention". Redesigned (commit `fix(models): resident partial on device path
in tiered wire`): ALL attention math is back on card.

- RESIDENT: gathered through the SAME device kernels as the off path
  (`launch_kv_gather_k8v4` / `launch_kv_gather_f32`), partial computed ON GPU
  by `grim_extend_attention_chunk` (`RocmDevice::launch_extend_attention_chunk`,
  1 query token over the gathered rows [0, n); the same kernel family the
  Lane G peer path launches) — emits the `(out, lse)` partial.
- MISS BLOCKS (HostRam/NvMe retrieve): uploaded into a page-in STAGING
  buffer (`write_host_f32` into fresh device allocs) and attended by the
  SAME chunk kernel on card; tail-block padding is trimmed before upload
  (attend only written tokens).
- FOLD: `RocmDevice::launch_merge_attn_states` (Lane G GPU merge seam),
  fixed `(tier, index)` order, resident = anchor; superseded slots freed.
- The host f64 oracle exists in TESTS ONLY (the `MockEngine` twin of the
  ROCm engine). The mixed-residency test now proves the DEVICE path ran via
  launch counters on the engine seam: exactly 4 chunk-kernel launches
  (1 resident + 3 miss) and 3 merge launches for the fixture, plus the f64
  oracle equality. Production code contains zero host attention math.
- Demotion D2H (victim rows read once for the spill copy) remains
  pressure-only traffic; it is not per-step attention math.
- Driver/engine split: `tiered_gather_attention` (pure orchestration) +
  `TieredEngine` trait; `RocmChunkEngine` is the production impl,
  `MockEngine` the counted test twin. `finish_boxed(anchor)` returns the
  merged anchor slot's device tensor directly (`[1, heads*head_dim]` f32).
- Await-then-attend unchanged (F3 adds overlap); peer arena still unattached
  (F2); certified groups still empty (F4). Off-path gates unchanged
  (early-return, bitwise F0).
- F1 expectation now meaningful: a resident-only step = 1 gather kernel + 1
  chunk kernel vs F0's 1 gather + 1 `qkv_attention` — same-card kernel
  swaps, no D2H, ≈F0 until pressure.
- Tests: 4 tiered tests green (device-path launch-counter proof added);
  transformer lib suite: 465 passed + the same 2 pre-existing
  `inkling2_loop` GPU-bank env failures; grim-backend-rocm compiles clean.

### Lane W revision 3 (pre-ladder review fixes)

- Ban compliance: the 3 `expect("live slot")` in `RocmChunkEngine` (`attend_rows`,
  `merge_into`) are now `Err(Error::Backend(...))`.
- Softcap guard: `tiered_device_gather_attention` returns `Err` when
  `rocm.attn_logit_softcap() != 0.0` — chunk kernel honors no softcap (or
  ALiBi); silent divergence guard if a future model sets it.
- Known acceptable drift: scheduler `KvBudgetLedger` budget-promotion loop
  mutates its internal sets even though the wire consumes only `Demote`.
  Perf-only; `spill.get_tier` is authoritative for residency.

## Lane F (ablation ladder: F0, F1 only)

Append-only. Rungs F0 + F1 run; F2-F4 hooks confirmed absent (no
`set_peer_arena` call site in the transformer/attention seam, no overlap /
`page_in` closure, no `CertifiedColdGroup` production — all F2+ = 0 lines in
`tiered_qsa.rs`).

MEASURED 2026-12-29 ~19:48-20:10 CST. Provenance for EVERY row: commit
`ed3cf5a8e20d6708e4d2dcf55a9ea9aa1ca81454` (HEAD, "fix(models): tiered wire
ban + softcap guards"); binary `target/release/grim-cli` rebuilt from HEAD
(`cargo build --release --bin grim-cli`, exit 0); model
`models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (sha256
`6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`); GRIM_MTP=off;
K8V4 arena, split 32/32 (both cards); `--raw --max-tokens 64 --temperature 0
--repeat-penalty 1.0 --seed 42`; each run a single
`flock /tmp/grim-gpu.lock timeout 300 ...`, amd-smi verified healthy before
and after; 1.00 tok/step eager decode everywhere. Banner `kv.capacity` 4096
(56 MB/card) at ctx 1915, 8192 (112 MB/card) at ctx 7658.

| rung | ctx (tok) | env | ms/step | tok/s | TTFT ms | out vs F0 |
|---|---|---|---|---|---|---|
| A3 (reference, prior) | 1915 | MTP=off KV=4096 | 29.76 | 33.6 | 7028 | — |
| F0 | 1915 | `GRIM_TIERED_KV=off` KV=4096 | 30.55 | 32.7 | 7275.07 | baseline (== A3 text) |
| F1 | 1915 | `=1` HOT=24 PEER=0 KV=4096 | 29.95 | 33.4 | 6995.63 | IDENTICAL |
| F0 @8k | 7658 | tiered off, KV=8192 | 966.30 | 1.0 | 25148.14 | control |
| F1 @8k | 7658 | `=1` HOT=32 PEER=0, KV=8192 | 964.50 | 1.0 | 25177.59 | IDENTICAL |
| F0 host-sel | 7658 | tiered off + `GRIM_QSA_DEVICE_SELECT=0` | 53.07 | 18.8 | 25136.66 | control |
| F1 host-sel | 7658 | `=1` HOT=32 PEER=0 + DEVICE_SELECT=0 | 299.16 | 3.3 | 25214.26 | DIFFERS |
| F1 host-sel nodemote | 7658 | `=1` HOT=4096 PEER=0 + DEVICE_SELECT=0 | 75.37 | 13.3 | 25102.76 | DIFFERS |

Findings:
- F0 inert: response text byte-identical to the A3 log (`/tmp/lane_m_a3.out` ==
  `/tmp/lane_f_f0.out`); 30.55 vs 29.76 ms/step = +2.65% (single-run noise).
- F1 at the A3 invocation never reaches the tiered wire. QSA `qsa_direct_dense`
  fast path (`kv_len/4 <= indexer_top_k/4 = 512`, ctx 1915 -> 478) skips
  indexer/selection entirely -> dense `qkv_attention`; no tiered scratch dir
  (`/tmp/grim_tiered_kv_<pid>_8192`) appeared, so TieredKvState::new never ran.
  Output identical to F0 by construction. Demote evidence: NO.
- ctx 7658, default flags (GRIM_QSA_DEVICE_SELECT ON): same result — the
  device-select path calls `launch_ghost_raven_qsa_gather_attend_k8v4_devidx`
  directly and BYPASSES the gated `qsa_device_gather_attention_arena`. Gate
  unreachable on default flags at any ctx. Demote evidence: NO.
- Wire only reachable with `GRIM_QSA_DEVICE_SELECT=0` (host selection path):
  spill scratch dir created, step cost 299.16 vs 53.07 ms/step (+246.1 ms,
  x5.64). Demote cost isolated: HOT=32 299.16 vs HOT=4096 75.37 ms/step
  (+223.8 ms/step) -> demote trigger FIRED on the pressure arm. Demote
  evidence: YES (host-select arm only).
- QUALITY GATE: FAIL on the only reachable arm. F1 host-sel response diverges
  from F0 host-sel from the first generated line (F0-host: "## Summary: The
  code is a Python function..."; F1-host: "## File:
  src/main/java/.../OrderRepository.java"). Divergence also present with
  demotion disabled (HOT=4096 vs F0-host) -> cause is the tiered wire itself
  (block-granular selection/attention, not the retrieve path). Briefed arms
  (ctx 1915) are byte-identical -> gate passes vacuously (wire inert).
- Raw logs: /tmp/lane_f_f0.err, /tmp/lane_f_f1.err, /tmp/lane_f_f0_8k.err,
  /tmp/lane_f_f1_8k.err, /tmp/lane_f_f0_host.err, /tmp/lane_f_f1_host.err,
  /tmp/lane_f_f1_host_nodemote.err.
- For the ladder owner: F1 as briefed is a no-op rung; the wire needs
  `GRIM_QSA_DEVICE_SELECT=0` (or a gate wired into the device-select path) to
  be exercised at all.

### Lane F findings -> fixes (commit f866f84d2)

- Reachability: gate now forces the host-selection path when `GRIM_TIERED_KV=1`
  (`qsa_direct_dense` and `qsa_device_select_path` skip when tiered on), so
  `qsa_device_gather_attention_arena`'s tiered arm is reached on default
  flags at any ctx.
- Token set: miss blocks now attend only the SELECTED tokens inside the
  retrieved block (`tiered_gather_attention` slices rows by `sorted_sel`);
  previously the whole block was attended -> token-set mismatch vs off-path.
- No-demote divergence: same token set; chunk kernel vs `qkv_attention`
  numeric difference only (expected fp drift). Re-run F1 to confirm.

### F1 re-run after wire fixes (commits f866f84d2, 7a2331b1f)

- F0 (tiered off, default flags, ctx 1915): 29.61 ms/step, 33.8 tok/s.
- F1 (tiered on, default flags, HOT=24 PEER=0, ctx 1915): 39.56 ms/step,
  25.3 tok/s (+34% vs F0 hold). Output BYTE-IDENTICAL to F0.
- Graph: forcing the host-selection path made HIP graph capture illegal
  (`qsa host selection readback is not permitted inside HIP graph capture`,
  output corrupted); `qwen4_decode_graph_enabled()` now false while tiered on
  -> eager only. With that, output correct and no capture failures.
- Demote trigger: fires at HOT=24 (scratch dir created); await-then-attend
  cost is the +10 ms/step. F2-F4 (peer arena / overlap / codec) unwired.

### F2-F4 rungs (commits 8840c2018, 0fa22b711, 438cea0e8, 47af3785c)

| rung | env | ms/step | out vs F0 |
|---|---|---|---|
| F0 | `GRIM_TIERED_KV=0` | 29.61 | baseline |
| F1 | `=1` HOT=24 PEER=0 | 39.56 | SAME |
| F2 | `=1` HOT=24 PEER=24 | 39.53 | SAME |
| F3 | `=1` HOT=24 PEER=24 OVERLAP=1 | 41.34 | SAME |
| F3 (uncached ring, first run) | same | 72.64 | SAME |

- F2: real ROCm peer arena attached (tiered_state, peer ordinal 1); demote
  routes to peer VRAM. Output byte-identical.
- F3: side-stream page-in via cached PinnedStagingRing + enqueue_side_stream_page_in.
  First run allocated a pinned ring per miss -> 72.64 ms/step; caching by
  (ordinal, stream, slot_bytes) -> 41.34 ms/step. Overlap does NOT beat F2
  await-then-attend at this scale (miss volume small); the gate is
  `GRIM_TIERED_KV_OVERLAP=1`, default off.
- F4: Cold target -> cold_codec encode -> demote_packed + demote_packed_to_nvme
  (`GRIM_TIERED_KV_CODEC=1`); retrieve decodes packed blobs. Host-tested only;
  GPU cold path not exercised (needs peer+cool saturation).

### Levers 1-5 (commit e1a3053f0, fd7dde636)

| arm | env | ms/step | out vs F0 |
|---|---|---|---|
| F0 | tiered off | 29.56 | baseline |
| F1 pressure | `=1` HOT=24 PEER=0 | 31.79 | SAME |
| F1 no-pressure | `=1` HOT=4096 PEER=0 | 29.51 | SAME |

- Before levers: F1 pressure 39.56 (+34%). After: 31.79 (+7.5%).
- Lever 1+2: gate routed only when pressure (hot budget exceeded or block
  non-hot); dense/device-select fast paths run untouched otherwise.
- Lever 3: per-step launches collapsed to resident chunk + one combined miss
  chunk + one merge.
- Lever 4: partial-slot buffers pooled across steps keyed (ordinal, dim, heads).
- Lever 5: demotion D2H batched into one gather for all victims.
- Graph: decode graph now off only when gate on AND pressure predicted from
  GRIM_KV_CACHE_LEN/GRIM_CONTEXT vs hot budget (a step-1 capture would
  otherwise capture the non-tiered path and hide the wire).

### Levers 6-7 (commit 89a275dec)

| arm | env | ms/step | out vs F0 |
|---|---|---|---|
| F1 pressure | HOT=24 | 31.75 | SAME |
| F1 pressure + overlap | HOT=24 OVERLAP=1 | 31.82 | SAME |

- Lever 6: overlap now threshold-gated (backend `overlap_worthwhile`, env
  GRIM_TIERED_KV_OVERLAP_MIN_MISS_BLOCKS default 4 blocks) — with the
  combined miss group the threshold decides per step; no measurable change
  at this ctx (miss volume small).
- Lever 7: driver does one `get_tier` pass per selected block (hot map +
  reused binary-search lookup for resident tokens); the scheduler
  `kv_plan_tiered_attention_step` plan + FNV hash is no longer called on the
  hot path. No measurable delta (host work was already sub-ms here).
- Net: levers 1-5 gave 39.56 -> 31.79 (+7.5% over F0); 6-7 are neutral at
  this geometry.
