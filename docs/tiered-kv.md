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
