# MoE placement baseline - Inkling-2-Mini, 2-card vs 1-card (2026-12-19)

Decode baseline for the expert-aware MoE placement plan, with the heat/coverage
artifacts that feed it. Both configs are the same checkpoint, prompt and build;
the only difference is where the routed experts live.

## Provenance

- Repo: worktree `/tmp/lane-A`, branch `lane/A-measurement`. Base: `main`
  (`30ea32584`) plus `1ed2d6bac` ("perf(moe): usage-weighted expert tier planning
  and VRAM ledger") cherry-picked, because the `HeatProfile` v1 loader this lane
  must reuse exists only on that commit (it is not on `main` in this checkout).
- GPUs (checked with `amd-smi` before every run; all runs serialized with
  `flock /tmp/grim-gpu.lock`):
  - GPU 0: AMD Radeon RX 9070 XT, gfx1201, 64 CU, 16304 MB VRAM.
  - GPU 1: AMD Radeon RX 9060 XT, gfx1200, 32 CU, 16304 MB VRAM.
- Model: `models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim` - 24 layers, 128 routed
  experts, top-8, loop core layers 6..18 with 3 passes.
- Build: `--release` from this worktree, `CARGO_TARGET_DIR=/drive/bigfast/grim/target`.
- Date: 2026-12-19.

## Method

Per repeat, one process loads the model and decodes 64 tokens greedily from the
token-id prompt `1,2,3,4` (no tokenizer dependency):

```sh
flock /tmp/grim-gpu.lock env GRIM_MTP=off \
  grim-cli bench --mode decode --model .../Inkling-2-Mini-GSQ-RCO.grim \
  --tokens 64 --prompt "1,2,3,4" --output bench-<cfg>-<run>.json \
  --save-heat heat-<cfg>-<run>.json
```

- 2-card = default placement: GPU 1 auto-enrolled, 30% of expert slots on GPU 0,
  the rest on GPU 1.
- 1-card = `GRIM_MOE_SECONDARY_GPU=off`: every expert is meant to go on GPU 0
  (13484 MiB free on GPU 0 before upload, no OOM), but the per-layer quota cap
  leaves part of the bank in pinned host RAM - see Results.
- 3 repeats per config. `step_ms_p50/p95` are the per-decode-step percentiles of
  the report; `tok/s` is the report's `decode_tok_s`.

## Results

| config | run | decode tok/s | step p50 (ms) | step p95 (ms) | ttft (ms) | output sha256 |
|---|---|---|---|---|---|---|
| 2-card | 1 | 29.33 | 33.783 | 35.790 | 133.5 | cfff01d6c750 |
| 2-card | 2 | 29.32 | 33.802 | 35.789 | 159.4 | cfff01d6c750 |
| 2-card | 3 | 29.36 | 33.742 | 35.835 | 134.0 | cfff01d6c750 |
| 1-card | 1-3 | WITHDRAWN | - | - | - | - |

Median of the three 2-card repeats:

| config | tok/s | step p50 (ms) | step p95 (ms) |
|---|---|---|---|
| 2-card (auto) | 29.33 | 33.78 | 35.79 |

### The 1-card row is WITHDRAWN

The 1-card runs recorded here (42.78 / 42.71 / 42.83 tok/s, step p50 23.30 ms)
predate C1's host-expert coverage guard (`db37a5763`). Without that guard the
grouped MoE kernel early-returns on an expert slot missing from both GPU banks,
so host-resident experts were silently dropped from the sum: the run was both
wrong and fast. With the guard in place the same config measures **1.651 tok/s**
(step p50 604.06 ms), not 42.78, because every routed pick to a host-spilled
expert is a host round trip (`docs/benchmarks/ab-moe-placement-2026-12-19.md:38-57`).
The 1-card rows and the "+45.8%" delta must not be cited.

## Observations

- The 1-card comparison is withdrawn (above). Whether Inkling-2-Mini "fits one
  card" is still unproven: with `GRIM_MOE_SECONDARY_GPU=off` the per-layer quota
  cap leaves 2.9 GB of experts in pinned host RAM even though GPU 0 has free
  VRAM (`ab-moe-placement-2026-12-19.md:51-57`). O1 remains a hypothesis until
  the quota cap is fixed (Lane G) and a guarded 1-card run is repeated.
- Token hashes are stable within a config but differ between configs
  (`cfff...` vs `17ed...`): placement changes accumulation order across
  kernels/devices. Any parity gate must compare within a placement config (or
  allow a documented numeric tolerance), not across configs.
- Heat artifact (`--save-heat`): the v1 JSON is produced and reads back through
  `heat-report`. The per-expert usage counter is still only fed by the
  host-dispatch `moe()` path, not `moe_gpu`, so a decode bench records
  `picks=0` and the report now says `NO-DATA` (never `FLAT`: zero picks is
  absence of evidence, not even usage). The device-side routing record is
  separate: `GRIM_INKLING2_ROUTE_HIST=1` at load enables C3's per-device
  histogram, and `bench --save-heat` writes it next to the profile
  (`<name>.hist.txt`) through `Inkling2Loop::read_route_hist`. The decode bench
  also prints the `p2p_counters()` calls/bytes/syncs delta for the run.

## Artifacts

- Raw reports and logs: `/tmp/lane-a-check/bench-{2card,1card}-{1,2,3}.json` and
  matching `.log` files; heat profiles `heat-{2card,1card}-{1,2,3}.json`.
- Synthetic-profile verdict check (A1): a 2-layer/8-expert profile with counts
  `[100,50,20,10,5,5,3,2]` and a flat layer reports mean top-20% = 0.510, mean
  Gini = 0.311, verdict `SKEWED`; the unit tests pin SKEWED/MODERATE/FLAT.
