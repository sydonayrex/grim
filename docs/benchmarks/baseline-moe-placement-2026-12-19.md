# MoE placement baseline - Inkling-2-Mini, 2-card vs 1-card (2026-12-19)

Decode baseline for the expert-aware MoE placement plan, with the heat/coverage
artifacts that feed it. Both configs are the same checkpoint, prompt and build;
the only difference is where the routed experts live.

## Provenance

- Repo: worktree `/tmp/lane-A`, branch `lane/A-measurement`. Base: `main`
  (`30ea32584`) plus `97ab9f57c` ("perf(moe): usage-weighted expert tier planning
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
- 1-card = `GRIM_MOE_SECONDARY_GPU=off`: every expert on GPU 0 (loadable - 13484
  MiB free on GPU 0 before upload, no OOM).
- 3 repeats per config. `step_ms_p50/p95` are the per-decode-step percentiles of
  the report; `tok/s` is the report's `decode_tok_s`.

## Results

| config | run | decode tok/s | step p50 (ms) | step p95 (ms) | ttft (ms) | output sha256 |
|---|---|---|---|---|---|---|
| 2-card | 1 | 29.33 | 33.783 | 35.790 | 133.5 | cfff01d6c750 |
| 2-card | 2 | 29.32 | 33.802 | 35.789 | 159.4 | cfff01d6c750 |
| 2-card | 3 | 29.36 | 33.742 | 35.835 | 134.0 | cfff01d6c750 |
| 1-card | 1 | 42.78 | 23.295 | 23.555 | 87.1 | 17ed5e0dcbae |
| 1-card | 2 | 42.71 | 23.306 | 23.576 | 87.1 | 17ed5e0dcbae |
| 1-card | 3 | 42.83 | 23.256 | 23.530 | 86.6 | 17ed5e0dcbae |

Median of the three repeats:

| config | tok/s | step p50 (ms) | step p95 (ms) |
|---|---|---|---|
| 2-card (auto) | 29.33 | 33.78 | 35.79 |
| 1-card | 42.78 | 23.30 | 23.55 |

1-card is **+45.8% tok/s** over 2-card on this checkpoint. Run-to-run spread is
under 0.5% within a config, so the delta is far outside noise.

## Observations

- Two cards are slower than one here: every expert on the secondary card costs a
  peer transfer per routed pick, and GPU 1 is the smaller gfx1200 part (32 CU).
  Inkling-2-Mini fits in one 16 GB card, so the 2-card auto-placement is a
  pessimization for this model - exactly what the usage-weighted plan is meant to
  avoid.
- Token hashes are stable within a config but differ between configs
  (`cfff...` vs `17ed...`): placement changes accumulation order across
  kernels/devices. Any parity gate must compare within a placement config (or
  allow a documented numeric tolerance), not across configs.
- Heat artifact (`--save-heat`): the v1 JSON is produced and reads back through
  `heat-report`, but on the grouped GPU path the per-expert usage counter is not
  fed - `TieredExpertPlacement::record_hit_and_maybe_promote` is only called from
  the host-dispatch `moe()` path, not from `moe_gpu`. A decode bench therefore
  records `picks=0` (verdict FLAT, all 128 experts never-selected per layer).
  `TODO(lane-C)`: record picks in `moe_gpu` so this artifact carries real
  routing. The `p2p_counters()` accessor is also absent from this worktree; its
  print is a `TODO` in `bench.rs`.
- The routing-histogram hook (`GRIM_MOE_HISTOGRAM_OUT`, A2 input format) writes
  the profile's counts whenever a Lane C histogram path is set; with an empty
  profile the histogram is all zeros.

## Artifacts

- Raw reports and logs: `/tmp/lane-a-check/bench-{2card,1card}-{1,2,3}.json` and
  matching `.log` files; heat profiles `heat-{2card,1card}-{1,2,3}.json`.
- Synthetic-profile verdict check (A1): a 2-layer/8-expert profile with counts
  `[100,50,20,10,5,5,3,2]` and a flat layer reports mean top-20% = 0.510, mean
  Gini = 0.311, verdict `SKEWED`; the unit tests pin SKEWED/MODERATE/FLAT.
