# MoE placement A/B validation - integrated tree (2026-12-19)

Lane D validation of `integ/moe-placement` (Lanes A/B/C merged) with real GPU
measurements. Numbers below are from this worktree only; anything that could
not be run is marked NOT MEASURED, never PASS.

## Provenance

- Repo: worktree `/tmp/lane-D`, branch `lane/D-validation` at
  `5d6a3ff01ebe5b91a6a13a7e16634459e8d71596`, created from
  `integ/moe-placement`.
- Binary: `/drive/bigfast/grim/target/release/grim-cli`, sha256
  `1b394a9931f40e53b7a451713c1272a8f22286c06d01a29232d61b5b85cbc4c8`,
  built `--release` from this worktree with
  `CARGO_TARGET_DIR=/drive/bigfast/grim/target`.
- GPUs (checked with `amd-smi` before every run; all GPU work serialized with
  `flock /tmp/grim-gpu.lock`):
  - GPU 0: AMD Radeon RX 9070 XT, gfx1201, 64 CU, 16304 MB VRAM.
  - GPU 1: AMD Radeon RX 9060 XT, gfx1200, 32 CU, 16304 MB VRAM.
- ROCm: `/opt/rocm/.info/version` = 10.2.0.
- Date: 2026-12-19.

## 1. Placement A/B: 2-card default vs 1-card (6 paired, alternating runs)

Harness: `scripts/moe_placement_ab.sh 6` (this lane). Each pair runs both arms
back to back; the order flips every pair (A B, B A, ...). One process per run:

```sh
flock /tmp/grim-gpu.lock env GRIM_MTP=off [GRIM_MOE_SECONDARY_GPU=off] \
  grim-cli bench --mode decode \
    --model /drive/bigfast/grim/models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim \
    --tokens 64 --prompt "The capital of France is" --output bench-<arm>-<pair>.json
```

Arms: `2card` = default (GPU 1 auto-enrolled, 30% of slots on GPU 0);
`1card` = `GRIM_MOE_SECONDARY_GPU=off`.

| arm | n | decode tok/s median (min-max) | step p50 ms median (min-max) | ttft ms median | output sha256 |
|---|---|---|---|---|---|
| 2card | 6 | 31.648 (31.627-31.668) | 31.450 (31.427-31.509) | 154.1 | efa998b3a683226a |
| 1card | 6 | 1.651 (1.648-1.655) | 604.058 (602.744-608.731) | 2965.0 | ca54f10a29594509 |

- Paired tok/s ratios (1card/2card) per pair: 0.052, 0.052, 0.052, 0.052,
  0.052, 0.052 - the arms do not overlap.
- 1-card vs 2-card: **-94.8% tok/s, +1820.7% step p50**. Within-arm spread is
  <0.2% (2-card) and <1% (1-card), so the delta is far outside noise.
- Prior single measurements (Lane A baseline doc): 2-card 29.33, 1-card 42.78
  tok/s. **2-card: confirmed in direction, now 31.648 (+7.9%, different tree
  and prompt). 1-card: REFUTED - 1.651 tok/s here, 25.9x slower, not 1.46x
  faster.**
- Why 1-card regresses here: with `GRIM_MOE_SECONDARY_GPU=off` the expert bank
  no longer fits on GPU 0. The 1-card load log shows
  `layer 23: expert bank upload FAILED - 0/128 experts banked, 128
  host-resident`, final ledger `8695185408 bytes gpu0 resident` +
  `2898395136 bytes host pinned (not VRAM)` out of 11593580544 total expert
  bytes. The 2-card arm banks across both cards. The host-spilled experts make
  every routed pick to them a host round trip (p50 604 ms vs 31.45 ms).
- Token hashes differ between arms (placement changes accumulation order), so
  cross-arm output hashes must not be used as a parity gate.

### 1b. Exact-skip A/B (I1a input)

Same harness, arms `skip` = default (`GRIM_INKLING2_PEER_SKIP` on) and
`legacy` = `GRIM_INKLING2_PEER_SKIP=0`, 6 pairs, same model/prompt/tokens:

```sh
OUT=/tmp/lane-d-skip ARM_A_NAME=skip ARM_A_ENVS="" \
  ARM_B_NAME=legacy ARM_B_ENVS="GRIM_INKLING2_PEER_SKIP=0" \
  scripts/moe_placement_ab.sh 6
```

| arm | n | decode tok/s median (min-max) | step p50 ms median (min-max) | output sha256 |
|---|---|---|---|---|
| skip | 6 | 31.646 (31.605-31.698) | 31.451 (31.374-31.511) | efa998b3a683226a |
| legacy | 6 | 31.656 (31.592-31.695) | 31.452 (31.408-31.489) | efa998b3a683226a |

- legacy vs skip: **tok/s +0.0%, step p50 +0.0%**; paired p50 ratios
  0.999, 1.000, 1.004, 1.000, 1.000, 0.997. The two arms are indistinguishable
  and the output hashes are identical (the skip is exact).
- Caveat (at the time of this record): `bench` did not print `p2p_counters()`, so
  this A/B could not show whether the self-peer block is exercised at all in this
  model/placement - it may be vacuous. The C2 gate is the only counter source.
  Follow-up: `bench` now prints the per-run calls/bytes/syncs delta (lane F),
  so a rerun can read the block count from the CLI.

## 2. MTP parity soak, Qwen3.5-27B (25 runs vs /tmp/ref_soak25.jsonl)

Model `/home/nelson/.grim/models/Qwen3.5-27B-MTP-Q4_K_M.gguf`, reference
`/tmp/ref_soak25.jsonl` (25 runs, 4-prompt corpus, 24 tokens/run - lengths
match the reference file exactly).

```sh
flock /tmp/grim-gpu.lock env GRIM_MTP=on grim-cli parity-soak \
  --model /home/nelson/.grim/models/Qwen3.5-27B-MTP-Q4_K_M.gguf \
  --tokens 24 --reference /tmp/ref_soak25.jsonl --out /tmp/lane-d-soak25.jsonl
```

Result: **`runs=25 divergences=6 near_tie=6 hard=0`** - the expected
`divergences=0` is NOT met. All 6 are the same event: prompt 2, token index 21,
pos 38, reference token 645 vs MTP 11, reference top-2 margin 0.0183 (< 0.05,
classified NearTie). Deterministic: the same prompt appears 6 times in the
25-run cycle and flips identically every time.

Classification controls (all one process each, same binary):

| control | command env | result |
|---|---|---|
| MTP on, M=1 rows | `GRIM_MTP=on GRIM_MTP_ROWWISE_BLOCK=1` | `runs=25 divergences=6 near_tie=6 hard=0`, byte-identical divergence set |
| fresh plain reference, f32 KV | `GRIM_MTP=off GRIM_KV_ARENA=f32 --runs 25 --write-reference /tmp/lane-d-ref-f32.jsonl` | `runs=25 divergences=0` (self-summary); 19/25 streams identical to the old reference, the 6 differences are the same near-tie (old ref 645, fresh ref 11) |
| plain vs plain, f32 KV | `GRIM_MTP=off GRIM_KV_ARENA=f32 --reference /tmp/lane-d-ref-f32.jsonl` | `runs=25 divergences=0 near_tie=0 hard=0` - the plain arm is reproducible |
| MTP on vs fresh plain ref, f32 KV | `GRIM_MTP=on GRIM_KV_ARENA=f32 --reference /tmp/lane-d-ref-f32.jsonl` | `runs=25 divergences=6 near_tie=0 hard=6` - the same position flips the other way (ref 11 vs MTP 645, ref margin 0.0653) |
| plain arm on default KV | `GRIM_MTP=off --reference /tmp/ref_soak25.jsonl` | **NOT MEASURED**: `hipModuleLoad(kvq_lloyd) failed: 209` on gfx1200 (see section 5) |

Interpretation: at prompt-2 token 21 the 645/11 choice is a genuine near-tie
(margins 0.018-0.065); the argmax flips with KV format and with the MTP verify
path. 19/25 runs are exact and there is no divergence before that position.
This is the numeric row-variance class, not a state/rollback bug - but the
`divergences=0` parity criterion itself is not satisfied against the recorded
reference.

## 3. Lane C gates re-run on the integrated tree

Release test binary from this worktree,
`grim_models_transformer-f98161330ab06b15`, run with `GRIM_GPU_TEST=1`,
`--test-threads=1 --nocapture`, under `flock`:

```sh
GRIM_GPU_TEST=1 CARGO_TARGET_DIR=/drive/bigfast/grim/target \
  cargo test --release -p grim-models-transformer --lib <test> -- --nocapture --test-threads=1
```

| gate | test | output | verdict |
|---|---|---|---|
| C2 exact skip | `gpu_exact_skip_removes_self_peer_block` | `[c2-gate] skip: calls=0 bytes=0 syncs=0 \| legacy: calls=16 bytes=576 syncs=8`; `[c2-gate] capture: calls=0 bytes=0 syncs=0`; `[c2-gate] replay-vs-eager rel=0.000e0`; `test result: ok. 1 passed` | PASS - 16 cross-device copies and 8 syncs per token eliminated |
| C4 peer rows | `gpu_peer_rows_combine_is_partition_independent` | `[c4-gate] OFF split-vs-ref maxdiff=1.513e-9 \| ON split-vs-ref maxdiff=0.000e0`; `test result: ok. 1 passed` | PASS - bitwise partition independence with the combine ON |
| C1 coverage guard | `gpu_host_tier_grouped_coverage_guard_parity` | `[c1-gate] host-tier grouped guard maxdiff=3.958e-9 fallbacks=7`; `test result: ok. 1 passed` | PASS (guarded form only; the reverted form was not run in the shared tree) |

The C4 test also re-checked the recorded bit pattern against
`/tmp/inkling2/c4_ref_logits.bin` (present) and passed, i.e. the integrated
tree reproduces Lane C's reference logits exactly.

## 4. Lane B atomic layer plan A/B

**NOT MEASURED.** `ExpertTierPlanOptions::layer_atomic` has no environment or
CLI switch: `grep layer_atomic` finds only the field, the planner branch and
the two unit tests in `crates/grim-memory/src/moe_budget.rs`; `from_env()` reads
only `GRIM_MOE_PIN_TOP`. There is no arm to toggle on Inkling.

## Verdicts

Operational definitions used here, since the plan's I-items are only named:

- I1a: exact-skip must give >=3% better step p50 AND >=20% fewer cross-device
  blocks.
- I1b: the peer-rows combine must make the MoE result bitwise independent of
  the expert partition.
- I2: cumulative gain of the integrated placement plan (>=5%).
- I3: pin-top planning (`GRIM_MOE_PIN_TOP`) must improve placement on a real
  routing profile.

| item | verdict | number / reason |
|---|---|---|
| I1a | **NO-GO** | cross-device blocks: 16 calls + 8 syncs -> 0 calls + 0 syncs per token (100% fewer, >=20% met); step p50: 31.451 vs 31.452 ms, **+0.0%** (<3%, not met). The block reduction does not move decode latency in this placement (or the path is not exercised - no CLI counters, see section 5.3) |
| I1b | **GO (same-device partitions); cross-device NOT MEASURED** | ON maxdiff 0.000e0 (bitwise equal across partitions), OFF 1.513e-9; reference logits match. The C4 permutation gate held both banks on GPU 0 (`GRIM_MOE_SECONDARY_GPU=0`), so the PCIe peer leg was not exercised - this GO does not cover a cross-device partition |
| I2 | **NOT MEASURED** | the tier-plan cumulative gain needs a real `GRIM_MOE_HEAT_PROFILE`; the GPU decode path does not record expert picks (`record_hit_and_maybe_promote` is only called from the host-dispatch `moe()`, not `moe_gpu`), so a bench-produced heat profile is all zeros. For context: the only default-on integrated feature with a switch (exact-skip) measures 0.0% cumulative, and 2-card decode is 31.648 vs the earlier 29.33 tok/s baseline (+7.9%, different tree and prompt, not attributable) |
| I3 | **NOT MEASURED** | same reason: `GRIM_MOE_PIN_TOP` is honoured by `plan_expert_tiers`, but with no real routing heat the pinned set is arbitrary |

## 5. Defects / observations (not fixed - outside this lane's file ownership)

1. `hipModuleLoad(kvq_lloyd) failed: 209` (`hipErrorNoBinaryForGpu`) when the
   plain (MTP off) Qwen3.5 path loads `grim_kvq_lloyd_flash_decode` on GPU 1
   (gfx1200). The gfx1201 copy of the same kernel loads fine, the gfx1200
   hsaco's metadata target is `amdgpu12.00-amd-amdhsa-unknown-gfx1200`, and a
   fresh compile (private `GRIM_HSACO_CACHE_DIR`, cache entry removed) gives a
   byte-identical hsaco that still fails. Suspect: `launch_kvq_lloyd_flash_decode_rocm`
   calls `jit_compile_or_cache` (which pins the device only inside that call)
   and then calls `hipModuleLoad`/`hipModuleGetFunction` without a
   `DeviceGuard`, so the module can be loaded against the wrong ambient
   device. Not root-caused. It blocks the plain arm of the Qwen soak on this
   box.
2. 1-card Inkling placement no longer holds the expert bank: 2898395136 bytes
   of 11593580544 spill to pinned host RAM (see section 1).
3. At the time of this record `bench` did not print `p2p_counters()`, so
   cross-device block counts in a real decode run could not be read from the
   CLI; the C2 gate's counters were the only measured source. Fixed in lane F:
   the decode bench prints the per-run calls/bytes/syncs delta.

## Artifacts

- Placement A/B reports/logs: `/tmp/lane-d-ab/bench-{2card,1card}-{1..6}.json`
  and `.log`, plus `provenance.txt`.
- Exact-skip A/B: `/tmp/lane-d-skip/bench-{skip,legacy}-{1..6}.json`.
- Soak: `/tmp/lane-d-soak25.jsonl` (required run), `/tmp/lane-d-soak25-rowwise.jsonl`,
  `/tmp/lane-d-ref-f32.jsonl` (fresh plain f32 reference),
  `/tmp/lane-d-soak25-plain-f32.jsonl`, `/tmp/lane-d-soak25-f32.jsonl`.
- Private hsaco cache used for the fresh-lloyd-compile check: `/tmp/lane-d-hsaco/`.

## Lane M follow-up (2026-12-20): MoE variant evidence

Lane M re-checked the Lane I claim "col8 / expert-run / Q3_K-restructured,
all bitwise-equal, none faster e2e" against the committed tree.

**Now reproducible from code.** The variant kernels were never committed and
their source is unrecoverable (below), so the arms were reconstructed from the
surviving run log (same entries, wave tiling and scheduling) as test-local HIP
source in
`crates/grim-backend-rocm/tests/moe_grouped_gemv_bench.rs`
(`moe_grouped_iq4nl_col8_bitwise`, `moe_grouped_q3k_col8_bitwise`,
`moe_grouped_iq4nl_run_bitwise`), compiled through the same hipRTC path and
gated BITWISE against the production grouped GEMV.

Run log (gfx1201, RX 9070 XT, `GRIM_GPU_TEST=1`, 20 reps/arm after 3 warmups;
shared box - timings move up to 2x run to run, `ndiff` is the gate):

```text
[moe-variant] iq4nl-col8     base=   84.9 us arm=   87.9 us ndiff=0/18432 ids=[0, 1, 2, 3, 4, 5, 6, 7] ipe=0 dup=0
[moe-variant] iq4nl-col8-w2  base=   68.7 us arm=   69.3 us ndiff=0/18432 ids=[0, 1, 2, 3, 4, 5, 6, 7] ipe=1 dup=0
[moe-variant] iq4nl-run      base=   62.2 us arm=   66.1 us ndiff=0/18432 ids=[0, 1, 2, 3, 4, 5, 6, 7] ipe=0 dup=0
[moe-variant] iq4nl-run-dup2 base=   85.7 us arm=   82.8 us ndiff=0/18432 ids=[0, 0, 1, 1, 2, 2, 3, 3] ipe=0 dup=2
[moe-variant] iq4nl-run-dup4 base=   85.7 us arm=   73.6 us ndiff=0/18432 ids=[0, 0, 0, 0, 1, 1, 1, 1] ipe=0 dup=4
[moe-variant] iq4nl-run-w2   base=   68.5 us arm=   67.9 us ndiff=0/18432 ids=[0, 0, 1, 1, 2, 2, 3, 3] ipe=1 dup=2
[moe-variant] q3k-col8       base=   97.3 us arm=  100.2 us ndiff=0/18432 ids=[0, 1, 2, 3, 4, 5, 6, 7] ipe=0 dup=0
[moe-variant] q3k-col8-w2    base=  100.3 us arm=  102.7 us ndiff=0/18432 ids=[0, 1, 2, 3, 4, 5, 6, 7] ipe=1 dup=0
```

**The decline is the e2e A/B's, not the microbench's.** The surviving
microbench logs do not show the variants slower - `q3k-col8` measured
**63.2 us vs 80.7 us** for the baseline (`/tmp/lane-I-bench/microbench7.log`),
and iq4nl-col8 was mixed (61.4 vs 78.8 faster in microbench5, 83.3 vs 71.5
slower in microbench8, 72.1 vs 69.1 slower in microbench7). The end-to-end
paired A/B on 1-card Inkling decode is what declined them:

| arm | runs tok/s | control tok/s |
|---|---|---|
| col8 | 41.813, 41.833 | 42.243, 42.246 |
| Q3_K col8 | 41.874, 40.928 | 42.067, 42.073 |

(all runs 64 tokens, same output sha256 `03b8422cd5d05d9f...`). The honest
claim is "bitwise-equal, and not faster end-to-end in the paired A/B", not
"the microbench showed no win".

**NOT reproducible: the Q3_K-restructured (v2) arm.** Its source is gone.
Three recovery variations were tried, all failed:

1. `git fsck --unreachable` over the shared object DB: all 539 unreachable
   blobs scanned for `moe_grouped_col8|run|v2` - none found;
   `git log --all -S` for each name - 0 commits.
2. Branches and worktrees: `lane/I-moe-kernels` and `/tmp/lane-I` are at the
   final commit with a clean tree; no branch ever contained the variants.
3. Built artifacts: the Lane I `grim-cli` binary and the release
   `moe_grouped_gemv_bench` test binary contain none of the variant entry
   names or env switches (both were built after the revert), and the hsaco
   cache holds compiled code only.

Only the numbers survive: `q3k-v2` 86.5 us vs 47.7 us baseline, 84.8 vs
77.2 us at pool 8 (microbench8.log). The Q3_K-restructured claim is
UNVERIFIED, not reproducible evidence.
