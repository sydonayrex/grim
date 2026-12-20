# MTP cost + depth record - 2026-12-20 (Lane L)

Corrects, re-measures and gates the MTP cost claims from the 2026-12-20 campaign
(final-judge findings L1-L7). Every number is copied from the cited artifact;
**INFERRED** marks reasoning that was not measured.

Artifacts committed with this record:

| path | content |
|---|---|
| `docs/benchmarks/ab-mtp-depth-sweep-2026-12-20.json` | 3-repeat depth sweep at ctx 512 + one 2k-context point (L1/L6); consumed by `depth_tuner::tests::committed_depth_sweep_selects_depth_one` |
| `docs/benchmarks/mtp-soak-depth1-2026-12-20.jsonl` | the one HARD soak divergence at depth 1 (L7) |
| `docs/benchmarks/mtp-inkling2-m2-gate-2026-12-20.txt` | Inkling-2 m=2 last-row gate failure, rel 1.932e-1 (L7) |
| `docs/benchmarks/mtp-4k-oom-2026-12-20.txt` | 4k-context MTP arm OOM, reproduced (L7) |

## 1. Production depth defaults (L1)

`DepthController::from_env()` builds `Adaptive(AdaptiveDepthBandit)` with:

- `explore_max_marginal_cost = 1.35` - unchanged. The cap suppresses an
  exploration probe whose next verify row costs more than 1.35x the current
  one.
- `probe_backoff_skips = 4` - **new (L2)**. A depth suppressed by the cap is
  re-probed after 4 consecutive skips, so one transient expensive sample can no
  longer lock it out for the controller's lifetime (the controller lives in
  `SpeculativeCausalLM`, across requests). A fresh `record` clears the streak.
  `0` disables the backoff.

The 1.35 cap itself is supported by the long-context attention row cost
(section 4: M3/M2 is 1.375-1.676 for every kv >= 8192), not by the ctx-512 step
cost - at ctx 512 the attention-row M3/M2 is 0.985 (below the cap; the depth-step
ratios T2/T1=1.526, T3/T2=1.265 are a DIFFERENT quantity - see section 1), so short-context exploration
still refreshes deeper estimates.

## 2. Depth sweep, re-run with 3 repeats (L1)

Model: Qwen3.8-27B-Q4_K_M + nextn block. ctx 512, 96-token decode, prompt
`The quick brown fox jumps over the lazy dog. Count to ten:` (14 tokens), 2x
RDNA4. 3 repeats per arm, medians below (full per-run data in the artifact):

| depth | M rows | tok/s med (range) | step p50 ms med (range) | accepted/step |
|---|---|---|---|---|
| 0 (off) | 1 | 15.058 (14.863-15.059) | 58.490 (58.204-58.506) | - |
| 1 | 2 | **20.322** (20.311-20.330) | **73.570** (73.542-73.630) | 1.000 |
| 2 | 3 | 18.595 (18.543-18.616) | 112.270 (112.187-112.363) | 1.939 |
| 3 | 4 | 17.994 (16.672-18.004) | 141.993 (141.751-143.875) | 2.556 |
| 4 | 5 | 15.466 (15.233-15.484) | 180.429 (180.371-180.486) | 2.731 |

Marginal step cost of the medians between consecutive DEPTHS (**T(d+1)/T(d), not verify-row M ratios**): **T2/T1 = 1.526, T3/T2 = 1.265, T4/T3 = 1.271** - in verify-row units these are M3/M2, M4/M3, M5/M4. Depth 1 is the best arm by both tok/s and step time. The
depth-5 arm is excluded: `GRIM_MTP_DEPTH` is clamped to
`MTP_MAX_DRAFT_DEPTH=4` (`native_mtp.rs:19`), so it re-runs depth 4 (180.457 ms,
accepted 2.731 - identical).

Notes:

- Absolute step times are ~24% above the previous single-sample session
  (59.55 ms at depth 1); the order and the ratios are the supported claim, and
  the artifact is the reference, not the old constants.
- The plain arm needed `GRIM_KV_ARENA=k8v4`; without it this build fails at load
  with `hipModuleLoad(kvq_lloyd) failed: 209`. k8v4 is also the MTP arms' KV
  default, so the reference is better matched than the earlier Q8_1 plain arm.

## 3. Longer-context point (L6)

ctx 2048, 2033-token prompt, 96-token decode, 2 repeats:

| depth | M rows | tok/s med | step p50 ms med |
|---|---|---|---|
| 0 (off) | 1 | 10.848 | 85.731 |
| 1 | 2 | **18.443** | **74.431** |
| 2 | 3 | 14.658 | 114.319 |
| 3 | 4 | 13.649 | 144.181 |
| 4 | 5 | 11.784 | 182.286 |

Depth 1 is optimal at 2k as well (measured, not extrapolated). Beyond 2k is
**INFERRED**: ctx 4096 OOMs on the MTP arms (section 6).

## 4. Attention M3/M2 row cost - per-run ranges (L4)

`mtp_verify_row_cost` (3 geometries, 2 arms, 40-launch medians), per-run
min-max over `j1.log`, `j1b.log`, `j1c.log` plus the fresh Lane L gate run
(section 5):

| kv | M3/M2 range | verdict |
|---|---|---|
| 512 | 0.923-1.015 | PASS in every run |
| 4096 | **1.347-1.626** | **MARGINAL**: ~1.35 (PASS) in several runs, 1.57-1.63 (FAIL) in the others |
| 8192 | 1.375-1.538 | FAIL in every run |
| 16384 | 1.491-1.676 | FAIL in every run |
| 32768 | 1.493-1.578 | FAIL in every run |

Corrected statement: **4k is marginal** (it passes in some runs at ~1.35 and
fails in others at ~1.6), and **M3/M2 exceeds 1.35 for every kv >= 8k in every
run** (the minimum observed is 1.375). The earlier "fails at every context >=
4096" was overclaimed, and the quoted "1.615-1.670" was only the first shape of
one run - the full range at 16k is 1.49-1.68.

M4/M3 over the same runs: 1.009-1.021 (512), 1.202-1.267 (4k), 1.249-1.344 (8k),
1.276-1.486 (16k), 1.313-1.406 (32k). In the single-sample session M4/M3 (1.215)
and M5/M4 (1.307) were also below 1.35 - so "M3/M2 is the only one under 1.35"
was wrong there too; M3/M2 was only the largest.

## 5. The M3/M2 gate can now fail (L3)

`crates/grim-models/transformer/tests/mtp_verify_row_cost.rs` writes the full
table as JSON (schema `mtp-verify-row-cost/v1`, M=1..5, both arms, all
geometries) to `GRIM_MTP_ROW_COST_OUT` or `<tempdir>/mtp_verify_row_cost.json`.
With `GRIM_MTP_ROW_COST_GATE=1` it asserts:

- kv = 512: M3/M2 and M4/M3 <= 1.35 (the short-context regime);
- kv = 16384 and 32768: M3/M2 > 1.35 (the long-context regime that justifies
  the cap; if this ever goes green, revisit `explore_max_marginal_cost`).

Run: `flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 GRIM_MTP_ROW_COST_GATE=1
cargo test --release -p grim-models-transformer --test mtp_verify_row_cost --
--ignored --nocapture`. The gate run passes at the committed bound; lowering the
bound to 0.9 makes it fail (`kv=512 per_row=false: M3/M2=0.921 must stay <=
0.9`), so the assertion is live.

## 6. Flip gate and Inkling multi-row - committed evidence (L7)

- **MTP default stays OFF.** The flip gate is not met:
  - soak HARD: `runs=1 divergences=1 near_tie=0 hard=1`, token index 33 / pos
    47, reference top-2 margin 0.100, `accepted_last=2`, kv_len 48
    (`mtp-soak-depth1-2026-12-20.jsonl`). One run is a small sample.
  - ctx 4096 OOM on the MTP arm, reproduced on this build:
    `allocation of 83251200 bytes on rocm:0 denied: hipMalloc failed: 2`
    under `GRIM_ROCM_MANAGED_FALLBACK=deny` (`mtp-4k-oom-2026-12-20.txt`).
  - 96-token stream hashes: at ctx 512 with the plain arm on k8v4 (the MTP KV
    default) **every depth 1-4 and the plain arm produce the same hash**
    (`656264e9...`), so the earlier "stream differs" observation was a
    KV-configuration difference, not evidence by itself. At 2k the hashes
    differ again (plain `10787c46...` vs MTP `580089d3...`), consistent with
    the soak HARD; the cause is not yet isolated.
- **Inkling-2 multi-row stays refused**: m=2 last row
  `rel=1.932e-1 max_abs=6.4353 argmax_bad=0` against the 5e-2 gate
  (`mtp-inkling2-m2-gate-2026-12-20.txt`); the production guard
  `inkling2_multi_row_verify_refused()` remains on.

## 7. Edits still needed in the existing campaign record (not applied)

`docs/benchmarks/campaign-moe-mtp-2026-12-20.md` is Lane K's file and
`docs/mtp_hardening_execution_2026-12-18.md` is a shared record; both still
carry the old claims:

- "M3/M2 <= 1.35 cost gate fails at every kv >= 4096": replace with "4k is
  marginal (1.347-1.617 across runs); >= 8k fails in every run (min 1.375)".
- The M3/M2 column range "1.615-1.670": replace with the per-kv ranges in
  section 4.
- "depth 1 optimal beyond 512" (extrapolation): replace with "depth 1 optimal
  at ctx 512 (3 repeats) and at ctx 2048 (2 repeats); beyond 2k inferred (4k
  OOM)".
- The J4 test rationale ("M3/M2 is the only one under 1.35", "hysteresis
  resolves a 1.4% near-tie"): replace with the committed artifact's numbers -
  all of M3/M2, M4/M3 are under the cap at 512, and depth 1's raw utility is
  already above depth 2's.
