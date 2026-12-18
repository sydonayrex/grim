# PLAN - MoE arm matrix + Qwen4 prefill GEMM + decode levers

Status: APPROVED 2026-12-16 (judge-reviewed v11, verdict APPROVE). Executing.

Multi-subagent executable: lanes with strict per-wave file ownership and a
dependency-correct wave schedule.

## Context

Qwen4-35B-A3B on RDNA4 runs about 281 tok/s prefill (8.6k prompt) and about 45 tok/s MTP
decode (post-fix build 2026-12-16; plain 40.8), against strata 2.4-4.5K / 117-125
and radiance 8.6-10K / about 217 on the same GPU family. Two efforts share the MoE arm
decision point and are merged here: an arm-matrix selector unifying MoE kernel
choices, and the Qwen4 prefill GEMM arm plus decode levers.

Borrowed from prior plans: `WI-gpu-native-moe-all-models`,
`PLAN-qwen4-decode-ttft-memory-tiers`, the MoE bakeoff report,
`PLAN-inkling2-memory`, `grim-tidings`.
Not retried: `PLAN-kernel-2026-transfers-r8-occupancy` (closed), `space-bunny`
negatives, campaign 2's reverted window wiring.

## Global constraints

- Separate `amd-smi process` idle check before every GPU command.
- GPU runs: `flock /tmp/grim-gpu.lock` + `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`.
- Builds: `flock /tmp/grim-build.lock` + `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0`.
- Model: `/home/nelson/.grim/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.
- GPU tests set `GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1` where a GPU is involved; output
  is checked for named tests PASSING (never "0 passed").
- `#[ignore]` is allowed only for tests needing the real checkpoint OR heavy
  release-only synthetic tests (more than about 2 min, or more than about 200 MB device memory), documented per test.
- Token parity compares `tok=` and `kv=` only (`path=` legitimately differs).
- Keep rule: the production entry (`grim-cli run`) must improve in a same-session
  A/B; stage/kernel timers are diagnostics.
- Git state is recorded from `/drive/bigfast/grim`.

## Baseline (W0)

- commit `2d63d4dd6`, working tree clean at W0 start.
- model `$M` = /home/nelson/.grim/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
  (sha256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`, 15,537,914,144 bytes).
- pinned prompt: `/tmp/small_prompt.txt`, 41000 bytes, 8579 prompt tokens,
  sha256 `d4e12a37dec7e51eba61c8854af836b9ff6f21f350e74f6b54c31e4da8210da4`.
  Regenerate deterministically:
  `python3 -c 'p=("The quick brown fox jumps over the lazy dog while the river flows past the old stone bridge. Numbers follow in order: one two three four five six seven eight nine ten. "); open("/tmp/small_prompt.txt","w").write((p*(41000//len(p)+1))[:41000])'`
- baseline artifact: release `grim-cli` built from the W0 working-tree state
  (sha256 `b42a9acd17e5d1e8905d5cc735834a75bbd4cbadc1eb4a530e814dcbe21e2105`, built 2026-12-16
  under the build lock from the clean tree at `2d63d4dd6`; `git status --short` had only
  untracked files: `.100x/`, `.hsaco_fresh/`, `.hsacocache/`, `.jit_fresh/`, `.jitcache/`,
  `.rocm-nightly/`, `.rocprofv3/`, `.zcode-site/`, `docs/*2026-12-14*`, `scripts/__pycache__/`,
  `soak_divergences.jsonl`).
- Prefill command (headline, unprofiled):
  `GRIM_MTP=off GRIM_KV_CACHE_LEN=16000 GRIM_MAX_THINK_TOKENS=1 target/release/grim-cli run $M --prompt-file /tmp/small_prompt.txt --max-tokens 16 --temperature 0 --seed 42`
- MTP arm: the same with `GRIM_MTP=1 GRIM_FLASH_MTP=1`; plus `GRIM_QSA_STAGE_TIMES=1`
  and a `[d2h-count] blocking_d2h=<n>` print (added in the Qwen4 forward under that env)
  for the diagnostic attribution runs.
- Baseline numbers (2026-12-16 23:1x, `/tmp/moe-w0-baseline.log`, EXIT=0): prefill
  263 tok/s, TTFT 32.60 s (8579 prompt tokens, chunk clamped 4096 -> 2048 by
  min_free_vram 2749 MiB); plain decode 11.4 tok/s (87.44 ms/step, 16 tokens,
  eager - decode-graph capture never succeeded for this model); MTP decode TBD.
  Placement note: default split (no `GRIM_SPLIT_LAYERS`), so decode is the
  serial-pipeline number; A/B pairs stay same-session and same-placement.
- MTP arm + spread (lane M, same session/binary, interleaved plain-1, MTP-1, plain-2,
  MTP-profiled; evidence `.100x/lanes/M-report.md`, logs `/tmp/moe-M-*.log`):
  MTP TTFT 29432.63 ms (291.5 tok/s), decode 89.04 ms/step, 1.60 tok/step, 18.0 tok/s;
  MTP profiled 29110.29 ms, 73.86 ms/step, 21.7 tok/s. Plain repeats: prefill
  264.4 and 310.3 tok/s, decode 11.0 and 12.3 tok/s. Spread ~16% prefill, ~11%
  plain decode, ~19% MTP decode; only the MTP decode gain (1.64x, 1.76x on the
  two pairs) is resolvable from one pair. MTP accept has no dedicated line;
  depth=1 at 1.60 tok/step implies ~60%, `[mtp-verify] path=eager_draft_rows`.
- Stage attribution (`GRIM_QSA_STAGE_TIMES=1`, prefill only, 163 blocks): stage sum
  3556.5 ms (~12% of TTFT); `row_scores_select_mask` 2853.6 ms (80% of stages),
  `indexer_k_d2h` 353.4, `pooled_norm_rope` 184.8, `indexer_q_d2h` 70.3 (D2H 423.7).
  The row_scores cost sits in the EARLY prefill blocks (fifths
  1629.9/1185.5/13.0/13.0/12.1 ms) - relevant to T8's pooling design.
- Token parity markers: `GRIM_TOKEN_TRACE=1` prints
  `[token-trace] gen=<n> tok=<id> path=<p> kv=<len>` (`grim-cli/src/run.rs:4118`);
  without it the run prints no `tok=`/`kv=` lines. Use it for every keep-decision pair.
- `[d2h-count] blocking_d2h=` is absent from the baseline binary (T8 adds it).
- Stability: one plain run aborted with a GPU memory access fault at `kda-scan T=1716`
  (EXIT=134, 20 GiB gpucore dumped and deleted); the identical command passed on
  retry. Recorded as a data point; later runs set `HSA_COREDUMP_PATTERN=/dev/null`.
- Host pressure: `/tmp` was 97% full at baseline time (31G/32G, old scratch dirs
  from 2026-12-13 and `/tmp/grim-m1` from 19:58 today - left untouched, not ours).

## Frozen spec (T4 admission bounds)

Seeded at T4 from already-recorded tolerances (T6's 1e-3 host-oracle gate, the q8_1
per-row tolerance, existing KV parity tests) and updated after T5/T6 measurements.

| fmt | nrms_bound | abs_floor | combine | source |
|-----|-----------|-----------|---------|--------|
| IQ3_S | 1e-3 | 1e-2 | and | T5 host-oracle gate: \|a-b\|/max(\|b\|,1e-2) <= 1e-3 |
| Q4_K | 1e-3 | 1e-2 | and | T5 host-oracle gate |
| IQ3_XXS | 1e-3 | 1e-2 | and | T5 host-oracle gate |
| IQ2_S | 1e-3 | 1e-2 | and | T5 host-oracle gate |
| IQ2_XS | 1e-3 | 1e-2 | and | T5 host-oracle gate |
| IQ2_XXS | 1e-3 | 1e-2 | and | T5 host-oracle gate |
| IQ1_M | 1e-3 | 1e-2 | and | T5 host-oracle gate |

Seeded at T4 (lane A5, `.100x/lanes/A5-report.md`); OR is constructible only with a
non-empty per-format justification. Open at T4: the exact `nrms_err` denominator must
be reconciled with T5's `max(|b|,1e-2)`, and A4's verify-band pin makes `m_band=2`
entries inert until the matrix is admitted there.

## Task content

### T0 Inventory
Census every MoE arm decision site (file:line, path Decode/Verify/Prefill, fmt, M
band, arm, env overrides), including Qwen4's fused dispatch
(`qwen4exp_moe_device.rs:394-536, :540-709`; `qwen4exp_flash_next.rs:1747-1764`).
A **Multi cell** = a cell with a second plausible arm among EXISTING arms or PLANNED
candidate rows (pre-gate). A **wiring mismatch** = the only admitted arm is not the
production arm. The stop decision is scoped to the matrix tasks: if both are zero,
ship the inventory and close T1-T4; Phase B/C proceed regardless.

### T1 Arm recorder
`GRIM_TRACE_ARM=1` ring in each MoE launcher (no `#[cfg(test)]` code); built before
the mutation test; RED when a launcher is pointed at another arm.

### T2 Mode guard + selector
`MoeArmMode::{Decode, Verify, Prefill}` thread-local guard (small_m.rs pattern).
Verify is set in `speculative_wrapper.rs` around the WHOLE verify pass (covers the
WI-2 fallback at `qwen35.rs:1155` - read-only precedent, no edit); prefill at
`shared_moe.rs:1183-1188` and (B3) the Qwen4 dispatch. Verify returns the m1-bitwise
arm ignoring the matrix; unset for m 2..=4 defaults to it. Graph keys become
mode-aware (replay runs no host code, so the mode must be right at capture).
Tests: guard active only during verify; verify+matrix bitwise-equals m1; unset
defaults to bitwise; Prefill assertion at the Qwen4 dispatch (B3).

### T3 Autotuner schema + selector call
`MoeKernelKey` fields become allocation-free ids (`path: Option<MoePath>` `#[repr(u8)]`,
`fmt: Option<u16>`, `m: Option<u8>`, interned `kernel`/`gpu_arch`); `AutotuneConfig`
+= `arm: u16` (`#[serde(default)]` and the Default impl updated); `moe_arm::select` is
called from `lookup_moe` (T3 owns autotune.rs); migration test with a pre-extension
JSON fixture; `moe_cache` remains the single timing store; `GRIM_MOE_ARM_<fmt>_<m>`
remains the env override.

### T4 Per-key admission gate
`ArmGateEntry { gpu_arch, path, fmt, m_band, arm, nrms_err, abs_err, admitted }` in a
sibling `arm_gate` map of the same snapshot; evaluated in `moe_arm::select`. AND by
default (`nrms_err <= bound AND max_abs_err <= floor`), OR only with per-format
justification; both values recorded. Demotion unit test; fallback totality
(miss/unsupported/failed -> Default).

### T5 Format-general expert dequant
`grim_dequant_expert_banks_f32(dev, gate_ptrs, up_ptrs, down_ptrs, schedule..., hidden,
inter, gate_fmt: i32, down_fmt: i32)` in the `kq_native_fmt_id` namespace; launch
`moe_dispatch.rs:2592` updated; `shared_moe.rs:1222` passes `gate_fmt = IQ3S,
down_fmt = Q4K`; the Qwen4 dispatch reads `fused.fmt_packed` (down = low half, gate =
high half).
Gate: drive `moe_dequant_gemm_prefill_into` with a one-expert routing table vs a host
dequant+matmul oracle, every format, gate AND down banks; tolerance
`|a-b|/max(|b|,1e-2) <= 1e-3`. IQ1_M last (census decides) via hand-built 56-byte
blocks (explicit stride assert, `dequant_iq1_m` oracle); other formats via grim_quant
round-trip. Mutation: one format's stride -> RED.
`GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test expert_bank_dequant_formats -- --nocapture`

### T6 Qwen4 prefill MoE GEMM
`route_and_dispatch_prefill_gemm` lives in `qwen4exp_moe_device.rs`; called from
`qwen4exp_flash_next.rs:1747-1764` INSTEAD of `route_and_dispatch_fused_kq_multi_row`
when `seq_len >= 32` and the Prefill arm is selected; it wraps
`moe_dequant_gemm_prefill_into`; otherwise the grouped path runs unchanged.
- **Arm precedence**: `GRIM_MOE_PREFILL_GEMM != 0` FORCES the Prefill arm when the
  matrix is uninstalled or resolves to Default (unset means ON, shared_moe.rs:1185);
  an installed matrix's specific arm wins. B3's integration leaves the env neutral
  (unset/0) so the matrix is authoritative afterwards.
- `!is_capturing()`; ROUTED-ONLY return (caller keeps the shared-expert add).
- Windows are whole rows `[a*k, b*k)`; ABSOLUTE ids; full `out`; **ADD**
  `if (skip_empty && lo == hi) return;` to `grim_moe_token_reduce` (new kernel arg;
  the existing launch passes 0 so its zero-fill is unchanged; zero-fill invariant
  test). `offs` absolute with `pair_lo/pair_hi`; `rank_of_orig`/`idx` recomputed over
  the window range; capacity-keyed scratch; no padding; per-expert reduce after the loop.
- Window size SWEPT 256/1024/2048/4096 with peak VRAM from `vram_ledger.rs`; an OOM
  at a large window is a recorded data point; the measured best becomes the default.
- Tests in `crates/grim-models/transformer/tests/qwen4exp_moe_device.rs`:
  `moe_prefill_gemm_window_matches_oracle` (fast filter; rows 250 / window 64 =
  64/64/64/58 partial tail vs the host oracle, rel < 1e-3, tolerance-bound only),
  `moe_prefill_gemm_partial_tail`, `moe_prefill_gemm_router_mutation` (row 1 changes,
  row 0 bit-identical), `moe_prefill_gemm_production_shape` (`#[ignore]`,
  release-only, hidden 2048 / inter 512 / 256 experts / top 8 / rows 256, routing read
  from device buffers), `expert_major_prefill` A/B, and the scatter-permutation
  mutation -> RED.
- Command: `GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-models-transformer --test qwen4exp_moe_device -- --include-ignored --test-threads=1`
- Wiring assertion: the W2 run checks via the T1 ring that `route_and_dispatch_prefill_gemm`
  actually launched. Keep: prefill tok/s at the pinned 10k prompt improves; token parity.

### T7 Host micro-fixes (bitwise)
`&qsa_keys` (no clone), mask only on the host-fallback branch, single-sequence
CellInfo fast path. Gates: bitwise trace identical AND production tok/s improves.
Tests: `cargo test --release -p grim-models-transformer --test qwen4exp_qsa_blocks_test`
(host-only, no GPU env) and
`GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-models-transformer --test qwen4exp_qsa_wiring_test indexer_keys_accumulate`.

### T8 Device indexer pool
`GRIM_QSA_DEVICE_POOL=1`; mirror only on fallback/bounds-check; device pooled keys
feed `launch_qsa_index_score_rows`. Gates: `blocking_d2h_count` delta equals the
expected drop (NOT zero; query D2H and scores readback remain, 2 per QSA layer per
step), stage times, token ids. `[d2h-count]` print in the Qwen4 forward under
`GRIM_QSA_STAGE_TIMES`.
`GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test qsa_gather_parity qsa_indexer_append_pool -- --nocapture`

### T9 Split-K ladder
Tunes the split-K factor of the K8V4 decode attention
(`launch_qkv_attention_dev_batch_splitk_named`, qkv_attention.rs:15792; dense K8V4
split-K `let split_k: usize = 64;` at :15827, other arms :16190, :16451 - NOT the
indexer score kernel). Env `GRIM_QSA_SPLITK` applied at the launcher's own split_k
choices, <= 64 (scratch pool sized for 64, :17964); sweep 8/16/32/64 at 1k/10k/32k;
parity targets `k8v4_row_parity::k8v4_multi_row_rows_match_single_row_launches` +
`k8v4_append_ordering_parity`; gate token parity + tok/s (rounding changes).

### T10 Report
The Results table below.

## Execution model

W0 (single lane, DONE for the file/artifact record): create this file; pin the 10k
prompt; build the BASELINE ARTIFACT from the W0 working-tree state; run the
unprofiled baseline. Later comparisons use this pinned artifact.

Waves (merge points; GPU work is serialized by flock, so real parallelism is
CPU-side, about 2-3x):

- W0: single lane (this document, prompt pin, baseline artifact + baseline runs).
- W1 (6 concurrent): A1=T0 inventory (read-only) | A2=T1 recorder in `dot_gemv.rs` +
  `moe_dispatch.rs` launchers (+ creates `moe_arm` ring) | A3=T3 schema | B1=T5
  dequant formats | C1=T9 split-K sweep | M=baseline numbers + PROFILED diagnostic
  attribution runs.
- W2 (3): B2=T6 prefill GEMM (temp override) | A4=T2 guard/selector + `moe_arm`
  extensions + graph key suffix helper + `qwen4exp_decode_graph.rs` GDN-step key |
  A2b=recorder in `qkv_attention.rs` MoE launchers.
- W3 (2): C2=T7 host micro-fixes | A5=T4 per-key gate.
- W4 (2): B3=T6 matrix-row registration + Prefill guard + graph-key suffix call at
  `flash_next` key sites + T6 keep decision | C4=T9 keep decision (includes its edit).
- W5 (1): C3=T8 device indexer pool.
- W6 (1): audit - keep/revert decisions for T7, T8 and matrix admission recorded; M
  finalizes the Results table.

Per-wave file ownership (owner per wave; unlisted file for a wave -> owned by the lane
whose task needs it; a lane's test files belong to that lane; a lane needing another's
file sends a request, never edits it):

| file | W1 | W2 | W3 | W4 | W5 |
|---|---|---|---|---|---|
| `qkv_attention.rs` | C1 | A2b | - | C4 | - |
| `qwen4exp_flash_next.rs` | - | B2 | C2 | B3 | C3 |
| `moe_dispatch.rs` | A2 | B2 | - | - | - |
| `dot_gemv.rs` | A2 | - | - | - | - |
| `iq_gemm.rs` | B1 | B2 | - | - | - |
| `shared_moe.rs` | B1 | A4 | - | - | - |
| `qwen4exp_moe_device.rs` | B1 | B2 | - | - | - |
| `autotune.rs` | A3 | - | - | - | - |
| `decode_graph.rs, qwen4exp_decode_graph.rs` | - | A4 | - | - | - |
| `speculative_wrapper.rs` | - | A4 | - | - | - |
| `qwen4exp_qsa_blocks.rs` | - | - | C2 | - | - |
| `small_m_policy.rs` | C1 | - | - | C4 | - |
| moe_arm (new module) | A2 (ring) | A4 (rest) | - | - | - |

## Tasks checklist

- [x] T0 inventory (Multi cells, wiring mismatches)
- [x] T1 recorder + mutation
- [x] T2 mode guard/selector + graph keys
- [x] T3 autotuner schema + selector call
- [x] T4 per-key gate + demotion + fallback totality
- [x] T5 format-general dequant + mutation
- [x] T6 prefill GEMM (windows, sweep) + tests
- [x] T7 host micro-fixes
- [x] T8 device indexer pool
- [x] T9 split-K ladder
- [x] T10 results

## Deferred

- Device block top-k (16384-block truncation = 64k context).
- QSA graph capture at long context.
- Dense Q8_0 GEMV merges.
- Arm-matrix production writer - **parked 2026-12-17**: nothing in production measures
  `nrms_err`/`abs_err` per arm, so `arm_gate` rows cannot be written from real data yet;
  the matrix is exercised only by T6's Qwen4 row. Wire a writer when a production
  error measurement exists (the T0 inventory in `.100x/lanes/A1-report.md` names the
  Multi cells it would serve).
- IQ2_XXS device layout: the 80 B/block upload (`memory/storage.rs:617-637`, 66 -> 80,
  +21.2% bytes on those tensors) is deliberate and now decoded correctly end to end
  (B1's kernel fix). The VRAM ledger measures allocated bytes, so the cost shows there;
  reclaiming it would mean changing the repack and every consumer - an owner decision.
- Fixing the 3 pre-existing transformer lib failures proven at HEAD
  (`test_llama_dense_and_moe_graph_match_eager`, `test_qwen35_decode_graph_capture_replay`,
  `qwen38_moe_device_dispatch_matches_host_reference`).

## Verification

Each task carries its command and gate above; the final check is the 10k-prompt A/B
for prefill tok/s (T6) and decode tok/s (T7-T9), plus token parity vs `GRIM_MTP=off`.
Nothing is committed without the owner.

## Results (T10)

| task | A/B (same session) | keep / revert | notes |
|------|--------------------|---------------|-------|
| T0 inventory | n/a (census) | ship | 40 sites, 24 Multi cells, 0 wiring mismatches -> T1-T4 proceed; `.100x/lanes/A1-report.md` |
| T1 recorder | n/a (gate) | keep | ring in production code, 19 + 7 launch sites; `moe_arm_recorder` 1 -> 4 passed; mutation RED then GREEN; `.100x/lanes/A2-report.md`, `A2b-report.md` |
| T2 guard | n/a (gate) | keep | 5/5 moe_arm tests, 17 wrapper tests; verify pinned to BitwiseM1; mode-aware graph keys; mutation RED then GREEN; `.100x/lanes/A4-report.md` |
| T3 schema | n/a (gate) | keep | full key migration over 10 files; migration fixture loads; autotune lib 28 passed, 297 test binaries 0 failures; 2 mutations RED then GREEN; `.100x/lanes/A3-report.md` |
| T4 gate | n/a (gate) | keep | `ArmGateEntry` + frozen bounds (7 formats, AND); 13/13 moe_arm, 26/26 autotune; mutation RED then GREEN; `.100x/lanes/A5-report.md` |
| T5 dequant | n/a (kernel gate) | keep | format-general kernel + every-format host oracle GREEN (1 passed); IQ2_XS stride mutation RED; launch integration by orchestrator; `.100x/lanes/B1-report.md` |
| T6 prefill GEMM | 3 interleaved pairs, pinned prompt: prefill 530.0 vs 315.5 tok/s (1.68x, -11.0 s TTFT), GEMM wins every pair; within-arm spread 0.1-0.25% | keep impl + integration; **default arm ON by owner order 2026-12-17** (parity gate unmet - accepted risk) | impl green: 8 passed incl. production shape; oracle 4.1e-4; scatter mutation RED; window sweep 256/1024/2048/4096 = 1300/353/226/161 ms, default 2048; token parity FAILS deterministically from tok 0 (0 vs 760) - attribution: router identical between arms, divergence is expert math; grouped arm run-nondeterministic (1 of 5 runs), GEMM deterministic + window-invariant; layer oracle favors GEMM; matrix row + Prefill guard + graph-key suffix landed (2 mutations RED); `norm_weights` ignored in router mode 0 = separate shared defect, recorded not fixed; post-fix re-run (binary `730d8f67`): parity still failed (GEMM tok=24342 vs grouped tok=760); the owner's eval then found the cause - the device router ignored `norm_weights` in mode 0, and only the GEMM arm trusts the router's weights (the grouped reduce renormalizes itself). Router fixed (`charons.rs` mode 0 renormalizes; gate row0 device==host `[0.7407749, 0.25922513]` sum 1.0): PPL 8 windows went GEMM 90.3650 -> 6.1438 and grouped 6.1376 -> 6.1478, so the arms now agree in quality. Token parity + TTFT spread on the fixed build (3 interleaved pairs): tok= IDENTICAL in all 3 pairs (760,1156,682,3162,...); TTFT GEMM 35276.94/36121.87/35790.37 ms (mean 35729.7) vs grouped 28234.28/29307.19/29482.96 ms (mean 29008.1) - the GEMM arm is 1.23x SLOWER. Window 1024: 38605.24 ms (worse); window 512: GPU fault. Final: parity holds, tok/s fails -> default OFF; the arm stays selectable by env or matrix; `.100x/lanes/B2-report.md`, `B3-report.md` |
| T7 micro-fixes | 3 fixed-vs-reverted pairs (same session, same tree): TTFT 16267/16138/16213 vs 16493/16501/16545 ms, all pairs favor fixed, +1.89% prefill on means | keep | re-measured 2026-12-17 on the shipping config (T6 OFF) via `GRIM_QSA_HOST_SLOW`: TTFT 30358.98/30492.19/30549.38 vs 30255.27/30624.32/30577.85 ms (means 30466.9 vs 30485.8 - neutral, within noise; the earlier +1.89% prefill does NOT reproduce) and decode 79.53/80.85/81.02 vs 83.52/82.48/82.66 ms/step (3/3 pairs, -2.9%); tok= identical in every pair; tok= and kv= traces identical in every pair (3 plain + 1 profiled); stage timers -240.7 ms host (mask -210.9, allocate -24.1, clone -16.1); 14 host tests + 6 wiring tests green; mutation RED then GREEN; margin is under the ~16% historical spread - rests on 4/4 pairs + attribution; `.100x/lanes/C2-report.md` |
| T9 split-K | sweep 1k/10k/32k | revert tuning, keep env | parity green at 8/16/32/64; 1k 17.7/20.7/24.2/24.2 tok/s, 32k flat 8.2-8.7; tok= identical at 10k/32k; default stays 64; `.100x/lanes/C1-report.md` |
| T8 indexer pool | decode A/B, 2 interleaved pairs: 82.73 -> 66.18 and 79.94 -> 67.02 ms/step | keep, env-gated OFF by default | d2h-count 999 -> 839 = 160 = exactly 1 per pooled call (10 QSA layers x 16 steps); clean calls 3 -> 2 (query D2H + scores readback remain); stage sum decode 600.2 -> 398.7 ms (-12.6 ms/step; host pooled/norm/rope -134.9, row_scores -29.1); tok=/kv= identical within every pair; mutation (skip append) diverges at gen 7 -> revert identical; pooling prefill too is a measured regression (3605 vs 3019 ms) so the 8-row cap is measured; `.100x/lanes/C3-report.md` |
| T10 report | final production run on the finished tree (artifact `9ddb2ad4`, HEAD `2d63d4dd6` + 26 modified tracked files, uncommitted): MTP off TTFT 27.28 s = 314 tok/s prefill, decode 82.56 ms/step (12.1 tok/s); MTP on TTFT 28.67 s = 299 tok/s, decode 90.41 ms/step at 1.60 tok/step (17.7 tok/s) | reported | W0 was 263 tok/s / 32.60 s / 11.4 tok/s (different build, ~16% spread: only T7's +1.9% is attributable); MTP on/off tok= identical through gen 12 then diverge (the known grouped-MoE atomics nondeterminism, B3); one intermittent GPU fault hit and passed on retry (core dump deleted); open owner decisions: T6 default re-enable (parity), router `norm_weights` defect, IQ2_XXS bank layout |

## Critical files

`crates/grim-backend-rocm/src/{kernels/iq_gemm.rs, kernels/qkv_attention.rs, device/routing/moe_dispatch.rs, autotune.rs, device/compute/small_m_policy.rs, memory/vram_ledger.rs}`;
`crates/grim-models/transformer/src/{qwen4exp_flash_next.rs, qwen4exp_moe_device.rs, qwen4exp_qsa_blocks.rs, shared_moe.rs, decode_graph.rs, qwen4exp_decode_graph.rs}`;
`crates/grim-speculative/src/speculative_wrapper.rs`; `crates/grim-core/src/small_m.rs`;
`crates/grim-models/transformer/src/qwen35.rs` (read-only precedent);
tests `crates/grim-backend-rocm/tests/{expert_bank_dequant_formats.rs (new), qsa_gather_parity.rs}`,
`crates/grim-models/transformer/tests/qwen4exp_moe_device.rs`.
