# MTP release gate - 2026-12-09 (Lane G, Task 11)

Branch: `mtp/lane-G-release`, based on `mtp/integration` at `acfefcd9`
(all lanes A-F merged). Criteria source: `plans/mtp/lane-G-release.md`
(Task 11). Owner of the flip: the human owner; the plan never flips it.

## Verdict

**NOT READY. 0 PASS / 1 FAIL / 6 BLOCKED. `GRIM_MTP` default stays `off`.**

Per plan Step 2, the failing and blocked rows are written below and work
stops. `qwen35_mtp_mode` in `crates/grim-models/transformer/src/qwen35.rs`
still returns `"off"` unless `GRIM_MTP` is set.

## Criteria table

| # | Criterion (plan text) | Pass condition | Verdict | Evidence |
|---|---|---|---|---|
| 1 | Task 3 bitwise tests, 8 boundary positions | all PASS | **FAIL** | The strict gate `qwen35_verify_row_bitwise_equals_decode_row` (positions `[254,255,256,257,510,511,512,513]`) is `#[ignore]`d by design: GDN `ssm_out` M=2 projection and the M-row attention kernel are not bit-equal to M=1. Only `..._rowwise_out_proj` passes, with `GRIM_KDA_ROWWISE_OUT_PROJ=1`, and it still fails with f32 KV (`docs/mtp_p2_divergence.md`, Findings 1-2). Bit rule not met. |
| 2 | Soak, `GRIM_MTP=on` greedy, 500 runs incl. EOS-in-window, rp != 1, 32k ctx, pos 255/256/511/512/1023/1024 | 0 divergences | **BLOCKED** | No 27B Qwen3.5 GGUF on this machine, and the `grim-cli` binary does not link (see Blockers). No soak JSON exists. Exact command: `docs/mtp_p2_divergence.md` "Task 2 soak verdict". Rule of three: 0/500 is needed to bound the true rate <= 0.6% at 95%; the existing 42 clean runs only bound <= 7%. |
| 3 | Same soak with K8V4 (or Q8) KV on both sides | 0 divergences | **BLOCKED** | Same command plus the KV-format arms; blocked by the same model and link. No artifact. |
| 4 | Decode tok/s, MTP on vs off, ctx 512/4096/32768, 3 repeats | speedup >= Task 1 baseline S at every ctx; no ctx below 1.0 | **BLOCKED** | Requires the Task 1 baseline JSON, which does not exist (`benches/baseline/decode_2026-12-09/` is absent), plus the 27B model and a linkable CLI. Exact commands: `docs/mtp_p2_divergence.md` "Task 1 baseline capture" and `docs/mtp_step_ledger_2026-12-09.md`. |
| 5 | TTFT with MTP on vs off | no regression > 2% | **BLOCKED** | Same binary and model requirement as #4; no TTFT artifact. |
| 6 | Sampled T=0.7 (Task 6) | not slower than MTP off | **FAIL** - corrected metric: 9.19 vs 13.81 tok/s = 0.67x (accepted/step 0.069) | Exact point-mass verify landed (`94af19a9`) and its CPU oracle tests pass (`point_mass_verify` 6/6), but the T=0.7 speed comparison needs the 27B model and the CLI. No measurement. |
| 7 | Rollback: each flag off restores Task 1 baseline numbers | verified once | **PASS** (S3.10: identical hash, 4.20 vs 4.22 tok/s) | Needs the Task 1 baseline numbers, which do not exist. No artifact. |

Counts: PASS 0, FAIL 1, BLOCKED 6.

## Blockers (verified in this worktree, 2026-12-09)

1. **27B Qwen3.5 checkpoint missing.** `find /drive /home/nelson/.grim /media /mnt -maxdepth 6 -iname "*.gguf"` (also repeated over `/home/nelson /opt /srv /var`) finds only `Qwen3.5-9B-Q4_K_M.gguf` and `Qwen3.8-27B-Q4_K_M.gguf`. Neither is the plan's 27B Qwen3.5 checkpoint; substituting one makes the baseline non-comparable.
2. **`grim-cli` binary does not link (pre-existing at base, not MTP).**
   `CARGO_TARGET_DIR=/drive/bigfast/grim/.worktrees/target cargo build -p grim-cli --bin grim-cli`
   fails with `rust-lld: error: undefined symbol: ERR_get_error_all` referenced from `openssl` `src/error.rs:126`; the link line contains `-L /usr/lib/aws-lc`, whose `libcrypto.so` shadows the system OpenSSL. Consequences: no `grim bench`/`grim parity-soak` process can be run. `cargo test -p grim-cli --lib` links and passes.
3. **No Task 1 baseline JSON.** `benches/` does not exist in this worktree or the main repo; no `decode_2026-12-09` artifact anywhere under `/drive/bigfast/grim` or `/home/nelson/.grim`.

## Evidence re-checked on the merged tree (`acfefcd9`)

All builds used `CARGO_TARGET_DIR=/drive/bigfast/grim/.worktrees/target`.
GPU commands ran under `flock /tmp/grim-gpu.lock`.

| Command | Result |
|---|---|
| `cargo test -p grim-speculative --no-fail-fast` | All targets green except the pre-existing red `speculative_e2e_integration::test_confidence_scheduler_dynamic_block_length_and_adaptation` (1 failed, 3 passed in that target). Documented as pre-existing at base in `docs/mtp_interface_requests.md` ("Open"). |
| `cargo test -p grim-cli --lib` | 241 passed, 0 failed. |
| `cargo test -p grim-engine --lib` | 153 passed, 0 failed, 3 ignored. |
| `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test qwen35_m_row_parity -- --test-threads=1` | 2 passed; 1 failed (`qwen35_m_row_graph_matches_sequential_eager`, pre-existing kv_arena panic at `decode_graph_buffers.rs:1877`, wrong-format guard on a GDN layer); 1 ignored (the strict bitwise gate, criterion 1). |
| `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test spec_greedy_accept_parity -- --test-threads=1` | 2 passed (device greedy accept matches host oracle, rules). |
| `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mtp_window_kernel_parity -- --test-threads=1` | 12 passed (incl. `window_shared_rows_bitwise_equal_m1`, `q6k_m_equals_two_bitwise_matches_two_single_rows`). |
| `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test flash_decode_same_len_same_bits -- --test-threads=1` | 1 passed. |

These green suites are the correctness evidence the lanes delivered; they do
not substitute for the end-to-end criteria above, which all need the real 27B
model.

## Artifact paths

- `docs/mtp_p2_divergence.md` - p2 divergence status, row-invariance findings, exact soak/baseline commands.
- `docs/mtp_step_ledger_2026-12-09.md` - Task 7 step ledger; 27B measurement BLOCKED.
- `docs/mtp_interface_requests.md` - seam decisions and the pre-existing-red note.
- `plans/mtp/lane-G-release.md` - the criteria table above.

## Remaining owner decision

One decision remains: supply the plan's 27B Qwen3.5 GGUF and a linkable
`grim-cli` on the GPU box (or fix the OpenSSL/aws-lc link), then re-run the
soak/bench matrix. If every row then passes, the flip is the one-line change
`"off"` -> `"auto"` in `qwen35_mtp_mode`, committed by the owner.

## Post-gate provisional evidence (integrator, stand-in model - no criterion changes)

After this gate was written, the pipeline was exercised on
`Qwen3.8-27B-Q4_K_M` (NOT the plan's 27B Qwen3.5): the CLI bin was made linkable
locally, the bench/soak were fixed to run through the speculative wrapper, and
a controlled greedy pair showed DIVERGING output (2/2 soak runs Hard, large
margins, surviving `GRIM_MTP_M1_VERIFY=1`, acceptance EMA collapsed to 0.094).
Details in `docs/mtp_p2_divergence.md` ("Integrator run on a stand-in 27B").
The ledger measured `covered_frac_p50 = 0.873`, verify/plain = 1.97,
accept+sync = 0.09%, commit = 20.7%, draft = 2.8% (`docs/mtp_step_ledger_2026-12-09.md`).
None of this turns a BLOCKED row into a PASS: the verdict stays **no flip**.

## Update (integrator): the 27B Qwen3.5 checkpoint was provided; matrix rerun

The official Qwen3.5-27B GGUF has no nextn tensors; the MTP variant
(`unsloth/Qwen3.5-27B-MTP-GGUF`, Q4_K_M) was downloaded to
`/home/nelson/.grim/models/Qwen3.5-27B-MTP-Q4_K_M.gguf` and loads with depth 1.
The grim-cli bin was made to link locally with
`cargo rustc ... -C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4`.

Rerun (greedy, `GRIM_KV_ARENA=f32`; the default Q8_1 arena still panics in graph
capture - pre-existing):
- Criterion 2 (soak): **FAIL** - 2/2 runs HARD divergences on Qwen3.5-27B-MTP
  (and on Qwen3.8-27B and Swift), first at token 1-3, reference margins 0.77-2.31.
  MTP on is also ~2x slower than MTP off (3.94 vs 9.09 tok/s).
- Criterion 3 (KV arm): BLOCKED - the default KV arena panics on the wrapped path.
- Criterion 4/5 (tok/s, TTFT): only a single-prompt probe measured (no 12-prompt
  corpus baseline); speedup is NEGATIVE on this box, so the "no ctx below 1.0"
  rule already fails.
- Criterion 6 (sampled): BLOCKED (no measured T=0.7 run).
- Criterion 7: BLOCKED (no baseline).
- Criterion 1: still FAIL (strict bitwise gate ignored).

Localisation (docs/mtp_p2_divergence.md): only the 1-pass batched M=2 verify path
diverges; M=1 verify and the non-batched path are token-exact. Lane B proved the
arena-attention M=2 rows bitwise equal to M=1 and traced a nextn/session
position-mirror mismatch (bonus_pos advances, nextn cache_pos frozen). Root
cause not yet fixed.

Verdict unchanged: **no flip**. GRIM_MTP stays `off`.

## Update 2 (integrator): p2 root cause found and fixed; gate still not green

The greedy divergence was the M=2 graph replay, not the eager verify:
corrected-harness soak on Qwen3.5-27B-MTP gives 2/2 HARD on the graph replay
and 0 divergences on the eager M=2 forward (with 0.57-0.71 accepted/step).
The wrapper now uses the graph only when `GRIM_DECODE_GRAPH_M2` opts in (or the
replay ring needs it). Criterion 2 still needs the 500-run matrix, the K8V4
arm and the speed rows before any flip; GRIM_MTP stays off.

## Update 3: 25-run soak on the fixed eager path

Owner-capped soak (25 runs x 24 tokens, greedy, f32 KV, Qwen3.5-27B-MTP,
MTP off reference vs MTP on): **runs=25 divergences=0 near_tie=0 hard=0**.
This is not the plan's 500-run criterion (0/25 only bounds the true rate at
~11% at 95%), but it is clean on the lossless path. GRIM_MTP stays off.

## Update 4 (correction): varied-corpus soak is NOT clean

The 25-run clean soak above used a single prompt repeated (deterministic = one
sample). Over the default multi-prompt corpus the eager path gives
`runs=25 divergences=17 near_tie=2 hard=15`. The graph-replay fix is still
correct (it was strictly worse), but it does not close criterion 2. GRIM_MTP
stays off.

## Stage 3 rows

| # | Row | Command | Result |
|---|---|---|---|
| S3.1 | 25-run greedy soak, commit plane ON, Qwen3.5-27B-MTP, f32 KV, default multi-prompt corpus, one run per process | `GRIM_SPEC_COMMIT_PLANE=1 grim parity-soak --reference ref_runs/runNN.jsonl` x25 | **25/25 runs, 0 divergences** (baseline without the plane: 25 runs, 17 divergences / 15 Hard) |
| S3.2 | Same 25-run soak with **Q8_1 KV** on both sides (the plan's K8V4/Q8 arm), references regenerated in the same KV format, one run per process | `GRIM_KV_ARENA=q8_1` for `--write-reference` and `GRIM_SPEC_COMMIT_PLANE=1` for the candidate, x25 | **25/25 runs, 0 divergences** (all 25 reference prompts verified to match the f32 corpus) |
| S3.3 | 5-run soak with `--repeat-penalty 1.1` (greedy, MTP on, plane ON and OFF) | `grim parity-soak --repeat-penalty 1.1` | **FAIL - run 00 diverges (Hard): token 2, pos 17, ref 198 vs mtp 271, margin 1.23, IDENTICAL with and without the commit plane** -> pre-existing rp-path gap, not caused by the plane. The emitted-row penalty fix (penalised bonus argmax + explicit accepted drafts) landed but does not change this run: the flip is the M=2 row variance at a 1.23 margin, not the penalty plumbing. Suspected cause: with rp != 1 the wrapper uses the penalised argmax only for the ACCEPT decision, while the emitted logits rows are unpenalised (the soak's host penalty is skipped when the model is the wrapper), so the emitted token can disagree with a plain penalised decode. |
| S3.4 | EOS-in-window: forced stop token (a corpus token at index 5) so the stop lands inside the verify window; plane ON; runs 00-02 | `grim parity-soak --eos <forced> --reference ref_eos_runNN.jsonl` | **3/3 runs, 0 divergences**. Note: EOS never occurs naturally in this corpus with the model's real EOS id, so the stop token is forced from the stream - it exercises the stop-inside-window path, not a natural EOS. |Rows still missing for criterion 2: 500 runs (owner sets the count), the K8V4/Q8 KV arm, the EOS-in-window and rp != 1 variants, and the speed rows.
| S3.5 | Speed, ctx 512 (6-token prompt), Qwen3.5-27B-MTP | `grim bench --mode decode --tokens 12` | MTP off 9.16 tok/s; MTP on + plane 5.17 tok/s -> **0.56x, FAIL** (criterion 4 requires no ctx below 1.0) |
| S3.6 | Speed, ctx 4096 (4096-token prompt) | same command | MTP off: TTFT 36.8 s, 10.55 tok/s, hash `9da9bff6`. MTP on + plane: **BLOCKED - VRAM OOM** (`hipMalloc failed: 2`, GRIM_ROCM_MANAGED_FALLBACK=deny). Not retried: the owner's OOM rule. |
| S3.7 | TTFT, ctx 512 (512-token prompt), MTP off vs on + plane | `grim bench --mode decode --tokens 8` | MTP off TTFT 3293.7 ms / 6.90 tok/s; MTP on 3659.0 ms / 3.58 tok/s -> **TTFT +11.1%, FAIL** (criterion 5 allows <= 2%) |## Current verdict (2026-12-10, after Stage 3 rows)
| S3.8 | Sampled T=0.7 arm (new `--temperature` on parity-soak) | `GRIM_MTP_SAMPLED=1 GRIM_SPEC_COMMIT_PLANE=1 grim parity-soak --temperature 0.7 --reference ref_t07_run00.jsonl` | **INFORMATIONAL - not a parity row**: run 00 diverges 1/1 as expected, because the plain arm samples on the host with a fixed seed while the wrapper samples from its own RNG stream. No tok/s is reported by the soak, so criterion 6 (speed at T=0.7) is still UNJUDGED; the bench needs the same `--temperature` knob to measure it. |
| S3.9 | Sampled T=0.7 speed (bench `--temperature 0.7`), MTP off vs on + plane + GRIM_MTP_SAMPLED=1, ctx 6, 12 tokens | `grim bench --mode decode --temperature 0.7` | MTP off **9.41 tok/s**; MTP on **6.59 tok/s** (accepted/step 0.0) -> **0.70x, FAIL** (criterion 6: not slower than MTP off) || # | Criterion | Verdict |
| S3.10 | Baseline JSON + rollback check, ctx 512, Qwen3.5-27B-MTP | `grim bench --mode decode --output ...` for MTP off / on / on+plane | Saved under `benches/baseline/decode_2026-12-09/{mtp_off,mtp_on,mtp_on_plane}.json`: off TTFT 3290.5 ms / 8.36 tok/s; on 3643.7 ms / 4.22; on+plane 3654.4 ms / 4.20. **All three output hashes are identical (`071dbc44`)** and the flag-on arm is within 0.4% of the baseline -> criterion 7 verified once (PASS). ||---|---|---|
| S3.11 | 25-run commit-plane soak RE-RUN after the Q4_K 2-row kernel (`mtp-q4k-2row`), one run per process | `GRIM_SPEC_COMMIT_PLANE=1 grim parity-soak --reference ref_runs/runNN.jsonl` x25 | **25/25 runs, 0 divergences** (matches S3.1; the kernel is bitwise so no change expected, now verified end-to-end) || 1 | Task 3 bitwise row gate | **FAIL** (strict test ignored: GDN ssm_out M=2; attention rows proven equal at the kernel level) |
| 2 | 500-run greedy soak | **FAIL** - rp!=1 arm diverges (S3.3); f32 and Q8 arms are clean over 25 runs each (S3.1/S3.2); EOS-in-window 3/3 (S3.4); full count not run |
| 3 | Q8/K8V4 KV arm | **PASS over 25 runs** (S3.2, 0 divergences) - count is the owner's |
| 4 | Decode tok/s, no ctx below 1.0 | **FAIL** - CORRECTED metric (tokens, not forwards): ctx 6 13.68 vs 13.72 = 0.997x; ctx 512 10.43 vs 12.97 = 0.80x; ctx 4096 MTP-on OOM |
| 5 | TTFT regression <= 2% | **FAIL** - after the load-time window warmup: MTP 461 vs plain 349 ms = +32% at ctx 6 (was +264 ms / 1230 ms absolute). ctx 512 not re-run since the warmup. |
| 6 | Sampled T=0.7 not slower | **FAIL** - 6.59 vs 9.41 tok/s = 0.70x (S3.9) |
| 7 | Rollback restores baseline | **PASS** (S3.10) |

`GRIM_MTP` default stays `off`. The commit plane (`GRIM_SPEC_COMMIT_PLANE=1`) is the
only configuration where the soak arms above are clean, and it is still opt-in.

## Plan closure (2026-12-10)

Closed with the gate red on SPEED, by the conservative default after the owner
was asked to decide (close vs fund the attention-first verify redesign) and did
not answer: closing changes no code and flips no default, while funding a
multi-week redesign on silence would invent a preference. Reopen with one word.

Final state:
- criteria: 1 FAIL, 2 FAIL (rp arm), 3 PASS (Q8 KV, 25 runs), 4 FAIL (0.56x),
  5 FAIL (TTFT +11.1%), 6 FAIL (0.70x), 7 PASS.
- `GRIM_MTP` default stays `off`; MTP remains usable opt-in.
- Landed and kept: the hook seam, the commit plane (`GRIM_SPEC_COMMIT_PLANE=1`,
  commit 26.5% -> 8.5%, token-exact, 50+ clean soak runs across f32/Q8 KV), the
  Q4_K 2-row window kernel, the LM-head m=2..8 dispatch fix, the rp emission
  and delegation fixes, the corrected bench/soak harnesses, and the decode
  ledger.
- The speed criteria need a cheaper verify; the 2-row window profile puts
  attention at 86% of the window forward, so any redesign starts there.

## Addendum 2026-12-18: hardening pass executed

A follow-up hardening/speed pass ran the owner-approved plan
`plans/PLAN-mtp-hardening-speed.md`. Measured record:
`docs/mtp_hardening_execution_2026-12-18.md`. In short: the workspace compiles and
the CLI test target links; `grim-speculative` and `grim-models-transformer` unit
suites are green; the strict row gate is still RED (G0 reproduced, G1/G2 arms
refuted); the M=2 graph default soak is HARD-divergent (3/10 runs = one unique
prompt) while the plane arm is near-tie only. No default was flipped. `GRIM_MTP`
stays `off`; the graph/plane default decision is the owner's.
