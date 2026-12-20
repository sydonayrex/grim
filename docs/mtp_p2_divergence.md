# MTP p2 divergence (Lane A)

Owner: Lane A. Lane B appends row-parity findings.

Status: OPEN. The MTP-on vs MTP-off greedy comparison has not been run yet.

## Why it is blocked on this machine

1. **Model missing.** The plan's 27B Qwen3.5 GGUF is not on this machine.
   Searched `/drive`, `/home/nelson/.grim/models` and the usual model dirs:
   only `Qwen3.5-9B-Q4_K_M.gguf` and `Qwen3.8-27B-Q4_K_M.gguf` exist. Neither is
   the plan's 27B Qwen3.5 checkpoint, so substituting one would make the
   baseline non-comparable.
2. **`grim-cli` binary does not link in this environment** (pre-existing at the
   base commit, independent of MTP): `undefined symbol: ERR_get_error_all`
   because the linker resolves `-lcrypto` to `/usr/lib/aws-lc/libcrypto.so`,
   which shadows the system OpenSSL. `cargo test -p grim-cli --lib` links and
   runs; the binary and integration-test targets are blocked by the same error.
   Do not "fix" this with Cargo.toml/linker changes in this lane.

## Task 1 baseline capture (BLOCKED)

Required: fixed corpus (8 coding prompts + 4 agentic tool-call transcripts),
ctx buckets 512 / 4096 / 32768, greedy, 256 new tokens, 3 repeats, GPU box,
`flock /tmp/grim-gpu.lock`.

Exact commands to run later:

```bash
GRIM_MTP=off grim bench --mode decode --model <27B-qwen3.5.gguf> --tokens 256 \
  --prompt <p1> ... --prompt <p12> \
  --output benches/baseline/decode_2026-12-09/mtp_off.json
GRIM_MTP=on  grim bench --mode decode --model <27B-qwen3.5.gguf> --tokens 256 \
  --prompt <p1> ... --prompt <p12> \
  --output benches/baseline/decode_2026-12-09/mtp_on.json
```

Expected: speedup S in the owner-measured 1.16-1.31x range and identical
`output_sha256` for off vs on. If the hashes differ, that is the p2 divergence -
carry the record into Task 2.

## Task 2 soak verdict (BLOCKED)

`GRIM_MTP` is read at model load, so the soak is two processes (the harness
cannot load two MTP modes in one process without changing another lane's file).

Exact commands to run later on the GPU box, with the same corpus used for the
Task 1 baseline (add `--eos <id>` for the EOS-in-window prompt, `--repeat-penalty
<rp>` for the penalty case, and a 32k-context `--prompt`):

```bash
# 1) reference arm
GRIM_MTP=off grim parity-soak --model <27B-qwen3.5.gguf> --runs 100 --tokens 256 \
  --prompt <p1> ... --prompt <p12> --write-reference /tmp/ref_soak.jsonl
# 2) candidate arm (same prompts come from the reference file)
GRIM_MTP=on grim parity-soak --model <27B-qwen3.5.gguf> --reference /tmp/ref_soak.jsonl \
  --out soak_divergences.jsonl
```

Summary line: `runs=... divergences=... near_tie=... hard=...`; each mismatch is
one JSON line in `soak_divergences.jsonl`.

## Verdict

PENDING. Reading rule once a soak run exists: `NearTie` -> numeric row variance,
go Task 3/4; `Hard` -> state/rollback bug, bisect with Task 3 step 4.
# MTP p2 divergence

This copy was created on the Lane B branch (`mtp/lane-B-row-invariance`) because
Lane A's copy was not on this branch yet; merge the two by concatenating the
sections. Owner of the file: Lane A; Lane B appends row-parity findings.

Base: `73ef2dcb` (Task 0 seam). Date: 2026-12-09.

## Lane B: row invariance (Task 3)

Setup: tiny hybrid Qwen35 from `tests/common/qwen35_synth.rs`
(`synth_weights_hybrid(4, 2)`: 4 layers, full attention every 2nd layer, so
layers 0/2 are GDN and 1/3 are attention; hidden 256, 4 heads, 2 KV heads,
head_dim 64, vocab 64), `cfg.max_seq_len = 640`. Both arms prefill the same
`pos` tokens in one chunk, then `[t0, t1]` runs once as a 2-row window and once
as two M=1 decode steps. Gate: every window row must be bit-equal to the same
row run as M=1 decode at `BOUNDARY_POS = [254, 255, 256, 257, 510, 511, 512, 513]`
(KV boundaries of the split heuristic `kv_len/256` and of the autotune bucket
`next_power_of_two`).

### Finding 1 (default Q8_1 KV): GDN `ssm_out` projection is not row-invariant

- Result: FAIL at all 8 positions, both rows. 34-57 of 64 logits differ by
  1-2 ulp, `max_abs` 1.9e-9 .. 7.5e-9.
- Bisect with the existing probes (`GRIM_LAYERS_DUMP_DIR`,
  `GRIM_STATE_HASH_DIR`, one position per run via `GRIM_ROW_BITWISE_POS`):
  - layer-0 block output already differs (ndiff=32/256, max 3.7e-9);
  - inside layer 0, `l0_embed`, `l0_xnormed`, `l0_qkv` and the post-conv
    `convout` row hashes are bit-identical for both rows;
  - `GRIM_KDA_ROWWISE_OUT_PROJ=1` alone makes the whole gate bit-exact at all
    8 positions; `GRIM_KDA_ROWWISE_{SCAN,CONV,ALPHA,HEAD}=1` alone do not.
- Conclusion: the first diverging op is the GDN output projection
  (`Qwen35Block::forward` `ssm_out` linear, `qwen35.rs`): M=2 runs a batched
  matmul, M=1 runs the decode GEMV; the two sum in a different order.
- Fix target: make the M=2 `ssm_out` projection bit-invariant - either default
  the verify window to the row-wise path (`rowwise_op_enabled("out_proj", 2)`)
  or make the batched projection reproduce the GEMV reduction. The M=1
  reference kernel lives in `dot_gemv.rs` (Lane D); Lane B did not edit it.

### Finding 2 (f32 KV, FlashDecoding active): attention row also diverges

- With `GRIM_KV_ARENA=f32` (the split-KV FlashDecoding path), the gate still
  FAILS with `GRIM_KDA_ROWWISE_OUT_PROJ=1`, and also with
  `GRIM_ATTN_DETERMINISTIC=1` on top (split count pinned to the heuristic):
  `max_abs` ~1e-9 at every boundary position (only pos 254 row 0 matches).
- Since the split count is pinned, this is not the autotune cache. The 2-row
  window runs the M-row flash-decode kernel (and row 0 sees a KV length that
  includes row 1's KV, masked) while M=1 decode runs the single-row kernel at
  its own KV length; the stage-2 merge order differs.
- Fix target: M-row flash decode must reproduce the M=1 row bits (or the
  window must pass each row its own KV length). Not fixed in Lane B.

### Notes

- `GRIM_ATTN_DETERMINISTIC` (Task 4) is implemented: it returns the static
  split heuristic before the autotune lock/lookup and is auto-enabled when
  `GRIM_MTP != off`. It removes autotune-state variance, not kernel
  M-row variance (Finding 2).
- Reproduce Finding 1:
  `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test qwen35_m_row_parity qwen35_verify_row_bitwise_equals_decode_row -- --ignored --nocapture`
  and the passing rowwise configuration:
  `... qwen35_verify_row_bitwise_equals_decode_row_rowwise_out_proj`.
  Add `GRIM_KV_ARENA=f32` to see Finding 2.
- Pre-existing blocker, unrelated to MTP: the graph-path test
  `qwen35_m_row_graph_matches_sequential_eager` panics at
  `decode_graph_buffers.rs:1877` with the default Q8_1 KV arena:
  `kv_arena_bits (Some(36)) disagrees with the arena storage (U8: false)`.
  `DecodeGraphBuffers::kv_arena_packed_width` reads `k_arena.first()`, which is
  a GDN layer in a hybrid model and therefore not U8. It passes with
  `GRIM_KV_ARENA=f32`. Not chased further; the boundary gate above does not
  need the decode graph.

## Integrator run on a stand-in 27B (Qwen3.8) - 2026-12-09

**Not the plan's target checkpoint.** The plan's 27B Qwen3.5 GGUF is not on this
machine; the closest available model is `/home/nelson/.grim/models/Qwen3.8-27B-Q4_K_M.gguf`.
Every number below is provisional and NOT comparable to a Qwen3.5 baseline.

### First the harness had to be fixed

`grim bench --mode decode` and `grim parity-soak` loaded the RAW model, not the
speculative wrapper. With the raw model, MTP on and off produce byte-identical
output (hash `1d18608e...` both arms): the nextn block alone drives no drafting,
so a soak there reports 0 divergences VACUOUSLY. Both commands now call one
`wrap_speculative` helper in `crates/grim-cli/src/bench.rs` that mirrors the
`run` path (`Qwen35MtpAdapter` + `SpeculativeCausalLm::with_native_mtp`).

### Controlled pair (greedy, 16 tokens, one prompt, both arms `GRIM_KV_ARENA=f32`)

| arm | decode tok/s | output_sha256 |
|---|---|---|
| `GRIM_MTP=off` | 9.08 | `1d18608e...` |
| `GRIM_MTP=on` | 4.69 | `46c39954...` |

Greedy MTP-on output DIFFERS from MTP-off on this model, and MTP is ~2x slower
here (verify cost wall). `mean_accepted_per_step` = 0.667.

### Soak classification (2 runs x 24 tokens, `--margin-eps 0.05`)

- Default window verify (`graph_m2`): `runs=2 divergences=2 near_tie=0 hard=2`.
  First divergences at token index 1-2 (kv_len 7-8) with reference top-2
  margins 2.237 and 0.740 - far above the near-tie epsilon, so this is NOT
  ~1-ulp row variance; it is a state/rollback-class difference.
  Acceptance EMA collapsed to 0.094 (below the 0.33 floor) and drafting was
  disabled for the session.
- `GRIM_MTP_M1_VERIFY=1` (`graph_m1`): `runs=2 divergences=1 hard=1`, the SAME
  first position (run 0, token index 2, pos 8, ref token 198, margin 2.237).
  So the divergence is not only the M-row window kernel.

### Other observed blockers (pre-existing, reproduced here)

- The default Q8_1 KV arena panics in graph capture for this hybrid model
  (`decode_graph_buffers.rs:1877`, `kv_arena_bits (Some(36))` vs U8). All runs
  above use `GRIM_KV_ARENA=f32`.
- Ledger on the MTP-on run (12 steps): `covered_frac_p50 = 0.872` (plan asks
  >= 0.90), verify 71.1%, commit 20.3%, draft 2.8%, accept ~0%, sync ~0%.
  The uncovered remainder is consistent with the unwrapped base forward in
  the no-pending-draft path; a `base_ms` stage would attribute it exactly.

### Verdict on this evidence

Hard divergence reproduced with controlled KV settings, big margins, and it
survives forcing M=1 verify. Next bisect: compare the wrapper's emitted ids and
verify rows against a plain eager forward at the first divergent step
(`GRIM_MTP_DEBUG=1`, `GRIM_MTP_LOGITS_PREFIX`), with the graph paths excluded
where possible.

### Second checkpoint (Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp), 2026-12-09

Same harness, `GRIM_KV_ARENA=f32`, greedy, one prompt:

- controlled pair, 16 tokens: MTP off 8.68 tok/s hash `22faa37d...`;
  MTP on 4.22 tok/s hash `8688cb1a...` (accepted/step 0.714). Tokens differ.
- soak, 2 runs x 24 tokens: `runs=2 divergences=2 near_tie=0 hard=2`,
  first divergences at token index 3 / 1 (kv_len 9 / 6), reference margins
  1.632 / 0.257, accepted_last 1 / 2.

Two different 27B MTP checkpoints (Q4_K_M and IQ3_XXS) both classify Hard.
A large reference margin means a ~1-ulp row difference is not sufficient to
explain the flip by itself; the most plausible chain is M=2 rows not being
bit-equal (Findings 1-2 above), compounding through the GDN recurrent state
across steps. That chain is not proven yet.

### Follow-up discriminators on Swift (same day)

All greedy, `GRIM_KV_ARENA=f32`, same prompt. Plain reference hash `22faa37d...`.

| config | 12-16 tok hash | accepted/step |
|---|---|---|
| `GRIM_MTP=on` (default 1-pass) | `8688cb1a` | 0.71 |
| `GRIM_MTP_M1_VERIFY=1` | `19bd503c` | 0.18 |
| `GRIM_MTP_1PASS=0` | `8738bb23` | 0.00 |
| `GRIM_MTP_1PASS=0 GRIM_HYBRID_PREFIX=1` | `8738bb23` | 0.00 |

Readings:
- Every MTP arm differs from plain. Even the all-reject arm (`1PASS=0`,
  accepted/step 0.0) differs -> the recover-after-reject path is not
  state-neutral on this hybrid model. That is Review Focus item 2.
- `GRIM_KDA_ROWWISE_OUT_PROJ=1` changed nothing (identical divergent tokens),
  so the GDN `ssm_out` row variance alone is not the driver.
- `GRIM_HYBRID_PREFIX=1` changed nothing: the KV-row capture does not cover the
  f32 arena this run needs.
- Caveat: a 2-run soak with `1PASS=0` reports 0 divergences over 24 tokens while
  the 12-token bench hash differs. The MTP-on arm also changes device placement
  (nextn block reserve), so part of the bench hash difference may be placement
  numerics rather than state corruption. Not resolved.
- Reject-path state probe (`GRIM_REJECT_DUMP=1`): after the first batched
  verify the layer KV lives device-side (`k_dev=true`, host len 0) and the
  session has no `kv_mut()`, so `rollback_to` never runs on reject; the only
  recovery is `restore_recurrent_state`, whose KV capture is off by default.
  This is the leading suspect and it is pre-existing engine behavior, not an
  MTP lane change.

### Correction (same day): the all-reject arm is NOT divergent

The earlier reading "even the all-reject arm differs" was invalid: it compared a
12-token MTP run hash against a 16-token plain run hash. At equal length
(12 tokens, Swift, greedy, f32 KV, plain = `8738bb23`):

| arm | hash | accepted/step |
|---|---|---|
| `GRIM_MTP=on` (1-pass batched verify) | `31820eef` | 0.73 |
| `GRIM_MTP=on GRIM_MTP_1PASS=0` | `8738bb23` MATCH | 0.00 |
| `GRIM_MTP=on GRIM_MTP_M1_VERIFY=1` | `8738bb23` MATCH | n/a |
| `GRIM_MTP=on GRIM_HYBRID_PREFIX=1` | `25967e7a` | 0.36 |

So the divergence is specific to the 1-pass batched verify path; the
non-batched path and the M=1 verify path are token-exact on this model.
Within the 1-pass path the 8-token debug trace (all steps rejected) already
shows row0 argmax 264 where the plain model has 279 (margin 1.63), i.e. the
1-pass reject recovery is not state-neutral. `GRIM_HYBRID_PREFIX=1` changes
the numbers but does not restore parity. Lesson: only compare equal-length
streams.

### The plan's target family: Qwen3.5-27B-MTP (unsloth/Qwen3.5-27B-MTP-GGUF Q4_K_M), 2026-12-09

The official Qwen3.5-27B GGUF has no nextn tensors; the MTP variant is a separate
checkpoint, downloaded as `/home/nelson/.grim/models/Qwen3.5-27B-MTP-Q4_K_M.gguf`
(17.1 GB). It loads with `blk.64` nextn (depth 1).

Greedy, `GRIM_KV_ARENA=f32`, one prompt, 12-24 tokens:
- controlled pair: MTP off 9.09 tok/s hash `4c38ee36...`; MTP on 3.94 tok/s
  (accepted/step 0.36). Streams differ.
- soak: `runs=2 divergences=2 near_tie=0 hard=2`; first divergences at token
  index 3 / 1 (kv_len 8 / 7), reference margins 2.312 / 0.766.

So the HARD divergence reproduces on the plan's target checkpoint family, with
the same signature as the Qwen3.8 checkpoints (first verified steps, large
reference margins). The 1-pass M=2 verify path is the locus (see the correction
above); Lane B was resumed to root-cause the mask/row-length defect.

Ledger on this checkpoint (11 steps, MTP on, ledger on): `covered_frac_p50 =
0.9005` (acceptance >= 0.90 MET), verify 64.7%, commit 26.5%, draft 3.0%,
accept 0.088%, sync ~0. Provisional go/no-go: verify/plain ~1.46 > 1.25
(Task 8 go), accept+sync < 6% (Task 9 no-go), commit >= 5% (D1 trigger),
draft < 12% (D6 no trigger).
## Lane B follow-up: M=2 verify row 0 (27B lead)

Claim under test: row 0 of the M=2 batched verify differs MATERIALLY from the
M=1 row at the same KV length (27B: `[verify-row]` row 0 argmax 264 vs plain
279, top-2 margin 1.63), suspecting the causal mask, a per-row KV off-by-one,
or row 0 reading row 1's slot.

### Kernel-level result: mask is correct (bitwise)

`attention/mod.rs::arena_attention_row_tests::dev_batch_attention_m2_rows_match_m1_launches`
launches `launch_qkv_attention_dev_batch` (the kernel the M=2 graph verify
uses for f32 KV) with `seq_len=2, steps=2, batch=1, past=300` and compares each
row bitwise against a separate `seq_len=1, steps=1` launch at the same KV
length:

- row 0 (kv_len 301): ndiff=0/256
- row 1 (kv_len 302): ndiff=0/256

So the mask `abs_i = kv_seq_len - seq_len + i`, the per-row KV bound and the
slot indexing are exact for the M=2 launch; row 0 does not read row 1's slot.

### Model-level result (tiny hybrid, graph replay)

`qwen35_m_row_parity.rs::qwen35_graph_m2_verify_row0_matches_m1_row0`
(`GRIM_KV_ARENA=f32`, pos=300) runs the M=2 graph verify and the M=1 graph
replays from the same prefilled state: both rows have the same argmax and
differ only by 1 ulp (max_abs 3.7e-9 / 4.7e-9), i.e. the GDN `ssm_out`
reduction order of Finding 1, not a mask error.

### 27B observations (`GRIM_MTP=on GRIM_MTP_DEBUG=1 GRIM_KV_ARENA=f32`,
`path=graph_m2`)

- After each accepted 2-token window, `[nextn-trace] bonus_pos` advances
  9, 11, 13, 15, 17 ... while `[window] base_pos` (session mirror) stays at 9
  and the nextn `cache_pos` stays at 9 (pos_log_len does grow: 9, 10, 11 ...).
- `[reject-dump] session before rollback: pos=` advances 8, 9, 10, 11, 12,
  15, 16 ... i.e. the session mirror moves by 1 per step, not by
  `1 + accepted`, and `cache[3].pos` can lag it by one.
- Therefore the position used to compare "row 0" against a plain run is not
  obviously the same position; the 264-vs-279 comparison needs a position
  alignment that the mirror does not provide.
- The M=1-verify arm in this environment fails early with
  `m1 kv seed: session error: eager_kv_seed_sources: KV arenas not ROCm-resident`,
  so the two arms could not be diffed locally.

### Conclusion

The material row-0 difference is NOT in the M-row arena attention kernel (two
bitwise proofs above). The remaining suspects are position bookkeeping around
the MTP graph path (session mirror, nextn cache_pos) in
`speculative_wrapper.rs`, `decode_graph.rs` and the nextn draft path, which Lane B does
not own. What remains red in Lane B's files: the strict bitwise gate
(GDN `ssm_out`, Finding 1), the f32-KV eager-window ulp difference
(Finding 2) and the pre-existing Q8_1 graph-buffer panic.

### Confirmed on Qwen3.5-27B-MTP: session position mirror freezes after accepts

`GRIM_MTP_DEBUG=1 GRIM_REJECT_DUMP=1`, 8 tokens, greedy, f32 KV, 1-pass path.
`[window] base_pos` is `session.current_pos()` at the verify call.

Observed sequence (one line per step):
- rejects only: base_pos 6 -> 7 -> 8 (advances by 1 per rejected step)
- then accepted=1 steps: base_pos stays 8 for four consecutive windows while
  `[nextn-trace] bonus_pos` advances 10 -> 11 -> 12 -> 13 and `cache_pos`
  8 -> 9 -> 10 -> 11

So after an accepted window the session position mirror does not advance by
`1 + accepted`, while the nextn draft positions do. The model still produces
coherent tokens because per-layer caches are driven by the explicit positions
tensor, but everything the wrapper reads from `session.current_pos()` (window
base position, reject bookkeeping) drifts. `Qwen35::forward` ends with
`session.advance_pos(seq_len)`, so something restores the position after the
batched verify; finding that call is the next probe. Not fixed.

### Negative result: advancing the position mirror does not fix it

Experiment (not committed, reverted): in the eager 1-pass accept branch, after
the re-draft, `session.advance_pos(1 + accepted_count)`. The 12-token
Qwen3.5-27B-MTP greedy hash became `cba3b5f7` - still different from the plain
reference `4c38ee36` (same accepted/step 0.364). So the frozen position mirror
is a real symptom but not sufficient by itself; something else in the 1-pass
verify path is still not state-neutral. Root cause remains open.

### 27B row-level bisect blocked by a pre-existing WMMA kernel-load failure

Attempted the same-state teacher-forced probe
(`crates/grim-models/transformer/tests/d_m2_teacher_forced.rs`, release build,
`GRIM_PROBE_MODEL=Swift-1.5-Qwen3.8-27B-...-mtp.gguf`, `GRIM_GPU_TEST=1`,
under the GPU lock). It fails at prefill:

`hipModuleGetFunction failed: 500 for entry="grim_wmma_f32_tn_128x128x32"`
(tu_gfx1201, block 32x32, 1024 threads, 65536 LDS)

Reproduced with a fresh `GRIM_HSACO_CACHE_DIR`, so it is not a corrupt cache
entry: that WMMA block-size variant does not load on gfx1201. This matches the
pre-existing `wmma_routing block sizes` red noted by Lane D (fails at base
too). Short 6-token prefills happen to route to a working variant, which is why
the soak/bench runs above work.

Consequence: "row0(M=2) == row0(M=1) token-exactly on the 27B" cannot be
proven on this box until that WMMA variant is fixed (separate kernel-infra
issue), and Qwen3.5-27B-MTP (17.1 GB) does not fit one 16 GB card anyway.
The tiny-model row gate (`qwen35_m_row_parity`) remains the working proof.

### WMMA kernel-load failure fixed; first divergent layer named

`launch_wmma_f16_tn_128x128x32` selected `grim_wmma_f32_tn_128x128x32` for a f32
A, but that kernel is defined nowhere in the tree - the JIT module has no such
symbol, hence `hipModuleGetFunction failed: 500`. The f16-A variant exists. Fix:
always run `grim_cvt_f32_f16` on A before the WMMA launch (same RNE rounding the
phantom fused store would have done), and make the launcher return an error for
f32 A instead of naming a nonexistent kernel. With that, the previously blocked
27B probes run.

`window_decode_parity` on Swift-1.5-Qwen3.8-27B (same-state M=2 window vs two
M=1 steps, per-layer residual dumps):
- row0 top1 agrees, max logit diff 1.60e-1; row1 top1 agrees, max 1.73e-1.
- Per-layer residual comparison at the shared last position: layers 0-9 are
  BIT-IDENTICAL; layer 10 is the first divergence (rel 1.08e-5), growing
  monotonically (layer 20: 1.5e-3, layer 54: 1.0e-2).

Layer 10 is a GDN/recurrent block (interval 4), consistent with Lane B's
tiny-model bisect (ssm_out first). So the first divergent op is inside the GDN
block: the M=2 GDN path reassociates against M=1 by ~1e-5 relative, and the
recurrent state compounds it. Making the M-row GDN kernels reproduce the M=1
accumulation order is the remaining bit-rule work; it is not a one-line bug.

### Re-verified after discovering shared-target-dir binary clobbering

Sharing one CARGO_TARGET_DIR across worktrees let stale binaries run as fresh
(an integration run executed a base-check binary). All workspace crate
artifacts were cleaned (`cargo clean -p ...`) and everything re-verified from
the integration sources:
- grim-speculative: green except the pre-existing e2e red.
- grim-engine lib 153/153, grim-cli lib 241/241.
- GPU gates: mtp_window_kernel_parity 12/12, flash_decode_same_len_same_bits
  1/1, spec_greedy_accept_parity 2/2.
- Qwen3.5-27B-MTP controlled pair (fresh CLI): off `4c38ee36` 9.35 tok/s,
  on `cba3b5f7` 4.10 tok/s (accepted 0.364). Same conclusion.

Correction: the position-mirror experiment produced the SAME hash as the
default (`cba3b5f7`), so it was a no-op, not a partial fix. The frozen mirror
does not influence the computed rows in this run.

### Layer-10 per-op bisect (Swift 27B MTP, GRIM_KDA_STEP_PROBE=1, GRIM_KDA_PROBE_LAYER=10)

M=2 window row 0 vs the M=1 step at the same position/state:

| op (layer 10) | max abs | rel |
|---|---|---|
| conv_x | 0 | 0 |
| conv_raw | 0 | 0 |
| z | 0 | 0 |
| ssm_pre (state) | 0 | 0 |
| alpha | 7.6e-6 | 1.1e-6 |
| beta | 6.1e-6 | 2.6e-6 |
| branch (scan out) | 1.5e-7 | 3.8e-7 |

So the conv is bit-exact and the FIRST divergent op in the GDN block is the
alpha/beta projection (M=2 GEMM reduction vs M=1 GEMV), exactly what the code
comment at the alpha/beta site says. `ssm_post`/`ring_post` are not row-0
comparable (the window processed two rows).

With `GRIM_KDA_STEP_WINDOW=1` (master rowwise switch) the same probe reports
conv_raw/alpha/beta/z/branch ALL bit-identical, and `window_decode_parity`
itself reports row0 and row1 max logit diff exactly 0.0 - the GDN block's M=2
window is bit-exact to two M=1 steps under rowwise.

But the wrapper MTP-on token stream STILL differs from plain decode with
rowwise on (Qwen3.5-27B-MTP, 12 tokens: `cba3b5f7` vs plain `4c38ee36`,
accepted/step 0.36). So after the GDN kernels are exonerated, the remaining
divergence is in the wrapper's verify/commit bookkeeping, not the model math.

### Invalid run to ignore (shell quoting)

An earlier loop run appeared to show `GRIM_MTP=on GRIM_KDA_STEP_WINDOW=1`
matching plain decode (hash `4c38ee36`, 9.15 tok/s). That run was invalid:
zsh does not word-split unquoted `$CFG`, so `env` received one assignment
`GRIM_MTP=on GRIM_KDA_STEP_WINDOW=1`; `mean_accepted_per_step` was null because
the bench's wrapper gate saw an unrecognized mtp mode and did not wrap the
model at all. Never report from unquoted variable expansion in zsh.

### Harness correction: the soak must consume the emitted stream

`greedy_trace` (and the bench loop) pushed only ONE argmax per forward, but the
speculative wrapper emits `accepted+1` tokens per forward. The compared stream
was therefore not the model's stream (it dropped accepted drafts and advanced
`pos_next` by 1 instead of `n_new`). `greedy_trace` now consumes
`session.emitted_token_ids()` (all of them), feeds the last emitted token back,
advances `pos_next` by `n_new`, and pushes each emitted token into the history -
exactly like the engine. `cargo test -p grim-cli --lib` 241/241.

With the corrected harness on Qwen3.5-27B-MTP the soak still reports
`runs=2 divergences=2 hard=2` at the same positions, and the records now show
the real shape: the first accepted window accepted a draft (`accepted_last=1`)
whose row argmax differed from the plain model's token at that position
(ref 248068 with margin 0.77, mtp 8556). `GRIM_KDA_STEP_WINDOW=1` produces the
IDENTICAL stream, even though the same switch makes the model-level M=2 window
bit-exact in `window_decode_parity`. So the remaining divergence is not the
M-row GDN math; it is state/bookkeeping in the wrapper around the verify
(KV/position/recurrent commit), still open.

### ROOT CAUSE CONFIRMED: the M=2 graph replay, not the eager verify

With the corrected harness (consume `last_accepted_tokens` rows) on
Qwen3.5-27B-MTP, greedy, f32 KV, the same two-run soak gives:

| verify path | soak result | accepted/step |
|---|---|---|
| M=2 graph replay (`mtp.forward_m2_graph`) | 2/2 runs HARD divergences | 0.36 |
| eager M=2 forward (`target.forward([base, draft])`) | **0 divergences** | 0.57 (0.71 with GRIM_KDA_STEP_WINDOW=1) |

So the p2 divergence is the lazily-captured M=2 graph replay, whose rows are
not bit-equal to M=1 (the pre-existing "M=n graph RED seq>1" defect). The
eager window is lossless on this checkpoint while genuinely accepting drafts.

Fix (committed): the graph attempt in the non-opt-in branch is gone; eager is
used unless `GRIM_DECODE_GRAPH_M2` opts in (`use_m2_graph`) or the replay ring
is active. This matches the documented "OPT-IN until the M=n graph parity gate
is green".

Still open: the 500-run soak matrix, K8V4 arm, and the bench-speed rows for the
release gate (GRIM_MTP stays off until they pass).

### Correction: the eager path is NOT lossless on a varied corpus

The earlier "0 divergences eager" soak used ONE prompt repeated 25 times -
greedy decode is deterministic, so that was one distinct sample, not 25.
Re-running 25 runs over the default multi-prompt soak corpus (greedy, f32 KV,
Qwen3.5-27B-MTP, eager verify):

`runs=25 divergences=17 near_tie=2 hard=15`

First examples: token index 7/17/4, positions 24-32, reference margins
0.77/4.56/1.73, accepted_last=2. So the M=2 graph replay is worse (2/2 Hard at
12 tokens) but NOT the only cause: the eager verify still flips tokens at
longer contexts. The root cause remains open; the "confirmed" claim above is
retracted.

### Strongest rowwise variant still diverges: the wrapper bookkeeping is the remaining fault

5-run slice of the corpus reference on Qwen3.5-27B-MTP, greedy, f32 KV:

| config | divergences |
|---|---|
| eager M=2 verify | 17/25 runs |
| + GRIM_KDA_STEP_WINDOW=1 (rowwise all ops) | 15/25 |
| + GRIM_MTP_ROWWISE_BLOCK=1 (each window row as a literal M=1 block pass) | 3/5 |

Even running each window row as a separate M=1 block pass does not make the
wrapper's token stream match plain decode, while the same-state model probe is
bit-exact. So the remaining fault is in the wrapper's step bookkeeping
(state/commit/position/draft-position around verify), not in the model kernels.
Also fixed along the way: rustls now uses the ring provider, so aws-lc is out
of the dependency graph and the CLI links and runs normally
(crates/grim-server Cargo.toml, commit c31b695d).

## Audit: SpeculativeCausalLm MTP step state machine (2026-12-09)

Scope: `decode_one`, `decode_tree`, `decode_native_mtp` and its helpers
(`speculative_wrapper.rs`), checked against the invariants
I1 state after k accepts == plain decode of base+drafts[0..k];
I2 pos == kv len == committed tokens; I3 next base = last emitted at
base+1+k; I4 rejected rows leave no trace; I5 next draft conditioned at the
bonus position; I6 emitted rows match emitted tokens.

### Findings

1. HIGH - inconsistent bonus position for the next draft.
   `qwen35_mtp_adapter.rs::predict_multi_after_forward` sets
   `bonus_pos = positions.last()` (line ~142), while `enqueue_chained_draft`
   sets `bonus_pos = positions.last() + 1` (line ~390). After a window
   `[base@p, draft@p+1]` the bonus token sits at p+2, so the +1 form is right
   and the re-draft in the 1-pass path is one position low (violates I5).
   Effect measured: low acceptance (0.36-0.57) and a poisoned nextn pos_log.
   This does not by itself change emitted tokens.

2. HIGH - the wrapper stream still diverges when each window row is a
   literal M=1 block pass (`GRIM_MTP_ROWWISE_BLOCK=1`: 3/5 runs), while the
   same-state model window is bit-exact (d_m2: 0 flips, median 0.0). The fault
   is therefore in the wrapper's spec bookkeeping (accept, extract, commit,
   pending-draft lifecycle), not in the model kernels.

3. MED - no wrapper-level stream test exists. The gates cover model rows
   (`qwen35_m_row_parity`), pure verifier math (`point_mass_verify`) and
   ledger math (`step_ledger`), but nothing asserts that the wrapper's
   MTP-on token stream equals plain decode on a controlled model. This is the
   missing regression gate (mtp-tuning skill: prove continuation after
   publication, not just immediate logits).

4. MED - `session.current_pos()` mirror can freeze after accepted windows.
   Measured on the graph path: base_pos stayed 8 while nextn bonus_pos advanced
   10-13. The eager path is kept right by `Qwen35::forward`'s
   `advance_pos(seq_len)`, but the graph path advances only under
   `use_m2_graph`.

5. MED - device KV rollback on reject is a no-op in the 27B runs: the KV
   lives in per-layer caches, so `session.kv_mut()` is None and
   `rollback_to` never runs. Recovery depends on `restore_recurrent_state`,
   whose KV-row capture is off by default (GRIM_HYBRID_PREFIX). The post-restore
   base re-forward overwrites the stale rows, so this may be benign - unproven.

6. LOW - the replay-ring path requires graph-served verify; the eager default
   keeps the graph only when `replay_ring.is_some()`.

### Recommended next slice

Write the wrapper-level stream gate on the synthetic Qwen35
(`tests/common/qwen35_synth.rs` + `Qwen35MtpAdapter` + `SpeculativeCausalLm`):
many short prompts, greedy, assert MTP-on stream == MTP-off stream; then fix
finding 1 and re-run. That reproduces the 27B failure on a fast, cheap model.

### Audit finding 1 refinement (after the strata/basalt/radiance comparison)

strata documents the vLLM nextn-cell convention: cell i pairs the trunk residual at
position i with the token at i+1, at rope position i, and predicts token i+2. Under that
convention `bonus_pos = positions.last()` (grim's `predict_multi_after_forward`) is the
correct form, so the suspect is `enqueue_chained_draft`'s `+1`, not the 1-pass re-draft.
The comparison is docs/mtp_bookkeeping_comparison_2026-12-09.md.

### S3.3 diagnosed: a row-variance flip, plus a real rp delegation bug found and fixed

First divergent step of the rp=1.1 arm (run 00): fed=248068 at pos 15; the
wrapper's window row argmax is 271 while the plain M=1 row argmax is 198
(top-2 margin 1.23). The history is identical across arms, so the penalty is
not the cause: the M=2 row itself differs from the M=1 row (the quantified row
variance, mean 0.19 / max ~1.15).

Along the way, a REAL bug: `Qwen35Session` did not delegate
`repeat_penalty`/`set_repeat_penalty` to `inner`, so it inherited the trait's
no-op default - every caller that set a repeat penalty on a Qwen35 session
(the soak, `--repeat-penalty`) had it silently ignored by the wrapper's
penalty-aware accept branch (which was therefore dead code). Fixed by adding
the two delegations (qwen35.rs, SessionT impl). With the fix the branch runs
(`[penalty-engaged]`, emitted penalty-adjusted rows), and the S3.3 flip is
unchanged - it is the row-variance class, not the penalty.

### rp arm with the exact window: the Am-1 guard fires

`GRIM_MTP=on GRIM_SPEC_COMMIT_PLANE=1 GRIM_MTP_ROWWISE_BLOCK=1` on the rp=1.1
reference errors with `nextn position 58 is ahead of the trunk frontier 51`
(the Am-1 guard in nextn_bonus_pos). So in that combination the draft claims a
position 7 tokens ahead of what the trunk has committed - a real desync, not a
margin flip. This also re-reads the earlier block-rowwise soak result (3/5
Hard) as the same class of desync rather than row variance alone.
The guard is deliberately NOT suppressed. The rp arm stays FAIL.

## 2026-12-10 session: the first-reject HARD divergence was `set_pos` being a no-op

Reproduced on Qwen3.5-27B-MTP (ctx 505, default Q8_1 KV, plane ON): a HARD
divergence at token 22, reference margin 7.64, identical with the plane off and
with `GRIM_MTP_ROWWISE_BLOCK=1`. Not numerics - bookkeeping.

Root cause: `SessionT::set_pos` has a default NO-OP body (`session.rs:48-50`).
`Qwen35Session` forwarded `current_pos`/`advance_pos` but never `set_pos`, so
the wrapper's post-reject rewind `set_pos(base + 1 + accepted)` was silently
dropped. The trunk stayed at the window end, the next forward wrote KV one row
ahead, and the stream flipped at the first reject. (Same family as the
`repeat_penalty` delegation bug above - the wrapper only works if every
delegation it relies on is real.)

Second bug found while localizing it: `plain_step_after_draft_disable` (the
depth authority's d=0 step) emitted ONE logits row but left the previous
verify count in `last_accepted_tokens`, so the caller consumed two rows from a
one-row tensor and duplicated a token. Both fixed, both with mutation-proven
regression tests.

### After the fixes: what remains is row numerics only

- 8-run default-corpus soak (default window): 1 divergence, run 5, token 6,
  margin 0.079 - the M=2 row-variance class (the strict bitwise window is clean
  at all 8 boundary positions now that `out_proj` defaults to the row-wise M=1
  kernel).
- Same 8 runs with `GRIM_MTP_ROWWISE_BLOCK=1`: 0 divergences.
- The speed rows must be re-read on the DEFAULT KV: the 2026-12-09 rows used
  `GRIM_KV_ARENA=f32` only because graph capture panicked on Q8_1, but the
  eager path does not capture. On the default Q8_1 arena the f32-only row
  variance disappears: ctx 505 output hash equals plain exactly and MTP runs
  1.14x (median of 3) instead of 0.86x.

## 2026-12-10 (later): repeat-penalty history was empty; Q8_1 row variance remains

`Qwen35Session` also failed to forward `push_generated`/`generated_history`
(trait defaults: no-op/empty), so the wrapper's repeat-penalty history was
always empty. With rp=1.1 the wrapper's penalty was a silent no-op while the
plain arm applied it: 25/25 runs diverged at token 2 (ref 198 vs 271). After
the delegation fix the rp arm is 6/25, all the same near-tie class as below.

The remaining rp flips and the 123 near-tie flips in the 500-run Q8_1 soak
share one signature and one set of exclusions (all measured on
Qwen3.5-27B-MTP, 24 tokens):
- literal M=1 rows (`GRIM_MTP_ROWWISE_BLOCK=1`): 0 divergences;
- row-wise GDN scan/conv/alpha/head/out_proj: still flips;
- per-row quant GEMV incl. Q4_K (`GRIM_MTP_WINDOW_MULTI=0`): still flips;
- deterministic attention split count: still flips;
- **K8V4 KV: 0 divergences over 100 runs** (the same prompts included).
So the residual is in the Q8_1 M-row attention kernel's row handling - the
one op in the window with no exact per-row switch. It is a near-tie class
(reference margin < 0.05 in every Q8_1 record), not a state bug: 0 HARD
divergences over 500 runs.

## 2026-12-10: MTP now defaults the KV arena to K8V4

Because the Q8_1 M-row residual is the last open class and K8V4 is exact over
the plan's 500-run soak, `kv_arena_format_qwen` returns K8V4 when MTP is
enabled and no KV format was chosen explicitly (see
`mtp_kv_arena_default`). An explicit `GRIM_KV_ARENA` / `GRIM_KV_DTYPE` /
`GRIM_F16_KV` still wins, and plain decode keeps Q8_1.

## 2026-12-10: Q8_1 arena attention - row 0 of an M=2 launch is not its M=1 launch

Kernel-level gate `q81_arena_attention_m2_rows_bitwise_equal_m1`
(`crates/grim-backend-rocm/tests/q81_kv_arena_parity.rs`, 24 heads / 4 kv /
hd 256, kv_len 300): row 0 of a `steps=2` launch differs from a `steps=1`
launch at the same absolute position in **6144/6144** elements (max 2.1e-3).

Cause: the GQA shared split-K kernel (`grim_qkv_attention_dev_q81_gqa_splitk`)
partitions the KV range over `total = *total_dev + steps` - every row of the
call - so row 0's split boundaries are a function of `base + 2`, not
`base + 1`. Each row masks with its own `q_hi`, so the values are causal but
the partial-softmax triples fed to the combine come from different ranges.
Row `M-1` is the only row that matches M=1.

Fix: the eager 2-row Q8_1 window now defaults to one M=1 attention launch
per row (`GRIM_KDA_ROWWISE_ATTN`, default ON, `=0` restores the batched
launch) - the graph path already defaulted to rowwise for batch 2 for the
same reason. Cost measured as noise.

Still open: the near-tie flips in the 500-run Q8_1 soak are all at kv_len
< 64 (pos 26/38/41), below the split-K gate, so they are a SECOND source
in the plain per-row kernel path that this fix does not reach. Under the
K8V4 MTP default the 500-run soak is clean.

## 2026-12-12: the multi-run soak was measuring a cross-session state leak

Every earlier soak in this doc ran MANY runs in one process on one model wrapper.
The M=2 decode graph and the nextn draft cache live on the WRAPPER, not the
session, and nothing reset them when a new session started: each run inherited
the previous run's KV cursor and position log. Proof: the hash-table prompt is
clean alone (`runs=1 divergences=0`) and flips on its first verify window when
run after another prompt. All multi-run HARD verdicts before this date are
therefore contaminated and must not be quoted as MTP defects.

Fixes (worktree, uncommitted):
- `Qwen35::reset_session_state` (decode_graph.rs), called from
  `SpeculativeCausalLm::decode_native_mtp` at session position 0: the graph
  cursor returns to 0 so the next window reseeds from the eager KV, and the
  nextn cache is dropped.
- `seed_kv_arena` (decode_graph_buffers.rs): asymmetric formats (K8V4) give V a
  narrower row (20 B/32 vs K's 36) - the V copy now uses the V arena's own row
  extent and byte count instead of K's. Only Int8/Int4/Int2V4 have f32 scale
  sidecars; K8V4/Q8_1/WhiteCrow/KVQ/FP4 carry inline scales and no longer demand
  one when seeding.
- 1-pass call site: the verify was gated on the replay ring while
  `use_m2_graph` (default on) gated the commit, so the graph was never called
  but its commit was required. Both now key on `use_m2_graph`.
- No-pending-draft serial step: it ran an eager trunk forward over the
  graph-adopted KV; it now goes through `plain_step_after_draft_disable`.
- The d=0 plain-decode bypass replays the graph at batch 1, which does not
  reproduce the captured state updates (forced-reject soak flips at pos 24;
  clean with min depth 1). With a graph attached the depth authority is clamped
  to >= 1.

Result - Qwen3.8-27B GSQ-RCO IQ3_XXS, K8V4, graph verify, depth 1 (M=2 window),
4 runs x 32 tokens: `runs=4 divergences=0 near_tie=0 hard=0`, and a debug run
shows 321 accepted windows (non-vacuous).

Depth 2 (M=3 window) still diverges after full-accept windows, identically
across configs. `grim_qkv_attention_dev_k8v4_gqa_splitk` / `_q81_gqa_splitk`
now derive each query row's split range from its own `q_hi` (a row's partial
triple is then exactly its M=1 launch's), but `GRIM_KDA_STEP_WINDOW` and
`GRIM_MTP_ROWWISE_BLOCK` are inert in the captured graph, and replaying the
accepted prefix instead of trusting the in-place commit changes nothing. The
remaining M=3 error is in captured M-row kernels/state updates that cannot be
switched per row - open.

## 2026-12-12: M=3 root cause - K8V4 split-K attention never launched the row tiles

The M=3 window's third verify row was never computed. `grim_qkv_attention_dev_k8v4_gqa_splitk`
walks `4 waves x MAX_Q_PER_WAVE(3) = 12` q rows per CTA in `blockIdx.z`, but
`launch_qkv_attention_dev_batch_k8v4` launched grid z = 1. At M=3, q_per_kv=6 gives n_q=18,
so qi 12..17 (the whole last row) were skipped and their split-K partials kept stale
scratch. M=2 has n_q=12 - exactly one CTA - which is why depth 1 was lossless and depth 2
was not. Fixed in this worktree (main already carried the same fix from an earlier session:
`q_tiles = ceil(n_q/12)`).

Gates added and now GREEN:
- `q81_kv_arena_parity::q81_arena_attention_m2_rows_bitwise_equal_m1` - 0/6144 differ on
  every row. It had been RED for harness reasons, not kernel reasons: it passed steps=1
  while seq_len=steps (comparing different positions), and uploaded one q row for a
  multi-row launch. Its old verdict is retracted.
- `q81_kv_arena_parity::k8v4_attention_m_rows_bitwise_equal_m1` - hand-built K8V4 arena;
  rows bitwise equal at M=2 AND M=3 after the grid fix (before it, M=3 row 2 differed in
  5964/6144 elements, max 15).
- `q6k_head_parity::q6k_head_m3_rows_equal_m1` - the LM head is row-invariant (0.0 diff on
  all three rows at the head shape).

After the grid fix the depth-2 soak's first divergences moved from token 4/16 to token
9/26 with reference margins 0.21-0.36 - the remaining near-tie row-variance class, no
longer whole-row garbage. The per-layer bisect (row 0 residual dump, graph vs eager M=1)
is the tool for the rest: `GRIM_ROW_DUMP_DIR` + `GRIM_ROW_DUMP_POS` on both arms.

### 2026-12-12: eager M-row bisect - the residual is GDN-block reassociation, not a kernel bug

Method: a 3-token prefill (one seq_len=3 forward) vs three sequential M=1 steps of the
SAME tokens, comparing per-layer residuals with `GRIM_ROW_DUMP_DIR` (row dumps added to
`Qwen35::forward` and the graph tail; the soak gained `GRIM_SOAK_FORCE_TOKENS` for
teacher-forcing, without which the sequential arm generates its own tokens and the
comparison is apples-to-oranges - it "matched" row 1 only because the model happened to
predict the same token).

Result (27B GSQ-RCO IQ3_XXS, K8V4): layers 0-1 bitwise equal; layer 2 is the first
divergent residual, rel 3.5e-5..1.3e-4 per row. That magnitude is fp32 reduction-order
noise from the M-row kernels, not a wrong-row/wrong-mask defect (which reads 1e-1..1e1,
see the K8V4 grid bug above). It compounds over 64 layers and flips greedy tokens only
where the reference margin is small - the near-tie class.

So the remaining M=3 soak flips are the expected consequence of non-bitwise M-row
kernels, not another hidden bug. Closing them means either per-row launches for every
GDN/FFN op in the graph (bitwise, at extra weight reads) or bit-invariant M-row kernels.

### 2026-12-12: per-op dump of layer 1 at seq_len=3 vs 3x M=1

`GRIM_EAGER_KDA_DUMP=1 GRIM_EAGER_KDA_DUMP_LAYER=1`, teacher-forced tokens
(`GRIM_SOAK_FORCE_TOKENS`), comparing row r of the 3-row prefill against the step at pos r:

| op | worst row diff |
|---|---|
| xnormed_t (post-Hadamard) | 0 |
| qkv | 0 |
| z gate | 0 |
| alpha | 2.6e-6 |
| beta | 5.1e-6 |

alpha/beta are the first non-bitwise ops at M=3 - the same numbers the audit measured at
M=2 (2.4e-6 / 3.0e-6). With `GRIM_KDA_STEP_WINDOW=1` the residual is bitwise through 3
layers, so the per-row path closes them; the next difference is then in layer 3 (the first
attention layer), where the eager attention uses a different kernel than the graph's gated
K8V4 launcher.

The head-norm gate needs no M-row gate: `grim_kda_gated_delta_rule_norm_gate` has no batch
dimension and `kda_fused_step_into_with_ckpt` launches it once per row in a `for t in
0..batch` loop, so every row runs the M=1 kernel. (Oddity, benign: `acc`/`S` pointers are
not row-advanced in that loop while conv/alpha/beta/z/branch are; `acc` is scratch and the
real per-row output is `branch`.)

## 2026-12-12: depth-2 soak LOSSLESS in the eager rowwise configuration

The bisect was driven to closure one op at a time, each named by the per-op dump at the
first divergent layer, each fixed with a measured before/after:

| op | measurement | fix |
|---|---|---|
| rowwise gate | all switches dead at seq_len != 2 | `rowwise_op_enabled` covers the 3-row window |
| GDN `qkv` | layer 2 row 2: 0.0258 abs / 5e-3 rel while alpha/beta/z were exact | per-row path wired |
| per-row attention KV bound | at M=3 row 1 attended row 2's slot (`if t == 0 { kv0 } else { total_kv }` is M=2 logic) | `live_rows(pos + 1 + t)` |
| per-row attention reach | limited to `seq_len == 2 && Q8_1` | M=3 and K8V4 |
| GDN `z` gate | layer 5 row 0: 0.0307 abs / 3.5e-3 rel | per-row path wired |

Bisect progression (teacher-forced 3-row prefill vs 3 sequential M=1, first divergent layer):
2 -> 3 -> 4 -> 6 -> **19** (rel 2.7e-4 -> 2.1e-5).

End-to-end: `GRIM_DECODE_GRAPH_M2=0 GRIM_KDA_STEP_WINDOW=1`, 4 runs x 32 tokens:
`runs=4 divergences=0 near_tie=0 hard=0`. MTP at M=3 is lossless on this configuration.

The production graph path still reports 4/4: it carries its own rowwise arms and does not
consult the eager switches, so the graph is now the only remaining gap - and its arms
already cover qkv/alpha/beta/gate/ssm_out/attn_out/FFN while its per-row attention pair
is still `batch == 2` only (line ~4683).

### 2026-12-12: graph path status after the rowwise port

The graph's own arms (qkv, alpha, beta, z, ssm_out, attn_out, FFN) were re-measured at the
divergence position: their outputs are unchanged when the arms run, i.e. they were already
bit-exact. The graph still first differs from the eager M=1 reference at the residual
entering layer 1 (pos 22: 1.87e-2 abs / 1.7e-3 rel) - a magnitude far above the eager
rowwise path's residual (2.1e-5 rel, first difference at layer 19), so the graph's
remaining difference is NOT a named non-rowwise op. Every individually gateable component
(head, Q8_1/K8V4 attention rows, KV append bytes, FFN rows, scan, conv, commit/rollback)
measures exact in isolation, which points at accumulated state drift across windows from
the captured kernels' reduction order.

Configurations proven today:
- eager + master rowwise: depth-2 soak `runs=4 divergences=0` (LOSSLESS).
- production graph: `runs=4 divergences=4`, reference margins 0.21-0.36 (near-tie class).

### 2026-12-12: KV arena comparison at the isolated window - history exact, difference is kernel-variant

Layer-3 KV arena prefixes (first 64 KiB), isolated M=3 window at pos 22 vs the eager M=1
step at the same position: K differs first at byte 26496 = row 23, V at 14720 = row 23
(K row 1152 B, V row 640 B). Row 23 is the FIRST DRAFT row, so every row the base token
attends - the whole history 0..22 plus the base's own row - is byte-identical.

Therefore the attention output difference (1.14e-2 pre-gate) is NOT KV history drift and
NOT the projections (q_rope 2.6e-6, k_rope 7.7e-7, v 0). The eager arm and the graph arm
serve this layer through different attention variants at M=3; the graph's K8V4 split-K
launch is the one proven row-bitwise by its kernel gate, so the eager M=3 path is the one
that deviates from its own M=1 kernel. That matters for the soak only in that the
reference arm's M=1 rows are exact either way.

### 2026-12-12: eager vs graph attention are different kernels; aligning them is not a one-liner

`shared_attention::fused_or_scalar_attention_k8v4_arena_device` (the eager M-row
arm) calls `qkv_attention_k8v4`, which for short windows launches
`grim_qkv_attention_k8v4_decode_v2` - NOT the `grim_qkv_attention_dev_k8v4_gqa_splitk`
the decode graph runs. So an eager-vs-graph M=3 attention diff compares two
implementations, which is why the pre-gate output differed (1.14e-2) with identical
KV (rows 0-22 byte-identical) and rounding-level q/k/v.

Aligning the eager entry to the split-K launcher was implemented and faults on first
use from that entry (GPU coredump) - the graph calls it with device scalars and
graph-owned buffers, so the eager wiring needs its own launch setup. It is now
opt-in (`GRIM_K8V4_SPLITK_EAGER=1`, faults) and the default is the previous eager
kernel; the depth-2 graph soak is unchanged at 4/4.

### 2026-12-12: the graph FFN rowwise arms live in Qwen35Block, and are blocked on act staging

An earlier "FFN rowwise measured no change" was vacuous: it was implemented in `impl
LlamaBlock`, which never runs for Qwen35. The real Qwen35 FFN graph path is in
`impl Qwen35Block` (~5128-5470). Porting the per-row arms there makes the M=2 graph
decline to capture:

`linear_decode[ffn.gate @ layer 0]: tensor shape mismatch: expected [1, 5120], got [1, 17408] (act [1, 17408], weight [17408, 5120], out [1, 17408])`

The shared Q8_1 staging buffer is sized for the widest activation, but each per-row
linear requires a staging view of exactly its own `[rows, k]`. Fix path: give the rowwise
FFN its own correctly-shaped staging buffers (per k), or slice the shared one. Until
then the arms are behind `GRIM_FFN_ROWWISE=1` (off) and the graph soak is at its
baseline 4/4.

### 2026-12-12 (later): exact-shape FFN row scratch; the arm still computes wrong values

`FfnRowScratch` (per layer: `[1,hidden]` in, `[1,inter]` out, `[1,inter]` in, `[1,hidden]`
out, and `[1,k]` Q8_1 staging for k=hidden/inter) removed the shape-mismatch decline: the
gate/up/down row emissions now capture. But with `GRIM_FFN_ROWWISE=1` the soak flips on the
VERY FIRST window (token 1, margins 0.84/0.37) on every run, i.e. the per-row FFN values are
wrong, not merely non-bitwise. Bypassing the fused silu+q81 staging branch (it leaves
`activated_buf` stale, which the rowwise down reads) did not change that, so the defect is
elsewhere in the row path (candidate: the residual-2 fusion reading `norm_buf` rows that the
rowwise down writes).

The eager rowwise FFN IS correct (`GRIM_KDA_STEP_WINDOW=1` soak is lossless), so the graph
arm has to be made to match it. The arm stays behind `GRIM_FFN_ROWWISE=1` (off) and the graph
soak is at its baseline.

### 2026-12-13: exact flow trace - the verify (batch=3) never runs the FFN launch body

Branch markers at the Qwen35Block FFN entry, the silu chain, the plain gate/up arm and
the slot-19 gate, attributed by batch:

- entry trace: fires at batch=1 AND batch=3 for every layer;
- silu chain / dump gate / plain gate-up arm: **128 lines each, ALL `batch=1 rw=false`** -
  the batch=3 executions reach the FFN entry and then never execute the silu or the
  projections before it.

So the per-row FFN arm added at that site cannot affect the verify pass, and every
"rowwise FFN measured no change" result is explained: the verify's FFN is computed by a
different execution path (the multi-row/capture path), not the launch body around
qwen35.rs 5128-5392. The next step is to trace WHERE the batch=3 FFN work is issued -
the entry is reached, so the enclosing block must dispatch it elsewhere (IR walk vs
capture emitter), which is a control-flow map of `forward_graph_with_hadamard_and_loras`
rather than more value debugging.

### 2026-12-13: the rowwise FFN value bug was a stale `activated_buf`

Brace-nesting map of the Qwen35Block FFN: the silu-mul lives INSIDE the plain
gate/up arm (nested in the `fused_residual_ffn`/projection elses), while the down
projection is a sibling that always runs. So with `GRIM_FFN_ROWWISE=1` the rowwise
gate/up wrote `gate_buf`/`up_buf` rows, no silu-mul ran, and the rowwise down
consumed the PREVIOUS step's activations - the first-window token flips.

Arm markers attribute it exactly: `T-arm-rowwise` 128x at batch=3,
`T-arm-fused-silu` never; the silu-chain/dump-gate markers are inside the plain
arm, which is why they showed only at batch=1.

Fix: the rowwise arm applies `silu_mul_into` itself. Measured after the fix:
- depth 2: 4/4 divergences -> 2/4 (remaining two both at pos 23, margin 0.208)
- depth 1: 0/4 (unchanged)
- with the master rowwise switch too: same 2/4

The arm stays behind `GRIM_FFN_ROWWISE=1` until the last two are understood.

### 2026-12-13: M=1 verify path - position mirror fixed, row 0 still differs from eager

After the session-position fix (the M=1 arm advanced the graph cursor but not the session
mirror, so the next draft was one position ahead of the trunk - the Am-1 guard error), the
M=1 verify path runs. Probed at the first window (pos 8, ocean prompt):

`m1logits_p000008.bin` vs eager `logits_s1_r0_p000008.bin`: max |diff| 3.67e-1
(rel 1.8e-2), top-1 agrees (248068). So the base row of the M=1 graph replay is not the
eager M=1 row either - same class as the M=3 window residual, not a token/KV-length mixup.

Configurations today: eager+rowwise lossless (0/4); graph window 2/4 (FFN rowwise);
graph M=1 verify 4/4 before the fix, position error after.

### 2026-12-13: M=1 verify path - KV bytes exact, KV LENGTH lags the trunk

Probe after the base replay of each M=1 verify window (`layer_totals[3]`, the scalar the
attention reads):

| base_pos | layer_totals[3] | expected | lag |
|---|---|---|---|
| 8 | 9 | 9 | 0 |
| 10 | 11 | 11 | 0 |
| 12 | 12 | 13 | 1 |
| 14 | 13 | 15 | 2 |
| 16 | 15 | 17 | 2 |

The arena BYTES at pos 8 are byte-identical to eager (0/65536 for K and V), so the seeding
is correct and the drift is the length scalar: accepted rows are not reflected in
`layer_totals`, so attention reads a shorter KV than the trunk frontier. That is the
mechanism behind the M=1 verify base-row drift (m1logits rel 1.8e-2 at pos 8). Next: find
where the M=1 arm should advance `layer_totals` (the commit path does it for M=2 via
`write_layer_totals`).

### 2026-12-13 (later): M=1 verify path - position fix landed, row 0 still wrong

- Session-mirror fix (`advance_pos(1 + accepted_count)` in the M=1 arm) plus extending
  the d=0 bypass clamp to `m1_verify_enabled()`: the Am-1 guard error is gone and the path
  runs. The d=0 bypass was the suspected extra advance: `plain_step_after_draft_disable`
  only serves through `graph_m2`, so under M=1 verify it eagerly forwards (session
  advances, graph cursor does not).
- Still 4/4 at the FIRST window against the 4-run reference (e.g. run 2: ref 248068 vs
  760, margin 0.84). At pos 8 the KV bytes are byte-identical to eager and the KV length
  is correct (9), and the row-0 logits differ by rel 1.8e-2 - so the remaining difference
  is in the M=1 graph's captured kernel path (kernel selection at replay), not seeding,
  not KV length at that position.
- Open: name the captured kernel in the M=1 graph whose replay differs from eager at
  seq_len=1 (candidates: attention launch variant, Q8_1 dequant arm, norm/quant fusion).

## 2026-12-20: p2 root cause - the verify window's M-row kernels; exact window is the default

Owner: p2 HUNT. Worktree `/tmp/p2-hunt` (`hunt/p2`), Qwen3.5-27B-MTP Q4_K_M,
2x RDNA4 (RX 9070 XT + RX 9060 XT), K8V4 KV, greedy, `flock /tmp/grim-gpu.lock`.

### Reproduction and first-divergent-position dump

Prompt 2139 tokens (repeated prose), 256-token greedy decode, depth 1
(`GRIM_MTP_DEPTH=1`). Plain reference vs MTP:

```
{"run":0,"token_index":99,"pos":2238,"ref_token":271,"mtp_token":264,
 "ref_top2_margin":0.19665337,"accepted_last":2,"kv_len":2239}
```

`accepted_last=2` is `emitted = accepted_count + 1` with `accepted_count=1`,
so the window accepted its draft - the arm is not vacuous. The window that
emitted the divergent token (`GRIM_MTP_DEBUG=1`):

```
[window] base_tok=1204 base_pos=2237 verify_len=1
[verify-row] base_row=0 argmax_by_row=[264, 24197] drafts=[264]
[serial-debug] base=1204 draft=264 row0argmax=264 accepted=1
[mtp-debug-1pass] depth=1 drafted=1 accepted=1 emitted=2 greedy=true
```

Emitted ids were `[264, 24197]`: row 0's argmax and the bonus row's argmax.
There is no override to find: greedy verification emits no ids of its own
(`verify_accepted_count` returns the target rows' argmaxes; the emitted-id
path, the penalty path (`rp=1`) and the bonus row are all consistent), and the
bonus row is the target's argmax at row `accepted`. The SERVED row is wrong:
plain decode's row at the same prefix has argmax 271, the MTP row has 264.

### Per-layer localization (graph row 0 vs eager M=1, pos 2237)

`GRIM_ROW_DUMP_DIR` + `GRIM_ROW_DUMP_POS=2237`: the eager arm writes
`e{layer}_s1_p002237.bin` (residual entering layer i), the graph arm writes
`g{layer}_p002237.bin` (layer_input[i] row 0).

- layers 0-1: BITWISE EQUAL;
- layer 2 input: first divergence, max_abs 4.09e-4, rel 3.88e-4;
- compounds monotonically: rel 2.6e-3 at layer 10, 6.8e-2 at layer 37,
  1.32e-1 at layer 63.

Layer 2 is a GDN block (full attention at `(i+1) % 4 == 0`, i.e. 3, 7, ...),
so the first divergent value is layer 1's GDN output. This is the documented
M-row reassociation (fp32 reduction order of a batched kernel vs the M=1
GEMV), not a mask or wrong-row defect - the magnitude is 1e-4, not 1e-1.

### Variant table (2k prompt, 256 tokens, depth 1)

| variant | result |
|---|---|
| graph verify (previous default) | HARD at token 99, mtp 264 |
| eager verify, default switches | HARD at token 99, mtp 424 |
| eager + `GRIM_KDA_STEP_WINDOW=1` (master rowwise) | **0 divergences** |
| graph + `GRIM_KDA_STEP_WINDOW=1` | HARD at token 99, mtp 264 (switch inert in the captured graph) |
| `GRIM_MTP_ROWWISE_BLOCK=1` | HARD at token 99, mtp 264 (inert in the graph) |
| graph + `GRIM_FFN_ROWWISE=1` | HARD at token 99, mtp 264 |

Single-op ablation at 100 tokens (eager): `ALPHA=1` alone and `OUT_PROJ=1`
alone matched all 100 tokens; `SCAN`, `CONV`, `ATTN_QKV`, `ATTN_OUT` alone did
not (HARD at 99). One run per arm - the master switch is the only arm with a
256-token proof, so it is what the fix uses.

### Root cause

The verify window's M-row forward does not reproduce the M=1 rows. The
reassociation is intrinsic to the batched kernels; the per-op rowwise
switches are the documented exact path, and the captured M=2 graph cannot
honour them (it has its own arms for alpha/beta+gate/ssm_out/attn_qkv/
attn_out only, and ignores the env master). The wrapper nevertheless
defaulted to the graph, so MTP was served by rows that are not the target's.
At depth 2 the window also left the bitwise token-serial KDA path:
`GRIM_KDA_STEP_PARITY_MAX` defaulted to 2, so a 3-row window ran the chunked
scan with a different reduction order.

### Fix

- `speculative_wrapper.rs`: the verify runs the eager window by default with
  the exact per-row path armed; the captured graph is opt-in via
  `GRIM_MTP_VERIFY_GRAPH=1` (the replay-ring path still requires it).
- `qwen35.rs`: a process-wide exact-verify flag (`set_exact_verify_window`)
  read by `rowwise_op_enabled`, covering 2..=5 rows (the whole native MTP
  window), and `GRIM_KDA_STEP_PARITY_MAX` raised to the window width in that
  window. The explicit `GRIM_KDA_ROWWISE_<OP>=0` ablation escape still wins.
- Position mirror: the full-accept graph commit carries the cursor to the
  session position, and a RELEASE-mode check (`check_graph_position`, an
  `Error::Session`, not a `debug_assert`) verifies
  `graph.buffers.current_pos == session.current_pos()` after every verify
  step. Without the carry-forward the cursor lags the session by the window
  length after every full accept (it is re-anchored at each window start), so
  the check would fire on the first full-accept window; with it, the check
  passes on the opt-in graph path (measured: `GRIM_MTP_VERIFY_GRAPH=1` soak
  runs exit 0 with no `position mirror desync` error - the graph still
  diverges numerically, which is why it stays opt-in).

### Gates (Qwen3.5-27B-MTP Q4_K_M, K8V4, exact window)

| gate | result |
|---|---|
| m=2 (depth 1), 25 runs x 96 tokens | **0 divergences** (0 HARD), accepted/step 0.96 at 2k |
| m=3 (depth 2), 25 runs x 96 tokens, pre-step-parity build | 0 HARD, 12 near-tie (margins 0.0017 / 0.0336), accepted/step 1.85 at 2k |
| m=3 (depth 2), 25 runs x 96 tokens, with step parity | **0 divergences** (0 HARD), accepted/step 1.85 at 2k |
| 2k-context 96-token hash, plain vs depth 1/2/3 | all `54ddef42...` (equal) |
