# Grim MTP + Decode Max-Performance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Max decode tok/s with MTP on Qwen3.5 27B (RDNA4, ROCm) while output stays token-exact to plain decode, so MTP can be flipped to default only after evidence.

**Architecture:** Measure first (baseline + step ledger). Prove losslessness (row-invariance, soak). Fix exactness gaps found in reviews. Then speed work, each task gated by a go/no-go number from the ledger, each behind an env flag, default off. No CUDA code ported; only contracts and algorithms from reviews.

**Tech Stack:** Rust, HIP (gfx1200/gfx1201, wave32), crates `grim-speculative`, `grim-models-transformer`, `grim-backend-rocm`, `grim-engine`, `grim-cli`, `grim-core`.

**Spec:** the three reviews dated 2026-12-09 (`basalt-review`, `paiton-vllm-plugin-review`, `radiance-review`) + `crates.zip` as of 2026-12-09 + owner goals (top RDNA engine, beat Ollama/llama.cpp decode tok/s and TTFT, exact output for coding/agentic, high MTP acceptance, K8V4 KV for max context).

## Global Constraints

- `GRIM_MTP` default stays `off` (`qwen35.rs` `qwen35_mtp_mode`) until Task 11 criteria pass. Plan never flips it.
- Every new path: env flag, default OFF, one-line rollback. Existing defaults unchanged.
- Greedy (temperature 0) output with MTP on must be token-identical to MTP off. Zero tolerated divergences in the Task 11 soak.
- GPU tests gated `GRIM_GPU_TEST=1`; CPU oracle tests must run without GPU.
- RDNA4 only for new kernels (`gpu_target` starts with `gfx12`); other archs keep current code.
- No speed claim without a Task 1 JSON before/after on the same model, prompts, context length, clocks.
- Bit rule: a verify-window row must be bit-equal to the same row run as plain M=1 decode. Not "close".
- KV format is held constant when comparing spec on vs off (K8V4/Q8 quant error is not a spec bug).

## Review claims checked against the zip

| Review claim | Result in this zip |
|---|---|
| Tree verify uniforms all identical (`speculative_wrapper.rs:1404-1412`, clone of `request_rng`) | CONFIRMED |
| Tree verify `q` from depth row, global BFS cutoff (`draft_tree.rs:339-360`) | CONFIRMED |
| `accepted_path_indices` unused; `decode_tree` does `commit(emitted-1)` | CONFIRMED (only the definition exists) |
| Qwen3.5 MTP adapter declines non-greedy (`qwen35_mtp_adapter.rs:127-133`) | CONFIRMED: MTP gives 0 speedup at T>0 |
| Greedy verify is host-side; GPU verifier only when `!greedy` (`speculative_wrapper.rs:776`) | CONFIRMED |
| Generic DSpark: argmax proposal + `min(1,p/q)` | CONFIRMED in design; MTP path already guarded |
| Radiance: `gdn_wy_chunk_64_kernel` is a stub | NOT FOUND in this zip. Stale. Ignore. |
| GDN prefill stage 2 recomputes `K K^T` per V head, A/P via HBM | CONFIRMED (`device_recurrent.rs`, `grim_gdn_chunk64_kkt*`). Prefill only, out of scope here. |
| M-row verify must equal M=1 | PARTLY DONE: `dot_gemv.rs` ~4545 already forces m=1 kernel with `grid.y=m`, `GRIM_MTP_WINDOW_MULTI` opt-out, test `mtp_window_kernel_parity.rs`. Attention/GDN/graph rows unproven. |
| MTP depth | `mtp_depth()` = 1 nextn block; env `GRIM_MTP_DEPTH` only reads a number |

## Review Focus

Failure modes spec implies, no task would otherwise exercise. Test lives in the named task.

1. Verify row differs from plain-decode row at kv-length boundaries (split heuristic `kv_len/256`, autotune bucket flips) -> greedy output drifts. Test: Task 3, Task 4.
2. Rejected draft leaves GDN/conv state dirty; next token wrong after a reject at window row 0 vs row 1. Test: Task 3.
3. Stop token / EOS / repeat-penalty history inside a drafted window: draft accepted past EOS, or penalty ignores accepted drafts. Test: Task 2 corpus case + Task 9 penalty fallback.
4. Sampled (T>0) decode with MTP: wrong distribution (argmax proposal vs `min(1,p/q)`). Test: Task 6.
5. Window straddles KV arena/ring edge or `max_seq_len`; rollback on quantized KV (K8V4/Q8 per-row scales) corrupts a row. Test: Task 2 (long-context case), Task 10 K8V4 case in Task 11.

---

### Task 1: Decode bench with spec metrics (baseline)

**Files:**
- Create: `crates/grim-core/src/spec_stats.rs`
- Modify: `crates/grim-core/src/lib.rs` (export), `crates/grim-core/src/model.rs` (trait default method)
- Modify: `crates/grim-speculative/src/speculative_wrapper.rs` (count in `decode_native_mtp`, `decode_one`)
- Create: `crates/grim-cli/src/bench_decode.rs`; Modify: `crates/grim-cli/src/bench.rs` (`mode == "decode"` branch in `cmd_bench`)
- Test: `crates/grim-cli/tests/bench_decode_report.rs`

**Interfaces:**
- Produces: `pub struct SpecStats { pub steps: u64, pub drafted: u64, pub accepted: u64, pub emitted: u64, pub drafted_at: [u64; 8], pub accepted_at: [u64; 8] }`
- Produces: `CausalLm::spec_stats(&self) -> Option<SpecStats>` default `None` (executor: reuse the downcast pattern in `tests/speculative_trait_downcast_regression.rs` if a trait method is unwanted)
- Produces: `pub struct DecodeBenchReport { pub model: String, pub mtp_mode: String, pub depth: usize, pub ctx_tokens: usize, pub new_tokens: usize, pub ttft_ms: f64, pub decode_tok_s: f64, pub step_ms_p50: f64, pub step_ms_p95: f64, pub mean_accepted_per_step: Option<f64>, pub accept_rate_at: Vec<f64>, pub output_sha256: String }`
- Produces: `pub fn run_decode_bench(model: &dyn CausalLm, prompt_ids: &[Vec<u32>], max_new: usize) -> Result<Vec<DecodeBenchReport>>`

- [ ] **Step 1: Write the failing test** (CPU, pure)

```rust
#[test]
fn report_roundtrips_and_hash_is_stable() {
    let r = DecodeBenchReport::for_test(vec![1, 2, 3]);
    let j = serde_json::to_string(&r).unwrap();
    let back: DecodeBenchReport = serde_json::from_str(&j).unwrap();
    assert_eq!(back.output_sha256, r.output_sha256);
    assert_eq!(DecodeBenchReport::hash_tokens(&[1, 2, 3]), r.output_sha256);
    assert_ne!(DecodeBenchReport::hash_tokens(&[1, 2, 4]), r.output_sha256);
}
#[test]
fn spec_stats_per_position_rates() {
    let s = SpecStats { steps: 10, drafted: 10, accepted: 7, emitted: 17,
        drafted_at: [10,0,0,0,0,0,0,0], accepted_at: [7,0,0,0,0,0,0,0] };
    assert!((s.rate_at(0) - 0.7).abs() < 1e-9);
    assert_eq!(s.rate_at(1), 0.0); // no drafts at pos 1 -> 0, not NaN
}
```

- [ ] **Step 2: Run, verify FAIL**

Run: `cargo test -p grim-cli --test bench_decode_report`
Expected: FAIL, `DecodeBenchReport` / `SpecStats` not defined.

- [ ] **Step 3: Implement** `SpecStats::rate_at(&self, pos: usize) -> f64`, `DecodeBenchReport::{hash_tokens(&[u32]) -> String, for_test}`, `run_decode_bench`. Hash = sha256 hex of little-endian u32 bytes. TTFT = wall time prompt submit -> first token. Step times from per-`forward` wall with a device sync at the step edge. Counters incremented where the wrapper already knows `verify_len` and accepted count.

- [ ] **Step 4: Run, verify PASS**

Run: `cargo test -p grim-cli --test bench_decode_report`
Expected: PASS.

- [ ] **Step 5: Capture baseline (manual, GPU box)** — fixed corpus: 8 coding prompts + 4 agentic tool-call transcripts, ctx buckets 512 / 4096 / 32768, greedy, 256 new tokens, 3 repeats. Run `grim bench --mode decode --model <27B gguf>` with `GRIM_MTP=off` and `GRIM_MTP=on`. Save both JSON files under `benches/baseline/decode_2026-12-09/`. Expected: speedup S in the owner-measured 1.16–1.31x range and identical `output_sha256` for off vs on. If hashes differ, that is the p2 divergence; go to Task 2 with the record.

- [ ] **Step 6: Commit**

```bash
git add crates/grim-core crates/grim-cli crates/grim-speculative benches/baseline
git commit -m "perf(bench): decode bench with spec stats and token hash"
```

---

### Task 2: Greedy lossless soak harness (explain the p2 divergence)

**Files:**
- Create: `crates/grim-cli/src/parity_soak.rs`; Modify: `crates/grim-cli/src/main.rs` (subcommand `parity-soak`)
- Test: `crates/grim-cli/tests/parity_soak_classify.rs`

**Interfaces:**
- Consumes: `DecodeBenchReport`, `run_decode_bench` (Task 1)
- Produces: `pub fn first_divergence(reference: &[u32], candidate: &[u32]) -> Option<usize>`
- Produces: `pub struct Divergence { pub run: usize, pub token_index: usize, pub pos: usize, pub ref_token: u32, pub mtp_token: u32, pub ref_top2_margin: f32, pub accepted_last: usize, pub kv_len: usize }`
- Produces: `pub enum DivergenceClass { NearTie, Hard }`; `pub fn classify(d: &Divergence, margin_eps: f32) -> DivergenceClass` (`NearTie` iff `ref_top2_margin < margin_eps`)

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn first_divergence_finds_index_and_none_on_equal() {
    assert_eq!(first_divergence(&[1,2,3], &[1,2,3]), None);
    assert_eq!(first_divergence(&[1,2,3], &[1,9,3]), Some(1));
    assert_eq!(first_divergence(&[1,2,3], &[1,2]), Some(2)); // short candidate = divergence
}
#[test]
fn classify_by_margin() {
    let mut d = Divergence::for_test();
    d.ref_top2_margin = 0.001;
    assert_eq!(classify(&d, 0.05), DivergenceClass::NearTie);
    d.ref_top2_margin = 1.5;
    assert_eq!(classify(&d, 0.05), DivergenceClass::Hard);
}
```

- [ ] **Step 2: Run, verify FAIL**

Run: `cargo test -p grim-cli --test parity_soak_classify`
Expected: FAIL, symbols missing.

- [ ] **Step 3: Implement** harness: for each of N runs, run plain greedy (`GRIM_MTP=off` model instance), record tokens + per-step top-2 logit margin; run MTP on same prompt; on divergence write a `Divergence` JSON line to `soak_divergences.jsonl` and keep going. Corpus must include: prompt hitting EOS inside a draft window, a repeat-penalty != 1.0 config, a 32k-context prompt, prompts whose decode crosses pos 255/256, 511/512, 1023/1024. Summary line: `runs, divergences, near_tie, hard`.

- [ ] **Step 4: Run, verify PASS**

Run: `cargo test -p grim-cli --test parity_soak_classify`
Expected: PASS.

- [ ] **Step 5: Reproduce (manual)** `GRIM_MTP=on grim parity-soak --runs 100 --tokens 256`. Reading the result: `NearTie` -> numeric row variance, go Task 3/4. `Hard` -> state/rollback bug, bisect with Task 3 step 4 first. Record the verdict in `docs/mtp_p2_divergence.md`.

- [ ] **Step 6: Commit**

```bash
git add crates/grim-cli
git commit -m "test(mtp): greedy parity soak with divergence classifier"
```

---

### Task 3: Row-invariance gate (verify row == plain decode row)

**Files:**
- Modify: `crates/grim-models/transformer/tests/qwen35_m_row_parity.rs`
- Modify (only if step 4 needs it): `crates/grim-models/transformer/src/qwen35.rs` (layer tap under `GRIM_LAYER_TAP=1`)
- Test: same file

**Interfaces:**
- Consumes: existing `synth_weights_hybrid`, `tiny_cfg`, `gpu_device` in `tests/common/qwen35_synth.rs`
- Produces: `const BOUNDARY_POS: [usize; 8] = [254, 255, 256, 257, 510, 511, 512, 513];`
- Produces (conditional): `Qwen35::layer_taps(session: &dyn SessionT) -> Vec<Tensor>`

- [ ] **Step 1: Write the failing test** — existing test compares with tolerance at M=2,4. Add bitwise test:

```rust
#[test]
fn qwen35_verify_row_bitwise_equals_decode_row() {
    let Some((device, dev)) = gpu_device() else { return };
    // cfg.max_seq_len >= 600; hybrid layers (GDN + full attention)
    for &pos in BOUNDARY_POS.iter() {
        let (win_rows, seq_rows) = run_window_and_sequential(&device, &dev, pos, /*m=*/2);
        for r in 0..2 {
            assert_eq!(bits(&win_rows[r]), bits(&seq_rows[r]),
                "window row {r} != M=1 decode row at pos {pos}");
        }
    }
}
#[test]
fn qwen35_reject_then_continue_matches_plain() {
    // window [base, wrong_draft]; commit 1 row; next plain step logits
    // must be bit-equal to plain decode that never saw the draft
}
```

- [ ] **Step 2: Run, verify FAIL or document PASS**

Run: `GRIM_GPU_TEST=1 GRIM_DECODE_GRAPH_M2=1 cargo test -p grim-models-transformer --test qwen35_m_row_parity -- --nocapture`
Expected: FAIL at some pos or row (confirms variance) or PASS (then variance is not in the tiny model; rerun on real weights via `qwen35_layer_real_weights.rs` pattern).

- [ ] **Step 3: Implement `run_window_and_sequential` and `bits(&Tensor) -> Vec<u32>`** (bit patterns of f32 logits). Both helpers live in the test file.

- [ ] **Step 4: If FAIL, bisect.** Add `GRIM_LAYER_TAP=1` taps (hidden after each layer, eager path only). Compare layer by layer. First differing layer index + op kind (GDN scan, attention, GEMV, norm) goes into `docs/mtp_p2_divergence.md`. That names the fix target for Task 4 / Task 8 / a new GDN row fix.

- [ ] **Step 5: Run, verify PASS** after the fix lands. Same command. Expected: both tests PASS at all 8 positions.

- [ ] **Step 6: Commit**

```bash
git add crates/grim-models/transformer
git commit -m "test(qwen35): bitwise verify-row vs decode-row gate at kv boundaries"
```

---

### Task 4: Pin attention split count (determinism)

**Files:**
- Modify: `crates/grim-backend-rocm/src/device/attention/flash_decode.rs` (`flash_decode_split_count`)
- Test: `crates/grim-backend-rocm/src/device/attention/mod.rs` (extend `flash_decode_split_count_static_heuristic` area) + `crates/grim-backend-rocm/tests/flash_decode_same_len_same_bits.rs` (create)

**Interfaces:**
- Consumes: Neon's split-KV determinism test result (owner-run). If it already passes with autotune ON and OFF, mark this task done, write nothing.
- Produces: `GRIM_ATTN_DETERMINISTIC=1` -> `flash_decode_split_count` returns `(kv_seq_len / 256).clamp(2, 64)` only; no autotune lookup, no autotune record, even if `GRIM_ATTENTION_AUTOTUNE` is set. Auto-enabled when `GRIM_MTP != off`.

Why: same kv length must give the same bits whether reached by M=1 decode or inside a verify window. Today split count can come from an autotune cache keyed by `bucket_kv_len`, and can change after a record. Merge order in `kernels/flash_decode.rs` stage 2 is already in split order (kept).

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn flash_decode_same_len_same_bits_across_autotune_state() {
    let Some(dev) = gpu_device() else { return };
    let out_a = run_flash_decode(&dev, /*kv_len=*/ 777);
    warm_autotune_for_other_lengths(&dev);        // GRIM_ATTENTION_AUTOTUNE=1 path
    let out_b = run_flash_decode(&dev, 777);
    assert_eq!(bits(&out_a), bits(&out_b));
}
#[test]
fn deterministic_flag_ignores_autotune_cache() {
    // set GRIM_ATTN_DETERMINISTIC=1, seed cache with split=7 for the bucket;
    // assert split_count(777) == (777/256).clamp(2,64) == 3
}
```

- [ ] **Step 2: Run, verify FAIL**

Run: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test flash_decode_same_len_same_bits`
Expected: FAIL (second test: returns cached 7, not 3).

- [ ] **Step 3: Implement** the flag check at the top of `flash_decode_split_count`, return `heuristic` before the lock/lookup. One cached `OnceLock<bool>`.

- [ ] **Step 4: Run, verify PASS** same command. Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/grim-backend-rocm
git commit -m "fix(attn): deterministic flash-decode split count under MTP"
```

---

### Task 5: Tree verify exactness (stays gated off)

**Files:**
- Modify: `crates/grim-speculative/src/speculative_wrapper.rs` (`decode_tree`, uniforms at ~1404)
- Modify: `crates/grim-speculative/src/draft_tree.rs`
- Test: `crates/grim-speculative/tests/tree_verify_exactness.rs` (create)

**Interfaces:**
- Produces: `fn draw_uniforms(rng: &mut SimpleRng, n: usize) -> Vec<f32>` (private, wrapper) — one advancing RNG, not a clone per draw
- Produces: `pub fn path_is_bfs_prefix(tree: &DraftTree, leaf: Option<usize>) -> bool` in `draft_tree.rs` (true iff accepted path rows are `0..len`)

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn tree_uniforms_are_distinct() {
    let mut rng = SimpleRng::new(7);
    let u = draw_uniforms(&mut rng, 8);
    let mut s = u.clone(); s.sort_by(|a,b| a.partial_cmp(b).unwrap()); s.dedup();
    assert_eq!(s.len(), 8);
    assert!(u.iter().all(|x| (0.0..1.0).contains(x)));
}
#[test]
fn non_prefix_accepted_path_is_flagged() {
    let t = tree_with_two_children_at_depth1(); // BFS rows: 0=root-child A, 1=child B, 2=A's child
    assert!(path_is_bfs_prefix(&t, Some(0)));
    assert!(!path_is_bfs_prefix(&t, Some(1)));   // accepted row 1 but row 0 not on path
}
```

- [ ] **Step 2: Run, verify FAIL**

Run: `cargo test -p grim-speculative --test tree_verify_exactness`
Expected: FAIL, helpers missing.

- [ ] **Step 3: Implement** (a) replace the `request_rng().cloned()...next_f32()` closure with `draw_uniforms(session.request_rng_mut() ...)`, same pattern as the chain path at ~1200; (b) in `decode_tree`, when the accepted path is not a BFS prefix, `rollback_to` the pre-window length and return `Error::Unimplemented("tree KV compaction not implemented; unset GRIM_SPEC_TREE")`. Do not attempt compaction here (deferred item D4).

- [ ] **Step 4: Run, verify PASS** same command. Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/grim-speculative
git commit -m "fix(spec): distinct tree uniforms; refuse non-prefix tree commit"
```

---

### Task 6: Lossless sampled (T>0) MTP via point-mass proposal

**Files:**
- Modify: `crates/grim-speculative/src/draft_backbone.rs` (`DraftBlock` gets `point_mass: bool`)
- Modify: `crates/grim-speculative/src/speculative_wrapper.rs` (verify dispatch)
- Modify: `crates/grim-speculative/src/qwen35_mtp_adapter.rs` (~127-133: remove the non-greedy refusal, set `point_mass = true`)
- Modify: `crates/grim-speculative/src/tiny_draft_backbone.rs`, `eagle3_drafter.rs` (set `point_mass = true`: closes the argmax-proposal gap from the paiton review)
- Test: `crates/grim-speculative/tests/point_mass_verify.rs` (create)

**Interfaces:**
- Produces: `pub fn point_mass_verify(p_rows: &[Vec<f32>], draft: &[u32], uniforms: &[f32]) -> (usize, Vec<u32>)` — `p_rows` has `draft.len()+1` target prob rows; returns accepted count and emitted tokens (accepted drafts + one correction/bonus).

Rule (exact for a deterministic draft `d`, i.e. `q = delta_d`): accept `d` with prob `p(d)`; on reject sample from `p` with `d` zeroed, renormalized; if all accepted, sample bonus from the last row. Uses `uniforms[i]` for row i, `uniforms[k]` for the final draw.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn point_mass_marginal_equals_target() {
    let p = vec![vec![0.5, 0.3, 0.15, 0.05], vec![0.25; 4]];
    let mut rng = SimpleRng::new(1234);
    let mut counts = [0usize; 4];
    for _ in 0..400_000 {
        let u: Vec<f32> = (0..3).map(|_| rng.next_f32()).collect();
        let (_, em) = point_mass_verify(&p, &[0], &u);
        counts[em[0] as usize] += 1; // first emitted token marginal must equal p[0]
    }
    for (i, &c) in counts.iter().enumerate() {
        assert!((c as f64 / 400_000.0 - p[0][i] as f64).abs() < 0.004, "tok {i}");
    }
}
#[test]
fn point_mass_never_emits_rejected_draft_on_reject() {
    // u just above p(d): must emit != d
}
#[test]
fn argmax_backbones_declare_point_mass() {
    // TinyDraftBackbone / Eagle3Drafter blocks have point_mass == true
}
```

- [ ] **Step 2: Run, verify FAIL**

Run: `cargo test -p grim-speculative --test point_mass_verify`
Expected: FAIL, symbol missing.

- [ ] **Step 3: Implement** `point_mass_verify` (CPU, f32 prob rows via existing `softmax_vec`). In `verify_accepted_count`, if `block.point_mass && !greedy` use it instead of `min(1,p/q)`; GPU `RocmSpeculativeVerifier` path is skipped for point-mass (host path first; device point-mass mode is deferred D8). Seeded requests: draws come from the request RNG, so a seed still reproduces.

- [ ] **Step 4: Run, verify PASS** same command, plus `cargo test -p grim-speculative` full. Expected: PASS, existing `stochastic_verify_uses_pre_drawn_uniforms` still PASS.

- [ ] **Step 5: Measure (manual)** Task 1 bench at `temperature=0.7`, MTP off vs on. Expected: nonzero `mean_accepted_per_step`; keep only if decode tok/s >= MTP off. Else leave flag `GRIM_MTP_SAMPLED=0` default.

- [ ] **Step 6: Commit**

```bash
git add crates/grim-speculative
git commit -m "feat(spec): exact point-mass verification enables sampled MTP"
```

---

### Task 7: Decode step ledger + go/no-go table

**Files:**
- Modify: `crates/grim-speculative/src/speculative_wrapper.rs` (`decode_native_mtp`)
- Modify: `crates/grim-cli/src/bench_decode.rs` (embed ledger in report)
- Test: `crates/grim-speculative/tests/step_ledger.rs` (create)

**Interfaces:**
- Produces: `pub struct StepLedger { pub draft_ms: f64, pub verify_ms: f64, pub accept_ms: f64, pub commit_ms: f64, pub sync_ms: f64, pub wall_ms: f64 }`, `impl StepLedger { pub fn covered_frac(&self) -> f64 }` (= sum of the five stages / `wall_ms`)
- Produces: `GRIM_DECODE_LEDGER=1` records one `StepLedger` per step; off = no extra syncs.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn covered_frac_and_percentages() {
    let l = StepLedger { draft_ms: 3.0, verify_ms: 24.0, accept_ms: 1.5, commit_ms: 1.0, sync_ms: 0.5, wall_ms: 30.5 };
    assert!((l.covered_frac() - 30.0/30.5).abs() < 1e-9);
    assert!((l.pct(Stage::Accept) - 100.0*1.5/30.5).abs() < 1e-9);
}
```

- [ ] **Step 2: Run, verify FAIL** — `cargo test -p grim-speculative --test step_ledger` — Expected: FAIL.

- [ ] **Step 3: Implement** `StepLedger`, `Stage`, `pct`; bracket draft / verify graph replay / host accept / commit-rollback / sync with `Instant` plus a device sync only when the flag is on. Acceptance for the instrumentation: `covered_frac >= 0.90` on a real run (else a stage is missing).

- [ ] **Step 4: Run, verify PASS**, then (manual) run Task 1 bench with ledger on 27B at ctx 4096 and 32768. Fill this table in `docs/mtp_step_ledger_2026-12-09.md`:

| Stage | % of step | Task it unlocks | Go if |
|---|---|---|---|
| verify_ms / plain M=1 step | ratio | Task 8 | ratio > 1.25 |
| accept_ms + sync_ms | % | Task 9 | >= 6% |
| commit_ms (state snapshot/restore) | % | Deferred D1 | >= 5% |
| draft_ms | % | Deferred D6 | >= 12% |

- [ ] **Step 5: Commit**

```bash
git add crates/grim-speculative crates/grim-cli docs
git commit -m "perf(spec): per-stage decode step ledger"
```

---

### Task 8: One-weight-read M-window GEMV, bit-equal to M=1 (go/no-go: Task 7)

**Files:**
- Modify: `crates/grim-backend-rocm/src/device/compute/dot_gemv.rs` (new branch beside `!window_multi`, ~4545-4575 and the sibling quant launchers)
- Create: kernel source entries for only the quant types the 27B model uses (list them first)
- Test: `crates/grim-backend-rocm/tests/mtp_window_kernel_parity.rs` (extend); `crates/grim-backend-rocm/benches/mtp_window_gemv_bench.rs` (create)

**Interfaces:**
- Produces: `GRIM_MTP_WINDOW_SHARED=1` -> for `2 <= m <= 8`, `k % 256 == 0`, gfx12: one workgroup streams each weight block once and accumulates all `m` rows with the identical per-row accumulation order as the m=1 kernel. Falls back to current `grid.y=m` path otherwise.
- Consumes: Task 7 go/no-go row for Task 8.

Why: current bitwise rule runs the m=1 kernel `m` times via `grid.y`. Decode is weight-bandwidth bound, so MTP's win depends on M=2 costing about one M=1. Basalt (`window_gemm.hpp`) and Radiance (band chosen from K alone) both keep bits M-independent. Ported here as a contract, not code.

- [ ] **Step 1: List quant types** — `cargo run -p grim-format --example list_tensors -- <27B gguf>`; group GEMV weights by dtype and bytes. Implement kernels only for dtypes covering >= 90% of bytes.

- [ ] **Step 2: Write the failing test**

```rust
#[test]
fn window_shared_rows_bitwise_equal_m1() {
    let Some(dev) = gpu_device() else { return };
    std::env::set_var("GRIM_MTP_WINDOW_SHARED", "1");
    for quant in COVERED_QUANTS { for &m in &[2usize, 3, 4, 8] {
        let (win, solo) = run_window_vs_solo(&dev, quant, m, /*n=*/ 5120, /*k=*/ 5120);
        for r in 0..m { assert_eq!(bits(&win[r]), bits(&solo[r]), "{quant:?} m={m} row {r}"); }
    }}
}
```

- [ ] **Step 3: Run, verify FAIL** — `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mtp_window_kernel_parity window_shared` — Expected: FAIL (branch absent).

- [ ] **Step 4: Microbench go/no-go** — `mtp_window_gemv_bench` prints `t(m=2 current) / t(m=1)` and `t(m=2 shared) / t(m=1)` for each real 27B GEMV shape. If current ratio <= 1.15 on shapes covering >= 80% of bytes: STOP, record "not needed", revert nothing, skip steps 5-6.

- [ ] **Step 5: Implement** the shared-read kernels and the launcher branch. If register pressure forces a different per-row accumulation order, the kernel is rejected (not lossless); do not ship an "almost equal" variant.

- [ ] **Step 6: Run, verify PASS** step-3 command. Then end-to-end: Task 1 bench, `GRIM_MTP=on GRIM_MTP_WINDOW_SHARED=1`; accept only if `output_sha256` equals MTP off and `ms/step` improves >= 5% vs Task 1 MTP-on baseline. Else leave flag default off and note the numbers.

- [ ] **Step 7: Commit**

```bash
git add crates/grim-backend-rocm
git commit -m "perf(rocm): shared weight-read M-window gemv, bit-equal to M=1"
```

---

### Task 9: Device-resident greedy accept (go/no-go: Task 7)

**Files:**
- Modify: `crates/grim-backend-rocm/src/kernels/device_sampler.rs` (kernel `grim_spec_greedy_accept`)
- Modify: `crates/grim-backend-rocm/src/device/` launcher `launch_spec_greedy_accept` (beside `launch_speculative_rejection_sample`)
- Modify: `crates/grim-speculative/src/speculative_wrapper.rs` (`GreedyVerifier` trait; `verify_accepted_count` greedy branch)
- Modify: `crates/grim-engine/src/engine/speculative.rs` (`RocmGreedyVerifier`)
- Test: `crates/grim-backend-rocm/tests/spec_greedy_accept_parity.rs` (create)

**Interfaces:**
- Produces: `pub trait GreedyVerifier: Send + Sync { fn verify(&self, target_logits: &Tensor, target_row_offset: usize, vocab: usize, draft: &[u32]) -> Result<VerificationOutcome>; }`
- Produces: kernel contract: argmax per row, ties -> lowest index, NaN treated as -inf, writes `accepted_len` and emitted token ids to a pinned host word pair via async copy + event; one host wait.
- Fallback: `repeat_penalty != 1.0` or `GRIM_SPEC_GREEDY_DEVICE=0` -> current host `greedy_accept_penalized`.
- Consumes: Task 7 go row: `accept_ms + sync_ms >= 6%` of step.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn device_greedy_accept_matches_host_oracle() {
    let Some(dev) = gpu_device() else { return };
    let mut rng = SimpleRng::new(99);
    for case in 0..2000 {
        let (rows, draft) = random_rows_with_ties_and_nan(&mut rng, /*k=*/ 1 + case % 7, /*vocab=*/ 4096);
        let host = greedy_accept_penalized_oracle(&rows, &draft, /*rp=*/1.0);
        let devv = device_greedy_accept(&dev, &rows, &draft);
        assert_eq!(host, devv, "case {case}");
    }
}
```

- [ ] **Step 2: Run, verify FAIL** — `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test spec_greedy_accept_parity` — Expected: FAIL.

- [ ] **Step 3: Implement** kernel (one workgroup per row, wave32 reduction, lowest-index tie rule), launcher, trait, engine impl, wrapper dispatch.

- [ ] **Step 4: Run, verify PASS** step-2 command. Expected: PASS 2000 cases.

- [ ] **Step 5: End-to-end** Task 2 soak (100 runs) with `GRIM_SPEC_GREEDY_DEVICE=1`: 0 divergences, and Task 1 `ms/step` improves >= `0.5 * (accept_ms+sync_ms)` from the ledger. Else flag stays off.

- [ ] **Step 6: Commit**

```bash
git add crates/grim-backend-rocm crates/grim-speculative crates/grim-engine
git commit -m "perf(spec): device-resident greedy accept, one host wait per step"
```

---

### Task 10: Suffix vs MTP source arbitration (offline potential first)

**Files:**
- Create: `crates/grim-speculative/examples/suffix_potential.rs`
- Modify: `crates/grim-speculative/src/draft_policy.rs` (`choose_source`)
- Modify: `crates/grim-speculative/src/speculative_wrapper.rs` (call it where `pending_draft.is_none()` gates suffix today, ~1578)
- Test: `crates/grim-speculative/tests/source_arbitration.rs` (create)

**Interfaces:**
- Produces: `pub enum DraftSource { None, Mtp, Suffix { k: usize } }`
- Produces: `pub fn choose_source(mtp_accept_ewma: f32, suffix_match_len: usize, cost: &VerifyCost) -> DraftSource` where `pub struct VerifyCost { pub base_ms: f64, pub per_row_ms: f64 }`; picks max expected tokens per ms; `None` unless best beats plain by >= 5% margin (Basalt keeps k=0 below a margin).
- Consumes: Task 3 PASS at M up to 8 (suffix windows are M = k+1), Task 1 per-position acceptance.

- [ ] **Step 1: Offline potential (no GPU)** — `suffix_potential` reads the token streams from Task 2/Task 1 runs (agentic + coding), replays the existing `suffix_drafter.rs`, prints the histogram of match length and `E[accepted tokens per step]` at k in {2,4,6,8} vs MTP's measured. Go if >= 20% of agentic steps have match >= 4 AND projected tokens/step beats MTP-only. Else STOP, write the numbers into the ledger doc, skip steps 2-6.

- [ ] **Step 2: Write the failing test**

```rust
#[test]
fn long_match_beats_mtp_and_short_match_does_not() {
    let c = VerifyCost { base_ms: 30.0, per_row_ms: 1.5 };
    assert_eq!(choose_source(0.7, 8, &c), DraftSource::Suffix { k: 8 });
    assert_eq!(choose_source(0.7, 1, &c), DraftSource::Mtp);
}
#[test]
fn margin_keeps_plain_when_gain_is_small() {
    let c = VerifyCost { base_ms: 30.0, per_row_ms: 30.0 };
    assert_eq!(choose_source(0.05, 0, &c), DraftSource::None);
}
```

- [ ] **Step 3: Run, verify FAIL** — `cargo test -p grim-speculative --test source_arbitration` — Expected: FAIL.

- [ ] **Step 4: Implement** `choose_source` (pure) and wire it, greedy only, behind `GRIM_SPEC_ARBITRATE=1`.

- [ ] **Step 5: Run, verify PASS**; then Task 2 soak with the flag: 0 divergences.

- [ ] **Step 6: Commit**

```bash
git add crates/grim-speculative
git commit -m "feat(spec): E[tokens]/ms arbitration between MTP and suffix drafts"
```

---

### Task 11: Release gate (owner decides the flip)

**Files:**
- Modify: `docs/` (results + flag table), `crates/grim-models/transformer/src/qwen35.rs` comment at `qwen35_mtp_mode` (update evidence only; do NOT change default)

**Interfaces:** consumes everything above. Produces: `docs/mtp_release_gate_2026-12-09.md` with the table below filled in from artifacts.

Criteria (all must hold; numbers come from committed JSON):

| # | Criterion | Pass |
|---|---|---|
| 1 | Task 3 bitwise tests, 8 boundary positions | all PASS |
| 2 | Soak, `GRIM_MTP=on` greedy, 500 runs incl. EOS-in-window, rp != 1, 32k ctx, pos 255/256/511/512/1023/1024 | 0 divergences (rule of three: 0/500 bounds true rate <= 0.6% at 95%; today's 42 clean runs only bound <= 7%) |
| 3 | Same soak with K8V4 (or Q8) KV on both sides | 0 divergences |
| 4 | Decode tok/s, MTP on vs off, ctx 512/4096/32768, 3 repeats | speedup >= Task 1 baseline S at every ctx; no ctx below 1.0 |
| 5 | TTFT with MTP on vs off | no regression > 2% |
| 6 | Sampled T=0.7 (Task 6) | not slower than MTP off |
| 7 | Rollback: each flag off restores Task 1 baseline numbers | verified once |

- [ ] **Step 1:** Run the soak and bench matrix; commit JSON under `benches/baseline/`.
- [ ] **Step 2:** Fill the table. If any row fails, write the failing row + artifact path and stop. No flip.
- [ ] **Step 3:** If all pass, report to owner: flipping is the one-line change in `qwen35_mtp_mode` (`"off"` -> `"auto"`). Owner commits it.

```bash
git add docs benches
git commit -m "docs(mtp): release gate results"
```

---

## Deferred (not in this plan, with reason)

| ID | Item (source) | Why deferred / trigger |
|---|---|---|
| D1 | GDN anchor/lazy replay instead of snapshot (Radiance #1, Paiton #6, Basalt #4) | Only if Task 7 `commit_ms >= 5%`. Depth-1 window = 2 states; likely small. |
| D2 | Fuse GDN decode conv+recurrent+norm (Paiton/Radiance) | Paiton's own datum: fused 32.0 us vs pair 26.6 us at N=1 (slower). Port only if an RDNA4 microbench wins. |
| D3 | fp16 recurrent state (Paiton, Radiance) | Accuracy risk vs "fully accurate". Needs KL gate first. |
| D4 | One-pass tree attention (ancestor mask) + accepted-path KV compaction (Basalt #8, Radiance) | Large; only if offline width potential shows tree beats chain. Task 5 keeps tree safe meanwhile. |
| D5 | GDN prefill fusion: shared gram, one-kernel KKT+inverse, state in accumulators (Radiance #2-4, Paiton #1-3) | Prefill/TTFT, not decode. Separate plan. |
| D6 | Cheaper draft (W4 drafter, restricted draft vocab already exists via `GRIM_MTP_DRAFT_VOCAB`) | Only if Task 7 `draft_ms >= 12%`. |
| D7 | Hadamard-rotated Q8/K8V4 KV, kv4 slot layout, host KV stream (all three reviews) | Waits on Neon KL results (F16 vs Q8_1, KV4-RL) and the KV parking-lot doc. Streaming loses below ~24.5k tokens (Radiance). Capacity feature, not decode speed. |
| D8 | Device-side point-mass / coupled / block verification (Radiance, Paiton +4.3% accepted at T=1) | After Task 6 proves sampled MTP pays. |
| D9 | Chained dependent launches / pass tape (Radiance) | ROCm-specific; consider if Task 7 shows launch gaps. |
| D10 | Page-size gcd aliasing (Paiton #1) | Only if paged KV block size becomes configurable. |
| — | CUDA primitives (mbarrier, clusters, cp.async), vLLM cache plumbing, `.so` ABIs | Not portable (all three reviews). |

## Self-Review

1. **Spec coverage:** reviews' actionable lists map: tree RNG/path/KV (T5), argmax-proposal gap (T6), T-invariance contract (T3, T4, T8), host-side verify (T9), source arbitration (T10), measurement gates (T1, T7), default-off decision (T11). GDN-prefill, KV quant, tree one-pass: deferred with triggers.
2. **Step scan:** each step is a command, a test body, or a one-line implementation choice.
3. **Type consistency:** `SpecStats`, `DecodeBenchReport`, `StepLedger`, `DraftBlock.point_mass`, `GreedyVerifier`, `DraftSource`, `VerifyCost` defined once in the task that produces them.
4. **Review Focus:** items 1-5 each have a test owner above.
5. **Proportion:** plan is longer than the three action lists, but the code blocks are tests and signatures only.

## Not verified (read this)

- `crates.zip` has no workspace `Cargo.toml` and no GPU here. Nothing was compiled or run. Every "CONFIRMED" above is from reading source.
- Line numbers outside the ones listed were taken from the reviews, not re-read.
- Quant types of the target 27B GGUF, real GEMV shapes, and step-time split are unknown until Task 1/7 run. Go/no-go thresholds (6%, 5%, 12%, 1.25, 1.15, 20%) are starting values chosen by me; owner may change them before Task 7.

---

## Amendments (2026-12-10, from the gufo review)

Gufo (`old/repo/gufo`, Strix Halo gfx1151 engine) confirms the bookkeeping direction
(accepted rows only; draft state separate, rewound and replayed, never freed; speculative
output must be exact vs the AR reference by token SHA). Three amendments:

### Am-1 (Stage 1.2, position convention): add the draft-trails-trunk invariant

Gufo keeps two device-side position spaces - trunk `position` and draft `mtp_position` -
with the documented invariant that the draft consumes token i+1 with the trunk hidden of
position i, and rejects `mp < hidden_base_`. This backs the vLLM convention used to unify
grim's `nextn_bonus_pos` (cell index = last committed position). Add to both draft entry
points: an assertion/guard that the nextn position equals the trunk's hidden frontier
(never ahead of it), plus a unit test with an out-of-range position.

### Am-2 (Stage 2, commit plane): deferred rollback as a third design point

Gufo postpones recurrent-state restore (`gdn_pending_`) and hands it to the next decode
kernel, with `MaterializeGdn` for any other reader. Alongside grim's options (spec-state
mirrors, device commit kernel), evaluate the deferred variant: on reject, mark pending and
restore inside the next decode launch instead of a separate restore pass.

### Am-3 (sampled verify, later stage next to Task 6): block verification + residual anchor

Gufo's sampled verifier decides the kept prefix JOINTLY (ICLR 2025 Algorithm 2) instead of
stopping at the first sampled rejection - distribution-exact and the expected kept length
is never shorter - and installs the residual/correction token as the next cycle's anchor
(`DeferSample`) instead of re-verifying it. Both are lossless improvements to grim's
sampled verify path (`hooks::verify::point_mass_path` + the generic rejection sampler).
Scope them beside Task 6's point-mass work, behind the same distribution tests.

Minor (measure during Stage 1.1): gufo projects mixed small/full head rows with the head
each row chose and keeps inject rows out of the norm buffer; its lone-request confidence
gate (0.75 vs 0.85) is a cheap draft-length policy idea.
