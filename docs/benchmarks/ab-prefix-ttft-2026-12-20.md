# A/B Ledger - L3 Prefix-Cache TTFT (hybrid-free), 2026-12-20

Lane L3 of `plans/PLAN-moe-placement-adoption-2026-12-20.md`. Branch
`ship/L3-prefix-ttft` (worktree `/tmp/ship-L3`, base `origin/main` @ `e02528f08`).

## Tuple (pinned)

| Field | Value |
|---|---|
| Model / quant | `models/Llama-3.2-1B-Instruct-Q4_1.gguf` (plain GQA, 16 all-attention layers, 8 KV heads, head_dim 64, vocab 128256, `has_recurrent_state() == false`) |
| Prompt set | deterministic in-vocab tokens: one 512-token prefix, 4 distinct 16-token continuations |
| Tokens | 528 per request (prefix 512 + continuation 16) |
| Context | ctx 1024; `max_batched_tokens` and `chunked_prefill_size` pinned (one prefill pass per prompt) |
| Seed | fixed LCG seeds (`0xA11CE` prefix, `0xB0B+i` continuations) - fully deterministic prompts |
| Card | RX 9070 XT (`gfx1201`), `HIP_VISIBLE_DEVICES=0`, `flock /tmp/grim-gpu.lock`, idle GPU |
| Build | `--release` (debug numbers were only used to iterate) |
| Noise floor | `max(1%, 3xMAD)` over the 4 cold samples = **92.96 ms** |

Gated continuation positions: 513-528 (1-indexed) = logit rows 512..527 of the
full prefill = exactly the 16 rows a warm request computes after seeding.

## Commits

- `fbe107f30` - `PrefixCheckpoint::validate()` + engine disk-prefix save/load wiring.
- `d588ae077` - `crates/grim-engine/tests/prefix_ttft_gpu.rs`.
- `361918b04` - this ledger (plus a whitespace-only follow-up and the repeat-run note).

## validate() evidence (first thing the harness does)

Checkpoint captured from the live session at depth 512 after a real 528-token
prefill: **16 attention layers, 0 recurrent layers, F32 KV pages,
33,554,432 B** (32 blocks x 16 layers x K+V).

```
[l3] validate(): ACCEPT (kv_dtype=F32, attn_layers=16, gdn_layers=0, kv_bytes=33554432)
[l3] validate(): ACCEPT after disk roundtrip (319.8 ms)
```

The disk roundtrip goes through `DiskPrefixStore::save` /
`load_with_env` (magic, version, model fingerprint, env hash, dtype tag,
CRC32) and the reloaded checkpoint's bytes equal the captured ones exactly.
`validate()` rejects any non-F32 KV dtype, any recurrent layer count or
recurrent payload, and malformed payloads - covered by unit tests in
`crates/grim-memory/src/prefix_store.rs`.

## TTFT (ms), release, engine's own `last_ttft_ms` (prefill wall time)

Paired and alternating (cold, warm) x 4 after 2 untimed warmups. Cold = radix
cache not consulted; warm = the 512-token prefix admitted from the pool.

| Pair | Cold | Warm | Warm drop |
|---|---|---|---|
| 0 | 532.37 | 106.60 | 80.0% |
| 1 | 357.42 | 83.74 | 76.6% |
| 2 | 301.29 | 78.73 | 73.9% |
| 3 | 295.45 | 78.51 | 73.4% |
| **Median** | **329.36** | **81.23** | **75.3%** |

Gain 248.13 ms vs noise floor 92.96 ms. **Acceptance (warm TTFT >= 20% lower):
PASS.**

Repeat run (same binary, same tuple, idle GPU): cold median 337.68 ms, warm
median 84.16 ms, drop **75.1%**, noise floor 113.20 ms - and the per-pair
logit diffs are byte-for-byte the same numbers as above (both arms are
deterministic).

## Logit exactness of the 16 gated rows (warm vs cold)

Declared criterion: bitwise, or KL(cold||warm) <= 1e-2 AND max-abs <= 1e-2 x
max|cold| AND no hard top-1 flip (a flip whose cold top-1/top-2 margin is below
that row's cross-arm max-abs is a near-tie - the house MTP convention; the
strict top-1 count is reported too).

| Pair | Bitwise | Worst KL | Top-1 | Max abs | Max rel | Exact |
|---|---|---|---|---|---|---|
| 0 | no | 3.877e-8 | 16/16 | 1.470e-3 | 4.431e-4 | yes |
| 1 | no | 3.576e-8 | 16/16 | 1.343e-3 | 3.080e-4 | yes |
| 2 | no | 4.132e-8 | 15/16 (1 near-tie) | 1.379e-3 | 4.245e-4 | yes |
| 3 | no | 7.152e-8 | 16/16 | 1.872e-3 | 3.836e-4 | yes |

The single top-1 disagreement (pair 2, gated row 12) is a near-tie: cold
margin 5.746e-5 vs row max-abs 8.012e-4 (warm margin 1.595e-4). Strictly,
warm vs single-pass cold is **not bitwise**; the difference is the M=528 vs
M=16 kernel-shape dispatch, not the reuse.

### Attribution probe (decides that claim)

Chunked cold prefill (512 + 16) so both arms run the tail with M=16, and the
populate's first pass is M=512:

```
[l3] probe (M=16 tail both arms): bitwise=true worst_kl=0.000e0 top1=16/16 max_abs=0.000e0 rel=0.000e0
```

With matched shapes the warm (seeded) tail is **bitwise identical** to the cold
(recomputed) tail: the prefix seed/hydrate path introduces zero numerical
difference. The residual in the table above is entirely the 16-row vs 528-row
kernel dispatch.

## Diagnostics

- **Hit rate**: repeated-prefix requests 4/4 = 100% (exactly 512 tokens each;
  engine counters over the whole run 7 hits / 9 lookups = 0.78, the misses being
  the two populate requests).
- **Pool occupancy**: 69/256 blocks = 27% (2,260,992 / 8,388,608 B of base block
  storage) at the end of the run.
- **Restore ms**: 319.8 ms for the 33.5 MB checkpoint (save + load + validate in
  release; CRC32 over the payload dominates). Repeatability: cold repeat and
  warm repeat are both bitwise identical, so each arm's samples are
  deterministic.

## Conditions audit

- Hybrid-free path: Llama reports no recurrent state, so `model_uses_hybrid_kv`
  is false and the radix seed is admitted without `GRIM_HYBRID_PREFIX`; the
  hybrid fail-closed gate is covered by `tests/radix_hybrid_gate.rs`.
- Same binary for both arms (one process, arms toggled via `radix_enabled`).
- Pool populated by the first request; admission enabled (`target_ttft_ms`
  2000, asserted in the harness).
- CPU logit oracle `tests/radix_prefix_reuse.rs` unchanged and green (4/4,
  bitwise on CPU).

## Verdict

**ACCEPT.** Warm TTFT is 75.3% below cold (>= 20% required) beyond the noise
floor; the 16 gated rows are exact within the declared KL/max-abs bands, and
bitwise-exact when kernel shapes are matched. The only strict-criterion miss is
one near-tie top-1 flip attributable to M-shape dispatch noise.
