# MTP release gate - 2026-12-10

Criteria source: `plans/mtp/lane-G-release.md` (Task 11). Owner of the flip:
the human owner; the plan never flips it. This supersedes the 2026-12-09 table
in `docs/mtp_release_gate_2026-12-09.md` (that one was written before the p2
bookkeeping fixes and on the f32 KV arena).

Model: `/home/nelson/.grim/models/Qwen3.5-27B-MTP-Q4_K_M.gguf` (the MTP
variant - the official Qwen3.5-27B GGUF carries no nextn tensors).
Binary: `mtp/integration` at this commit. Every GPU command runs under
`flock /tmp/grim-gpu.lock`.

## Verdict

PENDING - filled from the matrix/soak artifacts below.

## Fixes in this session (each with its cause and its gate)

| Fix | Cause | Gate |
|---|---|---|
| `Qwen35Session::set_pos` delegates to the inner session | `SessionT::set_pos` has a default NO-OP body and the wrapper was never forwarding it, so the post-reject rewind was dropped and the next forward wrote KV one row ahead | `qwen35_session_set_pos_reaches_the_inner_session` (mutation: removing the override is RED) |
| `plain_step_after_draft_disable` publishes `last_accepted_tokens = 1` | The depth authority's d=0 step emits one row but left the previous verify count, so the caller consumed two rows from a one-row tensor and duplicated a token | `depth_zero_plain_step_publishes_one_emitted_row` (mutation: dropping the line is RED) |
| 2-row window defaults `out_proj` to the row-wise M=1 kernel | The batched ssm_out matmul sums in a different order than the M=1 GEMV (1-2 ulp) and flips greedy tokens at near ties | `qwen35_verify_row_bitwise_equals_decode_row` (8 boundary positions; un-ignored) |
| Sampled drafts condition on `argmax(base row)` | The sampled arm used a stale `last_sampled_token`, making the draft near-zero probability under the target | measured p(draft) 1e-4 -> 0.2-0.7 |
| Verify uniforms derive from the position when no request RNG exists | A fixed seed returned `u[0]=0.86` on every step, collapsing sampled acceptance | sampled acceptance 0.0 -> 0.73 |
| Sampled drafts verify with the exact p/q rule | The nextn's full distribution was thrown away by marking the block point-mass | sampled arm 0.71x -> 1.05x |
| Skip the recurrent snapshot when the commit plane is armed | The snapshot cost 17 ms/step (fresh device buffers per layer) and the plane makes it redundant; an armed plane that commits nothing now fails loud | step wall 118 -> 101 ms |
| `last_hidden_row` slices on device | The host path pulled the whole hidden state over PCIe per draft (O(ctx)) | not separately timed |
| Nextn prefill backfill capped (256 rows) and its shape warmed at load | The backfill ran a whole nextn layer over every prompt row inside TTFT (67 ms at 505 tokens), plus shape-cold JIT | TTFT 2418 -> 1967 ms at ctx 505 |

## Criteria table

| # | Criterion | Pass condition | Verdict | Evidence |
|---|---|---|---|---|
| 1 | Task 3 bitwise tests, 8 boundary positions | all PASS | | |
| 2 | 500-run greedy soak (EOS-in-window, rp != 1, 32k, boundary positions) | 0 divergences | | |
| 3 | Same soak with K8V4 (or Q8) KV on both sides | 0 divergences | | |
| 4 | Decode tok/s, MTP on vs off, ctx 512/4096/32768, 3 repeats | >= baseline S at every ctx; no ctx below 1.0 | | |
| 5 | TTFT with MTP on vs off | no regression > 2% | | |
| 6 | Sampled T=0.7 | not slower than MTP off | | |
| 7 | Rollback: each flag off restores baseline numbers | verified once | | |

## Speed artifacts

`benches/baseline/decode_2026-12-10/` holds the per-run JSON
(`ctx<len>_mtp<off|on>_rep<n>.json`), the soak references and divergence
files.
