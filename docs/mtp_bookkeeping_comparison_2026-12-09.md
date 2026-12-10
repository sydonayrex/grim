# MTP / speculative bookkeeping: grim vs strata, basalt, radiance

2026-12-09. Question: how do the three reference engines manage the state that a verify
window mutates, and what does grim's audited section do differently?

## The one invariant they all keep

Only ACCEPTED rows ever reach live state. Rejected rows live in scratch and are
overwritten, never rolled back.

- **strata** (`engine/src/core/verify.cpp::Verifier::commit`): a device commit graph reads
  `h_commit = [n_keep, n_keep-1, pos(0..n_keep), -1 for rejected rows]` and publishes exactly
  the accepted prefix. One-token windows self-commit (no graph). The commit is async on the same
  stream; the next window is ordered after it. The MTP drafter has its own K/V and its header
  says speculative cells - draft steps and rejected window rows - "never touch indexer state and
  are simply overwritten when their positions are processed again".
- **basalt** (`src/dense/forward.cpp::commit_window`): the window writes per-session rows into
  `WindowScratch::rec_{h,qkv,gate,beta}`; `gdn_commit_layers` with `n_keep` on device publishes
  the first n rows into the live GDN state. A one-row batch window writes state in place
  (`state_written`). Commit runs on a side stream with fork/join events; the next window waits.
- **radiance** (`abi/rad_gdn_anchor.h`, anchor state form): one committed state (the anchor)
  plus one replay record per verified row (normalised k per 32-row group, raw v, decay exponent,
  beta). The next step replays the first `num_accepted` records onto the anchor; the tree
  verify's ADV_COMPACT moves the accepted path's records to the front. Rejected rows are records
  that never replay.

## What grim does in the same section

`SpeculativeCausalLm::decode_native_mtp`:
- the verify forward runs DIRECTLY against live session state (KV rows + GDN/conv state written
  in place for base + draft rows),
- on accept: `kv.commit(accepted_count)` keeps the rows; the model forward has already advanced
  the state,
- on reject: restore a snapshot (`restore_recurrent_state`) and replay the accepted prefix with
  M=1 forwards, then re-draft.

Differences that follow:
1. **Mutation vs publication.** strata/basalt/radiance publish accepted rows; grim mutates live
   state and recovers by rollback. Rollback correctness therefore depends on snapshot coverage.
2. **Snapshot coverage.** grim's Qwen35 snapshot captures conv + ssm state (and KV rows only
   under `GRIM_HYBRID_PREFIX=1`). On the 27B runs `session.kv_mut()` is None (KV lives in the
   per-layer caches), so the reject path's `rollback_to` never runs; recovery relies on the
   snapshot plus re-running the base forward over the stale rows.
3. **Cost.** grim pays extra M=1 forwards on every reject; basalt/radiance pay a replay of
   accepted records only (radiance's replay is the plan's deferred D1).
4. **Positions.** strata's commit carries an explicit position per kept row; grim relies on the
   model's `advance_pos(seq_len)` plus explicit position tensors, and the session mirror can
   drift from the real position on graph-served steps.
5. **Nextn cell position.** strata documents the vLLM convention: cell i pairs the residual at
   position i with token i+1 at rope position i and predicts i+2. That supports
   `bonus_pos = positions.last()` (grim's `predict_multi_after_forward`); grim's
   `enqueue_chained_draft` adds +1, so the two call sites disagree and the chained one is the
   suspect under this convention.

## Transferable to grim (matches the plan's deferred items)

- Per-row GDN commit (basalt's `gdn_commit_layers` + device `n_keep`) or anchor/replay records
  (radiance) instead of host snapshots (plan D1).
- Run the verify window in speculative slots so rejected rows never touch live state (plan
  north star; grim today relies on restore).
- Carry explicit per-row positions in the commit (strata) rather than a session mirror.

## paiton-vllm-plugin (added on request)

`_vendor/qwen38/compat/overlays/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
(vLLM's GDN spec-decode path, 2083 lines):

- Requests carry state slots (`spec_state_indices_tensor`); tokens are split into
  spec and non-spec groups (`spec_token_indx` / `non_spec_token_indx`,
  `spec_query_start_loc`).
- The conv-state update is called with `num_accepted_tokens` and the spec query
  start locations (line ~1454-1467), and the SSM recurrent update gets
  `initial_state=ssm_state, ssm_state_indices=spec_state_indices_tensor,
  num_accepted_tokens=num_accepted_tokens` (lines ~1575-1582, repeated for the
  fused/decode variants at ~1837/~1876).
- Meaning: the state kernels apply exactly the accepted rows to the live state.
  Rejected rows are never applied; there is nothing to roll back.

So the invariant holds for all four references (strata commit graph, basalt
gdn_commit_layers, radiance anchor replay, paiton/vLLM num_accepted_tokens):
accepted rows only, applied at the state update itself. grim is the outlier:
its window writes all rows into live state and recovers by snapshot+replay.
