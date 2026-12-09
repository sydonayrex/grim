# MTP interface requests / seam decisions

Append-only notes between lanes. Task 0 owner answers here.

## Task 0 decisions (seam merged)

1. **Base branch is `0c7db879`, not local `main`.** Local `main` (775ecdc2) is 70
   commits behind the trunk tip the plan was written against. All `mtp/*`
   branches are cut from `0c7db879`. Rebase on `0c7db879`/the integration tip,
   never on stale `main`.
2. **`DraftBlock.point_mass: bool` added.** Adding the field touched every
   existing `DraftBlock` literal with a mechanical `point_mass: false`
   (behavior unchanged). Lane C owns flipping `qwen35_mtp_adapter.rs`,
   `tiny_draft_backbone.rs`, `eagle3_drafter.rs` to `true` where the proposer is
   deterministic.
3. **`verify_dispatch` is called at the two block verify sites** in
   `decode_native_mtp` (1-pass block path and the eager draft-rows path). The
   `PointMass` arm calls `hooks::verify::point_mass_path(...)`, a stub that
   returns `Error::Unimplemented` until Lane C fills it. The chained verify path
   has no `DraftBlock` and stays `Existing`.
4. **`hooks::tree::tree_uniforms` keeps the clone-per-draw bug on purpose.**
   `tests/seam_defaults.rs::tree_uniforms_matches_legacy_sequence` pins the
   legacy bits (seed 123456789 -> `0x3bea_a800` repeated). Lane C updates that
   golden in the same change that fixes the RNG.
5. **`hooks::tree::commit_tree` keeps `commit(emitted-1)` without a prefix
   check.** Lane C adds the BFS-prefix refusal there.
6. **`hooks::greedy::GreedyVerifier`** trait exists and
   `SpeculativeCausalLm::set_greedy_verifier` installs it. The wrapper calls it
   in the greedy ROCm branch after the repeat-penalty fallback; `None` (default)
   keeps the host loop. Lane E wires the engine.
7. **`hooks::source::pick(pending_mtp_draft, greedy, cost)`** reproduces the
   legacy suffix gate. Lane F fills the arbitration body.
8. **`SpecStats` is wrapper-level** (`Mutex<SpecStats>`) and reported via
   `CausalLm::spec_stats`. `hooks::stats::on_step` folds one step.
   `hooks::ledger::{StepLedger, Stage}` has the pure math; Lane A adds timing.

## Open

- Pre-existing red at the base commit:
  `speculative_e2e_integration::test_confidence_scheduler_dynamic_block_length_and_adaptation`
  fails at `0c7db879` without any MTP changes. Not a seam regression; do not
  attribute it to a lane.
