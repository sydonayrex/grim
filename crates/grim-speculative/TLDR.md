# Purpose

`grim-speculative` provides grim's speculative decoding: the default-on
`SpeculativeCausalLm` wrapper around a `CausalLm`, a DSpark-style semi-autoregressive
drafter (draft backbone + Markov + confidence heads), model-native Multi-Token
Prediction (MTP) adapters, tree drafting/verification, adaptive depth and width
controllers, and the seam hooks the MTP lanes fill in. It changes how generation runs;
it does not define transformer/Mamba blocks (`grim-models/*`) or backends.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Speculative decoding / MTP
  - Source: `grim-mtp`, `mtp-tuning`
  - Trigger: any change to draft, verify, acceptance, MTP heads, or depth policy.
- Rust systems work
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate.
- Speedup claims
  - Source: `benchmarking`
  - Trigger: claiming tok/s or acceptance improvements - always a same-session on/off
    comparison with commit, arm, prompt, context, and KV cap recorded.

# Local Contracts

- **Strategies.** `Strategy` is `Plain` (no draft bundle), `DSpark` (draft + Markov +
  confidence heads), or `NativeMtp` (target exposes native prediction heads).
- **Lossless verification.** A draft token is accepted with
  `min(1, p(draft) / q(draft))`; on rejection the emitted token is sampled from the
  residual `max(0, p - q)`, and a fully accepted window samples the bonus row from `p`.
  `VerificationOutcome { accepted_count, emitted_tokens }` - an empty `emitted_tokens`
  means the caller must sample from the returned logits (greedy path).
- **KV contract.** `accepted_count > verify_len` is a hard `Error::Session`; after
  verification the wrapper commits exactly `accepted_count` tentatively appended slots.
- **Verify transform and device sampler.** `VerifyTransform::from_params` classifies a
  window from the session's `SamplingParams` (the larger of sampler/session repeat
  penalty): neutral values (temperature 1, top_k 0, top_p >= 1, min_p <= 0, penalty
  <= 1) collapse to `Identity`, everything else is `Sampled {..}` carrying exactly the
  knobs the sampler applies. `device_sampler_supports` is `Identity` only - the device
  rejection kernel softmaxes raw logits and applies no transform - and
  `require_device_sampler_support` is the fail-closed gate (`Error::Unimplemented`);
  a caller must never fall through to the raw-softmax kernel. The host path applies
  the transform to p and q alike.
- **One D2H per proposal round.** `ProposalBuffers` (keyed by `(ordinal, vocab)`,
  retained across rounds) mirrors the device accept kernel's fixed outputs:
  `accepted_count`, emitted ids and the next input token. `begin_round` resets the
  sync counter without freeing, `note_sync` counts D2H copies, and `finish_round`
  accepts exactly one - zero means stale host values, more means the second sync the
  win was supposed to remove. `PROPOSAL_MAX_EMITTED = MTP_WRAPPER_MAX_DEPTH + 1`
  (every draft plus correction/bonus); an over-cap emitted stream is an error, never
  truncated.
- **Packed accept is the default.** The engine's verify readout uses the packed accept
  ABI (`[accepted_len, id0, ...]` per row, read back in one D2H).
  `GRIM_SPEC_ACCEPT_LEGACY=1|true|on` (default off) restores the old two-read path so
  the packed ABI can be A/B'd on GPU without a rebuild; there is no silent fallback.
- **Greedy identity gate.** `identity_gate_verdict` classifies the O5(b) Inkling greedy
  MTP-on vs MTP-off run over the 23 committed prompts (`IDENTITY_PROMPT_COUNT`,
  `data/mtp-prompts/`): a pass needs all 23 prompts, at most `IDENTITY_MAX_DIFFS` (3)
  differing, and each difference a near tie (top-2 gap <= `IDENTITY_NEAR_TIE_NATS` =
  0.02 nats). Verdicts are `Pass`/`Incomplete`/`TooManyDiffs`/`HardDiff`/`UnmeasuredDiff`.
  The classifier is CPU-tested; the model run is GPU-deferred.
- **Draft block.** `DraftBlock { tokens, base_logits: [block_len, vocab], confidence,
  point_mass }`. `point_mass = true` means the proposer is deterministic (argmax / delta)
  and exact verification may use the point-mass arm.
- **No double base forward.** `NativeMtp::predict_multi_after_forward` must not re-run
  the base forward: the token is already in the KV cache, and re-appending it
  desynchronizes the cache (acceptance collapses, output garbles).
- **Recurrent rollback.** `supports_m2_graph()` gates whether the caller may skip the
  pre-window recurrent snapshot; models without the M=2 graph must keep it, or a
  rejected window leaves state advanced past the base row.
- **Documented exactness caveat.** The M=2 decode graph is not bit-equal to eager M=1:
  graph verify is opt-in (`GRIM_MTP_VERIFY_GRAPH=1`/`true`/`on`, default OFF), while
  `GRIM_DECODE_GRAPH_M2` and `GRIM_MTP_1PASS` default ON and are disabled only by
  `0`/`false`/`off`.
- **Session isolation.** Per-request state kept outside the session must be dropped by
  `reset_for_new_session` when a fresh session starts.
- **Reproducibility.** Seeded requests stay reproducible: verify/tree uniforms are drawn
  from one advancing request RNG, never a cloned per-draw RNG.
- **Module map.** `speculative_wrapper` (decode loops + verify), `hooks` (frozen seam
  call sites), `draft_tree` (CAST-style tree + greedy oracle), `draft_policy`
  (draft-source arbitration), `suffix_drafter`, `eagle3_drafter`, `mamba_speculative`,
  `replay_state` (pointer-commit rollback bookkeeping), `native_mtp` + per-model MTP
  adapters, `confidence_scheduler`, `depth_tuner`, `verify_width`, `may_verify`,
  `distill`, `tiny_draft_backbone`/`uniform_markov_head`/`entropy_confidence_head`
  (test doubles and concrete heads).
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-speculative`.
- Test: `cargo test -p grim-speculative --no-fail-fast`; narrow with
  `--test speculative_e2e_integration` or `--lib <test_name>`.
- The wrapper's unit tests (in `speculative_wrapper.rs` and
  `verify_decision_exactness.rs`) include the stochastic-distribution losslessness
  proof over 20k trials.
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-speculative -- -D warnings`.
- Debugging knobs are env-gated: `GRIM_MTP_DEBUG`, `GRIM_M1_DEBUG`, `GRIM_M2_DEBUG`,
  `GRIM_STATE_PROBE`, `GRIM_ROW_DUMP_DIR`, `GRIM_REJECT_DUMP`.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-speculative --offline --no-fail-fast` -
lib target 98 passed; every integration target passed except `mtp_rollback_honesty`
(2 passed, 3 failed: `declined_graph_rollback_takes_the_eager_rebuild`,
`graph_rollback_error_fails_the_step`, `recovered_graph_rollback_skips_the_rebuild`).
These are graph-rollback assertions unrelated to this document (no code was changed).
`cargo fmt` and clippy were not run.

# Child TLDR Index

src/hooks/
    Purpose: Frozen seam call sites (verify dispatch, tree commit, draft source, ledger)
    TLDR: src/hooks/TLDR.md
