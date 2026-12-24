# MTP row tolerances (frozen 2026-12-22, declared before measurement)

The M-row verify gate is tiered. Bitwise equality is required only where the
property is a codec invariant or a single row's math; composed rows are gated
on a declared epsilon plus argmax, and wide rows on a distribution distance.

| Stage | rel-L2 eps | argmax |
|---|---:|---|
| GDN/KDA state | 1e-3 | exact |
| short-conv | 2e-1 | exact |
| layer output / logits | 1e-2 | exact |
| M>=5 logits | 2e-2 rel-L2 and KLD <= 0.02 | top-1 >= 99% |

## Rules

- **M=2 has no epsilon.** It stays bitwise. If bitwise M=2 cannot be met, MTP
  stays off (`GRIM_MTP=off`); there is no signed downgrade.
- **M=3/4** passes only if every stage is inside its eps AND `argmax_bad == 0`.
- **M>=5** passes only if rel-L2 <= 2e-2, KLD <= 0.02 and top-1 agreement is
  >= 99%. The row KLD is full-vocab over the same fixed window set as the parity
  table, `KLD(p_target || p_row)` with the M=1 row as the target, averaged per
  row.
- O5(b)'s sampled KLD (the 128 fixed prompts x 256 tokens, mean per token) uses
  the same 0.02 bound but is a different measurement: end-to-end sampling
  distribution of the speculative arm vs the plain arm.

## Provenance

Declared before measurement in Phase 0 of the Grim Majesty remediation
(`plans/PLAN-grim-majesty-remediation.md` section 1.6), seeded from the
recorded M=3/4 graph tolerances (KDA 1e-3, ShortConv 2e-1, follow 1e-2) in
`plans/audit-grim-majesty.md` (C3) and `mtp_speed_accuracy_plan-AUDIT-2026-12-20.md`
(D2). **Changes after measurement need owner sign-off** and are logged in the
audit. Do not edit this table to make a run pass; a run above eps is a finding.

## Where the gate runs

- M=2..5 tiered parity per format (grouped GPU command):
  `GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test mtp_window_kernel_parity`
  (M=2 bitwise) and `... --test mtp_row_tiers` (M=3/4 eps, M>=5 KLD).
  Both are GPU-gated; neither runs during code phases.
