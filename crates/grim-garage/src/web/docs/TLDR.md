# Purpose

Standalone help pages for the dashboard: `rocm.html` (AMD ROCm acceleration),
`qlora.html` (QLoRA fine-tuning), `hyperparams.html` (hyperparameter tuning), and
`bolt-on.html` (sidecar adapter bolt-ons). Each is a self-contained HTML document.

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer/Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain; the baseline (`verification-before-completion`, `honesty`,
`requirements-clarity`) always applies.

- Documentation changes
  - Source: `technical-writer`
  - Trigger: editing or adding a help page.

# Local Contracts

- **Self-contained HTML.** Each page links `/app.css`, `/katex/katex.min.css`,
  `/katex/katex.min.js`, and `/katex/auto-render.min.js`, and carries a
  `← Back to Grim's Garage Dashboard` link to `/`.
- **Math via KaTeX auto-render.** Inline math uses `$...$`, display math `$$...$$`
  (delimiters configured in the `renderMathInElement` onload call).
- **No build step, no Rust.** These are static assets; keep markup and inline `<style>`
  blocks consistent across sibling pages.
- **Reachability.** Pages are served only if present in the embedded asset tree; today
  `routes.rs` embeds the crate-root `web/`, which has no `docs/` directory.

# Work Guidance

- Edit the HTML directly; there is nothing to compile.
- Preview by opening the file in a browser (or copying it into the embedded tree) and
  confirm the KaTeX scripts load and math renders.

# Verification

- Every `/katex/...` and `/app.css` reference resolves to an existing asset.
- Manual browser check that `$...$` and `$$...$$` render.
- Evidence status: no automated test covers these pages.

# Child TLDR Index

No child TLDRs.
