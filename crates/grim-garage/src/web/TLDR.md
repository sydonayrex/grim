# Purpose

Static browser assets for the Garage dashboard: the single-page `index.html` (tab nav for
training, quant repack, bolt-ons, dataset/tokenizer, settings, chat, diffusion, audio,
diagnostics), `app.css` (OKLCH theme tokens, dark/light), `app.js` (vanilla JS: tab
switching, `fetch` calls against `/api/*`, SSE metrics), `docs/` help pages, vendored
`katex/`, plus `hero.jpg` and `logo.png`.

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer/Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain; the baseline (`verification-before-completion`, `honesty`,
`requirements-clarity`) always applies.

- Frontend work
  - Source: `frontend-patterns`
  - Trigger: changing the dashboard markup, styling, or app.js behavior.
- Accessibility review
  - Source: `accessibility`
  - Trigger: new interactive controls, labels, or keyboard behavior.

# Local Contracts

- **No build step.** Plain static files served as-is; edit HTML/CSS/JS directly.
  `index.html` loads `/app.css`, `/app.js`, `/hero.jpg`, and `/logo.png` by absolute URL.
- **API calls stay relative.** `app.js` uses `fetch('/api/...')` against the same origin;
  never hard-code a host or port.
- **Embedded-tree note.** The axum router embeds the crate-root `web/` folder via
  `rust_embed` (`routes.rs`: `#[folder = "web/"]`), with per-extension MIME types and an
  `index.html` fallback for unknown non-`api/` paths. Nothing in the crate references
  `src/web/` by path, so edits here do not reach the running server unless the embedded
  tree is updated.
- **Docs pages are standalone.** Each file in `docs/` is a self-contained HTML page that
  links `/app.css` and `/katex/*` and has a back link to `/`.
- **KaTeX is vendored.** Never hand-edit `katex/` (see its TLDR).

# Work Guidance

- Run the server: `cargo run -p grim-garage --bin grim-garage`, then open
  `http://127.0.0.1:8741/`.
- Asset-serving tests: `cargo test -p grim-garage --test web_routes_integration`.
- Keep the UI on the same-origin API; the server defaults to loopback only.

# Verification

- `cargo test -p grim-garage --test web_routes_integration`
- Manual check: load `/` and each tab in a browser; confirm no console errors.
- Evidence status (2026-12-20, rustc/cargo 1.98.0): the crate-wide
  `cargo test -p grim-garage --no-fail-fast` exited 0, including
  `tests/web_routes_integration.rs` (10 passed). No browser check is recorded.

# Child TLDR Index

docs/
    Purpose: Standalone help pages (ROCm, QLoRA, hyperparameters, bolt-ons)
    TLDR: docs/TLDR.md

katex/
    Purpose: Vendored KaTeX math-rendering assets - do not edit by hand
    TLDR: katex/TLDR.md
