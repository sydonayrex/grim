# Purpose

Vendored KaTeX distribution used to render math in the sibling `docs/*.html` pages:
`katex.min.js`, `katex.min.css`, and `auto-render.min.js`.

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer/Git
maintainer) in `sydonayrex/grim`. The content itself is upstream KaTeX.

# Skills

Inherit the root chain; the baseline (`verification-before-completion`, `honesty`,
`requirements-clarity`) always applies. No specialized skill is needed.

# Local Contracts

- **Vendored third-party content.** These are upstream KaTeX release artifacts. Do not
  edit them by hand, reformat them, or patch them - any change would be lost on the next
  vendor drop and is unreviewable in minified form.
- **Replace wholesale.** To update, drop in all three files from the same upstream
  release; versions must match (`auto-render.min.js` requires `katex`).
- **Fonts are external.** `katex.min.css` references `fonts/KaTeX_*` (woff2/woff/ttf),
  which are not present in this directory; math may render without the intended
  typefaces unless the fonts ship alongside.
- No Rust code references this directory directly.

# Work Guidance

Replace the files from one upstream release; then reload a docs page and confirm `$...$`
and `$$...$$` still render.

# Verification

- `grep -o "url(fonts/[^)]*)" katex.min.css | sort -u` lists the font files the CSS
  expects - check whether they are shipped.
- Manual browser check of a docs page.
- Evidence status: no automated test covers these assets.

# Child TLDR Index

No child TLDRs.
