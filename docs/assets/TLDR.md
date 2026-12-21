# Purpose

Vendored media for documentation: three 1400x900 PNG screenshots -
`server_dashboard.png` and `garage_dashboard.png` (embedded by the root `README.md`) and
`garage_chat_studio.png` (currently unreferenced). No code, text, or generated content.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. No extra skill applies to binary media.

# Local Contracts

- Binary documentation inputs only - do not add source files, scripts, or notes here.
- Keep file names stable: documents reference these images by relative path, so replace
  an image in place rather than renaming it.

# Work Guidance

- Add an image only when a document embeds it, and add that reference in the same change.
- Prefer PNG at a documentation-usable size; the current set is uniformly 1400x900.

# Verification

- Every image is referenced: `grep -rn "<file-name>" README.md docs` finds at least one
  use, and the relative link resolves from the referencing document.

# Child TLDR Index

No child TLDRs.
