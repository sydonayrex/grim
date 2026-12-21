# Purpose

`dist/` holds the installer payload for a system-wide grim deployment:
`install.sh` installs the binary, a `grim` system user, configuration, and a systemd
service; `grim-config` prints the runtime configuration the daemon will use.
`scripts/build-release.sh` packages both into the release tarball.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../TLDR.md`).

- Baseline (always) - Source: `verification-before-completion`, `honesty`,
  `requirements-clarity`; Trigger: every task.
- Installer / service / packaging changes - Source: `release-engineering`; Trigger:
  editing `install.sh`, `grim-config`, the systemd unit, or the install layout.

# Local Contracts

- **Install layout** (`install.sh`): binary `/usr/local/bin/grim`; helper
  `/usr/local/bin/grim-config`; environment `/etc/grim/environment`; config
  `/etc/grim/grim.toml`; logs `/var/log/grim/serve.log`; data
  `/var/lib/grim/{models,plugins,cache/hsaco}`; unit
  `/etc/systemd/system/grim.service`; system user/group `grim`, added to the
  `video`, `render`, and `kvm` groups.
- **Loopback by default.** `GRIM_HOST=127.0.0.1`, `GRIM_PORT=11434` (SSRF-safe
  posture); exposing the server means editing `/etc/grim/environment` and running
  `systemctl restart grim`.
- **Binary acquisition order**: `GRIM_BINARY_PATH`, the release build output
  (`grim` in the Cargo target directory), `./grim`,
  a local release tarball in `dist/` (its `.sha256` is verified when present), and
  otherwise `cargo build --release`. `install.sh` also defines
  `download_and_verify_release` (fetch `grim-<version>-linux-x86_64-rocm.tar.gz` from
  `GRIM_DOWNLOAD_URL` and verify its `.sha256`), but the current install flow does not
  call it.
- **Hardware detection order** (first match wins): ROCm (`rocminfo` plus
  `/dev/dri`/`/sys/class/kfd`), CUDA (`nvidia-smi`), Metal (Darwin,
  `system_profiler`), Vulkan (`vulkaninfo`), else CPU. Multiple GPUs set
  `GRIM_PARALLEL=Yes` and `GRIM_TP_SIZE=<count>`.
- **Actions**: `install` (default), `config`, `uninstall [purge]`; anything else
  prints usage and exits 1. `purge` also removes `/etc/grim`, `/var/log/grim`,
  `/var/lib/grim`, and the `grim` user/group.
- **Idempotence.** An existing `/etc/grim/grim.toml` is never overwritten;
  `/etc/grim/environment` is rewritten from detection on every install.
- **ROCm-only kernel tuning.** After install, `install.sh` runs `grim tune --device 0
  --output-dir /var/lib/grim/cache/hsaco`; a failure is a warning (lazy JIT fallback),
  not an install failure.
- **`grim-config`** sources `/etc/grim/environment` when readable, delegates to
  `install.sh config` when the installer is executable next to it, and otherwise
  prints default values.

# Work Guidance

- Install: `sudo dist/install.sh`
- Show detected runtime config: `dist/install.sh config` or `dist/grim-config`
- Uninstall: `sudo dist/install.sh uninstall` (or `... uninstall purge`)
- Package a release: `scripts/build-release.sh [version]` (includes `install.sh`,
  `grim-config`, `grim.toml.example`, and the release binaries).

# Verification

- Syntax (ran 2026-12-20): `bash -n dist/install.sh` and `sh -n dist/grim-config` are
  clean.
- Real verification requires a root/systemd host: run the installer and confirm
  `systemctl status grim` plus `dist/install.sh config`. No install was performed
  while writing this TLDR.

# Child TLDR Index

No child TLDRs.
