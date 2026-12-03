#!/usr/bin/env bash
# grim-serve-sandbox.sh — Unprivileged bubblewrap (bwrap) sandbox launcher for grim-server
# (hrx P1.3 pattern: zero host networking, RO-bind weights at exact paths, per-node GPU grants).
#
# Usage:
#   scripts/grim-serve-sandbox.sh --socket-dir ./serve-sock \
#     --ro-bind /drive/bigfast/grim/models \
#     --rw-bind /tmp/grim-prefix-cache \
#     --gpu all -- \
#     ./target/release/grim-cli serve --host 127.0.0.1 --port 8080
set -euo pipefail

BWRAP="${BWRAP:-/usr/bin/bwrap}"
SOCKET_DIR=""
RO_BINDS=()
RW_BINDS=()
GPU_NODES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --socket-dir) SOCKET_DIR="$2"; shift 2 ;;
    --ro-bind)    RO_BINDS+=("$2"); shift 2 ;;
    --rw-bind)    RW_BINDS+=("$2"); shift 2 ;;
    --gpu)
      if [[ "$2" == "all" ]]; then
        for n in /dev/dri/renderD*; do [[ -e "$n" ]] && GPU_NODES+=("$n"); done
        [[ -e /dev/kfd ]] && GPU_NODES+=("/dev/kfd")
      else
        GPU_NODES+=("$2")
      fi
      shift 2
      ;;
    --) shift; break ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "$BWRAP" ]]; then
  echo "error: bubblewrap not found at $BWRAP (install bubblewrap)" >&2
  exit 1
fi

ARGS=(
  --unshare-net
  --unshare-pid
  --die-with-parent
  --ro-bind /usr /usr
  --ro-bind /lib /lib
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache
  --proc /proc
  --dev /dev
  --tmpfs /tmp
)
[[ -d /lib64 ]] && ARGS+=(--ro-bind /lib64 /lib64)

if [[ -n "$SOCKET_DIR" ]]; then
  mkdir -p -m 0700 "$SOCKET_DIR"
  ARGS+=(--bind "$SOCKET_DIR" /run/grim)
fi
for p in "${RO_BINDS[@]}"; do
  ARGS+=(--ro-bind "$p" "$p")
done
for p in "${RW_BINDS[@]}"; do
  mkdir -p "$p"
  ARGS+=(--bind "$p" "$p")
done
# Bind individual GPU render/kfd nodes only (never whole /dev/dri -> prevents hotplug escalation).
for dev in "${GPU_NODES[@]}"; do
  ARGS+=(--dev-bind "$dev" "$dev")
done

exec "$BWRAP" "${ARGS[@]}" -- "$@"
