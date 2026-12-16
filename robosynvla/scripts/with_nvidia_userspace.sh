#!/usr/bin/env bash
# Exec a command with NVIDIA's OptiX denoiser weights visible at
# /usr/share/nvidia/nvoptix.bin on hosts whose driver was installed without the
# OpenGL/OptiX user-space files.  libnvoptix hard-codes that path, so the
# extracted package directory (scripts/setup_nvidia_userspace.sh) is bind-mounted
# over it inside an unprivileged user+mount namespace.  Nothing outside the
# namespace changes and no root is required.  Hosts that already have the file
# (or ROBOSYN_NO_USERNS=1) exec the command unchanged.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHARE_DIR="${ROBOSYN_NVIDIA_USERSPACE_DIR:-$PROJECT_ROOT/data/nvidia-userspace}/root/usr/share/nvidia"
(( $# > 0 )) || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
if [[ -f /usr/share/nvidia/nvoptix.bin || ! -f "$SHARE_DIR/nvoptix.bin" \
      || "${ROBOSYN_NO_USERNS:-0}" == 1 || -n "${ROBOSYN_IN_NVIDIA_USERNS:-}" ]]; then
    exec "$@"
fi
command -v unshare >/dev/null || { echo "unshare(1) is required for the root-less OptiX weights mount" >&2; exit 1; }
export ROBOSYN_IN_NVIDIA_USERNS=1
exec unshare -Urm bash -c 'mount --bind "$0" /usr/share/nvidia && exec "$@"' "$SHARE_DIR" "$@"
