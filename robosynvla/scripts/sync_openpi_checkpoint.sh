#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

HOST="${1:-87}"
MODEL="${2:-click_bell_sim_seed1000_bs512_8gpu}"
CHECKPOINT_ID="${3:-10000}"
CONFIG="${ROBOSYN_TRAIN_CONFIG:-pi05_base_robosynchallenge_full}"
[[ "$CHECKPOINT_ID" =~ ^[0-9]+$ ]] || die "checkpoint id must be a non-negative integer"
command -v rsync >/dev/null 2>&1 || die "rsync is required"

remote_root="/workspace/RoboSynVLA/runs/pi05/checkpoints/$CONFIG/$MODEL/$CHECKPOINT_ID"
local_root="$RUN_ROOT/pi05/checkpoints/$CONFIG/$MODEL/$CHECKPOINT_ID"
ssh "$HOST" "test -f '$remote_root/params/_METADATA' && test -f '$remote_root/params/manifest.ocdbt' && test -f '$remote_root/_CHECKPOINT_METADATA'" || \
    die "remote checkpoint is missing or incomplete: $HOST:$remote_root"

mkdir -p "$local_root"
rsync_args=(-a --info=progress2)
dry_run=false
if [[ "${ROBOSYN_SYNC_DRY_RUN:-0}" == 1 ]]; then
    rsync_args+=(--dry-run)
    dry_run=true
fi
rsync "${rsync_args[@]}" "$HOST:$remote_root/params/" "$local_root/params/"
rsync "${rsync_args[@]}" "$HOST:$remote_root/assets/" "$local_root/assets/"
rsync "${rsync_args[@]}" "$HOST:$remote_root/_CHECKPOINT_METADATA" "$local_root/_CHECKPOINT_METADATA"

if $dry_run; then
    note "Dry-run validated inference-only checkpoint transfer: $HOST:$remote_root"
else
    note "Synced inference-only checkpoint (train_state intentionally omitted): $local_root"
fi
