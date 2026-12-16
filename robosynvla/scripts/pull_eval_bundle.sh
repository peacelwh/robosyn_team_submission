#!/usr/bin/env bash
# Run ON a new simulation/evaluation node (an NVIDIA RTX machine with Vulkan), from an
# `ssh -A` session so the forwarded key can reach the training node's shared /data.
# Pulls only what closed-loop evaluation needs (~2 GB + 5 GB per export):
#   RoboSynVLA code, upstream RoboSynChallenge without policy venvs/datasets,
#   EmbodiChain, simulator scene assets, DexSim/warp wheels, the LeRobot source
#   checkout and the PaliGemma tokenizer.
#
#   bash pull_eval_bundle.sh <dest_project_dir> [export_name ...]
#   e.g. bash pull_eval_bundle.sh ~/RoboSynVLA pi05_all10_sim_seed1000_30000_bf16
set -euo pipefail
DEST="${1:?destination project directory}"; shift
SRC="${ROBOSYN_BUNDLE_SOURCE:-root@train-node:/workspace/RoboSynVLA}"
SSH="ssh -o BatchMode=yes -p ${ROBOSYN_BUNDLE_PORT:-164}"
mkdir -p "$DEST/data/cache/openpi" "$DEST/exports"
common=(-a --partial --exclude '__pycache__')
rsync "${common[@]}" -e "$SSH" --exclude '/.conda' --exclude '/data' --exclude '/runs' --exclude '/exports' \
    --exclude '/checkpoints' --exclude '/upstream' --exclude '/EmbodiChain' --exclude '/artifacts' \
    --exclude '/environment' --exclude '/references' --exclude '/logs_*' --exclude '/compat' "$SRC/" "$DEST/"
rsync "${common[@]}" -e "$SSH" --exclude '.venv' --exclude 'checkpoints' --exclude '/lerobot_dataset' \
    --exclude 'eval_result' "$SRC/upstream/" "$DEST/upstream/"
rsync "${common[@]}" -e "$SSH" "$SRC/EmbodiChain/" "$DEST/EmbodiChain/"
for sub in embodichain_data wheels src openpi/big_vision; do
    mkdir -p "$DEST/data/cache/$sub"
    rsync "${common[@]}" -e "$SSH" "$SRC/data/cache/$sub/" "$DEST/data/cache/$sub/"
done
for export in "$@"; do
    rsync "${common[@]}" -e "$SSH" "$SRC/exports/$export/" "$DEST/exports/$export/"
done
du -sh "$DEST"
echo "BUNDLE_PULLED $DEST"
