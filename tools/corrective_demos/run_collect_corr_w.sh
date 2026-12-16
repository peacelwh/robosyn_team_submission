#!/bin/bash
# 3090: collect corrective item_assembly demos with the official recorder.
#   bash run_collect_corr.sh <gpu> <target> <scene_seed> <log.jsonl> [switch] [strategy]
set -u
G=$1; N=$2; S=$3; LOG=$(realpath -m "$4"); SW=${5:-230}; STRAT=${6:-relative}
OV=/scratch/robosyn_overlay_collect
cd "$OV"
export EMBODICHAIN_SIM_EXIT_PROCESS=0
exec /workspace/RoboSynVLA/scripts/with_nvidia_userspace.sh env PYTHONPATH="$OV:$OV/scripts" \
    /workspace/RoboSynVLA/.conda/robosyn/bin/python /scratch/research/collect_corrective.py \
    --gym_config configs/item_assembly/random_corr_w${WK}/gym_config.json --action_config configs/item_assembly/action_config.json \
    --num_envs 1 --gpu_id "$G" --headless --target "$N" --scene_seed "$S" --switch "$SW" --strategy "$STRAT" --log "$LOG"
