#!/usr/bin/env bash
# Resume the all10 stage B run (synthetic + 10% real) from its latest committed checkpoint.
#   setsid nohup bash scripts/resume_stage_b.sh 0,1,2,3,4,5,6,7 > logs_train_all10_B_resume.log 2>&1 &
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
GPUS="${1:-0,1,2,3,4,5,6,7}"
n="$(tr ',' '\n' <<< "$GPUS" | wc -l)"
batch="${ROBOSYN_BATCH:-$(( n * 64 ))}"
ckpt="$RUN_ROOT/pi05/checkpoints/pi05_base_robosynchallenge_full/all10_mix0p1_seed1000"
latest="$(ls "$ckpt" | grep -E '^[0-9]+$' | sort -n | tail -1)"
[[ -n "$latest" ]] || die "no committed checkpoint under $ckpt"
note "resuming stage B from step $latest on GPUs $GPUS (batch $batch, fsdp 2)"
# wandb keeps the original run id (wandb_id.txt); offline unless this node is logged in.
[[ -f "$HOME/.netrc" ]] || export WANDB_MODE="${WANDB_MODE:-offline}"
ROBOSYN_DATA_DOMAIN=mixed ROBOSYN_MIX_REAL_RATIO=0.1 ROBOSYN_TRAIN_CONFIG=pi05_base_robosynchallenge_full \
ROBOSYN_TRAIN_SEED=1000 ROBOSYN_TRAIN_RUN_ID="pi05_all10_mix0p1_seed1000_resume_$(date +%Y%m%d%H%M)" \
ROBOSYN_MODEL_NAME=all10_mix0p1_seed1000 ROBOSYN_MIN_FREE_MIB=70000 \
    bash "$PROJECT_ROOT/scripts/train.sh" pi05 all10 "$GPUS" \
    --steps 30000 --batch-size "$batch" --chunk-size 50 --fsdp-devices 2 --num-workers "${ROBOSYN_NUM_WORKERS:-24}" \
    --wandb-enabled --project-name RoboSynChallenge --resume
echo STAGE_B_DONE
