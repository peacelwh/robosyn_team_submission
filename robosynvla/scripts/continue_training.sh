#!/usr/bin/env bash
# Continue a trained all10 π0.5 run as a NEW model (stage C): start from a committed
# checkpoint of <source_model>, optionally re-weight tasks, and train EXTRA more steps.
#
#   ROBOSYN_TASK_WEIGHTS="sample_loading=3,item_assembly=2" \
#   bash scripts/continue_training.sh <source_model> <source_step> <new_model> <extra_steps> <gpus> [sim|mixed]
#
# The source step is hard-linked into runs/pi05/checkpoints/<config>/<new_model>/ and
# OpenPI resumes from it (params, EMA and optimizer state), so the source run is never
# modified.  The cosine schedule is stretched to end at the new final step, which gives
# a small learning-rate bump (about 0.15 x peak for 10k extra steps after 30k) that
# decays back to the floor.  Normalisation stats are the source run's (same asset id),
# so the continued model stays compatible with the submission runtime.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
SRC_MODEL="${1:?source model}"; SRC_STEP="${2:?source step}"; NEW_MODEL="${3:?new model}"
EXTRA="${4:?extra steps}"; GPUS="${5:-0,1,2,3,4,5,6,7}"; DOMAIN="${6:-sim}"
CONFIG="${ROBOSYN_TRAIN_CONFIG:-pi05_base_robosynchallenge_full}"
BASE="$RUN_ROOT/pi05/checkpoints/$CONFIG"
src="$BASE/$SRC_MODEL/$SRC_STEP"
[[ -f "$src/_CHECKPOINT_METADATA" && -d "$src/params" && -d "$src/train_state" ]] || die "not a resumable checkpoint: $src"
dst="$BASE/$NEW_MODEL"
if [[ ! -d "$dst/$SRC_STEP" ]]; then
    mkdir -p "$dst"
    cp -al "$src" "$dst/$SRC_STEP"
    note "linked $src -> $dst/$SRC_STEP"
fi
n="$(tr ',' '\n' <<< "$GPUS" | wc -l)"
batch="${ROBOSYN_BATCH:-$(( n * 64 ))}"
total=$(( SRC_STEP + EXTRA ))
note "decay_steps=${ROBOSYN_DECAY_STEPS:-$total}; stage C: $SRC_MODEL@$SRC_STEP -> $NEW_MODEL, +$EXTRA steps (to $total), domain $DOMAIN, GPUs $GPUS, batch $batch, weights '${ROBOSYN_TASK_WEIGHTS:-uniform}'"
domain_env=(ROBOSYN_DATA_DOMAIN="$DOMAIN")
[[ "$DOMAIN" == mixed ]] && domain_env+=(ROBOSYN_MIX_REAL_RATIO="${ROBOSYN_MIX_REAL_RATIO:-0.1}")
env "${domain_env[@]}" ROBOSYN_TRAIN_CONFIG="$CONFIG" ROBOSYN_TRAIN_SEED="${ROBOSYN_TRAIN_SEED:-1000}" \
    ROBOSYN_TRAIN_RUN_ID="pi05_${NEW_MODEL}_$(date +%Y%m%d%H%M)" ROBOSYN_MODEL_NAME="$NEW_MODEL" \
    ROBOSYN_MIN_FREE_MIB="${ROBOSYN_MIN_FREE_MIB:-70000}" \
    bash "$PROJECT_ROOT/scripts/train.sh" pi05 all10 "$GPUS" \
    --steps "$total" --batch-size "$batch" --chunk-size 50 --fsdp-devices 2 \
    --num-workers "${ROBOSYN_NUM_WORKERS:-24}" --lr-schedule.decay-steps "${ROBOSYN_DECAY_STEPS:-$total}" \
    --save-interval "${ROBOSYN_SAVE_INTERVAL:-5000}" --keep-period "${ROBOSYN_KEEP_PERIOD:-5000}" \
    --no-wandb-enabled --resume
echo STAGE_C_DONE "$NEW_MODEL"
