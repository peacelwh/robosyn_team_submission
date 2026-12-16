#!/usr/bin/env bash
# Unattended π0.5 multi-task pipeline: wait for the all10 datasets, then take
# whichever GPU tier frees up first, then run stage A (synthetic only) and
# stage B (synthetic + real train split, 25 Hz aligned) back to back.
#
#   nohup bash scripts/train_multitask_when_free.sh > logs_train_all10.log 2>&1 &
#
# Tiers (ROBOSYN_TRAIN_TIERS, "gpus:batch:fsdp" each): the script prefers the
# first tier and only falls back to a later one after ROBOSYN_TIER_GRACE_MIN
# minutes without the preferred tier becoming available, so a temporarily busy
# node does not force a small-batch run.  Global batch stays proportional to the
# device count, keeping the optimizer step count comparable across tiers.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
TASK="${ROBOSYN_MULTITASK:-all10}"
STEPS="${ROBOSYN_STAGE_STEPS:-30000}"
RATIO="${ROBOSYN_MIX_REAL_RATIO:-0.1}"
SEED="${ROBOSYN_TRAIN_SEED:-1000}"
CONFIG="${ROBOSYN_TRAIN_CONFIG:-pi05_base_robosynchallenge_full}"
PREP_LOG="${ROBOSYN_PREP_LOG:-$PROJECT_ROOT/logs_prep_all10.log}"
TIERS="${ROBOSYN_TRAIN_TIERS:-8:512:2 4:256:2 2:128:2}"
GRACE_MIN="${ROBOSYN_TIER_GRACE_MIN:-120}"
PER_GPU_FREE="${ROBOSYN_PER_GPU_FREE_MIB:-70000}"
# OpenPI's default of 2 data-loader workers leaves the A800s ~60% idle waiting
# for mp4 decoding (measured: 40% SM utilization, ~14.5 s/step at batch 256 on
# 4 GPUs).  87 has 128 cores and 1 TB RAM (~6.5 GB RSS per worker).
NUM_WORKERS="${ROBOSYN_NUM_WORKERS:-24}"
read -r -a EXTRA_TRAIN_ARGS <<< "${ROBOSYN_TRAIN_EXTRA_ARGS:-}"
POLL="${ROBOSYN_GPU_POLL_SECONDS:-60}"

note "waiting for multi-task data ($TASK) and $PREP_LOG:PREP_ALL10_DONE"
until [[ -f "$DATA_ROOT/synth/${TASK}_sim/meta/info.json" \
      && -f "$DATA_ROOT/synth/${TASK}_real_joint14legacy/meta/info.json" \
      && -f "$PROJECT_ROOT/data/splits/$TASK/real_seed${SEED}.json" ]] \
      && grep -q PREP_ALL10_DONE "$PREP_LOG" 2>/dev/null; do
    sleep 120
done
note "multi-task data ready"

# Print "gpus batch fsdp gpu_list" for the best tier currently satisfiable.
pick_tier() {
    local started="$1" now elapsed tier gpus batch fsdp list index=0
    now="$(date +%s)"; elapsed=$(( (now - started) / 60 ))
    for tier in $TIERS; do
        IFS=':' read -r gpus batch fsdp <<< "$tier"
        # Fall back to a smaller tier only after the grace period.
        (( index == 0 || elapsed >= GRACE_MIN )) || { index=$((index+1)); continue; }
        if list="$(ROBOSYN_MIN_FREE_MIB="$PER_GPU_FREE" ROBOSYN_GPU_POLL_SECONDS=1 \
                   ROBOSYN_GPU_STABLE_POLLS=1 timeout 20 bash "$PROJECT_ROOT/scripts/wait_for_gpus.sh" "$gpus" 2>/dev/null)"; then
            echo "$gpus $batch $fsdp $list"
            return 0
        fi
        index=$((index+1))
    done
    return 1
}

wait_for_tier() {
    local started selection
    started="$(date +%s)"
    while true; do
        if selection="$(pick_tier "$started")"; then
            echo "$selection"
            return 0
        fi
        # stderr: this function's stdout is captured as the selected tier.
        note "no GPU tier available yet (tiers: $TIERS, need ${PER_GPU_FREE}MiB free and <=${ROBOSYN_MAX_GPU_UTILIZATION:-10}% util per GPU)" >&2
        sleep "$POLL"
    done
}

run_stage() {
    local stage="$1"; shift
    local gpus batch fsdp list
    local selection
    selection="$(wait_for_tier)"
    read -r gpus batch fsdp list <<< "$selection"
    # Fail loudly instead of passing a malformed device list to train.sh.
    [[ "$gpus" =~ ^[0-9]+$ && "$batch" =~ ^[0-9]+$ && "$fsdp" =~ ^[0-9]+$ && "$list" =~ ^[0-9]+(,[0-9]+)*$ ]] || \
        die "internal error: malformed GPU tier selection: '$selection'"
    note "stage $stage: ${gpus} GPUs ($list), batch $batch, fsdp $fsdp, $STEPS steps"
    ROBOSYN_MIN_FREE_MIB="$PER_GPU_FREE" "$@" "$list" \
        --steps "$STEPS" --batch-size "$batch" --chunk-size 50 --fsdp-devices "$fsdp" \
        --num-workers "$NUM_WORKERS" "${EXTRA_TRAIN_ARGS[@]}" \
        ${ROBOSYN_WANDB_ARGS:---wandb-enabled --project-name RoboSynChallenge}
}

ratio_tag="${RATIO//./p}"
if [[ "${ROBOSYN_SKIP_STAGE_A:-0}" != 1 ]]; then
    run_stage A env ROBOSYN_DATA_DOMAIN=sim ROBOSYN_TRAIN_CONFIG="$CONFIG" ROBOSYN_TRAIN_SEED="$SEED" \
        ROBOSYN_TRAIN_RUN_ID="pi05_${TASK}_sim_seed${SEED}" ROBOSYN_MODEL_NAME="${TASK}_sim_seed${SEED}" \
        bash "$PROJECT_ROOT/scripts/train.sh" pi05 "$TASK"
    note "stage A checkpoint: runs/pi05/checkpoints/$CONFIG/${TASK}_sim_seed${SEED}"
fi
if [[ "${ROBOSYN_SKIP_STAGE_B:-0}" != 1 ]]; then
    run_stage B env ROBOSYN_DATA_DOMAIN=mixed ROBOSYN_MIX_REAL_RATIO="$RATIO" ROBOSYN_TRAIN_CONFIG="$CONFIG" \
        ROBOSYN_TRAIN_SEED="$SEED" ROBOSYN_TRAIN_RUN_ID="pi05_${TASK}_mix${ratio_tag}_seed${SEED}" \
        ROBOSYN_MODEL_NAME="${TASK}_mix${ratio_tag}_seed${SEED}" \
        bash "$PROJECT_ROOT/scripts/train.sh" pi05 "$TASK"
    note "stage B checkpoint: runs/pi05/checkpoints/$CONFIG/${TASK}_mix${ratio_tag}_seed${SEED}"
fi
echo MULTITASK_TRAINING_DONE
