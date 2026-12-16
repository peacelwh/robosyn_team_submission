#!/bin/bash
# 87-1: when a stage C run finishes, continue it +10k steps as <model>x on the same 4 GPUs.
#   bash logs_followup_c.sh <src_model> <log> <new_model> <gpus> <domain>
# Weights are read at launch time from logs_followup_weights_<new_model>.txt (empty = uniform).
cd /workspace/RoboSynVLA
SRC="$1"; LOG="$2"; NEW="$3"; GPUS="$4"; DOMAIN="$5"
until grep -aq "STAGE_C_DONE $SRC" "$LOG"; do
    if ! pgrep -f "[c]ontinue_training.sh .* $SRC " >/dev/null; then
        sleep 60; grep -aq "STAGE_C_DONE $SRC" "$LOG" && break
        echo "FOLLOWUP_ABORT $SRC ended without STAGE_C_DONE"; exit 1
    fi
    sleep 300
done
[[ -f "logs_followup_skip_$NEW" ]] && { echo "FOLLOWUP_SKIPPED $NEW"; exit 0; }
weights="$(cat "logs_followup_weights_$NEW.txt" 2>/dev/null || true)"
src_step="$(ls runs/pi05/checkpoints/pi05_base_robosynchallenge_full/$SRC | grep -E '^[0-9]+$' | sort -n | tail -1)"
echo "FOLLOWUP_START $NEW from $SRC@$src_step weights='$weights' $(date)"
ROBOSYN_TASK_WEIGHTS="$weights" bash scripts/continue_training.sh "$SRC" "$src_step" "$NEW" 10000 "$GPUS" "$DOMAIN" > "logs_train_$NEW.log" 2>&1 &
for s in 45000 50000; do nohup setsid bash scripts/export_when_ready.sh "$NEW" $s > "logs_export_${NEW}_$((s/1000))k.log" 2>&1 < /dev/null & done
wait
echo "FOLLOWUP_DONE $NEW $(date)"
