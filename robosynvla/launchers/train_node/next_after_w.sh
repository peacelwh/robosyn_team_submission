#!/bin/bash
# 87-x: when the given run logs report STAGE_C_DONE, start the next +10k sim continuations of A-30k
# with per-model task weights (empty = uniform).
#   bash logs_next_after_w.sh "<log1> <log2>" "<model>:<gpus>:<seed>:<weights>" ...
cd /workspace/RoboSynVLA
LOGS="$1"; shift
for log in $LOGS; do
    until grep -aq "STAGE_C_DONE" "$log"; do
        name=$(basename "$log" .log | sed 's/logs_train_//')
        pgrep -f "[c]ontinue_training.sh .* all10_sim_${name} " >/dev/null || { sleep 60; grep -aq STAGE_C_DONE "$log" || { echo "NEXT_ABORT $log ended without STAGE_C_DONE"; exit 1; }; }
        sleep 300
    done
done
for spec in "$@"; do
    IFS=: read -r model gpus seed weights <<< "$spec"
    if [[ -n "$weights" ]]; then export ROBOSYN_TASK_WEIGHTS="$weights"; else unset ROBOSYN_TASK_WEIGHTS; fi
    ROBOSYN_TRAIN_SEED="$seed" nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 "$model" 10000 "$gpus" sim > "logs_train_${model#all10_sim_}.log" 2>&1 < /dev/null &
    nohup setsid bash scripts/export_when_ready.sh "$model" 40000 > "logs_export_${model#all10_sim_}_40k.log" 2>&1 < /dev/null &
    echo "NEXT_STARTED $model gpus=$gpus seed=$seed weights='${weights:-uniform}' $(date)"
    sleep 5
done
