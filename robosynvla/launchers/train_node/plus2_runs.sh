#!/bin/bash
# 87-x: stage-E continuations on synth/all10_sim_plus2 (official all10 sim + expert demos collected on the
# 3090 with the official random configs).  Each slot waits for the run it replaces (STAGE_C_DONE in its
# log), for the merged dataset to be verified, and for its GPUs to be free; then it starts
#   continue_training.sh all10_sim_seed1000 29999 <model> 10000 <gpus> sim   (+ export at 40k)
#   bash logs_plus_runs.sh "<wait_log>|<model>|<gpus>|<seed>|<weights>" ...
cd /workspace/RoboSynVLA
PLUS=synth/all10_sim_plus2
ASSETS=runs/pi05/assets/pi05_base_robosynchallenge_full
until [[ -e logs_plus2_ready.ok ]]; do
    [[ -e logs_plus2_ready.failed ]] && { echo "PLUS_ABORT dataset verification failed"; exit 1; }
    sleep 60
done
gpus_free() {   # all listed GPUs have >= 70000 MiB free
    local ok=1 id free
    for id in ${1//,/ }; do
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$id" | tr -d ' ')
        (( free >= 70000 )) || ok=0
    done
    (( ok == 1 ))
}
launch() {
    IFS='|' read -r wait_log model gpus seed weights <<< "$1"
    until grep -aq "STAGE_C_DONE" "$wait_log"; do sleep 120; done
    until gpus_free "$gpus"; do sleep 60; done
    if [[ -n "$weights" ]]; then export ROBOSYN_TASK_WEIGHTS="$weights"; else unset ROBOSYN_TASK_WEIGHTS; fi
    ROBOSYN_SIM_DATASET_REPO=$PLUS ROBOSYN_TRAIN_SEED="$seed" nohup setsid bash scripts/continue_training.sh \
        all10_sim_seed1000 29999 "$model" 10000 "$gpus" sim > "logs_train_${model#all10_sim_}.log" 2>&1 < /dev/null &
    nohup setsid bash scripts/export_when_ready.sh "$model" 40000 > "logs_export_${model#all10_sim_}_40k.log" 2>&1 < /dev/null &
    echo "PLUS_STARTED $model gpus=$gpus seed=$seed weights='${weights:-uniform}' after $wait_log $(date)"
}
for spec in "$@"; do launch "$spec" & sleep 2; done
wait
echo "PLUS_ALL_STARTED $(date)"
