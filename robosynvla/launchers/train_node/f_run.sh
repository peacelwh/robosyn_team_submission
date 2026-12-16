#!/bin/bash
# 87-x: start one stage-F continuation (A-30k +10k) on a snapshot built by logs_f_snapshot.sh.
#   bash logs_f_run.sh <tag> <model> <gpus> <seed> <uniform|wide2|pos2>
cd /workspace/RoboSynVLA
TAG=$1; MODEL=$2; GPUS=$3; SEED=$4; MODE=$5
until [[ -e logs_f_$TAG.ok ]]; do [[ -e logs_f_$TAG.failed ]] && { echo "F_ABORT snapshot $TAG failed"; exit 1; }; sleep 60; done
source logs_f_$TAG.ok
gpus_free() { for id in ${GPUS//,/ }; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $id | tr -d ' '); (( f >= 70000 )) || return 1; done; }
until gpus_free; do sleep 60; done
if [[ "$MODE" == wide2 && -n "$WIDE_WEIGHTS" ]]; then export ROBOSYN_TASK_WEIGHTS="$WIDE_WEIGHTS"
elif [[ "$MODE" == pos2 && -n "${POS_WEIGHTS:-}" ]]; then export ROBOSYN_TASK_WEIGHTS="$POS_WEIGHTS"
else unset ROBOSYN_TASK_WEIGHTS; fi
ROBOSYN_SIM_DATASET_REPO=$REPO ROBOSYN_TRAIN_SEED=$SEED nohup setsid bash scripts/continue_training.sh \
    all10_sim_seed1000 29999 "$MODEL" 10000 "$GPUS" sim > "logs_train_${MODEL#all10_sim_}.log" 2>&1 < /dev/null &
nohup setsid bash scripts/export_when_ready.sh "$MODEL" 40000 > "logs_export_${MODEL#all10_sim_}_40k.log" 2>&1 < /dev/null &
echo "F_STARTED $MODEL data=$REPO gpus=$GPUS seed=$SEED mode=$MODE weights='${ROBOSYN_TASK_WEIGHTS:-uniform}' $(date '+%F %T')"
