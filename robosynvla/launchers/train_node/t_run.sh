#!/bin/bash
# 87-x: task-focused continuation (+3000 steps, checkpoints every 1000) on snapshot D, with explicit task weights.
#   bash logs_t_run.sh <src_model> <src_step> <new model> <gpus> <seed> "<task weights>" <decay_steps|default>
cd /workspace/RoboSynVLA
SRC=$1; SRC_STEP=$2; MODEL=$3; GPUS=$4; SEED=$5; WEIGHTS=$6; DECAY=$7
source logs_f_D.ok
gpus_free() { for id in ${GPUS//,/ }; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $id | tr -d " "); (( f >= 70000 )) || return 1; done; }
until gpus_free; do sleep 60; done
export ROBOSYN_TASK_WEIGHTS="$WEIGHTS"
[[ "$DECAY" != default ]] && export ROBOSYN_DECAY_STEPS=$DECAY
ROBOSYN_SIM_DATASET_REPO=$REPO ROBOSYN_TRAIN_SEED=$SEED ROBOSYN_SAVE_INTERVAL=1000 ROBOSYN_KEEP_PERIOD=1000 nohup setsid bash scripts/continue_training.sh \
    "$SRC" "$SRC_STEP" "$MODEL" 3000 "$GPUS" sim > "logs_train_${MODEL#all10_sim_}.log" 2>&1 < /dev/null &
first=$(( (SRC_STEP / 1000 + 1) * 1000 + 1000 )); end=$(( SRC_STEP + 3000 ))
for step in $first $(( first + 1000 )) $(( end + 1 )); do
    nohup setsid bash scripts/export_when_ready.sh "$MODEL" $step > "logs_export_${MODEL#all10_sim_}_${step}.log" 2>&1 < /dev/null &
done
echo "T_STARTED $MODEL from=$SRC@$SRC_STEP gpus=$GPUS seed=$SEED weights=$WEIGHTS decay=$DECAY exports ~$first,$(( first + 1000 )),$(( end + 1 )) $(date "+%F %T")"
