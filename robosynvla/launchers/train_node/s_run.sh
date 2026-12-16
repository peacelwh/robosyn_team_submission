#!/bin/bash
# 87-x: stage S = item_assembly-focused continuation (+3000 steps, checkpoints every 1000) from a stage-F model,
# on snapshot D (official + rw + wide + widepos item_assembly sources), item_assembly sources up-weighted.
#   bash logs_s_run.sh <src_model> <src_step> <new model> <gpus> <seed> <ia weight> <decay_steps|default>
cd /workspace/RoboSynVLA
SRC=$1; SRC_STEP=$2; MODEL=$3; GPUS=$4; SEED=$5; W=$6; DECAY=$7
source logs_f_D.ok
gpus_free() { for id in ${GPUS//,/ }; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $id | tr -d " "); (( f >= 70000 )) || return 1; done; }
until gpus_free; do sleep 60; done
export ROBOSYN_TASK_WEIGHTS="item_assembly=$W,item_assembly_rw=$W,item_assembly_wide=$W,item_assembly_widepos=$W"
[[ "$DECAY" != default ]] && export ROBOSYN_DECAY_STEPS=$DECAY
ROBOSYN_SIM_DATASET_REPO=$REPO ROBOSYN_TRAIN_SEED=$SEED ROBOSYN_SAVE_INTERVAL=1000 ROBOSYN_KEEP_PERIOD=1000 nohup setsid bash scripts/continue_training.sh \
    "$SRC" "$SRC_STEP" "$MODEL" 3000 "$GPUS" sim > "logs_train_${MODEL#all10_sim_}.log" 2>&1 < /dev/null &
end=$(( SRC_STEP + 3000 ))
for step in $(( (SRC_STEP / 1000 + 1) * 1000 + 1000 )) $(( (SRC_STEP / 1000 + 1) * 1000 + 2000 )) $(( end + 1 )); do
    nohup setsid bash scripts/export_when_ready.sh "$MODEL" $step > "logs_export_${MODEL#all10_sim_}_${step}.log" 2>&1 < /dev/null &
done
echo "S_STARTED $MODEL from=$SRC@$SRC_STEP data=$REPO gpus=$GPUS seed=$SEED ia_weight=$W decay=$DECAY exports at steps ~$(( (SRC_STEP / 1000 + 1) * 1000 + 1000 )),$(( (SRC_STEP / 1000 + 1) * 1000 + 2000 )),$(( end + 1 )) $(date "+%F %T")"
