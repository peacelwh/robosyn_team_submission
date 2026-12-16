#!/bin/bash
# 87-1 / 87-2: corrective-data continuation (+3000 steps, checkpoints every 1000) on synth/all10_sim_plus4_corr
# (= snapshot D + 640 closed-loop corrective item_assembly demos), item_assembly sources incl. _corr up-weighted.
# Start the same waiter on both nodes; whichever node has the GPUs idle (memory AND utilization, stable for 5 min)
# claims the run (mkdir lock on shared /data).  If train.sh refuses or the run dies within 20 min, the claim is
# released and the waiter goes back to waiting (on 10-12 a 16% utilisation blip made train.sh refuse after the claim).
#   [C_REPO=synth/<merged set>] [C_EXTRA_KEYS=item_assembly_corr,...] \
#   bash logs_c_run.sh <src_model> <src_step> <new model> <gpus> <seed> <ia weight> <decay_steps|default>
# defaults: C_REPO=synth/all10_sim_plus4_corr (D + type A), C_EXTRA_KEYS=item_assembly_corr
cd /workspace/RoboSynVLA
SRC=$1; SRC_STEP=$2; MODEL=$3; GPUS=$4; SEED=$5; W=$6; DECAY=$7
REPO=${C_REPO:-synth/all10_sim_plus4_corr}; CL=runs/claims/$MODEL; LOG="logs_train_${MODEL#all10_sim_}.log"
until grep -qs "PLUS_DATASET_READY $REPO" logs_*build*.log; do sleep 300; done   # merged set built
gpus_idle() { local id f u; for id in ${GPUS//,/ }; do IFS=, read -r f u <<< "$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits -i $id | tr -d " ")"; (( f >= 70000 && u <= 5 )) || return 1; done; }
export ROBOSYN_TASK_WEIGHTS="item_assembly=$W,item_assembly_rw=$W,item_assembly_wide=$W,item_assembly_widepos=$W$(IFS=,; for k in ${C_EXTRA_KEYS:-item_assembly_corr}; do printf ",%s=%s" "$k" "$W"; done)"
[[ "$DECAY" != default ]] && export ROBOSYN_DECAY_STEPS=$DECAY
while true; do
    [ -d $CL ] && { echo "C_SKIP $MODEL claimed by $(cat $CL/host 2>/dev/null) ($(hostname))"; exit 0; }
    if gpus_idle && sleep 150 && gpus_idle && sleep 150 && gpus_idle && mkdir $CL 2>/dev/null; then
        echo "$(hostname) $GPUS $(date "+%F %T")" > $CL/host
        ROBOSYN_SIM_DATASET_REPO=$REPO ROBOSYN_TRAIN_SEED=$SEED ROBOSYN_SAVE_INTERVAL=1000 ROBOSYN_KEEP_PERIOD=1000 nohup setsid bash scripts/continue_training.sh \
            "$SRC" "$SRC_STEP" "$MODEL" 3000 "$GPUS" sim > "$LOG" 2>&1 < /dev/null &
        pid=$!
        for i in $(seq 1 20); do sleep 60; kill -0 $pid 2>/dev/null || break; done
        if kill -0 $pid 2>/dev/null || grep -q STAGE_C_DONE "$LOG"; then break; fi
        echo "C_RETRY $MODEL on $(hostname): training exited early ($(grep -m1 -E "ERROR|die|Error" "$LOG" | cut -c1-120)) $(date "+%F %T")"
        mv "$LOG" "${LOG%.log}.fail_$(date +%m%d%H%M).log"; rm -rf $CL
    fi
    sleep 60
done
first=$(( (SRC_STEP / 1000 + 1) * 1000 + 1000 )); end=$(( SRC_STEP + 3000 ))
for step in $first $(( first + 1000 )) $(( end + 1 )); do
    nohup setsid bash scripts/export_when_ready.sh "$MODEL" $step > "logs_export_${MODEL#all10_sim_}_${step}.log" 2>&1 < /dev/null &
done
echo "C_STARTED $MODEL on $(hostname) from=$SRC@$SRC_STEP data=$REPO gpus=$GPUS seed=$SEED weights=$ROBOSYN_TASK_WEIGHTS decay=$DECAY $(date "+%F %T")"
