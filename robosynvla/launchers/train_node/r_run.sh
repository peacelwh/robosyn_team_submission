#!/bin/bash
# 87: real-robot (final round) co-training: continue a sim model on mixed sim+real (official real train split,
# joint14 legacy 10 Hz resampled to the 25 Hz sim timebase) for EXTRA steps; checkpoints/exports every 2000.
#   bash logs_r_run.sh <src_model> <src_step> <new model> <gpus> <seed> <real_ratio> <sim_repo> <extra>
cd /workspace/RoboSynVLA
SRC=$1; SRC_STEP=$2; MODEL=$3; GPUS=$4; SEED=$5; RATIO=$6; SIMREPO=$7; EXTRA=${8:-6000}
ROBOSYN_SIM_DATASET_REPO=$SIMREPO ROBOSYN_MIX_REAL_RATIO=$RATIO ROBOSYN_TRAIN_SEED=$SEED ROBOSYN_SAVE_INTERVAL=2000 ROBOSYN_KEEP_PERIOD=2000 \
    nohup setsid bash scripts/continue_training.sh "$SRC" "$SRC_STEP" "$MODEL" "$EXTRA" "$GPUS" mixed > "logs_train_${MODEL#all10_}.log" 2>&1 < /dev/null &
# one export watcher per 2000-step checkpoint inside (SRC_STEP, SRC_STEP+EXTRA) plus the final step SRC_STEP+EXTRA+1
k=1; while :; do step=$(( ((SRC_STEP + 2000 * k + 1999) / 2000) * 2000 )); [ $step -ge $(( SRC_STEP + EXTRA )) ] && break
    nohup setsid bash scripts/export_when_ready.sh "$MODEL" $step > "logs_export_${MODEL#all10_}_${step}.log" 2>&1 < /dev/null &
    k=$(( k + 1 )); done
step=$(( SRC_STEP + EXTRA + 1 ))
nohup setsid bash scripts/export_when_ready.sh "$MODEL" $step > "logs_export_${MODEL#all10_}_${step}.log" 2>&1 < /dev/null &
echo "R_STARTED $MODEL from=$SRC@$SRC_STEP sim=$SIMREPO real_ratio=$RATIO gpus=$GPUS seed=$SEED +$EXTRA $(date "+%F %T")"
