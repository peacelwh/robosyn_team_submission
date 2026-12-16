#!/bin/bash
# 87-x: stop one weighted stage-E run (given PIDs) and start an unweighted replicate on the same GPUs.
#   bash logs_swap_e.sh "<pids>" <gpus> <new_model> <seed>
cd /workspace/RoboSynVLA
PIDS="$1"; GPUS="$2"; MODEL="$3"; SEED="$4"
kids=""; for p in $PIDS; do kids="$kids $(pgrep -P $p | tr '\n' ' ')"; done
kill -TERM $PIDS 2>/dev/null; sleep 20
for p in $PIDS $kids; do kill -0 $p 2>/dev/null && kill -KILL $p 2>/dev/null; done
free_ok() { for id in ${GPUS//,/ }; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $id | tr -d ' '); (( f >= 70000 )) || return 1; done; }
for i in $(seq 1 60); do free_ok && break; sleep 10; done
free_ok || { echo "SWAP_ABORT GPUs $GPUS still busy"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; exit 1; }
unset ROBOSYN_TASK_WEIGHTS
ROBOSYN_SIM_DATASET_REPO=synth/all10_sim_plus2 ROBOSYN_TRAIN_SEED=$SEED nohup setsid bash scripts/continue_training.sh \
    all10_sim_seed1000 29999 "$MODEL" 10000 "$GPUS" sim > "logs_train_${MODEL#all10_sim_}.log" 2>&1 < /dev/null &
nohup setsid bash scripts/export_when_ready.sh "$MODEL" 40000 > "logs_export_${MODEL#all10_sim_}_40k.log" 2>&1 < /dev/null &
echo "SWAP_STARTED $MODEL gpus=$GPUS seed=$SEED weights=uniform $(date)"
