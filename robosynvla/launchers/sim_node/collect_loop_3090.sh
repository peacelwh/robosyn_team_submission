#!/usr/bin/env bash
# 3090: collect official-random expert demos in finalized batches (a killed batch loses only itself).
#   bash logs/collect_loop_3090.sh <task> <profile rwK> <gpu> <batches> <episodes_per_batch>
# Stop all loops after their current batch:  touch logs/STOP_COLLECT
cd /workspace/RoboSynVLA
TASK=$1; PROF=$2; GPU=$3; NB=$4; PER=$5
for (( b = 1; b <= NB; b++ )); do
    [[ -e logs/STOP_COLLECT ]] && { echo "STOP_COLLECT seen"; break; }
    # evaluations have priority: start a batch only while the node is not CPU-saturated
    while (( $(cut -d. -f1 /proc/loadavg) > ${ROBOSYN_COLLECT_MAX_LOAD:-44} )); do
        [[ -e logs/STOP_COLLECT ]] && break 2
        sleep 120
    done
    echo "=== $(date '+%F %T') $TASK/$PROF batch $b/$NB on GPU $GPU ($PER episodes, load $(cut -d' ' -f1 /proc/loadavg))"
    ROBOSYN_COLLECT_GPU=$GPU ROBOSYN_COLLECT_MIN_FREE_MIB=5000 ROBOSYN_ALLOW_BUSY_GPU=1 \
        nice -n 10 bash scripts/collect.sh "$TASK" "$PROF" 2_1 --max_episodes "$PER" --headless || echo "batch $b exit $?"
done
echo "=== $(date '+%F %T') COLLECT_LOOP_DONE $TASK/$PROF"
