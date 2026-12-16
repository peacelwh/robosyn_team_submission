#!/usr/bin/env bash
# 3090: like collect_loop_3090.sh, but datasets and the collection overlay live on /mnt/db (not /data):
#   synth root  /scratch/robosyn_synth/<task>/<profile>/cobotmagic_Sim_<task>_NNN (v2.1)
#   overlay     /scratch/robosyn_overlay_collect   (separate from the evaluators' overlay)
#   bash logs/collect_loop_mnt.sh <task> <profile rwK> <gpu> <batches> <episodes_per_batch>
# Stop after the current batch: touch logs/STOP_COLLECT_WIDE
cd /workspace/RoboSynVLA
TASK=$1; PROF=$2; GPU=$3; NB=$4; PER=$5
export ROBOSYN_SYNTH_ROOT=/scratch/robosyn_synth ROBOSYN_OVERLAY_ROOT=/scratch/robosyn_overlay_collect
for (( b = 1; b <= NB; b++ )); do
    [[ -e logs/STOP_COLLECT_WIDE ]] && { echo "STOP_COLLECT_WIDE seen"; break; }
    while (( $(cut -d. -f1 /proc/loadavg) > ${ROBOSYN_COLLECT_MAX_LOAD:-44} )); do
        [[ -e logs/STOP_COLLECT_WIDE ]] && break 2
        sleep 120
    done
    echo "=== $(date '+%F %T') $TASK/$PROF batch $b/$NB on GPU $GPU ($PER episodes, load $(cut -d' ' -f1 /proc/loadavg)) -> $ROBOSYN_SYNTH_ROOT"
    ROBOSYN_COLLECT_GPU=$GPU ROBOSYN_COLLECT_MIN_FREE_MIB=5000 ROBOSYN_ALLOW_BUSY_GPU=1 \
        nice -n 10 bash scripts/collect.sh "$TASK" "$PROF" 2_1 --max_episodes "$PER" --headless || echo "batch $b exit $?"
done
echo "=== $(date '+%F %T') COLLECT_LOOP_DONE $TASK/$PROF"
