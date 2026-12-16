#!/bin/bash
# 3090: same as logs/sweep_runner.sh, but every new evaluation writes below /scratch (the user asked
# on 2026-10-02 not to put new files on /data, which is 99% full): run root /scratch/robosyn_runs
# (eval results, videos, manifests, submission_check logs) and its own overlay, so it never touches the
# overlay that evaluations still running from /data use.
#   bash logs/sweep_runner_mnt.sh [pid_of_old_runner_to_wait_for]
# Queue: logs/sweep_queue.txt (same format).  Stop after the current sweep: touch logs/STOP_SWEEPS
cd /workspace/RoboSynVLA
export ROBOSYN_RUN_ROOT=/scratch/robosyn_runs
export ROBOSYN_OVERLAY_ROOT=/scratch/robosyn_overlay_eval
# Longest tasks first (most failures run to the time limit), so the GPUs do not idle while one card
# finishes sample_loading at the end of a sweep.
export ROBOSYN_SUBCHECK_TASKS="${ROBOSYN_SUBCHECK_TASKS:-sample_loading item_assembly drawer_open_place manipulate_pipette handle_basket items_handover mixer_operating water_pouring table_rearrangement click_bell}"
mkdir -p "$ROBOSYN_RUN_ROOT" "$(dirname "$ROBOSYN_OVERLAY_ROOT")"
if [[ -n "${1:-}" ]]; then
    while kill -0 "$1" 2>/dev/null; do sleep 30; done
    echo "=== $(date '+%F %T') old runner $1 exited; taking over the queue"
    rm -f logs/STOP_SWEEPS
fi
Q=logs/sweep_queue.txt
touch "$Q"
while [[ ! -e logs/STOP_SWEEPS ]]; do
    line=$( { flock 8; grep -v '^[[:space:]]*\(#\|$\)' "$Q" | head -1; awk 'f||/^[[:space:]]*[^#[:space:]]/{if(!f){f=1;next}}1' "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"; } 8>logs/.sweep_queue.lock )
    if [[ -z "$line" ]]; then sleep 120; continue; fi
    read -r name label setting eps step seed gpus <<< "$line"
    if [[ ! -d exports/$name/params ]]; then echo "=== $(date '+%F %T') SKIP (no export) $line"; continue; fi
    echo "=== $(date '+%F %T') START $line (run root $ROBOSYN_RUN_ROOT)"
    ROBOSYN_EVAL_GPUS=${gpus:-0,1,2,3,4,5,6} bash scripts/eval_sweep.sh "$name" "$label" "$setting" "$eps" "$step" "$seed" \
        > "$ROBOSYN_RUN_ROOT/sweep_${label}_${setting}_s${seed}.log" 2>&1
    echo "=== $(date '+%F %T') END rc=$? $line"
done
echo "SWEEP_RUNNER_STOPPED $(date '+%F %T')"
