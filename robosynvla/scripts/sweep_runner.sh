#!/usr/bin/env bash
# Evaluation node: run 10-task π0.5 sweeps from a queue file, one at a time, until stopped.
#   nohup setsid bash scripts/sweep_runner.sh [pid_to_wait_for] >> logs/sweep_runner.log 2>&1 &
# Queue: logs/sweep_queue.txt, one sweep per line (first line runs next; edit freely):
#   <export_name> <label> <setting> <episodes> <pi0_step> <seed> [gpus]
# Add lines with scripts/sweep_enqueue.sh.  Stop after the current sweep: touch logs/STOP_SWEEPS
# Environment: ROBOSYN_RUN_ROOT / ROBOSYN_OVERLAY_ROOT (e.g. results on another disk, with an
# overlay of their own), ROBOSYN_SUBCHECK_TASKS (default: longest tasks first, so the cards do not
# idle while one of them finishes sample_loading at the end), ROBOSYN_SWEEP_GPUS (default 0-6).
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
set +e   # common.sh enables errexit; a failed sweep must not stop the queue
cd "$PROJECT_ROOT"
export ROBOSYN_SUBCHECK_TASKS="${ROBOSYN_SUBCHECK_TASKS:-sample_loading item_assembly drawer_open_place manipulate_pipette handle_basket items_handover mixer_operating water_pouring table_rearrangement click_bell}"
mkdir -p logs "$RUN_ROOT"
if [[ -n "${1:-}" ]]; then
    while kill -0 "$1" 2>/dev/null; do sleep 30; done
    echo "=== $(date '+%F %T') runner $1 exited; taking over the queue"
    rm -f logs/STOP_SWEEPS
fi
Q=logs/sweep_queue.txt
touch "$Q"
while [[ ! -e logs/STOP_SWEEPS ]]; do
    line=$( { flock 8; grep -v '^[[:space:]]*\(#\|$\)' "$Q" | head -1
              awk 'f||/^[[:space:]]*[^#[:space:]]/{if(!f){f=1;next}}1' "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"; } 8>logs/.sweep_queue.lock )
    if [[ -z "$line" ]]; then sleep 120; continue; fi
    read -r name label setting eps step seed gpus <<< "$line"
    if [[ ! -d exports/$name/params ]]; then echo "=== $(date '+%F %T') SKIP (no export) $line"; continue; fi
    echo "=== $(date '+%F %T') START $line (run root $RUN_ROOT)"
    ROBOSYN_EVAL_GPUS=${gpus:-${ROBOSYN_SWEEP_GPUS:-0,1,2,3,4,5,6}} bash scripts/eval_sweep.sh "$name" "$label" "$setting" "$eps" "$step" "$seed" \
        > "$RUN_ROOT/sweep_${label}_${setting}_s${seed}.log" 2>&1
    echo "=== $(date '+%F %T') END rc=$? $line"
done
echo "SWEEP_RUNNER_STOPPED $(date '+%F %T')"
