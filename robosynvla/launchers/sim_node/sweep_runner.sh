#!/bin/bash
# 3090: run eval_sweep jobs from logs/sweep_queue.txt one at a time (first line first; edit the file to reorder).
#   line: <export_name> <label> <setting> <episodes> <pi0_step> <seed> [gpus]
# Stop after the current sweep: touch logs/STOP_SWEEPS
cd /workspace/RoboSynVLA
Q=logs/sweep_queue.txt
touch "$Q"
while [[ ! -e logs/STOP_SWEEPS ]]; do
    line=$( { flock 8; grep -v '^[[:space:]]*\(#\|$\)' "$Q" | head -1; awk 'f||/^[[:space:]]*[^#[:space:]]/{if(!f){f=1;next}}1' "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"; } 8>logs/.sweep_queue.lock )
    if [[ -z "$line" ]]; then sleep 120; continue; fi
    read -r name label setting eps step seed gpus <<< "$line"
    if [[ ! -d exports/$name/params ]]; then echo "=== $(date '+%F %T') SKIP (no export) $line"; continue; fi
    echo "=== $(date '+%F %T') START $line"
    ROBOSYN_EVAL_GPUS=${gpus:-0,1,2,3,4,5,6} bash scripts/eval_sweep.sh "$name" "$label" "$setting" "$eps" "$step" "$seed" \
        > "logs/eval_${label}_${setting}_s${seed}.log" 2>&1
    echo "=== $(date '+%F %T') END rc=$? $line"
done
echo "SWEEP_RUNNER_STOPPED $(date '+%F %T')"
