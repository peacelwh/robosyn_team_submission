#!/bin/bash
# 3090: add a sweep line to logs/sweep_queue.txt (top = runs next, bottom = runs last).
#   bash logs/sweep_enqueue.sh top|bottom "<export> <label> <setting> <episodes> <pi0_step> <seed> [gpus]"
cd /workspace/RoboSynVLA
Q=logs/sweep_queue.txt
{
    flock 8
    if [[ "$1" == top ]]; then { printf '%s\n' "$2"; cat "$Q"; } > "$Q.tmp"; else { cat "$Q"; printf '%s\n' "$2"; } > "$Q.tmp"; fi
    mv "$Q.tmp" "$Q"
} 8>logs/.sweep_queue.lock
echo "ENQUEUED($1) $2"
