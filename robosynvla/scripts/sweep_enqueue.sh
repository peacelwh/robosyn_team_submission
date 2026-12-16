#!/usr/bin/env bash
# Add a sweep to logs/sweep_queue.txt (read by scripts/sweep_runner.sh).
#   bash scripts/sweep_enqueue.sh top|bottom "<export> <label> <setting> <episodes> <pi0_step> <seed> [gpus]"
#   e.g. bash scripts/sweep_enqueue.sh top "pi05_all10_sim_d1_40000_bf16 pi05_d1_40k random 20 50 0"
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "${1:-}" == top || "${1:-}" == bottom ]] && [[ -n "${2:-}" ]] || { sed -n 2,4p "$0"; exit 2; }
mkdir -p logs
Q=logs/sweep_queue.txt
touch "$Q"
{
    flock 8
    if [[ "$1" == top ]]; then { printf '%s\n' "$2"; cat "$Q"; } > "$Q.tmp"; else { cat "$Q"; printf '%s\n' "$2"; } > "$Q.tmp"; fi
    mv "$Q.tmp" "$Q"
} 8>logs/.sweep_queue.lock
echo "ENQUEUED($1) $2"
