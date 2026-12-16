#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POLICY="${1:-}"
CHECKPOINT_DIR="${2:-$CHECKPOINT_ROOT}"
EPISODES="${3:-20}"
[[ "$POLICY" == act || "$POLICY" == dp ]] || die "Usage: $0 <act|dp> [checkpoint_root] [episodes]"
[[ "$EPISODES" =~ ^[1-9][0-9]*$ ]] || die "episodes must be a positive integer"
require_graphics_vulkan

eval_min_free="${ROBOSYN_EVAL_MIN_FREE_MIB:-12000}"
max_utilization="${ROBOSYN_MAX_GPU_UTILIZATION:-10}"
if [[ "${ROBOSYN_ALLOW_BUSY_GPU:-0}" == 1 ]]; then
    mapfile -t gpu_ids < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | tr -d ' ')
else
    mapfile -t gpu_ids < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
        | awk -F',' -v min_free="$eval_min_free" -v max_util="$max_utilization" '
            {gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3)}
            $2 >= min_free && $3 <= max_util {print $1}')
fi
(( ${#gpu_ids[@]} > 0 )) || \
    die "No idle GPU meets >=${eval_min_free} MiB free and <=${max_utilization}% utilization"
jobs=()
index=0

for task in $(all_tasks); do
    baselines="$(task_field "$task" 5)"
    [[ ",$baselines," == *",$POLICY,"* ]] || continue
    upper=DP; [[ "$POLICY" == act ]] && upper=ACT
    checkpoint="$CHECKPOINT_DIR/${upper}_sim_${task}"
    [[ -d "$checkpoint" ]] || { echo "SKIP missing $checkpoint"; continue; }
    gpu="${gpu_ids[$((index % ${#gpu_ids[@]}))]}"
    for setting in clear random; do
        bash "$PROJECT_ROOT/scripts/eval.sh" "$POLICY" "$task" "$setting" "$checkpoint" "$gpu" --max_episodes "$EPISODES" &
        jobs+=("$!")
        index=$((index + 1))
        if (( ${#jobs[@]} >= ${#gpu_ids[@]} )); then
            wait "${jobs[0]}"
            jobs=("${jobs[@]:1}")
        fi
    done
done
for pid in "${jobs[@]}"; do wait "$pid"; done
