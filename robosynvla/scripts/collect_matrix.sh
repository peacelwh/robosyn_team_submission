#!/usr/bin/env bash
# Run scripts/collect.sh for several randomization profiles of one task.
#
#   bash scripts/collect_matrix.sh <task> <episodes> <profile1,profile2,...> [gpu] [3_0|2_1] [extra run_env args...]
#
# Example (factor sweep, 50 successful episodes each, GPU 0):
#   bash scripts/collect_matrix.sh click_bell 50 light_only,camera_only,material_only,distractor_only,robot_init_only 0
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TASK="${1:-}"; EPISODES="${2:-}"; PROFILES="${3:-}"; GPU="${4:-0}"; FORMAT="${5:-3_0}"
[[ -n "$TASK" && -n "$EPISODES" && -n "$PROFILES" ]] || die "Usage: $0 <task> <episodes> <p1,p2,...> [gpu] [3_0|2_1] [extra...]"
[[ "$EPISODES" =~ ^[1-9][0-9]*$ ]] || die "episodes must be a positive integer"
require_task "$TASK"
if (( $# >= 5 )); then shift 5; elif (( $# >= 4 )); then shift 4; else shift 3; fi
IFS=',' read -r -a profiles <<< "$PROFILES"
for profile in "${profiles[@]}"; do require_setting "$profile" "$TASK"; done

failed=()
for profile in "${profiles[@]}"; do
    note "=== collect_matrix: $TASK/$profile ($EPISODES episodes) ==="
    if ROBOSYN_COLLECT_GPU="$GPU" ROBOSYN_COLLECT_RUN_ID="matrix_$(date -u +%Y%m%dT%H%M%SZ)_${profile}" \
        bash "$PROJECT_ROOT/scripts/collect.sh" "$TASK" "$profile" "$FORMAT" --max_episodes "$EPISODES" --headless "$@"; then
        note "collect_matrix: $profile OK"
    else
        note "collect_matrix: $profile FAILED"
        failed+=("$profile")
    fi
done
(( ${#failed[@]} == 0 )) || die "collect_matrix: failed profiles: ${failed[*]}"
note "collect_matrix complete: ${profiles[*]}"
