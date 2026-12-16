#!/usr/bin/env bash
# Run one evaluation command as soon as a GPU on this (shared) node is idle.
# The literal token {gpu} in the command is replaced by the chosen physical index.
#   bash scripts/eval_when_idle.sh bash scripts/eval.sh act table_rearrangement random checkpoints/ACT_sim_table_rearrangement {gpu} --max_episodes 1
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
(( $# > 0 )) || die "usage: $0 <command ... {gpu} ...>"
gpu="$(bash "$PROJECT_ROOT/scripts/wait_for_gpus.sh" 1)"
cmd=()
for arg in "$@"; do cmd+=("${arg//\{gpu\}/$gpu}"); done
note "idle GPU $gpu -> ${cmd[*]}"
exec "${cmd[@]}"
