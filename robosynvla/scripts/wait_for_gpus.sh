#!/usr/bin/env bash
# Block until <count> GPUs are idle (utilization <= ROBOSYN_MAX_GPU_UTILIZATION,
# free memory >= ROBOSYN_MIN_FREE_MIB) for ROBOSYN_GPU_STABLE_POLLS consecutive
# polls, then print their comma-separated physical indices.  Shared-node etiquette:
# never grabs a card that another job is using.
#   gpus=$(bash scripts/wait_for_gpus.sh 2)          # e.g. "0,1"
#   ROBOSYN_MIN_FREE_MIB=70000 bash scripts/wait_for_gpus.sh 8
set -euo pipefail
COUNT="${1:-1}"
MIN_FREE="${ROBOSYN_MIN_FREE_MIB:-12000}"
DEFAULT_MAX_UTIL=10
[[ "${ROBOSYN_SHARED_NODE:-0}" == 1 ]] && DEFAULT_MAX_UTIL=90
MAX_UTIL="${ROBOSYN_MAX_GPU_UTILIZATION:-$DEFAULT_MAX_UTIL}"
STABLE="${ROBOSYN_GPU_STABLE_POLLS:-3}"
INTERVAL="${ROBOSYN_GPU_POLL_SECONDS:-60}"
CANDIDATES="${ROBOSYN_GPU_CANDIDATES:-}"   # optional comma list to restrict
declare -A streak
while true; do
    ready=()
    while IFS=',' read -r idx free util; do
        idx="${idx// /}"; free="${free// /}"; util="${util// /}"
        [[ -z "$CANDIDATES" || ",$CANDIDATES," == *",$idx,"* ]] || continue
        if (( free >= MIN_FREE && util <= MAX_UTIL )); then
            streak[$idx]=$(( ${streak[$idx]:-0} + 1 ))
        else
            streak[$idx]=0
        fi
        (( ${streak[$idx]} >= STABLE )) && ready+=("$idx")
    done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( ${#ready[@]} >= COUNT )); then
        printf '%s\n' "$(IFS=,; echo "${ready[*]:0:$COUNT}")"
        exit 0
    fi
    echo "[$(date '+%F %T')] waiting: ${#ready[@]}/$COUNT GPUs idle (need free>=${MIN_FREE}MiB, util<=${MAX_UTIL}%, ${STABLE} polls)" >&2
    sleep "$INTERVAL"
done
