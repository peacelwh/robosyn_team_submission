#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

usage() {
    echo "Usage:"
    echo "  $0 data <sim|real|both> <task|all>"
    echo "  $0 checkpoint <act|dp|smolvla> <task|all>"
}

KIND="${1:-}"
MODE="${2:-}"
SELECTOR="${3:-}"
[[ -n "$KIND" && -n "$MODE" && -n "$SELECTOR" ]] || { usage; exit 2; }
HF="$(hf_command)"

if [[ "$SELECTOR" == all ]]; then
    mapfile -t tasks < <(all_tasks)
else
    require_task "$SELECTOR"
    tasks=("$SELECTOR")
fi

download_repo() {
    local repo_type="$1" repo_id="$2" destination="$3"
    local revision="" attempt max_attempts retry_delay
    local -a args
    if [[ -f "$PROJECT_ROOT/config/artifacts.lock.json" ]]; then
        revision="$("$(python_for_core)" - "$PROJECT_ROOT/config/artifacts.lock.json" "$repo_type" "$repo_id" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
kind = "datasets" if sys.argv[2] == "dataset" else "models"
repo_id = sys.argv[3]
if path.exists():
    print(json.loads(path.read_text()).get(kind, {}).get(repo_id, {}).get("revision", ""))
PY
        )"
    fi
    max_attempts="${ROBOSYN_HF_MAX_ATTEMPTS:-8}"
    retry_delay="${ROBOSYN_HF_RETRY_DELAY:-75}"
    mkdir -p "$(dirname "$destination")"
    note "download $repo_id${revision:+@$revision} -> $destination"
    for ((attempt=1; attempt<=max_attempts; attempt++)); do
        args=(download "$repo_id" --repo-type "$repo_type" --local-dir "$destination" --max-workers "${ROBOSYN_HF_MAX_WORKERS:-4}")
        [[ -z "$revision" ]] || args+=(--revision "$revision")
        # The host may globally select hf-mirror.com and a SOCKS ALL_PROXY.
        # Xet metadata for this dataset is incomplete on that mirror, while
        # httpx needs an extra SOCKS package. Keep this command self-contained.
        if env -u ALL_PROXY -u all_proxy \
            HF_ENDPOINT="${ROBOSYN_HF_ENDPOINT:-https://huggingface.co}" \
            HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
            "$HF" "${args[@]}"; then
            tree_args=("$repo_id" "$repo_type" "$destination")
            [[ -z "$revision" ]] || tree_args+=(--expected-revision "$revision")
            if env -u ALL_PROXY -u all_proxy \
                ROBOSYN_HF_ENDPOINT="${ROBOSYN_HF_ENDPOINT:-https://huggingface.co}" \
                "$(python_for_core)" "$PROJECT_ROOT/scripts/cache_hf_tree.py" "${tree_args[@]}"; then
                return 0
            fi
        fi
        (( attempt == max_attempts )) && break
        note "retry $attempt/$max_attempts after ${retry_delay}s (completed files are retained)"
        sleep "$retry_delay"
    done
    echo "WARN: unavailable or failed: $repo_id" >&2
    return 1
}

case "$KIND" in
    data)
        [[ "$MODE" == sim || "$MODE" == real || "$MODE" == both ]] || die "data mode must be sim, real, or both"
        for task in "${tasks[@]}"; do
            if [[ "$MODE" == sim || "$MODE" == both ]]; then
                repo="$(task_field "$task" 3)"
                download_repo dataset "$repo" "$DATA_ROOT/$repo" || true
            fi
            if [[ "$MODE" == real || "$MODE" == both ]]; then
                repo="$(task_field "$task" 4)"
                download_repo dataset "$repo" "$DATA_ROOT/$repo" || true
            fi
        done
        ;;
    checkpoint)
        [[ "$MODE" == act || "$MODE" == dp || "$MODE" == smolvla ]] || die "checkpoint policy must be act, dp or smolvla"
        for task in "${tasks[@]}"; do
            baselines="$(task_field "$task" 5)"
            if [[ ",$baselines," != *",$MODE,"* ]]; then
                echo "SKIP: no released $MODE baseline for $task"
                continue
            fi
            case "$MODE" in act) upper=ACT ;; dp) upper=DP ;; smolvla) upper=SmolVLA ;; esac
            repo="RoboSynChallenge/${upper}_sim_${task}"
            download_repo model "$repo" "$CHECKPOINT_ROOT/${upper}_sim_${task}" || true
        done
        ;;
    *) usage; exit 2 ;;
esac
