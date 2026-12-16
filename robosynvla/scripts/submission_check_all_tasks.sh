#!/usr/bin/env bash
# Submission readiness: run the robosyn_team adapter through the official
# evaluator for EVERY official task, sharded across the GPUs of this node.
# This is what the organisers do (bash policy/robosyn_team/eval.sh <task> <setting>),
# so a green run here means the package is accepted end to end.
#
#   bash scripts/submission_check_all_tasks.sh [setting] [episodes] [gpu_list]
#   bash scripts/submission_check_all_tasks.sh random 2 0,1,2,3
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
SETTING="${1:-random}"
EPISODES="${2:-2}"
GPUS="${3:-0}"
IFS=',' read -r -a gpus <<< "$GPUS"
mapfile -t tasks < <(all_tasks | grep -v '^all[0-9]*$')
# Optional subset, e.g. ROBOSYN_SUBCHECK_TASKS="sample_loading item_assembly".
if [[ -n "${ROBOSYN_SUBCHECK_TASKS:-}" ]]; then
    read -r -a tasks <<< "${ROBOSYN_SUBCHECK_TASKS//,/ }"
    for task in "${tasks[@]}"; do require_task "$task"; done
fi
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_ROOT/submission_check"
# On a node shared with other jobs the cards are rarely below any utilization
# threshold, while free memory is what actually decides whether DexSim + the
# policy fit.  Shared mode therefore gates on memory only (slower, but it runs);
# the same value reaches eval.sh's entry guard.
if [[ "${ROBOSYN_SHARED_NODE:-0}" == 1 ]]; then
    export ROBOSYN_MAX_GPU_UTILIZATION="${ROBOSYN_MAX_GPU_UTILIZATION:-100}"
fi

# Dynamic scheduling: every GPU shard pulls the next task from a shared queue once
# its card has room, so a card occupied by someone else's job does not hold tasks
# hostage.  A shard exits as soon as the queue is empty, even while it waits.
queue="$RUN_ROOT/submission_check/${stamp}.queue"
printf '%s\n' "${tasks[@]}" > "$queue"
pop_task() {
    flock "$queue.lock" bash -c 'q="$1"; t="$(head -n 1 "$q")"; [[ -n "$t" ]] && sed -i 1d "$q"; printf "%s" "$t"' _ "$queue"
}
queue_empty() { [[ ! -s "$queue" ]]; }
wait_for_card() {   # returns 0 when the card has room, 1 when the queue ran dry meanwhile
    local gpu="$1"
    until ROBOSYN_GPU_CANDIDATES="$gpu" ROBOSYN_GPU_STABLE_POLLS=2 ROBOSYN_GPU_POLL_SECONDS=20 \
          ROBOSYN_MIN_FREE_MIB="${ROBOSYN_EVAL_MIN_FREE_MIB:-12000}" \
          timeout 300 bash "$PROJECT_ROOT/scripts/wait_for_gpus.sh" 1 >/dev/null 2>&1; do
        queue_empty && return 1
    done
    return 0
}

pids=(); shard_logs=()
for gpu in "${gpus[@]}"; do
    log="$RUN_ROOT/submission_check/${stamp}_gpu${gpu}.log"
    shard_logs+=("$log")
    (
        while wait_for_card "$gpu"; do
            task="$(pop_task)"
            [[ -n "$task" ]] || break
            echo "=== [$stamp gpu$gpu] $task ($SETTING, $EPISODES episodes) ==="
            # DexSim occasionally segfaults while creating the environment (exit 139,
            # before any episode); one retry keeps a transient crash from dropping the
            # task.  A failed attempt writes no episodes.jsonl, so nothing is counted twice.
            ok=0
            for attempt in 1 2; do
                suffix=""; (( attempt == 1 )) || { suffix="_retry$((attempt - 1))"; wait_for_card "$gpu" || true; }
                if ROBOSYN_EVAL_RUN_ID="subcheck_${stamp}_${task}_${SETTING}${suffix}" \
                   ROBOSYN_SMOLVLA_FLOAT_IMAGES="${ROBOSYN_SMOLVLA_FLOAT_IMAGES:-1}" \
                   bash "$PROJECT_ROOT/scripts/submission_dry_run.sh" "$task" "$SETTING" "$gpu" \
                        --max_episodes "$EPISODES" --seed "${ROBOSYN_EVAL_SEED:-0}"; then
                    ok=1; break
                fi
                echo "SUBCHECK_RETRY task=$task attempt=$attempt"
            done
            if (( ok )); then echo "SUBCHECK_OK task=$task"; else echo "SUBCHECK_FAIL task=$task"; fi
        done
        echo "SHARD_DONE gpu=$gpu"
    ) > "$log" 2>&1 &
    pids+=("$!")
done
note "submission check running on GPUs $GPUS; logs: $RUN_ROOT/submission_check/${stamp}_gpu*.log"
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "============ submission check summary ($SETTING, $EPISODES episodes) ============"
grep -h "SUBCHECK_OK\|SUBCHECK_FAIL" "${shard_logs[@]}" | sort
ok="$(cat "${shard_logs[@]}" | grep -c SUBCHECK_OK || true)"
rm -f "$queue" "$queue.lock"
echo "passed ${ok:-0}/${#tasks[@]} tasks"
echo SUBMISSION_CHECK_DONE
(( ok == ${#tasks[@]} )) || exit 1
