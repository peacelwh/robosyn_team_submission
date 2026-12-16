#!/usr/bin/env bash
# Evaluate ONE exported π0.5 checkpoint on the official tasks through the submission
# router (10-task sweep), one sweep at a time on this node (file lock).
#   bash scripts/eval_sweep.sh <export_name> <label> [settings=random] [episodes=20] [pi0_step=50] [seed=0]
# Environment: ROBOSYN_EVAL_GPUS (default 0), ROBOSYN_SUBCHECK_TASKS (subset), ROBOSYN_SHARED_NODE.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
NAME="${1:?export name}"; LABEL="${2:?label}"; SETTINGS="${3:-random}"; EPISODES="${4:-20}"
PI0_STEP="${5:-50}"; SEED="${6:-0}"
mkdir -p "$PROJECT_ROOT/logs" "$RUN_ROOT/manifests"
exec 9>"$PROJECT_ROOT/logs/.eval_sweep.lock"
flock 9
manifest="$RUN_ROOT/manifests/${LABEL}.json"
flow_args=(); [[ -n "${ROBOSYN_FLOW_STEPS:-}" ]] && flow_args=(--flow-steps "$ROBOSYN_FLOW_STEPS")
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/make_pi05_manifest.py" --local-dir "$PROJECT_ROOT/exports/$NAME" \
    --pi0-step "$PI0_STEP" "${flow_args[@]}" --out "$manifest"
export ROBOSYN_SHARED_NODE="${ROBOSYN_SHARED_NODE:-1}" XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.35}"
export ROBOSYN_EVAL_MIN_FREE_MIB="${ROBOSYN_EVAL_MIN_FREE_MIB:-12000}" ROBOSYN_EVAL_SEED="$SEED"
export ROBOSYN_TASK_MANIFEST="$manifest" ROBOSYN_EVAL_MODEL_LABEL="$LABEL"
for setting in $SETTINGS; do
    status=0
    bash "$PROJECT_ROOT/scripts/submission_check_all_tasks.sh" "$setting" "$EPISODES" "${ROBOSYN_EVAL_GPUS:-0}" || status=$?
    echo "PI05EVAL_SETTING_DONE $LABEL $setting exit=$status"
done
echo "PI05EVAL_DONE $LABEL"
