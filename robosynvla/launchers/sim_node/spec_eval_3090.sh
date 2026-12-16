#!/usr/bin/env bash
# 3090: evaluate ONE task of an exported π0.5 checkpoint on several seeds in parallel (same scenes as
# the generalists' seed 0/1/2 runs, so compare_models.py can pair them). Bypasses eval_sweep's lock.
#   bash logs/spec_eval_3090.sh <export_name> <label> "<task> [task ...]" "<seed>:<episodes>:<gpu[,gpu]> ..."
# Extra manifest options (e.g. per-task knobs) via SPEC_MANIFEST_ARGS="--task-arg click_bell:speed=1.3 ...".
set -euo pipefail
cd /workspace/RoboSynVLA
source scripts/common.sh
# SPEC_LOCK=1: queue behind other sweeps (same lock as scripts/eval_sweep.sh) instead of running alongside
if [[ "${SPEC_LOCK:-0}" == 1 ]]; then exec 9>"$PROJECT_ROOT/logs/.eval_sweep.lock"; flock 9; fi
NAME=$1; LAB=$2; TASK=$3; SPECS=$4
manifest=$RUN_ROOT/manifests/$LAB.json
read -r -a extra <<< "${SPEC_MANIFEST_ARGS:-}"
"$CORE_ENV/bin/python" scripts/make_pi05_manifest.py --local-dir "$PROJECT_ROOT/exports/$NAME" --pi0-step 50 "${extra[@]}" --out "$manifest"
export ROBOSYN_SHARED_NODE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 ROBOSYN_EVAL_MIN_FREE_MIB=12000
export ROBOSYN_TASK_MANIFEST=$manifest ROBOSYN_EVAL_MODEL_LABEL=$LAB ROBOSYN_SUBCHECK_TASKS="$TASK"
for spec in $SPECS; do
    IFS=: read -r seed eps gpu <<< "$spec"
    ROBOSYN_EVAL_SEED=$seed bash scripts/submission_check_all_tasks.sh random "$eps" "$gpu" > "logs/eval_${LAB}_s${seed}.log" 2>&1 &
    sleep 3
done
wait
echo "SPEC_EVAL_DONE $LAB $TASK"
