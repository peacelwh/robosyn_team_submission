#!/usr/bin/env bash
# Evaluation node: evaluate a few tasks of ONE exported π0.5 checkpoint on several seeds in parallel
# (same scenes as the 10-task sweeps' seed 0/1/2, so compare_models.py pairs them).  Does not take the
# sweep lock unless SPEC_LOCK=1, so it can run beside scripts/sweep_runner.sh on spare cards.
#   bash scripts/spec_eval.sh <export_name> <label> "<task> [task ...]" "<seed>:<episodes>:<gpu> ..."
#   e.g. bash scripts/spec_eval.sh pi05_all10_sim_c3_40000_bf16 pi05_c3_40k drawer_open_place "0:20:7"
# Per-task manifest options via SPEC_MANIFEST_ARGS="--task-arg drawer_open_place:noise_temp=0.8 ...".
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$PROJECT_ROOT"
if [[ "${SPEC_LOCK:-0}" == 1 ]]; then exec 9>"$PROJECT_ROOT/logs/.eval_sweep.lock"; flock 9; fi
NAME=${1:?export}; LAB=${2:?label}; TASKS=${3:?tasks}; SPECS=${4:?seed:episodes:gpu ...}
mkdir -p "$RUN_ROOT/manifests" logs
manifest=$RUN_ROOT/manifests/$LAB.json
read -r -a extra <<< "${SPEC_MANIFEST_ARGS:-}"
"$CORE_ENV/bin/python" scripts/make_pi05_manifest.py --local-dir "$PROJECT_ROOT/exports/$NAME" --pi0-step 50 "${extra[@]}" --out "$manifest"
export ROBOSYN_SHARED_NODE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.35} ROBOSYN_EVAL_MIN_FREE_MIB=${ROBOSYN_EVAL_MIN_FREE_MIB:-12000}
export ROBOSYN_TASK_MANIFEST=$manifest ROBOSYN_EVAL_MODEL_LABEL=$LAB ROBOSYN_SUBCHECK_TASKS="$TASKS"
for spec in $SPECS; do
    IFS=: read -r seed eps gpu <<< "$spec"
    ROBOSYN_EVAL_SEED=$seed bash scripts/submission_check_all_tasks.sh random "$eps" "$gpu" > "$RUN_ROOT/spec_${LAB}_s${seed}.log" 2>&1 &
    sleep 3
done
wait
echo "SPEC_EVAL_DONE $LAB $TASKS"
