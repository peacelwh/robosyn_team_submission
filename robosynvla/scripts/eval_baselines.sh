#!/usr/bin/env bash
# Evaluate released (or own) checkpoints for several tasks/settings with the
# unified local protocol, one run per (policy, task, setting), sequentially on
# one GPU.  Results land in runs/eval/<task>/<policy>/<setting>/<run_id>/ and
# are aggregated by scripts/analyze_episodes.py.
#
#   bash scripts/eval_baselines.sh <act|dp> <task1,task2,...> <clear,random,...> [gpu] [episodes] [seed] [extra eval args...]
#   bash scripts/eval_baselines.sh act click_bell,water_pouring clear,random 0 20 0
#
# Checkpoints are taken from checkpoints/<ACT|DP>_sim_<task> (download.sh
# checkpoint <policy> <task>); set ROBOSYN_CKPT_TEMPLATE to evaluate your own,
# e.g. ROBOSYN_CKPT_TEMPLATE='runs/act/{task}/sim_seed1000/checkpoints/080000/pretrained_model'.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POLICY="${1:-}"; TASKS="${2:-}"; SETTINGS="${3:-clear,random}"; GPU="${4:-0}"; EPISODES="${5:-20}"; SEED="${6:-0}"
[[ -n "$POLICY" && -n "$TASKS" ]] || die "Usage: $0 <act|dp> <tasks,...> [settings,...] [gpu] [episodes] [seed] [extra...]"
[[ "$POLICY" == act || "$POLICY" == dp ]] || die "eval_baselines.sh supports act or dp (pi05 goes through eval.sh with a model name)"
if (( $# >= 6 )); then shift 6; elif (( $# >= 5 )); then shift 5; elif (( $# >= 4 )); then shift 4; else shift 3; fi
IFS=',' read -r -a tasks <<< "$TASKS"; IFS=',' read -r -a settings <<< "$SETTINGS"
case "$POLICY" in act) upper=ACT; steps_flag=(--n-action-steps "${ROBOSYN_ROLLOUT_STEPS:-50}") ;; dp) upper=DP; steps_flag=(--n-action-steps "${ROBOSYN_ROLLOUT_STEPS:-8}") ;; esac
# (bash does not balance braces inside ${VAR:-word}, so build the default separately)
template="${ROBOSYN_CKPT_TEMPLATE:-}"
[[ -n "$template" ]] || template="checkpoints/${upper}_sim_{task}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
failed=()
for task in "${tasks[@]}"; do
    require_task "$task"
    ckpt="${template//\{task\}/$task}"
    [[ "$ckpt" = /* ]] || ckpt="$PROJECT_ROOT/$ckpt"
    [[ -d "$ckpt" ]] || { note "SKIP $task: checkpoint missing at $ckpt"; failed+=("$task:missing"); continue; }
    for setting in "${settings[@]}"; do
        require_setting "$setting" "$task"
        run_id="baseline_${stamp}_${POLICY}_${task}_${setting}_ep${EPISODES}_seed${SEED}"
        note "=== eval_baselines: $POLICY $task $setting ($EPISODES episodes, seed $SEED) ==="
        if ROBOSYN_EVAL_RUN_ID="$run_id" bash "$PROJECT_ROOT/scripts/eval.sh" "$POLICY" "$task" "$setting" "$ckpt" "$GPU" \
            --max_episodes "$EPISODES" --seed "$SEED" "${steps_flag[@]}" "$@"; then
            note "eval_baselines: $task/$setting OK -> runs/eval/$task/$POLICY/$setting/$run_id"
        else
            note "eval_baselines: $task/$setting FAILED"
            failed+=("$task:$setting")
        fi
    done
done
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/analyze_episodes.py" "$RUN_ROOT/eval" \
    --csv "$PROJECT_ROOT/reports/generated/episode_summary.csv" \
    --json "$PROJECT_ROOT/reports/generated/episode_summary.json" || true
(( ${#failed[@]} == 0 )) || die "eval_baselines: failures: ${failed[*]}"
