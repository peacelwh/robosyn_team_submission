#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POLICY="${1:-}"
TASK="${2:-}"
SETTING="${3:-}"
MODEL="${4:-}"
GPU_ID="${5:-0}"
[[ -n "$POLICY" && -n "$TASK" && -n "$SETTING" && -n "$MODEL" ]] || \
    die "Usage: $0 <act|dp|pi0|pi05> <task> <clear|random> <checkpoint-or-model-name> [gpu] [extra args]"
require_task "$TASK"
require_setting "$SETTING" "$TASK"
validate_gpu_ids "$GPU_ID"
[[ "$GPU_ID" != *,* ]] || die "eval.sh accepts exactly one GPU index"
if (( $# >= 5 )); then
    shift 5
else
    shift 4
fi
EXTRA_ARGS=("$@")

# Provide one policy-agnostic spelling for the number of open-loop actions
# executed from each predicted chunk.  The official deploy configs use three
# different field names (act_step, dp_step, pi0_step).
SUBMISSION_FAMILY=""
if [[ "$POLICY" == robosyn_team ]]; then
    manifest="${ROBOSYN_TASK_MANIFEST:-$PROJECT_ROOT/submission/policy/robosyn_team/task_checkpoints.json}"
    [[ -f "$manifest" ]] || die "submission manifest missing: $manifest"
    SUBMISSION_FAMILY="$("$CORE_ENV/bin/python" - "$manifest" "$TASK" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); spec = dict(m.get("defaults", {})); spec.update(m["tasks"][sys.argv[2]]); print(spec["family"])
PY
)"
    [[ -n "$SUBMISSION_FAMILY" ]] || die "cannot resolve the submission family for $TASK"
fi
case "${SUBMISSION_FAMILY:-$POLICY}" in
    act) rollout_step_flag="--act_step" ;;
    dp) rollout_step_flag="--dp_step" ;;
    pi0|pi05) rollout_step_flag="--pi0_step" ;;
    smolvla) rollout_step_flag="--smolvla_steps" ;;
    *) die "Policy must be act, dp, pi0, pi05, or robosyn_team" ;;
esac
native_rollout_seen=0
for arg in "${EXTRA_ARGS[@]}"; do
    [[ "$arg" == "$rollout_step_flag" || "$arg" == "$rollout_step_flag="* ]] && native_rollout_seen=1
done
normalized_args=()
for ((arg_index = 0; arg_index < ${#EXTRA_ARGS[@]}; arg_index++)); do
    arg="${EXTRA_ARGS[$arg_index]}"
    case "$arg" in
        --n-action-steps)
            (( arg_index + 1 < ${#EXTRA_ARGS[@]} )) || die "--n-action-steps requires a value"
            (( native_rollout_seen == 0 )) || \
                die "Do not combine --n-action-steps with $rollout_step_flag"
            normalized_args+=("$rollout_step_flag" "${EXTRA_ARGS[$((arg_index + 1))]}")
            arg_index=$((arg_index + 1))
            ;;
        --n-action-steps=*)
            (( native_rollout_seen == 0 )) || \
                die "Do not combine --n-action-steps with $rollout_step_flag"
            normalized_args+=("$rollout_step_flag" "${arg#*=}")
            ;;
        *) normalized_args+=("$arg") ;;
    esac
done
EXTRA_ARGS=("${normalized_args[@]}")

case "${SUBMISSION_FAMILY:-$POLICY}" in
    act|dp|smolvla) eval_min_free="${ROBOSYN_EVAL_MIN_FREE_MIB:-12000}" ;;
    pi0|pi05)
        if [[ -n "${ROBOSYN_OPENPI_REMOTE_HOST:-}" ]]; then
            # With remote OpenPI inference the local GPU only runs DexSim.
            eval_min_free="${ROBOSYN_EVAL_MIN_FREE_MIB:-12000}"
        else
            eval_min_free="${ROBOSYN_EVAL_MIN_FREE_MIB:-50000}"
        fi
        ;;
    *) die "Policy must be act, dp, pi0, pi05, or robosyn_team" ;;
esac
check_gpu_capacity "$GPU_ID" "$eval_min_free"
require_graphics_vulkan
ensure_overlay
# The official deploy configs keep the environment tensors on CPU (device: cpu)
# while DexSim renders/simulates on --gpu_id; the task experts call .numpy() on
# environment tensors, so the env device must stay CPU.  Only the policy runs
# on CUDA (pytorch_device), and eval_policy.py maps it to the physical gpu_id.
GYM_CONFIG_REL="$(overlay_gym_config "$TASK" "$SETTING")"
[[ -f "$OVERLAY_ROOT/$GYM_CONFIG_REL" ]] || die "gym config missing: $OVERLAY_ROOT/$GYM_CONFIG_REL"

expected_episodes=20
run_seed=0
fixed_episode_seed=""
for ((arg_index=0; arg_index < ${#EXTRA_ARGS[@]}; arg_index++)); do
    arg="${EXTRA_ARGS[$arg_index]}"
    case "$arg" in
        --max_episodes|--seed|--eval_fixed_episode_seed)
            (( arg_index + 1 < ${#EXTRA_ARGS[@]} )) || die "$arg requires a value"
            value="${EXTRA_ARGS[$((arg_index + 1))]}"
            case "$arg" in
                --max_episodes) expected_episodes="$value" ;;
                --seed) run_seed="$value" ;;
                --eval_fixed_episode_seed) fixed_episode_seed="$value" ;;
            esac
            arg_index=$((arg_index + 1))
            ;;
        --max_episodes=*) expected_episodes="${arg#*=}" ;;
        --seed=*) run_seed="${arg#*=}" ;;
        --eval_fixed_episode_seed=*) fixed_episode_seed="${arg#*=}" ;;
    esac
done
[[ "$expected_episodes" =~ ^[1-9][0-9]*$ ]] || die "--max_episodes must be a positive integer"
[[ "$run_seed" =~ ^[0-9]+$ ]] || die "--seed must be a non-negative integer"
[[ -z "$fixed_episode_seed" || "$fixed_episode_seed" =~ ^[0-9]+$ ]] || \
    die "--eval_fixed_episode_seed must be a non-negative integer"

run_id="${ROBOSYN_EVAL_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${POLICY}_${TASK}_${SETTING}_$$}"
[[ "$run_id" =~ ^[A-Za-z0-9._-]+$ ]] || die "ROBOSYN_EVAL_RUN_ID contains unsafe characters"
run_dir="$RUN_ROOT/eval/$TASK/$POLICY/$SETTING/$run_id"
[[ ! -e "$run_dir" ]] || die "Evaluation run directory already exists: $run_dir"
mkdir -p "$run_dir"
log_path="$run_dir/eval.log"
episode_path="$run_dir/episodes.jsonl"
summary_path="$run_dir/run_summary.json"
manifest_path="$run_dir/run_manifest.json"
official_result_dir="$run_dir/official"
upstream_commit="$(git -C "$UPSTREAM_ROOT" rev-parse HEAD)"
# The official evaluator applies --overrides in order, so any of these in the
# extra args would silently change WHAT runs while our records keep the
# positional labels.  They are managed by eval.sh; refuse them outright.
for arg in "${EXTRA_ARGS[@]}"; do
    for reserved in --eval_result_dir --setting --task_name --model_name --policy_name --eval_expert_check --checkpoint_path; do
        [[ "$arg" == "$reserved" || "$arg" == "$reserved="* ]] && \
            die "$reserved is managed by eval.sh (use the positional arguments instead)"
    done
done

echo "============================================================"
if is_official_setting "$SETTING"; then
    echo "LOCAL EVALUATION: '$SETTING' is the public reference profile shipped by upstream."
else
    echo "LOCAL EVALUATION: '$SETTING' is a project randomization/stress profile."
fi
echo "It is NOT the competition's hidden official evaluation config."
echo "============================================================"

export EMBODICHAIN_ROOT
case "$POLICY" in
    robosyn_team)
        # Submission dry run: the official evaluator loads policy/robosyn_team from
        # the overlay (namespace package) and routes to the family adapter.
        case "$SUBMISSION_FAMILY" in
            act|dp|pi0|pi05) policy_python="$UPSTREAM_ROOT/policy/$SUBMISSION_FAMILY/.venv/bin/python" ;;
            smolvla) policy_python="$CORE_ENV/bin/python" ;;
        esac
        [[ -x "$policy_python" ]] || die "family environment missing for $SUBMISSION_FAMILY: $policy_python"
        family_paths="$UPSTREAM_ROOT/policy/$SUBMISSION_FAMILY:$UPSTREAM_ROOT/policy/$SUBMISSION_FAMILY/src:$UPSTREAM_ROOT/policy/$SUBMISSION_FAMILY/packages/openpi-client/src"
        extra_family_args=()
        if [[ "$SUBMISSION_FAMILY" == smolvla ]]; then
            # The upstream SmolVLA worker tracks LeRobot main (processor API newer
            # than the 0.4.4 release); point it at a source checkout when present.
            smolvla_lerobot_root="${SMOLVLA_LEROBOT_ROOT:-$PROJECT_ROOT/data/cache/src/lerobot-main}"
            # LeRobot main needs Python >= 3.12; scripts/setup_smolvla_env.sh creates .conda/smolvla for the worker.
            smolvla_python="${SMOLVLA_PYTHON:-}"
            if [[ -z "$smolvla_python" ]]; then
                if [[ -x "$PROJECT_ROOT/.conda/smolvla/bin/python" ]]; then smolvla_python="$PROJECT_ROOT/.conda/smolvla/bin/python"; else smolvla_python="$CORE_ENV/bin/python"; fi
            fi
            extra_family_args+=(--smolvla_python "$smolvla_python" --smolvla_cuda_visible_devices "$GPU_ID")
            if [[ -d "$smolvla_lerobot_root/src/lerobot" ]]; then
                extra_family_args+=(--lerobot_root "$smolvla_lerobot_root")
                note "SmolVLA worker LeRobot source: $smolvla_lerobot_root ($(git -C "$smolvla_lerobot_root" rev-parse --short HEAD 2>/dev/null || echo untracked))"
            fi
        fi
        gpu_env=(env -u CUDA_VISIBLE_DEVICES)
        if [[ "$SUBMISSION_FAMILY" == pi0 || "$SUBMISSION_FAMILY" == pi05 ]]; then
            # No CUDA mask: DexSim opens --gpu_id through the CUDA driver (OptiX),
            # so a mask makes any card but 0 invalid. JAX is pinned in-process.
            gpu_env=(env -u CUDA_VISIBLE_DEVICES "ROBOSYN_JAX_GPU=$GPU_ID" \
                "XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.4}")
            extra_family_args+=(--pytorch_device cpu)
        fi
        eval_command=("$PROJECT_ROOT/scripts/with_nvidia_userspace.sh" "${gpu_env[@]}" "PYTHONWARNINGS=ignore::UserWarning" \
            "EMBODICHAIN_SIM_EXIT_PROCESS=0" "ROBOSYN_TASK_MANIFEST=$manifest" \
            "HF_ENDPOINT=${ROBOSYN_HF_ENDPOINT:-https://huggingface.co}" \
            "PYTHONPATH=$OVERLAY_ROOT:$UPSTREAM_ROOT:$family_paths:$EMBODICHAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
            "$policy_python" "$UPSTREAM_ROOT/scripts/eval_policy.py" \
            --config "$PROJECT_ROOT/submission/policy/robosyn_team/deploy_policy.yml" --overrides \
            --task_name "$TASK" --setting "$SETTING" --task_manifest "$manifest" \
            --model_name "$MODEL" --eval_result_dir "$official_result_dir" --gpu_id "$GPU_ID" \
            --pytorch_device cuda --headless True "${extra_family_args[@]}" "${EXTRA_ARGS[@]}")
        ;;
    act|dp)
        [[ -d "$MODEL" ]] || die "Checkpoint directory not found: $MODEL"
        model_abs="$(cd "$MODEL" && pwd)"
        policy_python="$UPSTREAM_ROOT/policy/$POLICY/.venv/bin/python"
        [[ -x "$policy_python" ]] || die "Run setup_env.sh $POLICY first"
        # Same launch recipe as upstream policy/<policy>/eval.sh, but executed
        # from the overlay so project randomization profiles resolve and the
        # metrics JSON lands inside this run directory.
        # DexSim selects its Vulkan device by PHYSICAL index and ignores
        # CUDA_VISIBLE_DEVICES, so the simulator and the policy both receive the
        # physical --gpu_id (eval_policy.py calls torch.cuda.set_device(gpu_id)).
        eval_command=("$PROJECT_ROOT/scripts/with_nvidia_userspace.sh" env -u CUDA_VISIBLE_DEVICES "PYTHONWARNINGS=ignore::UserWarning" \
            "EMBODICHAIN_SIM_EXIT_PROCESS=0" \
            "PYTHONPATH=$UPSTREAM_ROOT:$UPSTREAM_ROOT/policy:$EMBODICHAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
            "$policy_python" "$UPSTREAM_ROOT/scripts/eval_policy.py" \
            --config "$UPSTREAM_ROOT/policy/$POLICY/deploy_policy.yml" --overrides \
            --task_name "$TASK" --setting "$SETTING" \
            --checkpoint_path "$model_abs" --model_name "$(basename "$model_abs")" \
            --eval_result_dir "$official_result_dir" --gpu_id "$GPU_ID" \
            --pytorch_device cuda --headless True "${EXTRA_ARGS[@]}")
        ;;
    pi0|pi05)
        train_config="${ROBOSYN_TRAIN_CONFIG:-${POLICY}_base_robosynchallenge_full}"
        policy_python="$UPSTREAM_ROOT/policy/$POLICY/.venv/bin/python"
        [[ -x "$policy_python" ]] || die "Run setup_env.sh $POLICY first"
        if [[ -n "${ROBOSYN_OPENPI_REMOTE_HOST:-}" ]]; then
            remote_port="${ROBOSYN_OPENPI_REMOTE_PORT:-8000}"
            [[ "$remote_port" =~ ^[1-9][0-9]*$ && "$remote_port" -le 65535 ]] || \
                die "ROBOSYN_OPENPI_REMOTE_PORT must be an integer from 1 to 65535"
            "$CORE_ENV/bin/python" - "$ROBOSYN_OPENPI_REMOTE_HOST" "$remote_port" <<'PY'
import http.client
import sys

host, port = sys.argv[1], int(sys.argv[2])
try:
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.request("GET", "/healthz")
    response = connection.getresponse()
    body = response.read().decode("utf-8", "replace").strip()
except OSError as exc:
    raise SystemExit(f"OpenPI inference server is unreachable at {host}:{port}: {exc}")
if response.status != 200 or body != "OK":
    raise SystemExit(
        f"unexpected OpenPI health response at {host}:{port}: "
        f"status={response.status}, body={body!r}"
    )
print(f"OpenPI inference server reachable at {host}:{port}")
PY
            openpi_device="cpu"
            xla_preallocate="false"
        else
            openpi_device="cuda"
            xla_preallocate="true"
        fi
        # DexSim selects the card by physical index through --gpu_id and opens it
        # through the CUDA driver for OptiX, so CUDA stays unmasked; openpi_eval.py
        # confines JAX to the same card (ROBOSYN_JAX_GPU).
        eval_command=("$PROJECT_ROOT/scripts/with_nvidia_userspace.sh" env -u CUDA_VISIBLE_DEVICES "ROBOSYN_JAX_GPU=$GPU_ID" "XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.4}" \
            "XLA_PYTHON_CLIENT_PREALLOCATE=$xla_preallocate" "EMBODICHAIN_SIM_EXIT_PROCESS=0" \
            "ROBOSYN_EVAL_CWD=$OVERLAY_ROOT" \
            "PYTHONWARNINGS=ignore::UserWarning" \
            "$policy_python" "$PROJECT_ROOT/scripts/openpi_eval.py" \
            "$UPSTREAM_ROOT" "$POLICY" "$RUN_ROOT/$POLICY/checkpoints" \
            --config "$UPSTREAM_ROOT/policy/$POLICY/deploy_policy.yml" --overrides \
            --task_name "$TASK" --setting "$SETTING" \
            --model_name "$MODEL" --train_config_name "$train_config" \
            --eval_result_dir "$official_result_dir" --gpu_id "$GPU_ID" \
            --pytorch_device "$openpi_device" --headless True "${EXTRA_ARGS[@]}")
        ;;
esac

"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" start \
    --output "$manifest_path" \
    --project-root "$PROJECT_ROOT" \
    --working-directory "$OVERLAY_ROOT" \
    --run-id "$run_id" \
    --kind eval \
    --task "$TASK" \
    --policy "$POLICY" \
    --data-domain sim \
    --data-adapter none \
    --dataset-repo-id "$(task_field "$TASK" 3)" \
    --setting "$SETTING" \
    --evaluation-scope local_public_reference \
    --model "$MODEL" \
    --gpu-ids "$GPU_ID" \
    -- "${eval_command[@]}"

cp "$OVERLAY_ROOT/$GYM_CONFIG_REL" "$run_dir/gym_config.used.json"
note "Raw evaluation log: $log_path"
cd "$OVERLAY_ROOT"
# Teardown watchdog: DexSim occasionally spins forever in native teardown after the
# evaluator has written complete metrics (observed: 11 h at 100% CPU, blocking the
# whole sweep).  Once "Metrics saved to:" is logged, give the process a grace period,
# then send SIGSEGV so it ends through the same path as the known teardown segfault
# (status 139, tolerated below with the complete metrics kept).
teardown_watchdog() {
    local grace="${ROBOSYN_TEARDOWN_GRACE_SECONDS:-180}" pids
    until grep -aq "Metrics saved to:" "$log_path" 2>/dev/null; do sleep 15; done
    sleep "$grace"
    pids="$(pgrep -f -- "--eval_result_dir $official_result_dir" || true)"
    [[ -n "$pids" ]] || return 0
    echo "[robosyn watchdog] evaluator still running ${grace}s after writing metrics; sending SIGSEGV to $pids" >&2
    kill -SEGV $pids 2>/dev/null || true
}
teardown_watchdog &
watchdog_pid=$!
set +e
"${eval_command[@]}" 2>&1 | tee "$log_path"
eval_status="${PIPESTATUS[0]}"
kill "$watchdog_pid" 2>/dev/null
wait "$watchdog_pid" 2>/dev/null
set -e
# The official evaluator prints "Metrics saved to:" only after the complete
# evaluation_metrics.json is written; the interpreter may still die with
# SIGSEGV (139) during native teardown afterwards (known dexsim/Warp destructor
# ordering issue, see upstream scripts/run_env.py).  Treat that case as a
# completed run but keep the raw status in the manifest.
if (( eval_status == 139 )) && grep -aq "Metrics saved to:" "$log_path"; then
    note "evaluator segfaulted during native teardown after writing its metrics (status 139); continuing"
    eval_exit_note="evaluator exit 139 after complete metrics (native teardown segfault)"
    eval_status=0
fi
if (( eval_status != 0 )); then
    "$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" finish \
        --output "$manifest_path" --exit-code "$eval_status" --artifact "$log_path"
    die "Official evaluator exited with status $eval_status; raw log retained at $log_path"
fi
[[ -z "${eval_exit_note:-}" ]] || echo "$eval_exit_note" > "$run_dir/EXIT_NOTE.txt"

metrics_json="$(find "$official_result_dir" -name evaluation_metrics.json 2>/dev/null | sort | tail -n 1 || true)"
[[ -n "$metrics_json" ]] || die "Evaluator finished but wrote no evaluation_metrics.json below $official_result_dir"
parse_args=(
    "$log_path"
    --metrics-json "$metrics_json"
    --output "$episode_path"
    --summary "$summary_path"
    --run-id "$run_id"
    --task "$TASK"
    --policy "$POLICY"
    --setting "$SETTING"
    --model "$MODEL"
    --upstream-commit "$upstream_commit"
    --expected-episodes "$expected_episodes"
)
[[ -z "$fixed_episode_seed" ]] || parse_args+=(--fixed-episode-seed "$fixed_episode_seed")
set +e
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/parse_eval_log.py" "${parse_args[@]}"
parse_status="$?"
set -e
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" finish \
    --output "$manifest_path" --exit-code "$parse_status" \
    --artifact "$log_path" --artifact "$metrics_json" --artifact "$episode_path" --artifact "$summary_path"
(( parse_status == 0 )) || die "Evaluation log validation failed; inspect $log_path"
note "Structured local-reference result: $episode_path"
