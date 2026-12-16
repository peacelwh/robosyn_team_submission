#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POLICY="${1:-}"
TASK="${2:-}"
GPU_IDS="${3:-0}"
(( $# >= 3 )) || die "Usage: $0 <act|dp|pi0|pi05> <task> <gpu_ids> [extra args]"
[[ -n "$POLICY" && -n "$TASK" ]] || die "Usage: $0 <act|dp|pi0|pi05> <task> <gpu_ids> [extra args]"
require_task "$TASK"
shift 3 2>/dev/null || true
EXTRA_ARGS=("$@")

# ACT/DP expose the benchmark terminology directly (steps/chunk-size), while
# OpenPI names the same training fields num-train-steps/model.action-horizon.
# Accept the benchmark spelling for pi0/pi05, but keep rollout execution length
# out of the trainer: that is configured by eval.sh via --n-action-steps.
if [[ "$POLICY" == pi0 || "$POLICY" == pi05 ]]; then
    has_native_steps=0
    has_native_chunk=0
    for arg in "${EXTRA_ARGS[@]}"; do
        case "$arg" in
            --num-train-steps|--num-train-steps=*) has_native_steps=1 ;;
            --model.action-horizon|--model.action-horizon=*) has_native_chunk=1 ;;
        esac
    done
    normalized_args=()
    for ((arg_index = 0; arg_index < ${#EXTRA_ARGS[@]}; arg_index++)); do
        arg="${EXTRA_ARGS[$arg_index]}"
        case "$arg" in
            --steps)
                (( arg_index + 1 < ${#EXTRA_ARGS[@]} )) || die "--steps requires a value"
                (( has_native_steps == 0 )) || die "Do not combine --steps with --num-train-steps"
                normalized_args+=(--num-train-steps "${EXTRA_ARGS[$((arg_index + 1))]}")
                arg_index=$((arg_index + 1))
                ;;
            --steps=*)
                (( has_native_steps == 0 )) || die "Do not combine --steps with --num-train-steps"
                normalized_args+=(--num-train-steps "${arg#*=}")
                ;;
            --chunk-size)
                (( arg_index + 1 < ${#EXTRA_ARGS[@]} )) || die "--chunk-size requires a value"
                (( has_native_chunk == 0 )) || die "Do not combine --chunk-size with --model.action-horizon"
                normalized_args+=(--model.action-horizon "${EXTRA_ARGS[$((arg_index + 1))]}")
                arg_index=$((arg_index + 1))
                ;;
            --chunk-size=*)
                (( has_native_chunk == 0 )) || die "Do not combine --chunk-size with --model.action-horizon"
                normalized_args+=(--model.action-horizon "${arg#*=}")
                ;;
            --n-action-steps|--n-action-steps=*)
                die "--n-action-steps is a rollout/evaluation parameter for pi0/pi05; pass it to scripts/eval.sh"
                ;;
            *) normalized_args+=("$arg") ;;
        esac
    done
    EXTRA_ARGS=("${normalized_args[@]}")
fi

TRAIN_SEED="${ROBOSYN_TRAIN_SEED:-1000}"
[[ "$TRAIN_SEED" =~ ^[0-9]+$ ]] || die "ROBOSYN_TRAIN_SEED must be a non-negative integer"
seed_from_cli=""
for ((arg_index = 0; arg_index < ${#EXTRA_ARGS[@]}; arg_index++)); do
    arg="${EXTRA_ARGS[$arg_index]}"
    if [[ "$arg" == --seed ]]; then
        (( arg_index + 1 < ${#EXTRA_ARGS[@]} )) || die "--seed requires a value"
        [[ -z "$seed_from_cli" ]] || die "--seed may only be specified once"
        seed_from_cli="${EXTRA_ARGS[$((arg_index + 1))]}"
        arg_index=$((arg_index + 1))
    elif [[ "$arg" == --seed=* ]]; then
        [[ -z "$seed_from_cli" ]] || die "--seed may only be specified once"
        seed_from_cli="${arg#--seed=}"
    fi
done
if [[ -n "$seed_from_cli" ]]; then
    [[ "$seed_from_cli" =~ ^[0-9]+$ ]] || die "--seed must be a non-negative integer"
    if [[ -n "${ROBOSYN_TRAIN_SEED+x}" && "$seed_from_cli" != "$TRAIN_SEED" ]]; then
        die "--seed=$seed_from_cli conflicts with ROBOSYN_TRAIN_SEED=$TRAIN_SEED"
    fi
    TRAIN_SEED="$seed_from_cli"
else
    EXTRA_ARGS+=(--seed "$TRAIN_SEED")
fi

DATA_DOMAIN="${ROBOSYN_DATA_DOMAIN:-sim}"
SIM_SOURCE_DATASET_REPO="$(task_field "$TASK" 3)"
REAL_SOURCE_DATASET_REPO="$(task_field "$TASK" 4)"
MIX_REAL_RATIO=""
MIX_REAL_DATASET_REPO=""
MIX_REAL_DATASET=""
# ROBOSYN_SIM_DATASET_REPO replaces the official sim dataset with a project
# dataset below data/lerobot_dataset (e.g. a merged official+synthetic set from
# scripts/merge_datasets.sh).  Real-domain handling is unchanged.
if [[ -n "${ROBOSYN_SIM_DATASET_REPO:-}" ]]; then
    [[ "$ROBOSYN_SIM_DATASET_REPO" =~ ^[A-Za-z0-9._/-]+$ ]] || die "ROBOSYN_SIM_DATASET_REPO contains unsafe characters"
    [[ -f "$DATA_ROOT/$ROBOSYN_SIM_DATASET_REPO/meta/info.json" ]] || \
        die "ROBOSYN_SIM_DATASET_REPO is not a LeRobot dataset below $DATA_ROOT: $ROBOSYN_SIM_DATASET_REPO"
    note "sim dataset override: $ROBOSYN_SIM_DATASET_REPO (official: $SIM_SOURCE_DATASET_REPO)"
    SIM_SOURCE_DATASET_REPO="$ROBOSYN_SIM_DATASET_REPO"
fi
case "$DATA_DOMAIN" in
    sim)
        SOURCE_DATASET_REPO="$SIM_SOURCE_DATASET_REPO"
        DATASET_REPO="$SIM_SOURCE_DATASET_REPO"
        DATA_ADAPTER="none"
        ;;
    real)
        SOURCE_DATASET_REPO="$REAL_SOURCE_DATASET_REPO"
        if [[ "$REAL_SOURCE_DATASET_REPO" == synth/* ]]; then
            # Pre-merged multi-task real dataset (already joint14/legacy keys).
            DATA_ADAPTER="prebuilt_joint14_legacy_multitask"
            DATASET_REPO="$REAL_SOURCE_DATASET_REPO"
        elif [[ "$POLICY" == pi0 || "$POLICY" == pi05 ]]; then
            DATA_ADAPTER="joint14_indices_0:7+16:23,legacy_camera_keys"
            DATASET_REPO="${SOURCE_DATASET_REPO/cobotmagic_Real_/cobotmagic_RealJoint14Legacy_}"
        else
            DATA_ADAPTER="joint14_indices_0:7+16:23,canonical_camera_keys"
            DATASET_REPO="${SOURCE_DATASET_REPO/cobotmagic_Real_/cobotmagic_RealJoint14_}"
        fi
        ;;
    mixed)
        SOURCE_DATASET_REPO="$REAL_SOURCE_DATASET_REPO"
        DATASET_REPO="$SIM_SOURCE_DATASET_REPO"
        if [[ "$REAL_SOURCE_DATASET_REPO" == synth/* ]]; then
            MIX_REAL_DATASET_REPO="$REAL_SOURCE_DATASET_REPO"
        else
            MIX_REAL_DATASET_REPO="${REAL_SOURCE_DATASET_REPO/cobotmagic_Real_/cobotmagic_RealJoint14Legacy_}"
        fi
        MIX_REAL_RATIO="${ROBOSYN_MIX_REAL_RATIO:-0.2}"
        "$CORE_ENV/bin/python" - "$MIX_REAL_RATIO" <<'PY'
import sys
value = float(sys.argv[1])
if not 0.0 < value < 1.0:
    raise SystemExit("ROBOSYN_MIX_REAL_RATIO must be strictly between 0 and 1")
PY
        DATA_ADAPTER="sim25hz+real_joint14_legacy10hz,target_timebase_sim,real_ratio=$MIX_REAL_RATIO"
        ;;
    *) die "ROBOSYN_DATA_DOMAIN must be sim, real, or mixed" ;;
esac
DATASET="$DATA_ROOT/$DATASET_REPO"
[[ -n "$MIX_REAL_DATASET_REPO" ]] && MIX_REAL_DATASET="$DATA_ROOT/$MIX_REAL_DATASET_REPO"
if [[ ! -d "$DATASET" ]]; then
    if [[ "$DATA_DOMAIN" == real ]]; then
        die "Sim-aligned real dataset missing: $DATASET. Run: bash scripts/prepare_real_data.sh $TASK"
    fi
    die "$DATA_DOMAIN dataset missing: $DATASET. Run download.sh data $DATA_DOMAIN $TASK"
fi
if [[ "$DATA_DOMAIN" == mixed && ! -d "$MIX_REAL_DATASET" ]]; then
    die "Sim-aligned real dataset missing: $MIX_REAL_DATASET. Run: bash scripts/prepare_real_data.sh $TASK"
fi
DATA_SPLIT_MANIFEST=""
DATA_SPLIT_NAME=""
split_manifest_args=()
split_norm_args=()
split_env_args=()
if [[ "$DATA_DOMAIN" == real || "$DATA_DOMAIN" == mixed ]]; then
    split_seed="${ROBOSYN_REAL_SPLIT_SEED:-1000}"
    [[ "$split_seed" =~ ^[0-9]+$ ]] || die "ROBOSYN_REAL_SPLIT_SEED must be a non-negative integer"
    DATA_SPLIT_MANIFEST="${ROBOSYN_REAL_SPLIT_MANIFEST:-$PROJECT_ROOT/data/splits/$TASK/real_seed${split_seed}.json}"
    DATA_SPLIT_NAME="${ROBOSYN_REAL_SPLIT_NAME:-train}"
    [[ "$DATA_SPLIT_NAME" == train ]] || \
        die "Training may only consume the real 'train' split; validation/public_test are held out"
    [[ -f "$DATA_SPLIT_MANIFEST" ]] || \
        die "Real split manifest missing: $DATA_SPLIT_MANIFEST. Run: bash scripts/prepare_real_data.sh $TASK"
    if [[ "$SOURCE_DATASET_REPO" == synth/* ]]; then
        # Multi-task pseudo task: the combined split was produced by
        # scripts/build_multitask_datasets.py from the per-task deterministic splits.
        [[ -f "$DATA_SPLIT_MANIFEST" ]] || die "Combined real split missing: $DATA_SPLIT_MANIFEST. Run: scripts/build_multitask_datasets.py --name $TASK"
        "$CORE_ENV/bin/python" - "$DATA_SPLIT_MANIFEST" <<'PY'
import json, sys
sys.path.insert(0, "scripts")
import make_real_split
payload = json.load(open(sys.argv[1]))
make_real_split.validate_payload(payload)
print("ROBOSYN_REAL_SPLIT=VERIFIED", sys.argv[1])
PY
    else
    SOURCE_DATASET_REVISION="$("$CORE_ENV/bin/python" - "$PROJECT_ROOT/config/artifacts.lock.json" "$SOURCE_DATASET_REPO" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1]))["datasets"][sys.argv[2]]["revision"])
PY
)"
    [[ -n "$SOURCE_DATASET_REVISION" ]] || die "Official real dataset is not revision-locked: $SOURCE_DATASET_REPO"
    split_dataset="$DATA_ROOT/$SOURCE_DATASET_REPO"
    [[ -d "$split_dataset" ]] || die "Official raw real dataset missing: $split_dataset"
    "$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/make_real_split.py" \
        --dataset "$split_dataset" --task "$TASK" --repo-id "$SOURCE_DATASET_REPO" \
        --revision "$SOURCE_DATASET_REVISION" --seed "$split_seed" \
        --output "$DATA_SPLIT_MANIFEST" --verify >/dev/null
    fi
    split_manifest_args=(--data-split-manifest "$DATA_SPLIT_MANIFEST" --data-split-name "$DATA_SPLIT_NAME")
    split_norm_args=(--episodes-file "$DATA_SPLIT_MANIFEST" --split "$DATA_SPLIT_NAME")
    split_env_args=("ROBOSYN_EPISODES_FILE=$DATA_SPLIT_MANIFEST" "ROBOSYN_EPISODE_SPLIT=$DATA_SPLIT_NAME")
    if [[ "$DATA_DOMAIN" == mixed ]]; then
        split_env_args+=(
            "ROBOSYN_MIX_REAL_REPO=$MIX_REAL_DATASET_REPO"
            "ROBOSYN_MIX_REAL_ROOT=$MIX_REAL_DATASET"
            "ROBOSYN_MIX_REAL_RATIO=$MIX_REAL_RATIO"
        )
    fi
fi
mkdir -p "$RUN_ROOT/$POLICY/$TASK"

validate_gpu_ids "$GPU_IDS"

train_run_id="${ROBOSYN_TRAIN_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${POLICY}_${TASK}_$$}"
[[ "$train_run_id" =~ ^[A-Za-z0-9._-]+$ ]] || die "ROBOSYN_TRAIN_RUN_ID contains unsafe characters"
matrix_manifest_args=()
if [[ -n "${ROBOSYN_TRAIN_MATRIX_PLAN:-}" || -n "${ROBOSYN_TRAIN_MATRIX_JOB_INDEX:-}" ]]; then
    [[ -n "${ROBOSYN_TRAIN_MATRIX_PLAN:-}" && -n "${ROBOSYN_TRAIN_MATRIX_JOB_INDEX:-}" ]] || \
        die "ROBOSYN_TRAIN_MATRIX_PLAN and ROBOSYN_TRAIN_MATRIX_JOB_INDEX must be set together"
    [[ "$ROBOSYN_TRAIN_MATRIX_JOB_INDEX" =~ ^[0-9]+$ ]] || \
        die "ROBOSYN_TRAIN_MATRIX_JOB_INDEX must be a non-negative integer"
    matrix_manifest_args=(--matrix-plan "$ROBOSYN_TRAIN_MATRIX_PLAN" \
        --matrix-job-index "$ROBOSYN_TRAIN_MATRIX_JOB_INDEX")
fi

run_training() {
    local working_directory="$1" model_ref="$2"
    shift 2
    local manifest_dir="$RUN_ROOT/manifests/train/$TASK/$POLICY/$train_run_id"
    local manifest_path="$manifest_dir/run_manifest.json"
    local log_path="$manifest_dir/train.log"
    [[ ! -e "$manifest_dir" ]] || die "Training manifest directory already exists: $manifest_dir"
    mkdir -p "$manifest_dir"
    "$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" start \
        --output "$manifest_path" \
        --project-root "$PROJECT_ROOT" \
        --working-directory "$working_directory" \
        --run-id "$train_run_id" \
        --kind train \
        --task "$TASK" \
        --policy "$POLICY" \
        --data-domain "$DATA_DOMAIN" \
        --data-adapter "$DATA_ADAPTER" \
        --dataset-repo-id "${DATASET_REPO}${MIX_REAL_DATASET_REPO:+,$MIX_REAL_DATASET_REPO}" \
        "${split_manifest_args[@]}" \
        "${matrix_manifest_args[@]}" \
        --model "$model_ref" \
        --gpu-ids "$GPU_IDS" \
        -- "$@"
    note "Training log: $log_path"
    set +e
    (cd "$working_directory" && "$@") 2>&1 | tee "$log_path"
    local train_status="${PIPESTATUS[0]}"
    set -e
    "$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" finish \
        --output "$manifest_path" --exit-code "$train_status" --artifact "$log_path"
    (( train_status == 0 )) || die "Training exited with status $train_status; inspect $log_path"
    note "Training manifest: $manifest_path"
}

case "$POLICY" in
    act|dp)
        POLICY_ROOT="$UPSTREAM_ROOT/policy/$POLICY"
        POLICY_PYTHON="$POLICY_ROOT/.venv/bin/python"
        [[ -x "$POLICY_PYTHON" ]] || die "Run setup_env.sh $POLICY first"
        check_gpu_capacity "$GPU_IDS" "${ROBOSYN_MIN_FREE_MIB_DEFAULT:-12000}"
        output_domain="$DATA_DOMAIN"
        [[ "$DATA_DOMAIN" == mixed ]] && output_domain="mixed_real${MIX_REAL_RATIO//./p}"
        # Keep co-training runs (sim dataset override) apart from the pure official-sim baseline.
        [[ -n "${ROBOSYN_SIM_DATASET_REPO:-}" ]] && output_domain="${output_domain}-$(basename "$ROBOSYN_SIM_DATASET_REPO")"
        output="$RUN_ROOT/$POLICY/$TASK/${output_domain}_seed${TRAIN_SEED}"
        if [[ "$DATA_DOMAIN" == real ]]; then
            train_command=(env "CUDA_VISIBLE_DEVICES=$GPU_IDS" "HF_LEROBOT_HOME=$DATA_ROOT" \
                "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/lerobot_train.py" "$POLICY_ROOT" \
                --episodes-file "$DATA_SPLIT_MANIFEST" --split "$DATA_SPLIT_NAME" \
                --dataset-root "$DATASET" --output-dir "$output" "${EXTRA_ARGS[@]}")
            run_training "$POLICY_ROOT" "$output" "${train_command[@]}"
        elif [[ "$DATA_DOMAIN" == mixed ]]; then
            train_command=(env "CUDA_VISIBLE_DEVICES=$GPU_IDS" "HF_LEROBOT_HOME=$DATA_ROOT" \
                "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/lerobot_train.py" "$POLICY_ROOT" \
                --episodes-file "$DATA_SPLIT_MANIFEST" --split "$DATA_SPLIT_NAME" \
                --secondary-dataset-root "$MIX_REAL_DATASET" \
                --secondary-repo-id "$MIX_REAL_DATASET_REPO" --real-ratio "$MIX_REAL_RATIO" \
                --dataset-root "$DATASET" --repo-id "$DATASET_REPO" \
                --output-dir "$output" "${EXTRA_ARGS[@]}")
            run_training "$POLICY_ROOT" "$output" "${train_command[@]}"
        else
            train_command=(bash "policy/$POLICY/finetune.sh" "$DATASET" "$output" "$GPU_IDS" "${EXTRA_ARGS[@]}")
            run_training "$UPSTREAM_ROOT" "$output" "${train_command[@]}"
        fi
        ;;
    pi0|pi05)
        POLICY_ROOT="$UPSTREAM_ROOT/policy/$POLICY"
        POLICY_PYTHON="$POLICY_ROOT/.venv/bin/python"
        [[ -x "$POLICY_PYTHON" ]] || die "Run setup_env.sh $POLICY first"

        IFS=',' read -r -a selected_gpus <<< "$GPU_IDS"
        gpu_count="${#selected_gpus[@]}"
        if (( gpu_count == 1 )); then
            check_gpu_capacity "$GPU_IDS" "${ROBOSYN_MIN_FREE_MIB_DEFAULT:-70000}"
        else
            check_gpu_capacity "$GPU_IDS" "${ROBOSYN_MIN_FREE_MIB_DEFAULT:-30000}"
        fi

        config="${ROBOSYN_TRAIN_CONFIG:-${POLICY}_base_robosynchallenge_full}"
        model_domain="$DATA_DOMAIN"
        [[ "$DATA_DOMAIN" == mixed ]] && model_domain="mixed_real${MIX_REAL_RATIO//./p}"
        [[ -n "${ROBOSYN_SIM_DATASET_REPO:-}" ]] && model_domain="${model_domain}-$(basename "$ROBOSYN_SIM_DATASET_REPO")"
        model_name="${ROBOSYN_MODEL_NAME:-${TASK}_${model_domain}_seed${TRAIN_SEED}}"
        assets_base="$RUN_ROOT/$POLICY/assets"
        checkpoint_base="$RUN_ROOT/$POLICY/checkpoints"
        DATA_ASSET_ID="$DATASET_REPO"
        if [[ "$DATA_DOMAIN" == real ]]; then
            DATA_ASSET_ID="${DATASET_REPO}__${DATA_SPLIT_NAME}_seed${split_seed}"
        elif [[ "$DATA_DOMAIN" == mixed ]]; then
            ratio_tag="${MIX_REAL_RATIO//./p}"
            DATA_ASSET_ID="${DATASET_REPO}__mix_real${ratio_tag}_${DATA_SPLIT_NAME}_seed${split_seed}"
            REAL_TIME_SCALE="${ROBOSYN_REAL_TIME_SCALE:-1}"
            [[ "$REAL_TIME_SCALE" == 1 || "$REAL_TIME_SCALE" == 1.0 ]] || DATA_ASSET_ID="${DATA_ASSET_ID}_ts${REAL_TIME_SCALE//./p}"
        fi
        norm_file="$assets_base/$config/$DATA_ASSET_ID/norm_stats.json"
        mkdir -p "$assets_base" "$checkpoint_base"

        user_set_fsdp=0
        for arg in "${EXTRA_ARGS[@]}"; do
            case "$arg" in
                --fsdp-devices|--fsdp-devices=*) user_set_fsdp=1 ;;
                --data.repo-id|--data.repo-id=*|--data.assets.asset-id|--data.assets.asset-id=*|--assets-base-dir|--assets-base-dir=*|--checkpoint-base-dir|--checkpoint-base-dir=*)
                    die "$arg is managed by train.sh; use TASK, ROBOSYN_DATA_ROOT, or ROBOSYN_RUN_ROOT instead"
                    ;;
            esac
        done

        fsdp_args=()
        (( user_set_fsdp == 1 )) || fsdp_args=(--fsdp-devices "$gpu_count")

        note "policy=$POLICY task=$TASK config=$config model=$model_name GPUs=$GPU_IDS default_FSDP=$gpu_count"
        cd "$POLICY_ROOT"
        export HF_LEROBOT_HOME="$DATA_ROOT"
        export CUDA_VISIBLE_DEVICES="$GPU_IDS"

        norm_validation_args=()
        if [[ "$DATA_DOMAIN" == real || "$DATA_DOMAIN" == mixed ]]; then
            norm_validation_args=(--norm-file "$norm_file" --data-domain "$DATA_DOMAIN" \
                --split-manifest "$DATA_SPLIT_MANIFEST" --split "$DATA_SPLIT_NAME")
            [[ "$DATA_DOMAIN" == mixed ]] && norm_validation_args+=(--real-ratio "$MIX_REAL_RATIO" --real-time-scale "${ROBOSYN_REAL_TIME_SCALE:-1}")
        fi
        if [[ -f "$norm_file" && "${ROBOSYN_RECOMPUTE_NORM:-0}" != 1 ]]; then
            if [[ ${#norm_validation_args[@]} -gt 0 ]]; then
                "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/validate_norm_asset.py" \
                    "${norm_validation_args[@]}" || \
                    die "Existing norm asset is stale or lacks provenance; set ROBOSYN_RECOMPUTE_NORM=1"
            fi
            note "reuse normalization stats: $norm_file"
        else
            if [[ "$DATA_DOMAIN" == mixed ]]; then
                "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/openpi_mixed_norm_stats.py" \
                    --policy-root "$POLICY_ROOT" --config-name "$config" \
                    --sim-repo-id "$DATASET_REPO" --sim-dir "$DATASET" \
                    --real-repo-id "$MIX_REAL_DATASET_REPO" --real-dir "$MIX_REAL_DATASET" \
                    --real-split "$DATA_SPLIT_MANIFEST" --split "$DATA_SPLIT_NAME" \
                    --real-ratio "$MIX_REAL_RATIO" --asset-id "$DATA_ASSET_ID" \
                    --assets-base-dir "$assets_base" --seed "$split_seed" --real-time-scale "${ROBOSYN_REAL_TIME_SCALE:-1}"
            else
                "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/openpi_norm_stats.py" \
                    --policy-root "$POLICY_ROOT" \
                    --config-name "$config" \
                    --repo-id "$DATASET_REPO" \
                    --asset-id "$DATA_ASSET_ID" \
                    --dataset-dir "$DATASET" \
                    --assets-base-dir "$assets_base" \
                    "${split_norm_args[@]}"
            fi
            if [[ ${#norm_validation_args[@]} -gt 0 ]]; then
                "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/validate_norm_asset.py" \
                    "${norm_validation_args[@]}"
            fi
        fi

        train_command=(env "XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}" \
            "${split_env_args[@]}" \
            "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/openpi_train.py" "$POLICY_ROOT" "$config" \
            --data.repo-id "$DATASET_REPO" \
            --data.assets.asset-id "$DATA_ASSET_ID" \
            --assets-base-dir "$assets_base" \
            --checkpoint-base-dir "$checkpoint_base" \
            --exp-name "$model_name" \
            "${fsdp_args[@]}" \
            "${EXTRA_ARGS[@]}")
        run_training "$POLICY_ROOT" "$model_name" "${train_command[@]}"
        ;;
    motus)
        die "Motus is not implemented in official main at the pinned commit; its tutorial is TODO."
        ;;
    *) die "Policy must be act, dp, pi0, or pi05" ;;
esac
