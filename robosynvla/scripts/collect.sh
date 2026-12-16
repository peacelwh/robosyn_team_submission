#!/usr/bin/env bash
# Collect expert demonstrations with EmbodiChain/DexSim for one task and one
# randomization profile, then optionally convert LeRobot 3.0 -> 2.1.
#
#   bash scripts/collect.sh <task> <clear|random|profile> [3_0|2_1] [run_env extra args...]
#
# Profiles come from config/randomization/<task>/<profile>/gym_config.json
# (scripts/make_factorized_configs.py).  Datasets are written below
# data/synth/<task>/[<profile>/]<CobotMagic_Sim_..._NNN>; each run leaves a
# collection manifest in runs/manifests/collect/<task>/<setting>/<run_id>/.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TASK="${1:-}"
SETTING="${2:-}"
FORMAT="${3:-3_0}"
[[ -n "$TASK" && -n "$SETTING" ]] || die "Usage: $0 <task> <clear|random|profile> [3_0|2_1] [run_env extra args...]"
require_task "$TASK"
require_setting "$SETTING" "$TASK"
[[ "$FORMAT" == 3_0 || "$FORMAT" == 2_1 ]] || die "Format must be 3_0 or 2_1"
if (( $# >= 3 )); then shift 3; else shift 2; fi
EXTRA_ARGS=("$@")

COLLECT_GPU="${ROBOSYN_COLLECT_GPU:-0}"
validate_gpu_ids "$COLLECT_GPU"
[[ "$COLLECT_GPU" != *,* ]] || die "ROBOSYN_COLLECT_GPU accepts exactly one GPU index"
check_gpu_capacity "$COLLECT_GPU" "${ROBOSYN_COLLECT_MIN_FREE_MIB:-12000}"
require_graphics_vulkan
ensure_overlay

GYM_CONFIG="$(overlay_gym_config "$TASK" "$SETTING")"
ACTION_CONFIG="$(overlay_action_config "$TASK" "$SETTING")"
[[ -f "$OVERLAY_ROOT/$GYM_CONFIG" ]] || die "gym config missing: $OVERLAY_ROOT/$GYM_CONFIG"
[[ -f "$OVERLAY_ROOT/$ACTION_CONFIG" ]] || die "action config missing: $OVERLAY_ROOT/$ACTION_CONFIG"

PYTHON_BIN="$(python_for_core)"
run_id="${ROBOSYN_COLLECT_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${TASK}_${SETTING}_$$}"
[[ "$run_id" =~ ^[A-Za-z0-9._-]+$ ]] || die "ROBOSYN_COLLECT_RUN_ID contains unsafe characters"
manifest_dir="$RUN_ROOT/manifests/collect/$TASK/$SETTING/$run_id"
[[ ! -e "$manifest_dir" ]] || die "Collection manifest directory already exists: $manifest_dir"
mkdir -p "$manifest_dir"
log_path="$manifest_dir/collect.log"
manifest_path="$manifest_dir/run_manifest.json"

# Where the recorder will create the dataset folder (save_path is relative to
# the overlay working directory; official configs use lerobot_dataset/<task>).
save_rel="$("$PYTHON_BIN" - "$OVERLAY_ROOT/$GYM_CONFIG" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
paths = [f.get("params", {}).get("save_path") for f in cfg.get("env", {}).get("dataset", {}).values()]
paths = [p for p in paths if p]
print(paths[0] if paths else "")
PY
)"
[[ -n "$save_rel" ]] || die "gym config has no dataset save_path: $GYM_CONFIG"
if [[ "$save_rel" = /* ]]; then dataset_root="$save_rel"; else dataset_root="$OVERLAY_ROOT/$save_rel"; fi
mkdir -p "$dataset_root"
before="$(ls -1 "$dataset_root" 2>/dev/null | sort || true)"

is_official_setting "$SETTING" && scope_note="official public profile ($SETTING)" || scope_note="project randomization profile ($SETTING)"
note "Collection: task=$TASK setting=$SETTING [$scope_note] format=$FORMAT GPU=$COLLECT_GPU"
note "Overlay: $OVERLAY_ROOT  gym=$GYM_CONFIG action=$ACTION_CONFIG"
note "'random' and generated profiles are local synthesis profiles, not the hidden official evaluation configuration."

export EMBODICHAIN_ROOT
# DexSim picks its Vulkan device by physical index (CUDA_VISIBLE_DEVICES is ignored by
# the renderer), so pass the physical id through --gpu_id and leave the mask unset.
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$UPSTREAM_ROOT:$EMBODICHAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
collect_command=("$PROJECT_ROOT/scripts/with_nvidia_userspace.sh" env "EMBODICHAIN_SIM_EXIT_PROCESS=0" "$PYTHON_BIN" -m scripts.run_env \
    --gym_config "$OVERLAY_ROOT/$GYM_CONFIG" --action_config "$OVERLAY_ROOT/$ACTION_CONFIG" --num_envs 1 \
    --gpu_id "$COLLECT_GPU" "${EXTRA_ARGS[@]}")

"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" start \
    --output "$manifest_path" --project-root "$PROJECT_ROOT" \
    --working-directory "$OVERLAY_ROOT" --run-id "$run_id" --kind collect \
    --task "$TASK" --policy core --data-domain sim --data-adapter none \
    --dataset-repo-id "$save_rel" --setting "$SETTING" \
    --evaluation-scope local_synthesis --model expert_planner --gpu-ids "$COLLECT_GPU" \
    -- "${collect_command[@]}"
cp "$OVERLAY_ROOT/$GYM_CONFIG" "$manifest_dir/gym_config.used.json"
cp "$OVERLAY_ROOT/$ACTION_CONFIG" "$manifest_dir/action_config.used.json"

note "Collection log: $log_path"
cd "$OVERLAY_ROOT"
set +e
"${collect_command[@]}" 2>&1 | tee "$log_path"
collect_status="${PIPESTATUS[0]}"
set -e

if (( collect_status == 139 )) && grep -aq "Dataset finalized successfully" "$log_path"; then
    note "run_env segfaulted during native teardown after finalizing the dataset (status 139); continuing"
    echo "run_env exit 139 after dataset finalization (native teardown segfault)" > "$manifest_dir/EXIT_NOTE.txt"
    collect_status=0
fi
after="$(ls -1 "$dataset_root" 2>/dev/null | sort || true)"
new_datasets="$(comm -13 <(echo "$before") <(echo "$after") | sed '/^$/d' || true)"
artifacts=()
if [[ -n "$new_datasets" ]]; then
    while IFS= read -r name; do
        ds="$dataset_root/$name"
        [[ -f "$ds/meta/info.json" ]] || continue
        "$PYTHON_BIN" - "$ds" "$TASK" "$SETTING" "$run_id" "$manifest_path" "$OVERLAY_ROOT/$GYM_CONFIG" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
ds, task, setting, run_id, manifest, gym = map(Path, sys.argv[1:7])
info = json.load(open(ds / "meta" / "info.json"))
payload = {
    "schema_version": "robosyn.collection.v1",
    "task": task.name, "setting": setting.name, "run_id": run_id.name,
    "run_manifest": str(manifest), "gym_config_sha256": hashlib.sha256(gym.read_bytes()).hexdigest(),
    "codebase_version": info.get("codebase_version"), "fps": info.get("fps"),
    "total_episodes": info.get("total_episodes"), "total_frames": info.get("total_frames"),
    "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "scope": "local_synthesis",
}
(ds / "robosyn_collection.json").write_text(json.dumps(payload, indent=2) + "\n")
print(f"dataset: {ds}  episodes={payload['total_episodes']} frames={payload['total_frames']} codebase={payload['codebase_version']}")
PY
        artifacts+=(--artifact "$ds/robosyn_collection.json")
        if [[ "$FORMAT" == 2_1 && "$collect_status" == 0 ]]; then
            note "Converting $name to LeRobot 2.1 (original kept as ${name}_v3.0)"
            (cd "$OVERLAY_ROOT" && "$PYTHON_BIN" scripts/convert_lerobot3.0_to_2.1.py --repo-id "$name" --root "$dataset_root") 2>&1 | tee -a "$log_path"
        fi
    done <<< "$new_datasets"
else
    note "WARNING: no new dataset directory appeared under $dataset_root"
fi

"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/run_manifest.py" finish \
    --output "$manifest_path" --exit-code "$collect_status" --artifact "$log_path" "${artifacts[@]}"
(( collect_status == 0 )) || die "Collection exited with status $collect_status; inspect $log_path"
note "Collection manifest: $manifest_path"
