#!/usr/bin/env bash
# Run the submission adapter (submission/policy/robosyn_team) through the
# official evaluator exactly as the organisers will, using locally downloaded
# checkpoints (checkpoints/<Family>_sim_<task>) instead of a Hub download.
#
#   bash scripts/submission_dry_run.sh <task> <clear|random> [gpu] [extra eval args...]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
TASK="${1:-}"; SETTING="${2:-random}"; GPU="${3:-0}"
[[ -n "$TASK" ]] || die "Usage: $0 <task> <clear|random> [gpu] [extra...]"
if (( $# >= 3 )); then shift 3; elif (( $# >= 2 )); then shift 2; else shift 1; fi
require_task "$TASK"
manifest="${ROBOSYN_TASK_MANIFEST:-$PROJECT_ROOT/submission/policy/robosyn_team/task_checkpoints.json}"
[[ -f "$manifest" ]] || die "task manifest not found: $manifest"
# The evaluator runs from the overlay directory, so pass an absolute path.
manifest="$(cd "$(dirname "$manifest")" && pwd)/$(basename "$manifest")"
export ROBOSYN_TASK_MANIFEST="$manifest"
# Resolve where the adapter will look (same rule as deploy_policy.default_checkpoint_dir)
# and, for released baselines already downloaded to checkpoints/, link them there so
# the dry run does not re-download them.  local_dir entries are used as-is.
link_info="$("$CORE_ENV/bin/python" - "$manifest" "$TASK" "$PROJECT_ROOT" <<'PY'
import json, sys
from pathlib import Path
manifest, task, root = json.load(open(sys.argv[1])), sys.argv[2], Path(sys.argv[3])
spec = dict(manifest.get("defaults", {})); spec.update(manifest["tasks"][task])
if spec.get("local_dir"):
    print("local", spec["family"], spec["local_dir"]); raise SystemExit
repo = spec.get("hf_repo") or ""
rev = (spec.get("hf_revision") or "main")[:12]
target = root / "submission/policy/robosyn_team/checkpoints" / f"{repo.replace('/', '__')}@{rev}"
print("hub", spec["family"], repo, target)
PY
)"
read -r kind family repo target <<< "$link_info"
if [[ "$kind" == local ]]; then
    note "$TASK ($family): manifest local_dir=$repo (used as-is)"
else
    official="$CHECKPOINT_ROOT/${repo#RoboSynChallenge/}"
    if [[ "$repo" == RoboSynChallenge/* && -d "$official" && ! -e "$target" ]]; then
        mkdir -p "$(dirname "$target")"
        ln -sfn "$official" "$target"
        note "$TASK ($family): linked released checkpoint $official -> $target"
    elif [[ -e "$target" ]]; then
        note "$TASK ($family): using $target"
    else
        note "$TASK ($family): $repo not present locally; the adapter will download it"
    fi
fi
# ROBOSYN_EVAL_MODEL_LABEL keeps results of different manifests (e.g. released
# baselines vs a trained π0.5 checkpoint) in separate aggregation groups.
ROBOSYN_EVAL_RUN_ID="${ROBOSYN_EVAL_RUN_ID:-submission_dryrun_$(date -u +%Y%m%dT%H%M%SZ)_${TASK}_${SETTING}}" \
    bash "$PROJECT_ROOT/scripts/eval.sh" robosyn_team "$TASK" "$SETTING" "${ROBOSYN_EVAL_MODEL_LABEL:-robosyn_team}" "$GPU" "$@"
