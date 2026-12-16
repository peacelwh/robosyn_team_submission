#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TASK="${1:-}"
[[ -n "$TASK" ]] || die "Usage: $0 <task>"
require_task "$TASK"
source_repo="$(task_field "$TASK" 4)"
source_dir="$DATA_ROOT/$source_repo"
[[ -d "$source_dir" ]] || die "Real dataset missing: $source_dir. Run download.sh data real $TASK"
revision="$("$CORE_ENV/bin/python" - "$PROJECT_ROOT/config/artifacts.lock.json" "$source_repo" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1])).get("datasets", {}).get(sys.argv[2], {}).get("revision", ""))
PY
)"
[[ -n "$revision" ]] || die "Real dataset is not revision-locked: $source_repo"
canonical_repo="${source_repo/cobotmagic_Real_/cobotmagic_RealJoint14_}"
canonical_dir="$DATA_ROOT/$canonical_repo"
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/project_real_joint14.py" \
    "$source_dir" "$canonical_dir" --source-revision "$revision" --camera-schema canonical
legacy_repo="${source_repo/cobotmagic_Real_/cobotmagic_RealJoint14Legacy_}"
legacy_dir="$DATA_ROOT/$legacy_repo"
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/project_real_joint14.py" \
    "$source_dir" "$legacy_dir" --source-revision "$revision" --camera-schema legacy
split_seed="${ROBOSYN_REAL_SPLIT_SEED:-1000}"
[[ "$split_seed" =~ ^[0-9]+$ ]] || die "ROBOSYN_REAL_SPLIT_SEED must be a non-negative integer"
split_manifest="$PROJECT_ROOT/data/splits/$TASK/real_seed${split_seed}.json"
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/make_real_split.py" \
    --dataset "$source_dir" --task "$TASK" --repo-id "$source_repo" \
    --revision "$revision" --seed "$split_seed" --output "$split_manifest"
note "ACT/DP real dataset: $canonical_repo"
note "PI0/PI0.5 real dataset: $legacy_repo"
note "Leakage-controlled real split: $split_manifest"
