#!/usr/bin/env bash
# Merge several LeRobot datasets (same schema) into one with lerobot-edit-dataset.
#
#   bash scripts/merge_datasets.sh <output_repo_id> <repo_id1> <repo_id2> [...]
#
# repo_ids are paths relative to data/lerobot_dataset (e.g. RoboSynChallenge/cobotmagic_Sim_click_bell)
# or absolute dataset directories; absolute inputs are symlinked into
# data/lerobot_dataset/synth_inputs/ so that one HF_LEROBOT_HOME covers everything.
# Output lands in data/lerobot_dataset/<output_repo_id>.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

OUT="${1:-}"; shift || true
(( $# >= 2 )) || die "Usage: $0 <output_repo_id> <repo_id_or_dir> <repo_id_or_dir> [...]"
[[ "$OUT" =~ ^[A-Za-z0-9._/-]+$ ]] || die "output repo id contains unsafe characters"
[[ ! -e "$DATA_ROOT/$OUT" ]] || die "output already exists: $DATA_ROOT/$OUT"
PYTHON_BIN="${ROBOSYN_LEROBOT_PYTHON:-$(python_for_core)}"
"$PYTHON_BIN" -c "import lerobot" 2>/dev/null || die "lerobot is not importable from $PYTHON_BIN"

inputs=()
for src in "$@"; do
    if [[ "$src" = /* ]]; then
        [[ -f "$src/meta/info.json" ]] || die "not a LeRobot dataset: $src"
        mkdir -p "$DATA_ROOT/synth_inputs"
        link="$DATA_ROOT/synth_inputs/$(basename "$src")"
        ln -sfn "$src" "$link"
        inputs+=("synth_inputs/$(basename "$src")")
    else
        [[ -f "$DATA_ROOT/$src/meta/info.json" ]] || die "not a LeRobot dataset: $DATA_ROOT/$src"
        inputs+=("$src")
    fi
done
config="$DATA_ROOT/$(echo "$OUT" | tr '/' '_').merge_config.json"
"$PYTHON_BIN" - "$config" "$OUT" "${inputs[@]}" <<'PY'
import json, sys
config, out, *inputs = sys.argv[1:]
json.dump({"repo_id": out, "push_to_hub": False, "operation": {"type": "merge", "repo_ids": inputs}}, open(config, "w"), indent=2)
PY
note "merging ${inputs[*]} -> $OUT"
HF_LEROBOT_HOME="$DATA_ROOT" "$PYTHON_BIN" -m lerobot.scripts.lerobot_edit_dataset --config_path "$config"
"$PYTHON_BIN" - "$DATA_ROOT/$OUT" "${inputs[@]}" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out = Path(sys.argv[1]); inputs = sys.argv[2:]
info = json.load(open(out / "meta" / "info.json"))
payload = {"schema_version": "robosyn.merge.v1", "inputs": inputs, "total_episodes": info.get("total_episodes"),
           "total_frames": info.get("total_frames"), "codebase_version": info.get("codebase_version"),
           "merged_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
(out / "robosyn_merge.json").write_text(json.dumps(payload, indent=2) + "\n")
print(f"merged dataset: {out} episodes={payload['total_episodes']} frames={payload['total_frames']}")
PY
