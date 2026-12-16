#!/usr/bin/env bash
# Training node: merge the official all10 sim data with collected expert demos into a new
# multi-task dataset that keeps the all10_sim normalisation statistics, verify it, and warm
# the HF datasets cache, so stage-C style continuations can train on it directly.
#   bash scripts/build_plus_dataset.sh <name> <collected_root> [<collected_root> ...]
#   e.g. bash scripts/build_plus_dataset.sh all10_sim_plus2 data/lerobot_dataset/collected_rw
# Each <collected_root>/<batch>/cobotmagic_Sim_<task>_<tag> is a LeRobot v2.1 batch (complete ones
# only are merged).  The source name suffix (e.g. _rw = official random ranges, _wide = widened
# ranges) lets ROBOSYN_TASK_WEIGHTS weight them separately ("item_assembly_rw=2").
# Then train, for example:
#   ROBOSYN_SIM_DATASET_REPO=synth/<name> ROBOSYN_TRAIN_SEED=2000 \
#     bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_e1 10000 0,1,2,3 sim
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$PROJECT_ROOT"
NAME="${1:?dataset name, e.g. all10_sim_plus2}"; shift
(( $# > 0 )) || die "give at least one collected batch root"
PY="$UPSTREAM_ROOT/policy/pi05/.venv/bin/python"
DS="data/lerobot_dataset/synth/$NAME"
ASSETS="$RUN_ROOT/pi05/assets/pi05_base_robosynchallenge_full"
[[ ! -e "$DS" ]] || die "$DS exists"
mapfile -t official < <(python3 -c "import json; print('\n'.join(json.load(open('data/lerobot_dataset/synth/all10_sim/robosyn_merge.json'))['inputs']))")
collected=()
for d in $(for root in "$@"; do ls -d "$root"/*/cobotmagic_Sim_* 2>/dev/null; done | sort); do
    t=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1] + '/meta/info.json'))['total_episodes'])" "$d")
    e=$(( $(wc -l < "$d/meta/episodes.jsonl") )); p=$(( $(find "$d/data" -name '*.parquet' | wc -l) )); v=$(( $(find "$d/videos" -name '*.mp4' | wc -l) ))
    if [[ "$t" == "$e" && "$t" == "$p" && $((t * 3)) == "$v" ]]; then collected+=("$d"); else note "skipping incomplete batch $d"; fi
done
(( ${#collected[@]} > 0 )) || die "no complete batches below: $*"
note "merging ${#official[@]} official datasets + ${#collected[@]} collected batches into $DS"
"$PY" scripts/merge_v21_datasets.py "$DS" "${official[@]}" "${collected[@]}"
"$PY" scripts/verify_merged_dataset.py "$DS" --per-source 3 > "$DS.verify.json" || die "verify_merged_dataset failed (see $DS.verify.json)"
python3 - "$DS" <<'PY'
import json, sys
d = sys.argv[1]
info = json.load(open(f"{d}/meta/info.json"))
base = json.load(open(d.rsplit("/", 1)[0] + "/all10_sim/meta/info.json"))
assert info["total_tasks"] == 10, "language instructions were not deduplicated"
assert sorted(info["features"]) == sorted(base["features"]), "feature set differs from all10_sim"
print(f"episodes {info['total_episodes']} frames {info['total_frames']} tasks {info['total_tasks']}")
PY
mkdir -p "$ASSETS/synth/$NAME"
cp -a "$ASSETS/synth/all10_sim/." "$ASSETS/synth/$NAME/"
cmp "$ASSETS/synth/all10_sim/norm_stats.json" "$ASSETS/synth/$NAME/norm_stats.json"
HF_LEROBOT_HOME="$PROJECT_ROOT/data/lerobot_dataset" "$PY" - "synth/$NAME" <<'PY'
import sys, time
try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
t = time.time(); ds = LeRobotDataset(sys.argv[1])
print(f"LeRobotDataset {sys.argv[1]}: {len(ds)} frames, {ds.num_episodes} episodes ({time.time() - t:.0f}s)")
PY
echo "PLUS_DATASET_READY synth/$NAME"
