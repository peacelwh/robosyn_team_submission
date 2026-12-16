#!/bin/bash
# 87-1: after the merge, verify synth/all10_sim_plus, give it the all10_sim normalisation stats (so the
# continued models stay on the same normalisation) and warm the HF datasets cache once.
cd /workspace/RoboSynVLA
PY=upstream/policy/pi05/.venv/bin/python
DS=data/lerobot_dataset/synth/all10_sim_plus
ASSETS=runs/pi05/assets/pi05_base_robosynchallenge_full
fail() { echo "PLUS_PREP_FAILED: $*"; touch logs_plus_ready.failed; exit 1; }
until grep -aq "^merged " logs_merge_plus.log; do
    pgrep -f "[m]erge_v21_datasets.py $DS" >/dev/null || { sleep 30; grep -aq "^merged " logs_merge_plus.log || fail "merge ended without success"; }
    sleep 30
done
tail -2 logs_merge_plus.log
python3 - "$DS" <<'PY' || fail "meta check"
import json, sys
d = sys.argv[1]
info = json.load(open(f"{d}/meta/info.json"))
tasks = [json.loads(l) for l in open(f"{d}/meta/tasks.jsonl")]
eps = sum(1 for _ in open(f"{d}/meta/episodes.jsonl"))
st = sum(1 for _ in open(f"{d}/meta/episodes_stats.jsonl"))
print("episodes", info["total_episodes"], "frames", info["total_frames"], "tasks", len(tasks), "episodes.jsonl", eps, "stats", st)
assert info["total_tasks"] == 10 and len(tasks) == 10, "task strings were not deduplicated"
assert info["total_episodes"] == eps == st == 10440, "episode count"
assert sorted(info["features"]) == sorted(json.load(open(d.replace("all10_sim_plus", "all10_sim") + "/meta/info.json"))["features"])
PY
$PY scripts/verify_merged_dataset.py "$DS" --per-source 3 || fail "verify_merged_dataset"
mkdir -p "$ASSETS/synth/all10_sim_plus"
cp -a "$ASSETS/synth/all10_sim/." "$ASSETS/synth/all10_sim_plus/"
cmp "$ASSETS/synth/all10_sim/norm_stats.json" "$ASSETS/synth/all10_sim_plus/norm_stats.json" || fail "norm copy"
HF_LEROBOT_HOME=$PWD/data/lerobot_dataset timeout 3600 $PY - <<'PY' || fail "dataset load"
import time
t = time.time()
try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("synth/all10_sim_plus")
print("LeRobotDataset frames", len(ds), "episodes", ds.num_episodes, f"{time.time() - t:.0f}s")
item = ds[len(ds) - 1]
print("last frame task:", item.get("task"), "keys:", sorted(k for k in item if "image" in k))
PY
touch logs_plus_ready.ok
echo "PLUS_READY $(date)"
