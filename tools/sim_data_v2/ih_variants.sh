#!/usr/bin/env bash
# ih_variants.sh — stop the official-seed v2 items_handover eval; build 3 narrowed items_handover variants
# (public pen/holder ranges, public robot-init noise, both) and run each on plain seeds 1000-1019.
set -u
cd /workspace/official_replay
for p in $(pgrep -u "$USER" -f "task_name items_handover --setting"); do
  tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -q "^ROBOSYN_SEED_LIST=.*/seeds/items_handover.json$" && { echo "kill official-seed v2 ih eval $p"; kill -9 $p; }
done
for p in $(pgrep -u "$USER" -f "run_expert_task.sh ih_pub"); do kill -9 $p; done
for p in $(pgrep -u "$USER" -f "task_name items_handover --setting"); do
  case "$(readlink /proc/$p/cwd)" in */RSCA_ih_*) echo "kill stale variant eval $p"; kill -9 $p;; esac
done
rm -rf simv2/out/ih_pub*
python3 - <<'PY'
import json, collections, os
O = collections.OrderedDict
v2 = json.load(open("simv2/profiles_v2/items_handover/final_v2/gym_config.json"), object_pairs_hook=O)
pub = json.load(open("/workspace/RoboSynVLA/upstream/configs/items_handover/random/gym_config.json"), object_pairs_hook=O)["env"]["events"]
def variant(name, keys):
    c = json.loads(json.dumps(v2), object_pairs_hook=O)
    for k, fields in keys:
        for f in fields:
            c["env"]["events"][k]["params"][f] = pub[k]["params"][f]
    os.makedirs(f"simv2/abl/items_handover/{name}", exist_ok=True)
    json.dump(c, open(f"simv2/abl/items_handover/{name}/gym_config.json", "w"), indent=2)
obj = [("random_pen_pose", ["position_range", "rotation_range"]), ("random_holder_pose", ["position_range"])]
rob = [("random_robot_init_eef_pose", ["position_range"]), ("random_robot_qpos", ["qpos_range"])]
variant("pubobj", obj); variant("pubrobot", rob); variant("pubboth", obj + rob)
print("variants written")
PY
for v in pubobj pubrobot pubboth; do T=RSCA_ih_$v; [ -d $T ] || rsync -a --exclude=eval_result --exclude=.cache RSCV2/ $T/; mkdir -p $T/eval_result $T/.cache
  cp simv2/abl/items_handover/$v/gym_config.json $T/configs/items_handover/random/gym_config.json; done
cd simv2 && python3 -c "import json;json.dump(list(range(1000,1020)),open('seeds/plain_1000_1019.json','w'))"
g=2; for v in pubobj pubrobot pubboth; do
  nohup setsid bash run_expert_task.sh ih_$v $g /workspace/official_replay/RSCA_ih_$v items_handover $PWD/seeds/plain_1000_1019.json > out/launch_ih_$v.log 2>&1 < /dev/null & disown
  g=$((g+1)); sleep 1; done
echo launched
