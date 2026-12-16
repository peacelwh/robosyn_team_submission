#!/usr/bin/env bash
# Scripted expert on the organizers' 100 frozen seeds of <task>, organizers' code path (public 77ce57bd tree with
# its configs/<task>/random/gym_config.json, seed-list patch, expert check off, eval_reset_sync_steps 0),
# EmbodiChain 89c14da8 by default.  Adapter policy/expert_v2 (= expert_hb + per-episode scene dump).
#   run_expert_task.sh <tag> <gpu> <tree> <task> [seed_json] [video_keys|none]
set -uo pipefail
B=/workspace/official_replay; V=$B/simv2; tag=$1; gpu=$2; TREE=$3; task=$4
SEEDS=$(readlink -f ${5:-$V/seeds/$task.json}); VK=${6:-none}; EC=${EC:-$B/EmbodiChain}
out=$V/out/$tag; [ -e $out/done ] && { echo "$out already finished"; exit 1; }; mkdir -p $out; cd $TREE
[ -e policy/expert_v2 ] || ln -s $V/policy/expert_v2 policy/expert_v2
[ -f /workspace/RoboSynVLA/data/nvidia-userspace/env.sh ] && source /workspace/RoboSynVLA/data/nvidia-userspace/env.sh
export ROBOSYN_SEED_LIST=$SEEDS EMBODICHAIN_ROOT=$EC EMBODICHAIN_DATA_ROOT=/workspace/RoboSynVLA/data/cache/embodichain_data
export PYTHONPATH=$EC:$EC/embodichain_tasks:$TREE:$TREE/policy MPLCONFIGDIR=$TREE/.cache/matplotlib
export PATH=/workspace/RoboSynVLA/data/tools/bin:$PATH ROBOSYN_SCENE_LOG=$out/scene.jsonl
PY=$TREE/policy/pi05/.venv/bin/python
n=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" $SEEDS)
echo "tag=$tag gpu=$gpu task=$task tree=$TREE EC=$EC($(git -C $EC rev-parse --short HEAD)) seeds=$SEEDS($n) gym_sha=$(sha256sum configs/$task/random/gym_config.json | cut -c1-12) action_sha=$(sha256sum configs/$task/action_config.json | cut -c1-12) start=$(date -u +%FT%TZ)" > $out/info
cp configs/$task/random/gym_config.json $out/gym_config.used.json
if [ "$VK" = none ]; then VID=(--eval_video_log False); else VID=(--eval_video_log True --eval_video_obs_keys $VK); fi
for attempt in 1 2 3; do
  PYTHONWARNINGS=ignore::UserWarning EMBODICHAIN_SIM_EXIT_PROCESS=0 $PY scripts/eval_policy.py --config policy/expert_v2/deploy_policy.yml \
     --overrides --task_name $task --setting random --max_episodes $n --seed 0 --eval_reset_sync_steps 0 \
     "${VID[@]}" --gpu_id $gpu --pytorch_device cpu >> $out/eval.log 2>&1; rc=$?
  grep -aq "Metrics saved to:" $out/eval.log && { rc=0; break; }
  (( rc >= 128 )) || break
  echo "attempt $attempt died with status $rc before saving metrics; retrying" >> $out/eval.log; sleep 5
done
grep -a "Metrics saved to:" $out/eval.log | tail -1 | sed 's/.*Metrics saved to: *//' > $out/metrics_path
echo "rc=$rc end=$(date -u +%FT%TZ)" >> $out/info; echo "rc=$rc" > $out/done
