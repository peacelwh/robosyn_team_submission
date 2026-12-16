#!/usr/bin/env bash
# Scripted expert of <tree> on the organizers' 100 handle_basket seeds, organizers' code path (public 77ce57bd +
# their expanded random config, seed list patch, expert check off, eval_reset_sync_steps 0, 3-camera videos),
# EmbodiChain 89c14da8 by default.  The expert is whatever <tree>/configs/handle_basket/action_config.json says.
#   run_expert_seeds.sh <tag> <gpu> <tree> [embodichain_root] [seed_list]
set -uo pipefail
B=/workspace/official_replay; tag=$1; gpu=$2; TREE=$3; EC=${4:-$B/EmbodiChain}; SEEDS=${5:-$B/hb_official_seeds.json}
out=$B/out/$tag; [ -e $out/done ] && { echo "$out already finished"; exit 1; }; mkdir -p $out; cd $TREE
[ -f /workspace/RoboSynVLA/data/nvidia-userspace/env.sh ] && source /workspace/RoboSynVLA/data/nvidia-userspace/env.sh
export ROBOSYN_SEED_LIST=$SEEDS EMBODICHAIN_ROOT=$EC EMBODICHAIN_DATA_ROOT=/workspace/RoboSynVLA/data/cache/embodichain_data
export PYTHONPATH=$EC:$EC/embodichain_tasks:$TREE:$TREE/policy MPLCONFIGDIR=$TREE/.cache/matplotlib
export PATH=/workspace/RoboSynVLA/data/tools/bin:$PATH ROBOSYN_EXPERT_EXPORT=${ROBOSYN_EXPERT_EXPORT:-$out/expert_actions.json}
PY=$TREE/policy/pi05/.venv/bin/python
n=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" $SEEDS)
echo "tag=$tag gpu=$gpu tree=$TREE EC=$EC($(git -C $EC rev-parse --short HEAD)) RSC=$(git rev-parse --short HEAD) seeds=$SEEDS($n) action_config_sha=$(sha256sum configs/handle_basket/action_config.json | cut -c1-12) start=$(date -u +%FT%TZ)" > $out/info
cp configs/handle_basket/action_config.json $out/action_config.used.json
for attempt in 1 2 3; do
  PYTHONWARNINGS=ignore::UserWarning EMBODICHAIN_SIM_EXIT_PROCESS=0 $PY scripts/eval_policy.py --config policy/expert_hb/deploy_policy.yml \
     --overrides --task_name handle_basket --setting random --max_episodes $n --seed 0 --eval_reset_sync_steps 0 \
     --eval_video_log True --eval_video_obs_keys cam_high,cam_left_wrist,cam_right_wrist --gpu_id $gpu --pytorch_device cpu >> $out/eval.log 2>&1; rc=$?
  grep -aq "Metrics saved to:" $out/eval.log && { rc=0; break; }
  (( rc >= 128 )) || break
  echo "attempt $attempt died with status $rc before saving metrics; retrying" >> $out/eval.log; sleep 5
done
echo "rc=$rc end=$(date -u +%FT%TZ)" >> $out/info; echo "rc=$rc" > $out/done
