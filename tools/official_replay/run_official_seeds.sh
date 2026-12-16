#!/usr/bin/env bash
# handle_basket on the organizers' 100 frozen seeds with the organizers' code path: public RoboSynChallenge 77ce57bd
# + their expanded random config, expert check off, eval_reset_sync_steps 0, 3-camera videos, our F7-40k + pi05 venv.
#   run_official_seeds.sh <tag> <gpu> [embodichain_root]      default EmbodiChain = organizers' 89c14da8
set -uo pipefail
B=/workspace/official_replay; tag=$1; gpu=$2; EC=${3:-$B/EmbodiChain}; TREE=${4:-$B/RSC}
out=$B/out/$tag; mkdir -p $out; cd $TREE
[ -f /workspace/RoboSynVLA/data/nvidia-userspace/env.sh ] && source /workspace/RoboSynVLA/data/nvidia-userspace/env.sh
export ROBOSYN_SEED_LIST=${ROBOSYN_SEED_LIST:-$B/hb_official_seeds.json} ROBOSYN_TASK_MANIFEST=$B/f7_manifest.json EMBODICHAIN_ROOT=$EC
export EMBODICHAIN_DATA_ROOT=/workspace/RoboSynVLA/data/cache/embodichain_data
export ROBOSYN_EVAL_RETRIES=2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 PYTHONPATH=$EC:$EC/embodichain_tasks
export PATH=/workspace/RoboSynVLA/data/tools/bin:$PATH
echo "tag=$tag gpu=$gpu EC=$EC($(git -C $EC rev-parse --short HEAD)) RSC=$(git rev-parse --short HEAD) start=$(date -u +%FT%TZ)" > $out/info
bash policy/robosyn_team/eval.sh handle_basket random $gpu --max_episodes 100 --seed 0 --eval_reset_sync_steps 0 \
     --eval_video_log True --eval_video_obs_keys cam_high,cam_left_wrist,cam_right_wrist > $out/eval.log 2>&1; rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)" >> $out/info; echo "rc=$rc" > $out/done
