#!/usr/bin/env bash
# install items_handover v2e everywhere on the 3090 and launch its validations (official 100 seeds + plain 1000-1049)
set -u
V=/workspace/official_replay/simv2; cd $V
[ -d out/v2_items_handover ] && mv out/v2_items_handover out/old_v2d_items_handover
[ -d out/plain_v2_items_handover ] && mv out/plain_v2_items_handover out/old_v2d_plain_items_handover
cp ih_v2e.json ../RSCV2/configs/items_handover/random/gym_config.json
cp ih_v2e.json /workspace/RoboSynVLA/config/randomization/items_handover/final_v2/gym_config.json
mkdir -p profiles_v2/items_handover/final_v2 && cp ih_v2e.json profiles_v2/items_handover/final_v2/gym_config.json
nohup setsid bash run_expert_task.sh v2_items_handover 4 /workspace/official_replay/RSCV2 items_handover > out/launch_v2_items_handover.log 2>&1 < /dev/null & disown
sleep 1
nohup setsid bash run_expert_task.sh plain_v2_items_handover 5 /workspace/official_replay/RSCV2 items_handover $V/seeds/plain_1000_1049.json > out/launch_plain_v2_ih.log 2>&1 < /dev/null & disown
echo "v2e $(sha256sum ih_v2e.json | cut -c1-12) launched"
