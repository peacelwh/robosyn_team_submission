#!/bin/bash
# 3090: robustness stress test with wider lighting randomization (organisers widen ranges for the hidden test).
cd /workspace/RoboSynVLA
export ROBOSYN_EVAL_GPUS=0,1,2,3,4,5
ls config/randomization/click_bell/ | grep -q full_random_light_x1p5 || { echo "QUEUE_ABORT profile missing"; exit 1; }
bash scripts/eval_sweep.sh pi05_all10_sim_c1_40000_bf16 pi05_c1_40k full_random_light_x1p5 20 50 0
bash scripts/eval_sweep.sh pi05_all10_mix_c2_40000_bf16 pi05_c2_40k full_random_light_x1p5 20 50 0
echo QUEUE_THIRD_DONE
