#!/bin/bash
# 3090: robustness to the cam_high position randomization proposed in upstream PR #63.
cd /workspace/RoboSynVLA
export ROBOSYN_EVAL_GPUS=0,1,2,3,4,5
for prof in random_cam_eye random_cam_eye_x2; do
    bash scripts/eval_sweep.sh pi05_all10_sim_c1_40000_bf16 pi05_c1_40k $prof 20 50 0
    bash scripts/eval_sweep.sh pi05_all10_sim_c3_40000_bf16 pi05_c3_40k $prof 20 50 0
done
echo QUEUE_CAM_DONE
