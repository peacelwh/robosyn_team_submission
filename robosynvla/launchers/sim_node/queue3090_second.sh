#!/bin/bash
# 3090: widen the 40k comparison to 50 scenes per task (seed 1 adds 30 new scenes),
# and re-measure the A-30k baseline on the same hardware.
cd /workspace/RoboSynVLA
export ROBOSYN_EVAL_GPUS=0,1,2,3,4,5
bash scripts/eval_sweep.sh pi05_all10_sim_c1_40000_bf16 pi05_c1_40k random 30 50 1
bash scripts/eval_sweep.sh pi05_all10_mix_c2_40000_bf16 pi05_c2_40k random 30 50 1
bash scripts/eval_sweep.sh pi05_all10_sim_seed1000_30000_bf16 pi05_all10_sim_30k_3090 random 20 50 0
echo QUEUE_SECOND_DONE
