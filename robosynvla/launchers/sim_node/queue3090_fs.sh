#!/bin/bash
cd /workspace/RoboSynVLA
export ROBOSYN_EVAL_GPUS=0,1,2,3,4,5
ROBOSYN_FLOW_STEPS=20 bash scripts/eval_sweep.sh pi05_all10_sim_c1_40000_bf16 pi05_c1_40k_fs20 random 20 50 0
bash scripts/eval_sweep.sh pi05_all10_sim_c1_40000_bf16 pi05_c1_40k random 50 50 2
bash scripts/eval_sweep.sh pi05_all10_sim_c3_40000_bf16 pi05_c3_40k random 50 50 2
echo QUEUE_FS_DONE
