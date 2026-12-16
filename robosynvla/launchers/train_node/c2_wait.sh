#!/bin/bash
# start the C2 waiter (F7@39998 + D + type A + type B, GPUs 4-7) on this node
cd /workspace/RoboSynVLA
setsid nohup bash -c "C_REPO=synth/all10_sim_plus5_corrdag C_EXTRA_KEYS=item_assembly_corr,item_assembly_dag bash logs_c_run.sh all10_sim_f7 39998 all10_sim_c2corrdag 4,5,6,7 11000 20 80000 >> logs_c_runs.log 2>&1" > /dev/null 2>&1 < /dev/null &
