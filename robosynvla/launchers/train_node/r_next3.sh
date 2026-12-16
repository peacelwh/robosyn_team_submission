#!/bin/bash
# 87-1: after R6/R8 finish, the same recipe as the two ACP pods but on the A800 node and with other seeds (hedge +
# seed diversity): C2L@74999 -> +8000 steps with the 2x time-compressed real demos, 50 % real (GPU0-3) and 75 % (GPU4-7).
cd /workspace/RoboSynVLA
until grep -q "STAGE_C_DONE all10_mixr6" logs_train_mixr6.log && grep -q "STAGE_C_DONE all10_mixr8" logs_train_mixr8.log; do
    grep -qE "Training exited with status [1-9]" logs_train_mixr6.log logs_train_mixr8.log && { echo "R_NEXT3_ABORT a run failed"; exit 1; }
    sleep 300; done
sleep 600
export ROBOSYN_REAL_TIME_SCALE=2
bash logs_r_run.sh all10_mix_c2L 74999 all10_c2L_r50ts2_87 0,1,2,3 41000 0.5 synth/all10_sim_plus3_D 8000
sleep 90
bash logs_r_run.sh all10_mix_c2L 74999 all10_c2L_r75ts2_87 4,5,6,7 42000 0.75 synth/all10_sim_plus3_D 8000
