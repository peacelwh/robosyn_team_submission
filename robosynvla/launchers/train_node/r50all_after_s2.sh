#!/bin/bash
# A800-2 (87-2): once all10_c2L_r75all_s2_87 finishes, train the 50 %-real variant on all 600 released real episodes
# (11-03 sim-retention evals on the official seeds: r50@85k 63.8 vs r75@85k 58.6 mean SR over 10 tasks, equal offline real-val).
cd /workspace/RoboSynVLA
until grep -q "STAGE_C_DONE all10_c2L_r75all_s2_87" logs_train_c2L_r75all_s2_87.log; do
  grep -q "Training exited with status [1-9]" logs_train_c2L_r75all_s2_87.log && { echo "s2 failed; launching r50all anyway $(date)"; break; }
  sleep 300; done
sleep 120
export ROBOSYN_REAL_TIME_SCALE=2 ROBOSYN_REAL_SPLIT_MANIFEST=/workspace/RoboSynVLA/data/splits/all10/real_all_seed1002.json ROBOSYN_REAL_SPLIT_SEED=1002 ROBOSYN_BATCH=256
bash logs_r_run.sh all10_mix_c2L 74999 all10_c2L_r50all_87 0,1,2,3,4,5,6,7 33000 0.5 synth/all10_sim_plus3_D 10000
