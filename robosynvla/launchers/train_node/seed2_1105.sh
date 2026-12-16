#!/bin/bash
# 87-1, 11-05 ~11:00 CST. Round-2b's 84000/84999 saves hit ENOSPC on /data (GPFS full ~08:00-09:00), so the 480-split
# v2mix run stops at 82000. 1) offline real-val (ts2, held-out val of real_seed1000.json) r50@85k vs r50_v2mix_87@82k/80k
# on GPUs 0-2, paired; 2) then the user-approved second seed of the round-2 recipe (600 eps + complete v2 sim) on all 8 GPUs.
R=/workspace/RoboSynVLA; cd $R
OUT=reports/real_val_ts2_1105; mkdir -p $OUT
(
export ROBOSYN_ROOT=$R PYTHONPATH=$R/upstream/policy/pi05/src:$R/upstream/policy/pi05/packages/openpi-client/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
PY=$R/upstream/policy/pi05/.venv/bin/python
g=0; for n in pi05_all10_c2L_r50_85000_bf16 pi05_all10_c2L_r50_v2mix_87_82000_bf16 pi05_all10_c2L_r50_v2mix_87_80000_bf16; do
  $PY scripts/real_val_offline_ts.py --export exports/$n --gpu $g --time-scale 2 --out $OUT/$n.json > $OUT/$n.log 2>&1 &
  g=$((g+1)); done
wait
$PY scripts/rv_paired.py $OUT --ref c2L_r50_85000 > $OUT/paired.txt 2>&1; cat $OUT/paired.txt
)
echo "RV_DONE $(date +%T)"
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 60; done
export ROBOSYN_REAL_TIME_SCALE=2 ROBOSYN_REAL_SPLIT_MANIFEST=$R/data/splits/all10/real_all_seed1002.json ROBOSYN_REAL_SPLIT_SEED=1002 ROBOSYN_BATCH=256
bash logs_r_run.sh all10_mix_c2L 74999 all10_c2L_r50all_v2mix2_s2_87 0,1,2,3,4,5,6,7 43000 0.5 synth/all10_sim_v2mix2 10000 | tee -a logs_r_runs.log
sleep 900; grep -a "ROBOSYN_NORM_ASSET\|ROBOSYN_EPISODE_SPLIT\|local_batch_size\|Progress on" logs_train_c2L_r50all_v2mix2_s2_87.log | tail -5 | cut -c1-200
echo "SEED2_LAUNCH_DONE $(date +%T)"
