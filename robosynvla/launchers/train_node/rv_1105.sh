#!/bin/bash
# 87-1, 11-05: offline real-val (ts2 targets, held-out validation of real_seed1000.json) for the 480-split v2mix run vs r50@85k.
# Waits for the 85000 export, then for GPUs 0-2 to be free (training done), then scores 3 exports in parallel and pairs them.
R=/workspace/RoboSynVLA; cd $R
OUT=reports/real_val_ts2_1105; mkdir -p $OUT
N=pi05_all10_c2L_r50_v2mix_87_85000_bf16
until [ -f exports/$N.READY ]; do sleep 300; done
echo "READY seen $(date +%H:%M)"
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2 | awk '$1>2000' | wc -l)" = 0 ]; do sleep 120; done
echo "GPUs free $(date +%H:%M)"
export ROBOSYN_ROOT=$R PYTHONPATH=$R/upstream/policy/pi05/src:$R/upstream/policy/pi05/packages/openpi-client/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
PY=$R/upstream/policy/pi05/.venv/bin/python
g=0; for n in pi05_all10_c2L_r50_85000_bf16 $N pi05_all10_c2L_r50_v2mix_87_80000_bf16; do
  $PY scripts/real_val_offline_ts.py --export exports/$n --gpu $g --time-scale 2 --out $OUT/$n.json > $OUT/$n.log 2>&1 &
  g=$((g+1)); done
wait
for n in $OUT/*.json; do echo "$(basename $n) $(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['models'])" $n | head -c 300)"; done
$PY scripts/rv_paired.py $OUT --ref c2L_r50_85000 > $OUT/paired.txt 2>&1; cat $OUT/paired.txt
echo "RV_1105_DONE $(date +%H:%M)"
