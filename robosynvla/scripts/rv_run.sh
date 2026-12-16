#!/bin/bash
# 3090: offline real-val metric for several exports, round-robin over the given GPUs, sequential per GPU.
#   [TIME_SCALE=2] bash rv_run.sh "<gpu list>" <export> [<export> ...]
# TIME_SCALE != 1 scores against the time-compressed targets and writes to reports/real_val_ts<scale>/.
R=/workspace/RoboSynVLA; cd $R; GPUS=($1); shift; TS=${TIME_SCALE:-1}
OUT=reports/real_val; [ "$TS" != 1 ] && OUT=reports/real_val_ts${TS//./p}
export ROBOSYN_ROOT=$R PYTHONPATH=$R/upstream/policy/pi05/src:$R/upstream/policy/pi05/packages/openpi-client/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
PY=$R/upstream/policy/pi05/.venv/bin/python; Q=/tmp/rvq_ts${TS//./p}; mkdir -p $OUT $Q; rm -f $Q/*
i=0; for n in "$@"; do echo $n >> $Q/${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i+1)); done
for g in "${GPUS[@]}"; do [ -f $Q/$g ] || continue; ( while read -r n; do grep -q '"ALL"' $OUT/$n.json 2>/dev/null && continue
    $PY scripts/real_val_offline.py --export exports/$n --gpu $g --time-scale $TS --out $OUT/$n.json > $OUT/$n.log 2>&1; done < $Q/$g ) & done
wait; echo RV_RUN_DONE
