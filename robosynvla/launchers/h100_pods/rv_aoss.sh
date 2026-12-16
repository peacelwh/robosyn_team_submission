#!/bin/bash
# 129/162 CCI (2x RTX 5090): offline real-val metric (held-out official real episodes) for exports that live in
# /shared/robosyn/exports; one export per GPU, sequential per GPU.  Results: /shared/robosyn/acp/real_val/<export>.json
# (+ the comparison table at the end).  Rebuilds the relocated 87 env + the real data on local disk once per pod.
#   [GPUS="0 1"] [TIME_SCALE=2] bash /shared/robosyn/acp/rv_aoss.sh <export> [<export> ...]   (TIME_SCALE = the ROBOSYN_REAL_TIME_SCALE\n#   the model was trained with; results go to real_val_ts<scale>/ so scales are never mixed)
set -u
A=/shared/robosyn; S=$A/stage; R=/opt/robosyn_local/wenhao/RoboSynVLA; OLD=/workspace/RoboSynVLA
TS=${TIME_SCALE:-1}; OUT=$A/acp/real_val$([ "$TS" = 1 ] || echo _ts${TS//./p}); mkdir -p $OUT; GPUS=(${GPUS:-0 1})
if [ ! -f $R/.rv_ready ]; then
    echo "$(date '+%F %T') staging env + real data to $R"; t0=$(date +%s)
    rm -rf $R; mkdir -p $R
    tar -C $R -xf $S/code.tar && tar -C $R -xf $S/cache_src.tar && tar -C $R -xf $S/env.tar || { echo UNTAR_FAIL; exit 2; }
    V=$R/upstream/policy/pi05/.venv; SPK=$V/lib/python3.11/site-packages
    ln -sfn $R/.conda/robosyn/bin/python $V/bin/python
    sed -i "s#$OLD#$R#g" $V/pyvenv.cfg $SPK/_editable_impl_openpi.pth $SPK/_editable_impl_openpi_client.pth $SPK/lerobot.pth \
        $SPK/__editable___embodichain_0_2_4_finder.py $SPK/__editable___robosynchallenge_0_0_0_finder.py
    mkdir -p $R/data/lerobot_dataset/synth && tar -C $R/data/lerobot_dataset/synth -xf $S/real.tar
    rm -rf $R/exports; ln -sfn $A/exports $R/exports
    touch $R/.rv_ready; echo "staged in $(( $(date +%s)-t0 )) s"
fi
cp $A/acp/tools/real_val_offline.py $A/acp/tools/rv_table.py $R/scripts/
cd $R; export ROBOSYN_PI05_DEVICE=gpu ROBOSYN_ROOT=$R LD_LIBRARY_PATH=$R/.conda/robosyn/lib HF_HOME=$R/data/cache/huggingface
export PYTHONPATH=$R/upstream/policy/pi05/src:$R/upstream/policy/pi05/packages/openpi-client/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
PY=$R/upstream/policy/pi05/.venv/bin/python; rm -f /tmp/rvq_*
i=0; for n in "$@"; do echo $n >> /tmp/rvq_${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i+1)); done
for g in "${GPUS[@]}"; do [ -f /tmp/rvq_$g ] || continue; ( while read -r n; do
    grep -q '"ALL"' $OUT/$n.json 2>/dev/null && { echo "skip $n (done)"; continue; }
    [ -f $A/exports/$n.READY ] || { echo "no READY marker for $n"; continue; }
    t0=$(date +%s); $PY scripts/real_val_offline.py --export exports/$n --gpu $g --time-scale $TS --out $OUT/$n.json > $OUT/$n.log 2>&1
    echo "$(date '+%F %T') $n rc=$? $(( $(date +%s)-t0 ))s gpu$g"; done < /tmp/rvq_$g ) & done
wait; rm -f /tmp/rvq_*; python3 scripts/rv_table.py $OUT; echo RV_AOSS_DONE
