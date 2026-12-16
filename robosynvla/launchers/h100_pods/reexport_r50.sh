#!/bin/bash
# 162: finish the all10_c2L_r50 final export (the pod died after writing params, before smoke/golden/READY):
# wait for rv_aoss.sh's staged env, move the partial export aside, re-export checkpoint 84998 on CPU, smoke, golden, READY.
A=/shared/robosyn; R=/opt/robosyn_local/wenhao/RoboSynVLA; M=all10_c2L_r50; STEP=85000
N=pi05_${M}_${STEP}_bf16; OUT=$A/exports/$N; CK=$A/runs/pi05/checkpoints/pi05_base_robosynchallenge_full/$M/84998
until [ -f $R/.rv_ready ]; do sleep 60; done
[ -f $OUT.READY ] && { echo "already READY"; exit 0; }
[ -d $OUT ] && mv $OUT $OUT.partial_$(date +%m%d%H%M)
cd $R; export ROBOSYN_ROOT=$R LD_LIBRARY_PATH=$R/.conda/robosyn/lib HF_HOME=$R/data/cache/huggingface
export PYTHONPATH=$R/upstream/policy/pi05/src:$R/upstream/policy/pi05/packages/openpi-client/src
PY=$R/upstream/policy/pi05/.venv/bin/python
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
t0=$(date +%s)
$PY scripts/export_pi05_checkpoint.py $CK $OUT && $PY scripts/smoke_submission_pi05.py $OUT && $PY scripts/golden_pi05.py make $OUT && echo "$CK" > $OUT.READY && echo "REEXPORT_READY $OUT $(( $(date +%s)-t0 ))s" || echo "REEXPORT_FAIL rc=$?"
