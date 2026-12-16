#!/bin/bash
# 3090: run ia_diag.py inside the clean organiser-style checkout (same env setup as policy/robosyn_team/eval.sh).
#   bash run_ia_diag.sh <expert|policy> <episodes> <seed> <gpu> <out.jsonl> [setting]
set -u
MODE=$1; N=$2; SEED=$3; GPU=$4; OUT=$(realpath -m "$5"); SETTING=${6:-random}
REPO=/scratch/rt/RoboSynChallenge; EMB=/scratch/rt/EmbodiChain
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/policy:$REPO/policy/pi05:$REPO/policy/pi05/src:$REPO/policy/pi05/packages/openpi-client/src:$EMB"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 ROBOSYN_JAX_GPU=$GPU MPLCONFIGDIR=$REPO/.cache/matplotlib
export PATH="/workspace/RoboSynVLA/data/tools/bin:$PATH"
# DexSim 0.4.3 occasionally segfaults while loading the robot; resume (ia_diag skips recorded scenes) up to 5 times.
for attempt in 1 2 3 4 5; do
    "$REPO/policy/pi05/.venv/bin/python" /scratch/research/ia_diag.py --mode "$MODE" --episodes "$N" --seed "$SEED" --gpu "$GPU" --setting "$SETTING" ${IA_EXTRA:-} --out "$OUT"
    rc=$?
    [ $rc -eq 0 ] && exit 0
    echo "[run_ia_diag] attempt $attempt exited with $rc; restarting in 10 s" >&2
    sleep 10
done
exit 1
