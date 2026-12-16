#!/bin/bash
# 3090: type-B corrective (F7 policy prefix + expert takeover) item_assembly demos with the official recorder.
# The policy runs in the pi05 venv behind policy_server.py; the simulator + LeRobotRecorder run in the collection env.
#   bash run_collect_dagger.sh <worker k> <gpu> <target> <scene_seed> <log.jsonl> [extra collect_dagger args]
set -u
WK=$1; G=$2; N=$3; S=$4; LOG=$(realpath -m "$5"); shift 5
REPO=/scratch/rt/RoboSynChallenge; EMB=/scratch/rt/EmbodiChain; R=/scratch/research
OV=/scratch/robosyn_overlay_collect
CFG=$R/configs/dag_w$WK/gym_config.json; SOCK=$R/out/policy_w$WK.sock; SLOG=$R/out/policy_server_w$WK.log
mkdir -p "$(dirname "$CFG")" "$R/data/item_assembly_dag"
[ -f "$CFG" ] || python3 - "$REPO/configs/item_assembly/random/gym_config.json" "$CFG" "$R/data/item_assembly_dag/w$WK" <<'PY'
import json, sys
src, dst, save = sys.argv[1:4]
d = json.load(open(src))
n = 0
for f in d["env"]["dataset"].values():
    if isinstance(f, dict) and "save_path" in f.get("params", {}):
        f["params"]["save_path"] = save; n += 1
assert n == 1, n
json.dump(d, open(dst, "w"), indent=2)
PY
# policy server (pi05 venv, organiser-style checkout, JAX pinned to GPU G)
rm -f "$SOCK"
( cd "$REPO" && exec env PYTHONPATH="$REPO:$REPO/policy:$REPO/policy/pi05:$REPO/policy/pi05/src:$REPO/policy/pi05/packages/openpi-client/src:$EMB" \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 ROBOSYN_JAX_GPU=$G MPLCONFIGDIR=$REPO/.cache/matplotlib \
    "$REPO/policy/pi05/.venv/bin/python" $R/policy_server.py --sock "$SOCK" --gpu "$G" ) > "$SLOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; sleep 5; kill -9 $SPID 2>/dev/null' EXIT
for i in $(seq 1 120); do grep -aq POLICY_SERVER_READY "$SLOG" && break; kill -0 $SPID 2>/dev/null || { echo "policy server died"; tail -20 "$SLOG"; exit 1; }; sleep 5; done
grep -aq POLICY_SERVER_READY "$SLOG" || { echo "policy server not ready"; exit 1; }
# simulator (collection env); DexSim occasionally segfaults while loading -> restart on a fresh seed stream
cd "$OV"
export EMBODICHAIN_SIM_EXIT_PROCESS=0 PATH="/workspace/RoboSynVLA/data/tools/bin:$PATH"
for attempt in 0 1 2 3 4; do
    have=$(grep -c '"saved": true' "$LOG" 2>/dev/null); have=${have:-0}
    left=$(( N - have )); [ $left -le 0 ] && { echo "DAGGER_WORKER_DONE w$WK saved=$have"; exit 0; }
    /workspace/RoboSynVLA/scripts/with_nvidia_userspace.sh env PYTHONPATH="$OV:$OV/scripts" \
        /workspace/RoboSynVLA/.conda/robosyn/bin/python $R/collect_dagger.py --sock "$SOCK" --gym_config "$CFG" \
        --gpu "$G" --target $left --scene_seed $(( S + 1000 * attempt )) --log "$LOG" "$@"
    rc=$?
    [ $rc -eq 0 ] && { echo "DAGGER_WORKER_DONE w$WK rc=0 saved=$(grep -c '"saved": true' "$LOG")"; exit 0; }
    echo "[run_collect_dagger] attempt $attempt exited with $rc; restarting in 10 s" >&2
    sleep 10
done
exit 1
