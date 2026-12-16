#!/bin/bash
# run_replay_5090.sh — handle_basket replay on a CCI 5090 pod: official config (off_a, GPU 0) vs public collection
# config (off_h, GPU 1), 100 episodes each, F7-40k. Writes locally (fast disk) and mirrors everything except videos
# to /shared/robosyn/eval5090/runs/<host>/ every 2 min so a pod stop loses at most 2 min of results.
set -uo pipefail
ln -sfn /opt/robosyn_local/wenhao/RoboSynVLA /r; R=/r; D=/shared/robosyn/eval5090; H=$(hostname | cut -c1-12)
cd $R || exit 1
export ROBOSYN_RUN_ROOT=$R/runs_5090; mkdir -p $ROBOSYN_RUN_ROOT/manifests $D/runs/$H $D/logs
export ROBOSYN_EVAL_MODEL_LABEL=pi05_f7_40k_replay5090 ROBOSYN_SHARED_NODE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 ROBOSYN_EVAL_MIN_FREE_MIB=12000
export ROBOSYN_TASK_MANIFEST=$ROBOSYN_RUN_ROOT/manifests/f7.json
[ -f $ROBOSYN_TASK_MANIFEST ] || $R/.conda/robosyn/bin/python scripts/make_pi05_manifest.py --local-dir $R/exports/pi05_all10_sim_f7_40000_bf16 --out $ROBOSYN_TASK_MANIFEST || exit 2
stamp=$(date -u +%Y%m%dT%H%M%SZ); [ -n "${NO_STAMP:-}" ] || echo "$stamp" > $D/logs/current_stamp_$H
sync_out(){ (cd $ROBOSYN_RUN_ROOT && tar --exclude='*.mp4' -cf - .) | tar -C $D/runs/$H -xf - 2>/dev/null; cp -f $D/logs/*_${stamp}*.log $D/runs/$H/ 2>/dev/null; }
( while true; do sleep 60; sync_out; done ) & SYNC=$!
PAIRS="${PAIRS:-off_a:${GPU_A:-0} off_h:${GPU_H:-1}}"; for pair in $PAIRS; do
  IFS=: read -r setting gpu <<< "$pair"
  (
    for attempt in 1 2 3; do
      id="replay5090_${stamp}_handle_basket_${setting}"; [ "$attempt" = 1 ] || id="${id}_retry$((attempt-1))"
      log="$D/logs/${setting}_${stamp}_a${attempt}.log"
      ROBOSYN_EVAL_RUN_ID="$id" bash scripts/submission_dry_run.sh handle_basket "$setting" "$gpu" --max_episodes ${MAX_EP:-100} --seed 0 --eval_reset_sync_steps 0 > "$log" 2>&1
      rc=$?; echo "attempt=$attempt rc=$rc run_id=$id $(date -u +%FT%TZ)" >> "$D/logs/${setting}_${stamp}.status"
      [ "$rc" = 0 ] && break
      grep -q "Episode 00[2-9]/100\|Episode 0[1-9][0-9]/100" "$log" && break
      sleep 20
    done
    echo "rc=$rc" > "$D/logs/${setting}_${stamp}.done"
  ) &
  sleep 5
done
wait %1 %2 2>/dev/null; wait $(jobs -p | grep -v $SYNC) 2>/dev/null
kill $SYNC 2>/dev/null; sync_out
echo REPLAY_ALL_DONE > $D/logs/${stamp}.alldone
