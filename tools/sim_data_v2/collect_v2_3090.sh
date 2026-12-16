#!/usr/bin/env bash
# collect_v2_3090.sh <gpu> <task> <batches> [episodes=100] — finals sim-data v2 expert collection on the 3090 (2026-11-03).
# Profile config/randomization/<task>/final_v2 (copied from official_replay/simv2/profiles_v2). Each batch gets its own
# overlay/synth/run roots under /workspace/robosyn_synth_v2/work (concurrent collect.sh runs must not share a dataset
# dir). A finished, complete LeRobot 2.1 batch is moved to the 87 layout:
#   /workspace/robosyn_synth_v2/collected_fv2/<task>__final_v2__3090g<gpu>_<stamp>/cobotmagic_Sim_<task>_fv2
# Stop after the current batch: touch /workspace/robosyn_synth_v2/STOP
set -u
gpu=$1; task=$2; nb=$3; n=${4:-100}; prof=${PROF:-final_v2}
P=/workspace/RoboSynVLA; O=/workspace/robosyn_synth_v2; mkdir -p $O/collected_fv2 $O/logs $O/work
PY=$P/.conda/robosyn/bin/python
log(){ echo "$(date '+%F %T') [3090g$gpu $task] $*" | tee -a $O/logs/collect_v2_3090.log; }
for b in $(seq 1 $nb); do
  [ -e $O/STOP ] && { log "STOP file present, exit"; break; }
  stamp=$(date -u +%Y%m%dT%H%M%SZ); W=3090g${gpu}_$stamp; WD=$O/work/$W
  export ROBOSYN_OVERLAY_ROOT=$WD/ov ROBOSYN_SYNTH_ROOT=$WD/sw ROBOSYN_RUN_ROOT=$WD/runs ROBOSYN_COLLECT_RUN_ID=fv2_${task}_$W
  mkdir -p $ROBOSYN_OVERLAY_ROOT $ROBOSYN_SYNTH_ROOT $ROBOSYN_RUN_ROOT
  log "batch $b/$nb start ($n episodes) -> $WD"
  t0=$(date +%s)
  (cd $P && ROBOSYN_SHARED_NODE=1 ROBOSYN_ALLOW_BUSY_GPU=1 ROBOSYN_COLLECT_GPU=$gpu \
     bash scripts/collect.sh $task $prof 2_1 --max_episodes $n --headless) > $O/logs/$W.$task.log 2>&1; rc=$?
  # the recorder names the dataset after robot/scene/instruction (e.g. cobotmagic_Sim_click_the_bell_000); the
  # converter keeps the LeRobot 3.0 original as <name>_v3.0
  ds=$(ls -d $ROBOSYN_SYNTH_ROOT/$task/$prof/*/ 2>/dev/null | sed 's:/$::' | grep -v '_v3\.0$' | head -1)
  if [ $rc != 0 ] || [ -z "$ds" ]; then log "batch $b FAILED rc=$rc ds=$ds (log $O/logs/$W.$task.log)"; continue; fi
  read t e p v < <($PY - "$ds" <<'PY'
import json, sys, glob
d = sys.argv[1]
t = json.load(open(f"{d}/meta/info.json"))["total_episodes"]
e = sum(1 for _ in open(f"{d}/meta/episodes.jsonl"))
p = len(glob.glob(f"{d}/data/*/*.parquet")); v = len(glob.glob(f"{d}/videos/*/*/*.mp4"))
print(t, e, p, v)
PY
)
  if [ "$t" = "$e" ] && [ "$t" = "$p" ] && [ "$((t * 3))" = "$v" ] && [ "$t" -gt 0 ]; then
    dst=$O/collected_fv2/${task}__${prof}__${W}; mkdir -p $dst && mv $ds $dst/cobotmagic_Sim_${task}_fv2
    cp ${ds}_v3.0/robosyn_collection.json $dst/ 2>/dev/null; cp -r $ROBOSYN_RUN_ROOT/manifests $dst/manifests 2>/dev/null
    rm -rf ${ds}_v3.0 $ROBOSYN_OVERLAY_ROOT
    log "batch $b OK: $t episodes in $(( ($(date +%s) - t0) / 60 )) min -> $dst"
  else
    log "batch $b INCOMPLETE t=$t e=$e p=$p v=$v ($ds kept)"
  fi
done
log "worker done"
