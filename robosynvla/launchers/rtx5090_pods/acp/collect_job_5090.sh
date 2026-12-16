#!/bin/bash
# collect_job_5090.sh <task> <profile> <episodes> [tag] — expert demonstration collection on a 5090 pod with the
# "dwell → lift → retreat" handle_basket expert (/shared/robosyn/eval5090/expert_retreat/, made 2026-10-30 on the 3090).
# Since 2026-11-03 also any task with a profile under ../profiles_v2/<task>/<profile>/ (finals sim-data v2).
# Runs inside acp/worker.sh (env GPU, POD). Per-worker overlay/synth/run roots (concurrent collectors in one dir break
# collect.sh's before/after diff). The finished LeRobot 2.1 dataset + manifests are shipped to /aoss as closed tars.
set -u
task=$1; prof=$2; n=$3; tag=${4:-batch}
R=/r; D=/shared/robosyn/eval5090; E=$D/expert_retreat; W=${POD:-$(hostname | cut -c1-12)}-g${GPU:-0}; stamp=$(date -u +%Y%m%dT%H%M%SZ)
log(){ echo "$(date '+%F %T') [$W] $*"; }
AC=$R/upstream/configs/handle_basket/action_config.json
cmp -s $E/action_config.retreat.json $AC || { [ -f $AC.pre_retreat ] || cp $AC $AC.pre_retreat; cp -f $E/action_config.retreat.json $AC; log "retreat expert installed ($(sha256sum $AC | cut -c1-12))"; }
# 2026-11-03: per-task profiles. If $D/profiles_v2/<task>/<profile>/gym_config.json exists (finals sim-data v2, see
# profiles_v2/README.md) that whole profile dir is installed; otherwise the handle_basket retreat profile as before.
PV=$D/profiles_v2/$task/$prof
if [ -f $PV/gym_config.json ]; then
  mkdir -p $R/config/randomization/$task/$prof && cp -f $PV/* $R/config/randomization/$task/$prof/ && log "profile $task/$prof from $PV ($(sha256sum $PV/gym_config.json | cut -c1-12))"
else
  mkdir -p $R/config/randomization/$task/$prof && cp -f $E/gym_config.json $R/config/randomization/$task/$prof/gym_config.json && cp -f $E/manifest.json $R/config/randomization/$task/$prof/manifest.json
fi
# drawer_open_place's organizers' config uses set_articulation_joint_positions (RoboSynChallenge 77ce57bd), which the pods'
# ecbf88a tree lacks -> append the verbatim upstream function once (profiles_v2/_backport/).
EV=$R/upstream/robosynchallenge/managers/events.py
if grep -q set_articulation_joint_positions $R/config/randomization/$task/$prof/gym_config.json 2>/dev/null && ! grep -q '^def set_articulation_joint_positions' $EV; then
  cat $D/profiles_v2/_backport/set_articulation_joint_positions.py >> $EV && log "backported set_articulation_joint_positions into $EV"
fi
cd $R; [ -f $R/data/nvidia-userspace/env.sh ] && source $R/data/nvidia-userspace/env.sh
export LD_LIBRARY_PATH=$R/.conda/robosyn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ROBOSYN_OVERLAY_ROOT=$R/data/ov/$W ROBOSYN_SYNTH_ROOT=$R/data/sw/$W/$stamp ROBOSYN_RUN_ROOT=$R/runs_collect/$W/$stamp
export ROBOSYN_SHARED_NODE=1 ROBOSYN_ALLOW_BUSY_GPU=1 ROBOSYN_COLLECT_RUN_ID=${tag}_${W}_${stamp}
mkdir -p $ROBOSYN_OVERLAY_ROOT $ROBOSYN_SYNTH_ROOT $ROBOSYN_RUN_ROOT
log "collect $task/$prof x$n on GPU ${GPU:-0}"
ROBOSYN_COLLECT_GPU=${GPU:-0} bash scripts/collect.sh $task $prof 2_1 --max_episodes $n --headless; rc=$?
log "collect rc=$rc; datasets: $(find $ROBOSYN_SYNTH_ROOT -maxdepth 3 -mindepth 3 -type d 2>/dev/null | tr '\n' ' ')"
OUT=/shared/robosyn/synth_5090/$task/$prof; mkdir -p $OUT
tar -C $ROBOSYN_SYNTH_ROOT -cf $OUT/${ROBOSYN_COLLECT_RUN_ID}.tar.part . && mv -f $OUT/${ROBOSYN_COLLECT_RUN_ID}.tar.part $OUT/${ROBOSYN_COLLECT_RUN_ID}.tar
tar -C $ROBOSYN_RUN_ROOT -cf $OUT/${ROBOSYN_COLLECT_RUN_ID}.manifests.tar.part . && mv -f $OUT/${ROBOSYN_COLLECT_RUN_ID}.manifests.tar.part $OUT/${ROBOSYN_COLLECT_RUN_ID}.manifests.tar
log "shipped $(stat -c %s $OUT/${ROBOSYN_COLLECT_RUN_ID}.tar) bytes -> $OUT/${ROBOSYN_COLLECT_RUN_ID}.tar"
[ $rc = 0 ] && rm -rf $ROBOSYN_SYNTH_ROOT
exit $rc
