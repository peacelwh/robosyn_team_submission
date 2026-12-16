#!/bin/bash
# Closed-loop A/B on a CCI RTX 5090 pod (2026-11-22): frozen submission e252c12 vs timeout correction 3edf870.
# Same simulator stack (bootstrap_5090.sh, /r), same checkpoint (soup4 = Bluexxx/pi05_robosyn_all10@4a3d4288 under
# /c/ckpt), same tasks, seeds and episode count, through policy/robosyn_team/eval.sh of each version.
#   bash ab_1122.sh <variant: fix|frozen> <gpu> [tasks...]      (EP, SEED env; default all ten tasks)
#   PRE=budget bash ab_1122.sh fix 0 click_bell                 (closed-loop check of the wall-clock stop, 20 s budget)
set -uo pipefail
V=$1; G=$2; shift 2
case $V in fix) PKG=/c/pkg_3edf870 ;; frozen) PKG=/c/pkg_e252c12 ;; *) echo "variant fix|frozen"; exit 1 ;; esac
TASKS=("$@"); [ ${#TASKS[@]} -gt 0 ] || TASKS=(click_bell table_rearrangement water_pouring handle_basket items_handover drawer_open_place mixer_operating item_assembly manipulate_pipette sample_loading)
EP=${EP:-5}; SEED=${SEED:-0}; PRE=${PRE:-}
U=/r/upstream; NU=/opt/robosyn_local/wenhao/RoboSynVLA/data/nvidia-userspace
O=/shared/robosyn/eval5090/fix_1122/$(hostname | cut -c1-12); L=/c/logs/ab; mkdir -p $O $L
T=/c/$V; W=$T/RoboSynChallenge
if [ ! -d $W/policy/robosyn_team ]; then
  mkdir -p $W/policy
  for x in $U/*; do b=$(basename $x); case $b in policy|eval_result|evaluation_results) ;; *) ln -sfn $x $W/$b ;; esac; done
  for x in $U/policy/*; do b=$(basename $x); [ "$b" = robosyn_team ] || ln -sfn $x $W/policy/$b; done
  cp -r $PKG/policy/robosyn_team $W/policy/robosyn_team
  ln -sfn /r/EmbodiChain $T/EmbodiChain
fi
MAN=$W/policy/robosyn_team/task_checkpoints.json
if [ "$PRE" = budget ]; then
  python3 - $MAN $L/manifest_budget20.json ${BUDGET:-20} <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for t in m["tasks"].values():
    t["usr_args"]["runtime"]["episode_seconds"] = float(sys.argv[3])
json.dump(m, open(sys.argv[2], "w"), indent=2)
PY
  MAN=$L/manifest_budget20.json
fi
. $NU/env.sh
export ROBOSYN_CHECKPOINTS_ROOT=/c/ckpt EMBODICHAIN_ROOT=/r/EmbodiChain ROBOSYN_TASK_MANIFEST=$MAN
S=$L/summary_${V}${PRE:+_$PRE}_G$G.txt
cd $W
for t in "${TASKS[@]}"; do
  f=$L/${V}${PRE:+_$PRE}_${t}.log; t0=$(date +%s)
  echo "$(date '+%F %T') start $V $t G$G EP=$EP SEED=$SEED $PRE" >> $S
  ROBOSYN_TIMING_LOG=$L/timing_${V}${PRE:+_$PRE}_${t}.jsonl \
    bash policy/robosyn_team/eval.sh "$t" random "$G" --max_episodes "$EP" --seed "$SEED" > $f 2>&1; rc=$?
  tr '\r' '\n' < $f > $f.txt
  sr=$(grep -aoiE 'success rate: [0-9]+/[0-9]+' $f.txt | tail -1)
  met=$(grep -ao 'Metrics saved to: .*' $f.txt | tail -1 | sed 's/Metrics saved to: //')
  [ -n "$met" ] && cp -f "$met" $L/metrics_${V}${PRE:+_$PRE}_${t}.json
  echo "$(date '+%F %T') $V $t G$G rc=$rc $(( $(date +%s)-t0 ))s | $sr | timing_lines=$(grep -ac '\[robosyn_team\] timing: {' $f.txt) | policy_stops=$(grep -ac 'FAILURE reported by the policy' $f.txt)" >> $S
  cp -f $f.txt $S $L/metrics_${V}${PRE:+_$PRE}_${t}.json $L/timing_${V}${PRE:+_$PRE}_${t}.jsonl $O/ 2>/dev/null
done
echo "$(date '+%F %T') AB_DONE $V G$G" >> $S; cp -f $S $O/
