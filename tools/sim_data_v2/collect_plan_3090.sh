#!/usr/bin/env bash
# collect_plan_3090.sh — unattended finals-v2 collection on the 3090 (2026-11-03).
# Every 2 min: for each GPU in $GPUS without a running collect_v2_3090.sh, start ONE batch of the task that is
# furthest below its target (targets file: "<task> <episodes> [batch size, default 100]" per line, edit any time; a task
# with target 0 is skipped).  Done = episodes in /workspace/robosyn_synth_v2/collected_fv2/<task>__*/cobotmagic_Sim_*/
# meta/info.json; a running batch counts as its batch size (11-03: per-task batch size, so slow tasks land in pieces).  At most MAXC collectors at once (the 3090 CPU is the bottleneck; other sessions evaluate here too).
# Stop: touch /workspace/robosyn_synth_v2/STOP_PLAN (running batches finish; STOP stops collect_v2_3090.sh loops).
O=/workspace/robosyn_synth_v2; V=/workspace/official_replay/simv2; T=$O/targets.txt
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}; MAXC=${MAXC:-7}
log(){ echo "$(date '+%F %T') $*" >> $O/logs/collect_plan.log; }
done_eps(){ python3 - "$O" <<'PY'
import glob, json, sys, os, collections
c = collections.Counter()
for f in glob.glob(f"{sys.argv[1]}/collected_fv2/*/cobotmagic_Sim_*/meta/info.json"):
    task = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f)))).split("__")[0]
    c[task] += json.load(open(f))["total_episodes"]
for k, v in c.items(): print(k, v)
PY
}
log "start GPUS=[$GPUS] MAXC=$MAXC"
while [ ! -e $O/STOP_PLAN ]; do
  declare -A have=() run=(); busy=""
  while read t n; do have[$t]=$n; done < <(done_eps)
  while read -r line; do
    g=$(echo "$line" | awk '{print $3}'); t=$(echo "$line" | awk '{print $4}')
    n=$(echo "$line" | awk '{print $6}'); busy="$busy $g"; run[$t]=$(( ${run[$t]:-0} + ${n:-100} ))
  done < <(pgrep -u "$USER" -af "^bash collect_v2_3090.sh " | sed 's/^[0-9]* //' | awk '{print $1, $2, $3, $4, $5, $6}' | sort -u)
  nrun=$(echo $busy | wc -w)
  for g in $GPUS; do
    [ $nrun -ge $MAXC ] && break
    echo " $busy " | grep -q " $g " && continue
    best=""; bestgap=0; bestn=100
    while read t tgt bn; do
      [ -z "$t" ] || [ "${t:0:1}" = "#" ] || [ "$tgt" -le 0 ] && continue
      gap=$(( tgt - ${have[$t]:-0} - ${run[$t]:-0} ))
      [ $gap -gt $bestgap ] && { best=$t; bestgap=$gap; bestn=${bn:-100}; }
    done < $T
    [ -z "$best" ] && break
    (cd $V && nohup setsid bash collect_v2_3090.sh $g $best 1 $bestn > /dev/null 2>&1 < /dev/null &)
    log "GPU$g <- $best x$bestn (have ${have[$best]:-0}, running ${run[$best]:-0}, gap $bestgap)"
    run[$best]=$(( ${run[$best]:-0} + bestn )); busy="$busy $g"; nrun=$((nrun + 1)); sleep 3
  done
  left=0; while read t tgt bn; do [ -z "$t" ] || [ "${t:0:1}" = "#" ] && continue; [ $(( tgt - ${have[$t]:-0} )) -gt 0 ] && left=1; done < $T
  [ $left = 0 ] && [ $nrun = 0 ] && { log "all targets met"; break; }
  unset have run
  sleep 120
done
log "exit"
