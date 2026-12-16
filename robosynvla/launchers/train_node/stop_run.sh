#!/bin/bash
# 87-x: stop one stage-C/D/E/F training run (continue_training + train.sh + openpi_train + its export watcher).
#   bash logs_stop_run.sh <model>      e.g. all10_sim_f3
cd /workspace/RoboSynVLA
M=$1; m="${M: -1}"; base="${M%?}"
pids=$(pgrep -f "continue_training.sh all10_sim_seed1000 29999 ${base}[${m}] |export_when_ready.sh ${base}[${m}] |exp-name ${base}[${m}] ")
[ -z "$pids" ] && { echo "nothing running for $M"; exit 0; }
kids=""; for p in $pids; do kids="$kids $(pgrep -P $p | tr '\n' ' ')"; done
kill -TERM $pids $kids 2>/dev/null; sleep 15
for p in $pids $kids; do kill -0 $p 2>/dev/null && kill -KILL $p 2>/dev/null; done
sleep 5; pgrep -f "exp-name ${base}[${m}] " >/dev/null && echo "STILL RUNNING $M" || echo "STOPPED $M"
