#!/bin/bash
# 87-1: build snapshot C after the widened-range backlog from the RTX 5090/ACP nodes has been pushed
# (the pushing session creates data/synth_wide/.backlog_done), or at the deadline, whichever is first.
#   bash logs_f_gate_c.sh <deadline "YYYY-mm-dd HH:MM">
cd /workspace/RoboSynVLA
DEADLINE=$(date -d "$1" +%s)
until [[ -e data/synth_wide/.backlog_done ]] || (( $(date +%s) >= DEADLINE )); do sleep 120; done
[[ -e data/synth_wide/.backlog_done ]] && echo "=== $(date '+%F %T') backlog push finished" || echo "=== $(date '+%F %T') deadline reached before the backlog push finished"
exec bash logs_f_snapshot.sh C
