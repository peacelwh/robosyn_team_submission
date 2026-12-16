#!/bin/bash
# 129 CCI: if the 162 pod dies before the 87 -> /aoss staging is complete (its pull.log stops growing for > 20 min
# without PULL_DONE), resume pull_87.sh here (finished tars are skipped; a dangling .part is discarded by the job).
L=/shared/robosyn/stage/pull.log
last=$(stat -c %Y $L 2>/dev/null || echo 0)
while true; do
    grep -q PULL_DONE $L 2>/dev/null && { echo "$(date "+%F %T") staging finished elsewhere"; exit 0; }
    now=$(stat -c %Y $L 2>/dev/null || echo 0); [ "$now" != "$last" ] && { last=$now; still=0; } || still=$(( ${still:-0} + 1 ))
    (( still >= 4 )) && break        # 4 x 5 min without a new log line
    sleep 300
done
echo "$(date "+%F %T") 162 log stale for 20 min; resuming staging on $(hostname)"; ls /shared/robosyn/stage/*.part 2>/dev/null
bash /shared/robosyn/stage/pull_87.sh >> $L 2>&1
