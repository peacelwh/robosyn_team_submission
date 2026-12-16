#!/bin/bash
# 5090 CCI/ACP pod: score every export that appears in /shared/robosyn/exports (with a .READY marker) using the offline
# real-val metric, newest first, until the queue has been empty for WAIT_HOURS (default 30).  Results and logs in
# /shared/robosyn/acp/real_val/.  Safe to run on several pods at once (mkdir claims).
#   [WAIT_HOURS=6] [GPUS="0 1"] [ONLY=mixc2L] [TIME_SCALE=2] bash /shared/robosyn/acp/rv_watch.sh
set -u
A=/shared/robosyn; TS=${TIME_SCALE:-1}; OUT=$A/acp/real_val$([ "$TS" = 1 ] || echo _ts${TS//./p}); CL=$OUT/claims; mkdir -p $OUT $CL; WAIT_HOURS=${WAIT_HOURS:-30}; GPUS=${GPUS:-0 1}
L=$A/acp/logs/rv_watch_$(hostname)_$(date +%m%d%H%M).log; exec > >(tee -a $L) 2>&1
idle_since=$(date +%s)
while true; do
    todo=""
    for r in $(ls -t $A/exports/*.READY 2>/dev/null); do
        n=$(basename $r .READY); [ -n "${ONLY:-}" ] && [[ $n != *$ONLY* ]] && continue
        grep -q '"ALL"' $OUT/$n.json 2>/dev/null && continue
        [ -d $CL/$n ] && [ $(( $(date +%s) - $(stat -c %Y $CL/$n) )) -lt 7200 ] && continue   # claimed < 2 h ago
        todo="$todo $n"
    done
    if [ -z "$todo" ]; then
        (( $(date +%s) - idle_since > WAIT_HOURS * 3600 )) && { echo "$(date '+%F %T') idle for $WAIT_HOURS h, exiting"; break; }
        sleep 300; continue
    fi
    batch=""; k=0
    for n in $todo; do mkdir $CL/$n 2>/dev/null || continue; echo "$(hostname) $(date '+%F %T')" > $CL/$n/owner; batch="$batch $n"; k=$((k+1)); [ $k -ge $(echo $GPUS | wc -w) ] && break; done
    [ -z "$batch" ] && { sleep 60; continue; }
    echo "$(date '+%F %T') scoring:$batch"
    GPUS="$GPUS" TIME_SCALE=$TS bash $A/acp/rv_aoss.sh $batch
    for n in $batch; do grep -q '"ALL"' $OUT/$n.json 2>/dev/null || rmdir $CL/$n 2>/dev/null; done   # release failed claims
    idle_since=$(date +%s)
done
echo RV_WATCH_DONE
