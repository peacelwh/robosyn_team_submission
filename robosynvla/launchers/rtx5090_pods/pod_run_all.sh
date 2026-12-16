#!/bin/bash
# pod_run_all.sh "<tasks for GPU0, comma-separated>" "<tasks for GPU1>": waits for this pod's bootstrap, unpacks the
# official-seed replay package to /r/official_replay, then runs the two task queues (one evaluator per GPU).
set -u
D=/shared/robosyn/eval5090; H=$(hostname | cut -c1-12); B=/r/official_replay
log(){ echo "$(date '+%F %T') $*"; }
n=0; L=$(ls -t $D/bootstrap_${H}_*.log 2>/dev/null | head -1)
until [ -n "$L" ] && grep -q BOOTSTRAP_DONE "$L"; do sleep 20; n=$((n+1)); [ $n -gt 150 ] && { log "bootstrap timeout"; exit 9; }; L=$(ls -t $D/bootstrap_${H}_*.log 2>/dev/null | head -1); done
grep -q 'renderer smoke rc=0' "$L" || { log "renderer smoke failed, not launching"; tail -3 "$L"; exit 8; }
log "bootstrap ok ($L)"
if [ ! -d $B/RSC ]; then mkdir -p $B && tar -xzf $D/official_replay_pod.tgz -C $B && log "package unpacked to $B"; fi
mkdir -p $B/seeds && cp $D/official_replay_seeds/*_official_seeds.json $B/seeds/ && cp $D/official_replay_seeds/run_official_seeds_pod.sh $B/
queue(){ local gpu=$1; shift; for t in "$@"; do log "GPU$gpu start $t"; bash $B/run_official_seeds_pod.sh $t $gpu T$gpu; log "GPU$gpu done $t: $(tail -1 $D/official_seeds/$H/${t}_T$gpu/info 2>/dev/null) $(grep -a -oE '\[ *100/100\] success rate: [0-9]+/100' $D/official_seeds/$H/${t}_T$gpu/eval.log 2>/dev/null | tail -1)"; done; }
IFS=, read -ra Q0 <<< "$1"; IFS=, read -ra Q1 <<< "$2"
queue 0 "${Q0[@]}" > $D/official_seeds/queue_${H}_gpu0.log 2>&1 &
sleep 30
queue 1 "${Q1[@]}" > $D/official_seeds/queue_${H}_gpu1.log 2>&1 &
wait; log ALL_QUEUES_DONE
