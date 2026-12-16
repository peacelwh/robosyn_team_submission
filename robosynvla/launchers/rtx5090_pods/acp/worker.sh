#!/bin/bash
# worker.sh — generic RTX 5090 ACP/CCI pod worker. Bootstraps the evaluation stack from /aoss (idempotent), unpacks the
# official-seed replay package, then claims jobs from /shared/robosyn/eval5090/jobs/*.job (one job per GPU at a time,
# two GPUs) until no job has been available for IDLE_MIN minutes (default 120). A job is a bash snippet; it may use
# $GPU, $JOBS, $POD. Claims are verified by token read-back (geesefs has no atomic mkdir across nodes).
set -u
D=/shared/robosyn/eval5090; J=$D/jobs; A=$D/acp; POD=$(hostname | cut -c1-12); IDLE_MIN=${IDLE_MIN:-120}
log(){ echo "$(date '+%F %T') [$POD] $*"; }
mkdir -p $J/claims $J/done $J/logs $J/hb
( while true; do date -u +%FT%TZ > $J/hb/$POD.tmp && mv -f $J/hb/$POD.tmp $J/hb/$POD; sleep 600; done ) & HB=$!
log "bootstrap"; bash $D/bootstrap_5090.sh > $D/bootstrap_${POD}_$(date +%H%M).log 2>&1
L=$(ls -t $D/bootstrap_${POD}_*.log | head -1); grep -q BOOTSTRAP_DONE "$L" && grep -q 'renderer smoke rc=0' "$L" || { log "BOOTSTRAP_FAILED: $(tail -2 $L | tr '\n' ' ')"; kill $HB; exit 1; }
B=/r/official_replay
if [ ! -d $B/RSC ]; then mkdir -p $B && tar -xzf $D/official_replay_pod.tgz -C $B; fi
mkdir -p $B/seeds && cp -f $D/official_replay_seeds/*_official_seeds.json $B/seeds/ && cp -f $D/official_replay_seeds/run_official_seeds_pod.sh $B/
log "ready; polling $J"
claim(){ local n=$1 me="$POD-g${2:-0}" c w
  # geesefs has no atomic create/rename across nodes and shows another node's file only after it is closed:
  # every contender writes its own candidate file, waits, and the lexicographically first candidate wins.
  [ -e $J/done/$n ] && return 1; [ -e $J/claims/$n.owner ] && return 1
  echo "$me $(date -u +%FT%TZ)" > $J/claims/$n.cand.$me; sleep 15
  w=$(ls $J/claims/ 2>/dev/null | grep -F "$n.cand." | sort | head -1)
  if [ "$w" = "$n.cand.$me" ] && [ ! -e $J/claims/$n.owner ]; then echo "$me" > $J/claims/$n.owner; return 0; fi
  return 1; }
loop(){ local GPU=$1 idle=0 f n; export GPU JOBS=$J POD
  while true; do n=""
    if [ -n "${STOP_CLAIM_AT:-}" ] && [ $(date +%s) -gt $STOP_CLAIM_AT ]; then log "GPU$GPU: past STOP_CLAIM_AT, no new jobs"; return; fi
    for f in $(ls $J/*.job 2>/dev/null | sort); do local c=$(basename $f .job); claim $c $GPU && { n=$c; break; }; done
    if [ -z "$n" ]; then idle=$((idle+1)); [ $idle -ge $IDLE_MIN ] && { log "GPU$GPU: idle $IDLE_MIN min, stop"; return; }; sleep 60; continue; fi
    idle=0; log "GPU$GPU: run $n"; t0=$(date +%s); bash $J/$n.job > $J/logs/$n.$POD.log 2>&1; rc=$?
    echo "rc=$rc pod=$POD gpu=$GPU secs=$(( $(date +%s)-t0 )) end=$(date -u +%FT%TZ)" > $J/done/$n.tmp && mv -f $J/done/$n.tmp $J/done/$n; log "GPU$GPU: done $n rc=$rc"
  done; }
NG=$(nvidia-smi -L 2>/dev/null | wc -l); NG=${MAX_GPUS:-$NG}; [ "$NG" -ge 1 ] || NG=1; log "starting $NG GPU loops ($(nproc) cpus visible)"
PIDS=""; for g in $(seq 0 $((NG-1))); do loop $g & PIDS="$PIDS $!"; sleep 45; done; wait $PIDS; kill $HB 2>/dev/null; log "worker exit"
