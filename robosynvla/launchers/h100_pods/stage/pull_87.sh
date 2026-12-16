#!/bin/bash
# 162 CCI: stage RoboSynVLA training material from 87-1 into persistent /shared/robosyn/stage as tar files, one per
# piece (resumable: finished pieces are skipped), two streams over the pre-opened agent-forwarded ControlMasters
# /tmp/cm87_a and /tmp/cm87_b (87's egress is capped at ~25 MB/s in total; the CCI has no rsync).
#   setsid nohup bash /shared/robosyn/stage/pull_87.sh >> /shared/robosyn/stage/pull.log 2>&1 &
set -u
S=/shared/robosyn/stage; R=/workspace/RoboSynVLA; SD=$R/data/lerobot_dataset/synth/all10_sim_plus3_D
CK=$R/runs/pi05/checkpoints/pi05_base_robosynchallenge_full
mkdir -p $S; cd $S
E() { ssh -o ControlPath=/tmp/cm87_$1 -o ControlMaster=no -o BatchMode=yes -p 22 root@train-node "$2"; }
job() {  # <master a|b> <name> <remote cwd> "<paths>" ["<extra tar flags>"]
    local cm=$1 name=$2 cwd=$3 paths=$4 flags=${5:-} t0=$(date +%s)
    [ -f $name.tar ] && return 0
    local bytes; bytes=$(E $cm "cd $cwd && du -sbc $paths | tail -1 | cut -f1" 2>/dev/null | tail -1)
    E $cm "cd $cwd && tar $flags --ignore-failed-read -cf - $paths" > $name.tar.part
    local got; got=$(stat -c %s $name.tar.part 2>/dev/null || echo 0)
    if [ "$got" -gt 0 ] && [ "$got" -ge $(( ${bytes:-0} * 98 / 100 )) ]; then
        mv $name.tar.part $name.tar; echo "$(date '+%F %T') OK $name tar=$got src=$bytes $(( $(date +%s)-t0 ))s"
    else echo "$(date '+%F %T') FAIL $name tar=$got src=$bytes"; rm -f $name.tar.part; fi
}
CODE_EXCL="--exclude=upstream/policy/act --exclude=upstream/policy/dp --exclude=upstream/policy/pi0 --exclude=upstream/policy/pi05/.venv --exclude=upstream/policy/pi05/wandb --exclude=upstream/lerobot_dataset --exclude=__pycache__"
chunks=$(E a "ls $SD/videos")
workerA() {
    job a code "$R" "scripts config compat EmbodiChain upstream submission docs/RUNBOOK_2026-09.md Makefile VERSION_LOCK.json README.md *.py data/splits runs/pi05/assets data/cache/openpi/big_vision data/cache/jax data/tools" "$CODE_EXCL"
    job a real "$R/data/lerobot_dataset/synth" "all10_real_joint14legacy"
    job a env "$R" ".conda/robosyn upstream/policy/pi05/.venv"
    job a simD_meta_data "$SD" "meta data robosyn_merge.json robosyn_merge_provenance.jsonl"
    local i=0; for c in $chunks; do [ $((i % 2)) = 0 ] && job a simD_videos_$c "$SD" "videos/$c"; i=$((i+1)); done
}
workerB() {
    local i=0; for c in $chunks; do [ $((i % 2)) = 1 ] && job b simD_videos_$c "$SD" "videos/$c"; i=$((i+1)); done
    job b f7_39998 "$CK" "all10_sim_f7/39998"
}
echo "$(date '+%F %T') START chunks=$(echo $chunks | wc -w)"
workerA & workerB & wait
echo "$(date '+%F %T') PULL_DONE $(ls $S/*.tar 2>/dev/null | wc -l) tars, $(du -sh $S | cut -f1)"
