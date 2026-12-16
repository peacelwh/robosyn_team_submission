#!/bin/bash
# ship_aoss_to_87.sh <task> <profile> — run on a CCI pod (162/129) with an open ControlMaster /tmp/cm87_a to 87-1.
# Streams every closed /shared/robosyn/synth_5090/<task>/<profile>/*.tar (not .part, not smoke_*) that 87 does not have yet
# to 87-1:/workspace/RoboSynVLA/data/lerobot_dataset/incoming_5090/<task>/<profile>/, verifies the size, marks .ok.
set -u
task=$1; prof=$2; SRC=/shared/robosyn/synth_5090/$task/$prof; DST=/workspace/RoboSynVLA/data/lerobot_dataset/incoming_5090/$task/$prof
S87="ssh -o ControlPath=/tmp/cm87_a -p 22 root@train-node"
$S87 "mkdir -p $DST"
for f in $SRC/*.tar; do
  n=$(basename $f); case $n in smoke_*) continue;; esac
  sz=$(stat -c %s $f)
  have=$($S87 "[ -f $DST/$n.ok ] && stat -c %s $DST/$n 2>/dev/null")
  [ "$have" = "$sz" ] && { echo "skip $n"; continue; }
  t0=$(date +%s)
  cat $f | $S87 "cat > $DST/$n.part && mv -f $DST/$n.part $DST/$n"
  got=$($S87 "stat -c %s $DST/$n")
  if [ "$got" = "$sz" ]; then $S87 "touch $DST/$n.ok"; echo "ok $n $sz bytes in $(( $(date +%s) - t0 )) s"; else echo "SIZE MISMATCH $n $sz vs $got"; fi
done
echo "SHIP_DONE $task/$prof"
