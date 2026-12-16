#!/bin/bash
# 129 CCI: after the 87->/aoss staging has finished (so the two transfers do not share 87 link), stream C2L@74999
# (params + train_state, 42 GB) from /aoss to 87-1 so the A800 node can continue it too.
B=/shared/robosyn/runs/pi05/checkpoints/pi05_base_robosynchallenge_full; D=/workspace/RoboSynVLA/runs/pi05/checkpoints/pi05_base_robosynchallenge_full
E="ssh -o ControlPath=/tmp/cm87_c -o ControlMaster=no -o BatchMode=yes -p 22 root@train-node"
until grep -q PULL_DONE /shared/robosyn/stage/pull.log 2>/dev/null; do sleep 300; done
$E "test -f $D/all10_mix_c2L/74999/_CHECKPOINT_METADATA" && { echo "already on 87"; exit 0; }
t0=$(date +%s); echo "$(date "+%F %T") start"
tar -C $B/all10_mix_c2L -cf - 74999 | $E "mkdir -p $D/all10_mix_c2L && tar -C $D/all10_mix_c2L -xf -" && \
$E "cd $D/all10_mix_c2L/74999 && find . -type f | wc -l" | sed "s/^/files on 87: /" && echo "$(date "+%F %T") PUSH_C2L_DONE in $(( $(date +%s)-t0 )) s (local files: $(find $B/all10_mix_c2L/74999 -type f | wc -l))" || echo "PUSH_C2L_FAIL"
