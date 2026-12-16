#!/bin/bash
# stage_exports_from_87.sh <job-prefix> <export> [<export> ...]   — run on a CCI pod from an `ssh -A` session.
# Copies 87-1 exports (/workspace/RoboSynVLA/exports/<export>) to /shared/robosyn/exports/<export> (.part + mv + .READY)
# and queues official-seed evaluations (TASKS env, default all ten) at the head of the shared job queue (<job-prefix>NN_<tag>_<task>.job).
set -u
pfx=$1; shift; X=/shared/robosyn/exports; J=/shared/robosyn/eval5090/jobs
H87="ssh -o ControlPath=/tmp/cm87_a -o BatchMode=yes -p 22 root@train-node"
ssh -O check -o ControlPath=/tmp/cm87_a -p 22 root@train-node 2>/dev/null || ssh -fN -o ControlMaster=yes -o ControlPath=/tmp/cm87_a -o ControlPersist=6h -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p 22 root@train-node || { echo "NO_87_CONNECTION (needs the Mac agent: ssh -A)"; exit 3; }
i=1
for e in "$@"; do
  if [ ! -f $X/$e.READY ]; then
    $H87 "test -f /workspace/RoboSynVLA/exports/$e.READY" || { echo "SKIP $e: not exported on 87 yet"; continue; }
    t0=$(date +%s); rm -rf $X/$e.part; mkdir -p $X/$e.part
    $H87 "tar -C /workspace/RoboSynVLA/exports/$e -cf - ." | tar -C $X/$e.part -xf - && mv $X/$e.part $X/$e && touch $X/$e.READY \
      && echo "STAGED $e in $(( $(date +%s)-t0 )) s" || { echo "COPY_FAILED $e"; continue; }
  fi
  tag=$(echo ${e#pi05_all10_} | sed 's/_bf16$//; s/^c2L_//')
  for t in ${TASKS:-drawer_open_place mixer_operating manipulate_pipette handle_basket items_handover item_assembly water_pouring table_rearrangement click_bell sample_loading}; do
    printf 'EXPORT=%s bash /r/official_replay/run_official_seeds_pod.sh %s $GPU T$GPU\n' "$e" "$t" > $J/${pfx}$(printf '%02d' $i)_${tag}_$t.job; i=$((i+1))
  done
  echo "QUEUED evals for $e: ${TASKS:-all ten tasks}"
done
