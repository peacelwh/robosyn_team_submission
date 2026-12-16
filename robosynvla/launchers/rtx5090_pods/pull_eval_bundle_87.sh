#!/bin/bash
# F7 bf16 export + EmbodiChain scene assets from 87-1 -> /shared/robosyn/eval5090 as closed tar files (reusable by 129 / ACP).
D=/shared/robosyn/eval5090; SRC=/workspace/RoboSynVLA
H="ssh -o ControlPath=/tmp/cm87_a -o BatchMode=yes -o ConnectTimeout=20 -p 22 root@train-node"
log(){ echo "$(date '+%F %T') $*"; }
pull(){ [ -f $D/$1.tar ] && { log "$1.tar present"; return 0; }
  log "pull $1 start"; t0=$(date +%s)
  if $H "tar -C $2 -cf - $3" > $D/$1.tar.part; then mv $D/$1.tar.part $D/$1.tar; log "$1 done $(stat -c %s $D/$1.tar) bytes $(( $(date +%s)-t0 )) s"
  else log "$1 FAILED"; rm -f $D/$1.tar.part; return 1; fi; }
pull embodichain_data $SRC/data/cache embodichain_data
pull f7_export $SRC/exports pi05_all10_sim_f7_40000_bf16
log ALL_DONE
