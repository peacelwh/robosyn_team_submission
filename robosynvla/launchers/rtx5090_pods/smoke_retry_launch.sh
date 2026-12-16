#!/bin/bash
# smoke_retry_launch.sh "<gpu0 tasks>" "<gpu1 tasks>": DexSim occasionally segfaults at env creation; retry the renderer
# smoke up to 3 times, mark the bootstrap log on success, then start pod_run_all.sh
D=/shared/robosyn/eval5090; H=$(hostname | cut -c1-12); log(){ echo "$(date '+%F %T') [$H] $*"; }
for a in 1 2 3; do cd /r && bash scripts/renderer_smoke.sh click_bell clear 1 > $D/renderer_smoke_${H}_retry$a.log 2>&1; rc=$?; log "smoke attempt $a rc=$rc"; [ $rc = 0 ] && break; sleep 15; done
[ "$rc" = 0 ] || { tail -n 3 $D/renderer_smoke_${H}_retry$a.log; exit 1; }
L=$(ls -t $D/bootstrap_${H}_*.log | head -1); echo "$(date '+%F %T') renderer smoke rc=0 (retry $a)" >> $L
exec bash $D/pod_run_all.sh "$1" "$2"
