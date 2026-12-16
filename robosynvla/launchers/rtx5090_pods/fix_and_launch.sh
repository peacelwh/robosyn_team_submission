#!/bin/bash
# fix_and_launch.sh "<gpu0 tasks>" "<gpu1 tasks>": install the missing resource zip, re-run the renderer smoke on GPU 1,
# mark the bootstrap log, then start pod_run_all.sh
D=/shared/robosyn/eval5090; H=$(hostname | cut -c1-12); R=/r
log(){ echo "$(date '+%F %T') [$H] $*"; }
Z=$R/data/cache/embodichain_data/download/SimResources; X=$R/data/cache/embodichain_data/extract/SimResources; mkdir -p $Z $X
cp -f $D/embodisim_resources.zip $Z/ && python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $Z/embodisim_resources.zip $X && log "zip + extract installed ($(find $X -type f | wc -l) files)"
cd /r && bash scripts/renderer_smoke.sh click_bell clear 1 > $D/renderer_smoke_${H}_fix.log 2>&1; rc=$?; log "renderer smoke rc=$rc"
[ $rc = 0 ] || { tail -n 4 $D/renderer_smoke_${H}_fix.log; exit 1; }
L=$(ls -t $D/bootstrap_${H}_*.log | head -1); echo "$(date '+%F %T') renderer smoke rc=0 (re-run after installing embodisim_resources.zip)" >> $L
exec bash $D/pod_run_all.sh "$1" "$2"
