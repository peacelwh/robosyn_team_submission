#!/usr/bin/env bash
# Push finished wide-range expert batches to 87 (shared /data):
#   /workspace/RoboSynVLA/data/synth_wide/<task>/<profile>/<SRC>_<dataset_name>   (v2.1)
# A batch is finished when its "<name>_v3.0" sibling exists (conversion done) and it is >2 min old.
#   bash push_wide_batches.sh <SRC tag> <synth root>      (needs the Mac's forwarded agent to reach 87)
SRC=$1; ROOT=$2; DST=/workspace/RoboSynVLA/data/synth_wide
CM="-o ControlMaster=auto -o ControlPath=/tmp/cm87push -o ControlPersist=600 -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p 22"
H=root@train-node
n=0
for d in "$ROOT"/*/rs_*/cobotmagic_*; do
    [[ -d $d && $d != *_v3.0 && -d ${d}_v3.0 ]] || continue
    [[ -n "$(find "$d" -maxdepth 0 -mmin +2)" ]] || continue
    prof=$(basename "$(dirname "$d")"); task=$(basename "$(dirname "$(dirname "$d")")")
    tgt=$DST/$task/$prof/${SRC}_$(basename "$d")
    ssh $CM $H "test -f $tgt/.pushed_ok" && continue
    ssh $CM $H "mkdir -p $tgt" && rsync -a --partial -e "ssh $CM" "$d/" "$H:$tgt/" && ssh $CM $H "touch $tgt/.pushed_ok" && n=$((n+1))
done
echo "pushed $n new batches from $SRC"
ssh $CM $H "cd $DST 2>/dev/null && for p in */rs_*; do e=0; for f in \$p/*/meta/info.json; do [ -f \$f ] && e=\$((e + \$(python3 -c \"import json,sys;print(json.load(open(sys.argv[1]))['total_episodes'])\" \$f))); done; echo \"\$p \$e\"; done" 2>/dev/null
