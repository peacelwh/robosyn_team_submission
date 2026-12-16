#!/bin/bash
# 87-1: build snapshot B only when E5/E6 are done, snapshot A is finished, and either enough widened-range
# demos have been pushed (>= MIN episodes with .pushed_ok) or the deadline has passed.
#   bash logs_f_gate_b.sh <min_episodes> <deadline "YYYY-mm-dd HH:MM">
cd /workspace/RoboSynVLA
MIN=$1; DEADLINE=$(date -d "$2" +%s)
until [ -e logs_f_A.ok -o -e logs_f_A.failed ]; do sleep 60; done
count() { python3 - <<'PY'
import glob, json, os
n = 0
for d in glob.glob("data/synth_wide/*/*/*"):
    if (os.path.exists(os.path.join(d, ".pushed_ok")) or os.path.exists(d + ".pushed_ok")) and os.path.isfile(os.path.join(d, "meta/info.json")):
        n += json.load(open(os.path.join(d, "meta/info.json")))["total_episodes"]
print(n)
PY
}
while true; do
    n=$(count)
    if (( n >= MIN )); then echo "=== $(date '+%F %T') wide episodes $n >= $MIN"; break; fi
    if (( $(date +%s) >= DEADLINE )); then echo "=== $(date '+%F %T') deadline reached with $n wide episodes"; break; fi
    sleep 300
done
exec bash logs_f_snapshot.sh B logs_train_e5.log logs_train_e6.log
