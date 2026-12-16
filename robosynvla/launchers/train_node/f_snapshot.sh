#!/bin/bash
# 87-1: when the given E runs have finished, stage the widened-range batches pushed so far and build
# synth/all10_sim_plus3_<tag> = official all10 + collected_rw (1080 demos, official ranges) + collected_wide.
# Writes logs_f_<tag>.ok (dataset repo id, episode counts, ×2 weight string for the *_wide sources).
#   bash logs_f_snapshot.sh <tag> <e_log> [<e_log> ...]
cd /workspace/RoboSynVLA
TAG=$1; shift
for log in "$@"; do until grep -aq STAGE_C_DONE "$log"; do sleep 120; done; done
echo "=== $(date '+%F %T') E runs done; building snapshot $TAG"
bash scripts/stage_wide_batches.sh
NAME=all10_sim_plus3_$TAG
bash scripts/build_plus_dataset.sh "$NAME" data/lerobot_dataset/collected_rw data/lerobot_dataset/collected_wide || { echo "SNAPSHOT_FAILED $TAG"; touch logs_f_$TAG.failed; exit 1; }
W=$(python3 - "data/lerobot_dataset/synth/$NAME/robosyn_merge_provenance.jsonl" <<'PY'
import json, sys, collections
eps = collections.Counter()
for line in open(sys.argv[1]):
    name = json.loads(line)["source"].rsplit("/", 1)[1]
    eps[name.split("_Sim_", 1)[1]] += 1
print(",".join(f"{k}=3" if k.endswith("_widepos") else f"{k}=2" for k in sorted(eps) if k.endswith(("_wide", "_widepos"))))
print(" ".join(f"{k}:{v}" for k, v in sorted(eps.items()) if k.endswith(("_wide", "_widepos"))), file=sys.stderr)
PY
)
P=$(tr "," "\n" <<< "$W" | grep "_widepos=" | sed "s/=3$/=2/" | paste -sd, -)   # pose-range batches x2 only
{ echo "REPO=synth/$NAME"; echo "WIDE_WEIGHTS=$W"; echo "POS_WEIGHTS=$P"; } > logs_f_$TAG.ok
echo "SNAPSHOT_READY $TAG synth/$NAME weights=$W $(date '+%F %T')"
