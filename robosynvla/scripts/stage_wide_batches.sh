#!/usr/bin/env bash
# Training node: expose widened-range collection batches (data/synth_wide/<task>/<profile>/
# [<SRC>_]cobotmagic_Sim_<task>_NNN, LeRobot v2.1, pushed from the evaluation nodes; a finished push
# leaves .pushed_ok) under one staging root as <task>__<profile>__[<SRC>_]<NNN>/cobotmagic_Sim_<task>_wide,
# the layout build_plus_dataset.sh
# reads (hard-linked copies, so the source name keeps its _wide suffix after the merge resolves
# paths; no data is duplicated).  Incomplete batches (still being written or copied) are skipped.
# Idempotent.
#   bash scripts/stage_wide_batches.sh [src=data/synth_wide] [dst=data/lerobot_dataset/collected_wide]
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:-data/synth_wide}"; DST="${2:-data/lerobot_dataset/collected_wide}"
mkdir -p "$DST"
n=0; eps=0
for d in "$SRC"/*/*/*cobotmagic_[Ss]im_*_[0-9][0-9][0-9]; do   # the collector sometimes writes "sim" in lower case
    [[ -d "$d" && -f "$d/meta/info.json" && -f "$d/meta/episodes.jsonl" ]] || continue
    [[ -e "$d/.pushed_ok" || -e "$d.pushed_ok" ]] || { echo "skip (push not finished) $d"; continue; }
    t=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1] + '/meta/info.json'))['total_episodes'])" "$d")
    e=$(( $(wc -l < "$d/meta/episodes.jsonl") )); p=$(( $(find "$d/data" -name '*.parquet' | wc -l) )); v=$(( $(find "$d/videos" -name '*.mp4' | wc -l) ))
    [[ "$t" == "$e" && "$t" == "$p" && $((t * 3)) == "$v" ]] || { echo "skip incomplete $d"; continue; }
    prof=$(basename "$(dirname "$d")"); task=$(basename "$(dirname "$(dirname "$d")")"); num=${d##*_}
    base=$(basename "$d"); src=$(sed -E "s/cobotmagic_[Ss]im_.*//" <<< "$base")   # "5090_" / "3090_" / ""
    suffix=wide; [[ "$prof" == rs_p15 ]] && suffix=widepos   # pose ranges x1.5: weighted separately
    out="$DST/${task}__${prof}__${src}${num}/cobotmagic_Sim_${task}_${suffix}"
    if [[ ! -d "$out" ]]; then
        mkdir -p "$(dirname "$out")"
        cp -al "$d" "$out.tmp" && mv "$out.tmp" "$out"
    fi
    n=$((n + 1)); eps=$((eps + t))
done
echo "staged $n complete batches ($eps episodes) under $DST"
ls "$DST" | sed 's/__.*//' | sort | uniq -c
