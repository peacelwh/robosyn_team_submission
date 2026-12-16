#!/bin/bash
# 87-1 (CPU only): mixed norm stats for the time-compressed real data (ROBOSYN_REAL_TIME_SCALE=2), ratios 0.5 / 0.75,
# exactly as train.sh would compute them; then validate each asset the way train.sh does.
cd /workspace/RoboSynVLA; source scripts/common.sh
PY=upstream/policy/pi05/.venv/bin/python; A=runs/pi05/assets/pi05_base_robosynchallenge_full; SPLIT=data/splits/all10/real_seed1000.json
for r in 0.5 0.75; do
    id="synth/all10_sim_plus3_D__mix_real${r/./p}_train_seed1000_ts2"
    [ -f "$A/$id/norm_stats.json" ] && { echo "exists $id"; continue; }
    t0=$(date +%s)
    $PY scripts/openpi_mixed_norm_stats.py --policy-root upstream/policy/pi05 --config-name pi05_base_robosynchallenge_full \
        --sim-repo-id synth/all10_sim_plus3_D --sim-dir data/lerobot_dataset/synth/all10_sim_plus3_D \
        --real-repo-id synth/all10_real_joint14legacy --real-dir data/lerobot_dataset/synth/all10_real_joint14legacy \
        --real-split $SPLIT --split train --real-ratio $r --asset-id "$id" --assets-base-dir $A --seed 1000 --real-time-scale 2 \
        > logs_norm_ts2_${r/./p}.log 2>&1 && echo "NORM_OK $id $(( $(date +%s)-t0 ))s" || echo "NORM_FAIL $id (see logs_norm_ts2_${r/./p}.log)"
    $PY scripts/validate_norm_asset.py --norm-file "$A/$id/norm_stats.json" --data-domain mixed --split-manifest $SPLIT --split train --real-ratio $r --real-time-scale 2 2>&1 | tail -1
    $PY scripts/validate_norm_asset.py --norm-file "$A/$id/norm_stats.json" --data-domain mixed --split-manifest $SPLIT --split train --real-ratio $r 2>&1 | tail -1 | sed "s/^/(expect rejection at scale 1) /"
done
echo NORM_TS2_DONE
