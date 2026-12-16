#!/bin/bash
cd /workspace/RoboSynVLA
while [ ! -f data/tmp/SYNC_FROM_4090_DONE ]; do sleep 60; done
echo "sync marker found: $(date)"
for t in table_rearrangement water_pouring handle_basket items_handover mixer_operating item_assembly sample_loading; do
  echo "=== prepare_real_data $t ==="
  bash scripts/prepare_real_data.sh $t 2>&1 | tail -3
done
.conda/robosyn/bin/python scripts/validate_artifact_lock.py --local 2>&1 | tail -8
.conda/robosyn/bin/python scripts/build_multitask_datasets.py --name all10 --tasks all --python .conda/robosyn/bin/python
export HF_LEROBOT_HOME=/workspace/RoboSynVLA/data/lerobot_dataset
nice -n 10 upstream/policy/pi05/.venv/bin/python scripts/openpi_norm_stats.py --policy-root upstream/policy/pi05 --config-name pi05_base_robosynchallenge_full --repo-id synth/all10_sim --asset-id synth/all10_sim --dataset-dir data/lerobot_dataset/synth/all10_sim --assets-base-dir runs/pi05/assets
nice -n 10 upstream/policy/pi05/.venv/bin/python scripts/openpi_mixed_norm_stats.py --policy-root upstream/policy/pi05 --config-name pi05_base_robosynchallenge_full --sim-repo-id synth/all10_sim --sim-dir data/lerobot_dataset/synth/all10_sim --real-repo-id synth/all10_real_joint14legacy --real-dir data/lerobot_dataset/synth/all10_real_joint14legacy --real-split data/splits/all10/real_seed1000.json --split train --real-ratio 0.1 --asset-id synth/all10_sim__mix_real0p1_train_seed1000 --assets-base-dir runs/pi05/assets --seed 1000
echo PREP_ALL10_DONE
