#!/bin/bash
# CPU-only verification that the all10 multi-task training entry works end to end
# (dataset loading, legacy/canonical key aliasing across mixed schemas, norm-stat
# binding, language prompts per task) before any GPU is committed.
W=/workspace/RoboSynVLA; cd "$W"
export HF_LEROBOT_HOME=$W/data/lerobot_dataset
PY=upstream/policy/pi05/.venv/bin/python
echo "=== all10 sim data smoke ==="
JAX_PLATFORMS=cpu nice -n 10 $PY scripts/smoke_openpi_data.py \
  --policy-root upstream/policy/pi05 --config-name pi05_base_robosynchallenge_full \
  --repo-id synth/all10_sim --asset-id synth/all10_sim \
  --dataset-dir data/lerobot_dataset/synth/all10_sim \
  --assets-base-dir runs/pi05/assets --batches 2
echo "ALL10_SIM_SMOKE_EXIT=$?"
echo "=== all10 mixed (10% real) data smoke ==="
JAX_PLATFORMS=cpu nice -n 10 $PY scripts/smoke_openpi_data.py \
  --policy-root upstream/policy/pi05 --config-name pi05_base_robosynchallenge_full \
  --repo-id synth/all10_sim --asset-id synth/all10_sim__mix_real0p1_train_seed1000 \
  --dataset-dir data/lerobot_dataset/synth/all10_sim \
  --mix-real-repo-id synth/all10_real_joint14legacy \
  --mix-real-dataset-dir data/lerobot_dataset/synth/all10_real_joint14legacy \
  --mix-real-ratio 0.1 --episodes-file data/splits/all10/real_seed1000.json --split train \
  --assets-base-dir runs/pi05/assets --batches 2
echo "ALL10_MIX_SMOKE_EXIT=$?"
echo ALL10_SMOKE_DONE
