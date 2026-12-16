for s in 10000 20000 30000; do
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OPENPI_DATA_HOME=/workspace/RoboSynVLA/data/cache/openpi upstream/policy/pi05/.venv/bin/python scripts/export_pi05_checkpoint.py - exports/pi05_all10_sim_seed1000_${s}_bf16 --bundle-tokenizer-only
done
echo BUNDLE_ALL_DONE
