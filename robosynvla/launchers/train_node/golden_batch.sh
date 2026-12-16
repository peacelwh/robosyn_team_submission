for e in pi05_all10_mix_c2_35000_bf16 pi05_all10_sim_c1_35000_bf16 pi05_all10_mix_c2_40000_bf16 pi05_all10_sim_c1_40000_bf16; do
  [ -f exports/$e/robosyn_golden.npz ] && { echo "skip $e"; continue; }
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 10 upstream/policy/pi05/.venv/bin/python scripts/golden_pi05.py make exports/$e 2>&1 | grep -E "GOLDEN|repeat|Error"
done
echo GOLDEN_BATCH_DONE
