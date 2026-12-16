#!/bin/bash
W=/workspace/RoboSynVLA; cd "$W"
echo "=== stop the loader-bound run ==="
pkill -f train_multitask_when_free.sh 2>/dev/null
pkill -TERM -f "openpi_train.py.*all10_sim_seed1000" 2>/dev/null
for i in $(seq 1 30); do pgrep -f "openpi_train.py.*all10_sim_seed1000" >/dev/null || break; sleep 2; done
pkill -KILL -f "openpi_train.py.*all10_sim_seed1000" 2>/dev/null; sleep 3
pgrep -f "pt_data" >/dev/null && pkill -KILL -f pt_data; sleep 2
stamp=$(date +%Y%m%d_%H%M%S)
for d in runs/manifests/train/all10/pi05/pi05_all10_sim_seed1000 runs/pi05/checkpoints/pi05_base_robosynchallenge_full/all10_sim_seed1000; do
  [ -e "$d" ] && mv "$d" "${d}.aborted_loader2w_${stamp}" && echo "archived $d"
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -4 | tr "\n" " "; echo
echo "=== restart with 24 data workers ==="
mv -f logs_train_all10.log "logs_train_all10.loader2w_${stamp}.log" 2>/dev/null
ROBOSYN_TIER_GRACE_MIN=0 ROBOSYN_NUM_WORKERS=24 setsid nohup bash scripts/train_multitask_when_free.sh > logs_train_all10.log 2>&1 < /dev/null &
sleep 15
tail -3 logs_train_all10.log | cut -c1-180
