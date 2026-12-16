# run on 87 via: ssh host 'N=<model> SEED=<seed> [STEPS=10000] [EXPORTS="85000"] bash -s' < launch_v2mix2_seed_87.sh
# v2mix2 recipe, C2L@74999 + STEPS steps (default 10000 -> 85k, export 85000; 95k runs: STEPS=20000 EXPORTS="90000 94000 95000")
STEPS=${STEPS:-10000}; EXPORTS=${EXPORTS:-85000}
cd /workspace/RoboSynVLA || exit 1
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)
[ "$busy" -gt 0 ] && { echo "ABORT: $busy GPUs busy: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; exit 1; }
pgrep -f "scripts/continue_training.sh" >/dev/null && { echo "ABORT: continue_training still running"; exit 1; }
[ -e logs_train_${N#all10_}.log ] && { echo "ABORT: logs_train_${N#all10_}.log exists"; exit 1; }
R=/workspace/RoboSynVLA
export ROBOSYN_REAL_TIME_SCALE=2 ROBOSYN_REAL_SPLIT_MANIFEST=$R/data/splits/all10/real_all_seed1002.json ROBOSYN_REAL_SPLIT_SEED=1002 ROBOSYN_BATCH=256
export ROBOSYN_SIM_DATASET_REPO=synth/all10_sim_v2mix2 ROBOSYN_MIX_REAL_RATIO=0.5 ROBOSYN_TRAIN_SEED=$SEED ROBOSYN_SAVE_INTERVAL=2000 ROBOSYN_KEEP_PERIOD=2000
nohup setsid bash scripts/continue_training.sh all10_mix_c2L 74999 $N $STEPS 0,1,2,3,4,5,6,7 mixed >> logs_train_${N#all10_}.log 2>&1 < /dev/null &
sleep 2
for s in $EXPORTS; do nohup setsid bash scripts/export_when_ready.sh $N $s > logs_export_${N#all10_}_$s.log 2>&1 < /dev/null & done
echo "R_STARTED $N from=all10_mix_c2L@74999 sim=synth/all10_sim_v2mix2 real_ratio=0.5 gpus=0,1,2,3,4,5,6,7 seed=$SEED +$STEPS $(date '+%F %T')" >> logs_r_runs.log
tail -1 logs_r_runs.log
sleep 8; echo "train procs: $(pgrep -fc "continue_training.sh all10_mix_c2L 74999 $N") export procs: $(pgrep -fc "export_when_ready.sh $N")"
