cd /workspace/RoboSynVLA
pkill -f "[e]xport_when_ready.sh all10_sim_c1 " ; pkill -f "[e]xport_when_ready.sh all10_mix_c2 "
pkill -f "[e]xport_when_ready.sh all10_sim_c1x" ; pkill -f "[e]xport_when_ready.sh all10_mix_c2x"
sleep 1
ls -d runs/pi05/checkpoints/pi05_base_robosynchallenge_full/all10_*_c?x 2>/dev/null && echo "WARNING: c?x dirs exist"
mv logs_train_all10_sim_c1x.log logs_train_all10_sim_c1x.fail_step39999.log 2>/dev/null
mv logs_train_all10_mix_c2x.log logs_train_all10_mix_c2x.fail_step39999.log 2>/dev/null
W="sample_loading=2.5,item_assembly=2.5"
ROBOSYN_TASK_WEIGHTS="$W" nohup setsid bash scripts/continue_training.sh all10_sim_c1 39998 all10_sim_c1x 10000 0,2,6,7 sim > logs_train_all10_sim_c1x.log 2>&1 < /dev/null & disown
sleep 3
ROBOSYN_TASK_WEIGHTS="$W" XLA_PYTHON_CLIENT_MEM_FRACTION=0.72 ROBOSYN_MIN_FREE_MIB=55000 ROBOSYN_MAX_GPU_UTILIZATION=100 \
  nohup setsid bash scripts/continue_training.sh all10_mix_c2 39998 all10_mix_c2x 10000 1,3,4,5 mixed > logs_train_all10_mix_c2x.log 2>&1 < /dev/null & disown
for spec in "all10_sim_c1 40000 c1_40k" "all10_mix_c2 40000 c2_40k" "all10_sim_c1x 45000 c1x_45k" "all10_sim_c1x 50000 c1x_50k" "all10_mix_c2x 45000 c2x_45k" "all10_mix_c2x 50000 c2x_50k"; do
  set -- $spec
  nohup setsid bash scripts/export_when_ready.sh "$1" "$2" > "logs_export_$3.log" 2>&1 < /dev/null & disown
done
sleep 2
pgrep -af "[e]xport_when_ready|[c]ontinue_training" | cut -c1-110
