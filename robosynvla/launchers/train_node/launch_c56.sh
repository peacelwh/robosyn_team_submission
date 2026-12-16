cd /workspace/RoboSynVLA
unset ROBOSYN_TASK_WEIGHTS
ROBOSYN_TRAIN_SEED=2000 nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_c5 10000 0,1,2,3 sim > logs_train_c5.log 2>&1 < /dev/null & disown
sleep 5
ROBOSYN_TRAIN_SEED=3000 ROBOSYN_TASK_WEIGHTS="sample_loading=2.5,item_assembly=2.5" nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_c6 10000 4,5,6,7 sim > logs_train_c6.log 2>&1 < /dev/null & disown
for spec in "all10_sim_c5 40000 c5_40k" "all10_sim_c6 40000 c6_40k"; do
  set -- $spec; nohup setsid bash scripts/export_when_ready.sh "$1" "$2" > "logs_export_$3.log" 2>&1 < /dev/null & disown
done
sleep 2; ps -eo pid,args | grep -E "[c]ontinue_training.sh .* all10_sim_c[56] " | cut -c1-110
