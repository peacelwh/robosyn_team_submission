cd /workspace/RoboSynVLA
unset ROBOSYN_TASK_WEIGHTS
ROBOSYN_TRAIN_SEED=4000 nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_c7 10000 0,1,2,3 sim > logs_train_c7.log 2>&1 < /dev/null & disown
sleep 5
ROBOSYN_TRAIN_SEED=5000 nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_l1 20000 4,5,6,7 sim > logs_train_l1.log 2>&1 < /dev/null & disown
for spec in "all10_sim_c7 40000 c7_40k" "all10_sim_l1 40000 l1_40k" "all10_sim_l1 50000 l1_50k"; do
  set -- $spec; nohup setsid bash scripts/export_when_ready.sh "$1" "$2" > "logs_export_$3.log" 2>&1 < /dev/null & disown
done
sleep 2; ps -eo pid,args | grep -E "[c]ontinue_training.sh .* all10_sim_(c7|l1) " | cut -c1-110
