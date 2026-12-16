cd /workspace/RoboSynVLA
unset ROBOSYN_TASK_WEIGHTS
nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_c3 10000 0,1,2,3 sim > logs_train_c3.log 2>&1 < /dev/null & disown
sleep 5
nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_mix_c4 10000 4,5,6,7 mixed > logs_train_c4.log 2>&1 < /dev/null & disown
rm -f logs_followup_weights_all10_sim_c3x.txt logs_followup_weights_all10_mix_c4x.txt   # uniform follow-ups
nohup setsid bash logs_followup_c.sh all10_sim_c3 logs_train_c3.log all10_sim_c3x 0,1,2,3 sim > logs_followup_c3x.log 2>&1 < /dev/null & disown
nohup setsid bash logs_followup_c.sh all10_mix_c4 logs_train_c4.log all10_mix_c4x 4,5,6,7 mixed > logs_followup_c4x.log 2>&1 < /dev/null & disown
for spec in "all10_sim_c3 40000 c3_40k" "all10_mix_c4 40000 c4_40k"; do
  set -- $spec; nohup setsid bash scripts/export_when_ready.sh "$1" "$2" > "logs_export_$3.log" 2>&1 < /dev/null & disown
done
sleep 3; pgrep -af "[c]ontinue_training|[l]ogs_followup_c|[e]xport_when_ready.sh all10_(sim_c3|mix_c4)" | cut -c1-110
