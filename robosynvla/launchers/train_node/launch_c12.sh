cd /workspace/RoboSynVLA
mv logs_train_c1.log logs_train_c1.fail_8gpu_sharding.log 2>/dev/null
export ROBOSYN_TASK_WEIGHTS="sample_loading=2.5,item_assembly=2.5"
nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_c1 10000 0,1,2,3 sim > logs_train_c1.log 2>&1 < /dev/null & disown
sleep 5
nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_mix_c2 10000 4,5,6,7 mixed > logs_train_c2.log 2>&1 < /dev/null & disown
for s in 35000 40000; do nohup setsid bash scripts/export_when_ready.sh all10_mix_c2 $s > logs_export_c2_$((s/1000))k.log 2>&1 < /dev/null & disown; done
echo launched
