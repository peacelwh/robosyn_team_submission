cd /workspace/RoboSynVLA
pgid=$(ps -o pgid= -p 1196550 | tr -d ' ')
[ -n "$pgid" ] && kill -TERM -- "-$pgid"
for i in $(seq 1 36); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "$used" -lt 2000 ] && break; sleep 5
done
echo "stage B paused at $(date); max GPU mem used now ${used} MiB"
mv logs_train_all10_B_resume.log logs_train_all10_B_resume.paused_$(date +%Y%m%d%H%M).log
ROBOSYN_TASK_WEIGHTS="sample_loading=2.5,item_assembly=2.5" nohup setsid bash scripts/continue_training.sh all10_sim_seed1000 29999 all10_sim_c1 10000 0,1,2,3,4,5,6,7 sim > logs_train_c1.log 2>&1 < /dev/null & disown
for s in 35000 40000; do nohup setsid bash scripts/export_when_ready.sh all10_sim_c1 $s > logs_export_c1_$((s/1000))k.log 2>&1 < /dev/null & disown; done
echo "stage C launched"
