cd /workspace/RoboSynVLA
export ROBOSYN_EVAL_GPUS=0,1,2,3,4,5
bash scripts/eval_sweep.sh pi05_all10_sim_c1x_45000_bf16 pi05_c1x_45k random 20 50 0
bash scripts/eval_sweep.sh pi05_all10_mix_c2x_45000_bf16 pi05_c2x_45k random 20 50 0
echo QUEUE_45K_DONE
