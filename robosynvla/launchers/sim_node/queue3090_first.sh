#!/bin/bash
# 3090: first evaluation batch, started once bootstrap_eval_node.sh has succeeded.
cd /workspace/RoboSynVLA
until grep -aq "EVAL_NODE_READY" logs/bootstrap.log; do
    pgrep -f "[b]ootstrap_eval_node.sh" >/dev/null || { echo "QUEUE_ABORT bootstrap ended without EVAL_NODE_READY"; exit 1; }
    sleep 120
done
export ROBOSYN_EVAL_GPUS=0,1,2,3,4,5
ROBOSYN_SUBCHECK_TASKS="manipulate_pipette sample_loading" bash scripts/eval_sweep.sh pi05_all10_mix_c2_35000_bf16 pi05_c2_35k random 20 50 0
ROBOSYN_SUBCHECK_TASKS="sample_loading" bash scripts/eval_sweep.sh pi05_all10_sim_seed1000_30000_bf16 pi05_all10_sim_30k random 20 50 0
for pair in pi05_all10_sim_c1_40000_bf16:pi05_c1_40k pi05_all10_mix_c2_40000_bf16:pi05_c2_40k; do
    until [ -f "exports/${pair%%:*}/robosyn_export_manifest.json" ]; do sleep 60; done
    bash scripts/eval_sweep.sh "${pair%%:*}" "${pair#*:}" random 20 50 0
done
echo QUEUE_FIRST_DONE
