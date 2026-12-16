#!/bin/bash
# On 129: export H100 r50all_s2/s3 final checkpoints (84998) on CPU, copy to /aoss exports, queue official-seed evals.
cd /r; export ROBOSYN_RUN_ROOT=/shared/robosyn/runs
E=/shared/robosyn/exports; LG=/shared/robosyn/eval5090/logs; S=/shared/robosyn/eval5090/stage_exports_from_87.sh
one() { m=$1; N=pi05_all10_c2L_r50all_${m}_85000_bf16
  bash scripts/export_when_ready.sh all10_c2L_r50all_$m 85000 > $LG/export_h100_${m}_1105.log 2>&1 || { echo "EXPORT_FAIL $m"; return 1; }
  rm -rf $E/$N; mkdir -p $E/$N && cp -r /r/exports/$N/. $E/$N/ && cp /r/exports/$N.READY $E/$N.READY && echo "COPIED $N $(date -u +%H:%M)"; }
one s2 & one s3 & wait
[ -f $E/pi05_all10_c2L_r50all_s2_85000_bf16.READY ] && [ -f $E/pi05_all10_c2L_r50all_s3_85000_bf16.READY ] || { echo "NOT_BOTH_READY"; exit 1; }
TASKS="drawer_open_place manipulate_pipette mixer_operating handle_basket" bash $S 000_n pi05_all10_c2L_r50all_s2_85000_bf16 pi05_all10_c2L_r50all_s3_85000_bf16 2>&1 | tail -2
TASKS="click_bell items_handover item_assembly water_pouring table_rearrangement sample_loading" bash $S 000_p pi05_all10_c2L_r50all_s2_85000_bf16 pi05_all10_c2L_r50all_s3_85000_bf16 2>&1 | tail -2
echo "H100_QUEUED $(date -u +%H:%M)"
