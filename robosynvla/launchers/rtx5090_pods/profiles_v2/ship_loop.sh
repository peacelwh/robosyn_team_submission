#!/bin/bash
# ship_loop.sh — run on a pod with an open ControlMaster /tmp/cm87_a to 87-1 (see ship_aoss_to_87.sh).
# Every 20 min ships all closed final_v2 tars of the 10 tasks to 87 incoming_5090/ (already-shipped ones are skipped).
# Stop: touch /shared/robosyn/eval5090/profiles_v2/STOP_SHIP.  Log: ship_logs/ship_loop_<pod>.log
P=/shared/robosyn/eval5090/profiles_v2; L=$P/ship_logs/ship_loop_$(hostname | cut -c1-12).log
TASKS="click_bell handle_basket drawer_open_place manipulate_pipette mixer_operating item_assembly items_handover sample_loading table_rearrangement water_pouring"
while [ ! -e $P/STOP_SHIP ]; do
  ssh -O check -o ControlPath=/tmp/cm87_a -p 22 root@train-node 2>/dev/null || { echo "$(date -u +%FT%TZ) no ControlMaster /tmp/cm87_a, exit" >> $L; exit 1; }
  for t in $TASKS; do [ -d /shared/robosyn/synth_5090/$t/final_v2 ] && bash $P/ship_aoss_to_87.sh $t final_v2 2>&1 | grep -v "^skip " | sed "s/^/$(date -u +%FT%TZ) /" >> $L; done
  sleep 1200
done
echo "$(date -u +%FT%TZ) STOP_SHIP, exit" >> $L
