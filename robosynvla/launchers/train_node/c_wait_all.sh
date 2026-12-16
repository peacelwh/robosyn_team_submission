#!/bin/bash
# start the C1/C3 waiters on this node (both GPU halves are candidates for either run)
cd /workspace/RoboSynVLA
setsid nohup bash -c "bash logs_c_run.sh all10_sim_f7 39998 all10_sim_c1corr 0,1,2,3 11000 20 80000 >> logs_c_runs.log 2>&1" > /dev/null 2>&1 < /dev/null &
setsid nohup bash -c "bash logs_c_run.sh all10_sim_f1 39998 all10_sim_c3corr 4,5,6,7 13000 20 80000 >> logs_c_runs.log 2>&1" > /dev/null 2>&1 < /dev/null &
