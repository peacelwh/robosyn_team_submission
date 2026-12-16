#!/bin/bash
# 87: wait until all listed exports are READY, then build the soup (bash logs_soup_job.sh).
#   bash logs_soup_when_ready.sh <soup_name> <export> ...
cd /workspace/RoboSynVLA
NAME="$1"; shift
for e in "$@"; do until [ -f "exports/$e.READY" ]; do sleep 300; done; done
bash logs_soup_job.sh "$NAME" "$@"
