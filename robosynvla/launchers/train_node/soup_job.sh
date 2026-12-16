#!/bin/bash
# 87: build a soup export, add its CPU golden reference, mark READY for the eval chain.
#   bash logs_soup_job.sh <name> <export1> <export2> ...
cd /workspace/RoboSynVLA
NAME="$1"; shift
PY=upstream/policy/pi05/.venv/bin/python
ins=(); for e in "$@"; do ins+=("exports/$e"); done
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 5 $PY scripts/soup_pi05.py "exports/$NAME" "${ins[@]}" || { echo "SOUP_FAIL $NAME"; exit 1; }
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 5 $PY scripts/golden_pi05.py make "exports/$NAME" 2>&1 | grep -E "GOLDEN|repeat" || { echo "GOLDEN_FAIL $NAME"; exit 1; }
echo "soup of: $*" > "exports/$NAME.READY"
echo "SOUP_READY $NAME"
