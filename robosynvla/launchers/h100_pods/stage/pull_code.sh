#!/bin/bash
# 162 CCI: the code bundle alone (the size check in pull_87.sh cannot apply tar's excludes); third stream.
S=/shared/robosyn/stage; R=/workspace/RoboSynVLA; cd $S
EX="--exclude=upstream/policy/act --exclude=upstream/policy/dp --exclude=upstream/policy/pi0 --exclude=upstream/policy/pi05/.venv --exclude=upstream/policy/pi05/wandb --exclude=upstream/lerobot_dataset --exclude=__pycache__"
t0=$(date +%s)
ssh -o ControlPath=/tmp/cm87_a -o ControlMaster=no -o BatchMode=yes -p 22 root@train-node "cd $R && tar $EX --ignore-failed-read -cf - scripts config compat EmbodiChain upstream submission docs/RUNBOOK_2026-09.md Makefile VERSION_LOCK.json README.md *.py data/splits runs/pi05/assets data/cache/openpi/big_vision data/cache/jax data/tools" > code.tar.part
got=$(stat -c %s code.tar.part); n=$(tar -tf code.tar.part 2>/dev/null | wc -l)
if [ "$got" -gt 300000000 ] && [ "$n" -gt 1000 ]; then mv code.tar.part code.tar; echo "$(date '+%F %T') OK code tar=$got files=$n $(( $(date +%s)-t0 ))s"; else echo "$(date '+%F %T') FAIL code tar=$got files=$n"; fi
