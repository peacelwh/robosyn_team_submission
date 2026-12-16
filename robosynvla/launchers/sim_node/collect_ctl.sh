#!/usr/bin/env bash
# 3090: evaluation-first CPU budget for expert collection. Every minute: E = running evaluator
# processes, allowed collectors C = max(0, (BUDGET - 3E) / 6) (≈3 cores per evaluation, ≈6 per
# collector); the oldest C collectors run, the rest are SIGSTOPped (state kept) until room frees up.
#   nohup setsid bash logs/collect_ctl.sh > logs/collect_ctl.log 2>&1 &     (stop: touch logs/STOP_CTL)
cd /workspace/RoboSynVLA
BUDGET=${CTL_CPU_BUDGET:-42}
signal_tree() { local sig=$1 p=$2 c; kill -"$sig" "$p" 2>/dev/null; for c in $(pgrep -P "$p"); do kill -"$sig" "$c" 2>/dev/null; done; }
last=""
while [[ ! -e logs/STOP_CTL ]]; do
    E=$(pgrep -fc "scripts/eval_policy.py --config")
    C=$(( (BUDGET - 3 * E) / 6 )); (( C < 0 )) && C=0
    mapfile -t procs < <(ps -eo pid,etimes,args --sort=-etimes | awk '/[s]cripts\.run_env --gym_config/ {print $1}')
    n=0; run=0; stop=0
    for p in "${procs[@]}"; do
        if (( n < C )); then signal_tree CONT "$p"; run=$((run+1)); else signal_tree STOP "$p"; stop=$((stop+1)); fi
        n=$((n+1))
    done
    state="evals=$E allowed=$C running=$run paused=$stop"
    [[ "$state" != "$last" ]] && echo "$(date '+%F %T') $state load=$(cut -d' ' -f1 /proc/loadavg)"
    last=$state
    sleep 60
done
for p in $(pgrep -f "scripts.run_env --gym_config"); do signal_tree CONT "$p"; done
echo "$(date '+%F %T') controller stopped, all collectors resumed"
