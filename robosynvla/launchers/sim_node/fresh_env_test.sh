#!/bin/bash
# 3090: build policy/pi05/.venv FROM SCRATCH with the submission's setup_env.sh in a short-path copy of the
# official checkout (no venv copied, real files, so nothing is shared with the live environment), then run
# the package organiser-style: download step simulated by a symlink, eval.sh on click_bell and drawer.
set -u
P=/workspace/RoboSynVLA
T=/scratch/rt
GPU=${1:-3}
rm -rf "$T"; mkdir -p "$T"
rsync -a --exclude '.venv' --exclude 'wandb' --exclude 'eval_result' --exclude '__pycache__' "$P/upstream/" "$T/RoboSynChallenge/"
ln -s "$P/EmbodiChain" "$T/EmbodiChain"
echo "copied checkout: $(du -sh $T/RoboSynChallenge | cut -f1)"
cd "$P"
.conda/robosyn/bin/python scripts/make_pi05_manifest.py --hf-repo robosyn-team/pi05_robosyn_all10 \
    --hf-revision 0123456789abcdef0123456789abcdef01234567 --out /tmp/fresh_manifest.json >/dev/null
rm -rf /tmp/fresh_pkg && bash scripts/package_submission.sh /tmp/fresh_manifest.json /tmp/fresh_pkg 2>&1 | tail -1
rm -rf "$T/RoboSynChallenge/policy/robosyn_team" && cp -r /tmp/fresh_pkg/policy/robosyn_team "$T/RoboSynChallenge/policy/"
mkdir -p "$T/RoboSynChallenge/policy/robosyn_team/checkpoints"
ln -s "$P/exports/pi05_all10_sim_c3_40000_bf16" "$T/RoboSynChallenge/policy/robosyn_team/checkpoints/robosyn-team__pi05_robosyn_all10@0123456789ab"
cd "$T/RoboSynChallenge"
start=$(date +%s)
UV=$P/.conda/robosyn/bin/uv UV_PYTHON=$P/.conda/robosyn/bin/python ROBOSYN_DEXSIM_FIND_LINKS=$P/data/cache/wheels/dexsim \
    bash policy/robosyn_team/setup_env.sh > /tmp/fresh_setup.log 2>&1
echo "setup_env.sh exit=$? in $(( $(date +%s) - start ))s"; tail -5 /tmp/fresh_setup.log
export PATH="$P/data/tools/bin:$PATH"     # ffmpeg for the evaluator's video writer
for task in click_bell drawer_open_place; do
    echo "===== bash policy/robosyn_team/eval.sh $task random $GPU --max_episodes 2"
    bash policy/robosyn_team/eval.sh "$task" random "$GPU" --max_episodes 2 --seed 0 > "/tmp/fresh_$task.log" 2>&1
    echo "exit=$?"
    tr -cd "\11\12\15\40-\176" < "/tmp/fresh_$task.log" | grep -E "self-check|robosyn_team\] task|success rate|Metrics saved|Traceback|Error" | tail -6 | cut -c1-180
done
echo FRESH_ENV_TEST_DONE
