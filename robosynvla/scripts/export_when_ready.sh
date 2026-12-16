#!/usr/bin/env bash
# On the training node: wait until an OpenPI checkpoint step is committed, then
# export it (bf16, verified) to exports/<name> and write <name>.READY.
#   setsid nohup bash scripts/export_when_ready.sh all10_sim_seed1000 10000 > logs_export_10k.log 2>&1 &
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
MODEL="${1:?model name}"; STEP="${2:?step}"
CONFIG="${ROBOSYN_TRAIN_CONFIG:-pi05_base_robosynchallenge_full}"
BASE="$RUN_ROOT/pi05/checkpoints/$CONFIG/$MODEL"
NAME="pi05_${MODEL}_${STEP}_bf16"
OUT="$PROJECT_ROOT/exports/$NAME"
mkdir -p "$PROJECT_ROOT/exports"
[[ -f "$OUT.READY" ]] && { note "already exported: $OUT"; exit 0; }
# OpenPI numbers the final save num_train_steps-1, and a resumed run can end one
# step earlier still (e.g. 29999 -> 39998), so accept STEP..STEP-3.
note "waiting for $BASE/{$STEP..$((STEP - 3))}"
while true; do
    for step in "$STEP" "$((STEP - 1))" "$((STEP - 2))" "$((STEP - 3))"; do
        dir="$BASE/$step"
        if [[ -f "$dir/_CHECKPOINT_METADATA" && -d "$dir/params" && -d "$dir/assets" ]] \
           && ! compgen -G "$BASE/${step}.orbax-checkpoint-tmp-*" >/dev/null; then
            sleep 120   # let Orbax finish its asynchronous finalize
            note "checkpoint committed: $dir"
            JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 10 \
                "$UPSTREAM_ROOT/policy/pi05/.venv/bin/python" "$PROJECT_ROOT/scripts/export_pi05_checkpoint.py" "$dir" "$OUT"
            JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 10 \
                "$UPSTREAM_ROOT/policy/pi05/.venv/bin/python" "$PROJECT_ROOT/scripts/smoke_submission_pi05.py" "$OUT"
            # CPU reference for the runtime's load-time self-check (GPU crash / miscompile -> CPU).
            JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 10 \
                "$UPSTREAM_ROOT/policy/pi05/.venv/bin/python" "$PROJECT_ROOT/scripts/golden_pi05.py" make "$OUT"
            echo "$dir" > "$OUT.READY"
            note "EXPORT_READY $OUT"
            exit 0
        fi
    done
    sleep 600
done
