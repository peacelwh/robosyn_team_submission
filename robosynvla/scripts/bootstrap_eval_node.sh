#!/usr/bin/env bash
# Set up a fresh simulation/evaluation node from a bundle fetched with pull_eval_bundle.sh.
# Creates only what π0.5 closed-loop evaluation needs, then proves the stack end to end.
#   bash scripts/bootstrap_eval_node.sh [gpu] [export_name]
# Requirements on the node: an NVIDIA RTX-class GPU (Vulkan capable), conda, internet
# access to PyPI (tuna mirror by default).  GitHub and the private DexSim index are
# not needed: DexSim/warp come from data/cache/wheels and LeRobot from data/cache/src.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
GPU="${1:-0}"; EXPORT="${2:-}"
export ROBOSYN_DEXSIM_FIND_LINKS="${ROBOSYN_DEXSIM_FIND_LINKS:-$PROJECT_ROOT/data/cache/wheels/dexsim}"
export ROBOSYN_SKIP_CONDA_FFMPEG="${ROBOSYN_SKIP_CONDA_FFMPEG:-1}"   # evaluation does not decode training videos

note "1/5 NVIDIA graphics user-space libraries (DexSim renders through Vulkan)"
if ! ldconfig -p 2>/dev/null | grep -q "libGLX_nvidia.so.0" && [[ ! -f "$PROJECT_ROOT/data/nvidia-userspace/env.sh" ]]; then
    bash "$PROJECT_ROOT/scripts/setup_nvidia_userspace.sh"
    source "$PROJECT_ROOT/data/nvidia-userspace/env.sh"
fi

note "2/5 core environment (DexSim + EmbodiChain v0.2.4 + RoboSynChallenge)"
bash "$PROJECT_ROOT/scripts/setup_env.sh" core

# The official evaluator writes episode videos by spawning an `ffmpeg` binary.
if ! command -v ffmpeg >/dev/null 2>&1; then
    note "installing a static ffmpeg (imageio-ffmpeg) for the evaluator's video recorder"
    "$CORE_ENV/bin/python" -m pip install --quiet "imageio-ffmpeg>=0.5"
    mkdir -p "$PROJECT_ROOT/data/tools/bin"
    ln -sfn "$("$CORE_ENV/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$PROJECT_ROOT/data/tools/bin/ffmpeg"
    export PATH="$PROJECT_ROOT/data/tools/bin:$PATH"
    ffmpeg -version | head -1
fi

note "3/5 π0.5 policy environment (official policy/pi05 uv.lock)"
bash "$PROJECT_ROOT/scripts/setup_env.sh" pi05

note "4/5 DexSim renderer smoke on GPU $GPU"
bash "$PROJECT_ROOT/scripts/renderer_smoke.sh" click_bell clear "$GPU"

if [[ -n "$EXPORT" ]]; then
    note "5/5 π0.5 accelerator self-check and one closed-loop episode with $EXPORT"
    ROBOSYN_JAX_GPU="$GPU" "$UPSTREAM_ROOT/policy/pi05/.venv/bin/python" "$PROJECT_ROOT/scripts/golden_pi05.py" check "$PROJECT_ROOT/exports/$EXPORT"
    manifest="$RUN_ROOT/manifests/bootstrap_${EXPORT}.json"
    "$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/make_pi05_manifest.py" --local-dir "$PROJECT_ROOT/exports/$EXPORT" --out "$manifest"
    ROBOSYN_TASK_MANIFEST="$manifest" ROBOSYN_EVAL_MODEL_LABEL=bootstrap ROBOSYN_EVAL_RUN_ID="bootstrap_$(date +%s)" \
        bash "$PROJECT_ROOT/scripts/submission_dry_run.sh" click_bell random "$GPU" --max_episodes 1 --seed 0
else
    note "5/5 skipped (no export given)"
fi
echo EVAL_NODE_READY
