#!/usr/bin/env bash
# Create and close one DexSim environment with cameras (no episode) to prove
# that the Vulkan/renderer stack works on this node.
#   bash scripts/renderer_smoke.sh [task] [setting] [gpu]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
TASK="${1:-click_bell}"; SETTING="${2:-clear}"; GPU="${3:-0}"
require_task "$TASK"; require_setting "$SETTING" "$TASK"; validate_gpu_ids "$GPU"
check_gpu_capacity "$GPU" "${ROBOSYN_SMOKE_MIN_FREE_MIB:-8000}"
require_graphics_vulkan
ensure_overlay
note "renderer smoke: task=$TASK setting=$SETTING gpu=$GPU overlay=$OVERLAY_ROOT"
note "VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-<system>} LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
cd "$OVERLAY_ROOT"
"$PROJECT_ROOT/scripts/with_nvidia_userspace.sh" env -u CUDA_VISIBLE_DEVICES EMBODICHAIN_SIM_EXIT_PROCESS=0 \
    PYTHONPATH="$UPSTREAM_ROOT:$EMBODICHAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$(python_for_core)" "$PROJECT_ROOT/scripts/dexsim_renderer_smoke.py" \
    --project-root "$PROJECT_ROOT" --task "$TASK" --setting "$SETTING" --gpu "$GPU"
