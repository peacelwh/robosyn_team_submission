#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_ROOT="${ROBOSYN_UPSTREAM:-$PROJECT_ROOT/upstream}"
EMBODICHAIN_ROOT="${EMBODICHAIN_ROOT:-$PROJECT_ROOT/EmbodiChain}"
DATA_ROOT="${ROBOSYN_DATA_ROOT:-$PROJECT_ROOT/data/lerobot_dataset}"
CHECKPOINT_ROOT="${ROBOSYN_CHECKPOINT_ROOT:-$PROJECT_ROOT/checkpoints}"
RUN_ROOT="${ROBOSYN_RUN_ROOT:-$PROJECT_ROOT/runs}"
CORE_ENV="${ROBOSYN_CORE_ENV:-$PROJECT_ROOT/.conda/robosyn}"
export PATH="$CORE_ENV/bin:$PATH"
TASK_FILE="$PROJECT_ROOT/config/tasks.tsv"
export EMBODICHAIN_DATA_ROOT="${EMBODICHAIN_DATA_ROOT:-$PROJECT_ROOT/data/cache/embodichain_data}"
export EMBODICHAIN_DATASET_ROOT="${EMBODICHAIN_DATASET_ROOT:-$PROJECT_ROOT/data/cache/embodichain_datasets}"
# compat/ only carries shims for upstream/EmbodiChain mismatches; with
# EmbodiChain v0.2.4 the embodichain_tasks package ships natively, so the shim
# directory is exported only when it actually contains something.
if [[ -n "$(ls -A "$PROJECT_ROOT/compat" 2>/dev/null)" ]]; then
    export PYTHONPATH="$PROJECT_ROOT/compat${PYTHONPATH:+:$PYTHONPATH}"
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_ROOT/data/cache/uv}"
export UV_NO_SYNC="${UV_NO_SYNC:-1}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/data/cache/huggingface}"
export TORCH_HOME="${ROBOSYN_TORCH_HOME:-$PROJECT_ROOT/data/cache/torch}"
export XDG_CACHE_HOME="${ROBOSYN_XDG_CACHE_HOME:-$PROJECT_ROOT/data/cache/xdg}"
export ROBOSYN_JAX_CACHE_PATH="${ROBOSYN_JAX_CACHE_PATH:-$PROJECT_ROOT/data/cache/jax}"
export OPENPI_DATA_HOME="${ROBOSYN_OPENPI_DATA_HOME:-$PROJECT_ROOT/data/cache/openpi}"
export GIT_CONFIG_GLOBAL="${GIT_CONFIG_GLOBAL:-$PROJECT_ROOT/config/gitconfig}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$PROJECT_ROOT/data/cache/warp}"
export LD_LIBRARY_PATH="$CORE_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Project-local tools (e.g. a static ffmpeg for the evaluator's video recorder on
# nodes whose core env was created without conda's FFmpeg; see bootstrap_eval_node.sh).
[[ -d "$PROJECT_ROOT/data/tools/bin" ]] && export PATH="$PROJECT_ROOT/data/tools/bin:$PATH"
# Root-less NVIDIA GL/Vulkan user-space libraries (scripts/setup_nvidia_userspace.sh).
if [[ -f "$PROJECT_ROOT/data/nvidia-userspace/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/data/nvidia-userspace/env.sh"
fi

die() {
    echo "ERROR: $*" >&2
    exit 1
}

note() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

task_exists() {
    awk -F '\t' -v wanted="$1" '!/^#/ && $1 == wanted {found=1} END {exit !found}' "$TASK_FILE"
}

task_field() {
    local task="$1"
    local column="$2"
    awk -F '\t' -v wanted="$task" -v col="$column" '!/^#/ && $1 == wanted {print $col; exit}' "$TASK_FILE"
}

all_tasks() {
    awk -F '\t' '!/^#/ && NF {print $1}' "$TASK_FILE"
}

require_task() {
    task_exists "$1" || die "Unknown official task '$1'. Run: awk -F '\\t' '!/^#/ {print \\$1}' $TASK_FILE"
}

# Official public reference profiles shipped by upstream.
is_official_setting() {
    case "$1" in
        clear|random) return 0 ;;
        *) return 1 ;;
    esac
}

# Accept the official clear/random profiles or any project-generated
# randomization profile (config/randomization/<task>/<profile>/gym_config.json,
# produced by scripts/make_factorized_configs.py).
require_setting() {
    local setting="$1" task="${2:-}"
    [[ "$setting" =~ ^[A-Za-z0-9._-]+$ ]] || die "Setting name contains unsafe characters: $setting"
    is_official_setting "$setting" && return 0
    [[ -n "$task" ]] || die "Setting must be 'clear' or 'random' unless a task is given for profile lookup."
    [[ -f "$PROJECT_ROOT/config/randomization/$task/$setting/gym_config.json" ]] || \
        die "Unknown setting '$setting' for task '$task'. Use clear/random or generate profiles with: .conda/robosyn/bin/python scripts/make_factorized_configs.py $task"
}

# The official launcher and evaluator resolve configs/<task>/<setting>/... and
# assets/... relative to the current working directory.  Instead of dirtying the
# pinned upstream checkout, build an overlay directory that symlinks every
# upstream entry and adds the project's randomization profiles and data roots.
OVERLAY_ROOT="${ROBOSYN_OVERLAY_ROOT:-$PROJECT_ROOT/data/overlay/robosyn}"
SYNTH_ROOT="${ROBOSYN_SYNTH_ROOT:-$PROJECT_ROOT/data/synth}"

ensure_overlay() {
    require_repo_layout
    "$(python_for_core)" "$PROJECT_ROOT/scripts/build_overlay.py" \
        --project-root "$PROJECT_ROOT" --upstream "$UPSTREAM_ROOT" --overlay "$OVERLAY_ROOT" \
        --synth-root "$SYNTH_ROOT" --eval-result-root "$RUN_ROOT/eval_result_official" >/dev/null
    return 0
}

# Print the gym/action config paths (relative to the overlay) for a task+setting.
overlay_gym_config() {
    echo "configs/$1/$2/gym_config.json"
}

overlay_action_config() {
    local task="$1" setting="$2"
    if [[ -f "$OVERLAY_ROOT/configs/$task/action_config.json" ]]; then
        echo "configs/$task/action_config.json"
    else
        echo "configs/$task/$setting/action_config.json"
    fi
}

require_repo_layout() {
    [[ -e "$UPSTREAM_ROOT/.git" ]] || die "Missing official repository: $UPSTREAM_ROOT"
    [[ -e "$EMBODICHAIN_ROOT/.git" ]] || die "Missing EmbodiChain repository: $EMBODICHAIN_ROOT"
}

validate_gpu_ids() {
    local gpu_ids="$1"
    [[ "$gpu_ids" =~ ^[0-9]+(,[0-9]+)*$ ]] || \
        die "gpu_ids must be comma-separated physical GPU indices, e.g. 0 or 0,1,2,3"
}

# Free memory is a HARD gate: DexSim aborts with a bare SIGSEGV (no Python
# traceback) when the renderer cannot allocate, which is how every spurious
# "task failure" on these shared nodes started.  Utilization is a SOFT gate: a
# busy neighbour only makes the run slower.  ROBOSYN_SHARED_NODE=1 therefore
# keeps the memory floor and raises the utilization ceiling, so short evaluation
# runs can proceed on a machine someone else is training on.
check_gpu_capacity() {
    local gpu_ids="$1" default_min_free="$2"
    local min_free="${ROBOSYN_MIN_FREE_MIB:-$default_min_free}"
    local default_max_utilization=10
    [[ "${ROBOSYN_SHARED_NODE:-0}" == 1 ]] && default_max_utilization=90
    local max_utilization="${ROBOSYN_MAX_GPU_UTILIZATION:-$default_max_utilization}"
    [[ "$min_free" =~ ^[0-9]+$ ]] || die "ROBOSYN_MIN_FREE_MIB must be an integer"
    [[ "$max_utilization" =~ ^[0-9]+$ && "$max_utilization" -le 100 ]] || \
        die "ROBOSYN_MAX_GPU_UTILIZATION must be an integer from 0 to 100"
    [[ "${ROBOSYN_ALLOW_BUSY_GPU:-0}" == 1 ]] && {
        note "GPU busy guard disabled by ROBOSYN_ALLOW_BUSY_GPU=1"
        return
    }
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is required for the GPU capacity guard"

    local gpu row free utilization
    IFS=',' read -r -a selected_gpus <<< "$gpu_ids"
    for gpu in "${selected_gpus[@]}"; do
        row="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
            | awk -F',' -v wanted="$gpu" '$1 + 0 == wanted {gsub(/ /, "", $2); gsub(/ /, "", $3); print $2 "," $3; exit}')"
        [[ "$row" == *,* ]] || die "GPU $gpu was not found"
        IFS=',' read -r free utilization <<< "$row"
        [[ "$free" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ ]] || \
            die "GPU $gpu returned invalid capacity data: $row"
        (( free >= min_free )) || \
            die "GPU $gpu has only ${free} MiB free; need >= ${min_free} MiB. Wait, select another GPU, or explicitly set ROBOSYN_ALLOW_BUSY_GPU=1."
        (( utilization <= max_utilization )) || \
            die "GPU $gpu utilization is ${utilization}%; require <= ${max_utilization}%. Wait, select an idle GPU, set ROBOSYN_SHARED_NODE=1 for a short run on a shared node, or explicitly set ROBOSYN_ALLOW_BUSY_GPU=1."
        (( utilization <= 10 )) || note "GPU $gpu is shared (utilization ${utilization}%, ${free} MiB free); the run will be slower"
    done
}

# Locate libGLX_nvidia.so.0: root-less user-space dir, ldconfig cache, ICD json, common lib dirs.
nvidia_vulkan_library() {
    local candidate
    if [[ -n "${ROBOSYN_NVIDIA_USERSPACE_DIR:-}" && -f "$ROBOSYN_NVIDIA_USERSPACE_DIR/root/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0" ]]; then
        echo "$ROBOSYN_NVIDIA_USERSPACE_DIR/root/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0"; return 0
    fi
    candidate="$(ldconfig -p 2>/dev/null | awk '/libGLX_nvidia.so.0/{print $NF; exit}')"
    [[ -n "$candidate" && -f "$candidate" ]] && { echo "$candidate"; return 0; }
    for candidate in /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 /usr/lib64/libGLX_nvidia.so.0 /usr/lib/libGLX_nvidia.so.0; do
        [[ -f "$candidate" ]] && { echo "$candidate"; return 0; }
    done
    return 1
}

require_graphics_vulkan() {
    [[ "${ROBOSYN_SKIP_VULKAN_GUARD:-0}" == 1 ]] && {
        note "Vulkan guard disabled by ROBOSYN_SKIP_VULKAN_GUARD=1"
        return
    }
    local vulkan_lib
    vulkan_lib="$(nvidia_vulkan_library)"
    [[ -n "$vulkan_lib" ]] || die "NVIDIA Vulkan ICD library was not found; DexSim visual simulation cannot run (see scripts/setup_nvidia_userspace.sh)"
    [[ -x "$CORE_ENV/bin/python" ]] || die "Core environment is required for the Vulkan guard"
    env LD_LIBRARY_PATH="${ROBOSYN_NVIDIA_USERSPACE_LIB:-}" "$CORE_ENV/bin/python" -c '
import ctypes
import sys
library = ctypes.CDLL(sys.argv[1])
version = ctypes.c_uint32(6)
negotiate = library.vk_icdNegotiateLoaderICDInterfaceVersion
negotiate.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
negotiate.restype = ctypes.c_int32
raise SystemExit(0 if negotiate(ctypes.byref(version)) == 0 else 1)
' "$vulkan_lib" || \
        die "NVIDIA Vulkan ICD cannot initialize; run DexSim collection/evaluation on a graphics-capable A40/L40/RTX node"
}

python_for_core() {
    if [[ -x "$CORE_ENV/bin/python" ]]; then
        echo "$CORE_ENV/bin/python"
    else
        command -v python3 || die "Python 3 was not found"
    fi
}

hf_command() {
    if [[ -x "$CORE_ENV/bin/hf" ]]; then
        echo "$CORE_ENV/bin/hf"
    elif [[ -x "$CORE_ENV/bin/huggingface-cli" ]]; then
        echo "$CORE_ENV/bin/huggingface-cli"
    elif command -v hf >/dev/null 2>&1; then
        echo hf
    elif command -v huggingface-cli >/dev/null 2>&1; then
        echo huggingface-cli
    else
        die "Hugging Face CLI is missing. Run: bash scripts/setup_env.sh core"
    fi
}
