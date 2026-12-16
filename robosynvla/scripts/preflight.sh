#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CHECK_NETWORK=false
[[ "${1:-}" == "--network" ]] && CHECK_NETWORK=true
failures=0
warnings=0

ok() { echo "OK    $*"; }
warn() { echo "WARN  $*"; warnings=$((warnings + 1)); }
bad() { echo "FAIL  $*"; failures=$((failures + 1)); }

echo "RoboSynVLA preflight"
echo "project=$PROJECT_ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
    gpu_names="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort -u | paste -sd ';' -)"
    ok "NVIDIA GPUs: $gpu_count ($gpu_names)"
else
    bad "nvidia-smi is unavailable"
fi

vulkan_lib="$(nvidia_vulkan_library || true)"
if [[ -n "$vulkan_lib" && -x "$CORE_ENV/bin/python" ]]; then
    if env LD_LIBRARY_PATH="${ROBOSYN_NVIDIA_USERSPACE_LIB:-}" "$CORE_ENV/bin/python" -c '
import ctypes
import sys
library = ctypes.CDLL(sys.argv[1])
version = ctypes.c_uint32(6)
negotiate = library.vk_icdNegotiateLoaderICDInterfaceVersion
negotiate.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
negotiate.restype = ctypes.c_int32
raise SystemExit(0 if negotiate(ctypes.byref(version)) == 0 else 1)
' "$vulkan_lib"; then
        ok "NVIDIA Vulkan ICD initializes"
    else
        warn "NVIDIA Vulkan ICD cannot initialize on this GPU; DexSim visual simulation requires a graphics/Vulkan-capable node"
    fi
else
    warn "NVIDIA Vulkan ICD library not found (driver installed without OpenGL/Vulkan files?); run scripts/setup_nvidia_userspace.sh on graphics nodes"
fi

if [[ -e "$UPSTREAM_ROOT/.git" ]]; then
    upstream_commit="$(git -C "$UPSTREAM_ROOT" rev-parse HEAD)"
    lock_commit="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["robosynchallenge"]["commit"])' "$PROJECT_ROOT/VERSION_LOCK.json")"
    [[ "$upstream_commit" == "$lock_commit" ]] && ok "RoboSynChallenge pinned at $upstream_commit" || warn "RoboSynChallenge HEAD $upstream_commit differs from lock $lock_commit"
    [[ -z "$(git -C "$UPSTREAM_ROOT" status --porcelain)" ]] && ok "RoboSynChallenge worktree clean" || warn "RoboSynChallenge worktree has local changes"
else
    bad "official repository missing at $UPSTREAM_ROOT"
fi

if [[ -e "$EMBODICHAIN_ROOT/.git" ]]; then
    emb_commit="$(git -C "$EMBODICHAIN_ROOT" rev-parse HEAD)"
    emb_tag="$(git -C "$EMBODICHAIN_ROOT" describe --tags --exact-match 2>/dev/null || true)"
    lock_emb_tag="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["embodichain"]["tag"])' "$PROJECT_ROOT/VERSION_LOCK.json")"
    [[ "$emb_tag" == "$lock_emb_tag" ]] && ok "EmbodiChain $emb_tag ($emb_commit)" || bad "EmbodiChain must be $lock_emb_tag; found '${emb_tag:-untagged}'"
else
    bad "EmbodiChain missing at $EMBODICHAIN_ROOT"
fi

for task in $(all_tasks); do
    if [[ -f "$UPSTREAM_ROOT/configs/$task/clear/gym_config.json" && -f "$UPSTREAM_ROOT/configs/$task/random/gym_config.json" ]]; then
        ok "task configs: $task"
    else
        bad "missing clear/random configs for $task"
    fi
done

if [[ -x "$CORE_ENV/bin/python" ]]; then
    if "$CORE_ENV/bin/python" -c 'import robosynchallenge, embodichain, embodichain_tasks, dexsim' >/dev/null 2>&1; then
        ok "core Python imports"
    else
        bad "core environment exists but imports fail; run setup_env.sh core"
    fi
else
    warn "core environment has not been created"
fi

if "$(python_for_core)" "$PROJECT_ROOT/scripts/validate_artifact_lock.py" >/dev/null; then
    ok "artifact lock covers 20 datasets and 10 released models"
else
    bad "artifact lock coverage or schema validation failed"
fi

for policy in act dp pi0 pi05; do
    policy_python="$UPSTREAM_ROOT/policy/$policy/.venv/bin/python"
    if [[ -x "$policy_python" ]]; then
        case "$policy" in
            act) import_probe='import torch, lerobot, dexsim' ;;
            dp) import_probe='import torch, lerobot, dexsim; from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy' ;;
            pi0|pi05) import_probe='import torch, jax, warp, dexsim, openpi.training.config' ;;
        esac
        if "$policy_python" -c "$import_probe" >/dev/null 2>&1; then
            ok "$policy policy environment and imports"
        else
            bad "$policy environment exists but imports fail; run setup_env.sh $policy"
        fi
    else
        warn "$policy policy environment not installed"
    fi
done

if [[ -d "$UPSTREAM_ROOT/policy/motus" ]]; then
    warn "Motus directory now exists upstream; audit the new interface before enabling it"
else
    ok "Motus correctly treated as unavailable (official tutorial is currently TODO)"
fi
if [[ -f "$UPSTREAM_ROOT/policy/smolvla/deploy_policy.py" ]]; then
    ok "SmolVLA adapter present upstream (10 released SmolVLA_sim_* checkpoints on the Hub)"
fi
if grep -q "evaluation_metrics.json" "$UPSTREAM_ROOT/scripts/eval_policy.py" 2>/dev/null; then
    ok "upstream evaluator writes evaluation_metrics.json (parse_eval_log.py v2 path)"
else
    warn "upstream evaluator predates metrics JSON; parse_eval_log.py falls back to legacy stdout parsing"
fi
if [[ -d "$PROJECT_ROOT/config/randomization" ]]; then
    ok "randomization profiles: $(find "$PROJECT_ROOT/config/randomization" -name gym_config.json | wc -l | tr -d ' ') generated"
else
    warn "no randomization profiles yet; run scripts/make_factorized_configs.py all"
fi

if $CHECK_NETWORK; then
    git ls-remote https://github.com/EDEM-AI/RoboSynChallenge.git HEAD >/dev/null 2>&1 \
        && ok "GitHub reachable" || warn "GitHub unreachable (SSH reverse proxy may be required)"
    curl -fsSL https://huggingface.co/api/models/RoboSynChallenge/ACT_sim_click_bell >/dev/null 2>&1 \
        && ok "Hugging Face reachable" || warn "Hugging Face unreachable"
fi

echo "summary: failures=$failures warnings=$warnings"
(( failures == 0 )) || exit 1
