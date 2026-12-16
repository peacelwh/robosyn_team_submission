#!/usr/bin/env bash
# Python 3.12 worker environment for the official SmolVLA adapter (policy/smolvla).
# The adapter tracks LeRobot main, which requires Python >= 3.12 and a processor
# API newer than the LeRobot 0.4.4 release used by the core environment.
#   bash scripts/setup_smolvla_env.sh [lerobot_git_ref]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
REF="${1:-main}"
ENV_DIR="$PROJECT_ROOT/.conda/smolvla"
SRC="$PROJECT_ROOT/data/cache/src/lerobot-main"
PYPI_INDEX="${ROBOSYN_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
command -v conda >/dev/null || die "conda is required"
if [[ ! -d "$SRC/.git" ]]; then
    git clone --depth 1 --branch "$REF" https://github.com/huggingface/lerobot.git "$SRC"
fi
[[ -x "$ENV_DIR/bin/python" ]] || conda create -y -p "$ENV_DIR" python=3.12 pip \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge --override-channels
"$ENV_DIR/bin/python" -m pip install -q -i "$PYPI_INDEX" --upgrade pip
"$ENV_DIR/bin/python" -m pip install -i "$PYPI_INDEX" -e "$SRC[smolvla]"
# LeRobot main pulls the newest torch (cu130), which needs driver >= 580; the
# nodes run driver 535 (CUDA 12.2), so pin a CUDA 12.6 build afterwards.
TORCH_INDEX="${ROBOSYN_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
"$ENV_DIR/bin/python" -m pip install --index-url "$TORCH_INDEX" "torch==2.7.1" "torchvision==0.22.1"
"$ENV_DIR/bin/python" -c "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; from lerobot.processor import policy_action_to_transition; import torch, lerobot; print('smolvla worker env OK', lerobot.__version__, torch.__version__, torch.cuda.is_available())"
note "SmolVLA worker python: $ENV_DIR/bin/python (LeRobot $(git -C "$SRC" rev-parse --short HEAD)); eval.sh picks it up automatically"
