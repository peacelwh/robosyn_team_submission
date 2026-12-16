#!/usr/bin/env bash
# Precompute (and validate) the mixed sim+real norm asset that scripts/train.sh would compute at launch for
# ROBOSYN_DATA_DOMAIN=mixed, so a stage-C run can start without the ~30 min norm pass. Mirrors train.sh exactly
# (asset id, openpi_mixed_norm_stats.py arguments, validate_norm_asset.py); train.sh then logs "reuse normalization stats".
#   bash scripts/precompute_mixed_norm.sh <sim_repo> <real_split_manifest> <split_seed> [real_ratio=0.5] [real_time_scale=2] [gpu=0]
#   e.g. bash scripts/precompute_mixed_norm.sh synth/all10_sim_v2mix data/splits/all10/real_all_seed1002.json 1002
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$PROJECT_ROOT"
SIM="${1:?sim repo, e.g. synth/all10_sim_v2mix}"; MAN="$(realpath "${2:?real split manifest}")"; SEED="${3:?split seed}"
RATIO="${4:-0.5}"; TS="${5:-2}"; GPU="${6:-0}"
CONFIG="${ROBOSYN_TRAIN_CONFIG:-pi05_base_robosynchallenge_full}"; REAL=synth/all10_real_joint14legacy
POLICY_ROOT="$UPSTREAM_ROOT/policy/pi05"; POLICY_PYTHON="$POLICY_ROOT/.venv/bin/python"; ASSETS="$RUN_ROOT/pi05/assets"
[[ -f "$DATA_ROOT/$SIM/meta/info.json" ]] || die "not a LeRobot dataset: $DATA_ROOT/$SIM"
ID="${SIM}__mix_real${RATIO//./p}_train_seed${SEED}"
[[ "$TS" == 1 || "$TS" == 1.0 ]] || ID="${ID}_ts${TS//./p}"
NORM="$ASSETS/$CONFIG/$ID/norm_stats.json"
[[ ! -e "$NORM" ]] || die "$NORM exists (train.sh would reuse it; delete it first to recompute)"
note "mixed norm asset $ID (manifest $MAN, ratio $RATIO, ts $TS)"
cd "$POLICY_ROOT"; export HF_LEROBOT_HOME="$DATA_ROOT" CUDA_VISIBLE_DEVICES="$GPU"
"$POLICY_PYTHON" "$PROJECT_ROOT/scripts/openpi_mixed_norm_stats.py" --policy-root "$POLICY_ROOT" --config-name "$CONFIG" \
    --sim-repo-id "$SIM" --sim-dir "$DATA_ROOT/$SIM" --real-repo-id "$REAL" --real-dir "$DATA_ROOT/$REAL" \
    --real-split "$MAN" --split train --real-ratio "$RATIO" --asset-id "$ID" --assets-base-dir "$ASSETS" --seed "$SEED" --real-time-scale "$TS"
"$POLICY_PYTHON" "$PROJECT_ROOT/scripts/validate_norm_asset.py" --norm-file "$NORM" --data-domain mixed \
    --split-manifest "$MAN" --split train --real-ratio "$RATIO" --real-time-scale "$TS"
echo "MIXED_NORM_READY $ID"
