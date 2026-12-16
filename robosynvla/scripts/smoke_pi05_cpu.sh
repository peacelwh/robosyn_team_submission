#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POLICY="${1:-pi05}"
case "$POLICY" in pi0|pi05) ;; *) die "Usage: $0 [pi0|pi05]" ;; esac
[[ "$POLICY" == pi0 ]] && DEBUG_CONFIG=debug || DEBUG_CONFIG=debug_pi05
POLICY_ROOT="$UPSTREAM_ROOT/policy/$POLICY"
POLICY_PYTHON="$POLICY_ROOT/.venv/bin/python"
[[ -x "$POLICY_PYTHON" ]] || die "Run setup_env.sh $POLICY first"

mkdir -p "$PROJECT_ROOT/data/tmp"
SMOKE_DIR="$(mktemp -d "$PROJECT_ROOT/data/tmp/${POLICY}-cpu-smoke.XXXXXX")"
cleanup() {
    case "$SMOKE_DIR" in
        "$PROJECT_ROOT"/data/tmp/"$POLICY"-cpu-smoke.*) rm -rf -- "$SMOKE_DIR" ;;
        *) echo "WARN: refusing to remove unexpected smoke path: $SMOKE_DIR" >&2 ;;
    esac
}
trap cleanup EXIT

note "$POLICY CPU smoke: two optimization steps plus a temporary Orbax checkpoint"
note "temporary directory: $SMOKE_DIR (expect roughly 7 GiB peak disk usage)"
cd "$POLICY_ROOT"
JAX_PLATFORMS=cpu \
JAX_NUM_CPU_DEVICES=1 \
OMP_NUM_THREADS="${ROBOSYN_SMOKE_CPU_THREADS:-2}" \
XLA_FLAGS="--xla_force_host_platform_device_count=1" \
WANDB_MODE=disabled \
nice -n 15 "$POLICY_PYTHON" "$PROJECT_ROOT/scripts/openpi_train.py" "$POLICY_ROOT" "$DEBUG_CONFIG" \
    --num-train-steps 2 \
    --num-workers 0 \
    --checkpoint-base-dir "$SMOKE_DIR/checkpoints" \
    --exp-name "robosyn_${POLICY}_cpu_smoke" \
    --overwrite

echo "${POLICY^^}_CPU_TRAIN_SMOKE=OK steps=2"
