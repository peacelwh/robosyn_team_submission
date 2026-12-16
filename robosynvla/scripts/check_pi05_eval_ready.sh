#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

GPU_ID="${1:-0}"
SMOKE="${2:-}"
MODEL="${ROBOSYN_MODEL_NAME:-click_bell_sim_seed1000_bs512_8gpu}"
CONFIG="${ROBOSYN_TRAIN_CONFIG:-pi05_base_robosynchallenge_full}"
CHECKPOINT_ID="${ROBOSYN_CHECKPOINT_ID:-10000}"
validate_gpu_ids "$GPU_ID"
[[ "$GPU_ID" != *,* ]] || die "exactly one GPU is required"
[[ -z "$SMOKE" || "$SMOKE" == --renderer-smoke ]] || \
    die "Usage: $0 [gpu] [--renderer-smoke]"

require_repo_layout
require_graphics_vulkan
[[ -x "$CORE_ENV/bin/python" ]] || die "core environment missing; run scripts/setup_env.sh pi05"
policy_python="$UPSTREAM_ROOT/policy/pi05/.venv/bin/python"
[[ -x "$policy_python" ]] || die "pi05 environment missing; run scripts/setup_env.sh pi05"
"$CORE_ENV/bin/python" -c "import robosynchallenge, embodichain, dexsim"
"$policy_python" -c "import jax, openpi.training.config, dexsim"

if [[ -n "${ROBOSYN_OPENPI_REMOTE_HOST:-}" ]]; then
    port="${ROBOSYN_OPENPI_REMOTE_PORT:-8000}"
    "$CORE_ENV/bin/python" - "$ROBOSYN_OPENPI_REMOTE_HOST" "$port" <<'PY'
import http.client
import sys

host, port = sys.argv[1], int(sys.argv[2])
connection = http.client.HTTPConnection(host, port, timeout=5)
connection.request("GET", "/healthz")
response = connection.getresponse()
body = response.read().decode("utf-8", "replace").strip()
if response.status != 200 or body != "OK":
    raise SystemExit(f"unexpected health response: status={response.status}, body={body!r}")
print(f"OK remote OpenPI server reachable: {host}:{port}")
PY
    mode="remote inference + local DexSim"
else
    checkpoint="$RUN_ROOT/pi05/checkpoints/$CONFIG/$MODEL/$CHECKPOINT_ID"
    if [[ ! -d "$checkpoint" && "$CHECKPOINT_ID" -gt 0 ]]; then
        checkpoint="$RUN_ROOT/pi05/checkpoints/$CONFIG/$MODEL/$((CHECKPOINT_ID - 1))"
    fi
    [[ -f "$checkpoint/params/_METADATA" && -f "$checkpoint/params/manifest.ocdbt" ]] || \
        die "local inference checkpoint missing: $checkpoint (run scripts/sync_openpi_checkpoint.sh)"
    norm_count="$(find "$checkpoint/assets" -type f -name norm_stats.json | wc -l)"
    [[ "$norm_count" == 1 ]] || die "expected one norm_stats.json in $checkpoint/assets, found $norm_count"
    mode="local inference + local DexSim"
fi

if [[ "$SMOKE" == --renderer-smoke ]]; then
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$CORE_ENV/bin/python" \
        "$PROJECT_ROOT/scripts/dexsim_renderer_smoke.py" \
        --project-root "$PROJECT_ROOT" --task click_bell --setting clear --gpu 0
fi

free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')"
note "PI0.5 evaluation readiness checks passed"
echo "mode=$mode"
echo "gpu=$GPU_ID free_mib=$free_mib"
echo "config=$CONFIG model=$MODEL checkpoint_id=$CHECKPOINT_ID"
