#!/usr/bin/env bash
# Build the GitHub submission directory from a task manifest.
#
#   bash scripts/package_submission.sh <task_manifest.json> <out_dir>
#
# <out_dir>/policy/robosyn_team/ is the adapter (no local checkpoints/caches) with the
# given manifest as task_checkpoints.json, plus README.md.  The adapter is taken from
# submission_finals/ (finals package: runtime_guards.py, joint limits, step budget);
# set SUBMISSION_SRC=<dir> to package another tree (e.g. the preliminary submission/).
# With a manifest whose every task pins hf_repo + hf_revision the package is validated
# with --strict (the organisers' machine has only the Hugging Face checkpoints).  A
# SHA256SUMS file lists the packaged files.  Push <out_dir> to the team repository and
# add the organisers' GitHub account as collaborator (see docs/RUNBOOK_2026-09.md §6.95).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
MANIFEST="${1:?task manifest}"; OUT="${2:?output directory}"
[[ -f "$MANIFEST" ]] || die "manifest not found: $MANIFEST"
[[ ! -e "$OUT" ]] || die "output exists: $OUT"
SUB="${SUBMISSION_SRC:-$PROJECT_ROOT/submission_finals}"
SRC="$SUB/policy/robosyn_team"
[[ -d "$SRC" ]] || die "adapter directory not found: $SRC"
FILES=(__init__.py deploy_policy.py deploy_policy.yml download_checkpoints.sh eval.sh pi05_runtime.py setup_env.sh)
[[ -f "$SRC/runtime_guards.py" ]] && FILES+=(runtime_guards.py)
mkdir -p "$OUT/policy/robosyn_team"
for f in "${FILES[@]}"; do
    cp -p "$SRC/$f" "$OUT/policy/robosyn_team/$f"
done
cp "$MANIFEST" "$OUT/policy/robosyn_team/task_checkpoints.json"
cp "$SUB/README.md" "$OUT/README.md"
chmod +x "$OUT/policy/robosyn_team/eval.sh" "$OUT/policy/robosyn_team/download_checkpoints.sh" "$OUT/policy/robosyn_team/setup_env.sh"
strict=()
if "$CORE_ENV/bin/python" - "$MANIFEST" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); d = m.get("defaults", {})
ok = all({**d, **s}.get("hf_repo") and {**d, **s}.get("hf_revision") for s in m["tasks"].values())
raise SystemExit(0 if ok else 1)
PY
then strict=(--strict); fi
"$CORE_ENV/bin/python" "$PROJECT_ROOT/scripts/validate_submission.py" --package "$OUT/policy/robosyn_team" "${strict[@]}"
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
note "packaged $OUT from $SRC (${strict[*]:-non-strict: manifest has local or unpinned checkpoints})"
