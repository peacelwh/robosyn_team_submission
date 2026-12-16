#!/usr/bin/env bash
# Convert a LeRobot 3.0 dataset to 2.1 (needed by PI0/PI0.5) with the official script.
#
#   bash scripts/convert_dataset.sh <dataset_dir>
#
# The converted dataset keeps the same directory name; the original is renamed
# <name>_v3.0 (official behaviour of scripts/convert_lerobot3.0_to_2.1.py).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
DS="${1:-}"
[[ -n "$DS" && -f "$DS/meta/info.json" ]] || die "Usage: $0 <lerobot_dataset_dir>"
DS="$(cd "$DS" && pwd)"
version="$("$(python_for_core)" -c 'import json,sys; print(json.load(open(sys.argv[1]))["codebase_version"])' "$DS/meta/info.json")"
[[ "$version" == v3.0 ]] || die "dataset is $version, expected v3.0"
note "converting $DS (v3.0 -> v2.1)"
(cd "$UPSTREAM_ROOT" && "$(python_for_core)" scripts/convert_lerobot3.0_to_2.1.py --repo-id "$(basename "$DS")" --root "$(dirname "$DS")")
"$(python_for_core)" -c 'import json,sys; i=json.load(open(sys.argv[1])); print("converted:", i["codebase_version"], "episodes", i["total_episodes"])' "$DS/meta/info.json"
