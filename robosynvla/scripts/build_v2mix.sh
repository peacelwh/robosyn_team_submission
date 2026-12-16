#!/usr/bin/env bash
# Round-2 sim repo for the finals (sim-data v2, 11-04): the exact inputs of synth/all10_sim_plus3_D (official all10_sim +
# collected_rw + collected_wide) plus every complete batch in collected_fv2 (v2 randomization, source suffix _fv2) and
# collected_hbret (handle_basket retreat expert, _hbret), built with scripts/build_plus_dataset.sh (videos hard-linked).
# Re-runnable: build under a new name to fold in late batches, e.g.  bash scripts/build_v2mix.sh all10_sim_v2mix2
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.."
NAME="${1:-all10_sim_v2mix}"; L=data/lerobot_dataset
# collected_rw / collected_wide must still hold exactly plus3_D's batches, or the result is not plus3_D + v2
python3 - "$L" <<'PY'
import glob, json, sys
L = sys.argv[1]
ins = json.load(open(f"{L}/synth/all10_sim_plus3_D/robosyn_merge.json"))["inputs"]
for root in ("collected_rw", "collected_wide"):
    now = sorted(d.split("/lerobot_dataset/")[-1] for d in glob.glob(f"{L}/{root}/*/cobotmagic_Sim_*"))
    used = sorted(i.split("/lerobot_dataset/")[-1] for i in ins if f"/{root}/" in i)
    if now != used:
        sys.exit(f"{root} differs from all10_sim_plus3_D's inputs: +{sorted(set(now) - set(used))[:5]} -{sorted(set(used) - set(now))[:5]}")
print("plus3_D inputs unchanged:", sum(1 for i in ins if "/RoboSynChallenge/" in i), "official +", len(ins) - 10, "collected")
PY
bash scripts/build_plus_dataset.sh "$NAME" $L/collected_rw $L/collected_wide $L/collected_fv2 $L/collected_hbret
