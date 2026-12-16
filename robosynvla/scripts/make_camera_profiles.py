#!/usr/bin/env python3
"""Stress profiles for the cam_high position randomization proposed in upstream PR #63.

cam_high is a look-at camera; EmbodiChain's randomize_camera_extrinsics ignores
pos_range/euler_range for it, so in the released `random` configs the overhead camera
never moves (organiser Q&A item 1, issue #62).  PR #63 adds
  eye_range = [[0.0, -0.02, 0.0], [0.02, 0.02, 0.02]]
and the organisers are deciding whether the final evaluation will use it.  This writes
project profiles that apply it (and a scaled version) on top of the official `random`
config, so candidate policies can be stress-tested before the decision:

    python scripts/make_camera_profiles.py                 # random_cam_eye, random_cam_eye_x2
    bash scripts/eval_sweep.sh <export> <label> random_cam_eye 20

The camera draw here uses EmbodiChain's unmodified randomizer (global RNG), so a
seed's scene differs from `random`; the comparison is distributional, not paired.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PR63_EYE = [[0.0, -0.02, 0.0], [0.02, 0.02, 0.02]]


def official_tasks() -> list[str]:
    with (ROOT / "config" / "tasks.tsv").open(newline="") as handle:
        return [r[0] for r in csv.reader(handle, delimiter="\t")
                if r and not r[0].startswith("#") and r[2].startswith("RoboSynChallenge/")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0])
    args = parser.parse_args()
    for task in official_tasks():
        base = json.loads((ROOT / "upstream" / "configs" / task / "random" / "gym_config.json").read_text())
        event = base.get("env", {}).get("events", {}).get("random_camera_high_extrinsics")
        if event is None:
            raise SystemExit(f"{task}: no random_camera_high_extrinsics event in the random config")
        for scale in args.scales:
            cfg = copy.deepcopy(base)
            params = cfg["env"]["events"]["random_camera_high_extrinsics"]["params"]
            params["eye_range"] = [[v * scale for v in PR63_EYE[0]], [v * scale for v in PR63_EYE[1]]]
            name = "random_cam_eye" if scale == 1.0 else f"random_cam_eye_x{scale:g}"
            out = ROOT / "config" / "randomization" / task / name / "gym_config.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(cfg, indent=4) + "\n")
            print(f"{task}: {name} eye_range={params['eye_range']}")


if __name__ == "__main__":
    main()
