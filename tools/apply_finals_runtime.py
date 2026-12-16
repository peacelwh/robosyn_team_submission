#!/usr/bin/env python3
"""Apply the finals (real robot) per-task runtime parameters to a robosyn_team task manifest.

    python tools/apply_finals_runtime.py IN.json OUT.json            # real robot: speed + runtime guards
    python tools/apply_finals_runtime.py IN.json OUT.json --sim      # simulation check: speed 1, sim step limits

Only usr_args.speed and usr_args.runtime are written (and usr_args.watchdog is removed: the prelim pipette
deadline retry was tuned on simulation step counts); checkpoints, revisions and everything else are kept.
See docs/finals_runtime_guards.md for where the numbers come from.
"""
import argparse
import json

# speed: 1.25 = human demonstration pace on the real robot (ts2 models: one model step = 0.08 s of demo)
SPEED = dict(item_assembly=1.25, manipulate_pipette=1.25, sample_loading=1.25, water_pouring=1.25,
             handle_basket=1.5, items_handover=1.5, drawer_open_place=1.5, mixer_operating=1.5,
             table_rearrangement=1.5, click_bell=1.5)
SIM_STEP_LIMIT = dict(handle_basket=500, item_assembly=500, items_handover=350, manipulate_pipette=1000,
                      water_pouring=500, click_bell=361, table_rearrangement=361, drawer_open_place=900,
                      mixer_operating=500, sample_loading=500)
STALL = dict(steps=50, eps=0.01, backoff=40, stride=2, max_retries=2, min_motion=0.2, release_guard=30)
# Absolute clip of the arm joint commands to the simulation URDF limits.  Organisers, 2026-11-08: "follow the
# simulation for the joint limits; joint5 in the simulation is now ±75 deg and the other joints are basically
# aligned with the evaluation robot".  Values: RoboSynChallenge assets/CobotMagicArm/CobotMagicWithGripperV100.urdf
# at 45d9b9c (2026-11-08; joint6 = ±2.988 rad since a485f91), the same for both arms, minus 0.1 deg of margin.
# The released demos exceed these by up to 2.3 deg on J4 (±102.3 vs ±100 deg), 0.3 deg on J5 and ~2 deg past the
# J2/J3 end stops, so a few demo commands are clipped by that much (tools/replay_real_demos.py reports it).
URDF_LIMITS = dict(waist=(-2.618, 2.618), shoulder=(0.0, 3.14), elbow=(-2.967, 0.0), forearm_roll=(-1.745, 1.745),
                   wrist_angle=(-1.30, 1.30), wrist_rotate=(-2.988, 2.988))
LIMIT_MARGIN = 0.0017                                                  # 0.1 deg
JOINT_LIMITS = {j: [round(lo + LIMIT_MARGIN, 4), round(hi - LIMIT_MARGIN, 4)] for j, (lo, hi) in URDF_LIMITS.items()}


def runtime_for(task: str, sim: bool, joint_limits: bool = True) -> dict:
    runtime = dict(step_budget=SIM_STEP_LIMIT[task] if sim else 1000, min_attempt=60 if sim else 100,
                   seam_steps=5, max_joint_step=0.15, stall=dict(STALL))
    if joint_limits:
        runtime["joint_limits"] = dict(JOINT_LIMITS)
    return runtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--sim", action="store_true", help="simulation check: speed 1.0 and the sim step limits")
    ap.add_argument("--no-stall", action="store_true", help="leave the stall watchdog out")
    ap.add_argument("--no-joint-limits", action="store_true", help="leave the absolute joint clip out")
    args = ap.parse_args()
    manifest = json.load(open(args.inp))
    for task, spec in manifest["tasks"].items():
        if spec.get("family") not in ("pi05", "pi0"):
            continue
        usr = spec.setdefault("usr_args", {})
        usr.pop("watchdog", None)
        usr["speed"] = 1.0 if args.sim else SPEED[task]
        usr["runtime"] = runtime_for(task, args.sim, joint_limits=not args.no_joint_limits)
        if args.no_stall:
            usr["runtime"].pop("stall")
    json.dump(manifest, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {args.out} ({'sim' if args.sim else 'real robot'})")


if __name__ == "__main__":
    main()
