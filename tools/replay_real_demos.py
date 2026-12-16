#!/usr/bin/env python3
"""Feed the released real-robot demonstrations through RuntimeGuard as if they were the policy's commands.

Each demo (10 Hz, human pace) is resampled to the task's deployment speed (speed 1.25 = human pace, so a demo is
replayed at speed / 1.25 frames per step), cut into 50/speed-step chunks like the runtime, and sent through
prepare/record/check_stall.  Reports how often the per-step limit binds on human motion, how often the J5/J6 joint limits clip a demo
command (never, if the limits are the real robot's), the largest chunk-seam jump, and every stall-watchdog
decision (a successful demo should never trigger a recovery).

    python tools/replay_real_demos.py <lerobot_root> [--speed-json '{"task": speed}']
"""
import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.robosyn_team.runtime_guards import ARM_DIMS, RuntimeGuard  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_finals_runtime import SPEED, runtime_for  # noqa: E402

TASK_BY_PROMPT = {
    "Pick the fork": "table_rearrangement", "Click the bell": "click_bell", "Pick the cup": "water_pouring",
    "Pick the bottle": "handle_basket", "Pick up the pen": "items_handover", "Open the drawer": "drawer_open_place",
    "Pick the beaker": "mixer_operating", "Pick up two centrifuge": "item_assembly", "Use the pipette": "manipulate_pipette",
    "Pick up the test tube": "sample_loading"}


def task_of(prompt):
    return next(t for p, t in TASK_BY_PROMPT.items() if prompt.startswith(p))


def resample(actions, factor):
    t = np.arange(0.0, len(actions) - 1 + 1e-6, factor)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(actions) - 1)
    w = (t - lo)[:, None]
    return ((1 - w) * actions[lo] + w * actions[hi]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--max-joint-step", type=float, default=None)
    args = ap.parse_args()
    prompts = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{args.root}/meta/tasks.jsonl")}
    per = defaultdict(lambda: Counter())
    events = defaultdict(Counter)
    seam = defaultdict(list)
    clip_max = defaultdict(list)
    steps_used = defaultdict(list)
    for f in sorted(glob.glob(f"{args.root}/data/chunk-*/episode_*.parquet")):
        df = pd.read_parquet(f, columns=["action", "observation.qpos", "task_index"])
        task = task_of(prompts[int(df["task_index"].iloc[0])])
        speed = SPEED[task]
        cfg = runtime_for(task, sim=False)
        if args.max_joint_step is not None:
            cfg["max_joint_step"] = args.max_joint_step
        guard = RuntimeGuard(**cfg)
        cmds = resample(np.stack(df["action"].to_numpy()).astype(np.float32), speed / 1.25)
        state = np.stack(df["observation.qpos"].to_numpy()).astype(np.float32)[0]
        chunk = max(1, int(round(50 / speed)))
        recovered = False
        for start in range(0, len(cmds), chunk):
            out = guard.prepare(cmds[start:start + chunk], state)
            for a in out:
                guard.record(a)
                if guard.check_stall() is not None:
                    recovered = True
            state = guard.last_cmd
        c = per[task]
        c["episodes"] += 1
        c["steps"] += guard.steps
        c["limited_steps"] += guard.stats["limited_steps"]
        c["eps_limited"] += guard.stats["limited_steps"] > 0
        c["clipped_steps"] += guard.stats["clipped_steps"]
        c["eps_clipped"] += guard.stats["clipped_steps"] > 0
        clip_max[task].append(guard.stats["clip_max"])
        c["stall_recoveries"] += guard.stats["recoveries"]
        c["eps_with_recovery"] += recovered
        c["holds"] += guard.stats["holds"]
        for e in guard.stats["events"]:
            events[task][e[0]] += 1
        seam[task].append(guard.stats["seam_jump_max"])
        steps_used[task].append(guard.steps)
    print(f"{'task':22s} speed eps  steps(p50/p90/max)  limited%  eps_lim  clipped  eps_clip  clip_max  recov  eps_recov"
          f"  holds  seam_max  events")
    for task in sorted(per):
        c = per[task]
        s = np.array(steps_used[task])
        print(f"{task:22s} {SPEED[task]:4.2f} {c['episodes']:4d}  {int(np.median(s)):4d}/{int(np.quantile(s, .9)):4d}/{s.max():4d}"
              f"  {100 * c['limited_steps'] / c['steps']:7.3f}  {c['eps_limited']:6d}  {c['clipped_steps']:7d}  {c['eps_clipped']:8d}"
              f"  {max(clip_max[task]):8.4f}  {c['stall_recoveries']:5d}  {c['eps_with_recovery']:8d}"
              f"  {c['holds']:5d}  {max(seam[task]):7.3f}  {dict(events[task])}")


if __name__ == "__main__":
    main()
