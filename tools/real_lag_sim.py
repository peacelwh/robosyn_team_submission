#!/usr/bin/env python3
"""Closed-loop replay of the real demos through RuntimeGuard with an arm that lags its commands.

In the released real data the action is the next measured state (a[t] == s[t+1] in every frame), so the demos say
nothing about how far the arm lags a position command; this models it instead.  The policy is perfect imitation
anchored on the measured state (pi0.5 predicts actions relative to the state at inference): a chunk issued at demo
frame p is  s + (A(p + j f) - S(p))  for the arm joints, j < 50/speed, f = speed/1.25 demo frames per command;
grippers absolute.  The arm then follows the commands as
  ideal    s[t+1] = c[t]                          (what the data implies)
  delayN   s[t+1] = c[t-N+1]                      (pure delay of N frames)
  vcapV    s[t+1] = s[t] + clip(c[t] - s[t], +-V)  (joint speed limited to V rad per 0.1 s step)
For each arm model x speed x guards (off = plain chunks, on = the real-robot runtime of apply_finals_runtime;
--seam 0,... adds runs with that runtime but seam_steps overridden)
it reports the seam: the step from the last command to the new chunk (p50) and how far that step breaks from the
previous command velocity (p99 / max), the largest per-step change of the
commands sent, the arm's largest per-step change in velocity (jerk proxy), how often the 0.15 limit changed a
command, how often the speed cap bound, and every stall-watchdog event (all demos succeeded, so any recovery is
a false trigger).

    python tools/real_lag_sim.py <lerobot_root> [--every N] [--seam 0]
"""
import argparse
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy.robosyn_team.runtime_guards import ARM_DIMS, RuntimeGuard  # noqa: E402
from apply_finals_runtime import runtime_for  # noqa: E402
from real_speed_lag import load  # noqa: E402

ARM = np.array(ARM_DIMS)
MODELS = ("ideal", "delay2", "delay3", "vcap0.08", "vcap0.05")
EPS = []


def interp(X, x):
    x = np.clip(x, 0, len(X) - 1)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, len(X) - 1)
    w = (x - lo)[:, None]
    return (1 - w) * X[lo] + w * X[hi]


def run_episode(task, A, S, model, speed, guards):
    f = speed / 1.25
    n = max(1, int(round(50 / speed)))
    runtime = None if guards is False else runtime_for(task, sim=False)   # guards: False, True or a seam_steps value
    if runtime is not None and guards is not True:
        runtime["seam_steps"] = guards
    guard = RuntimeGuard(**runtime) if runtime else None
    s = S[0].copy()
    sent = []                                   # commands sent, for the delay model
    states = [s.copy()]
    seam, seam_x, steps_d, capped, track = [], [], [], 0, []
    last = prev = None
    p = 0.0
    events = Counter()
    while p < len(A) - 1 and len(sent) < 1000:
        xs = p + f * np.arange(n)
        chunk = interp(A, xs)
        chunk[:, ARM] = s[ARM] + chunk[:, ARM] - interp(S, np.array([p]))[0, ARM]
        if last is not None:
            seam.append(float(np.abs(chunk[0, ARM] - last[ARM]).max()))
            if prev is not None:      # against the command the previous velocity would have given next
                seam_x.append(float(np.abs(chunk[0, ARM] - 2 * last[ARM] + prev[ARM]).max()))
        out = guard.prepare(chunk, s) if guard else chunk
        queue = list(out)
        done = 0
        while queue:
            c = np.asarray(queue.pop(0), np.float64)
            if last is not None:
                steps_d.append(float(np.abs(c[ARM] - last[ARM]).max()))
            sent.append(c)
            prev, last = last, c
            nxt = s.copy()
            nxt[[6, 13]] = c[[6, 13]]
            if model == "ideal":
                nxt[ARM] = c[ARM]
            elif model.startswith("delay"):
                d = int(model[5:])
                nxt[ARM] = sent[max(0, len(sent) - d)][ARM]
            else:
                v = float(model[4:])
                dlt = c[ARM] - s[ARM]
                capped += bool(np.any(np.abs(dlt) > v + 1e-9))
                nxt[ARM] = s[ARM] + np.clip(dlt, -v, v)
            track.append(float(np.abs(c[ARM] - nxt[ARM]).max()))
            s = nxt
            states.append(s.copy())
            if guard:
                guard.record(c.astype(np.float32), s.astype(np.float32))
                plan = guard.check_stall()
                if plan is not None:
                    queue = list(plan)          # the rest of the chunk is dropped, as in eval()
                    events["recovery"] += 1
                    continue
            done += 1
            if len(sent) >= 1000:
                break
        p += done * f
    if guard:
        for e in guard.stats["events"]:
            events[e[0]] += 1
    st = np.array(states)[:, ARM]
    acc = np.abs(np.diff(st, 2, axis=0)).max(1) if len(st) > 2 else np.zeros(1)
    return dict(seam=seam, seam_x=seam_x, steps_d=steps_d, capped=capped, n=len(sent), track=track, acc=acc.tolist(),
                limited=guard.stats["limited_steps"] if guard else 0, events=events)


def run_config(cfg):
    model, speed, guards = cfg
    agg = dict(seam=[], seam_x=[], steps_d=[], track=[], acc=[], capped=0, n=0, limited=0, events=Counter())
    for task, A, S in EPS:
        r = run_episode(task, A, S, model, speed, guards)
        for k in ("seam", "seam_x", "steps_d", "track", "acc"):
            agg[k] += r[k]
        for k in ("capped", "n", "limited"):
            agg[k] += r[k]
        agg["events"].update(r["events"])
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else 0.0
    return (model, speed, guards, q(agg["seam"], 50), q(agg["seam_x"], 99), max(agg["seam_x"] or [0]),
            q(agg["steps_d"], 99.9), max(agg["steps_d"] or [0]), q(agg["acc"], 99.9), max(agg["acc"]),
            agg["limited"] / agg["n"], agg["capped"] / agg["n"], q(agg["track"], 99), dict(agg["events"]))


def main():
    global EPS
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--seam", default="", help="comma-separated seam_steps overrides, run in addition to off / on")
    args = ap.parse_args()
    EPS = list(load(args.root))[::args.every]
    seams = [int(x) for x in args.seam.split(",") if x]
    cfgs = [(m, sp, g) for m in MODELS for sp in (1.25, 1.5) for g in [False, True] + seams]
    with Pool(args.procs) as pool:
        rows = pool.map(run_config, cfgs)
    print(f"{len(EPS)} demos")
    print("| arm model | speed | guards | seam: step to new chunk p50; break vs previous velocity p99 / max | cmd step p99.9 / max | arm accel p99.9 / max |"
          " limited | speed cap bound | lag p99 | watchdog events |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {'off' if r[2] is False else 'on' if r[2] is True else f'on, seam {r[2]}'} | {r[3]:.3f} / {r[4]:.3f} / {r[5]:.3f} | {r[6]:.3f} / {r[7]:.3f} |"
              f" {r[8]:.3f} / {r[9]:.3f} | {100 * r[10]:.2f}% | {100 * r[11]:.2f}% | {r[12]:.3f} | {r[13] or '-'} |")


if __name__ == "__main__":
    main()
