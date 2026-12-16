#!/usr/bin/env python3
"""Real-robot demos (10 Hz): per-step joint command deltas at human pace vs faster deployment speeds, and how far
the measured joint state lags the command.

speed 1.25 = human pace for our ts2 checkpoints (one command per demo frame); speed s replays s / 1.25 demo frames
per command (linear interpolation, as resample_chunk does).

    python tools/real_speed_lag.py <lerobot_root> [--out stats.json]
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_real_demos import resample, task_of  # noqa: E402

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
JOINTS = ["J1 waist", "J2 shoulder", "J3 elbow", "J4 forearm_roll", "J5 wrist_angle", "J6 wrist_rotate"]
SPEEDS = (1.25, 1.5)
KMAX = 10
Q = (50, 90, 99, 99.9, 100)


def load(root):
    prompts = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{root}/meta/tasks.jsonl")}
    for f in sorted(glob.glob(f"{root}/data/chunk-*/episode_*.parquet")):
        df = pd.read_parquet(f, columns=["action", "observation.qpos", "task_index"])
        yield (task_of(prompts[int(df["task_index"].iloc[0])]), np.stack(df["action"].to_numpy()).astype(np.float64),
               np.stack(df["observation.qpos"].to_numpy()).astype(np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    args = ap.parse_args()
    cmd_d = {s: defaultdict(list) for s in SPEEDS}     # joint name -> |command delta| per step
    task_d = {s: defaultdict(list) for s in SPEEDS}    # task -> max-over-arm-joints |delta| per step
    st_d = defaultdict(list)                           # joint -> |measured state delta| per frame
    lag_err = np.zeros((KMAX + 1, 14))                 # sum |a[t] - s[t+k]| over moving frames
    lag_n = np.zeros(KMAX + 1)
    ep_k = defaultdict(list)                           # task -> best k per episode (arm joints pooled)
    track = []                                         # (|a[t]-s[t]|, command speed per frame) for arm joints
    exact = 0
    nframes = 0
    for task, a, s in load(args.root):
        for sp in SPEEDS:
            c = resample(a.astype(np.float32), sp / 1.25).astype(np.float64)
            d = np.abs(np.diff(c, axis=0))
            for j, dim in enumerate(ARM):
                cmd_d[sp][JOINTS[j % 6]].append(d[:, dim])
            task_d[sp][task].append(d[:, ARM].max(1))
        ds = np.abs(np.diff(s, axis=0))
        for j, dim in enumerate(ARM):
            st_d[JOINTS[j % 6]].append(ds[:, dim])
        T = len(a)
        moving = np.abs(np.diff(a[:, ARM], axis=0)).max(1) > 0.005           # frames where the command moves
        e_ep = []
        for k in range(KMAX + 1):
            m = moving[: T - 1 - k] if k else moving[: T - 1]
            n = min(len(m), T - k)
            err = np.abs(a[:n] - s[k:k + n])
            lag_err[k] += err[m[:n]].sum(0)
            lag_n[k] += m[:n].sum()
            e_ep.append(err[m[:n]][:, ARM].mean() if m[:n].any() else np.inf)
        ep_k[task].append(int(np.argmin(e_ep)))
        exact += int((np.abs(a[:-1, ARM] - s[1:, ARM]).max(1) < 1e-6).sum())
        nframes += T - 1
        v = np.abs(a[2:, ARM] - a[:-2, ARM]) / 2                              # command speed, rad per frame
        e = np.abs(a[1:-1, ARM] - s[1:-1, ARM])
        track.append(np.stack([e.ravel(), v.ravel()], 1))
    out = {}
    print("## per-step arm command delta |a[t+1]-a[t]| (rad), left+right pooled, all frames incl. still ones")
    print("| joint | " + " | ".join(f"{sp}: p{q}" for sp in SPEEDS for q in Q) + " | measured state p99 / max |")
    for jn in JOINTS:
        row = []
        for sp in SPEEDS:
            x = np.concatenate(cmd_d[sp][jn])
            row += [np.percentile(x, q) for q in Q]
        y = np.concatenate(st_d[jn])
        out[jn] = dict(cmd={sp: [float(np.percentile(np.concatenate(cmd_d[sp][jn]), q)) for q in Q] for sp in SPEEDS},
                       state=[float(np.percentile(y, 99)), float(y.max())])
        print(f"| {jn} | " + " | ".join(f"{v:.3f}" for v in row) + f" | {np.percentile(y, 99):.3f} / {y.max():.3f} |")
    print("\n## per task, max over arm joints per step: p99 / p99.9 / max at each speed; share of 1.5 steps above the "
          "task's human-pace max")
    for t in sorted(task_d[1.25]):
        h = np.concatenate(task_d[1.25][t]); f = np.concatenate(task_d[1.5][t])
        above = float((f > h.max()).mean())
        out.setdefault("tasks", {})[t] = dict(h=[float(np.percentile(h, 99)), float(np.percentile(h, 99.9)), float(h.max())],
                                              f=[float(np.percentile(f, 99)), float(np.percentile(f, 99.9)), float(f.max())],
                                              above=above, best_k=ep_k[t])
        print(f"{t:22s} 1.25: {np.percentile(h, 99):.3f} / {np.percentile(h, 99.9):.3f} / {h.max():.3f}   "
              f"1.5: {np.percentile(f, 99):.3f} / {np.percentile(f, 99.9):.3f} / {f.max():.3f}   above {100 * above:.2f}%   "
              f"best lag k per episode median {np.median(ep_k[t]):.0f} (p10 {np.percentile(ep_k[t], 10):.0f}, p90 {np.percentile(ep_k[t], 90):.0f})")
    print("\n## lag: mean |a[t] - s[t+k]| over moving frames, per joint (left J1..J6, L grip, right J1..J6, R grip)")
    me = lag_err / lag_n[:, None]
    for k in range(KMAX + 1):
        print(f"k={k:2d} arm mean {me[k, ARM].mean():.4f}  grip L/R {me[k, 6]:.4f} {me[k, 13]:.4f}  per joint "
              + " ".join(f"{x:.3f}" for x in me[k, ARM]))
    print("best k per dim:", {i: int(np.argmin(me[:, i])) for i in range(14)})
    print(f"frames with a[t] == s[t+1] exactly (arm): {exact}/{nframes}")
    tr = np.concatenate(track)
    print("\n## tracking error |a[t]-s[t]| vs command speed (rad/frame), arm joints pooled")
    edges = [0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 1]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (tr[:, 1] >= lo) & (tr[:, 1] < hi)
        if m.sum():
            e = tr[m, 0]
            print(f"speed [{lo:.3f},{hi:.3f}) n={m.sum():7d}  err p50 {np.median(e):.4f} p90 {np.percentile(e, 90):.4f}  "
                  f"err/speed p50 {np.median(e / np.maximum(tr[m, 1], 1e-9)):.2f} frames")
    out["lag_curve"] = me.tolist()
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
