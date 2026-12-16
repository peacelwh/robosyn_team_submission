"""Per-task statistics of a LeRobot v2.1 joint14 dataset: gripper ranges, J5/J6 ranges, per-step deltas,
end-of-episode behaviour (stillness, distance to start pose) and the longest mid-episode still run."""
import json, sys, glob, os
import numpy as np, pandas as pd

root = sys.argv[1]; STATE_COL = os.environ.get("STATE_COL", "observation.qpos"); eps_limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{root}/meta/tasks.jsonl")}
per = {}
files = sorted(glob.glob(f"{root}/data/chunk-*/episode_*.parquet"))
if eps_limit < 10**9:   # sample eps_limit episodes per task (episodes.jsonl order)
    by_task = {}
    for l in open(f"{root}/meta/episodes.jsonl"):
        e = json.loads(l); by_task.setdefault(e["tasks"][0], []).append(e["episode_index"])
    rng = np.random.default_rng(0); keep = set()
    for t, idx in by_task.items():
        keep.update(rng.choice(idx, min(eps_limit, len(idx)), replace=False).tolist())
    files = [f for f in files if int(os.path.basename(f)[8:14]) in keep]
ARM = [0,1,2,3,4,5,7,8,9,10,11,12]
for f in files:
    df = pd.read_parquet(f, columns=["action", STATE_COL, "task_index"])
    a = np.stack(df["action"].to_numpy()).astype(np.float64)
    s = np.stack(df[STATE_COL].to_numpy()).astype(np.float64)
    if s.shape[1] == 32:
        s = s[:, list(range(7)) + list(range(16, 23))]
    t = tasks[int(df["task_index"].iloc[0])]
    d = per.setdefault(t, dict(a=[], s=[], da=[], n=[], end_still=[], start_end=[], max_still=[], seam=[], cmd_minus_state=[]))
    d["a"].append(a); d["s"].append(s); d["n"].append(len(a))
    da = np.abs(np.diff(a, axis=0)); d["da"].append(da)
    still = da[:, ARM].max(1) < 0.002     # rad per frame
    # trailing still run
    k = 0
    for v in still[::-1]:
        if not v: break
        k += 1
    d["end_still"].append(k)
    # longest still run excluding first/last 10% of the episode
    lo, hi = int(0.1 * len(still)), int(0.9 * len(still))
    run = best = 0
    for v in still[lo:hi]:
        run = run + 1 if v else 0; best = max(best, run)
    d["max_still"].append(best)
    d["start_end"].append(float(np.abs(s[-1, ARM] - s[0, ARM]).max()))
    d["cmd_minus_state"].append(np.abs(a[:, ARM] - s[:, ARM]).max(0))
q = lambda x, p: float(np.quantile(x, p))
out = {}
for t, d in per.items():
    A = np.concatenate(d["a"]); S = np.concatenate(d["s"]); DA = np.concatenate(d["da"])
    r = dict(n_eps=len(d["n"]), len_med=int(np.median(d["n"])),
             grip_action=[[q(A[:, g], p) for p in (0, .01, .5, .99, 1)] for g in (6, 13)],
             grip_state=[[q(S[:, g], p) for p in (0, .01, .5, .99, 1)] for g in (6, 13)],
             j56_action={i: [q(A[:, i], 0), q(A[:, i], 1)] for i in (4, 5, 11, 12)},
             j56_state={i: [q(S[:, i], 0), q(S[:, i], 1)] for i in (4, 5, 11, 12)},
             da_arm_p99=[round(q(DA[:, i], .99), 4) for i in ARM],
             da_arm_p999=[round(q(DA[:, i], .999), 4) for i in ARM],
             da_arm_max=[round(float(DA[:, i].max()), 4) for i in ARM],
             da_grip=[[round(q(DA[:, g], p), 4) for p in (.99, .999, 1)] for g in (6, 13)],
             end_still_med=int(np.median(d["end_still"])), end_still_p10=int(q(d["end_still"], .1)),
             max_still_mid=[int(q(d["max_still"], .5)), int(q(d["max_still"], .9)), int(max(d["max_still"]))],
             start_end_dist=[round(q(d["start_end"], p), 3) for p in (.1, .5, .9)],
             cmd_minus_state_p50=[round(float(x), 3) for x in np.median(np.stack(d["cmd_minus_state"]), 0)])
    out[t[:40]] = r
print(json.dumps(out, indent=1))
