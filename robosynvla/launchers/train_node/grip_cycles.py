"""Gripper close->open cycle counts per task in a joint14 LeRobot dataset (hysteresis on the commanded value)."""
import json, sys, glob, os
import numpy as np, pandas as pd
root = sys.argv[1]; per_task = int(sys.argv[2]); state_col = os.environ.get("STATE_COL", "observation.qpos")
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{root}/meta/tasks.jsonl")}
by_task = {}
for l in open(f"{root}/meta/episodes.jsonl"):
    e = json.loads(l); by_task.setdefault(e["tasks"][0], []).append(e["episode_index"])
rng = np.random.default_rng(0)
def cycles(g, lo, hi):
    """count close (<lo) -> open (>hi) cycles; return n_closes, n_cycles, frame of last open, state at end"""
    state = "open" if g[0] > hi else "closed" if g[0] < lo else "mid"
    closes = cyc = 0; last_open = -1; first_close = -1
    for i, v in enumerate(g):
        if state != "closed" and v < lo:
            state = "closed"; closes += 1
            if first_close < 0: first_close = i
        elif state == "closed" and v > hi:
            state = "open"; cyc += 1; last_open = i
    return closes, cyc, first_close, last_open, state
for t, idx in by_task.items():
    pick = rng.choice(idx, min(per_task, len(idx)), replace=False)
    rows = []
    for ep in pick:
        f = glob.glob(f"{root}/data/chunk-*/episode_{ep:06d}.parquet")[0]
        df = pd.read_parquet(f, columns=["action"]); a = np.stack(df["action"].to_numpy())
        n = len(a); r = [n]
        for g in (6, 13):
            gmax = max(a[:, g].max(), 1e-6)
            c = cycles(a[:, g] / gmax, 0.35, 0.65)
            r.append(c)
        rows.append(r)
    print("==", t[:45], "len_med", int(np.median([r[0] for r in rows])))
    for gi, name in ((1, "L"), (2, "R")):
        cyc = [r[gi][1] for r in rows]; closes = [r[gi][0] for r in rows]; end = [r[gi][4] for r in rows]
        lastopen = [r[gi][3] / r[0] for r in rows if r[gi][3] >= 0]
        fc = [r[gi][2] / r[0] for r in rows if r[gi][2] >= 0]
        print(f"  {name}: cycles {np.bincount(cyc).tolist()} closes {np.bincount(closes).tolist()} end_state {dict(zip(*np.unique(end, return_counts=True)))}"
              f" first_close@{np.round(np.quantile(fc,[.1,.5,.9]),2).tolist() if fc else '-'} last_open@{np.round(np.quantile(lastopen,[.1,.5,.9]),2).tolist() if lastopen else '-'}")
