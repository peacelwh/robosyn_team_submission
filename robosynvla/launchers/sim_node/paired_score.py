#!/usr/bin/env python3
"""Same-scene comparison of two model labels: SR and score (75*SR + 20*mean action_efficiency) on the
episode seeds both models ran, per task.  usage: paired_score.py <runs/eval> <A> <B> [setting]"""
import json, sys, glob, collections
root, A, B = sys.argv[1:4]; setting = sys.argv[4] if len(sys.argv) > 4 else "random"
eps = collections.defaultdict(dict)
for f in glob.glob(f"{root}/*/robosyn_team/{setting}/*/episodes.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if r["model"] in (A, B):
            eps[(r["task"], r["model"])][r["episode_seed"]] = r
print(f"| task | n | {A} SR | {A} score | {B} SR | {B} score | Δscore |")
print("|---|---:|---:|---:|---:|---:|---:|")
tot = [0.0, 0.0, 0]
for task in sorted({t for t, _ in eps}):
    a, b = eps.get((task, A), {}), eps.get((task, B), {})
    common = sorted(set(a) & set(b))
    if not common: continue
    def sc(d):
        sr = sum(d[s]["success"] for s in common) / len(common)
        eff = sum(d[s]["action_efficiency"] for s in common) / len(common)
        return sr, 75 * sr + 20 * eff
    (sa, ca), (sb, cb) = sc(a), sc(b)
    tot[0] += ca; tot[1] += cb; tot[2] += 1
    print(f"| {task} | {len(common)} | {sa:.0%} | {ca:.1f} | {sb:.0%} | {cb:.1f} | {ca-cb:+.1f} |")
if tot[2]: print(f"| **mean ({tot[2]} tasks)** | | | {tot[0]/tot[2]:.1f} | | {tot[1]/tot[2]:.1f} | {(tot[0]-tot[1])/tot[2]:+.1f} |")
