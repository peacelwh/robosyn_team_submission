#!/usr/bin/env python3
"""Same-scene paired comparison of model A vs model B over one or more settings (3090 eval tree).
Per task and setting: discordant pairs (A succeeds where B fails = A wins, and vice versa), plus totals
with and without drawer_open_place and a one-sided sign test (binomial, H1: A better).
    paired_sign.py <runs/eval>[,<runs/eval>...] <A label> <B label> <setting>[,<setting>...]"""
import json, sys, glob, collections, math
root, A, B, settings = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")

def sign_p(w, l):           # P(X >= w | n = w + l, p = 0.5)
    n = w + l
    return sum(math.comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0

rows, tot, tot_x = [], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]       # n, A succ, B succ, A wins, B wins
per_setting = collections.defaultdict(lambda: [0, 0])
for st in settings:
    eps = collections.defaultdict(dict)
    for f in [f for r in root.split(",") for f in glob.glob(f"{r}/*/robosyn_team/{st}/*/episodes.jsonl")]:
        for line in open(f):
            r = json.loads(line)
            if r["model"] in (A, B):
                eps[(r["task"], r["model"])][r["episode_seed"]] = bool(r["success"])
    for task in sorted({t for t, _ in eps}):
        a, b = eps.get((task, A), {}), eps.get((task, B), {})
        common = sorted(set(a) & set(b))
        if not common:
            continue
        sa = sum(a[s] for s in common); sb = sum(b[s] for s in common)
        wa = sum(a[s] and not b[s] for s in common); wb = sum(b[s] and not a[s] for s in common)
        rows.append((st, task, len(common), sa, sb, wa, wb))
        for t in (tot,) + ((tot_x,) if task != "drawer_open_place" else ()):
            for i, v in enumerate((len(common), sa, sb, wa, wb)):
                t[i] += v
        per_setting[st][0] += wa; per_setting[st][1] += wb
print(f"{A} vs {B}  settings={','.join(settings)}")
print(f"| setting | task | n | {A} | {B} | {A} wins | {B} wins |")
print("|---|---|---:|---:|---:|---:|---:|")
for st, task, n, sa, sb, wa, wb in rows:
    print(f"| {st} | {task} | {n} | {sa} | {sb} | {wa} | {wb} |")
for st, (wa, wb) in per_setting.items():
    print(f"SETTING {st}: {wa}:{wb} net {wa - wb:+d}")
for name, t in (("ALL", tot), ("EXCL-DRAWER", tot_x)):
    if t[0]:
        print(f"{name}: n={t[0]}  SR {A} {t[1] / t[0]:.1%}  {B} {t[2] / t[0]:.1%}  discordant {t[3]}:{t[4]}  net {t[3] - t[4]:+d}  one-sided p={sign_p(t[3], t[4]):.4f}")
