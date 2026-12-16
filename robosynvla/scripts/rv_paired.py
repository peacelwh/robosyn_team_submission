#!/usr/bin/env python3
"""Paired comparison of offline real-val results (same sampled frames): mean arm/gripper L1 per model and, for each
model vs a reference, the paired difference with a 95% bootstrap CI over frames and the share of frames where the
model is better.  Needs JSONs written by real_val_offline.py with "per_sample".
  python rv_paired.py <dir> [--ref <model name substring>]
"""
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--ref", default="c2L_75000"); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
per, idx = {}, None
for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
    r = json.load(open(f))
    if "per_sample" not in r: continue
    if idx is None: idx = r["samples_index"]
    if r["samples_index"] != idx: print("skip (different samples):", f); continue
    for m, v in r["per_sample"].items(): per[m] = np.array(v, dtype=np.float64)
ref = [m for m in per if a.ref in m]
if not ref: raise SystemExit(f"reference {a.ref!r} not found; have {list(per)}")
ref = ref[0]; R = per[ref]; n = len(R); rng = np.random.default_rng(0)
print(f"{n} paired frames; reference = {ref}")
print(f"{'model':42s} {'arm':>7s} {'grip':>7s} | {'d_arm vs ref':>22s} {'better%':>8s}")
for m in sorted(per, key=lambda k: per[k][:, 0].mean()):
    X = per[m]; d = X[:, 0] - R[:, 0]
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(a.boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{m.replace('pi05_all10_', ''):42s} {X[:, 0].mean():7.4f} {X[:, 1].mean():7.4f} | {d.mean():+8.4f} [{lo:+.4f},{hi:+.4f}] {100 * (d < 0).mean():7.1f}")
