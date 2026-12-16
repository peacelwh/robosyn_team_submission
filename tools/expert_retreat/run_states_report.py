#!/usr/bin/env python3
"""run_states_report.py <out_tag_dir> [first_retreat_step=136] [last_retreat_step=187]
Per-episode basket motion during the hold/lift/retreat window from the expert adapter's states log, plus a summary."""
import json, os, sys
import numpy as np
out = sys.argv[1]; a = int(sys.argv[2]) if len(sys.argv) > 2 else 136; z = int(sys.argv[3]) if len(sys.argv) > 3 else 187
S = json.load(open(os.path.join(out, "expert_actions.json.states.json")))
dxy = []; dz = []; rows = []
for k in sorted(S, key=int):
    b = np.array(S[k]["basket"]); m = np.array(S[k]["milk"])
    if len(b) < z: continue
    w = slice(a - 1, z); d1 = float(np.abs(b[w, :2] - b[a - 1, :2]).max()); d2 = float(np.abs(b[w, 2] - b[a - 1, 2]).max())
    dxy.append(d1); dz.append(d2); rows.append((int(k), d1, d2, float(np.linalg.norm(m[z - 1, :2] - b[z - 1, :2])), float(m[z - 1, 2] - b[z - 1, 2])))
dxy = np.array(dxy); dz = np.array(dz)
print(f"episodes={len(dxy)} window=steps {a}-{z}: basket horizontal displacement max={dxy.max():.4f} m, median={np.median(dxy):.4f}, "
      f"episodes with >5 mm: {int((dxy > 0.005).sum())}, >1 mm: {int((dxy > 0.001).sum())}; vertical max={dz.max():.4f} m")
for ep, d1, d2, mb, mz in rows:
    if d1 > 0.005 or mb > 0.1 or mz < 0: print(f"  ep{ep+1:03d} (0-based {ep}): basket dxy={d1:.4f} dz={d2:.4f}; at step {z}: milk-basket dxy={mb:.3f} dz={mz:.3f}")
