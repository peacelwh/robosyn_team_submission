#!/usr/bin/env python3
"""openloop_states_report.py <states.json> <meta.json>  -- basket/milk motion during the retreat window (steps 136-187)."""
import json, sys
import numpy as np
S = json.load(open(sys.argv[1])); meta = json.load(open(sys.argv[2]))
print("| 回合位置 | 官方回合 | seed | 136–187 步篮子最大水平位移 (m) | 136–187 步篮子最大竖直位移 (m) | 126–187 步篮子最大水平位移 (m) | 牛奶 z: 第135步→第187步 | 第187步牛奶-篮子水平距 (m) | 第187步牛奶-篮子高差 (m) |")
print("|---|---|---|---|---|---|---|---|---|")
for k in sorted(S, key=int):
    b = np.array(S[k]["basket"]); m = np.array(S[k]["milk"]); w = slice(135, 187); oe = meta[k]["official_episode"]; sd = meta[k]["seed"]
    print(f"| {k} | ep{oe} | {sd} | {np.abs(b[w,:2]-b[135,:2]).max():.4f} | {np.abs(b[w,2]-b[135,2]).max():.4f} | {np.abs(b[125:187,:2]-b[125,:2]).max():.4f} | {m[134,2]:.3f}→{m[186,2]:.3f} | {np.linalg.norm(m[186,:2]-b[186,:2]):.3f} | {m[186,2]-b[186,2]:.3f} |")
