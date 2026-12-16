#!/usr/bin/env python3
"""retreat_montage.py <out.png> <cam> <steps:comma list> <label1>=<video1> [<label2>=<video2> ...]
Rows = videos (same seed, different experts/harnesses), columns = env steps (frame k of our eval videos is the
observation after step k; frame 0 is the reset observation).  cam: 0=cam_high 1=left wrist 2=right wrist
(the evaluator writes the three cameras side by side in that order).  Also accepts cam=all for all three stacked."""
import sys, cv2, numpy as np
out, cam, steps = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")]
rows = []
for spec in sys.argv[4:]:
    label, path = spec.split("=", 1)
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); tiles = []
    for st in steps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(st, n - 1)); ok, fr = cap.read()
        if not ok: fr = np.zeros((480, 640 * 3, 3), np.uint8)
        h, w = fr.shape[:2]; third = w // 3
        if cam == "all": t = np.vstack([fr[:, i * third:(i + 1) * third] for i in range(3)])
        else: c = int(cam); t = fr[:, c * third:(c + 1) * third].copy()
        t = cv2.resize(t, (third // 2, t.shape[0] // 2))
        txt = f"t={st}" + ("" if st < n else f" (>{n-1})")
        cv2.putText(t, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4); cv2.putText(t, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        tiles.append(t)
    row = np.hstack(tiles); lab = np.full((36, row.shape[1], 3), 255, np.uint8)
    cv2.putText(lab, f"{label}  ({n} frames)", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    rows.append(np.vstack([lab, row]))
cv2.imwrite(out, np.vstack(rows)); print(out, len(rows), "rows x", len(steps), "cols")
