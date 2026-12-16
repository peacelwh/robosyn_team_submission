# -*- coding: utf-8 -*-
"""grid_frames.py <videos_dir> <out.png> <cam> <step> <n>  -- cam_high (cam=0) frame at <step> of the first n episode videos, 5 per row, labelled"""
import sys, os, glob, cv2, numpy as np
d, out, cam, step, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
files = sorted(glob.glob(os.path.join(d, "episode_*.mp4")))[:n]; tiles = []
for f in files:
    cap = cv2.VideoCapture(f); cap.set(cv2.CAP_PROP_POS_FRAMES, step); ok, fr = cap.read()
    if not ok: continue
    h, w = fr.shape[:2]; third = w // 3; t = fr[:, cam * third:(cam + 1) * third].copy()
    lab = os.path.basename(f).split("_seed_")[0].replace("episode_", "ep") + (" F" if f.endswith("_fail.mp4") else " S" if f.endswith("_success.mp4") else "")
    cv2.putText(t, lab, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5); cv2.putText(t, lab, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    tiles.append(cv2.resize(t, (third // 2, h // 2)))
rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]; w = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows])); print(out, len(tiles))
