"""Download every evidence.zip of the Finals evidence folder, keep what the report needs, delete the rest.

    python3 -I fetch_extract.py <dir> [workers]

Per attempt, under ev/<task>/<attempt>/:
  result.json, metrics.json, capture-complete.json, the three initial PNGs,
  traj.npz   commands [N,14], command time, measured state after each command [N,14] and its time
  chunks.json  one row per inference (steps, round trip, server inference, adaptation)
  frames/<cam>_<k>.jpg  FRAMES[cam] frames spread evenly over the rollout (cam_high, both wrists)
The zip and the videos are removed after extraction."""
import hashlib, json, os, pathlib, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

root = pathlib.Path(sys.argv[1]); workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
index = json.loads((root / "index.json").read_text())
FRAMES = {"cam_high": 40, "cam_left_wrist": 16, "cam_right_wrist": 16}
KEEP = ("metrics.json", "capture-complete.json", "cam_high-initial.png", "cam_left_wrist-initial.png", "cam_right_wrist-initial.png")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def frames(video, out, cam, n):
    cap = cv2.VideoCapture(str(video)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return 0, 0
    want = sorted(set(int(round(x)) for x in np.linspace(0, total - 1, n)))
    got, k = 0, 0
    for i in range(total):                      # sequential decode: seeking is unreliable for these files
        ok, fr = cap.read()
        if not ok:
            break
        if k < len(want) and i == want[k]:
            cv2.imwrite(str(out / f"{cam}_{k:02d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 90]); got += 1; k += 1
    cap.release()
    return total, got

def one(rec):
    task, att = rec["task"], rec["attempt"]
    d = root / "ev" / task / att; done = d / "DONE"
    if done.exists():
        return task, att, "cached"
    res = json.loads((root / "results" / task / f"{att}.json").read_text())
    d.mkdir(parents=True, exist_ok=True); (d / "frames").mkdir(exist_ok=True)
    z = root / "dl" / f"{task}__{att}.zip"; z.parent.mkdir(exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={rec['evidence_id']}&export=download&confirm=t"
    for k in range(5):
        subprocess.run(["curl", "-sL", "-m", "1800", "-A", "Mozilla/5.0", "-o", str(z), url])
        if z.exists() and z.stat().st_size == res["size"] and sha256(z) == res["hashes"]["sha256"]:
            break
        time.sleep(5 + 5 * k)
    else:
        return task, att, "DOWNLOAD_FAILED"
    tmp = d / "tmp"; tmp.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        assert all("/" not in n and ".." not in n for n in names), names
        for n in names:
            if n in KEEP:
                (d / n).write_bytes(f.read(n))
            elif n == "events.jsonl" or (n.startswith("rollout_cam_") and n.endswith(".mp4")):
                (tmp / n).write_bytes(f.read(n))
    (d / "result.json").write_text(json.dumps(res))
    cmd, cmd_t, st, st_t, chunks = [], [], [], [], []
    for line in open(tmp / "events.jsonl"):
        e = json.loads(line); p = e["payload"]
        if e["event"] == "command_intent":
            cmd.append(p["action"]); cmd_t.append(e["time_ns"] / 1e9)
        elif e["event"] == "post_action_feedback":
            st.append(p["state"]); st_t.append(p["timestamp_s"])
        elif e["event"] == "chunk":
            srv = (p.get("transport_timing") or {}).get("server") or {}
            chunks.append(dict(seq=p.get("seq"), steps=p.get("steps"), first_action_frame=p.get("first_action_frame"),
                               round_trip_seconds=p.get("round_trip_seconds"), infer_worker_ns=srv.get("infer_worker_ns"),
                               time_s=e["time_ns"] / 1e9, adaptation=p.get("adaptation")))
    np.savez_compressed(d / "traj.npz", cmd=np.array(cmd, np.float32), cmd_t=np.array(cmd_t), state=np.array(st, np.float32), state_t=np.array(st_t))
    (d / "chunks.json").write_text(json.dumps(chunks))
    info = {}
    for cam, n in FRAMES.items():
        v = tmp / f"rollout_{cam}.mp4"
        info[cam] = frames(v, d / "frames", cam, n) if v.exists() else (0, 0)
    for p in tmp.iterdir():
        os.remove(p)
    os.rmdir(tmp); os.remove(z)
    done.write_text(json.dumps(dict(frames=info, steps=len(cmd))))
    return task, att, f"ok steps={len(cmd)} frames={info['cam_high']}"

t0 = time.time(); n = 0
with ThreadPoolExecutor(workers) as ex:
    for task, att, status in ex.map(one, index):
        n += 1
        print(f"{n:3d}/{len(index)} {time.time()-t0:6.0f}s {task} {att[:8]} {status}", flush=True)
print("FETCH_DONE")
