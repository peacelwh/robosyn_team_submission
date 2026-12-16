"""Fetch only the needed members of every evidence.zip with HTTP range requests (the full zips total 11 GB,
and the link gives about 1.7 MB/s): the small files and the cam_high video, optionally the wrist videos.

    python3 -I fetch_ranges.py <dir> [workers] [--wrists task:attemptprefix,...]

Per attempt, under ev/<task>/<attempt>/: result.json, metrics.json, capture-complete.json, the three initial
PNGs, traj.npz, chunks.json, frames/cam_high_<k>.jpg (40 frames spread evenly over the rollout).
Every member is checked against the SHA-256 in the organisers' manifest. Videos are deleted after the frames
are written; leftover full zips in dl/ are removed."""
import hashlib, json, os, pathlib, struct, subprocess, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

root = pathlib.Path(sys.argv[1]); workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
wrists = set()
if "--wrists" in sys.argv:
    wrists = set(sys.argv[sys.argv.index("--wrists") + 1].split(","))
index = json.loads((root / "index.json").read_text())
SMALL = ("metrics.json", "capture-complete.json", "cam_high-initial.png", "cam_left_wrist-initial.png",
         "cam_right_wrist-initial.png", "events.jsonl")
NFR = {"cam_high": 40, "cam_left_wrist": 16, "cam_right_wrist": 16}

def fetch(file_id, start, end):
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    for k in range(6):
        r = subprocess.run(["curl", "-sL", "-m", "900", "-A", "Mozilla/5.0", "-r", f"{start}-{end}", url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == end - start + 1:
            return r.stdout
        time.sleep(3 + 4 * k)
    raise RuntimeError(f"range {start}-{end} of {file_id}")

def directory(file_id, size):
    """{name: (header_offset, compressed_size, method)} from the central directory."""
    tail = fetch(file_id, max(0, size - 65536), size - 1)
    e = tail.rfind(b"PK\x05\x06"); assert e >= 0
    n, cd_size, cd_off = struct.unpack("<HII", tail[e + 10:e + 20])
    cd = tail[len(tail) - (size - cd_off):][:cd_size] if size - cd_off <= len(tail) else fetch(file_id, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    for _ in range(n):
        assert cd[p:p + 4] == b"PK\x01\x02"
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csize, usize, nl, el, cl = struct.unpack("<IIHHH", cd[p + 20:p + 34])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode()
        assert "/" not in name and ".." not in name, name
        out[name] = (off, csize, method); p += 46 + nl + el + cl
    return out

def member(blob, base, entry):
    off, csize, method = entry; q = off - base
    assert blob[q:q + 4] == b"PK\x03\x04"
    nl, el = struct.unpack("<HH", blob[q + 26:q + 30])
    data = blob[q + 30 + nl + el:q + 30 + nl + el + csize]
    assert len(data) == csize
    return data if method == 0 else zlib.decompressobj(-15).decompress(data)

def frames(video, out, cam, n):
    cap = cv2.VideoCapture(str(video)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sorted(set(int(round(x)) for x in np.linspace(0, max(total - 1, 0), n))); got = k = 0
    for i in range(total):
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
    need_wrist = any(w == f"{task}:{att[:len(w.split(':')[1])]}" for w in wrists)
    state = json.loads(done.read_text()) if done.exists() else {}
    if done.exists() and (not need_wrist or state.get("wrists")):
        return task, att, "cached"
    res = json.loads((root / "results" / task / f"{att}.json").read_text())
    sums = {k: v["sha256"] for k, v in res["manifest"]["files"].items()}
    d.mkdir(parents=True, exist_ok=True); (d / "frames").mkdir(exist_ok=True)
    fid, size = rec["evidence_id"], res["size"]
    cdir = directory(fid, size)
    def check(name, data):
        if hashlib.sha256(data).hexdigest() != sums[name]:
            raise ValueError(f"sha256 mismatch {task}/{att}/{name}")
        return data
    info = dict(state.get("frames") or {})
    if not done.exists():
        present = [n for n in SMALL if n in cdir]                           # capture-complete.json is absent in some bundles
        end = max(cdir[n][0] + 30 + 300 + cdir[n][1] for n in present)      # small members sit at the front
        blob = fetch(fid, 0, min(end, size - 1))
        for n in present:
            data = check(n, member(blob, 0, cdir[n]))
            if n != "events.jsonl":
                (d / n).write_bytes(data)
            else:
                cmd, cmd_t, st, st_t, chunks = [], [], [], [], []
                for line in data.decode().splitlines():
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
        (d / "result.json").write_text(json.dumps(res))
    cams = (["cam_high"] if not done.exists() else []) + (["cam_left_wrist", "cam_right_wrist"] if need_wrist else [])
    for cam in cams:
        name = f"rollout_{cam}.mp4"; off, csize, method = cdir[name]
        blob = fetch(fid, off, min(off + 30 + 300 + csize, size - 1))
        v = d / name; v.write_bytes(check(name, member(blob, off, cdir[name])))
        info[cam] = frames(v, d / "frames", cam, NFR[cam]); os.remove(v)
    done.write_text(json.dumps(dict(frames=info, wrists=bool(need_wrist or state.get("wrists")))))
    return task, att, f"ok frames={info.get('cam_high')}"

dl = root / "dl"
if dl.is_dir():
    for p in dl.iterdir():
        os.remove(p)
t0 = time.time(); n = bad = 0
def safe(rec):
    try:
        return one(rec)
    except Exception as e:
        return rec["task"], rec["attempt"], f"ERROR {type(e).__name__}: {e}"
with ThreadPoolExecutor(workers) as ex:
    for task, att, status in ex.map(safe, index):
        n += 1; bad += status.startswith("ERROR")
        print(f"{n:3d}/{len(index)} {time.time()-t0:6.0f}s {task} {att[:8]} {status}", flush=True)
print("FETCH_DONE errors", bad)
